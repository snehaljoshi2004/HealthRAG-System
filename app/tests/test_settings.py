"""Settings: reading app/.env, default values, and on/off settings."""
import os
import re
import subprocess
import sys

import pytest

from app import settings
from app.paths import APP_DIR
from app.tests import SETTINGS

TOP = APP_DIR.parent
# The app's own code (not the tests, nor a virtual environment made inside app/)
CODE = [p for p in APP_DIR.rglob("*.py") if not {"tests", "site-packages"} & set(p.parts)]


@pytest.fixture(autouse=True)
def restore_environment():
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)


def load(tmp_path, data: bytes):
    path = tmp_path / ".env"
    path.write_bytes(data)
    settings.load_env_file(path)


# ---------- .env is loaded, whichever module starts first ----------

@pytest.mark.parametrize("module", ["app.retrieval.retriever", "app.ingestion.ingestion"])
def test_env_file_is_loaded_before_the_search_settings_are_read(module, tmp_path):
    # Until December 2026 only generator.py loaded .env, after retriever.py had already
    # read its settings, so EMBEDDING_MODEL and USE_RERANKER in .env did nothing
    env = tmp_path / ".env"
    env.write_text("EMBEDDING_MODEL=some/model\nUSE_RERANKER=1\n", encoding="utf-8")
    code = (f"from pathlib import Path; from app import paths; paths.ENV_FILE = Path({str(env)!r}); import {module}; "
            "from app.retrieval import retriever as r; print('RESULT', r.EMBEDDING_MODEL, r.USE_RERANKER)")
    run = subprocess.run([sys.executable, "-c", code], cwd=TOP, capture_output=True, text=True)
    assert "RESULT some/model True" in run.stdout, run.stderr


def test_only_settings_py_reads_settings():
    # A module reading the environment itself could do it before .env is loaded
    readers = [str(p.relative_to(APP_DIR)) for p in CODE
               if re.search(r"\bgetenv\(|\benviron\b|\bload_dotenv\(", p.read_text(encoding="utf-8"))]
    assert readers == ["settings.py"]


def test_every_setting_is_in_the_readme():
    used = set()
    for p in CODE:
        used.update(re.findall(r"settings\.(?:text|number|flag)\(['\"](\w+)", p.read_text(encoding="utf-8")))
    assert used == set(SETTINGS)
    readme = (TOP / "README.md").read_text(encoding="utf-8")
    table = "\n".join(line for line in readme.splitlines() if line.startswith("| `"))
    assert not [name for name in used if f"`{name}`" not in table]


# ---------- files saved by Windows programs ----------

@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_first_line_works_in_every_windows_encoding(encoding, tmp_path):
    load(tmp_path, "LLM_MODEL=mistral\r\nDEMO_MODE=1\r\n".encode(encoding))
    assert settings.text("LLM_MODEL") == "mistral"
    assert settings.flag("DEMO_MODE") is True


def test_environment_variable_wins_over_env_file(tmp_path):
    os.environ["LLM_MODEL"] = "from-environment"
    load(tmp_path, b"LLM_MODEL=from-file\n")
    assert settings.text("LLM_MODEL") == "from-environment"


def test_missing_env_file_is_fine(tmp_path):
    settings.load_env_file(tmp_path / "missing.env")


# ---------- values ----------

@pytest.mark.parametrize("blank", ["", "  "])
def test_empty_setting_means_default(blank):
    os.environ["X_TEST"] = blank
    assert settings.text("X_TEST", "default") == "default"
    assert settings.number("X_TEST", 5) == 5
    assert settings.flag("X_TEST") is False


@pytest.mark.parametrize("value,expected", [
    ("1", True), ("true", True), ("True", True), ("YES", True), ("on", True),
    ("1 ", True),                 # cmd: "set DEMO_MODE=1 && python ..." keeps the space
    ("0", False), ("false", False), ("No", False), ("off", False)])
def test_on_off_settings(value, expected):
    os.environ["X_TEST"] = value
    assert settings.flag("X_TEST") is expected


def test_unclear_on_off_value_stops_instead_of_meaning_off():
    os.environ["X_TEST"] = "enabled"
    with pytest.raises(ValueError, match="X_TEST.*'enabled'"):
        settings.flag("X_TEST")


@pytest.mark.parametrize("value", ["20,000", "abc", "-5", "1.5"])
def test_bad_number_names_the_setting(value):
    os.environ["X_TEST"] = value
    with pytest.raises(ValueError, match="X_TEST must be a whole number"):
        settings.number("X_TEST", 9000)


def test_number_below_the_minimum_is_refused():
    os.environ["X_TEST"] = "0"
    assert settings.number("X_TEST", 5) == 0
    with pytest.raises(ValueError, match="X_TEST must be at least 1"):
        settings.number("X_TEST", 5, minimum=1)


def test_env_file_in_the_old_windows_encoding(tmp_path):
    load(tmp_path, "# clé Groq\nLLM_MODEL=mistral\n".encode("cp1252"))
    assert settings.text("LLM_MODEL") == "mistral"


def test_secret_with_dollar_signs_is_kept_as_it_is(tmp_path):
    load(tmp_path, b"FLASK_SECRET_KEY=ab${HOME}cd$x\n")
    assert settings.text("FLASK_SECRET_KEY") == "ab${HOME}cd$x"


def test_number_above_the_maximum_is_refused():
    os.environ["X_TEST"] = "99999"
    with pytest.raises(ValueError, match="X_TEST must be at most 65535"):
        settings.number("X_TEST", 5000, maximum=65535)


def test_output_to_a_file_on_windows_does_not_stop_the_app():
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    run = subprocess.run([sys.executable, "-c", "from app import settings; print('\\u2705 Bu\\u010da')"],
                         cwd=TOP, capture_output=True, env=env)
    assert run.returncode == 0 and b"? Bu?a" in run.stdout
