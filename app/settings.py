"""The app's settings: the only place that loads app/.env and reads settings from it.

Every module gets its settings from here, so they are loaded before anyone reads them,
whichever module starts first (the web app, ingestion, the evaluation tools). A setting
can also be a normal environment variable; that wins over the same line in app/.env.

All settings are listed in the README. Rules, the same for every setting:
- left empty ("LLM_MODEL=") means the default, like leaving the line out
- on/off settings accept 1/0, true/false, yes/no, on/off
- a value that makes no sense stops the app with a message naming the setting,
  instead of being ignored
"""
import io
import os
import sys

from dotenv import load_dotenv

from app import paths

ON, OFF = ("1", "true", "yes", "on"), ("0", "false", "no", "off")


def load_env_file(path) -> None:
    """Load a .env file however Windows saved it. Notepad can put an invisible mark (BOM)
    at the start, which would become part of the first setting's name; PowerShell 5's ">"
    writes UTF-16. Older programs use the Windows encoding, which differs for letters like é."""
    if not os.path.isfile(path):
        return
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        content = data.decode("utf-16", errors="replace")
    else:
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = data.decode("cp1252", errors="replace")
    # interpolate=False: a "${...}" inside a key stays as it is
    load_dotenv(stream=io.StringIO(content), interpolate=False)


def text(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default


def number(name: str, default: int, minimum: int = 0, maximum: int = None) -> int:
    value = text(name)
    if not value:
        return default
    if not value.isdecimal():
        raise ValueError(f"Setting {name} must be a whole number like {default}, not {value!r}")
    if int(value) < minimum:
        raise ValueError(f"Setting {name} must be at least {minimum}, not {value}")
    if maximum is not None and int(value) > maximum:
        raise ValueError(f"Setting {name} must be at most {maximum}, not {value}")
    return int(value)


def flag(name: str) -> bool:
    """An on/off setting; off unless turned on."""
    value = text(name).lower()
    if value in ON:
        return True
    if not value or value in OFF:
        return False
    raise ValueError(f"Setting {name} must be 1 (on) or 0 (off), not {value!r}")


load_env_file(paths.ENV_FILE)

# Windows writes output that goes to a file ("python -m app.web.app > log.txt") in an old encoding
# without ✅ or č, and Python stops with an error. Show "?" for such a character instead.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="replace")
