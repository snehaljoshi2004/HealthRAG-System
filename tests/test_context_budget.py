"""Tests for the passage budget that keeps prompts inside the LLM's context window."""
import types

from src.generation.generator import AnswerGenerator, select_passages


def test_all_passages_kept_when_they_fit():
    assert select_passages(["a" * 100, "b" * 100, "c" * 100], max_chars=1000) == ["a" * 100, "b" * 100, "c" * 100]


def test_never_more_than_max_count():
    assert len(select_passages(["x"] * 10, max_count=5, max_chars=1000)) == 5


def test_stops_at_first_passage_that_does_not_fit():
    # The 3rd passage is too big; the 4th would fit but is NOT used, so that
    # the numbers [1], [2] in the prompt still match the sources on screen
    passages = ["a" * 400, "b" * 400, "c" * 900, "d" * 10]
    assert select_passages(passages, max_chars=1000) == ["a" * 400, "b" * 400]


def test_top_passage_always_kept_even_if_too_long():
    assert select_passages(["a" * 5000, "b" * 10], max_chars=1000) == ["a" * 1000]


def test_prompt_sent_to_llm_respects_the_budget():
    sent = {}
    gen = AnswerGenerator(base_url="http://localhost:1/v1")
    def create(**kwargs):
        sent["prompt"] = kwargs["messages"][1]["content"]
        msg = types.SimpleNamespace(content="Answer [1][2][3].")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])
    gen.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))

    passages = ["first " * 700, "second " * 700, "third " * 700]  # ~4,200-4,900 characters each
    result = gen.generate("question?", passages)
    assert "[1] first" in sent["prompt"] and "[2]" not in sent["prompt"]
    assert result["used"] == 1
    assert result["cited"] == [1]  # [2] and [3] were not sent, so they can't count as citations
