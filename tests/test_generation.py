"""Tests for answer generation: prompt building, citation checking and the
fallback when the LLM can't be reached. No real LLM is called."""
import types

import httpx
from langchain.schema import Document
from openai import APIConnectionError

from src.generation.generator import (
    NOT_FOUND, AnswerGenerator, answer_question, build_prompt, find_citations,
)


def test_prompt_numbers_passages_and_includes_question():
    prompt = build_prompt("What is X?", ["first passage", "second passage"])
    assert "[1] first passage" in prompt
    assert "[2] second passage" in prompt
    assert "Question: What is X?" in prompt


def test_find_citations_ignores_numbers_that_do_not_exist():
    assert find_citations("Fact [1][3]. Another [3]. Made up [9].", num_passages=5) == [1, 3]
    assert find_citations("No citations here.", num_passages=5) == []


class FakeRetriever:
    def __init__(self, n=3):
        self.n = n

    def retrieve(self, question, k=5):
        return [(Document(page_content=f"passage {i}", metadata={"source_file": f"doc{i}.md"}), 0.9)
                for i in range(1, self.n + 1)][:k]


def fake_generator(answer=None, error=None):
    """AnswerGenerator whose LLM call returns a fixed answer or raises an error."""
    gen = AnswerGenerator(base_url="http://localhost:1/v1")

    def create(**kwargs):
        if error:
            raise error
        message = types.SimpleNamespace(content=answer)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    gen.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    return gen


def test_answer_question_returns_answer_citations_and_sources():
    gen = fake_generator("<think>hidden</think>It is ALS [1][2].")
    result = answer_question(FakeRetriever(), gen, "question", k=3)
    assert result["answer"] == "It is ALS [1][2]."   # hidden reasoning removed
    assert result["cited"] == [1, 2]
    assert [s["number"] for s in result["sources"]] == [1, 2, 3]
    assert result["error"] is None


def test_answer_question_still_returns_sources_when_llm_is_down():
    down = APIConnectionError(request=httpx.Request("POST", "http://localhost:1/v1"))
    result = answer_question(FakeRetriever(), fake_generator(error=down), "question", k=3)
    assert result["answer"] is None
    assert "Could not get an answer" in result["error"]
    assert len(result["sources"]) == 3


def test_answer_question_with_no_passages_says_not_found():
    result = answer_question(FakeRetriever(n=0), fake_generator("unused"), "question")
    assert result["answer"] == NOT_FOUND
