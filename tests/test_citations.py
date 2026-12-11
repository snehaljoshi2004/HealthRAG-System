"""Tests for reading citations in the different styles LLMs write them."""
import pytest

from src.generation.generator import find_citations


@pytest.mark.parametrize("answer, expected", [
    ("Fact [1]. Another fact [2][3].", [1, 2, 3]),        # the style we ask for
    ("Fact [1, 2].", [1, 2]),                             # comma-separated
    ("Fact [1,3].", [1, 3]),                              # no space
    ("Fact [1-3].", [1, 2, 3]),                           # range
    ("Fact [2–4].", [2, 3, 4]),                           # range with an en dash
    ("Fact [1, 3-4].", [1, 3, 4]),                        # list and range together
    ("Fact [1 and 2].", [1, 2]),                          # written out
    ("Fact [Passage 2].", [2]),                           # with a label
    ("Fact [Source 1, Source 3].", [1, 3]),
])
def test_citation_styles(answer, expected):
    assert find_citations(answer, num_passages=5) == expected


def test_numbers_outside_the_passages_are_ignored():
    assert find_citations("Fact [1][9]. Range [4-8].", num_passages=5) == [1, 4, 5]


def test_numbers_that_are_not_citations_are_ignored():
    # Doses, years and ranges in normal text are not in square brackets
    assert find_citations("Give 2-4 mg daily (since 2019) [1].", num_passages=5) == [1]


def test_brackets_without_numbers_are_ignored():
    assert find_citations("See [note] and [citation needed].", num_passages=5) == []


def test_huge_range_does_not_hang():
    assert find_citations("[1-999999999]", num_passages=5) == [1, 2, 3, 4, 5]
