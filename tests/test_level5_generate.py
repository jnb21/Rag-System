"""Uses a fake OpenAI client: no key, network or cost."""

from types import SimpleNamespace

import pytest

from level2_chunk.chunker import Chunk
from level5_generate.llm import MODEL, generate
from level5_generate.prompt import build_prompt


class FakeClient:
    def __init__(self, text, status="completed"):
        self.responses = self
        self.reply = SimpleNamespace(output_text=text, status=status)

    def create(self, **request):
        self.request = request
        return self.reply


def test_prompt_numbers_passages_and_names_their_page():
    prompt = build_prompt("Why?", [Chunk("a.pdf", 4, "Because."), Chunk("b.pdf", 1, "So.")])
    assert "[1] a.pdf, page 4\nBecause." in prompt
    assert "[2] b.pdf, page 1\nSo." in prompt
    assert prompt.endswith("Question: Why?")


def test_generate_sends_rules_and_prompt_separately_and_unstored():
    client = FakeClient("42 [1]")
    assert generate("rules", "prompt", client) == "42 [1]"
    assert client.request["model"] == MODEL
    assert client.request["instructions"] == "rules"
    assert client.request["input"] == "prompt"
    assert client.request["store"] is False


def test_cut_off_answer_is_flagged():
    assert "cut off" in generate("rules", "prompt", FakeClient("Half an", "incomplete"))


def test_missing_answer_is_an_error():
    with pytest.raises(RuntimeError, match="incomplete"):
        generate("rules", "prompt", FakeClient("", "incomplete"))
