from types import SimpleNamespace

import pytest

from src.llm_handler import NO_EVIDENCE, LLMError, LLMHandler
from src.text_chunker import Chunk


class FakeClient:
    def __init__(self, reply="answer [S1]", error=None):
        self.calls, self.reply, self.error = [], reply, error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        message = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_no_evidence_skips_the_api():
    client = FakeClient()
    assert LLMHandler(client=client).answer("q", []) == NO_EVIDENCE
    assert client.calls == []


def test_prompt_contains_source_and_page():
    client = FakeClient()
    LLMHandler(client=client).answer("q", [(Chunk("a.pdf", 7, "text"), 0.9)])
    assert "[S1] (a.pdf, page 7)" in client.calls[0]["messages"][1]["content"]


def test_api_errors_are_wrapped():
    with pytest.raises(LLMError):
        LLMHandler(client=FakeClient(error=TimeoutError())).complete("hello")
