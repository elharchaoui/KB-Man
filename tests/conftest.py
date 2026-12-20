from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kb import KnowledgeBase
from kb.config import Config

DIM = 16


def _embed(text: str) -> list[float]:
    """Deterministic bag-of-words hash embedding (no network)."""
    vec = [0.0] * DIM
    for word in text.lower().split():
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vec[h % DIM] += 1.0
    return vec if any(vec) else [1.0] + [0.0] * (DIM - 1)


class FakeOpenAI:
    """Minimal stand-in for AsyncOpenAI: embeddings, chat, structured parse."""

    def __init__(self) -> None:
        self.embeddings = SimpleNamespace(create=self._embed)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))
        self.beta = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=self._parse)))

    async def _embed(self, model, input, dimensions):
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=_embed(t)) for i, t in enumerate(input)])

    async def _chat(self, model, messages, temperature=0, **kw):
        text = messages[-1]["content"][-200:]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f"summary: {text}"))])

    async def _parse(self, model, messages, response_format, **kw):
        parsed = response_format(tags=["fake-tag"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(qdrant_path=str(tmp_path / "qdrant"), embedding_dimensions=DIM,
                  similarity_threshold=0.0, max_iterations=1)


@pytest.fixture
async def kb(config: Config) -> KnowledgeBase:
    client = FakeOpenAI()
    k = KnowledgeBase(llm_client=client, embedding_client=client, llm_model="fake", config=config)
    await k.startup()
    yield k
    await k._store._client.close()


SAMPLE_X = {
    "source": "x",
    "exported_at": "2026-12-20T10:00:00Z",
    "posts": [
        {
            "id": "1", "url": "https://twitter.com/alice/status/111?s=20",
            "author_name": "Alice A", "author_handle": "@alice",
            "posted_at": "2026-12-01T09:00:00.000Z",
            "text": "Qdrant hybrid search with sparse vectors is great",
            "links": ["https://qdrant.tech/articles/hybrid"], "media": ["https://pbs.twimg.com/media/a.jpg"],
            "quoted": {"url": "https://x.com/bob/status/99", "author_name": "Bob", "text": "original take"},
        },
        {
            "id": "2", "url": "https://x.com/bob/status/222",
            "author_name": "Bob B", "author_handle": "@bob",
            "posted_at": "2026-06-15T12:00:00.000Z",
            "text": "Sourdough bread needs a long cold proof", "links": [], "media": [],
        },
        {"id": "3", "url": "https://x.com/alice/status/111", "text": "duplicate of first"},
        {"id": "4", "text": "no url"},
    ],
}


@pytest.fixture
def x_export(tmp_path: Path) -> Path:
    p = tmp_path / "kb-x-bookmarks.json"
    p.write_text(json.dumps(SAMPLE_X))
    return p
