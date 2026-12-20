from __future__ import annotations

import pytest

from kb.importers import social
from kb.models import SearchFilters


def test_canonical_url():
    assert social.canonical_url("https://twitter.com/a/status/5?s=20") == "https://x.com/a/status/5"
    assert social.canonical_url("https://x.com/a/status/5/photo/1") == "https://x.com/a/status/5"
    assert social.canonical_url("https://linkedin.com/feed/update/urn:li:activity:7/") == \
        "https://www.linkedin.com/feed/update/urn:li:activity:7"


def test_load_export_dedupes_and_reports(x_export):
    posts, errors = social.load_export(x_export, "x")
    assert [p.url for p in posts] == ["https://x.com/alice/status/111", "https://x.com/bob/status/222"]
    assert len(errors) == 1 and "no url" in errors[0]
    assert posts[0].posted_at == "2026-12-01T09:00:00+00:00"
    assert posts[0].quoted and posts[0].quoted.author_name == "Bob"


def test_load_export_rejects_wrong_source(x_export):
    with pytest.raises(ValueError):
        social.load_export(x_export, "linkedin")


def test_markdown_contains_everything(x_export):
    post = social.load_export(x_export, "x")[0][0]
    md = social.to_markdown(post)
    for part in ("# X post by Alice A (@alice)", "https://x.com/alice/status/111", "2026-12-01",
                 "Qdrant hybrid search", "## Quoted post by Bob", "https://qdrant.tech/articles/hybrid",
                 "https://pbs.twimg.com/media/a.jpg"):
        assert part in md


async def test_import_is_idempotent_and_filterable(kb, x_export):
    posts, _ = social.load_export(x_export, "x")
    r1 = await social.import_posts(kb, posts, "x")
    assert (r1.added, r1.skipped_existing, r1.failed) == (2, 0, [])
    r2 = await social.import_posts(kb, posts, "x")
    assert (r2.added, r2.skipped_existing) == (0, 2)

    # Survives a restart: dedupe uses persisted payloads.
    stats = await kb._store.collection_stats()
    assert stats["summaries"] == 2

    out = await kb.search("hybrid search", filters=SearchFilters(platform="x"))
    assert out.final_results
    assert {r.payload["platform"] for r in out.final_results} == {"x"}

    out = await kb.search("bread", filters=SearchFilters(author="BOB"))
    assert {r.payload["author_handle"] for r in out.final_results} == {"@bob"}

    out = await kb.search("anything", filters=SearchFilters(since="2026-11-01"))
    assert {r.payload["author_handle"] for r in out.final_results} == {"@alice"}

    out = await kb.search("anything", filters=SearchFilters(until="2026-06-15"))
    assert {r.payload["author_handle"] for r in out.final_results} == {"@bob"}

    out = await kb.search("anything", filters=SearchFilters(platform="linkedin"))
    assert out.final_results == []


async def test_existing_sources_after_restart(config, kb, x_export):
    from kb import KnowledgeBase
    from tests.conftest import FakeOpenAI

    posts, _ = social.load_export(x_export, "x")
    await social.import_posts(kb, posts, "x")
    await kb._store._client.close()

    c = FakeOpenAI()
    kb2 = KnowledgeBase(llm_client=c, embedding_client=c, llm_model="fake", config=config)
    await kb2.startup()
    assert {"https://x.com/alice/status/111", "https://x.com/bob/status/222"} <= await kb2.existing_sources()
    await kb2._store._client.close()


async def test_plain_add_still_works(kb):
    res = await kb.add("a short user note about qdrant")
    assert res.type == "text" and res.child_chunks_stored == 1
    out = await kb.search("qdrant note")
    assert any(r.document_id == res.document_id for r in out.final_results)


async def test_import_aborts_on_auth_error(kb, x_export, monkeypatch):
    import httpx
    import openai

    calls = 0

    async def boom(**kw):
        nonlocal calls
        calls += 1
        req = httpx.Request("POST", "https://example.invalid")
        raise openai.AuthenticationError("API key expired.", response=httpx.Response(401, request=req), body=None)

    monkeypatch.setattr(kb, "add_document", boom)
    posts, _ = social.load_export(x_export, "x")
    report = await social.import_posts(kb, posts, "x")
    assert calls == 1 and report.added == 0 and report.aborted and len(report.failed) == 1


async def test_imported_date_filter(kb, x_export):
    posts, _ = social.load_export(x_export, "x")
    await social.import_posts(kb, posts, "x")
    out = await kb.search("anything", filters=SearchFilters(imported_since="2000-01-01"))
    assert len({r.document_id for r in out.final_results}) == 2
    out = await kb.search("anything", filters=SearchFilters(imported_until="2000-01-01"))
    assert out.final_results == []


def test_build_filter_month_range():
    from kb.store.qdrant import build_filter

    f = build_filter(SearchFilters(since="2026-11-01", until="2026-11-30", platform="x"))
    keys = {c.key: c for c in f.must}
    assert keys["platform"].match.value == "x"
    r = keys["posted_at"].range
    assert r.gte.isoformat().startswith("2026-11-01T00:00:00")
    assert r.lte.isoformat().startswith("2026-11-30T23:59:59")
    assert build_filter(SearchFilters()) is None


async def test_server_mode_creates_payload_indexes(config, monkeypatch):
    from types import SimpleNamespace

    import kb.store.qdrant as qstore
    from kb.store.qdrant import PAYLOAD_INDEXES, QdrantStore

    monkeypatch.setattr(qstore, "AsyncQdrantClient", lambda **kw: None)  # no network

    created = []

    class FakeClient:
        async def get_collections(self):
            return SimpleNamespace(collections=[SimpleNamespace(name="parent_summaries"),
                                                SimpleNamespace(name="child_chunks")])

        async def get_collection(self, name):
            return SimpleNamespace(payload_schema={"type": object()})

        async def create_payload_index(self, collection, field_name, field_schema):
            created.append((collection, field_name))

    config.qdrant_url = "http://localhost:6333"
    store = QdrantStore(config)
    store._client = FakeClient()
    await store.setup()
    expected = {(c, f) for c in ("parent_summaries", "child_chunks") for f in PAYLOAD_INDEXES if f != "type"}
    assert set(created) == expected


async def test_threshold_applies_to_dense_similarity(kb, x_export):
    posts, _ = social.load_export(x_export, "x")
    await social.import_posts(kb, posts, "x")
    out = await kb.search("sourdough bread cold proof")
    assert out.final_results
    best = max(out.final_results, key=lambda r: r.similarity)
    assert 0.0 < best.similarity <= 1.0 + 1e-9
    assert best.payload["author_handle"] == "@bob"
    # The RRF score is rank-based; the threshold must not depend on it.
    kb._config.similarity_threshold = best.similarity + 1e-6
    out = await kb.search("sourdough bread cold proof")
    assert all(r.similarity >= kb._config.similarity_threshold for r in out.final_results)
    assert best.document_id not in {r.document_id for r in out.final_results if r.level == "summary"}


def test_default_thresholds_fit_cosine_scale():
    from kb.config import Config

    c = Config()
    assert 0.2 <= c.similarity_threshold <= 0.4 < c.high_confidence_threshold <= 0.9


async def test_failed_document_leaves_nothing_stored(kb, x_export, monkeypatch):
    posts, _ = social.load_export(x_export, "x")
    orig = kb._store.upsert_chunks

    async def broken(points):
        raise ConnectionError("network down")

    monkeypatch.setattr(kb._store, "upsert_chunks", broken)
    report = await social.import_posts(kb, posts, "x")
    assert report.added == 0 and len(report.failed) == 2
    assert (await kb._store.collection_stats())["summaries"] == 0

    calls = 0

    async def flaky_embed(texts):
        nonlocal calls
        calls += 1
        if calls == 2:  # summary embedded, chunk embedding fails
            raise ConnectionError("network down")
        return await type(kb._dense).encode_batch(kb._dense, texts)

    monkeypatch.setattr(kb._store, "upsert_chunks", orig)
    monkeypatch.setattr(kb._dense, "encode_batch", flaky_embed)
    report = await social.import_posts(kb, posts[:1], "x")
    assert report.added == 0
    assert (await kb._store.collection_stats())["summaries"] == 0
