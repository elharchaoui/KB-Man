from __future__ import annotations

import json
from types import SimpleNamespace

from click.testing import CliRunner

from kb.importers import review, social


class ReviewClient:
    """Fake LLM: marks posts mentioning 'bread' obsolete, others keep."""

    def __init__(self, skip_first_call: bool = False) -> None:
        self.calls = 0
        self.skip_first_call = skip_first_call
        self.beta = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=self._parse)))

    async def _parse(self, model, messages, response_format, **kw):
        self.calls += 1
        user = messages[-1]["content"]
        posts = user.split("<post id=")[1:]
        items = []
        for chunk in posts:
            i = int(chunk.split(">", 1)[0])
            stale = "bread" in chunk.lower()
            items.append({"id": i, "verdict": "obsolete" if stale else "keep",
                          "category": "dated-news-event" if stale else "made-up-category",
                          "reason": "test"})
        if self.skip_first_call and self.calls == 1:
            items = items[:-1]  # malformed: missing an id -> retried
        parsed = response_format(items=items)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])


async def test_review_posts_and_outputs(x_export, tmp_path, monkeypatch):
    monkeypatch.setattr(review.asyncio, "sleep", _nosleep)
    posts, _ = social.load_export(x_export, "x")
    client = ReviewClient(skip_first_call=True)
    items, failures = await review.review_posts(
        posts, client, batch_size=10, stored={"https://x.com/bob/status/222"}, today="2026-12-20")
    assert failures == [] and client.calls == 2           # one retry after the skipped id
    by_url = {i.url: i for i in items}
    assert by_url["https://x.com/bob/status/222"].verdict == "obsolete"
    assert by_url["https://x.com/bob/status/222"].stored is True
    assert by_url["https://x.com/alice/status/111"].category == "other"   # unknown category normalized

    out = tmp_path / "review.json"
    review.save_review(out, items, model="m", source="x", file="f", today="2026-12-20")
    assert review.load_review(out)["https://x.com/bob/status/222"]["verdict"] == "obsolete"

    page = tmp_path / "review.html"
    review.write_html(page, items, title="t", meta="m")
    html = page.read_text()
    assert "const DATA = [" in html and "x.com/bob/status/222" in html and "</script>" in html


async def _nosleep(*a, **k):
    return None


def _review_file(tmp_path, verdicts: dict[str, str]):
    p = tmp_path / "rev.json"
    p.write_text(json.dumps({"verdicts": [
        {"url": u, "verdict": v, "category": "x", "reason": "", "posted_at": None,
         "author": "", "text": "", "stored": False} for u, v in verdicts.items()]}))
    return p


def test_import_skip_verdict_and_delete_reviewed(tmp_path, x_export, config, monkeypatch):
    from kb import KnowledgeBase, cli
    from tests.conftest import FakeOpenAI

    def make_kb(cfg):
        c = FakeOpenAI()
        return KnowledgeBase(llm_client=c, embedding_client=c, llm_model="fake", config=cfg)

    monkeypatch.setattr(cli, "_make_kb", make_kb)
    cfg_path = tmp_path / "config.json"
    config.save(cfg_path)
    rev = _review_file(tmp_path, {"https://x.com/bob/status/222": "obsolete",
                                  "https://x.com/alice/status/111": "keep"})
    r = CliRunner()

    res = r.invoke(cli.cli, ["--config", str(cfg_path), "import", "x", "--file", str(x_export),
                             "--review", str(rev), "--skip-verdict", "obsolete"])
    assert res.exit_code == 0, res.output
    assert "skipping 1 posts" in res.output and "added 1" in res.output

    # Store bob too, then delete by verdict.
    res = r.invoke(cli.cli, ["--config", str(cfg_path), "import", "x", "--file", str(x_export)])
    assert "added 1, already present 1" in res.output, res.output
    res = r.invoke(cli.cli, ["--config", str(cfg_path), "delete-reviewed", "--review", str(rev), "--dry-run"])
    assert "1 are stored" in res.output
    res = r.invoke(cli.cli, ["--config", str(cfg_path), "delete-reviewed", "--review", str(rev), "--yes"])
    assert "deleted 1" in res.output, res.output
    res = r.invoke(cli.cli, ["--config", str(cfg_path), "import", "x", "--file", str(x_export), "--dry-run"])
    assert "new: 1  already in KB: 1" in res.output

    res = r.invoke(cli.cli, ["--config", str(cfg_path), "import", "x", "--file", str(x_export),
                             "--skip-verdict", "obsolete"])
    assert res.exit_code != 0 and "needs --review" in res.output
