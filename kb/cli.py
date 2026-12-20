from __future__ import annotations

import asyncio
import os
import sys
from functools import wraps
from pathlib import Path

import click
from openai import AsyncOpenAI

from kb import KnowledgeBase
from kb.config import Config
from kb.injection import injector
from kb.models import SearchFilters


def _load_dotenv() -> None:
    """Load .env from cwd or any parent directory (walk up to fs root)."""
    current = Path.cwd()
    for directory in [current, *current.parents]:
        env_file = directory / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))
            break


_load_dotenv()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def async_command(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        return asyncio.run(f(*args, **kwargs))
    return wrapper


def _make_kb(config: Config) -> KnowledgeBase:
    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    llm_model = os.environ.get("KB_LLM_MODEL", "openai/gpt-4o-mini")

    if not api_key:
        click.echo(
            "Error: set OPENROUTER_API_KEY (or OPENAI_API_KEY) environment variable.",
            err=True,
        )
        sys.exit(1)

    llm_client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    embedding_client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    return KnowledgeBase(
        llm_client=llm_client,
        embedding_client=embedding_client,
        llm_model=llm_model,
        config=config,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.group()
@click.option(
    "--config",
    "config_path",
    default=None,
    help="Path to config.json (default: ~/.kb/config.json)",
)
@click.pass_context
def cli(ctx: click.Context, config_path: str | None) -> None:
    """KB-Man — personal knowledge base."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = Config.load(config_path)


@cli.command()
@click.argument("input")
@click.option("--tags", "-t", multiple=True, help="Tags (repeatable: -t ai -t rag)")
@click.pass_context
@async_command
async def add(ctx: click.Context, input: str, tags: tuple[str, ...]) -> None:
    """Add a URL, text note, or code snippet to the KB."""
    config: Config = ctx.obj["config"]
    kb = _make_kb(config)
    await kb.startup()

    click.echo(f"Ingesting: {input[:80]}{'...' if len(input) > 80 else ''}")
    with click.progressbar(length=4, label="Processing") as bar:
        # We can't hook into internals, so just show a spinner
        bar.update(1)
        result = await kb.add(input, list(tags))
        bar.update(3)

    click.echo(f"\n✓ Stored: {result.title!r} [{result.type}]")
    click.echo(f"  document_id : {result.document_id}")
    click.echo(f"  chunks      : {result.child_chunks_stored}")
    if result.auto_tags:
        click.echo(f"  auto-tags   : {', '.join(result.auto_tags)}")
    if list(tags):
        click.echo(f"  user-tags   : {', '.join(tags)}")


@cli.command()
@click.argument("query")
@click.option("--k", default=5, show_default=True, help="Number of results")
@click.option("--raw", is_flag=True, help="Print raw injection context instead of formatted output")
@click.option("--source", "platform", type=click.Choice(["x", "linkedin"]), help="Only imported posts from this site")
@click.option("--author", help="Only posts whose author name or handle contains this text")
@click.option("--type", "doc_type", type=click.Choice(["url", "text", "code", "post"]), help="Only this document type")
@click.option("--since", help="Only posts published on/after this date (YYYY-MM-DD)")
@click.option("--until", help="Only posts published on/before this date (YYYY-MM-DD)")
@click.option("--imported-since", help="Only posts imported on/after this date (YYYY-MM-DD)")
@click.option("--imported-until", help="Only posts imported on/before this date (YYYY-MM-DD)")
@click.pass_context
@async_command
async def search(
    ctx: click.Context, query: str, k: int, raw: bool,
    platform: str | None, author: str | None, doc_type: str | None,
    since: str | None, until: str | None,
    imported_since: str | None, imported_until: str | None,
) -> None:
    """Search the knowledge base."""
    config: Config = ctx.obj["config"]
    kb = _make_kb(config)
    await kb.startup()

    filters = SearchFilters(
        platform=platform, author=author, type=doc_type, since=since, until=until,
        imported_since=imported_since, imported_until=imported_until,
    )
    click.echo(f"Searching: {query!r}\n")
    output = await kb.search(query, k=k, filters=None if filters.is_empty() else filters)

    if not output.final_results:
        click.echo("No results above threshold.")
        return

    if raw:
        context = injector.build(output, config)
        click.echo(context or "No results.")
        return

    # Formatted output
    click.echo(f"{'─' * 60}")
    click.echo(f"Iterations: {len(output.iterations)}")
    for rec in output.iterations:
        status = click.style("converged", fg="green") if rec.converged else click.style(f"ratio={rec.convergence_ratio:.0%}", fg="yellow")
        click.echo(f"  [{rec.iteration}] {rec.query!r} → {status}")
    click.echo(f"{'─' * 60}\n")

    titles = {d.document_id: d.title for d in kb.list()}
    for i, r in enumerate(output.final_results, 1):
        title = r.payload.get("title") or titles.get(r.document_id, "untitled")
        source = r.payload.get("source", "user")
        level_color = "cyan" if r.level == "summary" else "blue"
        click.echo(
            f"{i}. {click.style(title, bold=True)} "
            f"[{click.style(r.level, fg=level_color)}] "
            f"similarity={r.similarity:.2f} rrf={r.score:.3f}"
        )
        click.echo(f"   source: {source}")
        if r.payload.get("platform"):
            who = r.payload.get("author") or r.payload.get("author_handle") or "?"
            when = (r.payload.get("posted_at") or "")[:10] or "?"
            click.echo(f"   post  : {r.payload['platform']} · {who} {r.payload.get('author_handle', '')} · {when}")
        click.echo(f"   doc_id: {r.document_id}")
        if r.level == "chunk" and r.payload.get("chunk_header"):
            click.echo(f"   section: {r.payload['chunk_header']}")
        click.echo()
        # Print a preview of the text
        preview = r.text[:300].replace("\n", " ")
        if len(r.text) > 300:
            preview += "..."
        click.echo(f"   {preview}")
        click.echo()


@cli.command("list")
@click.pass_context
@async_command
async def list_docs(ctx: click.Context) -> None:
    """List all documents in the KB."""
    config: Config = ctx.obj["config"]
    kb = _make_kb(config)
    await kb.startup()

    docs = kb.list()
    if not docs:
        click.echo("Knowledge base is empty.")
        return

    click.echo(f"{'─' * 60}")
    click.echo(f"{'ID':<36}  {'TYPE':<6}  {'ADDED':<12}  TITLE")
    click.echo(f"{'─' * 60}")
    for d in docs:
        tags_str = f"  [{', '.join(d.tags)}]" if d.tags else ""
        click.echo(
            f"{d.document_id}  {d.type:<6}  {str(d.added_at.date()):<12}  "
            f"{d.title}{tags_str}"
        )


@cli.command()
@click.argument("document_id")
@click.confirmation_option(prompt="Delete this document and all its chunks?")
@click.pass_context
@async_command
async def delete(ctx: click.Context, document_id: str) -> None:
    """Delete a document by its document_id."""
    config: Config = ctx.obj["config"]
    kb = _make_kb(config)
    await kb.startup()

    result = await kb.delete(document_id)
    click.echo(
        f"Deleted: {result.deleted_summaries} summary, "
        f"{result.deleted_chunks} chunks (doc_id: {result.document_id})"
    )


@cli.command()
@click.pass_context
@async_command
async def stats(ctx: click.Context) -> None:
    """Show KB storage stats."""
    config: Config = ctx.obj["config"]
    kb = _make_kb(config)
    await kb.startup()

    s = await kb._store.collection_stats()
    click.echo(f"Summaries : {s['summaries']}")
    click.echo(f"Chunks    : {s['chunks']}")
    click.echo(f"Store     : {Path(config.qdrant_path).expanduser()}")


# ---------------------------------------------------------------------------
# Import saved social posts
# ---------------------------------------------------------------------------

@cli.group("import")
def import_group() -> None:
    """Import saved posts (X bookmarks, LinkedIn saved posts).

    \b
    1. Open the saved list in your signed-in browser:
         X:        https://x.com/i/bookmarks
         LinkedIn: https://www.linkedin.com/my-items/saved-posts/
    2. Run the collector script in that tab (DevTools console):
         kb import script x | wl-copy      (or: linkedin)
       It scrolls slowly to the end and saves kb-<site>-*.json.
    3. Ingest the file (re-running only adds new posts):
         kb import x --file ~/Downloads/kb-x-bookmarks.json
    """


def _import_command(platform: str):
    @click.option("--file", "file_path", required=True, type=click.Path(exists=True, dir_okay=False),
                  help="JSON export written by the collector script")
    @click.option("--tags", "-t", multiple=True, help="Extra tags for every imported post")
    @click.option("--dry-run", is_flag=True, help="Parse and dedupe only; store nothing")
    @click.option("--review", "review_path", type=click.Path(exists=True, dir_okay=False),
                  help="Verdict file from `kb review-obsolete`")
    @click.option("--skip-verdict", multiple=True, type=click.Choice(["obsolete", "unsure", "keep"]),
                  help="Skip posts with this verdict (repeatable; needs --review)")
    @click.pass_context
    @async_command
    async def command(ctx: click.Context, file_path: str, tags: tuple[str, ...], dry_run: bool,
                      review_path: str | None, skip_verdict: tuple[str, ...]) -> None:
        from kb.importers import social

        posts, errors = social.load_export(file_path, platform)  # type: ignore[arg-type]
        click.echo(f"{len(posts)} {platform} posts in {file_path}"
                   + (f" ({len(errors)} unreadable)" if errors else ""))
        for e in errors:
            click.echo(f"  ! {e}", err=True)
        if skip_verdict:
            if not review_path:
                raise click.UsageError("--skip-verdict needs --review <verdict file>")
            from kb.importers import review

            verdicts = review.load_review(review_path)
            before = len(posts)
            posts = [p for p in posts if verdicts.get(p.url, {}).get("verdict") not in skip_verdict]
            unreviewed = sum(1 for p in posts if p.url not in verdicts)
            click.echo(f"skipping {before - len(posts)} posts with verdict {', '.join(skip_verdict)}"
                       + (f"; {unreviewed} not in the review file (kept)" if unreviewed else ""))

        config: Config = ctx.obj["config"]
        kb = _make_kb(config)
        await kb.startup()

        if dry_run:
            existing = await kb.existing_sources()
            new = [p for p in posts if p.url not in existing]
            click.echo(f"new: {len(new)}  already in KB: {len(posts) - len(new)}")
            return

        def progress(i: int, post, status: str) -> None:
            mark = {"added": "+", "skip": "=", "failed": "!"}[status]
            click.echo(f"  [{i + 1}/{len(posts)}] {mark} {post.url}")

        report = await social.import_posts(kb, posts, platform, list(tags), on_progress=progress)  # type: ignore[arg-type]
        click.echo(
            f"\n✓ {platform}: added {report.added}, already present {report.skipped_existing}, "
            f"failed {len(report.failed)}"
        )
        for url, err in report.failed:
            click.echo(f"  ! {url}: {err}", err=True)
        if report.aborted:
            click.echo(f"Stopped early (fatal API error): {report.aborted}\n"
                       "Fix the API key / credit and re-run; stored posts are skipped.", err=True)
        if report.failed:
            sys.exit(2)

    command.__doc__ = f"Import a {platform} export file into the KB (dedupes on post URL)."
    return command


import_group.command("x")(_import_command("x"))
import_group.command("linkedin")(_import_command("linkedin"))


@import_group.command("script")
@click.argument("site", type=click.Choice(["x", "linkedin"]))
def import_script(site: str) -> None:
    """Print the browser collector script for SITE (run it in the saved-posts tab)."""
    from kb.importers import social

    click.echo(f"// Open {social.START_URLS[site]} first.", err=True)
    click.echo(social.COLLECTORS[site].read_text())


# ---------------------------------------------------------------------------
# Review saved posts for obsolete content
# ---------------------------------------------------------------------------

@cli.command("review-obsolete")
@click.option("--source", "platform", required=True, type=click.Choice(["x", "linkedin"]))
@click.option("--file", "file_path", required=True, type=click.Path(exists=True, dir_okay=False),
              help="Export JSON from the collector")
@click.option("--out", "out_path", required=True, type=click.Path(dir_okay=False),
              help="Where to write verdicts (JSON)")
@click.option("--html", "html_path", type=click.Path(dir_okay=False), help="Also write a review page")
@click.option("--model", default=None, help="OpenRouter model (default: $KB_REVIEW_MODEL or anthropic/claude-haiku-5.5)")
@click.option("--batch-size", default=20, show_default=True)
@click.option("--limit", type=int, default=None, help="Only the first N posts (for a trial run)")
@click.option("--today", default=None, help="Reference date (default: today)")
@click.pass_context
@async_command
async def review_obsolete(ctx: click.Context, platform: str, file_path: str, out_path: str,
                          html_path: str | None, model: str | None, batch_size: int,
                          limit: int | None, today: str | None) -> None:
    """Classify saved posts as keep / obsolete / unsure with an LLM. Changes nothing in the KB."""
    from collections import Counter
    from datetime import date

    from kb.importers import review, social

    posts, errors = social.load_export(file_path, platform)  # type: ignore[arg-type]
    if limit:
        posts = posts[:limit]
    model = model or os.environ.get("KB_REVIEW_MODEL") or review.DEFAULT_MODEL
    today = today or date.today().isoformat()
    click.echo(f"Reviewing {len(posts)} {platform} posts with {model} (today={today})"
               + (f"; {len(errors)} empty/unreadable skipped" if errors else ""))

    config: Config = ctx.obj["config"]
    kb = _make_kb(config)
    await kb.startup()
    stored = await kb.existing_sources()

    items, failures = await review.review_posts(
        posts, kb._llm, model=model, batch_size=batch_size, stored=stored, today=today,
        on_batch=lambda d, n: click.echo(f"  batch {d}/{n}"),
    )
    review.save_review(out_path, items, model=model, source=platform, file=file_path, today=today)
    counts = Counter(i.verdict for i in items)
    click.echo(f"\n✓ {len(items)} reviewed → {out_path}")
    click.echo("  " + "  ".join(f"{k}: {counts.get(k, 0)}" for k in ("keep", "obsolete", "unsure")))
    for c, n in Counter(i.category for i in items).most_common():
        click.echo(f"    {c:<20} {n}")
    if failures:
        click.echo(f"  ! {len(failures)} posts not classified: {failures[0][1]}", err=True)
    if html_path:
        review.write_html(
            html_path, items, title=f"{platform} saved posts — obsolete review",
            meta=f"{len(items)} posts · model {model} · reference date {today} · source {file_path}",
        )
        click.echo(f"  review page → {html_path}")


@cli.command("delete-reviewed")
@click.option("--review", "review_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--verdict", "verdicts", multiple=True, default=["obsolete"], show_default=True,
              type=click.Choice(["obsolete", "unsure", "keep"]))
@click.option("--dry-run", is_flag=True, help="List what would be deleted")
@click.option("--yes", is_flag=True, help="Do not ask for confirmation")
@click.pass_context
@async_command
async def delete_reviewed(ctx: click.Context, review_path: str, verdicts: tuple[str, ...],
                          dry_run: bool, yes: bool) -> None:
    """Delete stored posts whose review verdict matches (default: obsolete)."""
    from kb.importers import review

    targets = {u for u, v in review.load_review(review_path).items() if v["verdict"] in verdicts}
    config: Config = ctx.obj["config"]
    kb = _make_kb(config)
    await kb.startup()
    docs = [d for d in kb.list() if d.source in targets]
    click.echo(f"{len(targets)} posts marked {', '.join(verdicts)}; {len(docs)} are stored in the KB.")
    if dry_run or not docs:
        for d in docs[:20]:
            click.echo(f"  - {d.document_id}  {d.title[:80]}")
        return
    if not yes:
        click.confirm(f"Delete these {len(docs)} documents and their chunks?", abort=True)
    for d in docs:
        await kb.delete(d.document_id)
    click.echo(f"✓ deleted {len(docs)} documents")
