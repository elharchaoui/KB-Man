"""Import saved social posts (X bookmarks, LinkedIn saved posts) into the KB.

The browser side (kb/importers/js/*.js) exports a JSON file:

    {"source": "x", "exported_at": "...", "posts": [ {post}, ... ]}

Each post has: url (unique key), author_name, author_handle, posted_at,
text, links, media, saved_at (may be null), optional quoted {post}.

This module validates those records, renders each one as Markdown, and
stores it through KnowledgeBase.add_document(), skipping URLs already in
the KB.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal
from urllib.parse import urlsplit, urlunsplit

if TYPE_CHECKING:
    from kb import KnowledgeBase

Platform = Literal["x", "linkedin"]
PLATFORMS: tuple[str, ...] = ("x", "linkedin")
JS_DIR = Path(__file__).parent / "js"
COLLECTORS = {"x": JS_DIR / "x_bookmarks.js", "linkedin": JS_DIR / "linkedin_saved.js"}
START_URLS = {
    "x": "https://x.com/i/bookmarks",
    "linkedin": "https://www.linkedin.com/my-items/saved-posts/",
}


@dataclass
class SocialPost:
    platform: Platform
    url: str
    text: str
    author_name: str = ""
    author_handle: str = ""
    posted_at: str | None = None      # ISO-8601 UTC
    saved_at: str | None = None       # ISO-8601 UTC, if the site exposes it
    links: list[str] = field(default_factory=list)
    media: list[str] = field(default_factory=list)
    quoted: "SocialPost | None" = None

    @property
    def title(self) -> str:
        who = self.author_name or self.author_handle or self.platform
        first = re.sub(r"\s+", " ", self.text).strip()
        snippet = (first[:70] + "…") if len(first) > 70 else first
        label = "X post" if self.platform == "x" else "LinkedIn post"
        return f"{label} by {who}: {snippet}" if snippet else f"{label} by {who}"


def canonical_url(url: str) -> str:
    """Normalize a post URL so the same post always maps to one key."""
    parts = urlsplit(url.strip())
    host = parts.netloc.lower()
    if host in ("twitter.com", "www.twitter.com", "mobile.twitter.com", "www.x.com"):
        host = "x.com"
    if host == "linkedin.com":
        host = "www.linkedin.com"
    path = parts.path.rstrip("/") or "/"
    if host == "x.com":
        m = re.match(r"^/[^/]+/status/(\d+)", path)
        if m:
            # Handle may change; the status id never does.
            handle = path.split("/")[1]
            path = f"/{handle}/status/{m.group(1)}"
    return urlunsplit(("https", host, path, "", ""))


def _iso(value: str | None) -> str | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _post_from_dict(d: dict, platform: Platform) -> SocialPost:
    url = d.get("url")
    if not url:
        raise ValueError("post has no url")
    text = (d.get("text") or "").strip()
    quoted = d.get("quoted")
    return SocialPost(
        platform=platform,
        url=canonical_url(url),
        text=text,
        author_name=(d.get("author_name") or "").strip(),
        author_handle=(d.get("author_handle") or "").strip(),
        posted_at=_iso(d.get("posted_at")),
        saved_at=_iso(d.get("saved_at")),
        links=list(dict.fromkeys(l for l in d.get("links") or [] if l)),
        media=list(dict.fromkeys(m for m in d.get("media") or [] if m)),
        quoted=_post_from_dict(quoted, platform) if isinstance(quoted, dict) and quoted.get("url") else None,
    )


def load_export(path: str | Path, platform: Platform) -> tuple[list[SocialPost], list[str]]:
    """Parse an export file. Returns (posts, errors). Duplicate URLs collapse to one."""
    data = json.loads(Path(path).read_text())
    file_source = data.get("source") if isinstance(data, dict) else None
    if file_source and file_source != platform:
        raise ValueError(f"export file is for {file_source!r}, not {platform!r}")
    raw = data["posts"] if isinstance(data, dict) else data
    posts: dict[str, SocialPost] = {}
    errors: list[str] = []
    for i, d in enumerate(raw):
        try:
            p = _post_from_dict(d, platform)
        except (ValueError, TypeError, AttributeError) as e:
            errors.append(f"#{i}: {e}")
            continue
        if not p.text and not p.media and not p.links:
            errors.append(f"#{i} {p.url}: empty post")
            continue
        posts.setdefault(p.url, p)
    return list(posts.values()), errors


def to_markdown(post: SocialPost) -> str:
    label = "X" if post.platform == "x" else "LinkedIn"
    who = " ".join(x for x in (post.author_name, f"({post.author_handle})" if post.author_handle else "") if x)
    lines = [f"# {label} post by {who or 'unknown'}", ""]
    meta = [f"- **Post:** {post.url}"]
    if post.posted_at:
        meta.append(f"- **Posted:** {post.posted_at[:10]}")
    if post.saved_at:
        meta.append(f"- **Saved:** {post.saved_at[:10]}")
    lines += meta + ["", post.text or "_(no text)_", ""]
    if post.quoted:
        q = post.quoted
        qwho = q.author_name or q.author_handle
        lines += [f"## Quoted post by {qwho}", "", f"<{q.url}>", ""]
        lines += ["> " + l if l else ">" for l in (q.text or "").splitlines()] + [""]
    if post.links:
        lines += ["## Links", ""] + [f"- <{l}>" for l in post.links] + [""]
    media = post.media + (post.quoted.media if post.quoted else [])
    if media:
        lines += ["## Media", ""] + [f"- <{m}>" for m in media] + [""]
    return "\n".join(lines).strip() + "\n"


def to_metadata(post: SocialPost, imported_at: str) -> dict:
    return {
        "platform": post.platform,
        "author": post.author_name,
        "author_handle": post.author_handle,
        "author_search": f"{post.author_name} {post.author_handle}".lower().strip(),
        "posted_at": post.posted_at,
        "saved_at": post.saved_at,
        "imported_at": imported_at,
        "links": post.links,
        "media": post.media,
    }


@dataclass
class ImportReport:
    platform: str
    total: int = 0
    added: int = 0
    skipped_existing: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)   # (url, error)
    parse_errors: list[str] = field(default_factory=list)
    aborted: str | None = None     # set when a fatal (auth/quota) error stopped the run


def _is_fatal(e: Exception) -> bool:
    """Errors that will repeat for every post: auth, permission, out of credit."""
    try:
        import openai
    except ImportError:  # pragma: no cover
        return False
    if isinstance(e, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return True
    return isinstance(e, openai.APIStatusError) and e.status_code == 402


async def import_posts(
    kb: "KnowledgeBase",
    posts: list[SocialPost],
    platform: Platform,
    tags: list[str] | None = None,
    on_progress: Callable[[int, SocialPost, str], None] | None = None,
) -> ImportReport:
    """Store posts not yet in the KB. Dedupes on canonical post URL."""
    report = ImportReport(platform=platform, total=len(posts))
    existing = await kb.existing_sources()
    imported_at = datetime.now(timezone.utc).isoformat()
    base_tags = [platform, f"{platform}-saved"] + list(tags or [])
    for i, post in enumerate(posts):
        if post.url in existing:
            report.skipped_existing += 1
            status = "skip"
        else:
            try:
                await kb.add_document(
                    markdown=to_markdown(post),
                    title=post.title,
                    source=post.url,
                    doc_type="post",
                    tags=base_tags,
                    metadata=to_metadata(post, imported_at),
                )
                existing.add(post.url)
                report.added += 1
                status = "added"
            except Exception as e:
                report.failed.append((post.url, f"{type(e).__name__}: {e}"))
                if _is_fatal(e):
                    # Bad/expired key or no credit: every later post would fail too.
                    report.aborted = f"{type(e).__name__}: {e}"
                    if on_progress:
                        on_progress(i, post, "failed")
                    break
                status = "failed"  # keep going; report at the end
        if on_progress:
            on_progress(i, post, status)
    return report
