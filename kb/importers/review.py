"""Classify saved posts as keep / obsolete / unsure with an LLM.

Obsolete = the post's main value was time-bound and is now stale (superseded
model/tool launches, version-specific how-tos for dead versions, past events,
expired offers, old leaderboards). Keep = ideas, techniques, papers, lessons,
tutorials that still apply. When in doubt: unsure.

Output (JSON): {"reviewed_at", "today", "model", "source", "file",
"verdicts": [{url, verdict, category, reason, posted_at, author, text,
stored}]} — consumed by `kb import --review/--skip-verdict` and
`kb delete-reviewed`.
"""
from __future__ import annotations

import asyncio
import html
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Literal

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from kb.importers.social import SocialPost

Verdict = Literal["keep", "obsolete", "unsure"]
CATEGORIES = [
    "superseded-release",      # model/tool/product launch since replaced
    "deprecated-version",      # how-to tied to a dead API/version
    "dated-news-event",        # news, past event, conference recap
    "benchmark-snapshot",      # leaderboard / benchmark numbers at a point in time
    "hiring-job",
    "promo-webinar",           # course promo, webinar, giveaway, expired offer
    "concept-technique",       # timeless idea, method, pattern
    "paper-research",
    "tutorial-resource",       # guide, repo, course, cheat sheet still usable
    "opinion-career",          # opinion, career advice, lessons
    "other",
]
DEFAULT_MODEL = "anthropic/claude-haiku-5.5"

_SYSTEM = """\
You triage saved social-media posts for a personal knowledge base about AI/tech.
Today is {today}. For each post decide if it is still worth keeping.

- obsolete: its main value was time-bound and is now stale. Examples: launch of a
  model/tool/version that has since been superseded; how-to tied to a deprecated
  API or dead version; past event, webinar, conference or deadline; expired offer
  or giveaway; job post; benchmark/leaderboard snapshot that is out of date.
- keep: ideas, techniques, research papers, lessons, tutorials and resources that
  still apply even if the post is old; opinions with lasting insight.
- unsure: you cannot tell, or it mixes lasting and stale content. When in doubt,
  answer unsure, never obsolete.

Judge whether the post is stale TODAY, not whether it might become stale
later: everything ages, so "may be superseded someday" is not a reason for
unsure. A release, tool or product from the last ~6 months is current: keep
it if it is useful. A model release from a year or more ago is usually
superseded. Use unsure only when the post is genuinely ambiguous today (for
example a mix of lasting and stale content, or you cannot tell what it is).
category must be one of: {categories}.
reason: one short line naming the specific thing (e.g. "announces Llama 3 (Apr
2024); superseded by newer models"). Return one item per post, same ids."""


class _Item(BaseModel):
    id: int
    verdict: Verdict
    category: str
    reason: str = Field(max_length=300)


class _Batch(BaseModel):
    items: list[_Item]


@dataclass
class ReviewItem:
    url: str
    verdict: str
    category: str
    reason: str
    posted_at: str | None
    author: str
    text: str
    stored: bool = False


def _prompt_for(posts: list[SocialPost]) -> str:
    blocks = []
    for i, p in enumerate(posts):
        text = re.sub(r"\s+", " ", p.text).strip()[:1500]
        if p.quoted:
            quoted = re.sub(r"\s+", " ", p.quoted.text)[:300]
            text += f" [quoting {p.quoted.author_name}: {quoted}]"
        if not text and (p.links or p.media):
            text = "(no text; links: " + ", ".join(p.links[:3]) + ")"
        blocks.append(
            f"<post id={i}>\nauthor: {p.author_name}\ndate: {(p.posted_at or 'unknown')[:10]}\n"
            f"text: {text}\n</post>"
        )
    return "\n\n".join(blocks)


async def _classify_batch(
    posts: list[SocialPost], client: AsyncOpenAI, model: str, today: str, retries: int = 3,
) -> list[_Item]:
    system = _SYSTEM.format(today=today, categories=", ".join(CATEGORIES))
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = await client.beta.chat.completions.parse(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": _prompt_for(posts)}],
                response_format=_Batch,
                temperature=0,
            )
            items = resp.choices[0].message.parsed.items
            by_id = {it.id: it for it in items if 0 <= it.id < len(posts)}
            if len(by_id) < len(posts):
                missing = [i for i in range(len(posts)) if i not in by_id]
                raise ValueError(f"model skipped ids {missing}")
            return [by_id[i] for i in range(len(posts))]
        except Exception as e:  # retry on transient / malformed output
            last = e
            await asyncio.sleep(2 * (attempt + 1))
    raise RuntimeError(f"batch failed after {retries} tries: {last}")


async def review_posts(
    posts: list[SocialPost],
    client: AsyncOpenAI,
    model: str = DEFAULT_MODEL,
    batch_size: int = 20,
    concurrency: int = 4,
    stored: set[str] | None = None,
    today: str | None = None,
    on_batch: Callable[[int, int], None] | None = None,
) -> tuple[list[ReviewItem], list[tuple[str, str]]]:
    """Classify posts. Returns (items, failures[(url, error)])."""
    today = today or date.today().isoformat()
    stored = stored or set()
    batches = [posts[i:i + batch_size] for i in range(0, len(posts), batch_size)]
    sem = asyncio.Semaphore(concurrency)
    results: list[list[ReviewItem]] = [[] for _ in batches]
    failures: list[tuple[str, str]] = []
    done = 0

    async def run(idx: int, batch: list[SocialPost]) -> None:
        nonlocal done
        async with sem:
            try:
                items = await _classify_batch(batch, client, model, today)
            except Exception as e:
                failures.extend((p.url, str(e)) for p in batch)
                items = None
        if items:
            results[idx] = [
                ReviewItem(
                    url=p.url, verdict=it.verdict,
                    category=it.category if it.category in CATEGORIES else "other",
                    reason=it.reason.strip(), posted_at=p.posted_at,
                    author=p.author_name or p.author_handle, text=p.text,
                    stored=p.url in stored,
                )
                for p, it in zip(batch, items)
            ]
        done += 1
        if on_batch:
            on_batch(done, len(batches))

    await asyncio.gather(*(run(i, b) for i, b in enumerate(batches)))
    return [it for r in results for it in r], failures


def save_review(path: str | Path, items: list[ReviewItem], *, model: str, source: str,
                file: str, today: str) -> None:
    data = {
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "today": today, "model": model, "source": source, "file": file,
        "counts": dict(Counter(i.verdict for i in items)),
        "verdicts": [asdict(i) for i in items],
    }
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1))


def load_review(path: str | Path) -> dict[str, dict]:
    """Map post URL -> verdict record."""
    data = json.loads(Path(path).read_text())
    return {v["url"]: v for v in data["verdicts"]}


# ---------------------------------------------------------------------------
# HTML review page
# ---------------------------------------------------------------------------

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>__TITLE__</title>
<style>
 body{font:14px/1.45 system-ui,sans-serif;margin:0;color:#1d1d1f;background:#fafafa}
 header{padding:16px 24px;background:#fff;border-bottom:1px solid #ddd;position:sticky;top:0;z-index:2}
 h1{font-size:18px;margin:0 0 8px}
 .cards{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}
 .card{padding:6px 10px;border-radius:8px;background:#f1f1f4;cursor:pointer;user-select:none;border:2px solid transparent}
 .card.on{border-color:#333}
 .card b{font-size:16px;margin-right:4px}
 .keep{background:#e3f4e6}.obsolete{background:#fbe3e3}.unsure{background:#fff3d6}
 .controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
 input,select{font:inherit;padding:4px 6px}
 table{border-collapse:collapse;width:100%;background:#fff}
 th,td{padding:6px 8px;border-bottom:1px solid #eee;vertical-align:top;text-align:left}
 th{position:sticky;top:var(--hh,150px);background:#f7f7f7;cursor:pointer;z-index:1}
 td.txt{max-width:520px;color:#333}
 td.reason{max-width:320px;color:#555}
 .pill{display:inline-block;padding:1px 7px;border-radius:10px;font-size:12px}
 .muted{color:#888}
</style></head><body>
<header>
 <h1>__TITLE__</h1>
 <div class="muted">__META__</div>
 <div class="cards" id="verdicts"></div>
 <div class="cards" id="cats"></div>
 <div class="controls">
  <input id="q" placeholder="Search text, author, reason…" size="34">
  <select id="stored"><option value="">stored: any</option><option value="yes">stored: yes</option><option value="no">stored: no</option></select>
  <label>from <input id="from" type="date"></label>
  <label>to <input id="to" type="date"></label>
  <span id="count" class="muted"></span>
 </div>
</header>
<table><thead><tr>
 <th data-k="verdict">Verdict</th><th data-k="category">Category</th><th data-k="posted_at">Date</th>
 <th data-k="author">Author</th><th>Post (first 200 chars)</th><th>Reason</th><th data-k="stored">Stored</th><th>Link</th>
</tr></thead><tbody id="rows"></tbody></table>
<script>
const DATA = __DATA__;
const st = {verdicts:new Set(), cats:new Set(), sort:"posted_at", dir:-1};
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function counts(key){const m={};DATA.forEach(d=>m[d[key]]=(m[d[key]]||0)+1);return Object.entries(m).sort((a,b)=>b[1]-a[1]);}
function cards(el,key,set,cls){
  el.innerHTML="";
  counts(key).forEach(([k,n])=>{const c=document.createElement("span");
    c.className="card "+(cls?k:"")+(set.has(k)?" on":"");c.innerHTML="<b>"+n+"</b>"+esc(k);
    c.onclick=()=>{set.has(k)?set.delete(k):set.add(k);render();};el.appendChild(c);});
}
function render(){
  cards(document.getElementById("verdicts"),"verdict",st.verdicts,true);
  cards(document.getElementById("cats"),"category",st.cats,false);
  const q=document.getElementById("q").value.toLowerCase(), sv=document.getElementById("stored").value;
  const f=document.getElementById("from").value, t=document.getElementById("to").value;
  let rows=DATA.filter(d=>(!st.verdicts.size||st.verdicts.has(d.verdict))&&(!st.cats.size||st.cats.has(d.category))
    &&(!sv||(sv==="yes")===d.stored)&&(!f||(d.posted_at||"")>=f)&&(!t||(d.posted_at||"").slice(0,10)<=t)
    &&(!q||(d.text+" "+d.author+" "+d.reason).toLowerCase().includes(q)));
  rows.sort((a,b)=>(String(a[st.sort])>String(b[st.sort])?1:-1)*st.dir);
  document.getElementById("count").textContent=rows.length+" of "+DATA.length+" posts";
  document.getElementById("rows").innerHTML=rows.map(d=>"<tr><td><span class='pill "+d.verdict+"'>"+d.verdict+"</span></td><td>"+esc(d.category)+
    "</td><td>"+esc((d.posted_at||"").slice(0,10))+"</td><td>"+esc(d.author)+"</td><td class='txt'>"+esc((d.text||"").slice(0,200))+
    "</td><td class='reason'>"+esc(d.reason)+"</td><td>"+(d.stored?"yes":"no")+"</td><td><a href='"+esc(d.url)+"' target='_blank' rel='noopener'>open</a></td></tr>").join("");
  document.documentElement.style.setProperty("--hh",document.querySelector("header").offsetHeight+"px");
}
document.querySelectorAll("th[data-k]").forEach(th=>th.onclick=()=>{const k=th.dataset.k;st.dir=st.sort===k?-st.dir:1;st.sort=k;render();});
["q","stored","from","to"].forEach(id=>document.getElementById(id).oninput=render);
render();
</script></body></html>
"""


def write_html(path: str | Path, items: list[ReviewItem], *, title: str, meta: str) -> None:
    data = json.dumps([asdict(i) for i in items], ensure_ascii=False).replace("</", "<\\/")
    page = (_PAGE.replace("__TITLE__", html.escape(title)).replace("__META__", html.escape(meta))
            .replace("__DATA__", data))
    Path(path).write_text(page)
