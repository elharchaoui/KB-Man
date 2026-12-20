// KB-Man collector for LinkedIn saved posts.
//
// Run in a signed-in tab on https://www.linkedin.com/my-items/saved-posts/
// (paste into DevTools, or inject with a browser-automation tool). It scrolls
// slowly, clicks "Show more results" until the list ends, expands truncated
// posts ("…see more"), then saves `kb-linkedin-saved.json` via a browser
// download. Import it with:  kb import linkedin --file kb-linkedin-saved.json
//
// Post date: LinkedIn activity ids embed the creation time (top 41 bits =
// Unix ms), so posted_at is exact even though the page shows "2w".
//
// Progress: window.__kbImport.status / .count / .done
// Stop early: window.__kbImport.stop = true
(() => {
  if (window.__kbImport && !window.__kbImport.done) return "already running";

  const prev = window.__kbImport;
  const S = (window.__kbImport = {
    source: "linkedin", status: "starting", count: prev?.posts?.size || 0, done: false,
    posts: prev?.posts || new Map(), order: prev?.order || [], error: null,
  });
  // Sleep via a Worker: page timers in a hidden/occluded tab are throttled
  // to ~1/min, which stalls the run. Falls back to setTimeout (e.g. if CSP
  // blocks blob: workers).
  const sleep = (() => {
    let w = null, seq = 0;
    const waiting = new Map();
    try {
      w = new Worker(URL.createObjectURL(new Blob(
        ["onmessage=e=>setTimeout(()=>postMessage(e.data.id),e.data.ms)"],
        { type: "text/javascript" },
      )));
      w.onmessage = (e) => { waiting.get(e.data)?.(); waiting.delete(e.data); };
    } catch (e) { w = null; }
    return (ms) => new Promise((r) => {
      if (!w) return setTimeout(r, ms);
      const id = ++seq;
      waiting.set(id, r);
      w.postMessage({ id, ms });
    });
  })();
  const rand = (a, b) => a + Math.random() * (b - a);

  function activityDate(id) {
    try {
      const ms = Number(BigInt(id) >> 22n);
      return ms > 1e12 ? new Date(ms).toISOString() : null;
    } catch (e) {
      return null;
    }
  }

  const clean = (s) => (s || "").replace(/\u00a0/g, " ").replace(/[ \t]+\n/g, "\n").trim();

  function itemUrn(li) {
    const el = li.querySelector("[data-chameleon-result-urn]");
    const urn = el?.getAttribute("data-chameleon-result-urn") || "";
    let m = urn.match(/urn:li:activity:(\d+)/);
    if (m) return { kind: "activity", id: m[1] };
    m = urn.match(/urn:li:(ugcPost|share):(\d+)/);
    if (m) return { kind: m[1], id: m[2] };
    // Fallback: any link to the post.
    const a = li.querySelector("a[href*='/feed/update/urn:li:']");
    m = a?.getAttribute("href")?.match(/urn:li:(activity|ugcPost|share):(\d+)/);
    return m ? { kind: m[1], id: m[2] } : null;
  }

  function parseItem(li) {
    const u = itemUrn(li);
    if (!u) return null;
    const urn = `urn:li:${u.kind}:${u.id}`;
    // The first profile link is usually the avatar (no text): take the first
    // one that has a visible name.
    const nameOf = (a) =>
      clean(a.querySelector("span[aria-hidden='true']")?.innerText || a.innerText).split("\n")[0];
    const authorLinks = [...li.querySelectorAll("a[href*='/in/'], a[href*='/company/']")];
    const authorA = authorLinks.find((a) => nameOf(a)) || authorLinks[0];
    const authorName = authorA ? nameOf(authorA) : "";
    const profile = authorA ? authorA.href.split("?")[0].replace(/\/$/, "") : "";
    const handle = profile.match(/linkedin\.com\/(in|company)\/([^/]+)/)?.[2] || "";
    const summary =
      li.querySelector(".entity-result__content-summary") ||
      li.querySelector("p[class*='summary']") ||
      li.querySelector("[class*='content-summary']");
    let text = clean(summary?.innerText).replace(/…?\s*see more$/i, "").trim();
    const links = summary
      ? [...summary.querySelectorAll("a[href]")]
          .map((a) => a.href)
          .filter((h) => !/linkedin\.com\/(in|company|feed\/hashtag|search)/.test(h))
      : [];
    const media = [...li.querySelectorAll("img")]
      .filter((i) => /media\.licdn\.com\/dms\/image/.test(i.src) && !/profile-displayphoto|company-logo/.test(i.src))
      .map((i) => i.src);
    return {
      id: u.id,
      url: `https://www.linkedin.com/feed/update/${urn}/`,
      author_name: authorName,
      author_handle: handle,
      author_url: profile,
      posted_at: u.kind === "activity" || u.kind === "ugcPost" || u.kind === "share" ? activityDate(u.id) : null,
      text,
      links: [...new Set(links)],
      media: [...new Set(media)],
    };
  }

  function items() {
    return [...document.querySelectorAll("main li")].filter((li) => itemUrn(li));
  }

  async function expand(li) {
    const btn = [...li.querySelectorAll("button")].find((b) => /see more/i.test(b.innerText));
    if (btn) {
      btn.click();
      await sleep(rand(300, 800));
    }
  }

  async function scan() {
    for (const li of items()) {
      const u = itemUrn(li);
      if (!u || S.posts.has(u.id)) continue;
      await expand(li);
      const p = parseItem(li);
      if (!p) continue;
      S.order.push(p.id);
      S.posts.set(p.id, p);
    }
    S.count = S.posts.size;
  }

  function blocked() {
    if (/\/login|\/checkpoint|\/authwall|\/uas\//.test(location.pathname)) return "login wall";
    const t = document.body.innerText.slice(0, 3000).toLowerCase();
    if (/captcha|security verification|let's do a quick security check/.test(t)) return "verification challenge";
    return null;
  }

  function showMore() {
    return [...document.querySelectorAll("main button")].find((b) =>
      /show more results|see more results|load more/i.test(b.innerText),
    );
  }

  function download() {
    const posts = S.order.map((id, i) => ({ ...S.posts.get(id), source: "linkedin", saved_rank: i, saved_at: null }));
    const blob = new Blob(
      [JSON.stringify({ source: "linkedin", exported_at: new Date().toISOString(), posts }, null, 1)],
      { type: "application/json" },
    );
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "kb-linkedin-saved.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
  }
  window.__kbDownload = download;

  async function run() {
    S.status = "scrolling";
    let idle = 0, steps = 0;
    while (idle < 5 && !S.stop) {
      const why = blocked();
      if (why) { S.status = "stopped: " + why; S.error = why; S.done = true; return; }
      const before = S.count;
      await scan();
      window.scrollBy(0, window.innerHeight * rand(0.55, 0.9));
      steps++;
      await sleep(rand(1800, 4200));
      if (steps % 20 === 0) await sleep(rand(6000, 12000)); // longer human pause
      const atBottom = window.innerHeight + window.scrollY >= document.body.scrollHeight - 80;
      if (atBottom) {
        const more = showMore();
        if (more && !more.disabled) {
          more.scrollIntoView({ block: "center" });
          await sleep(rand(700, 1500));
          more.click();
          await sleep(rand(2500, 5000));
        }
      }
      await scan();
      idle = S.count === before && atBottom && !showMore() ? idle + 1 : 0;
      if (S.count === before && atBottom) await sleep(rand(2000, 4000));
      S.status = `scrolling: ${S.count} posts, step ${steps}`;
    }
    S.status = `done: ${S.count} posts`;
    S.done = true;
    if (!window.__kbNoAutoDownload) download();
  }

  run().catch((e) => { S.error = String(e); S.status = "error: " + e; S.done = true; });
  return "started";
})();
