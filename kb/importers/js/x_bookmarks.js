// KB-Man collector for X (Twitter) bookmarks.
//
// Run in a signed-in tab on https://x.com/i/bookmarks (paste into DevTools,
// or inject with a browser-automation tool). It scrolls slowly to the end of
// the list, collects every post, then saves `kb-x-bookmarks.json` via a
// browser download. Import it with:  kb import x --file kb-x-bookmarks.json
//
// Data sources, merged per status id:
//   1. The page's own Bookmarks GraphQL responses (read passively by wrapping
//      XHR/fetch): full text of long posts, expanded links, media, dates.
//   2. The rendered DOM: fallback for posts loaded before the wrapper existed.
//
// Progress: window.__kbImport.status / .count / .done
// Stop early: window.__kbImport.stop = true
(() => {
  if (window.__kbImport && !window.__kbImport.done) return "already running";

  // Re-running resumes: collected posts are kept.
  const prev = window.__kbImport;
  const S = (window.__kbImport = {
    source: "x", status: "starting", count: prev?.posts?.size || 0, done: false,
    posts: prev?.posts || new Map(), order: prev?.order || [], error: null,
    hooked: prev?.hooked || false,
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

  // ---------- API (GraphQL) parsing ----------
  const unwrap = (r) => (r && r.tweet ? r.tweet : r);

  function parseApiTweet(raw) {
    const t = unwrap(raw);
    if (!t || !t.legacy || !t.rest_id) return null;
    const L = t.legacy;
    const u = unwrap(t.core?.user_results?.result) || {};
    const handle = u.core?.screen_name || u.legacy?.screen_name || "";
    const name = u.core?.name || u.legacy?.name || "";
    const note = t.note_tweet?.note_tweet_results?.result;
    let text = note?.text || L.full_text || "";
    const ents = note?.entity_set || L.entities || {};
    const links = (ents.urls || L.entities?.urls || [])
      .map((x) => x.expanded_url).filter(Boolean);
    const media = (L.extended_entities?.media || L.entities?.media || []).map((m) => {
      if (m.video_info?.variants?.length) {
        const mp4 = m.video_info.variants
          .filter((v) => v.content_type === "video/mp4")
          .sort((a, b) => (b.bitrate || 0) - (a.bitrate || 0))[0];
        return mp4 ? mp4.url : m.media_url_https;
      }
      return m.media_url_https;
    }).filter(Boolean);
    // Drop trailing t.co media links from the text.
    text = text.replace(/\s*https:\/\/t\.co\/\w+$/g, "").trim();
    const post = {
      id: t.rest_id,
      url: `https://x.com/${handle || "i"}/status/${t.rest_id}`,
      author_name: name,
      author_handle: handle ? "@" + handle : "",
      posted_at: L.created_at ? new Date(L.created_at).toISOString() : null,
      text, links, media,
    };
    const q = t.quoted_status_result?.result;
    if (q) {
      const qp = parseApiTweet(q);
      if (qp) post.quoted = qp;
    }
    return post;
  }

  function walkEntries(obj, out) {
    if (!obj || typeof obj !== "object") return;
    if (typeof obj.entryId === "string" && obj.entryId.startsWith("tweet-")) {
      const r = obj.content?.itemContent?.tweet_results?.result;
      const p = parseApiTweet(r);
      if (p) out.push(p);
      return;
    }
    for (const k in obj) walkEntries(obj[k], out);
  }

  function ingestApi(json) {
    const out = [];
    walkEntries(json, out);
    for (const p of out) merge(p, "api");
  }

  function merge(p, origin) {
    const prev = S.posts.get(p.id);
    if (!prev) {
      S.order.push(p.id);
      S.posts.set(p.id, { ...p, origin });
    } else if (origin === "api") {
      S.posts.set(p.id, { ...prev, ...p, origin: "api" });
    } // DOM never overwrites API data
    S.count = S.posts.size;
  }

  const isBookmarksApi = (u) => /\/graphql\/[^/]+\/Bookmarks/.test(String(u));
  if (!S.hooked) hookNetwork();
  function hookNetwork() {
  S.hooked = true;
  const OrigOpen = XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open = function (m, u, ...rest) {
    if (isBookmarksApi(u)) {
      this.addEventListener("load", () => {
        try { ingestApi(JSON.parse(this.responseText)); } catch (e) {}
      });
    }
    return OrigOpen.call(this, m, u, ...rest);
  };
  const origFetch = window.fetch;
  window.fetch = async function (input, init) {
    const res = await origFetch.call(this, input, init);
    try {
      const u = typeof input === "string" ? input : input.url;
      if (isBookmarksApi(u)) res.clone().json().then(ingestApi).catch(() => {});
    } catch (e) {}
    return res;
  };
  }

  // ---------- DOM parsing (fallback) ----------
  function parseDomArticle(a) {
    const timeEl = a.querySelector("time");
    const link = timeEl?.closest("a[href*='/status/']");
    const m = link?.getAttribute("href")?.match(/^\/([^/]+)\/status\/(\d+)/);
    if (!m) return null;
    const quoted = a.querySelector("div[role='link']");
    const own = (el) => !quoted || !quoted.contains(el);
    const nameLines = (a.querySelector("[data-testid='User-Name']")?.innerText || "").split("\n");
    const textEl = [...a.querySelectorAll("[data-testid='tweetText']")].find(own);
    const links = textEl
      ? [...textEl.querySelectorAll("a[href]")]
          .map((x) => x.href)
          .filter((h) => h.startsWith("https://t.co/")) // external links only
      : [];
    const card = a.querySelector("[data-testid='card.wrapper'] a[href]");
    if (card && own(card)) links.push(card.href);
    const media = [
      ...[...a.querySelectorAll("img[src*='pbs.twimg.com/media']")].filter(own).map((i) => i.src),
      ...[...a.querySelectorAll("video")].filter(own).map((v) => v.poster || v.src),
    ].filter(Boolean);
    return {
      id: m[2],
      url: `https://x.com/${m[1]}/status/${m[2]}`,
      author_name: nameLines[0] || "",
      author_handle: nameLines.find((l) => l.startsWith("@")) || "@" + m[1],
      posted_at: timeEl.getAttribute("datetime"),
      text: textEl ? textEl.innerText : "",
      links: [...new Set(links)],
      media: [...new Set(media)],
      truncated: !!a.querySelector("[data-testid='tweet-text-show-more-link']"),
    };
  }

  function scanDom() {
    for (const a of document.querySelectorAll("article[data-testid='tweet']")) {
      const p = parseDomArticle(a);
      if (p) merge(p, "dom");
    }
  }

  function blocked() {
    if (/\/login|\/i\/flow|account\/access/.test(location.pathname)) return "login wall";
    const body = document.body.innerText.slice(0, 5000).toLowerCase();
    if (/captcha|verify you are human|unusual activity/.test(body)) return "verification challenge";
    return null;
  }

  function download() {
    const posts = S.order.map((id, i) => {
      const { origin, truncated, ...p } = S.posts.get(id);
      return { ...p, source: "x", saved_rank: i, saved_at: null };
    });
    const blob = new Blob(
      [JSON.stringify({ source: "x", exported_at: new Date().toISOString(), posts }, null, 1)],
      { type: "application/json" },
    );
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "kb-x-bookmarks.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  async function run() {
    S.status = "scrolling";
    if (!prev) window.scrollTo(0, 0);
    let idle = 0, steps = 0;
    while (idle < 6 && !S.stop) {
      const why = blocked();
      if (why) { S.status = "stopped: " + why; S.error = why; S.done = true; return; }
      const before = S.count;
      scanDom();
      window.scrollBy(0, window.innerHeight * rand(0.55, 0.9));
      steps++;
      await sleep(rand(1800, 4200));
      if (steps % 25 === 0) await sleep(rand(6000, 12000)); // longer human pause
      scanDom();
      const atBottom = window.innerHeight + window.scrollY >= document.body.scrollHeight - 50;
      if (S.count === before && atBottom) {
        // Nudge the infinite scroll: back up a little, then jump to the end and
        // wait while the loading spinner is visible.
        idle++;
        window.scrollBy(0, -window.innerHeight * rand(0.8, 1.5));
        await sleep(rand(800, 1600));
        window.scrollTo(0, document.body.scrollHeight);
        for (let w = 0; w < 10 && document.querySelector("[role='progressbar']"); w++) await sleep(1000);
        await sleep(rand(2500, 5000));
        scanDom();
        if (S.count !== before) idle = 0;
      } else {
        idle = 0;
      }
      S.status = `scrolling: ${S.count} posts, step ${steps}`;
    }
    S.status = `done: ${S.count} posts`;
    download();
    S.done = true;
  }

  run().catch((e) => { S.error = String(e); S.status = "error: " + e; S.done = true; });
  return "started";
})();
