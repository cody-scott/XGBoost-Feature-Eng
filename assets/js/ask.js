/* "Ask Claude about this page": a per-page chat that sends the page's text and the
   learner's question to Claude. Only works where the page runs inside a Claude viewer
   (the claude.ai copy of the course); everywhere else it stays hidden. */
(function () {
  "use strict";
  const { esc } = XFE;

  // Resolve the capability once. null = not available in this view.
  let samplePromise = null;
  function getSample() {
    if (!samplePromise) {
      samplePromise = (async () => {
        try { return window.claude && window.claude.use ? await window.claude.use("sample") : null; }
        catch (e) { return null; }
      })();
    }
    return samplePromise;
  }
  let disabled = false; // set when the viewer declines or Claude is unavailable

  const threads = {}; // pageId -> [{role, content, quote?}] ; lives until the tab is reloaded
  const MAX_TURNS = 12;
  const PAGE_CHARS = 24000;

  const STARTERS = [
    ["Explain this page more simply", "Explain the main idea of this page more simply, as if to a colleague who knows basic ML but has not read it. Use one everyday analogy and one small numeric example."],
    ["Another worked example", "Give me one more worked example of the key idea on this page, with small numbers I can check by hand, using water-utility sensor data or desk bookings."],
    ["Quiz me", "Ask me three short questions that test whether I understood this page. Do not give the answers yet; wait for my replies."],
  ];

  /* Turn the rendered page into plain text Claude can read. */
  function pageText(article) {
    const c = article.cloneNode(true);
    c.querySelectorAll(".ask, .page-foot, .toc-mini, script, style, button, input, select, svg").forEach((n) => n.remove());
    c.querySelectorAll("[data-sim]").forEach((n) => {
      const t = n.querySelector(".sim-head h4");
      const note = n.querySelector(".sim-note");
      n.textContent = `[Interactive simulator: ${t ? t.textContent : n.dataset.sim}${note ? ". " + note.textContent : ""}]`;
    });
    c.querySelectorAll("td, th").forEach((n) => n.append(" | "));
    c.querySelectorAll("p, li, h1, h2, h3, h4, tr, pre, div, br, table, details, summary").forEach((n) => n.append("\n"));
    c.querySelectorAll("h2, h3").forEach((n) => n.prepend("\n## "));
    c.querySelectorAll("li").forEach((n) => n.prepend("- "));
    return c.textContent.replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim().slice(0, PAGE_CHARS);
  }

  function rules(p, mod, text) {
    const sibling = mod ? XFE.pagesOf(mod.id).map((q) => q.nav || q.title).join("; ") : "";
    return [
      "You are a patient tutor inside an interactive course called XGBoost Feature Lab. The learner is reading one page and is asking you about it.",
      "About the learner: an XGBoost practitioner who wants depth, not ML 101. Their data is water-utility sensors (pressure and flow by zone, main breaks) and desk bookings. Their stack is Snowflake SQL, dbt and Python with polars (never pandas).",
      "How to answer:",
      "- Plain, human wording first; then the exact detail if it helps. Prefer small numeric examples the learner can check by hand, and examples from their domains.",
      "- Stay consistent with the page. If the page says something you believe is wrong or oversimplified, say so plainly and explain.",
      "- If the question goes beyond the page, answer it anyway and mention which part of the course covers it, if any.",
      "- Keep answers focused: usually under 250 words unless the learner asks for more.",
      "- Write plain text only. No markdown: no # headings, no ** bold, no tables. Use short paragraphs and simple lines starting with '- ' for lists. Put any code on its own lines, indented by four spaces, and use polars or Snowflake SQL.",
      "",
      `CURRENT PAGE: ${p.title}${mod ? ` (Module ${mod.num}: ${mod.title})` : ""}`,
      sibling ? `Other pages in this module: ${sibling}` : "",
      "",
      "PAGE TEXT (as the learner sees it; interactive parts are described in brackets):",
      text,
    ].join("\n");
  }

  /* Remember the latest text the learner selected inside the page body. */
  let lastSel = "";
  document.addEventListener("selectionchange", () => {
    const s = window.getSelection();
    if (!s || s.isCollapsed || !s.rangeCount) return;
    const node = s.getRangeAt(0).commonAncestorContainer;
    const el = node.nodeType === 1 ? node : node.parentElement;
    if (!el || !el.closest(".page") || el.closest(".ask")) return;
    const t = s.toString().replace(/\s+/g, " ").trim();
    if (t.length >= 3) { lastSel = t.slice(0, 1200); updateFab(); }
  });

  let fab = null, current = null, io = null;
  function updateFab() {
    if (!fab) return;
    fab.textContent = lastSel ? "Ask Claude about the selection" : "Ask Claude";
  }

  XFE.mountAsk = async function (main, p) {
    const section = main.querySelector("#ask-claude");
    if (!section) return;
    lastSel = "";
    const sample = await getSample();
    if (!sample || disabled || !section.isConnected) { if (fab) fab.hidden = true; return; }
    const mod = XFE.modules.find((m) => m.id === p.module);
    const turns = (threads[p.id] = threads[p.id] || []);
    let quote = "";
    let ctl = null;

    section.hidden = false;
    section.innerHTML = `
      <h2 class="ask-title">Ask Claude about this page</h2>
      <p class="sim-note">Claude reads this page and your question, then answers in the course's terms. Follow-up questions keep the conversation going until you reload. Each question uses your own Claude usage; the first one asks your permission.</p>
      <div class="ask-thread" aria-live="polite"></div>
      <div class="ask-chips"></div>
      <div class="ask-quote" hidden><span class="eyebrow">About this text</span><q></q><button type="button" class="chip-btn ask-unquote" aria-label="Remove quoted text">✕</button></div>
      <label class="sim-note" for="ask-box">Your question. Tip: select a confusing sentence on the page first, then press “Quote selection”.</label>
      <textarea id="ask-box" placeholder="e.g. Can you explain the second table again with a different example?"></textarea>
      <div class="ask-actions">
        <button class="btn" type="button" data-act="send">Ask</button>
        <button class="btn ghost" type="button" data-act="quote">Quote selection</button>
        <button class="btn ghost" type="button" data-act="stop" hidden>Stop</button>
        <button class="btn ghost" type="button" data-act="clear" hidden>Clear chat</button>
      </div>
      <p class="sim-note ask-msg" hidden></p>`;
    const thread = section.querySelector(".ask-thread");
    const chips = section.querySelector(".ask-chips");
    const box = section.querySelector("#ask-box");
    const qBox = section.querySelector(".ask-quote");
    const msg = section.querySelector(".ask-msg");
    const btn = (a) => section.querySelector(`[data-act="${a}"]`);
    const say = (t) => { msg.textContent = t; msg.hidden = !t; };

    function setQuote(t) {
      quote = t || "";
      qBox.hidden = !quote;
      qBox.querySelector("q").textContent = quote.length > 280 ? quote.slice(0, 280) + "…" : quote;
    }
    qBox.querySelector(".ask-unquote").addEventListener("click", () => setQuote(""));

    function bubble(role, text, q) {
      const d = document.createElement("div");
      d.className = "ask-turn " + (role === "user" ? "you" : "claude");
      const who = document.createElement("span");
      who.className = "eyebrow"; who.textContent = role === "user" ? "You" : "Claude";
      d.appendChild(who);
      if (q) { const qq = document.createElement("q"); qq.textContent = q.length > 200 ? q.slice(0, 200) + "…" : q; d.appendChild(qq); }
      const body = document.createElement("div");
      body.className = "ask-text"; body.textContent = text;
      d.appendChild(body);
      thread.appendChild(d);
      return body;
    }
    function renderThread() {
      thread.innerHTML = "";
      turns.forEach((t) => bubble(t.role, t.shown || t.content, t.quote));
      chips.hidden = turns.length > 0;
      btn("clear").hidden = turns.length === 0;
    }
    chips.innerHTML = STARTERS.map(([label], i) => `<button type="button" class="chip-btn" data-i="${i}">${esc(label)}</button>`).join("");
    chips.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => send(STARTERS[+b.dataset.i][1], STARTERS[+b.dataset.i][0])));

    async function send(text, shown) {
      text = (text || "").trim();
      if (!text || ctl) return;
      const q = quote;
      const content = q ? `About this passage from the page:\n"${q}"\n\n${text}` : text;
      turns.push({ role: "user", content, shown: shown || text, quote: q });
      box.value = ""; setQuote(""); say("");
      renderThread();
      const out = bubble("assistant", "Thinking…");
      out.parentElement.classList.add("pending");
      out.parentElement.scrollIntoView({ block: "nearest", behavior: "smooth" });
      const recent = turns.slice(-MAX_TURNS).map((t) => ({ role: t.role, content: t.content }));
      while (recent.length && recent[0].role !== "user") recent.shift();
      const article = main.querySelector(".page");
      const input = [{ role: "user", content: rules(p, mod, pageText(article)) }, ...recent];
      ctl = new AbortController();
      btn("send").disabled = true; btn("stop").hidden = false;
      try {
        const res = await sample(input, { signal: ctl.signal, cache: false, onText: ({ text: t }) => { out.textContent = t; out.parentElement.classList.remove("pending"); } });
        turns.push({ role: "assistant", content: res.text });
        if (res.truncated) say("The answer was cut short. Ask for a shorter answer or split the question.");
      } catch (e) {
        const code = e && e.code;
        const partial = e && e.text;
        if (partial && code !== "refused") turns.push({ role: "assistant", content: partial });
        if (code === "not_granted" || code === "sampling_disabled" || code === "not_declared" || code === "capability_disabled" || code === "capability_removed") {
          disabled = true; section.hidden = true; if (fab) fab.hidden = true; return;
        }
        if (code === "cancelled") say("Stopped.");
        else if (code === "rate_limited") say("Too many questions right now. Try again in a little while.");
        else if (code === "session_expired") say("Your session expired. Sign in to claude.ai again, then ask again.");
        else if (code === "refused") say("Claude declined this question. Try rewording it.");
        else if (code === "prompt_too_large") say("This conversation got too long. Press Clear chat and ask again.");
        else say("The answer was interrupted. Ask again.");
      } finally {
        ctl = null;
        if (section.isConnected) { btn("send").disabled = false; btn("stop").hidden = true; renderThread(); }
      }
    }

    btn("send").addEventListener("click", () => send(box.value));
    box.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); send(box.value); } });
    btn("stop").addEventListener("click", () => { if (ctl) ctl.abort(); });
    btn("clear").addEventListener("click", () => { turns.length = 0; say(""); renderThread(); });
    // Keep the page selection when the button is pressed.
    btn("quote").addEventListener("mousedown", (e) => e.preventDefault());
    btn("quote").addEventListener("click", () => {
      if (lastSel) { setQuote(lastSel); box.focus(); say(""); }
      else say("Select some text on the page first, then press Quote selection.");
    });
    renderThread();

    // Floating shortcut, hidden while the panel itself is on screen.
    if (!fab) {
      fab = document.createElement("button");
      fab.type = "button"; fab.className = "btn ask-fab";
      fab.addEventListener("mousedown", (e) => e.preventDefault());
      fab.addEventListener("click", () => {
        const s = document.getElementById("ask-claude");
        if (!s || s.hidden) return;
        if (lastSel && current) current.setQuote(lastSel);
        s.scrollIntoView({ behavior: "smooth", block: "start" });
        const b = s.querySelector("#ask-box"); if (b) b.focus({ preventScroll: true });
      });
      document.body.appendChild(fab);
    }
    current = { setQuote };
    updateFab();
    fab.hidden = false;
    if (io) io.disconnect();
    if ("IntersectionObserver" in window) {
      io = new IntersectionObserver((ents) => { if (fab && section.isConnected) fab.classList.toggle("away", ents[0].isIntersecting); });
      io.observe(section);
    }
  };
})();
