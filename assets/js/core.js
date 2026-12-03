/* XGBoost Feature Engineering course: core engine (registry, router, progress, search, code tabs, quizzes, SVG helpers). */
(function () {
  "use strict";
  const XFE = (window.XFE = {
    modules: [],
    pages: [],
    quizzes: {},
    sims: {},
    byId: {},
  });

  /* ---------------- utilities ---------------- */
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  XFE.esc = esc;
  XFE.fmt = (v, d = 2) => (v == null || !isFinite(v) ? "–" : Number(v).toFixed(d));
  XFE.pct = (v, d = 0) => (v == null || !isFinite(v) ? "–" : (v * 100).toFixed(d) + "%");
  XFE.rng = function (seed) {
    let a = seed >>> 0;
    const r = () => {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    r.normal = () => {
      let u = 0, v = 0;
      while (u === 0) u = r();
      while (v === 0) v = r();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    };
    return r;
  };
  XFE.mean = (a) => a.reduce((s, x) => s + x, 0) / (a.length || 1);
  XFE.clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

  /* ---------------- storage (per-viewer convenience only) ---------------- */
  const KEY = "xfe-progress-v1";
  function load() {
    try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { return {}; }
  }
  let state = Object.assign({ done: {}, quiz: {}, lang: "polars", collapsed: {}, checks: {} }, load());
  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { /* storage unavailable: keep in memory */ }
  }
  XFE.state = () => state;
  XFE.save = save;

  /* ---------------- registry ---------------- */
  XFE.module = (m) => { XFE.modules.push(m); };
  XFE.page = (p) => { XFE.pages.push(p); XFE.byId[p.id] = p; };
  XFE.quiz = (id, q) => { XFE.quizzes[id] = Object.assign({ id }, q); };
  XFE.sim = (name, fn) => { XFE.sims[name] = fn; };
  const pagesOf = (mid) => XFE.pages.filter((p) => p.module === mid);
  XFE.pagesOf = pagesOf;
  function moduleProgress(mid) {
    const ps = pagesOf(mid);
    if (!ps.length) return 0;
    return ps.filter((p) => state.done[p.id]).length / ps.length;
  }
  XFE.moduleProgress = moduleProgress;

  /* ---------------- code blocks ---------------- */
  const LANGS = { polars: ["Python · polars", "python"], sql: ["Snowflake SQL", "sql"], dbt: ["dbt model", "sql"], yaml: ["dbt YAML", "yaml"], python: ["Python", "python"] };
  XFE.code = function (blocks, cap) {
    const keys = Object.keys(blocks);
    const tabs = keys.map((k) => `<button role="tab" data-lang="${k}" aria-selected="false">${LANGS[k] ? LANGS[k][0] : k}</button>`).join("");
    const panes = keys.map((k) => `<pre data-lang="${k}" hidden><code data-hl="${LANGS[k] ? LANGS[k][1] : "plaintext"}">${esc(blocks[k].replace(/^\n/, "").replace(/\s+$/, ""))}</code></pre>`).join("");
    return `<div class="code"><div class="code-tabs" role="tablist">${tabs}<button class="copy" type="button">Copy</button></div>${panes}${cap ? `<div class="cap">${cap}</div>` : ""}</div>`;
  };
  function wireCode(root) {
    root.querySelectorAll(".code").forEach((box) => {
      const btns = [...box.querySelectorAll("[data-lang]")].filter((b) => b.tagName === "BUTTON");
      const panes = [...box.querySelectorAll("pre[data-lang]")];
      const show = (lang) => {
        let target = btns.find((b) => b.dataset.lang === lang) ? lang : btns[0].dataset.lang;
        btns.forEach((b) => b.setAttribute("aria-selected", String(b.dataset.lang === target)));
        panes.forEach((p) => (p.hidden = p.dataset.lang !== target));
      };
      show(state.lang);
      btns.forEach((b) => b.addEventListener("click", () => {
        state.lang = b.dataset.lang; save();
        document.querySelectorAll(".code").forEach((other) => other._show && other._show(state.lang));
      }));
      box._show = show;
      const copy = box.querySelector(".copy");
      copy.addEventListener("click", () => {
        const pane = panes.find((p) => !p.hidden);
        const text = pane.textContent;
        const done = () => { copy.textContent = "Copied"; setTimeout(() => (copy.textContent = "Copy"), 1400); };
        try {
          navigator.clipboard.writeText(text).then(done, () => selectText(pane));
        } catch (e) { selectText(pane); }
      });
    });
    if (window.hljs) {
      root.querySelectorAll("code[data-hl]").forEach((c) => {
        try { c.innerHTML = window.hljs.highlight(c.textContent, { language: c.dataset.hl, ignoreIllegals: true }).value; } catch (e) { /* plain text fallback */ }
      });
    }
  }
  function selectText(el) {
    const r = document.createRange(); r.selectNodeContents(el);
    const s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
  }

  /* ---------------- quizzes ---------------- */
  function renderQuiz(el) {
    const q = XFE.quizzes[el.dataset.quiz];
    el.classList.add("quiz");
    if (!q) { el.textContent = "Missing quiz: " + el.dataset.quiz; return; }
    const kind = q.scenario ? "Scenario" : "Check";
    const prev = state.quiz[q.id];
    el.innerHTML = `
      <div class="q-head"><span class="pill ${q.scenario ? "warn" : "info"}">${kind}</span>${prev ? `<span class="pill ${prev.ok ? "good" : "crit"}">${prev.ok ? "Answered correctly" : "Missed last time"}</span>` : ""}</div>
      <p class="q-text">${q.q}</p>
      ${q.code ? `<pre class="q-code"><code data-hl="${q.lang || "sql"}">${esc(q.code.replace(/^\n/, ""))}</code></pre>` : ""}
      <div class="opts">${q.opts.map((o, i) => `<button class="opt" type="button" data-i="${i}"><span class="k">${String.fromCharCode(65 + i)}</span><span>${o.t}<span class="why" hidden>${o.why || ""}</span></span></button>`).join("")}</div>
      <div class="explain" hidden>${q.explain || ""}</div>`;
    if (window.hljs) el.querySelectorAll("code[data-hl]").forEach((c) => { try { c.innerHTML = window.hljs.highlight(c.textContent, { language: c.dataset.hl, ignoreIllegals: true }).value; } catch (e) {} });
    const btns = [...el.querySelectorAll(".opt")];
    btns.forEach((b) => b.addEventListener("click", () => {
      const i = +b.dataset.i;
      const ok = !!q.opts[i].ok;
      btns.forEach((x, j) => {
        x.disabled = true;
        if (q.opts[j].ok) x.classList.add("right");
        if (j === i && !ok) x.classList.add("wrong");
        const why = x.querySelector(".why");
        if (why && why.textContent) why.hidden = false;
      });
      const ex = el.querySelector(".explain");
      if (q.explain) ex.hidden = false;
      const retry = document.createElement("button");
      retry.className = "btn ghost small retry"; retry.type = "button"; retry.textContent = "Try again";
      retry.addEventListener("click", () => renderQuiz(el));
      el.appendChild(retry);
      state.quiz[q.id] = { ok, at: Date.now() }; save();
      updateNavProgress();
    }));
  }
  XFE.quizScore = (ids) => {
    const answered = ids.filter((id) => state.quiz[id]);
    return { answered: answered.length, correct: answered.filter((id) => state.quiz[id].ok).length, total: ids.length };
  };

  /* ---------------- SVG helpers ---------------- */
  const NS = "http://www.w3.org/2000/svg";
  const S = (XFE.S = function (tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    if (attrs) for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  });
  XFE.svg = function (parent, w, h, label) {
    const s = S("svg", { viewBox: `0 0 ${w} ${h}`, class: "chart", role: "img", "aria-label": label || "chart", preserveAspectRatio: "xMidYMid meet" });
    parent.appendChild(s);
    return s;
  };
  XFE.scale = (d0, d1, r0, r1) => {
    const f = (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
    f.inv = (p) => d0 + ((p - r0) / (r1 - r0 || 1)) * (d1 - d0);
    return f;
  };
  XFE.ticks = function (lo, hi, n = 5) {
    const span = hi - lo || 1;
    const step0 = span / n;
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || mag * 10;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  };
  /* axes: draws grid + tick labels; returns nothing. opts: {x, y, w, h, m:{l,r,t,b}, xt, yt, xf, yf, xl, yl} */
  XFE.axes = function (svg, o) {
    const g = S("g", null, svg);
    const { m } = o;
    (o.yt || []).forEach((v) => {
      const y = o.y(v);
      S("line", { x1: m.l, x2: o.w - m.r, y1: y, y2: y, class: "grid" }, g);
      const t = S("text", { x: m.l - 6, y: y + 3.5, "text-anchor": "end" }, g);
      t.textContent = o.yf ? o.yf(v) : v;
    });
    (o.xt || []).forEach((v) => {
      const x = o.x(v);
      const t = S("text", { x, y: o.h - m.b + 15, "text-anchor": "middle" }, g);
      t.textContent = o.xf ? o.xf(v) : v;
    });
    S("line", { x1: m.l, x2: o.w - m.r, y1: o.h - m.b, y2: o.h - m.b, class: "axis" }, g);
    if (o.xl) { const t = S("text", { x: (m.l + o.w - m.r) / 2, y: o.h - 2, "text-anchor": "middle" }, g); t.textContent = o.xl; }
    if (o.yl) { const t = S("text", { x: 4, y: m.t - 8, "text-anchor": "start" }, g); t.textContent = o.yl; }
    return g;
  };
  XFE.path = (pts) => pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join("");
  XFE.tooltip = function (wrap) {
    const box = document.createElement("div");
    box.className = "tip-box"; box.hidden = true; wrap.appendChild(box);
    return {
      show(px, py, html) {
        box.innerHTML = html; box.hidden = false;
        const W = wrap.clientWidth, bw = box.offsetWidth;
        let left = px + 12; if (left + bw > W) left = px - bw - 12; if (left < 0) left = 0;
        box.style.left = left + "px"; box.style.top = Math.max(0, py - 10) + "px";
      },
      hide() { box.hidden = true; },
    };
  };
  /* map a pointer event to viewBox coordinates */
  XFE.pt = function (svg, ev) {
    const r = svg.getBoundingClientRect();
    const vb = svg.viewBox.baseVal;
    return { x: ((ev.clientX - r.left) / r.width) * vb.width, y: ((ev.clientY - r.top) / r.height) * vb.height, px: ev.clientX - r.left, py: ev.clientY - r.top };
  };
  /* small control builders */
  XFE.slider = function (parent, o) {
    const id = "s-" + o.id;
    const d = document.createElement("div");
    d.className = "ctl";
    d.innerHTML = `<label for="${id}"><span>${o.label}</span><output>${o.fmt ? o.fmt(o.value) : o.value}</output></label><input type="range" id="${id}" min="${o.min}" max="${o.max}" step="${o.step || 1}" value="${o.value}">`;
    parent.appendChild(d);
    const inp = d.querySelector("input"), out = d.querySelector("output");
    inp.addEventListener("input", () => { const v = +inp.value; out.textContent = o.fmt ? o.fmt(v) : v; o.onInput(v); });
    return { el: d, input: inp, set(v) { inp.value = v; out.textContent = o.fmt ? o.fmt(v) : v; } };
  };
  XFE.seg = function (parent, o) {
    const d = document.createElement("div");
    d.className = "ctl";
    d.innerHTML = `<span class="lab"><span>${o.label}</span></span><div class="seg" role="group" aria-label="${esc(o.label)}">${o.options.map(([v, l]) => `<button type="button" data-v="${v}" aria-pressed="${v === o.value}">${l}</button>`).join("")}</div>`;
    parent.appendChild(d);
    const btns = [...d.querySelectorAll("button")];
    btns.forEach((b) => b.addEventListener("click", () => {
      btns.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      o.onChange(b.dataset.v);
    }));
    return d;
  };
  XFE.toggle = function (parent, o) {
    const id = "t-" + o.id;
    const l = document.createElement("label");
    l.className = "check";
    l.innerHTML = `<input type="checkbox" id="${id}" ${o.value ? "checked" : ""}><span>${o.label}</span>`;
    parent.appendChild(l);
    const inp = l.querySelector("input");
    inp.addEventListener("change", () => o.onChange(inp.checked));
    return inp;
  };
  XFE.simShell = function (el, eyebrow, title) {
    el.innerHTML = `<div class="sim-head"><span class="eyebrow">${eyebrow}</span><h4>${title}</h4></div><div class="sim-body"></div>`;
    return el.querySelector(".sim-body");
  };

  /* ---------------- nav + search ---------------- */
  const navEl = () => document.getElementById("nav");
  function renderNav() {
    const nav = navEl();
    const groups = XFE.modules.map((m) => {
      const ps = pagesOf(m.id);
      const pr = moduleProgress(m.id);
      const collapsed = state.collapsed[m.id];
      return `<div class="nav-group${collapsed ? " collapsed" : ""}" data-mod="${m.id}">
        <button class="nav-head" type="button" aria-expanded="${!collapsed}"><span class="nav-num">${m.num}</span><span>${m.short || m.title}</span>${m.track === false ? "" : `<span class="bar" title="${Math.round(pr * 100)}% complete"><i style="width:${pr * 100}%"></i></span>`}</button>
        <div class="nav-items">${ps.map((p) => `<a href="#${p.id}" data-page="${p.id}"><span class="tick">${state.done[p.id] ? "✓" : ""}</span><span>${p.nav || p.title}</span></a>`).join("")}</div>
      </div>`;
    });
    nav.innerHTML = `<a href="#home" data-page="home" style="font-weight:600"><span class="tick"></span><span>Start here</span></a>` + groups.join("");
    nav.querySelectorAll(".nav-head").forEach((h) => h.addEventListener("click", () => {
      const g = h.parentElement; const mid = g.dataset.mod;
      g.classList.toggle("collapsed");
      state.collapsed[mid] = g.classList.contains("collapsed");
      h.setAttribute("aria-expanded", String(!state.collapsed[mid]));
      save();
    }));
    markCurrent();
  }
  function updateNavProgress() { renderNav(); }
  XFE.refreshNav = renderNav;
  function markCurrent() {
    const id = currentId();
    navEl().querySelectorAll("a[data-page]").forEach((a) => a.classList.toggle("current", a.dataset.page === id));
  }

  let index = [];
  function buildIndex() {
    const strip = (h) => h.replace(/<[^>]+>/g, " ").replace(/&[a-z#0-9]+;/gi, " ").replace(/\s+/g, " ");
    index = XFE.pages.map((p) => {
      const html = typeof p.html === "function" ? p.html() : p.html || "";
      const heads = [...html.matchAll(/<h[23][^>]*>(.*?)<\/h[23]>/g)].map((m) => strip(m[1]).trim());
      const mod = XFE.modules.find((m) => m.id === p.module);
      return { id: p.id, title: p.title, mod: mod ? mod.short || mod.title : "", heads, text: (p.title + " " + (p.summary || "") + " " + heads.join(" ") + " " + strip(html) + " " + (p.keywords || "")).toLowerCase() };
    });
  }
  function wireSearch() {
    const inp = document.getElementById("q");
    const box = document.getElementById("search-results");
    let active = -1;
    function run() {
      const q = inp.value.trim().toLowerCase();
      if (!q) { box.hidden = true; return; }
      const terms = q.split(/\s+/);
      const hits = index
        .map((e) => {
          let score = 0;
          for (const t of terms) {
            if (!e.text.includes(t)) return null;
            if (e.title.toLowerCase().includes(t)) score += 5;
            if (e.heads.some((h) => h.toLowerCase().includes(t))) score += 2;
            score += Math.min(3, e.text.split(t).length - 1) * 0.3;
          }
          const head = e.heads.find((h) => terms.every((t) => h.toLowerCase().includes(t)));
          return { e, score, head };
        })
        .filter(Boolean)
        .sort((a, b) => b.score - a.score)
        .slice(0, 12);
      active = -1;
      box.innerHTML = hits.length
        ? hits.map((h) => `<a href="#${h.e.id}">${esc(h.e.title)}<small>${esc(h.e.mod)}${h.head ? " · " + esc(h.head) : ""}</small></a>`).join("")
        : `<div class="empty">No pages mention “${esc(q)}”. Try a parameter name like <code>max_bin</code> or a term like leakage.</div>`;
      box.hidden = false;
    }
    inp.addEventListener("input", run);
    inp.addEventListener("focus", run);
    inp.addEventListener("keydown", (e) => {
      const links = [...box.querySelectorAll("a")];
      if ((e.key === "ArrowDown" || e.key === "ArrowUp") && links.length) {
        e.preventDefault();
        active = (active + (e.key === "ArrowDown" ? 1 : -1) + links.length) % links.length;
        links.forEach((l, i) => l.classList.toggle("active", i === active));
      } else if (e.key === "Enter" && links.length) {
        location.hash = links[Math.max(0, active)].getAttribute("href");
        inp.value = ""; box.hidden = true; inp.blur();
      } else if (e.key === "Escape") { box.hidden = true; inp.blur(); }
    });
    box.addEventListener("click", () => { inp.value = ""; box.hidden = true; });
    document.addEventListener("click", (e) => { if (!e.target.closest(".search")) box.hidden = true; });
    document.addEventListener("keydown", (e) => {
      if (e.key === "/" && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) { e.preventDefault(); openSide(); inp.focus(); }
    });
  }

  /* ---------------- routing ---------------- */
  function currentId() {
    const h = decodeURIComponent(location.hash.slice(1));
    return XFE.byId[h] ? h : "home";
  }
  function flatOrder() {
    return XFE.modules.flatMap((m) => pagesOf(m.id));
  }
  function render() {
    const id = currentId();
    const p = XFE.byId[id];
    const main = document.getElementById("main");
    const mod = XFE.modules.find((m) => m.id === p.module);
    const html = typeof p.html === "function" ? p.html() : p.html;
    const order = flatOrder();
    const i = order.indexOf(p);
    const prev = id === "home" ? null : i > 0 ? order[i - 1] : XFE.byId.home;
    const next = id === "home" ? order[0] : order[i + 1];
    const tracked = p.track !== false && mod && mod.track !== false;
    main.innerHTML = `<article class="page">
      ${mod ? `<div class="crumbs"><span>${mod.num === "R" || mod.num === "L" ? "" : "Module " + mod.num + " · "}${mod.title}</span></div>` : ""}
      ${p.hideTitle ? "" : `<h1>${p.title}</h1>`}
      ${p.summary && !p.hideTitle ? `<p class="lede">${p.summary}</p>` : ""}
      <div class="toc-mini" id="toc-mini"></div>
      ${html}
      <section class="ask" id="ask-claude" hidden aria-label="Ask Claude about this page"></section>
      <footer class="page-foot">
        ${tracked ? `<div class="complete-row"><button class="btn${state.done[id] ? " ghost" : ""}" id="mark-done" type="button">${state.done[id] ? "✓ Marked complete. Undo" : "Mark this page complete"}</button><span class="sim-note" id="page-quiz-score"></span></div>` : ""}
        <nav class="pager" aria-label="Pages">
          ${prev ? `<a href="#${prev.id}"><small>← Previous</small><span>${prev.nav || prev.title}</span></a>` : "<span></span>"}
          ${next ? `<a class="next" href="#${next.id}"><small>Next →</small><span>${next.nav || next.title}</span></a>` : ""}
        </nav>
      </footer>
    </article>`;
    document.title = (id === "home" ? "XGBoost Feature Lab" : p.title + " · XGBoost Feature Lab");
    // mini TOC from h2s
    const h2s = [...main.querySelectorAll(".page > h2")];
    const toc = main.querySelector("#toc-mini");
    if (h2s.length >= 3 && !p.hideTitle) {
      toc.innerHTML = `<span class="eyebrow" style="margin-right:4px">On this page</span>` + h2s.map((h, k) => `<a href="#${id}" data-k="${k}">${h.textContent}</a>`).join("");
      toc.querySelectorAll("a").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); h2s[+a.dataset.k].scrollIntoView({ behavior: "smooth" }); }));
    } else toc.remove();
    wireCode(main);
    main.querySelectorAll("[data-quiz]").forEach(renderQuiz);
    main.querySelectorAll("[data-sim]").forEach((el) => {
      el.classList.add("sim");
      const fn = XFE.sims[el.dataset.sim];
      if (fn) { try { fn(el); } catch (err) { console.error(err); el.textContent = "This simulator failed to load: " + err.message; } }
    });
    main.querySelectorAll("ul.checklist[data-key]").forEach(wireChecklist);
    const quizIds = [...main.querySelectorAll("[data-quiz]")].map((q) => q.dataset.quiz);
    const sc = main.querySelector("#page-quiz-score");
    if (sc && quizIds.length) {
      const s = XFE.quizScore(quizIds);
      sc.textContent = `Questions on this page: ${s.correct} of ${s.total} answered correctly.`;
    }
    const md = main.querySelector("#mark-done");
    if (md) md.addEventListener("click", () => {
      state.done[id] = !state.done[id]; save(); renderNav();
      md.className = "btn" + (state.done[id] ? " ghost" : "");
      md.textContent = state.done[id] ? "✓ Marked complete. Undo" : "Mark this page complete";
    });
    if (p.mount) { try { p.mount(main); } catch (err) { console.error(err); } }
    if (XFE.mountAsk) XFE.mountAsk(main, p).catch((err) => console.error(err));
    markCurrent();
    closeSide();
    window.scrollTo(0, 0);
  }
  function wireChecklist(ul) {
    const key = ul.dataset.key;
    ul.querySelectorAll("input[type=checkbox]").forEach((c, i) => {
      c.checked = !!(state.checks[key] && state.checks[key][i]);
      c.addEventListener("change", () => {
        state.checks[key] = state.checks[key] || {};
        state.checks[key][i] = c.checked; save();
      });
    });
  }
  XFE.checklist = (key, items) => `<ul class="checklist" data-key="${key}">${items.map((t) => `<li><label><input type="checkbox"><span>${t}</span></label></li>`).join("")}</ul>`;

  /* ---------------- mobile drawer ---------------- */
  function openSide() {
    const side = document.getElementById("side");
    if (getComputedStyle(document.querySelector(".topbar")).display === "none") return;
    side.classList.add("open");
    let scrim = document.querySelector(".scrim");
    if (!scrim) { scrim = document.createElement("div"); scrim.className = "scrim"; scrim.addEventListener("click", closeSide); document.body.appendChild(scrim); }
  }
  function closeSide() {
    document.getElementById("side").classList.remove("open");
    const s = document.querySelector(".scrim"); if (s) s.remove();
  }

  /* ---------------- theme ---------------- */
  function wireTheme() {
    const btn = document.getElementById("theme-btn");
    const label = () => {
      const t = document.documentElement.getAttribute("data-theme");
      btn.textContent = t === "dark" ? "Theme: dark" : t === "light" ? "Theme: light" : "Theme: system";
    };
    label();
    btn.addEventListener("click", () => {
      const t = document.documentElement.getAttribute("data-theme");
      const nextT = !t ? "light" : t === "light" ? "dark" : null;
      if (nextT) document.documentElement.setAttribute("data-theme", nextT); else document.documentElement.removeAttribute("data-theme");
      label();
    });
    const reset = document.getElementById("reset-btn");
    let armed = false;
    reset.addEventListener("click", () => {
      if (!armed) { armed = true; reset.textContent = "Click again to erase progress"; setTimeout(() => { armed = false; reset.textContent = "Reset progress"; }, 3000); return; }
      state = { done: {}, quiz: {}, lang: state.lang, collapsed: {}, checks: {} }; save();
      armed = false; reset.textContent = "Progress reset"; renderNav(); render();
    });
  }

  XFE.start = function () {
    renderNav();
    buildIndex();
    wireSearch();
    wireTheme();
    document.getElementById("menu-btn").addEventListener("click", openSide);
    window.addEventListener("hashchange", render);
    render();
  };
})();
