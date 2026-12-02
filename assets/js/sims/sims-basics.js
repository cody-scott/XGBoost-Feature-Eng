/* Simulators for Module 0 (internals) and Module 1 (how XGBoost sees features).
   Includes a small, faithful gradient-boosting engine (second-order, lambda/gamma/min_child_weight, monotone constraints). */
(function () {
  "use strict";
  const { S, svg, scale, ticks, axes, path, fmt, rng, simShell, slider, seg, toggle, tooltip, pt, esc } = XFE;

  /* ---------------- mini XGBoost ---------------- */
  function gbm(X, y, o) {
    const n = X.length, nf = X[0].length;
    const p = Object.assign({ trees: 50, depth: 2, eta: 0.3, lambda: 1, gamma: 0, minChild: 1, objective: "reg", monotone: null }, o);
    const base = p.objective === "reg" ? XFE.mean(y) : 0;
    const F = new Float64Array(n).fill(base);
    const trees = [];
    const sig = (z) => 1 / (1 + Math.exp(-z));
    for (let t = 0; t < p.trees; t++) {
      const g = new Float64Array(n), h = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        if (p.objective === "reg") { g[i] = F[i] - y[i]; h[i] = 1; }
        else { const pr = sig(F[i]); g[i] = pr - y[i]; h[i] = Math.max(pr * (1 - pr), 1e-6); }
      }
      const idx = [...Array(n).keys()];
      const tree = grow(idx, 0, -Infinity, Infinity);
      trees.push(tree);
      for (let i = 0; i < n; i++) F[i] += predTree(tree, X[i]);
      function grow(ids, d, lo, hi) {
        let G = 0, H = 0;
        for (const i of ids) { G += g[i]; H += h[i]; }
        const leafW = () => ({ leaf: XFE.clamp(-G / (H + p.lambda), lo, hi) * p.eta });
        if (d >= p.depth || ids.length < 2) return leafW();
        let best = null;
        for (let f = 0; f < nf; f++) {
          const s = ids.slice().sort((a, b) => X[a][f] - X[b][f]);
          let GL = 0, HL = 0;
          for (let k = 0; k < s.length - 1; k++) {
            GL += g[s[k]]; HL += h[s[k]];
            const v0 = X[s[k]][f], v1 = X[s[k + 1]][f];
            if (v0 === v1) continue;
            const GR = G - GL, HR = H - HL;
            if (HL < p.minChild || HR < p.minChild) continue;
            const gain = (GL * GL / (HL + p.lambda) + GR * GR / (HR + p.lambda) - G * G / (H + p.lambda)) - p.gamma; // XGBoost convention: no 1/2
            const c = p.monotone ? p.monotone[f] : 0;
            if (c) {
              const wl = XFE.clamp(-GL / (HL + p.lambda), lo, hi), wr = XFE.clamp(-GR / (HR + p.lambda), lo, hi);
              if ((c > 0 && wl > wr) || (c < 0 && wl < wr)) continue;
            }
            if (!best || gain > best.gain) best = { f, thr: (v0 + v1) / 2, gain, k, s, GL, HL };
          }
        }
        if (!best || best.gain <= 0) return leafW();
        const L = best.s.slice(0, best.k + 1), R = best.s.slice(best.k + 1);
        let lLo = lo, lHi = hi, rLo = lo, rHi = hi;
        const c = p.monotone ? p.monotone[best.f] : 0;
        if (c) {
          const GR = G - best.GL, HR = H - best.HL;
          const mid = (XFE.clamp(-best.GL / (best.HL + p.lambda), lo, hi) + XFE.clamp(-GR / (HR + p.lambda), lo, hi)) / 2;
          if (c > 0) { lHi = Math.min(hi, mid); rLo = Math.max(lo, mid); } else { lLo = Math.max(lo, mid); rHi = Math.min(hi, mid); }
        }
        return { f: best.f, thr: best.thr, l: grow(L, d + 1, lLo, lHi), r: grow(R, d + 1, rLo, rHi) };
      }
    }
    function predTree(t, x) { while (t.leaf === undefined) t = x[t.f] < t.thr ? t.l : t.r; return t.leaf; }
    function raw(x) { let s = base; for (const t of trees) s += predTree(t, x); return s; }
    function countSplits(t) { return t.leaf !== undefined ? 0 : 1 + countSplits(t.l) + countSplits(t.r); }
    return {
      trees,
      predict: (x) => (p.objective === "reg" ? raw(x) : sig(raw(x))),
      splits: () => trees.reduce((s, t) => s + countSplits(t), 0),
      usedFeatures: () => { const u = new Set(); const walk = (t) => { if (t.leaf !== undefined) return; u.add(t.f); walk(t.l); walk(t.r); }; trees.forEach(walk); return u; },
    };
  }
  XFE.gbm = gbm;

  const W = 640, H = 300, M = { l: 46, r: 16, t: 20, b: 34 };

  /* ================= Split gain explorer (Module 0) ================= */
  XFE.sim("gain", function (el) {
    const body = simShell(el, "Simulator", "Split-gain explorer: one node, every candidate split");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="g-chart"></div><div class="controls" id="g-ctl"></div></div><div class="readout" id="g-read"></div><p class="sim-note" id="g-note"></p>`;
    const r = rng(7);
    const xs = [], yReg = [], yCls = [];
    for (let i = 0; i < 16; i++) {
      const x = 2 + i * 0.75 + r() * 0.4;
      xs.push(+x.toFixed(2));
      yReg.push(+(x < 7 ? 20 + r() * 6 : x < 10 ? 34 + r() * 6 : 30 + r() * 5).toFixed(1));
      yCls.push(x > 8.2 ? (r() < 0.85 ? 1 : 0) : r() < 0.15 ? 1 : 0);
    }
    const st = { obj: "reg", lambda: 1, gamma: 0, mcw: 1, pick: null };
    const ctl = body.querySelector("#g-ctl");
    seg(ctl, { label: "Objective", value: "reg", options: [["reg", "reg:squarederror"], ["cls", "binary:logistic"]], onChange: (v) => { st.obj = v; st.pick = null; draw(); } });
    slider(ctl, { id: "g-lam", label: "lambda (L2 on leaf weights)", min: 0, max: 20, step: 0.5, value: 1, onInput: (v) => { st.lambda = v; draw(); } });
    slider(ctl, { id: "g-gam", label: "gamma (min gain to split)", min: 0, max: 120, step: 1, value: 0, onInput: (v) => { st.gamma = v; draw(); } });
    slider(ctl, { id: "g-mcw", label: "min_child_weight (Σh per child)", min: 0, max: 6, step: 0.25, value: 1, onInput: (v) => { st.mcw = v; draw(); } });
    const wrap = body.querySelector("#g-chart");
    const tip = tooltip(wrap);
    function draw() {
      const cls = st.obj === "cls";
      const y = cls ? yCls : yReg;
      const n = xs.length;
      const pred0 = cls ? 0.5 : XFE.mean(y);
      const g = y.map((v) => pred0 - v), h = y.map(() => (cls ? 0.25 : 1));
      const G = g.reduce((a, b) => a + b, 0), Hs = h.reduce((a, b) => a + b, 0);
      const cands = [];
      for (let k = 0; k < n - 1; k++) {
        let GL = 0, HL = 0;
        for (let i = 0; i <= k; i++) { GL += g[i]; HL += h[i]; }
        const GR = G - GL, HR = Hs - HL;
        const raw = GL * GL / (HL + st.lambda) + GR * GR / (HR + st.lambda) - G * G / (Hs + st.lambda); // as XGBoost reports it (no 1/2)
        const ok = HL >= st.mcw && HR >= st.mcw;
        cands.push({ k, thr: (xs[k] + xs[k + 1]) / 2, GL, HL, GR, HR, raw, gain: raw - st.gamma, ok, wl: -GL / (HL + st.lambda), wr: -GR / (HR + st.lambda) });
      }
      const valid = cands.filter((c) => c.ok);
      const best = valid.reduce((b, c) => (!b || c.gain > b.gain ? c : b), null);
      const sel = st.pick != null ? cands[st.pick] : best;
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const s = svg(wrap, W, H + 120, "Training points and gain for each candidate split");
      const x = scale(1.5, 14.5, M.l, W - M.r);
      const yMin = cls ? -0.15 : 15, yMax = cls ? 1.15 : 45;
      const yS = scale(yMin, yMax, H - M.b, M.t);
      axes(s, { x, y: yS, w: W, h: H, m: M, xt: ticks(2, 14, 6), yt: cls ? [0, 1] : ticks(15, 45, 4), yl: cls ? "label y" : "target y", xl: "" });
      // gain bars
      const gTop = H + 8, gBot = H + 100;
      const maxG = Math.max(1e-6, ...cands.map((c) => Math.abs(c.raw)));
      const gS = scale(0, maxG, gBot, gTop);
      const lab = S("text", { x: M.l - 6, y: gTop + 4, "text-anchor": "end" }, s); lab.textContent = "gain";
      S("line", { x1: M.l, x2: W - M.r, y1: gBot, y2: gBot, class: "axis" }, s);
      cands.forEach((c, i) => {
        const cx = x(c.thr), bh = gBot - gS(Math.max(0, c.raw));
        const isSel = sel && c.k === sel.k;
        S("rect", { x: cx - 7, y: gBot - bh, width: 14, height: Math.max(0, bh), rx: 3, style: `fill:${!c.ok ? "var(--surface-3)" : c.gain <= 0 ? "var(--faint)" : isSel ? "var(--accent)" : "var(--s1)"};opacity:${isSel ? 1 : 0.75}` }, s);
        const hit = S("rect", { x: cx - 12, y: gTop - 4, width: 24, height: gBot - gTop + 6, style: "fill:transparent;cursor:pointer" }, s);
        hit.addEventListener("click", () => { st.pick = i; draw(); });
        hit.addEventListener("pointermove", (ev) => { const q = pt(s, ev); tip.show(q.px, q.py, `x &lt; ${fmt(c.thr, 2)}<br>gain ${fmt(c.raw, 2)} − γ = <b>${fmt(c.gain, 2)}</b>${c.ok ? "" : "<br>blocked: a child has Σh &lt; min_child_weight"}`); });
        hit.addEventListener("pointerleave", () => tip.hide());
      });
      // gamma line
      if (st.gamma > 0 && st.gamma < maxG) {
        S("line", { x1: M.l, x2: W - M.r, y1: gS(st.gamma), y2: gS(st.gamma), style: "stroke:var(--crit);stroke-dasharray:4 3" }, s);
        const t = S("text", { x: W - M.r, y: gS(st.gamma) - 4, "text-anchor": "end", style: "fill:var(--crit)" }, s); t.textContent = "γ";
      }
      // selected split + leaf weights
      if (sel) {
        const sx = x(sel.thr);
        S("line", { x1: sx, x2: sx, y1: M.t, y2: H - M.b, style: "stroke:var(--accent);stroke-width:2;stroke-dasharray:5 4" }, s);
        const leafY = (w) => yS(cls ? 1 / (1 + Math.exp(-w)) : pred0 + w);
        S("line", { x1: M.l, x2: sx, y1: leafY(sel.wl), y2: leafY(sel.wl), style: "stroke:var(--s2);stroke-width:2" }, s);
        S("line", { x1: sx, x2: W - M.r, y1: leafY(sel.wr), y2: leafY(sel.wr), style: "stroke:var(--s2);stroke-width:2" }, s);
      }
      S("line", { x1: M.l, x2: W - M.r, y1: yS(pred0), y2: yS(pred0), style: "stroke:var(--faint);stroke-dasharray:2 3" }, s);
      xs.forEach((xv, i) => {
        S("circle", { cx: x(xv), cy: yS(y[i]), r: 5, style: "fill:var(--s1);stroke:var(--surface);stroke-width:2" }, s);
      });
      const read = body.querySelector("#g-read");
      if (sel) {
        const take = sel.ok && sel.gain > 0;
        read.innerHTML = `
          <div class="stat"><b>${fmt(sel.thr, 2)}</b><span>split x &lt; t</span></div>
          <div class="stat"><b>${fmt(sel.GL, 2)} / ${fmt(sel.HL, 2)}</b><span>G<sub>L</sub> / H<sub>L</sub></span></div>
          <div class="stat"><b>${fmt(sel.GR, 2)} / ${fmt(sel.HR, 2)}</b><span>G<sub>R</sub> / H<sub>R</sub></span></div>
          <div class="stat"><b>${fmt(sel.wl, 3)} | ${fmt(sel.wr, 3)}</b><span>leaf w* = −G/(H+λ)</span></div>
          <div class="stat ${take ? "good" : "crit"}"><b>${fmt(sel.gain, 2)}</b><span>${take ? "gain ≥ γ: split" : sel.ok ? "gain < γ: not split" : "blocked by min_child_weight"}</span></div>`;
      }
      body.querySelector("#g-note").innerHTML = cls
        ? `Logistic loss: g = p − y and h = p(1−p) = 0.25 at p = 0.5, so each row carries only 0.25 of hessian. With <code>min_child_weight</code> = 1 a child needs at least 4 rows. On rare-positive data, h shrinks further as p → 0, which is why the guide lowers <code>min_child_weight</code> for extreme imbalance. Click a bar to inspect that split; orange lines are the two leaf values (as probabilities).`
        : `Squared error: g = ŷ − y and h = 1, so H is just the row count and <code>min_child_weight</code> is a minimum leaf size. Raising λ shrinks leaf weights toward 0 and penalises small children more than big ones. Click any bar to inspect that split; orange lines are the leaf values (before the learning rate).`;
    }
    draw();
  });

  /* ================= Order invariance (Module 1) ================= */
  XFE.sim("order", function (el) {
    const body = simShell(el, "Simulator", "Same splits under any monotone transform");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="o-chart"></div><div class="controls" id="o-ctl"></div></div><div class="readout" id="o-read"></div><p class="sim-note" id="o-note"></p>`;
    const r = rng(11);
    const n = 120;
    const raw = [], y = [];
    for (let i = 0; i < n; i++) {
      const v = Math.exp(1.2 + r.normal() * 0.9); // skewed flow
      raw.push(v); y.push(v > 9 ? 1 : 0);
      if (r() < 0.08) y[i] = 1 - y[i];
    }
    const mu = XFE.mean(raw), sd = Math.sqrt(XFE.mean(raw.map((v) => (v - mu) ** 2)));
    const T = {
      raw: ["raw x", (v) => v],
      log: ["log(x)", (v) => Math.log(v)],
      sq: ["x²", (v) => v * v],
      z: ["z-score", (v) => (v - mu) / sd],
      rank: ["rank", null],
      bad: ["(x − 8)²  ✗ not monotone", (v) => (v - 8) ** 2],
    };
    const order = raw.map((v, i) => i).sort((a, b) => raw[a] - raw[b]);
    const rank = new Array(n); order.forEach((i, k) => (rank[i] = k));
    let mode = "raw";
    const ctl = body.querySelector("#o-ctl");
    const sel = document.createElement("div"); sel.className = "ctl";
    sel.innerHTML = `<label for="o-t"><span>Transform applied to feature</span></label><select id="o-t" style="font:inherit;padding:6px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg)">${Object.entries(T).map(([k, v]) => `<option value="${k}">${v[0]}</option>`).join("")}</select>`;
    ctl.appendChild(sel);
    sel.querySelector("select").addEventListener("change", (e) => { mode = e.target.value; draw(); });
    const wrap = body.querySelector("#o-chart");
    function bestSplit(v) {
      const s = v.map((x, i) => i).sort((a, b) => v[a] - v[b]);
      let best = null; let G1 = 0, N1 = 0; const tot = y.reduce((a, b) => a + b, 0);
      for (let k = 0; k < n - 1; k++) {
        G1 += y[s[k]]; N1++;
        if (v[s[k]] === v[s[k + 1]]) continue;
        const pL = G1 / N1, pR = (tot - G1) / (n - N1);
        const sse = N1 * pL * (1 - pL) + (n - N1) * pR * (1 - pR);
        if (!best || sse < best.sse) best = { sse, thr: (v[s[k]] + v[s[k + 1]]) / 2, left: new Set(s.slice(0, k + 1)) };
      }
      return best;
    }
    const baseSplit = bestSplit(raw);
    function draw() {
      const v = mode === "rank" ? rank.slice() : raw.map(T[mode][1]);
      const b = bestSplit(v);
      const same = b.left.size === baseSplit.left.size && [...b.left].every((i) => baseSplit.left.has(i));
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const h2 = 200;
      const s = svg(wrap, W, h2, "Rows placed on the transformed feature axis");
      let lo = Math.min(...v), hi = Math.max(...v);
      const x = scale(lo, hi, M.l, W - M.r);
      axes(s, { x, y: (q) => q, w: W, h: h2, m: M, xt: ticks(lo, hi, 6), xf: (q) => (Math.abs(q) >= 1000 ? (q / 1000).toFixed(0) + "k" : +q.toFixed(2)), yt: [] });
      v.forEach((xv, i) => {
        const yy = (y[i] ? 50 : 110) + ((i * 37) % 30);
        S("circle", { cx: x(xv), cy: yy, r: 4, style: `fill:${b.left.has(i) ? "var(--s1)" : "var(--s2)"};stroke:var(--surface);stroke-width:1.5` }, s);
      });
      const tx = S("text", { x: 4, y: 64 }, s); tx.textContent = "y = 1";
      const t0 = S("text", { x: 4, y: 124 }, s); t0.textContent = "y = 0";
      S("line", { x1: x(b.thr), x2: x(b.thr), y1: M.t, y2: h2 - M.b, style: "stroke:var(--accent);stroke-width:2;stroke-dasharray:5 4" }, s);
      body.querySelector("#o-read").innerHTML = `
        <div class="stat"><b>${fmt(b.thr, 3)}</b><span>best threshold (${esc(T[mode][0])})</span></div>
        <div class="stat"><b>${b.left.size} / ${n - b.left.size}</b><span>rows left / right</span></div>
        <div class="stat ${same ? "good" : "crit"}"><b>${same ? "identical" : "different"}</b><span>partition vs raw x</span></div>`;
      body.querySelector("#o-note").innerHTML = same
        ? `The threshold value changes, but the <em>set of rows</em> sent left is exactly the same as for raw x. Blue = left child, orange = right child. Trees only ever ask “is x below t?”, so any strictly increasing transform yields the same partitions, the same gains and the same model.`
        : `A non-monotone transform reorders rows: values far below and far above 8 now land together, so the tree can no longer isolate “x &gt; 9” in one split. This is a genuinely <em>new</em> feature, which is the only kind of transform that changes a tree model.`;
    }
    draw();
  });

  /* ================= Diagonal boundary staircase (Module 1) ================= */
  XFE.sim("staircase", function (el) {
    const body = simShell(el, "Simulator", "Axis-aligned splits vs a diagonal boundary");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="st-chart"></div><div class="controls" id="st-ctl"></div></div><div class="readout" id="st-read"></div><p class="sim-note" id="st-note"></p>`;
    const r = rng(3);
    const mk = (n, seed) => { const rr = rng(seed); const X = [], y = []; for (let i = 0; i < n; i++) { const a = rr(), b = rr(); X.push([a, b]); y.push(a > b ? 1 : 0); } return { X, y }; };
    const train = mk(160, 5), test = mk(2000, 9);
    for (let i = 0; i < train.y.length; i++) if (r() < 0.04) train.y[i] = 1 - train.y[i];
    const st = { trees: 10, depth: 2, diff: false };
    const ctl = body.querySelector("#st-ctl");
    slider(ctl, { id: "st-n", label: "Number of trees", min: 1, max: 100, value: 10, onInput: (v) => { st.trees = v; draw(); } });
    slider(ctl, { id: "st-d", label: "max_depth", min: 1, max: 4, value: 2, onInput: (v) => { st.depth = v; draw(); } });
    toggle(ctl, { id: "st-diff", label: "Add engineered feature <code>a − b</code>", value: false, onChange: (v) => { st.diff = v; draw(); } });
    const wrap = body.querySelector("#st-chart");
    function feats(x) { return st.diff ? [x[0], x[1], x[0] - x[1]] : [x[0], x[1]]; }
    function draw() {
      const m = gbm(train.X.map(feats), train.y, { trees: st.trees, depth: st.depth, eta: 0.3, lambda: 1, objective: "cls" });
      let acc = 0; test.X.forEach((x, i) => { acc += (m.predict(feats(x)) > 0.5 ? 1 : 0) === test.y[i] ? 1 : 0; });
      acc /= test.X.length;
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const size = 340, pad = 30;
      const s = svg(wrap, size + pad + 10, size + pad + 10, "Decision regions learned by the model");
      const N = 44, cell = size / N;
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const a = (i + 0.5) / N, b = (j + 0.5) / N;
        const p = m.predict(feats([a, b]));
        S("rect", { x: pad + i * cell, y: 10 + (N - 1 - j) * cell, width: cell + 0.3, height: cell + 0.3, style: `fill:${p > 0.5 ? "var(--s1)" : "var(--s2)"};opacity:${(0.12 + Math.abs(p - 0.5) * 0.7).toFixed(2)}` }, s);
      }
      S("line", { x1: pad, y1: 10 + size, x2: pad + size, y2: 10, style: "stroke:var(--fg);stroke-width:1.5;stroke-dasharray:5 4" }, s);
      train.X.forEach((x, i) => S("circle", { cx: pad + x[0] * size, cy: 10 + (1 - x[1]) * size, r: 3.2, style: `fill:${train.y[i] ? "var(--s1)" : "var(--s2)"};stroke:var(--surface);stroke-width:1.2` }, s));
      const ta = S("text", { x: pad + size / 2, y: size + pad + 6, "text-anchor": "middle" }, s); ta.textContent = "feature a";
      const tb = S("text", { x: 10, y: 10 + size / 2, "text-anchor": "middle", transform: `rotate(-90 10 ${10 + size / 2})` }, s); tb.textContent = "feature b";
      const used = m.usedFeatures();
      body.querySelector("#st-read").innerHTML = `
        <div class="stat ${acc > 0.97 ? "good" : acc > 0.9 ? "warn" : "crit"}"><b>${XFE.pct(acc, 1)}</b><span>test accuracy</span></div>
        <div class="stat"><b>${m.splits()}</b><span>splits used in total</span></div>
        <div class="stat"><b>${st.diff ? (used.has(2) ? (used.size === 1 ? "a − b only" : "a − b + raw") : "raw only") : "a, b"}</b><span>features the trees split on</span></div>`;
      body.querySelector("#st-note").innerHTML = st.diff
        ? `With <code>a − b</code> available, the first split <code>a − b &lt; 0</code> captures the whole boundary. The remaining trees only chase the 4% label noise. One feature replaced a staircase of splits.`
        : `The true boundary is the dashed diagonal (label = a &gt; b). Every split is horizontal or vertical, so the model builds a staircase: more trees give a finer staircase, but it never generalises cleanly and wastes depth. Turn on <code>a − b</code> to see the difference.`;
    }
    draw();
  });

  /* ================= Linear trend, extrapolation, monotone (Module 1) ================= */
  XFE.sim("linear", function (el) {
    const body = simShell(el, "Simulator", "Staircases, extrapolation and monotone constraints");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="ln-chart"></div><div class="controls" id="ln-ctl"></div></div><div class="readout" id="ln-read"></div><div class="legend" id="ln-leg"></div><p class="sim-note" id="ln-note"></p>`;
    const st = { trees: 40, noise: 4, target: "level", mono: false, n: 60 };
    const ctl = body.querySelector("#ln-ctl");
    slider(ctl, { id: "ln-t", label: "Number of trees", min: 1, max: 200, value: 40, onInput: (v) => { st.trees = v; draw(); } });
    slider(ctl, { id: "ln-noise", label: "Noise (std of y)", min: 0, max: 12, step: 0.5, value: 4, onInput: (v) => { st.noise = v; draw(); } });
    slider(ctl, { id: "ln-n", label: "Training rows", min: 15, max: 200, value: 60, onInput: (v) => { st.n = v; draw(); } });
    seg(ctl, { label: "Target", value: "level", options: [["level", "y (level)"], ["resid", "y − baseline"]], onChange: (v) => { st.target = v; draw(); } });
    toggle(ctl, { id: "ln-m", label: "<code>monotone_constraints</code> = (1) on x", value: false, onChange: (v) => { st.mono = v; draw(); } });
    const wrap = body.querySelector("#ln-chart");
    const tip = tooltip(wrap);
    function draw() {
      const r = rng(21);
      const X = [], y = [];
      for (let i = 0; i < st.n; i++) { const x = r() * 10; X.push([x]); y.push(3 * x + 5 + r.normal() * st.noise); }
      // baseline: least squares line on training data (what a "naive" model or physics gives)
      const mx = XFE.mean(X.map((v) => v[0])), my = XFE.mean(y);
      let sxy = 0, sxx = 0; X.forEach((v, i) => { sxy += (v[0] - mx) * (y[i] - my); sxx += (v[0] - mx) ** 2; });
      const b1 = sxy / sxx, b0 = my - b1 * mx;
      const base = (x) => b0 + b1 * x;
      const tgt = st.target === "resid" ? y.map((v, i) => v - base(X[i][0])) : y;
      const m = gbm(X, tgt, { trees: st.trees, depth: 2, eta: 0.2, lambda: 1, monotone: st.mono && st.target === "level" ? [1] : st.mono ? [0] : null });
      const pred = (x) => m.predict([x]) + (st.target === "resid" ? base(x) : 0);
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const s = svg(wrap, W, H, "Model prediction across and beyond the training range");
      const x = scale(0, 15, M.l, W - M.r), yS = scale(-5, 60, H - M.b, M.t);
      S("rect", { x: x(10), y: M.t, width: x(15) - x(10), height: H - M.b - M.t, style: "fill:var(--warn-soft)" }, s);
      const lab = S("text", { x: x(12.5), y: M.t + 14, "text-anchor": "middle", style: "fill:var(--warn)" }, s); lab.textContent = "no training data here";
      axes(s, { x, y: yS, w: W, h: H, m: M, xt: ticks(0, 15, 6), yt: ticks(0, 60, 4), xl: "x (e.g. demand driver)", yl: "y" });
      S("path", { d: path([[x(0), yS(5)], [x(15), yS(50)]]), style: "stroke:var(--faint);stroke-width:1.5;stroke-dasharray:4 4;fill:none" }, s);
      X.forEach((v, i) => S("circle", { cx: x(v[0]), cy: yS(y[i]), r: 3.5, style: "fill:var(--s1);opacity:.55" }, s));
      const pts = []; for (let k = 0; k <= 300; k++) { const xv = (k / 300) * 15; pts.push([x(xv), yS(pred(xv))]); }
      S("path", { d: path(pts), style: "stroke:var(--s2);stroke-width:2.2;fill:none" }, s);
      // metrics
      const rr = rng(99); let inE = 0, outE = 0, ni = 0, no = 0, nonMono = 0, prev = -Infinity;
      for (let k = 0; k < 400; k++) { const xv = rr() * 15; const e = (pred(xv) - (3 * xv + 5)) ** 2; if (xv <= 10) { inE += e; ni++; } else { outE += e; no++; } }
      for (let k = 0; k <= 200; k++) { const v = pred((k / 200) * 10); if (v < prev - 1e-9) nonMono++; prev = v; }
      body.querySelector("#ln-read").innerHTML = `
        <div class="stat"><b>${fmt(Math.sqrt(inE / ni), 2)}</b><span>RMSE vs truth, x ≤ 10</span></div>
        <div class="stat ${Math.sqrt(outE / no) > 5 ? "crit" : "good"}"><b>${fmt(Math.sqrt(outE / no), 2)}</b><span>RMSE vs truth, x &gt; 10</span></div>
        <div class="stat ${nonMono ? "warn" : "good"}"><b>${nonMono}</b><span>downward wiggles in x ≤ 10</span></div>`;
      body.querySelector("#ln-leg").innerHTML = `<span><i class="dot" style="background:var(--s1)"></i>training rows</span><span><i style="background:var(--s2)"></i>model prediction</span><span><i style="background:var(--faint)"></i>true relationship y = 3x + 5</span>`;
      body.querySelector("#ln-note").innerHTML = st.target === "resid"
        ? `The trees now model only what the baseline misses. The linear part is carried by the baseline, so the prediction keeps rising past x = 10. ${st.mono ? "(The monotone constraint is applied to the residual model, where it is not meaningful, so it is ignored here.)" : ""}`
        : st.mono
          ? `With a monotone constraint the curve can only step upward: noise can no longer pull it into downward wiggles. The constraint adds no information, so the line still goes flat past x = 10.`
          : `The trees approximate y = 3x with a staircase and go flat past the last training value: leaves are constants, so predictions cannot leave the training range. Raise the noise and lower the rows to watch noisy downward wiggles appear, then try the monotone constraint or switch the target to y − baseline.`;
    }
    draw();
  });

  /* ================= Histogram binning (Module 0/1) ================= */
  XFE.sim("binning", function (el) {
    const body = simShell(el, "Simulator", "Histogram binning: where max_bin puts its cut points");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="b-chart"></div><div class="controls" id="b-ctl"></div></div><div class="readout" id="b-read"></div><p class="sim-note" id="b-note"></p>`;
    // three pressure zones with different setpoints; alarm label = reading below own setpoint by > 0.4 psi
    const r = rng(41);
    const SP = [42, 55, 71];
    const rows = [];
    for (let i = 0; i < 3000; i++) {
      const z = i % 3, sp = SP[z];
      const wide = r() < 0.55; // most of the time the zone is far from setpoint (filling/drawing)
      const p = wide ? sp + (r() - 0.35) * 40 : sp + r.normal() * 0.9;
      rows.push({ z, p, dev: p - sp, y: p < sp - 0.4 ? 1 : 0 });
    }
    const st = { bins: 32, feat: "raw" };
    const ctl = body.querySelector("#b-ctl");
    slider(ctl, { id: "b-n", label: "max_bin", min: 4, max: 256, value: 32, onInput: (v) => { st.bins = v; draw(); } });
    seg(ctl, { label: "Feature", value: "raw", options: [["raw", "pressure"], ["dev", "pressure − zone setpoint"]], onChange: (v) => { st.feat = v; draw(); } });
    const wrap = body.querySelector("#b-chart");
    function quantileCuts(vals, nb) {
      const s = vals.slice().sort((a, b) => a - b); const cuts = [];
      for (let k = 1; k < nb; k++) { const c = s[Math.floor((k / nb) * s.length)]; if (!cuts.length || c > cuts[cuts.length - 1]) cuts.push(c); }
      return cuts;
    }
    function draw() {
      const vals = rows.map((q) => (st.feat === "raw" ? q.p : q.dev));
      const cuts = quantileCuts(vals, st.bins);
      // best achievable accuracy: raw needs a cut near each setpoint-0.4 (tree can separate zones); dev needs one cut near -0.4
      const targets = st.feat === "raw" ? SP.map((s) => s - 0.4) : [-0.4];
      const nearest = targets.map((t) => cuts.reduce((b, c) => (Math.abs(c - t) < Math.abs(b - t) ? c : b), Infinity));
      let correct = 0;
      rows.forEach((q) => {
        const v = st.feat === "raw" ? q.p : q.dev;
        const c = st.feat === "raw" ? nearest[q.z] : nearest[0];
        correct += (v < c ? 1 : 0) === q.y ? 1 : 0;
      });
      const acc = correct / rows.length;
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const s = svg(wrap, W, 230, "Bin cut points over the feature distribution");
      const lo = st.feat === "raw" ? 15 : -30, hi = st.feat === "raw" ? 100 : 30;
      const x = scale(lo, hi, M.l, W - M.r);
      const nb = 85, hist = new Array(nb).fill(0);
      vals.forEach((v) => { const k = Math.floor(((v - lo) / (hi - lo)) * nb); if (k >= 0 && k < nb) hist[k]++; });
      const mh = Math.max(...hist); const yS = scale(0, mh, 196, 40);
      axes(s, { x, y: yS, w: W, h: 230, m: { l: M.l, r: M.r, t: 30, b: 34 }, xt: ticks(lo, hi, 8), yt: [] });
      hist.forEach((c, k) => { const x0 = x(lo + (k / nb) * (hi - lo)); S("rect", { x: x0 + 0.5, y: yS(c), width: Math.max(0, (W - M.l - M.r) / nb - 1), height: 196 - yS(c), style: "fill:var(--s1);opacity:.35" }, s); });
      cuts.forEach((c) => { if (c >= lo && c <= hi) S("line", { x1: x(c), x2: x(c), y1: 26, y2: 196, style: "stroke:var(--fg);stroke-width:.8;opacity:.55" }, s); });
      targets.forEach((t) => { S("line", { x1: x(t), x2: x(t), y1: 16, y2: 196, style: "stroke:var(--crit);stroke-width:2" }, s); const tt = S("text", { x: x(t), y: 12, "text-anchor": "middle", style: "fill:var(--crit)" }, s); tt.textContent = "needed"; });
      const miss = targets.map((t, i) => Math.abs(nearest[i] - t));
      body.querySelector("#b-read").innerHTML = `
        <div class="stat"><b>${cuts.length}</b><span>distinct cut points</span></div>
        <div class="stat ${Math.max(...miss) < 0.15 ? "good" : Math.max(...miss) < 0.5 ? "warn" : "crit"}"><b>${fmt(Math.max(...miss), 2)} psi</b><span>worst gap: needed vs nearest cut</span></div>
        <div class="stat ${acc > 0.99 ? "good" : acc > 0.97 ? "warn" : "crit"}"><b>${XFE.pct(acc, 1)}</b><span>best accuracy using these cuts</span></div>`;
      body.querySelector("#b-note").innerHTML = st.feat === "raw"
        ? `Three zones run at different setpoints (42, 55, 71 psi). The alarm fires 0.4 psi below each one, so a tree on raw pressure needs a cut close to three different values (red), plus splits to tell zones apart. Quantile cuts (grey) are spread over the whole range, so at low <code>max_bin</code> the nearest cut can be over a psi away.`
        : `The deviation feature puts every zone's critical region on top of each other near 0, where the data is dense. Quantile bins concentrate there automatically, so even a small <code>max_bin</code> lands a cut right where it matters, and one split serves all zones.`;
    }
    draw();
  });

  /* ================= Retransformation bias (Module 1) ================= */
  XFE.sim("logbias", function (el) {
    const body = simShell(el, "Simulator", "Training on log1p(y), reporting on y");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="lb-chart"></div><div class="controls" id="lb-ctl"></div></div><div class="readout" id="lb-read"></div><p class="sim-note">A perfect model trained with squared error on <code>log1p(y)</code> predicts the mean of log1p(y). Back-transforming with <code>expm1</code> gives roughly the <em>median</em> of y, not the mean. The gap grows with the spread of the target. Sum those predictions over a month of daily flow and the total comes out low by the bias shown.</p>`;
    const st = { sigma: 0.8 };
    const ctl = body.querySelector("#lb-ctl");
    slider(ctl, { id: "lb-s", label: "Spread of log(y) (σ)", min: 0.1, max: 1.6, step: 0.05, value: 0.8, onInput: (v) => { st.sigma = v; draw(); } });
    const wrap = body.querySelector("#lb-chart");
    function draw() {
      const r = rng(5); const ys = [];
      for (let i = 0; i < 4000; i++) ys.push(Math.exp(3 + r.normal() * st.sigma));
      const mean = XFE.mean(ys);
      const back = Math.expm1(XFE.mean(ys.map((v) => Math.log1p(v))));
      const sorted = ys.slice().sort((a, b) => a - b); const med = sorted[2000];
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const s = svg(wrap, W, 230, "Distribution of y with mean and back-transformed prediction");
      const hi = sorted[Math.floor(0.985 * ys.length)];
      const x = scale(0, hi, M.l, W - M.r);
      const nb = 60, hist = new Array(nb).fill(0);
      ys.forEach((v) => { const k = Math.floor((v / hi) * nb); if (k < nb) hist[k]++; });
      const yS = scale(0, Math.max(...hist), 196, 30);
      axes(s, { x, y: yS, w: W, h: 230, m: { l: M.l, r: M.r, t: 30, b: 34 }, xt: ticks(0, hi, 6), xf: (v) => Math.round(v), yt: [] });
      hist.forEach((c, k) => S("rect", { x: x((k / nb) * hi) + 0.5, y: yS(c), width: Math.max(0, (W - M.l - M.r) / nb - 1), height: 196 - yS(c), style: "fill:var(--s1);opacity:.4" }, s));
      [[mean, "var(--s3)", "true mean"], [back, "var(--s2)", "expm1(mean log1p)"]].forEach(([v, c, l], i) => {
        S("line", { x1: x(v), x2: x(v), y1: 24, y2: 196, style: `stroke:${c};stroke-width:2.5` }, s);
        const t = S("text", { x: x(v) + (i ? -4 : 4), y: 20 + i * 0, "text-anchor": i ? "end" : "start", style: "fill:var(--fg)" }, s); t.textContent = l;
      });
      const bias = back / mean - 1;
      body.querySelector("#lb-read").innerHTML = `
        <div class="stat"><b>${fmt(mean, 1)}</b><span>true mean of y</span></div>
        <div class="stat"><b>${fmt(back, 1)}</b><span>back-transformed prediction</span></div>
        <div class="stat"><b>${fmt(med, 1)}</b><span>median of y</span></div>
        <div class="stat ${Math.abs(bias) > 0.1 ? "crit" : Math.abs(bias) > 0.03 ? "warn" : "good"}"><b>${XFE.pct(bias, 1)}</b><span>bias of totals</span></div>`;
    }
    draw();
  });

  /* ================= Boosting round by round (plain-English page) ================= */
  XFE.sim("rounds", function (el) {
    const body = simShell(el, "Step through", "Boosting one tree at a time");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="rd-chart"></div><div class="controls" id="rd-ctl"></div></div><div class="readout" id="rd-read"></div><div class="legend" id="rd-leg"></div><div class="callout key" id="rd-story" style="margin:0"></div>`;
    // ten summer days: afternoon temperature vs that day's irrigation demand (ML/day)
    const temp = [9, 12, 14, 17, 19, 22, 24, 27, 29, 32];
    const demand = [21, 23, 22, 25, 27, 31, 33, 38, 41, 44];
    const n = temp.length;
    const st = { eta: 0.5, pred: [], history: [], trees: [] };
    const ctl = body.querySelector("#rd-ctl");
    const add = document.createElement("button"); add.className = "btn"; add.type = "button"; add.textContent = "Add one tree";
    const add5 = document.createElement("button"); add5.className = "btn ghost"; add5.type = "button"; add5.textContent = "Add 5 trees";
    const reset = document.createElement("button"); reset.className = "btn ghost"; reset.type = "button"; reset.textContent = "Start over";
    const row = document.createElement("div"); row.style.cssText = "display:flex;gap:8px;flex-wrap:wrap"; row.append(add, add5, reset);
    ctl.appendChild(row);
    slider(ctl, { id: "rd-eta", label: "Learning rate (eta): how much of each correction to keep", min: 0.1, max: 1, step: 0.1, value: 0.5, onInput: (v) => { st.eta = v; start(); } });
    const wrap = body.querySelector("#rd-chart");
    const tip = tooltip(wrap);
    const rmse = () => Math.sqrt(XFE.mean(demand.map((y, i) => (y - st.pred[i]) ** 2)));
    function start() {
      const base = XFE.mean(demand);
      st.pred = demand.map(() => base); st.trees = []; st.history = [rmse()];
      draw();
    }
    function step() {
      const r = demand.map((y, i) => y - st.pred[i]); // what each day still needs
      let best = null;
      for (let k = 0; k < n - 1; k++) {
        const L = r.slice(0, k + 1), R = r.slice(k + 1);
        const mL = XFE.mean(L), mR = XFE.mean(R);
        const sse = L.reduce((s, v) => s + (v - mL) ** 2, 0) + R.reduce((s, v) => s + (v - mR) ** 2, 0);
        if (!best || sse < best.sse) best = { sse, thr: (temp[k] + temp[k + 1]) / 2, mL, mR, nL: L.length, nR: R.length };
      }
      st.pred = st.pred.map((p, i) => p + st.eta * (temp[i] < best.thr ? best.mL : best.mR));
      st.trees.push(best); st.history.push(rmse());
    }
    add.addEventListener("click", () => { step(); draw(); });
    add5.addEventListener("click", () => { for (let i = 0; i < 5; i++) step(); draw(); });
    reset.addEventListener("click", start);
    function draw() {
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const Hh = 300; const s = svg(wrap, W, Hh, "Daily demand against temperature with the model's current prediction");
      const x = scale(6, 35, M.l, W - M.r), yS = scale(15, 50, Hh - M.b, M.t);
      axes(s, { x, y: yS, w: W, h: Hh, m: M, xt: [10, 15, 20, 25, 30, 35], xf: (v) => v + "°C", yt: [20, 30, 40, 50], xl: "afternoon temperature", yl: "irrigation demand (ML/day)" });
      // prediction as a step line across temperature
      const predAt = (t) => { let p = XFE.mean(demand); st.trees.forEach((tr) => { p += st.eta * (t < tr.thr ? tr.mL : tr.mR); }); return p; };
      const pts = []; for (let k = 0; k <= 290; k++) { const t = 6 + (k / 290) * 29; pts.push([x(t), yS(predAt(t))]); }
      S("path", { d: path(pts), style: "stroke:var(--s2);stroke-width:2.4;fill:none" }, s);
      temp.forEach((t, i) => {
        S("line", { x1: x(t), x2: x(t), y1: yS(demand[i]), y2: yS(st.pred[i]), style: "stroke:var(--crit);stroke-width:1.5;stroke-dasharray:3 2" }, s);
        const c = S("circle", { cx: x(t), cy: yS(demand[i]), r: 6, style: "fill:var(--s1);stroke:var(--surface);stroke-width:2" }, s);
        c.addEventListener("pointermove", (ev) => { const q = pt(s, ev); tip.show(q.px, q.py, `day ${i + 1}: ${t} °C<br>actual ${demand[i]} · predicted ${fmt(st.pred[i], 1)}<br>still off by ${fmt(demand[i] - st.pred[i], 1)}`); });
        c.addEventListener("pointerleave", () => tip.hide());
      });
      const last = st.trees[st.trees.length - 1];
      if (last) S("line", { x1: x(last.thr), x2: x(last.thr), y1: M.t, y2: Hh - M.b, style: "stroke:var(--accent);stroke-width:1.5;stroke-dasharray:5 4" }, s);
      const start0 = st.history[0], now = st.history[st.history.length - 1];
      body.querySelector("#rd-read").innerHTML = `
        <div class="stat"><b>${st.trees.length}</b><span>trees so far</span></div>
        <div class="stat"><b>${fmt(now, 2)}</b><span>typical miss (RMSE, ML/day)</span></div>
        <div class="stat ${st.trees.length ? "good" : ""}"><b>${st.trees.length ? "−" + XFE.pct(1 - now / start0, 0) : "–"}</b><span>error removed vs. the first guess</span></div>`;
      body.querySelector("#rd-leg").innerHTML = `<span><i class="dot" style="background:var(--s1)"></i>actual demand on each day</span><span><i style="background:var(--s2)"></i>model's prediction</span><span><i style="background:var(--crit)"></i>what is still wrong (the residual)</span>`;
      const story = body.querySelector("#rd-story");
      if (!last) {
        story.innerHTML = `<span class="label">Round 0: the first guess</span><p>Before any trees, the model predicts the same number for every day: the average demand, ${fmt(XFE.mean(demand), 1)} ML/day. Hot days are under-predicted and cool days over-predicted. The red dashes show how far off each day is. Press <b>Add one tree</b>.</p>`;
      } else {
        const k = st.trees.length;
        story.innerHTML = `<span class="label">Round ${k}: what tree ${k} did</span><p>Tree ${k} looked at what every day was still missing and asked one question: <b>“is the temperature below ${fmt(last.thr, 1)} °C?”</b> On average the ${last.nL} cooler days were ${last.mL < 0 ? "over" : "under"}-predicted by ${fmt(Math.abs(last.mL), 2)} and the ${last.nR} warmer days ${last.mR < 0 ? "over" : "under"}-predicted by ${fmt(Math.abs(last.mR), 2)}. The tree nudged each group by that amount times the learning rate (${st.eta}), so ${last.mL < 0 ? "down" : "up"} ${fmt(Math.abs(st.eta * last.mL), 2)} on the cool side and ${last.mR < 0 ? "down" : "up"} ${fmt(Math.abs(st.eta * last.mR), 2)} on the warm side.</p><p>${k < 4 ? "Keep adding trees. Each one fixes part of what is left." : now / start0 < 0.25 ? "Most of the error is gone. Later trees chase smaller and smaller leftovers, and on real data some of those leftovers are just noise. That is why early stopping and regularisation exist." : "Each new tree fixes part of what the earlier trees left behind."}</p>`;
      }
    }
    start();
  });

  /* ================= One row's loss: gradient, Hessian, Newton step (Module 0) ================= */
  XFE.sim("curvature", function (el) {
    const body = simShell(el, "Simulator", "One row's loss: slope (gradient), curvature (Hessian) and the step they imply");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="cv-chart"></div><div class="controls" id="cv-ctl"></div></div><div class="readout" id="cv-read"></div><div class="legend" id="cv-leg"></div><p class="sim-note" id="cv-note"></p>`;
    const sig = (z) => 1 / (1 + Math.exp(-z));
    const OBJ = {
      reg: {
        lo: 20, hi: 48, m0: 26, xl: "prediction ŷ (ML/day)", y: 34,
        L: (m, y) => 0.5 * (m - y) ** 2, g: (m, y) => m - y, h: () => 1,
        show: (m) => fmt(m, 2), unit: "prediction (ML/day) before → after",
      },
      cls: {
        lo: -6, hi: 6, m0: -3, xl: "margin m (log-odds of failure)", y: 1,
        L: (m, y) => (y ? Math.log1p(Math.exp(-m)) : Math.log1p(Math.exp(m))), g: (m, y) => sig(m) - y, h: (m) => sig(m) * (1 - sig(m)),
        show: (m) => fmt(sig(m), 3), unit: "probability p before → after",
      },
      poi: {
        lo: -1.5, hi: 3, m0: 0, xl: "margin m = log(μ), μ = expected breaks per month", y: 3,
        L: (m, y) => Math.exp(m) - y * m, g: (m, y) => Math.exp(m) - y, h: (m) => Math.exp(m),
        show: (m) => fmt(Math.exp(m), 2), unit: "expected count μ before → after",
      },
    };
    const st = { obj: "reg", y: 34, m: 26, lambda: 0 };
    const ctl = body.querySelector("#cv-ctl");
    const wrap = body.querySelector("#cv-chart");
    let mSlider = null;
    function buildControls() {
      ctl.innerHTML = "";
      const o = OBJ[st.obj];
      seg(ctl, { label: "Objective", value: st.obj, options: [["reg", "squared error"], ["cls", "logistic"], ["poi", "Poisson"]], onChange: (v) => { st.obj = v; st.y = OBJ[v].y; st.m = OBJ[v].m0; buildControls(); draw(); } });
      if (st.obj === "cls") seg(ctl, { label: "Actual label y", value: String(st.y), options: [["1", "y = 1 (failed)"], ["0", "y = 0 (ran fine)"]], onChange: (v) => { st.y = +v; draw(); } });
      const stepSize = (o.hi - o.lo) / 200;
      mSlider = slider(ctl, { id: "cv-m", label: "Current prediction (where the model is now)", min: o.lo, max: o.hi, step: stepSize, value: st.m, fmt: (v) => fmt(v, 2), onInput: (v) => { st.m = v; draw(); } });
      slider(ctl, { id: "cv-lam", label: "lambda (adds to h, widens the bowl)", min: 0, max: 5, step: 0.1, value: st.lambda, onInput: (v) => { st.lambda = v; draw(); } });
      const row = document.createElement("div"); row.style.cssText = "display:flex;gap:8px;flex-wrap:wrap";
      const go = document.createElement("button"); go.className = "btn"; go.type = "button"; go.textContent = "Take the step";
      const rs = document.createElement("button"); rs.className = "btn ghost"; rs.type = "button"; rs.textContent = "Reset";
      go.addEventListener("click", () => {
        const g = o.g(st.m, st.y), h = o.h(st.m, st.y);
        st.m = XFE.clamp(st.m - g / (h + st.lambda), o.lo, o.hi); mSlider.set(+st.m.toFixed(4)); draw();
      });
      rs.addEventListener("click", () => { st.m = o.m0; mSlider.set(st.m); draw(); });
      row.append(go, rs); ctl.appendChild(row);
    }
    function draw() {
      const o = OBJ[st.obj], y = st.y, m0 = st.m;
      const L0 = o.L(m0, y), g = o.g(m0, y), h = o.h(m0, y), hl = h + st.lambda;
      const step = -g / hl, target = m0 + step;
      const N = 240, xs = [];
      for (let k = 0; k <= N; k++) xs.push(o.lo + (k / N) * (o.hi - o.lo));
      const curve = xs.map((m) => o.L(m, y));
      const cMin = Math.min(...curve), cMax = Math.max(...curve);
      const pad = (cMax - cMin) * 0.08;
      const yLo = cMin - pad, yHi = cMax + pad;
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const s = svg(wrap, W, H, "Loss for one row against the prediction, with its tangent line and second-order approximation");
      const x = scale(o.lo, o.hi, M.l, W - M.r), yS = scale(yLo, yHi, H - M.b, M.t);
      axes(s, { x, y: yS, w: W, h: H, m: M, xt: ticks(o.lo, o.hi, 6), yt: ticks(Math.max(0, yLo), yHi, 4), yf: (v) => +v.toFixed(2), xl: o.xl, yl: "loss for this row" });
      const defs = S("defs", null, s);
      const cp = S("clipPath", { id: "cv-clip" }, defs);
      S("rect", { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b }, cp);
      const g2 = S("g", { "clip-path": "url(#cv-clip)" }, s);
      // true loss
      S("path", { d: path(xs.map((m, i) => [x(m), yS(curve[i])])), style: "stroke:var(--s1);stroke-width:2.6;fill:none" }, g2);
      // second-order approximation (what XGBoost minimises), including lambda
      const q = (m) => L0 + g * (m - m0) + 0.5 * hl * (m - m0) ** 2;
      S("path", { d: path(xs.map((m) => [x(m), yS(XFE.clamp(q(m), yLo - 10 * (yHi - yLo), yHi + 10 * (yHi - yLo)))])), style: "stroke:var(--s2);stroke-width:2.2;stroke-dasharray:6 4;fill:none" }, g2);
      // tangent line (gradient only)
      const tl = (m) => L0 + g * (m - m0);
      S("path", { d: path([[x(o.lo), yS(tl(o.lo))], [x(o.hi), yS(tl(o.hi))]]), style: "stroke:var(--s3);stroke-width:1.6;fill:none" }, g2);
      // step arrow along the bottom
      const yArrow = H - M.b - 10;
      const tx = XFE.clamp(target, o.lo, o.hi);
      S("line", { x1: x(m0), x2: x(tx), y1: yArrow, y2: yArrow, style: "stroke:var(--accent);stroke-width:2.4" }, g2);
      const dir = target >= m0 ? 1 : -1;
      if (Math.abs(x(tx) - x(m0)) > 8) S("path", { d: `M${x(tx)},${yArrow} l${-8 * dir},-5 l0,10 z`, style: "fill:var(--accent)" }, g2);
      // markers
      S("line", { x1: x(m0), x2: x(m0), y1: M.t, y2: H - M.b, style: "stroke:var(--faint);stroke-dasharray:2 3" }, g2);
      if (target >= o.lo && target <= o.hi) {
        S("line", { x1: x(target), x2: x(target), y1: M.t, y2: H - M.b, style: "stroke:var(--accent);stroke-dasharray:4 3" }, g2);
        S("circle", { cx: x(target), cy: yS(q(target)), r: 5, style: "fill:var(--s2);stroke:var(--surface);stroke-width:2" }, g2);
        S("circle", { cx: x(target), cy: yS(o.L(target, y)), r: 5, style: "fill:var(--accent);stroke:var(--surface);stroke-width:2" }, g2);
      } else {
        const t = S("text", { x: dir > 0 ? W - M.r - 4 : M.l + 4, y: yArrow - 8, "text-anchor": dir > 0 ? "end" : "start", style: "fill:var(--accent)" }, s);
        t.textContent = "step runs off the chart →".replace("→", dir > 0 ? "→" : "←");
      }
      S("circle", { cx: x(m0), cy: yS(L0), r: 6.5, style: "fill:var(--fg);stroke:var(--surface);stroke-width:2" }, g2);
      const Lafter = o.L(target, y);
      body.querySelector("#cv-read").innerHTML = `
        <div class="stat"><b>${fmt(g, 3)}</b><span>gradient g (slope here)</span></div>
        <div class="stat"><b>${fmt(h, 4)}</b><span>Hessian h (curvature here)</span></div>
        <div class="stat"><b>${(step >= 0 ? "+" : "") + fmt(step, 3)}</b><span>step −g/(h + λ)</span></div>
        <div class="stat"><b>${o.show(m0)} → ${isFinite(target) ? o.show(target) : "–"}</b><span>${o.unit}</span></div>
        <div class="stat ${Lafter < L0 ? "good" : "crit"}"><b>${fmt(L0, 3)} → ${fmt(Lafter, 3)}</b><span>true loss before → after</span></div>`;
      body.querySelector("#cv-leg").innerHTML = `<span><i class="dot" style="background:var(--fg)"></i>current prediction</span><span><i style="background:var(--s1)"></i>true loss for this row</span><span><i style="background:var(--s3)"></i>tangent: uses g only</span><span><i style="background:var(--s2)"></i>bowl XGBoost builds from g and h (+λ)</span><span><i style="background:var(--accent)"></i>the step to the bowl's bottom</span>`;
      let note;
      if (st.obj === "reg") {
        note = `Squared error is already a parabola, so the orange bowl sits exactly on the blue curve and h = 1 everywhere. One step lands on y = ${y} exactly: −g/h = ${fmt(-g, 2)} is just the residual. Raise λ and the bowl gets wider than the real loss, so the step stops short. That is shrinkage.`;
      } else if (st.obj === "cls") {
        const p = sig(m0);
        note = `Logistic: g = p − y = ${fmt(g, 3)} and h = p(1 − p) = ${fmt(h, 4)}. ` +
          (h < 0.12
            ? `The model is confident here (p = ${fmt(p, 3)}), so the curve is almost flat or almost straight, h is tiny and the bowl is very wide. ${(y === 1) === (p > 0.5) ? "The row is right and barely asks for anything." : `The row is wrong <em>and</em> confident, so it asks for a huge jump of ${fmt(step, 1)} log-odds. Alone that would be reckless; in a real leaf its small h means its vote counts for little, and λ or <code>max_delta_step</code> cap the step. Try λ = 1.`}`
            : `Near p = 0.5 the curve bends the most (h peaks at 0.25), so the bowl is narrow and the step is moderate.`) +
          ` Note that for a single row with y = ${y} the true loss never bottoms out: it keeps falling as the margin heads to ${y ? "+" : "−"}∞. Leaves pool many rows, which is what gives the sum a real minimum.`;
      } else {
        note = `Poisson (log link): g = μ − y and h = μ. The curvature grows with the predicted count, so rows with large μ get narrow bowls and small, careful steps on the log scale; rows predicted near zero get wide bowls and big steps. XGBoost's built-in <code>count:poisson</code> also multiplies h by e<sup>max_delta_step</sup> (default 0.7), which shortens every step a little. This chart shows the plain maths.`;
      }
      body.querySelector("#cv-note").innerHTML = note;
    }
    buildControls();
    draw();
  });

  /* ---------------- link functions: one leaf value, three starting points ---------------- */
  XFE.sim("linkscale", function (el) {
    const body = simShell(el, "Simulator", "The same leaf value, added to three different starting predictions");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="lk-chart"></div><div class="controls" id="lk-ctl"></div></div><div class="table-wrap"><table id="lk-tab"></table></div><div class="legend" id="lk-leg"></div><p class="sim-note" id="lk-note"></p>`;
    const sig = (z) => 1 / (1 + Math.exp(-z));
    const LINK = {
      id: {
        name: "identity (squared error)", inv: (m) => m, fwd: (a) => a, bases: [5, 15, 25], lo: 0, hi: 32, wMax: 6, w: 3, wStep: 0.1,
        xl: "tree scale = answer scale (ML/day)", yl: "prediction (ML/day)", show: (a) => fmt(a, 1), unit: "ML/day",
      },
      log: {
        name: "log (Poisson, gamma, Tweedie)", inv: (m) => Math.exp(m), fwd: (a) => Math.log(a), bases: [1, 4, 12], lo: -1.2, hi: 3.4, wMax: 1.5, w: 0.4, wStep: 0.01,
        xl: "tree scale: margin m = log(expected breaks)", yl: "expected breaks per month", show: (a) => fmt(a, 2), unit: "breaks",
      },
      logit: {
        name: "logit (logistic)", inv: sig, fwd: (p) => Math.log(p / (1 - p)), bases: [0.02, 0.5, 0.9], lo: -6, hi: 5, wMax: 2.5, w: 1, wStep: 0.05,
        xl: "tree scale: margin m = log-odds of failure", yl: "probability of failure", show: (a) => fmt(a, 3), unit: "probability",
      },
    };
    const st = { link: "log", w: LINK.log.w };
    const ctl = body.querySelector("#lk-ctl"), wrap = body.querySelector("#lk-chart");
    function buildControls() {
      ctl.innerHTML = "";
      seg(ctl, { label: "Link", value: st.link, options: [["id", "identity"], ["log", "log"], ["logit", "logit"]], onChange: (v) => { st.link = v; st.w = LINK[v].w; buildControls(); draw(); } });
      const L = LINK[st.link];
      slider(ctl, { id: "lk-w", label: "Leaf value w (added on the tree scale)", min: -L.wMax, max: L.wMax, step: L.wStep, value: st.w, fmt: (v) => (v >= 0 ? "+" : "") + fmt(v, 2), onInput: (v) => { st.w = v; draw(); } });
      const p = document.createElement("p"); p.className = "sim-note";
      p.textContent = "The leaf adds the same w to all three rows. Watch how far each one moves in real units.";
      ctl.appendChild(p);
    }
    function draw() {
      const L = LINK[st.link], w = st.w;
      const N = 200, xs = [];
      for (let k = 0; k <= N; k++) xs.push(L.lo + (k / N) * (L.hi - L.lo));
      const ys = xs.map(L.inv);
      const yLo = st.link === "id" ? 0 : 0, yHi = st.link === "logit" ? 1 : Math.max(...ys);
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const s = svg(wrap, W, H, "Inverse link curve mapping the tree scale to the answer scale, with three rows moved by the same leaf value");
      const x = scale(L.lo, L.hi, M.l, W - M.r), yS = scale(yLo, yHi, H - M.b, M.t);
      axes(s, { x, y: yS, w: W, h: H, m: M, xt: ticks(L.lo, L.hi, 6), yt: ticks(yLo, yHi, 4), yf: (v) => +v.toFixed(2), xl: L.xl, yl: L.yl });
      const defs = S("defs", null, s);
      const cp = S("clipPath", { id: "lk-clip" }, defs);
      S("rect", { x: M.l, y: M.t - 4, width: W - M.l - M.r, height: H - M.t - M.b + 4 }, cp);
      const g = S("g", { "clip-path": "url(#lk-clip)" }, s);
      S("path", { d: path(xs.map((m, i) => [x(m), yS(ys[i])])), style: "stroke:var(--s1);stroke-width:2.6;fill:none" }, g);
      const cols = ["var(--s2)", "var(--s3)", "var(--accent)"];
      const rows = L.bases.map((a0, i) => {
        const m0 = L.fwd(a0), m1 = m0 + w, a1 = L.inv(m1);
        const c = cols[i], yb = H - M.b - 8 - i * 9;
        // horizontal: the leaf value, identical length for every row
        S("line", { x1: x(m0), x2: x(m1), y1: yb, y2: yb, style: `stroke:${c};stroke-width:3` }, g);
        // vertical: the change on the answer scale
        S("line", { x1: x(m1), x2: x(m1), y1: yS(a0), y2: yS(a1), style: `stroke:${c};stroke-width:3` }, g);
        S("line", { x1: x(m0), x2: x(m1), y1: yS(a0), y2: yS(a0), style: `stroke:${c};stroke-width:1.2;stroke-dasharray:3 3` }, g);
        S("circle", { cx: x(m0), cy: yS(a0), r: 5, style: `fill:var(--surface);stroke:${c};stroke-width:2.4` }, g);
        S("circle", { cx: x(m1), cy: yS(a1), r: 5.5, style: `fill:${c};stroke:var(--surface);stroke-width:2` }, g);
        return { a0, a1, m0, m1 };
      });
      const sign = (v, d) => (v >= 0 ? "+" : "−") + fmt(Math.abs(v), d);
      const d = st.link === "logit" ? 3 : st.link === "log" ? 2 : 1;
      body.querySelector("#lk-tab").innerHTML = `<thead><tr><th>row</th><th>tree scale before → after</th><th>answer before → after</th><th>change in ${L.unit}</th><th>change in %</th></tr></thead><tbody>${rows.map((r, i) =>
        `<tr><td><i class="dot" style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${cols[i]}"></i> ${["low", "middle", "high"][i]}</td><td>${fmt(r.m0, 2)} → ${fmt(r.m1, 2)} (${sign(w, 2)})</td><td>${L.show(r.a0)} → ${L.show(r.a1)}</td><td><b>${sign(r.a1 - r.a0, d)}</b></td><td>${sign((r.a1 / r.a0 - 1) * 100, 0)}%</td></tr>`).join("")}</tbody>`;
      body.querySelector("#lk-leg").innerHTML = `<span><i style="background:var(--s1)"></i>link curve: turns the tree scale into the answer</span><span><i class="dot" style="background:var(--fg)"></i>hollow = before, filled = after the leaf</span>`;
      let note;
      if (st.link === "id") note = `Identity link: the trees add straight onto the answer. Every row moves by exactly ${sign(w, 1)} ML/day, whether it started at 5 or 25. The percentage change is large for the small row and small for the big one.`;
      else if (st.link === "log") note = `Log link: the leaf adds ${sign(w, 2)} on the log scale, which <b>multiplies</b> every row by e<sup>${fmt(w, 2)}</sup> = ×${fmt(Math.exp(w), 3)}. So every row moves by the same <b>percentage</b> (${sign((Math.exp(w) - 1) * 100, 0)}%), but by very different numbers of breaks: ${sign(rows[0].a1 - rows[0].a0, 2)} for the quiet zone, ${sign(rows[2].a1 - rows[2].a0, 2)} for the busy one. No leaf value can ever push a count below zero.`;
      else note = `Logit link: the leaf adds ${sign(w, 2)} to the log-odds. Near p = 0.5 the curve is steep, so the probability moves a lot. Near 0 or 1 it is flat, so the same push barely moves it. This is the same reason h = p(1 − p) is small for confident rows.`;
      body.querySelector("#lk-note").innerHTML = note;
    }
    buildControls();
    draw();
  });

  /* ---------------- how split gain scales with the target's units ---------------- */
  XFE.sim("unitgain", function (el) {
    const body = simShell(el, "Simulator", "Change the target's units and watch the gain of the same split move against gamma");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="ug-chart"></div><div class="controls" id="ug-ctl"></div></div><div class="table-wrap"><table id="ug-tab"></table></div><p class="sim-note" id="ug-note"></p>`;
    const UNITS = [[1, "m³/day (×1)"], [10, "÷10"], [100, "÷100"], [1000, "ML/day (÷1,000)"], [10000, "÷10,000"]];
    const st = { u: 0, gamma: 5, eff: 0.003, n: 100 };
    const LAM = 1;
    const OBJ = [
      { k: "sq", name: "squared error", c: "var(--s1)", gh: (mu, y) => [mu - y, 1], power: "y²" },
      { k: "poi", name: "Poisson", c: "var(--s2)", gh: (mu, y) => [mu - y, mu], power: "y¹" },
      { k: "tw", name: "Tweedie ρ = 1.5", c: "var(--s3)", gh: (mu, y) => [-y / Math.sqrt(mu) + Math.sqrt(mu), 0.5 * y / Math.sqrt(mu) + 0.5 * Math.sqrt(mu)], power: "y^0.5" },
      { k: "gam", name: "gamma loss", c: "var(--accent)", gh: (mu, y) => [1 - y / mu, y / mu], power: "y⁰ (none)" },
    ];
    const ctl = body.querySelector("#ug-ctl"), wrap = body.querySelector("#ug-chart");
    slider(ctl, { id: "ug-u", label: "Target units", min: 0, max: UNITS.length - 1, step: 1, value: st.u, fmt: (v) => UNITS[v][1], onInput: (v) => { st.u = v; draw(); } });
    slider(ctl, { id: "ug-gam", label: "gamma (min_split_loss)", min: -2, max: 6, step: 0.5, value: Math.log10(st.gamma), fmt: (v) => fmtBig(10 ** v), onInput: (v) => { st.gamma = 10 ** v; draw(); } });
    slider(ctl, { id: "ug-eff", label: "How different hot and cool days are", min: 0.001, max: 0.05, step: 0.001, value: st.eff, fmt: (v) => "±" + (v * 100).toFixed(1) + "%", onInput: (v) => { st.eff = v; draw(); } });
    seg(ctl, { label: "Days on each side of the split", value: String(st.n), options: [["100", "100"], ["1000", "1,000"], ["10000", "10,000"]], onChange: (v) => { st.n = +v; draw(); } });
    function fmtBig(v) {
      if (!isFinite(v)) return "–";
      const a = Math.abs(v);
      if (a >= 1e6 || (a > 0 && a < 1e-3)) return v.toExponential(1).replace("e+", "e");
      return a >= 100 ? Math.round(v).toLocaleString("en-US") : +v.toPrecision(3) + "";
    }
    function draw() {
      const div = UNITS[st.u][0];
      const base = 20000 / div, yHot = base * (1 + st.eff), yCool = base * (1 - st.eff);
      // one node, current prediction = the mean for every day; split = hot vs cool
      const res = OBJ.map((o) => {
        const [gH, hH] = o.gh(base, yHot), [gC, hC] = o.gh(base, yCool);
        const GL = st.n * gH, HL = st.n * hH, GR = st.n * gC, HR = st.n * hC;
        const gain = (GL * GL) / (HL + LAM) + (GR * GR) / (HR + LAM) - ((GL + GR) ** 2) / (HL + HR + LAM);
        return Object.assign({ GL, HL, gain }, o);
      });
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const s = svg(wrap, W, H, "Split gain for four objectives on a log scale, compared with the gamma threshold");
      const lo = -8, hi = 10;
      const x = scale(lo, hi, M.l + 92, W - M.r);
      const g = S("g", null, s);
      for (let e = lo; e <= hi; e += 2) {
        S("line", { x1: x(e), x2: x(e), y1: M.t, y2: H - M.b, class: "grid" }, g);
        const t = S("text", { x: x(e), y: H - M.b + 15, "text-anchor": "middle" }, g); t.textContent = "1e" + e;
      }
      const tl = S("text", { x: (M.l + 92 + W - M.r) / 2, y: H - 2, "text-anchor": "middle" }, g); tl.textContent = "split gain (log scale: each grid line is ×100)";
      const gx = x(XFE.clamp(Math.log10(st.gamma), lo, hi));
      S("rect", { x: M.l + 92, y: M.t, width: Math.max(0, gx - M.l - 92), height: H - M.t - M.b, style: "fill:var(--crit, #c0392b);opacity:0.08" }, g);
      S("line", { x1: gx, x2: gx, y1: M.t, y2: H - M.b, style: "stroke:var(--fg);stroke-width:2;stroke-dasharray:5 4" }, g);
      const gt = S("text", { x: gx + 4, y: M.t + 10, "text-anchor": "start" }, g); gt.textContent = "gamma = " + fmtBig(st.gamma);
      const bt = S("text", { x: M.l + 96, y: H - M.b - 6, "text-anchor": "start", style: "fill:var(--muted)" }, g); bt.textContent = "blocked";
      const rowH = (H - M.t - M.b - 20) / res.length;
      res.forEach((r, i) => {
        const yy = M.t + 26 + i * rowH;
        const lab = S("text", { x: M.l + 86, y: yy + 4, "text-anchor": "end" }, g); lab.textContent = r.name;
        const lg = r.gain > 0 ? Math.log10(r.gain) : lo;
        const cx = x(XFE.clamp(lg, lo, hi));
        S("line", { x1: x(lo), x2: cx, y1: yy, y2: yy, style: `stroke:${r.c};stroke-width:3;opacity:0.5` }, g);
        S("circle", { cx, cy: yy, r: 7, style: `fill:${r.gain >= st.gamma ? r.c : "var(--surface)"};stroke:${r.c};stroke-width:2.5` }, g);
      });
      body.querySelector("#ug-tab").innerHTML = `<thead><tr><th>objective</th><th>G on the hot side</th><th>H on the hot side</th><th>gain</th><th>vs gamma</th><th>gain scales with</th></tr></thead><tbody>${res.map((r) =>
        `<tr><td>${r.name}</td><td>${fmtBig(r.GL)}</td><td>${fmtBig(r.HL)}</td><td><b>${fmtBig(r.gain)}</b></td><td>${r.gain >= st.gamma ? "kept" : "<b>blocked</b>"}</td><td>${r.power}</td></tr>`).join("")}</tbody>`;
      const sq = res[0];
      body.querySelector("#ug-note").innerHTML = `Every day is predicted at ${fmtBig(base)} (the average). Hot days are really ${fmtBig(yHot)}, cool days ${fmtBig(yCool)}. Under squared error each hot day's g is ${fmtBig(sq.GL / st.n)} and h is 1, so G = ${fmtBig(sq.GL)} and H = ${fmtBig(sq.HL)}. Move the units slider one step: G shrinks 10×, H stays put, so the gain shrinks 100×. Poisson's H shrinks along with G, so its gain shrinks only 10× per step. The gamma loss's g = 1 − y/μ is a ratio, so changing units changes nothing at all. (λ = 1 here. Once H falls below about 1, λ takes over the denominator, which is why Poisson and Tweedie bend at the smallest units.)`;
    }
    draw();
  });
})();
