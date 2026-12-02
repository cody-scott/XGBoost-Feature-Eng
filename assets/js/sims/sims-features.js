/* Simulators for Module 2 (tabular features): target encoding smoothing and in-sample leakage. */
(function () {
  "use strict";
  const { S, svg, scale, ticks, axes, fmt, rng, simShell, slider, seg, tooltip, pt, pct } = XFE;
  const W = 640, H = 300, M = { l: 46, r: 16, t: 20, b: 36 };

  function auc(scores, y) {
    const idx = scores.map((s, i) => i).sort((a, b) => scores[a] - scores[b]);
    let rankSum = 0, nPos = 0, k = 0;
    while (k < idx.length) {
      let j = k; while (j + 1 < idx.length && scores[idx[j + 1]] === scores[idx[k]]) j++;
      const avgRank = (k + j) / 2 + 1;
      for (let t = k; t <= j; t++) if (y[idx[t]]) { rankSum += avgRank; nPos++; }
      k = j + 1;
    }
    const nNeg = y.length - nPos;
    return nPos && nNeg ? (rankSum - (nPos * (nPos + 1)) / 2) / (nPos * nNeg) : 0.5;
  }
  XFE.auc = auc;

  XFE.sim("te", function (el) {
    const body = simShell(el, "Simulator", "Target encoding: smoothing and the in-sample leak");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="te-chart"></div><div class="controls" id="te-ctl"></div></div><div class="readout" id="te-read"></div><div class="legend" id="te-leg"></div><p class="sim-note" id="te-note"></p>`;
    const st = { m: 20, mode: "oof", signal: "real" };
    const ctl = body.querySelector("#te-ctl");
    slider(ctl, { id: "te-m", label: "Smoothing strength m", min: 0, max: 200, value: 20, onInput: (v) => { st.m = v; draw(); } });
    seg(ctl, { label: "How encodings are computed", value: "oof", options: [["in", "in-sample"], ["oof", "5-fold out-of-fold"]], onChange: (v) => { st.mode = v; draw(); } });
    seg(ctl, { label: "Does the category carry signal?", value: "real", options: [["real", "yes"], ["none", "no (pure ID noise)"]], onChange: (v) => { st.signal = v; draw(); } });
    const wrap = body.querySelector("#te-chart");
    const tip = tooltip(wrap);
    // 150 asset models (categories) with Zipf-like counts; label = failure within 90 days
    function data(signal) {
      const r = rng(signal === "real" ? 17 : 18);
      const cats = [];
      for (let c = 0; c < 150; c++) {
        const n = Math.max(1, Math.round(900 / Math.pow(c + 1, 1.05)));
        const rate = signal === "real" ? XFE.clamp(0.12 + r.normal() * 0.08, 0.01, 0.6) : 0.15;
        cats.push({ c, n, rate });
      }
      const mk = (frac, seed) => {
        const rr = rng(seed); const rows = [];
        cats.forEach((k) => { const nn = Math.max(1, Math.round(k.n * frac)); for (let i = 0; i < nn; i++) rows.push({ c: k.c, y: rr() < k.rate ? 1 : 0, fold: Math.floor(rr() * 5) }); });
        return rows;
      };
      return { cats, train: mk(1, 101), valid: mk(0.4, 202) };
    }
    const D = { real: data("real"), none: data("none") };
    function encode(rows, fitRows, m) {
      const gm = XFE.mean(fitRows.map((q) => q.y));
      const agg = new Map();
      fitRows.forEach((q) => { const a = agg.get(q.c) || { s: 0, n: 0 }; a.s += q.y; a.n++; agg.set(q.c, a); });
      return { gm, enc: (c) => { const a = agg.get(c) || { s: 0, n: 0 }; return a.n + m > 0 ? (a.s + m * gm) / (a.n + m) : gm; }, agg };
    }
    function draw() {
      const d = D[st.signal];
      const full = encode(d.train, d.train, st.m);
      let trainScores;
      if (st.mode === "in") trainScores = d.train.map((q) => full.enc(q.c));
      else {
        const encs = [0, 1, 2, 3, 4].map((f) => encode(d.train, d.train.filter((q) => q.fold !== f), st.m));
        trainScores = d.train.map((q) => encs[q.fold].enc(q.c));
      }
      const validScores = d.valid.map((q) => full.enc(q.c));
      const aTr = auc(trainScores, d.train.map((q) => q.y));
      const aVa = auc(validScores, d.valid.map((q) => q.y));
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const s = svg(wrap, W, H, "Encoded value per category against category size");
      const x = scale(0, Math.log10(1000), M.l, W - M.r), yS = scale(0, 0.7, H - M.b, M.t);
      axes(s, { x, y: yS, w: W, h: H, m: M, xt: [0, 1, 2, 3], xf: (v) => String(Math.pow(10, v)), yt: [0, 0.2, 0.4, 0.6], yf: (v) => pct(v), xl: "rows in category (log scale)", yl: "encoded failure rate" });
      S("line", { x1: M.l, x2: W - M.r, y1: yS(full.gm), y2: yS(full.gm), style: "stroke:var(--faint);stroke-dasharray:4 4" }, s);
      const gl = S("text", { x: M.l + 4, y: yS(full.gm) - 5, "text-anchor": "start" }, s); gl.textContent = "global mean";
      d.cats.forEach((k) => {
        const a = full.agg.get(k.c); if (!a) return;
        const xv = x(Math.log10(a.n) + (k.c % 7) * 0.004);
        const rawMean = a.s / a.n, sm = full.enc(k.c);
        S("line", { x1: xv, x2: xv, y1: yS(Math.min(0.7, rawMean)), y2: yS(Math.min(0.7, sm)), style: "stroke:var(--line);stroke-width:1" }, s);
        S("circle", { cx: xv, cy: yS(Math.min(0.7, rawMean)), r: 3, style: "fill:var(--s2);opacity:.75" }, s);
        const c = S("circle", { cx: xv, cy: yS(Math.min(0.7, sm)), r: 3.6, style: "fill:var(--s1);stroke:var(--surface);stroke-width:1" }, s);
        c.addEventListener("pointermove", (ev) => { const q = pt(s, ev); tip.show(q.px, q.py, `model #${k.c + 1}: n = ${a.n}<br>raw mean ${pct(rawMean, 1)} → encoded ${pct(sm, 1)}${st.signal === "real" ? `<br>true rate ${pct(k.rate, 1)}` : ""}`); });
        c.addEventListener("pointerleave", () => tip.hide());
      });
      const gap = aTr - aVa;
      body.querySelector("#te-read").innerHTML = `
        <div class="stat"><b>${fmt(aTr, 3)}</b><span>train AUC of the encoding</span></div>
        <div class="stat"><b>${fmt(aVa, 3)}</b><span>validation AUC</span></div>
        <div class="stat ${gap > 0.05 ? "crit" : gap > 0.02 ? "warn" : "good"}"><b>${gap >= 0 ? "+" : ""}${fmt(gap, 3)}</b><span>train − validation gap</span></div>`;
      body.querySelector("#te-leg").innerHTML = `<span><i class="dot" style="background:var(--s2)"></i>raw category mean</span><span><i class="dot" style="background:var(--s1)"></i>smoothed encoding (n·mean + m·global)/(n + m)</span>`;
      let note;
      if (st.mode === "in" && st.signal === "none") note = `There is no signal at all, yet the in-sample encoding scores a train AUC well above 0.5. Each row's own label is baked into its feature, and small categories leak the most. The model learns to trust a feature that is pure noise in production. Switch to out-of-fold.`;
      else if (st.mode === "in") note = `In-sample encoding inflates train AUC: each row's label contributes to its own feature. The gap to validation is the leak. Increase <code>m</code> to shrink it, or switch to out-of-fold.`;
      else if (st.signal === "none") note = `Out-of-fold encoding on pure noise: train and validation both sit near 0.5. The model will correctly learn that this feature is useless.`;
      else note = `Out-of-fold encoding keeps train and validation honest. Small categories (left) are pulled toward the global mean; large ones (right) keep their own rate. Set <code>m</code> = 0 to see tiny categories jump to 0% or 100%.`;
      body.querySelector("#te-note").innerHTML = note;
    }
    draw();
  });
})();
