/* Simulators for Modules 4-6: CV schemes, PSI drift, SHAP (exact interventional Shapley), imbalance thresholds. */
(function () {
  "use strict";
  const { S, svg, scale, ticks, axes, path, fmt, rng, simShell, slider, seg, toggle, tooltip, pt, pct, esc } = XFE;
  const W = 640, M = { l: 46, r: 16, t: 20, b: 34 };

  /* ================= CV scheme visualiser ================= */
  XFE.sim("cv", function (el) {
    const body = simShell(el, "Simulator", "Cross-validation schemes against your deployment");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="cv-chart"></div><div class="controls" id="cv-ctl"></div></div><div class="legend" id="cv-leg"></div><div id="cv-find"></div>`;
    const st = { scheme: "expand", gap: 1, future: true, newEnt: false, lags: true };
    const ctl = body.querySelector("#cv-ctl");
    const sel = document.createElement("div"); sel.className = "ctl";
    const schemes = [["random", "Random K-fold"], ["expand", "Expanding window"], ["slide", "Sliding window"], ["group", "Grouped by sensor"], ["grouptime", "Grouped + time"]];
    sel.innerHTML = `<label for="cv-s"><span>Scheme</span></label><select id="cv-s" style="font:inherit;padding:6px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg)">${schemes.map(([v, l]) => `<option value="${v}" ${v === st.scheme ? "selected" : ""}>${l}</option>`).join("")}</select>`;
    ctl.appendChild(sel);
    sel.querySelector("select").addEventListener("change", (e) => { st.scheme = e.target.value; draw(); });
    slider(ctl, { id: "cv-g", label: "Gap / embargo (months)", min: 0, max: 3, value: 1, onInput: (v) => { st.gap = v; draw(); } });
    const h = document.createElement("div"); h.className = "eyebrow"; h.textContent = "Your deployment"; ctl.appendChild(h);
    toggle(ctl, { id: "cv-f", label: "Predicts the future", value: true, onChange: (v) => { st.future = v; draw(); } });
    toggle(ctl, { id: "cv-n", label: "Must work for new sensors", value: false, onChange: (v) => { st.newEnt = v; draw(); } });
    toggle(ctl, { id: "cv-l", label: "Features use lags / labels span days", value: true, onChange: (v) => { st.lags = v; draw(); } });
    const wrap = body.querySelector("#cv-chart");
    const MONTHS = 24, ENT = 6, FOLDS = 5;
    function assign(f, m, e) {
      // returns "train" | "valid" | "gap" | "" (unused)
      if (m >= 21) return "hold";
      if (st.scheme === "random") return ((m * 31 + e * 17) % FOLDS) === f ? "valid" : "train";
      if (st.scheme === "group") return e % FOLDS === f ? "valid" : "train";
      const vStart = 9 + f * 2.4 | 0, vEnd = vStart + 2;
      const inValid = m >= vStart && m < vEnd;
      const inGap = st.gap > 0 && m >= vStart - st.gap && m < vStart;
      const trainOK = st.scheme === "slide" ? m < vStart - st.gap && m >= vStart - st.gap - 8 : m < vStart - st.gap;
      if (st.scheme === "grouptime") {
        const ve = f % ENT === e;
        if (inValid) return ve ? "valid" : "";
        if (inGap) return "gap";
        return trainOK && !ve ? "train" : "";
      }
      if (inValid) return "valid";
      if (inGap) return "gap";
      return trainOK ? "train" : "";
    }
    function draw() {
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const rowH = 6, foldH = ENT * rowH + 12, Hh = 26 + FOLDS * foldH + 26;
      const s = svg(wrap, W, Hh, "Train, validation and gap cells for each fold");
      const x = scale(0, MONTHS, 70, W - M.r);
      const cw = x(1) - x(0);
      const col = { train: "var(--s1)", valid: "var(--s2)", gap: "var(--surface-3)", hold: "var(--faint)", "": "transparent" };
      for (let f = 0; f < FOLDS; f++) {
        const y0 = 26 + f * foldH;
        const t = S("text", { x: 4, y: y0 + (ENT * rowH) / 2 + 4 }, s); t.textContent = "fold " + (f + 1);
        for (let e = 0; e < ENT; e++) for (let m = 0; m < MONTHS; m++) {
          const a = assign(f, m, e);
          S("rect", { x: x(m) + 0.5, y: y0 + e * rowH + 0.5, width: cw - 1, height: rowH - 1, style: `fill:${col[a]};opacity:${a === "hold" ? 0.35 : a === "gap" ? 1 : 0.85}` }, s);
        }
      }
      [0, 6, 12, 18, 21].forEach((m) => { const t = S("text", { x: x(m), y: 16 }, s); t.textContent = m === 21 ? "holdout" : "month " + (m + 1); });
      const ft = S("text", { x: 70, y: Hh - 6 }, s); ft.textContent = "each fold: 6 rows = 6 sensors, columns = months";
      body.querySelector("#cv-leg").innerHTML = `<span><i style="background:var(--s1)"></i>train</span><span><i style="background:var(--s2)"></i>validate</span><span><i style="background:var(--surface-3)"></i>gap (dropped)</span><span><i style="background:var(--faint);opacity:.5"></i>final holdout (untouched)</span>`;
      const f = [];
      const timeAware = ["expand", "slide", "grouptime"].includes(st.scheme);
      const grouped = ["group", "grouptime"].includes(st.scheme);
      if (st.future && !timeAware) f.push(["crit", "Temporal leakage", "Validation rows sit between training rows in time. Lags, rolling windows and profiles from the “future” fold inform the past, so scores are optimistic. Use an expanding or sliding window."]);
      if (st.newEnt && !grouped) f.push(["crit", "Group leakage", "The same sensors appear in train and validation, so the model is graded on entities it has memorised. Use grouped folds, ideally grouped + time."]);
      if (timeAware && st.lags && st.gap === 0) f.push(["warn", "No embargo", "With lags or multi-day labels, the last training rows overlap the first validation rows. Set a gap ≥ max(horizon, label window)."]);
      if (!st.future && st.scheme !== "random" && !grouped) f.push(["info", "Possibly over-strict", "If rows really are independent of time, random K-fold is fine and uses data more efficiently."]);
      if (grouped && !st.newEnt) f.push(["info", "Possibly over-strict", "You only predict for known sensors, so grouping by sensor understates accuracy. Time-based folds are enough."]);
      if (st.scheme === "slide") f.push(["info", "Sliding window", "Uses only recent history. Good when the system changed (new pump, re-zoning); wasteful otherwise."]);
      if (!f.length) f.push(["good", "Matches deployment", "These folds mirror how the model will be used: trained on the past, scored on a later, unseen block" + (st.newEnt ? " of unseen sensors" : "") + "."]);
      body.querySelector("#cv-find").innerHTML = f.map(([k, t, d]) => `<div class="finding"><span class="pill ${k}">${k === "crit" ? "leak" : k === "warn" ? "risk" : k === "good" ? "ok" : "note"}</span><p><b>${t}.</b> ${d}</p></div>`).join("");
    }
    draw();
  });

  /* ================= PSI drift ================= */
  XFE.sim("psi", function (el) {
    const body = simShell(el, "Simulator", "Population Stability Index for one feature");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="psi-chart"></div><div class="controls" id="psi-ctl"></div></div><div class="readout" id="psi-read"></div><p class="sim-note">PSI = Σ (p<sub>prod</sub> − p<sub>train</sub>) · ln(p<sub>prod</sub> / p<sub>train</sub>) over 10 bins cut at training deciles. Rules of thumb: &lt; 0.1 stable, 0.1–0.25 watch, &gt; 0.25 investigate.</p>`;
    const st = { shift: 0, scale: 1, n: 2000 };
    const ctl = body.querySelector("#psi-ctl");
    slider(ctl, { id: "psi-s", label: "Mean shift (σ)", min: -1.5, max: 1.5, step: 0.05, value: 0, onInput: (v) => { st.shift = v; draw(); } });
    slider(ctl, { id: "psi-c", label: "Spread multiplier", min: 0.5, max: 2, step: 0.05, value: 1, onInput: (v) => { st.scale = v; draw(); } });
    slider(ctl, { id: "psi-n", label: "Production rows", min: 100, max: 5000, step: 100, value: 2000, onInput: (v) => { st.n = v; draw(); } });
    const wrap = body.querySelector("#psi-chart");
    const r0 = rng(8); const train = []; for (let i = 0; i < 6000; i++) train.push(r0.normal());
    const sorted = train.slice().sort((a, b) => a - b);
    const cuts = [1, 2, 3, 4, 5, 6, 7, 8, 9].map((k) => sorted[Math.floor((k / 10) * sorted.length)]);
    const bin = (v) => { let k = 0; while (k < 9 && v >= cuts[k]) k++; return k; };
    function draw() {
      const r = rng(9); const prod = []; for (let i = 0; i < st.n; i++) prod.push(st.shift + r.normal() * st.scale);
      const pt_ = new Array(10).fill(0), pp = new Array(10).fill(0);
      train.forEach((v) => pt_[bin(v)]++); prod.forEach((v) => pp[bin(v)]++);
      let psi = 0; const rows = [];
      for (let k = 0; k < 10; k++) { const a = Math.max(pt_[k] / train.length, 1e-4), b = Math.max(pp[k] / prod.length, 1e-4); psi += (b - a) * Math.log(b / a); rows.push([a, b]); }
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const Hh = 220; const s = svg(wrap, W, Hh, "Share of rows per training-decile bin");
      const x = scale(0, 10, M.l, W - M.r), yS = scale(0, Math.max(0.3, ...rows.map((q) => q[1])), Hh - M.b, M.t);
      axes(s, { x, y: yS, w: W, h: Hh, m: M, xt: [], yt: ticks(0, Math.max(0.3, ...rows.map((q) => q[1])), 3), yf: (v) => pct(v), xl: "bins at training deciles (1 → 10)" });
      const bw = (x(1) - x(0)) / 2 - 3;
      rows.forEach(([a, b], k) => {
        S("rect", { x: x(k) + 2, y: yS(a), width: bw, height: Hh - M.b - yS(a), rx: 2, style: "fill:var(--s1);opacity:.8" }, s);
        S("rect", { x: x(k) + 4 + bw, y: yS(b), width: bw, height: Hh - M.b - yS(b), rx: 2, style: "fill:var(--s2);opacity:.85" }, s);
      });
      const lev = psi < 0.1 ? ["good", "stable"] : psi < 0.25 ? ["warn", "watch"] : ["crit", "investigate"];
      body.querySelector("#psi-read").innerHTML = `<div class="stat ${lev[0]}"><b>${fmt(psi, 3)}</b><span>PSI: ${lev[1]}</span></div><div class="legend" style="align-self:center"><span><i style="background:var(--s1)"></i>training (10% per bin)</span><span><i style="background:var(--s2)"></i>production</span></div>`;
    }
    draw();
  });

  /* ================= SHAP: exact interventional Shapley for a small model ================= */
  XFE.sim("shap", function (el) {
    const body = simShell(el, "Simulator", "SHAP on a known model: waterfall, importance, dependence");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="sh-wf"></div><div class="controls" id="sh-ctl"></div></div><div class="sim-cols"><div class="chart-wrap" id="sh-dep"></div><div class="controls" id="sh-ctl2"></div></div><p class="sim-note" id="sh-note"></p>`;
    const F = ["temp_c", "hour", "is_weekend", "rain_24h_mm"];
    // the "model": three shallow trees with deliberate interactions (temp × hour, weekend × hour, rain × temp)
    function f(x) {
      const [t, h, w, r] = x;
      let v = 0;
      v += t > 24 ? (h >= 6 && h <= 10 ? 18 : 8) : t < 5 ? 4 : 0; // tree 1: hot mornings drive irrigation
      v += w ? -10 : h >= 6 && h <= 9 ? 12 : 0;                   // tree 2: weekday morning peak
      v += r > 10 ? (t > 24 ? -9 : -3) : 0;                       // tree 3: rain suppresses irrigation when hot
      return v;
    }
    const r = rng(12); const bg = [];
    for (let i = 0; i < 220; i++) bg.push([Math.round(-5 + r() * 38), Math.floor(r() * 24), r() < 2 / 7 ? 1 : 0, r() < 0.7 ? 0 : Math.round(r() * 30)]);
    const fact = [1, 1, 2, 6, 24];
    const subsets = [];
    for (let mask = 0; mask < 16; mask++) subsets.push(mask);
    function vS(x, mask, ref) { let s = 0; for (const b of ref) { const z = b.slice(); for (let j = 0; j < 4; j++) if (mask & (1 << j)) z[j] = x[j]; s += f(z); } return s / ref.length; }
    const ref = bg.slice(0, 120);
    function shap(x) {
      const v = subsets.map((m) => vS(x, m, ref));
      const phi = [0, 0, 0, 0];
      for (let j = 0; j < 4; j++) for (let m = 0; m < 16; m++) {
        if (m & (1 << j)) continue;
        const k = [0, 1, 2, 3].filter((q) => m & (1 << q)).length;
        const w = (fact[k] * fact[4 - k - 1]) / fact[4];
        phi[j] += w * (v[m | (1 << j)] - v[m]);
      }
      return { phi, base: v[0], out: v[15] };
    }
    const all = bg.map((x) => ({ x, ...shap(x) }));
    const meanAbs = [0, 1, 2, 3].map((j) => XFE.mean(all.map((a) => Math.abs(a.phi[j]))));
    const st = { x: [29, 7, 0, 0], dep: 0, color: 1 };
    const ctl = body.querySelector("#sh-ctl");
    const h = document.createElement("div"); h.className = "eyebrow"; h.textContent = "Row to explain"; ctl.appendChild(h);
    slider(ctl, { id: "sh-t", label: "temp_c", min: -5, max: 33, value: 29, onInput: (v) => { st.x[0] = v; drawWF(); } });
    slider(ctl, { id: "sh-h", label: "hour", min: 0, max: 23, value: 7, onInput: (v) => { st.x[1] = v; drawWF(); } });
    toggle(ctl, { id: "sh-w", label: "is_weekend", value: false, onChange: (v) => { st.x[2] = v ? 1 : 0; drawWF(); } });
    slider(ctl, { id: "sh-r", label: "rain_24h_mm", min: 0, max: 30, value: 0, onInput: (v) => { st.x[3] = v; drawWF(); } });
    const ctl2 = body.querySelector("#sh-ctl2");
    seg(ctl2, { label: "Dependence plot for", value: "0", options: F.map((n, i) => [String(i), n]), onChange: (v) => { st.dep = +v; drawDep(); } });
    seg(ctl2, { label: "Colour points by", value: "1", options: F.map((n, i) => [String(i), n]), onChange: (v) => { st.color = +v; drawDep(); } });
    const wf = body.querySelector("#sh-wf"), dep = body.querySelector("#sh-dep");
    const tip = tooltip(dep);
    function drawWF() {
      const e = shap(st.x);
      wf.querySelectorAll("svg").forEach((s) => s.remove());
      const Hh = 250; const s = svg(wf, W, Hh, "Waterfall of SHAP values for one prediction");
      let lo = e.base, hi = e.base, run = e.base;
      const order = [0, 1, 2, 3].sort((a, b) => Math.abs(e.phi[b]) - Math.abs(e.phi[a]));
      order.forEach((j) => { run += e.phi[j]; lo = Math.min(lo, run); hi = Math.max(hi, run); });
      lo = Math.min(lo, -5) - 2; hi = Math.max(hi, 30) + 2;
      const x = scale(lo, hi, 150, W - 230);
      const rowH = 34;
      run = e.base;
      const bl = S("text", { x: 4, y: 26 }, s); bl.textContent = "E[f(X)] baseline";
      const bv = S("text", { x: x(e.base), y: 26, "text-anchor": "middle", style: "fill:var(--fg)" }, s); bv.textContent = fmt(e.base, 1);
      order.forEach((j, i) => {
        const y0 = 40 + i * rowH;
        const a = run, b = run + e.phi[j];
        const pos = e.phi[j] >= 0;
        S("rect", { x: Math.min(x(a), x(b)), y: y0, width: Math.max(1.5, Math.abs(x(b) - x(a))), height: 20, rx: 3, style: `fill:${pos ? "var(--s2)" : "var(--s1)"}` }, s);
        const t = S("text", { x: 4, y: y0 + 14, style: "fill:var(--fg)" }, s); t.textContent = `${F[j]} = ${st.x[j]}`;
        const v = S("text", { x: Math.max(x(a), x(b)) + 6, y: y0 + 14 }, s); v.textContent = (pos ? "+" : "") + fmt(e.phi[j], 2);
        S("line", { x1: x(b), x2: x(b), y1: y0 + 20, y2: y0 + rowH, style: "stroke:var(--faint);stroke-dasharray:2 2" }, s);
        run = b;
      });
      const yE = 40 + 4 * rowH + 10;
      S("line", { x1: x(e.out), x2: x(e.out), y1: 30, y2: yE, style: "stroke:var(--fg);stroke-width:1.5" }, s);
      const ot = S("text", { x: x(e.out), y: yE + 14, "text-anchor": "middle", style: "fill:var(--fg);font-weight:600" }, s); ot.textContent = `f(x) = ${fmt(e.out, 1)}`;
      S("line", { x1: x(e.base), x2: x(e.base), y1: 30, y2: yE, style: "stroke:var(--faint);stroke-dasharray:3 3" }, s);
      // global importance mini bars
      const gx = W - 190;
      const gt = S("text", { x: gx, y: 14 }, s); gt.textContent = "mean |SHAP| (global)";
      const mx = Math.max(...meanAbs);
      [0, 1, 2, 3].sort((a, b) => meanAbs[b] - meanAbs[a]).forEach((j, i) => {
        S("rect", { x: gx + 70, y: 22 + i * 14, width: (meanAbs[j] / mx) * 90, height: 9, rx: 2, style: "fill:var(--accent);opacity:.75" }, s);
        const tl = S("text", { x: gx + 66, y: 30 + i * 14, "text-anchor": "end" }, s); tl.textContent = F[j];
      });
    }
    function drawDep() {
      dep.querySelectorAll("svg").forEach((s) => s.remove());
      const Hh = 250; const s = svg(dep, W, Hh, "SHAP dependence plot");
      const j = st.dep, c = st.color;
      const xs = all.map((a) => a.x[j]), ys = all.map((a) => a.phi[j]);
      const xlo = Math.min(...xs), xhi = Math.max(...xs) || 1;
      const ylo = Math.min(...ys, -1), yhi = Math.max(...ys, 1);
      const x = scale(xlo - 0.5, xhi + 0.5, M.l, W - M.r), yS = scale(ylo - 1, yhi + 1, Hh - M.b, M.t);
      axes(s, { x, y: yS, w: W, h: Hh, m: M, xt: ticks(xlo, xhi, 6), yt: ticks(ylo, yhi, 4), xl: F[j], yl: "SHAP value for " + F[j] });
      const cv = all.map((a) => a.x[c]); const clo = Math.min(...cv), chi = Math.max(...cv);
      const jit = rng(4);
      all.forEach((a, i) => {
        const tcol = (a.x[c] - clo) / (chi - clo || 1);
        const dot = S("circle", { cx: x(a.x[j] + (j === 2 ? (jit() - 0.5) * 0.3 : (jit() - 0.5) * 0.5)), cy: yS(a.phi[j]), r: 4, style: `fill:${tcol > 0.5 ? "var(--s2)" : "var(--s1)"};opacity:${(0.35 + Math.abs(tcol - 0.5) * 1.2).toFixed(2)};stroke:var(--surface);stroke-width:1` }, s);
        dot.addEventListener("pointermove", (ev) => { const q = pt(s, ev); tip.show(q.px, q.py, F.map((n, k) => `${n} = ${a.x[k]}`).join("<br>") + `<br><b>SHAP(${F[j]}) = ${fmt(a.phi[j], 2)}</b>`); });
        dot.addEventListener("pointerleave", () => tip.hide());
      });
      const lg = S("text", { x: W - M.r, y: M.t - 6, "text-anchor": "end" }, s); lg.textContent = `colour: ${F[c]} (blue low → orange high)`;
      const notes = {
        "0-1": "Above 24 °C the dots split into two bands at the same temperature. Hover them: the upper band is the 6–10 am rows. A vertical split at a fixed x is the signature of an interaction: temp_c's effect depends on hour. A candidate feature: hot_morning = temp_c > 24 AND hour in 6–10.",
        "0-3": "Colour by rain: above 24 °C, rows with heavy rain (orange) get a smaller temperature effect. The model learned rain × temperature, which suggests a feature like cooling_degree_hours − k·rain_24h, or a “hot and dry” flag.",
        "1-2": "Hours 6–9 push predictions up on weekdays (blue) and much less on weekends (orange). The weekday/weekend split is doing the work; a day_type × hour_bucket combined category would express this in one split.",
      };
      body.querySelector("#sh-note").innerHTML = notes[j + "-" + c] || `Each dot is one row: x = its ${F[j]} value, y = how much ${F[j]} moved that prediction. A clean single curve means an additive effect. Vertical spread at the same x, sorted by colour, means ${F[j]} interacts with ${F[c]}. Try temp_c coloured by hour or rain, or hour coloured by is_weekend.`;
    }
    drawWF(); drawDep();
  });

  /* ================= Imbalance: threshold, prevalence, costs ================= */
  XFE.sim("threshold", function (el) {
    const body = simShell(el, "Simulator", "Threshold, prevalence and cost");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="th-chart"></div><div class="controls" id="th-ctl"></div></div><div class="readout" id="th-read"></div><p class="sim-note" id="th-note"></p>`;
    const st = { prev: 0.02, thr: 0.5, cfn: 50, cfp: 1, sep: 2.2 };
    const ctl = body.querySelector("#th-ctl");
    const pS = slider(ctl, { id: "th-p", label: "Prevalence of failures", min: 0.002, max: 0.3, step: 0.002, value: 0.02, fmt: (v) => pct(v, 1), onInput: (v) => { st.prev = v; draw(); } });
    const tS = slider(ctl, { id: "th-t", label: "Decision threshold", min: 0.01, max: 0.99, step: 0.01, value: 0.5, onInput: (v) => { st.thr = v; draw(); } });
    slider(ctl, { id: "th-fn", label: "Cost of a missed failure (FN)", min: 1, max: 200, value: 50, onInput: (v) => { st.cfn = v; draw(); } });
    slider(ctl, { id: "th-fp", label: "Cost of a false alarm (FP)", min: 1, max: 20, value: 1, onInput: (v) => { st.cfp = v; draw(); } });
    const btn = document.createElement("button"); btn.className = "btn small"; btn.type = "button"; btn.textContent = "Set cost-optimal threshold"; ctl.appendChild(btn);
    const wrap = body.querySelector("#th-chart");
    // scores: logit-normal per class, calibrated for the chosen prevalence
    const r = rng(31); const zPos = [], zNeg = [];
    for (let i = 0; i < 3000; i++) { zPos.push(st.sep / 2 + r.normal()); zNeg.push(-st.sep / 2 + r.normal()); }
    function probs() {
      // posterior for equal-variance gaussians with prior prevalence
      const lo = Math.log(st.prev / (1 - st.prev));
      const toP = (z) => 1 / (1 + Math.exp(-(st.sep * z + lo)));
      return { pos: zPos.map(toP), neg: zNeg.map(toP) };
    }
    function metrics(P, t) {
      const tpr = P.pos.filter((p) => p >= t).length / P.pos.length;
      const fpr = P.neg.filter((p) => p >= t).length / P.neg.length;
      const tp = st.prev * tpr, fp = (1 - st.prev) * fpr, fn = st.prev * (1 - tpr);
      const prec = tp + fp > 0 ? tp / (tp + fp) : 1;
      return { tpr, fpr, prec, cost: (fn * st.cfn + fp * st.cfp) * 10000, f1: prec + tpr ? (2 * prec * tpr) / (prec + tpr) : 0 };
    }
    btn.addEventListener("click", () => {
      const P = probs(); let best = null;
      for (let t = 0.01; t <= 0.99; t += 0.01) { const m = metrics(P, t); if (!best || m.cost < best.c) best = { t, c: m.cost }; }
      st.thr = +best.t.toFixed(2); tS.set(st.thr); draw();
    });
    function draw() {
      const P = probs();
      const m = metrics(P, st.thr);
      // curve sweep
      const curve = []; let prAuc = 0, roc = 0, prevR = 1, prevF = 1;
      const ts = []; for (let k = 0; k <= 200; k++) ts.push(k / 200);
      const pts = ts.map((t) => metrics(P, t));
      pts.forEach((q) => curve.push([q.tpr, q.prec]));
      for (let k = 1; k < pts.length; k++) { prAuc += (pts[k - 1].tpr - pts[k].tpr) * pts[k].prec; roc += (pts[k - 1].fpr - pts[k].fpr) * (pts[k].tpr + pts[k - 1].tpr) / 2; }
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const Hh = 280; const s = svg(wrap, W, Hh, "Score histograms and precision-recall curve");
      // left: histograms of predicted probability (each class normalised)
      const lw = 330;
      const x = scale(0, 1, M.l, lw);
      const nb = 40; const hp = new Array(nb).fill(0), hn = new Array(nb).fill(0);
      P.pos.forEach((p) => hp[Math.min(nb - 1, Math.floor(p * nb))]++); P.neg.forEach((p) => hn[Math.min(nb - 1, Math.floor(p * nb))]++);
      const mx = Math.max(...hp.map((v) => v / P.pos.length), ...hn.map((v) => v / P.neg.length));
      const yS = scale(0, mx, Hh - M.b, M.t + 10);
      axes(s, { x, y: yS, w: lw, h: Hh, m: { l: M.l, r: 0, t: M.t, b: M.b }, xt: [0, 0.25, 0.5, 0.75, 1], yt: [], xl: "predicted probability" });
      const bw = (lw - M.l) / nb;
      hn.forEach((c, k) => S("rect", { x: x(k / nb), y: yS(c / P.neg.length), width: bw - 1, height: Hh - M.b - yS(c / P.neg.length), style: "fill:var(--s1);opacity:.55" }, s));
      hp.forEach((c, k) => S("rect", { x: x(k / nb), y: yS(c / P.pos.length), width: bw - 1, height: Hh - M.b - yS(c / P.pos.length), style: "fill:var(--s2);opacity:.6" }, s));
      S("line", { x1: x(st.thr), x2: x(st.thr), y1: M.t, y2: Hh - M.b, style: "stroke:var(--fg);stroke-width:2" }, s);
      const lt = S("text", { x: M.l, y: M.t }, s); lt.textContent = "blue: no failure · orange: failure";
      // right: PR curve
      const px0 = lw + 50, px1 = W - M.r;
      const rx = scale(0, 1, px0, px1), ry = scale(0, 1, Hh - M.b, M.t + 10);
      axes(s, { x: rx, y: ry, w: W, h: Hh, m: { l: px0, r: M.r, t: M.t, b: M.b }, xt: [0, 0.5, 1], yt: [0, 0.5, 1], xl: "recall" });
      const pl = S("text", { x: px0 + 6, y: M.t + 6, "text-anchor": "start" }, s); pl.textContent = "precision";
      S("line", { x1: px0, x2: px1, y1: ry(st.prev), y2: ry(st.prev), style: "stroke:var(--faint);stroke-dasharray:3 3" }, s);
      S("path", { d: path(curve.map(([a, b]) => [rx(a), ry(b)])), style: "stroke:var(--accent);stroke-width:2;fill:none" }, s);
      S("circle", { cx: rx(m.tpr), cy: ry(m.prec), r: 6, style: "fill:var(--s2);stroke:var(--surface);stroke-width:2" }, s);
      body.querySelector("#th-read").innerHTML = `
        <div class="stat"><b>${pct(m.prec, 1)}</b><span>precision</span></div>
        <div class="stat"><b>${pct(m.tpr, 1)}</b><span>recall</span></div>
        <div class="stat"><b>${fmt(m.cost, 0)}</b><span>expected cost per 10k rows</span></div>
        <div class="stat"><b>${fmt(roc, 3)}</b><span>ROC-AUC</span></div>
        <div class="stat ${prAuc < 0.3 ? "warn" : ""}"><b>${fmt(prAuc, 3)}</b><span>PR-AUC (baseline ${fmt(st.prev, 3)})</span></div>`;
      body.querySelector("#th-note").innerHTML = `Lower the prevalence and watch ROC-AUC stay put while PR-AUC and precision fall: ROC-AUC ignores how rare positives are, PR-AUC does not. At rare prevalence the default 0.5 threshold catches few failures. The cost-optimal threshold sits where the cost ratio says: roughly C<sub>FP</sub> / (C<sub>FP</sub> + C<sub>FN</sub>) = ${fmt(st.cfp / (st.cfp + st.cfn), 3)} for calibrated probabilities.`;
    }
    draw();
  });
})();
