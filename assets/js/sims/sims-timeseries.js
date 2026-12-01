/* Simulators for Module 3 (time series): data availability at forecast origin, rolling-window placement, seasonal profiles. */
(function () {
  "use strict";
  const { S, svg, scale, ticks, axes, path, fmt, rng, simShell, slider, seg, toggle, tooltip, pt, pct } = XFE;
  const W = 640, M = { l: 46, r: 16, t: 20, b: 34 };

  /* ================= Availability timeline ================= */
  XFE.sim("availability", function (el) {
    const body = simShell(el, "Simulator", "What is actually known at forecast time T?");
    body.innerHTML = `<div class="chart-wrap" id="av-chart"></div><div class="sim-cols"><div class="controls" id="av-ctl1"></div><div class="controls" id="av-ctl2"></div></div><div class="readout" id="av-read"></div><p class="sim-note" id="av-note"></p>`;
    const st = { lat: 2, h: 6, w: 6, end: "ok" };
    const c1 = body.querySelector("#av-ctl1"), c2 = body.querySelector("#av-ctl2");
    slider(c1, { id: "av-lat", label: "Ingestion latency (hours)", min: 0, max: 8, value: 2, onInput: (v) => { st.lat = v; draw(); } });
    slider(c1, { id: "av-h", label: "Horizon h: predict hour T + h", min: 1, max: 24, value: 6, onInput: (v) => { st.h = v; draw(); } });
    slider(c2, { id: "av-w", label: "Rolling window length (hours)", min: 2, max: 12, value: 6, onInput: (v) => { st.w = v; draw(); } });
    seg(c2, { label: "Window ends at", value: "ok", options: [["cur", "target row"], ["prev", "target − 1"], ["ok", "T − latency"]], onChange: (v) => { st.end = v; draw(); } });
    const wrap = body.querySelector("#av-chart");
    const tip = tooltip(wrap);
    function draw() {
      const H = 250, lo = -30, hi = 25;
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const s = svg(wrap, W, H, "Timeline of hourly data relative to the forecast origin");
      const x = scale(lo, hi + 1, M.l, W - M.r);
      const cw = x(1) - x(0);
      const tgt = st.h; // target hour offset relative to T
      const lastKnown = -st.lat; // last hour whose data has landed
      // rows: 1 data landing state, 2 rolling window, 3 lags
      const rowY = { data: 40, win: 100, lag: 160 };
      const lbl = (t, y) => { const e = S("text", { x: 4, y: y + 13 }, s); e.textContent = t; };
      lbl("data", rowY.data); lbl("window", rowY.win); lbl("lags", rowY.lag);
      for (let k = lo; k <= hi; k++) {
        const state = k <= lastKnown ? "known" : k <= 0 ? "late" : "future";
        const fill = state === "known" ? "var(--s1)" : state === "late" ? "var(--warn)" : "var(--surface-3)";
        const r = S("rect", { x: x(k) + 1, y: rowY.data, width: cw - 2, height: 18, rx: 2, style: `fill:${fill};opacity:${state === "known" ? 0.75 : state === "late" ? 0.55 : 1}` }, s);
        r.addEventListener("pointermove", (ev) => { const q = pt(s, ev); tip.show(q.px, q.py, `T ${k >= 0 ? "+" : "−"} ${Math.abs(k)} h<br>${state === "known" ? "landed: usable" : state === "late" ? "happened, not landed yet" : "future"}`); });
        r.addEventListener("pointerleave", () => tip.hide());
      }
      // T marker and target
      S("line", { x1: x(0) + cw, x2: x(0) + cw, y1: 22, y2: H - M.b, style: "stroke:var(--fg);stroke-width:1.5" }, s);
      const tT = S("text", { x: x(0) + cw, y: 16, "text-anchor": "middle", style: "fill:var(--fg);font-weight:600" }, s); tT.textContent = "T (06:00)";
      S("rect", { x: x(tgt) + 1, y: rowY.data - 4, width: cw - 2, height: 26, rx: 3, style: "fill:none;stroke:var(--s2);stroke-width:2.5" }, s);
      const tl = S("text", { x: x(tgt) + cw / 2, y: rowY.data + 36, "text-anchor": "middle", style: "fill:var(--fg)" }, s); tl.textContent = "target";
      // rolling window
      const endAt = st.end === "cur" ? tgt : st.end === "prev" ? tgt - 1 : lastKnown;
      const startAt = endAt - st.w + 1;
      const leakW = endAt > lastKnown;
      S("rect", { x: x(startAt) + 1, y: rowY.win, width: x(endAt + 1) - x(startAt) - 2, height: 18, rx: 4, style: `fill:${leakW ? "var(--crit)" : "var(--good)"};opacity:.7` }, s);
      const wl = S("text", { x: x(startAt), y: rowY.win + 32 }, s); wl.textContent = `rolling mean over ${st.w} h, ending at T ${endAt >= 0 ? "+" : "−"} ${Math.abs(endAt)} h`;
      // lags relative to target hour
      const minLag = st.h + st.lat;
      for (let k = 1; k <= 30; k++) {
        const at = tgt - k; if (at < lo) break;
        const ok = at <= lastKnown;
        const r = S("rect", { x: x(at) + 1, y: rowY.lag, width: cw - 2, height: 18, rx: 2, style: `fill:${ok ? "var(--good)" : "var(--crit)"};opacity:${ok ? 0.55 : 0.75}` }, s);
        r.addEventListener("pointermove", (ev) => { const q = pt(s, ev); tip.show(q.px, q.py, `lag_${k} of the target = value at T ${at >= 0 ? "+" : "−"} ${Math.abs(at)} h<br>${ok ? "available" : "NOT available at T: leak"}`); });
        r.addEventListener("pointerleave", () => tip.hide());
      }
      const ll = S("text", { x: x(lo), y: rowY.lag + 34 }, s); ll.textContent = `green = usable lag; red = would leak. Smallest usable lag = h + latency = ${minLag}`;
      axes(s, { x: (v) => x(v) + cw / 2, y: (v) => v, w: W, h: H, m: M, xt: [-30, -24, -18, -12, -6, 0, 6, 12, 18, 24], xf: (v) => (v === 0 ? "T" : (v > 0 ? "+" : "") + v + "h"), yt: [] });
      body.querySelector("#av-read").innerHTML = `
        <div class="stat"><b>${minLag} h</b><span>minimum lag = h + latency</span></div>
        <div class="stat ${st.h + st.lat <= 24 ? "good" : "crit"}"><b>${st.h + st.lat <= 24 ? "usable" : "leaks"}</b><span>lag_24 (same hour yesterday)</span></div>
        <div class="stat good"><b>usable</b><span>lag_168 (same hour last week)</span></div>
        <div class="stat ${leakW ? "crit" : "good"}"><b>${leakW ? "LEAKS" : "clean"}</b><span>rolling window</span></div>`;
      body.querySelector("#av-note").innerHTML = leakW
        ? `The window reaches past T − latency (orange = happened but not landed, grey = future). In training every value exists in the warehouse, so this feature looks great offline and is unavailable, or silently different, in production.`
        : `Every feature is a function of data with timestamp ≤ T − latency. For the hour T + ${st.h}, a ${st.lat} h ingestion lag means <code>lag_1</code> … <code>lag_${minLag - 1}</code> do not exist yet. Build lags from ${minLag} upward, plus seasonal lags (24, 168) only when they are ≥ ${minLag}.`;
    }
    draw();
  });

  /* ================= Seasonal profile + day_type ================= */
  XFE.sim("profile", function (el) {
    const body = simShell(el, "Simulator", "Hour-of-week profile, deviation, and holidays");
    body.innerHTML = `<div class="sim-cols"><div class="chart-wrap" id="pf-chart"></div><div class="controls" id="pf-ctl"></div></div><div class="readout" id="pf-read"></div><div class="legend" id="pf-leg"></div><p class="sim-note" id="pf-note"></p>`;
    const st = { growth: 3, weeks: 4, daytype: false };
    const ctl = body.querySelector("#pf-ctl");
    slider(ctl, { id: "pf-g", label: "Demand growth per week", min: 0, max: 8, step: 0.5, value: 3, fmt: (v) => v + "%", onInput: (v) => { st.growth = v; draw(); } });
    slider(ctl, { id: "pf-w", label: "Profile: trailing weeks", min: 1, max: 8, value: 4, onInput: (v) => { st.weeks = v; draw(); } });
    toggle(ctl, { id: "pf-dt", label: "Use <code>day_type</code>: holiday uses the Sunday profile", value: false, onChange: (v) => { st.daytype = v; draw(); } });
    const wrap = body.querySelector("#pf-chart");
    const tip = tooltip(wrap);
    const NW = 12, N = NW * 168;
    const HOL = 10 * 168 + 0; // Monday of week 11 is a statutory holiday (hours 0..23); week starts Monday 00:00
    function series(g) {
      const r = rng(77); const y = [];
      for (let t = 0; t < N; t++) {
        const dow = Math.floor((t % 168) / 24), hr = t % 24;
        const holiday = t >= HOL && t < HOL + 24;
        const weekend = dow >= 5 || holiday;
        const shape = weekend
          ? 0.55 + 0.5 * Math.exp(-((hr - 10) ** 2) / 10) + 0.3 * Math.exp(-((hr - 19) ** 2) / 8)
          : 0.5 + 0.75 * Math.exp(-((hr - 7) ** 2) / 3) + 0.45 * Math.exp(-((hr - 19) ** 2) / 6);
        const level = 100 * Math.pow(1 + g / 100, t / 168);
        y.push(level * shape * (1 + r.normal() * 0.04));
      }
      return y;
    }
    function draw() {
      const y = series(st.growth);
      const prof = new Array(N).fill(NaN);
      for (let t = 168 * st.weeks; t < N; t++) {
        const holiday = t >= HOL && t < HOL + 24;
        let s = 0, n = 0;
        for (let k = 1; k <= st.weeks; k++) {
          let u = t - 168 * k;
          if (st.daytype && holiday) u = t - 168 * k + 6 * 24; // same hour on Sunday of week t-k ... Monday + 6 days = Sunday of that same week
          if (st.daytype && holiday && u >= t) u -= 168;
          s += y[u]; n++;
        }
        prof[t] = s / n;
      }
      const from = 9 * 168, to = 11 * 168; // show weeks 10-11
      wrap.querySelectorAll("svg").forEach((s) => s.remove());
      const Ht = 210, Hb = 120, Htot = Ht + Hb + 10;
      const s = svg(wrap, W, Htot, "Hourly flow with profile, and deviation from profile");
      const x = scale(from, to, M.l, W - M.r);
      const vis = y.slice(from, to).concat(prof.slice(from, to));
      const yS = scale(0, Math.max(...vis) * 1.05, Ht - 24, M.t);
      axes(s, { x, y: yS, w: W, h: Ht, m: { l: M.l, r: M.r, t: M.t, b: 24 }, xt: [], yt: ticks(0, Math.max(...vis), 4), yl: "flow (L/s)" });
      S("rect", { x: x(HOL), y: M.t, width: x(HOL + 24) - x(HOL), height: Ht - 24 - M.t, style: "fill:var(--warn-soft)" }, s);
      const hl = S("text", { x: x(HOL) + 3, y: M.t + 12, style: "fill:var(--warn)" }, s); hl.textContent = "Family Day (Mon)";
      const P = (arr) => path(arr.slice(from, to).map((v, i) => [x(from + i), yS(v)]));
      S("path", { d: P(y), style: "stroke:var(--s1);stroke-width:1.6;fill:none" }, s);
      S("path", { d: P(prof), style: "stroke:var(--s2);stroke-width:1.6;fill:none;stroke-dasharray:4 3" }, s);
      // deviation ratio panel
      const ratio = y.map((v, t) => v / prof[t] - 1);
      const top = Ht + 10;
      const rS = scale(-0.6, 0.6, top + Hb - 24, top + 6);
      S("line", { x1: M.l, x2: W - M.r, y1: rS(0), y2: rS(0), class: "axis" }, s);
      [-0.4, 0.4].forEach((v) => { S("line", { x1: M.l, x2: W - M.r, y1: rS(v), y2: rS(v), class: "grid" }, s); const t = S("text", { x: M.l - 6, y: rS(v) + 3.5, "text-anchor": "end" }, s); t.textContent = (v > 0 ? "+" : "") + v * 100 + "%"; });
      const rl = S("text", { x: 4, y: top + 2 }, s); rl.textContent = "ratio to profile − 1";
      S("path", { d: path(ratio.slice(from, to).map((v, i) => [x(from + i), rS(XFE.clamp(v, -0.6, 0.6))])), style: "stroke:var(--s3);stroke-width:1.4;fill:none" }, s);
      ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].forEach((d, i) => { const t = S("text", { x: x(from + i * 24 + 12), y: Htot - 4, "text-anchor": "middle" }, s); t.textContent = d; });
      // hover
      const hit = S("rect", { x: M.l, y: 0, width: W - M.l - M.r, height: Htot, style: "fill:transparent" }, s);
      const cross = S("line", { y1: M.t, y2: Htot - 20, style: "stroke:var(--faint);stroke-width:1", visibility: "hidden" }, s);
      hit.addEventListener("pointermove", (ev) => {
        const q = pt(s, ev); const t = Math.round(x.inv(q.x)); if (t < from || t >= to) return;
        cross.setAttribute("x1", x(t)); cross.setAttribute("x2", x(t)); cross.setAttribute("visibility", "visible");
        tip.show(q.px, q.py, `hour ${t % 24}:00<br>actual ${fmt(y[t], 1)} · profile ${fmt(prof[t], 1)}<br>ratio − 1: ${pct(ratio[t], 1)}`);
      });
      hit.addEventListener("pointerleave", () => { tip.hide(); cross.setAttribute("visibility", "hidden"); });
      // metrics over evaluation weeks
      const ev = [];
      for (let t = from; t < to; t++) ev.push(t);
      const sd = (a) => { const m = XFE.mean(a); return Math.sqrt(XFE.mean(a.map((v) => (v - m) ** 2))); };
      const holErr = XFE.mean(ev.filter((t) => t >= HOL && t < HOL + 24).map((t) => Math.abs(ratio[t])));
      const bias = XFE.mean(ev.map((t) => ratio[t]));
      body.querySelector("#pf-read").innerHTML = `
        <div class="stat ${Math.abs(bias) > 0.04 ? "warn" : "good"}"><b>${pct(bias, 1)}</b><span>mean ratio − 1 (trend lag)</span></div>
        <div class="stat"><b>${pct(sd(ev.map((t) => ratio[t])), 1)}</b><span>spread of deviation</span></div>
        <div class="stat ${holErr > 0.15 ? "crit" : "good"}"><b>${pct(holErr, 0)}</b><span>avg |deviation| on the holiday</span></div>`;
      body.querySelector("#pf-leg").innerHTML = `<span><i style="background:var(--s1)"></i>actual hourly flow</span><span><i style="background:var(--s2)"></i>trailing hour-of-week profile</span><span><i style="background:var(--s3)"></i>ratio to profile − 1</span>`;
      body.querySelector("#pf-note").innerHTML = `The raw level trends upward, which trees cannot extrapolate. The ratio to a <em>trailing</em> profile stays centred near 0, so a model predicting “how far from normal” keeps working as demand grows. A longer profile window is smoother but lags growth more (see the mean ratio). ${st.daytype ? "With <code>day_type</code>, the holiday is compared with Sundays and the spike disappears." : "Without <code>day_type</code>, the holiday is compared with normal Mondays and shows a large false deviation. Turn on <code>day_type</code>."}`;
    }
    draw();
  });
})();
