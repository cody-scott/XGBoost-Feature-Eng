/* Feature Design Lab: pick a brief, design a feature set, get rule-based findings (and optional Claude review). */
(function () {
  "use strict";
  const esc = XFE.esc;

  XFE.module({
    id: "lab", num: "L", title: "Feature Design Lab", short: "Design Lab", track: false,
    blurb: "Design a feature set for a realistic brief. The lab flags leaks, train/serve skew, no-op features and missing groups as you build.",
  });

  /* ---------------- briefs ---------------- */
  const BRIEFS = {
    a: {
      name: "Zone demand forecast",
      title: "Hourly demand per pressure zone, next 24 hours",
      text: "Every morning at 06:00 the operations team needs hourly demand for each pressure zone for the next 24 hours, to plan pump schedules.",
      dl: [["Origin T", "06:00 daily"], ["Horizon", "T+1 h … T+24 h (one multi-horizon model)"], ["Latency", "2 h: at 06:00 the last landed hour is 04:00"], ["Entities", "Known zones only (no new zones in scope)"], ["Weather", "Production uses the 05:00 weather forecast"], ["Target", "Hourly zone flow (L/s)"]],
      ts: true, unit: "h", latency: 2, hMin: 1, hMax: 24, newEntities: false, prodWeather: "forecast", windowCurrentOK: false,
      cards: ["lag", "roll", "profile", "momentum", "daytype", "holidays", "weather", "zoneagg", "ratio", "quality", "flatline", "te", "rawid", "epoch", "scaled"],
      groups: [
        ["History", ["lag", "roll"], "No recent history: add lags from h + latency upward and rolling windows ending at T − latency."],
        ["Seasonal profile", ["profile"], "No seasonal profile: an hour-of-week profile and the deviation from it are usually the strongest demand features."],
        ["Calendar", ["daytype", "holidays"], "No calendar features: day_type and Ontario holidays decide the daily shape."],
        ["External drivers", ["weather"], "No weather: temperature and cumulative rain drive irrigation demand."],
        ["Data quality", ["quality", "flatline"], "No quality features: the model cannot learn to discount stale or imputed inputs."],
      ],
    },
    b: {
      name: "Pump failure",
      title: "Pump failure within the next 7 days",
      text: "Each morning, score every pump for the probability of a corrective work order (failure) in the next 7 days, so crews can inspect the riskiest ones.",
      dl: [["Origin T", "Daily, 07:00"], ["Label", "Failure work order opened in (T, T + 7 d]"], ["Positives", "About 1.5% of pump-days"], ["Entities", "Includes newly installed pumps with no history"], ["Tables", "Work orders (open/close dates, cost), SCD2 asset attributes, hourly runtime"], ["Metric", "PR-AUC, recall at a fixed inspection budget"]],
      ts: true, unit: "d", latency: 1, hMin: 1, hMax: 7, newEntities: true, prodWeather: null, windowCurrentOK: false,
      cards: ["wo", "dslf", "asset", "ratio", "roll", "momentum", "groupdev", "quality", "te", "rawid", "onehot", "epoch", "scaled"],
      groups: [
        ["Maintenance history", ["wo"], "No work-order history: recent corrective work is a strong failure signal."],
        ["Recency", ["dslf"], "No recency feature: days since last failure or overhaul is cheap and strong."],
        ["Asset attributes", ["asset"], "No attributes: new pumps need descriptive features (model, age, duty) because they have no history."],
        ["Load / utilisation", ["ratio", "roll"], "No load features: runtime vs design duty and recent cycling describe stress on the pump."],
      ],
    },
    c: {
      name: "Desk bookings",
      title: "Next-day desk bookings per floor",
      text: "At 18:00 each day, predict how many desks will be booked tomorrow on each floor, so facilities can open or close floors.",
      dl: [["Origin T", "18:00 the day before"], ["Horizon", "Tomorrow (1 day)"], ["Latency", "Today's bookings are incomplete until midnight"], ["Hierarchy", "Site → building → floor → desk"], ["Entities", "New floors are opened every quarter"], ["Calendar", "Ontario holidays, university terms (Waterloo)"]],
      ts: true, unit: "d", latency: 1, hMin: 1, hMax: 1, newEntities: true, prodWeather: "forecast", windowCurrentOK: false,
      cards: ["lead", "lag", "roll", "profile", "daytype", "holidays", "weather", "ratio", "groupdev", "asset", "te", "rawid", "onehot", "epoch", "scaled"],
      groups: [
        ["Leading indicator", ["lead"], "No lead-time feature: bookings already made for tomorrow are the strongest signal available at 18:00."],
        ["History", ["lag", "roll"], "No history: add lags of 2+ days and trailing windows."],
        ["Seasonal profile", ["profile"], "No day-of-week profile per floor."],
        ["Calendar", ["daytype", "holidays"], "No calendar: holidays and university terms swing occupancy hard."],
        ["Hierarchy", ["groupdev", "asset"], "No hierarchy features: new floors need building/site level signal and floor attributes."],
      ],
    },
    d: {
      name: "Sensor faults",
      title: "Pressure-sensor fault detection",
      text: "Every hour, classify each pressure sensor's last landed hour as healthy or faulty (stuck, drifting, noisy), so bad readings are excluded from control decisions.",
      dl: [["Origin T", "Hourly; score the last landed hour"], ["Label", "Fault confirmed by a technician (days later)"], ["Positives", "About 3% of sensor-hours"], ["Entities", "Known sensors plus a few new installs per month"], ["Network", "Each sensor belongs to a zone with 5–20 peers"], ["Target", "is_fault for the scored hour"]],
      ts: true, unit: "h", latency: 0, hMin: 0, hMax: 0, newEntities: true, prodWeather: null, windowCurrentOK: true,
      cards: ["roll", "lag", "momentum", "peer", "zoneagg", "flatline", "quality", "profile", "faultlag", "te", "rawid", "epoch", "scaled"],
      groups: [
        ["Within-hour dynamics", ["roll", "momentum"], "No rolling statistics: noise and drift show up in rolling std and window ratios."],
        ["Peer comparison", ["peer", "zoneagg"], "No peer features: a sensor diverging from its zone is the classic fault signature."],
        ["Data quality", ["quality", "flatline"], "No quality features: flatlines, missing readings and stuck values are faults by definition."],
        ["Normal behaviour", ["profile"], "No profile: deviation from the sensor's usual hour-of-week level separates drift from demand."],
      ],
    },
  };

  /* ---------------- feature cards ---------------- */
  const UNIT = (b) => (b.unit === "h" ? "hours" : "days");
  const CARDS = {
    lag: { name: "Lag of the series", group: "history", desc: (b) => `Value of the modelled series k ${UNIT(b)} before the target ${b.unit === "h" ? "hour" : "day"}.`, params: [{ k: "k", label: "k", type: "number", min: 1, max: 400, def: (b) => (b.unit === "h" ? 1 : 1) }] },
    roll: { name: "Rolling window statistic", group: "history", desc: () => "Mean / std / max over a trailing window.", params: [{ k: "len", label: "length", type: "number", min: 2, max: 720, def: () => 24 }, { k: "stat", label: "stat", type: "select", opts: [["mean", "mean"], ["std", "std"], ["max", "max"]], def: () => "mean" }, { k: "end", label: "ends at", type: "select", opts: [["cur", "the target row"], ["prev", "target row − 1"], ["lat", "T − latency"]], def: () => "cur" }] },
    profile: { name: "Seasonal profile + deviation", group: "profile", desc: (b) => (b.unit === "h" ? "Average for this series × hour-of-week, and value / profile." : "Average for this floor × day-of-week, and value / profile."), params: [{ k: "on", label: "computed on", type: "select", opts: [["full", "the full dataset"], ["trail", "trailing weeks, as-of each row"]], def: () => "full" }] },
    momentum: { name: "Momentum / window ratio", group: "history", desc: () => "Short window mean ÷ long window mean (rising or falling), from data landed by T.", params: [] },
    daytype: { name: "Calendar: day_type + hour/dow", group: "calendar", desc: () => "Workday / Saturday / Sunday-holiday, hour of day, day of week, month.", params: [] },
    holidays: { name: "Holidays and terms", group: "calendar", desc: () => "Ontario statutory holidays, day before/after, long weekends, university term flags.", params: [] },
    weather: { name: "Weather", group: "external", desc: () => "Temperature, degree-hours, cumulative rain 24/72 h.", params: [{ k: "src", label: "training data", type: "select", opts: [["act", "observed actuals"], ["fc", "archived forecasts as of T"]], def: () => "act" }] },
    zoneagg: { name: "Zone aggregate", group: "network", desc: () => "Median of all sensors/tags in the same zone.", params: [{ k: "own", label: "own series", type: "select", opts: [["inc", "included"], ["loo", "left out (leave-one-out)"]], def: () => "inc" }, { k: "when", label: "time", type: "select", opts: [["same", "same hour as target"], ["lat", "as of T − latency"]], def: () => "same" }] },
    peer: { name: "Peer deviation", group: "network", desc: () => "Sensor value − zone median (leave-one-out), as of the scored hour.", params: [] },
    ratio: { name: "Utilisation ratio", group: "ratio", desc: (b) => (b.name === "Pump failure" ? "Runtime hours ÷ design duty hours, last 7 d." : b.name === "Desk bookings" ? "Bookings ÷ bookable desks on the floor." : "Flow per service connection."), params: [] },
    groupdev: { name: "Relative to group", group: "relational", desc: () => "Value − parent-group median (e.g. floor vs building, pump vs station).", params: [] },
    quality: { name: "Data-quality features", group: "quality", desc: () => "Readings received ÷ expected, minutes since last good reading, imputed flag.", params: [] },
    flatline: { name: "Flatline / stuck flag", group: "quality", desc: () => "Rolling std = 0 over N hours; count of repeated values.", params: [] },
    te: { name: "Target encoding of entity ID", group: "encoding", desc: () => "Mean target per zone / pump / floor, smoothed toward the global mean.", params: [{ k: "mode", label: "computed", type: "select", opts: [["in", "in-sample"], ["oof", "random 5-fold out-of-fold"], ["exp", "expanding mean of past rows"]], def: () => "in" }] },
    rawid: { name: "Raw entity ID", group: "encoding", desc: () => "The zone / pump / floor / sensor ID as a native categorical.", params: [] },
    onehot: { name: "One-hot of desk or tag ID", group: "encoding", desc: () => "About 3,000 dummy columns, one per desk or tag.", params: [] },
    epoch: { name: "Raw timestamp", group: "calendar", desc: () => "Epoch seconds or a date ordinal as a numeric feature.", params: [] },
    scaled: { name: "Standardised / log copy", group: "noop", desc: () => "A z-scored or log-transformed copy of a feature you already have.", params: [] },
    asset: { name: "Entity attributes", group: "attributes", desc: (b) => (b.name === "Desk bookings" ? "Floor attributes: desk count, desk types, building, amenities." : "Pump model, age, rated power, station, install date."), params: [{ k: "join", label: "joined from", type: "select", opts: [["cur", "the current dimension table"], ["scd", "SCD2 history, as of T"]], def: () => "cur" }] },
    wo: { name: "Work-order history", group: "relational", desc: () => "Count of corrective work orders in the last 30 / 90 / 365 days.", params: [{ k: "filt", label: "time filter", type: "select", opts: [["none", "all work orders for the pump"], ["asof", "opened before prediction_ts"]], def: () => "none" }, { k: "extra", label: "also include", type: "select", opts: [["no", "nothing else"], ["closed", "is_closed and repair_cost"]], def: () => "no" }] },
    dslf: { name: "Days since last failure", group: "recency", desc: () => "Days between the last corrective work order (before T) and T. NaN for pumps with none.", params: [] },
    lead: { name: "Bookings already made", group: "leading", desc: () => "Count of bookings for tomorrow on this floor.", params: [{ k: "cut", label: "counted", type: "select", opts: [["final", "final count for the day"], ["asof", "as of 18:00 today"]], def: () => "final" }] },
    faultlag: { name: "Fault label from previous hours", group: "history", desc: () => "Whether the sensor was labelled faulty in the previous 24 hours.", params: [] },
  };

  /* ---------------- rule engine ---------------- */
  function evaluate(bid, sel) {
    const b = BRIEFS[bid];
    const on = (id) => sel[id] && sel[id].on;
    const P = (id, k) => (sel[id] && sel[id].p && sel[id].p[k] != null ? sel[id].p[k] : CARDS[id].params.find((q) => q.k === k).def(b));
    const F = [];
    const add = (sev, card, title, text, fix) => F.push({ sev, card, title, text, fix });
    const minLag = b.hMax + b.latency, minLagAny = b.hMin + b.latency;

    if (on("lag")) {
      const k = +P("lag", "k");
      if (bid === "d") add("good", "lag", `Lag ${k} h of the reading`, "Past readings of the sensor are landed and known when the hour is scored.", "");
      else if (k < minLagAny) add("crit", "lag", `lag_${k} does not exist at prediction time`, `With latency ${b.latency} ${UNIT(b)} and the nearest horizon ${b.hMin}, the smallest usable lag is ${minLagAny}.`, `Start lags at ${minLagAny} ${UNIT(b)}.`);
      else if (k < minLag) add("warn", "lag", `lag_${k} is only valid for short horizons`, `It exists for horizons up to ${k - b.latency} ${UNIT(b)} but not for the full ${b.hMax}.`, `In the multi-horizon table set it to NaN where horizon + latency > ${k}, or use lags ≥ ${minLag}.`);
      else add("good", "lag", `lag_${k} is available for every horizon`, "", "");
      if (bid === "a" && k !== 24 && k !== 168 && k >= minLag) add("info", "lag", "Consider seasonal lags", "For hourly demand, 168 (same hour last week) and 26+ recent lags usually carry most of the signal.", "Add lag_168; lag_24 is only valid for horizons ≤ 22.");
    }
    if (on("roll")) {
      const end = P("roll", "end");
      if (end === "cur" && !b.windowCurrentOK) add("crit", "roll", "Rolling window includes the target row", "The window averages the value you are predicting, or values after T − latency. Offline this looks excellent; in production those rows do not exist yet.", "End the window at T − latency (SQL: rows between N preceding and 1 preceding on the landed data; polars: shift before rolling).");
      else if (end === "prev" && !b.windowCurrentOK) add("crit", "roll", "Window ends at target − 1, still after T − latency", `The target is ${b.hMin}–${b.hMax} ${UNIT(b)} ahead, so “one row back” is still in the future at T.`, "Anchor the window to the forecast origin: end at T − latency for every horizon.");
      else if (end === "cur" && b.windowCurrentOK) add("good", "roll", "Rolling window over landed readings", "In detection the scored hour has already landed, so including it is legitimate.", "");
      else add("good", "roll", "Rolling window ends at T − latency", "", "");
    }
    if (on("profile")) {
      if (P("profile", "on") === "full") add("crit", "profile", "Profile computed on the full dataset", "Each row's profile includes its own value and future weeks. The deviation feature quietly encodes the answer.", "Compute it as-of each row: trailing N weeks, rows between N preceding and 1 preceding, partitioned by series × slot.");
      else add("good", "profile", "Trailing as-of profile", "Stationary and safe. Pair it with the deviation or ratio to profile.", "");
    }
    if (on("momentum")) add("good", "momentum", "Window ratio from landed data", "", "");
    if (on("daytype")) add("good", "daytype", "day_type calendar", "", "");
    if (on("holidays")) add("good", "holidays", "Holiday and term flags", "", "");
    if (on("weather")) {
      if (P("weather", "src") === "act" && b.prodWeather === "forecast") add("warn", "weather", "Trained on actual weather, served with forecasts", "Offline accuracy is inflated by perfect weather knowledge. In production the model sees forecast error it never trained on.", "Train on archived forecasts issued before T. No archive? Add noise to actuals and measure the gap.");
      else add("good", "weather", "Weather matches what production sees", "", "");
    }
    if (on("zoneagg")) {
      if (P("zoneagg", "when") === "same" && bid !== "d") add("crit", "zoneagg", "Zone aggregate at the target hour", "The other sensors' values for the target hour are just as unknown at T as the target.", "Compute the aggregate as of T − latency.");
      if (P("zoneagg", "own") === "inc") add("warn", "zoneagg", "Zone aggregate includes the series itself", bid === "d" ? "A faulty sensor pulls its own zone median toward itself and hides the divergence." : "In small zones the aggregate is partly the target series, a weak form of target leakage.", "Use leave-one-out: (zone_sum − own) / (zone_n − 1), or the median of the other tags.");
      if (P("zoneagg", "own") === "loo" && (P("zoneagg", "when") === "lat" || bid === "d")) add("good", "zoneagg", "Leave-one-out zone aggregate", "", "");
    }
    if (on("peer")) add("good", "peer", "Peer deviation", "", "");
    if (on("ratio")) add("good", "ratio", "Ratio feature", "Trees cannot compute ratios themselves, so this is usually a big win.", "Guard the denominator: nullif(denom, 0).");
    if (on("groupdev")) add("good", "groupdev", "Relative-to-group feature", "", "");
    if (on("quality")) add("good", "quality", "Data-quality features", "", "");
    if (on("flatline")) add("good", "flatline", "Flatline flag", "", "");
    if (on("te")) {
      const m = P("te", "mode");
      if (m === "in") add("crit", "te", "In-sample target encoding", "Each row's own label is part of its feature. Small entities leak most.", b.ts ? "Use an expanding mean of past rows only, smoothed toward the global prior." : "Compute it out-of-fold.");
      else if (m === "oof" && b.ts) add("warn", "te", "Random-fold encoding on time-series data", "Out-of-fold removes the row's own label, but random folds still use future rows to encode the past.", "Use an expanding mean: rows between unbounded preceding and 1 preceding, smoothed.");
      else add("good", "te", "Leak-free target encoding", "", "");
      if (b.newEntities) add("info", "te", "New entities get the prior", "Unseen entities have no encoding; make sure the smoothing prior is sensible and attributes carry the signal.", "");
    }
    if (on("rawid")) {
      if (b.newEntities) add("warn", "rawid", "Raw ID when new entities appear", "The model memorises training entities. New ones fall on the “not chosen” side of every ID split and get a generic prediction.", "Replace the ID with descriptive attributes, or keep it but validate with grouped folds.");
      else add("info", "rawid", "Raw ID is acceptable here", "The same entities appear in production. Consider interaction_constraints to stop ID × calendar noise.", "");
    }
    if (on("onehot")) add("warn", "onehot", "3,000 one-hot columns", "Sparse dummies are slow, each column is rarely split on, and new desks get all zeros.", "Use native categorical with grouping, frequency encoding, out-of-fold target encoding, or drop for attributes.");
    if (on("epoch")) add("warn", "epoch", "Raw timestamp as a feature", "Trees cannot extrapolate: every future row lands in the last leaf. It also encodes “when”, which adversarial validation will flag.", "Use calendar parts, durations and time-since features instead.");
    if (on("scaled")) add("info", "scaled", "Scaled copy does nothing", "Trees only see the order of values, and histogram bins are quantile-based. A monotone transform gives identical splits.", "Drop it. Transform the target, not the features, when the loss needs it.");
    if (on("asset")) {
      if (P("asset", "join") === "cur") add(bid === "b" ? "crit" : "warn", "asset", "Current-state dimension used for history", "Attributes edited after the event (a pump replaced, a floor re-zoned) are joined to old rows. History is rewritten with knowledge from later.", "Join the SCD2 table on valid_from ≤ T < valid_to.");
      else add("good", "asset", "Point-in-time attributes", "", "");
    }
    if (on("wo")) {
      if (P("wo", "filt") === "none") add("crit", "wo", "Work orders not filtered to before the prediction date", "Counting all work orders includes the failure you are predicting and everything after it.", "Filter event_ts < prediction_ts in every window.");
      if (P("wo", "extra") === "closed") add("crit", "wo", "is_closed / repair_cost are target leakage", "You only know a work order was closed, or what it cost, after the failure happened.", "Ask of every column: would I know this before the outcome? Drop these.");
      if (P("wo", "filt") === "asof" && P("wo", "extra") === "no") add("good", "wo", "Point-in-time work-order counts", "", "");
    }
    if (on("dslf")) add("good", "dslf", "Recency feature", "Leave it NaN for pumps with no failure; XGBoost learns where missing goes.", "");
    if (on("lead")) {
      if (P("lead", "cut") === "final") add("crit", "lead", "Final booking count is the target", "The final count for tomorrow is not known at 18:00 today. It is essentially the label.", "Count bookings created before 18:00 today (created_at < T).");
      else add("good", "lead", "Bookings known at 18:00", "The strongest signal available at T.", "");
    }
    if (on("faultlag")) add("crit", "faultlag", "Fault labels are not known at scoring time", "Faults are confirmed by technicians days later. The previous hours' labels do not exist when you score.", "Use observable symptoms instead: flatline counts, peer deviation, rolling std.");

    // redundancy
    if (on("peer") && on("zoneagg") && P("zoneagg", "own") === "loo") add("info", "zoneagg", "Peer deviation and zone aggregate overlap", "Peer deviation = value − zone aggregate. Keeping both is fine for accuracy but splits importance.", "Keep both only if you need the level too.");

    // coverage
    const missing = b.groups.filter(([, ids]) => !ids.some(on)).map(([g, , msg]) => ({ group: g, msg }));
    const nOn = b.cards.filter(on).length;
    let score = 0;
    if (nOn) {
      score = 100;
      F.forEach((f) => { score -= f.sev === "crit" ? 25 : f.sev === "warn" ? 10 : f.sev === "info" ? 2 : 0; });
      score -= missing.length * 8;
      score = Math.max(0, Math.min(100, score));
    }
    const label = !nOn ? ["info", "Nothing selected yet"] : score >= 85 ? ["good", "Production-ready design"] : score >= 65 ? ["warn", "Solid; fix the flagged items"] : score >= 40 ? ["warn", "Needs work"] : ["crit", "Leaky or thin"];
    const order = { crit: 0, warn: 1, info: 2, good: 3 };
    F.sort((x, y) => order[x.sev] - order[y.sev]);
    return { findings: F, missing, score, label, nOn };
  }

  /* ---------------- state ---------------- */
  function labState() {
    const s = XFE.state();
    if (!s.lab || typeof s.lab !== "object") s.lab = { brief: "a", sel: {} };
    if (!BRIEFS[s.lab.brief]) s.lab.brief = "a";
    s.lab.sel = s.lab.sel || {};
    return s.lab;
  }
  function selFor(bid) { const L = labState(); L.sel[bid] = L.sel[bid] || {}; return L.sel[bid]; }

  /* ---------------- page ---------------- */
  XFE.page({
    id: "lab",
    module: "lab",
    title: "Feature Design Lab",
    nav: "Design a feature set",
    track: false,
    summary: "Pick a brief, choose features and their settings, and see leaks, skew, no-ops and coverage gaps flagged as you go.",
    keywords: "lab design exercise brief leak checker review",
    html: `
      <details class="deeper"><summary>How to use the lab</summary>
        <ol>
          <li>Pick a brief and read it closely. Origin, horizon, latency and whether new entities appear decide which features are legal.</li>
          <li>Turn on the features you would build, and set their parameters the way you would actually write them.</li>
          <li>Read the findings. Red items leak, amber items risk skew or overfitting, blue items do nothing useful. Coverage gaps list feature groups you skipped.</li>
          <li>Fix the design until the score clears 85 with no red items. Some traps are on by default; that is deliberate.</li>
        </ol>
      </details>
      <div class="seg" role="group" aria-label="Choose a brief" id="lab-briefs" style="margin:0 0 14px"></div>
      <div class="lab-grid">
        <div class="panel">
          <div class="brief" id="lab-brief"></div>
          <h3 style="margin-top:16px">Feature palette</h3>
          <div class="palette" id="lab-palette"></div>
          <p style="margin-top:12px"><button class="btn ghost small" id="lab-reset" type="button">Reset this brief</button></p>
        </div>
        <div style="display:grid;gap:16px;min-width:0">
          <div class="panel">
            <h3>Review</h3>
            <div class="score"><span class="big" id="lab-score">0</span><span id="lab-label"></span></div>
            <div id="lab-findings"></div>
            <h4>Coverage</h4>
            <div id="lab-coverage"></div>
          </div>
          <div class="panel" id="lab-ai" hidden>
            <h3>Ask Claude to review</h3>
            <p class="sim-note">Claude sees the brief, your features and settings, the findings above, and your notes. This uses your own Claude usage.</p>
            <label for="lab-notes" class="sim-note">Your notes or extra feature ideas</label>
            <textarea id="lab-notes" placeholder="e.g. I also want a feature for reservoir level at the upstream station, lagged 3 h."></textarea>
            <p style="display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 0">
              <button class="btn" id="lab-ask" type="button">Ask Claude to review</button>
              <button class="btn ghost" id="lab-stop" type="button" hidden>Stop</button>
            </p>
            <p class="sim-note" id="lab-ai-msg" hidden></p>
            <div class="ai-out" id="lab-ai-out" hidden></div>
          </div>
        </div>
      </div>`,
    mount(root) {
      const L = labState();
      const briefsEl = root.querySelector("#lab-briefs");
      briefsEl.innerHTML = Object.entries(BRIEFS).map(([k, b]) => `<button type="button" data-b="${k}" aria-pressed="${k === L.brief}">${esc(b.name)}</button>`).join("");
      briefsEl.querySelectorAll("button").forEach((btn) => btn.addEventListener("click", () => {
        L.brief = btn.dataset.b; XFE.save();
        briefsEl.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === btn)));
        renderBrief(); renderPalette(); renderReview();
      }));

      function renderBrief() {
        const b = BRIEFS[L.brief];
        root.querySelector("#lab-brief").innerHTML = `<span class="eyebrow">Brief</span><b style="display:block;font-family:var(--f-display);font-size:1.05rem;margin-top:2px">${esc(b.title)}</b><p style="margin:6px 0 0">${esc(b.text)}</p><dl>${b.dl.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;
      }

      function renderPalette() {
        const bid = L.brief, b = BRIEFS[bid], sel = selFor(bid);
        const pal = root.querySelector("#lab-palette");
        pal.innerHTML = b.cards.map((id) => {
          const c = CARDS[id], s = sel[id] || {};
          const params = c.params.map((p) => {
            const v = s.p && s.p[p.k] != null ? s.p[p.k] : p.def(b);
            const pid = `lab-${bid}-${id}-${p.k}`;
            const ctl = p.type === "select"
              ? `<select id="${pid}" data-card="${id}" data-k="${p.k}">${p.opts.map(([ov, ol]) => `<option value="${ov}" ${String(ov) === String(v) ? "selected" : ""}>${esc(ol)}</option>`).join("")}</select>`
              : `<input type="number" id="${pid}" data-card="${id}" data-k="${p.k}" min="${p.min}" max="${p.max}" value="${esc(v)}" style="width:5.5em">`;
            return `<label for="${pid}">${esc(p.label)} ${ctl}</label>`;
          }).join("");
          return `<div class="fcard${s.on ? " on" : ""}" data-card="${id}">
            <div class="row"><label class="check" for="lab-${bid}-${id}"><input type="checkbox" id="lab-${bid}-${id}" data-toggle="${id}" ${s.on ? "checked" : ""}><b>${esc(c.name)}</b></label><span class="tag">${esc(c.group)}</span></div>
            <p class="desc">${esc(c.desc(b))}</p>
            ${params ? `<div class="params">${params}</div>` : ""}
          </div>`;
        }).join("");
        pal.querySelectorAll("[data-toggle]").forEach((inp) => inp.addEventListener("change", () => {
          const id = inp.dataset.toggle; sel[id] = sel[id] || {}; sel[id].on = inp.checked;
          inp.closest(".fcard").classList.toggle("on", inp.checked);
          XFE.save(); renderReview();
        }));
        pal.querySelectorAll("[data-k]").forEach((inp) => inp.addEventListener(inp.tagName === "SELECT" ? "change" : "input", () => {
          const id = inp.dataset.card; sel[id] = sel[id] || {}; sel[id].p = sel[id].p || {};
          sel[id].p[inp.dataset.k] = inp.type === "number" ? Math.max(+inp.min, Math.min(+inp.max, +inp.value || +inp.min)) : inp.value;
          XFE.save(); renderReview();
        }));
      }

      let last = null;
      function renderReview() {
        const r = evaluate(L.brief, selFor(L.brief));
        last = r;
        root.querySelector("#lab-score").textContent = r.nOn ? r.score : "–";
        root.querySelector("#lab-label").innerHTML = `<span class="pill ${r.label[0]}">${esc(r.label[1])}</span>`;
        const tag = { crit: "leak", warn: "risk", info: "note", good: "ok" };
        root.querySelector("#lab-findings").innerHTML = r.findings.length
          ? r.findings.map((f) => `<div class="finding"><span class="pill ${f.sev}">${tag[f.sev]}</span><p><b>${esc(f.title)}.</b> ${esc(f.text)}</p>${f.fix ? `<p class="fx">Fix: ${esc(f.fix)}</p>` : ""}</div>`).join("")
          : `<p class="sim-note">Turn on features in the palette to see findings.</p>`;
        root.querySelector("#lab-coverage").innerHTML = r.missing.length
          ? r.missing.map((m) => `<div class="finding"><span class="pill warn">gap</span><p><b>${esc(m.group)}.</b> ${esc(m.msg)}</p></div>`).join("")
          : `<div class="finding"><span class="pill good">ok</span><p>Every core feature group for this brief is covered.</p></div>`;
      }

      root.querySelector("#lab-reset").addEventListener("click", () => {
        labState().sel[L.brief] = {}; XFE.save(); renderPalette(); renderReview();
      });

      renderBrief(); renderPalette(); renderReview();

      /* ---- optional Claude review ---- */
      (async () => {
        let sample = null;
        try { sample = window.claude && window.claude.use ? await window.claude.use("sample") : null; } catch (e) { sample = null; }
        if (!sample || !root.isConnected) return;
        const panel = root.querySelector("#lab-ai");
        const ask = root.querySelector("#lab-ask"), stop = root.querySelector("#lab-stop");
        const out = root.querySelector("#lab-ai-out"), msg = root.querySelector("#lab-ai-msg");
        const notes = root.querySelector("#lab-notes");
        panel.hidden = false;
        let ctl = null;
        const say = (t) => { msg.textContent = t; msg.hidden = !t; };
        stop.addEventListener("click", () => { if (ctl) ctl.abort(); });
        ask.addEventListener("click", async () => {
          const bid = L.brief, b = BRIEFS[bid], sel = selFor(bid);
          const r = last || evaluate(bid, sel);
          const feats = b.cards.filter((id) => sel[id] && sel[id].on).map((id) => {
            const c = CARDS[id];
            const ps = c.params.map((p) => {
              const v = sel[id].p && sel[id].p[p.k] != null ? sel[id].p[p.k] : p.def(b);
              const o = p.opts ? p.opts.find((q) => String(q[0]) === String(v)) : null;
              return `${p.label}: ${o ? o[1] : v}`;
            }).join("; ");
            return `- ${c.name}${ps ? " (" + ps + ")" : ""}`;
          });
          const prompt = [
            "You are reviewing a feature-engineering design for an XGBoost model, written by a practitioner learning the topic. Their stack is Snowflake SQL, dbt and Python polars.",
            "", "BRIEF: " + b.title, b.text, ...b.dl.map(([k, v]) => `${k}: ${v}`),
            "", "SELECTED FEATURES:", ...(feats.length ? feats : ["(none)"]),
            "", "AUTOMATED CHECKER FINDINGS:", ...(r.findings.length ? r.findings.map((f) => `[${f.sev}] ${f.title}`) : ["(none)"]),
            ...r.missing.map((m) => `[gap] ${m.group}`),
            "", "LEARNER NOTES:", notes.value.trim().slice(0, 3000) || "(none)",
            "", "Write a critique in plain text (no markdown headings, no tables), under 350 words:",
            "1. Leakage or train/serve skew risks, including any the checker missed (consider latency, as-of joins, label timing).",
            "2. Missing feature groups or weak choices for this brief.",
            "3. Exactly three concrete new features, each with a one-line rationale and a short Snowflake SQL or polars sketch.",
            "Be specific to this brief. If the learner's notes propose features, assess them.",
          ].join("\n");
          ctl = new AbortController();
          ask.disabled = true; stop.hidden = false; say("");
          out.hidden = false; out.textContent = "Thinking…";
          try {
            const res = await sample(prompt, { signal: ctl.signal, cache: false, onText: ({ text }) => { out.textContent = text; } });
            if (res.truncated) say("The answer was cut short. Ask again with shorter notes.");
          } catch (e) {
            const code = e && e.code;
            if (code === "cancelled") { out.textContent = e.text || ""; out.hidden = !e.text; say("Stopped."); }
            else if (code === "not_granted" || code === "sampling_disabled" || code === "not_declared" || code === "capability_disabled" || code === "capability_removed") { panel.hidden = true; }
            else if (code === "rate_limited") { out.textContent = e.text || ""; out.hidden = !e.text; say("Too many requests right now. Try again in a little while."); }
            else if (code === "session_expired") { out.hidden = true; say("Your session expired. Sign in to claude.ai again, then retry."); }
            else if (code === "refused") { out.textContent = ""; out.hidden = true; say("Claude declined this request. Try rewording your notes."); }
            else { out.textContent = e && e.text ? e.text : ""; out.hidden = !(e && e.text); say("The review was interrupted. Try again."); }
          } finally {
            ask.disabled = false; stop.hidden = true; ctl = null;
          }
        });
      })();
    },
  });
})();
