/* Reference section: feature idea bank, parameter sheet, checklists, decision tables, glossary. */
(function () {
  "use strict";
  const esc = XFE.esc;

  XFE.module({ id: "ref", num: "R", title: "Reference", short: "Reference", blurb: "Searchable idea bank, parameter sheet, checklists, decision tables and glossary. Keep it open while you work.", track: false });

  /* shared: wire a text filter (+ optional category seg) over table rows carrying data-text / data-cat */
  function wireFilter(root, opts) {
    const inp = root.querySelector(opts.input);
    const rows = [...root.querySelectorAll(opts.rows)];
    const count = opts.count ? root.querySelector(opts.count) : null;
    let cat = "All";
    const apply = () => {
      const terms = inp.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
      let shown = 0;
      rows.forEach((r) => {
        const ok = (cat === "All" || r.dataset.cat === cat) && terms.every((t) => r.dataset.text.includes(t));
        r.hidden = !ok;
        if (ok) shown++;
      });
      if (count) count.textContent = `${shown} of ${rows.length} shown`;
    };
    inp.addEventListener("input", apply);
    if (opts.cats) {
      const host = root.querySelector(opts.cats);
      host.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
        host.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        cat = b.dataset.v; apply();
      }));
    }
    apply();
  }

  /* ================= 1. Feature idea bank ================= */
  // [name, category, domain, expression, leak: "safe"|"asof"|"leak", note, learn page id or ""]
  const IDEAS = [
    ["Flow per service connection", "Ratios", "water", "flow_lps / nullif(n_connections, 0)", "safe", "Normalises zones of different size so they can share leaves.", "m2-practice"],
    ["Utilisation vs capacity", "Ratios", "any", "actual / design_capacity", "safe", "Pump load, reservoir fill, floor occupancy vs seats.", "m2-practice"],
    ["Share of total", "Ratios", "water", "zone_flow / sum(zone_flow) over (partition by hour_ts)", "safe", "A zone's share of municipal flow; shifts flag local events.", "m2-practice"],
    ["Bookings per desk", "Ratios", "desks", "bookings_7d / nullif(desks_on_floor, 0)", "asof", "Window must end before the prediction date.", "m2-practice"],
    ["Window ratio (trend)", "Ratios", "any", "roll_mean_24h / nullif(roll_mean_7d, 0)", "asof", "> 1 means rising. Both windows end at T − latency.", "m3-practice"],
    ["Water balance ratio", "Network", "water", "zone_inflow / nullif(sum(metered_consumption), 0)", "asof", "Rising ratio is a leak or meter-fault signal.", "m3-practice"],
    ["Deviation from setpoint", "Differences", "water", "pressure_psi - setpoint_psi", "safe", "Spreads the critical range; one split serves zones with different setpoints.", "m1-practice"],
    ["Inlet − outlet", "Differences", "water", "inlet_pressure - outlet_pressure", "safe", "Head loss across a station or PRV.", "m2-practice"],
    ["Scheduled − actual", "Differences", "any", "actual_start_ts - scheduled_start_ts", "leak", "Only known after the event starts. Check timing vs T.", "m4-practice"],
    ["Duration", "Datetime", "any", "datediff('minute', start_ts, end_ts)", "leak", "End time is unknown while an event is in progress.", "m4-practice"],
    ["Asset age", "Datetime", "water", "datediff('year', install_date, prediction_date)", "safe", "Use the prediction date, not current_date(), when building history.", "m2-practice"],
    ["Tenure / account age", "Datetime", "desks", "datediff('day', employee_start, prediction_date)", "safe", "Same as-of rule for the reference date.", "m2-practice"],
    ["Days to next inspection", "Datetime", "water", "datediff('day', prediction_date, next_inspection_date)", "asof", "Schedules get edited; use the schedule as it stood at T.", "m2-practice"],
    ["Hydraulic power proxy", "Differences", "water", "pressure_psi * flow_lps", "safe", "Products help when the meaningful quantity is multiplicative.", "m2-practice"],
    ["Group mean / std", "Group stats", "any", "avg(x) over (partition by zone)", "asof", "Compute on training rows only, or trailing per row.", "m2-practice"],
    ["Z-score within group", "Group stats", "any", "(x - zone_mean) / nullif(zone_std, 0)", "asof", "“Is this normal for this kind of thing?”", "m2-practice"],
    ["Percentile within group", "Group stats", "any", "percent_rank() over (partition by zone order by x)", "asof", "Rank-based; robust to scale differences between zones.", "m2-practice"],
    ["Leave-one-out group mean", "Group stats", "any", "(group_sum - x) / nullif(group_n - 1, 0)", "safe", "Excludes the row itself, so its own value does not leak in.", "m2-practice"],
    ["Child − parent mean", "Group stats", "any", "dma_mean - pressure_zone_mean", "asof", "How unusual a child is within its parent level.", "m2-practice"],
    ["Recency", "Relational", "any", "datediff('day', max(event_ts), prediction_ts) where event_ts < prediction_ts", "asof", "Days since last work order, booking, alarm.", "m2-practice"],
    ["Frequency in window", "Relational", "any", "count(*) where event_ts in [T - 30d, T)", "asof", "Counts in 7 / 30 / 90 days.", "m2-practice"],
    ["Magnitude in window", "Relational", "any", "sum(amount) where event_ts in [T - 30d, T)", "asof", "Sums and means of costs, durations, volumes.", "m2-practice"],
    ["Diversity", "Relational", "desks", "count(distinct user_id) in [T - 30d, T)", "asof", "Distinct users, distinct desk types.", "m2-practice"],
    ["Corrective work orders, last year", "Relational", "water", "count_if(type = 'corrective') in [T - 365d, T)", "asof", "Filter on created_ts, not closed_ts.", "m2-practice"],
    ["Recent lags", "Lags", "any", "y(t - k) for k >= h + latency", "asof", "Smaller k does not exist at forecast time.", "m3-practice"],
    ["Same hour yesterday", "Lags", "any", "y(t - 24h)", "asof", "Usable only if 24 >= h + latency.", "m3-practice"],
    ["Same hour last week", "Lags", "any", "y(t - 168h)", "asof", "Usually the single best lag for utility demand.", "m3-practice"],
    ["Same hour last year", "Lags", "any", "y(t - 8760h)", "asof", "Only with several years and strong annual seasonality.", "m3-practice"],
    ["Lagged driver", "Lags", "water", "upstream_flow(t - k), k from cross-correlation", "asof", "Upstream reservoir or pump at its own lag.", "m3-practice"],
    ["Rolling mean", "Rolling", "any", "avg(y) over (… rows between N preceding and L preceding)", "asof", "End the frame at T − latency. Never include the current row.", "m3-practice"],
    ["Rolling min / max / range", "Rolling", "any", "max(y) - min(y) over trailing window", "asof", "Transients and surges.", "m3-practice"],
    ["Rolling p10 / p90", "Rolling", "any", "polars: rolling_quantile(0.9, window_size=24); in Snowflake, compute from daily percentiles (no sliding frame)", "asof", "Robust spread.", "m3-practice"],
    ["Exponentially weighted mean", "Rolling", "any", "pl.col('y').shift(L).ewm_mean(half_life=24)", "asof", "Several half-lives (6 h, 24 h, 7 d) replace many windows.", "m3-practice"],
    ["% time above threshold", "Rolling", "water", "avg(iff(pressure < min_psi, 1, 0)) over trailing window", "asof", "Captures regime, not just level.", "m3-practice"],
    ["Within-hour max / std", "Rolling", "water", "max(raw_value), stddev(raw_value) per hour", "safe", "Aggregate raw seconds to hours with more than the mean.", "m3-practice"],
    ["First difference", "Momentum", "any", "y(t - h) - y(t - h - 1)", "asof", "Direction of the last known change.", "m3-practice"],
    ["Seasonal difference", "Momentum", "any", "y(t - h) - y(t - h - 168)", "asof", "Change vs the same slot last week.", "m3-practice"],
    ["Rolling slope", "Momentum", "any", "(n·Σty − Σt·Σy) / (n·Σt² − (Σt)²) over a trailing 24 h frame", "asof", "Plus acceleration: change in slope.", "m3-practice"],
    ["Volatility ratio", "Momentum", "water", "roll_std_24h / nullif(roll_std_28d, 0)", "asof", "Rising volatility is an early instability signal.", "m3-practice"],
    ["Hour-of-week profile", "Profiles", "any", "avg(y) over (partition by tag, dow, hour order by ts rows between 8 preceding and 1 preceding)", "asof", "Trailing only. A full-data profile leaks.", "m3-practice"],
    ["Deviation from profile", "Profiles", "any", "recent_value - profile_how", "asof", "Stationary; survives trend.", "m3-practice"],
    ["Ratio to profile", "Profiles", "any", "recent_value / nullif(profile_how, 0)", "asof", "Scale-free; good for global models.", "m3-practice"],
    ["Hour, day of week, month", "Calendar", "any", "hour(ts), dayofweek(ts), month(ts)", "safe", "Use local time for human behaviour.", "m3-practice"],
    ["day_type", "Calendar", "any", "case when holiday then 'sun_hol' when dow = 6 then 'sat' … end", "safe", "Holidays behave like Sundays; often beats raw dow.", "m3-practice"],
    ["Ontario holiday ± 1 day", "Calendar", "any", "is_holiday, is_day_before_holiday, is_long_weekend", "safe", "Join a maintained calendar table.", "m3-practice"],
    ["School / university term", "Calendar", "any", "is_uw_term, is_exam_period", "safe", "Waterloo population swings with terms.", "m3-practice"],
    ["Fourier terms", "Calendar", "any", "sin(2πk·doy/365.25), cos(…), k = 1..3", "safe", "Smooth annual seasonality.", "m3-practice"],
    ["Time since last pump start", "Events/state", "water", "datediff('minute', last_start_ts, T)", "asof", "Time since / until events.", "m3-practice"],
    ["Pump cycles in last 24 h", "Events/state", "water", "count of on-transitions in [T - 24h, T)", "asof", "Short-cycling is a strong failure signal.", "m3-practice"],
    ["Duration in current state", "Events/state", "water", "T - last_state_change_ts", "asof", "Pump on/off, valve position.", "m3-practice"],
    ["Regime flag", "Events/state", "water", "is_fire_flow_event, operating_mode", "asof", "Must be known at T, not labelled after the fact.", "m3-practice"],
    ["Zone median at T − h", "Network", "water", "median(value) over zone at T − h (leave-one-out)", "asof", "Cross-series context.", "m3-practice"],
    ["Deviation from peers", "Network", "water", "tag_value - zone_median", "asof", "Divergence = sensor fault or local event.", "m3-practice"],
    ["Temperature", "External", "any", "temp_c (archived forecast as of T)", "leak", "Training on actuals when production uses forecasts inflates scores.", "m3-practice"],
    ["Cooling degree-hours", "External", "water", "greatest(temp_c - 18, 0) summed over 24h", "asof", "Irrigation and cooling demand.", "m3-practice"],
    ["Cumulative precipitation", "External", "water", "sum(precip_mm) over 24h / 72h / 7d", "asof", "Inflow and infiltration; irrigation suppression.", "m3-practice"],
    ["Consecutive hot dry days", "External", "water", "count of days with tmax > 25 and precip < 1 in a row", "asof", "Lagged, cumulative effects.", "m3-practice"],
    ["Completeness", "Quality", "any", "readings_in_window / expected_readings", "asof", "Lets the model discount features when data is thin.", "m3-practice"],
    ["Staleness", "Quality", "any", "minutes since last good reading", "asof", "", "m3-practice"],
    ["Flatline flag", "Quality", "water", "roll_std_6h = 0", "asof", "Stuck sensor.", "m3-practice"],
    ["Imputed flag / null count", "Quality", "any", "is_imputed, count of null fields in row", "safe", "Keep genuine nulls as NaN too.", "m2-practice"],
    ["Frequency encoding", "Encoding", "any", "count(*) over (partition by category) / count(*) over ()", "safe", "No label involved. Compute on training data.", "m2-practice"],
    ["Target encoding (smoothed, OOF)", "Encoding", "any", "(n·cat_mean + m·global_mean) / (n + m), out-of-fold", "leak", "In-sample encoding leaks the label. Time series: expanding mean of past rows.", "m2-practice"],
    ["Combined categorical", "Encoding", "any", "zone || '_' || hour_bucket", "safe", "Explicit interaction; then frequency/target encode.", "m2-practice"],
    ["Rare-level grouping", "Encoding", "any", "iff(cat_count < 30, '__other__', cat)", "safe", "Before encoding; counts from training data.", "m2-practice"],
    ["Hierarchy levels", "Encoding", "water", "municipality, pressure_zone, dma, tag as separate features", "safe", "New tags still get signal from parents.", "m2-practice"],
    ["Keyword flags", "Text", "any", "regexp_like(notes, 'leak|burst|emergency', 'i')", "asof", "Only text written before T.", "m2-practice"],
    ["Text length / word count", "Text", "any", "length(notes), array_size(split(notes, ' '))", "asof", "", "m2-practice"],
    ["TF-IDF → SVD", "Text", "any", "TruncatedSVD(n_components=8) on TF-IDF", "asof", "Fit inside each training fold.", "m2-practice"],
    ["Rotated coordinates", "Geo", "any", "lat + lon, lat - lon, 30° / 45° rotations", "safe", "Lets axis-aligned splits follow diagonal boundaries.", "m1-practice"],
    ["Distance to key asset", "Geo", "water", "st_distance(point, nearest_pump_station)", "safe", "Pump station, reservoir, treatment plant.", "m2-practice"],
    ["Elevation", "Geo", "water", "elevation_m", "safe", "Static pressure follows elevation.", "m2-practice"],
    ["Density within radius", "Geo", "any", "count of connections within 500 m", "safe", "", "m2-practice"],
    ["Spatial cluster ID", "Geo", "any", "kmeans(lat, lon).label as category", "safe", "Fit clustering on training locations.", "m2-practice"],
  ];
  const CATS = ["All", ...[...new Set(IDEAS.map((r) => r[1]))]];
  const LEAK = { safe: ["good", "safe"], asof: ["warn", "needs as-of"], leak: ["crit", "leak-prone"] };

  XFE.page({
    id: "ref-ideas",
    module: "ref",
    track: false,
    title: "Feature idea bank",
    nav: "Feature idea bank",
    summary: "Seventy-odd feature patterns by category, with an expression and a leakage rating. “Needs as-of” means the feature is fine only if it is computed from data available at prediction time T.",
    keywords: "ideas features list bank",
    html: () => `
      <div class="filters">
        <input type="search" id="ib-q" placeholder="Filter, e.g. profile, pump, ratio" aria-label="Filter ideas">
        <span class="sim-note" id="ib-count"></span>
      </div>
      <div class="seg" id="ib-cats" role="group" aria-label="Category" style="margin-bottom:12px">
        ${CATS.map((c, i) => `<button type="button" data-v="${esc(c)}" aria-pressed="${i === 0}">${esc(c)}</button>`).join("")}
      </div>
      <div class="table-wrap"><table>
        <thead><tr><th>Feature</th><th>Expression</th><th>Leakage</th><th>Notes</th></tr></thead>
        <tbody>
        ${IDEAS.map(([name, cat, dom, expr, lk, note, learn]) => `
          <tr data-cat="${esc(cat)}" data-text="${esc((name + " " + cat + " " + dom + " " + expr + " " + note + " " + LEAK[lk][1]).toLowerCase())}">
            <td><b>${esc(name)}</b><br><span class="tag">${esc(cat)}</span><span class="tag">${esc(dom)}</span></td>
            <td><code>${esc(expr)}</code></td>
            <td><span class="pill ${LEAK[lk][0]}">${LEAK[lk][1]}</span></td>
            <td>${esc(note)}${learn ? ` <a href="#${learn}">Practise</a>` : ""}</td>
          </tr>`).join("")}
        </tbody>
      </table></div>
      <div class="callout key"><span class="label">Reading the rating</span>
      <p><span class="pill good">safe</span> static or row-local; no time travel possible. <span class="pill warn">needs as-of</span> correct only when every input has timestamp ≤ T − latency (or is fitted on training folds only). <span class="pill crit">leak-prone</span> common source of leakage or train/serve skew; check timing carefully before using it.</p></div>`,
    mount(root) { wireFilter(root, { input: "#ib-q", rows: "tbody tr", count: "#ib-count", cats: "#ib-cats" }); },
  });

  /* ================= 2. Parameter sheet ================= */
  // [name, default, what it does, feature-engineering relevance, typical range]
  const PARAMS = [
    ["tree_method", "'hist'", "Split-finding algorithm. Since 2.0, hist is the default on CPU and GPU.", "Features are bucketed into quantile bins once; monotone transforms change nothing.", "'hist' (use 'exact' only for small-data experiments)"],
    ["max_bin", "256", "Maximum number of histogram bins per feature.", "Fine differences inside a dense range can be lost. Prefer a feature that spreads the critical range (deviation from setpoint) over raising max_bin.", "64 to 1024"],
    ["enable_categorical", "False", "Use native categorical splits for pandas/polars category columns.", "Replaces one-hot for low and medium cardinality. Unseen categories go to the “not chosen” side of each split.", "True when you have category dtypes"],
    ["max_cat_to_onehot", "UINT32_MAX from 3.5 (4 before)", "Below this many categories, use one-vs-rest splits; above it, partition splits. Since 3.5 the default means always one-vs-rest; set 1 for partition splits, 4 for the old behaviour.", "Partition splits on hundreds of levels can overfit.", "1 to 64"],
    ["max_cat_threshold", "64", "Maximum categories considered on one side of a partition split.", "Lower it to regularise high-cardinality categoricals.", "8 to 64"],
    ["missing", "NaN", "Value treated as missing. Each split learns a default direction for it.", "Convert sentinels (0, −9999) to NaN. In sparse input, unstored entries count as missing.", "keep NaN"],
    ["monotone_constraints", "none", "Force a non-decreasing (1) or non-increasing (−1) effect per feature.", "Encodes domain knowledge without a feature; prevents noisy wiggles.", "(1, 0, −1, …) or dict by name"],
    ["interaction_constraints", "none", "Lists of feature groups allowed to appear on the same path.", "Stops nonsense interactions such as ID × calendar.", "[[a, b], [c, d, e]]"],
    ["objective", "'reg:squarederror'", "Loss being optimised; defines gradients and hessians.", "The one place target transforms matter. Options: reg:squarederror, reg:gamma, reg:tweedie, count:poisson, reg:quantileerror, reg:pseudohubererror, reg:absoluteerror, binary:logistic, multi:softprob.", "match the business metric"],
    ["quantile_alpha", "none", "Quantile(s) for reg:quantileerror.", "Prediction intervals; one model can fit several quantiles.", "0.1, 0.5, 0.9"],
    ["tweedie_variance_power", "1.5", "Variance power for reg:tweedie.", "Many zeros plus a long tail.", "1.1 to 1.9"],
    ["eval_metric", "by objective (rmse, logloss, …)", "Metric for evaluation and early stopping.", "Use 'aucpr' for rare positives; ROC-AUC looks optimistic.", "'aucpr', 'rmse', 'mae', 'poisson-nloglik'"],
    ["scale_pos_weight", "1", "Multiplies the gradient/hessian of positive rows.", "Imbalance handling; distorts probabilities, so recalibrate if you need them.", "n_neg / n_pos, or its square root"],
    ["max_delta_step", "0 (no cap)", "Caps the size of each leaf update. count:poisson also uses it to inflate the Hessian by e^max_delta_step, with 0.7 used when unset, which roughly halves each step without capping it. Setting it explicitly does both.", "Stabilises logistic training under extreme imbalance.", "1 to 10"],
    ["min_child_weight", "1", "Minimum sum of hessians in a child.", "For squared error it is a minimum row count. For logistic, h = p(1 − p) is tiny on rare positives, so lower it.", "0.1 to 20"],
    ["gamma (min_split_loss)", "0", "Minimum gain needed to make a split.", "Prunes splits found in noise features.", "0 to 10"],
    ["lambda (reg_lambda)", "1", "L2 penalty on leaf weights; appears in w* = −G/(H + λ).", "Shrinks leaves built on few rows.", "0 to 10"],
    ["alpha (reg_alpha)", "0", "L1 penalty on leaf weights.", "Pushes small leaf values to zero.", "0 to 5"],
    ["subsample", "1", "Row fraction sampled per tree.", "Reduces overfitting to chance patterns.", "0.5 to 1"],
    ["colsample_bytree", "1", "Feature fraction sampled per tree.", "With many correlated or noisy features, spreads importance and reduces variance.", "0.5 to 1"],
    ["colsample_bylevel / bynode", "1", "Feature fraction per depth level / per split; multiplies with bytree.", "Finer-grained feature sampling.", "0.5 to 1"],
    ["eta (learning_rate)", "0.3", "Shrinkage applied to each tree's leaf values.", "Lower eta with more trees generalises better; tune with early stopping.", "0.01 to 0.3"],
    ["max_depth", "6", "Maximum tree depth; bounds interaction order along a path.", "Explicit interaction features let shallow trees do the same work.", "3 to 10"],
    ["max_leaves", "0 (no limit)", "Maximum leaves per tree.", "Used with grow_policy='lossguide'.", "15 to 255"],
    ["grow_policy", "'depthwise'", "Grow level by level, or by largest loss reduction ('lossguide').", "lossguide behaves like LightGBM; cap with max_leaves.", "'depthwise' or 'lossguide'"],
    ["early_stopping_rounds", "None", "Stop when the eval metric has not improved for this many rounds.", "Makes the validation fold slightly optimistic; record best_iteration per fold.", "50 to 200"],
    ["num_parallel_tree", "1", "Trees grown per round (random-forest style boosting).", "Rarely needed for feature work.", "1"],
    ["base_score", "estimated from data (2.x+)", "Initial prediction before any tree.", "Matters with strong class imbalance or a shifted target.", "leave default"],
  ];
  XFE.page({
    id: "ref-params",
    module: "ref",
    track: false,
    title: "Parameter sheet",
    summary: "XGBoost parameters that interact with feature engineering, with defaults for xgboost 2.x and 3.x. Names follow the native API; the scikit-learn wrapper uses learning_rate, reg_lambda and reg_alpha.",
    keywords: "parameters hyperparameters defaults",
    html: () => `
      <div class="filters"><input type="search" id="pp-q" placeholder="Filter, e.g. imbalance, categorical, depth" aria-label="Filter parameters"><span class="sim-note" id="pp-count"></span></div>
      <div class="table-wrap"><table>
        <thead><tr><th>Parameter</th><th>Default</th><th>What it does</th><th>Why it matters for features</th><th>Typical</th></tr></thead>
        <tbody>${PARAMS.map(([n, d, w, f, t]) => `<tr data-text="${esc((n + " " + w + " " + f + " " + t).toLowerCase())}"><td><code>${esc(n)}</code></td><td><code>${esc(d)}</code></td><td>${esc(w)}</td><td>${esc(f)}</td><td>${esc(t)}</td></tr>`).join("")}</tbody>
      </table></div>
      <div class="callout warn"><span class="label">Version note</span><p>Defaults change between releases. Check <code>xgboost.__version__</code> and the release notes before relying on a default in production.</p></div>`,
    mount(root) { wireFilter(root, { input: "#pp-q", rows: "tbody tr", count: "#pp-count" }); },
  });

  /* ================= 3. Checklists ================= */
  XFE.page({
    id: "ref-checklists",
    module: "ref",
    track: false,
    title: "Checklists",
    summary: "Work through these on a real project. Ticks are saved in this browser only, so you can keep one running checklist per machine.",
    keywords: "checklist workflow deployment smell test",
    html: () => `
      <h2>Feature-building workflow</h2>
      ${XFE.checklist("wf", [
        "Define forecast origin T, horizon h, latency, and what is known at T.",
        "Build a naive baseline (for example, same hour last week). XGBoost must beat it.",
        "Add features in groups: lags → rolling → calendar → profiles → cross-series → external → quality.",
        "Measure each group's lift with time-based CV that has a gap.",
        "Inspect with SHAP; prune leaky, redundant and noise features.",
        "Tune hyperparameters on CV only; report once on the untouched holdout.",
        "For classification: metric → class weights → threshold → calibration.",
        "Deploy with the same dbt feature models used for training; monitor drift and performance.",
      ])}
      <h2>Per-feature review</h2>
      ${XFE.checklist("pf", [
        "Would I know this value at T, after ingestion latency?",
        "Is every window and join bounded by ts ≤ T − latency (as-of)?",
        "Are encodings, profiles and scalers fitted on training folds only?",
        "Do dimension joins use the version valid at T (SCD2: valid_from ≤ T < valid_to)?",
        "Will production compute it the same way (same model, same timezone, same null handling)?",
        "Does it encode “when” (raw timestamp, ID, trend) in a way that cannot extrapolate?",
        "Is it a near-duplicate (|r| > 0.95) of a feature I already have?",
        "Did it improve time-based CV, not just training score?",
      ])}
      <h2>Leakage smell test</h2>
      ${XFE.checklist("smell", [
        "The score is too good for the problem (for example R² 0.99 on next-day demand).",
        "One feature dominates SHAP; I have explained why before celebrating.",
        "Performance drops sharply on the most recent fold or in production.",
        "A SHAP dependence plot shows a step right at the label boundary.",
        "A feature's source table is updated after the event date.",
        "Adversarial validation (train vs recent) has AUC well above 0.5.",
      ])}
      <h2>Before deployment</h2>
      ${XFE.checklist("deploy", [
        "Training and inference features come from the same dbt features_* model.",
        "The live path handles a partial last hour and late-arriving data.",
        "Weather and other drivers use forecasts in production and archived forecasts in training.",
        "Production feature vectors are logged for comparison with training.",
        "dbt tests cover not-null, accepted ranges and freshness on feature models.",
        "PSI per feature and prediction drift are monitored with thresholds.",
        "Performance is tracked by segment (zone, municipality, day_type) once actuals land.",
        "A retraining trigger exists in addition to the schedule.",
      ])}
      <h2>Imbalanced classification, in order</h2>
      ${XFE.checklist("imb", [
        "Confirm imbalance is the actual problem, not the metric or threshold.",
        "Switch the metric: PR-AUC, recall at fixed precision, or a cost-based metric.",
        "Tune the decision threshold on validation data.",
        "Try scale_pos_weight (n_neg / n_pos and its square root).",
        "For < 1% positives: max_delta_step 1–10, lower min_child_weight, stratified folds with ≥ 50 positives each.",
        "Recalibrate (isotonic or Platt) on held-out data if probabilities are used.",
        "Consider undersampling large data; never SMOTE time series.",
        "If positives number in the dozens: widen the label window, reframe as anomaly detection, or collect more labels.",
      ])}`,
  });

  /* ================= 4. Decision tables ================= */
  const tbl = (head, rows) => `<div class="table-wrap"><table><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  XFE.page({
    id: "ref-decisions",
    module: "ref",
    track: false,
    title: "Decision tables",
    summary: "Quick answers to the recurring choices: how to encode a categorical, how to frame a time-series target, which CV scheme, which objective, which importance.",
    keywords: "encoding objective cv importance multi-step target framing",
    html: () => `
      <h2>Categorical encoding by cardinality</h2>
      ${tbl(["Situation", "Encoding"], [
        ["< ~20 levels", "One-hot or native categorical"],
        ["Ordered levels (low / med / high)", "Ordinal integers"],
        ["20–500 levels", "Native categorical, frequency, or target encoding"],
        ["500+ levels / IDs", "Target encoding + frequency, or drop in favour of descriptive attributes"],
        ["Unbounded, new values keep appearing", "Hashing, or rare-level grouping into <code>__other__</code>"],
        ["Must generalise to new entities", "Replace ID with attributes (zone, elevation, diameter, floor, desk type)"],
      ])}
      <h2>Time-series target framing</h2>
      ${tbl(["Target", "When"], [
        ["<code>y</code> (level)", "Stationary series, short horizons"],
        ["<code>y − y_lag_168</code>", "Strong weekly seasonality"],
        ["<code>y / profile_how</code> or <code>y − profile_how</code>", "Global models, trending or multi-scale series"],
        ["<code>log1p(y)</code>", "Skewed positive values (watch the back-transform bias)"],
        ["Binary: event in (T, T + h]", "Failure, alarm, threshold-breach prediction"],
      ])}
      <h2>Multi-step strategy</h2>
      ${tbl(["Strategy", "How", "Trade-off"], [
        ["Direct", "One model per horizon, each using lags ≥ h", "Most accurate; most models"],
        ["Multi-horizon", "Stack rows with <code>horizon</code> as a feature; lags below the horizon set to NaN", "One model; good balance"],
        ["Recursive", "Predict one step, feed back as a lag, repeat", "Errors compound; avoid for long horizons"],
      ])}
      <h2>Cross-validation scheme</h2>
      ${tbl(["Scheme", "Use when"], [
        ["Random K-fold", "Rows truly independent, no time element"],
        ["Expanding window", "Default for time series"],
        ["Sliding window", "Old data no longer representative"],
        ["Gap / embargo", "Always with lags or overlapping labels; gap ≥ max(horizon, label window)"],
        ["Grouped by entity", "Must predict for new sensors, desks or assets"],
        ["Grouped + time", "New entities and the future"],
      ])}
      <h2>Target shape → objective</h2>
      ${tbl(["Target shape", "Objective"], [
        ["Roughly symmetric", "<code>reg:squarederror</code>"],
        ["Skewed, positive (flows, costs)", "<code>log1p(y)</code> with squared error, or <code>reg:gamma</code>"],
        ["Many zeros + long tail", "<code>reg:tweedie</code>"],
        ["Counts", "<code>count:poisson</code>"],
        ["Prediction intervals", "<code>reg:quantileerror</code> + <code>quantile_alpha</code>"],
        ["Outlier-heavy", "<code>reg:pseudohubererror</code> or <code>reg:absoluteerror</code>"],
        ["Binary event", "<code>binary:logistic</code> with <code>eval_metric='aucpr'</code> if rare"],
      ])}
      <h2>Which importance to trust</h2>
      ${tbl(["Type", "Measures", "Use for"], [
        ["Gain", "Average loss reduction per split", "Quick built-in ranking; biased toward continuous / high-cardinality features"],
        ["Weight", "Number of splits", "Rarely; favours many-valued features"],
        ["Cover", "Rows affected by splits", "Supplementary"],
        ["Permutation", "Validation score drop when shuffled", "Honest ranking; correlated features mask each other"],
        ["SHAP (TreeSHAP)", "Per-row additive attributions", "Global ranking (mean |SHAP|), shape (dependence), pairs (interaction values)"],
      ])}`,
  });

  /* ================= 5. Glossary ================= */
  const GLOSS = [
    ["Forecast origin (T)", "The moment a prediction is made, for example 06:00 daily. Every feature must be computable from data available at T."],
    ["Horizon (h)", "How far ahead the target is from T. Predicting hour T + 6 has h = 6."],
    ["Ingestion latency", "Delay between an event happening and its data landing in the warehouse. Minimum usable lag = h + latency."],
    ["As-of join", "A join that takes, for each row, the latest matching record with timestamp ≤ the row's time. Snowflake: ASOF JOIN … MATCH_CONDITION; polars: join_asof."],
    ["Point-in-time correctness", "Every feature value equals what the system would have known at that time, including revisions and late data."],
    ["SCD2", "Slowly changing dimension type 2: each change creates a new row with valid_from / valid_to, so history can be joined as it was."],
    ["Target leakage", "A feature that is caused by, or only known after, the outcome."],
    ["Temporal leakage", "A feature that uses data from after T: windows including the current row, centred averages, full-data profiles."],
    ["Revised-data leakage", "Using backfilled or edited values that were not available at the time."],
    ["Preprocessing leakage", "Encoders, imputers or selection fitted on all data before the split."],
    ["Group leakage", "The same entity in train and validation when the model must generalise to new entities."],
    ["Train/serve skew", "Features computed differently in training and production, so the model sees different inputs live."],
    ["Out-of-fold (OOF)", "Each row's value computed by a model or statistic fitted on other folds only."],
    ["Target encoding", "Replacing a category with a smoothed mean of the target: (n·mean + m·global) / (n + m)."],
    ["Frequency encoding", "Replacing a category with its count or share. No label involved."],
    ["Leave-one-out", "A group statistic that excludes the current row: (sum − x) / (n − 1)."],
    ["Seasonal profile", "The typical value for a series at a time slot (for example hour of week), computed from trailing history."],
    ["day_type", "A calendar category such as workday / Saturday / Sunday-holiday. Holidays behave like Sundays."],
    ["Global model", "One model trained on many stacked series, with series attributes as features."],
    ["Gradient (g)", "First derivative of the loss with respect to the current prediction. For squared error, g = ŷ − y."],
    ["Hessian (h)", "Second derivative of the loss. For squared error h = 1; for logistic h = p(1 − p)."],
    ["Leaf weight", "Optimal leaf value w* = −G / (H + λ), where G and H are summed over the rows in the leaf; the applied value is scaled by eta."],
    ["Gain", "Loss reduction of a split as XGBoost reports it: G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ). The split is kept only if this is at least γ. (The paper writes ½[…] − γ.)"],
    ["Cover", "Sum of hessians of rows reaching a split; for squared error, the row count."],
    ["Histogram binning", "Bucketing each feature into at most max_bin quantile bins before split search (tree_method='hist')."],
    ["Monotone constraint", "Forces a feature's effect to be non-decreasing or non-increasing."],
    ["Interaction constraint", "Limits which features may share a path in a tree."],
    ["Early stopping", "Stopping boosting when the validation metric stops improving for a set number of rounds."],
    ["Embargo / gap", "Rows dropped between training and validation so overlapping lags or labels cannot leak."],
    ["Adversarial validation", "Train a classifier to tell training rows from recent rows; AUC well above 0.5 means drift, and its top features are the drifters."],
    ["PSI", "Population Stability Index: Σ (p_prod − p_train) · ln(p_prod / p_train) over bins. < 0.1 stable, > 0.25 investigate."],
    ["Permutation importance", "Drop in validation score when one feature's values are shuffled."],
    ["Null importance", "Feature importance under a shuffled target; real features should clearly beat it."],
    ["SHAP value", "A feature's additive contribution to one prediction relative to the average prediction, from Shapley values."],
    ["TreeSHAP", "An exact, polynomial-time algorithm for SHAP values of tree ensembles."],
    ["SHAP interaction value", "The part of two features' contributions that only exists jointly; from pred_interactions=True."],
    ["PR-AUC", "Area under the precision-recall curve. Its baseline equals prevalence, so it reflects rarity."],
    ["Calibration", "Mapping scores to true probabilities (isotonic or Platt) on held-out data."],
    ["scale_pos_weight", "Weight multiplier for positive rows; distorts probabilities."],
  ];
  XFE.page({
    id: "ref-glossary",
    module: "ref",
    track: false,
    title: "Glossary",
    summary: "Short definitions of the terms used across the course.",
    keywords: "glossary definitions terms",
    html: () => `
      <div class="filters"><input type="search" id="gl-q" placeholder="Filter terms" aria-label="Filter glossary"><span class="sim-note" id="gl-count"></span></div>
      <div class="table-wrap"><table>
        <thead><tr><th>Term</th><th>Definition</th></tr></thead>
        <tbody>${GLOSS.map(([t, d]) => `<tr data-text="${esc((t + " " + d).toLowerCase())}"><td><b>${esc(t)}</b></td><td>${esc(d)}</td></tr>`).join("")}</tbody>
      </table></div>`,
    mount(root) { wireFilter(root, { input: "#gl-q", rows: "tbody tr", count: "#gl-count" }); },
  });
})();
