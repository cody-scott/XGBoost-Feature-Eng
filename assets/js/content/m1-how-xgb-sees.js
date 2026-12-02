/* Module 1: How XGBoost sees features (guide sections 1.1-1.10). */
XFE.module({
  id: "m1",
  num: 1,
  title: "How XGBoost sees features",
  short: "How XGBoost sees",
  blurb: "Order-only splits, staircases, no extrapolation, NaN routing, categories, IDs and target transforms.",
});

/* ---------------- quizzes ---------------- */
XFE.quiz("m1-q-scale", {
  q: "Before training XGBoost you standardise every numeric feature with a StandardScaler fitted on the training set. What does this change in the fitted model?",
  opts: [
    { t: "Nothing in the predictions. The splits partition the same rows; only the stored threshold values differ.", ok: true, why: "Standardising is strictly increasing, so the order of rows is unchanged." },
    { t: "It speeds up convergence, as for gradient descent on linear models.", why: "Trees do not take gradient steps in feature space. Feature scale never enters the gain." },
    { t: "It makes features comparable, so gain importance becomes fair.", why: "Importance depends on splits, which are unchanged." },
    { t: "It removes the effect of outliers.", why: "Outliers keep their rank, so they land in the same leaves." },
  ],
  explain: "<p>Scaling is harmless but useless for trees, and it adds a fitted object that must be versioned and applied at serving time. Leave features in natural units, which also keeps SHAP plots readable.</p>",
});
XFE.quiz("m1-q-depth", {
  q: "A failure model has max_depth = 6. Failures happen when a pump is old AND runs hot AND short-cycles AND sits in a high-pressure zone. The combination occurs in 40 of 2 million rows. What is the most reliable way to let the model use it?",
  opts: [
    { t: "Build an explicit feature, for example a flag or a product of the four normalised risk factors, so a shallow tree can split on it once.", ok: true, why: "The explicit feature turns a rare 4-way path into one split that every row informs." },
    { t: "Increase max_depth to 10.", why: "Depth allows the path, but each branch along it must still have enough rows and gain to be chosen." },
    { t: "Lower min_child_weight to 0.", why: "That lets the tree chase 40 rows, which also means chasing noise everywhere else." },
    { t: "Nothing: depth 6 already allows 4-way interactions.", why: "Allowed is not the same as learnable. Each intermediate split must win on its own gain." },
  ],
  explain: "<p>The trees find interactions greedily. Every split on the path must look good by itself. If old pumps alone are not much riskier, the first split never happens and the 4-way pattern is never reached. Explicit interaction features remove that dependence on greedy luck.</p>",
});
XFE.quiz("m1-q-sentinel", {
  q: "A SCADA export writes −9999 when a pressure transmitter has no reading. You leave it as is. What does the model learn?",
  opts: [
    { t: "A split such as pressure < −5000 that isolates the sentinel. It works only while the sentinel stays −9999, and it wastes a split on every tree that needs it.", ok: true, why: "The sentinel is a real number to the tree, so it gets its own region at the far left." },
    { t: "XGBoost treats −9999 as missing automatically.", why: "Only NaN is missing by default. Set missing=-9999 or convert to null." },
    { t: "The value is clipped to the training range.", why: "There is no clipping. −9999 is the training range." },
    { t: "Nothing harmful, because the gain ignores outliers.", why: "The sentinel can dominate splits on that feature, and a rolling mean that includes it is badly wrong." },
  ],
  explain: "<p>The bigger damage is upstream. A rolling mean or a difference feature computed over a −9999 is garbage. Convert sentinels to null at the staging layer, before any feature is derived.</p>",
});
XFE.quiz("m1-q-id", {
  q: "A desk-occupancy model includes desk_id as a native categorical. It must predict for a new building that opens next month. What is the problem?",
  opts: [
    { t: "Every new desk_id is unseen, so at each split on desk_id it is routed like a category that was not chosen. The model loses whatever it learned per desk, and the new desks get no useful signal from the ID.", ok: true, why: "Unseen categories go to the not-chosen side of each split, and the ID carried no transferable information." },
    { t: "XGBoost cannot score rows with unseen categories and will fail.", why: "It scores them, routing each unseen category to the not-chosen side of the split." },
    { t: "None, because native categoricals generalise across IDs.", why: "Partitions of IDs are memorised sets of specific desks." },
    { t: "The ID should be one-hot encoded instead.", why: "One-hot has the same problem: new desks have all-zero columns." },
  ],
  explain: "<p>When you must generalise to new entities, replace the ID with descriptive attributes: floor, zone, desk type, distance to window, monitor count, team assignment. Those carry over to the new building.</p>",
});

/* ---------------- page 1: order only ---------------- */
XFE.page({
  id: "m1-order",
  module: "m1",
  title: "Only the order of values matters",
  nav: "Order, scale and bins",
  summary: "A split asks whether x is below t. Anything that keeps the order of x keeps every split, so scaling and log transforms do nothing for features. Resolution comes from bins.",
  keywords: "split mechanics monotone transform scaling normalization log z-score histogram binning max_bin setpoint deviation",
  html: `
  <h2>Split mechanics</h2>
  <p>At each node XGBoost evaluates candidate thresholds on each feature (<code>x &lt; t</code> goes left, the rest go right). It picks the split with the largest loss reduction, computed from the gradients and Hessians of your objective, minus the regularisation penalties <code>gamma</code> and <code>lambda</code>. Each new tree fits what the earlier trees got wrong. Module 0 shows the arithmetic.</p>
  <p>Only one fact about a feature enters that process: which rows come before which. The threshold value is just a label for a position in the sorted order.</p>

  <div data-sim="order"></div>

  <div class="callout key"><span class="label">Rule</span>
  <p>Do not scale, normalise or log-transform skewed <em>features</em> for XGBoost. <code>log(x)</code>, <code>x²</code>, z-scores and min-max scaling produce the same partitions as raw x. The target is different: transforms of the target change the loss and therefore the model (see Target transforms).</p></div>

  <p>The exception is a transform that changes the order, which creates a genuinely new feature. <code>|pressure − setpoint|</code> puts readings just above and just below the setpoint together. A per-zone deviation interleaves rows from different zones. Those are the transforms worth building.</p>

  <div data-quiz="m1-q-scale"></div>

  <h2>Histogram binning</h2>
  <p>The default <code>tree_method='hist'</code> buckets each feature into at most <code>max_bin</code> quantile bins (256 by default) before training. Splits can only fall between bins. Inside a dense range, small differences can end up in the same bin and become invisible.</p>
  <ul>
    <li>Pressure regulated tightly around 55 psi: hundreds of thousands of readings between 54 and 56 might share a handful of bins, while the alarm cares about 0.3 psi.</li>
    <li>A log transform does not help, because quantile bins also depend only on order.</li>
    <li>What helps: a feature whose dense region is the critical band (<code>pressure − setpoint</code> pooled across zones), a domain flag (<code>pressure_below_min</code>), or a larger <code>max_bin</code> after checking the CV score.</li>
  </ul>
  <p>The binning simulator on the <a href="#m0-splits">split finding</a> page shows this with three zones and different setpoints.</p>

  <h2>Axis-aligned splits</h2>
  <p>Every split looks at one feature. A boundary along a diagonal, such as “inflow &gt; outflow” or “bookings &gt; capacity”, has to be approximated by a staircase of horizontal and vertical splits. The staircase costs depth and data, and it generalises poorly between the steps.</p>

  <div data-sim="staircase"></div>

  <p>Give the model <code>a − b</code> (or <code>a / b</code>) and the diagonal becomes one split. This is the single most common reason engineered features beat raw columns for trees. The same applies to geography: raw latitude and longitude split along north–south and east–west lines, so add rotated coordinates (<code>lat + lon</code>, <code>lat − lon</code>, or 15°/30°/45° rotations) when boundaries run diagonally, such as a river or a pressure-zone edge.</p>

  <h2>Interactions come from depth</h2>
  <p>A tree of depth d can represent interactions of up to d features along one path. <code>max_depth=6</code> <em>can</em> learn a 6-way interaction, but only if the data supports every branch on the way. Splits are chosen greedily, so each split on the path must earn its gain on its own. Rare combinations get too few rows to split on.</p>
  <p>Explicit interaction features (<code>a*b</code>, <code>a/b</code>, <code>concat(cat1, cat2)</code>) let a shallow tree express them in one split. That usually generalises better than relying on depth, and it lets you keep <code>max_depth</code> at 4 to 6.</p>

  <div data-quiz="m1-q-depth"></div>
  `,
});

/* ---------------- page 2: linear + extrapolation ---------------- */
XFE.page({
  id: "m1-linear",
  module: "m1",
  title: "Linear effects, trends and extrapolation",
  nav: "Linear effects and trends",
  summary: "Trees approximate straight lines with staircases and go flat outside the training range. Remove the linear part, make the target stationary, and add monotone constraints where you know the direction.",
  keywords: "linear relationship staircase extrapolation trend drift stationary baseline residual monotone constraints",
  html: `
  <h2>Linear relationships are expensive</h2>
  <p>Trees approximate <code>y = 3x</code> as a staircase. With enough trees and data the steps get small, but every step costs a split, the edges are poor, and noise creates steps that go the wrong way.</p>
  <ul>
    <li><b>Remove the linear part first.</b> Predict a residual from a baseline, a ratio to a reference, or a difference from last week. A physics baseline (pump curve, design flow per connection) or a simple linear fit both work.</li>
    <li><b>Use <code>monotone_constraints</code></b> when you know the direction (more demand gives more flow; more rain gives more inflow). The constraint adds no information, but it stops noisy wiggles in the wrong direction.</li>
  </ul>

  <h2>No extrapolation</h2>
  <p>A leaf outputs a constant. Every prediction is a sum of leaf values learned from training targets, so predictions cannot go meaningfully beyond the training range. Feature values beyond the training range simply land in the edge leaves.</p>

  <div data-sim="linear"></div>

  <ul>
    <li>A trending target, such as demand growing with new connections or a sensor drifting, will be under-predicted more and more over time.</li>
    <li>A feature that trends, such as a raw timestamp, a cumulative count or connections-to-date, puts every future row in the edge leaf. The model effectively says “same as the most recent period”.</li>
    <li><b>Fix:</b> make the target and features stationary: differences, ratios to recent levels, deviations from a seasonal profile (Module 3). Then add the level back after prediction.</li>
  </ul>

  ${XFE.code({
    polars: `
import polars as pl

# Target as a ratio to the trailing 28-day median of all hours, per tag.
# Only past data: shift(24) so the window ends one day before the row.
df = df.sort("tag_id", "hour_ts").with_columns(
    pl.col("flow_lps")
      .shift(24)
      .rolling_median(window_size=28 * 24, min_samples=7 * 24)
      .over("tag_id")
      .alias("level_28d"),
).with_columns(
    (pl.col("flow_lps") / pl.col("level_28d")).alias("y_ratio"),
)

# After predicting y_ratio, convert back:
# flow_pred = y_ratio_pred * level_28d
`,
    sql: `
-- Stationary target: ratio to a trailing 28-day level, per tag.
-- The window ends 24 rows back, so it never sees the target day.
select
    tag_id,
    hour_ts,
    flow_lps,
    avg(flow_lps) over (
        partition by tag_id
        order by hour_ts
        rows between 695 preceding and 24 preceding
    ) as level_28d,
    flow_lps / nullif(level_28d, 0) as y_ratio
from sensor_hourly
`,
  }, "Remove the level, model the ratio, add the level back. The tree only has to learn deviations, which stay inside the training range as demand grows. The SQL uses a trailing mean because Snowflake's MEDIAN does not accept a sliding window frame; polars' rolling_median does.")}

  <h2>Monotone constraints</h2>
  <p>A monotone constraint forces the model's output to be non-decreasing (+1) or non-increasing (−1) in one feature, holding all other features fixed. XGBoost enforces it at every split: a split on a constrained feature is only accepted if the left and right leaf values respect the direction, and the bounds are passed down to the children.</p>
  ${XFE.code({
    polars: `
import xgboost as xgb

model = xgb.XGBRegressor(
    tree_method="hist",
    n_estimators=2000,
    learning_rate=0.05,
    max_depth=5,
    early_stopping_rounds=100,
    # +1: output may only rise with this feature; -1: only fall
    monotone_constraints={
        "temp_c": 1,            # hotter -> more irrigation demand
        "rain_24h_mm": -1,      # more rain -> less demand
        "connections": 1,       # more connections -> more flow
    },
)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
`,
  }, "Feature names in the dict must match the training DataFrame columns. Unlisted features are unconstrained.")}
  <div class="callout warn"><span class="label">Use constraints only for real physics</span>
  <p>A constraint that is wrong forces a bad fit. “More rain gives more inflow” holds for a storm sewer and fails for a potable-water zone, where rain cuts irrigation demand. Constrain features whose direction holds in every context the model will see.</p></div>
  `,
});

/* ---------------- page 3: missing, categoricals, IDs, correlated ---------------- */
XFE.page({
  id: "m1-missing-cats",
  module: "m1",
  title: "Missing values, categories, IDs and noise",
  nav: "NaN, categories, IDs, noise",
  summary: "Leave real nulls as NaN, kill sentinels, watch the sparse-matrix trap, use native categoricals up to a few hundred levels, and replace IDs with attributes when you need to generalise.",
  keywords: "missing NaN sentinel -9999 sparse CSR scipy native categorical enable_categorical max_cat_to_onehot unseen category id high cardinality correlated noise features",
  html: `
  <h2>Missing values</h2>
  <p>At each split XGBoost learns a default direction for missing values: whichever side reduces the loss more. Missingness becomes a signal for free.</p>
  <ul>
    <li><b>Leave genuine nulls as NaN.</b> Imputing the mean or 0 destroys the signal of <em>why</em> it is missing (a meter offline during a pressure transient is not a random gap).</li>
    <li><b>The “0 means missing” trap.</b> If a source writes 0 or −9999 for “no reading”, convert it to null. Otherwise the model must learn the sentinel as a special value, and every rolling feature computed over it is wrong.</li>
    <li><b>The sparse-matrix trap.</b> In CSR or other sparse input, <em>unstored</em> entries are treated as missing, not as zero. If 0 is a real value (zero flow at night, zero bookings), pass a dense matrix or a DataFrame.</li>
  </ul>
  <div data-quiz="m1-q-sentinel"></div>
  ${XFE.code({
    polars: `
import numpy as np
import polars as pl
import xgboost as xgb

# 1. Convert sentinels to null at the staging step, before any feature is built.
#    Here -9999 means "no reading"; 0 is a real zero-flow value and stays.
raw = raw.with_columns(
    pl.when(pl.col("pressure_psi") <= -9999)
      .then(None)
      .otherwise(pl.col("pressure_psi"))
      .alias("pressure_psi"),
)

# 2. Dense input: polars nulls become NaN in a float numpy array.
X = df.select(feature_cols).to_numpy().astype(np.float32)
dtrain = xgb.DMatrix(X, label=df["y"].to_numpy(), missing=np.nan,
                     feature_names=feature_cols)

# 3. The trap: scipy CSR drops explicit zeros from storage.
#    Unstored cells are MISSING to XGBoost, so real zeros become NaN.
# from scipy.sparse import csr_matrix
# dtrain = xgb.DMatrix(csr_matrix(X))   # zero flow silently becomes "missing"
`,
    sql: `
-- Staging model: turn sentinels into NULL once, at the source.
select
    tag_id,
    reading_ts,
    case when value <= -9999 then null else value end as pressure_psi,
    case when quality_code <> 192 then null else value end as pressure_good_psi
from raw_scada_readings
`,
    dbt: `
-- models/staging/stg_scada__pressure.sql
{{ config(materialized='view') }}

select
    tag_id,
    reading_ts,
    nullif(value, -9999)                                 as pressure_psi,
    iff(quality_code = 192, value, null)                 as pressure_good_psi,
    iff(quality_code = 192, false, true)                 as is_bad_quality
from {{ source('scada', 'readings') }}
`,
  }, "Fix sentinels once in staging so every downstream feature inherits the null. Quality code 192 is the OPC 'good' status; adapt it to your historian.")}

  <h2>Native categoricals</h2>
  <p>With <code>enable_categorical=True</code> and a categorical dtype, XGBoost splits on a <em>partition</em> of categories ({A, C} left, {B, D} right) instead of needing one-hot columns.</p>
  <ul>
    <li><code>max_cat_to_onehot</code>: below this cardinality it uses one-vs-rest splits, above it partition splits. The default was 4 before XGBoost 3.5 and is UINT32_MAX (always one-vs-rest) from 3.5, so set it explicitly.</li>
    <li>Works well up to a few hundred levels. Beyond that, partition splits overfit: prefer frequency or out-of-fold target encoding (Module 2).</li>
    <li>Unseen categories at inference go to the “not chosen” side of every categorical split, as XGBoost's docs state. Since 3.1 the Python API re-codes dataframe categories against the training set automatically, but that cannot help a category it has never seen.</li>
  </ul>
  ${XFE.code({
    polars: `
import polars as pl
import xgboost as xgb

cat_cols = ["zone", "pipe_material", "day_type"]
df = df.with_columns([pl.col(c).cast(pl.Categorical) for c in cat_cols])

# XGBoost reads category dtype from pandas; polars Categorical converts to it.
X = df.select(feature_cols).to_pandas()

model = xgb.XGBRegressor(
    tree_method="hist",
    enable_categorical=True,
    max_cat_to_onehot=4,     # set explicitly: default is UINT32_MAX since 3.5
    max_cat_threshold=32,    # cap categories per split side
)
model.fit(X, df["y"].to_numpy())

# At inference, cast with the SAME category set as training,
# otherwise codes shift and categories are silently mismatched.
`,
  }, "Keep the training category list and apply it at serving time. A different code mapping is a silent train/serve skew.")}

  <h2>IDs and high-cardinality features</h2>
  <p>A raw <code>tag_id</code> or <code>desk_id</code> lets the model memorise individual training entities. That is fine if the same entities appear at inference, and disastrous if you need to generalise to new ones.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Need</th><th>Approach</th></tr></thead>
    <tbody>
      <tr><td>Same entities forever (the 300 existing pressure tags)</td><td>ID, or ID-encoded statistics such as out-of-fold mean and recent level, are OK.</td></tr>
      <tr><td>Generalise to new entities (new tags, a new building)</td><td>Replace the ID with descriptive attributes: zone, elevation, pipe diameter, floor, desk type. Validate with grouped folds.</td></tr>
    </tbody></table></div>
  <div data-quiz="m1-q-id"></div>

  <h2>Correlated and noise features</h2>
  <ul>
    <li><b>Correlated features:</b> accuracy is mostly unaffected, but importance is split across them, which hurts interpretation. Prune near-duplicates (|r| &gt; ~0.95) when explanations matter, keeping the most interpretable one.</li>
    <li><b>Noise features:</b> with enough depth and rounds the model <em>will</em> find chance splits in noise. Many weak features plus a small dataset means overfitting. Counter with <code>min_child_weight</code>, <code>subsample</code>, <code>colsample_bytree</code>, <code>lambda</code>, early stopping, and pruning (Module 5).</li>
  </ul>
  `,
});

/* ---------------- page 4: domain knowledge + target transforms ---------------- */
XFE.page({
  id: "m1-knowledge",
  module: "m1",
  title: "Domain knowledge and target transforms",
  nav: "Constraints and targets",
  summary: "Some knowledge goes into parameters, not columns. The target is the one place where transforms change the model, and back-transforming has a bias you must handle.",
  keywords: "monotone_constraints interaction_constraints target transform log1p tweedie gamma poisson quantile pseudohuber absoluteerror retransformation bias expm1 median",
  html: `
  <h2>Encoding knowledge without features</h2>
  <ul>
    <li><b><code>monotone_constraints</code></b>: force non-decreasing or non-increasing effects (more rain gives more inflow to a storm sewer).</li>
    <li><b><code>interaction_constraints</code></b>: restrict which features may appear together on a path. Use it to stop nonsense interactions such as tag ID × calendar, which let the model memorise “tag 4417 on Tuesdays”.</li>
  </ul>
  ${XFE.code({
    polars: `
import xgboost as xgb

# Features in the same inner list may interact; features in different lists may not.
# A feature may appear in several groups. Unlisted features cannot interact with anything.
interaction_groups = [
    ["hour", "day_type", "is_holiday"],                  # calendar with calendar
    ["temp_c", "rain_24h_mm", "hour", "day_type"],       # weather may modulate the daily cycle
    ["zone", "elevation_m", "pressure_dev_profile"],     # network context with network state
]

model = xgb.XGBRegressor(
    tree_method="hist",
    max_depth=5,
    interaction_constraints=interaction_groups,
    monotone_constraints={"temp_c": 1, "rain_24h_mm": -1},
)
`,
  }, "Feature names work when X is a DataFrame. Constraints cost a little training accuracy and often buy stability on new periods.")}

  <h2>Target transforms</h2>
  <p>The target is the one place transforms change results, because the loss is computed on the target. Pick the option that matches the shape of the target and the business metric.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Target shape</th><th>Option</th><th>Example</th></tr></thead>
    <tbody>
      <tr><td>Skewed, positive (flows, costs)</td><td><code>log1p(y)</code> with squared error, or <code>reg:gamma</code></td><td>Repair cost per work order</td></tr>
      <tr><td>Many zeros plus a long tail</td><td><code>reg:tweedie</code></td><td>Daily overflow volume</td></tr>
      <tr><td>Counts</td><td><code>count:poisson</code></td><td>Main breaks per week per zone</td></tr>
      <tr><td>Prediction intervals or quantiles</td><td><code>reg:quantileerror</code> + <code>quantile_alpha</code></td><td>P90 peak-hour demand for pump scheduling</td></tr>
      <tr><td>Outlier-heavy</td><td><code>reg:pseudohubererror</code> or <code>reg:absoluteerror</code></td><td>Meter readings with occasional spikes</td></tr>
    </tbody></table></div>

  <div data-sim="logbias"></div>

  <div class="callout warn"><span class="label">Watch out</span>
  <p>Training on a transformed target and reporting on the original scale introduces bias. <code>expm1(mean of log predictions)</code> estimates roughly the median, not the mean. For totals (monthly volume, budget), either use an objective that models the mean directly (<code>reg:gamma</code>, <code>reg:tweedie</code>, <code>count:poisson</code>), or apply a correction such as multiplying by the ratio of mean actuals to mean back-transformed predictions on a validation set.</p></div>

  <details class="deeper"><summary>Go deeper: matching the objective to the metric</summary>
  <p>Squared error estimates the conditional mean. Absolute error estimates the conditional median. Quantile error at α estimates the α-quantile. If the business metric is MAPE, the optimum is a weighted median skewed low, so neither squared nor absolute error is exactly right. Train with the objective whose optimum is the quantity the business acts on, and report the business metric on validation, never the training loss.</p>
  <p><code>reg:quantileerror</code> accepts a list for <code>quantile_alpha</code>, such as [0.1, 0.5, 0.9], and trains one model with one output per quantile. Check calibration: about 90% of actuals should fall below the P90 prediction on a later period.</p>
  </details>
  `,
});

/* ---------------- practice ---------------- */
XFE.quiz("m1-s-epoch", {
  scenario: true,
  q: "A demand model includes hour_epoch (hours since 1970) as a feature. Random 5-fold CV gives R² 0.94. On the next three months it scores 0.71, and SHAP shows hour_epoch as the top feature. What happened?",
  opts: [
    { t: "hour_epoch let the model learn the level of each period. Future epochs all fall in the edge leaf, so the model predicts the last training period's level for everything.", ok: true, why: "A raw timestamp encodes “when” and cannot extrapolate. Random CV hid it by interleaving periods." },
    { t: "The epoch values are too large for float32 and lost precision.", why: "Precision is not the issue; the tree uses rank." },
    { t: "R² always drops on new data by about 0.2.", why: "A drop this size with a timestamp at the top of SHAP is a signal, not a norm." },
    { t: "The model needs more trees to extrapolate.", why: "No number of trees lets leaf constants extrapolate." },
  ],
  explain: "<p>Drop raw timestamps. Use calendar parts (hour, day type, month), and make the target stationary (ratio to a trailing level). Validate with time-based folds so this failure shows up offline.</p>",
});
XFE.quiz("m1-s-sparse", {
  scenario: true,
  lang: "python",
  code: `
X = csr_matrix(features.to_numpy())   # 70% of night-flow values are exactly 0.0
dtrain = xgb.DMatrix(X, label=y)
model = xgb.train(params, dtrain, num_boost_round=500)`,
  q: "This night-flow leak model performs worse than a version trained on a dense array. Why?",
  opts: [
    { t: "Unstored entries in CSR are treated as missing, so every real 0.0 flow becomes NaN and the model cannot tell zero flow from no reading.", ok: true, why: "CSR does not store zeros. XGBoost reads absent entries as missing." },
    { t: "CSR matrices are not supported by the hist method.", why: "They are supported; the semantics of zeros are the issue." },
    { t: "Sparse input disables early stopping.", why: "Unrelated." },
    { t: "Sparse input forces float16 precision.", why: "No such cast happens." },
  ],
  explain: "<p>Zero night flow is the most important value in a leak model. Use a dense array or DataFrame when zeros are meaningful, or set an explicit sentinel and <code>missing</code> value so the two cases differ.</p>",
});
XFE.quiz("m1-s-mono", {
  scenario: true,
  q: "Your inflow model for a combined sewer has monotone_constraints = {rain_24h_mm: +1}. SHAP shows the rain effect flattening above 40 mm, while operators say inflow keeps rising. The training data has 3 days above 40 mm. What does the constraint do here?",
  opts: [
    { t: "It guarantees the effect never decreases, but it cannot make it increase where there is no data. Leaves above 40 mm are fitted from 3 days and stay near the last step.", ok: true, why: "Constraints restrict direction. They add no information and do not extrapolate." },
    { t: "It forces a linear increase above 40 mm.", why: "Constraints only forbid decreases. Flat is allowed." },
    { t: "It is broken; a monotone feature should always keep rising.", why: "Non-decreasing includes constant." },
    { t: "It should be removed because it causes the flattening.", why: "Without it the curve could go down above 40 mm, which is worse." },
  ],
  explain: "<p>For extreme events, combine the model with a physical baseline (runoff coefficient × catchment area × rain) and let the trees predict the residual. That carries the trend beyond the observed range.</p>",
});
XFE.quiz("m1-s-highcard", {
  scenario: true,
  q: "A work-order cost model uses asset_id (38,000 levels) as a native categorical. Training error is very low; validation error on later months is worse than a model without asset_id. What should you do?",
  opts: [
    { t: "Drop asset_id and add asset attributes (class, material, age, diameter) plus out-of-fold or time-expanding encodings of past cost per asset.", ok: true, why: "Attributes generalise, and leak-safe history features keep the per-asset signal." },
    { t: "Raise max_cat_to_onehot to 40,000.", why: "One-vs-rest on 38k levels is slower and still memorises." },
    { t: "Lower learning_rate to 0.001.", why: "Slower learning does not stop memorising IDs." },
    { t: "Convert asset_id to an integer and treat it as numeric.", why: "Integer IDs have an arbitrary order. Splits on them are still memorisation." },
  ],
  explain: "<p>Partition splits over tens of thousands of levels fit noise: the gradient-sorted order of categories inside a node is computed from the training labels. Beyond a few hundred levels, switch to frequency and target-style encodings computed leak-free (Module 2).</p>",
});
XFE.quiz("m1-s-bias", {
  scenario: true,
  q: "Finance uses the sum of your daily cost predictions as next quarter's budget. The model trains on log1p(cost) with squared error. The budget comes in 18% below actual spend, while daily MAPE looks good. What is the cause?",
  opts: [
    { t: "Back-transformed predictions estimate the median of a right-skewed cost, which is below the mean. Sums of medians under-count totals.", ok: true, why: "expm1(E[log1p y]) ≤ E[y] for skewed targets; the gap grows with spread." },
    { t: "The model is overfit.", why: "Overfitting does not cause a consistent one-sided bias of this kind." },
    { t: "MAPE is the wrong metric, so the model is fine.", why: "The metric is fine for daily accuracy; the bias is in the total." },
    { t: "log1p cannot handle zero cost days.", why: "log1p(0) = 0, so zeros are handled." },
  ],
  explain: "<p>Use <code>reg:tweedie</code> or <code>reg:gamma</code>, which estimate the mean directly, or calibrate a multiplicative correction on validation data. Pick the objective that matches how the numbers are used.</p>",
});

XFE.page({
  id: "m1-practice",
  module: "m1",
  title: "Practice: how XGBoost sees features",
  nav: "Practice",
  summary: "Five realistic failures caused by the mechanics in this module.",
  html: `
  <p>Each scenario is drawn from a pattern that shows up in real projects. Decide what went wrong before reading the options.</p>
  <div data-quiz="m1-s-epoch"></div>
  <div data-quiz="m1-s-sparse"></div>
  <div data-quiz="m1-s-mono"></div>
  <div data-quiz="m1-s-highcard"></div>
  <div data-quiz="m1-s-bias"></div>
  `,
});
