/* Module 4: Validation & leakage. */
XFE.module({
  id: "m4",
  num: 4,
  title: "Validation & leakage",
  short: "Validation & leakage",
  blurb: "The six kinds of leakage, cross-validation that mirrors deployment, train/serve skew, adversarial validation and monitoring.",
});

/* ------------------------------------------------------------------ */
/* Page 1: Leakage                                                     */
/* ------------------------------------------------------------------ */
XFE.page({
  id: "m4-leakage",
  module: "m4",
  title: "Leakage: six ways the future gets in",
  nav: "Leakage types",
  summary: "Leakage is any information in a training feature that would not exist, or would be different, at the moment the model makes its prediction. It inflates offline scores and fails silently in production.",
  keywords: "target leakage temporal leakage revised data scd2 backfill preprocessing group leakage duplicate embargo smell test as-of join point in time",
  html: `
  <div class="callout key"><span class="label">One question catches most leaks</span>
  <p><em>“At the exact moment this prediction is made, would I have this value, with this exact content?”</em> Ask it about every column, every join and every fitted transform. A leak is a “no” you didn't notice.</p></div>

  <h2>The six types</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>Type</th><th>Water utility example</th><th>Desk booking example</th><th>Prevention</th></tr></thead>
    <tbody>
      <tr><td><b>Target</b></td><td><code>work_order_closed</code>, <code>repair_cost</code>, <code>alarm_acknowledged</code> when predicting pump failure</td><td><code>checked_in</code> or <code>cancellation_reason</code> when predicting no-shows</td><td>Ask “would I know this before the outcome?” for every column</td></tr>
      <tr><td><b>Temporal</b></td><td>24 h rolling mean that includes the target hour; centred moving average; profile computed on all data</td><td>Bookings-per-floor “last 7 days” that counts today's bookings made after the cutoff</td><td>Windows end at T − latency; as-of joins; expanding statistics</td></tr>
      <tr><td><b>Revised data</b></td><td>Backfilled or validated sensor values; current pipe material from an asset table that was corrected after a failure</td><td>Current desk type for a desk re-classified last month</td><td>Point-in-time versions: SCD2 joins on <code>valid_from &lt;= T &lt; valid_to</code></td></tr>
      <tr><td><b>Preprocessing</b></td><td>Target encoder, imputer or scaler fitted on the full dataset before splitting</td><td>Feature selection run on all rows, then cross-validated</td><td>Fit every transform inside each training fold</td></tr>
      <tr><td><b>Group</b></td><td>Same sensor in train and validation when the model must work on newly installed sensors</td><td>Same employee in both when predicting for new hires</td><td><code>GroupKFold</code> by entity</td></tr>
      <tr><td><b>Duplicate</b></td><td>Overlapping 7-day label windows straddle the split; duplicated readings from two SCADA historians</td><td>Recurring bookings copied as separate rows</td><td>Gap / embargo; deduplicate before splitting</td></tr>
    </tbody>
  </table></div>

  <h2>Target leakage</h2>
  <p>The feature is a consequence of the outcome. It is often perfectly legitimate data that simply arrives too late. A work order is closed <em>because</em> the pump failed. An alarm is acknowledged <em>because</em> it fired. Including either makes the model a lookup table for the label.</p>
  <p>Subtle versions are more common than obvious ones:</p>
  <ul>
    <li><b>Status columns that update in place.</b> <code>asset.status = 'decommissioned'</code> is set after the failure you are predicting.</li>
    <li><b>Counts that include the event.</b> “Work orders in the last 30 days” computed at end of day includes the failure's own corrective work order.</li>
    <li><b>Proxy timestamps.</b> <code>last_inspection_ts</code> jumps right after every failure because crews inspect after a break.</li>
    <li><b>Labels joined by entity, not time.</b> Joining a failure table on <code>asset_id</code> without a time condition tags every row of that asset with its eventual failure.</li>
  </ul>

  <h2>Temporal leakage</h2>
  <p>The value exists at prediction time in principle, but your feature was computed using rows from after it. The classic sources:</p>
  <ul>
    <li><b>Rolling windows that include the current row.</b> In SQL, <code>rows between 23 preceding and current row</code>. In polars, <code>rolling_mean</code> without a prior <code>shift</code>.</li>
    <li><b>Centred windows.</b> Smoothing with a window centred on t uses t + 1 … t + k.</li>
    <li><b>Joins without an as-of condition.</b> Weather joined on date gives an 06:00 forecast the day's actual rainfall.</li>
    <li><b>Full-data statistics.</b> Hour-of-week profiles, target encodings, zone medians or z-score parameters computed over the whole history, including validation and test periods.</li>
    <li><b>Ignoring ingestion latency.</b> If data lands two hours late, <code>lag_1</code> does not exist at T. See <a href="#m3-framing">Module 3 framing</a>.</li>
  </ul>
  ${XFE.code({
    sql: `
-- LEAKS: the window includes the row being predicted
avg(flow_lps) over (
  partition by tag_id order by hour_ts
  rows between 23 preceding and current row
) as flow_mean_24h

-- SAFE for a 1-step-ahead target with zero latency
avg(flow_lps) over (
  partition by tag_id order by hour_ts
  rows between 24 preceding and 1 preceding
) as flow_mean_24h`,
    polars: `
import polars as pl

# LEAKS: rolling window includes the current row
df = df.with_columns(
    pl.col("flow_lps").rolling_mean(window_size=24).over("tag_id").alias("flow_mean_24h")
)

# SAFE: shift first, then roll (shift by h + latency for longer horizons)
df = df.sort("tag_id", "hour_ts").with_columns(
    pl.col("flow_lps").shift(1).rolling_mean(window_size=24).over("tag_id").alias("flow_mean_24h")
)`,
  }, "The one-word difference between a leaking and a safe rolling feature. Both run without error.")}

  <h2>Revised-data leakage</h2>
  <p>Your warehouse stores the <em>current</em> truth. The model at prediction time saw the truth <em>as it was then</em>. These differ whenever data is corrected, backfilled or reclassified.</p>
  <ul>
    <li><b>Sensor validation.</b> Raw SCADA readings are later cleaned: spikes removed, gaps interpolated. Train on the cleaned version and the model never learns what a raw spike looks like at 06:00.</li>
    <li><b>Asset attributes.</b> After a main break, the crew discovers the pipe is cast iron, not ductile. The asset table is updated. Every historical row now “knows” the material that was only discovered because of the failure.</li>
    <li><b>Dimension tables.</b> Desk type, floor, zone assignment, pressure zone boundaries. Join on the version valid at T.</li>
  </ul>
  ${XFE.code({
    sql: `
-- Point-in-time join to an SCD2 dimension (dbt snapshot columns)
select
  f.asset_id,
  f.prediction_ts,
  a.material,
  a.diameter_mm,
  a.pressure_zone
from {{ ref('spine_asset_daily') }} f
join {{ ref('snap_assets') }} a
  on  a.asset_id = f.asset_id
  and a.dbt_valid_from <= f.prediction_ts
  and (a.dbt_valid_to > f.prediction_ts or a.dbt_valid_to is null)`,
    polars: `
import polars as pl

# snap: one row per (asset_id, dbt_valid_from) version
pit = (
    spine.sort("prediction_ts")
    .join_asof(
        snap.sort("dbt_valid_from"),
        left_on="prediction_ts",
        right_on="dbt_valid_from",
        by="asset_id",
        strategy="backward",   # latest version that started at or before T
    )
)`,
  }, "dbt snapshots give you valid_from / valid_to for free. A backward as-of join is the polars equivalent.")}
  <div class="callout warn"><span class="label">No history kept?</span><p>If a source has no snapshots, you cannot reconstruct the past. Start snapshotting it today, and for now either drop attributes that are edited after events, or accept the leak and measure it with a forward-looking backtest once snapshots accumulate.</p></div>

  <h2>Preprocessing leakage</h2>
  <p>Anything fitted to data is part of the model and must be fitted on training rows only. This includes target encoders, imputers, PCA/SVD on text, clipping thresholds chosen from percentiles, rare-level groupings, and feature selection. Selection is the one people forget: choosing features by SHAP on all rows, then cross-validating, uses validation labels to pick features. See <a href="#m5-importance">Module 5</a> for doing selection inside the loop.</p>

  <h2>Group leakage</h2>
  <p>If the model must generalise to new entities (newly commissioned sensors, new buildings, new hires), validation must contain entities the model has never seen. Otherwise entity-specific patterns, including raw IDs and ID-like features such as <code>install_date</code>, are rewarded. Use <code>GroupKFold</code> by entity, or grouped + time folds when you predict both new entities and the future.</p>
  <div data-quiz="m4-q-group"></div>

  <h2>Duplicate and overlap leakage</h2>
  <p>Near-identical rows on both sides of a split let the model “recognise” validation rows. In time series this comes from overlap: a label “failure within 7 days” at day d and day d + 1 share six days of outcome. If the last training day is d and the first validation day is d + 1, the training label already contains most of the validation label. Leave a gap of at least <code>max(horizon, label window)</code> between train and validation. In finance, dropping training rows whose labels overlap the validation period is called purging, and an extra gap after the validation period is called an embargo.</p>

  <div data-quiz="m4-q-types"></div>

  <h2>The leakage smell test</h2>
  <p>Run this whenever a model looks good. Tick items off for the model you are reviewing; ticks are saved in this browser.</p>
  ${XFE.checklist("smell", [
    "The score is too good for the problem (for example R² 0.99 on next-day demand, AUC 0.98 for failures a week out).",
    "One feature dominates SHAP. Explain why before celebrating.",
    "Performance drops sharply on the most recent fold, or in production compared with backtest.",
    "A SHAP dependence plot shows a sharp step right at the label boundary (for example days_since_last_work_order near 0).",
    "A feature's source table is updated after the event date (status columns, corrected attributes, closed_ts).",
    "A feature or encoding was computed over the full history, including validation and test periods.",
    "A join to a dimension or event table has no time condition.",
    "The same entity appears in train and validation although production needs new entities.",
    "Adversarial validation separates train from recent data with AUC well above 0.5.",
  ])}
  `,
});

XFE.quiz("m4-q-group", {
  q: "You predict daily desk occupancy for buildings the company will open next year. Folds are a random 5-fold split over (desk, day) rows. CV MAE is excellent. What is the main problem?",
  opts: [
    { t: "Random folds mix days, so lags leak.", why: "That matters too if you use lags, but it is not the main problem for unseen buildings." },
    { t: "Every validation desk also appears in training, so the score rewards memorising known desks.", ok: true, why: "New buildings have no rows in training. Validation must hold out whole buildings (or at least whole desks)." },
    { t: "MAE is the wrong metric for occupancy.", why: "MAE is reasonable here. The fold design is the issue." },
    { t: "Five folds are too few.", why: "Fold count does not fix entity overlap." },
  ],
  explain: "<p>Use <code>GroupKFold</code> grouped by building (the unit that will be new), and replace raw desk or building IDs with descriptive attributes: floor, desk type, near_window, team zone.</p>",
});

XFE.quiz("m4-q-types", {
  q: "A main-break model uses <code>pipe_material</code> from the current asset table. Crews often correct the material when they excavate after a break. Which leakage type is this?",
  opts: [
    { t: "Target leakage", why: "Close, but material is not a consequence of the outcome in itself. Its corrected value is." },
    { t: "Revised-data leakage", ok: true, why: "The historical row is using a value that was revised after, and because of, the event." },
    { t: "Preprocessing leakage", why: "Nothing was fitted here." },
    { t: "Duplicate leakage", why: "No overlapping rows are involved." },
  ],
  explain: "<p>The fix is a point-in-time join on a snapshot of the asset table. Without snapshots, broken pipes will look systematically more likely to be cast iron in training than they ever will be at prediction time.</p>",
});

/* ------------------------------------------------------------------ */
/* Page 2: Cross-validation                                            */
/* ------------------------------------------------------------------ */
XFE.page({
  id: "m4-cv",
  module: "m4",
  title: "Cross-validation that mirrors deployment",
  nav: "Cross-validation",
  summary: "The right CV scheme is the one that reproduces how the model will be used: what it is trained on, what it predicts, and what it has never seen.",
  keywords: "cross validation expanding window sliding window gap embargo groupkfold timeseriessplit holdout backtest early stopping best_iteration optuna tuning target encoding expanding profile",
  html: `
  <h2>Choosing a scheme</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>Scheme</th><th>Use when</th><th>Typical tool</th></tr></thead>
    <tbody>
      <tr><td>Random K-fold</td><td>Rows truly independent, no time element (rare for sensor data)</td><td><code>KFold(shuffle=True)</code></td></tr>
      <tr><td>Expanding window</td><td>Default for time series. Train grows, validate on the next block</td><td><code>TimeSeriesSplit</code> or explicit date cutoffs</td></tr>
      <tr><td>Sliding window</td><td>Old data no longer represents the system (re-zoning, new pumps, new booking policy)</td><td><code>TimeSeriesSplit(max_train_size=…)</code></td></tr>
      <tr><td>Gap / embargo</td><td>Always with lags or overlapping labels. Gap ≥ max(horizon, label window)</td><td><code>TimeSeriesSplit(gap=…)</code></td></tr>
      <tr><td>Grouped (by entity)</td><td>Must predict for new sensors, desks or assets</td><td><code>GroupKFold</code></td></tr>
      <tr><td>Grouped + time</td><td>New entities <em>and</em> the future. Strict but realistic</td><td>Date cutoffs plus held-out entity groups</td></tr>
    </tbody>
  </table></div>

  <p>Set the scheme, then describe your deployment on the right. The panel lists what the scheme gets wrong for that deployment.</p>
  <div data-sim="cv"></div>

  <h2>Match folds to deployment</h2>
  <p>Write down three facts, then make every fold reproduce them:</p>
  <ol>
    <li><b>Retraining cadence.</b> Retrain monthly and predict the next month, so each validation fold is one month.</li>
    <li><b>What is new at prediction time.</b> Only the future? Then folds are time-ordered. New sensors too? Then hold out sensor groups as well.</li>
    <li><b>Seasonality.</b> Use 4–8 folds spread across seasons. A model validated only on winter months tells you nothing about July irrigation peaks.</li>
  </ol>
  ${XFE.code({
    polars: `
import polars as pl
import xgboost as xgb
from datetime import date

# Monthly expanding-window folds with a gap (embargo) before each validation month.
cutoffs = [date(2024, m, 1) for m in (3, 5, 7, 9, 11)] + [date(2025, 1, 1)]
GAP_DAYS = 7          # >= max(horizon, label window)

def folds(df: pl.DataFrame):
    for start in cutoffs:
        end = start.replace(month=start.month + 1) if start.month < 12 else start.replace(year=start.year + 1, month=1)
        train = df.filter(pl.col("ts").dt.date() < pl.lit(start) - pl.duration(days=GAP_DAYS))
        valid = df.filter((pl.col("ts").dt.date() >= start) & (pl.col("ts").dt.date() < end))
        yield start, train, valid

scores = []
for start, tr, va in folds(features):
    dtr = xgb.DMatrix(tr.select(FEATURES).to_arrow(), label=tr["y"].to_numpy())
    dva = xgb.DMatrix(va.select(FEATURES).to_arrow(), label=va["y"].to_numpy())
    bst = xgb.train(params, dtr, num_boost_round=2000)
    pred = bst.predict(dva)
    scores.append({"month": start, "mae": float(abs(pred - va["y"].to_numpy()).mean())})

print(pl.DataFrame(scores))`,
    python: `
from sklearn.model_selection import TimeSeriesSplit, GroupKFold

# rows must be sorted by time for TimeSeriesSplit
tss = TimeSeriesSplit(n_splits=6, gap=7 * 24, test_size=30 * 24)   # hourly rows: 7-day gap, 30-day folds
for tr_idx, va_idx in tss.split(X):
    ...

# new sensors: hold out whole sensors
gkf = GroupKFold(n_splits=5)
for tr_idx, va_idx in gkf.split(X, y, groups=tag_id):
    ...`,
  }, "Explicit date cutoffs make folds readable in a review. TimeSeriesSplit works on row positions, so it assumes one row per time step across a sorted frame.")}
  <div class="callout warn"><span class="label">TimeSeriesSplit and stacked series</span><p>With hundreds of tags stacked in one frame, <code>TimeSeriesSplit</code> splits by row position, not timestamp. Rows for the same hour can land on both sides of a boundary. For global models, cut on timestamps as in the polars tab.</p></div>

  <h2>Backtest the whole pipeline</h2>
  <p>Folding a precomputed feature table only tests the model. Production runs the <em>feature pipeline</em> too. A true backtest rebuilds features as of each fold's cutoff, trains, predicts, and scores. This catches problems a static split cannot:</p>
  <ul>
    <li>profiles, encodings or zone statistics that were computed over all history;</li>
    <li>dimension joins that silently use current values;</li>
    <li>features that only exist after a backfill;</li>
    <li>train/serve differences in how the “now” row is built.</li>
  </ul>
  <p>With dbt, parameterise the cutoff with a variable so the same <code>features_*</code> models can be built as of any date:</p>
  ${XFE.code({
    dbt: `
-- models/features/features_zone_hourly.sql
{% set as_of = var('as_of_ts', none) %}

select *
from {{ ref('int_zone_hourly') }}
{% if as_of is not none %}
where hour_ts < '{{ as_of }}'::timestamp_ntz   -- nothing after the cutoff exists in this build
{% endif %}`,
    sql: `
-- run once per fold cutoff, e.g.
-- dbt build --select +features_zone_hourly --vars '{as_of_ts: "2024-07-01 06:00"}' --target backtest`,
  }, "Building features from inputs filtered to the cutoff is the strongest guard against full-history statistics.")}

  <h2>Keep a final holdout</h2>
  <p>Hold back the most recent period (for example the last 2–3 months). Do all tuning, feature selection and model choice on CV only. Score the holdout once, at the end, and report that number. If you look at the holdout repeatedly and adjust, it becomes another validation fold and stops being an honest estimate.</p>
  <div data-quiz="m4-q-holdout"></div>

  <h2>Early stopping and tuning without leakage</h2>
  <p>Early stopping chooses the number of trees by watching a validation set. That is a fit to the validation set, so a fold's score with early stopping on that same fold is slightly optimistic.</p>
  <ul>
    <li><b>Cleanest:</b> carve an inner validation slice from the end of each training fold. Stop on it, then score on the outer validation fold.</li>
    <li><b>Pragmatic:</b> stop on the outer fold, accept the small optimism, and keep the final holdout clean.</li>
    <li><b>Tune on CV, never report on the same folds.</b> Optuna (or any search) on time-based CV picks parameters. The holdout reports.</li>
    <li><b>Record <code>best_iteration</code> per fold.</b> When retraining on all data, use roughly the average, scaled up a little for the larger training set, or hold out a small recent slice to stop on.</li>
  </ul>
  ${XFE.code({
    polars: `
import numpy as np
import polars as pl
import xgboost as xgb
from datetime import timedelta

best_iters, scores = [], []
for start, tr, va in folds(features):
    # inner slice: the last 14 days of the training fold
    inner_cut = tr["ts"].max() - timedelta(days=14)
    fit = tr.filter(pl.col("ts") < inner_cut)
    stop = tr.filter(pl.col("ts") >= inner_cut)

    dfit = xgb.DMatrix(fit.select(FEATURES).to_arrow(), label=fit["y"].to_numpy())
    dstop = xgb.DMatrix(stop.select(FEATURES).to_arrow(), label=stop["y"].to_numpy())
    dva = xgb.DMatrix(va.select(FEATURES).to_arrow(), label=va["y"].to_numpy())

    bst = xgb.train(
        params, dfit, num_boost_round=5000,
        evals=[(dstop, "stop")], early_stopping_rounds=100, verbose_eval=False,
    )
    best_iters.append(bst.best_iteration)
    pred = bst.predict(dva, iteration_range=(0, bst.best_iteration + 1))
    scores.append(np.abs(pred - va["y"].to_numpy()).mean())

final_rounds = int(np.mean(best_iters) * 1.1)   # more data supports a few more trees
print(f"CV MAE {np.mean(scores):.3f} ± {np.std(scores):.3f}, retrain with {final_rounds} rounds")`,
  }, "The outer fold never influences when training stops. iteration_range makes the prediction use the best iteration explicitly.")}

  <h2>Target encoding and profiles in time series</h2>
  <p>Out-of-fold encoding (<a href="#m2-categorical">Module 2</a>) is not enough for time series, because other folds include the future. Use <b>expanding</b> statistics: each row sees only rows strictly before its timestamp, and only rows already landed at T.</p>
  ${XFE.code({
    sql: `
-- Expanding, smoothed target encoding of pump model, as of each day.
-- The spine has one row per pump per day, so many rows share a day within a model.
-- Aggregate to (model, day) first; otherwise ROWS frames count pumps, not days,
-- and "1 preceding" picks up other pumps' labels from the same day.
with daily as (
  select pump_model, prediction_ts::date as d,
         sum(failed_7d) as pos, count(*) as n
  from {{ ref('spine_pump_daily') }}
  group by 1, 2
),
global_daily as (
  select d, sum(pos) as pos, sum(n) as n from daily group by 1
),
enc as (
  select
    m.pump_model, m.d,
    sum(m.pos) over (partition by m.pump_model order by m.d
                     rows between unbounded preceding and 1 preceding) as prior_pos,
    sum(m.n)   over (partition by m.pump_model order by m.d
                     rows between unbounded preceding and 1 preceding) as prior_n
  from daily m
),
glob as (
  select d,
         sum(pos) over (order by d rows between unbounded preceding and 1 preceding)
       / nullif(sum(n) over (order by d rows between unbounded preceding and 1 preceding), 0) as prior_global
  from global_daily
)
select
  s.*,
  (coalesce(e.prior_pos, 0) + 20 * g.prior_global) / (coalesce(e.prior_n, 0) + 20) as te_pump_model
from {{ ref('spine_pump_daily') }} s
join enc  e on e.pump_model = s.pump_model and e.d = s.prediction_ts::date
join glob g on g.d = s.prediction_ts::date`,
    polars: `
import polars as pl

M = 20  # smoothing strength

# One row per pump per day: aggregate to (model, day) so that "earlier" means
# earlier days, not earlier rows of the same day.
daily = (
    df.group_by("pump_model", pl.col("prediction_ts").dt.date().alias("d"))
    .agg(pos=pl.col("failed_7d").sum(), n=pl.len())
    .sort("pump_model", "d")
    .with_columns(
        prior_pos=pl.col("pos").cum_sum().shift(1).over("pump_model").fill_null(0),
        prior_n=pl.col("n").cum_sum().shift(1).over("pump_model").fill_null(0),
    )
)
glob = (
    daily.group_by("d").agg(pl.col("pos").sum(), pl.col("n").sum()).sort("d")
    .select("d", prior_global=pl.col("pos").cum_sum().shift(1) / pl.col("n").cum_sum().shift(1))
)
df = (
    df.with_columns(d=pl.col("prediction_ts").dt.date())
    .join(daily.select("pump_model", "d", "prior_pos", "prior_n"), on=["pump_model", "d"], how="left")
    .join(glob, on="d", how="left")
    .with_columns(
        te_pump_model=(pl.col("prior_pos") + M * pl.col("prior_global"))
        / (pl.col("prior_n") + M)
    )
)`,
  }, "Smooth toward the global prior so early, sparse rows don't get extreme values. Aggregating per day first is what makes the frame mean days: with one row per pump per day, a raw ROWS frame counts pumps.")}
  <div class="callout leak"><span class="label">Label latency</span><p>A 7-day failure label is only known 7 days later. At prediction time T, rows from the last 7 days have no label yet. An expanding encoding that uses “1 preceding” still leaks those unresolved labels. Lag the encoding window by the label window: <code>rows between unbounded preceding and 7 preceding</code> on the per-day aggregate (one row per model per day, so 7 rows are 7 days), or filter <code>label_known_ts &lt;= prediction_ts</code>.</p></div>
  <p>Seasonal profiles follow the same rule: trailing or expanding windows, ending before T − latency. See <a href="#m3-context">Module 3</a>.</p>
  <div data-quiz="m4-q-es"></div>
  `,
});

XFE.quiz("m4-q-holdout", {
  q: "You tuned on 6 monthly CV folds and scored the last 3 months as holdout: MAE 4.1. You then try a new feature group, which improves holdout MAE to 3.8, so you keep it. What should you report?",
  opts: [
    { t: "3.8: it is the holdout score of the final model.", why: "The holdout informed a decision, so 3.8 is optimistic." },
    { t: "4.1: the first holdout number.", why: "That was a different model." },
    { t: "Evaluate the feature group on CV. The holdout has been used for selection, so you need a fresh period, or report it as a validation score.", ok: true, why: "Once you choose based on the holdout, it is a validation set." },
    { t: "Average the two holdout scores.", why: "Averaging doesn't remove the selection bias." },
  ],
  explain: "<p>Decisions belong on CV. If you must peek, wait for new data to accumulate and use that as the untouched test period.</p>",
});

XFE.quiz("m4-q-es", {
  q: "Each CV fold uses early stopping on its own validation month, and you report the average of those validation scores. What is the effect?",
  opts: [
    { t: "No effect: early stopping only picks the number of trees.", why: "Picking the number of trees is a fit to that data." },
    { t: "A small optimistic bias, because the stopping point was chosen on the same data you score.", ok: true, why: "Usually small, but real. Use an inner slice to remove it." },
    { t: "A large pessimistic bias.", why: "Stopping on the scoring set can only help that score." },
    { t: "It is target leakage.", why: "No feature uses the label. This is a model-selection bias." },
  ],
  explain: "<p>Accept it consciously, or stop on an inner slice from the end of the training fold. Either way, keep the final holdout clean.</p>",
});

/* ------------------------------------------------------------------ */
/* Page 3: Production                                                  */
/* ------------------------------------------------------------------ */
XFE.page({
  id: "m4-production",
  module: "m4",
  title: "Train/serve skew, adversarial validation and monitoring",
  nav: "Skew, drift & monitoring",
  summary: "A model can be validated correctly and still fail because production features differ from training features. Build both from one pipeline, test for drift before you ship, and monitor after.",
  keywords: "train serve skew dbt features late arriving data timezone dst logging adversarial validation psi drift prediction drift monitoring retraining trigger dbt tests freshness",
  html: `
  <h2>Train/serve skew</h2>
  <p>Skew is any difference between how a feature is computed for training rows and for the live prediction row. It is leakage's twin: offline scores look right, production is worse, and nothing errors.</p>
  <h3>One pipeline for both</h3>
  <p>Generate training and inference features from the <b>same dbt models</b>. One <code>features_*</code> model, run over historical windows for training and for “now” at inference, removes most skew. Two code paths (SQL for training, Python in a service for inference) drift apart within months.</p>
  ${XFE.code({
    dbt: `
-- models/features/features_tag_hourly.sql
{{ config(materialized='incremental', unique_key=['tag_id', 'forecast_origin_ts']) }}

with spine as (
  select tag_id, forecast_origin_ts
  from {{ ref('spine_tag_origin') }}           -- one row per tag per 06:00 origin
  {% if is_incremental() %}
  where forecast_origin_ts > (select max(forecast_origin_ts) from {{ this }})
  {% endif %}
)
select
  s.tag_id,
  s.forecast_origin_ts,
  -- every feature reads data landed before origin - latency
  avg(h.flow_lps) as flow_mean_24h,
  max(h.flow_lps) as flow_max_24h,
  count(h.flow_lps) / 24 as completeness_24h
from spine s
left join {{ ref('int_tag_hourly') }} h
  on  h.tag_id = s.tag_id
  and h.hour_ts >= dateadd(hour, -26, s.forecast_origin_ts)
  and h.hour_ts <  dateadd(hour, -2,  s.forecast_origin_ts)   -- 2 h ingestion latency
group by 1, 2`,
  }, "The same model produces historical rows for training and today's row for inference. Training selects old origins; the scoring job selects the newest.")}

  <h3>Where skew still creeps in</h3>
  <ul>
    <li><b>Late-arriving data.</b> At 06:00 the 04:00 hour may hold 40 of 60 readings. In training, that hour is complete. Mitigate by computing completeness features, using only fully landed hours, or by reconstructing training features from landing timestamps (<code>loaded_at &lt;= T</code>).</li>
    <li><b>Backfills.</b> Values not yet validated or backfilled at T are corrected later. Train from raw or snapshotted values if production sees raw.</li>
    <li><b>Timezones and DST.</b> Store and join in UTC; derive human-behaviour features (hour, day of week) in local time. Check the 23 h and 25 h days in both paths.</li>
    <li><b>Forecast vs actual drivers.</b> Production uses weather <em>forecasts</em>. Training on actuals inflates accuracy. Train on archived forecasts as of T.</li>
    <li><b>Defaults for missing entities.</b> A new sensor has no history. Training rarely contains rows with all-null lags; production does on day one.</li>
  </ul>
  <h3>Log production feature vectors</h3>
  <p>Write every scored feature vector, with its model version and timestamp, to a table. It costs little and gives you three things: drift monitoring, a direct comparison with the training distribution, and the ability to retrain on exactly what the model saw.</p>

  <h2>Adversarial validation</h2>
  <p>Label training rows 0 and the newest rows (validation, holdout or last month of production) 1. Train a classifier to tell them apart.</p>
  <ul>
    <li><b>AUC ≈ 0.5:</b> the distributions match.</li>
    <li><b>AUC ≫ 0.5:</b> some features drift. The classifier's top features tell you which: trends, IDs, raw timestamps, counters that only grow, upstream system changes.</li>
  </ul>
  <p>It is the fastest way to catch features that only work because they encode “when”. Remove them, normalise them (ratio to a trailing level), or make them relative.</p>
  ${XFE.code({
    polars: `
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

old = train.select(FEATURES).with_columns(is_new=pl.lit(0))
new = recent.select(FEATURES).with_columns(is_new=pl.lit(1))
adv = pl.concat([old, new]).sample(fraction=1.0, shuffle=True, seed=0)

X = adv.select(FEATURES).to_arrow()
y = adv["is_new"].to_numpy()
oof = np.zeros(len(y))
gain = {}
for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y):
    dtr = xgb.DMatrix(adv[tr].select(FEATURES).to_arrow(), label=y[tr])
    dva = xgb.DMatrix(adv[va].select(FEATURES).to_arrow(), label=y[va])
    bst = xgb.train({"objective": "binary:logistic", "max_depth": 4, "eta": 0.1}, dtr, 200)
    oof[va] = bst.predict(dva)
    for k, v in bst.get_score(importance_type="gain").items():
        gain[k] = gain.get(k, 0) + v

print("adversarial AUC:", round(roc_auc_score(y, oof), 3))
print(sorted(gain.items(), key=lambda kv: -kv[1])[:10])   # the drifting features`,
  }, "Random folds are correct here: the task is to separate the two populations, not to forecast.")}
  <div class="callout tip"><span class="label">Iterate</span><p>Drop or fix the top drifting feature and rerun. Stop when AUC is near 0.5 or the remaining drifters are features you expect to shift (temperature in a season change) and that the model handles through relative features.</p></div>

  <h2>Monitoring after deployment</h2>
  <h3>Feature drift</h3>
  <p>Track per feature: PSI against training (&lt; 0.1 stable · 0.1–0.25 watch · &gt; 0.25 investigate), percentage missing, and range violations. PSI is noisy at small sample sizes; try the production-rows slider.</p>
  <div data-sim="psi"></div>
  ${XFE.code({
    sql: `
-- Daily PSI per feature against training deciles.
-- training_feature_bins is saved at training time: one row per (feature_name, bin)
-- with lower/upper edges; bin 1 has lower = -inf, bin 10 has upper = +inf, p_train = 0.1.
with days as (
  select distinct scored_date, feature_name from {{ ref('fct_scored_features_long') }}
),
grid as (   -- every day x feature x bin, so empty bins still count
  select d.scored_date, d.feature_name, b.bin, b.lower_edge, b.upper_edge, b.p_train
  from days d
  join {{ ref('training_feature_bins') }} b using (feature_name)
),
counts as (
  select g.scored_date, g.feature_name, g.bin, g.p_train, count(l.feature_value) as n
  from grid g
  left join {{ ref('fct_scored_features_long') }} l
    on  l.scored_date  = g.scored_date
    and l.feature_name = g.feature_name
    and l.feature_value >= g.lower_edge
    and l.feature_value <  g.upper_edge
  group by 1, 2, 3, 4
),
shares as (
  select *, n / nullif(sum(n) over (partition by scored_date, feature_name), 0) as p_prod
  from counts
)
select
  scored_date, feature_name,
  sum((greatest(p_prod, 1e-4) - p_train) * ln(greatest(p_prod, 1e-4) / p_train)) as psi
from shares
group by 1, 2`,
  }, "Nulls fall in no bin, so track the missing rate as its own metric. The floor of 1e-4 stops an empty bin from producing ln(0).")}

  <h3>Prediction drift</h3>
  <p>Monitor the distribution of outputs over time. It is available immediately, long before actuals arrive. A sudden shift in predicted failure probability usually means an upstream feature changed.</p>

  <h3>Performance by segment</h3>
  <p>Once actuals land, track the metric by zone, municipality, sensor type and day type. An average can hide one pressure zone that went badly wrong after a valve change. Set a <b>retraining trigger</b> (for example MAE on any major segment more than 20% above its backtest level for two weeks) in addition to the scheduled retrain.</p>

  <h3>Upstream data quality</h3>
  <p>dbt tests on feature models catch most failures before they reach the model: nulls, impossible ranges, stale sources.</p>
  ${XFE.code({
    yaml: `
# models/features/_features.yml
version: 2
models:
  - name: features_tag_hourly
    tests:
      - dbt_utils.unique_combination_of_columns:
          combination_of_columns: [tag_id, forecast_origin_ts]
    columns:
      - name: flow_mean_24h
        tests:
          - not_null:
              config: { where: "completeness_24h > 0" }
          - dbt_utils.accepted_range:
              min_value: 0
              max_value: 5000
      - name: completeness_24h
        tests:
          - dbt_expectations.expect_column_mean_to_be_between:
              min_value: 0.9
              config: { severity: warn }

# models/sources.yml
sources:
  - name: scada
    loaded_at_field: _loaded_at
    freshness:
      warn_after: { count: 3, period: hour }
      error_after: { count: 6, period: hour }
    tables:
      - name: tag_readings`,
  }, "Freshness errors before the 06:00 scoring run are far cheaper than a morning of bad forecasts.")}
  <div data-quiz="m4-q-adv"></div>
  `,
});

XFE.quiz("m4-q-adv", {
  q: "Adversarial validation (train vs last month) gives AUC 0.93. The top feature is <code>cumulative_pump_starts</code>. What is the best fix?",
  opts: [
    { t: "Drop the adversarial check; AUC above 0.9 means the classifier overfit.", why: "It is telling you something real: that counter only grows." },
    { t: "Replace it with a rate such as pump starts in the last 7 days, or starts per day since install.", ok: true, why: "A relative or windowed version carries the signal without encoding time." },
    { t: "Add more trees to the main model.", why: "More capacity cannot extrapolate a counter beyond its training range." },
    { t: "Standardise it with a z-score.", why: "A monotone transform changes nothing for trees and the drift remains." },
  ],
  explain: "<p>Monotonically growing counters encode “when” and push new rows into the edge leaves. Windowed counts, rates and ratios to recent levels are stationary.</p>",
});

/* ------------------------------------------------------------------ */
/* Page 4: Practice                                                    */
/* ------------------------------------------------------------------ */
XFE.page({
  id: "m4-practice",
  module: "m4",
  title: "Practice: spot the leak",
  nav: "Practice: spot the leak",
  summary: "Six code-review scenarios. Each snippet runs without error and would pass a casual review. Find what the model would know that it shouldn't.",
  keywords: "practice scenarios leak dbt sql review",
  html: `
  <p>Read each snippet as if it arrived in a pull request. Unless stated otherwise, predictions are made daily at 06:00 and data lands with a 2-hour latency.</p>
  <div data-quiz="m4-s1"></div>
  <div data-quiz="m4-s2"></div>
  <div data-quiz="m4-s3"></div>
  <div data-quiz="m4-s4"></div>
  <div data-quiz="m4-s5"></div>
  <div data-quiz="m4-s6"></div>
  `,
});

XFE.quiz("m4-s1", {
  scenario: true,
  q: "Pump failure within 7 days, predicted daily. What leaks?",
  lang: "sql",
  code: `
select
  s.pump_id,
  s.prediction_date,
  count(w.work_order_id)                      as wo_count_30d,
  sum(iff(w.wo_type = 'CORRECTIVE', 1, 0))    as corrective_wo_30d,
  max(w.closed_ts)                            as last_wo_closed_ts
from {{ ref('spine_pump_daily') }} s
left join {{ ref('stg_work_orders') }} w
  on  w.pump_id = s.pump_id
  and w.created_ts >= dateadd(day, -30, s.prediction_date)
  and w.created_ts <  s.prediction_date
group by 1, 2`,
  opts: [
    { t: "The 30-day window should be 90 days.", why: "Window length is a tuning choice, not a leak." },
    { t: "<code>max(w.closed_ts)</code>: a work order created before T may close after T, so its closed_ts is in the future.", ok: true, why: "The join filters on created_ts only. closed_ts can be days after prediction_date." },
    { t: "Counting corrective work orders is target leakage.", why: "Past corrective work orders created before T are legitimate history." },
    { t: "The left join should be an inner join.", why: "An inner join would drop pumps with no work orders; that changes coverage, not leakage." },
  ],
  explain: "<p>Every column from an event table needs its own as-of check. Use <code>max(iff(w.closed_ts &lt; s.prediction_date, w.closed_ts, null))</code>, and better, read closed status from a snapshot. Also check whether work orders are back-dated: if <code>created_ts</code> can be edited, use the load timestamp.</p>",
});

XFE.quiz("m4-s2", {
  scenario: true,
  q: "Hourly zone demand, 24 h ahead, global model. Where is the leak?",
  lang: "sql",
  code: `
with profile as (
  select
    zone_id,
    dayofweek(hour_ts) as dow,
    hour(hour_ts)      as hr,
    avg(demand_lps)    as profile_how
  from {{ ref('int_zone_hourly') }}
  group by 1, 2, 3
)
select
  f.*,
  p.profile_how,
  f.demand_lag_168 / nullif(p.profile_how, 0) as ratio_lag168_to_profile
from {{ ref('features_zone_base') }} f
join profile p
  on p.zone_id = f.zone_id
 and p.dow = dayofweek(f.target_hour_ts)
 and p.hr  = hour(f.target_hour_ts)`,
  opts: [
    { t: "<code>demand_lag_168</code> is too old to help.", why: "Same hour last week is a strong, safe seasonal lag for a 24 h horizon." },
    { t: "The profile averages all history, including the validation period and the target hours themselves.", ok: true, why: "A full-data profile is temporal leakage: each row's own target contributes to its feature." },
    { t: "<code>nullif</code> hides divide-by-zero errors.", why: "That is the recommended guard." },
    { t: "Joining on day of week ignores holidays.", why: "A real weakness (use day_type), but it doesn't leak." },
  ],
  explain: "<p>Compute the profile as a trailing window as of each row, for example 8 weeks ending before T − latency: <code>avg(demand_lps) over (partition by zone_id, dayofweek(hour_ts), hour(hour_ts) order by hour_ts rows between 8 preceding and 1 preceding)</code>. With a 24 h horizon, “1 preceding” is last week's same hour, which is safely landed.</p>",
});

XFE.quiz("m4-s3", {
  scenario: true,
  q: "Desk no-show prediction, scored at 07:00 for today's bookings. What leaks?",
  lang: "sql",
  code: `
select
  b.booking_id,
  b.booking_date,
  b.desk_id,
  d.desk_type,
  d.floor,
  e.team,
  e.employee_no_show_rate,         -- from a nightly model refresh
  b.booked_at_ts,
  datediff(hour, b.booked_at_ts, b.slot_start_ts) as hours_booked_ahead,
  b.is_cancelled
from {{ ref('stg_bookings') }} b
join {{ ref('dim_desks') }} d     on d.desk_id = b.desk_id
join {{ ref('dim_employees') }} e on e.employee_id = b.employee_id`,
  opts: [
    { t: "<code>hours_booked_ahead</code>", why: "Known at booking time, so available at 07:00." },
    { t: "<code>is_cancelled</code> and <code>employee_no_show_rate</code>: one is set after scoring, the other is computed over all history including today.", ok: true, why: "Cancellation can happen after 07:00; the employee rate includes the outcomes being predicted. dim_desks and dim_employees are also current-state." },
    { t: "<code>floor</code>: floors should be one-hot encoded.", why: "Encoding is a modelling choice, not a leak." },
    { t: "Only the desk join, because desks get reclassified.", why: "That is a real revised-data risk, but not the strongest leak here." },
  ],
  explain: "<p>Use cancellation status <em>as of 07:00</em> (from a snapshot or event log), compute the employee no-show rate expanding up to the previous day, and join desk and employee attributes from snapshots. Several leaks in one query is normal; review every column.</p>",
});

XFE.quiz("m4-s4", {
  scenario: true,
  q: "Pressure forecast, 6 h ahead, data latency 2 h. Which feature leaks?",
  lang: "sql",
  code: `
select
  tag_id,
  hour_ts as target_hour_ts,
  lag(pressure_psi, 8)   over (partition by tag_id order by hour_ts) as p_lag_8,
  lag(pressure_psi, 24)  over (partition by tag_id order by hour_ts) as p_lag_24,
  avg(pressure_psi) over (partition by tag_id order by hour_ts
                          rows between 12 preceding and 6 preceding)  as p_mean_6_12,
  lag(pressure_psi, 168) over (partition by tag_id order by hour_ts) as p_lag_168
from {{ ref('int_tag_hourly_spine') }}`,
  opts: [
    { t: "<code>p_lag_8</code>", why: "8 = 6 h horizon + 2 h latency: exactly the smallest usable lag." },
    { t: "<code>p_mean_6_12</code>: its newest value is lag 6, which has not landed at T.", ok: true, why: "The window must end at 8 preceding or earlier." },
    { t: "<code>p_lag_24</code>", why: "24 ≥ 8, so it is available." },
    { t: "<code>p_lag_168</code>", why: "Same hour last week is available." },
  ],
  explain: "<p>Minimum lag = horizon + latency = 8. The rolling window should be <code>rows between 13 preceding and 8 preceding</code>. Also note that <code>ROWS</code> assumes one row per hour: build a complete tag × hour spine so gaps don't shift the window.</p>",
});

XFE.quiz("m4-s5", {
  scenario: true,
  q: "Main-break model trained with this pipeline. CV AUC 0.91, production AUC 0.71. What is the most likely cause?",
  lang: "python",
  code: `
import polars as pl
from sklearn.model_selection import KFold

df = pl.read_parquet("features_main_daily.parquet")    # one row per main per day

# encode soil type by break rate
te = df.group_by("soil_type").agg(pl.col("break_30d").mean().alias("te_soil"))
df = df.join(te, on="soil_type")

for tr, va in KFold(5, shuffle=True, random_state=0).split(df):
    ...  # train xgboost, score AUC`,
  opts: [
    { t: "Soil type has too many levels for target encoding.", why: "Soil type has a handful of levels; that is fine." },
    { t: "Two leaks: the encoding is fitted on all rows before splitting, and random folds over daily rows put overlapping 30-day labels of the same main in train and validation.", ok: true, why: "Preprocessing leakage plus duplicate/overlap leakage across random folds." },
    { t: "AUC is the wrong metric for rare breaks.", why: "PR-AUC would be more informative, but that doesn't explain the gap." },
    { t: "The model needs more trees.", why: "The gap is an evaluation problem, not capacity." },
  ],
  explain: "<p>Use time-ordered folds with a gap ≥ 30 days, and compute the encoding expanding over past rows whose labels had resolved. Consecutive days of the same main are near-duplicates with overlapping labels, which random folds reward heavily.</p>",
});

XFE.quiz("m4-s6", {
  scenario: true,
  q: "Reservoir inflow forecast for tomorrow, made at 06:00 today. What is wrong with the weather join?",
  lang: "sql",
  code: `
select
  s.reservoir_id,
  s.target_date,
  w.precip_mm,
  w.temp_max_c,
  sum(w.precip_mm) over (partition by s.reservoir_id order by s.target_date
                         rows between 2 preceding and current row) as precip_72h
from {{ ref('spine_reservoir_daily') }} s
join {{ ref('stg_weather_daily_observed') }} w
  on  w.station_id = s.station_id
  and w.obs_date   = s.target_date`,
  opts: [
    { t: "Nothing: weather is an external driver and always available.", why: "Observed weather for tomorrow does not exist at 06:00 today." },
    { t: "It joins observed weather for the target day (and the 72 h sum includes it). Production only has a forecast. Train on archived forecasts issued before T.", ok: true, why: "This is temporal leakage plus train/serve skew: offline accuracy reflects perfect weather knowledge." },
    { t: "precip_72h should be a 7-day sum.", why: "Window length is tuning, not leakage." },
    { t: "temp_max_c should be in Fahrenheit.", why: "Units don't matter for trees." },
  ],
  explain: "<p>Join a forecast archive on <code>issued_ts &lt;= prediction_ts</code> (latest issue as of T) for the target day, and use observed values only for days fully before T. With no archive, train on actuals with noise added at forecast-error scale, and measure the gap once forecasts accumulate.</p>",
});
