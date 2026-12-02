/* Module 3: Time series features. */
XFE.module({
  id: "m3",
  num: 3,
  title: "Time series features",
  short: "Time series",
  blurb: "Framing at the forecast origin, lags and rolling windows that respect latency, seasonal profiles, calendar, network and weather features, and multi-step strategies.",
});

/* ---------------- Page 1: Framing ---------------- */
XFE.page({
  id: "m3-framing",
  module: "m3",
  title: "Framing comes first",
  nav: "Framing, granularity, global models",
  summary: "Before any feature: when is the prediction made, what is predicted, and what has actually landed in the warehouse at that moment. Then choose how to aggregate raw readings, and whether one model serves every series.",
  keywords: "forecast origin horizon latency availability ingestion lag granularity hourly aggregation global model per-series scale normalisation series identity",
  html: `
  <p>XGBoost has no notion of time. Every row is an independent bag of numbers, and the model will happily use any column you give it. In time series work that means the model cannot protect you from using information you would not have had. The framing step defines that boundary precisely, and every feature after it is checked against it.</p>

  <h2>Origin, horizon, availability</h2>
  <p>Write these three down before touching a feature. They belong in the model's README and in the dbt model description.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Term</th><th>Meaning</th><th>Water utility example</th></tr></thead>
    <tbody>
      <tr><td><b>Forecast origin T</b></td><td>The moment the prediction is made.</td><td>06:00 local time daily, when the operations plan for the day is built.</td></tr>
      <tr><td><b>Horizon h</b></td><td>What is predicted, relative to T.</td><td>Hourly zone demand for each hour of the next 24 (h = 1…24). Or: pump failure within 7 days.</td></tr>
      <tr><td><b>Data availability at T</b></td><td>What has actually landed in the warehouse at T, including ingestion latency and late-arriving corrections.</td><td>SCADA historian data lands in Snowflake with a 2 h lag. At 06:00 the latest complete hour is 03:00–04:00.</td></tr>
    </tbody>
  </table></div>
  <div class="callout key"><span class="label">The rule</span>
  <p>Every feature is a function of data with <code>ts &lt;= T − latency</code>. With a 2 h lag, at 06:00 the latest usable value is 04:00. For the target hour T + h, <code>lag_1</code> of the target does not exist. The minimum lag is <code>latency + horizon</code>, measured from the target hour.</p></div>
  <div data-sim="availability"></div>
  <p>Two conventions are common, and mixing them is a classic bug:</p>
  <ul>
    <li><b>Target-relative lags.</b> <code>lag_k</code> is the value k hours before the target hour. Valid only for <code>k ≥ h + latency</code>, so the valid set changes with the horizon.</li>
    <li><b>Origin-relative features.</b> Every feature is anchored to the origin: “last landed value”, “mean of the 24 hours ending at T − latency”. The same features serve every horizon, and the horizon becomes a column. This is easier to keep correct and is the convention used in the rest of this module.</li>
  </ul>
  <div data-quiz="m3-q-latency"></div>

  <details class="deeper"><summary>Go deeper: latency is not one number</summary>
  <p>Measure availability; do not assume it. Different sources land at different speeds: SCADA every few minutes, AMI meter reads overnight, lab results days later, weather forecasts at fixed issue times. Some sources also revise: a historian may backfill a gap hours later, and a manual correction may arrive next week. Record <code>loaded_at</code> (or use Snowflake's metadata column on load) alongside the event timestamp, then check the distribution of <code>loaded_at − event_ts</code> per source. Use a high percentile (p95 or p99) as the latency in your framing, not the median. If the business needs a forecast at 06:00 even when the feed is late, also train with features that are sometimes stale: see the data quality features in this module.</p></details>

  <h2>Granularity: aggregate, do not just average</h2>
  <p>Sensors report every few seconds or minutes; the model usually works hourly. The mean alone throws away most of the information about transients, surges and instability. For each tag and hour keep:</p>
  <ul>
    <li><code>avg</code>, <code>min</code>, <code>max</code>, <code>stddev</code>, <code>last</code>, and the range <code>max − min</code>.</li>
    <li>Reading count and <b>completeness</b>: readings present ÷ readings expected. A mean over 3 readings is not the same quality as a mean over 60.</li>
    <li>Time above or below a threshold within the hour: minutes with pressure under 40 psi, minutes a pump ran.</li>
  </ul>
  <p>Within-hour min, max and std often carry more signal than the mean. A pressure transient that lasts four minutes barely moves the hourly mean but shows clearly in <code>min</code> and <code>stddev</code>.</p>
  ${XFE.code({
    polars: `
import polars as pl

# raw: tag_id, ts (Datetime, UTC), value  -- one row per reading, 1-minute cadence
hourly = (
    raw.sort("tag_id", "ts")
    .group_by_dynamic("ts", every="1h", group_by="tag_id", label="left")
    .agg(
        pl.col("value").mean().alias("v_avg"),
        pl.col("value").min().alias("v_min"),
        pl.col("value").max().alias("v_max"),
        pl.col("value").std().alias("v_std"),
        pl.col("value").last().alias("v_last"),
        pl.len().alias("n_readings"),
        (pl.col("value") < 40).sum().alias("min_below_40"),  # minutes under 40 psi
    )
    .with_columns(
        (pl.col("v_max") - pl.col("v_min")).alias("v_range"),
        (pl.col("n_readings") / 60).alias("completeness"),
    )
    .rename({"ts": "hour_ts"})
)`,
    sql: `
-- one row per tag per hour from 1-minute readings
select
    tag_id,
    date_trunc('hour', ts)                         as hour_ts,
    avg(value)                                     as v_avg,
    min(value)                                     as v_min,
    max(value)                                     as v_max,
    stddev(value)                                  as v_std,
    max_by(value, ts)                              as v_last,
    max(value) - min(value)                        as v_range,
    count(value)                                   as n_readings,
    count(value) / 60.0                            as completeness,
    count_if(value < 40)                           as min_below_40
from raw.scada_readings
group by tag_id, date_trunc('hour', ts)`,
    dbt: `
-- models/intermediate/int_tag_hourly.sql
{{ config(materialized='incremental', unique_key=['tag_id', 'hour_ts'], incremental_strategy='merge') }}

select
    tag_id,
    date_trunc('hour', ts)           as hour_ts,
    avg(value)                       as v_avg,
    min(value)                       as v_min,
    max(value)                       as v_max,
    stddev(value)                    as v_std,
    max_by(value, ts)                as v_last,
    count(value) / 60.0              as completeness,
    count_if(value < 40)             as min_below_40,
    max(loaded_at)                   as last_loaded_at
from {{ ref('stg_scada_readings') }}
{% if is_incremental() %}
  -- re-aggregate recent hours so late-arriving readings update their hour
  where ts >= (select dateadd(hour, -6, max(hour_ts)) from {{ this }})
{% endif %}
group by tag_id, date_trunc('hour', ts)`,
  }, "Hourly aggregation keeping shape, last value, completeness and time below threshold. Snowflake's max_by returns the value at the latest ts.")}
  <div class="callout warn"><span class="label">Partial hours</span>
  <p>The most recent hour is often only partly loaded. In training every hour is complete, so <code>v_avg</code> for the latest hour has a different meaning in production. Either exclude hours whose completeness is low from “last value” features, or carry <code>completeness</code> as a feature so the model can learn to discount it.</p></div>

  <h2>One global model or one per series?</h2>
  <p>With hundreds of tags, train <b>one global model</b> on all series stacked, with series attributes as features. It learns shared patterns (morning peaks, holiday dips, rain response) from far more data, generalises to tags with short histories, and leaves you with one model to monitor instead of hundreds. Per-series models make sense only for a handful of long, very different series.</p>
  <p>A global model has two problems to solve.</p>
  <h3>1. Scale differences</h3>
  <p>A 40 psi tag and an 80 psi tag cannot share leaves on raw values: the threshold <code>v_avg &lt; 55</code> means “low” for one and “normal” for the other. Normalise level features and the target per series, then invert on output:</p>
  <ul>
    <li><code>y / series_median_trailing_28d</code> or <code>y − series_profile</code> as the target.</li>
    <li>Level features expressed the same way: <code>lag / series_median_trailing_28d</code>.</li>
    <li>The normaliser must itself be computed from data available at T (trailing, not full-history).</li>
  </ul>
  <h3>2. Series identity</h3>
  <p>Include static attributes: zone, municipality, elevation, sensor type, pipe diameter, the DMA's customer mix. Add an encoded series ID only if you will predict known series forever; it lets the model memorise per-tag quirks but gives nothing for a new tag. Module 1 covers this trade-off for IDs in general.</p>
  ${XFE.code({
    polars: `
# Rows are forecast origins T. The scale is the trailing 28-day median as of
# T - latency, so it is known at T and the same value serves every horizon.
LAT = 2  # hours of ingestion latency
feat = (
    hourly.sort("tag_id", "hour_ts")
    .with_columns(
        pl.col("v_avg").shift(LAT).rolling_median(window_size=28 * 24, min_samples=7 * 24)
        .over("tag_id").alias("scale_28d"),
        pl.col("v_avg").shift(LAT).over("tag_id").alias("last_avg"),
    )
    .with_columns((pl.col("last_avg") / pl.col("scale_28d")).alias("last_scaled"))
)
# Target for horizon h: the value at T + h divided by the ORIGIN's scale_28d
# (see the multi-horizon table on the targets page). Never rescale with the
# target row's own trailing window: for h >= 1 it reaches past T - latency.
# prediction on the original scale: y_hat = y_scaled_hat * scale_28d (from the origin row)`,
    sql: `
select
    s.*,
    avg(v_avg) over (
        partition by tag_id order by hour_ts
        rows between 673 preceding and 2 preceding      -- 28 days, ending at T - 2h
    )                                                as scale_28d,      -- s.hour_ts is the origin T
    lag(v_avg, 2) over (partition by tag_id order by hour_ts)
      / nullif(scale_28d, 0)                         as last_scaled
from {{ ref('int_tag_hourly_spine') }} s
-- target for horizon h: y(T + h) / scale_28d of this origin row`,
  }, "Per-series scaling with a trailing window anchored at the forecast origin. Divide the target at T + h by the origin's scale, not by a window ending at the target hour, which would read hours after T − latency. Snowflake's MEDIAN window function accepts no ROWS frame, so the SQL uses a trailing mean; for a robust median, take daily medians first and average those. polars needs min_samples (min_periods in older versions) to avoid early NaNs being treated as valid.")}
  <div data-quiz="m3-q-global"></div>
  `,
});

/* ---------------- Page 2: Lags, rolling, momentum ---------------- */
XFE.page({
  id: "m3-lags",
  module: "m3",
  title: "Lags, rolling windows and momentum",
  nav: "Lags, rolling, momentum",
  summary: "The backbone of most time series feature sets: recent and seasonal lags, multi-scale rolling statistics, exponentially weighted means and change features. All of them end at T − latency, on a complete time spine.",
  keywords: "lag seasonal lag 24 168 acf pacf rolling window mean std quantile ewm exponentially weighted half-life difference seasonal difference slope acceleration volatility ratio time spine gaps dst",
  html: `
  <h2>Start with a complete time spine</h2>
  <p>Window functions count <em>rows</em>. If a tag is missing three hours, <code>rows between 24 preceding and 1 preceding</code> silently covers 27 hours, and <code>lag(24)</code> points to the wrong hour. Build a spine with every tag × every hour, left-join the hourly aggregates onto it, and let missing hours be NULL. Then <code>ROWS</code> means hours.</p>
  ${XFE.code({
    sql: `
-- models/intermediate/int_tag_hourly_spine.sql
with hours as (
    select dateadd(hour, row_number() over (order by seq4()) - 1, '2022-01-01'::timestamp_ntz) as hour_ts
    from table(generator(rowcount => 50000))            -- ~5.7 years of hours
),
tags as (
    select tag_id, commissioned_at from {{ ref('dim_tag') }}
)
select t.tag_id, h.hour_ts, a.v_avg, a.v_min, a.v_max, a.v_std, a.completeness
from tags t
join hours h
  on h.hour_ts >= date_trunc('hour', t.commissioned_at)
 and h.hour_ts <  date_trunc('hour', current_timestamp())
left join {{ ref('int_tag_hourly') }} a
  on a.tag_id = t.tag_id and a.hour_ts = h.hour_ts`,
    polars: `
# fill in missing hours per tag; new rows get nulls in the value columns
spine = (
    hourly.sort("tag_id", "hour_ts")
    .upsample(time_column="hour_ts", every="1h", group_by="tag_id", maintain_order=True)
    .with_columns(pl.col("tag_id").forward_fill())
)`,
  }, "Use row_number() over seq4() rather than seq4() alone: seq4 is not guaranteed gap-free. Work in UTC for the spine; join local time in for calendar features.")}
  <div class="callout warn"><span class="label">Daylight saving time</span>
  <p>In local time, Ontario has one 23-hour day in March and one 25-hour day in November. A local-time spine has a missing hour and a duplicated hour, so <code>lag(24)</code> is wrong twice a year and the duplicated hour breaks unique keys. Store and join on UTC so the spine is continuous. Derive <em>human-behaviour</em> features (hour of day, day of week) from local time, because demand follows the clock on the wall. “Same hour yesterday” is then best computed as a join on local date − 1 and local hour, rather than a fixed 24-row lag, if the DST days matter to you.</p></div>

  <h2>Lags</h2>
  <ul>
    <li><b>Recent lags:</b> the minimum available lag and a few after it: <code>h, h+1, h+2 …</code> where h = latency + horizon for target-relative lags. In origin-relative form: the last landed value and the one before it.</li>
    <li><b>Seasonal lags:</b> 24 h (same hour yesterday), 168 h (same hour last week), maybe 336 h. 8,760 h (same hour last year) only if you have several years and strong annual seasonality. Each must still be ≥ the minimum available lag.</li>
    <li><b>Lag selection:</b> ACF and PACF plots of the (deseasonalised) target show which lags carry signal. For utility demand, recent + daily + weekly lags usually capture most of it.</li>
    <li><b>Lags of other variables:</b> temperature, upstream flow, pump status, reservoir level, each at the lag its own physics and its own latency allow.</li>
  </ul>

  <h2>Rolling windows</h2>
  <ul>
    <li><b>Multi-scale windows:</b> 3 h, 6 h, 24 h, 7 d, 28 d. Short windows track the current state; long windows give the baseline it is compared with.</li>
    <li><b>Statistics:</b> mean, median, std, min, max, p10/p90, share of hours above a threshold, null count.</li>
    <li><b>Always end the window at or before T − latency.</b> Never include the current row. In SQL, <code>rows between N preceding and L preceding</code> where L ≥ 1 (and ≥ latency). In polars, <code>shift</code> first, then roll.</li>
    <li><b>Exponentially weighted means</b> with several half-lives (6 h, 24 h, 7 d) give smooth recency weighting with fewer columns than a full set of windows.</li>
  </ul>
  ${XFE.code({
    polars: `
LAT = 2  # hours between the event and its arrival in Snowflake

def past(col: str) -> pl.Expr:
    """Value as of T - latency, per tag. Every window below starts from this."""
    return pl.col(col).shift(LAT).over("tag_id")

feat = spine.sort("tag_id", "hour_ts").with_columns(
    past("v_avg").alias("last_avg"),
    pl.col("v_avg").shift(24).over("tag_id").alias("lag_24"),
    pl.col("v_avg").shift(168).over("tag_id").alias("lag_168"),
    *[
        pl.col("v_avg").shift(LAT).rolling_mean(window_size=w, min_samples=max(1, w // 2))
        .over("tag_id").alias(f"roll_mean_{w}h")
        for w in (3, 6, 24, 168, 672)
    ],
    pl.col("v_avg").shift(LAT).rolling_std(window_size=24, min_samples=12).over("tag_id").alias("roll_std_24h"),
    pl.col("v_avg").shift(LAT).rolling_std(window_size=672, min_samples=168).over("tag_id").alias("roll_std_28d"),
    pl.col("v_max").shift(LAT).rolling_max(window_size=24, min_samples=12).over("tag_id").alias("roll_max_24h"),
    pl.col("v_avg").shift(LAT).rolling_quantile(quantile=0.9, window_size=168, min_samples=84).over("tag_id").alias("roll_p90_7d"),
    pl.col("v_avg").is_null().cast(pl.Int32).shift(LAT).rolling_sum(window_size=24).over("tag_id").alias("nulls_24h"),
    *[
        pl.col("v_avg").shift(LAT).ewm_mean(half_life=hl, ignore_nulls=True).over("tag_id").alias(f"ewm_{hl}h")
        for hl in (6, 24, 168)
    ],
)`,
    sql: `
select
    tag_id, hour_ts,
    lag(v_avg, 2)   over (partition by tag_id order by hour_ts)  as last_avg,
    lag(v_avg, 24)  over (partition by tag_id order by hour_ts)  as lag_24,
    lag(v_avg, 168) over (partition by tag_id order by hour_ts)  as lag_168,
    avg(v_avg)      over (partition by tag_id order by hour_ts rows between 4 preceding   and 2 preceding) as roll_mean_3h,
    avg(v_avg)      over (partition by tag_id order by hour_ts rows between 25 preceding  and 2 preceding) as roll_mean_24h,
    avg(v_avg)      over (partition by tag_id order by hour_ts rows between 169 preceding and 2 preceding) as roll_mean_7d,
    stddev(v_avg)   over (partition by tag_id order by hour_ts rows between 25 preceding  and 2 preceding) as roll_std_24h,
    stddev(v_avg)   over (partition by tag_id order by hour_ts rows between 673 preceding and 2 preceding) as roll_std_28d,
    max(v_max)      over (partition by tag_id order by hour_ts rows between 25 preceding  and 2 preceding) as roll_max_24h,
    count_if(v_avg is null) over (partition by tag_id order by hour_ts rows between 25 preceding and 2 preceding) as nulls_24h
from {{ ref('int_tag_hourly_spine') }}`,
    dbt: `
-- models/features/features_tag_hourly.sql
{{ config(materialized='incremental', unique_key=['tag_id', 'hour_ts'], incremental_strategy='merge') }}

{% set lat = 2 %}
with src as (
    select * from {{ ref('int_tag_hourly_spine') }}
    {% if is_incremental() %}
      -- pull enough history for the longest window (28 d) plus latency
      where hour_ts >= (select dateadd(hour, -(672 + {{ lat }} + 24), max(hour_ts)) from {{ this }})
    {% endif %}
),
feat as (
    select
        tag_id, hour_ts,
        lag(v_avg, {{ lat }}) over (partition by tag_id order by hour_ts) as last_avg,
        {% for w in [3, 6, 24, 168, 672] %}
        avg(v_avg) over (partition by tag_id order by hour_ts
                         rows between {{ w + lat - 1 }} preceding and {{ lat }} preceding) as roll_mean_{{ w }}h,
        {% endfor %}
        stddev(v_avg) over (partition by tag_id order by hour_ts
                            rows between {{ 24 + lat - 1 }} preceding and {{ lat }} preceding) as roll_std_24h
    from src
)
select * from feat
{% if is_incremental() %}
  where hour_ts > (select max(hour_ts) from {{ this }})   -- only write new rows
{% endif %}`,
  }, "Every window ends at T − 2 h. A window of w hours ending L hours back is “rows between w + L − 1 preceding and L preceding”. The dbt version reads extra history on incremental runs so long windows are complete, then writes only new rows.")}
  <div class="callout tip"><span class="label">EWM in SQL</span>
  <p>Snowflake has no built-in exponentially weighted window. Either compute EWMs in Python (Snowpark or a polars step), or approximate with a weighted sum over a bounded ROWS window. A half-life of 24 h needs roughly 5 half-lives (120 rows) before the truncated tail is negligible.</p></div>
  <div data-quiz="m3-q-rolling"></div>

  <h2>Change and momentum</h2>
  <p>Trees see levels. They cannot compute a difference between two columns, so give them the change directly.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Feature</th><th>Formula (target-relative, minimum lag h)</th><th>What it says</th></tr></thead>
    <tbody>
      <tr><td>First difference</td><td><code>y(t−h) − y(t−h−1)</code></td><td>Rising or falling right now.</td></tr>
      <tr><td>Seasonal difference</td><td><code>y(t−h) − y(t−h−168)</code></td><td>Higher or lower than this time last week.</td></tr>
      <tr><td>Window ratio</td><td><code>roll_mean_24h / roll_mean_7d</code></td><td>&gt; 1 means the last day is above the weekly level.</td></tr>
      <tr><td>Slope</td><td>Rolling regression slope over 24 h</td><td>Trend strength; its change is acceleration.</td></tr>
      <tr><td>Volatility ratio</td><td><code>roll_std_24h / roll_std_28d</code></td><td>Rising volatility is an early sign of instability (air in mains, failing PRV).</td></tr>
    </tbody>
  </table></div>
  ${XFE.code({
    polars: `
# rolling OLS slope over the last 24 landed hours: slope = cov(t, y) / var(t)
W = 24
feat = feat.with_columns(
    pl.int_range(pl.len()).over("tag_id").cast(pl.Float64).alias("t_idx")
).with_columns(
    (pl.col("last_avg") - pl.col("last_avg").shift(1).over("tag_id")).alias("diff_1"),
    (pl.col("last_avg") - pl.col("last_avg").shift(168).over("tag_id")).alias("diff_168"),
    (pl.col("roll_mean_24h") / pl.col("roll_mean_168h")).alias("ratio_24h_7d"),
    (pl.col("roll_std_24h") / pl.col("roll_std_28d")).alias("vol_ratio"),
    pl.rolling_cov(pl.col("t_idx"), pl.col("last_avg"), window_size=W).over("tag_id").alias("_cov"),
    pl.col("t_idx").rolling_var(window_size=W).over("tag_id").alias("_var"),
).with_columns(
    (pl.col("_cov") / pl.col("_var")).alias("slope_24h")
).with_columns(
    (pl.col("slope_24h") - pl.col("slope_24h").shift(24).over("tag_id")).alias("accel_24h")
).drop("_cov", "_var", "t_idx")`,
    sql: `
-- Snowflake's REGR_SLOPE windows take PARTITION BY only (no sliding frame),
-- so build the rolling OLS slope from rolling sums: slope = cov(t, y) / var(t)
with base as (
    select
        *,
        row_number() over (partition by tag_id order by hour_ts)::float as t   -- spine has no gaps
    from {{ ref('features_tag_hourly') }}
),
sums as (
    select
        *,
        count(last_avg)       over (partition by tag_id order by hour_ts rows between 23 preceding and current row) as n,
        sum(t)                over (partition by tag_id order by hour_ts rows between 23 preceding and current row) as sx,
        sum(last_avg)         over (partition by tag_id order by hour_ts rows between 23 preceding and current row) as sy,
        sum(t * last_avg)     over (partition by tag_id order by hour_ts rows between 23 preceding and current row) as sxy,
        sum(t * t)            over (partition by tag_id order by hour_ts rows between 23 preceding and current row) as sxx
    from base
)
select
    *,
    last_avg - lag(last_avg, 1)   over (partition by tag_id order by hour_ts) as diff_1,
    last_avg - lag(last_avg, 168) over (partition by tag_id order by hour_ts) as diff_168,
    roll_mean_24h / nullif(roll_mean_7d, 0)                                  as ratio_24h_7d,
    roll_std_24h  / nullif(roll_std_28d, 0)                                  as vol_ratio,
    (n * sxy - sx * sy) / nullif(n * sxx - sx * sx, 0)                       as slope_24h  -- per hour
from sums`,
  }, "Momentum features are built from already-lagged columns, so a frame ending at “current row” is safe here: last_avg itself ends at T − 2 h. Nulls in last_avg are dropped from sy and sxy but not from sx and sxx, so filter rows with low n or fill gaps first.")}
  <div class="callout leak"><span class="label">Centred windows</span>
  <p>Smoothing with a centred moving average (pandas <code>rolling(center=True)</code>, or a frame like <code>between 3 preceding and 3 following</code>) is a common way to “clean” a series before building features. It reads the future. Clean with trailing windows only, or not at all.</p></div>
  `,
});

/* ---------------- Page 3: Profiles, calendar, context ---------------- */
XFE.page({
  id: "m3-context",
  module: "m3",
  title: "Profiles, calendar, events and the network",
  nav: "Profiles, calendar, network, weather",
  summary: "The strongest features describe what is normal for this series at this time, and what is different about now: holidays, pump state, neighbouring sensors, weather and data quality.",
  keywords: "seasonal profile hour of week deviation ratio calendar ontario statutory holiday day_type university term waterloo dst fourier events regime state duration short cycling cross-series zone aggregate leave one out peer deviation upstream cross-correlation water balance weather degree hours precipitation forecast archive data quality flatline staleness",
  html: `
  <h2>Seasonal profiles (very strong)</h2>
  <p>For each series, compute the typical value for this time slot from history: the mean by series × hour-of-week (168 slots), or series × hour × day type. Then express the recent value relative to it:</p>
  <ul>
    <li><code>deviation = recent_value − profile_how</code></li>
    <li><code>ratio = recent_value / profile_how</code></li>
  </ul>
  <p>The model then predicts <em>how far from normal</em>, which is stationary and survives trends. The profile itself is also a strong feature, and the profile at the <em>target</em> hour is a ready-made baseline forecast. Compute profiles on training data only, or better, with a trailing window as of each row.</p>
  ${XFE.code({
    sql: `
-- hour-of-week profile, trailing 8 weeks, as-of each row
avg(avg_flow) over (
  partition by tag_id, dayofweekiso(hour_local), hour(hour_local)
  order by hour_ts
  rows between 8 preceding and 1 preceding
) as profile_how_8w`,
    polars: `
feat = feat.with_columns(
    pl.col("hour_local").dt.weekday().alias("dow"),
    pl.col("hour_local").dt.hour().alias("hod"),
).sort("tag_id", "hour_ts").with_columns(
    # within each (tag, dow, hod) slot, rows are one week apart:
    # shift(1) excludes the current week, rolling_mean(8) averages the previous 8 weeks
    pl.col("v_avg").shift(1).rolling_mean(window_size=8, min_samples=3)
    .over("tag_id", "dow", "hod").alias("profile_how_8w")
).with_columns(
    (pl.col("last_avg") - pl.col("profile_how_8w")).alias("dev_from_profile"),
    (pl.col("last_avg") / pl.col("profile_how_8w")).alias("ratio_to_profile"),
)`,
  }, "Partitioning by tag, weekday and hour makes each partition one row per week, so “8 preceding and 1 preceding” means the previous 8 weeks. Use local time for the slot, because demand follows the wall clock; dayofweekiso avoids depending on the WEEK_START session parameter. Order by the UTC hour_ts so the 25-hour day's repeated local hour stays in sequence.")}
  <div class="callout warn"><span class="label">Compare like with like</span>
  <p><code>dev_from_profile</code> above compares the last landed hour (T − 2 h) with the profile for the <em>current</em> slot. For a clean deviation, compare each value with the profile of its own slot: <code>last_avg − lag(profile_how_8w, 2)</code>. For the forecast, also add the profile at the <em>target</em> hour.</p></div>
  <div data-sim="profile"></div>
  <div data-quiz="m3-q-profile"></div>

  <h2>Calendar</h2>
  <ul>
    <li>Hour, day of week, weekend, month, day of year, week of year.</li>
    <li><b>Ontario statutory holidays</b> (New Year's Day, Family Day, Good Friday, Victoria Day, Canada Day, Labour Day, Thanksgiving, Christmas, Boxing Day), plus the civic holiday in August and flags for the day before, day after and long weekends. Holidays behave like Sundays, so a <code>day_type</code> feature (workday / Saturday / Sunday-or-holiday) often beats raw day of week.</li>
    <li><b>School and university terms.</b> Waterloo has large term-driven population swings (two universities and a college). Flags for term, exams, reading week and move-in/move-out explain shifts in residential demand that no weather feature will.</li>
    <li><b>DST:</b> use local time for behaviour features, UTC for storage and joins. Expect a 23 h and a 25 h day every year; make sure spines and lags handle them.</li>
    <li><b>Fourier terms:</b> <code>sin(2πk·hour/24)</code>, <code>cos(2πk·hour/24)</code> and <code>sin/cos(2πk·doy/365.25)</code> for k = 1…3. Optional for daily cycles, because trees split on hour directly. Helpful for smooth annual seasonality, where day-of-year alone needs many splits.</li>
  </ul>
  ${XFE.code({
    polars: `
import math
feat = feat.join(holidays.select("date_local", "holiday_name"), on="date_local", how="left").with_columns(
    pl.col("holiday_name").is_not_null().alias("is_holiday"),
    pl.col("hour_local").dt.ordinal_day().alias("doy"),
).with_columns(
    pl.when(pl.col("is_holiday") | (pl.col("dow") == 7)).then(pl.lit("sun_hol"))
      .when(pl.col("dow") == 6).then(pl.lit("sat"))
      .otherwise(pl.lit("workday")).cast(pl.Categorical).alias("day_type"),
    pl.col("is_holiday").shift(-24).over("tag_id").fill_null(False).alias("is_day_before_holiday"),
    *[f(2 * math.pi * k * pl.col("doy") / 365.25).alias(f"{n}_doy_{k}")
      for k in (1, 2, 3) for f, n in ((pl.Expr.sin, "sin"), (pl.Expr.cos, "cos"))],
)`,
    sql: `
select
    s.*,
    h.holiday_name is not null                                       as is_holiday,
    case when h.holiday_name is not null or dayofweekiso(s.hour_local) = 7 then 'sun_hol'
         when dayofweekiso(s.hour_local) = 6 then 'sat'
         else 'workday' end                                          as day_type,
    t.term_code, t.is_exam_period,
    sin(2 * pi() * dayofyear(s.hour_local) / 365.25)                 as sin_doy_1,
    cos(2 * pi() * dayofyear(s.hour_local) / 365.25)                 as cos_doy_1
from {{ ref('features_tag_hourly') }} s
left join {{ ref('dim_ontario_holiday') }} h on h.date_local = s.hour_local::date
left join {{ ref('dim_academic_term') }}   t on s.hour_local::date between t.start_date and t.end_date`,
  }, "Calendar features are known in advance, so the day-before-holiday flag can look forward. This is the one place a future-looking shift is safe: the calendar is published.")}

  <h2>Events, regimes and state</h2>
  <ul>
    <li><b>Time since / until:</b> last pump start, last main break in the zone, last rain over 10 mm, next scheduled maintenance.</li>
    <li><b>Event counts:</b> pump cycles in the last 24 h, alarms in the last 7 d.</li>
    <li><b>State and duration in state:</b> pump on/off, valve position, how long in the current state. Short-cycling (many state changes per hour) is often a strong failure signal.</li>
    <li><b>Regime flags:</b> operating mode, fire-flow event, reservoir fill or draw cycle.</li>
  </ul>
  ${XFE.code({
    sql: `
select
    pump_id, hour_ts,
    datediff('hour',
        max(case when started_in_hour then hour_ts end) over (
            partition by pump_id order by hour_ts rows between unbounded preceding and 2 preceding),
        hour_ts)                                                            as hours_since_start,
    sum(n_starts) over (partition by pump_id order by hour_ts
                        rows between 25 preceding and 2 preceding)          as starts_24h,
    -- run length of the current state, as of T - 2h
    datediff('hour',
        max(case when state_changed then hour_ts end) over (
            partition by pump_id order by hour_ts rows between unbounded preceding and 2 preceding),
        hour_ts)                                                            as hours_in_state
from {{ ref('int_pump_hourly') }}`,
    polars: `
pump = pump.sort("pump_id", "hour_ts").with_columns(
    pl.when(pl.col("started_in_hour")).then(pl.col("hour_ts")).shift(LAT)
      .forward_fill().over("pump_id").alias("_last_start"),
    pl.col("n_starts").shift(LAT).rolling_sum(window_size=24, min_samples=1).over("pump_id").alias("starts_24h"),
).with_columns(
    ((pl.col("hour_ts") - pl.col("_last_start")).dt.total_hours()).alias("hours_since_start"),
).drop("_last_start")`,
  }, "Time-since features: carry the timestamp of the last event forward, lagged by latency, then subtract. starts_24h counts starts that have landed.")}

  <h2>Cross-series and network features</h2>
  <p>Sensors in a water network are physically connected. Use that.</p>
  <ul>
    <li><b>Zone and municipality aggregates</b> at T − latency: mean, median, std across the zone's tags. Use leave-one-out for the tag's own zone so its own value is not double counted.</li>
    <li><b>Deviation from peers:</b> <code>tag_value − zone_median</code>. A sensor diverging from its zone is a sensor fault or a local event (a break, a stuck PRV).</li>
    <li><b>Upstream and downstream lags:</b> reservoir level or pump flow at lag k for downstream pressure. Choose k with cross-correlation on training data.</li>
    <li><b>Ratios between related series:</b> zone inflow ÷ sum of metered consumption. A rising night-flow ratio is the classic leak signal (water balance).</li>
  </ul>
  ${XFE.code({
    sql: `
select
    f.*,
    (sum(last_avg) over (partition by zone_id, hour_ts) - last_avg)
      / nullif(count(last_avg) over (partition by zone_id, hour_ts) - 1, 0)   as zone_mean_loo,
    last_avg - median(last_avg) over (partition by zone_id, hour_ts)           as dev_from_zone_median
from {{ ref('features_tag_hourly') }} f
join {{ ref('dim_tag') }} d using (tag_id)`,
    polars: `
feat = feat.join(dim_tag.select("tag_id", "zone_id"), on="tag_id").with_columns(
    ((pl.col("last_avg").sum() - pl.col("last_avg")) /
     (pl.col("last_avg").count() - 1)).over("zone_id", "hour_ts").alias("zone_mean_loo"),
    (pl.col("last_avg") - pl.col("last_avg").median().over("zone_id", "hour_ts")).alias("dev_from_zone_median"),
)`,
  }, "Leave-one-out zone mean. Because last_avg is already lagged, the zone aggregate is also as of T − latency.")}

  <h2>External drivers</h2>
  <ul>
    <li><b>Weather:</b> temperature, heating and cooling degree-hours (base 18 °C), precipitation, cumulative precipitation over 24 h / 72 h / 7 d (inflow and infiltration), humidity, snowmelt.</li>
    <li><b>Lagged effects:</b> irrigation demand responds to consecutive hot, dry days. Build rolling dryness and heat features (dry days in a row, cooling degree-hours over 72 h), not just today's value.</li>
    <li><b>Forecast vs actual.</b> If production uses weather <em>forecasts</em>, train on <em>archived forecasts as issued at T</em>. Training on observed actuals inflates offline accuracy, because the model learns to trust perfect weather it will never have. No archive? Start archiving now; meanwhile train on actuals with added noise matched to forecast error, or accept and measure the gap.</li>
  </ul>
  ${XFE.code({
    sql: `
-- the forecast that was actually available at each forecast origin
select
    o.zone_id, o.origin_ts, o.target_ts,
    w.temp_c        as fc_temp_c,
    w.precip_mm     as fc_precip_mm
from {{ ref('forecast_origins') }} o
asof join {{ ref('stg_weather_forecast_issues') }} w
  match_condition(o.origin_ts >= w.issued_at)
  on o.zone_id = w.zone_id and o.target_ts = w.valid_ts`,
    polars: `
fc = origins.sort("origin_ts").join_asof(
    forecast_issues.sort("issued_at"),
    left_on="origin_ts", right_on="issued_at",
    by=["zone_id", "valid_ts"],          # valid_ts renamed to match target hour
    strategy="backward",                 # latest issue at or before the origin
)`,
  }, "Snowflake's ASOF JOIN picks the latest forecast issue at or before each origin. The ON columns must match exactly; the MATCH_CONDITION does the as-of part.")}

  <h2>Data quality features</h2>
  <ul>
    <li><code>readings_in_window / expected_readings</code></li>
    <li>Minutes since the last good reading (staleness).</li>
    <li>Flatline flag (<code>roll_std = 0</code> over N hours) and stuck-value counts.</li>
    <li>Interpolated or imputed flag.</li>
  </ul>
  <p>With these, the model learns to discount other features when quality is poor. They also make good targets for a separate sensor-fault model.</p>
  <div data-quiz="m3-q-weather"></div>
  `,
});

/* ---------------- Page 4: Targets & strategy ---------------- */
XFE.page({
  id: "m3-targets",
  module: "m3",
  title: "Targets, multi-step strategies and feature explosion",
  nav: "Targets & multi-step",
  summary: "What exactly the model predicts matters as much as the features. Choose a stationary target, size event windows deliberately, pick a multi-step strategy, and keep the feature count under control.",
  keywords: "target framing level seasonal difference ratio to profile log1p binary event label window multi-step direct multi-horizon recursive horizon feature feature explosion groups",
  html: `
  <h2>Target framing</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>Target</th><th>When</th></tr></thead>
    <tbody>
      <tr><td><code>y</code> (level)</td><td>Stationary series, short horizons.</td></tr>
      <tr><td><code>y − y_lag_168</code></td><td>Strong weekly seasonality.</td></tr>
      <tr><td><code>y / profile_how</code> or <code>y − profile_how</code></td><td>Global models; trending or multi-scale series.</td></tr>
      <tr><td><code>log1p(y)</code></td><td>Skewed positive values (watch the back-transform bias from Module 1).</td></tr>
      <tr><td>Binary: event in (T, T + h]</td><td>Failure, alarm, threshold-breach prediction.</td></tr>
    </tbody>
  </table></div>
  <p>Trees cannot extrapolate, so a trending level target is under-predicted as it grows. Differences and ratios to a recent baseline turn the problem into “how far from normal”, which stays inside the training range. Remember to add the baseline back, and evaluate on the original scale.</p>
  <h3>Event label windows</h3>
  <p>For event labels, the window size is a key design choice. Wider windows (failure within 7 days instead of within 1 hour) give more positives and easier learning, but less precise timing. Choose the narrowest window the business can act on. Also exclude rows where the event has already started: a row at 10:00 labelled “failure within 24 h” when the pump has been failing since 09:00 teaches the model to detect failures, not predict them.</p>
  ${XFE.code({
    sql: `
-- label: any failure work order opened in (T, T + 7 days]
select
    a.asset_id, a.day_ts,
    exists (
        select 1 from {{ ref('stg_work_orders') }} w
        where w.asset_id = a.asset_id
          and w.wo_type = 'CORRECTIVE'
          and w.opened_at >  a.day_ts
          and w.opened_at <= dateadd(day, 7, a.day_ts)
    )                                       as y_fail_7d,
    -- censor: drop rows already inside an open failure
    not exists (
        select 1 from {{ ref('stg_work_orders') }} w
        where w.asset_id = a.asset_id and w.wo_type = 'CORRECTIVE'
          and w.opened_at <= a.day_ts and coalesce(w.closed_at, '9999-12-31') > a.day_ts
    )                                       as is_eligible
from {{ ref('asset_day_spine') }} a`,
  }, "The label window starts strictly after T. Rows already in failure are filtered out of training with is_eligible.")}

  <h2>Multi-step strategies</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>Strategy</th><th>How</th><th>Trade-off</th></tr></thead>
    <tbody>
      <tr><td><b>Direct</b></td><td>One model per horizon (h = 1…24), each using only lags ≥ h + latency.</td><td>Most accurate; most models to train, tune and monitor.</td></tr>
      <tr><td><b>Multi-horizon</b></td><td>Stack rows with <code>horizon</code> as a feature; lags shorter than the horizon allows are set to NaN (or features are origin-relative).</td><td>One model; good balance. Rows multiply by the number of horizons.</td></tr>
      <tr><td><b>Recursive</b></td><td>Predict one step, feed the prediction back as a lag, repeat.</td><td>Errors compound; train/serve mismatch (trained on true lags, served on predicted ones). Avoid for long horizons.</td></tr>
    </tbody>
  </table></div>
  ${XFE.code({
    polars: `
# origin-relative features (all as of T - latency), one row per tag and origin
origins = feat.filter(pl.col("hour_local").dt.hour() == 6)          # 06:00 daily origin

horizons = pl.DataFrame({"horizon": list(range(1, 25))})
targets = spine.select("tag_id", pl.col("hour_ts").alias("target_ts"), pl.col("v_avg").alias("y"))

train = (
    origins.join(horizons, how="cross")
    .with_columns((pl.col("hour_ts") + pl.duration(hours=pl.col("horizon"))).alias("target_ts"))
    .join(targets, on=["tag_id", "target_ts"], how="left")
    .join(calendar, left_on="target_ts", right_on="hour_ts", how="left", suffix="_target")  # target-hour calendar
    .join(profiles, left_on=["tag_id", "target_ts"], right_on=["tag_id", "hour_ts"], how="left", suffix="_target")
    .filter(pl.col("y").is_not_null())
)
# features: origin state (last_avg, roll_*, ewm_*), horizon, calendar + profile at the target hour`,
    sql: `
select
    o.*,                                            -- origin-relative features, as of T - 2h
    h.horizon,
    dateadd(hour, h.horizon, o.hour_ts)            as target_ts,
    t.v_avg                                         as y,
    p.profile_how_8w                                as profile_at_target,
    c.day_type                                      as day_type_target
from {{ ref('features_tag_hourly') }} o
cross join (select row_number() over (order by seq4()) as horizon from table(generator(rowcount => 24))) h
join  {{ ref('int_tag_hourly_spine') }} t on t.tag_id = o.tag_id and t.hour_ts = dateadd(hour, h.horizon, o.hour_ts)
left join {{ ref('features_profile') }} p on p.tag_id = o.tag_id and p.hour_ts = t.hour_ts
left join {{ ref('dim_calendar_hour') }} c on c.hour_ts = t.hour_ts
where hour(convert_timezone('UTC', 'America/Toronto', o.hour_ts)) = 6`,
  }, "Multi-horizon training set. Origin-relative features are identical across horizons; the horizon column, the calendar at the target hour and the profile at the target hour tell the model what it is predicting. The profile at the target hour is built from past weeks only, so it is known at T.")}
  <div data-quiz="m3-q-multi"></div>

  <h2>Controlling feature explosion</h2>
  <p>Lags × windows × statistics × variables reaches hundreds of columns quickly. Many are near-duplicates (<code>roll_mean_6h</code> and <code>ewm_6h</code>) and most add noise splits. Work in <b>groups</b>:</p>
  <ol>
    <li>Build a naive baseline (same hour last week, or the profile at the target hour). XGBoost must beat it.</li>
    <li>Add groups in order: lags → rolling → calendar → profiles → cross-series → external → quality.</li>
    <li>Measure each group's lift with time-based CV with a gap (Module 4). Keep a group only if CV improves.</li>
    <li>Prune with permutation or SHAP importance within the surviving groups (Module 5).</li>
  </ol>
  <p>Usually 20–60 well-chosen features capture most of the lift. A model with 400 features that scores 0.3% better on CV is usually worse in production: more columns to break, drift and explain.</p>
  ${XFE.checklist("m3-workflow", [
    "Origin, horizon and per-source latency written down (p95 of loaded_at − event_ts).",
    "Complete UTC spine: every series × every hour; calendar features from local time.",
    "Every window ends at T − latency; no centred windows; no current row.",
    "Profiles and normalisers are trailing, as of each row.",
    "Weather uses archived forecasts as issued at T, or the gap is measured.",
    "Naive baseline scored; each feature group's lift measured with gapped time CV.",
  ])}
  `,
});

/* ---------------- Page 5: Practice ---------------- */
XFE.page({
  id: "m3-practice",
  module: "m3",
  title: "Time series scenarios",
  nav: "Practice",
  summary: "Code-review style scenarios. Each one is a real way time series features go wrong. Find the problem before reading the options too closely.",
  keywords: "practice scenarios quiz time series leakage latency",
  html: `
  <div data-quiz="m3-s1"></div>
  <div data-quiz="m3-s2"></div>
  <div data-quiz="m3-s3"></div>
  <div data-quiz="m3-s4"></div>
  <div data-quiz="m3-s5"></div>
  <div data-quiz="m3-s6"></div>
  `,
});

/* ---------------- Inline checks ---------------- */
XFE.quiz("m3-q-latency", {
  q: "Data lands in Snowflake 3 hours after the event. At origin T you forecast the hour T + 4. Which target-relative lag is the smallest you can use?",
  opts: [
    { t: "lag_1", why: "lag_1 is the hour T + 3. It has not happened yet at T." },
    { t: "lag_4", why: "lag_4 is the hour T. It has happened but will not land until T + 3." },
    { t: "lag_7", ok: true, why: "lag_7 is the hour T − 3, the latest hour that has landed at T. Minimum lag = horizon + latency = 4 + 3." },
    { t: "lag_24", why: "Usable, but not the smallest. lag_7 through lag_23 are also available." },
  ],
  explain: "<p>Minimum lag = horizon + latency. For a 24-hour horizon with 3 h latency it is 27, so even “same hour yesterday” (lag_24) is unavailable for the later horizons. Seasonal lags must be checked against the same rule.</p>",
});
XFE.quiz("m3-q-global", {
  q: "A global model covers 300 pressure tags with operating levels from 35 to 95 psi. Validation error is fine on average but terrible on the few high-pressure tags. What is the most likely fix?",
  opts: [
    { t: "Train a separate model for the high-pressure tags.", why: "It can work, but it throws away the shared patterns and multiplies models. Fix the scale problem first." },
    { t: "Normalise the target and level features per tag (e.g. divide by a trailing 28-day median) and invert on output.", ok: true, why: "Leaves can then be shared across tags: “10% below this tag's normal” means the same thing at 40 and 90 psi." },
    { t: "Increase max_depth so the model can split on tag ID first.", why: "Memorising tags uses depth and data; with few high-pressure tags each leaf has little support." },
    { t: "Standardise all features with a global z-score.", why: "A global z-score is a monotone transform of each column. Trees give identical splits." },
  ],
  explain: "<p>Raw levels from series on different scales cannot share leaves. Per-series normalisation, computed from trailing data, lets one model learn one shape.</p>",
});
XFE.quiz("m3-q-rolling", {
  q: "Latency is 2 h. Which Snowflake frame gives a 24-hour rolling mean that is safe at origin T (the current row)?",
  opts: [
    { t: "rows between 23 preceding and current row", why: "Includes the current hour and the hour before it, neither of which has landed at T." },
    { t: "rows between 24 preceding and 1 preceding", why: "Excludes the current row but still includes T − 1 h, which has not landed." },
    { t: "rows between 25 preceding and 2 preceding", ok: true, why: "24 rows ending at T − 2 h, on a complete hourly spine." },
    { t: "range between interval '24 hours' preceding and current row", why: "Time-based, but still ends at the current row." },
  ],
  explain: "<p>A w-hour window ending L hours back is <code>rows between w + L − 1 preceding and L preceding</code>. It means hours only on a complete spine; with missing rows it silently covers more time.</p>",
});
XFE.quiz("m3-q-profile", {
  q: "You compute hour-of-week profiles as the average over the entire training table, then use ratio_to_profile as a feature. Offline scores are excellent. What is wrong?",
  opts: [
    { t: "Nothing. Profiles from more data are more accurate.", why: "More accurate, but they include the future relative to most rows." },
    { t: "Each row's profile includes its own value and future weeks: temporal leakage.", ok: true, why: "A full-data profile knows about later growth, holidays and the row itself. Use a trailing window as of each row." },
    { t: "Profiles should use day of year instead of hour of week.", why: "That changes the seasonality captured, not the leak." },
    { t: "The ratio should be a difference.", why: "Ratio or difference is a modelling choice; both leak if the profile does." },
  ],
  explain: "<p>Full-data profiles and encodings are listed under temporal leakage in Module 4. Compute them on training folds only, or with an expanding or trailing window.</p>",
});
XFE.quiz("m3-q-weather", {
  q: "Your demand model uses observed temperature at the target hour. In production it will receive the 05:00 weather forecast. What should you train on?",
  opts: [
    { t: "Observed temperature: it is the true driver.", why: "The model learns to rely on perfect weather it will never see. Offline accuracy is inflated." },
    { t: "Archived forecasts as issued before each origin, joined as-of.", ok: true, why: "Training inputs then have the same error distribution as production inputs." },
    { t: "Drop weather entirely.", why: "Weather is a real driver; dropping it costs accuracy you can get honestly." },
    { t: "Observed temperature, then retrain weekly.", why: "Retraining frequency does not fix the train/serve mismatch." },
  ],
  explain: "<p>Use an ASOF JOIN on issue time. If no archive exists, start one now, and in the meantime train on actuals with noise matched to forecast error, or measure the gap explicitly.</p>",
});
XFE.quiz("m3-q-multi", {
  q: "In a multi-horizon model (one model, horizon as a feature), you include target-relative lag_1 … lag_24 for every horizon. What happens?",
  opts: [
    { t: "Short lags leak for longer horizons, because lag_k is only available when k ≥ horizon + latency.", ok: true, why: "For horizon 12, lag_1 … lag_13 are hours that have not landed at T. Set them to NaN for those rows, or use origin-relative features." },
    { t: "Nothing, the horizon feature lets the model ignore unavailable lags.", why: "The values are present in training, so the model uses them. In production they do not exist." },
    { t: "The model becomes recursive.", why: "Recursive means feeding predictions back. Here true values leak in." },
    { t: "Rows are duplicated, which inflates CV.", why: "Stacking horizons does multiply rows, but that is not the main problem here." },
  ],
  explain: "<p>Origin-relative features (all anchored at T − latency) avoid this entirely: every horizon sees the same, legitimately available state, plus target-hour calendar and profile features.</p>",
});

/* ---------------- Scenarios ---------------- */
XFE.quiz("m3-s1", {
  scenario: true,
  q: "Review this dbt feature model for a 24-hour-ahead demand forecast made at 06:00. Data latency is 2 h. Which line is the problem?",
  code: `select
    zone_id, hour_ts,
    avg(flow) over (partition by zone_id order by hour_ts
                    rows between 2 preceding and 2 following)  as flow_smooth,
    lag(flow, 26) over (partition by zone_id order by hour_ts)  as flow_lag_26,
    avg(flow) over (partition by zone_id order by hour_ts
                    rows between 193 preceding and 26 preceding) as flow_roll_7d
from {{ ref('int_zone_hourly_spine') }}`,
  opts: [
    { t: "flow_smooth: a centred window reads 2 future hours.", ok: true, why: "“2 following” uses data after the row. It cannot exist at prediction time." },
    { t: "flow_lag_26: lags must be multiples of 24.", why: "Any lag ≥ latency + horizon is fine. 26 is valid for horizon 24 with 2 h latency." },
    { t: "flow_roll_7d: it should end at current row.", why: "Rows here are target hours, so every feature must end at least 26 rows back (24 h horizon + 2 h latency). This window ends at 26 preceding, which is correct; ending at the current row would leak." },
    { t: "The spine should not be used for window functions.", why: "The spine is what makes ROWS frames mean hours." },
  ],
  explain: "<p>Centred smoothing is a common leak because it often lives upstream in a “cleaning” model. Search staging and intermediate models for <code>following</code>.</p>",
});
XFE.quiz("m3-s2", {
  scenario: true,
  q: "A pump-failure model (label: corrective work order within 7 days) shows ROC-AUC 0.97 offline and 0.62 in the first month live. The top SHAP feature is hours_since_last_work_order. What is the most likely cause?",
  opts: [
    { t: "Work orders are often opened after the failure starts; rows inside an ongoing failure have tiny hours_since values and positive labels.", ok: true, why: "The model learned to detect failures already in progress, or follow-up work orders, not to predict new ones." },
    { t: "The model needs more trees.", why: "Underfitting would not produce 0.97 offline." },
    { t: "Concept drift: pumps fail differently this month.", why: "Possible, but a drop this sharp alongside one dominant feature points to leakage first." },
    { t: "ROC-AUC is the wrong metric.", why: "PR-AUC is better for rare events, but the metric does not explain the collapse." },
  ],
  explain: "<p>Exclude rows already inside an open failure from training, and check every event-based feature against “would I know this before the outcome?” Also inspect the SHAP dependence plot for a step right at the label boundary.</p>",
});
XFE.quiz("m3-s3", {
  scenario: true,
  q: "Your hourly pressure features have a sharp error spike twice a year, on the second Sunday of March and the first Sunday of November. The spine is built in America/Toronto local time. What do you change?",
  opts: [
    { t: "Build the spine and lags in UTC; derive hour-of-day and day-of-week from local time.", ok: true, why: "UTC is continuous, so lag_24 always means 24 hours. Behaviour features still follow the local clock." },
    { t: "Drop the two DST days from training.", why: "It hides the symptom; production still sees those days." },
    { t: "Add a DST flag feature.", why: "A flag cannot fix a lag that points to the wrong hour or a duplicated key." },
    { t: "Use 25-hour lags everywhere.", why: "That is wrong on every other day of the year." },
  ],
  explain: "<p>In local time one day has 23 hours and one has 25. Row-based lags shift by an hour across the change, and the repeated 01:00 hour duplicates keys.</p>",
});
XFE.quiz("m3-s4", {
  scenario: true,
  q: "A global model forecasts consumption for 40 DMAs. Since September its forecasts for DMAs near the universities are 15% low, while other DMAs are fine. Weather and holidays are in the model. What feature is most likely missing?",
  opts: [
    { t: "Academic term flags (term in session, move-in week, exams).", ok: true, why: "Waterloo's population swings with university terms. Nothing else in the feature set explains a step change in September for those DMAs." },
    { t: "A raw timestamp so the model can learn the trend.", why: "Trees cannot extrapolate a timestamp, and it encodes “when”, not “why”." },
    { t: "More Fourier terms for annual seasonality.", why: "Annual seasonality cannot tell DMAs near campus from others." },
    { t: "Lag 8,760 (same hour last year).", why: "It would help a little if history covers last September, but explicit term flags are direct and robust." },
  ],
  explain: "<p>Ask domain experts what drives the series. Each answer is a feature. Combine the term flag with a DMA attribute like student share so the model can apply it where it matters.</p>",
});
XFE.quiz("m3-s5", {
  scenario: true,
  q: "Polars feature code for a model with 2 h latency. What is wrong?",
  lang: "python",
  code: `feat = spine.sort("tag_id", "hour_ts").with_columns(
    pl.col("v_avg").rolling_mean(window_size=24).shift(2).over("tag_id").alias("roll_24h"),
    pl.col("v_avg").shift(2).over("tag_id").alias("last_avg"),
    pl.col("v_avg").shift(-1).over("tag_id").alias("target_next_hour"),
)`,
  opts: [
    { t: "Nothing: roll_24h is shifted by 2 after rolling, which is equivalent to shifting first.", ok: true, why: "Rolling then shifting by 2 gives the 24-hour mean ending at T − 2 h, exactly like shifting first. The target uses shift(-1), which is correct for a target." },
    { t: "roll_24h leaks because the shift is applied after the rolling mean.", why: "Shift after roll moves the whole window back 2 rows. Both orders give the same result on a complete spine." },
    { t: "target_next_hour leaks because it looks forward.", why: "Targets are supposed to look forward. Leakage is about features." },
    { t: "over must come before shift.", why: "In polars the window expression is applied to the whole chain; the order shown is valid." },
  ],
  explain: "<p>Not every scenario has a bug. Shift-then-roll and roll-then-shift agree on a complete spine. They differ with <code>min_samples</code> near the start of a series, and both break if hours are missing, which is why the spine matters more than the order.</p>",
});
XFE.quiz("m3-s6", {
  scenario: true,
  q: "You built 380 features: 6 variables × 5 windows × 8 statistics, plus lags. Time-based CV improved 0.4% over the 45-feature version. What do you ship?",
  opts: [
    { t: "The 45-feature model, after confirming the gap is within fold-to-fold variation.", ok: true, why: "A 0.4% lift is usually inside CV noise. Fewer features mean fewer things to break, drift and explain." },
    { t: "The 380-feature model: more information is always better for trees.", why: "Noise features produce chance splits, and each column is a production dependency." },
    { t: "Both, averaged.", why: "Ensembling may help slightly but doubles the maintenance." },
    { t: "The 380-feature model with colsample_bytree = 0.1.", why: "Column sampling reduces overfitting but does not remove the cost of computing and monitoring 380 features." },
  ],
  explain: "<p>Compare the lift with the standard deviation of the score across folds. Then add feature groups back one at a time and keep only those with a lift you can see in every fold, or most of them.</p>",
});
