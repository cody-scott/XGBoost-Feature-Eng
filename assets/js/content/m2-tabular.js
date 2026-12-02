/* Module 2: Tabular features (numeric, categorical, group/relational, other types, interactions). */
XFE.module({
  id: "m2",
  num: 2,
  title: "Tabular features",
  short: "Tabular features",
  blurb: "Ratios, encodings, group statistics and point-in-time history: the features trees cannot build for themselves.",
});

/* ------------------------------------------------------------------ */
XFE.page({
  id: "m2-numeric",
  module: "m2",
  title: "Numeric features: ratios, differences, products",
  nav: "Numeric features",
  summary: "Trees compare one column with one threshold. Anything that needs arithmetic across columns has to be handed to them.",
  keywords: "ratio difference product binning clipping nullif div0null denominator utilization share per unit setpoint flag threshold",
  html: `
  <p>Module 1 showed that monotone transforms of a single column change nothing, while combining columns can change everything. This page is the practical catalogue of those combinations. Each one answers a question a single raw column cannot.</p>

  <h2>Ratios: the biggest win</h2>
  <p>A tree can approximate <code>a / b</code> only with a two-dimensional staircase, and every staircase step needs enough rows to support it. A ratio collapses that surface into one ordering, so a single split does the job. Three families cover most cases.</p>
  <div class="table-wrap"><table>
    <tr><th>Family</th><th>Question it answers</th><th>Water utility</th><th>Desk bookings</th></tr>
    <tr><td>Normalise by size</td><td>Is this big <em>for its size</em>?</td><td>flow per service connection; night flow per km of main</td><td>bookings per desk; no-shows per booking</td></tr>
    <tr><td>Utilisation</td><td>How close to the limit?</td><td>pump flow / rated capacity; reservoir level / overflow level</td><td>booked desks / bookable desks on a floor</td></tr>
    <tr><td>Share of total</td><td>How much of the whole is this part?</td><td>a DMA's share of zone inflow</td><td>a team's share of a floor's bookings</td></tr>
  </table></div>
  <div class="callout key"><span class="label">Rule of thumb</span><p>If a domain expert would naturally say “per”, “of capacity” or “share of”, build that ratio. If they compare two readings, build the difference.</p></div>

  <h3>Guard the denominator</h3>
  <p>Ratios with near-zero denominators explode. A DMA with two connections, or a desk pool of one, produces extreme values that the tree will happily isolate and overfit. Handle zeros explicitly and decide what tiny denominators mean.</p>
  ${XFE.code({
    polars: `
import polars as pl

df = df.with_columns(
    # null instead of inf when there are no connections; XGBoost routes NaN via the learned default branch
    flow_per_conn=pl.when(pl.col("n_connections") > 0)
        .then(pl.col("avg_flow_lps") / pl.col("n_connections"))
        .otherwise(None),
    utilisation=(pl.col("pump_flow_lps") / pl.col("rated_flow_lps")).clip(0, 1.5),
    # flag tiny denominators so the model can discount the ratio
    small_dma=pl.col("n_connections") < 25,
)`,
    sql: `
select
    dma_id,
    hour_ts,
    avg_flow_lps / nullif(n_connections, 0)          as flow_per_conn,     -- null when 0
    div0null(avg_flow_lps, n_connections)             as flow_per_conn_0,  -- 0 when 0 or null; only if 0 is meaningful
    least(pump_flow_lps / nullif(rated_flow_lps, 0), 1.5) as utilisation,
    n_connections < 25                                as small_dma
from {{ ref('int_dma_hourly') }}`,
  }, "Prefer null over 0 for undefined ratios: 0 is a real value and gets its own split. Clip only where extreme values are noise, such as utilisation above 150%.")}

  <h2>Differences</h2>
  <ul>
    <li><b>From a reference:</b> <code>pressure − setpoint</code>, <code>actual − contract_amount</code>, <code>level − overflow_level</code>. The reference turns a reading into “how far from where it should be”.</li>
    <li><b>From a group statistic:</b> <code>value − zone_mean</code>. Covered in depth on the group features page.</li>
    <li><b>Between related measurements:</b> <code>inlet − outlet</code> pressure (head loss across a PRV), <code>scheduled − actual</code> start time, <code>end − start</code> durations.</li>
  </ul>
  <p>Differences also fix histogram resolution. The binning simulator in Module 1 showed that <code>pressure − zone_setpoint</code> stacks every zone's critical region at 0, where quantile bins concentrate. A monotone transform of one column cannot do that; a difference against a row-specific reference can.</p>

  <h2>Products</h2>
  <p>Use a product when the meaningful quantity is multiplicative. <code>pressure × flow</code> is proportional to hydraulic power, which tracks energy cost better than either input. <code>rate × duration</code> gives volume. <code>desks × hours_open</code> gives desk-hours of capacity. A tree would need many splits on both inputs to approximate the same surface.</p>

  <h2>Binning: rarely, and only for a reason</h2>
  <p>Trees bin automatically (Module 0), so binning a numeric feature yourself usually throws information away. Two exceptions:</p>
  <ol>
    <li><b>Domain thresholds exist.</b> Regulatory minimum pressure, alarm bands, design limits. Add flags such as <code>pressure_below_min</code> or <code>level_above_high_alarm</code> <em>alongside</em> the raw value. The flag encodes knowledge the data may not contain enough rows to learn.</li>
    <li><b>You want to coarsen a noisy feature.</b> Rounding a noisy sensor to its real precision, or bucketing ages to 5-year bands, removes splits the model could only use to memorise noise.</li>
  </ol>

  <h2>Clipping and outliers</h2>
  <p>Clipping does not change splits for in-range rows, because order is preserved. It matters in two places: ratios with tiny denominators, and features whose extreme values are sensor faults (a flow of 99999). For faults, convert the sentinel to null (Module 1) instead of clipping it to a plausible value.</p>

  <div data-quiz="m2-q-ratio"></div>

  <details class="deeper"><summary>Go deeper: should you keep the inputs of a ratio?</summary>
  <p>Usually yes. The ratio gives the tree the combined ordering; the inputs keep information the ratio destroys (a utilisation of 0.5 on a 10 L/s pump is a different situation from 0.5 on a 400 L/s pump). The cost is correlated features that split importance (Module 1). If you need clean explanations, keep the ratio and the denominator (size) and drop the numerator, since numerator ≈ ratio × size is recoverable by the tree's interactions.</p>
  <p>Log-ratios (<code>log(a) − log(b)</code>) are an order-preserving transform of <code>a / b</code>, so for features they are equivalent. They are useful only for symmetric display or for targets.</p>
  </details>
  `,
});

XFE.quiz("m2-q-ratio", {
  q: "Night flow (02:00–04:00) per DMA is a classic leak signal. Your model gets raw <code>night_flow_lps</code> and <code>n_connections</code>, and DMAs range from 40 to 4,000 connections. What is the most useful single feature to add?",
  opts: [
    { t: "<code>log(night_flow_lps)</code> to reduce skew", why: "A monotone transform. Same splits, same model." },
    { t: "<code>night_flow_lps / n_connections</code> (night flow per connection)", ok: true, why: "Puts a 40-connection DMA and a 4,000-connection DMA on the same scale, so one threshold means “unusually high night use” everywhere." },
    { t: "Quantile bins of <code>night_flow_lps</code>", why: "The tree already bins. You lose resolution and gain nothing." },
    { t: "<code>night_flow_lps × n_connections</code>", why: "Multiplying makes big DMAs even bigger. The meaningful quantity is per connection." },
  ],
  explain: "<p>Normalising by size is the most common high-value ratio. Without it, the tree needs a staircase over both columns to learn that 5 L/s is alarming for a small DMA and normal for a large one.</p>",
});

/* ------------------------------------------------------------------ */
XFE.page({
  id: "m2-categorical",
  module: "m2",
  title: "Categorical encodings",
  nav: "Categorical encodings",
  summary: "Choose the encoding by cardinality and by whether you must generalise to new levels. Target encoding is powerful and leaks unless built out-of-fold.",
  keywords: "one-hot native categorical frequency count target encoding smoothing out-of-fold oof expanding multiclass rare level other hashing combined categorical hierarchy dma zone desk floor",
  html: `
  <h2>Decision table</h2>
  <div class="table-wrap"><table>
    <tr><th>Situation</th><th>Encoding</th><th>Example</th></tr>
    <tr><td>&lt; ~20 levels</td><td>One-hot or native categorical</td><td>pump type, desk type, day_type</td></tr>
    <tr><td>Ordered levels</td><td>Ordinal integers</td><td>condition grade 1–5, low/med/high criticality</td></tr>
    <tr><td>20–500 levels</td><td>Native categorical, frequency, or target encoding</td><td>DMA, asset model, building</td></tr>
    <tr><td>500+ levels / IDs</td><td>Target + frequency encoding, or drop in favour of attributes</td><td>tag_id, desk_id, customer account</td></tr>
    <tr><td>Unbounded; new values keep appearing</td><td>Hashing, or rare-level grouping into <code>__other__</code></td><td>free-text fault codes, new employee IDs</td></tr>
  </table></div>
  <p>Native categoricals (<code>enable_categorical=True</code>) were covered in Module 1. The rest of this page is about the encodings you build yourself.</p>

  <h2>Frequency (count) encoding</h2>
  <p>Replace each level with its row count or share. It uses no labels, so it cannot leak the target, and it is surprisingly strong: rare asset models, rarely booked desks and seldom-used fault codes often behave differently from common ones. Compute the counts on training data and apply the same mapping at inference; unseen levels get 0 (or null).</p>

  <h2>Target encoding</h2>
  <p>Replace each level with the mean target for that level, shrunk toward the global mean so small levels do not get extreme values:</p>
  <div class="formula">enc(level) = <span class="frac"><span>n · level_mean + m · global_mean</span><span>n + m</span></span><br><span class="lbl">n = rows in the level · m = smoothing strength (typically 10–100) · equivalent to a Beta/Normal prior with m pseudo-rows at the global mean</span></div>
  <ul>
    <li><b>Classification:</b> encode the positive rate. <b>Multiclass:</b> one column per class (the rate of each class), or K − 1 columns.</li>
    <li><b>Regression:</b> encode the mean target. For skewed targets, encode the mean of <code>log1p(y)</code> or the median as an extra column.</li>
    <li><b>Smoothing:</b> <code>m</code> is a hyperparameter. Tune it on CV like any other.</li>
  </ul>

  <div data-sim="te"></div>

  <div class="callout leak"><span class="label">Must be out-of-fold</span><p>If a row's own label is included in its own encoding, the feature contains the answer. Small levels leak most: a level with one row encodes exactly that row's label. The model learns to trust the feature, and in production (where the label is unknown) it falls apart. Compute each training row's encoding from <em>other</em> folds. Validation and test rows use the encoding fitted on all training rows.</p></div>

  ${XFE.code({
    polars: `
import polars as pl

def oof_target_encode(df: pl.DataFrame, col: str, target: str,
                      m: float = 20.0, n_folds: int = 5, seed: int = 42):
    """Out-of-fold smoothed target encoding for training rows."""
    df = df.with_columns(fold=pl.int_range(pl.len()).shuffle(seed=seed) % n_folds)
    parts = []
    for k in range(n_folds):
        fit = df.filter(pl.col("fold") != k)
        gm = fit[target].mean()
        stats = fit.group_by(col).agg(s=pl.col(target).sum(), n=pl.len())
        part = (
            df.filter(pl.col("fold") == k)
            .join(stats, on=col, how="left")
            .with_columns(
                ((pl.col("s").fill_null(0) + m * gm) / (pl.col("n").fill_null(0) + m))
                .alias("te_" + col)
            )
            .drop("s", "n")
        )
        parts.append(part)
    return pl.concat(parts).drop("fold")

def fit_target_encoding(train: pl.DataFrame, col: str, target: str, m: float = 20.0):
    """Mapping fitted on all training rows, applied to validation / test / production."""
    gm = train[target].mean()
    return train.group_by(col).agg(
        ((pl.col(target).sum() + m * gm) / (pl.len() + m)).alias("te_" + col)
    ), gm

train = oof_target_encode(train, "asset_model", "failed_90d")
mapping, gm = fit_target_encoding(train, "asset_model", "failed_90d")
valid = valid.join(mapping, on="asset_model", how="left").with_columns(
    pl.col("te_asset_model").fill_null(gm)   # unseen model -> prior
)`,
    sql: `
-- Out-of-fold target encoding of asset_model for training rows (m = 20)
with folds as (
    select *, mod(abs(hash(asset_id)), 5) as fold      -- deterministic fold per row
    from {{ ref('train_assets') }}
),
fold_ids as (select distinct fold as held_out from folds),
stats as (
    select f.held_out, a.asset_model,
           sum(a.failed_90d) as s, count(*) as n
    from fold_ids f
    join folds a on a.fold <> f.held_out              -- statistics from the OTHER folds
    group by 1, 2
),
prior as (
    select f.held_out, avg(a.failed_90d) as gm
    from fold_ids f
    join folds a on a.fold <> f.held_out
    group by 1
)
select r.*,
       (coalesce(s.s, 0) + 20 * p.gm) / (coalesce(s.n, 0) + 20) as te_asset_model
from folds r
join prior p      on p.held_out = r.fold
left join stats s on s.held_out = r.fold and s.asset_model = r.asset_model`,
  }, "Hashing the row key gives stable folds across dbt runs. If the same asset appears in many rows and you must generalise to new assets, fold by asset_id so an asset never encodes itself.")}

  <h3>Time series: expanding means only</h3>
  <p>With time-ordered rows, folds are not enough: a fold-based encoding for January would use December's labels. Use an expanding mean of strictly earlier rows, smoothed toward a prior computed on an earlier period. Module 4 returns to this.</p>
  ${XFE.code({
    polars: `
m, prior = 20.0, 0.08          # prior = failure rate from the pre-training period
df = (
    df.sort("event_ts")
    .with_columns(
        prev_sum=pl.col("failed").cum_sum().over("asset_model") - pl.col("failed"),
        prev_n=pl.int_range(pl.len()).over("asset_model"),     # rows strictly before this one
    )
    .with_columns(
        te_model=(pl.col("prev_sum") + m * prior) / (pl.col("prev_n") + m)
    )
)
# Rows sharing a timestamp still see each other's labels in row order.
# If ties are common, aggregate per (model, day) first and shift by one day.`,
    sql: `
select *,
    ( coalesce(sum(failed) over (partition by asset_model order by event_ts
                                 rows between unbounded preceding and 1 preceding), 0)
      + 20 * 0.08 )
  / ( count(failed) over (partition by asset_model order by event_ts
                          rows between unbounded preceding and 1 preceding)
      + 20 )                                       as te_model
from {{ ref('int_asset_events') }}`,
  }, "count() over an empty frame returns 0 and sum() returns null, hence the coalesce. The prior (0.08 here) comes from data before the training window.")}

  <div data-quiz="m2-q-te"></div>

  <h2>Rare-level grouping</h2>
  <p>Collapse levels with fewer than ~30 rows into <code>__other__</code> before any encoding. Native categorical splits, one-hot columns and target encodings are all unreliable on a handful of rows. Grouping also gives unseen levels at inference a sensible home. Decide the threshold on training data and freeze the list of kept levels.</p>
  ${XFE.code({
    polars: `
keep = (
    train.group_by("fault_code").len()
    .filter(pl.col("len") >= 30)["fault_code"]
)
def group_rare(df):
    return df.with_columns(
        fault_code_g=pl.when(pl.col("fault_code").is_in(keep.to_list()))
        .then(pl.col("fault_code"))
        .otherwise(pl.lit("__other__"))
    )
train, valid = group_rare(train), group_rare(valid)
# frequency encoding from the same training data
freq = train.group_by("fault_code_g").agg(fault_code_freq=pl.len() / train.height)`,
    sql: `
with kept as (
    select fault_code
    from {{ ref('train_work_orders') }}
    group by 1
    having count(*) >= 30
)
select w.*,
       iff(k.fault_code is null, '__other__', w.fault_code) as fault_code_g
from {{ ref('stg_work_orders') }} w
left join kept k using (fault_code)`,
  })}

  <h2>Combined categoricals</h2>
  <p>Concatenating two categoricals creates an explicit interaction: <code>zone || '_' || hour_bucket</code>, <code>building || '_' || weekday</code>. A shallow tree can then use one split on the combination instead of two levels of depth. The combination usually has many levels, so frequency- or target-encode it (out-of-fold) instead of one-hot encoding it.</p>
  ${XFE.code({
    polars: `
df = df.with_columns(
    zone_hour=pl.concat_str([pl.col("zone"), pl.col("hour_bucket")], separator="_")
)`,
    sql: `select *, zone || '_' || hour_bucket as zone_hour from {{ ref('int_zone_hourly') }}`,
  })}

  <h2>Hierarchies</h2>
  <p>Many identifiers sit in a hierarchy: municipality → pressure zone → DMA → tag, or site → building → floor → desk. Give the model every level as its own feature.</p>
  <ul>
    <li>Shallow splits use the coarse levels, where there is plenty of data. Deeper splits refine with finer levels.</li>
    <li>A new or rare tag still gets signal from its DMA, zone and municipality.</li>
    <li>Target-encode each level separately. Then add <code>child_mean − parent_mean</code>: “how unusual is this desk within its floor?” or “how unusual is this DMA within its zone?”</li>
  </ul>
  ${XFE.code({
    polars: `
# te_* columns built out-of-fold as above, one per level
df = df.with_columns(
    desk_vs_floor=pl.col("te_desk") - pl.col("te_floor"),
    floor_vs_building=pl.col("te_floor") - pl.col("te_building"),
)`,
    sql: `
select *,
       te_desk  - te_floor     as desk_vs_floor,
       te_floor - te_building  as floor_vs_building
from {{ ref('int_desk_encodings') }}`,
  })}
  <div class="callout tip"><span class="label">Smoothing toward the parent</span><p>For hierarchies, shrink each level toward its <em>parent's</em> encoding instead of the global mean: <code>enc(desk) = (n·desk_mean + m·enc(floor)) / (n + m)</code>. A rarely booked desk then inherits its floor's behaviour, which is a much better prior than the company-wide average.</p></div>
  `,
});

XFE.quiz("m2-q-te", {
  q: "You target-encode <code>desk_id</code> on the full training set (no folds) for a no-show model. Train AUC jumps from 0.71 to 0.86; validation AUC moves from 0.70 to 0.69. What happened?",
  opts: [
    { t: "The encoding is overfitting because <code>m</code> is too large", why: "A larger m pulls encodings toward the global mean, which reduces leakage." },
    { t: "Each training row's own label is inside its feature, so the model learned to trust a leaky column", ok: true, why: "Rarely booked desks leak most. Out-of-fold encoding fixes it." },
    { t: "Desk IDs carry no signal, so the result is expected noise", why: "Even with real signal, in-sample encoding produces this train/validation gap." },
    { t: "Validation has different desks, so its encoding is wrong", why: "Validation rows use the mapping fitted on training rows, which is correct. The problem is on the training side." },
  ],
  explain: "<p>The signature of in-sample target encoding is a big train gain with no validation gain. Fix it with out-of-fold encoding (or expanding means in time series), and raise <code>m</code> if many levels are small.</p>",
});

/* ------------------------------------------------------------------ */
XFE.page({
  id: "m2-group",
  module: "m2",
  title: "Group, relative and relational features",
  nav: "Group & relational features",
  summary: "Often the strongest tabular features: history aggregated per entity, each row placed relative to its peers, and child tables rolled up as of the prediction date.",
  keywords: "group by aggregation entity mean median std iqr relative deviation z-score percentile percent_rank leave-one-out relational work orders bookings recency frequency magnitude trend diversity point in time as-of asof join leakage",
  html: `
  <h2>Entity aggregations</h2>
  <p>For each entity or group, summarise the history that is available up to the row's point in time. These features describe <em>what kind of thing</em> the row is, which a single row cannot.</p>
  <div class="table-wrap"><table>
    <tr><th>Kind</th><th>Statistics</th><th>Example</th></tr>
    <tr><td>Central tendency &amp; spread</td><td>mean, median, std, IQR, min, max</td><td>a pump's median run hours per day over the last 90 days</td></tr>
    <tr><td>Shape</td><td>skew, % above threshold, distinct count</td><td>share of hours a tag spent below minimum pressure</td></tr>
    <tr><td>Activity</td><td>record count, count in last N days, days since last record</td><td>bookings on a desk in the last 30 days; days since last booking</td></tr>
  </table></div>
  <p>The phrase “available up to that point” is the whole difficulty. An aggregation over the full table, joined back onto every row, includes the future. For static tables (one row per asset, no time) a full-table aggregate is fine only if it is refit on training data and applied unchanged to new rows, like any other fitted preprocessing step.</p>

  <h2>Relative-to-group features</h2>
  <p>Place each row relative to its group. These answer <em>“is this normal for this kind of thing?”</em></p>
  <div class="table-wrap"><table>
    <tr><th>Feature</th><th>Formula</th><th>Reads as</th></tr>
    <tr><td>Deviation</td><td><code>x − group_mean</code></td><td>2.1 psi below the zone average</td></tr>
    <tr><td>Z-score</td><td><code>(x − group_mean) / group_std</code></td><td>unusual given how variable this zone is</td></tr>
    <tr><td>Percentile</td><td><code>percent_rank() over (partition by zone order by x)</code></td><td>lowest 5% of tags in the zone</td></tr>
    <tr><td>Ratio</td><td><code>x / group_median</code></td><td>uses 1.8× the typical desk on this floor</td></tr>
  </table></div>
  <p>Unlike monotone transforms of x, these change the ordering across groups: a 52 psi tag ranks low in a 70 psi zone and high in a 45 psi zone. That is new information for the tree.</p>

  <h3>Leave-one-out</h3>
  <p>When the row belongs to the group, its own value pulls the group statistic toward itself. In small groups this hides exactly the outliers you want to find. Exclude it:</p>
  <div class="formula">loo_mean = <span class="frac"><span>group_sum − x</span><span>group_n − 1</span></span> &nbsp;&nbsp; loo_dev = x − loo_mean</div>
  ${XFE.code({
    polars: `
df = df.with_columns(
    zone_mean=pl.col("pressure").mean().over("zone_id"),
    zone_std=pl.col("pressure").std().over("zone_id"),
    zone_n=pl.len().over("zone_id"),
    zone_loo_mean=(
        (pl.col("pressure").sum().over("zone_id") - pl.col("pressure"))
        / (pl.len().over("zone_id") - 1)
    ),
    zone_pct=pl.col("pressure").rank("average").over("zone_id") / pl.len().over("zone_id"),
).with_columns(
    dev_zone=pl.col("pressure") - pl.col("zone_loo_mean"),
    z_zone=(pl.col("pressure") - pl.col("zone_mean")) / pl.col("zone_std"),
    ratio_zone=pl.col("pressure") / pl.col("pressure").median().over("zone_id"),
)`,
    sql: `
select
    tag_id, zone_id, hour_ts, pressure,
    pressure - avg(pressure) over (partition by zone_id, hour_ts)              as dev_zone,
    (pressure - avg(pressure) over (partition by zone_id, hour_ts))
        / nullif(stddev(pressure) over (partition by zone_id, hour_ts), 0)     as z_zone,
    percent_rank() over (partition by zone_id, hour_ts order by pressure)      as pct_zone,
    pressure / nullif(median(pressure) over (partition by zone_id, hour_ts), 0) as ratio_zone,
    pressure - (sum(pressure) over (partition by zone_id, hour_ts) - pressure)
             / nullif(count(pressure) over (partition by zone_id, hour_ts) - 1, 0) as loo_dev_zone
from {{ ref('int_tag_hourly') }}`,
  }, "The SQL version compares each tag with its zone in the same hour (a cross-sectional comparison, safe at prediction time if all tags land together). The polars version is a static per-zone comparison for a one-row-per-tag table.")}

  <div data-quiz="m2-q-loo"></div>

  <h2>Relational features from child tables</h2>
  <p>When rows have children (assets → work orders, desks → bookings, accounts → meter reads), roll the children up to the parent <b>as of the prediction date</b>. Five summaries cover most needs.</p>
  <div class="table-wrap"><table>
    <tr><th>Summary</th><th>Asset → work orders</th><th>Desk → bookings</th></tr>
    <tr><td>Recency</td><td>days since last corrective work order</td><td>days since last booking</td></tr>
    <tr><td>Frequency</td><td>work orders in last 30 / 90 / 365 days</td><td>bookings in last 7 / 30 / 90 days</td></tr>
    <tr><td>Magnitude</td><td>sum / avg labour hours in those windows</td><td>avg booked hours per booking</td></tr>
    <tr><td>Trend</td><td>last 90 days ÷ prior 90 days</td><td>last 30 days ÷ prior 30 days</td></tr>
    <tr><td>Diversity</td><td>distinct failure codes, distinct crews</td><td>distinct users, distinct teams</td></tr>
  </table></div>
  <p>Asset history deserves its own list: corrective work orders in the last year, days since last failure, number of repeat failures of the same code, age at last major overhaul.</p>

  <div class="callout leak"><span class="label">The #1 leakage source</span><p>Every one of these needs a point-in-time filter: <code>event_ts &lt; prediction_ts</code>. Watch fields that are filled in later. A work order created before the prediction date can have its <code>cost</code>, <code>failure_code</code> or <code>closed_ts</code> written weeks afterwards. Use only fields known at creation, or require <code>closed_ts &lt; prediction_ts</code> for fields known at closure.</p></div>

  ${XFE.code({
    dbt: `
-- models/features/features_asset_history.sql
{{ config(materialized='table') }}

with spine as (
    select asset_id, prediction_ts from {{ ref('prediction_spine') }}
),
wo as (
    select asset_id, wo_id, created_ts, closed_ts, wo_type, failure_code, labour_hours
    from {{ ref('stg_work_orders') }}
)
select
    s.asset_id,
    s.prediction_ts,
    datediff('day', max(iff(w.wo_type = 'CORRECTIVE', w.created_ts, null)), s.prediction_ts)
                                                                    as days_since_corrective,
    count_if(w.created_ts >= dateadd('day', -30, s.prediction_ts))  as wo_30d,
    count_if(w.created_ts >= dateadd('day', -90, s.prediction_ts))  as wo_90d,
    count_if(w.created_ts >= dateadd('day', -180, s.prediction_ts)
         and w.created_ts <  dateadd('day', -90, s.prediction_ts))  as wo_prev_90d,
    wo_90d / nullif(wo_prev_90d, 0)                                 as wo_trend_90d,
    -- labour hours are known at closure, so require closure before prediction
    sum(iff(w.closed_ts < s.prediction_ts, w.labour_hours, 0))     as labour_hours_365d,
    count(distinct iff(w.closed_ts < s.prediction_ts, w.failure_code, null))
                                                                    as distinct_failure_codes_365d
from spine s
left join wo w
    on  w.asset_id = s.asset_id
    and w.created_ts <  s.prediction_ts                            -- point-in-time filter
    and w.created_ts >= dateadd('day', -365, s.prediction_ts)
group by 1, 2`,
    polars: `
import polars as pl

j = (
    spine.join(wo, on="asset_id", how="left")
    .with_columns(
        before=pl.col("created_ts") < pl.col("prediction_ts"),
        closed_before=pl.col("closed_ts") < pl.col("prediction_ts"),
        age_d=(pl.col("prediction_ts") - pl.col("created_ts")).dt.total_days(),
    )
    .with_columns(in_year=pl.col("before") & (pl.col("age_d") < 365))
)
feats = j.group_by("asset_id", "prediction_ts").agg(
    days_since_corrective=pl.col("age_d")
        .filter(pl.col("in_year") & (pl.col("wo_type") == "CORRECTIVE")).min(),
    wo_30d=(pl.col("in_year") & (pl.col("age_d") < 30)).sum(),
    wo_90d=(pl.col("in_year") & (pl.col("age_d") < 90)).sum(),
    wo_prev_90d=(pl.col("in_year") & pl.col("age_d").is_between(90, 179)).sum(),
    labour_hours_365d=pl.col("labour_hours")
        .filter(pl.col("in_year") & pl.col("closed_before")).sum(),
).with_columns(
    wo_trend_90d=pl.col("wo_90d") / pl.when(pl.col("wo_prev_90d") > 0)
        .then(pl.col("wo_prev_90d")).otherwise(None)
)
# The join is spine rows x work orders per asset: fine for thousands of assets,
# use the dbt/SQL version (or join_asof + windows) when the product gets large.`,
  }, "Recency is capped at the 365-day join window here. If you need longer recency, compute it in a separate unbounded as-of join.")}

  <h3>Latest value as of a time: ASOF joins</h3>
  <p>For “the most recent X before the prediction” (latest condition assessment, latest tariff, latest pressure setpoint), an as-of join is cleaner and cheaper than a windowed join.</p>
  ${XFE.code({
    sql: `
select p.asset_id, p.prediction_ts, c.condition_score, c.assessed_ts
from {{ ref('prediction_spine') }} p
asof join {{ ref('stg_condition_assessments') }} c
    match_condition (p.prediction_ts > c.assessed_ts)   -- strictly before: no same-moment leak
    on p.asset_id = c.asset_id`,
    polars: `
feats = spine.sort("prediction_ts").join_asof(
    assessments.sort("assessed_ts"),
    left_on="prediction_ts",
    right_on="assessed_ts",
    by="asset_id",
    strategy="backward",          # latest assessment at or before prediction_ts
    allow_exact_matches=False,    # strictly before
)`,
  }, "Snowflake ASOF JOIN and polars join_asof both return the nearest earlier match per key. Add (prediction_ts − assessed_ts) as a staleness feature.")}

  <details class="deeper"><summary>Go deeper: slowly changing dimensions</summary>
  <p>Attributes also change: a DMA is re-zoned, a desk moves floor, a pump is replaced by a larger model. Joining today's dimension table onto five years of history tells the model about the future (revised-data leakage, Module 4). Use point-in-time versions: a dbt snapshot (SCD2) joined on <code>valid_from &lt;= prediction_ts and prediction_ts &lt; coalesce(valid_to, '9999-12-31')</code>.</p>
  </details>
  `,
});

XFE.quiz("m2-q-loo", {
  q: "A floor has 6 desks. You compute <code>bookings_30d − floor_mean_bookings_30d</code> to flag over-used desks, including each desk in its own floor mean. One desk has 60 bookings and the other five have 10 each. What is its deviation, and what is the leave-one-out deviation?",
  opts: [
    { t: "+41.7 and +50", ok: true, why: "Floor mean = 110/6 ≈ 18.3, so 60 − 18.3 ≈ 41.7. LOO mean = 50/5 = 10, so 60 − 10 = 50." },
    { t: "+50 and +41.7", why: "Reversed. Including the desk raises the mean and shrinks the deviation." },
    { t: "+41.7 both ways", why: "With 6 desks, excluding the outlier moves the mean from 18.3 to 10." },
    { t: "+50 both ways", why: "The included mean is 18.3, not 10." },
  ],
  explain: "<p>In small groups the row's own value drags the group statistic toward itself and understates how unusual it is. Leave-one-out removes that self-influence. It matters most for groups under ~20 members.</p>",
});

/* ------------------------------------------------------------------ */
XFE.page({
  id: "m2-other",
  module: "m2",
  title: "Dates, text, geography, missingness and interactions",
  nav: "Dates, text, geo & more",
  summary: "Smaller feature families that show up in most tabular problems, and how to find interactions worth building explicitly.",
  keywords: "datetime calendar duration tenure epoch timestamp text regex keyword tfidf embeddings svd pca geospatial lat lon rotated coordinates distance haversine elevation density cluster kmeans missingness null flags quality source system shap interaction values pred_interactions domain expert",
  html: `
  <h2>Datetime in non-time-series data</h2>
  <p>When rows are not a time series (one row per work order, per booking, per asset), dates still carry signal.</p>
  <ul>
    <li><b>Calendar parts:</b> hour, day of week, month, quarter, week of year, weekend, statutory holiday, business day.</li>
    <li><b>Durations:</b> <code>end − start</code>, age (<code>now − created</code>), tenure, time to first response.</li>
    <li><b>Time since/until reference events:</b> last maintenance, next inspection, fiscal year end, booking lead time (<code>booking_start − created</code>).</li>
  </ul>
  <div class="callout warn"><span class="label">Avoid raw timestamps</span><p>A raw epoch or date ordinal encodes <em>when</em> a row happened. Trees cannot extrapolate (Module 1), so every future row lands in the last leaf, which was learned from the most recent training period. The feature often looks important in validation and then freezes in production. Use durations and calendar parts instead. Adversarial validation (Module 4) catches these quickly.</p></div>
  ${XFE.code({
    polars: `
df = df.with_columns(
    created_hour=pl.col("created_ts").dt.hour(),
    created_dow=pl.col("created_ts").dt.weekday(),          # 1 = Monday ... 7 = Sunday
    lead_time_h=(pl.col("booking_start") - pl.col("created_ts")).dt.total_hours(),
    duration_min=(pl.col("booking_end") - pl.col("booking_start")).dt.total_minutes(),
    asset_age_y=(pl.col("as_of_date") - pl.col("install_date")).dt.total_days() / 365.25,
)`,
    sql: `
select *,
    hour(created_ts)                                     as created_hour,
    dayofweekiso(created_ts)                             as created_dow,
    floor(datediff('second', created_ts, booking_start) / 3600) as lead_time_h,   -- elapsed, like polars
    floor(datediff('second', booking_start, booking_end) / 60)  as duration_min,
    datediff('day', install_date, as_of_date) / 365.25   as asset_age_y
from {{ ref('stg_bookings') }}`,
  }, "Snowflake's DATEDIFF counts unit boundaries crossed (10:59 → 11:01 is 1 hour), while polars' total_hours() measures elapsed time. Compute from seconds so both paths agree; a one-hour mismatch is train/serve skew.")}

  <h2>Text and strings</h2>
  <ul>
    <li><b>Cheap structure:</b> length, word count, has digits, all caps.</li>
    <li><b>Regex flags:</b> contains “leak”, “burst”, “emergency”, “no water”, “urgent”. Ask the people who write the notes which words matter.</li>
    <li><b>Keyword or category extraction</b> from free-text work order notes into a small categorical.</li>
    <li><b>TF-IDF top terms or embeddings,</b> reduced to a handful of dimensions with SVD/PCA. Keep it compact: thousands of sparse text columns are slow for XGBoost and mostly noise for trees.</li>
  </ul>
  ${XFE.code({
    polars: `
notes = pl.col("wo_notes").str.to_lowercase()
df = df.with_columns(
    notes_len=pl.col("wo_notes").str.len_chars(),
    notes_words=pl.col("wo_notes").str.count_matches(r"\\S+"),
    mentions_leak=notes.str.contains(r"\\b(leak|burst|break|gushing)\\b"),
    mentions_urgent=notes.str.contains(r"\\b(urgent|emergency|asap|no water)\\b"),
    has_digits=pl.col("wo_notes").str.contains(r"\\d"),
)`,
    sql: `
select *,
    length(wo_notes)                                            as notes_len,
    regexp_count(wo_notes, '\\\\S+')                              as notes_words,
    regexp_like(lower(wo_notes), '.*\\\\b(leak|burst|break|gushing)\\\\b.*') as mentions_leak,
    regexp_like(lower(wo_notes), '.*(urgent|emergency|asap|no water).*') as mentions_urgent
from {{ ref('stg_work_orders') }}`,
  }, "Snowflake string literals need doubled backslashes in regex patterns. REGEXP_LIKE matches the whole string, hence the .* on both sides.")}
  <p>Check when text is written. Notes added while closing a work order describe the outcome and leak it.</p>

  <h2>Geospatial</h2>
  <ul>
    <li><b>Raw coordinates work,</b> but splits are axis-aligned (the staircase simulator in Module 1). Add rotated coordinates so diagonal boundaries (a river, a ridge, a pressure-zone edge) become single splits: <code>x + y</code>, <code>x − y</code>, or rotations by 15°, 30°, 45°. Use projected coordinates in metres (UTM) rather than raw lat/lon when you can.</li>
    <li><b>Distance to key points:</b> nearest pump station, reservoir, treatment plant, PRV, major intersection, office entrance.</li>
    <li><b>Elevation:</b> essential for pressure. Static pressure follows hydraulic grade line minus elevation, so a tag's elevation explains much of its baseline.</li>
    <li><b>Density within a radius:</b> connections, sensors or past main breaks within 500 m.</li>
    <li><b>Spatial clusters:</b> a k-means cluster ID over coordinates, used as a categorical.</li>
  </ul>
  ${XFE.code({
    polars: `
import math
rot = []
for deg in (15, 30, 45, 60):
    a = math.radians(deg)
    rot.append((pl.col("x_m") * math.cos(a) + pl.col("y_m") * math.sin(a)).alias("rot" + str(deg)))
df = df.with_columns(rot)`,
    sql: `
-- distance to the nearest pump station (km) and count of past breaks within 500 m
select s.tag_id,
       min(haversine(s.lat, s.lon, p.lat, p.lon))                  as km_to_pump_station,
       any_value(s.elevation_m)                                    as elevation_m
from {{ ref('dim_sensors') }} s
cross join {{ ref('dim_pump_stations') }} p
group by s.tag_id;

select s.tag_id,
       count_if(st_dwithin(st_makepoint(s.lon, s.lat),
                           st_makepoint(b.lon, b.lat), 500))       as breaks_within_500m
from {{ ref('dim_sensors') }} s
left join {{ ref('stg_main_breaks') }} b
       on b.break_ts < '2025-01-01'                                -- as of the feature date
group by s.tag_id;`,
  }, "HAVERSINE returns kilometres; ST_DWITHIN on GEOGRAPHY points takes metres. Counts of past events need the same point-in-time filter as any relational feature.")}

  <h2>Missingness and quality features</h2>
  <ul>
    <li><b><code>is_null_x</code> flags:</b> redundant with XGBoost's native NaN handling, but useful when an upstream step already imputed values, or when missingness has several causes (not installed vs comms failure vs not applicable).</li>
    <li><b>Count of null fields per row:</b> a cheap “how complete is this record” signal.</li>
    <li><b>Source and system flags:</b> which system the row came from, manual vs automated entry, migrated legacy record. Data from different sources often behaves differently.</li>
  </ul>
  ${XFE.code({
    polars: `
feature_cols = ["pressure", "flow", "level", "temp_c"]
df = df.with_columns(
    n_null=pl.sum_horizontal([pl.col(c).is_null() for c in feature_cols]),
    is_manual=pl.col("entry_source") == "MANUAL",
)`,
    sql: `
select *,
    iff(pressure is null, 1, 0) + iff(flow is null, 1, 0)
  + iff(level is null, 1, 0)    + iff(temp_c is null, 1, 0)   as n_null,
    entry_source = 'MANUAL'                                    as is_manual
from {{ ref('int_tag_hourly') }}`,
  })}

  <h2>Finding interactions worth building</h2>
  <p>Depth lets a tree learn interactions, but explicit interaction features generalise better (Module 1). Two ways to find candidates:</p>
  <ol>
    <li><b>Let a first model tell you.</b> Train a reasonable model, compute SHAP interaction values on validation data, and rank feature pairs by mean absolute interaction. Strong pairs are candidates for a ratio, a difference or a combined categorical. Module 5 shows how to read the dependence plots.</li>
    <li><b>Ask the domain experts:</b> <em>“what combination of conditions worries you?”</em> “High demand while a pump is out”, “hot, dry and a weekend”, “a booking made months ahead for a Friday”. Each answer is a feature or a flag.</li>
  </ol>
  ${XFE.code({
    polars: `
import numpy as np
import xgboost as xgb

dtrain = xgb.DMatrix(X_train.to_numpy(), label=y_train.to_numpy(), feature_names=X_train.columns)
dvalid = xgb.DMatrix(X_valid.to_numpy(), label=y_valid.to_numpy(), feature_names=X_valid.columns)
booster = xgb.train({"max_depth": 6, "eta": 0.05, "tree_method": "hist"}, dtrain, 500)

# shape (n_rows, n_features + 1, n_features + 1); last row/col is the bias term
inter = booster.predict(dvalid, pred_interactions=True)
strength = np.abs(inter[:, :-1, :-1]).mean(axis=0)
np.fill_diagonal(strength, 0)                 # diagonal holds main effects

names = X_valid.columns
pairs = sorted(
    ((strength[i, j] * 2, names[i], names[j])  # symmetric: each pair is split across [i,j] and [j,i]
     for i in range(len(names)) for j in range(i + 1, len(names))),
    reverse=True,
)
for s, a, b in pairs[:10]:
    print(f"{a:>25} x {b:<25} {s:.4f}")`,
  }, "Interaction values cost O(features²) per row. Run them on a sample of a few thousand validation rows.")}

  <div data-quiz="m2-q-epoch"></div>
  `,
});

XFE.quiz("m2-q-epoch", {
  q: "A work-order duration model ranks <code>created_epoch</code> (seconds since 1970) as its second most important feature. CV is a random 5-fold split. What should you suspect?",
  opts: [
    { t: "Nothing: newer work orders genuinely take longer", why: "Even if true, a raw epoch cannot carry that trend into the future." },
    { t: "The feature encodes when the row happened; random folds let the model interpolate between neighbouring periods, and in production every new row lands in the last leaf", ok: true, why: "Replace it with durations, calendar parts or explicit trend features, and validate with time-based folds." },
    { t: "The epoch needs to be scaled to years", why: "Scaling is a monotone transform. Same splits." },
    { t: "It is a target leak because duration is computed from timestamps", why: "Creation time is known at prediction. The problem is extrapolation, not leakage of the label." },
  ],
  explain: "<p>Raw timestamps are a classic way to look good offline. Random folds put validation rows between training rows in time, so the model just looks up the local period. Use time-based CV and adversarial validation to catch it.</p>",
});

/* ------------------------------------------------------------------ */
XFE.page({
  id: "m2-practice",
  module: "m2",
  title: "Practice: tabular features",
  nav: "Practice",
  summary: "Scenario questions written like a code review. Read the setup carefully; most traps are in the details.",
  keywords: "practice scenarios quiz tabular",
  html: `
  <p>Each scenario describes a feature or a pipeline. Pick the best answer; every option has an explanation.</p>
  <div data-quiz="m2-s1"></div>
  <div data-quiz="m2-s2"></div>
  <div data-quiz="m2-s3"></div>
  <div data-quiz="m2-s4"></div>
  <div data-quiz="m2-s5"></div>
  <h2>Before you move on</h2>
  ${XFE.checklist("m2-review", [
    "Every ratio has an explicit rule for zero and tiny denominators.",
    "Categorical encodings are chosen by cardinality and by whether new levels must be handled.",
    "Target encodings are out-of-fold (or expanding in time series) and smoothed.",
    "Rare levels are grouped before encoding, with the kept list frozen from training data.",
    "Group statistics exclude the row itself where groups are small.",
    "Every child-table rollup has a point-in-time filter, including fields filled in after creation.",
    "No raw timestamps or epochs are used as features.",
  ])}
  `,
});

XFE.quiz("m2-s1", {
  scenario: true,
  q: "A reviewer finds this in a desk no-show feature model. What is wrong?",
  lang: "sql",
  code: `
select b.booking_id, b.desk_id, b.booking_start,
       d.no_show_rate_all_time          -- avg(no_show) per desk over the whole bookings table
from bookings b
join desk_stats d using (desk_id)`,
  opts: [
    { t: "Nothing; desk history is a legitimate feature", why: "Desk history is legitimate only up to the booking time." },
    { t: "The rate includes the booking's own outcome and all future bookings: target and temporal leakage", ok: true, why: "Compute an expanding rate over bookings that ended strictly before booking_start, smoothed toward a prior." },
    { t: "It should be a median instead of an average", why: "The statistic is not the problem. Its time window is." },
    { t: "desk_id should be one-hot encoded instead", why: "One-hot on thousands of desks is weak and does not address the leak." },
  ],
  explain: "<p>An all-time per-entity target statistic joined back onto history is the most common leak in tabular ML. It looks excellent in random CV and collapses in production. Use <code>rows between unbounded preceding and 1 preceding</code> over time, or out-of-fold encoding for non-temporal data.</p>",
});

XFE.quiz("m2-s2", {
  scenario: true,
  q: "You model main-break risk per pipe segment. Next year the utility will install 300 km of new pipe and wants risk scores for it. Your strongest feature is a target encoding of <code>segment_id</code>. What should you do?",
  opts: [
    { t: "Keep it; unseen IDs fall back to the global prior", why: "Every new segment then gets the same value, and the model was trained to rely on that feature. Validation on known segments overstates accuracy for new ones." },
    { t: "Replace the ID with descriptive attributes (material, diameter, install decade, soil type, pressure zone, depth) and validate with folds grouped by segment", ok: true, why: "Attributes generalise to new pipe; grouped CV measures what you will actually see." },
    { t: "Increase the smoothing m to 1,000", why: "That weakens the encoding but does not give new segments any information." },
    { t: "Hash segment_id into 1,024 buckets", why: "Hashing still memorises entities and gives new pipe random buckets." },
  ],
  explain: "<p>IDs are fine when the same entities appear forever. When you must generalise to new entities, the model needs attributes that describe them, and validation must hold out entire entities (GroupKFold).</p>",
});

XFE.quiz("m2-s3", {
  scenario: true,
  q: "Pump energy cost per day depends on how hard the pump works. You have <code>avg_pressure_psi</code>, <code>avg_flow_lps</code> and <code>run_hours</code>. Which single engineered feature should help most?",
  opts: [
    { t: "<code>log(avg_flow_lps)</code>", why: "Monotone transform: no change." },
    { t: "<code>avg_pressure_psi × avg_flow_lps × run_hours</code> (proportional to hydraulic energy)", ok: true, why: "The physics is multiplicative. One feature replaces a three-way interaction the trees would approximate badly." },
    { t: "Bins of <code>avg_pressure_psi</code> in 10 psi steps", why: "Trees already bin; this discards resolution." },
    { t: "<code>avg_flow_lps − avg_pressure_psi</code>", why: "Units differ and the relationship is multiplicative, not additive." },
  ],
  explain: "<p>Products earn their place when the meaningful quantity is multiplicative. Hydraulic power ∝ pressure × flow; energy ∝ power × time.</p>",
});

XFE.quiz("m2-s4", {
  scenario: true,
  q: "A failure model uses this asset-history feature. The data team says work-order <code>failure_code</code> is assigned by the technician when the job is closed, typically 2–20 days after creation.",
  lang: "sql",
  code: `
count_if(w.failure_code = 'BEARING'
         and w.created_ts < s.prediction_ts
         and w.created_ts >= dateadd('day', -365, s.prediction_ts)) as bearing_wo_365d`,
  opts: [
    { t: "Safe: the created_ts filter is point-in-time", why: "The row exists before prediction_ts, but its failure_code may not." },
    { t: "Leaks: work orders created just before the prediction carry codes that were only known later. Require closed_ts &lt; prediction_ts for this count", ok: true, why: "Fields written at closure need a closure-time filter. A failure that is in progress at prediction time would otherwise label itself." },
    { t: "Leaks because the 365-day window is too long", why: "Window length is a tuning choice, not a leak." },
    { t: "Safe, but should use a 30-day window instead", why: "Shorter windows do not fix fields filled in after the fact." },
  ],
  explain: "<p>Point-in-time correctness applies to every <em>field</em>, not just the row's creation time. Check when each column is written. SCD2 snapshots or an audit log let you reconstruct the value as it was at prediction time.</p>",
});

XFE.quiz("m2-s5", {
  scenario: true,
  q: "You add <code>zone || '_' || hour_bucket</code> (40 zones × 6 buckets) to a demand model and one-hot encode it, adding 240 sparse columns. Validation does not improve and training slows down. What is the better approach?",
  opts: [
    { t: "Drop the combination; trees learn interactions through depth anyway", why: "Depth can learn it, but explicit combinations often generalise better. The encoding is the problem." },
    { t: "Frequency- or out-of-fold target-encode the combined category into one or two dense columns", ok: true, why: "One column orders the 240 combinations by their effect, so a shallow tree can split on it directly." },
    { t: "Increase max_depth to 12 so the one-hot columns can interact", why: "Deeper trees on sparse indicators overfit and slow down further." },
    { t: "Use a native categorical with max_cat_to_onehot = 256", why: "That forces one-vs-rest splits on 240 levels, which is the same problem as one-hot." },
  ],
  explain: "<p>High-cardinality combinations belong in compact encodings. Out-of-fold target encoding turns the combination into an ordering by its effect on the target, which is exactly what a tree needs.</p>",
});
