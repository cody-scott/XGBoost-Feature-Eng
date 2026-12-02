/* Module 5: feature importance, feature selection, SHAP. */
XFE.module({ id: "m5", num: 5, title: "Importance, selection & SHAP", short: "Selection & SHAP", blurb: "Which importance numbers to trust, how to prune features without fooling yourself, and how to read SHAP plots to invent better features and catch leaks." });

XFE.page({
  id: "m5-importance",
  module: "m5",
  title: "Feature importance and selection",
  nav: "Importance & selection",
  summary: "Built-in importances answer narrow questions about the training process. Selection decisions need held-out evidence, made inside the cross-validation loop.",
  keywords: "gain weight cover total_gain permutation importance null importance drop-column recursive feature elimination RFE group ablation correlated features",
  html: `
  <h2>Six kinds of importance</h2>
  <p>“Importance” means different things depending on how it is computed. The built-in types describe what the trees did during training. Permutation and drop-column describe what the model needs on held-out data. SHAP describes how each feature moved each prediction.</p>
  <div class="table-wrap"><table>
    <tr><th>Type</th><th>What it measures</th><th>Computed on</th><th>Main caveat</th></tr>
    <tr><td><b>weight</b></td><td>Number of times the feature is used to split</td><td>Training trees</td><td>Favours continuous and high-cardinality features, which offer many thresholds. Says nothing about usefulness.</td></tr>
    <tr><td><b>gain</b></td><td>Average loss reduction per split on the feature</td><td>Training trees</td><td>The default for the scikit-learn <code>feature_importances_</code> (<code>Booster.get_score</code> defaults to weight). A feature used once with a big gain can outrank one used everywhere.</td></tr>
    <tr><td><b>total_gain</b></td><td>Sum of loss reduction over all its splits</td><td>Training trees</td><td>Closer to “how much did the model lean on it”, but still training-set gain, so it rewards overfit splits on noise and IDs.</td></tr>
    <tr><td><b>cover / total_cover</b></td><td>Rows (sum of hessians) passing through its splits</td><td>Training trees</td><td>Supplementary. For logistic loss, rows near p = 0 or 1 carry tiny hessians, so cover under-counts them.</td></tr>
    <tr><td><b>permutation</b></td><td>Drop in validation score when the column is shuffled</td><td>Held-out data</td><td>Correlated features cover for each other, so each looks unimportant. Shuffling also creates impossible rows.</td></tr>
    <tr><td><b>SHAP (mean |φ|)</b></td><td>Average size of each feature's contribution to predictions</td><td>Any rows you choose</td><td>Describes the model, not the world. Correlated features split credit in ways that depend on the algorithm variant.</td></tr>
  </table></div>
  ${XFE.code({
    python: `
import xgboost as xgb

booster = model.get_booster()            # or the Booster from xgb.train
for kind in ["weight", "gain", "total_gain", "cover"]:
    scores = booster.get_score(importance_type=kind)
    top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:5]
    print(kind, top)
# Features never used in a split are missing from the dict entirely.`,
  }, "The four built-in importances usually disagree. That disagreement is a hint, not an answer.")}

  <div data-quiz="m5-q-gain"></div>

  <h3>Correlated features split the credit</h3>
  <p>Suppose <code>flow_roll_24h_mean</code> and <code>flow_roll_24h_median</code> correlate at 0.98. At each split the tree picks whichever gives slightly more gain on that node's rows, so the two take turns. Accuracy is unaffected. Gain importance is shared between them, so both look half as important as the underlying signal. Permutation importance is worse: shuffle one and the other still carries the signal, so both can score near zero.</p>
  <ul>
    <li>For interpretation, prune near-duplicates first (|r| above about 0.95, keeping the more explainable one).</li>
    <li>Or compute importance for <b>groups</b>: shuffle or drop all the rolling-window features together and measure the combined effect.</li>
    <li>Do not drop a feature because its permutation importance is near zero while a close twin is still in the model. Check the twin first.</li>
  </ul>

  <h2>Null importance: what does noise score?</h2>
  <p>Every feature gets some gain, because with enough depth and rounds the trees find chance splits in pure noise. The question is whether a feature scores <em>more than it would if the target had nothing to do with it</em>. Null importance answers that directly: retrain many times on a shuffled target, record each feature's importance each time, and keep the features whose real importance clearly beats their own null distribution.</p>
  ${XFE.code({
    polars: `
import numpy as np
import polars as pl
import xgboost as xgb

params = {"objective": "reg:squarederror", "max_depth": 6, "eta": 0.1,
          "subsample": 0.8, "colsample_bytree": 0.8}
feats = [c for c in train.columns if c not in ("y", "tag_id", "hour_ts")]
X = train.select(feats).to_numpy()

def total_gain(y):
    d = xgb.DMatrix(X, label=y, feature_names=feats)
    b = xgb.train(params, d, num_boost_round=200)
    g = b.get_score(importance_type="total_gain")
    return np.array([g.get(f, 0.0) for f in feats])

actual = total_gain(train["y"].to_numpy())
null = np.vstack([
    total_gain(train["y"].shuffle(seed=s).to_numpy())   # shuffled target
    for s in range(40)
])

report = pl.DataFrame({
    "feature": feats,
    "actual": actual,
    "null_p90": np.percentile(null, 90, axis=0),
    "null_p99": np.percentile(null, 99, axis=0),
}).with_columns(
    (pl.col("actual") / pl.col("null_p99").clip(lower_bound=1e-9)).alias("ratio")
).sort("ratio", descending=True)
# keep features with actual well above null_p99; inspect the borderline ones`,
  }, "Null importance with 40 shuffled-target runs. For time series, shuffling breaks autocorrelation in the target; block-shuffle by day or week if lags of y are features.")}
  <div class="callout warn"><span class="label">Time series note</span><p>If lags of the target are features, a fully shuffled target makes those lags useless and their null importance near zero, which makes them look better than they are. Shuffle whole days or weeks per series instead, so the null keeps the target's autocorrelation structure.</p></div>

  <h2>Selection methods, cheap to rigorous</h2>
  <ol>
    <li><b>Hygiene.</b> Drop constant and near-constant columns, exact duplicates, and one of each pair with |r| above about 0.95. Seconds to run and it never hurts.</li>
    <li><b>Null importance.</b> As above. Removes features that only win chance splits. Tens of training runs.</li>
    <li><b>Group ablation.</b> Remove a whole family (all rolling stds, all weather, all cross-series features), rerun time-based CV, and keep the family only if the score degrades. Matches how you built features: in groups.</li>
    <li><b>Recursive elimination.</b> Drop the bottom 10–20% by mean |SHAP|, rerun CV, repeat until the score drops. Stop one step before the drop.</li>
    <li><b>Drop-column importance.</b> Retrain without each single feature and measure the CV change. The most faithful measure of what a feature adds given all the others. One retrain per feature per fold, so reserve it for the final shortlist.</li>
  </ol>
  ${XFE.code({
    polars: `
import numpy as np
import polars as pl
import xgboost as xgb

groups = {
    "lags":      [c for c in feats if c.startswith("lag_")],
    "rolling":   [c for c in feats if c.startswith("roll_")],
    "profile":   [c for c in feats if c.startswith("profile_") or c.startswith("dev_")],
    "weather":   ["temp_c", "cdh_24h", "precip_72h"],
    "quality":   ["completeness_24h", "minutes_since_good", "flatline_6h"],
}

def cv_score(cols, folds):
    errs = []
    for tr, va in folds:                  # time-ordered folds with a gap
        dtr = xgb.DMatrix(tr.select(cols).to_numpy(), label=tr["y"].to_numpy())
        dva = xgb.DMatrix(va.select(cols).to_numpy(), label=va["y"].to_numpy())
        b = xgb.train(params, dtr, 2000, evals=[(dva, "va")],
                      early_stopping_rounds=100, verbose_eval=False)
        pred = b.predict(dva, iteration_range=(0, b.best_iteration + 1))
        errs.append(np.sqrt(np.mean((pred - va["y"].to_numpy()) ** 2)))
    return float(np.mean(errs))

base = cv_score(feats, folds)
for name, cols in groups.items():
    kept = [c for c in feats if c not in cols]
    print(f"{name:10s} removed: RMSE {cv_score(kept, folds):.3f} vs {base:.3f}")`,
  }, "Group ablation on time-based folds. A group earns its place only if removing it makes CV worse by more than fold-to-fold noise.")}

  <div class="callout leak"><span class="label">Selection is a fitted step</span><p>Choosing features by looking at scores is training. If you select on the same folds you report, or worse on the holdout, the reported score is optimistic, sometimes badly so when you start from hundreds of candidates. Select inside the CV loop (each outer fold selects using only its own training data), or at least select on CV and report once on an untouched holdout.</p></div>
  <details class="deeper"><summary>Go deeper: how big is the selection bias?</summary>
    <p>Picking the best of k noisy estimates inflates the winner by roughly the standard deviation of the noise times the expected maximum of k standard normals: about 1.5σ for k = 10, 2.5σ for k = 100. If fold-to-fold RMSE noise is 0.05 and you compare 100 feature subsets, the winner looks about 0.12 better than it is. Nested CV removes this; a single untouched holdout measures it.</p>
  </details>

  <div data-quiz="m5-q-perm"></div>
  <div data-quiz="m5-q-select"></div>
  `,
});

XFE.quiz("m5-q-gain", {
  q: "A raw <code>asset_id</code> column (3,000 levels, encoded as integers) is top-ranked by <code>weight</code> importance. What does that tell you?",
  opts: [
    { t: "Asset identity is the strongest driver of failure.", why: "Weight counts splits. An integer ID offers thousands of thresholds, so it gets used often whether or not it generalises." },
    { t: "Only that the trees split on it often; it may be memorising assets.", ok: true, why: "Check it with permutation importance on a grouped (new-asset) validation set, or replace it with asset attributes." },
    { t: "The model is underfitting.", why: "Frequent ID splits point the other way: toward memorisation." },
  ],
  explain: "<p>Weight and gain are measured on training data. High-cardinality features win many splits by chance. Held-out measures (permutation, drop-column) on a validation split that matches deployment tell you whether the splits carry over.</p>",
});
XFE.quiz("m5-q-perm", {
  q: "You add <code>pressure_roll_6h_mean</code> next to the existing <code>pressure_roll_6h_median</code> (r = 0.99). Permutation importance for both is now near zero. Why?",
  opts: [
    { t: "Both features are useless.", why: "Remove both and the score drops. The signal is there." },
    { t: "Each one covers for the other when it is shuffled.", ok: true, why: "Shuffling one leaves its twin intact, so the score barely moves. Permute them as a group." },
    { t: "Permutation importance is broken for regression.", why: "It works for any metric; correlation is the issue." },
  ],
  explain: "<p>Permutation importance measures what is lost when one column is destroyed while all others stay. With near-duplicates nothing is lost. Group permutation or pruning one of the pair fixes it.</p>",
});
XFE.quiz("m5-q-select", {
  q: "You start with 400 candidate features, run recursive elimination using the 5 CV folds, pick the subset with the best CV score, and report that CV score. What is the problem?",
  opts: [
    { t: "Nothing; CV protects against overfitting.", why: "CV protects a fixed model. Searching over subsets using CV scores fits the subset to those folds." },
    { t: "The reported score is optimistically biased by the selection itself.", ok: true, why: "Report on an untouched holdout, or nest the selection inside each outer fold." },
    { t: "Recursive elimination must use gain importance.", why: "SHAP or gain both work; the leak is in where the scores come from." },
  ],
  explain: "<p>Every decision made by looking at a score is part of training. With 400 candidates and many comparisons the winning subset fits fold noise. Keep the last 2–3 months untouched and report once.</p>",
});

XFE.page({
  id: "m5-shap",
  module: "m5",
  title: "SHAP in depth",
  nav: "SHAP deep dive",
  summary: "SHAP values split each prediction into per-feature contributions that add up exactly. Read correctly, the plots show which interactions the trees had to build, and those are your next features.",
  keywords: "shapley values treeshap interventional path-dependent waterfall beeswarm dependence plot interaction values pred_contribs pred_interactions log-odds leakage",
  html: `
  <h2>What a SHAP value is</h2>
  <p>Treat the features as players who cooperate to produce a prediction. The Shapley value of feature j is its average marginal contribution over every order in which features could be “revealed” to the model:</p>
  <div class="formula">φ<sub>j</sub> = Σ<sub>S ⊆ F∖{j}</sub> <span class="frac"><span>|S|! (|F| − |S| − 1)!</span><span>|F|!</span></span> · [ v(S ∪ {j}) − v(S) ]<br><span class="lbl">v(S) = expected model output when only the features in S are known</span></div>
  <p>Four properties make it useful:</p>
  <ul>
    <li><b>Efficiency (local accuracy):</b> the base value plus all φ<sub>j</sub> equals the prediction exactly. A waterfall always lands on f(x).</li>
    <li><b>Symmetry:</b> two features that contribute identically get identical credit.</li>
    <li><b>Dummy:</b> a feature the model never uses gets φ = 0.</li>
    <li><b>Additivity:</b> SHAP of a sum of trees is the sum of per-tree SHAP, which is what makes trees fast to explain.</li>
  </ul>
  <h3>TreeSHAP: two definitions of “unknown”</h3>
  <p>The whole method hinges on v(S): what does the model output when some features are hidden?</p>
  <div class="table-wrap"><table>
    <tr><th>Variant</th><th>How hidden features are handled</th><th>Use when</th></tr>
    <tr><td><b>Path-dependent</b> (XGBoost <code>pred_contribs</code>, shap default without background data)</td><td>At a split on a hidden feature, follow both branches weighted by the training cover of each</td><td>Fast, no background set needed. Credit can leak onto correlated features the model did not use for this row.</td></tr>
    <tr><td><b>Interventional</b> (shap <code>TreeExplainer(model, data=background, feature_perturbation="interventional")</code>)</td><td>Hidden features are replaced by values from a background sample, breaking their dependence on the known features</td><td>“True to the model”: a feature the model ignores for this row gets 0. Costs time proportional to background size.</td></tr>
  </table></div>
  <p>The simulator below computes exact interventional Shapley values by enumerating all 16 feature subsets against a background of 120 rows. The model is known: three shallow trees encoding hot mornings drive irrigation (temp × hour), the weekday morning peak (weekend × hour), and rain suppressing irrigation on hot days (rain × temp).</p>
  <div data-sim="shap"></div>

  <h2>Reading the plots</h2>
  <h3>Waterfall: one prediction</h3>
  <p>Starts at the base value E[f(X)] and adds each φ<sub>j</sub>, largest first. Use it to answer a specific question: why did the model predict a pressure drop for PRV-17 at 07:00? Units are the model's output units. For classifiers that is <b>log-odds</b>, so +1.0 means “multiply the odds by e ≈ 2.7”, not “add 100 percentage points”.</p>
  <h3>Beeswarm: the whole dataset</h3>
  <p>One row per feature, sorted by mean |φ|, one dot per prediction, coloured by the feature's value. Look for: which features matter at all; whether high values push up or down (colour sorted left-to-right means monotone); long one-sided tails (a feature that matters a lot for a few rows, such as a fire-flow flag).</p>
  <h3>Dependence: the shape of one effect</h3>
  <p>x = feature value, y = its SHAP value. A single thin curve is an additive effect. Vertical spread at the same x is the model combining this feature with others. Colour by a candidate partner: if the spread sorts cleanly by colour, you have found an interaction.</p>
  <h3>Interaction values</h3>
  <p><code>pred_interactions=True</code> splits each φ<sub>j</sub> into a main effect and pairwise terms φ<sub>jk</sub>. The matrix for each row sums to the prediction. Averaging |φ<sub>jk</sub>| over rows ranks the pairs the model actually combined.</p>
  ${XFE.code({
    polars: `
import numpy as np
import polars as pl
import xgboost as xgb

dva = xgb.DMatrix(valid.select(feats).to_numpy(), feature_names=feats)

# per-row contributions: n x (p + 1); last column is the bias (base value)
contrib = booster.predict(dva, pred_contribs=True)
shap_df = pl.DataFrame(contrib[:, :-1], schema=feats)
global_rank = (
    shap_df.select(pl.all().abs().mean())
    .transpose(include_header=True, header_name="feature", column_names=["mean_abs_shap"])
    .sort("mean_abs_shap", descending=True)
)

# pairwise interactions: n x (p + 1) x (p + 1); slow for many features, so sample rows
inter = booster.predict(dva.slice(np.arange(2000)), pred_interactions=True)
strength = np.abs(inter[:, :-1, :-1]).mean(axis=0)
np.fill_diagonal(strength, 0)                 # drop main effects
i, j = np.unravel_index(np.argsort(strength, axis=None)[::-1][:20:2], strength.shape)
top_pairs = [(feats[a], feats[b], float(strength[a, b])) for a, b in zip(i, j)]`,
  }, "XGBoost computes path-dependent TreeSHAP natively. The matrix is symmetric, so every pair appears twice; the slice step skips duplicates.")}

  <div data-quiz="m5-q-units"></div>

  <h2>From SHAP pattern to new feature</h2>
  <ol>
    <li>Train a reasonable first model on time-based CV.</li>
    <li>Rank interaction pairs by mean |φ<sub>jk</sub>|. Take the top five.</li>
    <li>For each pair, plot the dependence of one coloured by the other. Name the pattern in domain words: “high temperature only matters in the morning”, “pressure deviation only matters when the PRV is in manual”.</li>
    <li>Write that sentence as a feature: a ratio, a difference, a flag (<code>hot_morning</code>), or a combined category (<code>day_type || '_' || hour_bucket</code>).</li>
    <li>Add the feature group, rerun CV, keep it if the score improves. Often the interaction pair's SHAP drops and the new feature takes the credit with a shallower tree.</li>
  </ol>
  <div class="callout tip"><span class="label">Shape tells you the transform</span><p>A dependence plot that is a straight diagonal line means the trees are building a staircase. Remove the linear part (predict a residual from a baseline, or add the ratio that linearises it). A plot with a sharp step at a round number (setpoint, regulatory limit) suggests a domain flag or a deviation-from-setpoint feature.</p></div>

  <h2>SHAP as a leak detector</h2>
  <ul>
    <li><b>One feature dominates.</b> If <code>work_order_status</code> carries 70% of mean |φ| in a failure model, ask when that status is set. If it is set after the failure, it is target leakage.</li>
    <li><b>A step exactly at the label boundary.</b> A dependence plot that jumps at the threshold used to define the label (pressure &lt; 20 psi, flow &gt; design) means the feature is a near-copy of the target, often a rolling window that includes the target hour.</li>
    <li><b>Time-like features rank high.</b> Raw timestamps, row IDs or monotonically growing counters with large SHAP mean the model learned “when”. Confirm with adversarial validation (Module 4).</li>
    <li><b>Validation SHAP differs from training SHAP.</b> Compute mean |φ| on both. A feature far more important on training rows is being memorised.</li>
  </ul>

  <h2>Caveats</h2>
  <ul>
    <li><b>SHAP explains the model, not the world.</b> A large φ for <code>pump_on</code> does not mean turning the pump on causes the outcome.</li>
    <li><b>Correlated features.</b> Path-dependent SHAP spreads credit to correlated features through the cover weights; interventional SHAP evaluates impossible combinations (high temperature with snow). Both are valid answers to different questions. Group correlated features before interpreting.</li>
    <li><b>Classifier units are log-odds.</b> Contributions add on the margin, not on probability. Convert only the final total.</li>
    <li><b>Weighted training shifts the base value.</b> With <code>scale_pos_weight</code> the base value and contributions reflect the reweighted problem.</li>
  </ul>

  <div data-quiz="m5-q-dep"></div>
  `,
});

XFE.quiz("m5-q-units", {
  q: "In a binary pump-failure model, a waterfall shows <code>vibration_rms_24h</code> = +1.4. What does that mean?",
  opts: [
    { t: "It raises the failure probability by 1.4 percentage points.", why: "Classifier SHAP values are on the margin (log-odds), not probability." },
    { t: "It multiplies the failure odds by about e<sup>1.4</sup> ≈ 4 relative to the base.", ok: true, why: "Contributions add in log-odds space; exponentiate to get the odds multiplier." },
    { t: "It is 1.4 times as important as the average feature.", why: "A SHAP value is a contribution to one prediction, not a relative importance score." },
  ],
  explain: "<p>For <code>binary:logistic</code>, f(x) is the log-odds. Base value + Σφ = log-odds of this row; only the total converts to a probability with the sigmoid. The same φ moves probability a lot near 0.5 and very little near 0 or 1.</p>",
});
XFE.quiz("m5-q-dep", {
  q: "A dependence plot for <code>temp_c</code> shows two parallel bands above 24 °C. Colouring by <code>hour</code> separates them cleanly. What is the best next step?",
  opts: [
    { t: "Drop hour; it is confusing the temperature effect.", why: "Hour is half of a real interaction. Dropping it loses signal." },
    { t: "Build an explicit feature such as <code>hot_morning</code> or temp × morning flag and test it in CV.", ok: true, why: "Making the interaction explicit lets a shallow tree express it in one split." },
    { t: "Increase max_depth so the model can learn it better.", why: "It already learned it. An explicit feature usually generalises better than more depth." },
  ],
  explain: "<p>Vertical banding sorted by a second feature is the visual signature of an interaction. Turning it into a feature is the core SHAP-to-feature loop.</p>",
});

XFE.page({
  id: "m5-practice",
  module: "m5",
  title: "Practice: importance, selection and SHAP",
  nav: "Practice",
  summary: "Five review-style scenarios. Each looks like something you would meet in a model review.",
  html: `
  <div data-quiz="m5-s1"></div>
  <div data-quiz="m5-s2"></div>
  <div data-quiz="m5-s3"></div>
  <div data-quiz="m5-s4"></div>
  <div data-quiz="m5-s5"></div>
  `,
});

XFE.quiz("m5-s1", {
  scenario: true,
  q: "A main-break model scores PR-AUC 0.91 offline. SHAP shows <code>days_since_last_work_order</code> carrying 65% of mean |φ|, with a sharp spike at 0–1 days. Production PR-AUC is 0.18. What happened?",
  opts: [
    { t: "Work orders are raised in response to the break, so the feature knows the label.", ok: true, why: "A work order created on the break day makes days_since = 0 for positives. Filter to work orders created before the prediction time, and exclude reactive ones linked to the event." },
    { t: "The model overfit; add more regularisation.", why: "Regularisation does not fix a feature that encodes the outcome." },
    { t: "PR-AUC is unstable; use ROC-AUC.", why: "The drop is real and the dominance plus spike points straight at leakage." },
    { t: "Distribution drift between training and production.", why: "Drift does not produce a spike at 0 days that only positives have." },
  ],
  explain: "<p>Two leak smells at once: one dominant feature and a step at the label boundary. Ask the guide's question: would I know this before the outcome?</p>",
});
XFE.quiz("m5-s2", {
  scenario: true,
  q: "Your teammate removes all features with <code>gain</code> importance below 1% of the total, retrains, and CV RMSE gets worse by 6%. Why might that happen?",
  opts: [
    { t: "Low average gain features can still be used in many splits and matter in aggregate.", ok: true, why: "<code>gain</code> is an average per split. A feature with small average gain but many splits can carry real total value. Use total_gain, SHAP or group ablation." },
    { t: "Removing features always hurts tree models.", why: "Pruning noise features usually helps or is neutral." },
    { t: "Gain importance is computed on validation data, so it is noisy.", why: "It is computed on training data." },
  ],
  explain: "<p>Thresholding a single built-in importance is fragile. Group features, measure on held-out folds, and remove a group only when CV says it does not help.</p>",
});
XFE.quiz("m5-s3", {
  scenario: true,
  q: "A desk-booking model has 180 features. Null importance with 50 shuffled targets shows 70 features never beat their own 99th percentile of null gain. What is a sound next step?",
  opts: [
    { t: "Drop the 70 and report the new score on the holdout once.", why: "Close, but drop them as a step evaluated on CV first; if CV does not get worse, then report once on the holdout." },
    { t: "Drop the 70, confirm on time-based CV that the score holds, then report once on the untouched holdout.", ok: true, why: "Null importance proposes; CV confirms; the holdout reports." },
    { t: "Keep them; XGBoost ignores useless features.", why: "With enough rounds it finds chance splits in them, which costs generalisation, latency and maintenance." },
  ],
  explain: "<p>Null importance is a cheap filter. It should be followed by a CV check, because a feature can be weak alone and useful in interaction.</p>",
});
XFE.quiz("m5-s4", {
  scenario: true,
  q: "Interventional SHAP shows <code>outside_temp</code> as important for a reservoir-level model. Path-dependent SHAP from <code>pred_contribs</code> puts much of that credit on <code>month</code> instead. Which is wrong?",
  opts: [
    { t: "Neither: they answer different questions about correlated features.", ok: true, why: "Path-dependent follows training cover and spreads credit across correlated features; interventional breaks the correlation. Group temperature and month to interpret." },
    { t: "Path-dependent is wrong; it has a bug with correlated features.", why: "It is a consistent definition, just a different one." },
    { t: "Interventional is wrong because it creates impossible rows.", why: "It does, but that is a property of the definition, not an error." },
  ],
  explain: "<p>With strongly correlated features, no single attribution is “true”. Report the combined effect of the correlated group, or test causally with group ablation.</p>",
});
XFE.quiz("m5-s5", {
  scenario: true,
  q: "Mean |SHAP| for <code>tag_id</code> (target encoded) is 3× larger on the training set than on the validation set. What does that suggest?",
  opts: [
    { t: "The encoding was computed in-sample, so it leaks each row's own label in training.", ok: true, why: "In-sample target encoding is far more informative on rows that helped build it. Use out-of-fold or expanding encodings." },
    { t: "Validation has fewer tags.", why: "Fewer tags would change the distribution, not inflate training contributions specifically." },
    { t: "This is normal; SHAP is always larger on training data.", why: "A modest gap is normal. A 3× gap concentrated on one feature is a memorisation signal." },
  ],
  explain: "<p>Comparing SHAP importance between training and validation rows is a quick memorisation check. Features whose credit collapses on held-out data are learning the training set.</p>",
});
