/* Module 6: imbalanced classification. */
XFE.module({ id: "m6", num: 6, title: "Imbalanced data", short: "Imbalanced data", blurb: "Rare failures and alarms: pick the right metric, tune the threshold, weight classes, recalibrate probabilities, and know when to reframe the problem." });

XFE.page({
  id: "m6-metrics",
  module: "m6",
  title: "Metrics and thresholds for rare events",
  nav: "Metrics & thresholds",
  summary: "Before changing the model, check the metric and the threshold. On rare-event problems those two choices usually matter more than any resampling trick.",
  keywords: "imbalanced PR-AUC aucpr ROC-AUC precision recall F-beta threshold cost-sensitive expected cost prevalence",
  html: `
  <h2>Is imbalance actually the problem?</h2>
  <p>A model trained with log loss on 1% positives is not broken. It learns calibrated probabilities that are mostly small, which is correct. Imbalance looks like a problem for three other reasons:</p>
  <ul>
    <li><b>The metric hides it.</b> Accuracy is 99% for a model that always says “no failure”.</li>
    <li><b>The threshold is 0.5.</b> When the base rate is 1%, very few rows ever reach 0.5, so recall looks terrible even if ranking is good.</li>
    <li><b>There are too few positives to learn from.</b> 40 pump failures in three years is a data problem no weighting can fix.</li>
  </ul>
  <p>Diagnose which of these you have before reaching for <code>scale_pos_weight</code> or resampling.</p>

  <h2>Metrics</h2>
  <div class="table-wrap"><table>
    <tr><th>Metric</th><th>What it answers</th><th>Notes</th></tr>
    <tr><td><b>PR-AUC</b> (<code>eval_metric="aucpr"</code>)</td><td>How well positives are ranked above negatives, weighted toward the top of the list</td><td>Baseline equals prevalence, so 0.25 can be excellent at 1% prevalence. Compare against the base rate.</td></tr>
    <tr><td><b>ROC-AUC</b></td><td>Probability a random positive outranks a random negative</td><td>Insensitive to prevalence, so it looks optimistic when positives are rare. Fine for comparing models on the same data.</td></tr>
    <tr><td><b>Recall at fixed precision</b></td><td>“If crews accept 1 false call in 3, how many failures do we catch?”</td><td>Maps directly to an operating constraint. Usually the clearest number for stakeholders.</td></tr>
    <tr><td><b>F-beta</b></td><td>Harmonic mean of precision and recall, with recall weighted β times as much</td><td>β = 2 when misses cost more than false alarms. Depends on threshold.</td></tr>
    <tr><td><b>Expected cost</b></td><td>C<sub>FN</sub>·FN + C<sub>FP</sub>·FP per period</td><td>Best when costs are known even roughly: a main break versus a wasted crew visit.</td></tr>
    <tr><td><b>Log loss / Brier</b></td><td>Quality of the probabilities themselves</td><td>Use when probabilities feed planning (expected failures per zone), not just a yes/no alarm.</td></tr>
  </table></div>
  <div data-quiz="m6-q-prauc"></div>

  <h2>Tune the threshold</h2>
  <p>The threshold turns scores into decisions, so choose it on validation data from the precision–recall curve or a cost function. With calibrated probabilities the cost-minimising threshold is:</p>
  <div class="formula">t* = <span class="frac"><span>C<sub>FP</sub></span><span>C<sub>FP</sub> + C<sub>FN</sub></span></span><br><span class="lbl">predict positive when p ≥ t*. A miss costing 50× a false alarm gives t* ≈ 0.02.</span></div>
  <p>In the simulator, lower the prevalence and watch ROC-AUC stay fixed while PR-AUC and precision at a fixed threshold fall. Then set costs and jump to the cost-optimal threshold.</p>
  <div data-sim="threshold"></div>
  ${XFE.code({
    polars: `
import numpy as np
import polars as pl
from sklearn.metrics import precision_recall_curve

p = booster.predict(dvalid)                 # validation probabilities
y = valid["failed_7d"].to_numpy()

prec, rec, thr = precision_recall_curve(y, p)
curve = pl.DataFrame({"threshold": thr, "precision": prec[:-1], "recall": rec[:-1]})

# operating point 1: best recall with precision >= 0.33 (one true call in three)
op1 = curve.filter(pl.col("precision") >= 0.33).sort("recall", descending=True).head(1)

# operating point 2: minimum expected cost
C_FN, C_FP = 50.0, 1.0
costs = [(t, C_FN * np.sum((p < t) & (y == 1)) + C_FP * np.sum((p >= t) & (y == 0)))
         for t in np.linspace(0.005, 0.5, 100)]
t_best = min(costs, key=lambda c: c[1])[0]`,
  }, "Choose the threshold on validation folds, never on the holdout. With several folds, average the chosen thresholds or pick one that is good across folds.")}
  <div class="callout warn"><span class="label">Threshold drift</span><p>A threshold tuned at 2% prevalence is wrong if production prevalence is 0.5% (a quiet season). Monitor the alert rate. If it moves while precision holds, the base rate moved; recalibrate or re-tune.</p></div>
  <div data-quiz="m6-q-thr"></div>
  `,
});

XFE.quiz("m6-q-prauc", {
  q: "Prevalence of 7-day pump failure is 0.8%. Model A has PR-AUC 0.12, model B has ROC-AUC 0.94. Which statement is right?",
  opts: [
    { t: "Model B is clearly better because 0.94 is larger than 0.12.", why: "The metrics are on different scales with different baselines; you cannot compare them." },
    { t: "PR-AUC 0.12 is 15× the 0.008 baseline, which can be a useful model; compare both models on the same metric.", ok: true, why: "PR-AUC's random baseline is the prevalence. Always compute both metrics for both models." },
    { t: "Model A is useless because PR-AUC is below 0.5.", why: "0.5 is the ROC-AUC baseline, not the PR-AUC one." },
  ],
  explain: "<p>PR-AUC focuses on the top of the ranking, where alarms are raised. Read it relative to prevalence.</p>",
});
XFE.quiz("m6-q-thr", {
  q: "A missed main break costs about 40 crew-visits' worth. Probabilities are well calibrated. Roughly where should the alarm threshold sit?",
  opts: [
    { t: "0.5", why: "That treats a miss and a false alarm as equally costly." },
    { t: "About 0.025", ok: true, why: "t* = C_FP / (C_FP + C_FN) = 1 / 41 ≈ 0.024." },
    { t: "About 0.97", why: "That would only alarm when nearly certain, which minimises false alarms and maximises costly misses." },
  ],
  explain: "<p>The cost formula only holds for calibrated probabilities. If you trained with class weights, recalibrate first, or tune the threshold empirically on validation costs.</p>",
});

XFE.page({
  id: "m6-training",
  module: "m6",
  title: "Weights, calibration, resampling and reframing",
  nav: "Weights & calibration",
  summary: "When metric and threshold are right and the model still struggles, reweight, adjust a few parameters, recalibrate, and consider changing the label itself.",
  keywords: "scale_pos_weight sample_weight calibration isotonic Platt prior correction undersampling SMOTE max_delta_step min_child_weight stratified focal loss anomaly detection label window",
  html: `
  <h2>Order of operations</h2>
  <ol class="path">
    <li><b>Metric.</b> PR-AUC or a cost metric, evaluated on time-based folds with enough positives.</li>
    <li><b>Class weights.</b> Only if they improve the metric you chose.</li>
    <li><b>Threshold.</b> Chosen on validation from the PR curve or costs.</li>
    <li><b>Calibration.</b> If anyone uses the probabilities as probabilities, recalibrate on held-out data.</li>
  </ol>

  <h2>Class weighting</h2>
  <ul>
    <li><b><code>scale_pos_weight = n_negative / n_positive</code></b> multiplies the gradient and hessian of every positive row. It balances total weight between classes. Also try its square root: full balancing often over-shoots and adds false alarms.</li>
    <li><b><code>sample_weight</code></b> (or <code>DMatrix(weight=...)</code>) gives row-level control: weight recent years more, weight critical assets more, or down-weight rows with poor data quality.</li>
    <li>Weights change what the trees optimise, so they can change the ranking a little. Often PR-AUC barely moves and only the score scale shifts. That is a sign the threshold, not the weighting, was the real fix.</li>
  </ul>

  <h3>Weighting distorts probabilities</h3>
  <p>A model trained with weight w on positives estimates odds that are w times too high. If the model fits well, a logit shift corrects it:</p>
  <div class="formula">p = <span class="frac"><span>p<sub>w</sub></span><span>p<sub>w</sub> + w · (1 − p<sub>w</sub>)</span></span><span class="lbl">   equivalently logit(p) = logit(p<sub>w</sub>) − ln w</span></div>
  <p>Undersampling has the same effect. If you keep each negative with probability β (and all positives), the corrected probability is:</p>
  <div class="formula">p = <span class="frac"><span>β · p<sub>s</sub></span><span>β · p<sub>s</sub> − p<sub>s</sub> + 1</span></span><span class="lbl">   p<sub>s</sub> = score from the model trained on the undersampled data</span></div>
  <p>Both formulas assume the model is well specified. In practice, fit a calibrator on held-out data instead.</p>
  ${XFE.code({
    polars: `
import numpy as np
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

n_pos = int(train["failed_7d"].sum()); n_neg = train.height - n_pos
params = {"objective": "binary:logistic", "eval_metric": "aucpr",
          "scale_pos_weight": np.sqrt(n_neg / n_pos),      # try sqrt and full ratio
          "max_delta_step": 1, "min_child_weight": 0.5, "eta": 0.05, "max_depth": 4}
booster = xgb.train(params, dtrain, 3000, evals=[(dvalid, "valid")],
                    early_stopping_rounds=200, verbose_eval=False)

# calibrate on a separate, later slice (not the early-stopping fold)
p_cal = booster.predict(dcal, iteration_range=(0, booster.best_iteration + 1))
y_cal = cal["failed_7d"].to_numpy()

iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal, y_cal)          # flexible, needs more positives
platt = LogisticRegression().fit(np.log(p_cal / (1 - p_cal)).reshape(-1, 1), y_cal)  # 2 parameters, robust

p_new = booster.predict(dnew, iteration_range=(0, booster.best_iteration + 1))
p_calibrated = iso.predict(p_new)`,
  }, "Isotonic needs a few hundred positives to be stable; Platt scaling on the logit is safer with fewer. Check calibration with a reliability curve per season.")}
  <div data-quiz="m6-q-weight"></div>

  <h2>Training settings for extreme imbalance (below about 1%)</h2>
  <ul>
    <li><b><code>max_delta_step</code> = 1 to 10.</b> Caps each leaf's update. With rare positives the logistic hessian p(1−p) is tiny, so −G/(H+λ) can be huge. The cap keeps updates stable.</li>
    <li><b>Lower <code>min_child_weight</code>.</b> It is a minimum sum of hessians. At p ≈ 0.01, each row contributes about 0.01, so the default of 1 demands about 100 rows per leaf and blocks leaves that isolate a handful of positives.</li>
    <li><b>Stratified folds with enough positives.</b> Aim for at least about 50 positives per validation fold. With time-based folds, widen the fold window rather than reshuffling time.</li>
    <li><b>Early stopping on <code>aucpr</code> or log loss,</b> not on error rate, which is flat when the model predicts all negatives.</li>
  </ul>

  <h2>Resampling, with care</h2>
  <ul>
    <li><b>Undersampling the majority</b> is fast and works well on large data (millions of sensor-hours, few failures). Correct probabilities afterwards with the β formula or a calibrator.</li>
    <li><b>SMOTE adds little for boosted trees.</b> Trees already handle imbalance through weights; synthetic points mostly add noise near the boundary. For time series it is invalid: interpolating between rows from different times and assets creates feature vectors that never existed and mixes future and past.</li>
    <li><b>Resample after the split, on training data only.</b> Resampling before the split puts copies or neighbours of validation rows into training.</li>
  </ul>
  <div class="callout leak"><span class="label">Common leak</span><p>Oversampling positives, then running K-fold CV on the oversampled table, puts duplicates of the same failure in train and validation. Scores look superb and mean nothing.</p></div>

  <h2>Custom loss: focal loss</h2>
  <p>Focal loss down-weights easy, confidently classified rows so the trees spend splits on hard ones. Try it only after weights, threshold and calibration. A custom objective in XGBoost returns the gradient and hessian with respect to the raw margin. The sketch below gets them by finite differences, which is slow but correct and easy to check.</p>
  ${XFE.code({
    python: `
import numpy as np
import xgboost as xgb

def focal_obj(alpha=0.25, gamma=2.0, eps=1e-4):
    def loss(z, y):
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -(y * alpha * (1 - p) ** gamma * np.log(p)
                 + (1 - y) * (1 - alpha) * p ** gamma * np.log(1 - p))

    def obj(predt, dtrain):                  # predt = raw margins for custom objectives
        y = dtrain.get_label()
        lp, l0, lm = loss(predt + eps, y), loss(predt, y), loss(predt - eps, y)
        grad = (lp - lm) / (2 * eps)
        hess = np.maximum((lp - 2 * l0 + lm) / eps ** 2, 1e-6)   # keep it positive
        return grad, hess
    return obj

booster = xgb.train({"eta": 0.05, "max_depth": 4, "base_score": 0.5,
                     "disable_default_eval_metric": 1},
                    dtrain, 2000, obj=focal_obj(), evals=[(dvalid, "valid")],
                    custom_metric=None, verbose_eval=200)
margin = booster.predict(dvalid, output_margin=True)
p = 1 / (1 + np.exp(-margin))                # focal loss is not calibrated: recalibrate`,
  }, "Finite differences keep the sketch short and verifiable. For speed, replace them with the closed-form derivatives. Track aucpr with a custom metric or compute it after training.")}

  <h2>Reframe the problem</h2>
  <p>If positives number in the dozens, no loss function will rescue the model. Change the question:</p>
  <ul>
    <li><b>Widen the label window.</b> “Failure within 7 days” instead of “within 1 hour” multiplies the positives and is often what maintenance planning needs. This is frequently the most effective fix.</li>
    <li><b>Coarsen the unit.</b> Predict failures per asset-month, or per pressure zone, instead of per asset-hour.</li>
    <li><b>Anomaly detection.</b> Model normal behaviour (forecast the sensor, score the residual, or use an isolation forest) and alert on deviations. No failure labels needed.</li>
    <li><b>Predict a precursor.</b> Vibration threshold breaches or repeated short-cycling are more frequent than failures and lead them.</li>
    <li><b>Collect more labels.</b> Link work-order histories, inspection outcomes and near-misses. Ten more real positives often beat any resampling.</li>
  </ul>
  <div data-quiz="m6-q-smote"></div>
  `,
});

XFE.quiz("m6-q-weight", {
  q: "After training with <code>scale_pos_weight = 99</code> (1% positives), the average predicted probability on validation is 31%. What should you do before giving scores to the asset-planning team?",
  opts: [
    { t: "Nothing; the ranking is what matters.", why: "Planners will read 31% as a probability and over-budget massively." },
    { t: "Recalibrate on a held-out slice (Platt or isotonic), or apply the logit shift −ln 99.", ok: true, why: "Weighting inflates the odds about 99×. A calibrator fitted on unweighted held-out data restores real probabilities." },
    { t: "Retrain with a lower learning rate.", why: "The learning rate does not change the target the model is fitting." },
  ],
  explain: "<p>Weights trade calibration for attention to positives. If the outputs are used as probabilities, recalibrate.</p>",
});
XFE.quiz("m6-q-smote", {
  q: "Why is SMOTE a poor fit for an hourly sensor-failure dataset?",
  opts: [
    { t: "It is too slow for large data.", why: "Speed is not the main issue." },
    { t: "It interpolates between rows from different assets and times, creating feature vectors that never existed and mixing time periods.", ok: true, why: "Lags, rolling windows and calendar features from two different moments cannot be averaged meaningfully." },
    { t: "XGBoost cannot train on synthetic rows.", why: "It can; they are just misleading." },
  ],
  explain: "<p>For trees, prefer class weights or undersampling. For time series, never synthesise rows across time.</p>",
});

XFE.page({
  id: "m6-practice",
  module: "m6",
  title: "Practice: imbalanced data",
  nav: "Practice",
  summary: "Five scenarios drawn from rare-event work on assets and sensors.",
  html: `
  <div data-quiz="m6-s1"></div>
  <div data-quiz="m6-s2"></div>
  <div data-quiz="m6-s3"></div>
  <div data-quiz="m6-s4"></div>
  <div data-quiz="m6-s5"></div>
  `,
});

XFE.quiz("m6-s1", {
  scenario: true,
  q: "A pump-failure model reports 99.4% accuracy and stakeholders are delighted. Prevalence is 0.6%. What is your first question?",
  opts: [
    { t: "What are recall and precision at the operating threshold?", ok: true, why: "Predicting “no failure” for every row scores 99.4%. Accuracy says nothing here." },
    { t: "Which hyperparameters were tuned?", why: "Irrelevant until you know whether the model catches failures at all." },
    { t: "Was SMOTE used?", why: "The metric is the issue, not resampling." },
  ],
  explain: "<p>Always compare against the trivial model. At 0.6% prevalence, the all-negative model sets the accuracy bar at 99.4%.</p>",
});
XFE.quiz("m6-s2", {
  scenario: true,
  q: "You oversampled failures 20× and then ran 5-fold random CV. PR-AUC is 0.88. On a later time-based holdout it is 0.09. Most likely cause?",
  opts: [
    { t: "Duplicated positives landed in both training and validation folds.", ok: true, why: "The model memorises the copies and is scored on them. Resample only inside each training fold, after splitting, and split by time." },
    { t: "The holdout period had unusual weather.", why: "Possible, but a 10× collapse with this setup is a validation leak." },
    { t: "aucpr is the wrong metric.", why: "The metric is fine; the folds are contaminated." },
  ],
  explain: "<p>Resampling before splitting is a classic leak. Random folds on time-series data add a second one.</p>",
});
XFE.quiz("m6-s3", {
  scenario: true,
  q: "Positives are about 0.2%. Training with default parameters, many trees end with all leaves near the base score and validation aucpr stalls early. Which change most directly addresses this?",
  opts: [
    { t: "Lower <code>min_child_weight</code> and set <code>max_delta_step</code> to around 1–5.", ok: true, why: "Hessians are tiny at low p, so the default min_child_weight blocks small leaves around positives; max_delta_step keeps the resulting updates stable." },
    { t: "Raise <code>gamma</code> to 10.", why: "That blocks even more splits." },
    { t: "Switch to <code>reg:squarederror</code>.", why: "Squared error on 0/1 labels removes the probability interpretation and does not fix leaf sizes." },
  ],
  explain: "<p>min_child_weight is measured in hessian units, not rows. Under logistic loss with rare positives, a leaf needs far more rows than you would expect to reach the default of 1.</p>",
});
XFE.quiz("m6-s4", {
  scenario: true,
  q: "You undersampled negatives, keeping 5% of them (β = 0.05). A row scores p<sub>s</sub> = 0.50. Approximately what is the corrected probability?",
  opts: [
    { t: "0.50", why: "The model saw 20× fewer negatives, so its scores are inflated." },
    { t: "About 0.048", ok: true, why: "p = βp_s / (βp_s − p_s + 1) = 0.025 / 0.525 ≈ 0.048." },
    { t: "0.025", why: "That multiplies by β but forgets to renormalise." },
  ],
  explain: "<p>Undersampling multiplies the odds by 1/β. Undo it with the prior correction, or fit a calibrator on held-out, non-resampled data.</p>",
});
XFE.quiz("m6-s5", {
  scenario: true,
  q: "There are only 31 recorded main breaks in five years across a district. The team wants a model predicting breaks per pipe per day. What is the best advice?",
  opts: [
    { t: "Use focal loss and heavy class weights.", why: "No loss function creates information that 31 events do not contain." },
    { t: "Reframe: predict breaks per pipe per year (or per segment group), add near-miss and repair labels, or model normal pressure behaviour and alert on anomalies.", ok: true, why: "Widening the label window and adding related labels multiplies usable positives." },
    { t: "Oversample with SMOTE to 10,000 positives.", why: "Synthetic rows from 31 originals add no new information and invent impossible pipe-days." },
  ],
  explain: "<p>With dozens of positives, change the question before changing the algorithm.</p>",
});
