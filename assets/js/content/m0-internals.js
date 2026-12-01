/* Module 0: Boosting internals. Why features behave the way the rest of the course says. */
XFE.module({
  id: "m0",
  num: 0,
  title: "Boosting internals",
  short: "Boosting internals",
  blurb: "Gradients, Hessians, leaf weights and split gain: the arithmetic that decides which features a tree can use.",
});

/* ---------------- quizzes ---------------- */
XFE.quiz("m0-q-gain", {
  q: "A node holds 40 rows. One candidate split sends 39 rows left and 1 row right, and the single right-hand row has a huge residual. With reg:squarederror, λ = 1 and min_child_weight = 1, what stops this split from being chosen?",
  opts: [
    { t: "Nothing in the defaults. A single large residual can produce a large gain, which is why min_child_weight and λ matter on noisy data.", ok: true, why: "H_R = 1 meets min_child_weight = 1, and G_R²/(1 + 1) can be large. Raising λ or min_child_weight is what blocks it." },
    { t: "gamma = 0 rejects splits with one-row children.", why: "gamma is a flat penalty on every split. At 0 it rejects nothing." },
    { t: "The hist method cannot place a threshold that isolates one row.", why: "It can if that row falls in its own bin. Binning limits thresholds, not child sizes." },
    { t: "XGBoost always requires at least 2 rows per leaf.", why: "There is no such rule. The only size constraint is Σh ≥ min_child_weight." },
  ],
  explain: "<p>Gain rewards children whose gradients add up to a large number relative to their Hessian. One extreme row does exactly that. λ in the denominator shrinks small children hardest: with λ = 10 the right child's term drops from G²/2 to G²/11.</p>",
});
XFE.quiz("m0-q-logistic-mcw", {
  q: "You train binary:logistic on pump failures with 0.3% positives. Most predicted probabilities sit near 0.003. Why can min_child_weight = 1 stop the trees from isolating failure patterns?",
  opts: [
    { t: "Each row's Hessian is p(1 − p) ≈ 0.003, so a leaf needs about 330 rows to reach Σh = 1.", ok: true, why: "With logistic loss min_child_weight counts Hessian, not rows. Confident predictions carry tiny Hessians." },
    { t: "min_child_weight counts positive rows only.", why: "It sums the Hessian of every row in the child, positive or negative." },
    { t: "Logistic loss has h = 1 like squared error, so it has no effect.", why: "h = 1 holds for squared error only. Logistic h = p(1 − p)." },
    { t: "The gain is always negative for rare classes.", why: "Gain can be large. The block comes from the Hessian constraint." },
  ],
  explain: "<p>This is why the guide lowers <code>min_child_weight</code> for extreme imbalance. It also explains <code>max_delta_step</code>: when h is tiny, −G/(H + λ) can be huge, so capping the step stabilises the update.</p>",
});
XFE.quiz("m0-q-log-bins", {
  q: "You apply log1p to a skewed flow feature before training with tree_method='hist'. What changes?",
  opts: [
    { t: "Nothing. Quantile cut points move with the transform, so the same rows fall in the same bins.", ok: true, why: "Quantiles are rank-based. A strictly increasing transform keeps ranks, so the bins hold the same rows." },
    { t: "More bins land in the low-flow region, improving resolution there.", why: "Bins are placed by quantile of the data, not by equal width. The log changes the values, not the ranks." },
    { t: "Splits become more stable because outliers are compressed.", why: "Outliers already sit in the top bin. The tree never sees the distance between values." },
    { t: "Training gets slower because the sketch must be recomputed.", why: "The sketch is computed once either way." },
  ],
  explain: "<p>Monotone transforms are a no-op for trees twice over: the split partitions and the bin boundaries both depend only on order. To gain resolution you need a feature with a <em>different</em> order, such as a deviation from a per-zone setpoint.</p>",
});

/* ---------------- page 1: boosting arithmetic ---------------- */
XFE.page({
  id: "m0-boosting",
  module: "m0",
  title: "Boosting, one tree at a time",
  nav: "Gradients, leaves and gain",
  summary: "XGBoost fits each new tree to the gradients of the loss. The leaf values and the split choice fall out of two sums per node: G and H. Once you see that, every feature rule in this course follows.",
  keywords: "gradient hessian leaf weight gain lambda gamma objective taylor squared error logistic poisson tweedie gamma pseudohuber",
  html: `
  <h2>An additive model of small trees</h2>
  <p>XGBoost predicts with a sum: a base score plus the output of every tree, each scaled by the learning rate η (<code>eta</code>).</p>
  <div class="formula">ŷ<sub>i</sub> = base_score + η · Σ<sub>t</sub> f<sub>t</sub>(x<sub>i</sub>)&nbsp;&nbsp;&nbsp;<span class="lbl">each f<sub>t</sub> maps a row to one leaf value</span></div>
  <p>For classification and log-link objectives, ŷ is a <em>margin</em> (log-odds or log-mean). The objective's link turns it into a probability or a positive value. Tree t is built to reduce the loss given trees 1 … t−1 are fixed. That is why the guide says each tree “fits the residual error of the trees before it”: for squared error the gradient is literally the residual.</p>

  <h2>The second-order objective</h2>
  <p>XGBoost approximates the loss around the current prediction with a second-order Taylor expansion. For every row it computes a gradient g<sub>i</sub> and a Hessian h<sub>i</sub> of the loss with respect to the current margin. A tree with T leaves and leaf weights w<sub>j</sub> then has the objective</p>
  <div class="formula">Obj ≈ Σ<sub>j</sub> [ G<sub>j</sub> w<sub>j</sub> + ½ (H<sub>j</sub> + λ) w<sub>j</sub>² ] + γ·T + α·Σ|w<sub>j</sub>|<br><span class="lbl">G<sub>j</sub> = Σ g<sub>i</sub> and H<sub>j</sub> = Σ h<sub>i</sub> over the rows in leaf j</span></div>
  <p>Each leaf is a one-dimensional quadratic in w<sub>j</sub>, so the best value has a closed form.</p>
  <div class="formula">w<sub>j</sub>* = − <span class="frac"><span>G<sub>j</sub></span><span>H<sub>j</sub> + λ</span></span>&nbsp;&nbsp;&nbsp;Obj* = − ½ Σ<sub>j</sub> <span class="frac"><span>G<sub>j</sub>²</span><span>H<sub>j</sub> + λ</span></span> + γ·T</div>
  <p>With L1 (<code>alpha</code> &gt; 0) the numerator is soft-thresholded: G is shrunk toward 0 by α before dividing, so small leaves can be set exactly to zero.</p>

  <h3>Gain of a split</h3>
  <p>Splitting a node into left and right replaces one leaf's score with two. The improvement is the split gain:</p>
  <div class="formula">Gain = ½ [ <span class="frac"><span>G<sub>L</sub>²</span><span>H<sub>L</sub> + λ</span></span> + <span class="frac"><span>G<sub>R</sub>²</span><span>H<sub>R</sub> + λ</span></span> − <span class="frac"><span>(G<sub>L</sub> + G<sub>R</sub>)²</span><span>H<sub>L</sub> + H<sub>R</sub> + λ</span></span> ] − γ</div>
  <p>The tree takes the split with the largest gain across every feature and every candidate threshold, and only if that gain is positive (after γ) and both children satisfy H ≥ <code>min_child_weight</code>.</p>

  <div data-sim="gain"></div>

  <div class="callout key"><span class="label">The insight that drives feature engineering</span>
  <p>G<sub>L</sub>²/(H<sub>L</sub>+λ) is large when the left child's gradients <em>agree</em>: all negative or all positive. A split is good when it separates rows the model currently under-predicts from rows it over-predicts. So a feature is useful exactly when <b>sorting rows by that feature puts rows with similar gradients next to each other</b>. A ratio, a deviation from normal or a 7-day count is useful because it creates such an ordering where no raw column does.</p></div>

  <div data-quiz="m0-q-gain"></div>

  <h2>Gradients and Hessians by objective</h2>
  <p>The objective decides what “similar gradients” means. m is the margin (raw tree sum), p = σ(m) for logistic, and μ = e<sup>m</sup> for log-link objectives.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>objective</th><th>gradient g</th><th>Hessian h</th><th>what it means for features</th></tr></thead>
    <tbody>
      <tr><td><code>reg:squarederror</code></td><td>ŷ − y</td><td>1</td><td>H is the row count. Features should order rows by residual size.</td></tr>
      <tr><td><code>binary:logistic</code></td><td>p − y</td><td>p(1 − p)</td><td>Confident rows (p near 0 or 1) carry almost no Hessian. Rare-positive data needs a lower <code>min_child_weight</code>.</td></tr>
      <tr><td><code>count:poisson</code></td><td>μ − y</td><td>μ · e<sup>max_delta_step</sup></td><td>Log link: features act multiplicatively on the mean. XGBoost sets <code>max_delta_step</code> = 0.7 by default for Poisson to safeguard the step, which inflates h.</td></tr>
      <tr><td><code>reg:gamma</code></td><td>1 − y/μ</td><td>y/μ</td><td>Errors are relative. A 10% miss on a big pipe counts like a 10% miss on a small one.</td></tr>
      <tr><td><code>reg:tweedie</code> (power ρ)</td><td>−y μ<sup>1−ρ</sup> + μ<sup>2−ρ</sup></td><td>−(1−ρ) y μ<sup>1−ρ</sup> + (2−ρ) μ<sup>2−ρ</sup></td><td>Handles exact zeros plus a long tail (zero-usage hours, sporadic repairs). ρ between 1 and 2.</td></tr>
      <tr><td><code>reg:pseudohubererror</code> (slope δ)</td><td>r / √(1 + (r/δ)²)</td><td>(1 + (r/δ)²)<sup>−3/2</sup></td><td>r = ŷ − y. Gradients are capped near ±δ, so outlier rows cannot dominate a split.</td></tr>
    </tbody></table></div>
  <p>Two consequences. First, the same feature can be strong under one objective and weak under another, because the gradients it has to sort are different. Second, objectives with a log link (Poisson, gamma, Tweedie) already model multiplicative effects. A ratio feature still helps, but you do not need to log the target as well.</p>

  <div data-quiz="m0-q-logistic-mcw"></div>

  <h2>Regularisation knobs and what they do to features</h2>
  <p>Every knob below changes which features survive. Most of them matter more as the feature count grows.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>parameter</th><th>mechanism</th><th>effect on feature use</th></tr></thead>
    <tbody>
      <tr><td><code>eta</code></td><td>Scales every tree's output.</td><td>Smaller steps spread credit across more trees and more features. Pair with early stopping.</td></tr>
      <tr><td><code>lambda</code> (L2)</td><td>Adds λ to H in every leaf.</td><td>Shrinks leaves built from few rows, so chance splits on noise features earn less gain.</td></tr>
      <tr><td><code>alpha</code> (L1)</td><td>Soft-thresholds G.</td><td>Zeroes out weak leaves. Useful with many sparse or near-useless columns.</td></tr>
      <tr><td><code>gamma</code></td><td>Subtracts a fixed amount from every split's gain.</td><td>Prunes splits that only fit noise. Set it relative to typical gains, which depend on the target's scale.</td></tr>
      <tr><td><code>min_child_weight</code></td><td>Requires Σh ≥ value in each child.</td><td>Stops splits on rare categories and extreme values. Counts Hessian, so its meaning changes with the objective.</td></tr>
      <tr><td><code>max_depth</code></td><td>Limits path length.</td><td>Caps how many features can interact along one path (see Module 1).</td></tr>
      <tr><td><code>subsample</code></td><td>Each tree sees a random share of rows.</td><td>A noise feature must look good on many different samples to keep getting picked.</td></tr>
      <tr><td><code>colsample_bytree</code>, <code>_bylevel</code>, <code>_bynode</code></td><td>Each tree, level or node sees a random subset of columns.</td><td>Forces correlated features to share the work, and limits how often one leaky or dominant feature is available.</td></tr>
    </tbody></table></div>
  <details class="deeper"><summary>Go deeper: why many weak features hurt small datasets</summary>
  <p>With k candidate features and n rows, the best gain found at a node is the maximum of roughly k × (number of thresholds) noisy estimates. The expected maximum of noise grows with the number of candidates. With 500 rolling-window features on 2,000 rows, some pure-noise feature will often beat the real signal at deeper nodes. λ, <code>min_child_weight</code>, <code>colsample_*</code> and early stopping all reduce this, but the cleanest fix is fewer, better features, which Module 5 covers.</p>
  </details>
  `,
});

/* ---------------- page 2: split finding ---------------- */
XFE.page({
  id: "m0-splits",
  module: "m0",
  title: "How split candidates are found",
  nav: "Split finding and binning",
  summary: "The tree only tries a finite set of thresholds. Which ones depends on the tree method, max_bin and the data's quantiles. Missing values and categories get their own rules.",
  keywords: "hist approx exact quantile sketch max_bin missing default direction sparsity categorical partition max_cat_to_onehot max_cat_threshold",
  html: `
  <h2>Three tree methods</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>tree_method</th><th>candidate thresholds</th><th>when to use</th></tr></thead>
    <tbody>
      <tr><td><code>exact</code></td><td>Every gap between sorted distinct values.</td><td>Small data, or to check whether binning is costing accuracy.</td></tr>
      <tr><td><code>approx</code></td><td>Quantile sketch recomputed each iteration, with rows weighted by their Hessian.</td><td>Rarely needed now. Puts resolution where the current model is uncertain.</td></tr>
      <tr><td><code>hist</code> (default since 2.0)</td><td>Cut points computed once per feature before training, at most <code>max_bin</code> bins (default 256).</td><td>Almost always. Fast, memory-light, GPU-capable.</td></tr>
    </tbody></table></div>
  <p>With <code>hist</code>, each feature value is replaced by its bin index once, and gradient statistics are summed per bin. A split can only fall on a bin boundary. Bins are placed by quantile, so dense regions get many narrow bins and sparse regions get a few wide ones.</p>

  <div data-sim="binning"></div>

  <div class="callout warn"><span class="label">Binning and transforms</span>
  <p>Quantile cut points depend only on the order of values. Log, square-root or scaling a feature moves the cut values but leaves every row in the same bin. To get finer resolution near a critical value you need a feature with a different ordering, such as <code>pressure − zone_setpoint</code> pooled across zones, or a larger <code>max_bin</code>.</p></div>
  <p>Two practical rules follow. If a narrow band matters (pressure near a setpoint, a regulatory limit), engineer a feature whose dense region is that band, or add a flag such as <code>pressure_below_min</code>. If a feature has thousands of distinct values that all matter, raise <code>max_bin</code> and check the CV score, since more bins also means more ways to fit noise.</p>

  <div data-quiz="m0-q-log-bins"></div>

  <h2>Missing values: a learned default direction</h2>
  <p>XGBoost's split finder is sparsity-aware. At each candidate split it computes the gain twice: once sending all missing rows left, once sending them right. It keeps the better direction and stores it in the node as the default. At inference, any missing value follows that default.</p>
  <ul>
    <li>Missingness becomes information. If sensors drop out during power failures, NaN can route rows toward the “abnormal” side without any extra feature.</li>
    <li>The direction is learned only where missing rows exist in training. If a feature is never missing in training but often missing in production, those rows follow an untested default. Monitor the missing rate per feature (Module 4).</li>
    <li>Imputing with the mean or 0 removes that signal and places missing rows in the middle of real values.</li>
  </ul>

  <h2>Categorical splits</h2>
  <p>With <code>enable_categorical=True</code> and a categorical dtype, XGBoost can split on a set of categories instead of a threshold.</p>
  <ul>
    <li>If a feature has fewer than <code>max_cat_to_onehot</code> categories (default 4), it tries one-vs-rest splits: one category left, all others right.</li>
    <li>Otherwise it sorts the categories in the node by their gradient statistics (roughly G/H, the leaf value each category would want) and scans that order like a numeric feature. This finds a good partition such as {A, C} vs {B, D} in linear time after sorting.</li>
    <li><code>max_cat_threshold</code> limits how many categories one side of a split may hold, which limits overfitting on high-cardinality features.</li>
  </ul>
  <p>The sort uses training labels inside the node, so a feature with hundreds of rare levels can be partitioned to fit noise. Module 2 covers when to switch to frequency or out-of-fold target encoding.</p>

  <details class="deeper"><summary>Go deeper: where importance numbers come from</summary>
  <p>The built-in importances are bookkeeping from this process. <b>Weight</b> counts how many splits used the feature. <b>Gain</b> averages the split gain above. <b>Cover</b> averages the Hessian sum (H) of rows reaching those splits. Gain favours continuous and high-cardinality features because they offer more thresholds, so more chances to find a lucky one. Module 5 covers more honest alternatives.</p>
  </details>
  `,
});

/* ---------------- practice ---------------- */
XFE.quiz("m0-s-gamma-scale", {
  scenario: true,
  q: "A colleague tuned gamma = 5 on a model predicting daily zone demand in m³ (values around 20,000). They reuse the same parameters for a model predicting the same demand in ML/day (values around 20). The new model's trees are almost all single leaves. Why?",
  opts: [
    { t: "Gains scale with the square of the target's units. Dividing y by 1,000 divides typical gains by about 10⁶, so gamma = 5 now blocks almost every split.", ok: true, why: "G scales with y and H stays the row count, so G²/H scales with y²." },
    { t: "ML/day values are too small for the hist sketch to bin.", why: "Binning applies to features, not the target." },
    { t: "Squared error cannot fit targets below 100.", why: "The scale of y does not limit squared error." },
    { t: "eta must be rescaled, not gamma.", why: "eta is unitless. gamma is in the same units as gain." },
  ],
  explain: "<p><code>gamma</code> and <code>alpha</code> are in loss units, so they must be retuned whenever the target is rescaled or transformed. <code>lambda</code> is compared with H, which for squared error is a row count, so it is less sensitive to target units.</p>",
});
XFE.quiz("m0-s-poisson", {
  scenario: true,
  q: "You switch a model of hourly main-break counts from reg:squarederror to count:poisson. Which feature now becomes less necessary?",
  opts: [
    { t: "An explicit interaction pipe_age × pipe_length, because the log link already turns additive tree outputs into multiplicative effects on the mean.", ok: true, why: "With a log link, tree outputs add on the log scale, so effects multiply on the count scale." },
    { t: "Pipe length, because Poisson normalises by exposure automatically.", why: "It does not. Pass log(length) as base_margin or keep length as a feature." },
    { t: "Days since last break, because Poisson ignores history.", why: "History features are as useful as before." },
    { t: "Material category, because Poisson cannot use categoricals.", why: "Objectives and categorical support are independent." },
  ],
  explain: "<p>Under squared error, “risk doubles for old long pipes” needs a product feature or deep trees. Under a log-link objective, an additive structure on the margin already means multiplicative effects. For exposure (pipe length, connection count), set <code>base_margin</code> to log(exposure) so the model predicts a rate.</p>",
});
XFE.quiz("m0-s-maxbin", {
  scenario: true,
  q: "A low-pressure alarm model on raw pressure scores AUC 0.81 with tree_method='hist'. With tree_method='exact' on a sample, it scores 0.86. Alarms fire within 0.3 psi of each zone's setpoint, and the 40 zones have setpoints from 35 to 90 psi. What is the best fix?",
  opts: [
    { t: "Add pressure − zone_setpoint. Its dense region is around 0 for every zone, so quantile bins concentrate exactly where alarms happen.", ok: true, why: "This fixes binning and also replaces 40 zone-specific thresholds with one split." },
    { t: "Apply log(pressure) so bins are finer at low pressure.", why: "Quantile bins depend on order. The log leaves every row in the same bin." },
    { t: "Switch permanently to exact.", why: "It works but is slow, and still needs 40 thresholds plus zone splits to express one rule." },
    { t: "Lower max_bin to reduce noise.", why: "Fewer bins make the resolution problem worse." },
  ],
  explain: "<p>The exact-vs-hist gap is a diagnostic: the signal lives at a finer resolution than the bins. Raising <code>max_bin</code> to 1024 is a valid quick test, but the deviation feature solves the resolution problem and the interaction problem together.</p>",
});
XFE.quiz("m0-s-missing", {
  scenario: true,
  q: "Training data for a flow model comes from a historian that never had gaps. In production, the live feed drops values about 5% of the time and they arrive as NaN. What happens at a split on flow?",
  opts: [
    { t: "The NaN rows follow a default direction that was never tested on real missing data, so their predictions are arbitrary.", ok: true, why: "Default directions are learned only from missing rows seen in training." },
    { t: "XGBoost raises an error at inference.", why: "NaN is the default missing value and is always accepted." },
    { t: "NaN rows are sent down both branches and averaged.", why: "XGBoost routes each row down one path." },
    { t: "The model imputes the training mean automatically.", why: "XGBoost never imputes." },
  ],
  explain: "<p>Train/serve mismatch in missingness is a quiet failure. Either reproduce realistic gaps in training (use the live feed's history, not the cleaned historian), add a data-quality feature such as <code>pct_readings_present_1h</code>, or impute explicitly in both places with the same logic. Then monitor the missing rate per feature.</p>",
});
XFE.quiz("m0-s-colsample", {
  scenario: true,
  q: "Your demand model has 12 near-duplicate temperature features (raw, 3 h mean, 6 h mean, degree-hours, …). Gain importance puts almost all weight on temp_3h. You set colsample_bynode = 0.3. What do you expect?",
  opts: [
    { t: "Accuracy barely changes, but importance spreads across the temperature features, because each node often lacks temp_3h and uses a substitute.", ok: true, why: "Column sampling forces correlated features to share splits." },
    { t: "Accuracy collapses because temp_3h is unavailable 70% of the time.", why: "A close substitute is nearly always available, so accuracy holds." },
    { t: "Importance concentrates even more on temp_3h.", why: "Sampling removes it from most nodes, so the opposite happens." },
    { t: "Nothing changes; colsample only applies to the first tree.", why: "bynode samples at every split of every tree." },
  ],
  explain: "<p>Correlated features do not hurt accuracy much, but they split importance in ways that change with sampling. If you need a clean explanation, prune near-duplicates (|r| &gt; 0.95) and keep the most interpretable one.</p>",
});

XFE.page({
  id: "m0-practice",
  module: "m0",
  title: "Practice: boosting internals",
  nav: "Practice",
  summary: "Five scenarios where the arithmetic of G, H, λ and γ decides what happens.",
  html: `
  <p>Each scenario describes something you might see in a real project. Pick the answer, then read why each option is right or wrong.</p>
  <div data-quiz="m0-s-gamma-scale"></div>
  <div data-quiz="m0-s-poisson"></div>
  <div data-quiz="m0-s-maxbin"></div>
  <div data-quiz="m0-s-missing"></div>
  <div data-quiz="m0-s-colsample"></div>
  `,
});
