/* Module 0: Boosting internals. Why features behave the way the rest of the course says. */
XFE.module({
  id: "m0",
  num: 0,
  title: "Boosting internals",
  short: "Boosting internals",
  blurb: "Starts with a plain-English walkthrough, then the exact arithmetic: gradients, Hessians, leaf weights and split gain, which decide what features a tree can use.",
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

/* ---------------- page 0: plain-English version ---------------- */
XFE.quiz("m0-q-plain-residual", {
  q: "After a few trees, the model predicts 30 ML/day for a day that actually used 34. What does the next tree try to learn for that day?",
  opts: [
    { t: "The missing +4: it looks for a question that groups this day with other days that were also under-predicted.", ok: true, why: "Each new tree is trained on what is still wrong. Days that need a push up get grouped together." },
    { t: "The full 34 ML/day, starting from scratch.", why: "Only the first guess starts from scratch. Every tree after that learns the leftover error." },
    { t: "Nothing. Once a day has been seen it is ignored.", why: "Every day is used by every tree. Days that are already right simply need no correction." },
    { t: "The average of all days again.", why: "That was the starting guess. Trees add corrections on top of it." },
  ],
  explain: "<p>This is the whole trick of boosting: keep a running prediction, look at what is still wrong, and add a small tree that fixes part of it.</p>",
});
XFE.quiz("m0-q-plain-feature", {
  q: "A tree can only ask questions like “is temperature below 20 °C?”. Which new column would help it most to predict when a pump is running harder than it should?",
  opts: [
    { t: "Pump flow divided by its rated capacity (how hard it is working, 0 to 1+).", ok: true, why: "Sorting by this column lines up the overworked pumps at the top, so one question (“above 0.9?”) can catch them across every pump size." },
    { t: "Pump flow in a different unit (L/s instead of m³/h).", why: "A unit change keeps the same order. The tree would ask the same questions with different numbers." },
    { t: "The log of pump flow.", why: "Same order as raw flow, so the same questions. Logs change nothing for a tree." },
    { t: "A random number, to add variety.", why: "Noise only gives the tree chances to fool itself." },
  ],
  explain: "<p>A big pump at 50% and a small pump at 100% might have the same raw flow. Raw flow cannot tell them apart; the ratio can. That is feature engineering in one example: give the tree a column whose <em>order</em> matches the thing you care about.</p>",
});

XFE.page({
  id: "m0-plain",
  module: "m0",
  title: "Boosting in plain English",
  nav: "Start here: plain English",
  summary: "What XGBoost actually does, explained with no formulas. Read this first; the next two pages give the exact maths behind each idea.",
  keywords: "plain english simple explanation intuition analogy residual what is boosting decision tree beginner",
  html: `
  <h2>The big picture in one paragraph</h2>
  <p>XGBoost makes a prediction by adding up the answers of many small decision trees. It builds them one at a time. The first guess is just the average. Then each new tree looks at what the model is <em>still getting wrong</em> and learns a small correction. After a few hundred corrections, the total is very accurate. That is all “gradient boosting” means: keep fixing the leftover mistakes, a little at a time.</p>

  <div class="callout tip"><span class="label">An analogy</span>
  <p>Think of estimating a home's water bill with a team of advisors who each speak in turn. The first says “bills average $60.” The second listens and says “add $25 if there's a pool.” The third says “subtract $10 if it's a condo.” Nobody tries to give the whole answer. Each one only corrects what the people before them got wrong. XGBoost is that team, and each advisor is a small tree.</p></div>

  <h2>What one tree is</h2>
  <p>A decision tree is a short chain of yes/no questions about the columns of one row. For example:</p>
  <div class="formula">Is temperature below 22 °C?<br>&nbsp;&nbsp;yes → Is it a weekend? &nbsp;yes → −3 &nbsp;|&nbsp; no → −1<br>&nbsp;&nbsp;no &nbsp;→ Is it a weekday morning? &nbsp;yes → +6 &nbsp;|&nbsp; no → +2</div>
  <p>Every row ends in one box at the bottom, called a <b>leaf</b>. The leaf holds a single number: the correction that tree adds for every row that lands there. XGBoost trees are usually shallow, 3 to 8 questions deep.</p>
  <p>Every question has the same shape: <b>“is this one column below some number?”</b> A tree cannot ask “is flow above what this pump normally does?” or “is inlet pressure higher than outlet pressure?”, because each of those compares two things. Remember that limit. It is the reason feature engineering exists.</p>

  <h2>Watch it learn, one tree at a time</h2>
  <p>Ten summer days. Each blue dot is a day: its afternoon temperature and how much water went to irrigation. The orange line is the model's prediction. Start with zero trees and add them one by one.</p>
  <div data-sim="rounds"></div>
  <p>Notice three things as you click:</p>
  <ul>
    <li><b>Every tree asks one question</b> and moves two groups of days up or down.</li>
    <li><b>The questions change.</b> Once the big cool-versus-hot gap is fixed, later trees go after smaller leftovers in other places.</li>
    <li><b>The learning rate controls patience.</b> At 1.0 each tree applies its full correction, and the error drops fast. At 0.1 each tree fixes only a tenth, so you need many more trees. On real data the slow, patient setting usually generalises better, because no single tree gets to over-react to noise.</li>
  </ul>
  <div data-quiz="m0-q-plain-residual"></div>

  <h2>How a tree picks its question</h2>
  <p>To pick a question, the tree tries every column and many cut-off values. For each one it splits the rows into two groups and asks: <em>“if I give each group its own correction, how much do the mistakes shrink?”</em> It keeps the question that shrinks them most. That score is called the <b>gain</b>.</p>
  <p>A question scores well when it separates rows the model is <b>under-predicting</b> from rows it is <b>over-predicting</b>. If both groups contain a mix of “too high” and “too low”, one correction per group cannot help much, and the gain is small.</p>
  <div class="callout key"><span class="label">The one idea to take away</span>
  <p>A column is useful to XGBoost when <b>sorting the rows by that column lines up the rows that need the same correction</b>. Feature engineering means creating columns that do this when the raw data does not. Examples: flow per connection instead of total flow, pressure minus the zone's setpoint instead of raw pressure, today's flow compared with the usual flow for this hour of the week.</p></div>
  <div data-quiz="m0-q-plain-feature"></div>

  <h2>Words you will meet on the next pages</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>Term</th><th>Plain meaning</th></tr></thead>
    <tbody>
      <tr><td><b>Residual</b></td><td>How far off the current prediction is for one row: actual minus predicted.</td></tr>
      <tr><td><b>Gradient (g)</b></td><td>For each row: which direction the prediction should move, and how strongly. For ordinary regression it is the residual with the sign flipped. Rows the model under-predicts have negative g.</td></tr>
      <tr><td><b>Hessian (h)</b></td><td>For each row: how much weight its vote gets when a leaf decides its correction. For ordinary regression every row counts equally (h = 1). For yes/no predictions, rows the model is already sure about count much less. <a href="#m0-gradhess">Full explanation with worked examples.</a></td></tr>
      <tr><td><b>G and H</b></td><td>The totals of g and h for all rows in a leaf. A leaf's correction is roughly “−G divided by H”: the average push its rows are asking for.</td></tr>
      <tr><td><b>Leaf weight (w)</b></td><td>The correction a leaf adds to every row that lands in it.</td></tr>
      <tr><td><b>Gain</b></td><td>How much a split shrinks the mistakes compared with not splitting. Bigger is better.</td></tr>
      <tr><td><b>Learning rate (eta)</b></td><td>The share of each tree's correction that is actually applied. Small values mean many small, careful steps.</td></tr>
      <tr><td><b>Objective</b></td><td>What “wrong” means: squared error for amounts, log-loss for yes/no events, Poisson for counts, and so on. It decides g and h.</td></tr>
      <tr><td><b>Regularisation</b></td><td>Brakes that stop the model from chasing noise, such as shrinking corrections or refusing tiny leaves.</td></tr>
      <tr><td><b>Bin</b></td><td>A bucket of similar values. To save time XGBoost sorts each column into at most 256 buckets and only cuts between buckets.</td></tr>
    </tbody></table></div>

  <h2>The brakes, in plain terms</h2>
  <p>Left alone, boosting keeps fixing smaller and smaller leftovers until it is memorising noise. These settings slow it down:</p>
  <ul>
    <li><b><code>eta</code> (learning rate):</b> take smaller steps, so no single tree over-reacts.</li>
    <li><b><code>max_depth</code>:</b> allow fewer questions per tree, so each tree stays simple.</li>
    <li><b><code>min_child_weight</code>:</b> refuse to make a leaf for a handful of rows. A rule learned from three rows is probably luck.</li>
    <li><b><code>lambda</code>:</b> shrink every correction a little, and shrink small groups the most.</li>
    <li><b><code>gamma</code>:</b> charge a fee for every new question. Only questions that help by more than the fee get asked.</li>
    <li><b><code>subsample</code> and <code>colsample_bytree</code>:</b> give each tree only part of the rows or columns, so a pattern has to show up again and again to be learned.</li>
    <li><b>Early stopping:</b> watch a validation set and stop adding trees when it stops improving.</li>
  </ul>

  <h2>Why this matters for features</h2>
  <p>Every rule in the rest of the course comes from these few facts:</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Fact about trees</th><th>So, for features…</th><th>Covered in</th></tr></thead>
    <tbody>
      <tr><td>Questions only ask “below this number?”</td><td>Rescaling or taking logs changes nothing. Ratios and differences change a lot.</td><td>Module 1</td></tr>
      <tr><td>Each question looks at one column</td><td>Comparisons between columns (a − b, a / b) must be built for the tree.</td><td>Modules 1–2</td></tr>
      <tr><td>Leaves hold fixed numbers learned from past data</td><td>The model cannot predict beyond what it saw. A growing trend needs to be turned into “how far from normal”.</td><td>Modules 1, 3</td></tr>
      <tr><td>Splits are chosen by what helps on the training rows</td><td>A column that secretly contains the answer (leakage) looks brilliant and fails in production.</td><td>Module 4</td></tr>
      <tr><td>More columns means more chances to find lucky splits</td><td>Fewer, better features usually beat hundreds of weak ones.</td><td>Module 5</td></tr>
    </tbody></table></div>
  <p>The next page, <a href="#m0-gradhess">Gradients and Hessians in depth</a>, works through the two numbers XGBoost computes for every row, by hand and with a simulator. The page after that gives the exact formulas for leaves and splits. You can read them now, or skip to <a href="#m1-order">Module 1</a> and come back when you want the detail.</p>
  `,
});

/* ---------------- page 0b: gradients and Hessians in depth ---------------- */
XFE.quiz("m0-q-gh-vote", {
  q: "Two failure rows (y = 1) land in the same leaf under binary:logistic. Row A has p = 0.5. Row B has p = 0.02. With λ = 0, what does the leaf do?",
  opts: [
    { t: "B asks for a much bigger step (about +50 log-odds vs +2 for A), but its vote is weighted by h ≈ 0.02 vs 0.25, so the leaf lands near +5.5, much closer to A's request.", ok: true, why: "G = −0.5 − 0.98 = −1.48 and H = 0.25 + 0.0196 = 0.27, so w = 1.48 / 0.27 ≈ 5.5. That is the h-weighted average of +2 and +50." },
    { t: "Both rows count equally, so the leaf is the plain average of their steps, about +25.", why: "That would be true with h = 1 for everyone (squared error). Under logistic loss each row's step is weighted by its h." },
    { t: "B dominates because its gradient is twice as large.", why: "B's gradient is larger, but its h is about 13 times smaller, and the leaf divides by the summed h." },
    { t: "B is ignored because its Hessian is below min_child_weight.", why: "min_child_weight applies to the summed H of a whole child, not to single rows. B still contributes to G and H." },
  ],
  explain: "<p>Read −G/H as a weighted vote. Each row asks for its own step −g/h, and its weight is h. Rows the model is unsure about (p near 0.5) carry the most weight. Confident rows carry little, even when they are confidently wrong.</p>",
});
XFE.quiz("m0-q-gh-why", {
  q: "Classic gradient boosting fits each tree to the gradients alone, then runs a line search to decide how far to step. Why does XGBoost not need that line search?",
  opts: [
    { t: "The Hessian gives the curvature, so the quadratic approximation has a known minimum. −G/(H + λ) is both the direction and the step length.", ok: true, why: "The gradient says which way. The curvature says how far before the slope runs out. Together they give the step in closed form." },
    { t: "XGBoost always uses a fixed step of 1 and relies on eta.", why: "eta scales the step, but the step itself is −G/(H + λ), which differs per leaf." },
    { t: "The Hessian is always 1, so the gradient is the step.", why: "That is only true for squared error." },
    { t: "Trees are deep enough that step size does not matter.", why: "Depth decides how rows are grouped, not how far each group moves." },
  ],
  explain: "<p>For squared error both methods give the same answer because the loss is already a parabola. For logistic, Poisson or Tweedie loss, the second-order step is per leaf and adapts to how curved the loss is for the rows in that leaf.</p>",
});
XFE.quiz("m0-s-gh-weight", {
  scenario: true,
  q: "You give one class of rows (main breaks on critical trunk mains) sample_weight = 3 in a reg:squarederror model. What changes inside XGBoost for those rows?",
  opts: [
    { t: "Their g and h are both multiplied by 3. Each row still asks for the same step (−3g / 3h = −g/h), but its vote in every leaf counts three times, and it counts as 3 toward min_child_weight.", ok: true, why: "Weights scale both statistics. The ratio is unchanged; the influence is not." },
    { t: "Their target is multiplied by 3.", why: "Weights never touch the label." },
    { t: "Only their gradient is multiplied by 3, so they ask for steps three times larger.", why: "XGBoost scales both g and h. The row's own requested step stays the same." },
    { t: "They are duplicated three times in the histogram, which changes the bin edges only.", why: "The effect is on G and H. With hist, the sketch also uses weights, but that is a side effect." },
  ],
  explain: "<p>A sample weight is exactly “this row's g and h count w times”. So for squared error, weight 3 behaves like three copies of the row. <code>scale_pos_weight</code> does the same for every positive row in a binary model.</p>",
});

XFE.page({
  id: "m0-gradhess",
  module: "m0",
  title: "Gradients and Hessians, in depth",
  nav: "Gradients and Hessians in depth",
  summary: "What the two numbers XGBoost computes for every row actually mean, worked by hand: the gradient is the slope of the loss, the Hessian is how fast that slope changes, and together they set each leaf's value and each row's weight.",
  keywords: "gradient hessian second derivative curvature slope newton step newton raphson taylor expansion bowl parabola p(1-p) weight vote cover min_child_weight max_delta_step sample_weight scale_pos_weight custom objective grad hess output_margin",
  html: `
  <h2>The problem these two numbers solve</h2>
  <p>A tree can only do one thing: put rows into leaves and give each leaf a number. To build one, XGBoost needs to know, for every row, <b>which way</b> its prediction should move and <b>how far</b>. For squared error that is easy: move by the residual. But XGBoost supports log-loss, Poisson, Tweedie, quantile and your own custom losses. It needs one recipe that works for all of them.</p>
  <p>The recipe is: for each row, look at how the loss behaves right around the current prediction, and summarise that with two numbers.</p>
  <div class="table-wrap"><table>
    <thead><tr><th></th><th>Maths</th><th>What it tells you</th><th>Everyday picture</th></tr></thead>
    <tbody>
      <tr><td><b>Gradient g</b></td><td>first derivative ∂L/∂ŷ</td><td>The slope of the loss at the current prediction. Its sign says which way is downhill; its size says how steep.</td><td>Which way the road tilts, and how much.</td></tr>
      <tr><td><b>Hessian h</b></td><td>second derivative ∂²L/∂ŷ²</td><td>How fast the slope changes as the prediction moves. Large h: a tight bowl, the bottom is close. Small h: a wide, flat bowl, the bottom is far away (or the row barely cares).</td><td>How sharply the road curves back up out of the dip.</td></tr>
    </tbody></table></div>
  <p>“Hessian” is just the name for the second derivative. (For a function of many variables it is a matrix; XGBoost only ever needs the diagonal entry for each row, so here it is one number per row.)</p>

  <div class="callout plain"><span class="label">In plain English</span><p>Imagine standing on a hillside in fog, trying to reach the bottom of a valley. The <b>gradient</b> is what your feet feel: which way the ground slopes and how steeply. But slope alone does not tell you how far to walk. The <b>Hessian</b> tells you how quickly the slope flattens out as you walk. If it flattens fast, the bottom is just ahead: take a short step. If it hardly changes, the bottom is far off: take a long one.</p></div>

  <h2>The gradient, by hand</h2>
  <p>Take squared error. XGBoost defines it with a ½ so the derivatives come out clean:</p>
  <div class="formula">L(ŷ) = ½ (ŷ − y)²&nbsp;&nbsp;&nbsp;⇒&nbsp;&nbsp;&nbsp;g = ŷ − y&nbsp;&nbsp;&nbsp;h = 1</div>
  <p>A day used y = 34 ML and the model currently predicts ŷ = 30.</p>
  <ul>
    <li>g = 30 − 34 = <b>−4</b>. Negative slope: the loss goes <em>down</em> if the prediction goes <em>up</em>. The size, 4, says the loss is falling fairly steeply here.</li>
    <li>If instead ŷ = 33.5, g = −0.5: still pointing up, but the ground is nearly flat. We are close.</li>
    <li>If ŷ = 37, g = +3: positive slope, so the prediction should move down.</li>
  </ul>
  <p>So the gradient is a signed “how wrong, and in which direction”. Note the sign convention: <b>g is negative when the model is under-predicting</b>. The correction is always in the direction of −g.</p>

  <h2>The Hessian, by hand: the slope of the slope</h2>
  <p>The easiest way to understand h is to compute it the slow way: move the prediction a little and see how much g changes.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>objective</th><th>prediction</th><th>g there</th><th>nudge prediction by</th><th>g after nudge</th><th>change in g ÷ nudge</th><th>so h ≈</th></tr></thead>
    <tbody>
      <tr><td>squared error, y = 34</td><td>ŷ = 30</td><td>−4</td><td>+1</td><td>−3</td><td>1 ÷ 1</td><td><b>1</b></td></tr>
      <tr><td>squared error, y = 34</td><td>ŷ = 10</td><td>−24</td><td>+1</td><td>−23</td><td>1 ÷ 1</td><td><b>1</b></td></tr>
      <tr><td>logistic, y = 1</td><td>m = 0 (p = 0.50)</td><td>−0.500</td><td>+0.1</td><td>−0.475</td><td>0.025 ÷ 0.1</td><td><b>0.25</b></td></tr>
      <tr><td>logistic, y = 1</td><td>m = −4 (p = 0.018)</td><td>−0.982</td><td>+0.1</td><td>−0.980</td><td>0.0019 ÷ 0.1</td><td><b>0.018</b></td></tr>
      <tr><td>Poisson, y = 3</td><td>m = 0 (μ = 1)</td><td>−2.00</td><td>+0.1</td><td>−1.89</td><td>0.105 ÷ 0.1</td><td><b>≈ 1</b> (= μ)</td></tr>
    </tbody></table></div>
  <p>Read the rows:</p>
  <ul>
    <li><b>Squared error:</b> every unit you move the prediction removes exactly one unit of gradient, wherever you are. The bowl has the same shape everywhere, so h = 1 for every row, always.</li>
    <li><b>Logistic at p = 0.5:</b> the gradient responds quickly to moving the margin. The loss curve bends sharply here: the model is unsure, and a small push changes the probability a lot.</li>
    <li><b>Logistic at p = 0.018 with y = 1:</b> the model is confidently wrong. The gradient is large (−0.98) but barely changes when you nudge the margin: the loss is almost a straight line here. h is tiny. The bowl is extremely wide, so the bottom is very far away.</li>
  </ul>
  <p>Logistic h = p(1 − p) has a second meaning worth remembering: it is the <b>variance of a yes/no outcome</b> with probability p. It is largest at p = 0.5 (most uncertain) and goes to zero as p approaches 0 or 1 (certain). So for classification, h measures <b>how uncertain the model still is about that row</b>.</p>

  <div class="callout plain"><span class="label">In plain English</span><p>g says “how wrong, and which way”. h says “how much will the error respond if I move this prediction”. For amounts (squared error) every row responds the same, so h = 1. For yes/no predictions, rows near 50/50 respond a lot (high h), and rows the model is already sure about respond very little (low h).</p></div>

  <h2>Putting them together: the bowl and the step</h2>
  <p>With g and h, XGBoost replaces the real loss curve near the current prediction with a parabola, a bowl:</p>
  <div class="formula">L(ŷ + w) ≈ L(ŷ) + g·w + ½ h·w²&nbsp;&nbsp;&nbsp;<span class="lbl">a second-order Taylor approximation; w is the correction</span></div>
  <p>The tangent line L(ŷ) + g·w uses only the slope. It says “go downhill” but never says when to stop: a straight line has no bottom. Adding the ½ h·w² term bends the line into a bowl, and a bowl has a bottom. Setting its derivative to zero, g + h·w = 0, gives</p>
  <div class="formula">w* = − <span class="frac"><span>g</span><span>h</span></span>&nbsp;&nbsp;&nbsp;<span class="lbl">this is Newton's method: step = slope ÷ curvature</span></div>
  <p>That is the whole reason the Hessian exists in XGBoost: <b>it turns a direction into a distance</b>. Steep slope and gentle curvature mean a long step. Gentle slope and sharp curvature mean a short one. Regularisation adds λ to the curvature, making the bowl wider than the real loss, so every step is a bit shorter: w* = −g/(h + λ).</p>
  <p>Try it. The blue curve is one row's true loss; the orange dashed bowl is what XGBoost builds from g and h at the black dot; the arrow is the step to the bowl's bottom. Press <b>Take the step</b> a few times to watch Newton's method converge.</p>
  <div data-sim="curvature"></div>
  <p>Things to try:</p>
  <ul>
    <li><b>Squared error:</b> the bowl matches the curve exactly. One step lands on the answer from anywhere. That is why “fit the residual” and “fit −g/h” are the same thing for regression.</li>
    <li><b>Logistic, y = 1, prediction near −5:</b> the model is confidently wrong. h is tiny, the bowl is very wide, and the step runs off the chart. Now raise λ to 1: the step shrinks to something sane. This is why λ, <code>max_delta_step</code> and the learning rate matter so much for rare-event models.</li>
    <li><b>Logistic, y = 0, prediction near −5:</b> confidently right. g ≈ 0 and h ≈ 0: this row barely has an opinion.</li>
    <li><b>Poisson:</b> slide the prediction right. h = μ grows, the bowl narrows, and steps on the log scale get shorter. Big counts are already well pinned down.</li>
  </ul>

  <h2>Four logistic rows, worked through</h2>
  <p>A pump-failure model, <code>binary:logistic</code>. Here are four rows and the numbers XGBoost computes for the next tree. m is the margin (log-odds), p = σ(m).</p>
  <div class="table-wrap"><table>
    <thead><tr><th>row</th><th>y</th><th>m</th><th>p</th><th>g = p − y</th><th>h = p(1 − p)</th><th>own step −g/h</th><th>reading</th></tr></thead>
    <tbody>
      <tr><td>A</td><td>1</td><td>0</td><td>0.500</td><td>−0.500</td><td>0.250</td><td>+2.0</td><td>Unsure and wrong-ish. Wants a moderate push up.</td></tr>
      <tr><td>B</td><td>0</td><td>0</td><td>0.500</td><td>+0.500</td><td>0.250</td><td>−2.0</td><td>Unsure. Wants a moderate push down.</td></tr>
      <tr><td>C</td><td>1</td><td>−3</td><td>0.047</td><td>−0.953</td><td>0.045</td><td>+21.1</td><td>Confidently wrong. Wants a huge push up.</td></tr>
      <tr><td>D</td><td>0</td><td>−3</td><td>0.047</td><td>+0.047</td><td>0.045</td><td>−1.0</td><td>Confidently right. Barely cares.</td></tr>
    </tbody></table></div>
  <p>Notice that g alone cannot rank how much a row matters. C has the largest |g|, but its h is a fifth of A's. And D's g is tiny not because D is unimportant in general, but because the model already has it right.</p>

  <h2>From rows to a leaf: the Hessian is each row's vote</h2>
  <p>Suppose all four rows land in the same leaf. A leaf gives one correction to all of them, so XGBoost adds up their bowls and finds the bottom of the sum:</p>
  <div class="formula">w* = − <span class="frac"><span>Σ g<sub>i</sub></span><span>Σ h<sub>i</sub> + λ</span></span> = − <span class="frac"><span>G</span><span>H + λ</span></span></div>
  <p>Here G = −0.500 + 0.500 − 0.953 + 0.047 = <b>−0.905</b> and H = 0.250 + 0.250 + 0.045 + 0.045 = <b>0.590</b>.</p>
  <ul>
    <li>With λ = 0: w* = 0.905 / 0.590 = <b>+1.53</b> log-odds.</li>
    <li>With λ = 1 (the default): w* = 0.905 / 1.590 = <b>+0.57</b>. λ = 1 is larger than the leaf's whole H, so it more than halves the step.</li>
  </ul>
  <p>Now the key identity. Because g<sub>i</sub> = h<sub>i</sub> × (g<sub>i</sub>/h<sub>i</sub>), the leaf value with λ = 0 can be rewritten as</p>
  <div class="formula">−G / H = Σ h<sub>i</sub> · (−g<sub>i</sub>/h<sub>i</sub>) ÷ Σ h<sub>i</sub>&nbsp;&nbsp;&nbsp;<span class="lbl">an h-weighted average of each row's own step</span></div>
  <p>Check it: (0.25 × 2.0 + 0.25 × −2.0 + 0.045 × 21.1 + 0.045 × −1.0) ÷ 0.59 = 0.905 ÷ 0.59 = 1.53. ✓</p>
  <div class="callout key"><span class="label">The one-sentence answer</span>
  <p><b>Each row asks for its own step, −g/h. The Hessian is how much that request counts when a leaf averages them.</b> C asked for +21, but with a weight of 0.045 it only pulled the leaf from 0 up to 1.5. Under squared error every h = 1, so the leaf is a plain average of residuals. Under any other loss, the Hessian decides whose voice is loudest.</p></div>
  <p>One more thing about this leaf: its H is 0.59. With the default <code>min_child_weight</code> = 1, <b>XGBoost would refuse to create it</b>. Four rows are not enough “Hessian mass” under logistic loss. That is the same mechanism as the rare-event quiz on the next page: confident rows bring so little h that you may need hundreds of them to fill a leaf.</p>
  <div data-quiz="m0-q-gh-vote"></div>

  <h2>Everywhere else the Hessian shows up</h2>
  <p>Once you see h as “how much this row counts”, many XGBoost settings make more sense.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Where</th><th>What it does with h</th><th>Practical consequence</th></tr></thead>
    <tbody>
      <tr><td><code>min_child_weight</code></td><td>Each child must have Σh ≥ the setting.</td><td>For squared error, a minimum row count. For logistic, a minimum amount of <em>uncertainty</em>: confident rows barely count. For Poisson, roughly a minimum expected count.</td></tr>
      <tr><td>Split gain</td><td>Each side scores G²/(H + λ).</td><td>A group of rows that agree on direction (large |G|) scores highest when H is small relative to G, i.e. when the rows are both wrong and responsive.</td></tr>
      <tr><td><code>cover</code> importance, tree dumps</td><td>Cover is the Σh of rows reaching a split.</td><td>Under logistic loss, “cover” is not a row count. A split with high cover is one that many <em>uncertain</em> rows pass through.</td></tr>
      <tr><td><code>sample_weight</code>, <code>scale_pos_weight</code></td><td>Multiply both g and h by the weight.</td><td>The row's own step −g/h is unchanged, but its vote and its contribution to <code>min_child_weight</code> scale up.</td></tr>
      <tr><td><code>max_delta_step</code></td><td>Caps |w| per leaf.</td><td>Exists for the case above: when H is tiny, −G/H explodes. Values of 1 to 10 help very imbalanced logistic models.</td></tr>
      <tr><td><code>tree_method="approx"</code></td><td>Builds quantile bins with rows weighted by h.</td><td>Puts more candidate thresholds where the model is still uncertain.</td></tr>
    </tbody></table></div>

  <h2>What H means for each objective</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>objective</th><th>h per row</th><th>H in a leaf is roughly…</th><th>so <code>min_child_weight</code> = 5 means…</th></tr></thead>
    <tbody>
      <tr><td><code>reg:squarederror</code></td><td>1</td><td>the number of rows</td><td>at least 5 rows per leaf</td></tr>
      <tr><td><code>binary:logistic</code></td><td>p(1 − p), at most 0.25</td><td>the summed uncertainty of the rows</td><td>at least 20 rows at p = 0.5, or about 500 rows at p = 0.01</td></tr>
      <tr><td><code>count:poisson</code></td><td>μ (× e<sup>0.7</sup> by default)</td><td>the expected count in the leaf</td><td>enough rows to expect a few events</td></tr>
      <tr><td><code>reg:gamma</code></td><td>y/μ</td><td>near the row count once μ fits y well</td><td>about 5 well-fitted rows</td></tr>
      <tr><td><code>reg:pseudohubererror</code></td><td>(1 + (r/δ)²)<sup>−3/2</sup></td><td>the count of rows with small residuals</td><td>outlier rows add almost nothing</td></tr>
    </tbody></table></div>

  <h2>Why second order beats gradient only</h2>
  <p>Friedman's original gradient boosting chooses each tree's splits by fitting −g alone, as if every row had h = 1, and then runs a separate line search (or one Newton step per leaf) to decide how far each leaf should move. XGBoost uses g and h from the start, which gives three advantages:</p>
  <ul>
    <li><b>The step length comes for free.</b> −G/(H + λ) is already the distance to the bottom of the bowl. No separate search.</li>
    <li><b>The split score and the leaf value come from the same formula.</b> Gain is computed from the very bowls the leaves will minimise, so the split that looks best is the split whose leaves really reduce the approximated loss the most.</li>
    <li><b>Rows are automatically weighted by how responsive they are.</b> Confident rows stop dominating once they are right, without any special handling.</li>
  </ul>
  <p>For squared error the two methods coincide, because the loss is already a perfect parabola. The difference shows up for logistic, Poisson, Tweedie and custom losses.</p>
  <div data-quiz="m0-q-gh-why"></div>

  <h2>When the Hessian misbehaves</h2>
  <ul>
    <li><b>Tiny h:</b> confidently wrong logistic rows, Poisson rows with μ near zero, pseudo-Huber rows with huge residuals. Their own step −g/h is enormous. Inside a leaf they are outvoted, but a leaf made mostly of such rows can produce a huge weight. Guards: λ, <code>min_child_weight</code>, <code>max_delta_step</code>, a small <code>eta</code>.</li>
    <li><b>Zero h:</b> absolute error has a slope of ±1 and no curvature at all (its true Hessian is zero almost everywhere). For <code>reg:absoluteerror</code> and <code>reg:quantileerror</code>, XGBoost grows the tree with a stand-in Hessian and then resets each leaf's value from the residuals of its rows (the median or the quantile). The second-order trick is partly bypassed.</li>
    <li><b>Negative h:</b> a non-convex custom loss can have negative curvature, which turns the bowl upside down and makes −g/h step <em>uphill</em>. In a custom objective, keep h positive: clip it to a small floor such as 1e-6.</li>
  </ul>

  <h2>See g and h in your own model</h2>
  <p>XGBoost never looks at your loss function directly. Each round it only receives two arrays, g and h. You can compute them yourself from the margin to see which rows are driving the next tree, and you can supply them yourself as a custom objective.</p>
  ${XFE.code({
    polars: `
import numpy as np
import polars as pl
import xgboost as xgb

# df: one row per pump-hour, feature columns plus a 0/1 target "failed"
X = df.select(feature_cols).to_numpy()
y = df["failed"].to_numpy()
dtrain = xgb.DMatrix(X, label=y, feature_names=feature_cols)

bst = xgb.train({"objective": "binary:logistic", "eta": 0.1, "max_depth": 4},
                dtrain, num_boost_round=200)

# The margin is the raw tree sum (log-odds) before the sigmoid.
# iteration_range=(0, k) shows what tree k+1 was built from.
margin = bst.predict(dtrain, output_margin=True, iteration_range=(0, 50))

gh = (
    df.with_columns(m=pl.Series(margin))
    .with_columns(p=1 / (1 + (-pl.col("m")).exp()))
    .with_columns(
        g=pl.col("p") - pl.col("failed"),          # slope
        h=pl.col("p") * (1 - pl.col("p")),         # curvature = this row's vote
    )
    .with_columns(own_step=-pl.col("g") / pl.col("h"))
)

# Who carries the weight in the next tree?
print(
    gh.group_by("failed").agg(
        rows=pl.len(),
        mean_p=pl.col("p").mean(),
        G=pl.col("g").sum(),
        H=pl.col("h").sum(),   # compare with min_child_weight
    )
)

# The same loss, written as a custom objective: XGBoost only needs g and h.
def logistic_obj(predt: np.ndarray, dtrain: xgb.DMatrix):
    y = dtrain.get_label()
    p = 1.0 / (1.0 + np.exp(-predt))       # predt is the margin
    grad = p - y
    hess = np.maximum(p * (1.0 - p), 1e-6)  # keep h > 0
    return grad, hess

# base_score=0.0 starts every row at margin 0 (p = 0.5).
# predict() on this booster returns margins: apply the sigmoid yourself.
bst_custom = xgb.train({"eta": 0.1, "max_depth": 4, "base_score": 0.0},
                       dtrain, num_boost_round=200, obj=logistic_obj)
`,
  }, "Computing g and h from the margin, and supplying them as a custom objective.")}
  <p>Typical finding on an imbalanced failure dataset: the thousands of confident “no failure” rows have a combined H smaller than a few dozen uncertain rows. That is the Hessian telling you where the model is still learning.</p>
  <div data-quiz="m0-s-gh-weight"></div>

  <div class="callout plain"><span class="label">Summary</span><p><b>g</b> is the slope of the loss: which way to move the prediction and how urgently. <b>h</b> is the curvature: how quickly the slope runs out, which sets how far to move. One row's ideal step is −g/h. A leaf takes a weighted average of those steps, and the weights are the h values, plus λ as a brake. Everything on the next page is built from these sums: G, H, −G/(H + λ) and the gain.</p></div>
  `,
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

  <div class="callout plain"><span class="label">In plain English</span><p>The prediction is a starting number plus a correction from every tree. Each correction is shrunk by the learning rate so no single tree has too much say. For yes/no problems the trees add up “log-odds”, a score that is turned into a probability at the end.</p></div>

  <h2>The second-order objective</h2>
  <p>XGBoost approximates the loss around the current prediction with a second-order Taylor expansion. For every row it computes a gradient g<sub>i</sub> and a Hessian h<sub>i</sub> of the loss with respect to the current margin. A tree with T leaves and leaf weights w<sub>j</sub> then has the objective</p>
  <div class="formula">Obj ≈ Σ<sub>j</sub> [ G<sub>j</sub> w<sub>j</sub> + ½ (H<sub>j</sub> + λ) w<sub>j</sub>² ] + γ·T + α·Σ|w<sub>j</sub>|<br><span class="lbl">G<sub>j</sub> = Σ g<sub>i</sub> and H<sub>j</sub> = Σ h<sub>i</sub> over the rows in leaf j</span></div>

  <p class="sim-note">Unsure what a Hessian is, or why it matters? <a href="#m0-gradhess">Gradients and Hessians in depth</a> works through it by hand, with a simulator.</p>

  <div class="callout plain"><span class="label">In plain English</span><p>For every row, XGBoost works out two numbers. <b>g</b> says which way the prediction should move and how hard (for plain regression, it is just the error with the sign flipped). <b>h</b> says how much that row's opinion should count. Adding these up per leaf gives <b>G</b> and <b>H</b>. The formula is a scorecard: it rewards leaves whose rows agree on a direction, and charges a fee (γ) for every extra leaf.</p></div>
  <p>Each leaf is a one-dimensional quadratic in w<sub>j</sub>, so the best value has a closed form.</p>
  <div class="formula">w<sub>j</sub>* = − <span class="frac"><span>G<sub>j</sub></span><span>H<sub>j</sub> + λ</span></span>&nbsp;&nbsp;&nbsp;Obj* = − ½ Σ<sub>j</sub> <span class="frac"><span>G<sub>j</sub>²</span><span>H<sub>j</sub> + λ</span></span> + γ·T</div>
  <p>With L1 (<code>alpha</code> &gt; 0) the numerator is soft-thresholded: G is shrunk toward 0 by α before dividing, so small leaves can be set exactly to zero.</p>

  <div class="callout plain"><span class="label">In plain English</span><p><b>A leaf's correction is the average push its rows are asking for, shrunk a little.</b> With squared error, −G/H is exactly the average residual of the rows in the leaf. Adding λ to the bottom makes the correction smaller, and it matters most when a leaf holds only a few rows. So a leaf built from 3 rows gets cut back hard, while a leaf built from 3,000 barely changes.</p></div>

  <h3>Gain of a split</h3>
  <p>Splitting a node into left and right replaces one leaf's score with two. The improvement is the split gain:</p>
  <div class="formula">Gain = [ <span class="frac"><span>G<sub>L</sub>²</span><span>H<sub>L</sub> + λ</span></span> + <span class="frac"><span>G<sub>R</sub>²</span><span>H<sub>R</sub> + λ</span></span> − <span class="frac"><span>(G<sub>L</sub> + G<sub>R</sub>)²</span><span>H<sub>L</sub> + H<sub>R</sub> + λ</span></span> ]</div>
  <p>The tree takes the split with the largest gain across every feature and every candidate threshold, and only if that gain is positive, at least γ (<code>gamma</code>, alias <code>min_split_loss</code>), and both children satisfy H ≥ <code>min_child_weight</code>.</p>
  <p class="sim-note">This is the gain as XGBoost's code computes and reports it (also what <code>gain</code> importance averages). The XGBoost paper writes ½ [ … ] − γ; the library drops the ½, so γ is compared with the full bracket, which is twice the paper's gain.</p>

  <div class="callout plain"><span class="label">In plain English</span><p>Gain answers: <b>“how much better are two separate corrections than one shared correction?”</b> If the left group all wants to go up and the right group all wants to go down, two corrections help a lot, so the gain is high. If both groups are a mix, splitting barely helps. γ is a fee per split, and <code>min_child_weight</code> refuses splits that leave a group too small to trust. Try it below: click the bars to see which cut-off separates the low points from the high ones best.</p></div>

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

  <div class="callout plain"><span class="label">In plain English</span><p>The objective is your definition of “wrong”. Squared error treats every unit of miss the same. Logistic (yes/no) cares about probabilities, and rows the model is already confident about barely count. Poisson and gamma care about <em>percentage</em> misses. Because the definition of wrong changes, the same column can be very useful under one objective and less useful under another.</p></div>

  <p class="sim-note">New to link functions? <a href="#m0-links">Links, Poisson and units</a> explains log links, what a Poisson leaf value means, and why target units change split gain, in plain English.</p>

  <div data-quiz="m0-q-logistic-mcw"></div>

  <h2>Regularisation knobs and what they do to features</h2>
  <p>Every knob below changes which features survive. Most of them matter more as the feature count grows.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>parameter</th><th>mechanism</th><th>effect on feature use</th></tr></thead>
    <tbody>
      <tr><td><code>eta</code></td><td>Scales every tree's output.</td><td>Smaller steps spread credit across more trees and more features. Pair with early stopping.</td></tr>
      <tr><td><code>lambda</code> (L2)</td><td>Adds λ to H in every leaf.</td><td>Shrinks leaves built from few rows, so chance splits on noise features earn less gain.</td></tr>
      <tr><td><code>alpha</code> (L1)</td><td>Soft-thresholds G.</td><td>Zeroes out weak leaves. Useful with many sparse or near-useless columns.</td></tr>
      <tr><td><code>gamma</code></td><td>A split is kept only if its gain is at least γ.</td><td>Prunes splits that only fit noise. Set it relative to typical gains, which depend on the target's scale.</td></tr>
      <tr><td><code>min_child_weight</code></td><td>Requires Σh ≥ value in each child.</td><td>Stops splits on rare categories and extreme values. Counts Hessian, so its meaning changes with the objective.</td></tr>
      <tr><td><code>max_depth</code></td><td>Limits path length.</td><td>Caps how many features can interact along one path (see Module 1).</td></tr>
      <tr><td><code>subsample</code></td><td>Each tree sees a random share of rows.</td><td>A noise feature must look good on many different samples to keep getting picked.</td></tr>
      <tr><td><code>colsample_bytree</code>, <code>_bylevel</code>, <code>_bynode</code></td><td>Each tree, level or node sees a random subset of columns.</td><td>Forces correlated features to share the work, and limits how often one leaky or dominant feature is available.</td></tr>
    </tbody></table></div>

  <div class="callout plain"><span class="label">In plain English</span><p>These are brakes. Without them, boosting keeps fitting smaller and smaller leftovers until it is fitting noise. Smaller steps (<code>eta</code>), shrunk corrections (<code>lambda</code>), a fee per split (<code>gamma</code>), a minimum leaf size (<code>min_child_weight</code>) and random subsets of rows and columns all make it harder for a fluke to be learned. The more columns you add, the more flukes there are to find, so the brakes matter more.</p></div>
  <details class="deeper"><summary>Go deeper: why many weak features hurt small datasets</summary>
  <p>With k candidate features and n rows, the best gain found at a node is the maximum of roughly k × (number of thresholds) noisy estimates. The expected maximum of noise grows with the number of candidates. With 500 rolling-window features on 2,000 rows, some pure-noise feature will often beat the real signal at deeper nodes. λ, <code>min_child_weight</code>, <code>colsample_*</code> and early stopping all reduce this, but the cleanest fix is fewer, better features, which Module 5 covers.</p>
  </details>
  `,
});

/* ---------------- page 1b: link functions, Poisson and units ---------------- */
XFE.quiz("m0-q-link-double", {
  q: "A count:poisson model of monthly main breaks has one leaf with value +0.69 (log scale, after eta). Zone A is currently predicted at 4 breaks a month and zone B at 40. Both land in this leaf. What happens to their predictions?",
  opts: [
    { t: "Both double: A goes to about 8 and B to about 80.", ok: true, why: "e^0.69 ≈ 2. On a log link a leaf value multiplies, so every row in the leaf moves by the same percentage." },
    { t: "Both go up by 0.69 breaks: A to 4.69, B to 40.69.", why: "That is what an identity link (squared error) would do. Poisson adds on the log scale, not the count scale." },
    { t: "A goes up by 69% and B barely moves, because large counts are already pinned down.", why: "The percentage change is the same for every row in a leaf. What differs is the change in breaks: +4 for A, +40 for B." },
    { t: "It depends on max_delta_step, which caps the change in breaks.", why: "max_delta_step caps the leaf value on the log scale when the tree is built. Once the leaf is +0.69, the effect is ×2 for everyone." },
  ],
  explain: "<p>Read a log-link leaf value as a multiplier: e<sup>w</sup>. Handy values: +0.1 ≈ +10%, +0.41 ≈ +50%, +0.69 = ×2, −0.69 = ÷2. SHAP values from these models are on the same log scale, so the same reading applies to them.</p>",
});
XFE.quiz("m0-q-link-leaf", {
  q: "Three zones land in one count:poisson leaf. They are currently predicted at 2, 3 and 5 breaks (10 in total) and actually had 4, 4 and 7 (15 in total). Ignoring λ and max_delta_step, what leaf value does −G/H give, and what does it mean?",
  opts: [
    { t: "+0.5 on the log scale: the leaf says these zones are about 50% under-predicted, so it scales all three up.", ok: true, why: "G = Σ(μ − y) = 10 − 15 = −5 and H = Σμ = 10, so −G/H = 5/10 = 0.5. That is (actual − expected) ÷ expected for the leaf as a whole." },
    { t: "+5: the leaf adds the 5 missing breaks.", why: "5 is the missing count, but Poisson divides it by the expected total (H = 10), and the result is on the log scale." },
    { t: "+1.67: it adds the average missing count per zone.", why: "That is the squared-error answer (average residual) and it would be in breaks, not log units." },
    { t: "log(15) = 2.71, the log of the actual total.", why: "The leaf is a correction on top of the current prediction, not a fresh prediction." },
  ],
  explain: "<p>For Poisson, −G/H = (actual total − expected total) ÷ expected total: the leaf's percentage miss. The exact best log-scale value is log(15/10) = 0.405; the Newton step 0.5 overshoots a little and later trees tidy up. XGBoost's built-in <code>count:poisson</code> multiplies H by e<sup>0.7</sup> ≈ 2 by default (<code>max_delta_step</code> = 0.7), so it would actually take about +0.25 here: a deliberately cautious half step.</p>",
});
XFE.quiz("m0-q-link-units", {
  q: "You tuned gamma = 2 on a reg:gamma model of daily zone demand in m³. You now train the same model on demand in ML/day (every target divided by 1,000). Does gamma need retuning?",
  opts: [
    { t: "No. Under reg:gamma, g = 1 − y/μ and h = y/μ are ratios, so they are identical in any units and so is every split gain.", ok: true, why: "Divide y and μ by 1,000 and y/μ does not change. The log link soaks up the unit change into the base score." },
    { t: "Yes: divide it by 10⁶, because gains scale with the square of the units.", why: "That rule is for squared error, where g is a residual in target units and h is 1." },
    { t: "Yes: divide it by 1,000, because gains scale with the units.", why: "That is the Poisson rule (G and H both scale with y). Gamma's statistics are unit-free." },
    { t: "No, because gamma is always measured in rows.", why: "gamma is compared with gain, which is in loss units. It just happens that gamma-objective gains have no units." },
  ],
  explain: "<p>How much gain moves when you change the target's units depends on the objective: squared error ∝ y², Poisson ∝ y, Tweedie ∝ y<sup>2−ρ</sup>, gamma not at all. Gains still grow with the number of rows under every objective, so a gamma tuned on one year of data is relatively weaker on five.</p>",
});

XFE.page({
  id: "m0-links",
  module: "m0",
  title: "Link functions, Poisson and units, in plain English",
  nav: "Links, Poisson and units",
  summary: "Why a Poisson model's trees add up “log counts”, what a leaf value of +0.4 really does to a prediction, how Poisson decides what counts as wrong, and why changing the target's units can quietly break gamma.",
  keywords: "link function log link logit identity inverse link margin log scale multiplicative poisson count gamma tweedie exposure offset base_margin rate units scale gamma min_split_loss gain scales square target units output_margin shap log scale",
  html: `
  <p>The previous pages say things like “Poisson uses a log link” and “gains scale with the square of the target's units”. This page explains both slowly, with small numbers you can check by hand. No calculus is needed.</p>

  <h2>1. Trees live on their own scale</h2>
  <p>Every XGBoost model, whatever the objective, does the same thing inside: it adds up leaf values. The first tree gives +0.3, the next −0.1, the next +0.05, and so on. That running total is called the <b>margin</b>, or the <b>tree scale</b>.</p>
  <p>The trouble is that the thing you want to predict often has rules that a plain sum would break:</p>
  <ul>
    <li>A <b>count</b> of main breaks can never be negative. Adding up trees could easily give −2.</li>
    <li>A <b>probability</b> of pump failure must stay between 0 and 1. A sum could give 1.4.</li>
    <li>A <b>demand</b> in ML/day can be any reasonable number, so a plain sum is fine.</li>
  </ul>
  <p>So the objective comes with a translator that turns the tree total into a legal answer. That translator is the <b>link function</b>. (Strictly, the link goes from answer to tree scale and its inverse goes back. In everyday use people say “link” for the pair.)</p>
  <div class="table-wrap"><table>
    <thead><tr><th>link</th><th>objectives</th><th>tree total m → answer</th><th>answer → tree total</th><th>what adding to m does</th></tr></thead>
    <tbody>
      <tr><td><b>identity</b></td><td><code>reg:squarederror</code>, <code>reg:pseudohubererror</code>, <code>reg:absoluteerror</code>, quantile</td><td>answer = m</td><td>m = answer</td><td>adds the same <b>amount</b> to everyone</td></tr>
      <tr><td><b>log</b></td><td><code>count:poisson</code>, <code>reg:gamma</code>, <code>reg:tweedie</code></td><td>answer = e<sup>m</sup></td><td>m = log(answer)</td><td>multiplies everyone by the same <b>factor</b></td></tr>
      <tr><td><b>logit</b></td><td><code>binary:logistic</code></td><td>p = 1 / (1 + e<sup>−m</sup>)</td><td>m = log(p / (1 − p))</td><td>big moves near 50/50, tiny moves near 0 or 1</td></tr>
    </tbody></table></div>
  <div class="callout tip"><span class="label">An analogy</span>
  <p>Think of the trees as keeping score in a private currency. With an identity link the currency is dollars: +3 means +$3. With a log link the currency is “percent changes”: +0.1 means “about 10% more”, whatever the starting amount. The link is the exchange rate that turns the private score back into breaks, litres or probabilities at the end.</p></div>

  <h2>2. The log link: adding on the inside means multiplying on the outside</h2>
  <p>This is the single most useful fact about log links. Because e<sup>a + b</sup> = e<sup>a</sup> × e<sup>b</sup>, adding leaf values on the tree scale <b>multiplies</b> the prediction on the count scale.</p>
  <p>Example: a Poisson model of monthly main breaks in a zone. Start from a base of 2 breaks a month (tree scale log 2 = 0.69).</p>
  <div class="table-wrap"><table>
    <thead><tr><th>step</th><th>leaf value added</th><th>tree total m</th><th>multiplier e<sup>leaf</sup></th><th>predicted breaks e<sup>m</sup></th></tr></thead>
    <tbody>
      <tr><td>base</td><td></td><td>0.69</td><td></td><td>2.0</td></tr>
      <tr><td>tree 1: pipes over 60 years old</td><td>+0.40</td><td>1.09</td><td>× 1.49</td><td>3.0</td></tr>
      <tr><td>tree 2: January</td><td>+0.70</td><td>1.79</td><td>× 2.01</td><td><b>6.0</b></td></tr>
    </tbody></table></div>
  <p>Old pipes add about 50%. January about doubles. Old pipes in January: 2 × 1.49 × 2.01 = 6. Neither tree had to know about the other. The model got an <b>interaction for free</b>: in breaks, the January effect is bigger for old pipes (+3) than it would be for new ones (+2), even though no tree split on both. That is why the Practice page says a product feature like age × length is less necessary under Poisson.</p>
  <p>Leaf values to keep in your head:</p>
  <div class="table-wrap"><table>
    <thead><tr><th>leaf value on the log scale</th><th>−0.69</th><th>−0.1</th><th>0</th><th>+0.1</th><th>+0.41</th><th>+0.69</th><th>+1.1</th><th>+2.3</th></tr></thead>
    <tbody><tr><td>effect on the prediction</td><td>÷ 2</td><td>−10%</td><td>none</td><td>+10%</td><td>+50%</td><td>× 2</td><td>× 3</td><td>× 10</td></tr></tbody></table></div>
  <p>Below, the same leaf value is added to three rows that start in different places. Switch the link and move the slider.</p>
  <div data-sim="linkscale"></div>
  <div class="callout key"><span class="label">The one idea to take away</span>
  <p><b>Identity link: a leaf moves every row by the same amount. Log link: a leaf moves every row by the same percentage.</b> A leaf of +0.4 adds 0.5 breaks to a zone expecting 1, and 6 breaks to a zone expecting 12. Same leaf, same 49%.</p></div>
  <div data-quiz="m0-q-link-double"></div>

  <h2>3. What Poisson thinks “wrong” means</h2>
  <p>The link decides how leaf values turn into answers. The objective's loss decides what counts as a big mistake. For Poisson the idea is simple: <b>with counts, the noise grows with the average.</b> A zone that averages 1 break a month might see 0 or 3. A zone that averages 100 might see 85 or 115. So missing by 3 is a huge miss for the quiet zone and a perfectly normal one for the busy zone.</p>
  <p>Poisson's g and h (on the tree scale, with μ the current predicted count) are:</p>
  <div class="formula">g = μ − y&nbsp;&nbsp;&nbsp;&nbsp;h = μ&nbsp;&nbsp;&nbsp;&nbsp;so each row's own step −g/h = (y − μ) / μ</div>
  <p>That last fraction is just <b>the percentage miss</b>. Here are three zones that are each under-predicted by 30%:</p>
  <div class="table-wrap"><table>
    <thead><tr><th>zone</th><th>predicted μ</th><th>actual y</th><th>miss in breaks</th><th>g = μ − y</th><th>h = μ</th><th>own step −g/h</th></tr></thead>
    <tbody>
      <tr><td>quiet</td><td>1</td><td>1.3</td><td>0.3</td><td>−0.3</td><td>1</td><td>+0.3</td></tr>
      <tr><td>medium</td><td>10</td><td>13</td><td>3</td><td>−3</td><td>10</td><td>+0.3</td></tr>
      <tr><td>busy</td><td>100</td><td>130</td><td>30</td><td>−30</td><td>100</td><td>+0.3</td></tr>
    </tbody></table></div>
  <p>The misses are 0.3, 3 and 30 breaks, but every zone asks for the same step: +0.3 on the log scale, about ×1.35. If all three land in one leaf, G = −33.3 and H = 111, so the leaf is also +0.3. All three zones get scaled up by about a third. That is the right answer, because all three were short by the same proportion.</p>
  <p>Now the same three zones under <b>squared error</b>. There h = 1 for every row, so the leaf is the plain average residual: (0.3 + 3 + 30) ÷ 3 = <b>+11.1 breaks added to every zone</b>. The quiet zone jumps from 1 to 12.1. The busy zone's 30-break miss dominates everything, because squared error counts it as (30)² = 900 against the quiet zone's 0.09.</p>
  <p>There is a tidy way to read a Poisson leaf. Summing over its rows:</p>
  <div class="formula">leaf ≈ −G / H = (total actual − total expected) ÷ total expected</div>
  <p>The leaf is the group's percentage miss. The exact best value is log(total actual ÷ total expected). The Newton step overshoots that a little (0.3 against log 1.3 = 0.26), and later trees correct it.</p>
  <div class="callout warn"><span class="label">XGBoost's built-in Poisson is deliberately cautious</span>
  <p><code>count:poisson</code> uses h = μ × e<sup>max_delta_step</sup>, with <code>max_delta_step</code> = 0.7 by default. e<sup>0.7</sup> ≈ 2, so each leaf takes roughly <b>half</b> the step worked out above. Small predicted counts give tiny h and wild steps (a zone predicted at 0.01 that had 1 break asks for +99), and this halving keeps them under control. It also means <code>min_child_weight</code> for Poisson is about “2 × the expected events in the leaf”, not a row count.</p></div>
  <div data-quiz="m0-q-link-leaf"></div>

  <h2>4. Gamma and Tweedie in one paragraph each</h2>
  <p><b><code>reg:gamma</code></b> is for positive amounts where the spread grows <em>in proportion</em> to the size: daily volume per zone, repair cost, booking duration. It also uses a log link. Its g = 1 − y/μ and h = y/μ depend only on the <b>ratio</b> of actual to predicted, so a 10% miss on a 2 ML zone and a 10% miss on a 200 ML zone look identical to it. It cannot take y = 0.</p>
  <p><b><code>reg:tweedie</code></b> sits between Poisson and gamma. Its power ρ (<code>tweedie_variance_power</code>, between 1 and 2) slides from Poisson-like (ρ near 1) to gamma-like (ρ near 2). It also uses a log link, and it allows exact zeros plus a long tail: desks with no bookings on most days and a burst on some, or hourly usage that is often zero.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>objective</th><th>link</th><th>how noise grows with the average</th><th>a miss is judged by…</th><th>allows y = 0?</th></tr></thead>
    <tbody>
      <tr><td><code>reg:squarederror</code></td><td>identity</td><td>not at all (same everywhere)</td><td>its size in target units</td><td>yes, and negatives</td></tr>
      <tr><td><code>count:poisson</code></td><td>log</td><td>variance = μ</td><td>its size relative to √μ</td><td>yes</td></tr>
      <tr><td><code>reg:tweedie</code></td><td>log</td><td>variance ∝ μ<sup>ρ</sup></td><td>somewhere between Poisson and gamma</td><td>yes</td></tr>
      <tr><td><code>reg:gamma</code></td><td>log</td><td>standard deviation ∝ μ</td><td>its percentage</td><td>no</td></tr>
      <tr><td><code>binary:logistic</code></td><td>logit</td><td>variance = p(1 − p)</td><td>how surprised the model is</td><td>labels are 0 or 1</td></tr>
    </tbody></table></div>

  <h2>5. Units: why “gains scale with the square of the target”</h2>
  <p>This is the statement from the Practice page. Here it is one piece at a time, with a split you can check on a calculator.</p>
  <p><b>The setup.</b> A squared-error model of daily zone demand. A node holds 200 days, all currently predicted at the average, 20,000 m³. The candidate split is hot days versus cool days, 100 each. Hot days really used 60 m³ more than predicted; cool days used 60 m³ less. Now run the same split with the target in ML/day (divide everything by 1,000). Use λ = 1.</p>
  <div class="table-wrap"><table>
    <thead><tr><th></th><th>target in m³/day</th><th>target in ML/day</th><th>what changed</th></tr></thead>
    <tbody>
      <tr><td>each hot day's g = ŷ − y</td><td>−60</td><td>−0.06</td><td>÷ 1,000: g is a miss measured in the target's units</td></tr>
      <tr><td>each hot day's h</td><td>1</td><td>1</td><td>nothing: for squared error h is always 1</td></tr>
      <tr><td>G on the hot side (100 days)</td><td>−6,000</td><td>−6</td><td>÷ 1,000</td></tr>
      <tr><td>H on the hot side</td><td>100</td><td>100</td><td>nothing: it is a row count</td></tr>
      <tr><td>score G² / (H + λ), hot side</td><td>36,000,000 / 101 = 356,436</td><td>36 / 101 = 0.356</td><td>÷ 1,000,000, because G is squared</td></tr>
      <tr><td>split gain (hot + cool − parent, parent G = 0)</td><td>712,871</td><td>0.713</td><td>÷ 1,000,000</td></tr>
      <tr><td>kept with gamma = 5?</td><td>yes, easily</td><td><b>no</b></td><td>gamma stayed at 5</td></tr>
    </tbody></table></div>
  <p>Nothing about the data changed. The same days, the same pattern, the same 0.3% difference. Only the ruler changed, and gamma is a fixed number that is not measured with that ruler.</p>
  <div class="callout tip"><span class="label">An analogy</span>
  <p>A room 4 m by 5 m has an area of 20 m². Measure the same room in kilometres: 0.004 km by 0.005 km = 0.00002 km². Lengths shrank 1,000×, area shrank 1,000,000×, because area multiplies two lengths together. Split gain is like area: it squares a quantity measured in target units (G). gamma is like a rule that says “ignore rooms smaller than 5”. In m² that ignores cupboards. In km² it ignores every room on Earth.</p></div>
  <p><b>Why λ is less fragile.</b> λ is added to H, and for squared error H is a row count in any units. So λ = 1 means “pretend every leaf has one extra row” whether you measure in m³ or ML. That is why the advice is to retune gamma and alpha (alpha shrinks G, so it scales with y) after rescaling, but λ can usually stay.</p>
  <p><b>Different objectives scale differently.</b> Under a log link, h is not 1, so the story changes:</p>
  <ul>
    <li><b>Poisson:</b> g = μ − y and h = μ both shrink with the units. G² shrinks 10⁶×, H shrinks 10³×, so gain shrinks only 10³×. Gain ∝ y.</li>
    <li><b>Tweedie (power ρ):</b> gain ∝ y<sup>2−ρ</sup>. At ρ = 1.5, dividing by 1,000 divides gains by about 32.</li>
    <li><b>Gamma:</b> g = 1 − y/μ and h = y/μ are ratios, so units cancel completely. Gains do not change at all.</li>
    <li><b>Logistic:</b> labels are 0 and 1, so there are no units to change.</li>
  </ul>
  <p>Under <b>every</b> objective, gain grows with the number of rows, because G and H are sums. Ten times more days in the node means roughly ten times the gain for the same pattern. A gamma tuned on one year of data is relatively weaker on five.</p>
  <div data-sim="unitgain"></div>
  <div data-quiz="m0-q-link-units"></div>
  <p>The practical habit: look at the gains your model actually produces before you set gamma, and set it as a fraction of those.</p>
  ${XFE.code({
    polars: `
import polars as pl
import xgboost as xgb

bst = xgb.train(params, dtrain, num_boost_round=300)

# One row per node; leaves have no gain. trees_to_dataframe returns pandas.
nodes = pl.from_pandas(bst.trees_to_dataframe())
splits = nodes.filter(pl.col("Feature") != "Leaf")

print(
    splits.select(
        pl.col("Gain").quantile(q).alias(f"p{int(q * 100)}")
        for q in (0.10, 0.25, 0.50, 0.90)
    )
)
# Try gamma somewhere around the 10th to 25th percentile of these gains,
# then confirm with cross-validation. Redo this whenever the target's units,
# the objective or the amount of data changes.
`,
  }, "Look at the real split gains before choosing gamma.")}

  <h2>6. Exposure: predicting a rate instead of a count</h2>
  <p>A zone with 200 km of main will have more breaks than a zone with 20 km, simply because it has more pipe. You usually want the model to learn <b>breaks per km</b> and then scale up. The log link makes this neat: “per km” is a multiplication, and multiplication is addition on the log scale.</p>
  <div class="formula">log(expected breaks) = log(km of main) + Σ trees&nbsp;&nbsp;&nbsp;<span class="lbl">the log(km) part is fixed for each row, not learned</span></div>
  <p>In XGBoost you pass log(exposure) as <code>base_margin</code>: each row's starting point on the tree scale. The trees then only learn how this zone's <b>rate</b> differs from normal. A leaf of +0.41 now means “50% more breaks per km than expected”. The same idea works for desk bookings per floor (exposure = desks on the floor) and service calls per zone (exposure = connections).</p>
  ${XFE.code({
    polars: `
import numpy as np
import polars as pl
import xgboost as xgb

# zone_month: one row per zone per month, with breaks, km_of_main and features
X = zone_month.select(feature_cols).to_numpy()
y = zone_month["breaks"].to_numpy()
log_km = np.log(zone_month["km_of_main"].to_numpy())

dtrain = xgb.DMatrix(X, label=y, base_margin=log_km, feature_names=feature_cols)
bst = xgb.train({"objective": "count:poisson", "eta": 0.05, "max_depth": 4},
                dtrain, num_boost_round=500)

# Scoring must supply the same offset, or every prediction is off by a factor of km.
dnew = xgb.DMatrix(X_new, base_margin=np.log(km_new), feature_names=feature_cols)
expected_breaks = bst.predict(dnew)                   # count scale: e^(log_km + trees)
log_rate = bst.predict(dnew, output_margin=True) - np.log(km_new)
breaks_per_km = np.exp(log_rate)
`,
  }, "A Poisson rate model with exposure passed as base_margin.")}

  <h2>7. Where the two scales show up in your code</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>thing</th><th>scale</th><th>how to read it</th></tr></thead>
    <tbody>
      <tr><td><code>predict()</code></td><td>answer (counts, probabilities)</td><td>Already translated through the link.</td></tr>
      <tr><td><code>predict(output_margin=True)</code></td><td>tree scale</td><td>The raw sum: log counts or log-odds. Exponentiate (or apply the sigmoid) yourself.</td></tr>
      <tr><td>leaf values in <code>trees_to_dataframe()</code></td><td>tree scale</td><td>Already multiplied by eta. Under a log link, e<sup>leaf</sup> is the multiplier.</td></tr>
      <tr><td>SHAP values (<code>pred_contribs=True</code>)</td><td>tree scale</td><td>They add up to the margin, not the count. A SHAP value of +0.3 under Poisson means “this feature multiplies the prediction by about 1.35”, not “+0.3 breaks”.</td></tr>
      <tr><td><code>base_score</code></td><td>answer scale in the parameters</td><td>You give it as a count or probability; XGBoost converts it to the tree scale internally.</td></tr>
      <tr><td><code>base_margin</code></td><td>tree scale</td><td>Per-row starting point, e.g. log(exposure).</td></tr>
      <tr><td><code>max_delta_step</code></td><td>tree scale</td><td>Two jobs. As a tree setting it caps each leaf value, and it is off (0) by default. Inside <code>count:poisson</code> it also inflates h by e<sup>max_delta_step</sup>, with 0.7 used when you do not set it, which roughly halves each step without capping anything. Set it yourself and it does both: 0.7 then also means no leaf can multiply a prediction by more than about 2.</td></tr>
    </tbody></table></div>
  <div class="callout warn"><span class="label">A common reporting mistake</span>
  <p>Averaging SHAP values or margins and then exponentiating gives a typical multiplier, not the average change in breaks. If a manager asks “how many extra breaks does January cause?”, compute predictions with and without the January effect on the count scale and subtract, zone by zone, then add up.</p></div>

  <div class="callout plain"><span class="label">Summary</span>
  <p><b>Trees always add numbers.</b> The link turns that sum into a legal answer. Under an identity link a leaf adds an amount; under a log link it multiplies by e<sup>leaf</sup>, so effects stack as percentages and interactions come free. <b>Poisson</b> judges misses relative to the expected count, so each row asks for its percentage miss and each leaf moves its group by the group's percentage miss. <b>Gain</b> is built from G², so it inherits the target's units: squared error gains scale with y², Poisson with y, gamma not at all, and all of them grow with row count. Tune gamma against the gains you actually see.</p></div>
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

  <div class="callout plain"><span class="label">In plain English</span><p>Trying every possible cut-off on millions of rows would be slow. So before training, XGBoost sorts each column into at most 256 buckets, with roughly the same number of rows in each. Trees can only cut between buckets. Where values are crowded, the buckets are narrow and cuts can be precise. Where values are spread out, buckets are wide and cuts are coarse. If an important threshold sits in a sparse area, the tree may not be able to cut exactly there.</p></div>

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

  <div class="callout plain"><span class="label">In plain English</span><p>When a value is missing, the tree cannot answer “below this number?”. So at every split it tries sending all the missing rows left, then right, and keeps whichever helps more. If missing readings tend to happen during unusual conditions, the model learns that automatically. Filling blanks with an average throws that clue away.</p></div>

  <h2>Categorical splits</h2>
  <p>With <code>enable_categorical=True</code> and a categorical dtype, XGBoost can split on a set of categories instead of a threshold.</p>
  <ul>
    <li>If a feature has fewer than <code>max_cat_to_onehot</code> categories, it tries one-vs-rest splits: one category left, all others right. The default was 4 until XGBoost 3.5, which raised it to UINT32_MAX, so one-vs-rest is now the default for every categorical. Set it to 1 for partition splits, or 4 for the old behaviour.</li>
    <li>With partition splits (more categories than <code>max_cat_to_onehot</code>), it sorts the categories in the node by their gradient statistics (roughly G/H, the leaf value each category would want) and scans that order like a numeric feature. This finds a good partition such as {A, C} vs {B, D} in linear time after sorting.</li>
    <li><code>max_cat_threshold</code> limits how many categories one side of a split may hold, which limits overfitting on high-cardinality features.</li>
  </ul>
  <p>The sort uses training labels inside the node, so a feature with hundreds of rare levels can be partitioned to fit noise. Module 2 covers when to switch to frequency or out-of-fold target encoding.</p>

  <div class="callout plain"><span class="label">In plain English</span><p>For a text column like pump model or desk type, the tree splits the categories into two teams instead of using a cut-off. It ranks the categories by how much correction each one wants, then picks the best place to divide that ranking. With a few common categories this works well. With hundreds of rare ones, it can end up grouping categories by luck.</p></div>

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
    { t: "Gains scale with the square of the target's units. Dividing y by 1,000 divides typical gains by about 10⁶, so gamma = 5 now blocks almost every split.", ok: true, why: "Each day's g is a miss in target units, so it shrinks 1,000×. Each h is still 1, so H is still the row count. Gain is built from G², so it shrinks 1,000 × 1,000 = 10⁶×. The data did not change; the ruler did." },
    { t: "ML/day values are too small for the hist sketch to bin.", why: "Binning applies to features, not the target." },
    { t: "Squared error cannot fit targets below 100.", why: "The scale of y does not limit squared error." },
    { t: "eta must be rescaled, not gamma.", why: "eta is unitless. gamma is in the same units as gain." },
  ],
  explain: "<p><code>gamma</code> is in loss units (it scales with y²), and <code>alpha</code> soft-thresholds G, which scales with y. Both must be retuned whenever the target is rescaled or transformed. <code>lambda</code> is compared with H, which for squared error is a row count, so it is less sensitive to target units.</p><p>Worked through step by step, with a simulator, in <a href=\"#m0-links\">Links, Poisson and units</a>.</p>",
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
