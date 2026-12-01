/* Home page: orientation, learning path, module cards with progress. */
XFE.page({
  id: "home",
  title: "XGBoost Feature Lab",
  track: false,
  hideTitle: true,
  html: `
  <section class="hero">
    <span class="eyebrow">An interactive course for practitioners</span>
    <h1>Feature engineering for XGBoost, from split mechanics to production</h1>
    <p class="lede">Gradient-boosted trees are strong at finding patterns, but they can only use what the features let them see. This course explains exactly what a tree can and cannot see, which features close the gap, and how to build them without leaking the future. Examples come from water-utility sensor data and desk bookings, with code in polars, Snowflake SQL and dbt.</p>
  </section>

  <div class="callout key"><span class="label">The idea the whole course builds on</span>
  <p>Each split asks one question: <em>“is feature x below t?”</em> A feature helps exactly when sorting rows by it puts rows with similar residuals next to each other, so one threshold can separate them. Feature engineering means building orderings the tree cannot make for itself (ratios, differences, deviations from normal, history aggregated up to a point in time), while making sure every one of them is computable at prediction time.</p></div>

  <h2>Course map</h2>
  <div class="mod-grid" id="mod-grid"></div>

  <h2>How to use this site</h2>
  <ol class="path">
    <li><b>Read the modules in order the first time.</b> Each builds on the last: internals explain why the feature rules work, and leakage explains why many “great” features are traps.</li>
    <li><b>Play with every simulator.</b> They run real algorithms in your browser (a second-order boosting engine, exact Shapley values, quantile binning), so the behaviour you see is the real behaviour, scaled down.</li>
    <li><b>Answer the checks as you go,</b> then do the scenario set at the end of each module. Scenarios are written like code review: a dbt model, a metric, a plot. Find what is wrong.</li>
    <li><b>Take a brief into the Feature Design Lab.</b> Design a feature set for a realistic problem; the lab flags leaks, skew and gaps. On claude.ai you can also ask Claude to review your design.</li>
    <li><b>Keep the Reference open while you work.</b> The idea bank, parameter sheet and checklists are searchable (press <kbd>/</kbd>).</li>
  </ol>

  <h2>Conventions</h2>
  <ul>
    <li><b>Code tabs</b> show the same feature in polars, Snowflake SQL and dbt. Your tab choice is remembered across the site.</li>
    <li><span class="pill crit">leak</span> marks something that inflates offline scores and fails in production. <span class="pill warn">risk</span> marks something that depends on context. <span class="pill good">ok</span> marks a safe pattern.</li>
    <li><b>Go deeper</b> panels hold derivations and edge cases you can skip on a first read.</li>
    <li>Progress, quiz answers and checklist ticks are saved in this browser only.</li>
  </ul>
  `,
  mount(root) {
    const grid = root.querySelector("#mod-grid");
    grid.innerHTML = XFE.modules.map((m) => {
      const ps = XFE.pagesOf(m.id);
      const first = ps[0];
      const pr = XFE.moduleProgress(m.id);
      return `<a class="mod-card" href="#${first ? first.id : "home"}">
        <span class="eyebrow"><span>${m.num === "L" ? "Lab" : m.num === "R" ? "Reference" : "Module " + m.num}</span><span>${ps.length} page${ps.length === 1 ? "" : "s"}</span></span>
        <b>${m.title}</b><p>${m.blurb}</p>
        ${m.track === false ? "" : `<span class="bar" title="${Math.round(pr * 100)}% complete"><i style="width:${pr * 100}%"></i></span>`}
      </a>`;
    }).join("");
  },
});
