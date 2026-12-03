# XGBoost Feature Lab

**[Open the course →](https://cody-scott.github.io/XGBoost-Feature-Eng/)**

An interactive course on feature engineering for XGBoost. It covers split mechanics, tabular and time-series features, leakage and validation, feature selection with SHAP, and imbalanced data. Examples use water-utility sensor data and desk bookings, with code in polars, Snowflake SQL and dbt.

## What's inside

| Section | Contents |
|---|---|
| Module 0: Boosting internals | Gradients and hessians, leaf weights, split gain, regularisation, histogram split finding |
| Module 1: How XGBoost sees features | Order-only splits, binning, axis-aligned splits, no extrapolation, missing values, categoricals, constraints, target transforms |
| Module 2: Tabular features | Ratios and differences, categorical encodings, target encoding, hierarchies, group and relational features |
| Module 3: Time series features | Forecast framing and latency, lags, rolling windows, seasonal profiles, calendar, network and external drivers, multi-step strategies |
| Module 4: Validation & leakage | Six leakage types, CV schemes, train/serve skew, adversarial validation, monitoring |
| Module 5: Importance, selection & SHAP | Importance types, null importance, selection methods, SHAP deep dive |
| Module 6: Imbalanced data | Metrics, thresholds, class weights, calibration, resampling |
| Feature Design Lab | Design a feature set for a realistic brief and get it reviewed by a rule engine (and by Claude on claude.ai) |
| Reference | Feature idea bank, parameter sheet, checklists, decision tables, glossary |

The simulators run real algorithms in the browser: a small second-order boosting engine with lambda, gamma, `min_child_weight` and monotone constraints, quantile binning, exact interventional Shapley values, and out-of-fold target encoding.

## Running it

It is a static site with no build step needed to view it:

```bash
python3 -m http.server 8000
# open http://localhost:8000/
```

## Deployment

`.github/workflows/pages.yml` runs on every push and pull request:

1. Syntax-checks every JavaScript file.
2. Fails if `index.html` is out of date with `src/page.html` (run `python3 build.py` and commit).
3. Loads every page in headless Chromium at desktop and phone widths (`tests/check-pages.js`) and fails on script errors, unrendered simulators or quizzes, or sideways scrolling.

Pushes to `main` that pass are deployed to GitHub Pages (Settings → Pages → Source: GitHub Actions).

To run the page check locally: `npm install --no-save playwright && npx playwright install chromium`, start `python3 -m http.server 8000`, then `node tests/check-pages.js`.

## Editing

- `src/page.html` is the page shell (sidebar, script list). Run `python3 build.py` after editing it to regenerate `index.html`.
- `assets/js/core.js` is the engine: router, progress (saved in the browser), search, code tabs, quizzes and SVG helpers.
- `assets/js/ask.js` adds the "Ask Claude about this page" panel. It only appears when the course runs inside claude.ai (the published artifact, which declares the `sample` capability); on GitHub Pages it stays hidden.
- `assets/js/sims/*.js` hold the simulators. Each registers with `XFE.sim(name, fn)` and is placed in content with `<div data-sim="name"></div>`.
- `assets/js/content/*.js` hold the modules. Each registers `XFE.module(...)`, `XFE.page(...)` and `XFE.quiz(...)`.
- `assets/styles.css` holds every style, with light and dark themes defined as tokens.
