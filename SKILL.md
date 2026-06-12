---
name: statsmodels-consistency
description: >-
  Write, review, refactor, or debug Python statistical modeling code with statsmodels
  (OLS, logit, GLM, ARIMA, regression summaries, p-values, confidence intervals) using one
  canonical, modern idiom set. Use this skill whenever code fits regressions or time
  series models, reads model summaries, computes robust standard errors, or when the user
  hits an R² that looks too high, coefficients that make no sense (missing intercept),
  "cannot import ARMA/arima_model", predictions misaligned with new data, or asks formula
  API vs array API. Trigger it even when the user just says "run a regression on this
  DataFrame" or "is this trend significant" — without saying the word "statsmodels."
license: Complete terms in LICENSE.txt
---

# statsmodels — consistent, modern idioms

statsmodels is stable, but generated code keeps making one statistically consequential
mistake — fitting the array API **without an intercept** — and mixes the formula and
array styles, imports from removed module paths, and confuses model objects with results
objects. This skill pins the canonical idiom set for statsmodels 0.14+.

## Canonical idioms — always X, never Y

| Always | Never | Why |
| --- | --- | --- |
| `import statsmodels.api as sm`, `import statsmodels.formula.api as smf` | `from statsmodels.regression.linear_model import OLS` deep paths | The two `api` modules are the stable public surface; deep paths shift between versions. |
| formula API for DataFrame work: `smf.ols("y ~ x1 + C(region)", data=df)` | hand-building dummy matrices for categorical effects | Patsy formulas handle intercept, categoricals, interactions, and carry the design into `predict`. |
| array API only with `sm.add_constant(X)` | `sm.OLS(y, X)` on raw X | The array API adds **no intercept**; without the constant, the model is forced through the origin — coefficients and R² are silently wrong. |
| `model = smf.ols(...)`; `res = model.fit()`; read `res.params` | reading params/pvalues off the model object | Estimates live on the **results** object returned by `.fit()`. |
| `res = model.fit(cov_type="HC3")` for heteroskedasticity-robust SEs | post-hoc p-value adjustments or ignoring heteroskedasticity | Robust covariance is a fit option; HC3 is the standard cross-section default. |
| `res.predict(new_df)` with the formula API | manually rebuilding design matrices for prediction | The formula's transforms (C(), splines, interactions) replay automatically on new data. |
| `sm.Logit(y, X)` / `smf.logit` for binary outcomes (or `GLM(..., family=sm.families.Binomial())`) | OLS on 0/1 outcomes presented as probabilities | The linear probability model needs deliberate justification; default to logit. |
| `from statsmodels.tsa.arima.model import ARIMA` | `from statsmodels.tsa.arima_model import ARMA/ARIMA` | The old `arima_model` module was **removed**; only the new `tsa.arima.model.ARIMA` exists. |
| pandas in → labeled results out (`res.params["x1"]`) | positional indexing of params | Named access survives formula/column reordering. |
| missing data: decide — `missing="drop"` or explicit `dropna` | feeding NaNs and trusting defaults | Silent row dropping changes the sample; make it visible. |

House style:

```python
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

res = smf.ols("log_price ~ sqft + C(neighborhood) + sqft:C(neighborhood)",
              data=df).fit(cov_type="HC3")
print(res.summary())

new = pd.DataFrame({"sqft": [80, 120], "neighborhood": ["old_town", "old_town"]})
pred = res.get_prediction(new)
print(pred.summary_frame(alpha=0.05))   # mean, CI for mean, prediction interval
```

## Pitfalls that produce silently wrong statistics

- **Uncentered R² flag**: fitting without an intercept switches `rsquared` to the
  uncentered version — a suspiciously high R² after using the array API is *the* tell
  that `add_constant` was forgotten.
- **`add_constant` no-ops** when a constant column already exists (default
  `has_constant="skip"`) — fine — but it also means accidentally constant features
  silently collide; check `res.params` length.
- **Logit/GLM `.predict` returns probabilities**, not classes; threshold explicitly.
  `res.params` for logit are **log-odds**; `np.exp(res.params)` for odds ratios.
- **`get_prediction` vs `predict`**: only `get_prediction` gives intervals;
  `summary_frame` distinguishes the CI of the *mean* from the wider *prediction*
  interval — quoting the wrong one understates uncertainty.
- **Perfect separation** in logit (a predictor perfectly splits outcomes) produces huge
  coefficients/SEs and convergence warnings — warnings here are results-invalidating,
  not cosmetic.
- **Multicollinearity** shows as huge SEs and a near-singular design warning; check
  `variance_inflation_factor` before trusting coefficients.
- **Time series index**: ARIMA wants a regular `DatetimeIndex` with a freq; without it,
  forecasting indexes get warned/garbled. `df.asfreq("D")` first.
- **In-sample fit vs forecast**: `res.fittedvalues` is one-step in-sample;
  `res.forecast(steps)`/`get_forecast` is out-of-sample — mixing them flatters accuracy.

## Version notes

Target **statsmodels 0.14+**. The big removals models still generate: `tsa.arima_model`
(ARMA/ARIMA classes, removed in 0.13) → `tsa.arima.model.ARIMA` (different defaults:
handles trend via `trend=` not differencing tricks); `sm.datasets` interfaces shifted.
Formula machinery is patsy (formulaic migration in progress upstream — formulas
themselves are stable).

## Workflow

1. Choose the API once per analysis: DataFrames + categoricals/interactions → formula;
   pre-built numeric matrices (pipelines) → array **with `add_constant`**.
2. Fit → keep the **results** object; choose `cov_type` deliberately (HC3 cross-section,
   `HAC` with `maxlags` for time series, `cluster` with groups for panels).
3. Read `summary()` skeptically: n, df, warnings footer (condition number, convergence)
   before p-values.
4. Predict through the results object; report `get_prediction().summary_frame()`
   intervals matched to the question (mean vs new observation).
5. When reviewing, hunt: missing `add_constant`, params-off-model, removed tsa imports,
   OLS-on-binary, positional param indexing, fitted-vs-forecast confusion.

For the model-family map (OLS/GLM/Logit/ARIMA/mixed), formula syntax reference, robust
covariance chooser, and diagnostics catalog, read
`references/statsmodels-patterns.md`.
