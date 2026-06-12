# statsmodels patterns — deep reference

Target: statsmodels 0.14+. Read this when a SKILL.md rule needs justification, when
choosing a model family, or when a summary looks wrong.

## 1. Migration map: legacy → modern

| Legacy (do not write) | Modern replacement | Changed |
| --- | --- | --- |
| `from statsmodels.tsa.arima_model import ARMA, ARIMA` | `from statsmodels.tsa.arima.model import ARIMA` (`order=(p,d,q)`, `trend=`) | removed 0.13 |
| deep imports (`statsmodels.regression.linear_model.OLS`) | `sm.OLS` via `statsmodels.api` | stability |
| `sm.OLS(y, X)` bare | `sm.OLS(y, sm.add_constant(X))` | always (no auto-intercept) |
| reading `model.params` | `results = model.fit()`; `results.params` | always |
| `.fit()` then eyeballing heteroskedasticity | `.fit(cov_type="HC3")` etc. | practice |
| manual dummies via `pd.get_dummies` + array API | `C(col)` in formulas | practice |
| `predict(params, X_new)` classmethod gymnastics | `results.predict(new_df)` / `get_prediction` | practice |
| `sm.graphics` scattered plotting | targeted: `sm.qqplot`, `plot_regress_exog`, ACF/PACF | — |

## 2. The two APIs

```python
# Formula (house default for DataFrame work)
res = smf.ols("y ~ x1 + x2 + C(group)", data=df).fit()

# Array (for pipelines with prebuilt matrices)
X = sm.add_constant(df[["x1", "x2"]])
res = sm.OLS(df["y"], X).fit()
```

- Formula API: intercept automatic (`- 1` or `+ 0` removes it deliberately),
  categoricals via `C()`, transforms inline (`np.log(x)`, `I(x**2)`), interactions
  (`a:b` interaction only, `a*b` = main effects + interaction), and `predict(new_df)`
  replays everything.
- Array API: nothing is automatic. `add_constant` every time; categorical encoding,
  transforms, and *identical* construction at predict-time are on you.
- Formula quoting for awkward column names: `Q("price per m2")`.
- patsy reference treatment: `C(group, Treatment(reference="control"))` to pick the
  baseline level.

## 3. Model family map

| Outcome | Model | Notes |
| --- | --- | --- |
| continuous | `OLS` (`smf.ols`) | WLS for known weights |
| binary | `Logit` / `GLM(Binomial)` | `Probit` alternative |
| counts | `Poisson`; overdispersed → `NegativeBinomial` / `GLM(NegativeBinomial)` | check overdispersion before trusting Poisson SEs |
| non-negative skewed | `GLM(Gamma(link=log))` | costs, durations |
| ordinal | `OrderedModel` (`statsmodels.miscmodels.ordinal_model`) | |
| panel/grouped | `MixedLM` (random effects); or OLS + `cov_type="cluster"` | fixed effects via `C(entity)` |
| time series univariate | `ARIMA`, `SARIMAX` (seasonality/exog), `ETSModel` | |
| robust to outliers | `RLM` | |

`Logit` vs `GLM(Binomial)`: same estimates; Logit gives MLE niceties (e.g.
`get_margeff`), GLM generalizes (links, frequencies/weights). Pick one per project.

## 4. Results objects

```python
res.params; res.bse; res.pvalues; res.conf_int(alpha=0.05)
res.rsquared, res.rsquared_adj          # OLS
res.aic, res.bic, res.llf
res.fittedvalues; res.resid
res.nobs, res.df_resid
res.summary()                            # human; summary2() for a DataFrame-ish form
```

- `res.summary()` footer warnings matter: large condition number → multicollinearity;
  "covariance matrix is singular"; convergence failures on MLE models invalidate
  everything above.
- Hypothesis tests: `res.t_test("x1 = 0.5")`, `res.f_test("x1 = x2")`,
  `res.wald_test_terms()` — string syntax matches formula names.
- Comparison: `res_big.compare_lr_test(res_small)` (nested MLE),
  `sm.stats.anova_lm(res_small, res_big)` (nested OLS).

## 5. Robust covariance chooser

| Data situation | `fit(cov_type=...)` |
| --- | --- |
| cross-section, heteroskedasticity suspected (default posture) | `"HC3"` (`"HC1"` matches Stata) |
| time series, autocorrelation | `"HAC", cov_kwds={"maxlags": L}` (Newey–West) |
| grouped/panel observations | `"cluster", cov_kwds={"groups": df["firm"]}` |
| iid by design (rare) | default `"nonrobust"` — justify it |

Robust SEs change `bse`/`pvalues`/`conf_int`, not `params`.

## 6. Prediction

```python
pred = res.get_prediction(new_df)
frame = pred.summary_frame(alpha=0.05)
# mean | mean_se | mean_ci_lower/upper      ← CI for the regression mean
#                | obs_ci_lower/upper       ← prediction interval for a new observation
```

- Quote `obs_ci_*` when forecasting an individual outcome; `mean_ci_*` for the average
  relationship. They differ by the residual variance — conflating them is the classic
  overconfident forecast.
- GLM/Logit: `res.predict(new_df)` → mean response (probability); linear predictor via
  `which="linear"` on get_prediction.
- Array API prediction: `res.predict(sm.add_constant(X_new, has_constant="add"))` —
  same columns, same order, constant included.

## 7. Time series quick reference

```python
y = df.set_index("date")["sales"].asfreq("MS")     # regular freq or suffer
from statsmodels.tsa.arima.model import ARIMA
res = ARIMA(y, order=(1, 1, 1), trend="t").fit()
fc = res.get_forecast(steps=12)
fc.predicted_mean; fc.conf_int()
```

- Identification: `sm.graphics.tsa.plot_acf(y)`, `plot_pacf(y)`; stationarity via
  `sm.tsa.adfuller` (H0: unit root) and KPSS (H0: stationary) — they answer opposite
  questions; run both.
- Seasonality/exogenous regressors → `SARIMAX(y, order=..., seasonal_order=(P,D,Q,s),
  exog=X)`; exog must be supplied for the forecast horizon too.
- `seasonal_decompose` is descriptive only; STL is the better decomposition.
- The new ARIMA handles trend via `trend=` ("n", "c", "t", "ct") — old recipes that
  manually differenced then added constants double-count.

## 8. Diagnostics catalog

| Question | Tool |
| --- | --- |
| heteroskedasticity | `sm.stats.diagnostic.het_breuschpagan(res.resid, res.model.exog)` |
| residual autocorrelation | `acorr_ljungbox(res.resid, lags=[10])`; Durbin–Watson in summary |
| normality of residuals | `sm.qqplot(res.resid, line="45")`; Jarque–Bera in summary |
| multicollinearity | `variance_inflation_factor(X.values, i)` per column (VIF > ~10 ⇒ trouble) |
| influential points | `res.get_influence().summary_frame()` (Cook's distance, leverage) |
| functional form | `plot_regress_exog(res, "x1")` |
| logit fit | pseudo-R² in summary; confusion at chosen threshold; `res.get_margeff().summary()` for marginal effects |

Marginal effects deserve emphasis: logit coefficients are log-odds; for "a one-unit
increase changes P(y) by …" use `get_margeff(at="overall")` — reporting raw logit
coefficients as probability changes is a silent misinterpretation.

## 9. Review checklist

1. Array API without `add_constant`; suspiciously high/uncentered R².
2. params/pvalues read from the model instead of fit results.
3. `tsa.arima_model` imports; ARIMA without a freq-indexed series.
4. OLS on binary outcomes without justification; logit coefficients read as probabilities.
5. No `cov_type` thought (clustered data with default SEs is the worst offender).
6. Prediction intervals vs mean CIs conflated; design rebuilt inconsistently at predict
   time (array API).
7. NaN handling implicit; sample size changing between compared models.
8. Convergence/separation/condition warnings ignored.
