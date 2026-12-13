import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer   # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from scipy.linalg import qr
from config import (KNN_K, MICE_ITER, RF_TREES, RIDGE, PMM_DONORS,
                    NELSON_AALEN, SEED)


# How much uncertainty each method carries forward.
#   none    same answer every time, so the copies are identical
#   values  different answers, but the fitted line is held fixed
#   full    the line itself shifts between copies
# Only "full" gives honest confidence intervals later on.
UNCERTAINTY = {
    "mean":         "none",
    "median":       "none",
    "random_draw":  "values",
    "norm.predict": "none",
    "norm.nob":     "values",
    "norm.boot":    "full",
    "norm":         "full",
    "pmm":          "values",
    "knn":          "none",
    "iterative":    "full",
    "missforest":   "none",
}


# Mean imputation.
def mean_impute(df, seed=SEED):
    filled = SimpleImputer(strategy="mean").fit_transform(df)
    return pd.DataFrame(filled, columns=df.columns, index=df.index)


# Median imputation.
def median_impute(df, seed=SEED):
    filled = SimpleImputer(strategy="median").fit_transform(df)
    return pd.DataFrame(filled, columns=df.columns, index=df.index)


# Pick a random observed value from the same column.
def random_draw_impute(df, seed=SEED):
    rng         = np.random.default_rng(seed)
    df_imputed  = df.copy()
    for col in df.columns:
        gaps = df_imputed[col].isna()
        if gaps.any():
            pool = df_imputed.loc[~gaps, col].values
            df_imputed.loc[gaps, col] = rng.choice(pool, gaps.sum())
    return df_imputed


# Average the values of the most similar rows.
def knn_impute(df, seed=SEED):
    filled = KNNImputer(n_neighbors=KNN_K).fit_transform(df)
    return pd.DataFrame(filled, columns=df.columns, index=df.index)


# Fill each column from all the others using a random forest, taking the
# forest's average prediction. This is the missForest idea.
def missforest_impute(df, seed=SEED):
    imputer = IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=RF_TREES, n_jobs=-1, random_state=seed),
        max_iter=MICE_ITER, random_state=seed
    )
    filled = imputer.fit_transform(df)
    return pd.DataFrame(filled, columns=df.columns, index=df.index)


# Same loop, but drawing from the uncertainty instead of taking the
# prediction. sample_posterior is what makes this one proper.
def iterative_impute(df, seed=SEED):
    imputer = IterativeImputer(max_iter=MICE_ITER, sample_posterior=True, random_state=seed)
    filled  = imputer.fit_transform(df)
    return pd.DataFrame(filled, columns=df.columns, index=df.index)


# Fit a line of y on X and return everything the draws need.
# Uses mice's ridge adjustment rather than a pseudoinverse: with correlated
# predictors X'X can be near-singular, and adding a small amount to the
# diagonal keeps the inverse stable without changing the fit meaningfully.
# Which predictors carry something the others do not already have.
#
# std has binary flags that are positive in a handful of rows - rash in
# 23 of 877, lymph in 12 - and once a fifth of the values are deleted,
# some of them become exact combinations of the others among the rows
# that remain. The design is then singular: X'X came back with a
# condition number of 6e15 on the rash column.
#
# For norm.predict and norm.nob that only makes the coefficients
# arbitrary, since the prediction is unaffected. For norm it is fatal:
# it draws coefficients from the posterior covariance, which in a
# singular direction is unbounded, and a single draw put an imputed
# value 319 standard deviations from the column mean.
#
# A rank-revealing QR finds the dependent columns and they are dropped
# from that column's model, which is what mice does before fitting.
def _independent(X, tolerance=1e-7):
    _, R, order = qr(X, mode="economic", pivoting=True)
    strength    = np.abs(np.diag(R))
    if strength.size == 0 or strength[0] == 0:
        return np.arange(X.shape[1])
    return np.sort(order[:int((strength > tolerance * strength[0]).sum())])


def _fit_line(X, y):
    # Fit on the independent predictors only. The dropped ones get a
    # coefficient of zero and no variance, so they are never drawn in.
    keep = _independent(X)
    Xk   = X[:, keep]

    XtX  = Xk.T @ Xk
    diag = np.diag(XtX).copy()

    # A column that is constant among the observed rows contributes nothing to
    # the diagonal, so a purely relative ridge would leave it unstabilised.
    # Those entries borrow the average scale of the others.
    positive  = diag[diag > 0]
    diag[diag <= 0] = positive.mean() if positive.size else 1.0
    XtX       = XtX + RIDGE * np.diag(diag)

    try:
        inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(XtX)   # exactly collinear columns

    beta_k = inv @ Xk.T @ y

    beta = np.zeros(X.shape[1])
    beta[keep] = beta_k

    XtX_inv = np.zeros((X.shape[1], X.shape[1]))
    XtX_inv[np.ix_(keep, keep)] = inv

    resid   = y - X @ beta
    dof     = max(len(y) - len(keep), 1)
    rss     = float(resid @ resid)
    return beta, rss / dof, XtX_inv, dof, rss


# Draw a line from its own uncertainty: a variance from the chi-squared
# posterior, then coefficients around the fitted ones at that scale.
# norm uses this, and so does pmm when choosing which donors to compare.
def _draw_line(beta, XtX_inv, dof, rss, rng):
    sigma2 = rss / rng.chisquare(dof)

    # Cholesky needs a positive definite matrix. The ridge normally guarantees
    # that, but rounding can still leave a tiny negative eigenvalue, so the
    # eigen route is used as a fallback rather than letting the draw fail.
    try:
        chol = np.linalg.cholesky(XtX_inv)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(XtX_inv)
        chol       = vecs @ np.diag(np.sqrt(np.clip(vals, 0, None)))

    beta_d = beta + np.sqrt(sigma2) * (chol @ rng.standard_normal(len(beta)))
    return beta_d, sigma2


# Fill one column's gaps, one draw. method decides what gets carried.
def _draw(X_obs, y_obs, X_mis, method, rng):
    beta, sigma2, XtX_inv, dof, rss = _fit_line(X_obs, y_obs)

    # the line's prediction, nothing else
    if method == "norm.predict":
        return X_mis @ beta

    # prediction plus noise, line held fixed
    if method == "norm.nob":
        return X_mis @ beta + np.sqrt(sigma2) * rng.standard_normal(len(X_mis))

    # refit the line on a resample of the rows, then add noise
    if method == "norm.boot":
        idx                       = rng.integers(0, len(y_obs), len(y_obs))
        beta_b, sigma2_b, *_      = _fit_line(X_obs[idx], y_obs[idx])
        return X_mis @ beta_b + np.sqrt(sigma2_b) * rng.standard_normal(len(X_mis))

    # draw the line from its own uncertainty, then add noise
    if method == "norm":
        beta_d, sigma2_d = _draw_line(beta, XtX_inv, dof, rss, rng)
        return X_mis @ beta_d + np.sqrt(sigma2_d) * rng.standard_normal(len(X_mis))

    # Predictive mean matching. Donors are found by comparing a prediction
    # from the fitted line (for rows that have a value) against a prediction
    # from a drawn line (for rows that are missing). Drawing the line is what
    # carries the uncertainty about the line forward - without it, pmm would
    # sit in the same box as norm.predict. This is mice's matchtype 1.
    if method == "pmm":
        beta_d, _ = _draw_line(beta, XtX_inv, dof, rss, rng)
        pred_obs  = X_obs @ beta        # fitted line
        pred_mis  = X_mis @ beta_d      # drawn line
        out       = np.empty(len(X_mis))
        for i, target in enumerate(pred_mis):
            donors = np.argsort(np.abs(pred_obs - target))[:PMM_DONORS]
            out[i] = y_obs[rng.choice(donors)]
        return out

    raise ValueError(f"unknown method: {method}")


# Chained equations: fill each column from all the others, repeatedly.
def _chained_impute(df, method, seed=SEED):
    rng  = np.random.default_rng(seed)
    raw  = df.values.astype(float)
    gaps = df.isna().values
    cols = [j for j in range(raw.shape[1]) if gaps[:, j].any()]

    # Put every column on the same scale before fitting, and put it back at the end.
    centre = np.nanmean(raw, axis=0)
    spread = np.nanstd(raw, axis=0)
    spread[~np.isfinite(spread) | (spread == 0)] = 1.0   # constant or empty
    centre[~np.isfinite(centre)] = 0.0

    Z = (raw - centre) / spread

    # start every gap at the column mean, which is now zero
    for j in cols:
        Z[gaps[:, j], j] = np.nanmean(Z[:, j])

    for _ in range(MICE_ITER):
        for j in cols:
            observed = ~gaps[:, j]
            others   = np.delete(Z, j, axis=1)
            design   = np.column_stack([np.ones(len(Z)), others])
            Z[~observed, j] = _draw(design[observed], Z[observed, j],
                                    design[~observed], method, rng)

    # back to the original units
    return pd.DataFrame(Z * spread + centre, columns=df.columns, index=df.index)


def norm_predict_impute(df, seed=SEED): return _chained_impute(df, "norm.predict", seed)
def norm_nob_impute(df, seed=SEED):     return _chained_impute(df, "norm.nob", seed)
def norm_boot_impute(df, seed=SEED):    return _chained_impute(df, "norm.boot", seed)
def norm_impute(df, seed=SEED):         return _chained_impute(df, "norm", seed)
def pmm_impute(df, seed=SEED):          return _chained_impute(df, "pmm", seed)


# All methods by name, so adding one means adding a function and a line here.
METHODS = {
    "mean":         mean_impute,
    "median":       median_impute,
    "random_draw":  random_draw_impute,
    "norm.predict": norm_predict_impute,
    "norm.nob":     norm_nob_impute,
    "norm.boot":    norm_boot_impute,
    "norm":         norm_impute,
    "pmm":          pmm_impute,
    "knn":          knn_impute,
    "iterative":    iterative_impute,
    "missforest":   missforest_impute,
}


# Add the outcome to the predictors before imputing, then take only the
# covariates back afterwards.
def _attach_outcome(df_missing, outcome, use_nelson_aalen=NELSON_AALEN):
    if outcome is None:
        return df_missing, []

    extra = pd.DataFrame(index=df_missing.index)
    extra["_event"] = outcome["event"].values

    if use_nelson_aalen:
        extra["_cumhaz"] = _nelson_aalen(outcome["duration"].values,
                                         outcome["event"].values)
    else:
        extra["_duration"] = outcome["duration"].values

    return pd.concat([df_missing, extra], axis=1), list(extra.columns)


# Nelson-Aalen estimate of the cumulative hazard at each patient's time.
# Written out rather than imported so the imputation stage does not depend
# on the survival library.
def _nelson_aalen(duration, event):
    order     = np.argsort(duration)
    at_risk   = len(duration)
    increment = 0.0
    cumhaz    = np.zeros(len(duration))

    for i in order:
        if at_risk > 0 and event[i] == 1:
            increment += 1.0 / at_risk
        cumhaz[i] = increment
        at_risk  -= 1

    return cumhaz

# Methods that carry no uncertainty give the same answer every time, so
# one copy is repeated. That is the property being tested, not a shortcut.
def impute_multiple(df_missing, method, m, seed=SEED, outcome=None):
    df_in, added = _attach_outcome(df_missing, outcome)

    if UNCERTAINTY[method] == "none":
        copies = [METHODS[method](df_in, seed)] * m
    else:
        copies = [METHODS[method](df_in, seed + i) for i in range(m)]

    # the outcome columns were predictors only, never imputation targets
    return [c.drop(columns=added) for c in copies] if added else copies


# Check an imputation is a real answer. Problems are recorded, never
# repaired: forcing values into range would shrink the spread between
# copies and make the confidence intervals look better than they are.
def check(df_missing, df_imputed):
    problems = []
    observed = ~df_missing.isna().values

    if not np.isfinite(df_imputed.values).all():
        problems.append("not finite")
    if df_imputed.isna().values.any():
        problems.append("gaps remain")
    if not np.allclose(df_imputed.values[observed], df_missing.values[observed]):
        problems.append("overwrote observed values")

    return problems


# Run every method on one incomplete dataset.
def run_all_imputations(df_missing, methods, m, seed=SEED, outcome=None):
    results = {}
    for method in methods:
        try:
            copies = impute_multiple(df_missing, method, m, seed, outcome)
            results[method] = {
                "copies":    copies,
                "problems":  check(df_missing, copies[0]),
                "identical": bool(np.allclose(copies[0].values, copies[-1].values)),
            }
        except Exception as err:
            results[method] = {
                "copies":    None,
                "problems":  [f"failed: {type(err).__name__}: {err}"],
                "identical": None,
            }
        print(f"  {method} done")
    return results