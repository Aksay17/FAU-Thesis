import numpy as np
import pandas as pd
from missmecha.generator import MissMechaGenerator

from config import (SEED, MISSING_RATE, N_DRIVER_COLUMNS,
                    MCAR_TYPE, MAR_TYPE, MNAR_TYPE)


# Columns that keep all their values. MAR means the chance of deletion
# depends on something still visible, so there has to be something
# visible: a few driver columns, plus the survival outcome, which is
# never deleted anyway.
#
# El Badisy et al. do the same - they keep x1 complete and delete only
# from x2 and x3 - rather than leaving it to chance.
def choose_drivers(df, n_drivers=N_DRIVER_COLUMNS, seed=SEED):
    rng = np.random.default_rng(seed)
    return list(rng.choice(list(df.columns),
                           min(n_drivers, df.shape[1]), replace=False))


# Delete values with missMecha.
#
# The covariates and the outcome are handed over as one frame, and the
# driver and outcome columns are named in `depend_on`, so missMecha uses
# them to decide where the gaps go and never deletes from them. That is
# what lets the missingness depend on the outcome while the outcome stays
# complete, matching El Badisy, whose missingness follows a covariate
# plus the event indicator and survival time.
def _simulate(df, outcome, mechanism, mechanism_type, missing_rate, seed, drivers):
    frame = pd.concat([df, outcome], axis=1) if outcome is not None else df.copy()
    cols  = list(frame.columns)

    protected = list(drivers)
    if outcome is not None:
        protected += list(outcome.columns)
    targets = [c for c in cols if c not in protected]

    # missMecha's missing_rate is per deleted column, and the protected
    # columns are never deleted, so the rate over the covariates lands
    # below what was asked for unless it is scaled up here. That is the
    # whole explanation of the earlier undershoot - 0.144 instead of 0.20
    # was 0.20 applied to 70% of the columns, not a fault in the package.
    per_column = min(missing_rate * len(df.columns) / len(targets), 0.9)

    settings = {"mechanism": mechanism, "type": mechanism_type,
                "rate": per_column}

    # MCAR ignores the data by definition, so its generator takes no
    # depend_on and passing one would only raise a warning.
    if mechanism != "mcar":
        settings["depend_on"] = [cols.index(c) for c in protected]

    # Hand missMecha standardised columns, then apply the pattern of gaps
    # it produces to the original numbers.
    #
    # missMecha scores each row by multiplying the driver columns with
    # random weights, then solves for an intercept that hits the target
    # rate, searching only between -1000 and +1000. A column like std's
    # follow-up time runs to 1529, so the score spans thousands and no
    # intercept in that window reaches the rate. The search then fails
    # outright with "f(a) and f(b) must have different signs". Whether it
    # happens depends on the random weights, so it is a coin flip: half
    # the seeds crash on std and none on heart_failure.
    #
    # Scaling first keeps the score in single digits. It does not change
    # the mechanism - the model is linear in the drivers, so the scaling
    # is absorbed into the weights and the intercept - and no value is
    # ever taken from the scaled frame. Only the gaps are.
    scaled = (frame - frame.mean()) / frame.std().replace(0, 1)

    # Cancel missMecha's own seed derivation, which is not reproducible.
    #
    # Its generator builds the seed it actually uses as
    #     col_seed = seed + hash(str(key)) % 10000
    # and hash() of a string is randomised per process, so the same seed
    # gives a different missingness pattern every time Python is started.
    # Two identical runs of this pipeline produced 3599, 3511 and 3535
    # deleted cells. Nothing downstream can be reproduced on top of that.
    #
    # The offset is computed in this process, so subtracting it first
    # leaves col_seed equal to the seed that was asked for. Exact, because
    # % binds tighter than + in that expression.
    key    = tuple(cols)
    offset = hash(str(key)) % 10000

    generator = MissMechaGenerator(info={key: settings}, seed=seed - offset)
    gaps      = pd.DataFrame(generator.fit_transform(scaled.copy()),
                             columns=cols, index=frame.index).isna()

    out = frame.mask(gaps)

    # Put the protected columns back. For MAR and MNAR this changes
    # nothing, since missMecha already left them alone; for MCAR it is
    # what keeps the drivers and the outcome complete.
    out[protected] = frame[protected]

    return out[df.columns]


# Missing Completely At Random: deletion ignores the data entirely.
def simulate_mcar(df, outcome=None, missing_rate=MISSING_RATE, seed=SEED,
                  drivers=None):
    drivers = drivers if drivers is not None else choose_drivers(df, seed=seed)
    return _simulate(df, outcome, "mcar", MCAR_TYPE, missing_rate, seed, drivers)


# Missing At Random: deletion follows the driver columns and the survival
# outcome, both of which stay fully observed. Depending on the outcome is
# still MAR, because the outcome is never deleted, and it is realistic:
# whether a measurement was taken often relates to how the patient did.
def simulate_mar(df, outcome=None, missing_rate=MISSING_RATE, seed=SEED,
                 drivers=None):
    drivers = drivers if drivers is not None else choose_drivers(df, seed=seed)
    return _simulate(df, outcome, "mar", MAR_TYPE, missing_rate, seed, drivers)


# Missing Not At Random: deletion depends on the value that gets hidden,
# so unlike MAR there is nothing left in the data that explains it.
def simulate_mnar(df, outcome=None, missing_rate=MISSING_RATE, seed=SEED,
                  drivers=None):
    drivers = drivers if drivers is not None else choose_drivers(df, seed=seed)
    return _simulate(df, outcome, "mnar", MNAR_TYPE, missing_rate, seed, drivers)


MECHANISMS = {
    "MCAR": simulate_mcar,
    "MAR":  simulate_mar,
    "MNAR": simulate_mnar,
}


# Simulate every selected mechanism for one dataset.
# The same driver columns are used for all of them, so the mechanism is
# the only thing that differs between the runs.
def simulate_all(df, mechanisms, outcome=None,
                 missing_rate=MISSING_RATE, seed=SEED, drivers=None):
    drivers = drivers if drivers is not None else choose_drivers(df, seed=seed)
    return {name: MECHANISMS[name](df, outcome, missing_rate, seed, drivers)
            for name in mechanisms}


# ------------------------------------------------------------
# Checking what was produced
# ------------------------------------------------------------

# Standardised difference between the values that were deleted and the
# values that were kept, averaged over the columns that lost anything.
# `values_for` returns the series to compare for a given column: the
# column itself for own-value dependence, a fixed outcome column for
# outcome dependence.
#
# Averaged per column rather than per row: with most columns losing
# values, almost every row has something missing and a row-level
# comparison has nothing left to compare against.
def _dependence(mask, columns, values_for, minimum=5):
    differences = []

    for column in columns:
        gone = mask[column].values
        if gone.sum() < minimum or (~gone).sum() < minimum:
            continue
        values = values_for(column)
        a, b   = values[gone], values[~gone]
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        if pooled > 0:
            differences.append((a.mean() - b.mean()) / pooled)

    return round(float(np.mean(differences)), 2) if differences else 0.0


# Report what the deletion actually did, rather than what was asked for.
#   realised_rate      the number that goes in the write-up
#   observed_columns   columns left fully intact
#   depends_on_own     the signature of MNAR - deletion followed the value
#                      that is now hidden, so nothing left in the data
#                      explains it
#   depends_on_event   the outcome terms, which are what separates this
#   depends_on_duration  design from one that only looks at covariates
#   empty_columns      a column with everything deleted cannot be imputed
#                      by anything, and would look like a finding rather
#                      than a fault
def check(df, df_missing, outcome=None):
    mask = df_missing.isna()

    info = {
        "realised_rate":    round(float(mask.values.mean()), 3),
        "observed_columns": len([c for c in df.columns if not mask[c].any()]),
        "empty_columns":    [c for c in df.columns if mask[c].all()],
        "depends_on_own":   _dependence(mask, df.columns,
                                        lambda column: df[column].values),
    }

    if outcome is not None:
        for label in outcome.columns:
            values = outcome[label].values.astype(float)
            info[f"depends_on_{label}"] = _dependence(
                mask, df.columns, lambda column, v=values: v)

    return info