#COPIED AND MODIFIED FROM MISS PROJECT

import numpy as np
from missmecha.generator import MissMechaGenerator
from config import SEED, MISSING_RATE, MAR_TYPE


# Delete values with missMecha. All three mechanisms call this
# only differ in which mechanism and type they ask for.
def _generate(df, mechanism, mechanism_type, missing_rate, seed):
    mm = MissMechaGenerator(
        mechanism=mechanism, mechanism_type=mechanism_type,
        missing_rate=missing_rate, seed=seed
    )
    return mm.fit_transform(df.copy())


# Simulate Missing At Random.
def simulate_mar(df, missing_rate=MISSING_RATE, seed=SEED, mar_type=MAR_TYPE):
    return _generate(df, "MAR", mar_type, missing_rate, seed)


# Simulate Missing Completely At Random. 
# defering this temp until first prototype is complete
def simulate_mcar(df, missing_rate=MISSING_RATE, seed=SEED):
    return _generate(df, "MCAR", 1, missing_rate, seed)


# Simulate Missing Not At Random.
# defering this temp until first prototype is complete
def simulate_mnar(df, missing_rate=MISSING_RATE, seed=SEED):
    return _generate(df, "MNAR", 1, missing_rate, seed)


MECHANISMS = {
    "MAR":  simulate_mar,
    "MCAR": simulate_mcar,
    "MNAR": simulate_mnar,
}


# Simulate every selected mechanism for one dataset.
def simulate_all(df, mechanisms, missing_rate=MISSING_RATE, seed=SEED):
    return {name: MECHANISMS[name](df, missing_rate, seed) for name in mechanisms}


# Report what the deletion actually did, rather than what was asked for. 
# TEST
def check(df, df_missing):
    mask = df_missing.isna()
    return {
        "realised_rate":    round(float(mask.values.mean()), 3),
        "observed_columns": len([c for c in df.columns if not mask[c].any()]), #imputer needs something solid to learn from
        "empty_columns":    [c for c in df.columns if mask[c].all()],
    }