# ============================================================
# data/loading.py
# Fetches each dataset once and caches it, then splits it into
# covariates and outcome.
#
# Nothing here is imputed. Every value has to be as observed, or
# the ground truth later on is not ground truth.
# ============================================================

import os
import pandas as pd

from config import DATASETS, DATA_DIR, SELECTED_DATASETS


# Download a dataset once and keep a local copy.
def _fetch(name):
    os.makedirs(DATA_DIR, exist_ok=True)
    cache_path = os.path.join(DATA_DIR, f"{name}.csv")

    if os.path.exists(cache_path):
        return pd.read_csv(cache_path, low_memory=False)

    df = pd.read_csv(DATASETS[name]["url"], low_memory=False)
    df.to_csv(cache_path, index=False)
    print(f"  {name}: downloaded and cached")
    return df


# Load one dataset. Returns the covariates plus the outcome kept aside.
# Identifiers and outcome columns come off here, so nothing downstream
# can accidentally impute or model them.
def load_dataset(name):
    #Looks up the entry written in config
    spec = DATASETS[name]
    #Returns the raw table
    df   = _fetch(name)

    # Rdatasets exports carry an unnamed index column
    df = df.drop(columns=[c for c in df.columns
                          if c.lower() in ("unnamed: 0", "rownames")], errors="ignore")
    # Check that the outcome columns are present, and extract them.
    missing_cols = [c for c in [spec["duration"], spec["event"]] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{name}: outcome columns not found: {missing_cols}")
    #Copies the two outcome columns into their own table.
    outcome = pd.DataFrame({
        "duration": df[spec["duration"]].astype(float),
        "event":    df[spec["event"]].astype(int),
    })
    # Drop the outcome columns and any other columns that are not covariates.
    drop_cols = spec["drop"] + [spec["duration"], spec["event"]]
    X         = df.drop(columns=[c for c in drop_cols if c in df.columns])

    return X, outcome


# Load every selected dataset.
def load_data(names=None):
    names  = names or SELECTED_DATASETS
    loaded = {}

    for name in names:
        X, outcome = load_dataset(name)
        loaded[name] = {"X": X, "outcome": outcome}
        print(f"  {name}: {X.shape[0]} rows, {X.shape[1]} raw covariates")

    return loaded
