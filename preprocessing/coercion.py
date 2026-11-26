# COPIED FROM MISS PROJECT BUT MODIFIED TO DEAL WITH NUMERICAL DATA ONLY
import pandas as pd

from config import (NUMERIC_PARSE_THRESHOLD, MAX_CATEGORY_LEVELS,
                    MIN_COMPLETE_FRACTION)


# A column stored as text or category that is really numbers.
# The test: try to parse it. If most of it parses, it is a number column
# that happened to be stored badly.
def detect_text_numeric(df):
    found = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() / max(len(df), 1) > NUMERIC_PARSE_THRESHOLD:
            found.append(col)
    return found


# A column that is genuinely categorical: not numeric, does not parse as
# numbers, and has more levels than a binary flag.
def detect_categorical(df, text_numeric):
    found = []
    for col in df.columns:
        if col in text_numeric or pd.api.types.is_numeric_dtype(df[col]):
            continue
        if df[col].nunique(dropna=True) > MAX_CATEGORY_LEVELS:
            found.append(col)
    return found


# A two-level column stored as text: yes/no, M/F. Numeric enough to keep,
# so it is mapped to 0/1 rather than dropped.
# The whole function: classify every column, convert what can be converted,
#  drop what can’t, and keep a receipt.
def detect_binary_text(df, text_numeric, categorical):
    return [c for c in df.columns
            if c not in text_numeric and c not in categorical
            and not pd.api.types.is_numeric_dtype(df[c])
            and df[c].nunique(dropna=True) == 2]


# Apply the coercions to one dataset and report what happened.
def coerce_one(name, X):
    df = X.copy()

    text_numeric = detect_text_numeric(df)
    categorical  = detect_categorical(df, text_numeric)
    binary_text  = detect_binary_text(df, text_numeric, categorical)

    #text or category that is really numeric -> float
    for col in text_numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if text_numeric:
        print(f"    converted to numeric: {text_numeric}")

    # two-level text 0/1, keeping the mapping so it can be reported
    mappings = {}
    for col in binary_text:
        levels        = sorted(df[col].dropna().unique().tolist(), key=str)
        mapping       = {levels[0]: 0, levels[1]: 1}
        mappings[col] = mapping
        df[col]       = df[col].map(mapping).astype(float)
    if binary_text:
        print(f"    binary text mapped to 0/1: {mappings}")

    #genuinely categorical, dropped, with the level count as the reason
    if categorical:
        reasons = {c: int(X[c].nunique()) for c in categorical}
        print(f"    dropped as categorical (levels): {reasons}")
        df = df.drop(columns=categorical)

    # anything left that is not numeric should not exist
    leftovers = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if leftovers:
        print(f"    dropped as unparseable: {leftovers}")
        df = df.drop(columns=leftovers)

    # constant columns carry no information and break correlation measures
    constant = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if constant:
        print(f"    dropped as constant: {constant}")
        df = df.drop(columns=constant)

    return df.astype(float), {
        "converted":   text_numeric,
        "binary_text": binary_text,
        "dropped_cat": categorical,
        "dropped_odd": leftovers,
        "dropped_const": constant,
    }


# Check a dataset is usable before anything is run against it.
# Complete cases must be the majority: completeness in clinical data is
# often informative, so a dataset with too many missing values is not
# suitable for this study. Also check that every column is numeric.

#The whole function: count, confirm the types are right, refuse the dataset if too much was already missing,
#and flag anything that smells like a hidden placeholder.
def verify(name, X):

    # Missing cells, complete rows, and complete rows as a fraction.
    #The max(len(X), 1) just avoids dividing by zero on an empty table.
    n_missing  = int(X.isna().sum().sum())
    n_complete = int(X.dropna().shape[0])
    fraction   = n_complete / max(len(X), 1)

    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    assert not non_numeric, f"{name}: non-numeric columns survived: {non_numeric}"

    if fraction < MIN_COMPLETE_FRACTION:
        raise ValueError(
            f"{name}: only {100 * fraction:.1f}% of rows are complete, "
            f"below the {100 * MIN_COMPLETE_FRACTION:.0f}% admission rule")

    # A numeric column where one value repeats often is sometimes a
    # placeholder standing in for a missing value. Flagged, never fixed.
    # could be instead of NaN, the whole column is full of the same number, 
    # or a single value is repeated in a large fraction of rows.
    for col in X.columns:
        share = X[col].value_counts(normalize=True, dropna=True).iloc[0]
        if share > 0.20 and X[col].nunique() > 2:
            print(f"    note: '{col}' has one value in {share:.0%} of rows "
                  f"- check it is a real measurement, not a placeholder")
#So preprocess can collect these into a table and print one summary row per dataset, 
#instead of you scrolling through console output.
    return {
        "dataset":       name,
        "rows":          len(X),
        "covariates":    X.shape[1],
        "missing_cells": n_missing,
        "complete_rows": n_complete,
        "pct_complete":  round(100 * fraction, 1),
    }


# Coerce and verify every dataset, then drop incomplete rows so what is
# left is a fully observed table to delete values from later.
def preprocess(loaded):
    processed = {}
    reports   = []

    for name, payload in loaded.items():
        print(f"  {name}")
        X, actions = coerce_one(name, payload["X"])
        reports.append(verify(name, X))

        keep    = X.notna().all(axis=1).values
        X_clean = X[keep].reset_index(drop=True)
        outcome = payload["outcome"][keep].reset_index(drop=True)

        processed[name] = {"X": X_clean, "outcome": outcome, "actions": actions}
        print(f"    kept {X_clean.shape[0]} rows x {X_clean.shape[1]} numeric covariates")

    return processed, pd.DataFrame(reports)
