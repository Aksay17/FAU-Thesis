"""
Checks that the generated data really has the structure the generator
claims. Run this before trusting anything downstream: every bias and
coverage number rests on the true coefficients being the ones actually
built into the survival times, and on the recorded dependencies being
real relationships rather than labels.

Each check prints what it measured and whether it passed. Run the file
directly to check the saved synthetic data:

    python generation_test.py

or call run_all(X, outcome, truth) on freshly generated data.
"""

import os
import sys

# config.py sits at the project root rather than beside this file, so the
# root goes on the path before importing from it. That lets the file be
# run from anywhere - from the project root, or from inside data/ - which
# is the usual reason this import fails.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pandas as pd
from scipy import stats

from config import SYNTHETIC, CENSOR_RATE, DATA_DIR, DCOR_SAMPLE


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

# Distance correlation. Zero only when two columns are truly independent,
# so unlike Pearson it detects curved relationships as well as straight
# ones. That difference is the whole point of the non-linear block.
def distance_correlation(x, y):
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    A = a - a.mean(axis=0) - a.mean(axis=1)[:, None] + a.mean()
    B = b - b.mean(axis=0) - b.mean(axis=1)[:, None] + b.mean()
    denominator = np.sqrt((A * A).mean() * (B * B).mean())
    return float(np.sqrt(max((A * B).mean(), 0) / denominator)) if denominator > 0 else 0.0


# One row per column: its block, its parent and shape where it has them,
# and its true coefficient. Accepts either the truth dict that generate()
# returns or the saved truth table.
def truth_table(truth):
    if isinstance(truth, pd.DataFrame):
        return truth.set_index("column")

    rows = []
    for block, columns in truth["blocks"].items():
        for column in columns:
            dependency = truth["dependencies"].get(column, {})
            rows.append({
                "column": column,
                "block":  block,
                "parent": dependency.get("parent", ""),
                "shape":  dependency.get("shape", ""),
                "beta":   float(truth["beta"][column]),
            })
    return pd.DataFrame(rows).set_index("column")


def _report(name, passed, detail):
    print(f"  [{'PASS' if passed else 'FAIL'}] {name:34s} {detail}")
    return passed


# ------------------------------------------------------------
# Linear block
# ------------------------------------------------------------
# Built from a few hidden factors, two per column. The claim is a
# realistic correlation structure: some pairs share a factor and are
# related, others share none and are not. A single number cannot show
# that, so the spread of correlations is what gets checked - one blob
# where everything correlates, or a block where nothing does, would both
# be wrong.
def check_linear(X, table):
    columns = list(table[table.block == "linear"].index)
    if len(columns) < 2:
        return True

    correlations = X[columns].corr().abs().values
    pairs = correlations[np.triu_indices(len(columns), k=1)]

    print("\nLinear block")
    ok = True
    ok &= _report("average correlation", 0.05 < pairs.mean() < 0.50,
                  f"mean |r| {pairs.mean():.3f}, max {pairs.max():.3f}")
    ok &= _report("some pairs are related", (pairs > 0.3).mean() > 0.05,
                  f"{(pairs > 0.3).mean():.0%} of pairs above 0.3")
    ok &= _report("some pairs are not", (pairs < 0.05).mean() > 0.05,
                  f"{(pairs < 0.05).mean():.0%} of pairs below 0.05")
    return ok


# ------------------------------------------------------------
# Non-linear block
# ------------------------------------------------------------
# Each column was built as a recorded function of a recorded parent.
# Three things have to hold, and the third is the one the thesis rests on:
#
#   the relationship exists      distance correlation with the parent is high
#   the parent is the right one  higher with the parent than with anything else
#   Pearson is partly blind      for the non-monotone shapes, square and sin,
#                                distance correlation is well above |Pearson|
#
# If the third fails, the dependency map cannot be used to show that
# correlation-based benchmarks miss curved relationships.
def check_nonlinear(X, table, seed=0, n_decoys=5):
    rows = table[table.block == "nonlinear"]
    if rows.empty:
        return True

    rng    = np.random.default_rng(seed)
    sample = rng.choice(len(X), min(DCOR_SAMPLE, len(X)), replace=False)

    measured = []
    for column, row in rows.iterrows():
        child  = X[column].values[sample]
        parent = X[row["parent"]].values[sample]

        # Columns that should be unrelated to this one, to confirm the
        # recorded parent is where the relationship actually runs.
        # Siblings built from the same parent are left out: they are
        # genuinely related, so they are not decoys.
        siblings = list(rows[rows["parent"] == row["parent"]].index)
        others   = [c for c in X.columns
                    if c not in siblings and c != row["parent"]]

        # Several decoys rather than one. A single draw is noisy, and the
        # claim being tested is that the parent beats a typical unrelated
        # column, not that it beats every column in the table.
        decoys = rng.choice(others, min(n_decoys, len(others)), replace=False)
        decoy_strength = np.mean([distance_correlation(X[d].values[sample], child)
                                  for d in decoys])

        measured.append({
            "shape":       row["shape"],
            "pearson":     abs(np.corrcoef(parent, child)[0, 1]),
            "dcor_parent": distance_correlation(parent, child),
            "dcor_decoy":  decoy_strength,
        })

    measured = pd.DataFrame(measured)

    print("\nNon-linear block")
    ok = True
    ok &= _report("related to its parent", (measured["dcor_parent"] > 0.3).all(),
                  f"lowest distance correlation {measured['dcor_parent'].min():.3f}")
    ok &= _report("parent beats an unrelated column",
                  (measured["dcor_parent"] > measured["dcor_decoy"]).all(),
                  f"smallest margin "
                  f"{(measured['dcor_parent'] - measured['dcor_decoy']).min():.3f}")

    # square and sin bend back on themselves, so a straight-line measure
    # misses part of the relationship. exp and step rise throughout, so
    # Pearson picks them up and no gap is expected there.
    #
    # Every curved column has to show the gap in the right direction, and
    # the average gap has to be substantial. The size is not checked
    # column by column because it genuinely varies: a sine over a narrow
    # range of its parent stays on one arc and so looks nearly linear,
    # which is a property of the shape rather than a fault.
    measured["gap"] = measured["dcor_parent"] - measured["pearson"]
    curved = measured[measured["shape"].isin(["square", "sin"])]

    if not curved.empty:
        ok &= _report("Pearson misses the curved shapes",
                      (curved["gap"] > 0).all() and curved["gap"].mean() > 0.15,
                      f"mean gap {curved['gap'].mean():.3f}, "
                      f"smallest {curved['gap'].min():.3f}, "
                      f"{(curved['gap'] > 0).mean():.0%} in the right direction")

    print("\n    by shape:")
    summary = measured.groupby("shape")[["pearson", "dcor_parent", "gap"]].mean()
    for shape, row in summary.round(3).iterrows():
        print(f"      {shape:8s} |Pearson| {row['pearson']:.3f}   "
              f"distance correlation {row['dcor_parent']:.3f}   "
              f"gap {row['gap']:+.3f}")
    return ok


# ------------------------------------------------------------
# Copula block
# ------------------------------------------------------------
# Correlated normals pushed into skewed or bimodal shapes. This is the
# block where the normality assumption behind the four norm imputation
# methods is meant to break, so the columns have to be genuinely
# non-normal and to match the shape recorded for them.
def check_copula(X, table):
    rows = table[table.block == "copula"]
    if rows.empty:
        return True

    print("\nCopula block")
    ok = True

    normality = {c: stats.normaltest(X[c]).pvalue for c in rows.index}
    ok &= _report("none of them is normal", max(normality.values()) < 0.01,
                  f"largest normality p-value {max(normality.values()):.1e}")

    for shape, group in rows.groupby("shape"):
        columns = list(group.index)

        if shape in ("lognormal", "gamma"):
            skews = [stats.skew(X[c]) for c in columns]
            ok &= _report(f"{shape} is right-skewed", min(skews) > 0.3,
                          f"smallest skew {min(skews):+.2f}")

        elif shape == "beta":
            inside = all(X[c].min() >= -1e-6 and X[c].max() <= 1 + 1e-6
                         for c in columns)
            ok &= _report("beta stays within 0 and 1", inside,
                          f"range [{min(X[c].min() for c in columns):.2f}, "
                          f"{max(X[c].max() for c in columns):.2f}]")

        elif shape == "bimodal":
            # two humps rather than one: the middle of the range should be
            # emptier than the parts either side of it
            dips = []
            for c in columns:
                values = X[c].values
                counts, _ = np.histogram(values, bins=20)
                middle = counts[8:12].mean()
                sides  = np.concatenate([counts[2:7], counts[13:18]]).mean()
                dips.append(middle < sides)
            ok &= _report("bimodal has two humps", all(dips),
                          f"{sum(dips)} of {len(dips)} columns dip in the middle")

    return ok


# ------------------------------------------------------------
# Noise block
# ------------------------------------------------------------
# Independent of everything, with no effect on survival. This is the
# control: a method that produces associations here is inventing
# structure, and a benchmark that rewards it is broken. If the block is
# not actually independent, neither statement can be made.
def check_noise(X, outcome, table, tolerance=0.15):
    columns = list(table[table.block == "noise"].index)
    if not columns:
        return True

    worst_column = 0.0
    for column in columns:
        others = [c for c in X.columns if c != column]
        worst_column = max(worst_column, X[others].corrwith(X[column]).abs().max())

    worst_outcome = max(abs(np.corrcoef(X[c], outcome["duration"])[0, 1])
                        for c in columns)

    print("\nNoise block")
    ok = True
    ok &= _report("unrelated to the other columns", worst_column < tolerance,
                  f"largest |r| {worst_column:.3f}")
    ok &= _report("unrelated to survival", worst_outcome < tolerance,
                  f"largest |r| with duration {worst_outcome:.3f}")
    ok &= _report("no effect on survival",
                  (table.loc[columns, "beta"] == 0).all(),
                  "all coefficients are exactly zero")
    return ok


# ------------------------------------------------------------
# The survival outcome
# ------------------------------------------------------------
# The check that matters most. The survival times were generated from the
# true coefficients, so fitting a Cox model to the complete data has to
# recover them. If it does not, the generator and the analysis disagree
# and every bias and coverage number downstream is measuring the wrong
# thing.
#
# The coefficients were applied to standardised columns, so the fit is on
# standardised columns too. Getting that wrong is the likeliest reason
# for this check to fail.
def check_outcome(X, outcome, table, penalizer=0.01):
    print("\nSurvival outcome")

    try:
        from lifelines import CoxPHFitter
    except ImportError:
        # Reported as a failure rather than skipped quietly. This is the
        # check the rest of the study rests on, so a run that could not
        # make it must not come back saying everything passed.
        return _report("Cox recovers the coefficients", False,
                       "lifelines is not installed - run: pip install lifelines")

    Z = (X - X.mean()) / X.std().replace(0, 1)
    Z["_duration"] = outcome["duration"].values
    Z["_event"]    = outcome["event"].values

    fitted = CoxPHFitter(penalizer=penalizer).fit(Z, "_duration", "_event").params_
    true   = table["beta"]

    real = true[true != 0].index
    zero = true[true == 0].index

    agreement   = np.corrcoef(true.values, fitted[true.index].values)[0, 1]
    error       = np.abs(fitted[real] - true[real]).mean()
    noise_level = np.abs(fitted[zero]).mean() if len(zero) else 0.0
    signs       = (np.sign(fitted[real]) == np.sign(true[real])).all()
    event_rate  = float(outcome["event"].mean())

    ok = True
    # Agreement alone is not enough: if the survival times are only
    # weakly tied to the covariates, every coefficient shrinks toward
    # zero but keeps its direction, and the correlation stays high. The
    # mean absolute error below is what actually catches that.
    ok &= _report("Cox recovers the coefficients", agreement > 0.9,
                  f"correlation between true and fitted {agreement:.3f}")
    ok &= _report("real effects are close", error < 0.15,
                  f"mean absolute error {error:.3f} over {len(real)} effects")
    ok &= _report("real effects have the right sign", signs,
                  f"{len(real)} of {len(real)} correct" if signs else "a sign is wrong")
    ok &= _report("zero effects stay near zero", noise_level < error + 0.05,
                  f"mean |fitted| {noise_level:.3f} over {len(zero)} columns")
    ok &= _report("event rate matches the target",
                  abs(event_rate - (1 - CENSOR_RATE)) < 0.05,
                  f"{event_rate:.0%} events, target {1 - CENSOR_RATE:.0%}")
    return ok


# ------------------------------------------------------------
# Running them all
# ------------------------------------------------------------

def check_shape(X, table):
    print("\nShape")
    ok = True
    ok &= _report("row count", len(X) == SYNTHETIC["rows"],
                  f"{len(X)} rows, expected {SYNTHETIC['rows']}")

    for block in ["linear", "nonlinear", "copula", "noise"]:
        found = int((table.block == block).sum())
        ok &= _report(f"{block} column count", found == SYNTHETIC[block],
                      f"{found} columns, expected {SYNTHETIC[block]}")

    ok &= _report("nothing missing", not X.isna().values.any(),
                  f"{int(X.isna().values.sum())} missing cells")
    return ok


def run_all(X, outcome, truth):
    table = truth_table(truth)

    print("=" * 66)
    print("Checking the generated data against what the generator claims")
    print("=" * 66)

    results = [
        check_shape(X, table),
        check_linear(X, table),
        check_nonlinear(X, table),
        check_copula(X, table),
        check_noise(X, outcome, table),
        check_outcome(X, outcome, table),
    ]

    print("\n" + "=" * 66)
    print("All checks passed." if all(results)
          else "SOME CHECKS FAILED - do not use this data until they pass.")
    print("=" * 66)
    return all(results)


# Load the saved synthetic data, so the checks can be run without
# regenerating it.
def load_saved(name="synthetic"):
    # built from the project root, not the current folder, so the files
    # are found whichever directory the checks are run from
    folder  = os.path.join(_ROOT, DATA_DIR, "generated")
    data    = pd.read_csv(os.path.join(folder, f"{name}.csv"))
    truth   = pd.read_csv(os.path.join(folder, f"{name}_truth.csv"))
    outcome = data[["duration", "event"]]
    X       = data.drop(columns=["duration", "event"])
    return X, outcome, truth


if __name__ == "__main__":
    X, outcome, truth = load_saved()
    if not run_all(X, outcome, truth):
        raise SystemExit(1)