#Checks that the generated data really has the structure the generator claims. 
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pandas as pd
from scipy import stats

from config import SYNTHETIC, CENSOR_RATE, DATA_DIR, DCOR_SAMPLE


# Distance correlation.
# general purpose, built to test both linear and non linear relationships
# it's what confirms non-linear columns really are tied to their parent column. 
def distance_correlation(x, y):
    #Calculate pairwise distances
    a = np.abs(x[:, None] - x[None, :]) # How far every patient is from every other patient, on column x.
    b = np.abs(y[:, None] - y[None, :]) # How far every patient is from every other patient, on column y.
    #double centering 
    A = a - a.mean(axis=0) - a.mean(axis=1)[:, None] + a.mean() #centering x
    B = b - b.mean(axis=0) - b.mean(axis=1)[:, None] + b.mean() #centering y
    #denom
    denominator = np.sqrt((A * A).mean() * (B * B).mean()) #Each column's own spread, used to put the final answer on a 0-to-1 scale.
    #Checks whether the two distance patterns match, scales it, and returns the score
    return float(np.sqrt(max((A * B).mean(), 0) / denominator)) if denominator > 0 else 0.0


#flattens everything known about the gen cols into one table (block, parent, shape, true β), 
# accepting either the dict generate() returns in memory or the CSV saved to disk.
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

#prints one PASS/FAIL line and hands the result back, 
# so each check can print itself and still be counted.
def _report(name, passed, detail):
    print(f"  [{'PASS' if passed else 'FAIL'}] {name:34s} {detail}")
    return passed


# Linear block
#Checks that the 40 linear columns actually 
#came out with the correlation structure the generator was supposed to build.
def check_linear(X, table):
    #need a pair to check
    columns = list(table[table.block == "linear"].index)
    if len(columns) < 2:
        return True

    #calculating correl matrix
    correlations = X[columns].corr().abs().values
    pairs = correlations[np.triu_indices(len(columns), k=1)]

    print("\nLinear block testing...")
    ok = True
    #mean between 0.05 and 0.50	related, not duplicates	columns all independent, or all clones
    ok &= _report("average correlation", 0.05 < pairs.mean() < 0.50,
                  f"mean |r| {pairs.mean():.3f}, max {pairs.max():.3f}")
    #>5% of pairs above 0.3	some genuinely related	no real structure
    ok &= _report("some pairs are related", (pairs > 0.3).mean() > 0.05,
                  f"{(pairs > 0.3).mean():.0%} of pairs above 0.3")
    #>5% of pairs below 0.05 some genuinely unrelated everything correlated with everythin
    ok &= _report("some pairs are not", (pairs < 0.05).mean() > 0.05,
                  f"{(pairs < 0.05).mean():.0%} of pairs below 0.05")
    return ok #needs to be tru


# Non-linear block
def check_nonlinear(X, table, seed=0, n_decoys=5): #n_decoys=5 specifies how many unrelated columns to use as comparisons.
#Keeps only the truth-table entries for the non-linear block. 
#If the block is empty there's nothing to check, so pass.
    rows = table[table.block == "nonlinear"]
    if rows.empty:
        return True
    
    #seeded generator, so the test gives the same answer every run. 
        #Picks 400 row positions, 
        #no repeats, min guards against a dataset smaller than 400.
    rng    = np.random.default_rng(seed)
    sample = rng.choice(len(X), min(DCOR_SAMPLE, len(X)), replace=False)


      #Loops over each non-linear column. column is its name, row is its truth record. 
        #Pulls the child's and its parent's values on the same 400 rows.
    measured = []
    for column, row in rows.iterrows():
        child  = X[column].values[sample]
        parent = X[row["parent"]].values[sample]

        #siblings = every non-linear column built from this same parent (the child included). 
        #others = everything that is neither a sibling nor the parent
        #the only columns that count as genuinely unrelated.
        siblings = list(rows[rows["parent"] == row["parent"]].index)
        others   = [c for c in X.columns
                    if c not in siblings and c != row["parent"]]

        #Picks 5 unrelated columns and averages their distance correlation with the child. 
        #baseline: how related does a column look when it isn't?
        decoys = rng.choice(others, min(n_decoys, len(others)), replace=False)
        decoy_strength = np.mean([distance_correlation(X[d].values[sample], child)
                                  for d in decoys])

      #Four numbers per column: which shape it is, what Pearson sees, 
      #what distance correlation sees, and the decoy baseline.
        measured.append({
            "shape":       row["shape"],
            "pearson":     abs(np.corrcoef(parent, child)[0, 1]),
            "dcor_parent": distance_correlation(parent, child),
            "dcor_decoy":  decoy_strength,
        })

    measured = pd.DataFrame(measured)

    print("\nNon-linear block...")
    ok = True
    #.all() — every column must clear 0.3, not just the average. The detail prints the worst one, 
    #so a failure tells you how far off it was.
    ok &= _report("related to its parent", (measured["dcor_parent"] > 0.3).all(),
                  f"lowest distance correlation {measured['dcor_parent'].min():.3f}")
    
    #Row-by-row comparison: each column must be closer to its own parent than to its own decoys. 
    #Prints the smallest margin, that's the one nearest to failing.
    ok &= _report("parent beats an unrelated column",
                  (measured["dcor_parent"] > measured["dcor_decoy"]).all(),
                  f"smallest margin "
                  f"{(measured['dcor_parent'] - measured['dcor_decoy']).min():.3f}")

    
    measured["gap"] = measured["dcor_parent"] - measured["pearson"]
    curved = measured[measured["shape"].isin(["square", "sin"])]

    #every curved column must point the right way, and the average gap must clear 0.15. 
    #Per-column thresholds were too strict 
    #a sine over a narrow slice of its cycle genuinely does look linear.
    if not curved.empty:
        ok &= _report("Pearson misses the curved shapes!!!!!",
                      (curved["gap"] > 0).all() and curved["gap"].mean() > 0.15,
                      f"mean gap {curved['gap'].mean():.3f}, "
                      f"smallest {curved['gap'].min():.3f}, "
                      f"{(curved['gap'] > 0).mean():.0%} in the right direction")

        
    #summaryyyy
    print("\n    by shape:")
    summary = measured.groupby("shape")[["pearson", "dcor_parent", "gap"]].mean()
    for shape, row in summary.round(3).iterrows():
        print(f"      {shape:8s} |Pearson| {row['pearson']:.3f}   "
              f"distance correlation {row['dcor_parent']:.3f}   "
              f"gap {row['gap']:+.3f}")
    return ok


# Copula block
def check_copula(X, table):
    #Just the copula columns. Nothing to check if the block is empty.
    rows = table[table.block == "copula"]
    if rows.empty:
        return True

    print("\nCopula block")
    ok = True

    #D'Agostino–Pearson test on each column 
    #it combines skew and kurtosis into one verdict. 
    #A low p-value means "this is not normal".
    normality = {c: stats.normaltest(X[c]).pvalue for c in rows.index}

    #takes max p-value, the most normal-looking column of the lot
    # and demands even that one is below 0.01. 
    #So every column has to fail normality, not just most.
    # This is the check that the transform happened at all. 
    # If a column came out normal, it's still the raw correlated normal it started as.
    ok &= _report("none of them is normal", max(normality.values()) < 0.01,
                  f"largest normality p-value {max(normality.values()):.1e}")

    for shape, group in rows.groupby("shape"):
        columns = list(group.index)

        #Lognormal and gamma both have a long tail to the right. 
        #Positive skew means right tail. Uses min so every column must clear 0.3, 
        #an average would let one failure hide.
        if shape in ("lognormal", "gamma"):
            skews = [stats.skew(X[c]) for c in columns]
            ok &= _report(f"{shape} is right-skewed", min(skews) > 0.3,
                          f"smallest skew {min(skews):+.2f}")
        #A beta distribution lives strictly between 0 and 1. The 1e-6 slack is for floating point
        #the inverse CDF can return 0.99999999 or a whisker below zero, and neither is a real escape.
        elif shape == "beta":
            inside = all(X[c].min() >= -1e-6 and X[c].max() <= 1 + 1e-6
                         for c in columns)
            ok &= _report("beta stays within 0 and 1", inside,
                          f"range [{min(X[c].min() for c in columns):.2f}, "
                          f"{max(X[c].max() for c in columns):.2f}]")

        elif shape == "bimodal":
            #Two humps means the middle is emptier than either side. 
            #Bins 8–11 are the middle fifth; bins 2–6 and 13–17 are the shoulders.
            dips = []
            for c in columns:
                values = X[c].values
                counts, _ = np.histogram(values, bins=20)
                middle = counts[8:12].mean()
                sides  = np.concatenate([counts[2:7], counts[13:18]]).mean()
                dips.append(middle < sides)
            #every bimodal column must dip. The detail line reports how many did
            #so a failure tells you whether it's one column or all of them.    
            ok &= _report("bimodal has two humps", all(dips),
                          f"{sum(dips)} of {len(dips)} columns dip in the middle")

    return ok


# Noise block
def check_noise(X, outcome, table, tolerance=0.15):
    #The noise columns. tolerance is how much correlation 
    #counts as acceptable chance rather than real structure.
    columns = list(table[table.block == "noise"].index)
    if not columns:
        return True

    worst_column = 0.0
    for column in columns:
        others = [c for c in X.columns if c != column]
        worst_column = max(worst_column, X[others].corrwith(X[column]).abs().max())
    #Same thing against survival time: 
    #the strongest tie any noise column has to how long patients lasted.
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


# The survival outcome
#The one test that checks the survival times were really built from the βs
#rather than the columns being fine but the outcome unrelated to them.
def check_outcome(X, outcome, table, penalizer=0.01): #	Regularisation strength for the Cox model, defaulting to 0.01
    print("\nSurvival outcome")

    try:
        from lifelines import CoxPHFitter
    except ImportError:
        return _report("Cox recovers the coefficients", False, "check lifelines")

    #the generator applied β to standardised columns
    #so a fit on raw columns would recover different numbers and every comparison below would fail. 
    #.replace(0, 1) protects against a constant column.
    Z = (X - X.mean()) / X.std().replace(0, 1)

    #Fit the model to the complete data and pull out the coefficients it found, next to the ones that were put in.
    Z["_duration"] = outcome["duration"].values
    Z["_event"]    = outcome["event"].values

    fitted = CoxPHFitter(penalizer=penalizer).fit(Z, "_duration", "_event").params_
    true   = table["beta"]

    #Splits the 100 columns into the 12 given a real effect and the 88 given exactly none.
    real = true[true != 0].index
    zero = true[true == 0].index

    #Correlation across all 100 between what went in and what came out. fitted[true.index] reorders the fitted values to match
    agreement   = np.corrcoef(true.values, fitted[true.index].values)[0, 1]
    error       = np.abs(fitted[real] - true[real]).mean()
    #How big the fitted coefficients are on columns that should read zero.
    noise_level = np.abs(fitted[zero]).mean() if len(zero) else 0.0
    #Every real effect points the right way. A protective coefficient that comes back harmful means the hazard inversion is wrong.
    signs       = (np.sign(fitted[real]) == np.sign(true[real])).all()
    #Fraction of patients who actually had the event.
    event_rate  = float(outcome["event"].mean())

    ok = True
   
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


# Running them all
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