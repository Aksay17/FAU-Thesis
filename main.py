import numpy as np
import pandas as pd

from config import (SELECTED_DATASETS, SELECTED_MECHANISMS, SELECTED_METHODS,
                    MISSING_RATE, N_IMPUTATIONS, USE_SYNTHETIC,
                    USE_OUTCOME_IN_IMPUTATION, SEED)
from data.loading import load_data
from data.generation import generate, describe
from preprocessing.coercion import preprocess
from missingness.simulation import (simulate_all, choose_drivers,
                                    check as check_missingness)
from imputation.methods import run_all_imputations, UNCERTAINTY
from benchmarks.reconstruction import score_all
from analysis.pooling import (analyse_columns, reference_values,
                              complete_data_dof)


def main():

    # Load the real datasets
    print("\n Loading datasets. . .")
    loaded = load_data()

    # Check and fix column types, everything left must be numeric
    print("\n Checking and coercing column types. . .")
    processed, report = preprocess(loaded)
    print(report.to_string(index=False))

    # Generate the synthetic dataset. It is already numeric and complete,
    # so it skips preprocessing. What it adds is a known truth: the true
    # coefficients and the dependency structure, neither of which real
    # data can provide.
    if USE_SYNTHETIC:
        print("\nGenerating synthetic data. . .")
        X_syn, outcome_syn, truth_syn = generate(seed=SEED)
        describe(X_syn, outcome_syn, truth_syn)
        processed["synthetic"] = {"X": X_syn, "outcome": outcome_syn,
                                  "truth": truth_syn}

    print(f"\n Simulating missingness at {MISSING_RATE:.0%} and imputing. . .")

    for name, payload in processed.items():
        df      = payload["X"]
        outcome = payload["outcome"]
        truth   = payload.get("truth")

        # Settled before the first hole, exactly as experiment.py does
        # it. The drivers stay complete so the missingness has something
        # to depend on, which means no method ever imputes them and
        # every method would score the same there.
        drivers           = choose_drivers(df, seed=SEED)
        references, source = reference_values(df, outcome, truth)
        measured          = [c for c in df.columns if c not in drivers]
        dof               = complete_data_dof(df, outcome)

        print(f"\n  {name} | {len(measured)} covariates measured, "
              f"reference = {source}")
        print(f"    drivers kept complete: {[str(c) for c in drivers]}")

        # The outcome goes to missMecha as one of the columns the
        # deletion depends on. It is never deleted itself, so this is
        # still MAR, and it is realistic: whether a measurement was taken
        # often relates to how the patient did.
        mechanisms = simulate_all(df, SELECTED_MECHANISMS, outcome,
                                  MISSING_RATE, SEED, drivers)

        for mechanism, df_missing in mechanisms.items():
            mask = df_missing.isna()
            info = check_missingness(df, df_missing, outcome)

            print(f"\n  {name} | {mechanism}")
            print(f"    realised rate {info['realised_rate']} "
                  f"(asked for {MISSING_RATE})")
            print(f"    columns left fully observed: {info['observed_columns']}")

            # What the deletion actually followed, as a standardised
            # difference between the values deleted and the values kept.
            # Near zero means it ignored that thing. "own" is the MNAR
            # signature: deletion followed the value that is now hidden,
            # and under MAR it should sit near zero.
            followed = {key.replace("depends_on_", ""): value
                        for key, value in info.items()
                        if key.startswith("depends_on_")}
            print("    deletion followed: "
                  + ", ".join(f"{k} {v:+.2f}" for k, v in followed.items()))

            if abs(info["depends_on_own"]) > 0.5 and mechanism == "MAR":
                print(f"    WARNING deletion followed the hidden value, "
                      f"so this is not MAR")
            if info["empty_columns"]:
                print(f"    WARNING columns emptied: {info['empty_columns']}")

            # The outcome also goes in as a predictor for the imputer,
            # never as something to impute. Leaving it out biases every
            # method toward zero.
            results = run_all_imputations(
                df_missing, SELECTED_METHODS, N_IMPUTATIONS, SEED,
                outcome if USE_OUTCOME_IN_IMPUTATION else None)

            # Both halves of the fork, on the same copies: how close the
            # filled values are, and whether the interval held. These are
            # the calls experiment.py makes, so a break in either shows
            # up here rather than twenty minutes into a run.
            rows = []
            for method, result in results.items():
                row = {"method":      method,
                       "uncertainty": UNCERTAINTY[method],
                       "identical":   result["identical"]}

                if result["copies"] is None:
                    row.update({"nrmse": np.nan, "bias": np.nan,
                                "width": np.nan, "missing_info": np.nan,
                                "held": np.nan})
                else:
                    row.update(score_all(df, result["copies"], mask))

                    pooled = analyse_columns(result["copies"], outcome,
                                             references, measured, dof)
                    row.update({
                        "bias":         pooled["bias"].abs().mean(),
                        "width":        pooled["width"].mean(),
                        "missing_info": pooled["fraction_missing"].mean(),
                        "held":         pooled["covered"].mean(),
                    })
                    if pooled["failures"].sum():
                        result["problems"].append(
                            f"{int(pooled['failures'].sum())} copies would not fit")

                row["problems"] = "; ".join(result["problems"])
                rows.append(row)

            print(pd.DataFrame(rows).to_string(
                index=False, float_format=lambda v: f"{v: .4f}"))

    # "held" is the share of covariates whose interval contained the
    # reference, in this one replicate. It is not coverage. Coverage is
    # the share of replicates that held, which needs experiment.py - a
    # single replicate cannot tell a method that holds 95% of the time
    # from one that holds 65% of the time.
    print("\nDone. 'held' is one replicate across covariates, not coverage.")


if __name__ == "__main__":
    main()