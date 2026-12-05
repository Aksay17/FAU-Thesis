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
from analysis.pooling import (analyse, choose_target, reference_value,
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
    # coefficients and the dependency structure, neither of which real data can provide.
    if USE_SYNTHETIC:
        print("\nGenerating synthetic data. . .")
        X_syn, outcome_syn, truth_syn = generate(seed=SEED)
        describe(X_syn, outcome_syn, truth_syn)
        processed["synthetic"] = {"X": X_syn, "outcome": outcome_syn,
                                  "truth": truth_syn}

    # Simulate missingness and impute
    print(f"\n Simulating missingness at {MISSING_RATE:.0%} and imputing. . .")

    for name, payload in processed.items():
        df      = payload["X"]
        outcome = payload["outcome"]
        truth   = payload.get("truth")

        # The drivers are picked first because the target must not be one
        # of them: drivers are kept complete, so a target chosen from among
        # them is never imputed and coverage on it measures almost nothing.
        drivers = choose_drivers(df, seed=SEED)

        # Coverage is a property of one coefficient, so the covariate and
        # the value its interval has to contain are both fixed here, before
        # any missingness is made. Fixing them first is what stops the
        # target being chosen after seeing which method did well.
        target            = choose_target(name, df, outcome, truth, drivers)
        reference, source = reference_value(df, outcome, target, truth)
        dof               = complete_data_dof(df, outcome)
        print(f"\n  {name} | measuring coverage on '{target}', "
              f"reference {reference:+.4f} ({source})")
        print(f"    drivers kept complete: {list(drivers)}")

        # The outcome goes to missMecha as one of the columns the deletion
        # depends on. It is never deleted itself, so this is still MAR, and
        # it is realistic: whether a measurement was taken often relates to
        # how the patient did.
        mechanisms = simulate_all(df, SELECTED_MECHANISMS, outcome,
                                  MISSING_RATE, SEED, drivers)

        for mechanism, df_missing in mechanisms.items():
            info = check_missingness(df, df_missing, outcome)
            print(f"\n  {name} | {mechanism}")
            print(f"    realised rate {info['realised_rate']} "
                  f"(asked for {MISSING_RATE})")
            print(f"    columns left fully observed: {info['observed_columns']}")

            # What the deletion actually followed, as a standardised
            # difference between the values deleted and the values kept.
            # Near zero means it ignored that thing. "own" is the MNAR
            # signature: deletion followed the value that is now hidden.
            followed = {key.replace("depends_on_", ""): value
                        for key, value in info.items()
                        if key.startswith("depends_on_")}
            print("    deletion followed: "
                  + ", ".join(f"{k} {v:+.2f}" for k, v in followed.items()))

            if info["empty_columns"]:
                print(f"    WARNING columns emptied: {info['empty_columns']}")

            # The outcome also goes in as a predictor for the imputer,
            # never as something to impute. Leaving it out biases every
            # method toward zero.
            results = run_all_imputations(
                df_missing, SELECTED_METHODS, N_IMPUTATIONS, SEED,
                outcome if USE_OUTCOME_IN_IMPUTATION else None)

            # Fit the Cox model to each filled copy and combine with
            # Rubin's rules. This is where a method that reports no
            # uncertainty is finally separated from one that does: the
            # copies are near identical either way, the intervals are not.
            rows = []
            for method, r in results.items():
                row = {"method":      method,
                       "uncertainty": UNCERTAINTY[method],
                       "copies":      0 if r["copies"] is None else len(r["copies"]),
                       "identical":   r["identical"]}

                if r["copies"] is None:
                    row.update({"estimate": float("nan"), "bias": float("nan"),
                                "width": float("nan"), "missing_info": float("nan"),
                                "covered": ""})
                else:
                    pooled = analyse(r["copies"], outcome, target,
                                     reference, dof)
                    row.update({
                        "estimate":     pooled["estimate"],
                        "bias":         pooled.get("bias", float("nan")),
                        "width":        pooled.get("width", float("nan")),
                        "missing_info": pooled.get("fraction_missing", float("nan")),
                        "covered":      pooled.get("covered", ""),
                    })
                    if pooled["failures"]:
                        r["problems"].append(
                            f"{len(pooled['failures'])} copies would not fit")

                row["problems"] = "; ".join(r["problems"])
                rows.append(row)

            table = pd.DataFrame(rows)
            print(table.to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    # One replicate gives one interval per method, so "covered" here is a
    # yes or no, not a rate. Coverage is the share of replicates covered,
    # and that needs the replicate loop.
    print("\nDone.")


if __name__ == "__main__":
    main()