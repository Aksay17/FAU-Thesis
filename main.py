import pandas as pd

from config import (SELECTED_DATASETS, SELECTED_MECHANISMS, SELECTED_METHODS,
                    MISSING_RATE, N_IMPUTATIONS, USE_SYNTHETIC,
                    USE_OUTCOME_IN_IMPUTATION, SEED)
from data.loading import load_data
from data.generation import generate, describe
from preprocessing.coercion import preprocess
from missingness.simulation import simulate_all, check as check_missingness
from imputation.methods import run_all_imputations, UNCERTAINTY


def main():

    # Load the real datasets
    print("\n Loading datasets. . .")
    loaded = load_data()

    # Check and fix column types, everything left must be numeric
    print("\n Checking and coercing column types. . .")
    processed, report = preprocess(loaded)
    print(report.to_string(index=False))

    # 2b. Generate the synthetic dataset. It is already numeric and complete,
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
        df         = payload["X"]
        mechanisms = simulate_all(df, SELECTED_MECHANISMS, MISSING_RATE, SEED)

        for mechanism, df_missing in mechanisms.items():
            info = check_missingness(df, df_missing)
            print(f"\n  {name} | {mechanism}")
            print(f"    realised rate {info['realised_rate']} "
                  f"(asked for {MISSING_RATE})")
            print(f"    columns left fully observed: {info['observed_columns']}")
            if info["empty_columns"]:
                print(f"    WARNING columns emptied: {info['empty_columns']}")

            # The outcome goes in as a predictor, never as something to
            # impute. Leaving it out biases every method toward zero.
            outcome = payload["outcome"] if USE_OUTCOME_IN_IMPUTATION else None
            results = run_all_imputations(df_missing, SELECTED_METHODS,
                                          N_IMPUTATIONS, SEED, outcome)

            rows = [{
                "method":      method,
                "uncertainty": UNCERTAINTY[method],
                "copies":      0 if r["copies"] is None else len(r["copies"]),
                "identical":   r["identical"],
                "problems":    "; ".join(r["problems"]),
            } for method, r in results.items()]
            print(pd.DataFrame(rows).to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()