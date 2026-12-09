#Reconstruction benchmarks: how close the filled values are to the values that were deleted.
#need the complete data,
# they only exist because the holes are punched on purpose.
# A real dataset with real gaps can never be scored this way
# Only NRMSE for now.

import numpy as np


# Normalised root mean squared error COPIED FROM PROJECT MISS
def nrmse(complete, imputed, mask):
    scores = []

    for column in complete.columns:
        gone = mask[column].values
        if not gone.any():
            continue

        spread = complete[column].std()
        if not np.isfinite(spread) or spread == 0:
            continue        # a constant column has no scale to divide by

        error = imputed[column].values[gone] - complete[column].values[gone]
        scores.append(np.sqrt(np.mean(error ** 2)) / spread)

    return float(np.mean(scores)) if scores else np.nan


# NRMSE averaged over the copies.
#bassically nrmse(complete, copy, mask) for each copy in copies, then averaged.
def nrmse_multiple(complete, copies, mask):
    return float(np.mean([nrmse(complete, copy, mask) for copy in copies]))


# All reconstruction benchmarks for one set of copies, by name.
def score_all(complete, copies, mask):
    return {"nrmse": nrmse_multiple(complete, copies, mask)}