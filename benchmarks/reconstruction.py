"""
Reconstruction benchmarks: how close the filled values are to the values
that were deleted.

These need the complete data, so they only exist because the holes are
punched on purpose. A real dataset with real gaps can never be scored
this way, which is the whole reason the ground-truth-free scores are
worth studying.

Only NRMSE for now. The others go here as they are added.
"""

import numpy as np


# Normalised root mean squared error, over the deleted cells only.
#
# Scored per column and then averaged, rather than over the whole table
# at once. On heart_failure platelets runs to six figures and sex is 0 or
# 1, so a single pooled error is just the platelets error wearing a
# different name.
#
# The divisor is the column's standard deviation in the complete data,
# not its range. Range is decided by the single most extreme patient, so
# one outlier would quietly rescale the score for every method.
#
# 0 is a perfect reconstruction. 1 means the errors are the size of the
# column's own spread, which is what filling in the column mean gets you.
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
#
# Averaging the scores rather than scoring the average of the copies: the
# average of several copies is smoother than any one of them, so scoring
# it would flatter every method that carries uncertainty and reward noise
# for cancelling out. Each copy is a complete dataset in its own right
# and is scored as one.
def nrmse_multiple(complete, copies, mask):
    return float(np.mean([nrmse(complete, copy, mask) for copy in copies]))


# All reconstruction benchmarks for one set of copies, by name.
def score_all(complete, copies, mask):
    return {"nrmse": nrmse_multiple(complete, copies, mask)}