# config.py COPIED AND MODIFIED FROM MISS PROJECT
# All settings in one place.


# Datasets
# used in data/loading.py (LOADING R DATASETS FROM GITHUB FOR NOW MORE TO ADD LATER)
RDATASETS = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/"

DATASETS = {
    "rotterdam": {
        "url":      RDATASETS + "survival/rotterdam.csv",
        "duration": "dtime",
        "event":    "death",
        "drop":     ["pid", "rtime", "recur"],   # id and the other outcome
    },
    "pneumon": {
        "url":      RDATASETS + "KMsurv/pneumon.csv",
        "duration": "chldage",
        "event":    "hospital",
        "drop":     [],
    },
    "std": {
        "url":      RDATASETS + "KMsurv/std.csv",
        "duration": "time",
        "event":    "rinfct",
        "drop":     ["obs"],
    },
    "heart_failure": {
        "url":      "https://raw.githubusercontent.com/dimikara/"
                    "Survival-Prediction-of-Patients-with-Heart-Failure/master/"
                    "heart_failure_clinical_records_dataset.csv",
        "duration": "time",
        "event":    "DEATH_EVENT",
        "drop":     [],
    },
}

# Datasets used in a run. used in main.py
SELECTED_DATASETS = ["heart_failure", "std"]

# Synthetic data used in data/generation.py
# Four blocks of columns, each built a different way so each one tests
# something specific. Rows are shared: every row has values in all four.
#   linear     mixes of a few hidden factors, valid correlations by design
#   nonlinear  functions of earlier columns, with parent and shape recorded
#   copula     correlated normals pushed into skewed or bimodal shapes
#   noise      independent of everything, good methods invent nothing here
SYNTHETIC = {
    "rows":      2000,
    "linear":    40,
    "nonlinear": 30,
    "copula":    20,
    "noise":     10,
}

N_LATENT_FACTORS = 5                                   # hidden factors behind the linear block
NONLINEAR_SHAPES = ["square", "sin", "exp", "step"]    # cycled across the non-linear block
COPULA_SHAPES    = ["lognormal", "gamma", "beta", "bimodal"]

# The survival outcome. A handful of columns get a real effect and every
# other column gets exactly zero, so bias and coverage are measured against
# a known truth, and type-I error can be counted on the zero-effect columns.
N_TRUE_EFFECTS  = 12
BASELINE_HAZARD = 0.05
CENSOR_RATE     = 0.3    # fraction with no event by the end of follow-up

USE_SYNTHETIC = True     # include the synthetic dataset in a run

# Preprocessing used in preprocessing/coercion.py
# scoped to numeric tables, so genuine categorical columns are dropped. A numeric column stored as text or category is converted
# back rather than discarded.
NUMERIC_PARSE_THRESHOLD = 0.8   # fraction that must parse as numbers to count as numeric
MAX_CATEGORY_LEVELS     = 2     # levels still kept: already-binary flags are numeric enough
MIN_COMPLETE_FRACTION   = 0.5   # a dataset is admitted only if most rows are complete

# Missingness RATE
MISSING_RATE = 0.2

SELECTED_MECHANISMS = ["MAR"]        # MODULARITY with "MCAR", "MNAR" later

MAR_TYPE = 1
COMPARE_MAR_TYPES = False
N_DRIVER_COLUMNS = 3
MCAR_TYPE = 1
MNAR_TYPE = 1

# Imputation methods used in imputation/methods.py
# can freely pick and drop whatever methods I want to run, 
SELECTED_METHODS = ["norm.predict", "norm.nob", "norm.boot", "norm"]

ALL_METHODS = [
    "mean", "median", "random_draw",
    "norm.predict", "norm.nob", "norm.boot", "norm",
    "pmm", "knn", "iterative", "missforest",
]

N_IMPUTATIONS = 5    # completed copies per run; raise once benchmarks are added
MICE_ITER     = 5    # chained-equations sweeps
KNN_K         = 5    # neighbours KNN averages over
RF_TREES      = 50   # trees per forest
RIDGE         = 1e-5 # added to the diagonal of X'X for stability, as in mice
PMM_DONORS    = 5    # candidate donors pmm picks from

# Give the imputer the outcome as a predictor. Standard practice in
# multiple imputation: without it, the filled values carry no trace of how
# a covariate relates to survival, so the effect comes out weaker than it
# is. The outcome is only ever a predictor, never imputed itself.
# used in imputation/methods.py
USE_OUTCOME_IN_IMPUTATION = True

# Supply the cumulative hazard rather than the raw survival time. The Cox
# model is linear in the log hazard, not in time, so the hazard is the
# form the imputation model can actually use.
NELSON_AALEN = True

# Analysis used in analysis/pooling.py
# Each filled copy gets a Cox model, and the copies are combined with
# Rubin's rules into one estimate and one interval. Coverage is whether
# that interval contained the right answer.

# A penalty shrinks every coefficient toward zero. Unlike sampling noise
# it does not average out over replicates: 0.01 costs about 1.5% of the
# coefficient on every one. Left at zero, so a copy the model cannot fit
# is recorded as a failure instead of being quietly rescued - that is a
# fact about the imputation method and belongs in the results.
COX_PENALIZER = 0.0

# Put the covariates on a common scale before fitting. Required on the
# synthetic data rather than optional: the true coefficients were applied
# to standardised columns when the survival times were made, so a fit on
# raw columns recovers a different scale and every bias number is wrong.
STANDARDISE = True

# The t distribution is the right reference for a finite number of copies
# and matters most on the smaller cohorts. El Badisy et al. use normal
# quantiles, which is the same thing with unlimited degrees of freedom.
INTERVAL_DISTRIBUTION = "t"
NOMINAL_LEVEL         = 0.95

# The covariate coverage is measured on, one per dataset. It has to be
# fixed before the run, not picked afterwards, or the choice is made by
# looking at which method did well.
#
# Empty means the pipeline picks the strongest effect itself. That is fine
# for a smoke test and wrong for the study: the strongest column is the
# easiest case, so coverage measured there flatters every method. Fill
# these in before the replicate loop.
TARGET_COVARIATE = {
    # "heart_failure": "ejection_fraction",
    # "std":           "",
    # "synthetic":     "",
}

SEED = 42 #generic

# How many rows to use for the distance-correlation checks. It compares
# every row with every other, so the cost grows with the square of the
# sample; a few hundred rows is plenty to tell a real relationship from
# none.
DCOR_SAMPLE = 400

# Output
DATA_DIR = "data/data_file"

# Experiment used in experiment.py
# One replicate is one set of holes punched in the same complete data, so
# coverage is the share of replicates whose interval held. A single
# replicate says nothing: the pooled estimate for one method swung from
# -1.16 to -0.09 across 20 replicates on heart_failure.
N_REPLICATES = 20

# Finished rows are appended here after every replicate, so a run that is
# interrupted resumes instead of starting over.
RESULTS_FILE = "results/results.csv"