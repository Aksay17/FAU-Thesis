import os
import numpy as np
import pandas as pd
from scipy import stats

from config import (SYNTHETIC, N_LATENT_FACTORS, NONLINEAR_SHAPES,
                    COPULA_SHAPES, N_TRUE_EFFECTS, BASELINE_HAZARD,
                    CENSOR_RATE, SEED, DATA_DIR)


# This function generates a linear synthetic dataset with p columns and n rows, 
# where the columns are generated from a smaller set of underlying random variables 
# called latent factors.
def _linear_block(n, p, rng): #no. of rows, no. of columns, random number generator
    factors = rng.standard_normal((n, N_LATENT_FACTORS)) #generates random numbers from a Standard normal distribution
    loadings = rng.uniform(-1, 1, (N_LATENT_FACTORS, p)) #generates random numbers between -1 and 1.
    #Matrix It determines how strongly each latent factor contributes to each generated column.

    # each column loads on 2 factors only, so some pairs share a factor
    # and are correlated while others do not and are independent
    for j in range(p):
        keep = rng.choice(N_LATENT_FACTORS, N_LATENT_FACTORS - 2, replace=False)
        loadings[keep, j] = 0.0
# each generated column is a weighted combination of its two contributing latent factors
    X = factors @ loadings + 0.5 * rng.standard_normal((n, p))
    cols = [f"lin_{j:02d}" for j in range(p)]
    return pd.DataFrame(X, columns=cols), {}


# Non-linear block: each column is a function of one or two earlier columns
# plus noise. The parent and the shape are recorded, so the true dependency
# structure is known and every benchmark can be checked against it.
def _nonlinear_block(source, p, rng):
    n       = len(source) #from the source
    out     = {} #collects the new columns
    truth   = {} #collects the dependency map.
    parents = rng.choice(source.columns, p) #randomly select p column names from the existing DataFrame.
    #create a list of mathematical transformations to apply.
    shapes  = [NONLINEAR_SHAPES[j % len(NONLINEAR_SHAPES)] for j in range(p)]

    for j, (parent, shape) in enumerate(zip(parents, shapes)):
        x    = source[parent].values
        name = f"nl_{j:02d}"

        if shape == "square":
            value = x ** 2
        elif shape == "sin":
            value = np.sin(2 * x)
        elif shape == "exp":
            value = np.exp(np.clip(x, -3, 3) / 2)
        elif shape == "step":
            value = (x > np.median(x)).astype(float)
        else:
            raise ValueError(shape)

        out[name]   = value + 0.3 * rng.standard_normal(n) #Add random noise and store the new variable
        truth[name] = {"parent": parent, "shape": shape}

    return pd.DataFrame(out, index=source.index), truth


# function generates a copula-based synthetic dataset, 
# its main purpose is to create variables that have different probability distributions 
# while retaining dependencies between them.
def _copula_block(n, p, rng): #rows, cols, random number generator

    base    = rng.standard_normal((n, 2)) #Generates random values from a standard normal distribution.
    mix     = rng.uniform(0.3, 0.9, p) #coeff for strenght, Generates p random numbers between 0.3 and 0.9.
    #combines one of the two shared base variables with independently generated random noise, 
    #weighted by a mixing coefficient, to create a new normally distributed variable 
    #with a controlled dependency on its selected base variable.
    normals = np.column_stack([
        mix[j] * base[:, j % 2] + np.sqrt(1 - mix[j] ** 2) * rng.standard_normal(n)
        for j in range(p)
    ])
    #It converts normally distributed values into values between 0 and 1. Gaussian copula
    uniforms = stats.norm.cdf(normals)

    out, truth = {}, {} # out - generated values, truth - dependency map
    for j in range(p):
        #Retrieve and clip the uniform values
        shape = COPULA_SHAPES[j % len(COPULA_SHAPES)]
        u     = np.clip(uniforms[:, j], 1e-6, 1 - 1e-6)
        name  = f"cop_{j:02d}"
        # The transformations are assigned cyclically
        if shape == "lognormal":
            value = stats.lognorm.ppf(u, s=0.7)
        elif shape == "gamma":
            value = stats.gamma.ppf(u, a=2.0)
        elif shape == "beta":
            value = stats.beta.ppf(u, a=2.0, b=5.0)
        elif shape == "bimodal":
            # two humps: the lower half from one normal, the upper from another
            #divides the uniform values into two groups.
            value = np.where(u < 0.5,
                             #For values below 0.5, multiplying by 2 maps them into the interval (0, 1).
                             stats.norm.ppf(u * 2, loc=-2, scale=0.6),
                             #For values above 0.5, subtracting 0.5 and multiplying by 2 maps them into (0, 1).
                             stats.norm.ppf((u - 0.5) * 2, loc=2, scale=0.6))
            value = np.clip(value, -6, 6) #The result is a distribution with two distinct peaks.
        else:
            raise ValueError(shape)

        out[name]   = value
        truth[name] = {"shape": shape}

    return pd.DataFrame(out), truth


# Noise block: independent of everything else. A method that produces
# associations here is inventing structure, and a benchmark that rewards
# it is broken. This is the negative control.
def _noise_block(n, p, rng):
    X    = rng.standard_normal((n, p))
    cols = [f"noise_{j:02d}" for j in range(p)]
    return pd.DataFrame(X, columns=cols), {}


# generates the survival outcome for each observation. In other words, it creates two things:
#   Duration: how long an individual survives (or how long until an event occurs).
#   Event: whether the event was observed or whether the observation was censored.
# It also returns beta, which records which variables influence survival and how strongly.
# `beta` is passed in when the same coefficients must apply to a freshly
# drawn dataset. Coverage asks how often an interval contains the truth
# over repeated samples, so the truth has to stay still while the data
# moves. Left as None the coefficients are drawn here, which is what
# happens the first time a design is created.
def _survival_outcome(X, rng, beta=None): #dataset, random number generator
    if beta is not None:
        return _times_from_beta(X, rng, beta.reindex(X.columns).fillna(0.0))

    beta = pd.Series(0.0, index=X.columns) # creates a series with one value per column in X

    # pick effects from across the blocks, including at least one non-linear
    linear    = [c for c in X.columns if c.startswith("lin_")]
    nonlinear = [c for c in X.columns if c.startswith("nl_")]
    copula    = [c for c in X.columns if c.startswith("cop_")]
    #Half of the influential variables from the linear block.
    chosen = list(rng.choice(linear,    max(N_TRUE_EFFECTS // 2, 1), replace=False))
    #The other half is split between the non-linear and copula blocks, 
    # ensuring that at least one variable from each of these blocks is included.
    chosen += list(rng.choice(nonlinear, max(N_TRUE_EFFECTS // 4, 1), replace=False))
    chosen += list(rng.choice(copula,    max(N_TRUE_EFFECTS // 4, 1), replace=False))

    # Assign an effect to each selected variable
    for col in chosen:
        magnitude  = rng.uniform(0.2, 0.6)
        beta[col]  = magnitude * rng.choice([-1, 1]) #Randomly choose whether the effect is positive or negative.

    return _times_from_beta(X, rng, beta)


# Turn a set of coefficients into survival times. Split out so a fresh
# dataset can be given coefficients that were drawn earlier.
def _times_from_beta(X, rng, beta):
    # standardise before applying beta so the effects mean the same thing
    # across blocks, since the copula columns are on very different scales
    Z          = (X - X.mean()) / X.std().replace(0, 1)
    #multiplies every standardised variable by its corresponding
    #  beta coefficient and adds the results together.
    linear_pred = Z.values @ beta.values

    # inverse of the cumulative hazard for an exponential baseline
    # survival times are generated from a uniform distribution and transformed 
    # to follow an exponential distribution,
    u     = rng.uniform(size=len(X))
    times = -np.log(u) / (BASELINE_HAZARD * np.exp(linear_pred)) #cumulative hazard function for an exponential distribution, which is used to model the time until an event occurs.

    # administrative censoring tuned to the target event rate
    cutoff   = np.quantile(times, 1 - CENSOR_RATE)
    event    = (times <= cutoff).astype(int)
    observed = np.minimum(times, cutoff)

    outcome = pd.DataFrame({"duration": observed, "event": event})
    return outcome, beta



# Generate one synthetic dataset.
# Returns the covariates, the outcome, the true coefficients and the
# dependency map. The last two are what real data cannot give you.
def generate(name="synthetic", seed=SEED, save=True, beta=None):
    spec = SYNTHETIC
    rng  = np.random.default_rng(seed)
    n    = spec["rows"]

    linear, _        = _linear_block(n, spec["linear"], rng)
    nonlinear, nl_t  = _nonlinear_block(linear, spec["nonlinear"], rng)
    copula, cop_t    = _copula_block(n, spec["copula"], rng)
    noise, _         = _noise_block(n, spec["noise"], rng)

    X = pd.concat([linear, nonlinear, copula, noise], axis=1)
    outcome, beta = _survival_outcome(X, rng, beta)

    truth = {
        "beta":         beta,
        "dependencies": {**nl_t, **cop_t},
        "blocks": {
            "linear":    list(linear.columns),
            "nonlinear": list(nonlinear.columns),
            "copula":    list(copula.columns),
            "noise":     list(noise.columns),
        },
    }

    if save:
        _save(name, X, outcome, truth)

    return X, outcome, truth


# Write the generated data out so it can be inspected before any values
# are deleted. Four files: the covariates, the outcome, the true
# coefficients, and the dependency map.
def _save(name, X, outcome, truth):
    folder = os.path.join(DATA_DIR, "generated")
    os.makedirs(folder, exist_ok=True)

    full = pd.concat([X, outcome], axis=1)
    full.to_csv(os.path.join(folder, f"{name}.csv"), index=False)

    #truth["beta"].rename("beta").to_csv(os.path.join(folder, f"{name}_beta.csv"))

    rows = []
    for col in X.columns:
        block = next(b for b, cols in truth["blocks"].items() if col in cols)
        dep   = truth["dependencies"].get(col, {})
        rows.append({
            "column": col,
            "block":  block,
            "parent": dep.get("parent", ""),
            "shape":  dep.get("shape", ""),
            "beta":   truth["beta"][col],
        })
    pd.DataFrame(rows).to_csv(os.path.join(folder, f"{name}_truth.csv"), index=False)

    print(f"  saved to {folder}/{name}.csv and {name}_truth.csv")


# Report what was generated, so the design can be checked rather than assumed.
def describe(X, outcome, truth):
    rows = []
    for block, cols in truth["blocks"].items():
        effects = [c for c in cols if truth["beta"][c] != 0]
        rows.append({
            "block":        block,
            "columns":      len(cols),
            "true_effects": len(effects),
            "mean_abs_corr": round(float(
                X[cols].corr().abs().values[np.triu_indices(len(cols), k=1)].mean()
            ), 3) if len(cols) > 1 else 0.0,
        })

    summary = pd.DataFrame(rows)
    print(f"  {len(X)} rows x {X.shape[1]} covariates, "
          f"{int(outcome['event'].sum())} events "
          f"({100 * outcome['event'].mean():.0f}%)")
    print(summary.to_string(index=False))
    return summary