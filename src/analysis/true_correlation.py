import numpy as np
import pandas as pd

global HAS_BEEN_EVALED 

HAS_BEEN_EVALED = False

eval_string = """
using Pkg;
# TruncatedGaussianMixtures is NOT added here: juliapkg already pins the GitHub
# jax-backend branch, and Pkg.add swaps in the registered release, which breaks
# (MethodError: log_mvnormcdf). Repair with juliapkg.resolve(force=True).
Pkg.add(["Distributions", "DataFrames", "ProgressMeter", "StatsBase"])
using Distributions
using TruncatedGaussianMixtures
using DataFrames
using ProgressMeter
using StatsBase

make_trunc_norm(μ1, σ1, μ2, σ2, ρ; a=[0.0, 0.0], b=[1.0, 1.0]) = TruncatedMvNormal(MvNormal([μ1, μ2], [σ1^2 σ1*σ2*ρ; σ1*σ2*ρ σ2^2]), a, b);

function get_moments(μ1, σ1, μ2, σ2, ρ; a=[0.0, 0.0], b=[1.0, 1.0])
    M1, M2 = TruncatedGaussianMixtures.moments(make_trunc_norm(μ1, σ1, μ2, σ2, ρ; a=a, b=b));
    Σ = M2 - M1 * M1';
    corr = Σ[1,2]/sqrt(Σ[1,1]*Σ[2,2])
    return [M1[1], M1[2], sqrt(Σ[1,1]), sqrt(Σ[2,2]), corr]
end

function get_correlation(μ1, σ1, μ2, σ2, ρ; a=[0.0, 0.0], b=[1.0, 1.0])
    get_moments(μ1, σ1, μ2, σ2, ρ; a=a, b=b)[5]
end

function get_moments(μ1::AbstractVector, σ1::AbstractVector, μ2::AbstractVector, σ2::AbstractVector, ρ::AbstractVector; a=[0.0, 0.0], b=[1.0, 1.0])
    n = length(μ1)
    result = zeros(n, 5)
    @showprogress for i in 1:n
        result[i, :] = get_moments(μ1[i], σ1[i], μ2[i], σ2[i], ρ[i]; a=a, b=b)
    end
    return result
end

function get_correlation(μ1::AbstractVector, σ1::AbstractVector, μ2::AbstractVector, σ2::AbstractVector, ρ::AbstractVector; a=[0.0, 0.0], b=[1.0, 1.0])
    get_moments(μ1, σ1, μ2, σ2, ρ; a=a, b=b)[:, 5]
end

function get_true_correlations(df; cols=[:mu_chi_1_at_0, :sigma_chi_1_at_0, :mu_chi_2_at_0, :sigma_chi_2_at_0, :rho_chi_1], a=[0.0, 0.0], b=[1.0, 1.0])
    df_prior = DataFrame();
    N = nrow(df);
    for col in cols
        if occursin("rho", string(col))
            df_prior[!, col] = 2 .* rand(N) .- 1
        else
            df_prior[!, col] = rand(N);
        end
    end

    corrs = zeros(N)
    corrs_prior = zeros(N)
    @showprogress for (i,x) in enumerate(eachrow(df))
        corrs[i] = get_correlation([df[i, col] for col in cols]...; a=a, b=b)
        corrs_prior[i] = get_correlation([df_prior[i, col] for col in cols]...; a=a,b=b)
    end
    df[!, :correlation_true] = corrs;
    df_prior[! ,:correlation_true] = corrs_prior;

    df, df_prior
end

(x, cols) -> get_true_correlations(DataFrame(x); cols=Symbol.(cols), a=[0.0, 0.0], b=[1.0, 1.0])
"""

def _ensure_julia_ready():
    global HAS_BEEN_EVALED
    from truncatedgaussianmixtures import jl
    from truncatedgaussianmixtures import juliacall
    if not HAS_BEEN_EVALED:
        print("Importing truncatedgaussianmixtures, install it if you want to use this function")
        jl.seval(eval_string)
        HAS_BEEN_EVALED = True
    return jl, juliacall


def get_correlations(mu1, sig1, mu2, sig2, rho, a=[0.0, 0.0], b=[1.0, 1.0]):
    jl, juliacall = _ensure_julia_ready()
    a = juliacall.convert(juliacall.Main.Array, np.array(a));
    b = juliacall.convert(juliacall.Main.Array, np.array(b));
    corrs = juliacall.Main.get_correlation(juliacall.convert(juliacall.Main.Array, mu1), juliacall.convert(juliacall.Main.Array, sig1),
                                           juliacall.convert(juliacall.Main.Array, mu2), juliacall.convert(juliacall.Main.Array, sig2),
                                           juliacall.convert(juliacall.Main.Array, rho), a=a, b=b)
    return corrs


def get_moments(mu1, sig1, mu2, sig2, rho, a=[0.0, 0.0], b=[1.0, 1.0]):
    """(E[X1], E[X2], sqrt(Var[X1]), sqrt(Var[X2]), correlation) of the 2D
    truncated Gaussian with the given parameters, vectorized over draws.

    Same Julia backend as `get_correlations` (juliacall/PythonCall.jl; see
    that function's docstring for the JULIA_DEPOT_PATH setup it needs). `a`/
    `b` are the truncation bounds, e.g. [0, 0]/[1, 1] for spin magnitude,
    [-1, -1]/[1, 1] for cos(tilt).
    """
    jl, juliacall = _ensure_julia_ready()
    a = juliacall.convert(juliacall.Main.Array, np.array(a));
    b = juliacall.convert(juliacall.Main.Array, np.array(b));
    moments = juliacall.Main.get_moments(juliacall.convert(juliacall.Main.Array, mu1), juliacall.convert(juliacall.Main.Array, sig1),
                                         juliacall.convert(juliacall.Main.Array, mu2), juliacall.convert(juliacall.Main.Array, sig2),
                                         juliacall.convert(juliacall.Main.Array, rho), a=a, b=b)
    moments = np.asarray(moments)
    return moments[:, 0], moments[:, 1], moments[:, 2], moments[:, 3], moments[:, 4]


_MOMENT_VARIABLE_BOUNDS = {
    "chi": (0.0, 1.0),
    "cos_tilt": (-1.0, 1.0),
}


def compute_true_moments(df, component_letters, variable="cos_tilt"):
    """True (E[X1], E[X2], std[X1], std[X2], correlation) of each component's
    2D truncated-Gaussian hyperposterior, for `variable` in {"chi", "cos_tilt"}.

    `rho_<variable>_<letter>` is the model's correlation *parameter*; truncating
    to the variable's physical support ([0, 1] for chi, [-1, 1] for cos_tilt)
    warps the correlation -- and, less obviously, the marginal means/stds --
    away from mu/sigma. This computes the real moments via `get_moments`.

    Returns {"E_<variable>_1_<letter>": array, "E_<variable>_2_<letter>": array,
    "std_<variable>_1_<letter>": array, "std_<variable>_2_<letter>": array,
    "true_correlation_<variable>_<letter>": array} for every letter whose
    mu/sigma/rho columns are present in `df`. Call after relabelling, so
    column <letter> lines up with the physical (spin-ordered) component.
    """
    if variable not in _MOMENT_VARIABLE_BOUNDS:
        raise ValueError(f"variable must be one of {sorted(_MOMENT_VARIABLE_BOUNDS)}, got {variable!r}")
    low, high = _MOMENT_VARIABLE_BOUNDS[variable]

    result = {}
    for letter in component_letters:
        required = [
            f"mu_{variable}_1_{letter}", f"sigma_{variable}_1_{letter}",
            f"mu_{variable}_2_{letter}", f"sigma_{variable}_2_{letter}",
            f"rho_{variable}_{letter}",
        ]
        if not all(column in df.columns for column in required):
            continue
        mu1, sig1, mu2, sig2, rho = (df[column].to_numpy(dtype=float) for column in required)
        e1, e2, std1, std2, corr = get_moments(mu1, sig1, mu2, sig2, rho, a=[low, low], b=[high, high])
        result[f"E_{variable}_1_{letter}"] = np.asarray(e1)
        result[f"E_{variable}_2_{letter}"] = np.asarray(e2)
        result[f"std_{variable}_1_{letter}"] = np.asarray(std1)
        result[f"std_{variable}_2_{letter}"] = np.asarray(std2)
        result[f"true_correlation_{variable}_{letter}"] = np.asarray(corr)
    return result


def prior_true_correlation_samples(priors, component_letters, variable="cos_tilt", n_samples=10_000, seed=None):
    """True correlation induced by the flat prior alone -- the "what would
    this look like with no data" baseline to compare a component's posterior
    `true_correlation_<variable>_<letter>` (see `compute_true_moments`)
    against, so you can tell whether the posterior has actually learned a
    correlation or just reproduced what a random draw from the prior gives.

    Draws `n_samples` independent (mu1, sigma1, mu2, sigma2, rho) uniformly
    from each hyperparameter's own prior bounds -- read straight off `priors`
    (a run's `run["priors"]`, numpyro Uniform distributions), not hardcoded,
    so this follows whatever bounds that run's model file actually used --
    then computes the true correlation of the resulting truncated 2D
    distribution via `get_moments`.

    Returns {"prior_true_correlation_<variable>_<letter>": array} for every
    letter whose mu/sigma/rho prior entries are present in `priors`.
    """
    if variable not in _MOMENT_VARIABLE_BOUNDS:
        raise ValueError(f"variable must be one of {sorted(_MOMENT_VARIABLE_BOUNDS)}, got {variable!r}")
    low, high = _MOMENT_VARIABLE_BOUNDS[variable]
    rng = np.random.default_rng(seed)

    result = {}
    for letter in component_letters:
        keys = [
            f"mu_{variable}_1_{letter}", f"sigma_{variable}_1_{letter}",
            f"mu_{variable}_2_{letter}", f"sigma_{variable}_2_{letter}",
            f"rho_{variable}_{letter}",
        ]
        if not all(key in priors for key in keys):
            continue
        mu1, sig1, mu2, sig2, rho = (
            rng.uniform(float(priors[key].low), float(priors[key].high), size=n_samples)
            for key in keys
        )
        _, _, _, _, corr = get_moments(mu1, sig1, mu2, sig2, rho, a=[low, low], b=[high, high])
        result[f"prior_true_correlation_{variable}_{letter}"] = np.asarray(corr)
    return result