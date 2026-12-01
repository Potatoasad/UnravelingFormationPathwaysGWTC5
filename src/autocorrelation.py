"""Integrated autocorrelation time (IAT) estimates for MCMC chains.

Used by combine_seeds.py (--thin auto) and scripts/diagnose_seed_chains.py.

The IAT tau of a trace is 1 + 2 * sum_k rho(k), summed with Sokal's adaptive
window: stop at the first lag M with M >= c * tau(M) (c = 5). Keeping every
ceil(tau)-th draw leaves roughly independent samples.

The estimate needs the chain to be much longer than tau (emcee suggests
N > 50 tau). When the window is never reached the returned tau is only a lower
bound; `iat_report` flags that case.
"""

import math

import numpy as np

SOKAL_C = 5.0
MIN_CHAIN_LENGTH_IN_TAU = 50


def autocorrelation(values, max_lag=None):
    """Normalised FFT autocorrelation of a 1-D trace; None for a constant trace."""
    values = np.asarray(values, dtype=float)
    centered = values - values.mean()
    variance = np.dot(centered, centered)
    if not np.isfinite(variance) or variance <= 0:
        return None
    fft_values = np.fft.rfft(centered, n=2 * len(values))
    acf = np.fft.irfft(fft_values * np.conjugate(fft_values), n=2 * len(values))[: len(values)]
    acf /= acf[0]
    if max_lag is None:
        return acf
    return acf[: min(max_lag + 1, len(acf))]


def integrated_autocorrelation_time(acf, c=SOKAL_C, return_window_found=False):
    """Sokal-window IAT from an autocorrelation; NaN for constant/invalid traces.

    With return_window_found=True, also return whether the Sokal window was
    reached. If it was not, tau is a lower bound (the chain is too short).
    """
    if acf is None or len(acf) < 2:
        return (np.nan, False) if return_window_found else np.nan
    cumulative_tau = np.maximum(1.0 + 2.0 * np.cumsum(acf[1:]), 1.0)
    windows = np.arange(1, len(cumulative_tau) + 1)
    valid = np.flatnonzero(windows >= c * cumulative_tau)
    found = len(valid) > 0
    tau = float(cumulative_tau[valid[0]] if found else cumulative_tau[-1])
    return (tau, found) if return_window_found else tau


def iat_report(chains_by_parameter):
    """Worst IAT over parameters and chains.

    chains_by_parameter: {name: array of shape (n_chain, n_draw)}.
    Returns a dict with the worst tau, the parameter that set it, whether that
    estimate is trustworthy, and the suggested thinning step ceil(tau).
    """
    worst = {"tau": np.nan, "parameter": None, "window_found": True, "n_draw": None}
    for name, chains in chains_by_parameter.items():
        for trace in np.atleast_2d(chains):
            tau, found = integrated_autocorrelation_time(
                autocorrelation(trace), return_window_found=True
            )
            if np.isfinite(tau) and (worst["parameter"] is None or tau > worst["tau"]):
                worst = {"tau": tau, "parameter": name, "window_found": found,
                         "n_draw": len(trace)}
    tau, n_draw = worst["tau"], worst["n_draw"]
    worst["thin"] = max(1, math.ceil(tau)) if np.isfinite(tau) else 1
    worst["reliable"] = bool(
        np.isfinite(tau) and worst["window_found"] and n_draw >= MIN_CHAIN_LENGTH_IN_TAU * tau
    )
    return worst
