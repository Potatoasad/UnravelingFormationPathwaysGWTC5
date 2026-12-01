"""Vectorised JAX sampler for one mixture component's q / spin model.

Replaces gravpop's per-model .sample() (~70k samples/s) where we only need
per-hyperposterior-draw *densities* (the chi_eff / chi_p PPD bands): many
Monte Carlo samples for each of many draws, all at once on a (draw, sample)
grid.

Component model (every model in models/final), with bounds read from gravpop:

    chi_1, chi_2           TG2D(mu_chi_1, sigma_chi_1, mu_chi_2, sigma_chi_2, rho_chi) on [0,1]^2
    cos_tilt_1, cos_tilt_2 zeta TG2D(mu_cos_tilt_*, sigma_cos_tilt_*, rho_cos_tilt)
                           + (1 - zeta) Uniform, on [-1,1]^2
    mass_ratio             TG1D(mu_mass_ratio, sigma_mass_ratio) on [0.01, 1]

Everything runs in JAX's default float32 (the global x64 setting is never
touched). Truncated normals are drawn by inverse CDF after reflecting the
interval into the lower tail, where ndtr keeps relative precision; only a
truncation more than ~13 sigma from the mean underflows, and then the sample
sits on the boundary, which is where that distribution's mass is anyway.

Truncated bivariate normals use GHK proposals: x_1 from its 1-D truncated
normal, x_2 | x_1 from the conditional truncated normal. The raw weight is
r = P(a_2 < X_2 < b_2 | x_1), and E_proposal[r] = Z_2 / Z_1 (bivariate over
univariate box probability). Dividing r by its mean over the draw's samples
therefore gives the importance weight TG2D / proposal without ever evaluating
the bivariate normal CDF -- Z_2 is estimated from the same samples (a ratio
estimator, bias O(1/n_samples)). With rho ~ 0 the weights are all ~1.

For the tilt mixture the branch (Gaussian vs uniform) is drawn exactly with
probability zeta; Gaussian-branch samples carry the GHK weight normalised
over that draw's Gaussian-branch samples, uniform ones carry weight 1.

Samples come back weighted: use the weights (they average to ~1 per draw) for
histograms/expectations, or resample by them for unweighted draws.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import log_ndtr, ndtr, ndtri

_SIGMA_FLOOR = 1e-6


# -----------------------------------------------------------------------------
# Component specification, read off (and checked against) gravpop's models
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentSpec:
    mag_names: tuple        # (mu_1, sigma_1, mu_2, sigma_2, rho)
    mag_bounds: tuple       # ((a_1, a_2), (b_1, b_2))
    mag_fixed_rho: float | None
    tilt_names: tuple       # (mu_1, sigma_1, mu_2, sigma_2, rho)
    tilt_bounds: tuple
    tilt_fixed_rho: float | None
    zeta_name: str | None   # Gaussian-branch weight; None -> pure TG2D
    q_names: tuple          # (mu, sigma)
    q_bounds: tuple         # (a, b)

    @property
    def hyper_var_names(self):
        names = [*self.mag_names, *self.tilt_names, *self.q_names]
        if self.zeta_name:
            names.append(self.zeta_name)
        fixed = {self.mag_names[4]: self.mag_fixed_rho, self.tilt_names[4]: self.tilt_fixed_rho}
        return [n for n in names if fixed.get(n) is None]


def _bounds2d(model):
    a, b = (np.asarray(x, dtype=float) for x in (model.a, model.b))
    return (float(a[0]), float(a[1])), (float(b[0]), float(b[1]))


def _tg2d_parts(model):
    """(names, bounds, fixed_rho) of a TG2D, possibly wrapped in FixedParameters."""
    fixed = dict(getattr(model, "fixed_parameters", {}) or {})
    inner = getattr(model, "model", model)
    if type(inner).__name__ != "TruncatedGaussian2DAnalytic":
        raise TypeError(f"expected TruncatedGaussian2DAnalytic, got {type(inner).__name__}")
    names = tuple(inner.hyper_var_names)
    rho = fixed.get(names[4])
    unexpected = set(fixed) - {names[4]}
    if unexpected:
        raise NotImplementedError(f"fixed parameters other than rho are not supported: {unexpected}")
    return names, _bounds2d(inner), (None if rho is None else float(rho))


def component_spec(component_models):
    """Build a ComponentSpec from one entry of spin_model.component_models.

    Raises if the component is not the magnitude TG2D x tilt (TG2D [+ uniform])
    x mass-ratio TG1D structure this sampler implements.
    """
    by_vars = {tuple(m.var_names): m for m in component_models}
    expected = {("chi_1", "chi_2"), ("cos_tilt_1", "cos_tilt_2"), ("mass_ratio",)}
    if set(by_vars) != expected:
        raise NotImplementedError(f"unsupported component structure: {sorted(by_vars)}")

    mag_names, mag_bounds, mag_rho = _tg2d_parts(by_vars[("chi_1", "chi_2")])

    tilt = by_vars[("cos_tilt_1", "cos_tilt_2")]
    zeta_name = None
    if type(tilt).__name__ == "MixtureAnalytic":
        gaussian, uniform = tilt.models
        if type(uniform).__name__ != "Uniform2DAnalytic":
            raise NotImplementedError("tilt mixture's second component must be Uniform2DAnalytic")
        if _bounds2d(uniform) != _bounds2d(gaussian):
            raise NotImplementedError("tilt mixture components must share bounds")
        (zeta_name,) = tilt.mixture_hyper_var_names
        tilt = gaussian
    tilt_names, tilt_bounds, tilt_rho = _tg2d_parts(tilt)

    q = by_vars[("mass_ratio",)]
    if type(q).__name__ != "TruncatedGaussian1D":
        raise NotImplementedError(f"unsupported mass-ratio model {type(q).__name__}")
    return ComponentSpec(
        mag_names=mag_names, mag_bounds=mag_bounds, mag_fixed_rho=mag_rho,
        tilt_names=tilt_names, tilt_bounds=tilt_bounds, tilt_fixed_rho=tilt_rho,
        zeta_name=zeta_name, q_names=tuple(q.hyper_var_names),
        q_bounds=(float(q.a), float(q.b)),
    )


# -----------------------------------------------------------------------------
# Truncated normals (float32; robust in both tails by reflecting to the left one)
# -----------------------------------------------------------------------------


def _truncnorm_std(key, alpha, beta):
    """Standard normal truncated to [alpha, beta], by inverse CDF."""
    flip = alpha > 0  # work in the lower tail, where ndtr keeps precision
    lo = jnp.where(flip, -beta, alpha)
    hi = jnp.where(flip, -alpha, beta)
    u = jax.random.uniform(key, jnp.shape(lo), dtype=lo.dtype)
    p_lo, p_hi = ndtr(lo), ndtr(hi)
    z = ndtri(p_lo + u * (p_hi - p_lo))
    z = jnp.clip(z, lo, hi)
    return jnp.where(flip, -z, z)


def _log_interval_prob(alpha, beta):
    """log P(alpha < Z < beta) for standard normal Z, stable in both tails."""
    flip = alpha > 0
    lo = jnp.where(flip, -beta, alpha)
    hi = jnp.where(flip, -alpha, beta)
    log_hi, log_lo = log_ndtr(hi), log_ndtr(lo)
    return log_hi + jnp.log1p(-jnp.exp(jnp.minimum(log_lo - log_hi, -1e-12)))


def _truncnorm(key, mu, sigma, a, b, shape):
    sigma = jnp.maximum(sigma, _SIGMA_FLOOR)
    alpha = jnp.broadcast_to((a - mu) / sigma, shape)
    beta = jnp.broadcast_to((b - mu) / sigma, shape)
    return mu + sigma * _truncnorm_std(key, alpha, beta)


def _tg2d_ghk(key, mu_1, sigma_1, mu_2, sigma_2, rho, bounds, n_samples):
    """GHK samples of a TG2D for one draw: (x_1, x_2, log raw weight), each (n_samples,)."""
    (a_1, a_2), (b_1, b_2) = bounds
    sigma_1 = jnp.maximum(sigma_1, _SIGMA_FLOOR)
    sigma_2 = jnp.maximum(sigma_2, _SIGMA_FLOOR)
    rho = jnp.clip(rho, -0.999999, 0.999999)
    k1, k2 = jax.random.split(key)
    shape = (n_samples,)
    x_1 = _truncnorm(k1, mu_1, sigma_1, a_1, b_1, shape)
    cond_mu = mu_2 + rho * sigma_2 / sigma_1 * (x_1 - mu_1)
    cond_sigma = jnp.maximum(sigma_2 * jnp.sqrt(1.0 - rho**2), _SIGMA_FLOOR)
    alpha, beta = (a_2 - cond_mu) / cond_sigma, (b_2 - cond_mu) / cond_sigma
    x_2 = cond_mu + cond_sigma * _truncnorm_std(k2, alpha, beta)
    return x_1, x_2, _log_interval_prob(alpha, beta)


def _normalise(log_raw, mask=None):
    """exp(log_raw) / mean over the (masked) samples; 1 where masked out."""
    if mask is None:
        mask = jnp.ones_like(log_raw, dtype=bool)
    shift = jnp.max(jnp.where(mask, log_raw, -jnp.inf))
    shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
    raw = jnp.where(mask, jnp.exp(log_raw - shift), 0.0)
    mean = raw.sum() / jnp.maximum(mask.sum(), 1)
    return jnp.where(mask, raw / jnp.where(mean > 0, mean, 1.0), 1.0)


def _sample_one_draw(key, theta, spec, n_samples):
    """All variables for one hyperposterior draw; theta maps name -> scalar."""
    k_mag, k_tilt, k_branch, k_uniform, k_q = jax.random.split(key, 5)

    def rho(names, fixed):
        return fixed if fixed is not None else theta[names[4]]

    m = spec.mag_names
    chi_1, chi_2, log_r_mag = _tg2d_ghk(
        k_mag, theta[m[0]], theta[m[1]], theta[m[2]], theta[m[3]],
        rho(m, spec.mag_fixed_rho), spec.mag_bounds, n_samples,
    )
    weight = _normalise(log_r_mag)

    t = spec.tilt_names
    ct_1, ct_2, log_r_tilt = _tg2d_ghk(
        k_tilt, theta[t[0]], theta[t[1]], theta[t[2]], theta[t[3]],
        rho(t, spec.tilt_fixed_rho), spec.tilt_bounds, n_samples,
    )
    if spec.zeta_name is None:
        weight = weight * _normalise(log_r_tilt)
    else:
        gaussian = jax.random.uniform(k_branch, (n_samples,)) < theta[spec.zeta_name]
        (lo_1, lo_2), (hi_1, hi_2) = spec.tilt_bounds
        u = jax.random.uniform(k_uniform, (2, n_samples), dtype=ct_1.dtype)
        ct_1 = jnp.where(gaussian, ct_1, lo_1 + (hi_1 - lo_1) * u[0])
        ct_2 = jnp.where(gaussian, ct_2, lo_2 + (hi_2 - lo_2) * u[1])
        weight = weight * _normalise(log_r_tilt, mask=gaussian)

    q = _truncnorm(k_q, theta[spec.q_names[0]], theta[spec.q_names[1]], *spec.q_bounds, (n_samples,))
    return {"chi_1": chi_1, "chi_2": chi_2, "cos_tilt_1": ct_1, "cos_tilt_2": ct_2,
            "mass_ratio": q, "weight": weight}


def sample_component(key, params, spec, n_samples):
    """Weighted samples of one component for every draw in params.

    params: {name: (D,) array} (a DataFrame works too). Returns {variable:
    (D, n_samples) array}, including 'weight' (average ~1 per draw).
    """
    theta = {n: jnp.asarray(np.asarray(params[n]), dtype=jnp.float32) for n in spec.hyper_var_names}
    n_draws = len(next(iter(theta.values())))
    keys = jax.random.split(key, n_draws)
    out = _sample_draws(keys, theta, spec, n_samples)
    return {k: np.asarray(v) for k, v in out.items()}


def _sample_draws_impl(keys, theta, spec, n_samples):
    return jax.vmap(lambda k, th: _sample_one_draw(k, th, spec, n_samples))(keys, theta)


_sample_draws = jax.jit(_sample_draws_impl, static_argnums=(2, 3))


# -----------------------------------------------------------------------------
# Derived spins and per-draw weighted histograms
# -----------------------------------------------------------------------------


def chi_eff_chi_p(samples):
    q, chi_1, chi_2 = samples["mass_ratio"], samples["chi_1"], samples["chi_2"]
    ct_1, ct_2 = samples["cos_tilt_1"], samples["cos_tilt_2"]
    chi_eff = (chi_1 * ct_1 + q * chi_2 * ct_2) / (1.0 + q)
    chi_p = np.maximum(
        chi_1 * np.sqrt(np.clip(1.0 - ct_1**2, 0.0, None)),
        q * (4.0 * q + 3.0) / (4.0 + 3.0 * q) * chi_2 * np.sqrt(np.clip(1.0 - ct_2**2, 0.0, None)),
    )
    return {"chi_eff": chi_eff, "chi_p": chi_p}


def weighted_histogram_density(values, weights, edges):
    """Per-draw density histograms: values/weights (D, S) -> (D, n_bins)."""
    n_draws, n_bins = values.shape[0], len(edges) - 1
    width = edges[1] - edges[0]
    bins = np.clip(np.floor((values - edges[0]) / width).astype(np.int64), 0, n_bins - 1)
    flat = (np.arange(n_draws)[:, None] * n_bins + bins).ravel()
    counts = np.bincount(flat, weights=np.asarray(weights, dtype=float).ravel(),
                         minlength=n_draws * n_bins).reshape(n_draws, n_bins)
    return counts / (weights.sum(axis=1, keepdims=True) * width)
