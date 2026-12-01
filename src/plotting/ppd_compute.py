"""Expensive PPD-computation stages: everything that resamples from
spin_model/mass_model or evaluates them over a grid for every hyperposterior
draw. Nothing in this module touches matplotlib -- these functions return
plain numpy arrays / pandas DataFrames that the compute script saves as CSV
and the plot script (src/plotting/figures.py) later reads back in.

Moved out of the old makeThreeSubpopPlots.py / makeFourSubpopPlots.py
monoliths. Previously component_derived_spin_ppd_draws was computed twice per
run (once directly, once again inside the composite plot) -- callers here
should compute each band once and pass the resulting DataFrame to every plot
function that needs it.
"""
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp

from gravpop.models.utils import coerce_random_state, rng_choice, topological_sort
from gravpop import product

from .stats import hpd_array
from ..analysis.component_mass import ComponentMassContributions
from ..analysis import vectorized_sampler

# -----------------------------------------------------------------------------
# PPD sampling (ppds = full_model.sample(posteriors, oversample=...))
# -----------------------------------------------------------------------------


def _sample_conditional_mixture_aligned(model, hyper_samples, rng):
    """Sample mixture components that produce different auxiliary columns."""
    weights = np.asarray(model.mixing_model.weights_normalized(hyper_samples, hyper_samples))
    component_index = np.asarray([
        rng_choice(rng, len(model.component_models), p=weights[row])
        for row in range(len(hyper_samples))
    ])
    component_frames = []
    all_columns = []
    for models in model.component_models:
        accumulated = hyper_samples.copy()
        new_columns = []
        for component_model in topological_sort(models):
            sampled = component_model.sample(
                accumulated, oversample=1, random_state=rng
            ).reset_index(drop=True)
            for column in sampled.columns:
                accumulated[column] = sampled[column].values
                if column not in new_columns:
                    new_columns.append(column)
                if column not in all_columns:
                    all_columns.append(column)
        component_frames.append(accumulated[new_columns].reset_index(drop=True))

    result_columns = {}
    for column in all_columns:
        present = [frame[column] for frame in component_frames if column in frame]
        is_boolean = present and all(series.dtype == bool for series in present)
        values = (
            np.zeros(len(hyper_samples), dtype=bool)
            if is_boolean
            else np.full(len(hyper_samples), np.nan, dtype=float)
        )
        for index, frame in enumerate(component_frames):
            if column not in frame:
                continue
            mask = component_index == index
            values[mask] = frame.loc[mask, column].to_numpy()
        result_columns[column] = values
    result = pd.DataFrame(result_columns)
    for index, column in enumerate(model._component_label_cols()):
        result[column] = component_index == index
        result[f"{column}_var"] = weights[:, index]
    return result


def _sample_full_model_with_aligned_components(model, spin_model, hyper_samples, oversample, random_state):
    """Product-model sampler with an aligned conditional-mixture step.

    Fallback for models whose spin_model submodel raises
    "equal len keys and value" under the default .sample(...) path.
    """
    rng = coerce_random_state(random_state)
    accumulated = pd.concat([hyper_samples] * oversample, ignore_index=True)
    new_columns = []
    for submodel in topological_sort(model.models):
        if submodel is spin_model:
            sampled = _sample_conditional_mixture_aligned(submodel, accumulated, rng)
        else:
            sampled = submodel.sample(
                accumulated, oversample=1, random_state=rng
            ).reset_index(drop=True)
        for column in sampled.columns:
            accumulated[column] = sampled[column].values
            if column not in new_columns:
                new_columns.append(column)
    return accumulated[new_columns]


def sample_ppds(full_model, spin_model, posteriors, oversample, seed):
    """ppds = full_model.sample(posteriors, oversample=...), with aligned-component fallback."""
    try:
        return full_model.sample(posteriors, oversample=oversample, random_state=seed)
    except ValueError as error:
        if "equal len keys and value" not in str(error):
            raise
        return _sample_full_model_with_aligned_components(
            full_model, spin_model, posteriors, oversample, seed
        )


def split_by_component(ppds, n_components, indicator_column_template="chi_1_{}"):
    """Split a combined PPD DataFrame into one sub-DataFrame per component."""
    return [ppds[ppds[indicator_column_template.format(i)]] for i in range(n_components)]


def add_chi_eff_chi_p(samples):
    """Add standard BBH effective and precessing spin parameters to PPD samples."""
    derived_samples = []
    for sample in samples:
        sample = sample.copy()
        q = sample["mass_ratio"].to_numpy()
        chi_1 = sample["chi_1"].to_numpy()
        chi_2 = sample["chi_2"].to_numpy()
        cos_tilt_1 = sample["cos_tilt_1"].to_numpy()
        cos_tilt_2 = sample["cos_tilt_2"].to_numpy()
        sample["chi_eff"] = (chi_1 * cos_tilt_1 + q * chi_2 * cos_tilt_2) / (1.0 + q)
        chi_p_1 = chi_1 * np.sqrt(np.clip(1.0 - cos_tilt_1**2, 0.0, None))
        chi_p_2 = q * (4.0 * q + 3.0) / (4.0 + 3.0 * q) * chi_2 * np.sqrt(
            np.clip(1.0 - cos_tilt_2**2, 0.0, None)
        )
        sample["chi_p"] = np.maximum(chi_p_1, chi_p_2)
        derived_samples.append(sample)
    return derived_samples


def component_ppd_samples(full_model, spin_model, posteriors, n_components, oversample, seed):
    """Sample the PPD and return it as one DataFrame per component.

    Component k of the result corresponds to hyperparameter suffix
    component_letters[k] in `posteriors`, so the physical ordering is
    inherited from whatever frame you pass: give it the spin-relabeled `df`
    and the components come back in spin order; give it the raw `df_raw`
    and they come back in the sampler's original labels.
    """
    ppds = sample_ppds(full_model, spin_model, posteriors, oversample, seed)
    return add_chi_eff_chi_p(split_by_component(ppds, n_components))


# -----------------------------------------------------------------------------
# Fraction (eta) vs mass_1
# -----------------------------------------------------------------------------


def evaluate_fraction_ppd(frac_model, df_raw, m1_grid):
    """w0s[hyper_draw, mass_grid_point, component] = P(component | mass, draw)."""
    data = {"mass_1_source": jnp.asarray(m1_grid)}
    get_fraction_ppd = jax.vmap(lambda x: frac_model.weights_normalized(data, x))
    params = {k: jnp.array(df_raw[k].values) for k in df_raw.columns}
    return np.asarray(get_fraction_ppd(params))


def fraction_bands_to_frame(m1_grid, w0s, letters, alpha=0.1):
    """w0s (n_hyper, n_grid, n_components) -> tidy DataFrame of HPD bands.

    Columns: mass_1_source, then <letter>_lower/_median/_upper per component,
    in the same order as `letters`.
    """
    frame = {"mass_1_source": np.asarray(m1_grid)}
    for component_index, letter in enumerate(letters):
        lower, median, upper = hpd_array(w0s[:, :, component_index], alpha=alpha, axis=0)
        frame[f"{letter}_lower"] = lower
        frame[f"{letter}_median"] = median
        frame[f"{letter}_upper"] = upper
    return pd.DataFrame(frame)


# -----------------------------------------------------------------------------
# Component mass fractions and direct per-component sampling
#
# Every model here has the form
#     p(m1) p(z) sum_k eta_k(m1) p_k(q) p_k(chi_1, chi_2) p_k(cos_tilt_1, cos_tilt_2),
# i.e. only the mixing fractions depend on mass. So for one hyperposterior draw,
# the mass-marginalised distribution of mergers from component k is just
# p_k(q, spins), and the mass-marginalised population is
#     p(q, spins) = sum_k w_k p_k(q, spins),   w_k = int p(m1) eta_k(m1) dm1.
# Across the hyperposterior, mergers from component k come from draw Lambda
# with probability proportional to w_k(Lambda); sampling component k directly
# reproduces the full-model PPD split by component only if draws are weighted
# by w_k (checked: KS p ~ 0.5-0.8 weighted, p ~ 0.03 unweighted).
# -----------------------------------------------------------------------------


def component_mass_fractions(
    mass_model, mixing_model, posteriors, mass_limits=(3.0, 300.0), n_grid=600, chunk_size=2000,
):
    """w[draw, k] = int p(m1) eta_k(m1) dm1, normalised so each row sums to 1."""
    contributions = ComponentMassContributions(
        mass_model, mixing_model, *mass_limits, n_grid=n_grid, chunk_size=chunk_size,
    )
    return contributions.component_fractions(posteriors)


def mass_fractions_frame(weights, letters):
    return pd.DataFrame(weights, columns=[f"w_{letter}" for letter in letters])


def _sample_component_at_draws(spin_model, component_index, posteriors, draw_index, seed):
    """One sample of component k for each entry of draw_index (rows of posteriors)."""
    if len(draw_index) == 0:
        return pd.DataFrame()
    rows = posteriors.iloc[draw_index].reset_index(drop=True)
    model = product(spin_model.component_models[component_index])
    samples = model.sample(rows, oversample=1, random_state=seed).reset_index(drop=True)
    samples["hyper_index"] = np.asarray(draw_index)
    return samples


def direct_component_samples(spin_model, posteriors, weights, n_samples, seed):
    """Mass-marginalised PPD samples, per component and for the whole population.

    Component k: n_samples draws Lambda ~ w_k(Lambda) over the hyperposterior,
    then one sample from p_k(q, spins | Lambda). Equivalent to the full-model
    PPD rows labelled k, but with exactly n_samples per component however
    small that component's fraction is.

    Population: Lambda uniform over the hyperposterior, k ~ w(Lambda), then one
    sample from p_k. Equivalent to the full-model PPD marginalised over mass.

    Returns (component_frames, population_frame), with chi_eff/chi_p added.
    """
    rng = np.random.default_rng(seed)
    n_components = weights.shape[1]
    component_frames = []
    for k in range(n_components):
        p = weights[:, k] / weights[:, k].sum()
        draws = rng.choice(len(posteriors), size=n_samples, p=p)
        component_frames.append(
            _sample_component_at_draws(spin_model, k, posteriors, draws, seed + 1 + k)
        )

    draws = rng.integers(0, len(posteriors), size=n_samples)
    cumulative = np.cumsum(weights[draws], axis=1)
    chosen = (rng.random(n_samples)[:, None] > cumulative).sum(axis=1)
    chosen = np.minimum(chosen, n_components - 1)
    population_parts = []
    for k in range(n_components):
        part = _sample_component_at_draws(
            spin_model, k, posteriors, draws[chosen == k], seed + 101 + k
        )
        if len(part):
            population_parts.append(part.assign(component=k))
    population = pd.concat(population_parts, ignore_index=True)
    population = population.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    component_frames = add_chi_eff_chi_p(component_frames)
    population = add_chi_eff_chi_p([population])[0]
    return component_frames, population


# -----------------------------------------------------------------------------
# chi_eff / chi_p PPD bands (per component and whole population)
# -----------------------------------------------------------------------------


def _chi_eff_chi_p(samples):
    q = samples["mass_ratio"].to_numpy()
    chi_1, chi_2 = samples["chi_1"].to_numpy(), samples["chi_2"].to_numpy()
    cos_tilt_1, cos_tilt_2 = samples["cos_tilt_1"].to_numpy(), samples["cos_tilt_2"].to_numpy()
    chi_eff = (chi_1 * cos_tilt_1 + q * chi_2 * cos_tilt_2) / (1.0 + q)
    chi_p = np.maximum(
        chi_1 * np.sqrt(np.clip(1.0 - cos_tilt_1**2, 0.0, None)),
        q * (4.0 * q + 3.0) / (4.0 + 3.0 * q) * chi_2 * np.sqrt(np.clip(1.0 - cos_tilt_2**2, 0.0, None)),
    )
    return {"chi_eff": chi_eff, "chi_p": chi_p}


def component_derived_spin_ppd_draws(
    spin_model, posteriors, n_components, seed, samples_per_hyperposterior=10_000,
    n_hyper_draws=1000, n_bins=100, weights=None, chunk_size=100, sampler="jax",
):
    """Per-draw chi_eff/chi_p densities, per component and (with weights) overall.

    chi_eff and chi_p are functions of all five of (q, chi_1, chi_2, cos_tilt_1,
    cos_tilt_2), so the density for one hyperposterior draw is a histogram of
    Monte Carlo samples drawn from that draw's component model (spins and q are
    sampled first and then transformed; nothing is gridded before the
    transform). Each histogram needs many samples per bin or the quantile bands
    across draws come out as staircases: with S samples and bin width h the
    density is quantised in steps of 1/(S h). So this uses a random subset of
    n_hyper_draws hyperposterior draws (plenty for 5-95% bands) with
    samples_per_hyperposterior samples each, processed chunk_size draws at a time.

    `posteriors` should be the spin-relabelled frame. With `weights` (the
    (n_draw, n_components) output of component_mass_fractions) the population
    density for each draw, sum_k w_k p_k, is returned as well.

    sampler="jax" uses src/analysis/vectorized_sampler.py (GHK importance
    sampling, ~14x faster, validated against gravpop) for every component whose
    structure it supports, and gravpop's own .sample() otherwise;
    sampler="gravpop" always uses gravpop.

    Returns (grids, density_draws, population_draws): grids maps name -> bin
    edges; density_draws maps name -> list of (n_used, n_bins) arrays, one per
    component; population_draws maps name -> (n_used, n_bins) array, or is None.
    """
    grids = {
        "chi_eff": np.linspace(-1.0, 1.0, n_bins + 1),
        "chi_p": np.linspace(0.0, 1.0, n_bins + 1),
    }
    rng = np.random.default_rng(seed)
    n_total = len(posteriors)
    if n_hyper_draws is not None and n_hyper_draws < n_total:
        used = np.sort(rng.choice(n_total, size=n_hyper_draws, replace=False))
    else:
        used = np.arange(n_total)
    n_used = len(used)
    S = samples_per_hyperposterior

    density_draws = {name: [np.zeros((n_used, n_bins)) for _ in range(n_components)] for name in grids}
    for k in range(n_components):
        spec = None
        if sampler == "jax":
            try:
                spec = vectorized_sampler.component_spec(spin_model.component_models[k])
            except (NotImplementedError, TypeError) as error:
                print(f"  component {k}: JAX sampler unsupported ({error}); using gravpop")
        if spec is not None:
            key = jax.random.PRNGKey(seed + 1000 * k)
            for start in range(0, n_used, chunk_size):
                rows = used[start:start + chunk_size]
                key, subkey = jax.random.split(key)
                samples = vectorized_sampler.sample_component(subkey, posteriors.iloc[rows], spec, S)
                values = vectorized_sampler.chi_eff_chi_p(samples)
                for name, edges in grids.items():
                    density_draws[name][k][start:start + len(rows)] = (
                        vectorized_sampler.weighted_histogram_density(values[name], samples["weight"], edges)
                    )
            continue
        model = product(spin_model.component_models[k])
        for start in range(0, n_used, chunk_size):
            rows = used[start:start + chunk_size]
            chunk = posteriors.iloc[rows].reset_index(drop=True)
            samples = model.sample(chunk, oversample=S, random_state=seed + 1000 * k + start)
            values = _chi_eff_chi_p(samples)
            # .sample(oversample=S) tiles the draws: sample i belongs to draw i % len(chunk)
            draw_of_sample = np.tile(np.arange(len(chunk)), S)
            for name, edges in grids.items():
                width = edges[1] - edges[0]
                bins = np.clip(np.floor((values[name] - edges[0]) / width).astype(int), 0, n_bins - 1)
                counts = np.zeros((len(chunk), n_bins))
                np.add.at(counts, (draw_of_sample, bins), 1.0)
                density_draws[name][k][start:start + len(chunk)] = counts / (S * width)

    population_draws = None
    if weights is not None:
        w = np.asarray(weights)[used]
        population_draws = {
            name: sum(w[:, k:k + 1] * density_draws[name][k] for k in range(n_components))
            for name in grids
        }
    return grids, density_draws, population_draws


def component_derived_spin_ppd_bands_frame(grids, density_draws, letters, population_draws=None):
    """Reduce component_derived_spin_ppd_draws output to a tidy bands DataFrame.

    One row per (grid_name, bin_center); columns <letter>_lower/_median/_upper,
    plus population_lower/_median/_upper when population_draws is given.
    """
    rows = []
    for name, grid in grids.items():
        centers = 0.5 * (grid[:-1] + grid[1:])
        columns = {"grid_name": name, "bin_center": centers}
        series = list(zip(letters, density_draws[name]))
        if population_draws is not None:
            series.append(("population", population_draws[name]))
        for key, draws in series:
            lower, median, upper = np.quantile(draws, [0.05, 0.5, 0.95], axis=0)
            columns[f"{key}_lower"] = lower
            columns[f"{key}_median"] = median
            columns[f"{key}_upper"] = upper
        rows.append(pd.DataFrame(columns))
    return pd.concat(rows, ignore_index=True)


# -----------------------------------------------------------------------------
# Mass-ratio PPD (closed-form truncnorm; cheap, but centralized for uniformity)
# -----------------------------------------------------------------------------


def mass_ratio_ppd_bands_frame(posteriors, letters, q_grid=None, weights=None):
    """Per-component p(q) bands; with weights, also the population sum_k w_k p_k(q)."""
    from scipy.stats import truncnorm

    q_grid = np.linspace(0.01, 1.0, 400) if q_grid is None else np.asarray(q_grid)
    columns = {"q": q_grid}
    population = np.zeros((len(posteriors), len(q_grid))) if weights is not None else None
    for k, letter in enumerate(letters):
        mu = posteriors[f"mu_mass_ratio_{letter}"].to_numpy()[:, None]
        sigma = posteriors[f"sigma_mass_ratio_{letter}"].to_numpy()[:, None]
        density_draws = truncnorm.pdf(
            q_grid[None, :], (0.01 - mu) / sigma, (1.0 - mu) / sigma, loc=mu, scale=sigma,
        )
        if population is not None:
            population += np.asarray(weights)[:, k:k + 1] * density_draws
        lower, median, upper = np.quantile(density_draws, [0.05, 0.5, 0.95], axis=0)
        columns[f"{letter}_lower"] = lower
        columns[f"{letter}_median"] = median
        columns[f"{letter}_upper"] = upper
    if population is not None:
        lower, median, upper = np.quantile(population, [0.05, 0.5, 0.95], axis=0)
        columns["population_lower"] = lower
        columns["population_median"] = median
        columns["population_upper"] = upper
    return pd.DataFrame(columns)


# -----------------------------------------------------------------------------
# Mass-contribution PPD (p(m1, component) and p(m1))
# -----------------------------------------------------------------------------


def component_mass_contribution_density_draws(mass_model, mixing_model, posteriors, mass_grid):
    """p(m_1, component) and p(m_1) for every hyperposterior draw on mass_grid.

    Returns (joint, total) with shapes (D, N, K) and (D, N); total = sum_k joint,
    which equals p(m_1) because the eta_k sum to one.
    """
    mass_grid = np.asarray(mass_grid)
    contributions = ComponentMassContributions(
        mass_model, mixing_model, mass_grid.min(), mass_grid.max(), n_grid=len(mass_grid),
    )
    joint = contributions.evaluate({"mass_1_source": jnp.asarray(mass_grid)}, posteriors)  # (D, K, N)
    joint = np.moveaxis(joint, 1, 2)
    return joint, joint.sum(axis=-1)


def mass_contribution_bands_frame(
    mass_model, mixing_model, posteriors, letters, mass_limits=(3.0, 300.0), n_grid=500,
    alpha=0.1,
):
    contributions = ComponentMassContributions(mass_model, mixing_model, *mass_limits, n_grid=n_grid)
    mass_grid = np.asarray(contributions.grid["mass_1_source"])
    density_draws = np.moveaxis(contributions.evaluate(params=posteriors), 1, 2)  # (D, N, K)
    total_mass_density_draws = density_draws.sum(axis=-1)
    # HPD (minimum-width) interval, not the 5th/95th percentiles: these
    # per-mass densities are strongly skewed, so the equal-tailed interval
    # reports a wider range than the posterior actually supports. The interval
    # is computed on the density values themselves -- the log mass axis is
    # only how the result is plotted, and does not enter the interval.
    columns = {"mass_1_source": mass_grid}
    for component_index, letter in enumerate(letters):
        lower, median, upper = hpd_array(
            density_draws[:, :, component_index], alpha=alpha, axis=0
        )
        columns[f"{letter}_lower"] = lower
        columns[f"{letter}_median"] = median
        columns[f"{letter}_upper"] = upper
    total_lower, total_median, total_upper = hpd_array(
        total_mass_density_draws, alpha=alpha, axis=0
    )
    columns["total_lower"] = total_lower
    columns["total_median"] = total_median
    columns["total_upper"] = total_upper
    return pd.DataFrame(columns)


# -----------------------------------------------------------------------------
# High-spin cos(tilt) marginal bands
# -----------------------------------------------------------------------------


def tilt_marginal_posterior_band(
    posteriors, component_letter, tilt_index, x_grid, y_grid, chunk_size=500,
):
    """5/50/95% band of one cos(tilt) marginal of a component's tilt model.

    zeta * TG2D + (1 - zeta) * uniform on [-1,1]^2 (pure TG2D without zeta),
    evaluated on the (x_grid, y_grid) mesh for every hyperposterior draw and
    integrated over the other cos(tilt). Vectorised over draws with jax.vmap,
    chunk_size draws at a time.
    """
    from gravpop import compute_truncated_normal_pdf_on_samples

    gaussian_columns = [
        f"mu_cos_tilt_1_{component_letter}",
        f"mu_cos_tilt_2_{component_letter}",
        f"sigma_cos_tilt_1_{component_letter}",
        f"sigma_cos_tilt_2_{component_letter}",
    ]
    if any(column not in posteriors.columns for column in gaussian_columns):
        uniform_marginal = np.full(len(x_grid), 0.5)
        return uniform_marginal, uniform_marginal, uniform_marginal

    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid, indexing="ij")
    xy_points_1 = jnp.asarray(x_mesh.ravel())
    xy_points_2 = jnp.asarray(y_mesh.ravel())
    uniform_density_2d = 0.25

    rho_column = f"rho_cos_tilt_{component_letter}"
    zeta_column = f"zeta_cos_tilt_{component_letter}"
    n_draws = len(posteriors)
    columns = {
        "mu_1": posteriors[f"mu_cos_tilt_1_{component_letter}"].to_numpy(),
        "mu_2": posteriors[f"mu_cos_tilt_2_{component_letter}"].to_numpy(),
        "sigma_1": np.maximum(posteriors[f"sigma_cos_tilt_1_{component_letter}"].to_numpy(), 1e-6),
        "sigma_2": np.maximum(posteriors[f"sigma_cos_tilt_2_{component_letter}"].to_numpy(), 1e-6),
        "rho": (posteriors[rho_column].to_numpy() if rho_column in posteriors.columns
                else np.full(n_draws, 1e-6)),
        "zeta": (posteriors[zeta_column].to_numpy() if zeta_column in posteriors.columns
                 else np.ones(n_draws)),
    }

    def marginal(theta):
        gaussian = compute_truncated_normal_pdf_on_samples(
            x_1=xy_points_1, x_2=xy_points_2,
            mu_1=theta["mu_1"], mu_2=theta["mu_2"],
            sigma_1=theta["sigma_1"], sigma_2=theta["sigma_2"], rho=theta["rho"],
            a=[-1.0, -1.0], b=[1.0, 1.0],
        ).reshape(len(x_grid), len(y_grid))
        total = theta["zeta"] * gaussian + (1.0 - theta["zeta"]) * uniform_density_2d
        if tilt_index == 1:
            return jnp.trapezoid(total, jnp.asarray(y_grid), axis=1)
        return jnp.trapezoid(total, jnp.asarray(x_grid), axis=0)

    batched = jax.jit(jax.vmap(marginal))
    density_draws = np.concatenate([
        np.asarray(batched({k: jnp.asarray(v[start:start + chunk_size]) for k, v in columns.items()}))
        for start in range(0, n_draws, chunk_size)
    ])
    lower, median, upper = np.quantile(density_draws, [0.05, 0.5, 0.95], axis=0)
    return lower, median, upper


def high_spin_tilt_bands_frame(posteriors, high_spin_letter, tilt_grid=None):
    tilt_grid = np.linspace(-1.0, 1.0, 200) if tilt_grid is None else np.asarray(tilt_grid)
    lower_1, median_1, upper_1 = tilt_marginal_posterior_band(
        posteriors, component_letter=high_spin_letter, tilt_index=1, x_grid=tilt_grid, y_grid=tilt_grid
    )
    lower_2, median_2, upper_2 = tilt_marginal_posterior_band(
        posteriors, component_letter=high_spin_letter, tilt_index=2, x_grid=tilt_grid, y_grid=tilt_grid
    )
    return pd.DataFrame({
        "cos_tilt": tilt_grid,
        "tilt1_lower": lower_1, "tilt1_median": median_1, "tilt1_upper": upper_1,
        "tilt2_lower": lower_2, "tilt2_median": median_2, "tilt2_upper": upper_2,
    })
