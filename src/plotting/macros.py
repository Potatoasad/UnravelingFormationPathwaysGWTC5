"""Assemble the LaTeX-macro-ready summary numbers written to macros.json.

Parameterized over component_letters throughout -- the old makeFourSubpopPlots.py
hardcoded labels = ["a", "b", "c"] here even for its 4-component runs, so
component "d"'s macros were silently never computed. Passing the real
component_letters fixes that as a natural side effect of sharing this module.

Every number is rendered by `MacroRenderer`, which keys per-macro formatting
overrides on the macro's dotted path in macros.json -- so a caller can ask for
extra precision on individual entries without changing any of the defaults:

    overrides = {
        "subpop_hyperposteriors.a.mu.chi_1": {"uncertainty_digits": 2},
        "fraction_at_masses.fraction_at_mass_35.C": {"uncertainty_digits": 2},
    }
    assemble_all_macros(..., overrides=overrides)
"""
import numpy as np

from .stats import hpd_array

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

DEFAULT_RENDERING = {"uncertainty_digits": 1, "use_sci": False}


class MacroRenderer:
    """Format (low, median, high) triples, honouring per-macro overrides.

    `overrides` maps a macro's dotted path in macros.json -- e.g.
    "subpop_hyperposteriors.a.mu.chi_1" or
    "fraction_at_masses.fraction_at_mass_35.C" -- to keyword arguments for
    print_ranges_precision. Anything not named there uses DEFAULT_RENDERING.

    Paths that never match a rendered macro are reported by `unused()`, so a
    typo in an override key surfaces instead of silently doing nothing.
    """

    def __init__(self, overrides=None):
        self.overrides = dict(overrides or {})
        self.used = set()

    def __call__(self, hpd_tuple, path):
        from src import print_ranges_precision

        override = self.overrides.get(path)
        if override is not None:
            self.used.add(path)
        return print_ranges_precision(*hpd_tuple, **{**DEFAULT_RENDERING, **(override or {})})

    def unused(self):
        return sorted(set(self.overrides) - self.used)


def _closest_mass_index(m, m1s):
    return np.argmin(np.abs(np.asarray(m1s) - m))


def get_hpd_at_mass(m1, m1s, w0s, alpha=0.1, path_prefix="", render=None):
    """w0s: (n_hyper, n_grid, n_components), physically ordered."""
    render = render or MacroRenderer()

    mass_hpd = {}
    m1_index = _closest_mass_index(m1, m1s)
    n_components = w0s.shape[-1]
    for i in range(n_components):
        eta_traces_i = w0s[:, m1_index, i]
        hpd_tuple = hpd_array(eta_traces_i, alpha=alpha, axis=0)
        mass_hpd[ALPHABET[i]] = render(hpd_tuple, f"{path_prefix}.{ALPHABET[i]}")

    # "spinning"/"fast" sum the raw per-draw fractions *before* taking the HPD,
    # not the already-rendered per-component HPDs -- components like C and D
    # can be individually consistent with zero yet anticorrelated, so their
    # sum can sit clearly above zero even though neither alone does.
    eta_traces_all = w0s[:, m1_index, :]
    if n_components >= 2:
        spinning = 1.0 - eta_traces_all[:, 0]
        mass_hpd["spinning"] = render(hpd_array(spinning, alpha=alpha, axis=0), f"{path_prefix}.spinning")
    if n_components >= 3:
        fast = 1.0 - eta_traces_all[:, 0] - eta_traces_all[:, 1]
        mass_hpd["fast"] = render(hpd_array(fast, alpha=alpha, axis=0), f"{path_prefix}.fast")

    return mass_hpd


def fractions_at_masses(m1s, w0s, masses=(10, 20, 35, 60), alpha=0.1, render=None):
    render = render or MacroRenderer()
    result = {}
    for mass in masses:
        key = f"fraction_at_mass_{int(mass)}"
        result[key] = get_hpd_at_mass(
            mass, m1s, w0s, alpha=alpha,
            path_prefix=f"fraction_at_masses.{key}", render=render,
        )
    return result


def mass_breaks_and_ranges(df, render=None):
    """Formatted break-mass HPDs, plus the Flat/Transition regime range strings."""
    render = render or MacroRenderer()

    break_point_col_names = sorted(
        (c for c in df.columns if "spin_fraction_break_mass_" in c),
        key=lambda c: int(c.rsplit("_", 1)[1]),
    )
    if not break_point_col_names:
        return [], {"Flat": [], "Transition": []}

    mass_breaks = [
        render(hpd_array(df[col], alpha=0.1), f"mass_breakpoints.{index}")
        for index, col in enumerate(break_point_col_names)
    ]

    flat_or_transition = ["Flat"] + ["Transition", "Flat"] * len(break_point_col_names)
    ranges = {"Flat": [], "Transition": []}

    ranges[flat_or_transition[0]].append(f"<{mass_breaks[0]}")
    for i in range(1, len(break_point_col_names)):
        ranges[flat_or_transition[i]].append(f"{mass_breaks[i - 1]} - {mass_breaks[i]}")
    ranges[flat_or_transition[len(break_point_col_names)]].append(f">{mass_breaks[-1]}")

    return mass_breaks, ranges


def subpop_hyperposteriors(df, component_letters, render=None):
    """Per-component HPD summaries of chi/cos_tilt mu/sigma/rho and mass_ratio mu/sigma."""
    render = render or MacroRenderer()

    variables = ["chi", "cos_tilt"]
    hypers = ["mu", "sigma"]
    bodies = ["1", "2"]

    result = {letter: {hyper: {} for hyper in hypers} for letter in component_letters}

    for letter in component_letters:
        base = f"subpop_hyperposteriors.{letter}"
        for var in variables:
            for hyper in hypers:
                for body in bodies:
                    key = f"{hyper}_{var}_{body}_{letter}"
                    if key not in df.columns:
                        continue
                    result[letter][hyper][f"{var}_{body}"] = render(
                        hpd_array(df[key].values, alpha=0.1), f"{base}.{hyper}.{var}_{body}"
                    )

        # NOTE: rho_chi and rho_cos_tilt both land on the single "rho" key, so
        # whichever comes last wins. Pre-existing behaviour, preserved here.
        for var in variables:
            key = f"rho_{var}_{letter}"
            if key not in df.columns:
                continue
            result[letter]["rho"] = render(
                hpd_array(df[key].values, alpha=0.1), f"{base}.rho"
            )

        for var in ["mass_ratio"]:
            key = f"mu_{var}_{letter}"
            if key not in df.columns:
                continue
            result[letter].setdefault("mu", {})[var] = render(
                hpd_array(df[key].values, alpha=0.1), f"{base}.mu.{var}"
            )
            key = f"sigma_{var}_{letter}"
            result[letter].setdefault("sigma", {})[var] = render(
                hpd_array(df[key].values, alpha=0.1), f"{base}.sigma.{var}"
            )

    return result


def subpop_ppds(component_ppds, component_letters, render=None):
    """Per-component HPD summaries of chi/cos_tilt and mass_ratio drawn from the PPD."""
    render = render or MacroRenderer()

    variables = ["chi", "cos_tilt"]
    bodies = ["1", "2"]
    subpop_ppd_dfs = dict(zip(component_letters, component_ppds))

    result = {letter: {} for letter in component_letters}
    for letter in component_letters:
        base = f"subpop_ppds.{letter}"
        for var in variables:
            for body in bodies:
                key = f"{var}_{body}"
                result[letter][key] = render(
                    hpd_array(subpop_ppd_dfs[letter][key].values, alpha=0.1), f"{base}.{key}"
                )
        for var in ["mass_ratio"]:
            result[letter][var] = render(
                hpd_array(subpop_ppd_dfs[letter][var].values, alpha=0.1), f"{base}.{var}"
            )
    return result


def low_spin_bayes_factor(df, low_spin_letter='a', bayes_factor_sample_size=100, render=None):
    """log10 Bayes factor in favor of the low-spin component's spin being ~zero.

    Uses truncatedgaussianmixtures (juliacall/PythonCall.jl); requires
    JULIA_DEPOT_PATH to include a depot with the real PythonCall.jl package
    (a project-local depot with only stale compiled/ cache and no packages/
    will fail with "PythonCall.jl did not start properly" -- point the second
    JULIA_DEPOT_PATH entry at $HOME/.julia, not a project-local .julia dir).
    """
    from src import compute_bayes_factors

    render = render or MacroRenderer()

    try:
        log_bfs = compute_bayes_factors(
            df, preprocess=None,
            columns=[f"mu_chi_1_{low_spin_letter}", f"mu_chi_2_{low_spin_letter}",
                     f"sigma_chi_1_{low_spin_letter}", f"sigma_chi_2_{low_spin_letter}"],
            limits=[(0.0, 1.0)] * 4, loc=(0.0, 0.0, 0.0, 0.0), prior_value=1.0, in_favor=True,
            bayes_factor_sample_size=bayes_factor_sample_size, subsampling=None, seed=None,
        )
        return render(
            hpd_array(log_bfs, alpha=0.1),
            "log_bayes_factors.in_favor_of_component_a_being_zero_spin",
        )
    except Exception as exc:
        print(f"Skipping low-spin Bayes-factor macro: {exc}")
        return "unavailable"


def assemble_all_macros(
    df, component_ppds, m1s, w0s, component_letters, low_spin_letter='a', overrides=None,
):
    """Build the full ALL_MACROS dict written to macros.json.

    `overrides` maps a macro's dotted path in the returned dict to keyword
    arguments for print_ranges_precision -- see MacroRenderer. Override paths
    that match nothing are reported, since they are almost always typos.
    """
    render = MacroRenderer(overrides)

    mass_breaks, ranges = mass_breaks_and_ranges(df, render=render)
    macros = {
        "mass_breakpoints": mass_breaks,
        "fraction_at_masses": fractions_at_masses(m1s, w0s, render=render),
        "mass_ranges": ranges,
        "subpop_hyperposteriors": subpop_hyperposteriors(df, component_letters, render=render),
        "subpop_ppds": subpop_ppds(component_ppds, component_letters, render=render),
        "log_bayes_factors": {
            "in_favor_of_component_a_being_zero_spin": low_spin_bayes_factor(
                df, low_spin_letter, render=render
            ),
        },
    }

    unused = render.unused()
    if unused:
        print("WARNING: these macro override paths matched no macro:", ", ".join(unused))
    return macros
