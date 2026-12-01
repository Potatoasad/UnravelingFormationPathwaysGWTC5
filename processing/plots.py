import marimo

__generated_with = "0.25.0"
app = marimo.App(width="columns")


@app.cell(column=0, hide_code=True)
def _(mo):
    mo.md("""
    # Imports
    """)
    return


@app.cell(hide_code=True)
def _():
    import sys as _sys
    from pathlib import Path as _Path

    # so 'import src...' works regardless of the cwd marimo was launched from
    _REPO_ROOT = _Path(__file__).resolve().parent.parent
    if str(_REPO_ROOT) not in _sys.path:
        _sys.path.insert(0, str(_REPO_ROOT))

    from src.module_env import load_modules as _load_modules

    # LaTeX for matplotlib (julia comes along, but truncatedgaussianmixtures can
    # install its own); must run before matplotlib is imported
    module_env = _load_modules("gcc", "julia", "latex")
    return (module_env,)


@app.cell(hide_code=True)
def imports(module_env):
    module_env  # dependency: the module_env cell must run before matplotlib is imported
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from gravpop import load_run

    import src.notebook_args as nbargs
    from src.plotting.style import (
        apply_matplotlib_rcparams, component_letters as make_component_letters,
        default_component_colors, default_component_labels,
        APJ_HALF_COLUMN_WIDTH_IN, AASTEX_TEXT_WIDTH_IN,
    )
    from src.plotting.relabeling import relabel_by_spin, spin_order
    from src.plotting.ppd_compute import (
        component_ppd_samples, evaluate_fraction_ppd, fraction_bands_to_frame,
        component_derived_spin_ppd_draws, component_derived_spin_ppd_bands_frame,
        mass_ratio_ppd_bands_frame, mass_contribution_bands_frame, high_spin_tilt_bands_frame,
        component_mass_fractions, mass_fractions_frame, direct_component_samples,
    )
    from src.plotting import figures as fig_lib
    from src.plotting.cache import cache_dir, cached_frame, cached_component_frames

    apply_matplotlib_rcparams()
    from src.plotting.macros import assemble_all_macros
    from src.analysis.true_correlation import compute_true_moments, prior_true_correlation_samples

    return (
        AASTEX_TEXT_WIDTH_IN,
        APJ_HALF_COLUMN_WIDTH_IN,
        Path,
        assemble_all_macros,
        cache_dir,
        cached_component_frames,
        cached_frame,
        component_derived_spin_ppd_bands_frame,
        component_derived_spin_ppd_draws,
        component_mass_fractions,
        component_ppd_samples,
        compute_true_moments,
        direct_component_samples,
        default_component_colors,
        default_component_labels,
        evaluate_fraction_ppd,
        fig_lib,
        fraction_bands_to_frame,
        high_spin_tilt_bands_frame,
        load_run,
        make_component_letters,
        mass_contribution_bands_frame,
        mass_fractions_frame,
        mass_ratio_ppd_bands_frame,
        mo,
        nbargs,
        np,
        pd,
        prior_true_correlation_samples,
        relabel_by_spin,
        spin_order,
    )


@app.cell(disabled=True)
def _():
    #plt.plot(np.linspace(0, 10, 100), np.sin(np.linspace(0, 10, 100)))
    #plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Pick a result folder
    """)
    return


@app.cell(hide_code=True)
def result_picker_ui(Path, mo, nbargs):
    # Model attributes to pull off model_and_priors.py for this run;
    # N_COMPONENTS falls back to inference from result.csv if absent.
    MODEL_ATTR_NAMES = ["N_COMPONENTS", "RUN_NAME"]

    _REPO_ROOT = Path(__file__).resolve().parent.parent

    cli_result, result_picker, confirm_button = nbargs.make_result_picker(initial_path=_REPO_ROOT)
    mo.vstack([result_picker, confirm_button]) if result_picker is not None else None
    return MODEL_ATTR_NAMES, cli_result, confirm_button, result_picker


@app.cell(hide_code=True)
def resolve_args(
    MODEL_ATTR_NAMES,
    cli_result,
    confirm_button,
    nbargs,
    result_picker,
):
    result_path = nbargs.resolve_result_path(cli_result, result_picker, confirm_button)
    ARGS = nbargs.build_args(result_path, MODEL_ATTR_NAMES)
    ARGS
    return (ARGS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## PPD sampling settings
    """)
    return


@app.cell
def plot_config():
    # PPD sampling: draws per hyperposterior sample for the component PPD tables.
    OVERSAMPLE = 10
    # The chi_eff/chi_p composite plot needs a lot of PPD draws to look clean;
    # with few hyperposterior samples, OVERSAMPLE alone may not give enough.
    # The composite plot gets its own oversample, bumped up (never down) so
    # len(df) * composite_oversample is at least this many draws.
    MIN_COMPOSITE_PPD_SAMPLES = 250_000
    # chi_eff/chi_p bands: each hyperposterior draw's density is a histogram of
    # CHI_EFF_CHI_P_SAMPLES Monte Carlo samples in CHI_EFF_CHI_P_BINS bins, so the
    # density is quantised in steps of 1 / (samples * bin width). Keep the samples
    # large -- at 50 per draw every band was a staircase in steps of 2 -- and use a
    # random subset of CHI_EFF_CHI_P_DRAWS hyperposterior draws to pay for it
    # (5-95% bands don't need all of them). Generating more samples is the fix
    # for blockiness, not smoothing the bins. CHI_EFF_CHI_P_SAMPLER = "jax" uses
    # the vectorised GHK sampler in src/analysis/vectorized_sampler.py (~25 s for
    # 1000 * 10k * 3, validated against gravpop); "gravpop" uses gravpop's own
    # sampler (~70k samples/s, ~6 min). Cached afterwards either way.
    CHI_EFF_CHI_P_SAMPLES = 10_000
    CHI_EFF_CHI_P_DRAWS = 1000
    CHI_EFF_CHI_P_BINS = 100
    CHI_EFF_CHI_P_SAMPLER = "jax"

    # Direct per-component PPD samples (see ppd_compute.direct_component_samples):
    # DIRECT_SAMPLES per component, drawn from each component's own q/spin model
    # with hyperposterior draws weighted by that component's mass-integrated
    # fraction, plus DIRECT_SAMPLES for the whole population. Equivalent to the
    # full-model PPD split by component (the q/spin models do not depend on
    # mass), but every component gets the same number of samples. With
    # USE_DIRECT_COMPONENT_SAMPLES the per-component 2D KDE/scatter plots use
    # these; set False to use the full-model PPD (component_ppds) as before.
    # component_ppds is still computed and used for the macros either way.
    DIRECT_SAMPLES = 50_000
    USE_DIRECT_COMPONENT_SAMPLES = True
    SEED = 10

    # Force the cached PPD stages to be recomputed (set True after refitting a run --
    # a changed result.csv does not invalidate the cache on its own).
    RECOMPUTE_PPDS = True

    SKIP_MACROS = False  # the low-spin Bayes-factor macro needs a working Julia/PythonCall.jl setup

    # Corner plots (hyperparameter/true-moment) skip regenerating a figure that
    # already exists on disk unless this is set -- they're expensive, everything
    # else is unaffected (see RECOMPUTE_PPDS for the PPD cache).
    OVERWRITE = True

    # Flat-prior baseline samples for the true-correlation prior-vs-posterior
    # histograms (independent of len(df) -- just needs to be smooth).
    PRIOR_CORRELATION_SAMPLES = 8_000
    return (
        CHI_EFF_CHI_P_BINS,
        CHI_EFF_CHI_P_DRAWS,
        CHI_EFF_CHI_P_SAMPLER,
        CHI_EFF_CHI_P_SAMPLES,
        DIRECT_SAMPLES,
        MIN_COMPOSITE_PPD_SAMPLES,
        OVERSAMPLE,
        OVERWRITE,
        PRIOR_CORRELATION_SAMPLES,
        RECOMPUTE_PPDS,
        SEED,
        SKIP_MACROS,
        USE_DIRECT_COMPONENT_SAMPLES,
    )


@app.cell
def _():
    SKIP_TRUE_CORRELATIONS = False  # needs a working Julia/PythonCall.jl setup; see SKIP_MACROS
    return (SKIP_TRUE_CORRELATIONS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Relabelling
    """)
    return


@app.cell(hide_code=True)
def load_and_relabel(
    ARGS,
    Path,
    default_component_colors,
    default_component_labels,
    load_run,
    make_component_letters,
    mo,
    pd,
    relabel_by_spin,
    spin_order,
):
    def infer_n_components(raw_frame):
        for n in (4, 3):
            if all(f"mu_chi_1_{letter}" in raw_frame.columns for letter in "abcd"[:n]):
                return n
        raise ValueError("Could not infer component count (3 or 4) from result.csv columns.")


    result_folder = ARGS["result"]

    model_file = Path(result_folder) / "model_and_priors_new.py"
    if not model_file.exists():
        model_file = Path(result_folder) / "model_and_priors.py"
    run = load_run(str(model_file))

    df_raw = pd.read_csv(f"{result_folder}/result.csv")
    n_components = ARGS["N_COMPONENTS"] or infer_n_components(df_raw)
    letters = make_component_letters(n_components)
    labels = default_component_labels(n_components)
    colors = default_component_colors(n_components)

    # GravPop's nested PPD sampler expects fixed-correlation columns that
    # result.csv intentionally omits.
    for component in letters:
        for correlation in (f"rho_chi_{component}", f"rho_cos_tilt_{component}"):
            if correlation not in df_raw.columns:
                df_raw[correlation] = 1e-6

    # Relabel sample by sample so a < b < c in mean spin on every draw; the
    # model keys components off these same letter suffixes, so everything
    # below uses `df`, not `df_raw`.
    df = relabel_by_spin(df_raw, letters)

    full_model = run["HL"].models[0]
    mass_model = full_model.models[0]
    spin_model = full_model.models[2]
    frac_model = spin_model.mixing_model

    # Diagnostic only: how often did the sampler switch component labels?
    # Grouped by the raw-label permutation seen at each draw, e.g. "DBCA" means
    # D had the lowest spin score that draw, so D and A swapped into A's/D's slots.
    relabel_states = pd.Series(
        ["".join(letters[j] for j in row) for row in spin_order(df_raw, letters)]
    )
    relabel_counts = relabel_states.value_counts().rename("count").to_frame()
    relabel_counts["percent"] = 100 * relabel_counts["count"] / len(relabel_states)

    print(f"Label-switching groups ({n_components} components, {len(relabel_states)} draws):")
    print(relabel_counts.to_string())

    mo.vstack([
        mo.md(f"**{n_components}** components, result folder: `{result_folder}`"),
        relabel_counts,
    ])
    return (
        colors,
        df,
        df_raw,
        frac_model,
        full_model,
        labels,
        letters,
        mass_model,
        n_components,
        result_folder,
        run,
        spin_model,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Compute + cache PPDs**
    """)
    return


@app.cell(hide_code=True)
def precompute_ppds(
    CHI_EFF_CHI_P_BINS,
    CHI_EFF_CHI_P_DRAWS,
    CHI_EFF_CHI_P_SAMPLER,
    CHI_EFF_CHI_P_SAMPLES,
    DIRECT_SAMPLES,
    MIN_COMPOSITE_PPD_SAMPLES,
    OVERSAMPLE,
    RECOMPUTE_PPDS,
    SEED,
    USE_DIRECT_COMPONENT_SAMPLES,
    cache_dir,
    cached_component_frames,
    cached_frame,
    component_derived_spin_ppd_bands_frame,
    component_derived_spin_ppd_draws,
    component_mass_fractions,
    component_ppd_samples,
    df,
    df_raw,
    direct_component_samples,
    frac_model,
    full_model,
    letters,
    mass_contribution_bands_frame,
    mass_fractions_frame,
    mass_model,
    mo,
    n_components,
    result_folder,
    spin_model,
):
    # Everything slow happens here: per-component PPD samples and the two
    # heavily-resampled band tables (chi_eff/chi_p and mass contribution).
    # Each is cached to <result_folder>/ppd-cache/ and reloaded on later runs,
    # so restyling a figure below costs nothing. Cache keys are in the
    # filenames; a changed result.csv is NOT detected -- set RECOMPUTE_PPDS.
    _cache = cache_dir(result_folder)
    _ppd_key = f"oversample{OVERSAMPLE}_seed{SEED}"

    # Normal PPD samples, one DataFrame per component, in spin order (df is relabeled).
    component_ppds = cached_component_frames(
        _cache / f"component-ppds_{_ppd_key}.csv",
        lambda: component_ppd_samples(full_model, spin_model, df, n_components, OVERSAMPLE, SEED),
        force=RECOMPUTE_PPDS,
    )

    # Same, from the raw frame: components in the sampler's ORIGINAL labels. Only
    # the original-label diagnostic figure uses this.
    raw_component_ppds = cached_component_frames(
        _cache / f"raw-component-ppds_{_ppd_key}.csv",
        lambda: component_ppd_samples(full_model, spin_model, df_raw, n_components, OVERSAMPLE, SEED),
        force=RECOMPUTE_PPDS,
    )

    # w[draw, k] = int p(m1) eta_k(m1) dm1: each component's share of all BBHs
    # for every hyperposterior draw. Weights the direct samples and the
    # population ("global") PPDs.
    mass_fractions = cached_frame(
        _cache / "mass-fractions.csv",
        lambda: mass_fractions_frame(component_mass_fractions(mass_model, frac_model, df), letters),
        force=RECOMPUTE_PPDS,
    ).to_numpy()

    # Direct, mass-marginalised samples: one frame per component, then the
    # whole population as the last frame.
    _direct = cached_component_frames(
        _cache / f"direct-ppds_n{DIRECT_SAMPLES}_seed{SEED}.csv",
        lambda: (lambda _c, _p: [*_c, _p])(
            *direct_component_samples(spin_model, df, mass_fractions, DIRECT_SAMPLES, SEED)
        ),
        force=RECOMPUTE_PPDS,
    )
    component_direct_ppds, population_ppds = _direct[:-1], _direct[-1]

    if USE_DIRECT_COMPONENT_SAMPLES:
        component_plot_ppds = component_direct_ppds
        component_plot_ppds_composite = component_direct_ppds
        _composite_note = f"direct samples ({DIRECT_SAMPLES:,} per component)"
    else:
        # Bump the oversample for the composite plot only -- never below OVERSAMPLE,
        # high enough that len(df) * composite_oversample clears MIN_COMPOSITE_PPD_SAMPLES.
        _composite_oversample = max(OVERSAMPLE, -(-MIN_COMPOSITE_PPD_SAMPLES // len(df)))
        component_plot_ppds = component_ppds
        if _composite_oversample == OVERSAMPLE:
            component_plot_ppds_composite = component_ppds
        else:
            component_plot_ppds_composite = cached_component_frames(
                _cache / f"component-ppds_oversample{_composite_oversample}_seed{SEED}.csv",
                lambda: component_ppd_samples(
                    full_model, spin_model, df, n_components, _composite_oversample, SEED
                ),
                force=RECOMPUTE_PPDS,
            )
        _composite_note = (f"full-model PPD, oversample {_composite_oversample} "
                           f"({_composite_oversample * len(df):,} draws)")

    # Heavy: CHI_EFF_CHI_P_SAMPLES Monte Carlo draws for each of CHI_EFF_CHI_P_DRAWS
    # hyperposterior samples, per component; population bands mix them with w.
    def _compute_chi_eff_chi_p_bands():
        grids, density_draws, population_draws = component_derived_spin_ppd_draws(
            spin_model, df, n_components, SEED,
            samples_per_hyperposterior=CHI_EFF_CHI_P_SAMPLES,
            n_hyper_draws=CHI_EFF_CHI_P_DRAWS, n_bins=CHI_EFF_CHI_P_BINS,
            weights=mass_fractions, sampler=CHI_EFF_CHI_P_SAMPLER,
        )
        return component_derived_spin_ppd_bands_frame(grids, density_draws, letters, population_draws)


    chi_eff_chi_p_bands = cached_frame(
        _cache / (f"chi-eff-chi-p-bands_{CHI_EFF_CHI_P_SAMPLER}_n{CHI_EFF_CHI_P_SAMPLES}"
                  f"_draws{CHI_EFF_CHI_P_DRAWS}_bins{CHI_EFF_CHI_P_BINS}_seed{SEED}.csv"),
        _compute_chi_eff_chi_p_bands,
        force=RECOMPUTE_PPDS,
    )

    # Heavy: p(m_1, component) and p(m_1) evaluated for every hyperposterior draw.
    mass_contribution_bands = cached_frame(
        _cache / "mass-contribution-bands.csv",
        lambda: mass_contribution_bands_frame(mass_model, frac_model, df, letters),
        force=RECOMPUTE_PPDS,
    )

    mo.md(
        f"PPD cache: `{_cache}`  \n"
        f"component 2D plots use: {_composite_note}  \n"
        f"mean component fractions: "
        + ", ".join(f"{l.upper()} {w:.3f}" for l, w in zip(letters, mass_fractions.mean(axis=0)))
    )
    return (
        chi_eff_chi_p_bands,
        component_plot_ppds,
        component_plot_ppds_composite,
        component_ppds,
        mass_contribution_bands,
        mass_fractions,
        population_ppds,
        raw_component_ppds,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Component fraction vs mass
    """)
    return


@app.cell(hide_code=True)
def fraction_vs_mass_compute(
    df,
    evaluate_fraction_ppd,
    frac_model,
    fraction_bands_to_frame,
    letters,
    np,
):
    macro_masses = (10, 20, 35, 60)
    m1_narrow = np.union1d(np.linspace(3, 100, 100), macro_masses)
    m1_wide = np.linspace(3, 200, 200)

    w0s_narrow = evaluate_fraction_ppd(frac_model, df, m1_narrow)
    fraction_bands_narrow = fraction_bands_to_frame(m1_narrow, w0s_narrow, letters)

    w0s_wide = evaluate_fraction_ppd(frac_model, df, m1_wide)
    fraction_bands_wide = fraction_bands_to_frame(m1_wide, w0s_wide, letters)
    return fraction_bands_narrow, fraction_bands_wide, m1_narrow, w0s_narrow


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Plot: fraction vs mass
    """)
    return


@app.cell(hide_code=True)
def fraction_vs_mass_plot(
    APJ_HALF_COLUMN_WIDTH_IN,
    colors,
    fig_lib,
    fraction_bands_narrow,
    labels,
    letters,
    result_folder,
):
    fig_eta_vs_m1 = fig_lib.eta_vs_m1_plot(
        fraction_bands_narrow, letters, result_folder, labels, colors,
        output_name="eta_vs_m1.png", figwidth=APJ_HALF_COLUMN_WIDTH_IN, dpi=200,
    )
    fig_eta_vs_m1
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Plot: fraction vs mass (wide)
    """)
    return


@app.cell(hide_code=True)
def fraction_vs_mass_plot_wide(
    AASTEX_TEXT_WIDTH_IN,
    colors,
    fig_lib,
    fraction_bands_wide,
    labels,
    letters,
    result_folder,
):
    fig_eta_vs_m1_wide = fig_lib.eta_vs_m1_plot(
        fraction_bands_wide, letters, result_folder, labels, colors,
        output_name="eta_vs_m1-two-column.png", figwidth=AASTEX_TEXT_WIDTH_IN, dpi=200,
    )
    fig_eta_vs_m1_wide
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: raw-label diagnostic**
    """)
    return


@app.cell(hide_code=True)
def original_label_diagnostic(
    ARGS,
    colors,
    df_raw,
    evaluate_fraction_ppd,
    fig_lib,
    frac_model,
    fraction_bands_to_frame,
    labels,
    letters,
    m1_narrow,
    raw_component_ppds,
    result_folder,
):
    # Diagnostic: the same quantities in the sampler's ORIGINAL labels, i.e.
    # before any spin ordering.
    fraction_bands_original = fraction_bands_to_frame(
        m1_narrow, evaluate_fraction_ppd(frac_model, df_raw, m1_narrow), letters
    )

    fig_original_label = fig_lib.original_label_fraction_spin_magnitude_plot(
        fraction_bands_original, raw_component_ppds, result_folder, letters, labels, colors,
    )
    fig_original_label.savefig(ARGS['result'] + "/original_labels.png", dpi=200)
    fig_original_label
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: relabeled diagnostic**
    """)
    return


@app.cell(hide_code=True)
def _(
    colors,
    component_plot_ppds,
    df,
    evaluate_fraction_ppd,
    fig_lib,
    frac_model,
    fraction_bands_to_frame,
    labels,
    letters,
    m1_narrow,
    result_folder,
):
    # Diagnostic: the same quantities in the sampler's ORIGINAL labels, i.e.
    # before any spin ordering.
    fraction_bands_reordered = fraction_bands_to_frame(
        m1_narrow, evaluate_fraction_ppd(frac_model, df, m1_narrow), letters
    )

    fig_reordered_label = fig_lib.original_label_fraction_spin_magnitude_plot(
        fraction_bands_reordered, component_plot_ppds, result_folder, letters, labels, colors,
    )
    fig_reordered_label
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: chi_eff vs chi_p (scatter)**
    """)
    return


@app.cell(hide_code=True)
def chi_eff_chi_p_scatter(
    colors,
    component_plot_ppds,
    fig_lib,
    labels,
    result_folder,
):
    fig_chi_eff_chi_p_scatter = fig_lib.component_chi_eff_chi_p_ppd_plot(
        component_plot_ppds, result_folder, labels, colors,
        scatter=True, output_name="component-by-component-chi-eff-chi-p-PPD.pdf",
    )
    fig_chi_eff_chi_p_scatter
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: chi_eff vs chi_p (KDE)**
    """)
    return


@app.cell(hide_code=True)
def chi_eff_chi_p_kde(colors, component_plot_ppds, fig_lib, labels, result_folder):
    fig_chi_eff_chi_p_kde = fig_lib.component_chi_eff_chi_p_ppd_plot(
        component_plot_ppds, result_folder, labels, colors,
        scatter=False, output_name="component-by-component-chi-eff-chi-p-PPD_kde.pdf",
    )
    fig_chi_eff_chi_p_kde
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Preview: chi_eff/chi_p bands table**
    """)
    return


@app.cell(hide_code=True)
def chi_eff_chi_p_bands_preview(chi_eff_chi_p_bands):
    # chi_eff_chi_p_bands comes from the precompute cell (cached).
    chi_eff_chi_p_bands.head()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: chi_eff/chi_p bands**
    """)
    return


@app.cell(hide_code=True)
def chi_eff_chi_p_bands_plot(
    chi_eff_chi_p_bands,
    colors,
    fig_lib,
    labels,
    letters,
    result_folder,
):
    fig_chi_eff_chi_p_bands = fig_lib.component_derived_spin_ppd_bands_plot(
        chi_eff_chi_p_bands, letters, result_folder, labels, colors
    )
    fig_chi_eff_chi_p_bands
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: chi_eff/chi_p composite**
    """)
    return


@app.cell(hide_code=True)
def chi_eff_chi_p_composite(
    chi_eff_chi_p_bands,
    colors,
    component_plot_ppds_composite,
    fig_lib,
    labels,
    letters,
    result_folder,
):
    fig_chi_eff_chi_p_composite = fig_lib.component_chi_eff_chi_p_filled_composite_plot(
        component_plot_ppds_composite, chi_eff_chi_p_bands, letters, result_folder, labels, colors,
    )
    fig_chi_eff_chi_p_composite
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: mass ratio (scatter)**
    """)
    return


@app.cell(hide_code=True)
def mass_ratio_scatter(colors, df, fig_lib, labels, letters, result_folder):
    fig_mass_ratio_scatter = fig_lib.mass_ratio_hyperparameter_scatter(
        df, result_folder, letters, labels, colors
    )
    fig_mass_ratio_scatter
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: mass ratio (KDE)**
    """)
    return


@app.cell(hide_code=True)
def mass_ratio_kde(colors, df, fig_lib, labels, letters, result_folder):
    try:
        fig_mass_ratio_kde = fig_lib.mass_ratio_hyperparameter_kde(
            df, result_folder, letters, labels, colors
        )
    except ValueError as error:
        if "Contour levels must be increasing" not in str(error):
            raise
        fig_mass_ratio_kde = None
        print("Skipping degenerate mass-ratio hyperparameter KDE plot:", error)
    fig_mass_ratio_kde
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: mass ratio PPD bands**
    """)
    return


@app.cell(hide_code=True)
def mass_ratio_band_plot(
    colors,
    df,
    fig_lib,
    labels,
    letters,
    mass_fractions,
    mass_ratio_ppd_bands_frame,
    result_folder,
):
    # weights add population_* columns (all BBHs), used by the global q plot
    mass_ratio_bands = mass_ratio_ppd_bands_frame(df, letters, weights=mass_fractions)
    fig_mass_ratio_band = fig_lib.mass_ratio_ppd_band_plot(
        mass_ratio_bands, letters, result_folder, labels, colors
    )
    fig_mass_ratio_band
    return (mass_ratio_bands,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: mass contribution (2-col)**
    """)
    return


@app.cell(hide_code=True)
def mass_contribution_two_column(
    AASTEX_TEXT_WIDTH_IN,
    APJ_HALF_COLUMN_WIDTH_IN,
    colors,
    fig_lib,
    labels,
    letters,
    mass_contribution_bands,
    result_folder,
):
    # mass_contribution_bands comes from the precompute cell (cached).
    fig_mass_contribution_two_col = fig_lib.component_mass_contribution_ppd_plot(
        mass_contribution_bands, letters, result_folder, labels, colors,
        output_path=f"{result_folder}/component-mass-contributions-PPD-two-column.pdf",
        figsize=(AASTEX_TEXT_WIDTH_IN, APJ_HALF_COLUMN_WIDTH_IN),
    )
    fig_mass_contribution_two_col.savefig(
        f"{result_folder}/component-mass-contributions-PPD.pdf", dpi=400, bbox_inches="tight"
    )
    fig_mass_contribution_two_col
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: mass contribution (1-col)**
    """)
    return


@app.cell(hide_code=True)
def mass_contribution_one_column(
    APJ_HALF_COLUMN_WIDTH_IN,
    colors,
    fig_lib,
    labels,
    letters,
    mass_contribution_bands,
    result_folder,
):
    fig_mass_contribution_one_col = fig_lib.component_mass_contribution_ppd_plot(
        mass_contribution_bands, letters, result_folder, labels, colors,
        output_path=f"{result_folder}/component-mass-contributions-PPD-one-column.pdf",
        figsize=(APJ_HALF_COLUMN_WIDTH_IN, APJ_HALF_COLUMN_WIDTH_IN),
    )
    fig_mass_contribution_one_col
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: spin magnitude (scatter)**
    """)
    return


@app.cell(hide_code=True)
def component_mag_scatter(
    APJ_HALF_COLUMN_WIDTH_IN,
    colors,
    component_plot_ppds,
    fig_lib,
    labels,
    result_folder,
):
    fig_component_mag = fig_lib.component_by_component_mag_ppd_plot(
        component_plot_ppds, result_folder, labels, colors,
        legend_location="upper left", marginals=False,
        figsize=(APJ_HALF_COLUMN_WIDTH_IN, APJ_HALF_COLUMN_WIDTH_IN), dpi=400,
    )
    fig_component_mag
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: spin tilt (scatter)**
    """)
    return


@app.cell(hide_code=True)
def component_tilt_scatter(
    APJ_HALF_COLUMN_WIDTH_IN,
    colors,
    component_plot_ppds,
    fig_lib,
    labels,
    result_folder,
):
    fig_component_tilt = fig_lib.component_by_component_tilt_ppd_plot(
        component_plot_ppds, result_folder, labels, colors,
        legend_location="upper left", marginals=False,
        figsize=(APJ_HALF_COLUMN_WIDTH_IN, APJ_HALF_COLUMN_WIDTH_IN), dpi=400,
    )
    fig_component_tilt
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: spin magnitude (KDE)**
    """)
    return


@app.cell(hide_code=True)
def component_mag_kde(
    APJ_HALF_COLUMN_WIDTH_IN,
    colors,
    component_plot_ppds,
    fig_lib,
    labels,
    result_folder,
):
    try:
        fig_component_mag_kde = fig_lib.new_component_by_component_mag_ppd_plot(
            component_plot_ppds, result_folder, labels, colors,
            legend_location="upper left", marginals=False,
            figsize=(APJ_HALF_COLUMN_WIDTH_IN, APJ_HALF_COLUMN_WIDTH_IN), dpi=400,
        )
    except ValueError as error:
        if "Contour levels must be increasing" not in str(error):
            raise
        fig_component_mag_kde = None
        print("Skipping degenerate component spin-magnitude KDE plot:", error)
    fig_component_mag_kde
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: spin tilt (KDE)**
    """)
    return


@app.cell(hide_code=True)
def component_tilt_kde(
    APJ_HALF_COLUMN_WIDTH_IN,
    colors,
    component_plot_ppds,
    fig_lib,
    labels,
    result_folder,
):
    try:
        fig_component_tilt_kde = fig_lib.new_component_by_component_tilt_ppd_plot(
            component_plot_ppds, result_folder, labels, colors,
            legend_location="upper left", marginals=False,
            figsize=(APJ_HALF_COLUMN_WIDTH_IN, APJ_HALF_COLUMN_WIDTH_IN), dpi=400,
        )
    except ValueError as error:
        if "Contour levels must be increasing" not in str(error):
            raise
        fig_component_tilt_kde = None
        print("Skipping degenerate component tilt KDE plot:", error)
    fig_component_tilt_kde
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Global (all-BBH) PPDs

    The whole population, marginalised over mass: for each hyperposterior draw
    p(x) = sum_k w_k p_k(x), with w_k = int p(m1) eta_k(m1) dm1. Written as
    global-*-PPD.pdf.
    """)
    return


@app.cell(hide_code=True)
def global_chi_eff_chi_p_bands(chi_eff_chi_p_bands, fig_lib, result_folder):
    fig_lib.population_derived_spin_band_plots(chi_eff_chi_p_bands, result_folder)
    return


@app.cell(hide_code=True)
def global_mass_ratio(fig_lib, mass_ratio_bands, result_folder):
    fig_global_mass_ratio = fig_lib.population_mass_ratio_plot(mass_ratio_bands, result_folder)
    fig_global_mass_ratio
    return


@app.cell(hide_code=True)
def global_mass(fig_lib, mass_contribution_bands, result_folder):
    fig_global_mass = fig_lib.population_mass_plot(mass_contribution_bands, result_folder)
    fig_global_mass
    return


@app.cell(hide_code=True)
def global_spin_kde(fig_lib, mo, population_ppds, result_folder):
    global_spin_figs = fig_lib.population_spin_kde_plots(population_ppds, result_folder)
    mo.md("wrote: " + ", ".join(f"global-{n}-PPD.pdf" for n in global_spin_figs))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: zeta tilt-mixture histogram**
    """)
    return


@app.cell(hide_code=True)
def zeta_histogram(colors, df, fig_lib, labels, letters, result_folder):
    fig_zeta = fig_lib.zeta_cos_tilt_histogram_plot(df, letters, labels, colors, result_folder)
    fig_zeta
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: high-spin cos(tilt)**
    """)
    return


@app.cell(hide_code=True)
def high_spin_tilt_marginal(
    colors,
    df,
    fig_lib,
    high_spin_tilt_bands_frame,
    labels,
    letters,
    result_folder,
):
    high_spin_tilt_bands = high_spin_tilt_bands_frame(df, high_spin_letter=letters[-1])
    fig_high_spin_tilt = fig_lib.high_spin_tilt_marginal_plot(
        high_spin_tilt_bands, labels[-1], colors, result_folder
    )
    fig_high_spin_tilt
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: spin hyperparameter comparison**
    """)
    return


@app.cell(hide_code=True)
def spin_hyperparameter_comparison(
    df,
    fig_lib,
    labels,
    letters,
    result_folder,
):
    fig_spin_hyperparameter_comparison = fig_lib.spin_hyperparameter_comparison_plot(
        df, letters, labels, result_folder
    )
    fig_spin_hyperparameter_comparison
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: per-component spin corners**
    """)
    return


@app.cell(hide_code=True)
def spin_hyperparameter_corners(
    OVERWRITE,
    colors,
    df,
    fig_lib,
    letters,
    mo,
    n_components,
    result_folder,
):
    # Name each component for the per-component figure filenames; falls back to
    # the raw letters for component counts the slow/medium/fast naming doesn't cover.
    spin_names = ("slow", "medium", "fast") if n_components == 3 else tuple(f"component_{l}" for l in letters)

    hyper_corner_figs = {
        name: fig_lib.spin_hyperparameter_corner_plot(df, letter, name, color, result_folder, overwrite=OVERWRITE)
        for letter, name, color in zip(letters, spin_names, colors)
    }
    mo.vstack([
        mo.md("wrote: " + ", ".join(f"{n}_spin_hyperparameters.png" for n in spin_names)),
        mo.hstack(list(hyper_corner_figs.values()), wrap=True),
    ])
    return (spin_names,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Compute true tilt correlations (Julia)**
    """)
    return


@app.cell
def compute_true_moments(
    Path,
    SKIP_TRUE_CORRELATIONS,
    compute_true_moments,
    df,
    letters,
    mo,
    result_folder,
):
    if SKIP_TRUE_CORRELATIONS:
        df_true_moments = df
        mo.md("Skipped: SKIP_TRUE_CORRELATIONS is set (needs a working Julia/PythonCall.jl setup).")
    else:
        # rho_<var>_<letter> is the model's correlation *parameter*; truncating to
        # each variable's physical support ([0, 1] for chi, [-1, 1] for cos_tilt)
        # warps both the correlation and the marginal means/stds away from
        # mu/sigma, so we compute the real moments separately per component.
        tilt_moment_columns = compute_true_moments(df, letters, variable="cos_tilt")
        print("done")
        mag_moment_columns = compute_true_moments(df, letters, variable="chi")
        print("done")
        df_true_moments = df.assign(**tilt_moment_columns, **mag_moment_columns)
        true_moments_output_path = Path(result_folder) / "result_with_true_moments.csv"
        df_true_moments.to_csv(true_moments_output_path, index=False)
        mo.md(
            f"Saved {len(tilt_moment_columns) + len(mag_moment_columns)} true-moment "
            f"columns to `{true_moments_output_path}`"
        )
    return (df_true_moments,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Compute flat-prior true correlations (Julia)**
    """)
    return


@app.cell(hide_code=True)
def compute_prior_true_correlations(
    PRIOR_CORRELATION_SAMPLES,
    SEED,
    SKIP_TRUE_CORRELATIONS,
    letters,
    mo,
    prior_true_correlation_samples,
    run,
):
    if SKIP_TRUE_CORRELATIONS:
        prior_true_correlation_cos_tilt = {}
        mo.md("Skipped: SKIP_TRUE_CORRELATIONS is set (needs a working Julia/PythonCall.jl setup).")
    else:
        # What true_correlation_cos_tilt_* would look like from the flat prior alone
        # (no data), read straight off this run's own prior bounds -- the baseline
        # to compare the posterior histograms against.
        prior_true_correlation_cos_tilt = prior_true_correlation_samples(
            run["priors"], letters, variable="cos_tilt",
            n_samples=PRIOR_CORRELATION_SAMPLES, seed=SEED,
        )
        mo.md(
            f"Drew {PRIOR_CORRELATION_SAMPLES} flat-prior samples per component "
            "for the tilt true-correlation comparison."
        )
    return (prior_true_correlation_cos_tilt,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: per-component spin tilt corners**
    """)
    return


@app.cell(hide_code=True)
def spin_tilt_hyperparameter_corners(
    OVERWRITE,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    result_folder,
    spin_names,
):
    tilt_corner_figs = {
        name: fig_lib.spin_tilt_hyperparameter_corner_plot(
            df_true_moments, letter, name, color, result_folder, overwrite=OVERWRITE
        )
        for letter, name, color in zip(letters, spin_names, colors)
    }
    mo.vstack([
        mo.md("wrote: " + ", ".join(f"{n}_spin_tilt_hyperparameters.png" for n in spin_names)),
        mo.hstack(list(tilt_corner_figs.values()), wrap=True),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: per-component spin PPD**
    """)
    return


@app.cell(hide_code=True)
def spin_ppd_kde_plots(
    colors,
    component_plot_ppds,
    fig_lib,
    mo,
    result_folder,
    spin_names,
):
    # The slow component keeps its original tight window so the published figure is
    # unchanged; the others auto-scale to their own 99.8% range (the old hardcoded
    # (0, 0.2) box would crop them to nothing).
    PINNED_LIMITS = {"slow": {"chi_limits": (0.0, 0.2), "cos_tilt_limits": (-0.2, 0.2)}}

    spin_ppd_figs = {}
    for component_index, (name, color) in enumerate(zip(spin_names, colors)):
        try:
            spin_ppd_figs[name] = fig_lib.spin_magnitude_tilt_kde_plot(
                component_plot_ppds[component_index].sample(10_000, replace=True, random_state=10),
                name, result_folder, color, **PINNED_LIMITS.get(name, {}),
            )
        except ValueError as error:
            if "Contour levels must be increasing" not in str(error):
                raise
            print(f"Skipping degenerate {name}-spin KDE contour plot:", error)
    mo.md("wrote: " + ", ".join(f"{n}_spin_PPD.png" for n in spin_ppd_figs))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: mass-break corner**
    """)
    return


@app.cell(hide_code=True)
def mass_break_corner(colors, df, fig_lib, result_folder):
    fig_mass_break_kde, fig_mass_break_scatter = fig_lib.mass_break_corner_plots(
        df, colors[1] if len(colors) > 1 else colors[0], result_folder,
    )

    fig_mass_break_kde
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Write LaTeX macro numbers**
    """)
    return


@app.cell(hide_code=True)
def write_macros(
    SKIP_MACROS,
    assemble_all_macros,
    component_ppds,
    df,
    letters,
    m1_narrow,
    mo,
    result_folder,
    w0s_narrow,
):
    # Per-macro rendering overrides, keyed by the macro's dotted path in macros.json.
    # Anything not listed here uses the default (uncertainty_digits=1, use_sci=False).
    # A path that matches no macro is reported as a warning rather than ignored.
    MACRO_OVERRIDES = {
        f"subpop_hyperposteriors.{letters[0]}.mu.chi_1": {"uncertainty_digits": 2},
        f"subpop_hyperposteriors.{letters[0]}.mu.chi_2": {"uncertainty_digits": 2}
    }
    for letter in letters[2:]:
        for mass in ["35", "60"]:
            MACRO_OVERRIDES[f"fraction_at_masses.fraction_at_mass_{mass}.{letter.upper()}"] = {"uncertainty_digits": 2}

    for letter in ["fast", "spinning"]:
        for mass in ["10", "20", "35", "60"]:
            MACRO_OVERRIDES[f"fraction_at_masses.fraction_at_mass_{mass}.{letter}"] = {"uncertainty_digits": 2}

    if SKIP_MACROS:
        all_macros = None
        mo.md("Skipped: SKIP_MACROS is set.")
    else:
        import json

        all_macros = assemble_all_macros(
            df, component_ppds, m1_narrow, w0s_narrow, letters, overrides=MACRO_OVERRIDES,
        )
        with open(f"{result_folder}/macros.json", "w", encoding="utf-8") as f:
            json.dump(all_macros, f, indent=2)

    all_macros
    return


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: true moments corner (mag, component a)**
    """)
    return


@app.cell(hide_code=True)
def true_moments_mag_a(
    OVERWRITE,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    result_folder,
    spin_names,
):
    if "a" not in letters:
        fig_true_moments_mag_a = None
        mo.md("_Component **a** not present in this run._")
    else:
        _index = letters.index("a")
        fig_true_moments_mag_a = fig_lib.true_moment_corner_plot(
            df_true_moments, "a", "chi", spin_names[_index], colors[_index],
            result_folder, overwrite=OVERWRITE,
        )
    fig_true_moments_mag_a
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: true moments corner (mag, component b)**
    """)
    return


@app.cell(hide_code=True)
def true_moments_mag_b(
    OVERWRITE,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    result_folder,
    spin_names,
):
    if "b" not in letters:
        fig_true_moments_mag_b = None
        mo.md("_Component **b** not present in this run._")
    else:
        _index = letters.index("b")
        fig_true_moments_mag_b = fig_lib.true_moment_corner_plot(
            df_true_moments, "b", "chi", spin_names[_index], colors[_index],
            result_folder, overwrite=OVERWRITE,
        )
    fig_true_moments_mag_b
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: true moments corner (mag, component c)**
    """)
    return


@app.cell(hide_code=True)
def true_moments_mag_c(
    OVERWRITE,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    result_folder,
    spin_names,
):
    if "c" not in letters:
        fig_true_moments_mag_c = None
        mo.md("_Component **c** not present in this run._")
    else:
        _index = letters.index("c")
        fig_true_moments_mag_c = fig_lib.true_moment_corner_plot(
            df_true_moments, "c", "chi", spin_names[_index], colors[_index],
            result_folder, overwrite=OVERWRITE,
        )
    fig_true_moments_mag_c
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: true moments corner (mag, component d)**
    """)
    return


@app.cell(hide_code=True)
def true_moments_mag_d(
    OVERWRITE,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    result_folder,
    spin_names,
):
    if "d" not in letters:
        fig_true_moments_mag_d = None
        mo.md("_Component **d** not present in this run._")
    else:
        _index = letters.index("d")
        fig_true_moments_mag_d = fig_lib.true_moment_corner_plot(
            df_true_moments, "d", "chi", spin_names[_index], colors[_index],
            result_folder, overwrite=OVERWRITE,
        )
    fig_true_moments_mag_d
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: true moments corner (tilt, component a)**
    """)
    return


@app.cell(hide_code=True)
def true_moments_tilt_a(
    OVERWRITE,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    result_folder,
    spin_names,
):
    if "a" not in letters:
        fig_true_moments_tilt_a = None
        mo.md("_Component **a** not present in this run._")
    else:
        _index = letters.index("a")
        fig_true_moments_tilt_a = fig_lib.true_moment_corner_plot(
            df_true_moments, "a", "cos_tilt", spin_names[_index], colors[_index],
            result_folder, overwrite=OVERWRITE,
        )
    fig_true_moments_tilt_a
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: true moments corner (tilt, component b)**
    """)
    return


@app.cell(hide_code=True)
def true_moments_tilt_b(
    OVERWRITE,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    result_folder,
    spin_names,
):
    if "b" not in letters:
        fig_true_moments_tilt_b = None
        mo.md("_Component **b** not present in this run._")
    else:
        _index = letters.index("b")
        fig_true_moments_tilt_b = fig_lib.true_moment_corner_plot(
            df_true_moments, "b", "cos_tilt", spin_names[_index], colors[_index],
            result_folder, overwrite=OVERWRITE,
        )
    fig_true_moments_tilt_b
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: true moments corner (tilt, component c)**
    """)
    return


@app.cell(hide_code=True)
def true_moments_tilt_c(
    OVERWRITE,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    result_folder,
    spin_names,
):
    if "c" not in letters:
        fig_true_moments_tilt_c = None
        mo.md("_Component **c** not present in this run._")
    else:
        _index = letters.index("c")
        fig_true_moments_tilt_c = fig_lib.true_moment_corner_plot(
            df_true_moments, "c", "cos_tilt", spin_names[_index], colors[_index],
            result_folder, overwrite=OVERWRITE,
        )
    fig_true_moments_tilt_c
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: true moments corner (tilt, component d)**
    """)
    return


@app.cell(hide_code=True)
def true_moments_tilt_d(
    OVERWRITE,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    result_folder,
    spin_names,
):
    if "d" not in letters:
        fig_true_moments_tilt_d = None
        mo.md("_Component **d** not present in this run._")
    else:
        _index = letters.index("d")
        fig_true_moments_tilt_d = fig_lib.true_moment_corner_plot(
            df_true_moments, "d", "cos_tilt", spin_names[_index], colors[_index],
            result_folder, overwrite=OVERWRITE,
        )
    fig_true_moments_tilt_d
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: true correlation, prior vs posterior (tilt, component a)**
    """)
    return


@app.cell(hide_code=True)
def true_corr_prior_vs_posterior_tilt_a(
    OVERWRITE,
    SKIP_TRUE_CORRELATIONS,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    prior_true_correlation_cos_tilt,
    result_folder,
    spin_names,
):
    if SKIP_TRUE_CORRELATIONS or "a" not in letters:
        fig_true_corr_prior_tilt_a = None
        mo.md(
            "_Skipped: needs SKIP_TRUE_CORRELATIONS=False and component **a** "
            "to be present in this run._"
        )
    else:
        _index = letters.index("a")
        fig_true_corr_prior_tilt_a = fig_lib.true_correlation_prior_posterior_plot(
            df_true_moments["true_correlation_cos_tilt_a"].to_numpy(),
            prior_true_correlation_cos_tilt["prior_true_correlation_cos_tilt_a"],
            "a", "cos_tilt", spin_names[_index], colors[_index],
            result_folder, overwrite=OVERWRITE,
        )
    fig_true_corr_prior_tilt_a
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: true correlation, prior vs posterior (tilt, component b)**
    """)
    return


@app.cell(hide_code=True)
def true_corr_prior_vs_posterior_tilt_b(
    OVERWRITE,
    SKIP_TRUE_CORRELATIONS,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    prior_true_correlation_cos_tilt,
    result_folder,
    spin_names,
):
    if SKIP_TRUE_CORRELATIONS or "b" not in letters:
        fig_true_corr_prior_tilt_b = None
        mo.md(
            "_Skipped: needs SKIP_TRUE_CORRELATIONS=False and component **b** "
            "to be present in this run._"
        )
    else:
        _index = letters.index("b")
        fig_true_corr_prior_tilt_b = fig_lib.true_correlation_prior_posterior_plot(
            df_true_moments["true_correlation_cos_tilt_b"].to_numpy(),
            prior_true_correlation_cos_tilt["prior_true_correlation_cos_tilt_b"],
            "b", "cos_tilt", spin_names[_index], colors[_index],
            result_folder, overwrite=OVERWRITE,
        )
    fig_true_corr_prior_tilt_b
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: true correlation, prior vs posterior (tilt, component c)**
    """)
    return


@app.cell(hide_code=True)
def true_corr_prior_vs_posterior_tilt_c(
    OVERWRITE,
    SKIP_TRUE_CORRELATIONS,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    prior_true_correlation_cos_tilt,
    result_folder,
    spin_names,
):
    if SKIP_TRUE_CORRELATIONS or "c" not in letters:
        fig_true_corr_prior_tilt_c = None
        mo.md(
            "_Skipped: needs SKIP_TRUE_CORRELATIONS=False and component **c** "
            "to be present in this run._"
        )
    else:
        _index = letters.index("c")
        fig_true_corr_prior_tilt_c = fig_lib.true_correlation_prior_posterior_plot(
            df_true_moments["true_correlation_cos_tilt_c"].to_numpy(),
            prior_true_correlation_cos_tilt["prior_true_correlation_cos_tilt_c"],
            "c", "cos_tilt", spin_names[_index], colors[_index],
            result_folder, overwrite=OVERWRITE,
        )
    fig_true_corr_prior_tilt_c
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Plot: true correlation, prior vs posterior (tilt, component d)**
    """)
    return


@app.cell(hide_code=True)
def true_corr_prior_vs_posterior_tilt_d(
    OVERWRITE,
    SKIP_TRUE_CORRELATIONS,
    colors,
    df_true_moments,
    fig_lib,
    letters,
    mo,
    prior_true_correlation_cos_tilt,
    result_folder,
    spin_names,
):
    if SKIP_TRUE_CORRELATIONS or "d" not in letters:
        fig_true_corr_prior_tilt_d = None
        mo.md(
            "_Skipped: needs SKIP_TRUE_CORRELATIONS=False and component **d** "
            "to be present in this run._"
        )
    else:
        _index = letters.index("d")
        fig_true_corr_prior_tilt_d = fig_lib.true_correlation_prior_posterior_plot(
            df_true_moments["true_correlation_cos_tilt_d"].to_numpy(),
            prior_true_correlation_cos_tilt["prior_true_correlation_cos_tilt_d"],
            "d", "cos_tilt", spin_names[_index], colors[_index],
            result_folder, overwrite=OVERWRITE,
        )
    fig_true_corr_prior_tilt_d
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell(column=1)
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
