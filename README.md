# Final runs

Five models, 4 seeds each (seeds 10–13, 8000 samples per seed). Each model is
combined across seeds twice, unthinned and thinned (each seed by its own
autocorrelation time). Both are relabelled by spin.
Then `processing/plots.py` is run on each combined folder.

Run everything from the repo root:

```bash
cd /mnt/home/ahussain/Explorations/UnravelingFormationPathwaysGWTC5
```

## Models

All live in `models/final/`. Each is a fork of `models/fiducial_model.py` with
`use_subsampling_for_variance = False` and
`results_base = results/final/raw`, and differs from `fiducial.py` only as
listed:

| File | `RUN_NAME` | Change from fiducial |
|:-|:-|:-|
| `fiducial.py` | `fiducial` | none (3 subpops, 3 regimes, μ_q ∈ [0.4, 1.2], σ_q ∈ [0.2, 0.8], σ_pp,1 > 0.5, σ_pp,2 > 1) |
| `four_components.py` | `four_components` | `N_COMPONENTS = 4`, `mixture_labels = ['a', 'b', 'c', 'd']` |
| `four_regimes.py` | `four_regimes` | `N_REGIMES = 4` |
| `broad_q.py` | `broad_q` | μ_q ∈ [0, 1.2], σ_q ∈ [0.1, 0.8] |
| `spin_magnitude_correlations.py` | `spin_magnitude_correlations` | ρ_χ sampled with prior U(-0.9, 0.9) instead of fixed at 1e-6 |

## Folder layout

```
results/final/
├── raw/<run_name>/seed10, seed11, seed12, seed13     # one sampler run each
└── processed/<run_name>            # all seeds, relabelled, unthinned (+ plots)
    processed/<run_name>-thinned    # all seeds, relabelled, then thinned per seed (+ plots)
```

## 1. Submit the seeds (20 jobs)

`submit_seeds.sh` submits one `submit_run.sh` job per seed with
`--seed N --subdir seedN`. Add `--dry-run` as the first argument to print the
`sbatch` commands without submitting them.

```bash
bash submit_seeds.sh models/final/fiducial.py                    10 13
bash submit_seeds.sh models/final/four_components.py             10 13
bash submit_seeds.sh models/final/four_regimes.py                10 13
bash submit_seeds.sh models/final/broad_q.py                     10 13
bash submit_seeds.sh models/final/spin_magnitude_correlations.py 10 13
```

Each job gets 1 GPU, 80G and 10 h (the `#SBATCH` lines in `submit_run.sh`).
Check on them with `squeue -u $USER`. Each finished seed should have a
`result.csv` and `chain_samples.nc`:

```bash
ls results/final/raw/*/seed*/result.csv
```

## 2. Combine the seeds (after all 20 jobs finish)

`combine_seeds.py` relabels each seed sample by sample (a < b < c … in
0.5·(μ_χ1 + μ_χ2)), then thins it if `--thin` is given, then concatenates the
seeds into `results/final/processed/<run_name>[-<suffix>]`.

### 2a. Estimate the thinning for each seed

Seeds mix differently, so each one gets its own thinning step. To see it,
run with `--estimate-thin`, which prints a table and writes nothing:

```bash
for run in fiducial four_components four_regimes broad_q spin_magnitude_correlations; do
    .venv/bin/python combine_seeds.py results/final/raw/$run --estimate-thin
done
```

For each seed it reports τ, the integrated autocorrelation time of its
worst-mixing scalar hyperparameter (measured after relabelling; see
`src/autocorrelation.py`), the step `--thin auto` would use (⌈τ⌉), and how
many draws per chain that leaves. Example, `four_regimes`:

```
 seed       tau  auto K  draws/chain  kept/chain  worst parameter
   10      75.3      76         8000         106  eta_spin_comp0_regime2
   11     350.6     351         8000          23  eta_spin_comp0_regime2   <- unreliable: chain < 50 tau
   12     269.3     270         8000          30  eta_spin_comp0_regime2   <- unreliable: chain < 50 tau
   13      74.1      75         8000         107  eta_spin_comp0_regime2
```

A seed flagged `unreliable` (chain shorter than 50 τ) or `lower bound` is
mixing too slowly for τ to be measured well. Look at its trace plots before
trusting its samples. For more detail (τ for every parameter, autocorrelation
and trace plots), run
`.venv/bin/python scripts/diagnose_seed_chains.py --run-dir results/final/raw/<run>`,
which writes to `results/final/diagnostics/<run>/`. That script relabels each
chain once by its median rather than sample by sample, so label switching can
make its τ larger than the one above.

### 2b. Combine

Unthinned:

```bash
.venv/bin/python combine_seeds.py results/final/raw/fiducial
.venv/bin/python combine_seeds.py results/final/raw/four_components
.venv/bin/python combine_seeds.py results/final/raw/four_regimes
.venv/bin/python combine_seeds.py results/final/raw/broad_q
.venv/bin/python combine_seeds.py results/final/raw/spin_magnitude_correlations
```

Thinned, each seed by its own ⌈τ⌉:

```bash
.venv/bin/python combine_seeds.py results/final/raw/fiducial                    --thin auto --suffix thinned
.venv/bin/python combine_seeds.py results/final/raw/four_components             --thin auto --suffix thinned
.venv/bin/python combine_seeds.py results/final/raw/four_regimes                --thin auto --suffix thinned
.venv/bin/python combine_seeds.py results/final/raw/broad_q                     --thin auto --suffix thinned
.venv/bin/python combine_seeds.py results/final/raw/spin_magnitude_correlations --thin auto --suffix thinned
```

`--thin` also takes one int for every seed (`--thin 10`) or one int per seed
in increasing seed order (`--thin 76,351,270,75`, or `--thin "[76,351,270,75]"`),
e.g. to round the auto values or override one seed.

Seeds thinned by different amounts keep different numbers of draws.
`result.csv` keeps all of them, so each seed contributes roughly its number of
independent samples. `chain_samples.nc` needs equal-length chains, so it keeps
only the first (shortest-seed) number of draws from each chain; it is for
diagnostics like r̂. `config.json` records `thin_by_seed` and each seed's τ
(`autocorrelation_by_seed`).

Each processed folder gets `result.csv`, `chain_samples.nc` (one chain per
seed, with a `seed` coordinate), `mcmc_summary.txt` (r̂ across seeds),
`model_and_priors.py` and `config.json`. To redo one, add `--overwrite`.

## 3. Plots

`processing/plots.py` writes its figures into the folder passed as `--result`.
It loads the `gcc`, `julia` and `latex` modules itself, so run it on a
workstation:

```bash
.venv/bin/python processing/plots.py --result results/final/processed/fiducial
.venv/bin/python processing/plots.py --result results/final/processed/four_components
.venv/bin/python processing/plots.py --result results/final/processed/four_regimes
.venv/bin/python processing/plots.py --result results/final/processed/broad_q
.venv/bin/python processing/plots.py --result results/final/processed/spin_magnitude_correlations

.venv/bin/python processing/plots.py --result results/final/processed/fiducial-thinned
.venv/bin/python processing/plots.py --result results/final/processed/four_components-thinned
.venv/bin/python processing/plots.py --result results/final/processed/four_regimes-thinned
.venv/bin/python processing/plots.py --result results/final/processed/broad_q-thinned
.venv/bin/python processing/plots.py --result results/final/processed/spin_magnitude_correlations-thinned
```

To look at one interactively instead:
`.venv/bin/marimo edit processing/plots.py -- --result results/final/processed/fiducial`.

Besides the per-component figures, each folder gets whole-population
("global") PPDs, i.e. all BBHs marginalised over mass, drawn in black:
`global-mass-PPD.pdf` (p(m₁)), `global-mass-ratio-PPD.pdf`,
`global-chi-eff-PPD.pdf`, `global-chi-p-PPD.pdf` (90% bands, like the
per-component 1D plots), and `global-mag-PPD.pdf` (χ₁–χ₂),
`global-tilt-PPD.pdf` (cos θ₁–cos θ₂), `global-chi-eff-chi-p-PPD.pdf`
(filled KDE contours, like the per-component 2D plots). For each
hyperposterior draw the population density is Σₖ wₖ pₖ, with
wₖ = ∫ p(m₁) ηₖ(m₁) dm₁ the component's share of all BBHs
(`ppd-cache/mass-fractions.csv`).

The q and spin models do not depend on mass, so the per-component 2D plots
sample each component's q/spin model directly, with hyperposterior draws
weighted by wₖ; this matches the full-model PPD split by component, but every
component gets `DIRECT_SAMPLES` samples. Set `USE_DIRECT_COMPONENT_SAMPLES =
False` in the notebook to go back to the full-model PPD. The macros always use
the full-model PPD.

`notebooks/paper_figures.ipynb` shows every figure of the paper
(arXiv:2610.32935) from its file in `results/final/processed/` (thinned
folders by default; set `VARIANT = ""` for unthinned where they exist). Rerun
it after regenerating plots to refresh the stored images.

`variance_tests.py` histograms the log-likelihood variance estimate
(`total_log_variance`) of the final models, including the fiducial vs
broad-q-priors comparison in the paper:
`.venv/bin/python variance_tests.py` (thinned folders; `--variant ""` for
unthinned). It writes to `results/final/processed/variance_tests/`.

To get subpopulation fractions in a primary-mass range, open
`.venv/bin/marimo edit notebooks/mass_range_fractions.py` and pick a folder
from `results/final/processed/`. For each range it reports, per component,
the fraction of all BBHs with m₁ in the range and in that component (these
sum to the fraction of all BBHs in the range), and the share of the BBHs in
the range that are in that component. The numbers come from
`ComponentMassContributions` in `src/analysis/component_mass.py`, which you
can also use directly:
`ComponentMassContributions(mass_model, mixing_model).integral(df, (5, 10), normalize=False)`.

The χ_eff/χ_p bands take the longest step (several minutes; it is cached in
`ppd-cache/`). Each draw's density is a histogram of `CHI_EFF_CHI_P_SAMPLES`
Monte Carlo samples, over a random subset of `CHI_EFF_CHI_P_DRAWS`
hyperposterior draws. Too few samples per draw makes the bands blocky.

## 4. Event-to-component assignments

Two steps per processed folder. Both take `--result <path/to/result.csv>`
(the exact, spin-relabelled CSV) and write next to it:

1. `processing/event_assignment.py` computes P(component | event) for all 259
   events, averaged over the hyperposterior draws in `result.csv`. It writes
   `event_component_assignment.csv` plus a heatmap and confidence-curve PNG.
   It uses JAX, so run it on a GPU workstation or GPU node. Its cost scales
   with the number of draws, so the commands below average over a random
   subset of 1000 draws (`--n-hyper-draws 1000`, fixed RNG seed). The
   unthinned folders have 4 × 8000 = 32000 rows. A thinned folder can have
   fewer than 1000 rows (e.g. ~270 for `four_regimes`); then every row is
   used. Drop the flag to use every row.
2. `processing/plot_event_assignment.py` turns that CSV into the two-page
   stacked-bar figure `event_assignment_ratios_stacked.pdf` (plus
   `..._page1.png`, `..._page2.png`).

The labels A, B, C, … are the spin-ordered components (Low, Medium, High, …),
because the processed `result.csv` is already relabelled.

Unthinned:

```bash
for run in fiducial four_components four_regimes broad_q spin_magnitude_correlations; do
    .venv/bin/python processing/event_assignment.py      --result results/final/processed/$run/result.csv --n-hyper-draws 1000
    .venv/bin/python processing/plot_event_assignment.py --result results/final/processed/$run/result.csv
done
```

Thinned:

```bash
for run in fiducial four_components four_regimes broad_q spin_magnitude_correlations; do
    .venv/bin/python processing/event_assignment.py      --result results/final/processed/$run-thinned/result.csv --n-hyper-draws 1000
    .venv/bin/python processing/plot_event_assignment.py --result results/final/processed/$run-thinned/result.csv
done
```
