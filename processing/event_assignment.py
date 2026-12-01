"""
Per-event posterior component-assignment scores.

Usage
-----
python processing/event_assignment.py --result results/final/processed/fiducial/result.csv [--n-hyper-draws N]

Loads a hyperposterior CSV plus the model_and_priors.py in the same folder and
computes, for every event in the catalog, the posterior probability that it
belongs to each spin-sector mixture component (A/B/C/...). The CSV must be
relabelled by spin (A the lowest-spin component, B the next, ... on every
draw): the result.csv of a combine_seeds.py processed folder is, and older
folders have e.g. result_reordered.csv.

Writes next to the CSV (TAG is empty for result.csv, else "_<csv stem>", so
several CSVs in one folder don't overwrite each other):
    event_component_assignment{TAG}.csv
    event_component_assignment{TAG}_heatmap.png
    event_component_assignment{TAG}_confidence.png
Plot the per-event stacked bars afterwards with
processing/plot_event_assignment.py, passing the same --result.

Math
----
The spin sector is a `ConditionalMixtureHybrid`:

    pi(chi, q | m1, Lambda) = sum_p  w_p(m1 | Lambda) * a_p(chi | Lambda) * s_p(q | Lambda)

where w_p are the (mass-dependent) mixing fractions, a_p is the analytic
(spin-magnitude/tilt kernel) density for component p, and s_p is the sampled
(mass-ratio) density for component p.

For a single hyperparameter draw theta, PE sample n of event e, the
un-normalized log-weight of component p is

    term_p(e,n) = log w_p(e,n) + logsumexp_k[ log_Z(e,n,k) + log_a_p(e,k) ] + log s_p(e,n)

(this is precisely what `ConditionalMixtureHybrid.log_contract_with_responsibilities`
computes internally, just without collapsing over p). Softmax over p gives
P(component=p | e, n, theta).

The event-level PE samples are then combined with their proper importance
weights (the same per-(e,n) weights `MarginalizedHybridLikelihood` uses
internally, which fold in the mass and redshift sectors too, since those are
shared across components and cancel out of the p-softmax but not out of the
n-weighting):

    P(component=p | e, theta) = sum_n W(e,n,theta) * P(component=p | e, n, theta)

Finally we Monte-Carlo average over the hyperposterior draws theta (the rows
of result.csv) to marginalize the population-level uncertainty:

    P(component=p | e) = mean_theta P(component=p | e, theta)

This is the event's "assignment score" per component; it sums to 1 across
components for every event. Pairwise ratios of these posterior means are
reported as posterior-odds ("Bayes-factor-like") numbers.
"""

import argparse
import sys
from pathlib import Path

# so 'import src...' works regardless of the cwd
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gravpop import load_run, log_or_neg_inf

seed = 0
rng = np.random.default_rng(seed)

# -----------------------------------------------------------------------------
# CONFIGURE: which run to analyze, and how many hyperposterior draws to use.
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Compute posterior event-to-component assignment ratios for one run."
)
parser.add_argument("result", nargs="?", default=None,
                    help="Spin-relabelled hyperposterior CSV, next to model_and_priors.py (positional).")
parser.add_argument("--result", dest="result_flag", default=None,
                    help="Spin-relabelled hyperposterior CSV (named).")
parser.add_argument(
    "--n-hyper-draws",
    type=int,
    default=None,
    help="Optional number of randomly selected hyperposterior draws to use (default: all rows).",
)
parser.add_argument(
    "--event-list",
    type=Path,
    default=None,
    help=(
        "Text file with one event name per line, in event-data order. Defaults to "
        "event_list_<date>.txt next to the run's event_data_<date>.hdf5."
    ),
)
parser.add_argument(
    "--event-batch-size",
    type=int,
    default=16,
    help="Number of events evaluated together on the accelerator (default: 16).",
)
args = parser.parse_args()

result_csv = args.result_flag or args.result
if result_csv is None:
    parser.error("a result CSV is required (--result or positional)")
result_csv = Path(result_csv)
if result_csv.suffix != ".csv" or not result_csv.is_file():
    parser.error(f"--result must be an existing .csv file, got {result_csv}")
result_folder = result_csv.parent
tag = "" if result_csv.stem == "result" else f"_{result_csv.stem}"
output_stem = result_folder / f"event_component_assignment{tag}"
n_hyper_draws = args.n_hyper_draws  # None -> use all result.csv rows
event_batch_size = args.event_batch_size
component_labels = None  # e.g. ["A", "B", "C"]; None -> auto A, B, C, ...

if event_batch_size < 1:
    parser.error("--event-batch-size must be at least 1")

# -----------------------------------------------------------------------------
# Load the run: HybridLikelihood with data intact + hyperposterior samples.
# -----------------------------------------------------------------------------
run = load_run(result_folder / "model_and_priors.py")
HL = run["HL"]
df_full = pd.read_csv(result_csv)

full_model = HL.models[0]
mass_model = full_model.models[0]
redshift_model = full_model.models[1]
spin_model = full_model.models[2]  # ConditionalMixtureHybrid

P = len(spin_model.component_models)
if component_labels is None:
    component_labels = list("ABCDEFGHIJ")[:P]

E, N, K = HL.E, HL.N, HL.K
event_data = HL.event_data
log_Z = HL.event_log_responsibilities  # (E, N, K)

if n_hyper_draws is not None and n_hyper_draws < len(df_full):
    draw_idx = rng.choice(len(df_full), size=n_hyper_draws, replace=False)
    df = df_full.iloc[draw_idx].reset_index(drop=True)
else:
    if n_hyper_draws is not None and n_hyper_draws > len(df_full):
        print(f"Requested {n_hyper_draws} hyperposterior draws but {result_csv.name} "
              f"has only {len(df_full)}; using all of them.", flush=True)
    df = df_full

hyper_var_names = [c for c in df.columns if c not in ("Unnamed: 0",)]


def _row_to_params(row):
    return {k: jnp.asarray(float(row[k])) for k in hyper_var_names if k in row}


def _per_draw_assignment(event_data_batch, log_Z_batch, params):
    """Return (batch_events, P) membership probabilities for one draw."""
    # This reproduces HL.get_event_log_weights using only the current event
    # batch, avoiding the full E x N x K intermediate tensor on the GPU.
    event_log_weights = -log_or_neg_inf(event_data_batch["prior"])
    for model in HL.models:
        event_log_weights = event_log_weights + model.log_contract_with_responsibilities(
            log_Z_batch, event_data_batch, params
        )
    logW = event_log_weights - jax.scipy.special.logsumexp(
        event_log_weights, axis=-1, keepdims=True
    )

    log_ws = spin_model.mixing_model.log_weights_normalized(
        event_data_batch, params
    )  # (batch_events, N, P)

    terms = []
    for p in range(P):
        log_a = spin_model._log_analytic(p, event_data_batch, params)  # (batch_events, K)
        s = spin_model._sampled_product(p, event_data_batch, params)  # (batch_events, N)
        log_a_exp = log_a[..., None, :]
        log_C_p = jax.scipy.special.logsumexp(
            log_Z_batch + log_a_exp, axis=-1
        )  # (batch_events, N)
        term = log_ws[..., p] + log_C_p + jnp.log(jnp.clip(s, 1e-300))
        terms.append(term)
    terms = jnp.stack(terms, axis=-1)  # (batch_events, N, P)
    denom = jax.scipy.special.logsumexp(terms, axis=-1, keepdims=True)
    # A handful of PE samples can have -inf density under every component at
    # once (0/0 in the softmax). Those samples already carry ~0 weight in
    # logW (the full mixture density is -inf there too), so substituting a
    # finite placeholder here is safe -- it gets multiplied out by logW below
    # instead of poisoning the sum with NaN.
    log_p_membership = jnp.where(jnp.isfinite(denom), terms - denom, -jnp.log(P))

    log_assignment = jax.scipy.special.logsumexp(
        logW[..., None] + log_p_membership, axis=1
    )  # (batch_events, P)
    return jnp.exp(log_assignment)


_per_draw_assignment_jit = jax.jit(_per_draw_assignment)

# -----------------------------------------------------------------------------
# Loop over hyperposterior draws sequentially. Events are evaluated in batches
# so the GPU only holds one (event_batch_size, N, K)-scale intermediate at once.
# -----------------------------------------------------------------------------
def _event_batch(start, stop):
    return {
        key: value[start:stop]
        if hasattr(value, "ndim") and value.ndim > 0 and value.shape[0] == E
        else value
        for key, value in event_data.items()
    }


assignment_sum = np.zeros((E, P))
assignment_sum_sq = np.zeros((E, P))
print(
    f"Using JAX backend {jax.default_backend()} with event batches of "
    f"{event_batch_size} ({E} events, {len(df)} hyperposterior draws).",
    flush=True,
)
for i in range(len(df)):
    params = _row_to_params(df.iloc[i])
    draw_assignment = np.empty((E, P))
    for start in range(0, E, event_batch_size):
        stop = min(start + event_batch_size, E)
        draw_assignment[start:stop] = np.asarray(
            _per_draw_assignment_jit(_event_batch(start, stop), log_Z[start:stop], params)
        )
    assignment_sum += draw_assignment
    assignment_sum_sq += draw_assignment**2
    if (i + 1) % 20 == 0 or (i + 1) == len(df):
        print(f"[{i + 1}/{len(df)}] hyperposterior draws processed", flush=True)

assignment_mean = assignment_sum / len(df)
assignment_std = np.sqrt(
    np.maximum(assignment_sum_sq / len(df) - assignment_mean**2, 0.0)
)

# -----------------------------------------------------------------------------
# Event names. event_data_<date>.hdf5 does not store them; they are in the
# event_list_<date>.txt written alongside it, in the same order.
# -----------------------------------------------------------------------------
def _read_event_names(n_events, event_data_file, event_list=None):
    if event_list is None:
        event_data_file = Path(event_data_file)
        event_list = event_data_file.with_name(
            event_data_file.stem.replace("event_data", "event_list", 1) + ".txt"
        )
    event_list = Path(event_list)
    if not event_list.exists():
        raise FileNotFoundError(f"No event list at {event_list}; pass --event-list")
    names = [line.strip() for line in event_list.read_text().splitlines() if line.strip()]
    if len(names) != n_events:
        raise RuntimeError(
            f"{event_list} lists {len(names)} events, but the event data has "
            f"E={n_events} rows. Pass --event-list pointing to the list that matches "
            "this event-data file."
        )
    return names


event_data_file = run["run_config"].get("event_data_file")
if not event_data_file:
    raise RuntimeError("The loaded run has no event_data_file in its configuration.")
event_names = _read_event_names(E, event_data_file, args.event_list)

# -----------------------------------------------------------------------------
# Assemble results table.
# -----------------------------------------------------------------------------
result_df = pd.DataFrame(
    {"event_index": np.arange(E), "event": event_names}
    | {f"p_{lab}": assignment_mean[:, k] for k, lab in enumerate(component_labels)}
    | {f"p_{lab}_std": assignment_std[:, k] for k, lab in enumerate(component_labels)}
)

top_idx = assignment_mean.argmax(axis=1)
result_df["top_component"] = [component_labels[i] for i in top_idx]
result_df["top_prob"] = assignment_mean[np.arange(E), top_idx]

sorted_probs = np.sort(assignment_mean, axis=1)
second_prob = sorted_probs[:, -2] if P > 1 else np.zeros(E)
result_df["log_odds_top_vs_second"] = np.log(
    np.clip(result_df["top_prob"].values, 1e-12, None)
) - np.log(np.clip(second_prob, 1e-12, None))

result_df = result_df.sort_values("top_prob", ascending=False).reset_index(drop=True)
result_df.to_csv(f"{output_stem}.csv", index=False)
print(f"Wrote {output_stem}.csv")

# -----------------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------------
def plot_assignment_heatmap():
    order = np.argsort(-assignment_mean.max(axis=1))
    fig, ax = plt.subplots(figsize=(6, max(4, 0.05 * E)), dpi=200)
    im = ax.imshow(
        assignment_mean[order], aspect="auto", cmap="viridis", vmin=0, vmax=1
    )
    ax.set_xticks(range(P))
    ax.set_xticklabels(component_labels)
    ax.set_yticks([])
    ax.set_ylabel(f"events (n={E}, sorted by assignment confidence)")
    ax.set_xlabel("component")
    fig.colorbar(im, ax=ax, label="posterior membership probability")
    fig.tight_layout()
    fig.savefig(f"{output_stem}_heatmap.png", bbox_inches="tight")


def plot_confidence_curve():
    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    top_sorted = np.sort(result_df["top_prob"].values)[::-1]
    ax.plot(np.arange(1, E + 1), top_sorted, lw=2)
    ax.axhline(1.0 / P, color="gray", ls="--", lw=1, label="chance level (1/P)")
    ax.set_xlabel("event rank")
    ax.set_ylabel("posterior prob. of\ntop-assigned component")
    ax.set_ylim(0, 1.02)
    ax.legend()
    fig.savefig(f"{output_stem}_confidence.png", bbox_inches="tight")


plot_assignment_heatmap()
plot_confidence_curve()

print("\nMost confidently assigned events (top 10):")
print(result_df.head(10).to_string(index=False))
print("\nLeast confidently assigned events (bottom 10, most ambiguous):")
print(result_df.tail(10).to_string(index=False))
