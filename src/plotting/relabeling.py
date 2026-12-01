"""Physical component ordering and PPD component-splitting.

A run's raw hyperparameter columns are suffixed with arbitrary letters (the
labels the sampler happened to explore in) -- components are exchangeable in
the model, so the sampler swaps them freely between draws. `relabel_by_spin`
reorders them sample by sample so that on *every* posterior draw, "a" is the
lowest-spin component, "b" the next, and so on.
"""
import re

import numpy as np
import pandas as pd

_LETTER_SUFFIX_RE = re.compile(r"^(.*)_([a-z])$")
_ETA_COMPONENT_RE = re.compile(r"^(eta_spin_comp)(\d+)_regime(\d+)$")


def spin_order(posteriors, component_letters):
    """Per-sample component ranking by mean spin magnitude.

    Returns an (n_samples, n_components) int array where order[i, k] is the
    raw component index (into component_letters) ranking k-th by increasing
    0.5 * (mu_chi_1 + mu_chi_2) on draw i. Mostly useful for diagnostics --
    e.g. how often the sampler switched labels:

        pd.Series("".join(letters[j] for j in row) for row in order).value_counts()
    """
    scores = np.column_stack([
        0.5 * (posteriors[f"mu_chi_1_{letter}"].to_numpy()
               + posteriors[f"mu_chi_2_{letter}"].to_numpy())
        for letter in component_letters
    ])
    return np.argsort(scores, axis=1, kind="stable")


def relabel_by_spin(posteriors, component_letters):
    """Reorder component columns so a < b < c in mean spin, sample by sample.

    Every column that varies per component -- "<base>_<letter>" for a letter
    in component_letters, or "eta_spin_comp<N>_<rest>" -- is gathered
    row-by-row, so each draw is reordered independently. A column block
    missing some of its components is an error rather than a silent skip:
    the returned frame is fed straight to the model, so a half-relabeled
    block would mix components together.
    """
    order = spin_order(posteriors, component_letters)
    row_index = np.arange(len(posteriors))
    n_components = len(component_letters)

    letter_groups = {}
    eta_columns = []  # (column, comp_index, regime_index)
    for column in posteriors.columns:
        letter_match = _LETTER_SUFFIX_RE.match(column)
        if letter_match and letter_match.group(2) in component_letters:
            letter_groups.setdefault(letter_match.group(1), {})[letter_match.group(2)] = column
        eta_match = _ETA_COMPONENT_RE.match(column)
        if eta_match:
            eta_columns.append((column, int(eta_match.group(2)), int(eta_match.group(3))))

    relabeled = {column: posteriors[column].to_numpy() for column in posteriors.columns}

    for base, columns_by_letter in letter_groups.items():
        if set(columns_by_letter) != set(component_letters):
            raise ValueError(
                f"Cannot relabel partial component block '{base}_*': found "
                f"{sorted(columns_by_letter)}, expected {sorted(component_letters)}."
            )
        stacked = np.column_stack(
            [posteriors[columns_by_letter[letter]].to_numpy() for letter in component_letters]
        )
        for target_index, target_letter in enumerate(component_letters):
            relabeled[f"{base}_{target_letter}"] = stacked[row_index, order[:, target_index]]

    if eta_columns:
        # Whichever of "comp" or "regime" has exactly n_components distinct
        # values is the physical-component axis to permute; the other is just
        # a grouping key (however many mass regimes it has -- 3, 4, whatever).
        # Some runs' hyperparameters end up with these swapped relative to
        # gravpop's own comp=component/regime=mass-regime convention, so we
        # detect rather than assume.
        comp_values = sorted({comp for _, comp, _ in eta_columns})
        regime_values = sorted({regime for _, _, regime in eta_columns})
        if len(comp_values) == n_components:
            component_axis, fixed_values = "comp", regime_values
        elif len(regime_values) == n_components:
            component_axis, fixed_values = "regime", comp_values
        else:
            raise ValueError(
                f"Cannot relabel eta_spin_comp*_regime* columns: neither the "
                f"comp axis ({len(comp_values)} values: {comp_values}) nor the "
                f"regime axis ({len(regime_values)} values: {regime_values}) "
                f"has {n_components} values, matching component_letters={component_letters}."
            )

        for fixed_value in fixed_values:
            if component_axis == "comp":
                # fixed_value is a regime index; comp is the swappable axis.
                columns_by_component = {
                    comp: column for column, comp, regime in eta_columns if regime == fixed_value
                }
            else:
                # fixed_value is a comp index; regime is the swappable axis.
                columns_by_component = {
                    regime: column for column, comp, regime in eta_columns if comp == fixed_value
                }
            if set(columns_by_component) != set(range(n_components)):
                raise ValueError(
                    f"Cannot relabel partial fraction block (fixed {component_axis}={fixed_value}): "
                    f"found components {sorted(columns_by_component)}, expected {list(range(n_components))}."
                )
            stacked = np.column_stack(
                [posteriors[columns_by_component[i]].to_numpy() for i in range(n_components)]
            )
            for target_index in range(n_components):
                if component_axis == "comp":
                    new_name = f"eta_spin_comp{target_index}_regime{fixed_value}"
                else:
                    new_name = f"eta_spin_comp{fixed_value}_regime{target_index}"
                relabeled[new_name] = stacked[row_index, order[:, target_index]]

    return pd.DataFrame(relabeled, index=posteriors.index)
