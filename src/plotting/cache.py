"""On-disk CSV cache for the expensive PPD stages.

The PPD sampler and the chi_eff/chi_p resampler dominate the notebook's
runtime, and neither depends on anything downstream -- so they are computed
once, written to `<result_folder>/ppd-cache/`, and reloaded on every later
run. Restyling a figure then costs nothing.

Cache keys live in the filename (oversample, seed, samples-per-draw), so
changing one of those parameters misses the cache and recomputes rather than
silently returning a frame built with the old settings. Anything not captured
in a filename -- most importantly a changed result.csv -- is NOT detected:
pass force=True (or delete the directory) after refitting a run.
"""
from pathlib import Path

import pandas as pd

COMPONENT_COLUMN = "_component_index"


def cache_dir(result_folder):
    path = Path(result_folder) / "ppd-cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cached_frame(path, compute, force=False):
    """Return a DataFrame, computing and saving it only if not already cached."""
    path = Path(path)
    if not force and path.is_file():
        print(f"  loaded  {path.name}")
        return pd.read_csv(path)
    print(f"  compute {path.name} ...")
    frame = compute()
    frame.to_csv(path, index=False)
    return frame


def cached_component_frames(path, compute, force=False):
    """Same as cached_frame, for a list of per-component DataFrames.

    The components are stored in one CSV tagged by position, then split back
    apart on load, so the on-disk form stays a single readable table.
    """
    path = Path(path)
    if not force and path.is_file():
        print(f"  loaded  {path.name}")
        combined = pd.read_csv(path)
        return [
            group.drop(columns=COMPONENT_COLUMN).reset_index(drop=True)
            for _, group in combined.groupby(COMPONENT_COLUMN, sort=True)
        ]
    print(f"  compute {path.name} ...")
    frames = compute()
    combined = pd.concat(
        [frame.assign(**{COMPONENT_COLUMN: index}) for index, frame in enumerate(frames)],
        ignore_index=True,
    )
    combined.to_csv(path, index=False)
    return [frame.reset_index(drop=True) for frame in frames]
