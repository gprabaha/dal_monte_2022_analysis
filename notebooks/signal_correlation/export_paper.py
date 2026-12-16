"""Regenerate the manuscript panels from the repository root.

The pairwise crosscorrelations (`build_pair_correlations`) are the expensive
step here, not the plotting, so a successful run is cached to disk as a
pickle and reused by every later run with the same settings. Delete the cache
file to force a recompute (e.g. after a change to `SignalCorrelationSettings`
or to the upstream PSTH export).
"""

import pickle
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from dal_monte_2022_analysis.config.load import load_config
from dal_monte_2022_analysis.ephys.analysis import fixation_signal_correlation as sc
from dal_monte_2022_analysis.ephys.plotting.signal_correlation_paper import export_panels
from dal_monte_2022_analysis.runtime.io.analysis_index import build_analysis_output_dir

if __name__ == "__main__":
    settings = sc.SignalCorrelationSettings()
    root = build_analysis_output_dir(load_config(settings.cfg_path), settings.output_subdir)
    cache_path = root / "pair_correlations_cache.pkl"

    if cache_path.exists():
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        units, timeline, pairs, lags = (
            cached["units"], cached["timeline"], cached["pairs"], cached["lags_ms"]
        )
        print(f"Loaded cached pair correlations from {cache_path}")
    else:
        units, timeline = sc.load_condition_timelines(settings)
        pairs, lags = sc.build_pair_correlations(units, timeline, settings)
        with cache_path.open("wb") as handle:
            pickle.dump(
                {"units": units, "timeline": timeline, "pairs": pairs, "lags_ms": lags},
                handle,
            )
        print(f"Cached pair correlations to {cache_path}")

    export_panels(units, timeline, pairs, lags, settings, root / "figures" / "paper")
