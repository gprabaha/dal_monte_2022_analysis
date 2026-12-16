"""Regenerate the population PC subspace manuscript panels (A/B/C).

Loading the combined PSTH export and fitting full-rank PCA per region is the
step worth not repeating on every run, so a successful run is cached to disk
as a pickle and reused by later runs with the same window/scope. Delete the
cache file to force a recompute (e.g. after a change to the input PSTH export
or to ``WINDOW_MS``).
"""

import pickle
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from dal_monte_2022_analysis.config.load import load_config
from dal_monte_2022_analysis.ephys.analysis import fixation_population_pc_subspace as pcs
from dal_monte_2022_analysis.ephys.plotting import population_pc_subspace_paper as paper

DATASET_CFG_PATH = "configs/dataset.yaml"
WINDOW_MS = (-500.0, 500.0)
VARIANCE_THRESHOLD = 0.95

if __name__ == "__main__":
    root = pcs.resolve_output_dir(DATASET_CFG_PATH, scope="all_units")
    cache_path = root / "pc_subspace_cache.pkl"

    if cache_path.exists():
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        populations = cached["populations"]
        fits_by_region = cached["fits_by_region"]
        shared_n_components = cached["shared_n_components"]
        print(f"Loaded cached populations/fits from {cache_path}")
    else:
        populations = pcs.load_region_populations(DATASET_CFG_PATH, window_ms=WINDOW_MS)
        fits_by_region = {
            region: pcs.fit_all_scopes(population) for region, population in populations.items()
        }
        shared_n_components, _ = pcs.resolve_shared_n_components(
            fits_by_region, threshold=VARIANCE_THRESHOLD
        )
        with cache_path.open("wb") as handle:
            pickle.dump(
                {
                    "populations": populations,
                    "fits_by_region": fits_by_region,
                    "shared_n_components": shared_n_components,
                },
                handle,
            )
        print(f"Cached populations/fits to {cache_path}")

    print(f"shared_n_components = {shared_n_components}")

    paper.export_panels(
        populations,
        fits_by_region,
        n_components_dynamics=shared_n_components,
        output_dir=root / "figures" / "paper",
    )
