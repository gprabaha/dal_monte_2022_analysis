"""Letter-width manuscript panels for the population PC subspace notebooks.

Three panels, each one row spanning a letter-page figure width:

- **A** -- top-3 PC trajectories, one minimal 3D panel per region, all drawn
  from the same camera angle with unit-length axis indicators and each
  trajectory's centroid joined to the origin by a dotted line.
- **B** -- box plots of the 3D (PC1-3) Euclidean distance between each pair of
  fixation conditions, with FDR-corrected pairwise significance brackets.
- **C** -- the deviation-correlation ("comovement") measure: two worked
  examples (top row PC1, bottom row the dot product summed across every
  retained PC) plus a third column summarising the same dot-product
  distribution, as box plots, across all regions and condition pairs.
"""

from __future__ import annotations

from itertools import combinations
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon

from dal_monte_2022_analysis.core.stats.correction import apply_adjusted_pvalues
from dal_monte_2022_analysis.ephys.analysis import fixation_population_pc_subspace as pcs
from dal_monte_2022_analysis.ephys.plotting.fixation_population_pc_subspace import PAIR_PLOT_STYLES
from dal_monte_2022_analysis.ephys.plotting.thesis_common import (
    CONDITION_COLORS,
    CONDITION_SHORT_LABELS,
    INK,
    MUTED_INK,
    ThesisFigureSettings,
    apply_thesis_plot_style,
    mark_contrasts,
    ordered_regions,
    region_label,
)

#: Matches the (post-widening) 4-panel signal-correlation timeseries figure,
#: so every manuscript figure in this notebook spans the same page width.
FIGURE_WIDTH_IN = 8.28

PAIR_SHORT_LABELS: dict[str, str] = {
    "face_interactive__vs__face_non_interactive": "IF/NF",
    "face_interactive__vs__object": "IF/OB",
    "face_non_interactive__vs__object": "NF/OB",
}


def _panel(letter: str, width: float, height: float):
    fig = plt.figure(figsize=(width, height))
    fig.text(.02 / width, 1 - .035 / height, letter, va="top", weight="bold", fontsize=11, color=INK)
    return fig


def _stars(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def _condition_style(condition: str) -> dict:
    return {
        "color": CONDITION_COLORS.get(str(condition), MUTED_INK),
        "label": CONDITION_SHORT_LABELS.get(str(condition), str(condition)),
    }


def _pair_display(label: str) -> str:
    first, second = str(label).split("__vs__")
    return f"{CONDITION_SHORT_LABELS.get(first, first)} vs {CONDITION_SHORT_LABELS.get(second, second)}"


def _clean_axes(ax) -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(length=2.4, width=.6, labelsize=6.5, colors=INK)


# --------------------------------------------------------------------------- #
# A. 3D PC trajectories, one shared camera angle for every region
# --------------------------------------------------------------------------- #


def _project_to_screen(points: np.ndarray, elev: float, azim: float) -> np.ndarray:
    """Orthographic 3D -> 2D projection matching matplotlib's ``view_init``."""
    elevation = np.radians(float(elev))
    azimuth = np.radians(float(azim))
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    up = np.array(
        [
            -np.sin(elevation) * np.cos(azimuth),
            -np.sin(elevation) * np.sin(azimuth),
            np.cos(elevation),
        ]
    )
    return np.stack([points @ right, points @ up], axis=1)


def _separation_score(screen_by_condition: Mapping[str, np.ndarray]) -> float:
    """Product of (closest-trajectory-gap) and (how unfolded each stays)."""
    conditions = list(screen_by_condition)
    global_scale = float(
        np.ptp(np.concatenate([screen_by_condition[name] for name in conditions], axis=0), axis=0).max()
    )
    if global_scale <= 1e-12:
        return -np.inf

    separation = np.inf
    for first, second in combinations(conditions, 2):
        a = screen_by_condition[first]
        b = screen_by_condition[second]
        gaps = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
        separation = min(separation, float(np.min(gaps)) / global_scale)

    unfolding = []
    for name in conditions:
        points = screen_by_condition[name]
        local_scale = float(np.ptp(points, axis=0).max())
        if local_scale <= 1e-12:
            unfolding.append(0.0)
            continue
        gaps = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        np.fill_diagonal(gaps, np.inf)
        for offset in (1, 2, 3):
            index = np.arange(points.shape[0] - offset)
            gaps[index, index + offset] = np.inf
            gaps[index + offset, index] = np.inf
        unfolding.append(float(np.median(np.min(gaps, axis=1))) / local_scale)

    return float(separation) * float(np.mean(unfolding))


def shared_view_angle(
    fits_by_region: Mapping[str, Mapping[str, "pcs.PopulationPCAFit"]],
    *,
    n_components: int = 3,
    elev_grid: Sequence[float] = tuple(range(-30, 55, 5)),
    azim_grid: Sequence[float] = tuple(range(-180, 180, 5)),
) -> tuple[float, float]:
    """One (elev, azim) that separates the three conditions well in *every* region.

    Each region is scored with the same objective :func:`plot_pc_trajectories_3d`
    uses per-region, but the scores are summed across regions before picking the
    camera, so the one angle returned is a compromise that keeps all four panels
    legible rather than four separately flattering views.
    """
    regions = ordered_regions(fits_by_region)
    normalized: dict[str, dict[str, np.ndarray]] = {}
    for region in regions:
        fit = fits_by_region[region]["concatenated"]
        scores = {
            condition: np.asarray(fit.scores_by_condition[condition], dtype=float)[:n_components, :]
            for condition in fit.conditions
        }
        stacked = np.concatenate([values.T for values in scores.values()], axis=0)
        scale = np.abs(stacked).max(axis=0)
        scale[scale <= 1e-12] = 1.0
        normalized[region] = {condition: (values.T / scale).T for condition, values in scores.items()}

    best = (-np.inf, 22.0, -58.0)
    for elev in elev_grid:
        for azim in azim_grid:
            total = 0.0
            for region in regions:
                screen = {
                    condition: _project_to_screen(values.T, elev, azim)
                    for condition, values in normalized[region].items()
                }
                total += _separation_score(screen)
            if total > best[0]:
                best = (total, float(elev), float(azim))
    return best[1], best[2]


def _trajectories_panel(
    fits_by_region: Mapping[str, Mapping[str, "pcs.PopulationPCAFit"]],
    *,
    n_components: int = 3,
) -> plt.Figure:
    regions = ordered_regions(fits_by_region)
    elev, azim = shared_view_angle(fits_by_region, n_components=n_components)

    fig = _panel("A", FIGURE_WIDTH_IN, 1.95)
    left, right, bottom, top = 0.015, 0.985, 0.165, 0.865
    gap = 0.018
    n_cols = len(regions)
    panel_w = (right - left - gap * (n_cols - 1)) / n_cols

    axis_len = 1.0
    label_len = 1.16
    limit = 1.32
    for index, region in enumerate(regions):
        x0 = left + index * (panel_w + gap)
        ax = fig.add_axes([x0, bottom, panel_w, top - bottom], projection="3d")
        fit = fits_by_region[region]["concatenated"]
        centers = np.asarray(fit.bin_centers_s, dtype=float)
        onset_index = int(np.argmin(np.abs(centers)))

        scores = {
            condition: np.asarray(fit.scores_by_condition[condition], dtype=float)[:3, :]
            for condition in fit.conditions
        }
        stacked = np.concatenate([values.T for values in scores.values()], axis=0)
        scale = np.abs(stacked).max(axis=0)
        scale[scale <= 1e-12] = 1.0

        for condition, values in scores.items():
            path = values / scale[:, None]
            style = _condition_style(condition)
            ax.plot(path[0], path[1], path[2], color=style["color"], lw=1.5, solid_capstyle="round")
            ax.scatter(
                *path[:, onset_index], color=style["color"], s=34, marker="*",
                depthshade=False, edgecolors="white", linewidths=0.4, zorder=5,
            )
            centroid = path.mean(axis=1)
            ax.plot(
                [0, centroid[0]], [0, centroid[1]], [0, centroid[2]],
                color=style["color"], lw=0.9, ls=(0, (1.4, 1.4)), alpha=0.85,
            )
            ax.scatter(
                *centroid, color=style["color"], s=32, marker="D",
                depthshade=False, edgecolors="white", linewidths=0.5, zorder=6,
            )

        for vec, label in zip(np.eye(3), ("PC1", "PC2", "PC3")):
            tip = vec * axis_len
            label_tip = vec * label_len
            ax.plot([0, tip[0]], [0, tip[1]], [0, tip[2]], color=MUTED_INK, lw=0.9)
            ax.text(
                label_tip[0], label_tip[1], label_tip[2], label,
                fontsize=6, color=MUTED_INK, ha="center", va="center",
            )
        ax.scatter([0], [0], [0], color=INK, s=9, marker="o", zorder=7)

        ax.set_proj_type("ortho")
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((1, 1, 1), zoom=2.3)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_zlim(-limit, limit)
        ax.set_axis_off()
        ax.set_title(f"{region_label(region)}  (n = {fit.components.shape[1]})", loc="left", fontsize=7.5)

    handles = [
        Line2D([0], [0], color=_condition_style(c)["color"], lw=1.6, label=_condition_style(c)["label"])
        for c in pcs.CONDITION_ORDER
    ]
    handles += [
        Line2D([0], [0], color=MUTED_INK, lw=0, marker="*", ms=7, label="Fixation onset"),
        Line2D([0], [0], color=MUTED_INK, lw=0, marker="D", ms=6, label="Centroid"),
        Line2D([0], [0], color=MUTED_INK, lw=1.0, ls=(0, (1.4, 1.4)), label="Centroid to origin"),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles), fontsize=6.3, frameon=False,
    )
    return fig


# --------------------------------------------------------------------------- #
# B. Box plots of the 3D (PC1-3) Euclidean distance between condition pairs
# --------------------------------------------------------------------------- #


def build_separation_distances(
    fits_by_region: Mapping[str, Mapping[str, "pcs.PopulationPCAFit"]],
    *,
    n_components: int = 3,
) -> dict[tuple[str, str], np.ndarray]:
    """Per-bin Euclidean distance (in the top ``n_components`` PCs) between pairs.

    One array per (region, pair_label), length = number of time bins. These are
    the same PC1-3 trajectories drawn in panel A, so panel B is a direct
    quantitative readout of the separation panel A shows by eye.
    """
    distances: dict[tuple[str, str], np.ndarray] = {}
    for region, fits in fits_by_region.items():
        fit = fits["concatenated"]
        for condition_a, condition_b in combinations(fit.conditions, 2):
            key = (str(region), pcs.pair_label(condition_a, condition_b))
            a = np.asarray(fit.scores_by_condition[condition_a], dtype=float)[:n_components, :]
            b = np.asarray(fit.scores_by_condition[condition_b], dtype=float)[:n_components, :]
            distances[key] = np.linalg.norm(a - b, axis=0)
    return distances


def build_separation_contrasts(
    distances: Mapping[tuple[str, str], np.ndarray],
    regions: Sequence[str],
) -> pd.DataFrame:
    """Paired (matched by time bin) Wilcoxon contrasts between the 3 pairs, per region.

    Time bins are the matched sample: the same bin gives one distance value for
    each of the three condition pairs, so a signed-rank test on the paired
    differences is the natural non-parametric comparison. FDR is pooled across
    every region x pair-of-pairs test in one family.
    """
    rows: list[dict] = []
    for region in regions:
        pairs_here = [pair for (reg, pair) in distances if reg == region]
        for first, second in combinations(pairs_here, 2):
            x = distances[(region, first)]
            y = distances[(region, second)]
            if np.allclose(x, y):
                statistic, p_value = 0.0, 1.0
            else:
                statistic, p_value = wilcoxon(x, y, alternative="two-sided")
            rows.append(
                {
                    "region": region,
                    "pair_a": first,
                    "pair_b": second,
                    "n_bins": int(x.size),
                    "median_distance_a": float(np.median(x)),
                    "median_distance_b": float(np.median(y)),
                    "statistic": float(statistic),
                    "p_value": float(p_value),
                }
            )
    table = pd.DataFrame(rows)
    return apply_adjusted_pvalues(table, p_col="p_value", out_col="p_value_fdr", method="fdr_bh")


def _separation_boxplots_panel(
    fits_by_region: Mapping[str, Mapping[str, "pcs.PopulationPCAFit"]],
    *,
    n_components: int = 3,
) -> tuple[plt.Figure, pd.DataFrame]:
    regions = ordered_regions(fits_by_region)
    distances = build_separation_distances(fits_by_region, n_components=n_components)
    contrasts = build_separation_contrasts(distances, regions)
    pair_order = list(PAIR_PLOT_STYLES)

    fig = _panel("B", FIGURE_WIDTH_IN, 2.4)
    left, right, bottom, top = 0.07, 0.99, 0.175, 0.84
    gap = 0.03
    n_cols = len(regions)
    panel_w = (right - left - gap * (n_cols - 1)) / n_cols

    axes = []
    for index, region in enumerate(regions):
        x0 = left + index * (panel_w + gap)
        ax = fig.add_axes([x0, bottom, panel_w, top - bottom])
        axes.append(ax)
        fit = fits_by_region[region]["concatenated"]

        values = [distances[(region, pair)] for pair in pair_order]
        box = ax.boxplot(
            values,
            positions=range(len(pair_order)),
            widths=0.62,
            showfliers=False,
            patch_artist=True,
            medianprops=dict(color=INK, lw=1.3),
            whiskerprops=dict(color=INK, lw=0.9),
            capprops=dict(color=INK, lw=0.9),
            boxprops=dict(lw=0.8, edgecolor=INK),
        )
        for patch, pair in zip(box["boxes"], pair_order):
            patch.set_facecolor(PAIR_PLOT_STYLES[pair][0])
            patch.set_alpha(0.55)

        ax.set_ylim(bottom=0)
        bars = []
        region_contrasts = contrasts.loc[contrasts["region"] == region]
        for _, row in region_contrasts.iterrows():
            label = _stars(float(row["p_value_fdr"]))
            if not label:
                continue
            bars.append((pair_order.index(row["pair_a"]), pair_order.index(row["pair_b"]), label))
        mark_contrasts(ax, bars, fontsize=6.3, pad_frac=0.035, step_frac=0.1)

        ax.set_xticks(range(len(pair_order)))
        ax.set_xticklabels([PAIR_SHORT_LABELS[pair] for pair in pair_order], fontsize=6.5)
        ax.set_title(f"{region_label(region)}  (n = {fit.components.shape[1]})", loc="left", fontsize=7.5)
        _clean_axes(ax)

    axes[0].set_ylabel("Euclidean distance\n(PC1–PC3, a.u.)", fontsize=7.2)

    handles = [
        Line2D([0], [0], color=PAIR_PLOT_STYLES[pair][0], lw=6, alpha=0.65, label=_pair_display(pair))
        for pair in pair_order
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles), fontsize=6.5, frameon=False,
    )
    return fig, contrasts


# --------------------------------------------------------------------------- #
# C. Comovement ("excursion overlap after centroid removal")
# --------------------------------------------------------------------------- #


def build_comovement_profiles(
    populations: Mapping[str, "pcs.RegionPopulation"],
    fits_by_region: Mapping[str, Mapping[str, "pcs.PopulationPCAFit"]],
    *,
    n_components: int,
) -> dict[tuple[str, str], dict]:
    """``deviation_correlation_profile`` for every region x condition pair."""
    profiles: dict[tuple[str, str], dict] = {}
    for region, population in populations.items():
        fit = fits_by_region[region]["concatenated"]
        for condition_a, condition_b in combinations(fit.conditions, 2):
            key = (str(region), pcs.pair_label(condition_a, condition_b))
            profiles[key] = pcs.deviation_correlation_profile(
                population, fit, condition_a, condition_b, n_components=n_components
            )
    return profiles


def build_comovement_shift_test(
    populations: Mapping[str, "pcs.RegionPopulation"],
    fits_by_region: Mapping[str, Mapping[str, "pcs.PopulationPCAFit"]],
    *,
    n_components: int,
) -> pd.DataFrame:
    """Circular-shift test for every region x pair, FDR-pooled across all of them.

    ``test_deviation_correlation`` itself returns only the raw shift-null
    p-value; the 4 regions x 3 pairs are one family of 12 tests, so FDR is
    applied here rather than reading the raw p-values off directly.
    """
    table = pcs.test_deviation_correlation(populations, fits_by_region, n_components=n_components)
    return apply_adjusted_pvalues(table, p_col="p_value", out_col="p_value_fdr", method="fdr_bh")


def _comovement_panel(
    profiles: Mapping[tuple[str, str], dict],
    shift_test: pd.DataFrame,
    *,
    regions: Sequence[str],
    example_region: str = "bla",
    example_pairs: Sequence[tuple[str, str]] = (
        ("face_interactive", "face_non_interactive"),
        ("face_interactive", "object"),
    ),
) -> plt.Figure:
    examples = [profiles[(example_region, pcs.pair_label(a, b))] for a, b in example_pairs]
    pair_order = list(PAIR_PLOT_STYLES)

    fig = _panel("C", FIGURE_WIDTH_IN, 2.5)
    grid_left, grid_right, grid_bottom, grid_top = 0.065, 0.99, 0.195, 0.83
    col_gap = 0.052
    col_w = (grid_right - grid_left - 2 * col_gap) / 3
    row_gap = 0.045
    row_h_top = 0.285
    row_h_bottom = (grid_top - grid_bottom) - row_h_top - row_gap

    trace_axes, product_axes = [], []
    for col, profile in enumerate(examples):
        x0 = grid_left + col * (col_w + col_gap)
        ax_top = fig.add_axes([x0, grid_bottom + row_h_bottom + row_gap, col_w, row_h_top])
        ax_bottom = fig.add_axes([x0, grid_bottom, col_w, row_h_bottom], sharex=ax_top)
        trace_axes.append(ax_top)
        product_axes.append(ax_bottom)

        centers = np.asarray(profile["bin_centers_s"], dtype=float) * 1000.0
        style_a = _condition_style(profile["condition_a"])
        style_b = _condition_style(profile["condition_b"])
        ax_top.plot(centers, np.asarray(profile["deviation_a"])[0], color=style_a["color"], lw=1.1)
        ax_top.plot(centers, np.asarray(profile["deviation_b"])[0], color=style_b["color"], lw=1.1, ls="--")
        ax_top.axhline(0.0, color=MUTED_INK, lw=0.6)
        ax_top.axvline(0.0, color=MUTED_INK, lw=0.6, ls=":")
        plt.setp(ax_top.get_xticklabels(), visible=False)
        ax_top.set_title(
            f"{region_label(example_region)}: {style_a['label']} vs {style_b['label']}",
            loc="left", fontsize=7.3,
        )
        if col == 0:
            ax_top.set_ylabel("PC1 deviation\nfrom centroid (a.u.)", fontsize=6.6)

        per_bin = np.asarray(profile["per_bin_product"], dtype=float)
        ax_bottom.fill_between(centers, 0.0, per_bin, where=per_bin >= 0, color="#2a7f62", alpha=0.55, linewidth=0)
        ax_bottom.fill_between(centers, 0.0, per_bin, where=per_bin < 0, color="#a33a3a", alpha=0.55, linewidth=0)
        ax_bottom.axhline(0.0, color=MUTED_INK, lw=0.6)
        ax_bottom.axhline(float(profile["observed"]), color=INK, lw=1.0, ls="--")
        ax_bottom.axvline(0.0, color=MUTED_INK, lw=0.6, ls=":")
        ax_bottom.set_xlabel("Time from fixation onset (ms)", fontsize=6.8)
        if col == 0:
            ax_bottom.set_ylabel(f"Dot product\n(all {profile['n_components']} PCs)", fontsize=6.6)
        for ax in (ax_top, ax_bottom):
            _clean_axes(ax)

    trace_limit = 1.08 * max(
        float(np.max(np.abs(np.asarray(profile["deviation_a"])[0]))) for profile in examples
    )
    trace_limit = max(
        trace_limit,
        1.08 * max(float(np.max(np.abs(np.asarray(profile["deviation_b"])[0]))) for profile in examples),
    )
    product_limit = 1.08 * max(
        float(np.max(np.abs(np.asarray(profile["per_bin_product"])))) for profile in examples
    )
    for ax in trace_axes:
        ax.set_ylim(-trace_limit, trace_limit)
    for ax in product_axes:
        ax.set_ylim(-product_limit, product_limit)
    for ax in trace_axes[1:] + product_axes[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)

    # Column 3: box plots of the per-bin dot product, every region x pair.
    x0 = grid_left + 2 * (col_w + col_gap)
    ax = fig.add_axes([x0, grid_bottom, col_w, grid_top - grid_bottom])
    width = 0.8 / len(pair_order)
    for pair_index, pair in enumerate(pair_order):
        offsets = np.arange(len(regions)) + pair_index * width - 0.4 + width / 2
        values = [profiles[(region, pair)]["per_bin_product"] for region in regions]
        box = ax.boxplot(
            values,
            positions=offsets,
            widths=width * 0.85,
            showfliers=False,
            patch_artist=True,
            medianprops=dict(color=INK, lw=1.1),
            whiskerprops=dict(color=INK, lw=0.8),
            capprops=dict(color=INK, lw=0.8),
            boxprops=dict(lw=0.7, edgecolor=INK),
        )
        for patch in box["boxes"]:
            patch.set_facecolor(PAIR_PLOT_STYLES[pair][0])
            patch.set_alpha(0.55)
        top_caps = box["caps"][1::2]
        for position, region, cap in zip(offsets, regions, top_caps):
            cell = shift_test[(shift_test["region"] == region) & (shift_test["pair_label"] == pair)]
            if not len(cell) or float(cell["p_value_fdr"].iloc[0]) >= 0.05:
                continue
            ax.annotate(
                "*", xy=(position, float(cap.get_ydata()[0])), xytext=(0, 1),
                textcoords="offset points", ha="center", fontsize=8, color=INK,
            )

    ax.axhline(0.0, color=MUTED_INK, lw=0.7)
    ax.set_xticks(np.arange(len(regions)))
    ax.set_xticklabels([region_label(region) for region in regions], fontsize=6.5)
    ax.set_ylabel("Dot product per bin (a.u.)", fontsize=6.6)
    ax.set_title("All regions — * above shift null (FDR p<0.05)", loc="left", fontsize=7.3)
    _clean_axes(ax)

    handles = [
        Line2D([0], [0], color=PAIR_PLOT_STYLES[pair][0], lw=6, alpha=0.65, label=_pair_display(pair))
        for pair in pair_order
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles), fontsize=6.5, frameon=False,
    )
    return fig


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #


def export_panels(
    populations: Mapping[str, "pcs.RegionPopulation"],
    fits_by_region: Mapping[str, Mapping[str, "pcs.PopulationPCAFit"]],
    *,
    n_components_dynamics: int,
    output_dir,
    n_components_distance: int = 3,
    example_region: str = "bla",
) -> None:
    """Build and save panels A, B, C plus the statistics tables behind them."""
    apply_thesis_plot_style()
    style = ThesisFigureSettings(output_dir=output_dir)
    regions = ordered_regions(fits_by_region)

    fig_a = _trajectories_panel(fits_by_region, n_components=n_components_distance)
    fig_b, separation_contrasts = _separation_boxplots_panel(
        fits_by_region, n_components=n_components_distance
    )

    profiles = build_comovement_profiles(populations, fits_by_region, n_components=n_components_dynamics)
    shift_test = build_comovement_shift_test(populations, fits_by_region, n_components=n_components_dynamics)
    fig_c = _comovement_panel(profiles, shift_test, regions=regions, example_region=example_region)

    panels = {
        "A_pc_trajectories": fig_a,
        "B_pc_separation_boxplots": fig_b,
        "C_pc_comovement_overlap": fig_c,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for stem, fig in panels.items():
        for ext in style.extensions:
            path = output_dir / f"{stem}.{ext}"
            with plt.rc_context({"pdf.compression": style.pdf_compression}):
                fig.savefig(path, transparent=True, dpi=style.png_dpi)
            print(path)
        plt.close(fig)

    separation_path = output_dir / "B_pc_separation_boxplots_stats.csv"
    separation_contrasts.round(4).to_csv(separation_path, index=False)
    print(separation_path)

    shift_test_path = output_dir / "C_pc_comovement_shift_test.csv"
    shift_test.round(4).to_csv(shift_test_path, index=False)
    print(shift_test_path)


__all__ = [
    "FIGURE_WIDTH_IN",
    "build_comovement_profiles",
    "build_comovement_shift_test",
    "build_separation_contrasts",
    "build_separation_distances",
    "export_panels",
    "shared_view_angle",
]
