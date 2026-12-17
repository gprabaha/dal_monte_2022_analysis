"""Letter-width manuscript panels for the population PC subspace notebooks.

Three panels, each one row spanning a letter-page figure width:

- **A** -- top-3 PC trajectories, one minimal panel per region, all drawn
  through the same fixed rotation (PC1 close to screen-right, PC2 exactly
  screen-up, PC3 a visible diagonal). A small 2D tripod overlay (not an origin
  marker) shows the PC1/PC2/PC3 directions, identical in every panel; each
  panel's own copy is independently anchored wherever is clearest of that
  panel's own data, searched within its bottom-left quadrant. Each
  trajectory's centroid is joined to the true origin by a dotted line, which
  is what makes the origin itself legible without drawing it explicitly.
- **B** -- box plots of the absolute difference between each pair of fixation
  conditions, along one PC at a time (PC1, PC2, PC3 shown separately, not
  aggregated), with FDR-corrected pairwise significance brackets.
- **C** -- the deviation-correlation ("comovement") measure: two worked
  examples (top row PC1, bottom row the dot product summed across every
  retained PC) plus a third column summarising the same dot-product
  distribution as box plots, with a mean-vs-zero diamond (solid/hollow) and
  FDR-corrected pairwise brackets between condition pairs, across all regions.
"""

from __future__ import annotations

from itertools import combinations
from typing import Mapping, Sequence

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import IdentityTransform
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


def _colored_title(ax, segments: Sequence[tuple[str, str]], *, fontsize: float, pad_pt: float = 4.0) -> None:
    """Center a title above ``ax`` built from differently-colored text segments.

    Plain ``ax.set_title`` cannot color individual words, and the point here
    is to let each condition name carry its own trace color so the title
    doubles as a legend. Each segment's on-screen width is measured via the
    renderer (matplotlib's "rainbow text" trick), in display (pixel) units
    at whatever DPI the screen renderer happens to use — which is not the
    DPI the figure is actually saved at. Converting that measurement to a
    pixel *position* (e.g. via an identity transform) would therefore end up
    in the wrong place once ``savefig`` re-renders at its own DPI; dividing
    by the axes' own (same-renderer) pixel size first gives a DPI-invariant
    *fraction*, so placing the text with ``ax.transAxes`` keeps it correct
    regardless of the save DPI.
    """
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    bbox = ax.get_window_extent()
    y_axes = 1.0 + (pad_pt * fig.dpi / 72.0) / bbox.height

    widths = []
    for text_str, _color in segments:
        probe = ax.text(0, 0, text_str, fontsize=fontsize, transform=IdentityTransform())
        probe.draw(renderer)
        widths.append(probe.get_window_extent(renderer=renderer).width / bbox.width)
        probe.remove()

    x_axes = 0.5 - sum(widths) / 2
    for (text_str, color), width in zip(segments, widths):
        ax.text(
            x_axes, y_axes, text_str, color=color, fontsize=fontsize,
            transform=ax.transAxes, ha="left", va="bottom", clip_on=False,
        )
        x_axes += width


def _clean_axes(ax) -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(length=2.4, width=.6, labelsize=6.5, colors=INK)


# --------------------------------------------------------------------------- #
# A. PC trajectories, one fixed rotation shared by every region
# --------------------------------------------------------------------------- #


def _cube_normalize_region(fit: "pcs.PopulationPCAFit") -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Top-3 PC scores for one region's conditions, min-max normalised into ``[0,1]^3``.

    Also returns where the true PC-space origin ``(0,0,0)`` lands in this
    same normalised frame, for the centroid-to-origin lines.
    """
    scores = {
        condition: np.asarray(fit.scores_by_condition[condition], dtype=float)[:3, :]
        for condition in fit.conditions
    }
    stacked = np.concatenate([values.T for values in scores.values()], axis=0)
    mins = stacked.min(axis=0)
    ranges = stacked.max(axis=0) - mins
    ranges[ranges <= 1e-12] = 1.0
    cube_scores = {condition: ((values.T - mins) / ranges).T for condition, values in scores.items()}
    origin = (-mins) / ranges
    return cube_scores, origin


#: Looking straight down PC3 (PC1 right, PC2 up) is the only way to get both
#: PC1 and PC2 onto the screen at full length and exactly horizontal/vertical
#: at once -- with three mutually orthogonal axes, pinning two of them to the
#: full screen width and height leaves no room for the third, which is
#: exactly the view axis and so projects to a single point. Rather than
#: searching for a "best" camera angle to work around that, this tilts that
#: degenerate view by two small fixed rotations -- about PC2, then about PC1
#: -- so PC3 swings out into a visible diagonal. Rotating about PC1 can never
#: change a vector's own PC1-component, and PC2 is the first rotation's own
#: axis, so PC2 ends up completely untouched (exactly vertical) and PC1 only
#: tilts a little, while PC3 picks up a genuine component in both screen
#: directions.
_ROTATE_ABOUT_PC2_DEG = 20.0
_ROTATE_ABOUT_PC1_DEG = 20.0


def _fixed_pc_rotation() -> np.ndarray:
    """The one fixed 3x3 rotation of (PC1, PC2, PC3) used for every panel.

    Not searched and not data-dependent — the same matrix every time, for
    every region. Column ``i`` is where ``PCi`` ends up; its first two rows
    are that PC's screen (x, y) direction, its third is how much of it is
    left in depth (simply discarded below — this is an orthographic
    projection applied by hand, not through matplotlib's 3D camera, which is
    what lets PC3 land on a genuine diagonal: matplotlib's ``elev``/``azim``
    view can never give the polar axis it rotates about any horizontal
    screen component, for *any* angle, since its "right" direction is by
    construction always perpendicular to that axis).
    """
    phi = np.radians(_ROTATE_ABOUT_PC2_DEG)
    rotate_about_pc2 = np.array(
        [[np.cos(phi), 0.0, np.sin(phi)], [0.0, 1.0, 0.0], [-np.sin(phi), 0.0, np.cos(phi)]]
    )
    theta = np.radians(_ROTATE_ABOUT_PC1_DEG)
    rotate_about_pc1 = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(theta), -np.sin(theta)], [0.0, np.sin(theta), np.cos(theta)]]
    )
    return rotate_about_pc1 @ rotate_about_pc2


#: The tripod's leg length and label distance, as a fraction of each panel's
#: own axes box — this is a 2D screen-space overlay (see
#: :func:`_trajectories_panel`), not something drawn inside the plotted data,
#: so these fractions have nothing to do with the data's scale and can be
#: sized purely for legibility. The label sits further out than the leg's end
#: so the two stay visually distinct.
_TRIPOD_AXIS_FRACTION = 0.17
_TRIPOD_LABEL_FRACTION = 0.27

#: Candidate anchor positions searched by :func:`_select_tripod_anchor`, in
#: each panel's own axes-fraction coordinates (0, 0 is the axes' bottom-left).
#: Restricting the search to this bottom-left quadrant is what keeps the
#: result reading as a conventional bottom-left axis indicator rather than
#: wherever the data happens to leave the most empty space.
_TRIPOD_ANCHOR_CANDIDATE_X = tuple(round(x, 3) for x in np.arange(0.0, 0.32, 0.02))
_TRIPOD_ANCHOR_CANDIDATE_Y = tuple(round(y, 3) for y in np.arange(0.0, 0.47, 0.02))

#: Added to the searched anchor's y-coordinate afterwards, so the tripod sits
#: a little above wherever the clearance search alone would put it, rather
#: than flush against the bottom of the panel.
_TRIPOD_ANCHOR_Y_NUDGE = 0.04


def _project_points_to_axes_fraction(ax, points_xy: np.ndarray) -> np.ndarray:
    """Where matplotlib would actually draw each 2D point, in axes fraction."""
    display = ax.transData.transform(points_xy)
    return ax.transAxes.inverted().transform(display)


def _densify_path(path: np.ndarray, factor: int = 8) -> np.ndarray:
    """Linearly interpolate extra points between a path's time-bin samples.

    The clearance check in :func:`_select_tripod_anchor` needs to see
    roughly where the rendered line actually goes, not just its original
    samples — two consecutive time bins of a sharply curling trajectory can
    be screen-adjacent while still being far apart before projection, so
    matplotlib's straight line between them can swing much closer to the
    tripod than either endpoint does, and a clearance check against only the
    endpoints would miss that entirely.
    """
    t_original = np.linspace(0.0, 1.0, path.shape[1])
    t_dense = np.linspace(0.0, 1.0, (path.shape[1] - 1) * factor + 1)
    return np.stack([np.interp(t_dense, t_original, path[dim]) for dim in range(path.shape[0])], axis=0)


def _select_tripod_anchor(
    tripod_directions: np.ndarray,
    axes_aspect: float,
    data_axes_fraction: np.ndarray,
) -> tuple[float, float]:
    """The tripod anchor, within the bottom-left quadrant, clear of this region's data.

    Scores every candidate anchor by its distance to this region's actual
    on-screen trajectory points (the real per-point projections in
    ``data_axes_fraction``) — checking not just the anchor point itself but
    five points along each leg and its label position, since a label sits
    further out and can clip data the anchor alone reads as clear of.
    Distances are computed after rescaling each point's x-fraction by
    ``axes_aspect``, so "closest" means visually closest, not closest in the
    panel's own (non-square) axes-fraction units.

    :func:`_trajectories_panel` calls this once per region, not once for all
    regions combined: every region's own cube-normalized trajectories span
    the full `[0, 1]` range on every PC by construction, so no single shared
    anchor is reliably clear of all four regions at once, and insisting on
    one forces a worse compromise for every panel than letting each panel's
    tripod settle wherever is clearest for it — the tripod's direction
    (identical in every panel, from the one fixed rotation) is what makes PCs
    comparable across regions, not pixel-identical placement.
    """
    directions = tripod_directions / np.array([axes_aspect, 1.0])
    leg_fractions = np.array([0.2, 0.4, 0.6, 0.8, 1.0]) * _TRIPOD_AXIS_FRACTION
    offsets = np.concatenate(
        [
            np.concatenate(
                [leg_fractions[:, None] * direction, (_TRIPOD_LABEL_FRACTION * direction)[None, :]],
                axis=0,
            )
            for direction in directions
        ],
        axis=0,
    )

    candidates = np.array(
        [(x, y) for x in _TRIPOD_ANCHOR_CANDIDATE_X for y in _TRIPOD_ANCHOR_CANDIDATE_Y]
    )
    sample_points = candidates[:, None, :] + offsets[None, :, :]

    def _to_visual(points: np.ndarray) -> np.ndarray:
        visual = points.copy()
        visual[..., 0] *= axes_aspect
        return visual

    sample_visual = _to_visual(sample_points)
    region_visual = _to_visual(data_axes_fraction)
    diff = sample_visual[:, :, None, :] - region_visual[None, None, :, :]
    clearance = np.sqrt((diff**2).sum(axis=-1)).min(axis=(1, 2))

    best_index = int(np.argmax(clearance))
    return float(candidates[best_index, 0]), float(candidates[best_index, 1])


def _trajectories_panel(
    fits_by_region: Mapping[str, Mapping[str, "pcs.PopulationPCAFit"]],
    *,
    n_components: int = 3,
) -> plt.Figure:
    regions = ordered_regions(fits_by_region)
    rotation = _fixed_pc_rotation()
    tripod_vectors = rotation[:2, :].T
    tripod_directions = tripod_vectors / np.linalg.norm(tripod_vectors, axis=1, keepdims=True)

    rotated_by_region: dict[str, tuple[dict[str, np.ndarray], np.ndarray]] = {}
    for region in regions:
        fit = fits_by_region[region]["concatenated"]
        cube_scores, origin = _cube_normalize_region(fit)
        rotated_scores = {condition: rotation @ path for condition, path in cube_scores.items()}
        rotated_by_region[region] = (rotated_scores, rotation @ origin)

    left, right, bottom, top = 0.015, 0.985, 0.165, 0.865
    gap = 0.018
    n_cols = len(regions)
    panel_w = (right - left - gap * (n_cols - 1)) / n_cols

    # The tripod is drawn in each panel's own axes-fraction coordinates (a 2D
    # overlay — see below), so a direction that should look isotropic (e.g. a
    # 45-degree diagonal) needs its x-component rescaled by the axes box's
    # own width/height ratio in inches; axes-fraction units alone would
    # otherwise skew every angle by that box's non-square shape.
    axes_aspect = (panel_w * FIGURE_WIDTH_IN) / ((top - bottom) * 1.95)

    fig = _panel("A", FIGURE_WIDTH_IN, 1.95)

    axes_by_region: dict[str, plt.Axes] = {}
    for index, region in enumerate(regions):
        x0 = left + index * (panel_w + gap)
        ax = fig.add_axes([x0, bottom, panel_w, top - bottom])
        ax.set_aspect("equal")
        # margins=m sets the view range to data_range * (1 + 2m); 0.109 (down
        # from an earlier 0.2) shrinks that range by ~15%, magnifying the
        # plotted trajectories by the same amount within the same panel box.
        ax.margins(0.109)
        axes_by_region[region] = ax

        fit = fits_by_region[region]["concatenated"]
        centers = np.asarray(fit.bin_centers_s, dtype=float)
        onset_index = int(np.argmin(np.abs(centers)))
        rotated_scores, origin = rotated_by_region[region]

        for condition, path in rotated_scores.items():
            style = _condition_style(condition)
            ax.plot(path[0], path[1], color=style["color"], lw=1.5, solid_capstyle="round")
            centroid = path[:2].mean(axis=1)
            ax.plot(
                [origin[0], centroid[0]], [origin[1], centroid[1]],
                color=style["color"], lw=0.9, ls=(0, (1.4, 1.4)), alpha=0.85,
            )
            ax.scatter(
                *centroid, s=40, marker="o", facecolors=INK,
                edgecolors="white", linewidths=1.0, zorder=6,
            )
            ax.scatter(
                *path[:2, onset_index], color=INK, s=120, marker="*",
                edgecolors="white", linewidths=0.9, zorder=7,
            )

        ax.set_axis_off()
        ax.set_title(f"{region_label(region)}  (n = {fit.components.shape[1]})", loc="center", fontsize=7.5)

    # Each region's tripod anchor needs that region's real on-screen
    # footprint, which needs the figure actually rendered once (the
    # equal-aspect view limits are only resolved at draw time).
    fig.canvas.draw()
    halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]
    for region, ax in axes_by_region.items():
        rotated_scores, origin = rotated_by_region[region]
        dense_points = []
        for path in rotated_scores.values():
            dense_points.append(_densify_path(path[:2]).T)
            centroid = path[:2].mean(axis=1)
            dense_points.append(np.linspace(origin[:2], centroid, 10))
        points = np.concatenate(dense_points, axis=0)
        data_axes_fraction = _project_points_to_axes_fraction(ax, points)
        anchor = np.asarray(_select_tripod_anchor(tripod_directions, axes_aspect, data_axes_fraction))
        anchor = anchor + np.array([0.0, _TRIPOD_ANCHOR_Y_NUDGE])

        # Axis tripod is a 2D overlay (Line2D/text2D with
        # transform=ax.transAxes), placed at this region's own anchor,
        # independent of where its own data happens to sit.
        ax.add_artist(
            Line2D(
                [anchor[0]], [anchor[1]], transform=ax.transAxes, marker="o", ms=4.0,
                markerfacecolor=INK, markeredgecolor="none", linestyle="none", zorder=8,
            )
        )
        for axis_index, label in enumerate(("PC1", "PC2", "PC3")):
            direction = tripod_directions[axis_index] / np.array([axes_aspect, 1.0])
            end = anchor + _TRIPOD_AXIS_FRACTION * direction
            label_pos = anchor + _TRIPOD_LABEL_FRACTION * direction
            line = Line2D(
                [anchor[0], end[0]], [anchor[1], end[1]], transform=ax.transAxes,
                color=INK, lw=0.9, zorder=8,
            )
            line.set_path_effects(halo)
            ax.add_artist(line)
            text = ax.text(
                label_pos[0], label_pos[1], label,
                transform=ax.transAxes, fontsize=6, color=INK, ha="center", va="center", zorder=9,
            )
            text.set_path_effects(halo)

    handles = [
        Line2D([0], [0], color=_condition_style(c)["color"], lw=1.6, label=_condition_style(c)["label"])
        for c in pcs.CONDITION_ORDER
    ]
    handles += [
        Line2D(
            [0], [0], lw=0, marker="*", ms=12.0,
            markerfacecolor=INK, markeredgecolor="white", markeredgewidth=0.9, label="Fixation onset",
        ),
        Line2D(
            [0], [0], lw=0, marker="o", ms=6.5,
            markerfacecolor=INK, markeredgecolor="white", markeredgewidth=1.0, label="Centroid",
        ),
        Line2D([0], [0], color=INK, lw=1.0, ls=(0, (1.4, 1.4)), label="Centroid to origin"),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles), fontsize=6.3, frameon=False,
    )
    return fig


# --------------------------------------------------------------------------- #
# B. Box plots of the per-PC distance between condition pairs
# --------------------------------------------------------------------------- #


def build_pc_separation_distances(
    fits_by_region: Mapping[str, Mapping[str, "pcs.PopulationPCAFit"]],
    *,
    n_pcs: int = 3,
) -> dict[tuple[str, int, str], np.ndarray]:
    """Per-bin absolute difference along one PC, for every region x PC x pair.

    Kept per-PC rather than aggregated across PC1-3: the question this panel
    answers is *which* component separates which pair (e.g. PC1 separating
    face from object, PC2 separating the two face conditions), and an
    aggregated 3D distance would wash exactly that out.
    """
    distances: dict[tuple[str, int, str], np.ndarray] = {}
    for region, fits in fits_by_region.items():
        fit = fits["concatenated"]
        for pc_index in range(n_pcs):
            for condition_a, condition_b in combinations(fit.conditions, 2):
                key = (str(region), pc_index, pcs.pair_label(condition_a, condition_b))
                a = np.asarray(fit.scores_by_condition[condition_a], dtype=float)[pc_index, :]
                b = np.asarray(fit.scores_by_condition[condition_b], dtype=float)[pc_index, :]
                distances[key] = np.abs(a - b)
    return distances


def build_pc_separation_contrasts(
    distances: Mapping[tuple[str, int, str], np.ndarray],
    regions: Sequence[str],
    *,
    n_pcs: int = 3,
) -> pd.DataFrame:
    """Paired (matched by time bin) Wilcoxon contrasts between the 3 pairs, per region x PC.

    FDR is pooled across every region x PC x pair-of-pairs test in one family.
    """
    rows: list[dict] = []
    for region in regions:
        for pc_index in range(n_pcs):
            pairs_here = [
                pair for (reg, pc, pair) in distances if reg == region and pc == pc_index
            ]
            for first, second in combinations(pairs_here, 2):
                x = distances[(region, pc_index, first)]
                y = distances[(region, pc_index, second)]
                if np.allclose(x, y):
                    statistic, p_value = 0.0, 1.0
                else:
                    statistic, p_value = wilcoxon(x, y, alternative="two-sided")
                rows.append(
                    {
                        "region": region,
                        "pc_index": pc_index + 1,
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
    n_pcs: int = 3,
) -> tuple[plt.Figure, pd.DataFrame]:
    regions = ordered_regions(fits_by_region)
    distances = build_pc_separation_distances(fits_by_region, n_pcs=n_pcs)
    contrasts = build_pc_separation_contrasts(distances, regions, n_pcs=n_pcs)
    pair_order = list(PAIR_PLOT_STYLES)
    width = 0.8 / len(pair_order)
    # Extra room between PC clusters so each PC's own cross-pair trend reads
    # clearly rather than blurring into its neighbours.
    cluster_spacing = 1.7
    cluster_centers = np.arange(n_pcs) * cluster_spacing

    fig = _panel("B", FIGURE_WIDTH_IN, 2.4)
    left, right, bottom, top = 0.075, 0.99, 0.175, 0.84
    gap = 0.03
    n_cols = len(regions)
    panel_w = (right - left - gap * (n_cols - 1)) / n_cols

    axes = []
    for index, region in enumerate(regions):
        x0 = left + index * (panel_w + gap)
        ax = fig.add_axes([x0, bottom, panel_w, top - bottom])
        axes.append(ax)
        fit = fits_by_region[region]["concatenated"]

        positions_by_pc_pair: dict[tuple[int, str], float] = {}
        for pair_index, pair in enumerate(pair_order):
            offsets = cluster_centers + pair_index * width - 0.4 + width / 2
            values = [distances[(region, pc_index, pair)] for pc_index in range(n_pcs)]
            box = ax.boxplot(
                values,
                positions=offsets,
                widths=width * 0.85,
                showfliers=False,
                patch_artist=True,
                medianprops=dict(color=INK, lw=1.2),
                whiskerprops=dict(color=INK, lw=0.8),
                capprops=dict(color=INK, lw=0.8),
                boxprops=dict(lw=0.7, edgecolor=INK),
            )
            for patch in box["boxes"]:
                patch.set_facecolor(PAIR_PLOT_STYLES[pair][0])
                patch.set_alpha(0.55)
            for pc_index, position in enumerate(offsets):
                positions_by_pc_pair[(pc_index, pair)] = float(position)

        ax.set_ylim(bottom=0)
        bars = []
        region_contrasts = contrasts.loc[contrasts["region"] == region]
        for _, row in region_contrasts.iterrows():
            label = _stars(float(row["p_value_fdr"]))
            if not label:
                continue
            pc_index = int(row["pc_index"]) - 1
            bars.append(
                (
                    positions_by_pc_pair[(pc_index, row["pair_a"])],
                    positions_by_pc_pair[(pc_index, row["pair_b"])],
                    label,
                )
            )
        mark_contrasts(ax, bars, fontsize=6.2, pad_frac=0.035, step_frac=0.085)

        ax.set_xticks(cluster_centers)
        ax.set_xticklabels([f"PC{i + 1}" for i in range(n_pcs)], fontsize=7.0)
        ax.set_xlim(cluster_centers[0] - 0.65, cluster_centers[-1] + 0.65)
        ax.set_title(f"{region_label(region)}  (n = {fit.components.shape[1]})", loc="center", fontsize=7.5)
        _clean_axes(ax)

    axes[0].set_ylabel("Distance along PC\n(a.u.)", fontsize=7.2)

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

    This is the one-sample-vs-zero test behind the box-summary diamonds: it
    tests whether the mean comovement is above chance given the trajectories'
    own temporal autocorrelation, which a naive one-sample test on the
    (heavily autocorrelated) per-bin values would not account for.
    """
    table = pcs.test_deviation_correlation(populations, fits_by_region, n_components=n_components)
    return apply_adjusted_pvalues(table, p_col="p_value", out_col="p_value_fdr", method="fdr_bh")


def build_comovement_contrasts(
    profiles: Mapping[tuple[str, str], dict],
    regions: Sequence[str],
) -> pd.DataFrame:
    """Paired (matched by time bin) Wilcoxon contrasts between the 3 pairs' comovement."""
    rows: list[dict] = []
    for region in regions:
        pairs_here = [pair for (reg, pair) in profiles if reg == region]
        for first, second in combinations(pairs_here, 2):
            x = np.asarray(profiles[(region, first)]["per_bin_product"], dtype=float)
            y = np.asarray(profiles[(region, second)]["per_bin_product"], dtype=float)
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
                    "median_a": float(np.median(x)),
                    "median_b": float(np.median(y)),
                    "statistic": float(statistic),
                    "p_value": float(p_value),
                }
            )
    table = pd.DataFrame(rows)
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
) -> tuple[plt.Figure, pd.DataFrame]:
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
        ax_top.plot(centers, np.asarray(profile["deviation_b"])[0], color=style_b["color"], lw=1.1)
        ax_top.axhline(0.0, color=MUTED_INK, lw=0.6)
        ax_top.axvline(0.0, color=MUTED_INK, lw=0.6)
        plt.setp(ax_top.get_xticklabels(), visible=False)
        _colored_title(
            ax_top,
            [
                (f"{region_label(example_region)}: ", INK),
                (style_a["label"], style_a["color"]),
                (" vs ", INK),
                (style_b["label"], style_b["color"]),
            ],
            fontsize=7.3,
        )
        if col == 0:
            ax_top.set_ylabel("PC1 deviation\nfrom centroid (a.u.)", fontsize=6.6)

        per_bin = np.asarray(profile["per_bin_product"], dtype=float)
        ax_bottom.fill_between(centers, 0.0, per_bin, where=per_bin >= 0, color="#2a7f62", alpha=0.55, linewidth=0)
        ax_bottom.fill_between(centers, 0.0, per_bin, where=per_bin < 0, color="#a33a3a", alpha=0.55, linewidth=0)
        ax_bottom.axhline(0.0, color=MUTED_INK, lw=0.6)
        mean_value = float(profile["observed"])
        ax_bottom.axhline(mean_value, color=INK, lw=1.0)
        ax_bottom.text(
            centers.min(), mean_value, f"{mean_value:.2f}",
            color=INK, fontsize=6.0, ha="left", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.5),
        )
        ax_bottom.axvline(0.0, color=MUTED_INK, lw=0.6)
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

    # Column 3: box plots of the per-bin dot product, every region x pair, with
    # a mean-vs-zero diamond and FDR-corrected pairwise brackets between pairs.
    x0 = grid_left + 2 * (col_w + col_gap)
    ax = fig.add_axes([x0, grid_bottom, col_w, grid_top - grid_bottom])
    width = 0.8 / len(pair_order)
    positions_by_region_pair: dict[tuple[str, str], float] = {}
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
        for position, region in zip(offsets, regions):
            positions_by_region_pair[(region, pair)] = float(position)
            cell = shift_test[(shift_test["region"] == region) & (shift_test["pair_label"] == pair)]
            significant = bool(len(cell) and float(cell["p_value_fdr"].iloc[0]) < 0.05)
            mean_value = float(profiles[(region, pair)]["observed"])
            ax.scatter(
                position, mean_value, marker="D", s=19, zorder=6,
                facecolor=INK if significant else "white", edgecolors=INK, linewidths=0.8,
            )

    comovement_contrasts = build_comovement_contrasts(profiles, regions)
    bars = []
    for _, row in comovement_contrasts.iterrows():
        label = _stars(float(row["p_value_fdr"]))
        if not label:
            continue
        bars.append(
            (
                positions_by_region_pair[(row["region"], row["pair_a"])],
                positions_by_region_pair[(row["region"], row["pair_b"])],
                label,
            )
        )
    mark_contrasts(ax, bars, fontsize=6.0, pad_frac=0.045, step_frac=0.11)

    ax.axhline(0.0, color=MUTED_INK, lw=0.7)
    ax.set_xticks(np.arange(len(regions)))
    ax.set_xticklabels([region_label(region) for region in regions], fontsize=6.5)
    ax.set_ylabel("Dot product per bin (a.u.)", fontsize=6.6)
    ax.set_title("All regions — ◆ mean, filled: p<.05 vs 0 (FDR)", loc="center", fontsize=7.1)
    _clean_axes(ax)

    handles = [
        Line2D([0], [0], color=PAIR_PLOT_STYLES[pair][0], lw=6, alpha=0.65, label=_pair_display(pair))
        for pair in pair_order
    ]
    handles += [
        Line2D([0], [0], color=INK, lw=1.3, label="Median"),
        Line2D([0], [0], marker="D", lw=0, ms=5.4, color=INK, label="Mean, p<.05 vs 0"),
        Line2D(
            [0], [0], marker="D", lw=0, ms=5.4,
            markerfacecolor="white", markeredgecolor=INK, label="Mean, n.s.",
        ),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles), fontsize=6.3, frameon=False,
    )
    return fig, comovement_contrasts


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #


def export_panels(
    populations: Mapping[str, "pcs.RegionPopulation"],
    fits_by_region: Mapping[str, Mapping[str, "pcs.PopulationPCAFit"]],
    *,
    n_components_dynamics: int,
    output_dir,
    n_pcs_distance: int = 3,
    example_region: str = "bla",
) -> None:
    """Build and save panels A, B, C plus the statistics tables behind them."""
    apply_thesis_plot_style()
    style = ThesisFigureSettings(output_dir=output_dir)
    regions = ordered_regions(fits_by_region)

    fig_a = _trajectories_panel(fits_by_region, n_components=n_pcs_distance)
    fig_b, separation_contrasts = _separation_boxplots_panel(fits_by_region, n_pcs=n_pcs_distance)

    profiles = build_comovement_profiles(populations, fits_by_region, n_components=n_components_dynamics)
    shift_test = build_comovement_shift_test(populations, fits_by_region, n_components=n_components_dynamics)
    fig_c, comovement_contrasts = _comovement_panel(
        profiles, shift_test, regions=regions, example_region=example_region
    )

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

    comovement_contrasts_path = output_dir / "C_pc_comovement_pairwise_stats.csv"
    comovement_contrasts.round(4).to_csv(comovement_contrasts_path, index=False)
    print(comovement_contrasts_path)


__all__ = [
    "FIGURE_WIDTH_IN",
    "build_comovement_contrasts",
    "build_comovement_profiles",
    "build_comovement_shift_test",
    "build_pc_separation_contrasts",
    "build_pc_separation_distances",
    "export_panels",
]
