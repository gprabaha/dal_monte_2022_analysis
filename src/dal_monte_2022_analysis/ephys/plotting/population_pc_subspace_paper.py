"""Letter-width manuscript panels for the population PC subspace notebooks.

Three panels, each one row spanning a letter-page figure width:

- **A** -- top-3 PC trajectories, one minimal 3D panel per region, all drawn
  from the same camera angle. A small corner-anchored tripod (not an origin
  marker) shows the PC1/PC2/PC3 directions; each trajectory's centroid is
  joined to the true origin by a dotted line, which is what makes the origin
  itself legible without drawing it explicitly.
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

from itertools import combinations, product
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


def _cube_normalize_region(fit: "pcs.PopulationPCAFit") -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Top-3 PC scores for one region's conditions, min-max normalised into ``[0,1]^3``.

    Shared by the camera/corner search and the plotted trajectories, so both
    always agree on exactly where the data sits inside the cube. Also returns
    where the true PC-space origin ``(0,0,0)`` lands in this same normalised
    frame, for the centroid-to-origin lines.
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


def _axis_tripod_quality(elev: float, azim: float, corner: Sequence[float]) -> tuple[float, float]:
    """How legible the drawn PC1/PC2/PC3 tripod is at this camera angle and corner.

    Three 3D-orthogonal directions can never project to three pairwise
    *perpendicular* 2D directions (only two directions can be 90 degrees
    apart in a plane), so instead this measures the classic isometric-drawing
    look: the smallest angular gap between any two of the three projected
    axis directions (close to 120 degrees apart, like the corner of a cube,
    is ideal; two axes landing a few degrees apart is what makes a tripod
    read as broken) and the shortest axis's projected length relative to the
    longest (so no axis collapses to a point by pointing nearly straight at
    the camera).

    Each tripod edge is drawn from the corner *into* the cube, so its sign is
    the same per-axis flip :func:`_trajectories_panel` applies (positive from
    a corner coordinate of 0, negative from a corner coordinate of 1) — using
    the raw, unsigned basis directions here would miss cases where two edges
    end up drawn collinear even though the unsigned axes looked well spread.
    """
    signs = np.array([1.0 if c <= 0.5 else -1.0 for c in corner])
    vectors = _project_to_screen(np.eye(3), elev, azim) * signs[:, None]
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms <= 1e-9):
        return 0.0, 0.0
    angles_deg = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0])) % 360.0
    sorted_angles = np.sort(angles_deg)
    gaps = np.diff(np.concatenate([sorted_angles, sorted_angles[:1] + 360.0]))
    min_gap_degrees = float(np.min(gaps))
    length_ratio = float(np.min(norms) / np.max(norms))
    return min_gap_degrees, length_ratio


#: How far off the literal cube corner the drawn tripod is anchored. At the
#: ``zoom`` used to fill each panel with trajectory data, content right at
#: the cube's edge gets clipped out of view, so the tripod needs to sit this
#: far inside it to render at all — this is a rendering necessity, not a
#: style choice, so clearance against the data is always checked at *this*
#: position (:func:`_draw_corner`), never at the unreachable literal corner.
_TRIPOD_CORNER_INSET = 0.15


def _draw_corner(bits: Sequence[float]) -> np.ndarray:
    """Where the tripod is actually drawn: the corner, inset toward the cube body."""
    bits_arr = np.asarray(bits, dtype=float)
    return np.where(bits_arr > 0.5, bits_arr - _TRIPOD_CORNER_INSET, bits_arr + _TRIPOD_CORNER_INSET)


#: 15% of the cuboid's edge length is enough to show each axis's direction;
#: labels sit further out along the same direction (not scaled off the short
#: line itself) so the three stay legible and separated. Shared between the
#: actual plotting code and the corner-clearance search below, so a corner
#: that looks clear by its own point can't still place a label on the data.
_TRIPOD_AXIS_FRACTION = 0.15
_TRIPOD_LABEL_FRACTION = 0.24


def _tripod_anchor_points(corner: Sequence[float]) -> np.ndarray:
    """The corner plus its three PC-label positions, in cube coordinates.

    Clearance is checked against all four, not just the corner point: a
    label sits ``_TRIPOD_LABEL_FRACTION`` further out than the corner along
    its own axis, so it can land on data the corner itself is safely clear
    of.
    """
    draw_corner = _draw_corner(corner)
    points = [draw_corner]
    for axis_index in range(3):
        sign = 1.0 if corner[axis_index] <= 0.5 else -1.0
        label_pos = draw_corner.copy()
        label_pos[axis_index] = draw_corner[axis_index] + sign * _TRIPOD_LABEL_FRACTION
        points.append(label_pos)
    return np.stack(points, axis=0)


def _side_corner_candidates(
    elev: float,
    azim: float,
    pooled_screen_by_region: Mapping[str, np.ndarray],
) -> list[tuple[tuple[float, float, float], float, float]]:
    """The 6 "side" cube corners (every corner but the two vertical screen
    extremes), each with its data clearance and its bottom-left screen bias.

    A cube generically projects, under a fixed orthographic camera, as a
    hexagon: exactly one of its 8 corners is the topmost point on screen and
    one is the bottommost, with the other six forming the sides in between.
    Because the cube is zoomed to nearly fill each panel, those two vertical
    extremes land right where the title (above) or legend (below) sit — a
    collision that no amount of clearance from the *data* can prevent, since
    it is a property of the corner's position in the panel, not of where the
    trajectories happen to be. The two extremes are therefore excluded here
    unconditionally, never re-entering consideration even as a fallback.
    Clearance is measured not just at the corner itself but at everywhere the
    tripod actually marks the page — the inset corner it is drawn from,
    :func:`_draw_corner`, and all three PC labels, :func:`_tripod_anchor_points`,
    since a label sits further out than the corner and can land on data the
    corner point alone reads as clear of.
    """
    candidates = []
    for bits in product((0.0, 1.0), repeat=3):
        anchor_points = _project_to_screen(_tripod_anchor_points(bits), elev, azim)
        clearance = min(
            float(np.linalg.norm(points[:, None, :] - anchor_points[None, :, :], axis=2).min())
            for points in pooled_screen_by_region.values()
        )
        screen_corner = anchor_points[0]
        bottom_left_bias = -(screen_corner[0] + screen_corner[1])
        candidates.append((bits, clearance, bottom_left_bias, float(screen_corner[1])))
    return sorted(candidates, key=lambda c: c[3])[1:-1]


def _select_tripod_corner(
    elev: float,
    azim: float,
    pooled_screen_by_region: Mapping[str, np.ndarray],
) -> tuple[int, int, int]:
    """Which cube corner to anchor the axis tripod at, for this camera angle.

    Among the six side corners (see :func:`_side_corner_candidates`), the one
    with the best data clearance is used, with ties (and near-ties, since the
    camera-angle search in :func:`shared_view_angle` already restricts
    candidates to angles where a clear corner is also a reasonably
    bottom-left one) broken toward the most bottom-left corner — a
    conventional axis-indicator placement is the point of the tripod.
    """
    sides = _side_corner_candidates(elev, azim, pooled_screen_by_region)
    best = max(sides, key=lambda c: (c[1], c[2]))
    return tuple(int(b) for b in best[0])


def _tripod_corner_bottom_left_rank(
    elev: float,
    azim: float,
    pooled_screen_by_region: Mapping[str, np.ndarray],
    corner: Sequence[float],
) -> int:
    """This corner's rank among the 6 side corners by bottom-left-ness.

    0 is the single most bottom-left side corner, 5 the least (i.e. the most
    top-right). Used by :func:`shared_view_angle` to require that the corner
    :func:`_select_tripod_corner` would actually pick — chosen there for data
    clearance — also reads as a plausibly bottom-left placement, not merely
    "the clearest corner, wherever that happens to be."
    """
    sides = _side_corner_candidates(elev, azim, pooled_screen_by_region)
    order = sorted(range(len(sides)), key=lambda i: -sides[i][2])
    corner_bits = tuple(float(b) for b in corner)
    for rank, index in enumerate(order):
        if sides[index][0] == corner_bits:
            return rank
    return len(sides) - 1


def shared_view_angle(
    fits_by_region: Mapping[str, Mapping[str, "pcs.PopulationPCAFit"]],
    *,
    n_components: int = 3,
    elev_grid: Sequence[float] = tuple(range(-30, 75, 5)),
    azim_grid: Sequence[float] = tuple(np.arange(-180, 180, 2)),
) -> tuple[float, float]:
    """One (elev, azim) that separates conditions well, with a legible,
    bottom-left tripod.

    Each region is scored with the same trajectory-separation objective
    :func:`plot_pc_trajectories_3d` uses per-region, summed across regions —
    this dominates the choice among camera angles that pass four gates: an
    axis collapsing to a point (``min_length_ratio``), the tripod corner
    (see :func:`_select_tripod_corner`) landing exactly on top of a region's
    own trajectory data (``min_clearance`` — comfortably above zero, since a
    thin white halo behind the drawn tripod helps but can't rescue a tripod
    drawn straight through a dense trajectory loop), two axes rendering as
    literally the same line (``min_gap_degrees``), and — the gate that
    actually enforces "bottom-left" — that corner's rank among the six side
    corners when sorted by how bottom-left they are, which must be in the
    better *half* of that ranking (``max_bottom_left_rank``). That last gate
    is what matters here: :func:`_select_tripod_corner` always picks
    whichever side corner has the best data clearance, with no bottom-left
    preference of its own, so without this gate the camera-angle search would
    happily settle on angles where the clearest corner is in the top-right.
    Requiring both "clear enough" and "bottom-left enough" at once is a real
    trade-off against raw separation score — on this dataset, a handful of
    camera angles manage roughly two thirds of the unconstrained-best score
    while keeping the corner genuinely clear and in the bottom-left half, and
    that is what this search finds. Candidates failing any gate are dropped
    before ranking by separation score, with a fallback to the single
    best-tripod angle (by legibility alone, ignoring bottom-left-ness) if
    nothing clears every gate at once.

    The tripod corner is a **single shared bit-pattern across every region**
    (not chosen per region) — the whole point of the shared camera angle is
    to let an observer track a given PC's direction across regions by its
    position alone, which only holds if the tripod also lands in the same
    place in every subplot. ``min_clearance`` is therefore the worst case
    *across all regions at once* for that one corner, not each region's own
    best corner, so a camera angle only passes if one corner choice works
    for everyone.
    """
    regions = ordered_regions(fits_by_region)
    cube_scores_by_region: dict[str, dict[str, np.ndarray]] = {}
    pooled_by_region: dict[str, np.ndarray] = {}
    for region in regions:
        fit = fits_by_region[region]["concatenated"]
        cube_scores, _origin = _cube_normalize_region(fit)
        cube_scores_by_region[region] = cube_scores
        pooled_by_region[region] = np.concatenate([values.T for values in cube_scores.values()], axis=0)

    min_length_ratio = 0.35
    min_clearance = 0.04
    min_gap_degrees = 15.0
    max_bottom_left_rank = 2

    best = (-np.inf, 22.0, -58.0)
    best_tripod_only = (-np.inf, 22.0, -58.0)
    for elev in elev_grid:
        for azim in azim_grid:
            screen_by_region = {
                region: _project_to_screen(points, elev, azim) for region, points in pooled_by_region.items()
            }
            corner = _select_tripod_corner(elev, azim, screen_by_region)
            gap, length_ratio = _axis_tripod_quality(elev, azim, corner)
            anchor_points = _project_to_screen(_tripod_anchor_points(corner), elev, azim)
            clearance = min(
                float(np.linalg.norm(points[:, None, :] - anchor_points[None, :, :], axis=2).min())
                for points in screen_by_region.values()
            )
            bottom_left_rank = _tripod_corner_bottom_left_rank(elev, azim, screen_by_region, corner)

            tripod_quality = length_ratio * clearance * min(gap, min_gap_degrees)
            if tripod_quality > best_tripod_only[0]:
                best_tripod_only = (tripod_quality, float(elev), float(azim))
            if (
                length_ratio < min_length_ratio
                or clearance < min_clearance
                or gap < min_gap_degrees
                or bottom_left_rank > max_bottom_left_rank
            ):
                continue

            total = 0.0
            for region in regions:
                screen = {
                    condition: _project_to_screen(values.T, elev, azim)
                    for condition, values in cube_scores_by_region[region].items()
                }
                total += _separation_score(screen)
            if total > best[0]:
                best = (total, float(elev), float(azim))

    if best[0] == -np.inf:
        return best_tripod_only[1], best_tripod_only[2]
    return best[1], best[2]


def _trajectories_panel(
    fits_by_region: Mapping[str, Mapping[str, "pcs.PopulationPCAFit"]],
    *,
    n_components: int = 3,
) -> plt.Figure:
    regions = ordered_regions(fits_by_region)
    elev, azim = shared_view_angle(fits_by_region, n_components=n_components)

    # One shared tripod corner for every region (see shared_view_angle): the
    # point of the shared camera angle is to let a PC's direction be tracked
    # by its on-screen position alone across regions, which only holds if the
    # tripod also lands in the same spot in every subplot.
    cube_by_region: dict[str, tuple[dict[str, np.ndarray], np.ndarray]] = {}
    pooled_screen_by_region: dict[str, np.ndarray] = {}
    for region in regions:
        fit = fits_by_region[region]["concatenated"]
        cube_scores, origin = _cube_normalize_region(fit)
        cube_by_region[region] = (cube_scores, origin)
        pooled = np.concatenate([values.T for values in cube_scores.values()], axis=0)
        pooled_screen_by_region[region] = _project_to_screen(pooled, elev, azim)

    corner = np.array(_select_tripod_corner(elev, azim, pooled_screen_by_region), dtype=float)
    draw_corner = _draw_corner(corner)

    fig = _panel("A", FIGURE_WIDTH_IN, 1.95)
    left, right, bottom, top = 0.015, 0.985, 0.165, 0.865
    gap = 0.018
    n_cols = len(regions)
    panel_w = (right - left - gap * (n_cols - 1)) / n_cols
    pad = 0.25

    for index, region in enumerate(regions):
        x0 = left + index * (panel_w + gap)
        ax = fig.add_axes([x0, bottom, panel_w, top - bottom], projection="3d")
        fit = fits_by_region[region]["concatenated"]
        centers = np.asarray(fit.bin_centers_s, dtype=float)
        onset_index = int(np.argmin(np.abs(centers)))
        cube_scores, origin = cube_by_region[region]

        for condition, path in cube_scores.items():
            style = _condition_style(condition)
            ax.plot(path[0], path[1], path[2], color=style["color"], lw=1.5, solid_capstyle="round")
            centroid = path.mean(axis=1)
            ax.plot(
                [origin[0], centroid[0]], [origin[1], centroid[1]], [origin[2], centroid[2]],
                color=style["color"], lw=0.9, ls=(0, (1.4, 1.4)), alpha=0.85,
            )
            ax.scatter(
                *centroid, s=40, marker="o", facecolors=INK,
                edgecolors="white", linewidths=1.0, depthshade=False, zorder=6,
            )
            ax.scatter(
                *path[:, onset_index], color=INK, s=120, marker="*",
                depthshade=False, edgecolors="white", linewidths=0.9, zorder=7,
            )

        # Axis tripod is a small corner-anchored indicator, not a frame
        # through the data (see _TRIPOD_AXIS_FRACTION / _TRIPOD_LABEL_FRACTION).
        # A single shared corner cannot sit equally clear of all four regions'
        # own trajectories (see shared_view_angle), so a white halo keeps the
        # lines/labels legible even where they end up close to a trajectory.
        halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]
        anchor_points = _tripod_anchor_points(corner)
        for axis_index, label in enumerate(("PC1", "PC2", "PC3")):
            start = draw_corner
            sign = 1.0 if corner[axis_index] <= 0.5 else -1.0
            end = draw_corner.copy()
            end[axis_index] = draw_corner[axis_index] + sign * _TRIPOD_AXIS_FRACTION
            line, = ax.plot(
                [start[0], end[0]], [start[1], end[1]], [start[2], end[2]], color=INK, lw=0.9
            )
            line.set_path_effects(halo)
            label_pos = anchor_points[axis_index + 1]
            text = ax.text(
                label_pos[0], label_pos[1], label_pos[2], label,
                fontsize=6, color=INK, ha="center", va="center",
            )
            text.set_path_effects(halo)

        ax.set_proj_type("ortho")
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((1, 1, 1), zoom=2.3)
        ax.set_xlim(-pad, 1 + pad)
        ax.set_ylim(-pad, 1 + pad)
        ax.set_zlim(-pad, 1 + pad)
        ax.set_axis_off()
        ax.set_title(f"{region_label(region)}  (n = {fit.components.shape[1]})", loc="center", fontsize=7.5)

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
    "shared_view_angle",
]
