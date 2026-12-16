"""Letter-width manuscript panels for the signal correlation notebook."""

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np

from dal_monte_2022_analysis.ephys.analysis import fixation_signal_correlation as sc
from .thesis_common import (
    CONDITION_COLORS, CONDITION_LABELS, CONDITION_SHORT_LABELS, INK, MUTED_INK,
    REGION_LABELS, ThesisFigureSettings, apply_thesis_plot_style, mark_contrasts,
)

# Fixed examples chosen to illustrate different response shapes. The first is
# the pair drawn out in full in the side columns; the rest are extra traces
# stacked in the centre column to stand in for the rest of the population.
EXAMPLES = (
    ("01142019", 2718, 2734),
    ("02062018", 1032, 1035),
    ("09272018", 764, 767),
)
TAU_MS = 80


def _panel(letter, width, height=2.55):
    fig = plt.figure(figsize=(width, height))
    fig.text(.02 / width, 1 - .035 / height, letter, va="top", weight="bold",
             fontsize=11, color=INK)
    return fig


def _axis(ax):
    ax.tick_params(length=2.4, width=.6, pad=2, colors=INK, labelsize=6.5)
    for spine in ax.spines.values():
        spine.set_linewidth(.65)
        spine.set_color(INK)


def _stars(p):
    """Asterisk string for a (already FDR-corrected) p-value."""
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# A. Schematic
# ---------------------------------------------------------------------------
#
# Each example neuron gets its own small axes -- no overlaid dashed curve, no
# in-axis shift arrow. The lag is shown instead by physically sliding the
# whole Neuron-2 axes box left of Neuron-1's, connected by a dotted guide and
# a single arrow labelled tau. The two centre sub-columns ("Int face",
# "Non-int face") each stack two example crosscorrelation traces, an ellipsis,
# and one more trace standing in for the rest of the pairs in that region.


def _schematic(units, timeline, pairs, lags):
    fig = _panel("A", 4.5, 2.95)
    date, first, second = EXAMPLES[0]
    neurons = units.loc[units.date == date].set_index("unit_uuid")
    keys = [f"{d}|unit_uuid__{i}|unit_uuid__{j}" for d, i, j in EXAMPLES]
    examples = pairs.set_index("pair_key").loc[keys]
    t = timeline * 1000

    shift = 0.038
    col_w = 0.183
    left_x0 = 0.085
    mid_w = 0.145
    mid_int_x0 = left_x0 + col_w + 0.07
    mid_non_x0 = mid_int_x0 + mid_w + 0.075
    right_x0 = mid_non_x0 + mid_w + 0.07
    row1_y0, row_h = 0.595, 0.235
    row2_y0 = 0.125
    mid_y0, mid_y1 = row2_y0, row1_y0 + row_h
    row1_mid_y = row1_y0 + row_h * 0.55
    top_trace_y = mid_y0 + (mid_y1 - mid_y0) * .855

    fig.text(.5, .965, "Neural pair crosscorrelations", ha="center",
              fontsize=7.6, weight="bold", color=INK)
    fig.text(left_x0 + col_w / 2, .965, "Interactive face", ha="center",
              fontsize=7.6, weight="bold", color=CONDITION_COLORS["face_interactive"])
    fig.text(right_x0 + col_w / 2, .965, "Non-interactive face", ha="center",
              fontsize=7.6, weight="bold", color=CONDITION_COLORS["face_non_interactive"])

    groups = zip(sc.CONDITION_ORDER[:2], (left_x0, right_x0), (mid_int_x0, mid_non_x0),
                 (False, True))
    for condition, x0, mid_x0, mirrored in groups:
        color = CONDITION_COLORS[condition]
        row_x0 = (x0, x0 - shift)
        centers = []
        for row, uid in enumerate((first, second)):
            ax = fig.add_axes([row_x0[row], (row1_y0, row2_y0)[row], col_w, row_h])
            rate = np.asarray(neurons.at[f"unit_uuid__{uid}", condition], dtype=float)
            ax.set_xlim(-500, 500)
            pad = .10 * (rate.max() - rate.min())
            ax.set_ylim(rate.min() - pad, rate.max() + pad)
            ax.axvline(0, color=MUTED_INK, lw=.6, ls=":")
            ax.plot(t, rate, color=color, lw=1.15)
            ax.set_xticks([])
            ax.set_yticks([])
            for side_name in ("top", "right"):
                ax.spines[side_name].set_visible(False)
            for side_name in ("left", "bottom"):
                ax.spines[side_name].set_linewidth(.75)
                ax.spines[side_name].set_color(INK)
            ax.text(.05, .93, ("Neuron 1", "Neuron 2")[row], transform=ax.transAxes,
                     fontsize=7, va="top", ha="left", color=INK)
            centers.append(row_x0[row] + col_w / 2)

        # Guide + arrow showing neuron 2's axes slid left by tau.
        y_mid = (row1_y0 + row2_y0 + row_h) / 2
        fig.add_artist(Line2D([centers[0], centers[0]], [row1_y0, y_mid],
                       color=MUTED_INK, lw=.65, ls=":", transform=fig.transFigure))
        fig.add_artist(Line2D([centers[1], centers[1]], [y_mid, row2_y0 + row_h],
                       color=MUTED_INK, lw=.65, ls=":", transform=fig.transFigure))
        fig.add_artist(FancyArrowPatch((centers[0], y_mid), (centers[1], y_mid),
                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=6.5,
                       lw=1, color=INK, shrinkA=0, shrinkB=0))
        fig.text((centers[0] + centers[1]) / 2, y_mid + .022, "τ", ha="center",
                  fontsize=8, color=INK)

        # Centre sub-column: a short stack of example crosscorrelation traces.
        ax = fig.add_axes([mid_x0, mid_y0, mid_w, mid_y1 - mid_y0])
        ax.set_xlim(-250, 250)
        ax.set_ylim(-3.3, 5.6)
        ax.axvline(0, color=MUTED_INK, lw=.55, ls=":")
        ax.set_yticks([])
        ax.set_xticks([-250, 0, 250])
        ax.tick_params(length=2.2, width=.6, pad=2, labelsize=6, colors=INK)
        for side_name in ("top", "right", "left"):
            ax.spines[side_name].set_visible(False)
        ax.spines["bottom"].set_linewidth(.75)
        ax.spines["bottom"].set_color(INK)
        bases = (4.1, 1.5, -2.5)
        widths = (1.25, .85, .85)
        for rank, base in enumerate((bases[0], bases[1])):
            trace = examples[f"{condition}_observed"].iloc[rank]
            ax.plot(lags, base + trace, color=color, lw=widths[rank])
        ax.plot([0, 0, 0], [-0.75, -0.45, -0.15], marker="o", ms=2, ls="",
                 color=MUTED_INK)
        trace = examples[f"{condition}_observed"].iloc[2]
        ax.plot(lags, bases[2] + trace, color=color, lw=widths[2], alpha=.8)
        fig.text(mid_x0 + mid_w / 2, mid_y1 + .035,
                 CONDITION_SHORT_LABELS[condition], ha="center", fontsize=7, color=color)

        # Arrow from the worked-out pair into the top trace of its stack --
        # nearly level with Neuron 1's row, so it reads as a single short
        # hop rather than a sweep across the whole panel.
        start_x = (left_x0 + col_w) if not mirrored else right_x0
        end_x = mid_x0 if not mirrored else mid_x0 + mid_w
        fig.add_artist(FancyArrowPatch((start_x, row1_mid_y), (end_x, top_trace_y),
                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7,
                       lw=1, color=color, shrinkA=1, shrinkB=1))

        fig.text(row_x0[1] + col_w / 2, .035, "Time from fixation", ha="center", fontsize=6.8,
                  color=INK)

    fig.text(.014, (row1_y0 + row2_y0 + row_h) / 2, "Firing rate", rotation=90, va="center",
              ha="center", fontsize=7.2, color=INK)
    fig.text((mid_int_x0 + mid_non_x0 + mid_w) / 2, .035, "Lag τ (ms)", ha="center",
              fontsize=6.8, color=INK)
    return fig


# ---------------------------------------------------------------------------
# B. Box plots
# ---------------------------------------------------------------------------
#
# Outliers are hidden -- with ~500-1800 pairs per region a flier cloud is not
# informative and was the main source of visual clutter -- and the box/whisker
# range is left to autoscale against that smaller set of artists, which is
# what makes the plot read as a plot rather than a scatter. Significance
# brackets come from `compare_conditions` (passed in already computed, see
# `export_panels`), the same paired, FDR-corrected Wilcoxon test the CSV next
# to this figure reports numerically, so the figure never asserts a
# difference the table does not.


def one_sample_vs_zero(pairs, regions, conditions, metric):
    """Wilcoxon signed-rank test of each region x condition cell against zero.

    FDR correction pools all `len(regions) * len(conditions)` cells together,
    the same pooling convention `compare_conditions` uses for its own family
    of tests -- a distinct family from the between-condition contrasts, so it
    gets its own correction rather than sharing one with them.
    """
    from scipy.stats import wilcoxon
    from statsmodels.stats.multitest import multipletests

    rows: list[dict] = []
    for region in regions:
        for condition in conditions:
            values = pairs.loc[pairs.region_pair == region, f"{condition}_{metric}"].dropna().to_numpy()
            values = values[np.isfinite(values)]
            p_value = np.nan
            if values.size >= 10 and np.any(values != values[0]):
                p_value = float(wilcoxon(values, alternative="two-sided").pvalue)
            rows.append({
                "region_pair": region, "condition": condition, "metric": metric,
                "n_pairs": int(values.size),
                "mean": float(values.mean()) if values.size else np.nan,
                "median": float(np.median(values)) if values.size else np.nan,
                "p_value": p_value,
            })
    table = pd.DataFrame(rows)
    table["p_value_fdr"] = np.nan
    table["significant"] = False
    testable = table["p_value"].notna()
    if testable.any():
        reject, corrected, _, _ = multipletests(
            table.loc[testable, "p_value"].to_numpy(dtype=float), method="fdr_bh"
        )
        table.loc[testable, "p_value_fdr"] = corrected
        table.loc[testable, "significant"] = reject
    return table


def _boxes(pairs, comparisons, zero_tests):
    fig = _panel("B", 2.95, 2.15)
    ax = fig.add_axes([.235, .145, .745, .59])
    _axis(ax)
    ax.axhline(0, color=MUTED_INK, lw=.6, ls="--")
    centers = np.arange(len(sc.REGION_ORDER))
    offsets = {condition: (i - 1) * .235 for i, condition in enumerate(sc.CONDITION_ORDER)}
    sig_vs_zero = zero_tests.set_index(["region_pair", "condition"])["significant"]

    handles = []
    for condition in sc.CONDITION_ORDER:
        color = CONDITION_COLORS[condition]
        for r_idx, region in enumerate(sc.REGION_ORDER):
            values = (pairs.loc[pairs.region_pair == region, f"{condition}_{sc.WINDOW_METRIC}"]
                      .dropna().to_numpy())
            face = INK if sig_vs_zero.get((region, condition), False) else "white"
            ax.boxplot([values], positions=[r_idx + offsets[condition]], widths=.19,
                       patch_artist=True, manage_ticks=False, showmeans=True, showfliers=False,
                       boxprops=dict(facecolor=color, edgecolor=INK, linewidth=.55, alpha=.92),
                       medianprops=dict(color=INK, linewidth=.9),
                       whiskerprops=dict(color=INK, linewidth=.65),
                       capprops=dict(color=INK, linewidth=.65),
                       meanprops=dict(marker="D", markersize=3, markeredgewidth=.55,
                                      markerfacecolor=face, markeredgecolor=INK))
        handles.append(Line2D([], [], marker="s", color=color, ls="", ms=5,
                              label=CONDITION_SHORT_LABELS[condition]))
    ax.set(xlim=(-.5, 3.5), xticks=centers,
           xticklabels=[REGION_LABELS[r] for r in sc.REGION_ORDER])

    region_index = {region: i for i, region in enumerate(sc.REGION_ORDER)}
    bars = []
    for row in comparisons.itertuples():
        label = _stars(row.p_value_corrected)
        if not label:
            continue
        center = region_index.get(row.region_pair)
        if center is None:
            continue
        x1 = center + offsets[row.condition_a]
        x2 = center + offsets[row.condition_b]
        bars.append((x1, x2, label))
    mark_contrasts(ax, bars, fontsize=6.5, pad_frac=.03, step_frac=.06)

    ax.set_ylabel("Mean correlation − null\n(±250 ms)", fontsize=7, linespacing=1.3)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.57, .99),
               ncol=3, fontsize=6.8, handlelength=.8, handletextpad=.4, columnspacing=1.1)
    fig.legend(handles=[Line2D([], [], ls="", marker="D", ms=3, markeredgewidth=.55,
                               color=INK, markerfacecolor=INK, label="Mean, p<.05 vs 0"),
                        Line2D([], [], ls="", marker="D", ms=3, markeredgewidth=.55,
                               color=INK, markerfacecolor="white", label="Mean, n.s."),
                        Line2D([], [], color=INK, lw=.9, label="Median")],
               loc="upper center", bbox_to_anchor=(.57, .9), ncol=3,
               fontsize=6.8, handlelength=1, handletextpad=.4, columnspacing=1.1)
    return fig


# ---------------------------------------------------------------------------
# C. Lag traces, with a bin-by-bin significance strip
# ---------------------------------------------------------------------------


def bin_significance_table(pairs, regions, conditions, lags_ms):
    """Per-bin Friedman test across conditions, one row per region and lag.

    FDR correction pools every region and every bin into one `multipletests`
    call, the same pooling `compare_conditions` already uses elsewhere in this
    module, so the two figures' notions of "corrected" agree.
    """
    from scipy.stats import friedmanchisquare
    from statsmodels.stats.multitest import multipletests

    rows: list[dict] = []
    for region in regions:
        group = pairs.loc[pairs.region_pair == region]
        if group.empty:
            continue
        stacks = [np.vstack(group[f"{c}_excess"].to_numpy()) for c in conditions]
        n_lags = stacks[0].shape[1]
        for i in range(n_lags):
            columns = [s[:, i] for s in stacks]
            valid = np.all(np.isfinite(np.column_stack(columns)), axis=1)
            p_value = np.nan
            if valid.sum() >= 10:
                values = [c[valid] for c in columns]
                if not all(np.allclose(v, values[0]) for v in values[1:]):
                    p_value = friedmanchisquare(*values).pvalue
            rows.append({
                "region_pair": region,
                "lag_ms": float(lags_ms[i]),
                "n_pairs": int(valid.sum()),
                "p_value": p_value,
            })

    table = pd.DataFrame(rows)
    table["p_value_fdr"] = np.nan
    table["significant"] = False
    testable = table["p_value"].notna()
    if testable.any():
        reject, corrected, _, _ = multipletests(
            table.loc[testable, "p_value"].to_numpy(dtype=float), method="fdr_bh"
        )
        table.loc[testable, "p_value_fdr"] = corrected
        table.loc[testable, "significant"] = reject
    return table


def _traces(traces, lags, bin_stats):
    fig = _panel("C", 8.28, 2.115)
    axes = fig.subplots(1, 4, sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.215, top=.74, wspace=.22)

    sig_lookup = bin_stats.loc[bin_stats.significant].groupby("region_pair")["lag_ms"].apply(
        lambda s: s.to_numpy()
    )

    bounds = []
    for region in sc.REGION_ORDER:
        group = traces.loc[traces.region_pair == region].set_index("condition")
        for condition in sc.CONDITION_ORDER:
            mean, sem = group.loc[condition, ["excess_mean", "excess_sem"]]
            bounds.append(mean + sem)
            bounds.append(mean - sem)
    data_min = min(b.min() for b in bounds)
    data_max = max(b.max() for b in bounds)
    span = data_max - data_min
    strip_y = data_min - .13 * span
    y_low = data_min - .21 * span
    y_high = data_max + .07 * span

    for ax, region in zip(axes, sc.REGION_ORDER):
        _axis(ax)
        group = traces.loc[traces.region_pair == region].set_index("condition")
        ax.axhline(0, color=MUTED_INK, lw=.6, ls="--")
        ax.axvline(0, color=MUTED_INK, lw=.55, ls=":")
        for condition in sc.CONDITION_ORDER:
            color = CONDITION_COLORS[condition]
            mean, sem = group.loc[condition, ["excess_mean", "excess_sem"]]
            ax.fill_between(lags, mean - sem, mean + sem, color=color, alpha=.19, lw=0)
            ax.plot(lags, mean, color=color, lw=1.1, label=CONDITION_LABELS[condition])
        marks = sig_lookup.get(region, np.asarray([]))
        if marks.size:
            ax.plot(marks, np.full(marks.size, strip_y), marker="s", ms=1.8, ls="",
                     color=INK, clip_on=False)
        ax.set(xlim=(-250, 250), xticks=[-250, -125, 0, 125, 250])
        ax.set_ylim(y_low, y_high)
        ax.set_title(f"{REGION_LABELS[region]}   (n = {group.n_pairs.iloc[0]:,})",
                     fontsize=8, pad=5)
        ax.set_xlabel("Lag (ms)", fontsize=8)
    axes[0].set_ylabel("Correlation − null", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker="s", color=INK, ls="", ms=3.4))
    labels.append("p < .05, FDR (Friedman across conditions)")
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7.2,
               bbox_to_anchor=(.53, 1), columnspacing=1.2, handletextpad=.5)
    return fig


def export_panels(units, timeline, pairs, lags_ms, settings, output_dir):
    """Export from the notebook's loaded units and complete pair table.

    Alongside the three PDFs/PNGs, writes the statistics each figure draws on
    as CSVs -- the paired, FDR-corrected condition contrasts behind panel B's
    brackets and the per-bin, FDR-corrected Friedman tests behind panel C's
    significance strip -- so the numbers a figure asserts are always on disk
    next to it, not only as stars on the page.
    """
    apply_thesis_plot_style()
    style = ThesisFigureSettings(output_dir=output_dir)
    within = pairs.loc[pairs.scope == "within_region"]
    traces = sc.build_group_traces(within, settings)

    box_stats = sc.compare_conditions(
        within, settings, metric=sc.WINDOW_METRIC, group_columns=("region_pair",)
    )
    window_zero_stats = one_sample_vs_zero(
        within, sc.REGION_ORDER, sc.CONDITION_ORDER, sc.WINDOW_METRIC
    )
    zero_lag_zero_stats = one_sample_vs_zero(
        within, sc.REGION_ORDER, sc.CONDITION_ORDER, "zero_lag_excess"
    )
    bin_stats = bin_significance_table(within, sc.REGION_ORDER, sc.CONDITION_ORDER, lags_ms)

    panels = {
        "A_signal_schematic": _schematic(units, timeline, within, lags_ms),
        "B_signal_boxplots": _boxes(within, box_stats, window_zero_stats),
        "C_signal_traces": _traces(traces, lags_ms, bin_stats),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for stem, fig in panels.items():
        # Explicit transparent face and edge override the generic white save defaults.
        for ext in style.extensions:
            path = output_dir / f"{stem}.{ext}"
            with plt.rc_context({"pdf.compression": style.pdf_compression}):
                fig.savefig(path, transparent=True, dpi=style.png_dpi)
            print(path)
        plt.close(fig)

    box_stats_path = output_dir / "B_signal_boxplots_stats.csv"
    box_stats.round(4).to_csv(box_stats_path, index=False)
    print(box_stats_path)

    zero_stats_path = output_dir / "B_signal_boxplots_zero_stats.csv"
    pd.concat([window_zero_stats, zero_lag_zero_stats], ignore_index=True).round(4).to_csv(
        zero_stats_path, index=False
    )
    print(zero_stats_path)

    bin_stats_path = output_dir / "C_signal_traces_bin_stats.csv"
    bin_stats.round(4).to_csv(bin_stats_path, index=False)
    print(bin_stats_path)
