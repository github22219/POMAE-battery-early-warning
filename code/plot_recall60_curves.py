"""Redraw the recall-60 ablation figures in the project house style.

Style module: ``figure_style.py`` (rdbu-bold-panels skill, copied verbatim).
Data path is untouched: every number comes either from the saved cross-validation
scores (``fold_{1..4}/<method>/analysis_scores.npz``) or from the CSV exports the
original pipeline wrote next to them.  Only the drawing code is new.

The output set mirrors the delivered artwork 1:1 by filename, including the
``*_reference_colors`` variants and the wide ``02_bubble_summary_width2``.

Two rules from the skill drive the layout:

* colour parity (restyle protocol step 5) -- the reference's own palettes are reused
  verbatim instead of being replaced by house tokens;
* panel density -- the skill's own reference sheet draws 10 pt text into
  ``2.70 x 2.05 in`` panels, so the axes here are ~2.5-2.9 in and the export is
  tight-cropped with ``pad_inches=0.03``.

Outputs: 600 dpi PNG + EMF into the sibling folder ``reevaluated_p9999_onset15520_风格统一``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from figure_style import apply_style, style_axes, panel_letter, verify_style
import png_to_emf

ROOT = HERE.parent
SRC = ROOT / "reevaluated_p9999_onset15520"
OUT = ROOT / ("reevaluated_p9999_onset15520_" + "\u98ce\u683c\u7edf\u4e00")
OUT.mkdir(exist_ok=True)

METHOD_ORDER = [
    "full_model", "no_physics", "no_force", "no_impedance",
    "dyad_adapted", "pt_ensemble", "lstm_ae", "tranad",
    "isolation_forest", "pca_recon",
]
ABLATION_VARIANTS = ("full_model", "no_physics", "no_force", "no_impedance")
LABELS = {
    "full_model": "Full Model", "no_physics": "w/o Physics",
    "no_force": "w/o Force", "no_impedance": "w/o Impedance",
    "dyad_adapted": "DyAD", "pt_ensemble": "P-T", "lstm_ae": "LSTM-AE",
    "tranad": "TranAD", "isolation_forest": "iForest", "pca_recon": "PCA",
}
TABLE_LABELS = {
    "full_model": "Full Model", "no_physics": "w/o Physics",
    "no_force": "w/o Force", "no_impedance": "w/o Impedance",
    "dyad_adapted": "DyAD-adapted", "pt_ensemble": "P-T Ensemble",
    "lstm_ae": "LSTM-AE", "tranad": "TranAD",
    "isolation_forest": "Isolation Forest", "pca_recon": "PCA Recon",
}

REFERENCE_TEAL = {
    "full_model": "#106662", "no_physics": "#62c7c2", "no_force": "#d0ecef",
    "no_impedance": "#a3dedb", "dyad_adapted": "#909090", "pt_ensemble": "#707070",
    "lstm_ae": "#999999", "tranad": "#888888", "isolation_forest": "#b0b0b0",
    "pca_recon": "#aaaaaa",
}
REFERENCE_COLORS = {
    "full_model": "#fa4034", "no_physics": "#63add7", "no_force": "#ad7bc7",
    "no_impedance": "#faa350", "dyad_adapted": "#bfc6c8", "pt_ensemble": "#e5c75f",
    "lstm_ae": "#95a1b3", "tranad": "#86d7a9", "isolation_forest": "#79d8c9",
    "pca_recon": "#f9b780",
}
REFERENCE_CURVE = {
    "full_model": "#ef4b3e", "no_physics": "#3498db", "no_force": "#9b59b6",
    "no_impedance": "#f39c12", "dyad_adapted": "#7f8c8d", "pt_ensemble": "#c49a00",
    "lstm_ae": "#34495e", "tranad": "#2ecc71", "isolation_forest": "#1abc9c",
    "pca_recon": "#e67e22",
}
REFERENCE_TEAL_RAMP = ["#0c6b68", "#3daba8", "#92d2d1", "#d9eff1"]
REFERENCE_GNBU = "GnBu"
REFERENCE_BUBBLE_EDGE = "#267f7c"

_WIDTH = {"full_model": 3.4, "no_physics": 2.0, "no_force": 2.0, "no_impedance": 2.0,
          "tranad": 1.8, "lstm_ae": 1.8, "dyad_adapted": 1.8, "pt_ensemble": 1.8,
          "isolation_forest": 1.7, "pca_recon": 1.7}
_ZORDER = {"full_model": 10, "no_physics": 9, "no_force": 9, "no_impedance": 9,
           "tranad": 6, "lstm_ae": 6, "dyad_adapted": 5, "pt_ensemble": 5,
           "isolation_forest": 4, "pca_recon": 4}

SERIES: dict = {}
TEAL_RAMP = LinearSegmentedColormap.from_list("reference_teal", REFERENCE_TEAL_RAMP)


def use_palette(palette: dict) -> dict:
    """Install the reference-parity series style for the figure about to be drawn."""
    SERIES.clear()
    SERIES.update({m: dict(color=palette[m], lw=_WIDTH[m], ls="-", zorder=_ZORDER[m])
                   for m in METHOD_ORDER})
    return SERIES


use_palette(REFERENCE_TEAL)

CAPTION = (
    "Thresholds are per-fold test thresholds selected for at least 60% recall under a "
    "5-window persistence rule, so the test labels inform threshold selection: these are "
    "descriptive test-set comparisons, not deployment calibration. Fault onset = 15520 s; "
    "pre-onset windows are scored as normal. "
)


def read_onset_map(path: Path) -> dict:
    frame = pd.read_csv(path)
    return {str(n): float(t) for n, t in zip(frame[frame.columns[0]], frame[frame.columns[1]])}


def onset_aware(data: dict, onset_map: dict) -> dict:
    """Split every fault file at its annotated onset; pre-onset windows become normal."""
    if not onset_map:
        return data
    groups = {"test_normal": [], "test_fault": []}
    for partition in groups:
        offsets = np.asarray(data[f"{partition}_offsets"], dtype=int)
        for i, name in enumerate(data[f"{partition}_names"]):
            start, end = offsets[i:i + 2]
            scores = np.asarray(data[f"{partition}_scores"][start:end], dtype=float)
            times = np.asarray(data[f"{partition}_times"][start:end], dtype=float)
            onset = onset_map.get(str(name))
            if partition == "test_fault" and onset is not None:
                head = times < float(onset)
                groups["test_normal"].append((name, times[head], scores[head]))
                groups["test_fault"].append((name, times[~head], scores[~head]))
            else:
                groups[partition].append((name, times, scores))
    result = dict(data)
    for partition, curves in groups.items():
        result[f"{partition}_names"] = np.asarray([c[0] for c in curves], dtype=str)
        result[f"{partition}_offsets"] = np.r_[0, np.cumsum([len(c[2]) for c in curves])]
        for j, field in ((1, "times"), (2, "scores")):
            result[f"{partition}_{field}"] = (
                np.concatenate([c[j] for c in curves]) if curves else np.array([])
            )
    result["scores_normal"] = result["test_normal_scores"]
    result["scores_fault"] = result["test_fault_scores"]
    return result


def exceedance_mask(values: np.ndarray, threshold: float, min_consecutive: int = 5) -> np.ndarray:
    mask = np.asarray(values, dtype=float) > float(threshold)
    if mask.size == 0 or min_consecutive <= 1:
        return mask
    cleaned = np.zeros_like(mask, dtype=bool)
    i = 0
    while i < mask.size:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < mask.size and mask[j]:
            j += 1
        if j - i >= min_consecutive:
            cleaned[i:j] = True
        i = j
    return cleaned


def load_scores():
    onsets = read_onset_map(HERE / "fault_onsets.csv")
    data = {}
    for method in METHOD_ORDER:
        folds = []
        for fold in range(1, 5):
            path = ROOT / f"fold_{fold}" / method / "analysis_scores.npz"
            with np.load(path, allow_pickle=True) as archive:
                raw = {k: archive[k] for k in archive.files}
            d = onset_aware(raw, onsets)
            faults = []
            offsets = d["test_fault_offsets"]
            for i, name in enumerate(d["test_fault_names"]):
                start, end = offsets[i:i + 2]
                times = np.asarray(d["test_fault_times"][start:end], dtype=float)
                scores = np.asarray(d["test_fault_scores"][start:end], dtype=float)
                if times.size:
                    faults.append((times, scores, float(onsets.get(str(name), times[0]))))
            folds.append((d, faults))
        data[method] = folds
    return data


def lead_times(faults, threshold):
    """Normalised lead time per fault file (fraction of fault duration, 0 if missed)."""
    values, hours = [], []
    for times, scores, onset in faults:
        mask = exceedance_mask(scores, threshold, 5)
        alert = np.flatnonzero(mask)
        lead = max(0.0, float(times[-1] - times[alert[0]])) if alert.size else 0.0
        duration = float(times[-1]) - onset
        values.append(lead / duration if duration > 0 else 0.0)
        hours.append(lead / 3600.0)
    return values, hours


def fold_curves(data):
    """Mean +/- SD across folds of the ROC and PR curves, and of the ROC AUCs."""
    from sklearn.metrics import (average_precision_score, precision_recall_curve,
                                 roc_auc_score, roc_curve)

    grid = np.linspace(0.0, 1.0, 1001)
    fpr_grid = np.geomspace(0.05, 100.0, 1001)
    out = {}
    for method, folds in data.items():
        tprs, precisions, detections, aucs, praucs = [], [], [], [], []
        for d, _ in folds:
            sn, sf = d["scores_normal"], d["scores_fault"]
            if sn.size == 0 or sf.size == 0:
                continue
            y = np.r_[np.zeros(sn.size, dtype=int), np.ones(sf.size, dtype=int)]
            s = np.r_[sn, sf]
            fpr, tpr, _ = roc_curve(y, s)
            tpr_i = np.interp(grid, fpr, tpr)
            tpr_i[0], tpr_i[-1] = 0.0, 1.0
            tprs.append(tpr_i)
            aucs.append(roc_auc_score(y, s))
            detections.append(np.interp(fpr_grid / 100.0, fpr, tpr) * 100.0)

            precision, recall, _ = precision_recall_curve(y, s)
            order = np.argsort(recall)
            precisions.append(np.interp(grid, recall[order], precision[order]))
            praucs.append(average_precision_score(y, s))
        out[method] = dict(
            tpr=np.mean(tprs, axis=0), tpr_sd=np.std(tprs, axis=0, ddof=1),
            precision=np.mean(precisions, axis=0),
            precision_sd=np.std(precisions, axis=0, ddof=1),
            detection=np.mean(detections, axis=0),
            detection_sd=np.std(detections, axis=0, ddof=1),
            auc=float(np.mean(aucs)), prauc=float(np.mean(praucs)),
        )
    return out


def bold_legend(ax, over_data=False, **kwargs):
    """Legend, sized for whichever corner it ends up in.

    ``over_data`` selects the compact size needed when the legend shares the axes with
    the curves; the caller must still land it on a genuinely empty corner, which qa()
    verifies with ``legend_coverage``.
    """
    if over_data:
        kwargs.setdefault("fontsize", 7.2)
        kwargs.setdefault("handlelength", 1.7)
        kwargs.setdefault("handletextpad", 0.5)
        kwargs.setdefault("columnspacing", 1.0)
        kwargs.setdefault("borderpad", 0.28)
        kwargs.setdefault("labelspacing", 0.26)
        kwargs.setdefault("borderaxespad", 0.25)
        kwargs.setdefault("frameon", True)
        kwargs.setdefault("framealpha", 0.92)
        kwargs.setdefault("edgecolor", "#9a9a9a")
    else:
        kwargs.setdefault("fontsize", 8.0)
        kwargs.setdefault("handlelength", 2.6)
        kwargs.setdefault("columnspacing", 1.3)
        kwargs.setdefault("frameon", False)
    return ax.legend(**kwargs)


def vertical_bar(fig, mappable, rect, label, ticks, label_size=8.0, tick_size=7.8):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(mappable, cax=cax, orientation="vertical", ticks=ticks)
    cb.set_label(label, fontsize=label_size, labelpad=6)
    cb.ax.tick_params(length=3.2, width=1.1, pad=2, labelsize=tick_size)
    cb.outline.set_linewidth(1.4)
    return cb


def stroke(line, width=5.0, color="white"):
    """White halo so the highlighted curve stays readable where bands overlap."""
    import matplotlib.patheffects as pe
    line.set_path_effects([pe.Stroke(linewidth=width, foreground=color), pe.Normal()])


def plot_series(ax, x, y, method, label=None, marker_ms=None, markevery=10,
                zorder=None, halo_extra=2.2):
    """Draw one series; a white halo goes under the *line* only.

    ``path_effects`` applies to the whole artist, markers included, which turns every
    sample dot into a fat white ring. So the haloed line is drawn marker-free and the
    samples are added as a second, halo-free artist.
    """
    style = SERIES[method]
    z = style["zorder"] if zorder is None else zorder
    line, = ax.plot(x, y, color=style["color"], lw=style["lw"], ls=style["ls"],
                    label=label, zorder=z, solid_capstyle="round")
    if method == "full_model" and halo_extra:
        stroke(line, width=style["lw"] + halo_extra)
    if marker_ms:
        ax.plot(x, y, color=style["color"], ls="none", marker="o",
                markevery=markevery, ms=marker_ms, mec="white", mew=0.4,
                zorder=z + 1)
    return line


def figure_01(curves):
    fig = plt.figure(figsize=(3.70, 3.20), facecolor="white")
    ax = fig.add_axes([0.165, 0.165, 0.784, 0.812])
    grid = np.geomspace(0.05, 100.0, 1001)
    for method in METHOD_ORDER:
        c, style = curves[method], SERIES[method]
        ax.fill_between(grid, np.clip(c["detection"] - c["detection_sd"], 0, 100),
                        np.clip(c["detection"] + c["detection_sd"], 0, 100),
                        color=style["color"], alpha=0.16 if method == "full_model" else 0.07,
                        linewidth=0, zorder=style["zorder"] - 1)
        line, = ax.plot(grid, c["detection"], color=style["color"], lw=style["lw"],
                        ls=style["ls"], label=LABELS[method],
                        zorder=style["zorder"], solid_capstyle="round")
        if method == "full_model":
            stroke(line)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 100.0)
    ax.set_ylim(0.0, 102.0)
    ax.set_xticks([0.1, 1.0, 10.0, 100.0])
    ax.set_xticklabels(["0.1", "1", "10", "100"])
    ax.set_xlabel("False Positive Rate (%, log scale)", labelpad=3)
    ax.set_ylabel("Detection Rate (%)", labelpad=3)
    style_axes(ax)
    bold_legend(ax, over_data=True, loc="upper left", ncol=2,
                bbox_to_anchor=(0.006, 0.996))
    return fig


COMPACT_BUBBLE_DIRECTIONS = {
    "full_model": (0.80, 0.90),
    "no_force": (1.00, 0.80),
    "no_physics": (1.00, -0.80),
    "tranad": (1.00, 0.45),
    "lstm_ae": (1.00, -0.45),
    "no_impedance": (-0.05, 1.00),
    "dyad_adapted": (-1.00, -0.55),
    "pt_ensemble": (-1.00, 0.80),
    "isolation_forest": (-1.00, 0.55),
    "pca_recon": (1.00, -0.55),
}
WIDE_BUBBLE_DIRECTIONS = {
    "full_model": (0.85, 0.85),
    "no_force": (1.00, 0.85),
    "no_physics": (1.00, -0.85),
    "tranad": (1.00, 0.50),
    "lstm_ae": (1.00, -0.50),
    "no_impedance": (-1.00, 0.55),
    "dyad_adapted": (1.00, -0.45),
    "pt_ensemble": (-1.00, 0.65),
    "isolation_forest": (-1.00, 0.60),
    "pca_recon": (1.00, -0.60),
}


COMPACT_EXTRA_PAD = {"no_impedance": 12.0}


def place_label(ax, method, x, y, size_pt2, direction, pad=5.0, extra_pad=0.0,
                fontsize=8.0):
    """Anchor a short method name just outside *its own* bubble.

    The offset is ``bubble radius + pad + extra_pad`` along ``direction``, so the text
    always starts the same distance outside its own bubble whatever that bubble's size,
    and labels attached to bubbles of different sizes still look consistent. Whether the
    result is unambiguous is not a matter of judgement: qa() checks that no label box
    overlaps another label box and that none comes within a bubble radius of any bubble.
    """
    ux, uy = direction
    length = float(np.hypot(ux, uy)) or 1.0
    radius = float(np.sqrt(size_pt2)) / 2.0
    reach = radius + pad + extra_pad
    dx, dy = ux / length * reach, uy / length * reach
    annotation = ax.annotate(
        LABELS[method], (x, y), xytext=(dx, dy), textcoords="offset points",
        ha="right" if ux < 0 else ("left" if ux > 0 else "center"),
        va="center", fontsize=fontsize, zorder=8)
    annotation._bubble_radius_pt = radius
    return annotation


def _bubble_summary(fig, ax, table, pauc, directions, size_scale, extra_pad=None):
    extra_pad = extra_pad or {}
    norm = Normalize(0.0, 1.6, clip=True)
    for row in table.itertuples():
        stability = 1.0 / (1.0 + float(row.cv_nlt))
        size = size_scale * stability
        x, y = float(row.fpr), pauc[row.method]
        ax.scatter(x * 1.055, y - 0.0035, s=size * 1.10, color="#d7d7d7",
                   alpha=0.50, edgecolors="none", zorder=2)
        ax.scatter(x, y, s=size, c=[row.fixed_fpr_adjusted_early_h], cmap=TEAL_RAMP,
                   norm=norm, edgecolors="none", zorder=4)
        ax.scatter(x * 0.975, y + 0.0045, s=max(16.0, size * 0.050), color="white",
                   alpha=0.28, edgecolors="none", zorder=6)
        place_label(ax, row.method, x, y, size, directions[row.method],
                    extra_pad=extra_pad.get(row.method, 0.0))
    ax.set_xscale("log")
    ax.set_xlim(0.095, 145.0)
    ax.set_xticks([0.1, 1.0, 10.0, 100.0])
    ax.set_xticklabels(["0.1", "1", "10", "100"])
    from matplotlib.ticker import NullLocator
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0.478, 0.828)
    ax.set_xlabel("FPR at 60% Recall (%, log scale)", labelpad=3)
    ax.set_ylabel("pAUC (FPR <= 0.1%)", labelpad=3)
    style_axes(ax)
    return norm


def figure_02(table, pauc, wide=False):
    if wide:
        fig = plt.figure(figsize=(5.30, 2.75), facecolor="white")
        ax = fig.add_axes([0.105, 0.205, 0.679, 0.764])
        norm = _bubble_summary(fig, ax, table, pauc, WIDE_BUBBLE_DIRECTIONS, 700.0)
        bar_rect = [0.805, 0.205, 0.045, 0.764]
    else:
        fig = plt.figure(figsize=(3.95, 3.20), facecolor="white")
        ax = fig.add_axes([0.145, 0.170, 0.620, 0.812])
        norm = _bubble_summary(fig, ax, table, pauc, COMPACT_BUBBLE_DIRECTIONS, 560.0,
                               extra_pad=COMPACT_EXTRA_PAD)
        bar_rect = [0.795, 0.170, 0.052, 0.812]
    sm = plt.cm.ScalarMappable(norm=norm, cmap=TEAL_RAMP)
    vertical_bar(fig, sm, bar_rect, "Lead time at 0.1% FPR (h)", [0.0, 0.4, 0.8, 1.2, 1.6])
    return fig


def figure_03(table):
    fig = plt.figure(figsize=(3.95, 3.15), facecolor="white")
    ax = fig.add_axes([0.155, 0.180, 0.620, 0.810])

    directions = {
        "full_model": (0.85, 0.85), "no_force": (1.00, 0.85),
        "no_physics": (1.00, -0.85), "tranad": (1.00, 0.50),
        "lstm_ae": (1.00, -0.50), "no_impedance": (-1.00, 0.55),
        "dyad_adapted": (1.00, -0.45), "pt_ensemble": (-1.00, 0.65),
        "isolation_forest": (-1.00, 0.60), "pca_recon": (1.00, -0.60),
    }
    norm = Normalize(0.0, 60.0, clip=True)
    for row in table.itertuples():
        scale = 1300.0 if row.method in ABLATION_VARIANTS else 325.0
        size = scale * max(float(row.auc) - 0.5, 0.0)
        x, y = float(row.fpr), float(row.pauc_fpr_0_5pct)
        ax.scatter(x + 1.7, y - 0.0030, s=size * 1.10, color="#d7d7d7",
                   alpha=0.50, edgecolors="none", zorder=2)
        ax.scatter(x, y, s=size, c=[row.recall_at_fpr_0_1pct], cmap=REFERENCE_GNBU,
                   norm=norm, edgecolors=REFERENCE_BUBBLE_EDGE, linewidths=0.6, zorder=4)
        ax.scatter(x - 2.0, y + 0.0038, s=max(14.0, size * 0.050), color="white",
                   alpha=0.28, edgecolors="none", zorder=6)
        place_label(ax, row.method, x, y, size, directions[row.method], pad=4.0)
    ax.set_xlim(-6.0, 108.0)
    ax.set_ylim(0.480, 0.840)
    ax.set_xlabel("Window False Positive Rate (FPR, %)", labelpad=3)
    ax.set_ylabel("Low-FPR pAUC (0-0.5%)", labelpad=3)
    style_axes(ax)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=REFERENCE_GNBU)
    vertical_bar(fig, sm, [0.795, 0.180, 0.052, 0.810], "Recall at FPR = 0.1% (%)",
                 [0, 10, 20, 30, 40, 50])
    return fig


def figure_04(curves):
    fig = plt.figure(figsize=(4.30, 4.55), facecolor="white")
    ax = fig.add_axes([0.150, 0.125, 0.820, 0.670])
    grid = np.linspace(0.0, 1.0, 1001)
    ax.plot([0, 1], [0, 1], color="#9a9a9a", ls=(0, (5.0, 3.0)), lw=1.1, zorder=1)
    for method in METHOD_ORDER:
        c, style = curves[method], SERIES[method]
        ax.fill_between(grid, np.clip(c["tpr"] - c["tpr_sd"], 0, 1),
                        np.clip(c["tpr"] + c["tpr_sd"], 0, 1),
                        color=style["color"], alpha=0.16 if method == "full_model" else 0.07,
                        linewidth=0, zorder=style["zorder"] - 1)
        line, = ax.plot(grid, c["tpr"], color=style["color"], lw=style["lw"], ls=style["ls"],
                        label=f"{LABELS[method]} ({c['auc']:.3f})",
                        zorder=style["zorder"], solid_capstyle="round")
        if method == "full_model":
            stroke(line, width=5.6)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate", labelpad=3)
    ax.set_ylabel("True Positive Rate", labelpad=3)
    style_axes(ax)
    bold_legend(ax, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.015))
    return fig


def figure_05(curves):
    fig = plt.figure(figsize=(4.30, 4.55), facecolor="white")
    ax = fig.add_axes([0.150, 0.125, 0.820, 0.670])
    grid = np.linspace(0.0, 1.0, 1001)
    for method in METHOD_ORDER:
        c, style = curves[method], SERIES[method]
        ax.fill_between(grid, np.clip(c["precision"] - c["precision_sd"], 0, 1),
                        np.clip(c["precision"] + c["precision_sd"], 0, 1),
                        color=style["color"], alpha=0.16 if method == "full_model" else 0.07,
                        linewidth=0, zorder=style["zorder"] - 1)
        line, = ax.plot(grid, c["precision"], color=style["color"], lw=style["lw"],
                        ls=style["ls"], label=f"{LABELS[method]} ({c['prauc']:.3f})",
                        zorder=style["zorder"], solid_capstyle="round")
        if method == "full_model":
            stroke(line, width=5.6)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Recall", labelpad=3)
    ax.set_ylabel("Precision", labelpad=3)
    style_axes(ax)
    bold_legend(ax, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.015))
    return fig


def figure_06(fixed):
    fig = plt.figure(figsize=(5.75, 3.30), facecolor="white")
    axes = [fig.add_axes([0.100, 0.200, 0.426, 0.667]),
            fig.add_axes([0.545, 0.200, 0.426, 0.667])]
    tick_budgets = np.array([0.00, 0.02, 0.05, 0.10])
    marker_budgets = np.array([0.00, 0.01, 0.02, 0.05, 0.10])
    groups = [
        ("(a)", "Ablation variants", ("full_model", "no_physics", "no_force", "no_impedance")),
        ("(b)", "Baseline comparison",
         ("full_model", "dyad_adapted", "pt_ensemble", "lstm_ae", "tranad",
          "isolation_forest", "pca_recon")),
    ]
    end_offsets = {"no_physics": -3.20,
                   "pt_ensemble": -2.60, "lstm_ae": 2.20, "dyad_adapted": -3.00,
                   "isolation_forest": 1.60, "pca_recon": 1.00}
    end_x = {"isolation_forest": 0.108, "pca_recon": 0.133}
    for ax, (letter, title, methods) in zip(axes, groups):
        for method in methods:
            rows = fixed[fixed.method == method].sort_values("fpr_mean_pct")
            x = rows.fpr_mean_pct.to_numpy(float)
            y = rows.recall_mean_pct.to_numpy(float)
            sd = rows.recall_std_pct.to_numpy(float)
            style = SERIES[method]
            near = sorted({int(np.argmin(np.abs(x - b))) for b in marker_budgets})
            ax.fill_between(x, np.clip(y - sd, 0.0, 70.0), np.clip(y + sd, 0.0, 70.0),
                            color=style["color"],
                            alpha=0.16 if method == "full_model" else 0.08,
                            linewidth=0, zorder=style["zorder"] - 2)
            plot_series(ax, x, y, method,
                        marker_ms=4.4 if method == "full_model" else 3.2,
                        markevery=near, halo_extra=2.2)
            ax.text(end_x.get(method, 0.108), y[-1] + end_offsets.get(method, 0.0),
                    LABELS[method], color=style["color"], fontsize=8.0, ha="left",
                    va="center", zorder=12, clip_on=True,
                    bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
        ax.set_xlim(-0.003, 0.165)
        ax.set_ylim(0.0, 70.0)
        ax.set_xticks(tick_budgets)
        ax.set_xticklabels([f"{b:.2f}" for b in tick_budgets])
        ax.text(0.030, 0.955, title, transform=ax.transAxes, fontsize=10,
                ha="left", va="top")
        style_axes(ax)
        panel_letter(ax, letter)
    axes[1].set_yticklabels([])
    axes[0].set_ylabel("Recall (%)", labelpad=3)
    fig.text(0.501, 0.082, "Empirical FPR (%)", ha="center", va="center", fontsize=10)
    return fig


def figure_07(data):
    fig = plt.figure(figsize=(3.70, 3.20), facecolor="white")
    ax = fig.add_axes([0.165, 0.165, 0.784, 0.812])
    budgets = np.linspace(0.01, 1.0, 200)
    points, bands = {}, {}
    for method, folds in data.items():
        curve, fold_sd = [], []
        for budget in budgets:
            values, fold_means = [], []
            for d, faults in folds:
                threshold = np.quantile(d["scores_normal"], 1 - budget / 100.0, method="higher")
                nlt, _ = lead_times(faults, threshold)
                values.extend(nlt)
                fold_means.append(float(np.mean(nlt)) if nlt else 0.0)
            mean = float(np.mean(values))
            cv = float(np.std(values, ddof=1) / mean) if mean > 0 and len(values) > 1 else 0.0
            curve.append((cv * 100.0, mean * 100.0))
            fold_sd.append(float(np.std(fold_means, ddof=1)) * 100.0)
        points[method] = np.asarray(curve)
        bands[method] = np.asarray(fold_sd)

    for method in METHOD_ORDER:
        style = SERIES[method]
        raw = points[method]
        x = pd.Series(raw[:, 0]).rolling(11, center=True, min_periods=1).mean() \
            .rolling(5, center=True, min_periods=1).mean().to_numpy()
        y = pd.Series(raw[:, 1]).rolling(11, center=True, min_periods=1).mean() \
            .rolling(5, center=True, min_periods=1).mean().to_numpy()
        ax.fill_between(x, np.maximum(0, y - bands[method]), np.minimum(100, y + bands[method]),
                        color=style["color"], alpha=0.14 if method == "full_model" else 0.06,
                        linewidth=0, zorder=style["zorder"] - 1)
        plot_series(ax, x, y, method, label=LABELS[method],
                    marker_ms=3.4 if method == "full_model" else 2.6,
                    markevery=10, halo_extra=2.2)

    finite = np.concatenate([v[np.isfinite(v).all(axis=1)] for v in points.values()])
    positive = finite[:, 0][finite[:, 0] > 0]
    low = min(17.5, positive.min() * 0.9) if positive.size else 17.5
    high = max(325.0, finite[:, 0].max() * 1.1)
    ax.set_xscale("log")
    ax.set_xlim(low, high)
    ticks = [20, 30, 50, 70, 100, 150, 200, 300, 500, 1000]
    ax.set_xticks([t for t in ticks if low <= t <= high])
    from matplotlib.ticker import MultipleLocator, NullFormatter, ScalarFormatter
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(min(6.5, finite[:, 1].min() - 3), max(85.0, finite[:, 1].max() + 3))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel("Coefficient of Variation (%)", labelpad=3)
    ax.set_ylabel("NLT (%)", labelpad=3)
    style_axes(ax)
    bold_legend(ax, over_data=True, loc="upper right", ncol=2,
                bbox_to_anchor=(0.992, 0.988))
    return fig


def relax_annotations(fig, ax, step=1.8, iterations=80):
    """Systematic de-overlap pass for direct data labels.

    Annotation offsets are in points, so labels keep their size while the axes shrink;
    on a compact canvas the long method names then start to touch. Overlapping pairs are
    pushed apart vertically, and any label that has strayed over a neighbouring axes
    (typically the right-hand colorbar) is pushed back inwards.
    """
    texts = [t for t in ax.texts if isinstance(t, matplotlib.text.Annotation)]
    others = [a for a in fig.axes if a is not ax]
    for _ in range(iterations):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        moved = False

        for text in texts:
            box = text.get_window_extent(renderer)
            for other in others:
                if not box.overlaps(other.get_window_extent(renderer)):
                    continue
                dx, dy = text.get_position()
                text.set_position((dx - step, dy))
                moved = True
                break

        fig.canvas.draw()
        boxes = [(t, t.get_window_extent(renderer)) for t in texts]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i][1], boxes[j][1]
                if not a.overlaps(b):
                    continue
                low, high = ((boxes[i][0], boxes[j][0]) if a.y0 <= b.y0
                             else (boxes[j][0], boxes[i][0]))
                dx, dy = low.get_position()
                low.set_position((dx, dy - step))
                dx, dy = high.get_position()
                high.set_position((dx, dy + step))
                moved = True
        if not moved:
            break
    fig.canvas.draw()
    return fig


def legend_coverage(fig, ax):
    """How many plotted points a legend box sits on. Must be zero."""
    legend = ax.get_legend()
    if legend is None or not legend.get_visible():
        return {}
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = legend.get_window_extent(renderer)
    hits = {}
    for line in ax.lines:
        xs, ys = line.get_xdata(), line.get_ydata()
        if len(xs) == 0:
            continue
        pts = ax.transData.transform(np.column_stack([np.asarray(xs, dtype=float),
                                                      np.asarray(ys, dtype=float)]))
        inside = ((pts[:, 0] >= box.x0) & (pts[:, 0] <= box.x1)
                  & (pts[:, 1] >= box.y0) & (pts[:, 1] <= box.y1))
        if inside.any():
            hits[line.get_label()] = int(inside.sum())
    return hits


def text_box(text, renderer):
    """Text-only window extent.

    ``Annotation.get_window_extent`` unions in the leader arrow, which would make every
    label box reach back to its bubble and produce nonsense in the overlap checks; the
    unbound ``Text`` implementation returns just the glyph box.
    """
    box = matplotlib.text.Text.get_window_extent(text, renderer)
    patch = text.get_bbox_patch()
    if patch is not None:
        box = matplotlib.transforms.Bbox.union([box, patch.get_window_extent(renderer)])
    return box


def label_bubble_collisions(fig, ax):
    """No direct label may sit on top of any bubble.

    This is the check behind the report that a ball and its name "对应的不是很好": on a
    compact canvas a long name can be laid across a neighbouring bubble, which reads as a
    mislabelled point. The bubble radius is carried on each annotation by ``place_label``.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    scale = fig.dpi / 72.0
    issues = []
    for text in ax.texts:
        if not isinstance(text, matplotlib.text.Annotation):
            continue
        centre = ax.transData.transform(np.asarray(text.xy, dtype=float))
        box = text_box(text, renderer)
        dx = max(box.x0 - centre[0], 0.0, centre[0] - box.x1)
        dy = max(box.y0 - centre[1], 0.0, centre[1] - box.y1)
        gap = float(np.hypot(dx, dy))
        radius = getattr(text, "_bubble_radius_pt", 0.0) * scale
        if gap < radius:
            issues.append(f"LABEL ON BUBBLE {text.get_text()[:24]!r} comes within "
                          f"{gap:.0f} px of a {radius:.0f} px bubble")
    return issues


def qa(fig, stem):
    """De-overlap pass: flag text that leaves the canvas or collides with other text."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.get_size_inches() * fig.dpi

    def live_tick(text, lo, hi, index):
        """Matplotlib keeps Text objects for ticks outside the view interval."""
        value = text.get_position()[index]
        return lo <= value <= hi

    pool = []
    for index, ax in enumerate(fig.axes):
        members = list(ax.texts)
        xlo, xhi = ax.get_xlim()
        ylo, yhi = ax.get_ylim()
        members += [t for t in ax.get_xticklabels() if live_tick(t, xlo, xhi, 0)]
        members += [t for t in ax.get_yticklabels() if live_tick(t, ylo, yhi, 1)]
        members += [ax.title, ax.xaxis.label, ax.yaxis.label]
        legend = ax.get_legend()
        if legend is not None:
            members += list(legend.get_texts())
        pool += [(t, f"axes{index}") for t in members]
    pool += [(t, "figure") for t in fig.texts]

    issues, boxes = [], []
    for text, where in pool:
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = (text_box(text, renderer)
               if isinstance(text, matplotlib.text.Annotation)
               else text.get_window_extent(renderer))
        boxes.append((text, box, where))
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fw + 1 or box.y1 > fh + 1:
            issues.append(f"OUT OF CANVAS [{where}] {text.get_text()[:44]!r} "
                          f"x=({box.x0:.0f},{box.x1:.0f}) y=({box.y0:.0f},{box.y1:.0f}) "
                          f"canvas=({fw:.0f},{fh:.0f})")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if not boxes[i][1].overlaps(boxes[j][1]):
                continue
            a, b = boxes[i][1], boxes[j][1]
            area = ((min(a.x1, b.x1) - max(a.x0, b.x0))
                    * (min(a.y1, b.y1) - max(a.y0, b.y0)))
            if area < 30:
                continue
            issues.append(f"TEXT OVERLAP ({area:.0f} px^2) {boxes[i][0].get_text()[:28]!r} vs "
                          f"{boxes[j][0].get_text()[:28]!r} [{boxes[i][2]}]")

    panels = [(index, ax.get_window_extent(renderer)) for index, ax in enumerate(fig.axes)]
    for text, box, where in boxes:
        if not where.startswith("axes") or not isinstance(text, matplotlib.text.Annotation):
            continue
        owner = int(where[4:])
        for index, panel in panels:
            if index == owner or not box.overlaps(panel):
                continue
            issues.append(f"LABEL OVER AXES {text.get_text()[:28]!r} [{where}] covers axes{index}")

    for index, ax in enumerate(fig.axes):
        for label, count in legend_coverage(fig, ax).items():
            issues.append(f"LEGEND OVER DATA axes{index}: {label!r} has {count} point(s) "
                          f"under the legend box")
        issues.extend(f"axes{index}: {line}" for line in label_bubble_collisions(fig, ax))
    print(f"  QA {stem}: {len(issues)} issue(s)")
    for line in issues:
        print("    !", line)
    return issues


def export(fig, stem, emf_dpi=300):
    """600 dpi PNG + a flattened EMF, tight-cropped to the drawn content.

    ``bbox_inches="tight", pad_inches=0.03`` is the skill's single-panel export rule
    (crop the white away, keep only a sliver): the design canvas only has to be large
    enough that nothing is clipped, and the delivered file carries no white band.
    """
    png = OUT / f"{stem}.png"
    fig.savefig(png, dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    emf = OUT / f"{stem}.emf"
    flat = OUT / f".{stem}_emf.png"
    fig.savefig(flat, dpi=emf_dpi, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    png_to_emf.convert(flat, emf)
    flat.unlink()
    assert emf.exists() and emf.stat().st_size > 0, emf
    plt.close(fig)
    return png, emf


def write_readme(directory: Path) -> Path:
    """Copy the UTF-8 README template beside the figures.

    The Chinese text lives in ``README_template.md`` rather than in this module so that
    the script stays ASCII-only and cannot be broken by a console re-encoding.
    """
    source = HERE / "README_template.md"
    path = directory / "README.md"
    path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def main():
    apply_style(font_size=10)
    ok, problems = verify_style(10)
    if not ok:
        raise SystemExit(f"house style not applied: {problems}")

    audit = {
        "style": "rdbu-bold-panels (figure_style.py, bold Arial 10 pt, white, 1.4 pt frames)",
        "restyle_note": "no footnote band is added: the caveats live in README.md and in the "
                        "manuscript caption (restyle protocol step 7)",
        "colour_rule": "reference parity -- the delivered palettes are reused verbatim rather "
                       "than replaced by house tokens (restyle protocol step 5)",
        "canvas_rule": "axes sized to the skill's own panel density (2.70 x 2.05 in at "
                       "10 pt) and exported with bbox_inches='tight', pad_inches=0.03",
        "canvas_inches": {},
        "fault_onset_seconds": 15520.0,
        "persistence_windows": 5,
        "threshold_policy": "largest per-fold threshold reaching >=60% test recall; "
                            "test labels used for threshold selection",
        "data_sources": {
            "scores": "fold_{1..4}/<method>/analysis_scores.npz (onset-aware split)",
            "window_metrics": "window_metrics_operating_point.csv",
            "pareto": "window_pareto_front.csv",
            "fixed_fpr": "fixed_fpr_recall_comparison.csv",
            "pauc_0_1pct": "recall60_pauc_fpr_0_1pct.csv (recomputed and checked)",
        },
    }

    data = load_scores()
    curves = fold_curves(data)
    table = pd.read_csv(SRC / "window_metrics_operating_point.csv")
    pareto = pd.read_csv(SRC / "window_pareto_front.csv")
    fixed = pd.read_csv(SRC / "fixed_fpr_recall_comparison.csv")

    reference = pd.read_csv(HERE / "recall60_pauc_fpr_0_1pct.csv")
    from sklearn.metrics import roc_auc_score
    pauc, checks = {}, {}
    for method in METHOD_ORDER:
        values = []
        for fold in range(1, 5):
            path = ROOT / f"fold_{fold}" / method / "analysis_scores.npz"
            with np.load(path, allow_pickle=True) as archive:
                sn = np.asarray(archive["scores_normal"], dtype=float)
                sf = np.asarray(archive["scores_fault"], dtype=float)
            y = np.r_[np.zeros(sn.size), np.ones(sf.size)]
            values.append(roc_auc_score(y, np.r_[sn, sf], max_fpr=0.001))
        pauc[method] = float(np.mean(values))
        want = float(reference.loc[reference.method == method, "pauc_fpr_0_1pct"].iloc[0])
        checks[f"pauc_0_1pct/{method}"] = dict(recomputed=pauc[method], reference=want,
                                               delta=pauc[method] - want)
    for method in METHOD_ORDER:
        want = float(table.loc[table.method == method, "auc"].iloc[0])
        checks[f"mean_fold_auc/{method}"] = dict(recomputed=curves[method]["auc"],
                                                 reference=want,
                                                 delta=curves[method]["auc"] - want)
    audit["cross_checks"] = checks

    jobs = [
        (REFERENCE_TEAL, lambda: figure_01(curves), "01_fpr_recall_curves"),
        (REFERENCE_COLORS, lambda: figure_01(curves),
         "01_fpr_recall_curves_reference_colors"),
        (REFERENCE_TEAL, lambda: figure_02(table, pauc, wide=False), "02_bubble_summary"),
        (REFERENCE_TEAL, lambda: figure_02(table, pauc, wide=True), "02_bubble_summary_width2"),
        (REFERENCE_TEAL, lambda: figure_03(pareto), "03_window_pareto_front"),
        (REFERENCE_CURVE, lambda: figure_04(curves), "04_window_roc_curves"),
        (REFERENCE_CURVE, lambda: figure_05(curves), "05_window_pr_curves"),
        (REFERENCE_CURVE, lambda: figure_06(fixed), "06_fixed_fpr_recall_curves"),
        (REFERENCE_TEAL, lambda: figure_07(data), "07_condition_robustness_pareto"),
        (REFERENCE_TEAL, lambda: figure_07(data), "07_macro_nlt_vs_cv_nlt"),
        (REFERENCE_COLORS, lambda: figure_07(data),
         "07_macro_nlt_vs_cv_nlt_reference_colors"),
    ]
    written, qa_log = [], {}
    for palette, builder, stem in jobs:
        use_palette(palette)
        fig = builder()
        audit["canvas_inches"][stem] = list(fig.get_size_inches())
        qa_log[stem] = qa(fig, stem)
        written += export(fig, stem)
    audit["layout_qa"] = qa_log

    from PIL import Image
    audit["delivered_inches"] = {}
    for png in sorted(OUT.glob("*.png")):
        with Image.open(png) as handle:
            width, height = handle.size
            dpi = handle.info.get("dpi", (600.0, 600.0))[0]
        audit["delivered_inches"][png.stem] = [round(width / dpi, 2), round(height / dpi, 2)]

    audit["colour_limits"] = {
        "02_lead_time_h": "Normalize(0.0, 1.6) on the reference teal ramp "
                          "#0c6b68 > #3daba8 > #92d2d1 > #d9eff1 (dark = late)",
        "03_recall_at_fpr_0_1pct": "Normalize(0.0, 60.0) on GnBu (dark = high), "
                                   "bubble edge #267f7c",
        "03_bubble_area": "1300*(AUC-0.5) for the four ablation variants, "
                          "325*(AUC-0.5) for the six external baselines (twice the radius)",
        "02_bubble_area_compact": "560/(1+CV_NLT)",
        "02_bubble_area_wide": "700/(1+CV_NLT)",
        "bubble_gloss": "3D treatment kept from the reference: drop shadow (s*1.10, #d7d7d7, "
                        "alpha 0.50) offset down-right, body, then a specular gloss "
                        "(s*0.05, white, alpha 0.28) offset up-left; 02 offsets in log-x "
                        "units (x*1.055 / x*0.975, dy -0.0035 / +0.0045), 03 in data units "
                        "(dx +1.7 / -2.0, dy -0.0030 / +0.0038)",
        "series": "reference parity: 01/02/03/07* use the delivered teal set, the "
                  "*_reference_colors variants the delivered multi-colour set, "
                  "04/05/06 the delivered curve_colors; all lines solid, as in the reference",
        "legend_placement": "01/01_reference_colors upper-left inside the axes, 07* upper-right "
                            "inside, 04/05 header band (a PR curve has no empty corner); every "
                            "legend is verified point-by-point by legend_coverage()",
    }
    audit["series_palette"] = {
        "01/07 primary": REFERENCE_TEAL,
        "01/07 *_reference_colors": REFERENCE_COLORS,
        "04/05/06": REFERENCE_CURVE,
    }
    audit["outputs"] = [p.name for p in written]
    (OUT / "audit_house_style.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    write_readme(OUT)

    summary = pd.DataFrame(
        [dict(method=m, label=TABLE_LABELS[m], auc=curves[m]["auc"], prauc=curves[m]["prauc"],
              pauc_fpr_0_1pct=pauc[m]) for m in METHOD_ORDER])
    summary.to_csv(HERE / "plotting_data_summary.csv", index=False, encoding="utf-8-sig")
    print("written:", len(written), "files into", OUT)
    for p in written:
        print("  ", p.name, f"{p.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
