"""figure_style — the drop-in matplotlib house style for bold, white, RdBu panels.

Extracted verbatim from the accepted fused-latent figures so that a new figure is
stylistically indistinguishable from them:

    plot_fused_latent_discriminant.py / plot_latent_trajectory_leadtime.py
    plot_fused_latent_composite.py / latent_common.py

Copy this file next to your plotting script (or run ``scripts/install_style.py``),
then::

    import matplotlib
    matplotlib.use("Agg")          # BEFORE the first pyplot import
    from figure_style import apply_style, panel_letter, style_axes, save_all
    apply_style(font_size=10)

The module never imports ``pyplot`` at import time, so you stay free to pick the
backend first. Everything here is dependency-light: numpy, matplotlib, and scipy
only inside the density helpers that need it.
"""
from __future__ import annotations

import json
import math
import os
import textwrap
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import matplotlib
import numpy as np

__all__ = [
    "PALETTE", "CMAP_SIGNED", "TRUNC_WARM_HIGH", "TRUNC_WARM_TIME",
    "TRUNC_COOL_CLOUD", "CMAP_COUNTS", "apply_style", "check_style",
    "verify_style", "style_axes", "panel_letter", "panel_title", "annotate_box",
    "legend_over_data", "reference_vline", "reference_hline", "barh_values",
    "colorbar_vertical", "colorbar_horizontal_below", "inset_colorbar_top",
    "footnote", "truncated_cmap", "stack_rows", "pair_colorbar_rect",
    "silverman_bandwidth", "bin_edges", "smoothed_density", "density_field",
    "log10_density_ratio", "ratio_clip", "save_all", "write_readme", "dump_json",
]


PALETTE: Dict[str, str] = {
    "red": "#B64342",
    "blue": "#3775BA",
    "teal": "#42949E",
    "neutral": "#9a9a9a",
    "faint": "#c8ccd2",
    "text": "#4d4d4d",
}

CMAP_SIGNED = "RdBu_r"
TRUNC_WARM_HIGH = (0.58, 0.99)
TRUNC_WARM_TIME = (0.50, 0.99)
TRUNC_COOL_CLOUD = (0.03, 0.38)
CMAP_COUNTS = "Blues"

_BASE_RC: Dict[str, object] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Microsoft YaHei", "SimHei",
                        "Liberation Sans", "DejaVu Sans", "sans-serif"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "legend.frameon": False,
}

_BOLD_RC: Dict[str, object] = {
    "font.family": "Arial",
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "font.size": 10,
    "axes.linewidth": 1.4,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
}


def apply_style(font_size: int = 10, bold: bool = True) -> Dict[str, object]:
    """Install the house rcParams. Returns the dict that was applied."""
    rc: Dict[str, object] = dict(_BASE_RC)
    if bold:
        rc.update(_BOLD_RC)
    rc["font.size"] = font_size
    matplotlib.rcParams.update(rc)
    return rc


_STYLE_KEYS = ("font.family", "font.weight", "axes.labelweight",
               "axes.titleweight", "font.size", "axes.linewidth",
               "svg.fonttype", "pdf.fonttype", "legend.frameon")

_EXPECTED_STYLE: Dict[str, object] = {
    "font.family": "Arial",
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "font.size": 10,
    "axes.linewidth": 1.4,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "legend.frameon": False,
}


def check_style() -> Dict[str, object]:
    """Raw snapshot of the rcParams that define the look."""
    return {key: matplotlib.rcParams[key] for key in _STYLE_KEYS}


def _normalise(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        value = list(value)
        return value[0] if len(value) == 1 else value
    if isinstance(value, float) and float(value).is_integer():
        return int(value)
    return value


def verify_style(font_size: int = 10) -> Tuple[bool, Dict[str, tuple]]:
    """Compare the live rcParams with the delivered look.

    Returns ``(ok, problems)`` where ``problems`` maps a key to
    ``(observed, expected)``. Call it at the end of a figure job.
    """
    expected = dict(_EXPECTED_STYLE)
    expected["font.size"] = int(font_size)
    problems: Dict[str, tuple] = {}
    for key, want in expected.items():
        got = _normalise(matplotlib.rcParams[key])
        want_normalised = _normalise(want)
        if got != want_normalised:
            problems[key] = (got, want_normalised)
    return (not problems), problems



def style_axes(ax, length: float = 3.2, width: float = 1.1, pad: float = 2.0,
               spine_width: float = 1.4):
    """Outward ticks, thin black frame, no grid. Call once per panel."""
    ax.tick_params(direction="out", length=length, width=width, pad=pad)
    for spine in ax.spines.values():
        spine.set_linewidth(spine_width)
    return ax


def panel_letter(ax, letter: str, y: float = 1.075, size: float = 14):
    """Bold panel letter just above the top-left corner, outside the axes."""
    return ax.text(0, y, letter, transform=ax.transAxes, fontsize=size,
                   fontweight="bold", va="bottom")


def panel_title(ax, text: str, pad: float = 6, size: float = 10):
    return ax.set_title(text, fontsize=size, pad=pad)


def annotate_box(ax, x: float, y: float, text: str, ha: str = "left",
                 va: str = "top", size: float = 8.5, transform=None, **kwargs):
    """White rounded box with a grey edge — the only allowed statistic callout."""
    bbox = dict(boxstyle="round,pad=0.35", fc="white",
                ec=PALETTE["neutral"], lw=0.8)
    return ax.text(x, y, text, transform=transform if transform is not None
                   else ax.transAxes, ha=ha, va=va, fontsize=size, bbox=bbox,
                   **kwargs)


def legend_over_data(ax, handles=None, fontsize: float = 8.0,
                     loc: str = "lower left", **kwargs):
    """Frameless by default in rcParams; over data use the white/grey frame."""
    kwargs.setdefault("frameon", True)
    kwargs.setdefault("framealpha", 0.92)
    kwargs.setdefault("edgecolor", PALETTE["neutral"])
    kwargs.setdefault("borderpad", 0.4)
    kwargs.setdefault("labelspacing", 0.35)
    return ax.legend(handles=handles, fontsize=fontsize, loc=loc, **kwargs)


def reference_vline(ax, x: float, ls: str = "--", lw: float = 1.0, color=None):
    return ax.axvline(x, color=color or PALETTE["neutral"], ls=ls, lw=lw)


def reference_hline(ax, y: float, ls: str = ":", lw: float = 1.0, color=None):
    return ax.axhline(y, color=color or PALETTE["neutral"], ls=ls, lw=lw)


def barh_values(ax, values: Sequence[float], labels: Optional[Sequence[str]] = None,
                colors=None, height: float = 0.62, xerr=None,
                value_fmt: str = "{:,.0f}", value_offset: float = 0.025,
                fontsize: float = 8.5, edge_lw: float = 0.8):
    """Horizontal bars with black edges, value labels and optional IQR whiskers."""
    values = np.asarray(values, dtype=float)
    y = np.arange(len(values))
    ax.barh(y, values, color=colors, height=height, edgecolor="black",
            linewidth=edge_lw, xerr=xerr,
            error_kw=dict(elinewidth=1.2, capthick=1.2, capsize=4))
    if xerr is not None:
        upper = np.asarray(xerr, dtype=float)
        upper = upper[1] if upper.ndim == 2 else upper
        ends = values + upper
    else:
        ends = values
    span = max(float(np.nanmax(ends)), 1.0)
    for yi, value, end in zip(y, values, ends):
        ax.text(end + value_offset * span, yi, value_fmt.format(value),
                va="center", fontsize=fontsize)
    if labels is not None:
        ax.set_yticks(y)
        ax.set_yticklabels(list(labels), fontsize=fontsize)
    return y



def colorbar_vertical(fig, mappable, ax, label: str, fraction: float = 0.046,
                      pad: float = 0.02, label_size: float = 8.5,
                      tick_size: float = 8.0):
    """Vertical bar beside one panel; steals a little width from that panel."""
    cb = fig.colorbar(mappable, ax=ax, orientation="vertical",
                      fraction=fraction, pad=pad)
    cb.set_label(label, fontsize=label_size)
    cb.ax.tick_params(labelsize=tick_size)
    return cb


def colorbar_horizontal_below(fig, mappable, rect, label: str, ticks,
                              label_size: float = 9.0, tick_size: float = 9.0,
                              tick_pad: float = 2.0, length: float = 3.0,
                              width: float = 1.0):
    """Shared bar under a comparable panel pair, ticks and label below the bar."""
    cax = fig.add_axes(rect)
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticks=ticks)
    cb.ax.set_xlabel(label, fontsize=label_size, labelpad=5)
    cb.ax.tick_params(length=length, width=width, pad=tick_pad,
                      labelsize=tick_size)
    return cb


def inset_colorbar_top(fig, mappable, ax, bounds, label: str, ticks,
                       tick_labels: Optional[Sequence[str]] = None,
                       label_size: float = 8.5, tick_size: float = 8.0):
    """Compact bar inside a panel, ticks and label on top (for time encodings)."""
    cax = ax.inset_axes(list(bounds), transform=ax.transAxes)
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticks=ticks)
    if tick_labels is not None:
        cb.ax.set_xticklabels(list(tick_labels))
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.ax.set_xlabel(label, fontsize=label_size, labelpad=2)
    cb.ax.tick_params(length=2.5, width=1.0, pad=1.5, labelsize=tick_size)
    return cb


def footnote(fig, text: str, y: float = 0.062, width: int = 138,
             size: float = 7.2, color: Optional[str] = None,
             va: str = "top", linespacing: float = 1.45):
    """One wrapped caveat paragraph at the bottom of the figure."""
    return fig.text(0.5, y, textwrap.fill(text, width), ha="center", va=va,
                    fontsize=size, color=color or PALETTE["text"],
                    linespacing=linespacing)



def truncated_cmap(name: str, lo: float, hi: float):
    """Sub-range of an existing map, so every panel shares one colour family."""
    from matplotlib.colors import LinearSegmentedColormap

    try:
        base = matplotlib.colormaps[name]
    except (AttributeError, KeyError):
        import matplotlib.pyplot as plt

        base = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(f"{name}_{lo}_{hi}",
                                             base(np.linspace(lo, hi, 128)))


def stack_rows(row_tops: Sequence[float], height: float,
               col_x0: Sequence[float] = (0.085, 0.605),
               width: float = 0.355):
    """Rects for a 2-column stack, in reading order (row by row, left to right).

    ``row_tops`` are the *tops* of each row in figure fraction; panels grow down.
    """
    return [[float(x0), float(top) - float(height), float(width), float(height)]
            for top in row_tops for x0 in col_x0]


def pair_colorbar_rect(fig_height_in: float, rect_above: Sequence[float],
                       gap_in: float = 0.50, height_in: float = 0.105,
                       width: float = 0.44, x0: float = 0.28):
    """Rect for the shared bar that sits under a panel pair, in inches-based units."""
    height = float(height_in) / float(fig_height_in)
    gap = float(gap_in) / float(fig_height_in)
    return [float(x0), float(rect_above[1]) - gap - height, float(width), height]



def silverman_bandwidth(xy: np.ndarray) -> np.ndarray:
    """Per-axis Silverman bandwidth, in the units of ``xy``."""
    xy = np.asarray(xy, dtype=float)
    return np.std(xy, axis=0, ddof=1) * len(xy) ** (-1 / 6)


def bin_edges(xy: np.ndarray, bins: int = 160,
              pad_fraction: float = 0.045) -> Tuple[np.ndarray, np.ndarray]:
    """Common bin edges for every group, with a small symmetric pad."""
    xy = np.asarray(xy, dtype=float)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    pad = (hi - lo) * float(pad_fraction)
    return (np.linspace(lo[0] - pad[0], hi[0] + pad[0], bins + 1),
            np.linspace(lo[1] - pad[1], hi[1] + pad[1], bins + 1))


def smoothed_density(xy: np.ndarray, mask: np.ndarray, xedges: np.ndarray,
                     yedges: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Gaussian-smoothed 2D histogram normalised to unit integral.

    Unit integral is what makes ``log10_density_ratio`` a real log density ratio;
    never mix a unit-integral field with a raw count field.
    """
    from scipy.ndimage import gaussian_filter

    xy = np.asarray(xy, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.zeros((len(xedges) - 1, len(yedges) - 1), dtype=float)
    hist, _, _ = np.histogram2d(xy[mask, 0], xy[mask, 1], bins=[xedges, yedges])
    smoothed = gaussian_filter(hist.astype(float), sigma=sigma, mode="constant")
    dx = xedges[1] - xedges[0]
    dy = yedges[1] - yedges[0]
    total = smoothed.sum() * dx * dy
    return smoothed / total if total else smoothed


density_field = smoothed_density


def log10_density_ratio(positive: np.ndarray, negative: np.ndarray,
                        floor_fraction: float = 1e-4) -> np.ndarray:
    """log10 p(positive|x) - log10 p(negative|x) on a shared unit-integral grid."""
    floor = max(float(np.max(positive)), float(np.max(negative))) * floor_fraction
    floor = floor if floor > 0 else 1e-12
    return np.log10(positive + floor) - np.log10(negative + floor)


def ratio_clip(field: np.ndarray, percentile: float = 99.0, cap: float = 3.0,
               floor_min: float = 0.5):
    """Symmetric colour limit rounded to 0.1, capped; record it in the audit."""
    values = np.abs(np.asarray(field, dtype=float).ravel())
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float(floor_min)
    value = float(np.percentile(values, percentile))
    return float(min(cap, max(floor_min, math.ceil(value * 10) / 10)))



def _long_path(path: Path) -> str:
    s = str(path.resolve())
    if os.name != "nt" or s.startswith("\\\\?\\"):
        return s
    return ("\\\\?\\UNC\\" + s[2:]) if s.startswith("\\\\") else ("\\\\?\\" + s)


def _savefig(fig, path: Path, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, **kwargs)
    except (FileNotFoundError, OSError):
        fig.savefig(_long_path(path), **kwargs)


def save_all(fig, directory, stem: str, dpi: int = 600, preview_dpi: int = 150,
             formats: Iterable[str] = ("png", "pdf", "svg", "tiff"),
             facecolor: str = "white", close: bool = True):
    """600 dpi PNG/PDF/editable-SVG/TIFF plus a small preview; closes the figure.

    SVG keeps editable text because ``svg.fonttype='none'`` is set by the style.
    """
    import matplotlib.pyplot as plt

    directory = Path(directory)
    written = []
    for suffix in formats:
        target = directory / f"{stem}.{suffix}"
        _savefig(fig, target, dpi=dpi, facecolor=facecolor)
        written.append(target)
    preview = directory / f"{stem}_preview.{next(iter(formats))}"
    _savefig(fig, preview, dpi=preview_dpi, facecolor=facecolor)
    written.append(preview)
    if close:
        plt.close(fig)
    return written


def write_readme(directory, title: str, sections: Sequence[str]) -> Path:
    """Chinese README beside the figure: reading + limits, one section per block."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    body = [f"# {title}", ""]
    for section in sections:
        body.extend([section, ""])
    path = directory / "README.md"
    path.write_text("\n".join(body), encoding="utf-8")
    return path


def dump_json(directory, name: str, payload: dict) -> Path:
    """Audit file: clip values, counts, normalisation denominators, caveats."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               default=str), encoding="utf-8")
    return path
