"""可视化：训练曲线、评分曲线、混淆矩阵、ROC、特征贡献、拟合精度、t-SNE。"""

import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Wedge
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib import colormaps

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Microsoft YaHei", "SimHei", "Liberation Sans", "DejaVu Sans", "sans-serif"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
})

from .config import infer_feature_kind, get_display_name, get_display_unit, t_label
from .data_utils import FileData
from .evaluation import (
    _consecutive_exceedance_mask, extract_true_pred_for_model,
    _reconstruction_diff,
)

try:
    from scipy.stats import gaussian_kde
except Exception:
    gaussian_kde = None

try:
    from mpl_toolkits.axes_grid1 import make_axes_locatable
except Exception:
    make_axes_locatable = None

try:
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
except Exception:
    LinearRegression = None
    r2_score = None

try:
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
except Exception:
    TSNE = None
    StandardScaler = None


# ========== 工具函数 ==========

def _format_axis(ax: plt.Axes) -> None:
    """统一坐标轴样式。"""
    ax.tick_params(direction="out", length=4, width=1, top=False, right=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
    ax.xaxis.set_tick_params(which="both", direction="out", top=False)
    ax.yaxis.set_tick_params(which="both", direction="out", right=False)


def _safe_filename(name: str, max_len: int = 96) -> str:
    """将文件名中的非法字符替换为下划线，并去除常见扩展名。"""
    safe = re.sub(r"[\\/:*?\"<>|]+", "_", str(name)).strip()
    safe = re.sub(r"\s+", "_", safe)
    # 去除常见文件扩展名（防止文件名误含 .xlsx/.xls/.csv 等）
    safe = re.sub(r"\.(xlsx|xls|csv|pth|pt|png|svg|pdf|txt)$", "", safe, flags=re.IGNORECASE)
    return safe[:max_len] if len(safe) > max_len else safe


def _save_plot_data(out_path: str, **columns) -> str:
    """将绘图源数据保存为 xlsx 文件。自动补齐不同长度数组，None 值自动跳过。

    ★ 自动处理 Windows MAX_PATH (260 字符) 超限问题：若路径 > 200 字符，
      同时截断目录名和文件名以确保总路径安全。
    """
    MAX_PATH_LEN = 200
    if len(out_path) > MAX_PATH_LEN:
        dir_part = os.path.dirname(out_path)
        base_part = os.path.basename(out_path)
        root, ext = os.path.splitext(base_part)
        import hashlib
        # 计算各部分需要的字符数
        overhead = len(ext) + 14  # 扩展名 + "_{hash8}" + 分隔符余量
        budget = MAX_PATH_LEN - overhead
        # 按 1:2 比例分配目录和文件名预算（目录可更长，文件名更关键）
        dir_budget = max(8, budget * 2 // 3)
        file_budget = budget - dir_budget
        if file_budget < 8:
            file_budget = 8
        # 截断目录
        if len(dir_part) > dir_budget:
            dir_part = dir_part[:dir_budget].rstrip("\\/")
        # 截断文件名
        h = hashlib.md5(root.encode("utf-8")).hexdigest()[:8]
        truncated_root = root[:max(1, file_budget - 9)] + "_" + h if len(root) > file_budget - 9 else root
        out_path = os.path.join(dir_part, truncated_root + ext)
        print(f"  [PATH_TRUNC] {len(out_path)} chars: {out_path}")
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
    columns = {k: v for k, v in columns.items() if v is not None}
    max_len = max(
        (len(v) if isinstance(v, (np.ndarray, list)) and not isinstance(v, (str, bytes)) else 0)
        for v in columns.values()
    )
    if max_len == 0:
        return out_path
    data = {}
    for key, value in columns.items():
        if isinstance(value, (np.ndarray, list)) and not isinstance(value, (str, bytes)):
            arr = np.asarray(value, dtype=object).ravel()
            if len(arr) < max_len:
                padded = np.empty(max_len, dtype=object)
                padded[:len(arr)] = arr
                padded[len(arr):] = np.nan
                arr = padded
            data[key] = arr
        else:
            data[key] = np.full(max_len, value, dtype=object)
    pd.DataFrame(data).to_excel(out_path, index=False, engine="openpyxl")
    return out_path


def _pad_to(arr: list, target_len: int) -> list:
    """将列表填充到目标长度（用 NaN）。"""
    if len(arr) >= target_len:
        return arr[:target_len]
    return list(arr) + [np.nan] * (target_len - len(arr))


def _history_to_xlsx(history: Dict[str, List[float]], out_path: str) -> None:
    """通用：将 history 字典中长度一致的列导出为 xlsx。"""
    if not history:
        return
    max_len = max((len(v) for v in history.values() if isinstance(v, list)), default=0)
    if max_len == 0:
        return
    cols = {"epoch": np.arange(1, max_len + 1)}
    for k, v in history.items():
        if isinstance(v, list) and len(v) == max_len:
            cols[k] = v
    _save_plot_data(out_path, **cols)


def _save_png_svg(out_path: str, dpi: int = 150, fig: Optional[plt.Figure] = None, **kwargs) -> None:
    """Save a figure as both the requested raster file and an SVG companion."""
    fig_obj = fig if fig is not None else plt.gcf()
    root, _ext = os.path.splitext(out_path)
    fig_obj.savefig(out_path, dpi=dpi, **kwargs)
    fig_obj.savefig(f"{root}.svg", format="svg", **kwargs)


def _is_100hz_feature(col: str) -> bool:
    s = str(col).lower().replace(" ", "")
    return "100hz" in s and "1000hz" not in s


def _feature_suffix(col: str, disp_name: Optional[str] = None) -> str:
    """Build a unique feature suffix so frequencies do not overwrite each other."""
    label = disp_name or get_display_name(col)
    freq = None
    s = str(col).lower().replace(" ", "")
    for token, value in [
        ("1000hz", "1000Hz"),
        ("100hz", "100Hz"),
        ("10hz", "10Hz"),
    ]:
        if token in s:
            freq = value
            break
    if freq:
        label = f"{label}_{freq}"
    return _safe_filename(label.replace("|", "").replace("/", "_").replace("\\", "_"))


def _file_plot_dir(group_out_dir: str, file_name: str) -> str:
    """Return/create the per-file directory used for multi-plot outputs.
    使用较短截断（32 字符）避免 Windows MAX_PATH 超限。"""
    file_dir = os.path.join(group_out_dir, _safe_filename(file_name, max_len=32))
    os.makedirs(file_dir, exist_ok=True)
    return file_dir


def _is_milliohm_unit(unit: Optional[str]) -> bool:
    if not unit:
        return False
    return str(unit).lower().replace(" ", "") in {"mω", "mΩ".lower(), "mohm", "mohms", "m惟"}


def _compute_regression_metrics(x_val: np.ndarray, y_val: np.ndarray) -> Dict[str, float]:
    """Metrics for reconstruction accuracy and y_pred = slope * y_true + intercept."""
    x = np.asarray(x_val, dtype=np.float64).reshape(-1)
    y = np.asarray(y_val, dtype=np.float64).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) == 0:
        return {
            "n": 0, "mae": np.nan, "rmse": np.nan, "bias": np.nan,
            "slope": np.nan, "intercept": np.nan, "r2_linear": np.nan,
            "r2_identity": np.nan,
        }
    err = y - x
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    slope = np.nan
    intercept = np.nan
    r2_linear = np.nan
    if len(x) > 1 and np.nanstd(x) > 1e-12:
        if LinearRegression is not None and r2_score is not None:
            reg = LinearRegression().fit(x.reshape(-1, 1), y)
            slope = float(reg.coef_[0])
            intercept = float(reg.intercept_)
            r2_linear = float(r2_score(y, reg.predict(x.reshape(-1, 1))))
        else:
            slope, intercept = [float(v) for v in np.polyfit(x, y, 1)]
            y_fit = slope * x + intercept
            ss_res = float(np.sum((y - y_fit) ** 2))
            ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
            r2_linear = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-20 else np.nan
    ss_res_id = float(np.sum(err ** 2))
    ss_tot_y = float(np.sum((y - float(np.mean(y))) ** 2))
    r2_identity = float(1.0 - ss_res_id / ss_tot_y) if ss_tot_y > 1e-20 else np.nan
    return {
        "n": int(len(x)),
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "slope": slope,
        "intercept": intercept,
        "r2_linear": r2_linear,
        "r2_identity": r2_identity,
    }


# ========== 评分与训练曲线 ==========

def plot_scores(
    name: str,
    times: np.ndarray,
    errors: np.ndarray,
    tau: float,
    out_dir: str,
) -> None:
    """绘制单文件异常评分时间序列。"""
    if len(errors) == 0:
        print(f"[SKIP] plot_scores: empty errors array for '{name}' (data length < seq_len?)")
        return
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(8, 2.2))
    ax = plt.gca()
    _format_axis(ax)

    abnormal_idx = _consecutive_exceedance_mask(errors, tau, min_consecutive=2)
    abnormal_indices = np.where(abnormal_idx)[0]
    if len(abnormal_indices) > 60:
        step = max(1, len(abnormal_indices) // 60)
        abnormal_indices = abnormal_indices[::step]

    plt.plot(times, errors, label="Anomaly Score", color="tab:blue", linewidth=2, zorder=3)
    if len(abnormal_indices) > 0:
        plt.scatter(
            times[abnormal_indices], errors[abnormal_indices],
            facecolors="#fc3737", edgecolors="#da0606",
            alpha=0.75, marker="^", s=40,
            label="Abnormal State", zorder=2,
        )
    plt.axhline(tau, color="red", linestyle="--", label=f"Threshold (τ={tau:.2f})", zorder=1)

    # 基线参考线（score=1.0 表示正常水平）
    plt.axhline(1.0, color="gray", linestyle=":", alpha=0.5, label="Baseline (=1.0)")

    plt.xlabel("Time (s)")
    plt.ylabel("Monitoring indicator")
    plt.yscale("log")
    plt.legend(loc="upper left", fontsize=8)
    plt.tight_layout()

    safe = _safe_filename(name)
    out_path = os.path.join(out_dir, f"{safe}.png")
    try:
        _save_png_svg(out_path, dpi=150)
    except Exception:
        _save_png_svg(os.path.join(out_dir, f"{safe[:48]}.png"), dpi=150)
    plt.close()

    # ★ 导出数据
    _save_plot_data(
        os.path.join(out_dir, f"{safe}_data.xlsx"),
        time_s=times,
        anomaly_score=errors,
        is_abnormal=abnormal_idx.astype(int),
        threshold_tau=np.full_like(times, tau),
    )
    plot_score_distribution(name, errors, tau, out_dir)


def plot_scores_scatter(
    name: str,
    times: np.ndarray,
    errors: np.ndarray,
    tau: float,
    out_dir: str,
) -> None:
    """绘制单文件异常评分散点图（4.4×3.6，散点替代折线，其余与 plot_scores 一致）。"""
    if len(errors) == 0:
        print(f"[SKIP] plot_scores_scatter: empty errors array for '{name}'")
        return
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(4.4, 3.6))
    ax = plt.gca()
    _format_axis(ax)

    abnormal_idx = _consecutive_exceedance_mask(errors, tau, min_consecutive=2)
    abnormal_indices = np.where(abnormal_idx)[0]
    if len(abnormal_indices) > 60:
        step = max(1, len(abnormal_indices) // 60)
        abnormal_indices = abnormal_indices[::step]

    # 正常点（蓝色散点）
    normal_mask = ~abnormal_idx
    if normal_mask.any():
        plt.scatter(
            times[normal_mask], errors[normal_mask],
            facecolors="tab:blue", edgecolors="none",
            alpha=0.6, s=16, label="Normal", zorder=3,
        )
    # 异常点（高出阈值，红色散点）
    if abnormal_idx.any():
        plt.scatter(
            times[abnormal_idx], errors[abnormal_idx],
            facecolors="#fc3737", edgecolors="none",
            alpha=0.6, s=16, label="Abnormal", zorder=3,
        )
    plt.axhline(tau, color="red", linestyle="--", label=f"Threshold (τ={tau:.2f})", zorder=1)
    plt.axhline(1.0, color="gray", linestyle=":", alpha=0.5, label="Baseline (=1.0)")

    plt.xlabel("Time (s)")
    plt.ylabel("Monitoring indicator")
    plt.yscale("log")
    plt.legend(loc="upper left", fontsize=8)
    plt.tight_layout()

    safe = _safe_filename(name)
    out_path = os.path.join(out_dir, f"{safe}_scatter.png")
    try:
        _save_png_svg(out_path, dpi=150)
    except Exception:
        _save_png_svg(os.path.join(out_dir, f"{safe[:48]}_scatter.png"), dpi=150)
    plt.close()

    # ★ 导出数据
    _save_plot_data(
        os.path.join(out_dir, f"{safe}_scatter_data.xlsx"),
        time_s=times,
        anomaly_score=errors,
        is_abnormal=abnormal_idx.astype(int),
        threshold_tau=np.full_like(times, tau),
    )


def plot_score_distribution(
    name: str,
    scores: np.ndarray,
    tau: float,
    out_dir: str,
    bins: int = 20,
) -> None:
    """绘制评分频次分布，并标出阈值右侧的问题片段区域。"""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    scores = scores[np.isfinite(scores)]
    if len(scores) == 0:
        print(f"[SKIP] plot_score_distribution: no finite scores for '{name}'")
        return
    os.makedirs(out_dir, exist_ok=True)

    tau_val = float(tau) if np.isfinite(tau) else np.nan
    data_min = float(np.min(scores))
    data_max = float(np.max(scores))
    if np.isfinite(tau_val):
        data_max = max(data_max, tau_val)
        data_min = min(data_min, tau_val)
    if data_max <= data_min:
        pad = max(abs(data_max) * 0.1, 1e-6)
        data_min -= pad
        data_max += pad
    pad = 0.06 * (data_max - data_min)
    x_min = data_min - pad
    x_max = data_max + pad

    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    _format_axis(ax)

    counts, edges, _ = ax.hist(
        scores,
        bins=bins,
        color="#6BAED6",
        edgecolor="#1F78B4",
        linewidth=0.9,
        alpha=0.82,
        zorder=2,
    )

    if gaussian_kde is not None and len(scores) >= 3 and np.nanstd(scores) > 1e-12:
        try:
            x_grid = np.linspace(x_min, x_max, 400)
            kde = gaussian_kde(scores)
            bin_width = float(np.mean(np.diff(edges))) if len(edges) > 1 else 1.0
            y_grid = kde(x_grid) * len(scores) * bin_width
            ax.plot(x_grid, y_grid, color="#F05A28", linewidth=1.4, zorder=3)
        except Exception as e:
            print(f"  [WARN] KDE curve failed for {name}: {e}")
    else:
        print(f"  [INFO] KDE skipped for {name}: "
              f"gaussian_kde={gaussian_kde is not None}, "
              f"n={len(scores)}, std={np.nanstd(scores):.6g}")

    if np.isfinite(tau_val):
        ax.axvspan(tau_val, x_max, color="#BDBDBD", alpha=0.45, zorder=0)
        ax.axvline(tau_val, color="#333333", linestyle="--", linewidth=1.5, zorder=4)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Score", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    fig.tight_layout()

    safe = _safe_filename(name)
    out_path = os.path.join(out_dir, f"{safe}_score_distribution.png")
    try:
        _save_png_svg(out_path, dpi=200, fig=fig)
    except Exception:
        _save_png_svg(os.path.join(out_dir, f"{safe[:48]}_score_distribution.png"), dpi=200, fig=fig)
    plt.close(fig)

    # ★ 导出数据
    _save_plot_data(
        os.path.join(out_dir, f"{safe}_score_distribution_data.xlsx"),
        score=scores,
        threshold_tau=np.array([tau_val]),
    )


def plot_training(history: Dict[str, List[float]], out_path: str) -> None:
    """绘制训练曲线概览。"""
    if not history or len(history.get("loss", [])) == 0:
        print(f"[SKIP] plot_training: empty history (path={out_path})")
        return
    plt.figure(figsize=(7, 3.4))
    ax = plt.gca()
    _format_axis(ax)
    plt.plot(history.get("recon", []), label="Train_recon", linestyle="--")
    plt.plot(history.get("kld", []), label="Train_kld", linestyle=":")
    plt.plot(history.get("loss", []), label="Train_loss", color="blue")
    if history.get("val_loss"):
        plt.plot(history.get("val_loss", []), label="Val_loss", color="orange")
    if len(history.get("beta", [])) == len(history.get("loss", [])):
        plt.plot(history.get("beta", []), label="Beta", color="green", linestyle="-")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    _save_png_svg(out_path, dpi=150)
    plt.close()

    # ★ 导出训练历史数据
    _history_to_xlsx(history, out_path.replace(".png", "_data.xlsx"))


def _plot_train_val_convergence(
    history: Dict[str, List[float]],
    train_key: str,
    val_key: str,
    out_path: str,
    ylabel: str,
    train_label: str,
    val_label: str,
) -> None:
    """Draw one train/val convergence figure in the paper-style format."""
    train_vals = history.get(train_key, []) if history else []
    val_vals = history.get(val_key, []) if history else []
    if not train_vals:
        print(f"[SKIP] _plot_train_val_convergence: no '{train_key}' data (path={out_path})")
        return
    epochs_train = np.arange(len(train_vals))
    epochs_val = np.arange(len(val_vals))
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    _format_axis(ax)
    ax.plot(epochs_train, train_vals, label=train_label, color="#0D3B66",
            linewidth=3.0, solid_capstyle="round")
    if val_vals:
        ax.plot(epochs_val, val_vals, label=val_label, color="#4A90E2",
                linewidth=3.0, solid_capstyle="round")
    ax.set_xlabel("Epoch", fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.tick_params(axis="both", labelsize=14, length=5, width=1.2)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.legend(loc="upper right", frameon=False, fontsize=14, handlelength=2.8)
    fig.tight_layout()
    _save_png_svg(out_path, dpi=150, fig=fig)
    plt.close(fig)

    # ★ 导出收敛数据
    _save_plot_data(
        out_path.replace(".png", "_data.xlsx"),
        epoch=np.arange(1, max(len(train_vals), len(val_vals)) + 1),
        **{train_key: _pad_to(train_vals, max(len(train_vals), len(val_vals)))},
        **{val_key: _pad_to(val_vals, max(len(train_vals), len(val_vals))) if val_vals else None},
    )


def plot_loss_convergence(history: Dict[str, List[float]], out_path: str) -> None:
    """绘制总 Loss 收敛曲线。"""
    _plot_train_val_convergence(
        history, "loss", "val_loss", out_path,
        ylabel="Loss", train_label="Train Loss", val_label="Val Loss",
    )


def plot_kld_convergence(history: Dict[str, List[float]], out_path: str) -> None:
    """绘制 KLD 收敛曲线。"""
    _plot_train_val_convergence(
        history, "kld", "val_kld", out_path,
        ylabel="KLD Loss", train_label="Train KLD", val_label="Val KLD",
    )


def plot_reconstruction_loss_convergence(history: Dict[str, List[float]], out_path: str) -> None:
    """绘制重构损失收敛曲线。"""
    _plot_train_val_convergence(
        history, "recon", "val_recon", out_path,
        ylabel="Reconstruction Loss", train_label="Train Reconstruction",
        val_label="Val Reconstruction",
    )


def plot_confusion(y_true: List[int], y_pred: List[int], out_path: str) -> None:
    """绘制扇形混淆矩阵（TP/FP/FN/TN 四象限 + Precision/Recall/F1）。"""
    if len(y_true) == 0:
        print(f"[SKIP] plot_confusion: empty y_true (path={out_path})")
        return
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    # ---- 百分比（按实际类别行归一化）----
    # 行归一化使图中 Fault 行的 TP/FN 百分比与 Recall 保持一致。
    normal_total = tn + fp
    fault_total = fn + tp
    tn_pct = tn / normal_total * 100 if normal_total != 0 else 0
    fp_pct = fp / normal_total * 100 if normal_total != 0 else 0
    fn_pct = fn / fault_total * 100 if fault_total != 0 else 0
    tp_pct = tp / fault_total * 100 if fault_total != 0 else 0
    percentages = {"TP": tp_pct, "FP": fp_pct, "FN": fn_pct, "TN": tn_pct}

    # ---- 扇形半径 ----
    max_r = 0.28
    max_pct = max(percentages.values()) if max(percentages.values()) > 0 else 1
    radii = {k: max_r * np.sqrt(v / max_pct) for k, v in percentages.items()}

    # ---- 色图 ----
    cmap = colormaps["inferno"]
    norm_pct = {k: v / 100 for k, v in percentages.items()}

    # ---- 绘图 ----
    fig = plt.figure(figsize=(5.5, 5.5))
    ax = fig.add_subplot(111)
    cx, cy = 0.5, 0.5

    # 扇形 —— 左上=TN, 右上=FP, 左下=FN, 右下=TP
    angles = {"TN": (90, 180), "FP": (0, 90), "FN": (180, 270), "TP": (270, 360)}
    for key, (t1, t2) in angles.items():
        wedge = Wedge(center=(cx, cy), r=radii[key], theta1=t1, theta2=t2,
                      facecolor=cmap(norm_pct[key]), edgecolor="white", lw=1.2)
        ax.add_patch(wedge)

    # 象限边界
    ax.plot([0.5 - max_r, 0.5 + max_r], [0.5, 0.5], color="black", lw=1.3)
    ax.plot([0.5, 0.5], [0.5 - max_r, 0.5 + max_r], color="black", lw=1.3)
    ax.add_patch(patches.Rectangle((0.5 - max_r, 0.5 - max_r), 2 * max_r, 2 * max_r,
                                   fill=False, edgecolor="black", lw=1.3))

    # 各象限计数
    counts = {"TP": tp, "FP": fp, "FN": fn, "TN": tn}

    # TP/FP/FN/TN 标签 —— 位置与象限对应：左上TN, 右上FP, 左下FN, 右下TP
    lbl_pos = {
        "TN": (0.5 - max_r * 0.35, 0.5 + max_r * 0.35),
        "FP": (0.5 + max_r * 0.35, 0.5 + max_r * 0.35),
        "FN": (0.5 - max_r * 0.35, 0.5 - max_r * 0.35),
        "TP": (0.5 + max_r * 0.35, 0.5 - max_r * 0.35),
    }
    for k, (x, y) in lbl_pos.items():
        ax.text(x, y, k, ha="center", va="center", fontsize=11, color="black", fontweight="bold")

    # 百分比 + 计数标签 —— 位置与象限对应：左上TN, 右上FP, 左下FN, 右下TP
    pct_pos = {
        "TN": (0.5 - max_r * 0.35, 0.5 + max_r * 0.72),
        "FP": (0.5 + max_r * 0.35, 0.5 + max_r * 0.72),
        "FN": (0.5 - max_r * 0.35, 0.5 - max_r * 0.72),
        "TP": (0.5 + max_r * 0.35, 0.5 - max_r * 0.72),
    }
    for k, (x, y) in pct_pos.items():
        text = f"{percentages[k]:.1f}%\n({counts[k]})"
        ax.text(x, y, text, ha="center", va="center", fontsize=9, color="black")

    # ---- 轴标签（灰底框）----
    lw = 1.2
    fs = 9
    label_w = max_r * 0.22
    label_h = max_r * 0.22

    # 左侧 Actual Normal
    ax.add_patch(patches.Rectangle((0.5 - max_r - label_w, 0.5), label_w, max_r,
                                   facecolor="#F2F2F2", edgecolor="black", linewidth=lw))
    ax.text(0.5 - max_r - label_w / 2, 0.5 + max_r / 2, "Normal",
            rotation=90, ha="center", va="center", fontsize=fs, weight="bold")
    # 左侧 Actual Fault
    ax.add_patch(patches.Rectangle((0.5 - max_r - label_w, 0.5 - max_r), label_w, max_r,
                                   facecolor="#F2F2F2", edgecolor="black", linewidth=lw))
    ax.text(0.5 - max_r - label_w / 2, 0.5 - max_r / 2, "Fault",
            rotation=90, ha="center", va="center", fontsize=fs, weight="bold")
    # 顶部 Predicted Normal
    ax.add_patch(patches.Rectangle((0.5 - max_r, 0.5 + max_r), max_r, label_h,
                                   facecolor="#F2F2F2", edgecolor="black", linewidth=lw))
    ax.text(0.5 - max_r / 2, 0.5 + max_r + label_h / 2, "Normal",
            ha="center", va="center", fontsize=fs, weight="bold")
    # 顶部 Predicted Fault
    ax.add_patch(patches.Rectangle((0.5, 0.5 + max_r), max_r, label_h,
                                   facecolor="#F2F2F2", edgecolor="black", linewidth=lw))
    ax.text(0.5 + max_r / 2, 0.5 + max_r + label_h / 2, "Fault",
            ha="center", va="center", fontsize=fs, weight="bold")
    # 总体标题
    ax.text(0.5, 0.5 + max_r + label_h * 1.7, "Predicted Class",
            ha="center", va="center", fontsize=fs, fontweight="bold")
    ax.text(0.5 - max_r - label_w * 1.7, 0.5, "Actual Class",
            ha="center", va="center", rotation=90, fontsize=fs, fontweight="bold")

    # ---- 底部指标 ----
    precision = tp / (tp + fp) if (tp + fp) != 0 else 0
    recall = tp / (tp + fn) if (tp + fn) != 0 else 0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) != 0 else 0

    row_h = max_r * 0.18
    y_bottom = 0.5 - max_r
    y_r1_top = y_bottom
    y_r1_ctr = y_r1_top - row_h / 2
    y_r2_top = y_r1_top - row_h
    y_r2_ctr = y_r2_top - row_h / 2
    x_left = 0.5 - max_r

    # Precision（字体缩小以适配灰框）
    ax.add_patch(patches.Rectangle((x_left, y_r1_top - row_h), max_r, row_h,
                                   facecolor="#F2F2F2", edgecolor="black", linewidth=lw))
    ax.text(x_left + max_r / 2, y_r1_ctr, f"Precision={precision*100:.1f}%",
            ha="center", va="center", fontsize=6.5, weight="bold")
    # Recall（字体缩小以适配灰框）
    ax.add_patch(patches.Rectangle((0.5, y_r1_top - row_h), max_r, row_h,
                                   facecolor="#F2F2F2", edgecolor="black", linewidth=lw))
    ax.text(0.5 + max_r / 2, y_r1_ctr, f"Recall={recall*100:.1f}%",
            ha="center", va="center", fontsize=6.5, weight="bold")
    # F1
    ax.add_patch(patches.Rectangle((x_left, y_r2_top - row_h), 2 * max_r, row_h,
                                   facecolor="#F2F2F2", edgecolor="black", linewidth=lw))
    ax.text(0.5, y_r2_ctr, f"F1-Score={f1*100:.1f}%",
            ha="center", va="center", fontsize=fs, weight="bold")
    ax.text(0.5, y_r2_ctr - row_h * 0.95, "Positive class: Fault",
            ha="center", va="center", fontsize=fs - 1, weight="bold")

    # ---- 色条 ----
    norm = Normalize(vmin=0, vmax=100)
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    ax.set_xlim(0.5 - max_r * 2.1, 0.5 + max_r * 1.4)
    ax.set_ylim(0.5 - max_r * 2.1, 0.5 + max_r * 2.2)
    ax.set_aspect("equal")
    ax.axis("off")

    # 计算四象限在 figure 坐标系中的精确位置
    ax_bbox = ax.get_position()
    x_lim = ax.get_xlim()
    y_lim = ax.get_ylim()
    sq_x1 = (0.5 + max_r - x_lim[0]) / (x_lim[1] - x_lim[0])
    sq_y0 = (0.5 - max_r - y_lim[0]) / (y_lim[1] - y_lim[0])
    sq_y1 = (0.5 + max_r - y_lim[0]) / (y_lim[1] - y_lim[0])
    cbar_x = ax_bbox.x0 + sq_x1 * ax_bbox.width + 0.002
    cbar_y = ax_bbox.y0 + sq_y0 * ax_bbox.height
    cbar_w = 0.02
    cbar_h = (sq_y1 - sq_y0) * ax_bbox.height
    cax = fig.add_axes([cbar_x, cbar_y, cbar_w, cbar_h])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Percentage (%)", rotation=270, labelpad=6, fontsize=9, weight="bold")
    ticks = [0, 20, 40, 60, 80, 100]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t}%" for t in ticks])
    cbar.ax.tick_params(labelsize=9, width=0.8, length=0.5, color="black")
    cbar.outline.set_linewidth(0.8)
    for label in cbar.ax.get_yticklabels():
        label.set_weight("bold")
    _save_png_svg(out_path, dpi=200, bbox_inches="tight", pad_inches=0.1)
    plt.close()

    # ★ 导出混淆矩阵数据
    _save_plot_data(
        out_path.replace(".png", "_data.xlsx"),
        y_true=y_true, y_pred=y_pred,
    )


def plot_roc(scores: List[float], y_true: List[int], out_path: str) -> None:
    """绘制 ROC 曲线。"""
    if len(scores) == 0:
        print(f"[SKIP] ROC not generated: empty scores list (path={out_path})")
        return
    unique_labels = set(int(y) for y in y_true)
    if len(unique_labels) < 2:
        print(f"[SKIP] ROC not generated: single-class labels ({unique_labels}), "
              f"need both positive and negative samples (path={out_path})")
        return
    try:
        from sklearn.metrics import roc_curve, auc
    except Exception as e:
        print(f"[SKIP] ROC not generated: sklearn not available ({e}) (path={out_path})")
        return

    fpr, tpr, thresholds = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)

    # ★ 找到最接近当前 tau 的阈值对应的 (FPR, TPR) 操作点
    #    混淆矩阵展示的就是这一个点，而非整条 ROC 曲线
    tau_marker_idx = 0
    if len(thresholds) > 1:
        scores_arr = np.asarray(scores)
        median_score = np.median(scores_arr) if len(scores_arr) > 0 else 0.0
        tau_marker_idx = int(np.argmin(np.abs(thresholds - median_score)))

    plt.figure(figsize=(4, 4))
    ax = plt.gca()
    _format_axis(ax)
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    # ★ 标出中位分数对应的操作点（混淆矩阵大致对应此点附近）
    if 0 <= tau_marker_idx < len(fpr):
        plt.scatter(fpr[tau_marker_idx], tpr[tau_marker_idx],
                    color="red", s=60, zorder=5,
                    label=f"Median-score point\n(FPR={fpr[tau_marker_idx]:.3f}, TPR={tpr[tau_marker_idx]:.3f})")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.legend(fontsize=8)
    plt.tight_layout()
    _save_png_svg(out_path, dpi=150)
    plt.close()

    # ★ 导出 ROC 数据
    _save_plot_data(
        out_path.replace(".png", "_data.xlsx"),
        fpr=fpr, tpr=tpr, auc_roc=np.array([roc_auc]),
    )


def plot_feature_contrib(
    name: str,
    times: np.ndarray,
    per_feature: np.ndarray,
    feature_names: List[str],
    out_dir: str,
    top_k: int = 6,
    ylabel: str = "Feature contribution",
) -> None:
    """绘制 Top-k 特征的异常贡献时序图。

    Args:
        ylabel: Y 轴标签。基线归一化用 "Feature Anomaly Ratio"，
                原始 MSE 用 "Feature_MSE (normalized)"。
    """
    if per_feature.size == 0:
        print(f"[SKIP] plot_feature_contrib: empty per_feature array for '{name}'")
        return
    os.makedirs(out_dir, exist_ok=True)
    mean_contrib = per_feature.mean(axis=0)
    idx = np.argsort(mean_contrib)[-top_k:][::-1]

    plt.figure(figsize=(8, 2))
    ax = plt.gca()
    _format_axis(ax)

    # 基线参考线（1.0 = 正常水平）
    plt.axhline(1.0, color="gray", linestyle=":", alpha=0.4, linewidth=0.8)

    seen_labels: set = set()
    for i in idx:
        raw_name = feature_names[i] if i < len(feature_names) else f"Feat_{i}"
        label = t_label(raw_name)
        if label in seen_labels:
            continue
        seen_labels.add(label)
        plt.plot(times, per_feature[:, i], label=label)
    plt.xlabel("Time (s)")
    plt.ylabel(ylabel)
    plt.yscale("log")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()

    safe = _safe_filename(name)
    out_path = os.path.join(out_dir, f"{safe}_contrib.png")
    try:
        _save_png_svg(out_path, dpi=150)
    except Exception:
        _save_png_svg(os.path.join(out_dir, f"{safe[:48]}_contrib.png"), dpi=150)
    plt.close()

    # ★ 导出特征贡献数据
    contrib_cols = {"time_s": times}
    for i in range(per_feature.shape[1]):
        cn = feature_names[i] if i < len(feature_names) else f"feat_{i}"
        contrib_cols[_safe_filename(cn)] = per_feature[:, i]
    _save_plot_data(
        os.path.join(out_dir, f"{safe}_contrib_data.xlsx"),
        **contrib_cols,
    )


# ========== 合并搁置段工具 ==========

_RESTING_SUFFIX = "【搁置段】"


def _exclude_resting_filedata(files: List[FileData]) -> List[FileData]:
    """排除搁置段 FileData，仅保留动态段用于可视化绘图。

    搁置段仅参与模型训练，不在拟合精度图、ECM 拟合图、
    重构曲线等可视化中出现，避免常值数据稀释动态段的评估结果。
    """
    if not files:
        return []
    return [f for f in files if _RESTING_SUFFIX not in (f.name or "")]


# ========== 拟合精度图 ==========

def generate_fitting_accuracy_plots(
    model,
    device: torch.device,
    args,
    train_data: List[FileData],
    val_normal_data: List[FileData],
    val_fault_data: List[FileData],
    test_normal_data: List[FileData],
    test_fault_data: List[FileData],
    out_dir: str,
) -> None:
    """为每个文件的每个特征生成拟合精度密度散点图。"""
    print("Generating fitting-accuracy density plots for EACH file...")

    fitting_plot_base_dir = os.path.join(out_dir, "plots", "fitting_accuracy_density")
    os.makedirs(fitting_plot_base_dir, exist_ok=True)
    metric_rows: List[Dict[str, object]] = []

    dataset_groups = [
        ("train_normal", train_data),
        ("valid_normal", val_normal_data),
        ("valid_fault", val_fault_data),
        ("test_normal", test_normal_data),
        ("fault", test_fault_data),
    ]

    for group_name, group_files in dataset_groups:
        if not group_files:
            continue

        # ★ 排除搁置段，仅用动态段绘图
        group_files = _exclude_resting_filedata(group_files)

        group_out_dir = os.path.join(fitting_plot_base_dir, group_name)
        os.makedirs(group_out_dir, exist_ok=True)

        for f in group_files:
            t_true, p_pred = extract_true_pred_for_model(
                model, [f], args.seq_len, args.stride, device,
                denormalize=True,
            )
            if len(t_true) == 0:
                print(f"  [SKIP] fitting_accuracy: extract_true_pred_for_model returned empty for '{f.name}' (x0 len={len(f.x0)}, seq_len={args.seq_len})")
                continue

            cols = f.x0_cols if f.x0_cols else f.x1_cols
            sample_size = min(8000, len(t_true))
            indices = np.random.choice(len(t_true), sample_size, replace=False)
            file_out_dir = _file_plot_dir(group_out_dir, f.name)

            for idx, feature_name in enumerate(cols):
                if infer_feature_kind(feature_name) == "rez" and not _is_100hz_feature(feature_name):
                    continue
                disp_name = get_display_name(feature_name)
                unit = get_display_unit(disp_name)
                axis_name = f"{disp_name} ({unit})" if unit else disp_name
                feature_label = _feature_suffix(feature_name, disp_name)

                print(f"  > [{group_name}] 正在绘制 {f.name} - {feature_label} 特征的拟合精度图...")
                fig, ax = plt.subplots(1, 1, figsize=(6.8, 6.2))
                _format_axis(ax)

                x_val = t_true[indices, idx].copy()
                y_val = p_pred[indices, idx].copy()
                if _is_milliohm_unit(unit):
                    x_val = x_val * 1000.0
                    y_val = y_val * 1000.0

                z = indices.copy()
                sort_idx = z.argsort()
                x_val, y_val, z = x_val[sort_idx], y_val[sort_idx], z[sort_idx]
                scatter = ax.scatter(x_val, y_val, c=z, s=8, cmap="Spectral_r", alpha=0.8)

                metrics = _compute_regression_metrics(x_val, y_val)
                metric_rows.append({
                    "group": group_name,
                    "file": f.name,
                    "feature": str(feature_name),
                    "display_feature": feature_label,
                    "unit": unit or "",
                    **metrics,
                })

                if len(x_val) > 2 and np.isfinite(metrics["slope"]) and np.isfinite(metrics["intercept"]):
                    x_line = np.linspace(min(x_val), max(x_val), 100)
                    y_line = metrics["slope"] * x_line + metrics["intercept"]
                    ax.plot(
                        [min(x_val), max(x_val)], [min(x_val), max(x_val)],
                        "k--", lw=2, alpha=0.6, label="y=x (Ideal Fit)",
                    )
                    ax.plot(
                        x_line, y_line, color="red", ls="-", lw=2,
                        label=f"Fit: y={metrics['slope']:.3f}x+{metrics['intercept']:.3g}",
                    )
                else:
                    ax.plot(
                        [min(x_val), max(x_val)], [min(x_val), max(x_val)],
                        "k--", lw=2, alpha=0.6, label="y=x (Ideal Fit)",
                    )

                text_fs = 11
                metric_text = (
                    f"$R^2$={metrics['r2_linear']:.3f}\n"
                    f"RMSE={metrics['rmse']:.3g}"
                )
                ax.text(
                    0.04, 0.96, metric_text, transform=ax.transAxes,
                    ha="left", va="top", fontsize=text_fs, color="#C00020",
                )

                ax.set_xlabel(f"True {axis_name}", fontsize=12)
                ax.set_ylabel(f"Predicted {axis_name}", fontsize=12)
                ax.legend(loc="lower right", fontsize=text_fs, frameon=False)

                residuals = y_val - x_val

                # 边缘分布
                if make_axes_locatable is not None:
                    divider = make_axes_locatable(ax)
                    ax_resid = divider.append_axes("bottom", size=1.0, pad=0.28, sharex=ax)
                    ax_histx = divider.append_axes("top", size=1.0, pad=0.1, sharex=ax)
                    ax_histy = divider.append_axes("right", size=1.0, pad=0.1, sharey=ax)

                    ax_resid.scatter(
                        x_val, residuals, c=z, s=8, cmap="Spectral_r", alpha=0.8,
                    )
                    ax_resid.axhline(0, color="black", lw=1.2, alpha=0.8)
                    _format_axis(ax_resid)
                    ax_resid.set_xlabel(f"True {axis_name}", fontsize=12)
                    ax_resid.set_ylabel(
                        f"Residual ({unit})" if unit else "Residual",
                        fontsize=11,
                    )
                    ax_resid.text(
                        0.58, 0.90, f"MAE = {metrics['mae']:.3g}",
                        transform=ax_resid.transAxes,
                        ha="left", va="top", fontsize=text_fs, color="black",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=2),
                    )
                    if len(residuals) > 0:
                        res_abs = np.nanpercentile(np.abs(residuals), 98)
                        if np.isfinite(res_abs) and res_abs > 0:
                            ax_resid.set_ylim(-res_abs * 1.15, res_abs * 1.15)
                    ax.tick_params(axis="x", labelbottom=False)
                    ax.set_xlabel("")

                    ax_histx.hist(
                        x_val, bins=40, density=True, alpha=0.45,
                        color="#5684A6", edgecolor="#2B4A6F", linewidth=1.2,
                    )
                    try:
                        if len(x_val) > 20 and gaussian_kde is not None:
                            kde_x = gaussian_kde(x_val)
                            x_eval = np.linspace(x_val.min(), x_val.max(), 200)
                            ax_histx.plot(x_eval, kde_x(x_eval), color="#2B4A6F", lw=2)
                    except Exception:
                        pass

                    ax_histy.hist(
                        y_val, bins=40, density=True, orientation="horizontal",
                        alpha=0.45, color="#E87D7D", edgecolor="#8C1E1E", linewidth=1.2,
                    )
                    try:
                        if len(y_val) > 20 and gaussian_kde is not None:
                            kde_y = gaussian_kde(y_val)
                            y_eval = np.linspace(y_val.min(), y_val.max(), 200)
                            ax_histy.plot(kde_y(y_eval), y_eval, color="#8C1E1E", lw=2)
                    except Exception:
                        pass

                    for spine in ax_histx.spines.values():
                        spine.set_visible(False)
                    for spine in ax_histy.spines.values():
                        spine.set_visible(False)
                    ax_histx.xaxis.set_tick_params(labelbottom=False, bottom=False)
                    ax_histy.yaxis.set_tick_params(labelleft=False, left=False)
                    ax_histx.set_yticks([])
                    ax_histy.set_xticks([])

                    cax = divider.append_axes("right", size="5%", pad=0.1)
                    cbar = fig.colorbar(scatter, cax=cax)
                    cbar.set_label("Temporal Progression", fontsize=10)
                    cbar.set_ticks([0, len(t_true)])
                    cbar.set_ticklabels(["Early", "Late"])

                plt.tight_layout()
                _save_png_svg(
                    os.path.join(file_out_dir, f"fitting_accuracy_{feature_label}.png"),
                    dpi=300,
                    fig=fig,
                )
                plt.close()

                # ★ 导出拟合精度散点源数据
                _save_plot_data(
                    os.path.join(file_out_dir, f"fitting_accuracy_{feature_label}_data.xlsx"),
                    true=x_val, predicted=y_val, time_order=z,
                    r2_linear=np.array([metrics["r2_linear"]]),
                    rmse=np.array([metrics["rmse"]]),
                    mae=np.array([metrics["mae"]]),
                )

            # 全特征融合拟合图
            if getattr(args, "plot_fused_all_features", False) and t_true.ndim == 2 and t_true.shape[1] > 1:
                fused_true = np.mean(t_true, axis=1)
                fused_pred = np.mean(p_pred, axis=1)
                print(f"  > [{group_name}] 正在绘制 {f.name} - all features 融合拟合图...")
                fig, ax = plt.subplots(1, 1, figsize=(6, 5))
                _format_axis(ax)
                z_arr = np.arange(len(fused_true))
                sort_idx = z_arr.argsort()
                fused_true, fused_pred, z_arr = (
                    fused_true[sort_idx], fused_pred[sort_idx], z_arr[sort_idx]
                )
                scatter = ax.scatter(
                    fused_true, fused_pred, c=z_arr, s=8, cmap="Spectral_r", alpha=0.8,
                )
                if len(fused_true) > 2 and LinearRegression is not None and r2_score is not None:
                    reg_x = fused_true.reshape(-1, 1)
                    reg = LinearRegression().fit(reg_x, fused_pred)
                    r2_fit = r2_score(fused_pred, reg.predict(reg_x))
                    x_line = np.linspace(min(fused_true), max(fused_true), 100)
                    y_line = reg.predict(x_line.reshape(-1, 1))
                    ax.plot(
                        [min(fused_true), max(fused_true)], [min(fused_true), max(fused_true)],
                        "k--", lw=2, alpha=0.6, label="y=x (Ideal Fit)",
                    )
                    ax.plot(
                        x_line, y_line, color="red", ls="-", lw=2,
                        label=f"Fit: y={reg.coef_[0]:.2f}x+{reg.intercept_:.2f}\n$R^2$={r2_fit:.3f}",
                    )
                ax.set_xlabel("True fused response", fontsize=12)
                ax.set_ylabel("Predicted fused response", fontsize=12)
                ax.legend(loc="lower right", fontsize=11, frameon=False)
                plt.tight_layout()
                _save_png_svg(
                    os.path.join(file_out_dir, "fitting_accuracy_all_features.png"),
                    dpi=300,
                    fig=fig,
                )
                plt.close()

    if metric_rows:
        metrics_path = os.path.join(fitting_plot_base_dir, "fitting_accuracy_metrics.csv")
        pd.DataFrame(metric_rows).to_csv(metrics_path, index=False, encoding="utf-8-sig")
        print(f"Fitting accuracy metrics saved: {metrics_path}")


# ========== t-SNE ==========

def _reduce_2d(x: np.ndarray) -> np.ndarray:
    """使用 t-SNE 将高维数据降维到 2D。"""
    if x.shape[0] < 2:
        return np.zeros((x.shape[0], 2))
    if TSNE is None:
        raise RuntimeError(
            "TSNE is required for embedding visualization. "
            "Please install scikit-learn and ensure sklearn.manifold.TSNE is available."
        )
    if StandardScaler is not None:
        x = StandardScaler().fit_transform(x)
    # ★ 修复 OpenBLAS 线程冲突：强制单线程避免与 numpy 多线程死锁
    import os as _os
    _old_omp = _os.environ.get("OMP_NUM_THREADS", None)
    _old_openblas = _os.environ.get("OPENBLAS_NUM_THREADS", None)
    _os.environ["OMP_NUM_THREADS"] = "1"
    _os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        result = TSNE(
            n_components=2,
            perplexity=min(30, max(5, x.shape[0] // 5)),
            init="pca",
            random_state=0,
            n_jobs=1,
        ).fit_transform(x)
    finally:
        if _old_omp is not None:
            _os.environ["OMP_NUM_THREADS"] = _old_omp
        else:
            _os.environ.pop("OMP_NUM_THREADS", None)
        if _old_openblas is not None:
            _os.environ["OPENBLAS_NUM_THREADS"] = _old_openblas
        else:
            _os.environ.pop("OPENBLAS_NUM_THREADS", None)
    return result


def compute_tsne_features_for_all(
    model,
    data_files: List[FileData],
    seq_len: int,
    stride: int,
    device: torch.device,
    tau: float,
    causal_score_smoothing: bool = True,
    baseline: Optional[Dict[str, np.ndarray]] = None,
    score_mode: str = "level",
    max_samples: int = 0,
    min_consecutive: int = 5,
) -> Optional[Dict]:
    """为所有数据文件计算 t-SNE 嵌入特征。

    DynamicMCAE 预测 x0_hat（响应重构），使用反归一化后的物理空间：
    - obs_history / pred_history: x0 / x0_hat（反归一化后的物理值）
    - xs_in: 拼接 [x1, x0]（反归一化后的输入 + 响应）
    - xs_out: 残差 x0_hat - x0（反归一化空间）
    - feature_cols: x0_cols（响应列）

    Args:
        baseline: 由 compute_recon_baseline() 返回的字典。
                  若提供，评分 = mean_j(mse_j / baseline_median_j)，即各特征
                  相对于正常水平的异常倍率均值。
    """
    if TSNE is None or not data_files:
        if TSNE is None:
            print("[ERROR] sklearn.manifold.TSNE 未安装！无法生成 t-SNE 图。请安装: pip install scikit-learn")
        if not data_files:
            print("[ERROR] compute_tsne_features_for_all: data_files 为空！")
        return None

    model.eval()
    xs_in = []
    xs_latent = []
    xs_out = []
    scores = []
    file_names = []
    obs_history = []
    pred_history = []

    with torch.no_grad():
        for f in data_files:
            n = len(f.x0)
            for i in range(0, max(0, n - seq_len + 1), stride):
                x0 = torch.from_numpy(f.x0[i : i + seq_len]).float().unsqueeze(0).to(device)
                x1 = torch.from_numpy(f.x1[i : i + seq_len]).float().unsqueeze(0).to(device)
                x0_hat, mu, _ = model(x0, x1)

                x0_np = x0.squeeze(0).cpu().numpy()
                x1_np = x1.squeeze(0).cpu().numpy()
                x0_hat_np = x0_hat.squeeze(0).cpu().numpy()
                mu_np = mu.squeeze(0).cpu().numpy()

                # 异常得分必须在反归一化之前计算，与 tau 阈值保持同一空间
                # 与 score_file() 保持一致的基线归一化逻辑
                diff = _reconstruction_diff(x0_hat, x0, f.x0_cols, score_mode)
                feat_mse = diff.pow(2).mean(dim=1).squeeze(0).cpu().numpy()  # (x0_dim,)

                has_baseline = baseline is not None and "median" in baseline
                recon_mask = None
                if baseline is not None and "recon_mask" in baseline:
                    recon_mask = baseline["recon_mask"]  # (x0_dim,) float, 1=参与 0=排除

                if has_baseline:
                    feat_ratio = feat_mse / baseline["median"]
                    if recon_mask is not None:
                        active = recon_mask > 0.5
                        score = float(np.mean(feat_ratio[active])) if active.any() else float(np.mean(feat_ratio))
                    else:
                        score = float(np.mean(feat_ratio))
                else:
                    # 向后兼容：z-score 空间 MSE 均值
                    if recon_mask is not None:
                        active = recon_mask > 0.5
                        score = float(np.mean(feat_mse[active])) if active.any() else float(np.mean(feat_mse))
                    else:
                        score = float(np.mean(feat_mse))

                scores.append(score)
                file_names.append(f.name)

                # 反归一化到原始物理单位（仅用于 t-SNE 可视化）
                if getattr(f, "x1_mean", None) is not None and getattr(f, "x1_std", None) is not None:
                    x1_np = x1_np * f.x1_std + f.x1_mean
                if getattr(f, "x0_mean", None) is not None and getattr(f, "x0_std", None) is not None:
                    x0_np = x0_np * f.x0_std + f.x0_mean
                    x0_hat_np = x0_hat_np * f.x0_std + f.x0_mean

                obs_history.append(x0_np)
                pred_history.append(x0_hat_np)

                x_concat = np.concatenate([x1_np, x0_np], axis=-1)
                res_np = (x0_hat_np - x0_np)

                xs_in.append(x_concat)
                xs_latent.append(mu_np)
                xs_out.append(res_np)

    xs_in = np.array(xs_in)
    xs_latent = np.array(xs_latent)
    xs_out = np.array(xs_out)
    scores = np.array(scores)
    file_names = np.array(file_names)

    # 逐文件应用与 score_file 完全一致的窗口平滑
    unique_files = np.unique(file_names)
    scores_smoothed = np.zeros_like(scores)
    for fname in unique_files:
        mask = file_names == fname
        file_scores = scores[mask]
        if len(file_scores) > 5:
            smoothed = (
                pd.Series(file_scores)
                .rolling(window=5, min_periods=1, center=not causal_score_smoothing)
                .mean()
            )
            smoothed = (
                smoothed
                .rolling(window=3, min_periods=1, center=not causal_score_smoothing)
                .median()
                .to_numpy()
            )
            scores_smoothed[mask] = smoothed
        else:
            scores_smoothed[mask] = file_scores

    if tau is None:
        tau = np.percentile(scores_smoothed, 95)
        print(f"t-SNE tau (fallback P95 of all smoothed scores): {tau:.6f}")

    preds = np.zeros_like(scores_smoothed, dtype=int)
    for fname in unique_files:
        mask = file_names == fname
        file_smoothed = scores_smoothed[mask]
        window_mask = _consecutive_exceedance_mask(
            file_smoothed, tau, min_consecutive=min_consecutive
        )
        preds[mask] = window_mask.astype(int)

    if max_samples and max_samples > 0:
        print(
            f"t-SNE full mode: ignoring max_samples={max_samples}; "
            f"using all {len(file_names)} windows."
        )
    else:
        print(f"t-SNE full mode: using all {len(file_names)} windows.")

    xs_in_flat = xs_in.reshape(len(xs_in), -1)
    xs_latent_flat = xs_latent.reshape(len(xs_latent), -1)
    xs_out_flat = xs_out.reshape(len(xs_out), -1)

    if len(xs_in_flat) < 3:
        print(f"[ERROR] t-SNE 样本数不足 (仅有 {len(xs_in_flat)} 个)，无法降维。")
        print(f"  请检查：seq_len={seq_len}, stride={stride}, 数据文件总点数是否足够。")
        return None

    emb_in = _reduce_2d(xs_in_flat)
    emb_latent = _reduce_2d(xs_latent_flat)
    emb_out = _reduce_2d(xs_out_flat)

    return {
        "emb_in": emb_in,
        "emb_latent": emb_latent,
        "emb_out": emb_out,
        "scores": scores_smoothed,
        "preds": preds,
        "file_names": file_names,
        "obs_history": obs_history,
        "pred_history": pred_history,
        "feature_cols": data_files[0].x0_cols,
    }


def plot_tsne_target_profile(
    tsne_res: dict,
    target_ev_name: str,
    out_path: str,
    fault_names: Optional[set] = None,
) -> None:
    """绘制目标文件的 t-SNE 可视化大图（含嵌入、时间序列、误差曲线）。"""
    if not tsne_res:
        print(f"[SKIP] plot_tsne_target_profile: tsne_res is None/empty (target={target_ev_name})")
        return

    emb_in = tsne_res["emb_in"]
    emb_latent = tsne_res["emb_latent"]
    emb_out = tsne_res["emb_out"]
    scores = tsne_res["scores"]
    preds = tsne_res["preds"]
    file_names = tsne_res["file_names"]
    obs_history = tsne_res["obs_history"]
    pred_history = tsne_res["pred_history"]
    feature_cols = tsne_res["feature_cols"]

    is_ev1 = (file_names == target_ev_name)

    # t-SNE colors are based on the warning algorithm decision, not file-level labels.
    pred_normal = preds == 0
    pred_fault = preds == 1
    mask_other_all = ~is_ev1
    mask_other_norm = mask_other_all & pred_normal
    mask_other_abnorm = mask_other_all & pred_fault
    mask_ev1_norm = is_ev1 & pred_normal
    mask_ev1_abnorm = is_ev1 & pred_fault

    ev1_norm_idx = np.where(mask_ev1_norm)[0]
    ev1_abnorm_idx = np.where(mask_ev1_abnorm)[0]

    selected_indices = []
    if len(ev1_norm_idx) > 0:
        med_idx = ev1_norm_idx[np.argsort(np.abs(scores[ev1_norm_idx] - np.median(scores[ev1_norm_idx])))[0]]
        selected_indices.append((med_idx, "^"))
    else:
        selected_indices.append((None, "^"))

    if len(ev1_abnorm_idx) > 0:
        edge_idx = ev1_abnorm_idx[np.argsort(scores[ev1_abnorm_idx])[0]]
        selected_indices.append((edge_idx, "*"))
        max_idx = ev1_abnorm_idx[np.argmax(scores[ev1_abnorm_idx])]
        selected_indices.append((max_idx, "o"))
    else:
        selected_indices.extend([(None, "*"), (None, "o")])

    fig = plt.figure(figsize=(22, 14))
    from matplotlib.gridspec import GridSpec

    gs_top = GridSpec(1, 3, figure=fig, top=0.90, bottom=0.50, left=0.03, right=0.97, wspace=0.10)
    titles = ["(a)", "(b)", "(c)"]
    embs = [emb_in, emb_latent, emb_out]
    axes_top = [fig.add_subplot(gs_top[0, i]) for i in range(3)]

    scatter_size = 4
    for i, (ax, emb, title) in enumerate(zip(axes_top, embs, titles)):
        ax.scatter(
            emb[mask_other_norm, 0], emb[mask_other_norm, 1],
            s=scatter_size, c="#98df8a", alpha=0.6,
            label="Other Profiles, Predicted Normal", edgecolors="none",
        )
        ax.scatter(
            emb[mask_other_abnorm, 0], emb[mask_other_abnorm, 1],
            s=scatter_size, c="#c5b0d5", alpha=0.6,
            label="Other Profiles, Predicted Fault", edgecolors="none",
        )
        ax.scatter(
            emb[mask_ev1_norm, 0], emb[mask_ev1_norm, 1],
            s=scatter_size, c="#1f77b4", alpha=0.8,
            label="Target Test Profile, Predicted Normal", edgecolors="none",
        )
        ax.scatter(
            emb[mask_ev1_abnorm, 0], emb[mask_ev1_abnorm, 1],
            s=scatter_size, c="#d62728", alpha=0.8,
            label="Target Test Profile, Predicted Fault", edgecolors="none",
        )
        for idx, marker in selected_indices:
            if idx is not None:
                ax.scatter(emb[idx, 0], emb[idx, 1], s=100, c="black", marker=marker, zorder=10)
        ax.set_title(title, fontsize=14, loc="left")
        ax.axis("off")

    handles, labels = axes_top[2].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='upper center', ncol=4, fontsize=12,
        bbox_to_anchor=(0.5, 0.95), markerscale=2.0, frameon=False,
    )

    fig.text(0.02, 0.47, "(d)", fontsize=14, ha='left')

    gs_bottom = GridSpec(
        3, 4, figure=fig,
        top=0.45, bottom=0.06, left=0.05, right=0.95,
        wspace=0.25, hspace=0.35,
    )

    v_idx = next(
        (j for j, c in enumerate(feature_cols) if infer_feature_kind(c) == "voltage"), 0
    )
    i_idx = next(
        (j for j, c in enumerate(feature_cols) if infer_feature_kind(c) in ("rez", "phase")),
        min(1, len(feature_cols) - 1),
    )
    p_idx = next(
        (j for j, c in enumerate(feature_cols) if infer_feature_kind(c) == "force"),
        min(2, len(feature_cols) - 1),
    )

    f_indices = [v_idx, i_idx, p_idx]
    f_names = ["Voltage (V)", "Impedance (ohm)", "Expansion force (kg)"]

    err_curves_f1, err_curves_f2, err_curves_f3 = [], [], []

    for col, (idx, marker) in enumerate(selected_indices):
        if idx is None:
            continue

        obs = obs_history[idx]
        pred = pred_history[idx]

        err_f1 = obs[:, f_indices[0]] - pred[:, f_indices[0]]
        err_f2 = obs[:, f_indices[1]] - pred[:, f_indices[1]]
        err_f3 = obs[:, f_indices[2]] - pred[:, f_indices[2]]

        err_curves_f1.append((marker, err_f1))
        err_curves_f2.append((marker, err_f2))
        err_curves_f3.append((marker, err_f3))

        for row, f_id in enumerate(f_indices):
            ax = fig.add_subplot(gs_bottom[row, col])
            ax.plot(obs[:, f_id], '^-', color='#17becf', markersize=3, label='Observed')
            ax.plot(pred[:, f_id], '*-', color='#d62728', markersize=3, label='Predicted')
            if row == 0:
                ax.set_title(f"Marker {marker}", fontsize=12)
                if col == 0:
                    ax.legend(loc="best", fontsize=9)
            ax.set_ylabel(f_names[row], fontsize=10)
            if row == 2:
                ax.set_xlabel("Seconds", fontsize=10)

    for col_idx, (err_curves, y_label) in enumerate([
        (err_curves_f1, f"Error ({f_names[0]})"),
        (err_curves_f2, f"Error ({f_names[1]})"),
        (err_curves_f3, f"Error ({f_names[2]})"),
    ]):
        ax = fig.add_subplot(gs_bottom[col_idx, 3])
        colors = ['blue', 'green', 'red']
        for i, (marker, err_vals) in enumerate(err_curves):
            c_m = {'^': 'Triangle', '*': 'Star', 'o': 'Circle'}
            ax.plot(
                err_vals, f'{marker}--', color=colors[i % 3], markersize=4,
                label=c_m.get(marker, ''),
            )
        ax.axhline(0, color='gray', linestyle=':')
        ax.set_ylabel(y_label, fontsize=10)
        if col_idx == 0:
            ax.legend(loc="best", fontsize=9, ncol=3)
        if col_idx == 2:
            ax.set_xlabel("Seconds")

    _save_png_svg(out_path, dpi=200, fig=fig, bbox_inches='tight')
    plt.close(fig)

    # ★ 导出 t-SNE 可视化源数据
    _save_plot_data(
        out_path.replace(".png", "_data.xlsx"),
        emb_in_x=emb_in[:, 0], emb_in_y=emb_in[:, 1],
        emb_latent_x=emb_latent[:, 0], emb_latent_y=emb_latent[:, 1],
        emb_out_x=emb_out[:, 0], emb_out_y=emb_out[:, 1],
        anomaly_score=scores,
        is_abnormal_pred=preds,
        file_name=file_names,
    )


# ========== 重构曲线图 ==========

def _extract_true_pred_timeseries_for_file(
    model,
    f: FileData,
    seq_len: int,
    stride: int,
    device: torch.device,
    denormalize: bool = True,
):
    """提取单个文件的真实值与预测值时间序列（保留时间轴）。

    Returns:
        times: (T,) 时间点数组
        t_true: (T, D) 真实值（反归一化后）
        p_pred: (T, D) 预测值（反归一化后）
    """
    model.eval()
    n = len(f.x0)
    if n < seq_len:
        return np.array([]), np.array([]), np.array([])

    t_list = []
    true_list = []
    pred_list = []

    with torch.no_grad():
        for i in range(0, n - seq_len + 1, stride):
            x0 = torch.from_numpy(f.x0[i : i + seq_len]).unsqueeze(0).float().to(device)
            x1 = torch.from_numpy(f.x1[i : i + seq_len]).unsqueeze(0).float().to(device)
            x0_hat, _, _ = model(x0, x1)
            # 取窗口最后一个时间步
            t_list.append(f.time[i + seq_len - 1])
            true_list.append(x0[0, -1, :].cpu().numpy())
            pred_list.append(x0_hat[0, -1, :].cpu().numpy())

    if not t_list:
        return np.array([]), np.array([]), np.array([])

    times = np.array(t_list)
    t_true = np.array(true_list)
    p_pred = np.array(pred_list)

    if denormalize:
        if f.x0_mean is not None and f.x0_std is not None:
            t_true = t_true * f.x0_std + f.x0_mean
            p_pred = p_pred * f.x0_std + f.x0_mean
        if getattr(f, "x0_baseline", None) is not None:
            t_true = t_true + f.x0_baseline
            p_pred = p_pred + f.x0_baseline

    return times, t_true, p_pred


def plot_reconstruction_curves(
    name: str,
    times: np.ndarray,
    true_vals: np.ndarray,
    pred_vals: np.ndarray,
    feature_cols: List[str],
    out_dir: str,
) -> None:
    """为单个文件绘制关键特征的真实值 vs 重构值时间序列曲线。

    自动识别电压、阻抗、膨胀力三类关键特征，分别绘制子图。
    每个特征单独保存一张图，包含 Observed（真实）和 Reconstructed（重构）两条曲线。

    Parameters
    ----------
    name : str
        文件名（用于保存路径）。
    times : np.ndarray
        时间轴 (T,)。
    true_vals : np.ndarray
        反归一化后的真实值 (T, D)。
    pred_vals : np.ndarray
        反归一化后的预测值 (T, D)。
    feature_cols : List[str]
        x0 特征列名列表。
    out_dir : str
        输出目录。
    """
    if len(times) == 0 or true_vals.size == 0:
        print(f"[SKIP] plot_reconstruction_curves: empty data for '{name}' (times={len(times)}, true_vals.size={true_vals.size})")
        return

    os.makedirs(out_dir, exist_ok=True)

    # 按特征类型分组索引
    kind_to_indices: Dict[str, List[int]] = {"voltage": [], "rez": [], "phase": [], "force": []}
    for idx, col in enumerate(feature_cols):
        kind = infer_feature_kind(col)
        if kind in kind_to_indices:
            kind_to_indices[kind].append(idx)

    def _pick_feature(kind: str) -> Optional[int]:
        idxs = kind_to_indices[kind]
        if not idxs:
            return None
        if kind in {"rez", "phase"}:
            for idx in idxs:
                if _is_100hz_feature(feature_cols[idx]):
                    return idx
        return idxs[0]

    selected: List[Tuple[str, int]] = []
    for kind in ["voltage", "rez", "phase", "force"]:
        picked = _pick_feature(kind)
        if picked is not None:
            selected.append((kind, picked))

    if not selected:
        print(f"[SKIP] plot_reconstruction_curves: no voltage/rez/phase/force features found for '{name}'")
        return

    # 颜色方案（与现有代码风格一致）
    obs_color = "#17becf"      # 青色 - Observed
    recon_color = "#d62728"    # 红色 - Reconstructed

    safe_file = _safe_filename(name)
    for kind, f_idx in selected:
        fig, ax = plt.subplots(1, 1, figsize=(7, 2.8))
        _format_axis(ax)

        disp_name = get_display_name(feature_cols[f_idx])
        unit = get_display_unit(disp_name)
        y_label = f"{disp_name}\n({unit})" if unit else disp_name
        feature_label = _feature_suffix(feature_cols[f_idx], disp_name)

        y_true = true_vals[:, f_idx]
        y_pred = pred_vals[:, f_idx]

        # 阻抗单位换算
        if _is_milliohm_unit(unit):
            y_true = y_true * 1000.0
            y_pred = y_pred * 1000.0

        ax.plot(times, y_true, '-', color=obs_color, linewidth=2.0, label="Observed", zorder=3)
        ax.plot(times, y_pred, '--', color=recon_color, linewidth=2.0, label="Reconstructed", zorder=2)

        # 残差填充
        ax.fill_between(
            times, y_true, y_pred,
            alpha=0.10, color=recon_color, label="_nolegend_",
        )

        ax.set_ylabel(y_label, fontsize=12, labelpad=2, linespacing=1.2)
        ax.yaxis.set_label_coords(-0.13, 0.5)
        ax.legend(loc="lower right", fontsize=11, frameon=True,
                  handlelength=1.2, handletextpad=0.4,
                  borderpad=0.3, borderaxespad=0.3)
        ax.tick_params(axis="both", labelsize=11)

        ax.set_xlabel("Time (s)", fontsize=14, labelpad=1)
        plt.tight_layout(pad=0.6)

        out_path = os.path.join(out_dir, f"{safe_file}_reconstruction_{feature_label}.png")
        try:
            _save_png_svg(out_path, dpi=200, fig=fig, bbox_inches="tight")
        except Exception:
            _save_png_svg(
                os.path.join(out_dir, f"{safe_file[:48]}_reconstruction_{feature_label}.png"),
                dpi=200,
                fig=fig,
                bbox_inches="tight",
            )
        plt.close(fig)

        # ★ 导出重构曲线源数据
        _save_plot_data(
            os.path.join(out_dir, f"{safe_file}_reconstruction_{feature_label}_data.xlsx"),
            time_s=times,
            observed=y_true,
            reconstructed=y_pred,
        )


def generate_reconstruction_curve_plots(
    model,
    device: torch.device,
    args,
    train_data: List[FileData],
    val_normal_data: List[FileData],
    val_fault_data: List[FileData],
    test_normal_data: List[FileData],
    test_fault_data: List[FileData],
    out_dir: str,
) -> None:
    """为所有数据文件的每条关键特征生成重构曲线对比图。"""
    print("Generating reconstruction curve plots for EACH file...")

    dataset_groups = [
        ("train_normal", train_data),
        ("valid_normal", val_normal_data),
        ("valid_fault", val_fault_data),
        ("test_normal", test_normal_data),
        ("fault", test_fault_data),
    ]

    recon_plot_base_dir = os.path.join(out_dir, "plots", "reconstruction_curves")
    os.makedirs(recon_plot_base_dir, exist_ok=True)

    for group_name, group_files in dataset_groups:
        if not group_files:
            continue

        # ★ 排除搁置段，仅用动态段绘图
        group_files = _exclude_resting_filedata(group_files)

        group_out_dir = os.path.join(recon_plot_base_dir, group_name)
        os.makedirs(group_out_dir, exist_ok=True)

        for f in group_files:
            print(f"  > [{group_name}] Generating reconstruction curves for {f.name} ...")
            times, t_true, p_pred = _extract_true_pred_timeseries_for_file(
                model, f, args.seq_len, args.stride, device, denormalize=True,
            )
            if len(times) == 0:
                continue

            cols = f.x0_cols if f.x0_cols else []
            file_out_dir = _file_plot_dir(group_out_dir, f.name)
            plot_reconstruction_curves(
                name=f.name,
                times=times,
                true_vals=t_true,
                pred_vals=p_pred,
                feature_cols=cols,
                out_dir=file_out_dir,
            )


# ============================================================
# 物理信息可视化（PhysicalMCAE 专属）
# ============================================================

# 参考配色
COLOR_TRAIN = "#0D3B66"
COLOR_VAL = "#4A90E2"
COLOR_PHYS = "#E87722"
COLOR_ALPHA = "#0D3B66"
COLOR_BETA = "#E87722"
COLORS_ECM5 = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#E91E63"]


def _save_fig(out_path: str, dpi: int = 150) -> None:
    plt.tight_layout()
    _save_png_svg(out_path, dpi=dpi)
    plt.close()


def plot_physics_loss_convergence(history: Dict[str, List[float]], out_path: str) -> None:
    """绘制物理损失收敛曲线。"""
    if not history or not history.get("L_physics_raw"):
        print("No physics loss data, skipping plot_physics_loss_convergence.")
        return
    _plot_train_val_convergence(
        history, "L_physics_raw", "val_L_physics_raw", out_path,
        ylabel="Physics Loss", train_label="Train Physics",
        val_label="Val Physics",
    )


def plot_physics_loss_train_val(history: Dict[str, List[float]], out_path: str) -> None:
    """物理损失分量 train/val 对比（2x2 布局）。"""
    has_phys = any(k in history for k in ["L_phys_V", "L_phys_Z", "L_physics_raw"])
    if not has_phys:
        print("No physics loss data, skipping plot_physics_loss_train_val.")
        return
    epochs = range(1, len(history.get("loss", [])) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    # 左上：Total Physics Loss (raw)
    ax = axes[0, 0]; _format_axis(ax)
    if history.get("L_physics_raw"):
        ax.plot(epochs, history["L_physics_raw"], label="Train Physics Raw", color=COLOR_TRAIN, linewidth=1.5)
    if history.get("val_L_physics_raw"):
        ax.plot(epochs, history["val_L_physics_raw"], label="Val Physics Raw", color=COLOR_VAL, linewidth=1.5)
    ax.set_ylabel("Loss"); ax.set_xlabel("Epoch"); ax.legend(fontsize=8)
    ax.set_title("Total Physics Loss"); ax.set_yscale("log")

    # 右上：Physics Loss Components (Train only)
    ax = axes[0, 1]; _format_axis(ax)
    for key, label, color in [
        ("L_phys_V", "L_phys_V", COLOR_TRAIN),
        ("L_phys_V_rest", "L_phys_V_rest", "#4CAF50"),
        ("L_phys_R0_step", "L_phys_R0_step", "#FF9800"),
        ("L_phys_Z", "L_phys_Z", "#9C27B0"),
    ]:
        vals = history.get(key, [])
        if vals and any(v > 0 for v in vals):
            ax.plot(epochs, vals, label=label, color=color, linewidth=1.2)
    ax.set_ylabel("Loss"); ax.set_xlabel("Epoch"); ax.legend(fontsize=7)
    ax.set_title("Physics Loss Components (Train)"); ax.set_yscale("log")

    # 左下：Reconstruction Loss train/val
    ax = axes[1, 0]; _format_axis(ax)
    if history.get("recon"):
        ax.plot(epochs, history["recon"], label="Train Recon", color=COLOR_TRAIN, linewidth=1.5)
    if history.get("val_recon"):
        ax.plot(epochs, history["val_recon"], label="Val Recon", color=COLOR_VAL, linewidth=1.5)
    ax.set_ylabel("Loss"); ax.set_xlabel("Epoch"); ax.legend(fontsize=8)
    ax.set_title("Reconstruction Loss"); ax.set_yscale("log")

    # 右下：Total Loss train/val
    ax = axes[1, 1]; _format_axis(ax)
    if history.get("loss"):
        ax.plot(epochs, history["loss"], label="Train Total Loss", color=COLOR_TRAIN, linewidth=1.5)
    if history.get("val_loss"):
        ax.plot(epochs, history["val_loss"], label="Val Total Loss", color=COLOR_VAL, linewidth=1.5)
    ax.set_ylabel("Loss"); ax.set_xlabel("Epoch"); ax.legend(fontsize=8)
    ax.set_title("Total Loss"); ax.set_yscale("log")

    _save_fig(out_path)
    # ★ 导出物理损失分量数据
    _history_to_xlsx(history, out_path.replace(".png", "_data.xlsx"))


def plot_adaptive_weights(history: Dict[str, List[float]], out_path: str) -> None:
    """自适应权重 α/β 收敛图。"""
    if not history.get("alpha") or not history.get("beta"):
        print("No adaptive weight data, skipping plot_adaptive_weights.")
        return
    epochs = range(1, len(history["alpha"]) + 1)
    fig, ax = plt.subplots(figsize=(5, 4))
    _format_axis(ax)
    ax.plot(epochs, history["alpha"], label="α (Recon Weight)", color=COLOR_ALPHA, linewidth=2)
    ax.plot(epochs, history["beta"], label="β (Physics Weight)", color=COLOR_BETA, linewidth=2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Weight")
    ax.legend()
    _save_fig(out_path)
    # ★ 导出自适应权重数据
    _save_plot_data(
        out_path.replace(".png", "_data.xlsx"),
        epoch=np.arange(1, len(history.get("alpha", [])) + 1),
        alpha=history.get("alpha"),
        beta=history.get("beta"),
    )


def plot_ecm_params_convergence(history: Dict[str, List[float]], out_path: str) -> None:
    """ECM 可学习参数收敛（1x2 layout：bias + log_scale）。"""
    bias_keys = ["ecm_bias_R0", "ecm_bias_R1", "ecm_bias_T1", "ecm_bias_R2", "ecm_bias_T2"]
    ls_keys = ["ecm_logscale_R0", "ecm_logscale_R1", "ecm_logscale_T1", "ecm_logscale_R2", "ecm_logscale_T2"]
    if not any(history.get(k) for k in bias_keys):
        print("No ECM param data, skipping plot_ecm_params_convergence.")
        return
    epochs = range(1, len(history.get("loss", [])) + 1)
    labels = ["R0", "R1", "τ1", "R2", "τ2"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]; _format_axis(ax)
    for k, lbl, c in zip(bias_keys, labels, COLORS_ECM5):
        v = history.get(k, [])
        if v: ax.plot(epochs, v, label=f"{lbl}", color=c, linewidth=1.2)
    ax.set_ylabel("Bias"); ax.set_xlabel("Epoch"); ax.legend(fontsize=8); ax.set_title("ECM Bias")

    ax = axes[1]; _format_axis(ax)
    for k, lbl, c in zip(ls_keys, labels, COLORS_ECM5):
        v = history.get(k, [])
        if v: ax.plot(epochs, v, label=f"{lbl}", color=c, linewidth=1.2)
    ax.set_ylabel("Log Scale"); ax.set_xlabel("Epoch"); ax.legend(fontsize=8); ax.set_title("ECM Log-Scale")

    _save_fig(out_path)
    # ★ 导出 ECM 参数收敛数据
    _history_to_xlsx(history, out_path.replace(".png", "_data.xlsx"))


def plot_ecm_fitted_params(
    model,
    device: torch.device,
    args,
    data_groups: List[Tuple[str, List[FileData]]],
    out_dir: str,
) -> None:
    """ECM 拟合参数汇总柱状图（每组均值+标准差）。"""
    if getattr(args, "ecm_fit_plots_only", False):
        print("Skipping ECM fitted parameter summary (--ecm_fit_plots_only=True).")
        return

    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    records = []
    for group_name, files in data_groups:
        if not files: continue
        for f in files:
            if len(f.x0) < args.seq_len: continue
            r0s, r1s, t1s, r2s, t2s = [], [], [], [], []
            with torch.no_grad():
                n = len(f.x0)
                for i in range(0, max(0, n - args.seq_len + 1), args.stride):
                    x0 = torch.from_numpy(f.x0[i:i + args.seq_len]).unsqueeze(0).to(device).float()
                    x1 = torch.from_numpy(f.x1[i:i + args.seq_len]).unsqueeze(0).to(device).float()
                    if hasattr(model, "forward_with_physics"):
                        fwd = model.forward_with_physics(x0, x1, return_physics=True)
                        p = fwd.get("phys_params", {})
                    else:
                        continue
                    if p.get("R0") is None: continue
                    r0s.append(float(p["R0"].mean().cpu()))
                    r1s.append(float(p.get("R1", p.get("R0", None)).mean().cpu()))
                    t1s.append(float(p.get("tau1", p.get("R0", None)).mean().cpu()))
                    r2s.append(float(p.get("R2", p.get("R0", None)).mean().cpu()))
                    t2s.append(float(p.get("tau2", p.get("R0", None)).mean().cpu()))
            if r0s:
                records.append({
                    "group": group_name, "name": f.name,
                    "R0_mean": np.mean(r0s), "R0_std": np.std(r0s),
                    "R1_mean": np.mean(r1s), "R1_std": np.std(r1s),
                    "tau1_mean": np.mean(t1s), "tau1_std": np.std(t1s),
                    "R2_mean": np.mean(r2s), "R2_std": np.std(r2s),
                    "tau2_mean": np.mean(t2s), "tau2_std": np.std(t2s),
                })
    if not records:
        print("No ECM fitted params data.")
        return

    df = pd.DataFrame(records)
    df.to_excel(os.path.join(out_dir, "learnable_params_history.xlsx"), index=False)

    param_names = ["R0", "R1", "tau1", "R2", "tau2"]
    param_display = ["R0", "R1", "τ1", "R2", "τ2"]
    units = ["Ω", "Ω", "s", "Ω", "s"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    groups_order = sorted(set(df["group"]))
    colors = {"train_normal": COLOR_TRAIN, "valid_normal": COLOR_VAL,
              "test_normal": "#66BB6A", "valid_fault": "#FFA726", "fault": COLOR_PHYS}

    for idx, (pname, dname, unit) in enumerate(zip(param_names, param_display, units)):
        ax = axes[idx // 3, idx % 3]; _format_axis(ax)
        x_pos = 0
        ticks, tick_labels = [], []
        for g in groups_order:
            sub = df[df["group"] == g]
            if sub.empty: continue
            means = sub[f"{pname}_mean"].values
            mean_val = np.mean(means)
            std_val = np.std(means)
            c = colors.get(g, "#999999")
            ax.bar(x_pos, mean_val, yerr=std_val, color=c, alpha=0.85, capsize=3, width=0.6)
            ticks.append(x_pos); tick_labels.append(g)
            x_pos += 1
        ax.set_xticks(ticks); ax.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel(f"{dname} ({unit})"); ax.set_title(dname)
    axes[1, 2].axis("off")
    _save_fig(os.path.join(out_dir, "ecm_fitted_params.png"))
    # ★ 导出 ECM 拟合参数柱状图源数据
    _save_plot_data(
        os.path.join(out_dir, "ecm_fitted_params_data.xlsx"),
        **{f"{pname}_mean": df[f"{pname}_mean"].values for pname in param_names},
        **{f"{pname}_std": df[f"{pname}_std"].values for pname in param_names},
        group=df["group"].values,
        file=df["name"].values,
    )


def plot_ecm_params_normal_vs_fault(
    model,
    device: torch.device,
    args,
    normal_files: List[FileData],
    fault_files: List[FileData],
    out_dir: str,
) -> None:
    """正常 vs 故障 ECM 参数对比箱线图。"""
    if getattr(args, "ecm_fit_plots_only", False):
        print("Skipping ECM normal-vs-fault parameter summary (--ecm_fit_plots_only=True).")
        return

    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    def _collect(files):
        r0s, r1s, t1s, r2s, t2s = [], [], [], [], []
        for f in files:
            if len(f.x0) < args.seq_len: continue
            with torch.no_grad():
                n = len(f.x0)
                for i in range(0, max(0, n - args.seq_len + 1), args.stride):
                    x0 = torch.from_numpy(f.x0[i:i + args.seq_len]).unsqueeze(0).to(device).float()
                    x1 = torch.from_numpy(f.x1[i:i + args.seq_len]).unsqueeze(0).to(device).float()
                    if hasattr(model, "forward_with_physics"):
                        fwd = model.forward_with_physics(x0, x1, return_physics=True)
                        p = fwd.get("phys_params", {})
                    else: continue
                    if p.get("R0") is None: continue
                    r0s.append(float(p["R0"].mean().cpu()))
                    r1s.append(float(p.get("R1", p.get("R0", None)).mean().cpu()))
                    t1s.append(float(p.get("tau1", p.get("R0", None)).mean().cpu()))
                    r2s.append(float(p.get("R2", p.get("R0", None)).mean().cpu()))
                    t2s.append(float(p.get("tau2", p.get("R0", None)).mean().cpu()))
        return r0s, r1s, t1s, r2s, t2s

    n_vals = _collect(normal_files)
    f_vals = _collect(fault_files)

    param_names = ["R0 (Ω)", "R1 (Ω)", "τ1 (s)", "R2 (Ω)", "τ2 (s)"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for idx, (name, nv, fv) in enumerate(zip(param_names, n_vals, f_vals)):
        ax = axes[idx // 3, idx % 3]; _format_axis(ax)
        data = [nv, fv]
        bp = ax.boxplot(data, labels=["Normal", "Fault"], patch_artist=True, widths=0.5)
        bp["boxes"][0].set_facecolor(COLOR_TRAIN); bp["boxes"][0].set_alpha(0.7)
        bp["boxes"][1].set_facecolor(COLOR_PHYS); bp["boxes"][1].set_alpha(0.7)
        ax.set_ylabel(name); ax.set_title(name)
    axes[1, 2].axis("off")
    _save_fig(os.path.join(out_dir, "ecm_params_normal_vs_fault.png"))
    # ★ 导出箱线图数据
    _save_plot_data(
        os.path.join(out_dir, "ecm_params_normal_vs_fault_data.xlsx"),
        R0_normal=_pad_to(n_vals[0], max(len(n_vals[0]), len(f_vals[0]))),
        R0_fault=_pad_to(f_vals[0], max(len(n_vals[0]), len(f_vals[0]))),
        R1_normal=_pad_to(n_vals[1], max(len(n_vals[1]), len(f_vals[1]))),
        R1_fault=_pad_to(f_vals[1], max(len(n_vals[1]), len(f_vals[1]))),
        tau1_normal=_pad_to(n_vals[2], max(len(n_vals[2]), len(f_vals[2]))),
        tau1_fault=_pad_to(f_vals[2], max(len(n_vals[2]), len(f_vals[2]))),
        R2_normal=_pad_to(n_vals[3], max(len(n_vals[3]), len(f_vals[3]))),
        R2_fault=_pad_to(f_vals[3], max(len(n_vals[3]), len(f_vals[3]))),
        tau2_normal=_pad_to(n_vals[4], max(len(n_vals[4]), len(f_vals[4]))),
        tau2_fault=_pad_to(f_vals[4], max(len(n_vals[4]), len(f_vals[4]))),
    )


# ============================================================
# ECM 参数豆荚图（Bean Plot）常量 —— 前置定义，供 _extract_ecm_all_batched 等函数引用
# ============================================================

BEAN_PARAM_KEYS = ["R0", "R1", "tau1", "R2", "tau2"]
BEAN_PARAM_LABELS = ["R0", "R1", "\u03c41", "R2", "\u03c42"]
BEAN_PARAM_UNITS = ["(m\u03a9)", "(m\u03a9)", "(s)", "(m\u03a9)", "(s)"]
BEAN_PARAM_SCALES = [1000.0, 1000.0, 1.0, 1000.0, 1.0]
BEAN_N_PARAMS = len(BEAN_PARAM_KEYS)
BEAN_HALF_WIDTH = 0.22
BEAN_GAP_BETWEEN = 0.40

BEAN_COLOR_N_V = "#BCE0F4"   # Normal violin
BEAN_COLOR_N_S = "#6AB5DE"   # Normal scatter
BEAN_COLOR_F_V = "#F9C4C4"   # Fault violin
BEAN_COLOR_F_S = "#E87C7C"   # Fault scatter
BEAN_CMAP_N = LinearSegmentedColormap.from_list(
    "bean_normal_time", ["#DDF1FB", BEAN_COLOR_N_S, "#1F78A8"]
)
BEAN_CMAP_F = LinearSegmentedColormap.from_list(
    "bean_fault_time", ["#FCE1E1", BEAN_COLOR_F_S, "#B7312C"]
)


def _extract_ecm_all_batched(
    model,
    files: List[FileData],
    seq_len: int,
    stride: int,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, dict]:
    """批量提取 ECM 五参数（豆荚图专用，窗口池化 + GPU 批量推理）。

    原版同时收集电压/阻抗拟合数据；新版仅收集 ECM 五参数供豆荚图使用。
    ECM 电压/阻抗拟合图改由 _plot_ecm_fit_direct 通过 simulate_full_sequence 生成。

    Returns:
        cache: {filename: {
            'times':      (N,) 时间轴（窗口末步时刻）,
            'ecm_params': {key: (N,)} ECM 五参数（物理值）,
        }}
    """
    model.eval()

    if not files:
        return {}

    file_slots: List[Optional[FileData]] = []
    file_n_windows: List[int] = []
    window_pool: List[Tuple[int, int]] = []

    for fi, f in enumerate(files):
        n = len(f.x0)
        if n < seq_len:
            file_slots.append(None)
            file_n_windows.append(0)
            continue
        starts = list(range(0, n - seq_len + 1, stride))
        if not starts:
            file_slots.append(None)
            file_n_windows.append(0)
            continue
        file_slots.append(f)
        file_n_windows.append(len(starts))
        for wi in starts:
            window_pool.append((fi, wi))

    total_windows = len(window_pool)
    if total_windows == 0:
        return {}

    per_file: Dict[int, dict] = {}
    for fi, f in enumerate(file_slots):
        if f is None:
            continue
        nw = file_n_windows[fi]
        per_file[fi] = {
            "f": f,
            "times": np.empty(nw, dtype=np.float64),
            "ecm": {k: np.full(nw, np.nan, dtype=np.float64) for k in BEAN_PARAM_KEYS},
            "write_idx": 0,
        }

    num_batches = (total_windows + batch_size - 1) // batch_size

    with torch.no_grad():
        for bi in range(num_batches):
            b_start = bi * batch_size
            b_end = min(b_start + batch_size, total_windows)
            batch = window_pool[b_start:b_end]

            x0_parts = [file_slots[fi].x0[wi:wi + seq_len] for fi, wi in batch]
            x1_parts = [file_slots[fi].x1[wi:wi + seq_len] for fi, wi in batch]
            x0_t = torch.as_tensor(
                np.stack(x0_parts, axis=0), device=device, dtype=torch.float32,
            )
            x1_t = torch.as_tensor(
                np.stack(x1_parts, axis=0), device=device, dtype=torch.float32,
            )

            if not hasattr(model, "forward_with_physics"):
                for fi, _wi in batch:
                    if fi in per_file:
                        per_file[fi]["write_idx"] += 1
                continue

            fwd = model.forward_with_physics(
                x0_t, x1_t, return_physics=True, use_per_step_params=False,
            )
            phys_p = fwd.get("phys_params", {})

            for j, (fi, wi) in enumerate(batch):
                f = file_slots[fi]
                pf = per_file[fi]
                idx = pf["write_idx"]
                pf["times"][idx] = f.time[wi + seq_len - 1]
                for k in BEAN_PARAM_KEYS:
                    v = phys_p.get(k)
                    if v is not None:
                        vj = v[j]
                        pf["ecm"][k][idx] = float(
                            vj.mean().cpu() if vj.ndim >= 1 else vj.cpu()
                        )
                pf["write_idx"] += 1

    cache: Dict[str, dict] = {}
    for fi, pf in per_file.items():
        f = pf["f"]
        nw = pf["write_idx"]
        cache[f.name] = {
            "times": pf["times"][:nw],
            "ecm_params": {k: arr[:nw] for k, arr in pf["ecm"].items()},
        }

    return cache





def _compute_fit_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Return RMSE/MAE/R2 on finite paired samples."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    n = min(len(yt), len(yp))
    if n == 0:
        return {"n": 0, "rmse": np.nan, "mae": np.nan, "r2": np.nan}
    yt = yt[:n]
    yp = yp[:n]
    mask = np.isfinite(yt) & np.isfinite(yp)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool).reshape(-1)[:n]
        if len(vm) == n:
            mask &= vm
    if not np.any(mask):
        return {"n": 0, "rmse": np.nan, "mae": np.nan, "r2": np.nan}
    yt = yt[mask]
    yp = yp[mask]
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-20 else np.nan
    return {"n": int(len(yt)), "rmse": rmse, "mae": mae, "r2": r2}


def _affine_calibrate_prediction(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    log_domain: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Post-hoc affine calibration for visualization diagnostics only."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    n = min(len(yt), len(yp))
    y_cal = yp.copy()
    if n < 2:
        return y_cal, {"scale": np.nan, "offset": np.nan}

    yt_fit = yt[:n]
    yp_fit = yp[:n]
    mask = np.isfinite(yt_fit) & np.isfinite(yp_fit)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool).reshape(-1)[:n]
        if len(vm) == n:
            mask &= vm
    if log_domain:
        mask &= (yt_fit > 0.0) & (yp_fit > 0.0)
        if int(mask.sum()) < 2:
            return y_cal, {"scale": np.nan, "offset": np.nan}
        x = np.log(yp_fit[mask])
        y = np.log(yt_fit[mask])
    else:
        if int(mask.sum()) < 2:
            return y_cal, {"scale": np.nan, "offset": np.nan}
        x = yp_fit[mask]
        y = yt_fit[mask]

    x_var = float(np.var(x))
    if x_var <= 1e-20:
        scale = 1.0
        offset = float(np.mean(y - x))
    else:
        scale, offset = np.polyfit(x, y, 1)
        scale = float(scale)
        offset = float(offset)

    if log_domain:
        finite_pred = np.isfinite(yp) & (yp > 0.0)
        y_cal = np.full_like(yp, np.nan, dtype=np.float64)
        y_cal[finite_pred] = np.exp(scale * np.log(yp[finite_pred]) + offset)
    else:
        y_cal = scale * yp + offset
    return y_cal, {"scale": scale, "offset": offset}


def _plot_ecm_fit_direct(
    model,
    files: List[FileData],
    device: torch.device,
    out_dir: str,
    group_label: str,
    chunk_size: int = 512,
    max_plot_points: int = 5000,
) -> List[Dict[str, object]]:
    """ECM 电压 + 阻抗拟合图（全序列单次仿真，GRU 隐状态 + V1/V2 延续）。

    使用 model.simulate_full_sequence 对每个文件做一次全序列仿真，
    消除滑窗末步采样导致的窗口刷新瞬态，使预测曲线与真实数据准确吻合。
    """
    if not hasattr(model, "simulate_full_sequence"):
        print(f"  [SKIP] ECM fit plots: model has no simulate_full_sequence method "
              f"(group={group_label}, {len(files)} files)")
        return []
    
    # ★ 预检查 SOC 索引，避免对所有文件逐个静默失败
    soc_idx = getattr(model, "soc_idx", -1)
    if soc_idx < 0:
        print(f"  [SKIP] ECM fit plots: SOC column not found in x1 (soc_idx={soc_idx}), "
              f"cannot run ECM simulation (group={group_label}, {len(files)} files)")
        return []
    
    os.makedirs(out_dir, exist_ok=True)
    imp_map = getattr(model, "impedance_map", {})
    target_freqs = [f for f in [1.0, 100.0] if f in imp_map]
    V_TRUE_COLOR = "#0D3B66"
    V_ECM_COLOR = "#EB5B50"
    V_RAW_COLOR = "#9A9A9A"
    Z_TRUE_COLOR = "#0D3B66"
    Z_ECM_COLOR = "#EB5B50"
    Z_RAW_COLOR = "#9A9A9A"

    model.eval()
    metric_rows: List[Dict[str, object]] = []
    failed_files: List[Tuple[str, str]] = []  # ★ 收集失败文件及原因
    for f in files:
        if len(f.x0) < 2:
            continue
        x0_t = torch.from_numpy(f.x0).unsqueeze(0).float()
        x1_t = torch.from_numpy(f.x1).unsqueeze(0).float()
        try:
            ecm_temperature = None
            if getattr(f, "ecm_temperature", None) is not None:
                ecm_temperature = torch.from_numpy(
                    np.asarray(f.ecm_temperature)
                ).unsqueeze(0).float().to(device)
            result = model.simulate_full_sequence(
                x0_t, x1_t, chunk_size=chunk_size,
                ecm_temperature=ecm_temperature,
            )
        except Exception as e:
            failed_files.append((f.name, str(e)))
            continue

        times = f.time
        v_true = np.asarray(result["v_true_full"], dtype=np.float64)
        v_ecm = np.asarray(
            result.get("v_ecm_raw_full", result["v_ecm_full"]), dtype=np.float64,
        )
        v_ecm_first_aligned = np.asarray(result["v_ecm_full"], dtype=np.float64)
        vi = getattr(model, "voltage_idx", 0)
        if getattr(f, "x0_baseline", None) is not None and 0 <= vi < len(f.x0_baseline):
            v_offset = float(f.x0_baseline[vi])
            if np.isfinite(v_offset):
                v_true = v_true + v_offset
                v_ecm_first_aligned = v_ecm_first_aligned + v_offset
        z_true_d = result["z_true_full"]
        z_ecm_d = result["z_ecm_full"]
        file_out_dir = _file_plot_dir(out_dir, f.name)
        n_plot = len(times)
        plot_step = max(1, int(np.ceil(n_plot / max_plot_points)))
        plot_sl = slice(None, None, plot_step)
        t_plot = times[plot_sl]

        v_metrics = _compute_fit_metrics(v_true, v_ecm)
        v_ecm_cal, v_cal_params = _affine_calibrate_prediction(v_true, v_ecm)
        v_metrics_cal = _compute_fit_metrics(v_true, v_ecm_cal)
        metric_rows.append({
            "group": group_label,
            "file": f.name,
            "signal": "voltage",
            "variant": "raw",
            "freq_hz": np.nan,
            "calibration_scale": np.nan,
            "calibration_offset": np.nan,
            **v_metrics,
        })
        metric_rows.append({
            "group": group_label,
            "file": f.name,
            "signal": "voltage",
            "variant": "affine_calibrated",
            "freq_hz": np.nan,
            "calibration_scale": v_cal_params["scale"],
            "calibration_offset": v_cal_params["offset"],
            **v_metrics_cal,
        })
        print(
            f"    {group_label}/{f.name} voltage: "
            f"RMSE={v_metrics['rmse']:.6g}, "
            f"MAE={v_metrics['mae']:.6g}, "
            f"R2={v_metrics['r2']:.6g}, n={v_metrics['n']} | "
            f"calibrated RMSE={v_metrics_cal['rmse']:.6g}, "
            f"R2={v_metrics_cal['r2']:.6g}"
        )

        # 电压拟合图
        fig, ax = plt.subplots(figsize=(10.5, 4.0))
        _format_axis(ax)
        ax.plot(t_plot, v_true[plot_sl], label="True Voltage", color=V_TRUE_COLOR,
                linewidth=1.8, zorder=3)
        ax.plot(t_plot, v_ecm[plot_sl], label="ECM Raw", color=V_RAW_COLOR,
                linewidth=1.2, linestyle=":", zorder=1)
        ax.plot(t_plot, v_ecm_cal[plot_sl], label="ECM Calibrated", color=V_ECM_COLOR,
                linewidth=1.8, linestyle="--", zorder=2)
        ax.set_xlabel("Time (s)", fontsize=12)
        ax.set_ylabel("Voltage (V)", fontsize=12)
        ax.legend(loc="upper left", fontsize=10, frameon=False,
                  handlelength=1.8, handletextpad=0.5)
        ax.tick_params(axis="both", labelsize=11)
        plt.tight_layout(pad=0.8)
        _save_png_svg(
            os.path.join(file_out_dir, "ecm_voltage_fit.png"),
            dpi=200,
            fig=fig,
        )
        plt.close()

        # ★ 导出 ECM 电压拟合源数据
        _save_plot_data(
            os.path.join(file_out_dir, "ecm_voltage_fit_data.xlsx"),
            time_s=times,
            v_true=v_true,
            v_ecm=v_ecm,
            v_ecm_first_point_aligned=v_ecm_first_aligned,
            v_ecm_calibrated=v_ecm_cal,
        )

        # 阻抗拟合图（仅当有目标频点时）
        if not target_freqs:
            print(f"    [SKIP] ECM impedance plot: no target frequencies in impedance_map for '{f.name}' (impedance_map={imp_map})")
            continue
        n_freq = len(target_freqs)
        fig, axes = plt.subplots(1, n_freq, figsize=(10.5, 4.0))
        if n_freq == 1:
            axes = [axes]
        for ax, freq in zip(axes, target_freqs):
            _format_axis(ax)
            zt = z_true_d.get(freq)
            zp = z_ecm_d.get(freq)
            if zt is None or zp is None:
                continue
            z_valid = np.isfinite(zt) & np.isfinite(zp) & (np.asarray(zt) > 0.0) & (np.asarray(zp) > 0.0)
            z_metrics = _compute_fit_metrics(zt, zp, valid_mask=z_valid)
            zp_cal, z_cal_params = _affine_calibrate_prediction(
                zt, zp, valid_mask=z_valid, log_domain=True,
            )
            z_metrics_cal = _compute_fit_metrics(zt, zp_cal, valid_mask=z_valid)
            metric_rows.append({
                "group": group_label,
                "file": f.name,
                "signal": "impedance",
                "variant": "raw",
                "freq_hz": float(freq),
                "calibration_scale": np.nan,
                "calibration_offset": np.nan,
                **z_metrics,
            })
            metric_rows.append({
                "group": group_label,
                "file": f.name,
                "signal": "impedance",
                "variant": "log_affine_calibrated",
                "freq_hz": float(freq),
                "calibration_scale": z_cal_params["scale"],
                "calibration_offset": z_cal_params["offset"],
                **z_metrics_cal,
            })
            print(
                f"    {group_label}/{f.name} impedance {freq:g}Hz: "
                f"RMSE={z_metrics['rmse']:.6g}, "
                f"MAE={z_metrics['mae']:.6g}, "
                f"R2={z_metrics['r2']:.6g}, n={z_metrics['n']} | "
                f"calibrated RMSE={z_metrics_cal['rmse']:.6g}, "
                f"R2={z_metrics_cal['r2']:.6g}"
            )
            freq_label = f"{int(freq)}Hz"
            zt_plot = np.asarray(zt, dtype=np.float64).copy()
            zp_plot = np.asarray(zp, dtype=np.float64).copy()
            zp_cal_plot = np.asarray(zp_cal, dtype=np.float64).copy()
            plot_valid = np.isfinite(zt_plot) & np.isfinite(zp_plot) & (zt_plot > 0.0) & (zp_plot > 0.0)
            zt_plot[~plot_valid] = np.nan
            zp_plot[~plot_valid] = np.nan
            zp_cal_plot[~plot_valid] = np.nan
            ax.plot(t_plot, zt_plot[plot_sl], label=f"True {freq_label}", color=Z_TRUE_COLOR,
                    linewidth=1.8, zorder=3)
            ax.plot(t_plot, zp_plot[plot_sl], label=f"ECM Raw {freq_label}", color=Z_RAW_COLOR,
                    linewidth=1.2, linestyle=":", zorder=1)
            ax.plot(t_plot, zp_cal_plot[plot_sl], label=f"ECM Calibrated {freq_label}", color=Z_ECM_COLOR,
                    linewidth=1.8, linestyle="--", zorder=2)
            ax.set_xlabel("Time (s)", fontsize=12)
            ax.set_ylabel("Impedance (Ω)", fontsize=12)
            ax.set_yscale("log")
            ax.legend(loc="lower right", fontsize=10, frameon=False,
                      handlelength=1.8, handletextpad=0.5)
            ax.tick_params(axis="both", labelsize=11)
        plt.tight_layout(pad=1.2, w_pad=2.0)
        _save_png_svg(
            os.path.join(file_out_dir, "ecm_impedance_fit.png"),
            dpi=200,
            fig=fig,
        )
        plt.close()

        # ★ 导出 ECM 阻抗拟合源数据
        imp_cols = {"time_s": times}
        for freq in target_freqs:
            zt = z_true_d.get(freq)
            zp = z_ecm_d.get(freq)
            if zt is not None:
                imp_cols[f"z_true_{int(freq)}Hz"] = np.asarray(zt, dtype=np.float64)
            if zp is not None:
                imp_cols[f"z_ecm_{int(freq)}Hz"] = np.asarray(zp, dtype=np.float64)
            if zt is not None and zp is not None:
                zp_cal, _ = _affine_calibrate_prediction(
                    zt, zp,
                    valid_mask=np.isfinite(zt) & np.isfinite(zp) & (np.asarray(zt) > 0.0) & (np.asarray(zp) > 0.0),
                    log_domain=True,
                )
                imp_cols[f"z_ecm_calibrated_{int(freq)}Hz"] = np.asarray(zp_cal, dtype=np.float64)
        _save_plot_data(
            os.path.join(file_out_dir, "ecm_impedance_fit_data.xlsx"),
            **imp_cols,
        )

    # ★ 统一报告失败文件（避免静默跳过）
    if failed_files:
        n_failed = len(failed_files)
        n_total = len(files)
        print(f"  [WARN] ECM fit plots: {n_failed}/{n_total} files failed in group '{group_label}':")
        # 按错误类型分组统计
        from collections import Counter
        error_counts = Counter(msg for _, msg in failed_files)
        for err_msg, count in error_counts.most_common():
            print(f"         [{count} files] {err_msg[:120]}")
        # 列出前5个失败文件名
        for fname, _ in failed_files[:5]:
            print(f"         e.g. {fname}")
        if n_failed > 5:
            print(f"         ... and {n_failed - 5} more files")

    if metric_rows:
        metrics_path = os.path.join(out_dir, f"ecm_fit_metrics_{group_label}.csv")
        pd.DataFrame(metric_rows).to_csv(metrics_path, index=False, encoding="utf-8-sig")
        print(f"  ECM fit metrics saved: {metrics_path}")
    return metric_rows


def _filter_iqr(arr: np.ndarray) -> np.ndarray:
    """IQR 异常值过滤。"""
    if len(arr) < 4:
        return arr
    q1, q3 = np.quantile(arr, 0.25), np.quantile(arr, 0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return arr[(arr >= lo) & (arr <= hi)]


def _time_ordered_subset(arr: np.ndarray, max_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return a display subset while preserving chronological order as color ranks."""
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return arr, np.array([], dtype=np.float64)
    if n <= max_points:
        idx = np.arange(n)
    else:
        idx = np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(int))
    ranks = idx.astype(np.float64) / max(n - 1, 1)
    return arr[idx], ranks


def _violin_width_at_values(
    arr: np.ndarray,
    y_values: np.ndarray,
    half_width: float,
) -> np.ndarray:
    """Map each scatter y value to the local half-violin KDE width."""
    if gaussian_kde is None or len(arr) < 3:
        return np.full(len(y_values), half_width * 0.55, dtype=np.float64)
    dr = float(np.max(arr) - np.min(arr))
    if dr < 1e-9:
        return np.full(len(y_values), half_width * 0.55, dtype=np.float64)
    kde = gaussian_kde(arr, bw_method="scott")
    yg = np.linspace(float(np.min(arr)) - 0.12 * dr, float(np.max(arr)) + 0.12 * dr, 200)
    try:
        dens_max = float(np.max(kde(yg)))
        widths = kde(y_values) / (dens_max + 1e-12) * half_width
    except TypeError:
        dens_max = float(np.max(kde.evaluate(yg)))
        widths = kde.evaluate(y_values) / (dens_max + 1e-12) * half_width
    return np.clip(widths, half_width * 0.04, half_width)


def _scatter_on_half_violin(
    ax: plt.Axes,
    cx: float,
    arr: np.ndarray,
    side: str,
    cmap: LinearSegmentedColormap,
    rng: np.random.Generator,
    max_points: int = 260,
) -> None:
    """Draw time-colored points constrained by the local half-violin width."""
    y_show, time_rank = _time_ordered_subset(arr, max_points)
    if len(y_show) == 0:
        return
    local_width = _violin_width_at_values(arr, y_show, BEAN_HALF_WIDTH)
    offsets = rng.uniform(0.10, 0.96, len(y_show)) * local_width
    x_show = cx - offsets if side == "left" else cx + offsets
    ax.scatter(
        x_show, y_show, c=time_rank, cmap=cmap, vmin=0.0, vmax=1.0,
        s=10, alpha=0.58, edgecolors="none", zorder=3, linewidth=0,
    )


def plot_ecm_bean_normal_vs_fault(
    normal_params: Dict[str, np.ndarray],
    fault_params: Dict[str, np.ndarray],
    out_path: str,
    seed: int = 42,
) -> None:
    """绘制 ECM 参数豆荚图：正常 vs 故障（半小提琴 + 散点 + 均值/IQR）。

    每个参数：左半边蓝色 = Normal，右半边红色 = Fault。
    白色均值条 + I 型 IQR 误差棒。
    """
    if gaussian_kde is None:
        print("Bean plot requires scipy (gaussian_kde), skipping.")
        return

    # 缩放并过滤
    data_n, data_f = {}, {}
    for i, pk in enumerate(BEAN_PARAM_KEYS):
        s = BEAN_PARAM_SCALES[i]
        data_n[pk] = _filter_iqr(np.asarray(normal_params.get(pk, []), dtype=np.float64) * s)
        data_f[pk] = _filter_iqr(np.asarray(fault_params.get(pk, []), dtype=np.float64) * s)

    # 全局 Y 范围
    all_vals_list = [data_n[k] for k in BEAN_PARAM_KEYS if len(data_n[k]) > 0]
    all_vals_list += [data_f[k] for k in BEAN_PARAM_KEYS if len(data_f[k]) > 0]
    if not all_vals_list:
        print("No ECM param data for bean plot.")
        return
    all_vals = np.concatenate(all_vals_list)
    y_min = max(float(all_vals.min()) * 0.85, 1e-6)
    y_max = float(all_vals.max()) * 1.15 if all_vals.max() > 0 else 1.0
    y_lim = (y_min, y_max)

    rng = np.random.default_rng(seed)
    xc = np.arange(BEAN_N_PARAMS) * (2 * BEAN_HALF_WIDTH + BEAN_GAP_BETWEEN)

    fig, ax = plt.subplots(figsize=(12, 5.8), dpi=150)
    ax.set_yscale("log")

    for i, pk in enumerate(BEAN_PARAM_KEYS):
        cx = xc[i]
        nd = data_n.get(pk, np.array([]))
        fd = data_f.get(pk, np.array([]))

        # ---- 半小提琴 ----
        for arr, side, color in [
            (nd, "left", BEAN_COLOR_N_V),
            (fd, "right", BEAN_COLOR_F_V),
        ]:
            if len(arr) < 3:
                continue
            kde = gaussian_kde(arr, bw_method="scott")
            dr = arr.max() - arr.min()
            if dr < 1e-9:
                continue
            yg = np.linspace(arr.min() - 0.12 * dr, arr.max() + 0.12 * dr, 200)
            try:
                dens = kde(yg)
            except TypeError:
                dens = kde.evaluate(yg)
            dens = dens / (dens.max() + 1e-12) * BEAN_HALF_WIDTH
            if side == "left":
                ax.fill_betweenx(yg, cx - dens, cx, color=color,
                                 alpha=0.75, linewidth=0, zorder=1)
            else:
                ax.fill_betweenx(yg, cx, cx + dens, color=color,
                                 alpha=0.75, linewidth=0, zorder=1)

        # ---- 散点 ----
        if len(nd) > 0:
            _scatter_on_half_violin(ax, cx, nd, "left", BEAN_CMAP_N, rng)
        if len(fd) > 0:
            _scatter_on_half_violin(ax, cx, fd, "right", BEAN_CMAP_F, rng)

        # ---- 统计量（白色均值条 + I-whisker）----
        if len(nd) == 0 and len(fd) == 0:
            continue

        def _stats(arr):
            if len(arr) == 0:
                return 0.0, 0.0, 0.0
            return float(np.mean(arr)), float(np.quantile(arr, 0.25)), float(np.quantile(arr, 0.75))

        nm, nq1, nq3 = _stats(nd)
        fm, fq1, fq3 = _stats(fd)

        # 白色均值条 + I-whisker（左半：正常）
        if len(nd) > 0:
            bl, br = cx - BEAN_HALF_WIDTH * 0.88, cx
            ax.hlines(nm, bl, br, colors='white', linewidths=3.0, zorder=5)
            wpos = cx - BEAN_HALF_WIDTH * 0.44
            whw = BEAN_HALF_WIDTH * 0.22
            ax.vlines(wpos, nq1, nq3, colors='white', linewidths=1.8, zorder=5)
            ax.hlines(nq1, wpos - whw, wpos + whw, colors='white', linewidths=1.8, zorder=5)
            ax.hlines(nq3, wpos - whw, wpos + whw, colors='white', linewidths=1.8, zorder=5)
            ax.text(cx - BEAN_HALF_WIDTH * 0.50, nm, f'{nm:.3g}',
                    ha='right', va='center', fontsize=9.5, fontweight='bold',
                    color='#1a5276', zorder=6)

        # 白色均值条 + I-whisker（右半：故障）
        if len(fd) > 0:
            bl_f, br_f = cx, cx + BEAN_HALF_WIDTH * 0.88
            ax.hlines(fm, bl_f, br_f, colors='white', linewidths=3.0, zorder=5)
            wpos_f = cx + BEAN_HALF_WIDTH * 0.44
            whw_f = BEAN_HALF_WIDTH * 0.22
            ax.vlines(wpos_f, fq1, fq3, colors='white', linewidths=1.8, zorder=5)
            ax.hlines(fq1, wpos_f - whw_f, wpos_f + whw_f, colors='white', linewidths=1.8, zorder=5)
            ax.hlines(fq3, wpos_f - whw_f, wpos_f + whw_f, colors='white', linewidths=1.8, zorder=5)
            ax.text(cx + BEAN_HALF_WIDTH * 0.50, fm, f'{fm:.3g}',
                    ha='left', va='center', fontsize=9.5, fontweight='bold',
                    color='#922b21', zorder=6)

    # ---- X 轴刻度标签 ----
    x_labels = [f"{BEAN_PARAM_LABELS[i]}\n{BEAN_PARAM_UNITS[i]}" for i in range(BEAN_N_PARAMS)]
    ax.set_xticks(xc)
    ax.set_xticklabels(x_labels, fontsize=12, fontweight='bold')
    ax.set_xlim(xc[0] - BEAN_HALF_WIDTH - 0.25, xc[-1] + BEAN_HALF_WIDTH + 0.25)
    ax.set_ylim(y_lim)

    # ---- 坐标轴样式 ----
    for sp in ax.spines.values():
        sp.set_linewidth(1.8)
        sp.set_color('black')
        sp.set_visible(True)
    ax.tick_params(axis='both', which='major', direction='out',
                   length=5, width=1.8, labelsize=11)
    ax.tick_params(axis='y', labelsize=10)
    ax.grid(False)
    ax.set_ylabel("Value", fontsize=12, fontweight='bold')
    ax.set_xlabel("")

    # ---- 图例 ----
    from matplotlib.patches import Patch as MplPatch
    leg = ax.legend(handles=[
        MplPatch(facecolor=BEAN_COLOR_N_V, edgecolor=BEAN_COLOR_N_S, label="Normal", alpha=0.75),
        MplPatch(facecolor=BEAN_COLOR_F_V, edgecolor=BEAN_COLOR_F_S, label="Fault", alpha=0.75),
    ], loc='upper right', frameon=True, edgecolor='#cccccc',
       fontsize=12, framealpha=0.95)
    plt.setp(leg.get_texts(), fontweight='bold')

    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
    plt.tight_layout()
    _save_png_svg(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"ECM bean chart saved: {out_path}")
    # ★ 导出豆荚图数据
    _save_plot_data(
        out_path.replace(".png", "_data.xlsx"),
        **{f"{k}_normal": data_n[k] for k in BEAN_PARAM_KEYS},
        **{f"{k}_fault": data_f[k] for k in BEAN_PARAM_KEYS},
    )


def generate_ecm_fit_plots(
    model, device: torch.device, args,
    train_data, val_normal_data, val_fault_data,
    test_normal_data, test_fault_data, out_dir: str,
    max_fit_files: Optional[int] = None,
) -> None:
    """批量生成 ECM 电压/阻抗拟合图 + 豆荚图（批量推理优化版）。

    优化策略：
    1. 合并前向传播 —— 一次 forward_with_physics 同时收集电压、阻抗、ECM 参数，
       存入缓存供三张图共用，消除原版 3 次重复推理。
    2. 批量 GPU 推理 —— 将同一文件的多个窗口打包成 batch（默认 128），
       替代逐窗口 batch_size=1 的低效模式。
    3. 豆荚图 ECM 参数直接复用缓存，不再单独逐窗口重复推理。
    """
    base = os.path.join(out_dir, "physics_params")

    # ---- 阶段 1：定义分组并排除搁置段 ----
    group_defs = [
        ("train_normal", train_data),
        ("valid_normal", val_normal_data),
        ("valid_fault", val_fault_data),
        ("test_normal", test_normal_data),
        ("fault", test_fault_data),
    ]
    groups: List[Tuple[str, List[FileData]]] = []
    for gname, gfiles in group_defs:
        gfiles = _exclude_resting_filedata(gfiles or [])
        if gfiles:
            groups.append((gname, gfiles))

    if not groups:
        print("No files for ECM fit plots after excluding resting segments.")
        return

    fit_plots_only = getattr(args, "ecm_fit_plots_only", False)
    all_cache: Dict[str, Dict[str, dict]] = {}
    if fit_plots_only:
        print("  Skipping batched ECM parameter extraction and bean plot (--ecm_fit_plots_only=True).")
    else:
        # ---- 阶段 2：批量提取 ECM 五参数（豆荚图专用）----
        print("  Extracting ECM params (batched, for bean plot)...")
        for gname, gfiles in groups:
            print(f"    Extracting {gname} ({len(gfiles)} files)...", end=" ", flush=True)
            all_cache[gname] = _extract_ecm_all_batched(
                model, gfiles, args.seq_len, args.stride, device,
            )
            n_windows = sum(len(d["times"]) for d in all_cache[gname].values())
            print(f"done ({n_windows} windows)")

    # ---- 阶段 3：逐文件全序列 ECM 仿真绘图（GRU 隐状态 + V1/V2 延续）----
    remaining_fit_files = max_fit_files if max_fit_files is not None and max_fit_files >= 0 else None
    if remaining_fit_files is not None:
        print(f"  Limiting per-file ECM fit plots to {remaining_fit_files} file(s).")

    for gname, gfiles in groups:
        if remaining_fit_files is not None:
            if remaining_fit_files <= 0:
                break
            plot_files = gfiles[:remaining_fit_files]
            remaining_fit_files -= len(plot_files)
        else:
            plot_files = gfiles
        if not plot_files:
            continue
        print(f"  ECM voltage + impedance fit: {gname} ({len(plot_files)}/{len(gfiles)} files)")
        _plot_ecm_fit_direct(model, plot_files, device, base, gname)


    if fit_plots_only:
        return

    # ---- 阶段 4：豆荚图（ECM 参数直接复用缓存，无需再跑模型）----
    normal_groups = ["train_normal", "valid_normal", "test_normal"]
    fault_groups = ["valid_fault", "fault"]

    np_merged: Dict[str, List[float]] = {k: [] for k in BEAN_PARAM_KEYS}
    fp_merged: Dict[str, List[float]] = {k: [] for k in BEAN_PARAM_KEYS}

    for gname, cache in all_cache.items():
        target = np_merged if gname in normal_groups else fp_merged if gname in fault_groups else None
        if target is None:
            continue
        for fname, data in cache.items():
            ep = data.get("ecm_params", {})
            for k in BEAN_PARAM_KEYS:
                arr = ep.get(k)
                if arr is not None and len(arr) > 0:
                    target[k].extend(arr[~np.isnan(arr)].tolist())

    np_final = {k: np.array(v, dtype=np.float64) for k, v in np_merged.items()}
    fp_final = {k: np.array(v, dtype=np.float64) for k, v in fp_merged.items()}

    if len(np_final.get("R0", [])) > 0 and len(fp_final.get("R0", [])) > 0:
        print(f"  ECM bean chart: normal ({len(np_final['R0'])} windows) vs fault ({len(fp_final['R0'])} windows)")
        bean_path = os.path.join(base, "ecm_bean_normal_vs_fault.png")
        plot_ecm_bean_normal_vs_fault(np_final, fp_final, bean_path)
    else:
        print("  ECM bean chart skipped (insufficient data).")
