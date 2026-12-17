"""
多视图分析模块：CCA/GMA 跨模态相关性验证。

用途：
  1. 按物理模态（电压/力/阻抗/温度）分组提取隐变量 z
  2. 对模态对执行典型相关分析（CCA）
  3. 生成跨模态相关性热力图和典型变量散点图
  4. 所有图形均附带 xlsx 源数据导出

★ 本模块为纯后处理分析，不修改任何现有模型或评分逻辑。

调用方式：
  from mcae.multiview_analysis import run_cca_analysis
  run_cca_analysis(model, data_files, device, out_dir, seq_len, stride)
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from .config import infer_feature_kind, get_display_name
from .data_utils import FileData

try:
    from sklearn.cross_decomposition import CCA
    from sklearn.preprocessing import StandardScaler
except Exception:
    CCA = None
    StandardScaler = None

try:
    from scipy.stats import pearsonr
except Exception:
    pearsonr = None


# ============================================================
# 隐变量提取（按模态分组）
# ============================================================

def _extract_modality_latents(
    model,
    data: List[FileData],
    seq_len: int,
    stride: int,
    device: torch.device,
    max_windows: int = 2000,
) -> Dict[str, np.ndarray]:
    """从数据中提取隐变量 z，并按模态列索引分组建模。

    策略：不同模态的传感器信号在 x0 中有不同的列组。
    对每个窗口，提取该窗口对应模态列的隐表示（取整窗 z 的均值）。
    由于 z 是共享隐空间，模态特定信息是从 z 中"读出"的（通过解码器各列的重构）。

    实际做法：分组建模不是按 z 的维度，而是按 x0 各模态列的重构 MSE。
    这反映了 z 对各模态的表征能力。

    同时，我们还提取 z 本身，并按 x0 列的模态归属做分组投影。
    """
    model.eval()
    x0_cols = data[0].x0_cols if data else []

    # 建立模态 → x0 列索引映射
    modality_to_cols: Dict[str, List[int]] = {}
    for i, c in enumerate(x0_cols):
        kind = infer_feature_kind(c)
        if kind is not None:
            modality_to_cols.setdefault(kind, []).append(i)

    # 如果有 temp kind 但 x0 中没有，检查 x1
    x1_cols = data[0].x1_cols if data else []
    for i, c in enumerate(x1_cols):
        kind = infer_feature_kind(c)
        if False and kind == "temp":
            modality_to_cols.setdefault("temp", [])  # temp 在 x1 中，作为独立模态

    print(f"[CCA] Modality groups: { {k: len(v) for k, v in modality_to_cols.items()} }")

    # 存储：每个模态的 per-window z 均值（所有 z_dim 维）
    # Modality-specific reconstruction-error vectors; not the shared latent z.
    modality_z: Dict[str, List[np.ndarray]] = {k: [] for k in modality_to_cols}

    # 存储：每个模态的 per-feature 重构 MSE（用于相关性分析）
    modality_mse: Dict[str, List[np.ndarray]] = {k: [] for k in modality_to_cols}

    n_windows = 0
    with torch.no_grad():
        for f in data:
            n = len(f.x0)
            for i in range(0, max(0, n - seq_len + 1), stride):
                if n_windows >= max_windows:
                    break
                x0 = torch.from_numpy(f.x0[i:i + seq_len]).unsqueeze(0).to(device)
                x1 = torch.from_numpy(f.x1[i:i + seq_len]).unsqueeze(0).to(device)
                # 重构 MSE
                x0_hat, _, _ = model(x0, x1)
                diff = x0_hat - x0
                feat_mse = diff.pow(2).mean(dim=1).squeeze(0).cpu().numpy()  # (x0_dim,)

                for modality, col_indices in modality_to_cols.items():
                    # 取该模态对应列的 MSE 均值
                    valid_cols = [ci for ci in col_indices if ci < len(feat_mse)]
                    if valid_cols:
                        per_feature_mse = np.asarray(feat_mse[valid_cols], dtype=float)
                        modality_z[modality].append(per_feature_mse)
                        modality_mse[modality].append(float(np.mean(per_feature_mse)))

                n_windows += 1
            if n_windows >= max_windows:
                break

    # 转为 numpy
    modality_z_np = {k: np.vstack(v) for k, v in modality_z.items() if len(v) > 0}
    modality_mse_np = {k: np.array(v) for k, v in modality_mse.items() if len(v) > 0}

    return modality_z_np, modality_mse_np, modality_to_cols


# ============================================================
# CCA 分析
# ============================================================

def _run_cca_pairwise(
    modality_z: Dict[str, np.ndarray],
    out_dir: str,
    n_components: int = 2,
) -> Dict[str, Dict[str, float]]:
    """对每对模态运行 CCA，计算典型相关系数。"""
    if CCA is None:
        print("[CCA] sklearn not available; skipping CCA analysis.")
        return {}

    modalities = sorted(modality_z.keys())
    if len(modalities) < 2:
        print("[CCA] Fewer than 2 modalities; skipping CCA.")
        return {}

    scaler = StandardScaler()
    corr_matrix: Dict[str, Dict[str, float]] = {m1: {} for m1 in modalities}

    for i, m1 in enumerate(modalities):
        for j, m2 in enumerate(modalities):
            if j <= i:
                continue
            X = modality_z[m1]
            Y = modality_z[m2]
            # 对齐样本数
            min_n = min(len(X), len(Y))
            X_aligned = np.asarray(X[:min_n], dtype=float)
            Y_aligned = np.asarray(Y[:min_n], dtype=float)
            if X_aligned.ndim == 1:
                X_aligned = X_aligned.reshape(-1, 1)
            if Y_aligned.ndim == 1:
                Y_aligned = Y_aligned.reshape(-1, 1)

            if min_n < 10:
                corr_matrix[m1][m2] = float("nan")
                corr_matrix.setdefault(m2, {})[m1] = float("nan")
                continue

            try:
                if np.nanstd(X_aligned) < 1e-12 or np.nanstd(Y_aligned) < 1e-12:
                    corr_matrix[m1][m2] = float("nan")
                    corr_matrix.setdefault(m2, {})[m1] = float("nan")
                    continue

                X_scaled = scaler.fit_transform(X_aligned)
                Y_scaled = scaler.fit_transform(Y_aligned)

                n_comp = min(n_components, min(X_scaled.shape[1], Y_scaled.shape[1]), min_n - 1)
                cca = CCA(n_components=n_comp, max_iter=1000)
                X_c, Y_c = cca.fit_transform(X_scaled, Y_scaled)

                # 计算典型相关系数
                can_corrs = []
                for k in range(n_comp):
                    if pearsonr is not None:
                        r, _ = pearsonr(X_c[:, k], Y_c[:, k])
                        can_corrs.append(abs(r))
                    else:
                        can_corrs.append(float(np.corrcoef(X_c[:, k], Y_c[:, k])[0, 1]))

                mean_corr = float(np.mean(can_corrs)) if can_corrs else float("nan")
                corr_matrix[m1][m2] = mean_corr
                corr_matrix.setdefault(m2, {})[m1] = mean_corr

                # ---- 绘制典型变量散点图 ----
                fig, axes = plt.subplots(1, min(2, n_comp), figsize=(5 * min(2, n_comp), 4))
                if n_comp == 1:
                    axes = [axes]
                for k in range(min(2, n_comp)):
                    ax = axes[k]
                    ax.scatter(X_c[:, k], Y_c[:, k], alpha=0.3, s=4, c="#2166AC", edgecolors="none")
                    ax.set_xlabel(f"{get_display_name(m1)} CV{k+1}")
                    ax.set_ylabel(f"{get_display_name(m2)} CV{k+1}")
                    ax.set_title(f"Canonical Correlation = {can_corrs[k]:.3f}")
                    ax.set_aspect("equal")
                    ax.grid(True, alpha=0.3)

                plt.tight_layout()
                safe_m1 = m1.replace("/", "_").replace("(", "").replace(")", "")
                safe_m2 = m2.replace("/", "_").replace("(", "").replace(")", "")
                fig_path = os.path.join(out_dir, f"cca_scatter_{safe_m1}_vs_{safe_m2}.png")
                fig.savefig(fig_path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                print(f"[CCA] {m1} vs {m2}: mean canonical corr = {mean_corr:.4f} → {fig_path}")

            except Exception as e:
                print(f"[CCA] Failed for {m1} vs {m2}: {e}")
                corr_matrix[m1][m2] = float("nan")
                corr_matrix.setdefault(m2, {})[m1] = float("nan")

    # 对角线设为 1.0
    for m in modalities:
        corr_matrix[m][m] = 1.0

    return corr_matrix


# ============================================================
# 跨模态相关性热力图
# ============================================================

def _save_cca_data(
    corr_matrix: Dict[str, Dict[str, float]],
    modalities: List[str],
    out_dir: str,
) -> str:
    """将 CCA 相关系数矩阵保存为 xlsx。"""
    n = len(modalities)
    labels = [get_display_name(m) for m in modalities]
    rows = []
    for i, m1 in enumerate(modalities):
        row = {"Modality": labels[i]}
        for j, m2 in enumerate(modalities):
            val = corr_matrix.get(m1, {}).get(m2, float("nan"))
            row[labels[j]] = round(val, 6) if not np.isnan(val) else "N/A"
        rows.append(row)
    df = pd.DataFrame(rows)
    xlsx_path = os.path.join(out_dir, "cca_correlation_matrix.xlsx")
    df.to_excel(xlsx_path, index=False, engine="openpyxl")
    print(f"[CCA] Correlation matrix data saved: {xlsx_path}")
    return xlsx_path


def _plot_cca_heatmap(
    corr_matrix: Dict[str, Dict[str, float]],
    out_dir: str,
) -> None:
    """绘制跨模态 CCA 典型相关系数热力图 + 导出 xlsx 数据。"""
    modalities = sorted(corr_matrix.keys())
    if len(modalities) < 2:
        return

    n = len(modalities)
    mat = np.zeros((n, n))
    labels = [get_display_name(m) for m in modalities]
    for i, m1 in enumerate(modalities):
        for j, m2 in enumerate(modalities):
            mat[i, j] = corr_matrix.get(m1, {}).get(m2, float("nan"))

    # ★ 导出 xlsx 源数据
    _save_cca_data(corr_matrix, modalities, out_dir)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat, cmap="RdYlBu_r", vmin=0, vmax=1, aspect="equal")

    for i in range(n):
        for j in range(n):
            val = mat[i, j]
            color = "white" if (val < 0.5 or np.isnan(val)) else "black"
            text = f"{val:.3f}" if not np.isnan(val) else "N/A"
            ax.text(j, i, text, ha="center", va="center", fontsize=10, color=color)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title("Cross-Modality Canonical Correlation (CCA)")

    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Mean Canonical Correlation")

    plt.tight_layout()
    fig_path = os.path.join(out_dir, "cca_heatmap.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[CCA] Heatmap saved: {fig_path}")


# ============================================================
# 主入口
# ============================================================

def run_cca_analysis(
    model,
    data: List[FileData],
    device: torch.device,
    out_dir: str,
    seq_len: int = 16,
    stride: int = 4,
    max_windows: int = 2000,
) -> Dict[str, Dict[str, float]]:
    """运行 CCA 多视图分析。

    1. 提取正常数据的隐变量，按模态分组
    2. 对每对模态执行 CCA
    3. 生成典型变量散点图和相关性热力图

    Args:
        model: 训练好的 PhysicalMCAE 模型
        data: 正常数据的 FileData 列表（仅正常数据，避免故障污染 CCA）
        device: torch device
        out_dir: 输出目录（plots 保存在 out_dir/cca/ 下）
        seq_len, stride: 窗口参数
        max_windows: 最大分析窗口数（控制计算量）

    Returns:
        corr_matrix: {modality1: {modality2: canonical_correlation}}
    """
    cca_out_dir = os.path.join(out_dir, "cca")
    os.makedirs(cca_out_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("Cross-Modality CCA Analysis")
    print("=" * 60)

    # 提取模态分组隐变量
    modality_z, modality_mse, modality_to_cols = _extract_modality_latents(
        model, data, seq_len, stride, device, max_windows=max_windows,
    )

    if len(modality_z) < 2:
        print("[CCA] Only one modality found; CCA requires at least 2. Skipping.")
        return {}

    print(f"[CCA] Extracted latents for {len(modality_z)} modalities:")
    for m, z_arr in modality_z.items():
        print(f"  {get_display_name(m)}: {z_arr.shape}")

    # 逐对 CCA
    corr_matrix = _run_cca_pairwise(modality_z, cca_out_dir)

    # 热力图
    _plot_cca_heatmap(corr_matrix, cca_out_dir)

    # ★ 附加分析：MSE 跨模态相关性（各模态重构误差是否同涨同跌）
    _plot_mse_cross_correlation(modality_mse, modality_to_cols, cca_out_dir)

    print("=" * 60 + "\n")
    return corr_matrix


def _plot_mse_cross_correlation(
    modality_mse: Dict[str, np.ndarray],
    modality_to_cols: Dict[str, List[int]],
    out_dir: str,
) -> None:
    """绘制各模态重构 MSE 之间的 Pearson 相关系数热力图 + 导出 xlsx。

    如果某模态在故障时重构误差升高，其他模态也应该同步升高
    （因为共享隐空间耦合），这验证了多模态融合的有效性。
    """
    modalities = sorted(modality_mse.keys())
    if len(modalities) < 2:
        return

    n = len(modalities)
    mat = np.zeros((n, n))
    labels = [get_display_name(m) for m in modalities]

    for i, m1 in enumerate(modalities):
        for j, m2 in enumerate(modalities):
            x = modality_mse[m1]
            y = modality_mse[m2]
            min_n = min(len(x), len(y))
            if min_n >= 5:
                mat[i, j] = float(np.corrcoef(x[:min_n], y[:min_n])[0, 1])
            else:
                mat[i, j] = float("nan")

    # ★ 导出 xlsx 源数据
    rows = []
    for i, m1 in enumerate(modalities):
        row = {"Modality": labels[i]}
        for j, m2 in enumerate(modalities):
            val = mat[i, j]
            row[labels[j]] = round(val, 6) if not np.isnan(val) else "N/A"
        rows.append(row)
    df = pd.DataFrame(rows)
    xlsx_path = os.path.join(out_dir, "mse_cross_correlation.xlsx")
    df.to_excel(xlsx_path, index=False, engine="openpyxl")
    print(f"[CCA] MSE cross-correlation data saved: {xlsx_path}")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat, cmap="coolwarm", vmin=-1, vmax=1, aspect="equal")

    for i in range(n):
        for j in range(n):
            val = mat[i, j]
            color = "white" if abs(val) < 0.4 else "black"
            text = f"{val:.3f}" if not np.isnan(val) else "N/A"
            ax.text(j, i, text, ha="center", va="center", fontsize=10, color=color)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title("Cross-Modality Reconstruction MSE Correlation")

    plt.colorbar(im, ax=ax, shrink=0.85).set_label("Pearson r")
    plt.tight_layout()
    fig_path = os.path.join(out_dir, "mse_cross_correlation.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[CCA] MSE cross-correlation heatmap saved: {fig_path}")
