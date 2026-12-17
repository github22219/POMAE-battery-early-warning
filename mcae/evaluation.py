"""评估与打分：逐文件评分、阈值判定、结果导出。

评分策略（v2）：
- 基线归一化 MSE：每个特征的当前窗口 MSE ÷ 该特征在正常训练集上的中位 MSE
  → score_j = mse_j / baseline_j，正常 ≈ 1.0，异常 ≫ 1.0
- 可选 KL 散度辅助：潜空间分布偏移作为独立诊断指标
"""

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .data_utils import FileData
from .config import infer_feature_kind


def _impedance_frequency_tag(col: str) -> Optional[str]:
    text = str(col).strip().lower().replace(" ", "")
    match = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)hz(?![a-z])", text)
    if not match:
        return None
    value = match.group(1)
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return f"{value}hz"


def _score_feature_mask(model_cols: List[str], file_cols: List[str], dim: int) -> np.ndarray:
    """Keep channels whose semantic role and impedance frequency match."""
    mask = np.ones(dim, dtype=bool)
    if len(model_cols) != dim or len(file_cols) != dim:
        return mask
    for idx, (model_col, file_col) in enumerate(zip(model_cols, file_cols)):
        model_role = infer_feature_kind(model_col)
        file_role = infer_feature_kind(file_col)
        if model_role is not None and file_role is not None and model_role != file_role:
            mask[idx] = False
            continue
        if model_role in {"rez", "phase"}:
            model_freq = _impedance_frequency_tag(model_col)
            file_freq = _impedance_frequency_tag(file_col)
            if model_freq is not None and file_freq is not None and model_freq != file_freq:
                mask[idx] = False
    if not mask.any():
        mask[:] = True
    return mask


def _reconstruction_diff(
    x0_hat: torch.Tensor,
    x0: torch.Tensor,
    cols: List[str],
    score_mode: str = "level",
) -> torch.Tensor:
    """Return reconstruction residuals for the selected scoring mode."""
    score_mode = str(score_mode or "level").lower()
    if score_mode == "level":
        return x0_hat - x0

    if score_mode not in {"window_delta_vp", "window_delta_all"}:
        raise ValueError(
            "score_mode must be one of: level, window_delta_vp, window_delta_all"
        )

    diff = x0_hat - x0
    pred_delta = x0_hat - x0_hat[:, 0:1, :]
    true_delta = x0 - x0[:, 0:1, :]
    delta_diff = pred_delta - true_delta

    if score_mode == "window_delta_all":
        return delta_diff

    dim = x0.shape[-1]
    mask = np.zeros(dim, dtype=bool)
    if len(cols) == dim:
        for idx, col in enumerate(cols):
            if infer_feature_kind(col) in {"voltage", "force"}:
                mask[idx] = True
    if mask.any():
        tensor_mask = torch.as_tensor(mask, dtype=torch.bool, device=x0.device)
        diff = diff.clone()
        diff[:, :, tensor_mask] = delta_diff[:, :, tensor_mask]
    return diff


def _consecutive_exceedance_mask(
    values: np.ndarray,
    threshold: float,
    min_consecutive: int = 2,
) -> np.ndarray:
    """Keep complete runs meeting the outputs_0701_120144 persistence rule."""
    mask = values > threshold
    if len(mask) == 0 or min_consecutive <= 1:
        return mask
    cleaned = np.zeros_like(mask, dtype=bool)
    i = 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < len(mask) and mask[j]:
            j += 1
        if j - i >= min_consecutive:
            cleaned[i:j] = True
        i = j
    return cleaned


# ============================================================
# 基线统计：从正常训练数据中统计每个特征的重构误差分布
# ============================================================

def compute_recon_baseline(
    model,
    train_data: List[FileData],
    seq_len: int,
    stride: int,
    device: torch.device,
    percentile_low: float = 50.0,
    percentile_high: float = 75.0,
    score_mode: str = "level",
) -> Dict[str, np.ndarray]:
    """在正常训练数据上逐窗口运行模型，统计每个特征的 MSE 基线。

    返回:
        baseline_median: (x0_dim,)  每个特征的中位 MSE（"正常水平"）
        baseline_iqr:    (x0_dim,)  每个特征的 IQR（用于鲁棒缩放）
        baseline_p95:    (x0_dim,)  每个特征的 P95 MSE（参考上限）

    用法：
        score_j = mse_j / baseline_median_j
        正常数据 score_j ≈ 1.0，故障数据显著 > 1.0
    """
    model.eval()
    all_feat_mse: List[np.ndarray] = []

    with torch.no_grad():
        for f in train_data:
            n = len(f.x0)
            for i in range(0, max(0, n - seq_len + 1), stride):
                x0 = torch.from_numpy(f.x0[i:i + seq_len]).unsqueeze(0).to(device)
                x1 = torch.from_numpy(f.x1[i:i + seq_len]).unsqueeze(0).to(device)
                x0_hat, _, _ = model(x0, x1)
                diff = _reconstruction_diff(x0_hat, x0, f.x0_cols, score_mode)
                feat_mse = diff.pow(2).mean(dim=1).squeeze(0).cpu().numpy()
                all_feat_mse.append(feat_mse)

    if not all_feat_mse:
        raise RuntimeError("compute_recon_baseline: 训练数据为空，无法统计基线。")

    all_feat_mse = np.array(all_feat_mse)  # (N_windows, x0_dim)

    baseline_median = np.percentile(all_feat_mse, percentile_low, axis=0)
    baseline_q75 = np.percentile(all_feat_mse, percentile_high, axis=0)
    baseline_q25 = np.percentile(all_feat_mse, 25.0, axis=0)
    baseline_iqr = baseline_q75 - baseline_q25
    baseline_p95 = np.percentile(all_feat_mse, 95.0, axis=0)

    # 防止除零
    baseline_median = np.maximum(baseline_median, 1e-12)
    baseline_q75 = np.maximum(baseline_q75, 1e-12)
    baseline_iqr = np.maximum(baseline_iqr, 1e-12)
    baseline_p95 = np.maximum(baseline_p95, 1e-12)

    print(
        f"Reconstruction baseline computed from {len(all_feat_mse)} windows "
        f"(score_mode={score_mode}):"
    )
    for j in range(len(baseline_median)):
        print(f"  Feature[{j}]: median_MSE={baseline_median[j]:.6f}, "
              f"IQR={baseline_iqr[j]:.6f}, P95={baseline_p95[j]:.6f}")

    return {
        "median": baseline_median,
        "p75": baseline_q75,
        "iqr": baseline_iqr,
        "p95": baseline_p95,
    }


# ============================================================
# 逐文件评分
# ============================================================

def score_file(
    model,
    f: FileData,
    seq_len: int,
    stride: int,
    device: torch.device,
    causal_score_smoothing: bool = True,
    baseline: Optional[Dict[str, np.ndarray]] = None,
    score_mode: str = "level",
    startup_baseline_seconds: float = 0.0,
    startup_baseline_percentile: float = 50.0,
    startup_baseline_max_multiplier: float = 3.0,
) -> Dict:
    """对单个文件逐窗口评分，返回平滑后的异常得分序列。

    Args:
        baseline: 由 compute_recon_baseline() 返回的字典。
                  若提供，评分 = mean_j(mse_j / baseline_median_j)，即各特征
                  相对于正常水平的异常倍率均值。量纲统一、可比。
                  若不提供（向后兼容），评分 = mean_j(mse_j)，即 z-score 空间 MSE。
    """
    model.eval()
    scores = []        # 聚合后的窗口得分
    times = []
    per_feature_raw = []    # 原始 per-feature MSE（z-score 空间）
    per_feature_norm = []   # 基线归一化后的 per-feature 异常倍率
    feature_values = []     # 窗口内的特征均值（原始值）

    use_startup_baseline = (
        np.isfinite(float(startup_baseline_seconds))
        and float(startup_baseline_seconds) > 0
    )
    has_baseline = (baseline is not None and "median" in baseline) and not use_startup_baseline
    model_x0_cols = list(getattr(model, "x0_cols", []) or [])
    score_mask = _score_feature_mask(model_x0_cols, f.x0_cols, f.x0.shape[1])

    with torch.no_grad():
        n = len(f.x0)
        for i in range(0, max(0, n - seq_len + 1), stride):
            x0 = torch.from_numpy(f.x0[i:i + seq_len]).unsqueeze(0).to(device)
            x1 = torch.from_numpy(f.x1[i:i + seq_len]).unsqueeze(0).to(device)
            x0_hat, _, _ = model(x0, x1)

            diff = _reconstruction_diff(x0_hat, x0, f.x0_cols, score_mode)
            feat_mse = diff.pow(2).mean(dim=1).squeeze(0).cpu().numpy()  # (x0_dim,)
            feat_val = x0.mean(dim=1).squeeze(0).cpu().numpy()
            per_feature_raw.append(feat_mse)

            if has_baseline:
                # 基线归一化：每个特征的 MSE ÷ 正常基线中位数
                feat_ratio = feat_mse / baseline["median"]
                per_feature_norm.append(feat_ratio)
                window_score = float(np.mean(feat_ratio[score_mask]))
            else:
                # 向后兼容：z-score 空间 MSE 均值
                per_feature_norm.append(feat_mse)
                window_score = float(np.mean(feat_mse[score_mask]))

            scores.append(window_score)
            times.append(f.time[i + seq_len - 1])
            feature_values.append(feat_val)

    if use_startup_baseline and per_feature_raw:
        t0 = float(times[0])
        cutoff = t0 + float(startup_baseline_seconds)
        startup_mask = np.asarray(times, dtype=float) <= cutoff
        startup_mse = np.asarray(per_feature_raw, dtype=float)[startup_mask]
        if len(startup_mse) > 0:
            percentile = float(startup_baseline_percentile)
            percentile = min(max(percentile, 1.0), 99.0)
            startup_denominator = np.maximum(
                np.percentile(startup_mse, percentile, axis=0), 1e-12
            )
            # The short startup segment may be unusually easy to reconstruct.
            # Never let it create a smaller denominator than the normal-training
            # baseline, otherwise scores and the calibrated tau can explode.
            if baseline is not None and "median" in baseline:
                global_denominator = np.asarray(baseline["median"], dtype=float)
                median = np.maximum(startup_denominator, global_denominator)
                max_multiplier = max(float(startup_baseline_max_multiplier), 1.0)
                median = np.minimum(median, global_denominator * max_multiplier)
            else:
                median = startup_denominator
            # Rebuild normalized feature traces from the already computed MSEs;
            # no second model pass is needed.
            raw_mse = np.asarray(per_feature_raw, dtype=float)
            per_feature_norm = [x / median for x in raw_mse]
            scores = [float(np.mean(x[score_mask])) for x in per_feature_norm]

    # ---- 平滑 ----
    raw_scores = np.array(scores)
    if len(raw_scores) > 5:
        smoothed_scores = (
            pd.Series(raw_scores)
            .rolling(window=5, min_periods=1, center=not causal_score_smoothing)
            .mean()
            .rolling(window=3, min_periods=1, center=not causal_score_smoothing)
            .median()
            .to_numpy()
        )
    else:
        smoothed_scores = raw_scores

    result = {
        "errors": smoothed_scores,
        "times": np.array(times),
        "per_feature": np.array(per_feature_norm),  # 基线归一化后的倍率（或原始 MSE）
        "per_feature_raw": np.array(per_feature_raw),  # 始终保留原始 z-score MSE
        "feature_values": np.array(feature_values),
    }
    return result


def aggregate_score(errors: np.ndarray, p: float) -> float:
    """Top-p 聚合：取最大 p 比例误差的均值作为文件级得分。"""
    if len(errors) == 0:
        return 0.0
    k = max(1, int(len(errors) * p))
    top = np.sort(errors)[-k:]
    return float(top.mean())


def save_results(results: List[Dict], out_path: str) -> None:
    """将结果字典列表保存为 Excel。"""
    df = pd.DataFrame(results)
    df.to_excel(out_path, index=False)


def extract_true_pred_for_model(
    model,
    data: List[FileData],
    seq_len: int,
    stride: int,
    device: torch.device,
    denormalize: bool = False,
):
    """提取所有文件的真实值与预测值（用于拟合精度分析）。"""
    true_vals = []
    pred_vals = []
    model.eval()
    with torch.no_grad():
        for f in data:
            n = len(f.x0)
            if n == 0:
                continue

            f_true = []
            f_pred = []
            for i in range(0, max(0, n - seq_len + 1), stride):
                x0 = torch.from_numpy(f.x0[i:i + seq_len]).unsqueeze(0).to(device).float()
                x1 = torch.from_numpy(f.x1[i:i + seq_len]).unsqueeze(0).to(device).float()
                x0_hat, _, _ = model(x0, x1)
                f_true.append(x0.view(-1, x0.size(-1)).cpu().numpy())
                f_pred.append(x0_hat.view(-1, x0_hat.size(-1)).cpu().numpy())

            if f_true:
                f_true = np.concatenate(f_true, axis=0)
                f_pred = np.concatenate(f_pred, axis=0)
                if denormalize and f.x0_mean is not None and f.x0_std is not None:
                    f_true = f_true * f.x0_std + f.x0_mean
                    f_pred = f_pred * f.x0_std + f.x0_mean
                    if f.x0_baseline is not None:
                        f_true = f_true + f.x0_baseline
                        f_pred = f_pred + f.x0_baseline
                true_vals.append(f_true)
                pred_vals.append(f_pred)

    if len(true_vals) > 0:
        return np.concatenate(true_vals, axis=0), np.concatenate(pred_vals, axis=0)
    return np.array([]), np.array([])
