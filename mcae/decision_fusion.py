"""
D-S 证据理论决策融合模块。

★ 重要说明：本模块为附加分析层，不修改任何现有评分/决策逻辑。
  - mcae/evaluation.py 中的 score_file() 保持原样不变
  - main.py 中的阈值判定（τ = μ+3σ）保持原样不变
  - score_file_with_fusion() 是独立的新函数，仅在显式调用时运行
  - 融合结果仅用于对比分析和可视化，不影响原有的 results_*.xlsx 输出

将 POMAE 的三层诊断信号融合为统一信念分配：
  - 证据源 1：基线归一化重构误差（数据驱动 OOD）
  - 证据源 2：KL 散度（统计 OOD）
  - 证据源 3：ECM 物理参数漂移（物理 OOD）

Dempster-Shafer 组合规则：
  m_combined(A) = Σ_{B∩C=A} m1(B)·m2(C) / (1 - K)
  其中 K = Σ_{B∩C=∅} m1(B)·m2(C) 为冲突系数

识别框架：Θ = {Normal, Anomaly}
每个证据源输出 mass 函数：m({Normal}), m({Anomaly}), m(Θ)
m(Θ) 代表"不确定"（即既可能是正常也可能是异常）。
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from .config import get_display_name
from .data_utils import FileData
from .evaluation import _reconstruction_diff

try:
    from scipy.stats import gaussian_kde
except Exception:
    gaussian_kde = None


# ============================================================
# 证据源 1：重构误差 → mass 函数
# ============================================================

def _recon_error_to_mass(
    recon_score: float,
    baseline_mu: float = 1.0,
    baseline_sigma: float = 0.3,
) -> Tuple[float, float, float]:
    """将基线归一化重构误差转换为 mass 函数。

    设计原理：
    - 正常数据 recon_score ≈ 1.0（mse / baseline_median ≈ 1.0）
    - 异常数据 recon_score ≫ 1.0
    - 使用 sigmoid 函数平滑映射到 [0, 1]

    Args:
        recon_score: 基线归一化后的重构得分（当前窗口）
        baseline_mu: 正常训练集上 recon_score 的均值
        baseline_sigma: 正常训练集上 recon_score 的标准差

    Returns:
        (m_Normal, m_Anomaly, m_Uncertain)
    """
    # 偏离正常水平的 σ 数
    z_score = (recon_score - baseline_mu) / max(baseline_sigma, 1e-6)

    # sigmoid 映射：z_score → P(Anomaly)
    # z=0（即 score=μ）→ m_anomaly ≈ 0.5
    # z=3（score=μ+3σ）→ m_anomaly ≈ 0.95
    # z=-2（score=μ-2σ）→ m_anomaly ≈ 0.12
    steepness = 1.5
    p_anomaly = 1.0 / (1.0 + np.exp(-steepness * (z_score - 1.0)))

    # mass 函数
    m_anomaly = float(np.clip(p_anomaly * 0.9, 0.0, 0.9))
    m_normal = float(np.clip((1.0 - p_anomaly) * 0.9, 0.0, 0.9))
    m_uncertain = 1.0 - m_anomaly - m_normal

    return m_normal, m_anomaly, m_uncertain


# ============================================================
# 证据源 2：KL 散度 → mass 函数
# ============================================================

def _kl_divergence_to_mass(
    kl_value: float,
    kl_baseline_mu: float = 0.1,
    kl_baseline_sigma: float = 0.05,
) -> Tuple[float, float, float]:
    """将 KL 散度转换为 mass 函数。

    KL 散度度量当前隐分布偏离先验 N(0, I) 的程度。
    正常数据：KL 较小（训练后隐分布在先验附近）
    异常数据：KL 急剧升高（分布外样本被推到远离先验的位置）

    Args:
        kl_value: 当前窗口的平均 KL 散度（per-element mean）
        kl_baseline_mu: 正常训练集 KL 均值
        kl_baseline_sigma: 正常训练集 KL 标准差

    Returns:
        (m_Normal, m_Anomaly, m_Uncertain)
    """
    if kl_value <= 0 or np.isnan(kl_value):
        return 0.45, 0.0, 0.55  # 无信息 → 高不确定

    # 对数空间映射（KL 可能跨多个数量级）
    log_kl = np.log(max(kl_value, 1e-8))
    log_mu = np.log(max(kl_baseline_mu, 1e-8))

    # KL 偏离正常水平的程度
    if kl_baseline_sigma > 0:
        z_score = (log_kl - log_mu) / max(np.log(1 + kl_baseline_sigma / kl_baseline_mu), 0.01)
    else:
        z_score = 0.0

    steepness = 1.2
    p_anomaly = 1.0 / (1.0 + np.exp(-steepness * (z_score - 1.5)))

    m_anomaly = float(np.clip(p_anomaly * 0.85, 0.0, 0.85))
    m_normal = float(np.clip((1.0 - p_anomaly) * 0.85, 0.0, 0.85))
    m_uncertain = 1.0 - m_anomaly - m_normal

    return m_normal, m_anomaly, m_uncertain


# ============================================================
# 证据源 3：ECM 物理参数漂移 → mass 函数
# ============================================================

def _physics_drift_to_mass(
    phys_params: Dict[str, float],
    phys_baseline: Dict[str, Tuple[float, float]],
) -> Tuple[float, float, float]:
    """将 ECM 物理参数漂移转换为 mass 函数。

    正常电池：R0, R1, R2, τ1, τ2 在窄范围内波动
    热失控前兆：R0 突然增大（SEI 分解）、τ 比值失衡（电荷转移异常）

    漂移度量：每个参数偏离正常基线的 σ 数，取最大值。

    Args:
        phys_params: {"R0": val, "R1": val, "tau1": val, "R2": val, "tau2": val}
        phys_baseline: {"R0": (mu, sigma), ...}  正常训练集统计

    Returns:
        (m_Normal, m_Anomaly, m_Uncertain)
    """
    if not phys_params or not phys_baseline:
        return 0.4, 0.0, 0.6

    z_scores = []
    for key in ["R0", "R1", "tau1", "R2", "tau2"]:
        val = phys_params.get(key)
        baseline = phys_baseline.get(key)
        if val is not None and baseline is not None:
            mu, sigma = baseline
            if sigma > 1e-12 and mu > 1e-12:
                z = abs(val - mu) / sigma
            elif mu > 1e-12:
                z = abs(val - mu) / (0.1 * mu)  # fallback: 10% 为"正常"波动
            else:
                z = 0.0
            z_scores.append(z)

    if not z_scores:
        return 0.4, 0.0, 0.6

    # 取最异常的 ECM 参数作为漂移信号
    max_z = max(z_scores)

    steepness = 1.0
    p_anomaly = 1.0 / (1.0 + np.exp(-steepness * (max_z - 2.5)))

    m_anomaly = float(np.clip(p_anomaly * 0.8, 0.0, 0.8))
    m_normal = float(np.clip((1.0 - p_anomaly) * 0.8, 0.0, 0.8))
    m_uncertain = 1.0 - m_anomaly - m_normal

    return m_normal, m_anomaly, m_uncertain


# ============================================================
# Dempster 组合规则
# ============================================================

def dempster_combine(
    mass_list: List[Tuple[float, float, float]],
) -> Tuple[float, float, float]:
    """Dempster 组合规则：融合多个证据源的 mass 函数。

    Args:
        mass_list: [(m_N, m_A, m_Θ), ...] 每个元素为一个证据源

    Returns:
        (m_N_combined, m_A_combined, m_Θ_combined)
    """
    if not mass_list:
        return 0.4, 0.0, 0.6

    # 初始化为第一个证据源
    m_N, m_A, m_Theta = mass_list[0]

    for m_N2, m_A2, m_Theta2 in mass_list[1:]:
        # 计算冲突系数 K
        K = m_N * m_A2 + m_A * m_N2

        # Dempster 组合
        denom = 1.0 - K
        if denom < 1e-10:
            # 完全冲突 → 高不确定
            m_N, m_A, m_Theta = 0.0, 0.0, 1.0
        else:
            new_m_N = (m_N * m_N2 + m_N * m_Theta2 + m_Theta * m_N2) / denom
            new_m_A = (m_A * m_A2 + m_A * m_Theta2 + m_Theta * m_A2) / denom
            new_m_Theta = (m_Theta * m_Theta2) / denom
            m_N, m_A, m_Theta = new_m_N, new_m_A, new_m_Theta

    return m_N, m_A, m_Theta


def discount_mass(
    mass: Tuple[float, float, float],
    reliability: float,
) -> Tuple[float, float, float]:
    """Apply Shafer reliability discounting to one evidence source."""
    r = float(np.clip(reliability, 0.0, 1.0))
    m_n, m_a, m_u = (float(x) for x in mass)
    total = m_n + m_a + m_u
    if not np.isfinite(total) or total <= 0:
        return 0.0, 0.0, 1.0
    m_n, m_a, m_u = m_n / total, m_a / total, m_u / total
    return r * m_n, r * m_a, (1.0 - r) + r * m_u


# ============================================================
# 增强版评分函数（提取全部三层信号）
# ============================================================

def score_file_with_fusion(
    model,
    f: FileData,
    seq_len: int,
    stride: int,
    device: torch.device,
    baseline: Optional[Dict[str, np.ndarray]] = None,
    kl_baseline: Optional[Dict[str, float]] = None,
    phys_baseline: Optional[Dict[str, Tuple[float, float]]] = None,
    causal_score_smoothing: bool = True,
    score_mode: str = "level",
    physics_evidence_reliability: float = 0.05,
) -> Dict:
    """增强版评分：同时提取重构误差、KL 散度、物理参数漂移。

    ★ 本函数与 evaluation.py 中的 score_file() 并行独立，不修改也不替代原函数。
    ★ 仅在显式调用本函数时才会进行 D-S 融合分析。
    ★ 原有评分管线（score_file → aggregate_score → τ 阈值判定）完全不受影响。

    相比于 score_file()（仅返回重构误差），此函数额外返回：
      - kl_values: 每个窗口的 KL 散度
      - phys_params_seq: 每个窗口的 ECM 物理参数 (R0, R1, τ1, R2, τ2)
      - ds_masses: 每个窗口的 D-S mass 函数 (m_N, m_A, m_Θ) × 3 源
      - ds_combined: 每个窗口的 D-S 融合后 mass 函数

    Args:
        model: PhysicalMCAE
        f: 单个文件的 FileData
        seq_len, stride: 窗口参数
        device: torch device
        baseline: 重构基线 (compute_recon_baseline 返回值)
        kl_baseline: KL 基线 {"mu": float, "sigma": float}
        phys_baseline: 物理参数基线 {"R0": (mu,sigma), ...}
        causal_score_smoothing: 是否因果平滑

    Returns:
        Dict（兼容 score_file() 的所有字段 + 额外字段）
    """
    model.eval()
    scores = []
    kl_values = []
    phys_params_seq = []
    times = []
    per_feature_raw = []
    per_feature_norm = []
    feature_values = []

    # D-S 融合相关
    ds_masses_recon = []   # [(m_N, m_A, m_Θ), ...]
    ds_masses_kl = []
    ds_masses_phys = []
    ds_combined = []        # [(m_N, m_A, m_Θ), ...]

    has_baseline = baseline is not None and "median" in baseline

    # 重构误差基线统计（用于 mass 函数映射）
    if has_baseline:
        recon_bl_mu = 1.0  # 基线归一化后正常水平 ≈ 1.0
        recon_bl_sigma = 0.3
    else:
        recon_bl_mu = 1.0
        recon_bl_sigma = 1.0

    # KL 基线
    kl_mu = kl_baseline.get("mu", 0.1) if kl_baseline else 0.1
    kl_sigma = kl_baseline.get("sigma", 0.05) if kl_baseline else 0.05

    with torch.no_grad():
        n = len(f.x0)
        n_windows = max(0, n - seq_len + 1)
        window_starts = list(range(0, n_windows, stride))
        if len(window_starts) == 0:
            # 返回空结果
            result = {
                "errors": np.array([]), "times": np.array([]),
                "per_feature": np.array([]), "per_feature_raw": np.array([]),
                "feature_values": np.array([]),
                "kl_values": np.array([]), "phys_params_seq": [],
                "ds_masses_recon": [], "ds_masses_kl": [], "ds_masses_phys": [],
                "ds_combined": [],
            }
            return result

        # ★ 批量推理：打包同一文件的所有窗口
        x0_batch_np = np.stack(
            [f.x0[s : s + seq_len] for s in window_starts], axis=0
        )
        x1_batch_np = np.stack(
            [f.x1[s : s + seq_len] for s in window_starts], axis=0
        )
        x0_t = torch.from_numpy(x0_batch_np).float().to(device)
        x1_t = torch.from_numpy(x1_batch_np).float().to(device)

        fwd = model.forward_with_physics(
            x0_t, x1_t, return_physics=True, use_per_step_params=False,
        )
        x0_hat_t = fwd["x0_hat"]          # (B, seq_len, x0_dim)
        mu_t = fwd["mu"]                   # (B, latent_dim)
        logvar_t = fwd["logvar"]           # (B, latent_dim)
        phys_params = fwd.get("phys_params", {})

        # 批量计算重构误差和 KL 散度（GPU 端）
        diff = _reconstruction_diff(x0_hat_t, x0_t, f.x0_cols, score_mode)
        feat_mse_all = diff.pow(2).mean(dim=1).cpu().numpy()     # (B, x0_dim)
        feat_val_all = x0_t.mean(dim=1).cpu().numpy()            # (B, x0_dim)

        logvar_c = torch.clamp(logvar_t, min=-12.0, max=12.0)
        # mu_t/logvar_t: (B, L, z_dim) from forward_with_physics
        kld_all = (-0.5 * (1 + logvar_c - mu_t.pow(2) - logvar_c.exp())
                   .sum(dim=-1).mean(dim=-1)).cpu().numpy()  # (B,) — 每窗口一个值

        # 逐窗口后处理（评分汇总 + D-S mass 函数，numpy 端）
        for j in range(len(window_starts)):
            feat_mse = feat_mse_all[j]
            feat_val = feat_val_all[j]
            kld_val = float(kld_all[j])

            per_feature_raw.append(feat_mse)

            if has_baseline:
                feat_ratio = feat_mse / baseline["median"]
                per_feature_norm.append(feat_ratio)
                window_score = float(np.mean(feat_ratio))
            else:
                per_feature_norm.append(feat_mse)
                window_score = float(np.mean(feat_mse))

            scores.append(window_score)
            times.append(f.time[window_starts[j] + seq_len - 1])
            feature_values.append(feat_val)

            kl_values.append(kld_val)

            # 物理参数
            pp = {}
            for key in ["R0", "R1", "tau1", "R2", "tau2"]:
                val = phys_params.get(key)
                if val is not None:
                    vj = val[j].detach()
                    while vj.ndim > 0:
                        vj = vj.mean()
                    pp[key] = float(vj.cpu())
            phys_params_seq.append(pp)

            # D-S mass 函数
            mN_r, mA_r, mU_r = _recon_error_to_mass(
                window_score, recon_bl_mu, recon_bl_sigma,
            )
            mN_k, mA_k, mU_k = _kl_divergence_to_mass(kld_val, kl_mu, kl_sigma)
            mN_p, mA_p, mU_p = _physics_drift_to_mass(pp, phys_baseline)
            # ECM drift is domain-sensitive auxiliary evidence.  Discount its
            # committed mass unless reliability was calibrated on non-test
            # data; removed mass becomes uncertainty under Shafer discounting.
            mN_p, mA_p, mU_p = discount_mass(
                (mN_p, mA_p, mU_p), physics_evidence_reliability,
            )

            ds_masses_recon.append((mN_r, mA_r, mU_r))
            ds_masses_kl.append((mN_k, mA_k, mU_k))
            ds_masses_phys.append((mN_p, mA_p, mU_p))

            # D-S 组合
            mN_c, mA_c, mU_c = dempster_combine([
                (mN_r, mA_r, mU_r),
                (mN_k, mA_k, mU_k),
                (mN_p, mA_p, mU_p),
            ])
            ds_combined.append((mN_c, mA_c, mU_c))

    # ---- 平滑（与 score_file 一致） ----
    import pandas as pd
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
        # D-S mass 也做同样的平滑
        ds_combined_arr = np.array(ds_combined)
        if len(ds_combined_arr) > 5:
            ds_smoothed = []
            for col in range(3):
                s = pd.Series(ds_combined_arr[:, col])
                s_sm = (
                    s.rolling(window=5, min_periods=1, center=not causal_score_smoothing)
                    .mean()
                    .rolling(window=3, min_periods=1, center=not causal_score_smoothing)
                    .median()
                    .to_numpy()
                )
                ds_smoothed.append(s_sm)
            ds_combined = [tuple(row) for row in np.column_stack(ds_smoothed)]
    else:
        smoothed_scores = raw_scores

    result = {
        "errors": smoothed_scores,
        "times": np.array(times),
        "per_feature": np.array(per_feature_norm),
        "per_feature_raw": np.array(per_feature_raw),
        "feature_values": np.array(feature_values),
        # 新增字段
        "kl_values": np.array(kl_values),
        "phys_params_seq": phys_params_seq,
        "ds_masses_recon": ds_masses_recon,
        "ds_masses_kl": ds_masses_kl,
        "ds_masses_phys": ds_masses_phys,
        "ds_combined": ds_combined,
    }
    return result


# ============================================================
# KL 基线计算
# ============================================================

def compute_kl_baseline(
    model,
    train_data: List[FileData],
    seq_len: int,
    stride: int,
    device: torch.device,
) -> Dict[str, float]:
    """在正常训练数据上统计 KL 散度的基线（均值和标准差）。

    批量推理版本：每个文件的所有窗口打包成 batch，一次 encode 完成。
    """
    model.eval()
    all_kl = []

    with torch.no_grad():
        for f in train_data:
            n = len(f.x0)
            n_windows = max(0, n - seq_len + 1)
            window_starts = list(range(0, n_windows, stride))
            if len(window_starts) == 0:
                continue

            # ★ 批量推理：打包同一文件的所有窗口
            x0_batch = np.stack(
                [f.x0[s : s + seq_len] for s in window_starts], axis=0
            )
            x1_batch = np.stack(
                [f.x1[s : s + seq_len] for s in window_starts], axis=0
            )
            x0_t = torch.from_numpy(x0_batch).float().to(device)
            x1_t = torch.from_numpy(x1_batch).float().to(device)

            mu, logvar = model.encode(x0_t, x1_t)
            # encode 返回 mu/logvar: (B, L, z_dim)，需对 seq_len 取均值得到每窗口一个 KL
            logvar_c = torch.clamp(logvar, min=-12.0, max=12.0)
            kld_per_step = -0.5 * (1 + logvar_c - mu.pow(2) - logvar_c.exp()).sum(dim=-1)  # (B, L)
            kld_vals = kld_per_step.mean(dim=-1).cpu().numpy()  # (B,) — 每窗口均值
            all_kl.extend(float(v) for v in kld_vals.reshape(-1))

    if not all_kl:
        return {"mu": 0.1, "sigma": 0.05}

    all_kl = np.array(all_kl)
    return {
        "mu": float(np.mean(all_kl)),
        "sigma": float(np.std(all_kl, ddof=1)),
    }


# ============================================================
# 物理参数基线计算
# ============================================================

def compute_physics_baseline(
    model,
    train_data: List[FileData],
    seq_len: int,
    stride: int,
    device: torch.device,
) -> Dict[str, Tuple[float, float]]:
    """在正常训练数据上统计 ECM 物理参数的基线（均值, 标准差）。

    批量推理版本：每个文件的所有窗口打包成 batch，一次 forward_with_physics 完成。
    """
    model.eval()
    param_keys = ["R0", "R1", "tau1", "R2", "tau2"]
    all_params: Dict[str, List[float]] = {k: [] for k in param_keys}

    with torch.no_grad():
        for f in train_data:
            n = len(f.x0)
            n_windows = max(0, n - seq_len + 1)
            window_starts = list(range(0, n_windows, stride))
            if len(window_starts) == 0:
                continue

            # ★ 批量推理
            x0_batch = np.stack(
                [f.x0[s : s + seq_len] for s in window_starts], axis=0
            )
            x1_batch = np.stack(
                [f.x1[s : s + seq_len] for s in window_starts], axis=0
            )
            x0_t = torch.from_numpy(x0_batch).float().to(device)
            x1_t = torch.from_numpy(x1_batch).float().to(device)

            fwd = model.forward_with_physics(
                x0_t, x1_t, return_physics=True, use_per_step_params=False,
            )
            phys = fwd.get("phys_params", {})
            for k in param_keys:
                v = phys.get(k)
                if v is not None:
                    v_np = v.detach().cpu().numpy()
                    if v_np.ndim >= 2:
                        v_np = v_np.mean(axis=-1)  # (B, seq_len) -> (B,)
                    v_np = v_np.reshape(-1)        # ensure 1D
                    all_params[k].extend(float(x) for x in v_np)

    baseline = {}
    for k in param_keys:
        vals = np.array(all_params[k]) if all_params[k] else np.array([0.0])
        baseline[k] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))

    print("[D-S Fusion] Physics baseline:")
    for k, (mu, sigma) in baseline.items():
        print(f"  {k}: μ={mu:.6f}, σ={sigma:.6f}")

    return baseline


# ============================================================
# D-S 融合可视化
# ============================================================

def plot_ds_fusion(
    file_name: str,
    times: np.ndarray,
    errors: np.ndarray,
    kl_values: np.ndarray,
    ds_masses_recon: List[Tuple[float, float, float]],
    ds_masses_kl: List[Tuple[float, float, float]],
    ds_masses_phys: List[Tuple[float, float, float]],
    ds_combined: List[Tuple[float, float, float]],
    threshold: float,
    out_dir: str,
    onset_time: Optional[float] = None,
) -> str:
    """绘制 D-S 融合诊断面板：三层证据源 + 融合结果。

    子图：
      1. 重构得分 + KL 散度（双 Y 轴）
      2. 证据源 1（重构误差）mass 函数
      3. 证据源 2（KL 散度）mass 函数
      4. 证据源 3（物理参数漂移）mass 函数
      5. D-S 融合后 mass 函数 + 判决

    Returns:
        png 文件路径
    """
    fig, axes = plt.subplots(5, 1, figsize=(14, 16), sharex=True)

    t = np.array(times)
    N = len(t)

    # ---- 子图 1：重构得分 + KL 散度 ----
    ax1 = axes[0]
    ax1.plot(t, errors, color="#2166AC", linewidth=1.0, label="Recon Score (baseline-norm)")
    ax1.axhline(y=threshold, color="red", linestyle="--", linewidth=1.0,
                label=f"Threshold τ={threshold:.2f}")
    if onset_time is not None:
        ax1.axvline(x=onset_time, color="orange", linestyle=":", linewidth=1.5,
                    label=f"Onset t={onset_time:.0f}s")
    ax1.set_ylabel("Recon Score")
    ax1.legend(loc="upper left", fontsize=7)
    ax1.grid(True, alpha=0.3)

    ax1b = ax1.twinx()
    ax1b.plot(t, np.clip(kl_values, 0, np.percentile(kl_values, 99)),
              color="#B2182B", linewidth=0.8, alpha=0.7, label="KL Divergence")
    ax1b.set_ylabel("KL Divergence", color="#B2182B")
    ax1b.tick_params(axis="y", colors="#B2182B")
    ax1b.legend(loc="upper right", fontsize=7)

    # ---- 子图 2-4：各证据源 mass 函数 ----
    ds_list = [ds_masses_recon, ds_masses_kl, ds_masses_phys]
    titles = [
        "Evidence 1: Reconstruction Error",
        "Evidence 2: KL Divergence (Statistical OOD)",
        "Evidence 3: ECM Parameter Drift (Physical OOD)",
    ]
    colors_mass = {"Normal": "#4DAF4A", "Anomaly": "#E41A1C", "Uncertain": "#999999"}

    for idx, (ax, masses, title) in enumerate(zip(axes[1:4], ds_list, titles)):
        m_N_arr = np.array([m[0] for m in masses[:N]])
        m_A_arr = np.array([m[1] for m in masses[:N]])
        m_U_arr = np.array([m[2] for m in masses[:N]])

        ax.fill_between(t, 0, m_N_arr, alpha=0.4, color=colors_mass["Normal"], label="m(Normal)")
        ax.fill_between(t, m_N_arr, m_N_arr + m_A_arr, alpha=0.4,
                        color=colors_mass["Anomaly"], label="m(Anomaly)")
        ax.fill_between(t, m_N_arr + m_A_arr, 1.0, alpha=0.2,
                        color=colors_mass["Uncertain"], label="m(Uncertain)")
        ax.set_ylabel("Mass")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper right", fontsize=7, ncol=3)
        ax.grid(True, alpha=0.3)

        if onset_time is not None:
            ax.axvline(x=onset_time, color="orange", linestyle=":", linewidth=1.0)

    # ---- 子图 5：D-S 融合结果 ----
    ax5 = axes[4]
    m_N_comb = np.array([m[0] for m in ds_combined[:N]])
    m_A_comb = np.array([m[1] for m in ds_combined[:N]])
    m_U_comb = np.array([m[2] for m in ds_combined[:N]])

    ax5.fill_between(t, 0, m_N_comb, alpha=0.4, color=colors_mass["Normal"], label="m(Normal)")
    ax5.fill_between(t, m_N_comb, m_N_comb + m_A_comb, alpha=0.5,
                     color=colors_mass["Anomaly"], label="m(Anomaly)")
    ax5.fill_between(t, m_N_comb + m_A_comb, 1.0, alpha=0.2,
                     color=colors_mass["Uncertain"], label="m(Uncertain)")

    # 判决：m(Anomaly) > m(Normal) 且 m(Anomaly) > 0.5
    decision = (m_A_comb > m_N_comb) & (m_A_comb > 0.5)
    ax5.scatter(t[decision], np.ones(np.sum(decision)) * 1.08,
                marker="v", color="red", s=20, label="D-S Alarm", zorder=5)

    ax5.set_ylabel("Mass")
    ax5.set_xlabel("Time (s)")
    ax5.set_title("D-S Combined Decision", fontsize=10)
    ax5.set_ylim(0, 1.15)
    ax5.legend(loc="upper right", fontsize=7, ncol=4)
    ax5.grid(True, alpha=0.3)

    if onset_time is not None:
        ax5.axvline(x=onset_time, color="orange", linestyle=":", linewidth=1.5)

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    safe_name = file_name.replace("/", "_").replace("\\", "_").replace(":", "_")[:80]
    fig_path = os.path.join(out_dir, f"ds_fusion_{safe_name}.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ★ 导出 xlsx 源数据
    _save_ds_fusion_data(
        file_name, times, errors, kl_values,
        ds_masses_recon, ds_masses_kl, ds_masses_phys, ds_combined,
        threshold, out_dir,
    )

    return fig_path


def _save_ds_fusion_data(
    file_name: str,
    times: np.ndarray,
    errors: np.ndarray,
    kl_values: np.ndarray,
    ds_masses_recon: List[Tuple[float, float, float]],
    ds_masses_kl: List[Tuple[float, float, float]],
    ds_masses_phys: List[Tuple[float, float, float]],
    ds_combined: List[Tuple[float, float, float]],
    threshold: float,
    out_dir: str,
) -> str:
    """将 D-S 融合面板的源数据保存为 xlsx。"""
    N = len(times)
    data = {
        "time_s": np.array(times[:N]),
        "recon_score": np.array(errors[:N]),
        "threshold_tau": np.full(N, threshold),
        "kl_divergence": np.array(kl_values[:N]),
        "m_Normal_recon": np.array([m[0] for m in ds_masses_recon[:N]]),
        "m_Anomaly_recon": np.array([m[1] for m in ds_masses_recon[:N]]),
        "m_Uncertain_recon": np.array([m[2] for m in ds_masses_recon[:N]]),
        "m_Normal_kl": np.array([m[0] for m in ds_masses_kl[:N]]),
        "m_Anomaly_kl": np.array([m[1] for m in ds_masses_kl[:N]]),
        "m_Uncertain_kl": np.array([m[2] for m in ds_masses_kl[:N]]),
        "m_Normal_phys": np.array([m[0] for m in ds_masses_phys[:N]]),
        "m_Anomaly_phys": np.array([m[1] for m in ds_masses_phys[:N]]),
        "m_Uncertain_phys": np.array([m[2] for m in ds_masses_phys[:N]]),
        "m_Normal_DS_combined": np.array([m[0] for m in ds_combined[:N]]),
        "m_Anomaly_DS_combined": np.array([m[1] for m in ds_combined[:N]]),
        "m_Uncertain_DS_combined": np.array([m[2] for m in ds_combined[:N]]),
    }
    df = pd.DataFrame(data)
    safe_name = file_name.replace("/", "_").replace("\\", "_").replace(":", "_")[:60]
    xlsx_path = os.path.join(out_dir, f"ds_fusion_data_{safe_name}.xlsx")
    df.to_excel(xlsx_path, index=False, engine="openpyxl")
    return xlsx_path


def plot_ds_comparison_roc(
    recon_scores: np.ndarray,
    ds_anomaly_mass: np.ndarray,
    y_true: np.ndarray,
    out_dir: str,
) -> str:
    """绘制重构得分 vs D-S 融合的 ROC 对比图 + 导出 xlsx 数据。"""
    try:
        from sklearn.metrics import roc_curve, roc_auc_score
    except Exception:
        print("[D-S Fusion] sklearn not available; skipping ROC comparison.")
        return ""

    fpr_r, tpr_r, _ = roc_curve(y_true, recon_scores)
    auc_r = roc_auc_score(y_true, recon_scores)
    fpr_d, tpr_d, _ = roc_curve(y_true, ds_anomaly_mass)
    auc_d = roc_auc_score(y_true, ds_anomaly_mass)

    # ★ 导出 xlsx 源数据
    _save_roc_comparison_data(fpr_r, tpr_r, fpr_d, tpr_d, auc_r, auc_d, out_dir)

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(fpr_r, tpr_r, color="#2166AC", linewidth=1.5,
            label=f"Recon Score Only (AUC={auc_r:.3f})")
    ax.plot(fpr_d, tpr_d, color="#B2182B", linewidth=1.5,
            label=f"D-S Fusion m(Anomaly) (AUC={auc_d:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Comparison: Single-Source vs D-S Fusion")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "ds_fusion_roc_comparison.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[D-S Fusion] ROC comparison saved: {fig_path}")
    print(f"  Recon-only AUC: {auc_r:.4f}")
    print(f"  D-S Fusion AUC: {auc_d:.4f}")
    print(f"  ΔAUC: {auc_d - auc_r:+.4f}")

    return fig_path


def _save_roc_comparison_data(
    fpr_r: np.ndarray,
    tpr_r: np.ndarray,
    fpr_d: np.ndarray,
    tpr_d: np.ndarray,
    auc_r: float,
    auc_d: float,
    out_dir: str,
) -> str:
    """将 ROC 对比数据保存为 xlsx。"""
    # 对齐长度
    max_len = max(len(fpr_r), len(fpr_d))
    data = {
        "fpr_recon_only": _pad_array(fpr_r, max_len),
        "tpr_recon_only": _pad_array(tpr_r, max_len),
        "fpr_ds_fusion": _pad_array(fpr_d, max_len),
        "tpr_ds_fusion": _pad_array(tpr_d, max_len),
        "auc_recon_only": np.full(max_len, auc_r),
        "auc_ds_fusion": np.full(max_len, auc_d),
        "delta_auc": np.full(max_len, auc_d - auc_r),
    }
    df = pd.DataFrame(data)
    xlsx_path = os.path.join(out_dir, "ds_fusion_roc_comparison.xlsx")
    df.to_excel(xlsx_path, index=False, engine="openpyxl")
    print(f"[D-S Fusion] ROC comparison data saved: {xlsx_path}")
    return xlsx_path


def _pad_array(arr: np.ndarray, target_len: int) -> np.ndarray:
    """将数组填充到目标长度（末尾填 NaN）。"""
    if len(arr) >= target_len:
        return arr[:target_len]
    padded = np.empty(target_len)
    padded[:len(arr)] = arr
    padded[len(arr):] = np.nan
    return padded


# ============================================================
# 消融对比分析：单源 vs D-S 融合
# ============================================================

def _single_source_scores_from_ds_out(
    ds_out: Dict,
    source: str,
) -> np.ndarray:
    """从 score_file_with_fusion 输出中提取单源异常得分。

    Args:
        ds_out: score_file_with_fusion() 返回值
        source: "recon" | "kl" | "phys"

    Returns:
        单源异常得分数组（长度 = 窗口数），值越大越异常
    """
    if source == "recon":
        return np.array(ds_out["errors"])
    elif source == "kl":
        return np.array(ds_out["kl_values"])
    elif source == "phys":
        # 物理漂移：取 m(Anomaly) 作为得分
        return np.array([m[1] for m in ds_out["ds_masses_phys"]])
    else:
        raise ValueError(f"Unknown source: {source}")


def plot_ablation_roc(
    ds_outs_fault: List[Dict],
    ds_outs_normal: List[Dict],
    out_dir: str,
) -> str:
    """消融 ROC：单源（recon / KL / physics）+ D-S 融合 四条曲线。

    核心逻辑：
    - 每条曲线使用各自信号源的"异常得分"计算 ROC
    - recon 用 baseline-norm MSE、KL 用原始 KL 值、phys 用 m(Anomaly)、DS 用融合后 m(Anomaly)
    - 如果 D-S 融合 AUC > 所有单源 AUC 的最大值，说明融合创造了"1+1+1>3"的增益
    - 如果 D-S 融合 AUC ≈ 最佳单源 AUC，说明融合未带来额外增益（但可能提供不确定性量化）

    Returns:
        png 文件路径
    """
    try:
        from sklearn.metrics import roc_curve, roc_auc_score
    except Exception:
        print("[D-S Fusion Ablation] sklearn not available.")
        return ""

    # 收集标签和分数
    labels = []
    scores_recon = []
    scores_kl = []
    scores_phys = []
    scores_ds = []

    for ds_out in ds_outs_fault:
        n = len(ds_out["errors"])
        labels.extend([1] * n)
        scores_recon.extend(ds_out["errors"].tolist())
        scores_kl.extend(ds_out["kl_values"].tolist())
        scores_phys.extend([m[1] for m in ds_out["ds_masses_phys"]])
        scores_ds.extend([m[1] for m in ds_out["ds_combined"]])

    for ds_out in ds_outs_normal:
        n = len(ds_out["errors"])
        labels.extend([0] * n)
        scores_recon.extend(ds_out["errors"].tolist())
        scores_kl.extend(ds_out["kl_values"].tolist())
        scores_phys.extend([m[1] for m in ds_out["ds_masses_phys"]])
        scores_ds.extend([m[1] for m in ds_out["ds_combined"]])

    labels = np.array(labels)
    sources = {
        "Recon Error (baseline-norm)": (np.array(scores_recon), "#2166AC"),
        "KL Divergence": (np.array(scores_kl), "#4DAF4A"),
        "Physics Drift m(Anomaly)": (np.array(scores_phys), "#FF7F00"),
        "D-S Fusion m(Anomaly)": (np.array(scores_ds), "#E41A1C"),
    }

    fig, ax = plt.subplots(figsize=(7, 6))
    auc_results = {}

    for name, (scores, color) in sources.items():
        # 过滤 NaN / Inf
        valid = np.isfinite(scores)
        if valid.sum() < 2 or len(np.unique(labels[valid])) < 2:
            print(f"  [Ablation] {name}: insufficient valid samples, skipping.")
            continue
        fpr, tpr, _ = roc_curve(labels[valid], scores[valid])
        auc_val = roc_auc_score(labels[valid], scores[valid])
        auc_results[name] = auc_val
        lw = 2.0 if "Fusion" in name else 1.2
        ax.plot(fpr, tpr, color=color, linewidth=lw,
                label=f"{name} (AUC={auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Ablation ROC: Single-Source vs D-S Fusion")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "ds_fusion_ablation_roc.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ★ 导出 xlsx
    _save_ablation_data(labels, sources, out_dir)

    # 打印对比
    print(f"[D-S Fusion Ablation] ROC saved: {fig_path}")
    best_single = max(
        (v for k, v in auc_results.items() if "Fusion" not in k),
        default=0.0,
    )
    ds_auc = auc_results.get("D-S Fusion m(Anomaly)", 0.0)
    audit_rows = []
    for source_name, source_auc in auc_results.items():
        if "Fusion" in source_name:
            continue
        audit_rows.append({
            "source": source_name,
            "source_auc": float(source_auc),
            "ds_fusion_auc": float(ds_auc),
            "delta_auc": float(ds_auc - source_auc),
            "ds_fusion_not_worse": bool(ds_auc >= source_auc),
        })
    pd.DataFrame(audit_rows).to_csv(
        os.path.join(out_dir, "ds_fusion_favorability_audit.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print(f"  Best single-source AUC: {best_single:.4f}")
    print(f"  D-S Fusion AUC:         {ds_auc:.4f}")
    print(f"  Δ (Fusion - BestSingle): {ds_auc - best_single:+.4f}")
    if ds_auc > best_single + 0.01:
        print(f"  ✓ D-S fusion provides genuine improvement over any single source.")
    elif ds_auc >= best_single - 0.005:
        print(f"  ≈ D-S fusion performs on par with best single source, but adds uncertainty quantification.")
    else:
        print(f"  ⚠ D-S fusion underperforms best single source — check mass function calibration.")

    return fig_path


def _save_ablation_data(
    labels: np.ndarray,
    sources: Dict[str, Tuple[np.ndarray, str]],
    out_dir: str,
) -> str:
    """将消融 ROC 源数据保存为 xlsx。"""
    data = {"y_true": labels}
    for name, (scores, _) in sources.items():
        short_name = name.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        data[short_name] = scores
    df = pd.DataFrame(data)
    xlsx_path = os.path.join(out_dir, "ds_fusion_ablation_data.xlsx")
    df.to_excel(xlsx_path, index=False, engine="openpyxl")
    print(f"[D-S Fusion Ablation] Source data saved: {xlsx_path}")
    return xlsx_path


# ============================================================
# 检测时序对比：谁先发出预警？
# ============================================================

def plot_detection_timeline_comparison(
    file_name: str,
    times: np.ndarray,
    recon_scores: np.ndarray,
    kl_values: np.ndarray,
    phys_m_anomaly: np.ndarray,
    ds_m_anomaly: np.ndarray,
    recon_threshold: float,
    out_dir: str,
    onset_time: Optional[float] = None,
) -> Tuple[str, Dict[str, Optional[float]]]:
    """绘制单源 vs D-S 融合的检测时序对比。

    对每个信号源：
    - 设定各自的阈值（recon 用 τ，KL/phys/DS 用 0.5 信念度）
    - 找到首次连续超阈值的时刻
    - 对比哪个信号源最早触发

    Returns:
        (png_path, detection_times_dict)
        detection_times_dict: {"recon": t1 or None, "kl": t2 or None, ...}
    """
    N = len(times)
    if N < 2:
        return "", {}

    # 连续超阈值检测（最小连续 2 个窗口）
    def _first_detection_time(scores: np.ndarray, thr: float) -> Optional[float]:
        if len(scores) < 2:
            return None
        mask = scores > thr
        for i in range(len(mask) - 1):
            if mask[i] and mask[i + 1]:
                return float(times[i])
        return None

    det_times = {
        "Reconstruction Error": _first_detection_time(recon_scores, recon_threshold),
        "KL Divergence": _first_detection_time(kl_values, 0.5),
        "Physics Drift": _first_detection_time(phys_m_anomaly, 0.5),
        "D-S Fusion": _first_detection_time(ds_m_anomaly, 0.5),
    }

    # 绘图
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

    source_configs = [
        (recon_scores, recon_threshold, "Reconstruction Error", "#2166AC", "Score"),
        (kl_values, 0.5, "KL Divergence", "#4DAF4A", "KL Value"),
        (phys_m_anomaly, 0.5, "Physics Drift m(Anomaly)", "#FF7F00", "Mass"),
        (ds_m_anomaly, 0.5, "D-S Fusion m(Anomaly)", "#E41A1C", "Mass"),
    ]

    for ax, (scores, thr, title, color, ylabel) in zip(axes, source_configs):
        ax.plot(times, scores, color=color, linewidth=1.0)
        ax.axhline(y=thr, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        det_t = det_times.get(title)
        if det_t is not None:
            ax.axvline(x=det_t, color=color, linestyle=":", linewidth=1.5)
            ax.annotate(f"t={det_t:.0f}s", xy=(det_t, thr),
                        xytext=(det_t + 50, thr * 1.3),
                        fontsize=8, color=color,
                        arrowprops=dict(arrowstyle="->", color=color, lw=0.8))
        if onset_time is not None:
            ax.axvline(x=onset_time, color="orange", linestyle="--", linewidth=1.0,
                       alpha=0.6, label=f"True Onset t={onset_time:.0f}s")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=7)

    axes[-1].set_xlabel("Time (s)")

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    safe_name = file_name.replace("/", "_").replace("\\", "_").replace(":", "_")[:60]
    fig_path = os.path.join(out_dir, f"ds_fusion_timeline_{safe_name}.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ★ 导出 xlsx
    _save_timeline_data(file_name, times, recon_scores, kl_values,
                        phys_m_anomaly, ds_m_anomaly, det_times, out_dir)

    # 打印时序对比
    valid_times = {k: v for k, v in det_times.items() if v is not None}
    if valid_times:
        earliest_source = min(valid_times, key=valid_times.get)
        print(f"[Timeline] {file_name}: earliest detection by '{earliest_source}' "
              f"at t={valid_times[earliest_source]:.0f}s")
        if onset_time is not None and valid_times[earliest_source] >= onset_time:
            latency = valid_times[earliest_source] - onset_time
            print(f"         Detection latency after true onset: {latency:.0f}s")

    return fig_path, det_times


def _save_timeline_data(
    file_name: str,
    times: np.ndarray,
    recon_scores: np.ndarray,
    kl_values: np.ndarray,
    phys_m_anomaly: np.ndarray,
    ds_m_anomaly: np.ndarray,
    det_times: Dict[str, Optional[float]],
    out_dir: str,
) -> str:
    """将检测时序数据保存为 xlsx。"""
    N = len(times)
    data = {
        "time_s": np.array(times[:N]),
        "recon_score": np.array(recon_scores[:N]),
        "kl_divergence": np.array(kl_values[:N]),
        "physics_m_anomaly": np.array(phys_m_anomaly[:N]),
        "ds_fusion_m_anomaly": np.array(ds_m_anomaly[:N]),
    }
    df = pd.DataFrame(data)
    # 附加检测时间元数据在单独 sheet
    safe_name = file_name.replace("/", "_").replace("\\", "_").replace(":", "_")[:50]
    xlsx_path = os.path.join(out_dir, f"ds_fusion_timeline_{safe_name}.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="scores", index=False)
        meta = pd.DataFrame([
            {"source": k, "detection_time_s": v if v is not None else "No detection"}
            for k, v in det_times.items()
        ])
        meta.to_excel(writer, sheet_name="detection_times", index=False)
    return xlsx_path


# ============================================================
# 互补覆盖分析：谁检测到了谁漏掉的？
# ============================================================

def compute_complementary_coverage(
    ds_outs_fault: List[Dict],
    recon_threshold: float,
    out_dir: str,
) -> Dict:
    """分析三个信号源的互补覆盖。

    对每个故障窗口，判断三个信号源各自是否触发：
    - Recon: score > τ
    - KL: m(Anomaly) > 0.5
    - Phys: m(Anomaly) > 0.5

    统计：
    - 仅被 Recon 检测到（KL 和 Phys 都遗漏）
    - 仅被 KL 检测到
    - 仅被 Phys 检测到
    - 被所有三个检测到
    - 各种两两组合

    Returns:
        coverage_summary dict
    """
    all_recon_detected = []
    all_kl_detected = []
    all_phys_detected = []
    all_ds_detected = []

    for ds_out in ds_outs_fault:
        recon_det = np.array(ds_out["errors"]) > recon_threshold
        kl_det = np.array([m[1] for m in ds_out["ds_masses_kl"]]) > 0.5
        phys_det = np.array([m[1] for m in ds_out["ds_masses_phys"]]) > 0.5
        ds_det = np.array([m[1] for m in ds_out["ds_combined"]]) > 0.5

        all_recon_detected.append(recon_det)
        all_kl_detected.append(kl_det)
        all_phys_detected.append(phys_det)
        all_ds_detected.append(ds_det)

    if not all_recon_detected:
        return {}

    R = np.concatenate(all_recon_detected)
    K = np.concatenate(all_kl_detected)
    P = np.concatenate(all_phys_detected)
    D = np.concatenate(all_ds_detected)

    total = len(R) if len(R) > 0 else 1

    coverage = {
        "total_fault_windows": int(total),
        # 单源检测率
        "detected_by_recon": float(R.sum()),
        "detected_by_kl": float(K.sum()),
        "detected_by_phys": float(P.sum()),
        "detected_by_ds_fusion": float(D.sum()),
        "detection_rate_recon": float(R.sum() / total),
        "detection_rate_kl": float(K.sum() / total),
        "detection_rate_phys": float(P.sum() / total),
        "detection_rate_ds_fusion": float(D.sum() / total),
        # 互补性统计
        "only_recon": float((R & ~K & ~P).sum()),
        "only_kl": float((~R & K & ~P).sum()),
        "only_phys": float((~R & ~K & P).sum()),
        "recon_and_kl_only": float((R & K & ~P).sum()),
        "recon_and_phys_only": float((R & ~K & P).sum()),
        "kl_and_phys_only": float((~R & K & P).sum()),
        "all_three": float((R & K & P).sum()),
        "none_detected": float((~R & ~K & ~P).sum()),
        # 各源的"独有贡献"（仅此源检测到的窗口比例）
        "unique_contribution_recon": float((R & ~K & ~P).sum() / total),
        "unique_contribution_kl": float((~R & K & ~P).sum() / total),
        "unique_contribution_phys": float((~R & ~K & P).sum() / total),
        # D-S 融合是否覆盖了所有单源检测到的窗口
        "ds_covers_recon": float((R & ~D).sum()),   # Recon 检测到但 DS 遗漏
        "ds_covers_kl": float((K & ~D).sum()),
        "ds_covers_phys": float((P & ~D).sum()),
    }

    # ★ 导出 xlsx
    _save_coverage_data(coverage, out_dir)

    # 打印
    print("\n[D-S Fusion] Complementary Coverage Analysis:")
    print(f"  Total fault windows: {total}")
    print(f"  Detection rates:")
    print(f"    Recon:       {coverage['detection_rate_recon']:.1%} ({int(coverage['detected_by_recon'])} windows)")
    print(f"    KL:          {coverage['detection_rate_kl']:.1%} ({int(coverage['detected_by_kl'])} windows)")
    print(f"    Physics:     {coverage['detection_rate_phys']:.1%} ({int(coverage['detected_by_phys'])} windows)")
    print(f"    D-S Fusion:  {coverage['detection_rate_ds_fusion']:.1%} ({int(coverage['detected_by_ds_fusion'])} windows)")
    print(f"  Unique contributions (only this source detected):")
    print(f"    Recon:       {coverage['unique_contribution_recon']:.2%}")
    print(f"    KL:          {coverage['unique_contribution_kl']:.2%}")
    print(f"    Physics:     {coverage['unique_contribution_phys']:.2%}")
    print(f"  Windows missed by D-S Fusion that Recon caught: {int(coverage['ds_covers_recon'])}")

    # 绘制互补覆盖堆叠柱状图
    _plot_coverage_bars(coverage, out_dir)

    return coverage


def _save_coverage_data(coverage: Dict, out_dir: str) -> str:
    """将互补覆盖数据保存为 xlsx。"""
    df = pd.DataFrame([coverage])
    xlsx_path = os.path.join(out_dir, "ds_fusion_complementary_coverage.xlsx")
    df.to_excel(xlsx_path, index=False, engine="openpyxl")
    print(f"[D-S Fusion] Coverage data saved: {xlsx_path}")
    return xlsx_path


def _plot_coverage_bars(coverage: Dict, out_dir: str) -> str:
    """绘制互补覆盖堆叠柱状图。"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ---- 子图 1：检测率对比 ----
    ax1 = axes[0]
    sources_labels = ["Recon", "KL Divergence", "Physics Drift", "D-S Fusion"]
    rates = [
        coverage["detection_rate_recon"],
        coverage["detection_rate_kl"],
        coverage["detection_rate_phys"],
        coverage["detection_rate_ds_fusion"],
    ]
    colors_bar = ["#2166AC", "#4DAF4A", "#FF7F00", "#E41A1C"]
    bars = ax1.bar(sources_labels, rates, color=colors_bar, edgecolor="white", linewidth=0.5)
    for bar, rate in zip(bars, rates):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{rate:.1%}", ha="center", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Detection Rate")
    ax1.set_title("Per-Source Detection Rate on Fault Windows")
    ax1.set_ylim(0, 1.1)
    ax1.grid(True, alpha=0.3, axis="y")

    # ---- 子图 2：互补覆盖韦恩式堆叠 ----
    ax2 = axes[1]
    categories = [
        "Only Recon",
        "Only KL",
        "Only Phys",
        "Recon+KL",
        "Recon+Phys",
        "KL+Phys",
        "All Three",
        "None",
    ]
    values = [
        coverage["only_recon"],
        coverage["only_kl"],
        coverage["only_phys"],
        coverage["recon_and_kl_only"],
        coverage["recon_and_phys_only"],
        coverage["kl_and_phys_only"],
        coverage["all_three"],
        coverage["none_detected"],
    ]
    total = coverage["total_fault_windows"]
    percentages = [v / total * 100 for v in values]
    colors_cat = [
        "#2166AC", "#4DAF4A", "#FF7F00",
        "#92C5DE", "#FDB863", "#B8E186",
        "#D6604D", "#CCCCCC",
    ]
    bars2 = ax2.barh(categories, percentages, color=colors_cat, edgecolor="white")
    for bar, pct, val in zip(bars2, percentages, values):
        ax2.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                 f"{pct:.1f}% (n={int(val)})", va="center", fontsize=9)
    ax2.set_xlabel("% of Fault Windows")
    ax2.set_title("Complementary Coverage: Which Sources Detect What")
    ax2.invert_yaxis()
    ax2.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "ds_fusion_complementary_coverage.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[D-S Fusion] Coverage chart saved: {fig_path}")
    return fig_path


# ============================================================
# 一站式消融对比入口
# ============================================================

def run_full_ablation_analysis(
    ds_outs_fault: List[Dict],
    ds_outs_normal: List[Dict],
    recon_threshold: float,
    out_dir: str,
    fault_onset_map: Optional[Dict[str, float]] = None,
    file_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """运行完整的消融对比分析（一站式入口）。

    包含：
    1. 消融 ROC（单源 + D-S 融合）
    2. 互补覆盖分析
    3. 逐文件检测时序对比

    Args:
        ds_outs_fault: 故障文件的 score_file_with_fusion() 输出列表
        ds_outs_normal: 正常文件的 score_file_with_fusion() 输出列表
        recon_threshold: 重构误差阈值 τ
        out_dir: 输出目录
        fault_onset_map: {file_name: onset_time_seconds}
        file_names: 与 ds_outs_fault 对应的文件名列表

    Returns:
        {"ablation_roc": ..., "coverage": ..., "timelines": [...]}
    """
    os.makedirs(out_dir, exist_ok=True)
    results = {}

    print("\n" + "=" * 60)
    print("D-S Fusion — Full Ablation Analysis")
    print("=" * 60)

    # 1. 消融 ROC
    print("\n[1/3] Ablation ROC...")
    ablation_path = plot_ablation_roc(ds_outs_fault, ds_outs_normal, out_dir)
    results["ablation_roc_path"] = ablation_path

    # 2. 互补覆盖
    print("\n[2/3] Complementary Coverage...")
    coverage = compute_complementary_coverage(ds_outs_fault, recon_threshold, out_dir)
    results["coverage"] = coverage

    # 3. 逐文件检测时序（仅故障文件）
    print("\n[3/3] Per-file Detection Timeline...")
    timeline_dir = os.path.join(out_dir, "timelines")
    os.makedirs(timeline_dir, exist_ok=True)
    timeline_results = []

    names = file_names if file_names else [f"fault_file_{i}" for i in range(len(ds_outs_fault))]
    for idx, (ds_out, name) in enumerate(zip(ds_outs_fault, names)):
        onset_t = None
        if fault_onset_map:
            onset_t = fault_onset_map.get(name) or fault_onset_map.get(os.path.basename(str(name)))

        phys_m_a = np.array([m[1] for m in ds_out["ds_masses_phys"]])
        ds_m_a = np.array([m[1] for m in ds_out["ds_combined"]])

        fig_path, det_times = plot_detection_timeline_comparison(
            name, ds_out["times"], ds_out["errors"], ds_out["kl_values"],
            phys_m_a, ds_m_a, recon_threshold, timeline_dir, onset_time=onset_t,
        )
        timeline_results.append({
            "file": name,
            "detection_times": det_times,
            "figure": fig_path,
            "onset_time": onset_t,
        })

    results["timelines"] = timeline_results

    # ★ 汇总检测延迟统计
    latencies = {"Reconstruction Error": [], "KL Divergence": [],
                 "Physics Drift": [], "D-S Fusion": []}
    for tr in timeline_results:
        onset = tr.get("onset_time")
        if onset is None:
            continue
        for source, det_t in tr["detection_times"].items():
            if det_t is not None and det_t >= onset:
                latencies[source].append(det_t - onset)

    if any(len(v) > 0 for v in latencies.values()):
        print("\n  Mean Detection Latency (after true onset):")
        for source, lats in latencies.items():
            if lats:
                print(f"    {source}: {np.mean(lats):.0f}s ± {np.std(lats):.0f}s "
                      f"(over {len(lats)} files)")

    # ★ 导出汇总 xlsx
    _save_ablation_summary(results, latencies, out_dir)

    print("=" * 60 + "\n")
    return results


def _save_ablation_summary(
    results: Dict,
    latencies: Dict[str, List[float]],
    out_dir: str,
) -> str:
    """将消融分析汇总保存为 xlsx。"""
    coverage = results.get("coverage", {})

    # Sheet 1: 覆盖统计
    if coverage:
        df_cov = pd.DataFrame([coverage])
    else:
        df_cov = pd.DataFrame()

    # Sheet 2: 检测延迟
    latency_rows = []
    for source, lats in latencies.items():
        if lats:
            latency_rows.append({
                "source": source,
                "mean_latency_s": round(np.mean(lats), 1),
                "std_latency_s": round(np.std(lats), 1),
                "n_files": len(lats),
                "min_latency_s": round(np.min(lats), 1),
                "max_latency_s": round(np.max(lats), 1),
            })
    df_lat = pd.DataFrame(latency_rows) if latency_rows else pd.DataFrame()

    xlsx_path = os.path.join(out_dir, "ds_fusion_ablation_summary.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        if not df_cov.empty:
            df_cov.to_excel(writer, sheet_name="coverage", index=False)
        if not df_lat.empty:
            df_lat.to_excel(writer, sheet_name="detection_latency", index=False)

    print(f"[D-S Fusion] Ablation summary saved: {xlsx_path}")
    return xlsx_path
