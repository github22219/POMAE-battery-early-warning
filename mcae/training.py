"""训练：物理增强损失函数 + 训练循环（无开关，全内置）。"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from .ecm_physics import (
    AdaptiveLossWeights,
    impedance_complex_from_ecm,
    impedance_real_from_ecm,
)

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


def kl_anneal_linear(step: int, k: float = 0.0025, x0_steps: float = 500.0, anneal0: float = 0.2) -> float:
    """线性 KL 退火权重。"""
    return anneal0 * min(1.0, step / max(1.0, x0_steps))


def initialize_ocv_soc_temperature_from_files(
    model: nn.Module,
    files: List[object],
    rest_current_threshold: float = 0.1,
    min_rest_steps: int = 30,
    max_points_per_file: int = 600,
    smoothness_weight: float = 2.0,
    ridge_weight: float = 0.02,
) -> Dict[str, object]:
    """Initialize the constrained OCV-SOC-T residual from normal rest data.

    Each file contributes equal total weight.  Only points preceded by a
    sustained low-current interval are used, so dynamic polarization cannot
    freely redefine the OCV surface.
    """
    if isinstance(model, nn.DataParallel):
        model = model.module
    if not files or not hasattr(model, "ecm"):
        return {"enabled": False, "reason": "no_files_or_ecm", "points": 0}

    voltage_idx = int(getattr(model, "voltage_idx", 0))
    current_idx = int(getattr(model, "current_idx", 0))
    soc_idx = int(getattr(model, "soc_idx", -1))
    if soc_idx < 0:
        return {"enabled": False, "reason": "soc_missing", "points": 0}

    knot_soc = model.ecm.ocv_correction_soc_bp.detach().cpu().numpy().astype(np.float64)
    base_soc = model.ecm.ocv_soc_bp.detach().cpu().numpy().astype(np.float64)
    base_ocv = model.ecm.ocv_values.detach().cpu().numpy().astype(np.float64)
    entropy_soc = model.ecm.entropy_soc_bp.detach().cpu().numpy().astype(np.float64)
    entropy_dudt = model.ecm.entropy_dudt.detach().cpu().numpy().astype(np.float64)

    file_rows: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for file_data in files:
        if len(file_data.x0) < max(int(min_rest_steps), 1):
            continue
        x0_mean = np.asarray(file_data.x0_mean, dtype=np.float64)
        x0_std = np.asarray(file_data.x0_std, dtype=np.float64)
        x1_mean = np.asarray(file_data.x1_mean, dtype=np.float64)
        x1_std = np.asarray(file_data.x1_std, dtype=np.float64)
        voltage = (
            np.asarray(file_data.x0[:, voltage_idx], dtype=np.float64)
            * x0_std[voltage_idx] + x0_mean[voltage_idx]
        )
        baseline = np.asarray(file_data.x0_baseline, dtype=np.float64)
        if baseline.size > voltage_idx:
            voltage = voltage + baseline[voltage_idx]
        current = (
            np.asarray(file_data.x1[:, current_idx], dtype=np.float64)
            * x1_std[current_idx] + x1_mean[current_idx]
        )
        soc = (
            np.asarray(file_data.x1[:, soc_idx], dtype=np.float64)
            * x1_std[soc_idx] + x1_mean[soc_idx]
        )
        soc_scale = max(float(getattr(model, "_resolved_soc_scale", 1.0)), 1e-12)
        soc = np.clip(soc / soc_scale, 0.0, 1.0)
        if file_data.ecm_temperature is None:
            temperature = np.full_like(soc, 25.0)
        else:
            temperature = np.asarray(file_data.ecm_temperature, dtype=np.float64)

        rest = np.isfinite(current) & (np.abs(current) <= max(rest_current_threshold, 0.0))
        stable = rest.copy()
        steps = max(int(min_rest_steps), 1)
        stable[: steps - 1] = False
        for lag in range(1, steps):
            stable[lag:] &= rest[:-lag]
        valid = stable & np.isfinite(voltage) & np.isfinite(soc) & np.isfinite(temperature)
        indices = np.flatnonzero(valid)
        if indices.size == 0:
            continue
        if indices.size > max_points_per_file:
            take = np.linspace(0, indices.size - 1, max_points_per_file).round().astype(int)
            indices = indices[take]

        soc_file = soc[indices]
        temperature_file = temperature[indices]
        fixed_ocv = np.interp(soc_file, base_soc, base_ocv)
        fixed_ocv += (temperature_file - 25.0) * np.interp(
            soc_file, entropy_soc, entropy_dudt
        )
        residual = voltage[indices] - fixed_ocv
        file_rows.append((soc_file, temperature_file, residual))

    if not file_rows:
        return {"enabled": False, "reason": "no_stable_rest_points", "points": 0}

    def _linear_basis(values: np.ndarray, knots: np.ndarray) -> np.ndarray:
        values = np.clip(values, knots[0], knots[-1])
        right = np.searchsorted(knots, values, side="right")
        right = np.clip(right, 1, len(knots) - 1)
        left = right - 1
        width = np.maximum(knots[right] - knots[left], 1e-12)
        fraction = (values - knots[left]) / width
        basis = np.zeros((len(values), len(knots)), dtype=np.float64)
        rows = np.arange(len(values))
        basis[rows, left] = 1.0 - fraction
        basis[rows, right] = fraction
        return basis

    design_parts = []
    target_parts = []
    weight_parts = []
    for soc_file, temperature_file, residual in file_rows:
        basis = _linear_basis(soc_file, knot_soc)
        temperature_scaled = np.clip((temperature_file - 25.0) / 75.0, -0.4, 4.0)
        design_parts.append(np.concatenate([basis, basis * temperature_scaled[:, None]], axis=1))
        target_parts.append(residual)
        weight_parts.append(np.full(len(residual), 1.0 / len(residual), dtype=np.float64))
    design = np.concatenate(design_parts, axis=0)
    target = np.concatenate(target_parts, axis=0)
    weights = np.concatenate(weight_parts, axis=0)

    k = len(knot_soc)
    second_difference = np.zeros((max(k - 2, 0), k), dtype=np.float64)
    for row in range(k - 2):
        second_difference[row, row : row + 3] = (1.0, -2.0, 1.0)
    regularizer = ridge_weight * np.eye(2 * k, dtype=np.float64)
    if second_difference.size:
        regularizer[:k, :k] += smoothness_weight * (second_difference.T @ second_difference)
        regularizer[k:, k:] += (4.0 * smoothness_weight) * (
            second_difference.T @ second_difference
        )
    weighted_design = design * np.sqrt(weights)[:, None]
    weighted_target = target * np.sqrt(weights)
    solution = np.linalg.solve(
        weighted_design.T @ weighted_design + regularizer,
        weighted_design.T @ weighted_target,
    )
    base_values = np.clip(
        solution[:k],
        -0.98 * model.ecm.ocv_correction_limit_v,
        0.98 * model.ecm.ocv_correction_limit_v,
    )
    coefficient_values = np.clip(
        solution[k:] / 75.0,
        -0.98 * model.ecm.ocv_temperature_coefficient_limit_v_per_c,
        0.98 * model.ecm.ocv_temperature_coefficient_limit_v_per_c,
    )

    def _inverse_bounded(values: np.ndarray, limit: float) -> torch.Tensor:
        ratio = np.clip(values / max(float(limit), 1e-12), -0.999, 0.999)
        return torch.from_numpy(np.arctanh(ratio).astype(np.float32))

    with torch.no_grad():
        model.ecm.ocv_correction_raw.copy_(
            _inverse_bounded(base_values, model.ecm.ocv_correction_limit_v).to(
                model.ecm.ocv_correction_raw.device
            )
        )
        model.ecm.ocv_temperature_coefficient_raw.copy_(
            _inverse_bounded(
                coefficient_values,
                model.ecm.ocv_temperature_coefficient_limit_v_per_c,
            ).to(model.ecm.ocv_temperature_coefficient_raw.device)
        )

    prediction = design @ np.concatenate([base_values, coefficient_values * 75.0])
    return {
        "enabled": True,
        "points": int(len(target)),
        "files": int(len(file_rows)),
        "weighted_rmse_v": float(np.sqrt(np.sum(weights * (prediction - target) ** 2) / np.sum(weights))),
        "base_min_v": float(base_values.min()),
        "base_max_v": float(base_values.max()),
        "temperature_coefficient_min_v_per_c": float(coefficient_values.min()),
        "temperature_coefficient_max_v_per_c": float(coefficient_values.max()),
    }


def physics_loss_fn(
    x0_hat: torch.Tensor,
    x0: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    x1: torch.Tensor,
    v_ecm: Optional[torch.Tensor],
    z_ecm: Optional[torch.Tensor],
    voltage_idx: int,
    impedance_idx: int,
    current_idx: int,
    kl_weight: float,
    phys_impedance_weight: float = 0.3,
    phys_rest_weight: float = 0.0,
    phys_step_weight: float = 0.0,
    rest_current_threshold: float = 0.5,
    step_current_threshold: float = 1.0,
    adaptive_weights: Optional[AdaptiveLossWeights] = None,
    z_ecm_multi: Optional[Dict[float, Optional[torch.Tensor]]] = None,
    impedance_map: Optional[Dict[float, int]] = None,
    phys_params: Optional[Dict[str, torch.Tensor]] = None,
    phys_param_smooth_weight: float = 0.0,
    x0_mean: Optional[torch.Tensor] = None,
    x0_std: Optional[torch.Tensor] = None,
    x1_mean: Optional[torch.Tensor] = None,
    x1_std: Optional[torch.Tensor] = None,
    physics_regularization_weight: Optional[float] = None,
    max_physics_fraction: float = 0.1,
    update_adaptive_ema: bool = True,
    v_ecm_abs: Optional[torch.Tensor] = None,
    v_ecm_abs_base: Optional[torch.Tensor] = None,
    ocv_correction_seq: Optional[torch.Tensor] = None,
    ocv_state_offset_seq: Optional[torch.Tensor] = None,
    x0_baseline: Optional[torch.Tensor] = None,
    phys_absolute_voltage_weight: float = 1.0,
    ocv_update_mode: str = "global",
    ocv_rest_loss_weight: float = 1.0,
    ocv_rest_min_consecutive_steps: int = 5,
    ocv_correction_knots: Optional[torch.Tensor] = None,
    ocv_temperature_coefficient_knots: Optional[torch.Tensor] = None,
    phys_ocv_regularization_weight: float = 0.01,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """物理增强损失函数（分阶段参数辨识：搁置→τ / 阶跃→R0 / 阻抗→R_total）。

    L_total = α·(MSE + KL) + β·(L_phys_V + w_rest·L_rest + w_step·L_step + w_z·Σ L_Z)

    关键修复（v3）：
    - 电压损失在物理空间（V²）计算，而非 z-score 空间
      z-score 归一化后 dV 的方差 ≪ 1（归一化基于电压范围而非步变化范围），
      导致 L_phys_V 量级比 L_phys_Z 小 3-4 个数量级，梯度被淹没
    - |dI| 加权消除 CC 恒流段 OCV 漂移干扰
    """
    # 重构 MSE（所有 x0 特征均参与重构）
    recon_mse = nn.functional.mse_loss(x0_hat, x0)
    logvar_c = torch.clamp(logvar, min=-12.0, max=12.0)
    # ★ v2 逐时间步 KL：mu/logvar 为 (B, L, z_dim)
    #    先沿 z_dim 求和得每步 KL → (B, L)，再全局 .mean() 得标量
    #    与 v1 末尾步 KL 量级可比（均为 per-element mean），但覆盖了全部时间步
    #    KL 退火超参 (kl_k, anneal0, x0_steps) 通常无需调整；
    #    若训练初期 KL 过大，可降低 anneal0 或增大 x0_steps
    kld_per_step = -0.5 * (1 + logvar_c - mu.pow(2) - logvar_c.exp()).sum(dim=-1)  # (B, L)
    kld = kld_per_step.mean()  # 标量

    L_phys_V = torch.tensor(0.0, device=x0.device, dtype=x0.dtype)
    L_phys_V_abs = torch.tensor(0.0, device=x0.device, dtype=x0.dtype)
    L_phys_V_abs_rc = torch.tensor(0.0, device=x0.device, dtype=x0.dtype)
    L_phys_V_abs_ocv_rest = torch.tensor(0.0, device=x0.device, dtype=x0.dtype)
    L_phys_OCV_reg = torch.tensor(0.0, device=x0.device, dtype=x0.dtype)
    L_phys_V_rest = torch.tensor(0.0, device=x0.device, dtype=x0.dtype)
    L_phys_R0_step = torch.tensor(0.0, device=x0.device, dtype=x0.dtype)
    L_phys_Z = torch.tensor(0.0, device=x0.device, dtype=x0.dtype)
    L_phys_param_smooth = torch.tensor(0.0, device=x0.device, dtype=x0.dtype)
    mode = str(ocv_update_mode).strip().lower()
    if mode not in {"global", "rest_only", "frozen"}:
        raise ValueError(
            f"Unsupported ocv_update_mode={ocv_update_mode!r}; "
            "expected global, rest_only, or frozen."
        )

    # ---- 电流反归一化辅助函数 ----
    def _to_phys_current(cur_z: torch.Tensor) -> torch.Tensor:
        """将 z-score 归一化电流反归一化到物理 Amps。"""
        if x1_mean is not None and x1_std is not None:
            ci = max(0, min(current_idx, len(x1_mean) - 1))
            return cur_z * x1_std[ci] + x1_mean[ci]
        return cur_z

    def _valid_impedance_mask(z_true: torch.Tensor, z_idx: int) -> torch.Tensor:
        """物理有效阻抗点：有限且反归一化后 Re(Z)>0。"""
        mask = torch.isfinite(z_true)
        if x0_mean is not None and x0_std is not None and 0 <= z_idx < len(x0_mean):
            z_phys = z_true * x0_std[z_idx] + x0_mean[z_idx]
            mask = mask & torch.isfinite(z_phys) & (z_phys > 0.0)
        else:
            mask = mask & (z_true > 0.0)
        return mask

    if v_ecm is not None:
        v_idx = max(0, min(voltage_idx, x0.shape[-1] - 1))
        v_true = x0[:, :, v_idx]  # (B, L)，z-score 归一化

        # ---- 电流物理值（反归一化，用于加权和掩码） ----
        cur_idx = max(0, min(current_idx, x1.shape[-1] - 1))
        current_z = x1[:, :, cur_idx]  # (B, L)
        current_phys = _to_phys_current(current_z)  # (B, L)，物理 Amps
        dI_phys = current_phys[:, 1:] - current_phys[:, :-1]  # (B, L-1)

        # ---- 电压反归一化到物理空间 (Volts) ----
        # 关键：z-score 归一化基于全电压范围（σ_V ≈ 0.1-0.5V），
        # 但单步 dV 仅 1-100mV，归一化后方差 ≪ 1，导致 L_phys_V 量级太小
        # 反归一化到物理 V² 后，与 L_phys_Z (Ω²) 量级可比
        if x0_mean is not None and x0_std is not None:
            vi_safe = max(0, min(v_idx, len(x0_mean) - 1))
            v_true_phys = v_true * x0_std[vi_safe] + x0_mean[vi_safe]
            v_ecm_phys = v_ecm * x0_std[vi_safe] + x0_mean[vi_safe]
        else:
            v_true_phys = v_true
            v_ecm_phys = v_ecm

        if (
            mode in {"rest_only", "frozen"}
            and v_ecm_abs_base is not None
            and ocv_correction_seq is not None
        ):
            v_relative_source = v_ecm_abs_base + ocv_correction_seq.detach()
            v_ecm_phys = v_relative_source - v_relative_source[:, 0:1]

        # ---- L_phys_V: 混合电压损失（差分 + 绝对电平） ----
        # ★ 修复 v6：
        #   1. dV 损失：|dI| 加权差分损失（窗口对齐后参考系自动统一）
        #   2. V_level 损失：将 true 和 ecm 都对齐到各自窗口首点，
        #      消除"文件首点 vs 窗口首点"的参考系偏差
        dV_ecm = v_ecm_phys[:, 1:] - v_ecm_phys[:, :-1]    # (B, L-1)，Volts
        dV_true = v_true_phys[:, 1:] - v_true_phys[:, :-1]  # (B, L-1)，Volts
        w_raw = torch.abs(dI_phys)                          # (B, L-1)
        min_weight = 0.1 * w_raw.detach().mean().clamp(min=0.01)
        w = w_raw.clamp(min=min_weight) + 1e-6              # (B, L-1)
        L_dV = (w * (dV_ecm - dV_true).pow(2)).sum() / w.sum()
        # ★ 窗口级对齐：双方都减去各自窗口首点，参考系统一
        v_ecm_win_aligned = v_ecm_phys - v_ecm_phys[:, 0:1]
        v_true_win_aligned = v_true_phys - v_true_phys[:, 0:1]
        L_level = nn.functional.mse_loss(v_ecm_win_aligned, v_true_win_aligned)
        L_phys_V = L_dV + 0.1 * L_level

        if v_ecm_abs is not None and x0_baseline is not None:
            baseline = x0_baseline
            if baseline.dim() == 1:
                baseline = baseline.unsqueeze(0)
            baseline_v = baseline[:, v_idx].unsqueeze(1)
            v_true_abs = v_true_phys + baseline_v
            # Always report the actual uncalibrated forward error. The training
            # gradient can be routed differently, but checkpoint/evaluation
            # semantics must remain the full absolute ECM prediction.
            L_phys_V_abs = nn.functional.mse_loss(v_ecm_abs, v_true_abs)
            absolute_objective = L_phys_V_abs
            if (
                mode in {"rest_only", "frozen"}
                and v_ecm_abs_base is not None
                and ocv_correction_seq is not None
            ):
                # Dynamic absolute-voltage residuals identify R/RC parameters.
                # Detaching the OCV term prevents a global SOC curve from
                # absorbing temperature/load-dependent terminal-voltage bias.
                v_for_rc = v_ecm_abs_base + ocv_correction_seq.detach()
                L_phys_V_abs_rc = nn.functional.mse_loss(v_for_rc, v_true_abs)
                absolute_objective = L_phys_V_abs_rc

                if mode == "rest_only":
                    rest_point_mask = torch.abs(current_phys) <= max(
                        float(rest_current_threshold), 0.0
                    )
                    min_steps = max(int(ocv_rest_min_consecutive_steps), 1)
                    if min_steps > 1:
                        stable_rest_mask = rest_point_mask.clone()
                        stable_rest_mask[:, :min_steps - 1] = False
                        for lag in range(1, min_steps):
                            stable_rest_mask[:, lag:] &= rest_point_mask[:, :-lag]
                        rest_point_mask = stable_rest_mask
                    if rest_point_mask.any():
                        # Only OCV receives this residual. RC states can be
                        # non-zero just after load removal, so detach the base.
                        v_for_ocv = v_ecm_abs_base.detach() + ocv_correction_seq
                        L_phys_V_abs_ocv_rest = nn.functional.mse_loss(
                            v_for_ocv[rest_point_mask], v_true_abs[rest_point_mask]
                        )
                        absolute_objective = (
                            absolute_objective
                            + max(float(ocv_rest_loss_weight), 0.0)
                            * L_phys_V_abs_ocv_rest
                        )
            L_phys_V = (
                L_phys_V
                + max(float(phys_absolute_voltage_weight), 0.0) * absolute_objective
            )

        if ocv_correction_knots is not None and ocv_correction_knots.numel() >= 3:
            if mode == "frozen":
                ocv_correction_knots = ocv_correction_knots.detach()
            first_diff = ocv_correction_knots[1:] - ocv_correction_knots[:-1]
            second_diff = first_diff[1:] - first_diff[:-1]
            L_phys_OCV_reg = (
                0.1 * ocv_correction_knots.pow(2).mean()
                + second_diff.pow(2).mean()
            )
            L_phys_V = L_phys_V + max(float(phys_ocv_regularization_weight), 0.0) * L_phys_OCV_reg
        if ocv_state_offset_seq is not None:
            state_offset_for_reg = ocv_state_offset_seq
            if mode == "frozen":
                state_offset_for_reg = state_offset_for_reg.detach()
            state_offset_regularizer = 0.1 * state_offset_for_reg.pow(2).mean()
            L_phys_OCV_reg = L_phys_OCV_reg + state_offset_regularizer
            L_phys_V = L_phys_V + max(
                float(phys_ocv_regularization_weight), 0.0
            ) * state_offset_regularizer
        if (
            ocv_temperature_coefficient_knots is not None
            and ocv_temperature_coefficient_knots.numel() >= 3
        ):
            if mode == "frozen":
                ocv_temperature_coefficient_knots = (
                    ocv_temperature_coefficient_knots.detach()
                )
            coefficient_first = (
                ocv_temperature_coefficient_knots[1:]
                - ocv_temperature_coefficient_knots[:-1]
            )
            coefficient_second = coefficient_first[1:] - coefficient_first[:-1]
            coefficient_regularizer = (
                0.1 * ocv_temperature_coefficient_knots.pow(2).mean()
                + coefficient_second.pow(2).mean()
            )
            L_phys_OCV_reg = L_phys_OCV_reg + coefficient_regularizer
            L_phys_V = L_phys_V + max(
                float(phys_ocv_regularization_weight), 0.0
            ) * coefficient_regularizer

        # ---- 搁置期电压损失（I≈0 时极化衰减主导 → 辨识 τ1/τ2） ----
        if phys_rest_weight > 0:
            rest_mask = (torch.abs(current_phys[:, :-1]) < rest_current_threshold) & \
                        (torch.abs(current_phys[:, 1:]) < rest_current_threshold)
            if rest_mask.any() and rest_mask.sum() >= 2:
                L_phys_V_rest = nn.functional.mse_loss(
                    dV_ecm[rest_mask], dV_true[rest_mask])

        # ---- 电流阶跃边沿 R0 损失（|dI| 大时 ΔV≈ΔI·R0 → 辨识 R0） ----
        if phys_step_weight > 0:
            step_mask = (torch.abs(dI_phys) > step_current_threshold)
            if step_mask.any() and step_mask.sum() >= 2:
                L_phys_R0_step = nn.functional.mse_loss(
                    dV_ecm[step_mask], dV_true[step_mask])

    # ---- 多频点阻抗损失（NaN 安全） ----
    L_phys_Z_freqs: Dict[float, float] = {}
    if z_ecm_multi is not None and impedance_map is not None:
        for freq_hz, z_pred in sorted(z_ecm_multi.items()):
            if z_pred is None:
                continue
            z_idx = impedance_map.get(freq_hz, -1)
            if z_idx < 0 or z_idx >= x0.shape[-1]:
                continue
            z_true = x0[:, :, z_idx]  # (B, L) 或 (B,)
            if z_pred.dim() == 1 and z_true.dim() == 2:
                z_pred = z_pred.unsqueeze(1).expand_as(z_true)
            valid_mask = _valid_impedance_mask(z_true, z_idx)
            # NaN/异常值安全：跳过缺失或物理无效点
            if not valid_mask.any():
                continue
            if valid_mask.sum() < z_true.numel():
                valid_pred = z_pred[valid_mask]
                valid_true = z_true[valid_mask]
                if valid_pred.numel() > 0:
                    L_freq = nn.functional.mse_loss(valid_pred, valid_true)
                else:
                    continue
            else:
                L_freq = nn.functional.mse_loss(z_pred, z_true)
            L_phys_Z = L_phys_Z + L_freq
            L_phys_Z_freqs[freq_hz] = float(L_freq.detach().cpu())

    # ---- 向后兼容：单频点阻抗（z_ecm_multi 为空时回退） ----
    if (z_ecm_multi is None or len(z_ecm_multi) == 0) and z_ecm is not None and impedance_idx >= 0:
        z_idx = max(0, min(impedance_idx, x0.shape[-1] - 1))
        z_true = x0[:, :, z_idx]
        if z_ecm.dim() == 1 and z_true.dim() == 2:
            z_ecm = z_ecm.unsqueeze(1).expand_as(z_true)
        valid_mask = _valid_impedance_mask(z_true, z_idx)
        if valid_mask.any():
            if valid_mask.sum() < z_true.numel():
                if z_ecm.dim() == 2 and z_ecm.shape[1] == x0.shape[1]:
                    valid_pred = z_ecm[valid_mask]
                    valid_true = z_true[valid_mask]
                else:
                    valid_pred = z_ecm
                    valid_true = z_true[valid_mask]
                if valid_pred.numel() > 0:
                    L_phys_Z = nn.functional.mse_loss(valid_pred, valid_true)
            elif z_ecm.dim() == 2 and z_ecm.shape[1] == x0.shape[1]:
                L_phys_Z = nn.functional.mse_loss(z_ecm, z_true)
            else:
                L_phys_Z = nn.functional.mse_loss(z_ecm, z_true.mean(dim=1))

    # ---- ECM 参数平滑正则（可选，默认关闭以不改变主模块效果） ----
    if phys_params is not None and phys_param_smooth_weight > 0:
        smooth_terms = []
        for key in ("R0", "R1", "R2", "tau1", "tau2"):
            p = phys_params.get(key)
            if p is None or p.dim() < 2 or p.shape[1] < 2:
                continue
            log_p = torch.log(torch.clamp(p, min=1e-12))
            smooth_terms.append((log_p[:, 1:] - log_p[:, :-1]).pow(2).mean())
        if smooth_terms:
            L_phys_param_smooth = torch.stack(smooth_terms).mean()

    # 原始物理损失（各分量加权求和，用于日志记录）
    L_physics_raw_unweighted = (L_phys_V + phys_rest_weight * L_phys_V_rest +
                                phys_step_weight * L_phys_R0_step +
                                phys_impedance_weight * L_phys_Z +
                                phys_param_smooth_weight * L_phys_param_smooth)

    # ---- 自适应归一化各物理损失分量（解决量级不匹配） ----
    # 问题：L_phys_Z 初始 ≈1，L_phys_V 初始 ≈0.01，差 100 倍
    # 直接相加 → V 梯度被淹没 → V 永远不下降
    # 方案：对每个分量除以其自身的 EMA 均值，使各分量量级统一到 ~1
    if adaptive_weights is not None:
        with torch.no_grad():
            mom = 0.05
            if not hasattr(adaptive_weights, '_ema_V'):
                adaptive_weights.register_buffer('_ema_V', L_phys_V.detach().clone())
                adaptive_weights.register_buffer('_ema_Vrest', L_phys_V_rest.detach().clone())
                adaptive_weights.register_buffer('_ema_R0step', L_phys_R0_step.detach().clone())
                adaptive_weights.register_buffer('_ema_Z', L_phys_Z.detach().clone())
                adaptive_weights.register_buffer('_ema_param_smooth', L_phys_param_smooth.detach().clone())
            elif update_adaptive_ema:
                adaptive_weights._ema_V.mul_(1 - mom).add_(mom * L_phys_V.detach())
                adaptive_weights._ema_Vrest.mul_(1 - mom).add_(mom * L_phys_V_rest.detach())
                adaptive_weights._ema_R0step.mul_(1 - mom).add_(mom * L_phys_R0_step.detach())
                adaptive_weights._ema_Z.mul_(1 - mom).add_(mom * L_phys_Z.detach())
                if not hasattr(adaptive_weights, '_ema_param_smooth'):
                    adaptive_weights.register_buffer('_ema_param_smooth', L_phys_param_smooth.detach().clone())
                else:
                    adaptive_weights._ema_param_smooth.mul_(1 - mom).add_(mom * L_phys_param_smooth.detach())

        eps = 1e-8
        L_phys_V_norm = L_phys_V / adaptive_weights._ema_V.clamp(min=eps)
        L_phys_V_rest_norm = L_phys_V_rest / adaptive_weights._ema_Vrest.clamp(min=eps)
        L_phys_R0_step_norm = L_phys_R0_step / adaptive_weights._ema_R0step.clamp(min=eps)
        L_phys_Z_norm = L_phys_Z / adaptive_weights._ema_Z.clamp(min=eps)
        L_phys_param_smooth_norm = L_phys_param_smooth / adaptive_weights._ema_param_smooth.clamp(min=eps)

        L_physics_raw = (L_phys_V_norm + phys_rest_weight * L_phys_V_rest_norm +
                         phys_step_weight * L_phys_R0_step_norm +
                         phys_impedance_weight * L_phys_Z_norm +
                         phys_param_smooth_weight * L_phys_param_smooth_norm)
    else:
        L_physics_raw = L_physics_raw_unweighted

    L_recon = recon_mse + kl_weight * kld

    if adaptive_weights is not None:
        total_loss, (alpha, beta) = adaptive_weights(
            L_recon,
            L_physics_raw,
            update_ema=update_adaptive_ema,
            fixed_physics_weight=physics_regularization_weight,
            max_physics_fraction=max_physics_fraction,
        )
    else:
        alpha = torch.tensor(1.0, device=x0.device)
        beta = torch.tensor(0.1, device=x0.device)
        total_loss = L_recon + beta * L_physics_raw

    physics_contribution = (total_loss - L_recon).detach()

    metrics = {
        "recon_mse": float(recon_mse.detach().cpu()),
        "kld": float(kld.detach().cpu()),
        "physics_contribution": float(physics_contribution.cpu()),
        "L_physics": float(L_physics_raw_unweighted.detach().cpu()),
        "L_phys_V": float(L_phys_V.detach().cpu()),
        "L_phys_V_abs": float(L_phys_V_abs.detach().cpu()),
        "L_phys_V_abs_rc": float(L_phys_V_abs_rc.detach().cpu()),
        "L_phys_V_abs_ocv_rest": float(L_phys_V_abs_ocv_rest.detach().cpu()),
        "L_phys_OCV_reg": float(L_phys_OCV_reg.detach().cpu()),
        "L_phys_V_rest": float(L_phys_V_rest.detach().cpu()),
        "L_phys_R0_step": float(L_phys_R0_step.detach().cpu()),
        "L_phys_Z": float(L_phys_Z.detach().cpu()),
        "L_phys_param_smooth": float(L_phys_param_smooth.detach().cpu()),
        "alpha": float(alpha.detach().cpu()) if isinstance(alpha, torch.Tensor) else alpha,
        "beta": float(beta.detach().cpu()) if isinstance(beta, torch.Tensor) else beta,
    }
    # 附加各频点阻抗损失
    for freq_hz, loss_val in L_phys_Z_freqs.items():
        metrics[f"L_phys_Z_{freq_hz}Hz"] = loss_val
    return total_loss, metrics


def train_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int = 100,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
    noise_scale: float = 0.0,
    phys_impedance_weight: float = 0.3,
    phys_rest_weight: float = 0.5,
    phys_step_weight: float = 0.3,
    rest_current_threshold: float = 0.1,
    step_current_threshold: float = 0.3,
    phys_weight: float = 0.1,
    physics_warmup_epochs: int = 10,
    max_physics_fraction: float = 0.1,
    kl_k: float = 0.0025,
    kl_x0_steps: float = 500.0,
    kl_anneal0: float = 0.2,
    checkpoint_dir: Optional[str] = None,
    checkpoint_freq: int = 1,
    val_loader: Optional[DataLoader] = None,
    enable_early_stop: bool = True,
    early_stop_patience: int = 10,
    early_stop_min_delta: float = 1e-4,
    enable_physics: bool = True,
    input_noise_std: float = 0.0,
    phys_absolute_voltage_weight: float = 1.0,
    phys_ocv_regularization_weight: float = 0.01,
    ocv_update_mode: str = "global",
    ocv_rest_loss_weight: float = 1.0,
    ocv_rest_min_consecutive_steps: int = 5,
    ecm_checkpoint_weight: float = 0.25,
    ecm_learning_rate_multiplier: float = 2.0,
    ocv_learning_rate_multiplier: float = 10.0,
) -> Tuple[Dict[str, List[float]], Dict]:
    """PhysicalMCAE 训练（物理损失 + 自适应权重 + KL退火 + 早停）。

    Args:
        enable_physics: 若为 False，完全跳过物理损失计算（消融实验用）。
        input_noise_std: ★ 泛化修复：训练时对 x0/x1 添加高斯噪声的标准差（z-score 空间）。
                         0.0 = 关闭。推荐 0.005~0.02，模拟传感器噪声增强泛化性。
    """

    adaptive_weights = AdaptiveLossWeights(
        init_alpha=1.0, init_beta=phys_weight,
    ).to(device)
    # EMA buffers are used only for scale matching. ECM regularization weight
    # is fixed/bounded and is deliberately not optimized as a second task.
    for parameter in adaptive_weights.parameters():
        parameter.requires_grad_(False)

    named_parameters = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    ocv_parameter_suffixes = (
        "ocv_correction_raw",
        "ocv_temperature_coefficient_raw",
    )
    ocv_parameters = [
        parameter for name, parameter in named_parameters
        if name.endswith(ocv_parameter_suffixes)
        or name.startswith((
            "ocv_state_offset_head.",
            "ocv_state_offset_residual_head.",
        ))
    ]
    ecm_prefixes = ("ecm.", "physics_param_head.", "temp_scale_R_head.",
                    "temp_scale_tau_head.", "polarization_init_head.",
                    "slow_rc_head.")
    ecm_parameters = [
        parameter for name, parameter in named_parameters
        if name.startswith(ecm_prefixes) and not name.endswith(ocv_parameter_suffixes)
    ]
    specialized_ids = {id(parameter) for parameter in ocv_parameters + ecm_parameters}
    base_parameters = [parameter for _, parameter in named_parameters if id(parameter) not in specialized_ids]
    parameter_groups = [{"params": base_parameters, "lr": lr}]
    if ecm_parameters:
        parameter_groups.append({
            "params": ecm_parameters,
            "lr": lr * max(float(ecm_learning_rate_multiplier), 0.0),
        })
    if ocv_parameters:
        parameter_groups.append({
            "params": ocv_parameters,
            "lr": lr * max(float(ocv_learning_rate_multiplier), 0.0),
        })
    opt = torch.optim.Adam(parameter_groups, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=5, min_lr=1e-7,
    )

    history: Dict[str, List[float]] = {
        "loss": [], "recon": [], "kld": [],
        "L_physics": [], "L_physics_raw": [], "L_phys_V": [], "L_phys_V_abs": [],
        "L_phys_V_abs_rc": [], "L_phys_V_abs_ocv_rest": [],
        "L_phys_OCV_reg": [], "L_phys_V_rest": [], "L_phys_R0_step": [], "L_phys_Z": [],
        "alpha": [], "beta": [],
        "val_loss": [], "val_recon": [], "val_kld": [], "val_physics": [], "val_L_physics_raw": [],
        "val_L_phys_V": [], "val_L_phys_V_abs": [],
        "val_L_phys_V_abs_rc": [], "val_L_phys_V_abs_ocv_rest": [],
        "val_L_phys_OCV_reg": [], "val_L_phys_V_rest": [], "val_L_phys_R0_step": [], "val_L_phys_Z": [], "val_alpha": [], "val_beta": [],
        # 可学习物理参数收敛历史
        "ecm_bias_R0": [], "ecm_bias_R1": [], "ecm_bias_T1": [], "ecm_bias_R2": [], "ecm_bias_T2": [],
        "ecm_logscale_R0": [], "ecm_logscale_R1": [], "ecm_logscale_T1": [], "ecm_logscale_R2": [], "ecm_logscale_T2": []
    }

    best_state = None
    best_loss_metric = float("inf")
    best_validation_reconstruction = float("inf")
    best_validation_ecm_mse = float("inf")
    step = 0
    loss_no_improve = 0
    use_val_metric = val_loader is not None
    voltage_idx = getattr(model, "voltage_idx", 0)
    current_idx = getattr(model, "current_idx", 0)
    impedance_idx = getattr(model, "impedance_idx", -1)
    impedance_map: Dict[float, int] = getattr(model, "impedance_map", {})

    # 提取归一化统计量（用于物理损失中电流/电压反归一化）
    x0_mean = getattr(model, "_x0_mean", None)
    x0_std = getattr(model, "_x0_std", None)
    x1_mean = getattr(model, "_x1_mean", None)
    x1_std = getattr(model, "_x1_std", None)

    try:
        for epoch in range(epochs):
            model.train()
            if enable_physics:
                warmup = max(int(physics_warmup_epochs), 0)
                warmup_scale = 1.0 if warmup == 0 else min(1.0, float(epoch + 1) / float(warmup))
                current_phys_weight = max(float(phys_weight), 0.0) * warmup_scale
            else:
                current_phys_weight = 0.0
            total_loss = 0.0; total_recon = 0.0; total_kld = 0.0
            total_phys = 0.0; total_phys_raw = 0.0; total_phys_v = 0.0; total_phys_v_abs = 0.0
            total_phys_v_abs_rc = 0.0; total_phys_v_abs_ocv_rest = 0.0
            total_phys_ocv_reg = 0.0; total_phys_v_rest = 0.0; total_phys_r0_step = 0.0; total_phys_z = 0.0
            total_alpha = 0.0; total_beta = 0.0; steps = 0

            iterator = tqdm(loader, desc=f"epoch {epoch + 1}/{epochs}") if tqdm else loader
            for batch in iterator:
                x0, x1, _t = batch[:3]
                x0_baseline = batch[3] if len(batch) > 3 else None
                ecm_temperature = batch[4] if len(batch) > 4 else None
                x0, x1 = x0.to(device), x1.to(device)
                if x0_baseline is not None:
                    x0_baseline = x0_baseline.to(device)
                if ecm_temperature is not None:
                    ecm_temperature = ecm_temperature.to(device)

                # ★ 泛化修复：训练时对输入添加高斯噪声（模拟传感器噪声/工况扰动）
                #   仅在训练时生效，验证/测试时不加噪声
                if input_noise_std > 0.0 and model.training:
                    x0 = x0 + torch.randn_like(x0) * input_noise_std
                    x1 = x1 + torch.randn_like(x1) * input_noise_std

                kl_weight = kl_anneal_linear(step, k=kl_k, x0_steps=kl_x0_steps, anneal0=kl_anneal0)

                if enable_physics:
                    fwd = model(
                        x0, x1,
                        noise_scale=noise_scale if noise_scale > 0 else None,
                        return_physics=True,
                        ecm_temperature=ecm_temperature,
                    )
                    loss, metrics = physics_loss_fn(
                        fwd["x0_hat"], x0, fwd["mu"], fwd["logvar"], x1=x1,
                        v_ecm=fwd.get("v_ecm"), z_ecm=fwd.get("z_ecm"),
                        voltage_idx=voltage_idx, impedance_idx=impedance_idx,
                        current_idx=current_idx,
                        kl_weight=kl_weight,
                        phys_impedance_weight=phys_impedance_weight,
                        phys_rest_weight=phys_rest_weight,
                        phys_step_weight=phys_step_weight,
                        rest_current_threshold=rest_current_threshold,
                        step_current_threshold=step_current_threshold,
                        adaptive_weights=adaptive_weights,
                        z_ecm_multi=fwd.get("z_ecm_multi"), impedance_map=impedance_map,
                        x0_mean=x0_mean, x0_std=x0_std,
                        x1_mean=x1_mean, x1_std=x1_std,
                        physics_regularization_weight=current_phys_weight,
                        max_physics_fraction=max_physics_fraction,
                        update_adaptive_ema=True,
                        v_ecm_abs=fwd.get("v_ecm_abs"),
                        v_ecm_abs_base=fwd.get("v_ecm_abs_base"),
                        ocv_correction_seq=fwd.get("ocv_correction_seq"),
                        ocv_state_offset_seq=fwd.get("ocv_state_offset_seq"),
                        x0_baseline=x0_baseline,
                        phys_absolute_voltage_weight=phys_absolute_voltage_weight,
                        ocv_update_mode=ocv_update_mode,
                        ocv_rest_loss_weight=ocv_rest_loss_weight,
                        ocv_rest_min_consecutive_steps=ocv_rest_min_consecutive_steps,
                        ocv_correction_knots=fwd.get("ocv_correction_knots"),
                        ocv_temperature_coefficient_knots=fwd.get(
                            "ocv_temperature_coefficient_knots"
                        ),
                        phys_ocv_regularization_weight=phys_ocv_regularization_weight,
                    )
                else:
                    # ★ 消融模式：纯 AE（无物理损失），仅 MSE + KL
                    x0_hat, mu, logvar = model(x0, x1)
                    recon_mse = nn.functional.mse_loss(x0_hat, x0)
                    logvar_c = torch.clamp(logvar, min=-12.0, max=12.0)
                    kld_per_step = -0.5 * (1 + logvar_c - mu.pow(2) - logvar_c.exp()).sum(dim=-1)
                    kld = kld_per_step.mean()
                    loss = recon_mse + kl_weight * kld
                    metrics = {
                        "recon_mse": float(recon_mse.detach().cpu()),
                        "kld": float(kld.detach().cpu()),
                        "physics_contribution": 0.0,
                        "L_physics": 0.0, "L_phys_V": 0.0,
                        "L_phys_V_abs": 0.0, "L_phys_V_abs_rc": 0.0,
                        "L_phys_V_abs_ocv_rest": 0.0, "L_phys_OCV_reg": 0.0,
                        "L_phys_V_rest": 0.0, "L_phys_R0_step": 0.0, "L_phys_Z": 0.0,
                        "alpha": 1.0, "beta": 0.0,
                    }

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                opt.step()

                total_loss += float(loss.detach().cpu())
                total_recon += metrics["recon_mse"]; total_kld += metrics["kld"]
                # L_physics: 记录 β * raw（加权贡献，与 total_loss 可比）
                total_phys += metrics["physics_contribution"]
                total_phys_raw += metrics["L_physics"]
                total_phys_v += metrics["L_phys_V"]
                total_phys_v_abs += metrics.get("L_phys_V_abs", 0.0)
                total_phys_v_abs_rc += metrics.get("L_phys_V_abs_rc", 0.0)
                total_phys_v_abs_ocv_rest += metrics.get("L_phys_V_abs_ocv_rest", 0.0)
                total_phys_ocv_reg += metrics.get("L_phys_OCV_reg", 0.0); total_phys_v_rest += metrics.get("L_phys_V_rest", 0.0); total_phys_r0_step += metrics.get("L_phys_R0_step", 0.0); total_phys_z += metrics["L_phys_Z"]
                total_alpha += metrics["alpha"]; total_beta += metrics["beta"]
                steps += 1; step += 1

                if tqdm:
                    postfix = {"loss": total_loss / steps, "recon": total_recon / steps, "phys": total_phys / steps, "a": total_alpha / steps, "b": total_beta / steps}
                    iterator.set_postfix(**postfix)

            if steps > 0:
                for k, v in [("loss", total_loss), ("recon", total_recon), ("kld", total_kld),
                             ("L_physics", total_phys), ("L_physics_raw", total_phys_raw),
                             ("L_phys_V", total_phys_v),
                             ("L_phys_V_abs", total_phys_v_abs),
                             ("L_phys_V_abs_rc", total_phys_v_abs_rc),
                             ("L_phys_V_abs_ocv_rest", total_phys_v_abs_ocv_rest),
                             ("L_phys_OCV_reg", total_phys_ocv_reg),
                             ("L_phys_V_rest", total_phys_v_rest),
                             ("L_phys_R0_step", total_phys_r0_step),
                             ("L_phys_Z", total_phys_z),
                             ("alpha", total_alpha), ("beta", total_beta)]:
                    history[k].append(v / steps)

                # ---- 记录可学习物理参数 ----
                if hasattr(model, "ecm"):
                    b = model.ecm.ecm_bias.detach().cpu().numpy()
                    ls = model.ecm.ecm_log_scale.detach().cpu().numpy()
                    history["ecm_bias_R0"].append(float(b[0]))
                    history["ecm_bias_R1"].append(float(b[1]))
                    history["ecm_bias_T1"].append(float(b[2]))
                    history["ecm_bias_R2"].append(float(b[3]))
                    history["ecm_bias_T2"].append(float(b[4]))
                    history["ecm_logscale_R0"].append(float(ls[0]))
                    history["ecm_logscale_R1"].append(float(ls[1]))
                    history["ecm_logscale_T1"].append(float(ls[2]))
                    history["ecm_logscale_R2"].append(float(ls[3]))
                    history["ecm_logscale_T2"].append(float(ls[4]))


            # 验证集
            if use_val_metric and val_loader is not None:
                model.eval()
                val_loss = 0.0; val_recon = 0.0; val_kld = 0.0; val_phys = 0.0; val_phys_raw = 0.0
                val_phys_v = 0.0; val_phys_v_abs = 0.0
                val_phys_v_abs_rc = 0.0; val_phys_v_abs_ocv_rest = 0.0
                val_phys_ocv_reg = 0.0; val_phys_v_rest = 0.0; val_phys_r0_step = 0.0; val_phys_z = 0.0; val_alpha = 0.0; val_beta = 0.0; val_steps = 0
                with torch.no_grad():
                    for batch in val_loader:
                        x0, x1, _t = batch[:3]
                        x0_baseline = batch[3] if len(batch) > 3 else None
                        ecm_temperature = batch[4] if len(batch) > 4 else None
                        x0, x1 = x0.to(device), x1.to(device)
                        if x0_baseline is not None:
                            x0_baseline = x0_baseline.to(device)
                        if ecm_temperature is not None:
                            ecm_temperature = ecm_temperature.to(device)
                        kl_weight = kl_anneal_linear(step, k=kl_k, x0_steps=kl_x0_steps, anneal0=kl_anneal0)

                        if enable_physics:
                            fwd = model(
                                x0, x1, return_physics=True,
                                ecm_temperature=ecm_temperature,
                            )
                            val_total, metrics = physics_loss_fn(
                                fwd["x0_hat"], x0, fwd["mu"], fwd["logvar"], x1=x1,
                                v_ecm=fwd.get("v_ecm"), z_ecm=fwd.get("z_ecm"),
                                voltage_idx=voltage_idx, impedance_idx=impedance_idx,
                                current_idx=current_idx,
                                kl_weight=kl_weight,
                                phys_impedance_weight=phys_impedance_weight,
                                phys_rest_weight=phys_rest_weight,
                                phys_step_weight=phys_step_weight,
                                rest_current_threshold=rest_current_threshold,
                                step_current_threshold=step_current_threshold,
                                adaptive_weights=adaptive_weights,
                                z_ecm_multi=fwd.get("z_ecm_multi"), impedance_map=impedance_map,
                                x0_mean=x0_mean, x0_std=x0_std,
                                x1_mean=x1_mean, x1_std=x1_std,
                                physics_regularization_weight=current_phys_weight,
                                max_physics_fraction=max_physics_fraction,
                                update_adaptive_ema=False,
                                v_ecm_abs=fwd.get("v_ecm_abs"),
                                v_ecm_abs_base=fwd.get("v_ecm_abs_base"),
                                ocv_correction_seq=fwd.get("ocv_correction_seq"),
                                ocv_state_offset_seq=fwd.get("ocv_state_offset_seq"),
                                x0_baseline=x0_baseline,
                                phys_absolute_voltage_weight=phys_absolute_voltage_weight,
                                ocv_update_mode=ocv_update_mode,
                                ocv_rest_loss_weight=ocv_rest_loss_weight,
                                ocv_rest_min_consecutive_steps=ocv_rest_min_consecutive_steps,
                                ocv_correction_knots=fwd.get("ocv_correction_knots"),
                                ocv_temperature_coefficient_knots=fwd.get(
                                    "ocv_temperature_coefficient_knots"
                                ),
                                phys_ocv_regularization_weight=phys_ocv_regularization_weight,
                            )
                        else:
                            # ★ 消融模式：纯 AE 验证
                            x0_hat, mu, logvar = model(x0, x1)
                            recon_mse = nn.functional.mse_loss(x0_hat, x0)
                            logvar_c = torch.clamp(logvar, min=-12.0, max=12.0)
                            kld_per_step = -0.5 * (1 + logvar_c - mu.pow(2) - logvar_c.exp()).sum(dim=-1)
                            kld = kld_per_step.mean()
                            val_total = recon_mse + kl_weight * kld
                            metrics = {
                                "recon_mse": float(recon_mse.detach().cpu()),
                                "kld": float(kld.detach().cpu()),
                                "physics_contribution": 0.0,
                                "L_physics": 0.0, "L_phys_V": 0.0,
                                "L_phys_V_abs": 0.0, "L_phys_V_abs_rc": 0.0,
                                "L_phys_V_abs_ocv_rest": 0.0, "L_phys_OCV_reg": 0.0,
                                "L_phys_V_rest": 0.0, "L_phys_R0_step": 0.0, "L_phys_Z": 0.0,
                                "alpha": 1.0, "beta": 0.0,
                            }

                        val_loss += float(val_total.detach().cpu())
                        val_recon += metrics["recon_mse"]
                        val_kld += metrics["kld"]
                        val_phys += metrics["physics_contribution"]
                        val_phys_raw += metrics["L_physics"]
                        val_phys_v += metrics["L_phys_V"]
                        val_phys_v_abs += metrics.get("L_phys_V_abs", 0.0)
                        val_phys_v_abs_rc += metrics.get("L_phys_V_abs_rc", 0.0)
                        val_phys_v_abs_ocv_rest += metrics.get("L_phys_V_abs_ocv_rest", 0.0)
                        val_phys_ocv_reg += metrics.get("L_phys_OCV_reg", 0.0)
                        val_phys_v_rest += metrics.get("L_phys_V_rest", 0.0)
                        val_phys_r0_step += metrics.get("L_phys_R0_step", 0.0)
                        val_phys_z += metrics["L_phys_Z"]
                        val_alpha += metrics["alpha"]
                        val_beta += metrics["beta"]
                        val_steps += 1
                if val_steps > 0:
                    for k, v in [
                        ("val_loss", val_loss), ("val_recon", val_recon), ("val_kld", val_kld),
                        ("val_physics", val_phys), ("val_L_physics_raw", val_phys_raw),
                        ("val_L_phys_V", val_phys_v), ("val_L_phys_V_rest", val_phys_v_rest),
                        ("val_L_phys_V_abs", val_phys_v_abs), ("val_L_phys_OCV_reg", val_phys_ocv_reg),
                        ("val_L_phys_V_abs_rc", val_phys_v_abs_rc),
                        ("val_L_phys_V_abs_ocv_rest", val_phys_v_abs_ocv_rest),
                        ("val_L_phys_R0_step", val_phys_r0_step),
                        ("val_L_phys_Z", val_phys_z),
                        ("val_alpha", val_alpha), ("val_beta", val_beta),
                    ]:
                        history[k].append(v / val_steps)
                model.train()

            # 早停指标：用验证集重构损失（不受自适应权重α/β动态影响）
            if use_val_metric and history["val_recon"]:
                current_metric = float(history["val_recon"][-1])
                if enable_physics and history["val_L_phys_V_abs"]:
                    current_metric += max(float(ecm_checkpoint_weight), 0.0) * float(history["val_L_phys_V_abs"][-1])
            else:
                current_metric = float(history["recon"][-1])
            scheduler.step(current_metric)

            # Checkpoint selection follows normal-data generalization only.
            # ECM diagnostics never enter this metric.
            if current_metric + early_stop_min_delta < best_loss_metric:
                best_loss_metric = current_metric
                best_validation_reconstruction = float(
                    history["val_recon"][-1] if use_val_metric else history["recon"][-1]
                )
                if enable_physics and history["val_L_phys_V_abs"]:
                    best_validation_ecm_mse = float(history["val_L_phys_V_abs"][-1])
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                loss_no_improve = 0
            else:
                loss_no_improve += 1

            if enable_early_stop and early_stop_patience > 0 and loss_no_improve >= early_stop_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

            if checkpoint_dir and ((epoch + 1) % checkpoint_freq == 0):
                os.makedirs(checkpoint_dir, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(checkpoint_dir, f"checkpoint_epoch{epoch + 1}.pth"))

            msg = f"Epoch [{epoch + 1:03d}/{epochs}] Loss: {history['loss'][-1]:.4f} (R: {history['recon'][-1]:.4f} KLD: {history['kld'][-1]:.4f} P_raw: {history['L_physics_raw'][-1]:.4f})"
            if use_val_metric and len(history["val_loss"]) > epoch:
                msg += (
                    f" || Val: {history['val_loss'][-1]:.4f}"
                    f" (R: {history['val_recon'][-1]:.4f} KLD: {history['val_kld'][-1]:.4f}"
                    f" P_raw: {history['val_L_physics_raw'][-1]:.4f})"
                )
            msg += f" || α={history['alpha'][-1]:.4f} β={history['beta'][-1]:.4f} LR={opt.param_groups[0]['lr']:.2e}"
            # 每 5 个 epoch 打印一次物理参数值（减少刷屏）
            if (epoch + 1) % 5 == 0 or epoch == 0:
                parts = []
                if hasattr(model, "ecm"):
                    b = model.ecm.ecm_bias.detach().cpu().numpy()
                    ls = model.ecm.ecm_log_scale.detach().cpu().numpy()
                    parts.append(f"bias=[{b[0]:.2f},{b[1]:.2f},{b[2]:.2f},{b[3]:.2f},{b[4]:.2f}]")
                    parts.append(f"log_s=[{ls[0]:.2f},{ls[1]:.2f},{ls[2]:.2f},{ls[3]:.2f},{ls[4]:.2f}]")
                if parts:
                    msg += "\n       PhysParams: " + " | ".join(parts)
            (tqdm.write(msg) if tqdm else print(msg))

    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving current model...")
        if checkpoint_dir:
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, f"checkpoint_interrupted.pth"))

    if best_state is not None:
        model.load_state_dict(best_state)
    stopped_early = bool(enable_early_stop and early_stop_patience > 0 and loss_no_improve >= early_stop_patience)
    return history, {
        "stopped_early": stopped_early,
        "stopped_epoch": len(history["loss"]),
        "best_checkpoint_metric": float(best_loss_metric),
        "best_validation_reconstruction": float(best_validation_reconstruction),
        "best_validation_ecm_mse": float(best_validation_ecm_mse),
        "checkpoint_ecm_weight": float(max(ecm_checkpoint_weight, 0.0)),
        "ecm_learning_rate_multiplier": float(max(ecm_learning_rate_multiplier, 0.0)),
        "ocv_learning_rate_multiplier": float(max(ocv_learning_rate_multiplier, 0.0)),
        "ocv_update_mode": str(ocv_update_mode),
        "ocv_rest_loss_weight": float(max(ocv_rest_loss_weight, 0.0)),
        "ocv_rest_min_consecutive_steps": int(max(ocv_rest_min_consecutive_steps, 1)),
        "physics_regularization_weight": float(max(phys_weight, 0.0)),
        "max_physics_fraction": float(max(max_physics_fraction, 0.0)),
    }


def refine_ecm_branch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int = 10,
    lr: float = 2e-4,
    weight_decay: float = 0.0,
    val_loader: Optional[DataLoader] = None,
    phys_impedance_weight: float = 0.3,
    phys_rest_weight: float = 0.5,
    phys_step_weight: float = 0.3,
    rest_current_threshold: float = 0.1,
    step_current_threshold: float = 0.3,
    phys_absolute_voltage_weight: float = 1.0,
    phys_ocv_regularization_weight: float = 0.01,
    ocv_update_mode: str = "global",
    ocv_rest_loss_weight: float = 1.0,
    ocv_rest_min_consecutive_steps: int = 5,
    balance_files: bool = True,
    continuous_files: bool = True,
    continuous_chunk_size: int = 512,
    param_smooth_tau_s: float = 30.0,
    continuous_dv_weight: float = 0.2,
    continuous_huber_delta_v: float = 0.05,
    continuous_max_impedance_fraction: float = 0.5,
    continuous_mse_weight: float = 0.25,
    continuous_tail_weight: float = 0.0,
    continuous_tail_fraction: float = 0.10,
    continuous_file_tail_weight: float = 0.0,
    continuous_file_tail_fraction: float = 0.25,
    ocv_state_learning_rate_multiplier: float = 1.0,
    low_soc_rest_weight: float = 1.0,
    low_soc_rest_threshold: float = 0.15,
    continuous_files_per_optimizer_step: int = 0,
    train_shared_encoder: bool = False,
    shared_encoder_learning_rate_multiplier: float = 0.05,
    latent_anchor_weight: float = 10.0,
    max_anomaly_reconstruction_drift: float = 0.005,
    anomaly_guard_batches: int = 8,
    max_validation_worsening: float = 0.0,
) -> Tuple[Dict[str, List[float]], Dict]:
    """Fit the ECM branch after joint anomaly-model training.

    The default ECM-only mode preserves anomaly scores exactly. Optional shared
    encoder training sends chronological raw-ECM gradients into the causal
    latent while anchoring it to the source representation. Only normal
    training/validation loaders should be passed to this function.
    """
    if epochs <= 0:
        return {"loss": [], "voltage_mse": [], "val_voltage_mse": []}, {
            "enabled": False,
            "epochs": 0,
            "anomaly_max_abs_change": 0.0,
        }

    if isinstance(model, nn.DataParallel):
        raise ValueError("refine_ecm_branch requires an unwrapped model")

    trainable_prefixes = (
        "ecm.", "physics_param_head.", "temp_scale_R_head.",
        "temp_scale_tau_head.", "polarization_init_head.",
        "slow_rc_head.", "hysteresis_head.", "ocv_state_offset_head.",
        "ocv_state_offset_residual_head.", "ocv_file_state_head.",
        "ocv_file_shape_head.",
        "ocv_file_curve_head.",
        "soc_calibration_head.",
    )
    shared_encoder_prefixes = (
        "encoder_proj.", "enc_h0", "encoder_gru.", "enc_ln.", "enc_mu.",
    )
    effective_trainable_prefixes = trainable_prefixes + (
        shared_encoder_prefixes if train_shared_encoder else ()
    )
    original_requires_grad = {
        name: parameter.requires_grad for name, parameter in model.named_parameters()
    }
    ocv_before = None
    if hasattr(model, "ecm") and hasattr(model.ecm, "ocv_correction_raw"):
        ocv_before = {
            "base": model.ecm.ocv_correction_raw.detach().cpu().clone(),
            "temperature": model.ecm.ocv_temperature_coefficient_raw.detach().cpu().clone(),
            "state_offset": {
                name: value.detach().cpu().clone()
                for prefix in (
                    "ocv_state_offset_head.",
                    "ocv_state_offset_residual_head.",
                    "ocv_file_state_head.",
                    "ocv_file_shape_head.",
                    "ocv_file_curve_head.",
                    "soc_calibration_head.",
                )
                for name, value in model.state_dict().items()
                if name.startswith(prefix)
            },
        }
    ecm_parameters = []
    shared_encoder_parameters = []
    for name, parameter in model.named_parameters():
        is_trainable = name.startswith(effective_trainable_prefixes)
        if (
            str(ocv_update_mode).strip().lower() == "frozen"
            and name.startswith((
                "ocv_state_offset_head.",
                "ocv_state_offset_residual_head.",
                "ocv_file_state_head.",
                "ocv_file_shape_head.",
                "ocv_file_curve_head.",
                "soc_calibration_head.",
            ))
        ):
            is_trainable = False
        parameter.requires_grad_(is_trainable)
        if parameter.requires_grad:
            if name.startswith(shared_encoder_prefixes):
                shared_encoder_parameters.append(parameter)
            else:
                ecm_parameters.append(parameter)
    if not ecm_parameters:
        raise RuntimeError("No ECM branch parameters were found for refinement")

    voltage_idx = getattr(model, "voltage_idx", 0)
    current_idx = getattr(model, "current_idx", 0)
    impedance_idx = getattr(model, "impedance_idx", -1)
    impedance_map: Dict[float, int] = getattr(model, "impedance_map", {})
    x0_mean = getattr(model, "_x0_mean", None)
    x0_std = getattr(model, "_x0_std", None)
    x1_mean = getattr(model, "_x1_mean", None)
    x1_std = getattr(model, "_x1_std", None)

    state_offset_parameters = [
        parameter for name, parameter in model.named_parameters()
        if parameter.requires_grad and name.startswith((
            "ocv_state_offset_head.",
            "ocv_state_offset_residual_head.",
            "ocv_file_state_head.",
            "ocv_file_shape_head.",
            "ocv_file_curve_head.",
            "soc_calibration_head.",
        ))
    ]
    state_offset_ids = {id(parameter) for parameter in state_offset_parameters}
    other_ecm_parameters = [
        parameter for parameter in ecm_parameters
        if id(parameter) not in state_offset_ids
    ]
    parameter_groups = []
    if other_ecm_parameters:
        parameter_groups.append({"params": other_ecm_parameters, "lr": lr})
    if state_offset_parameters:
        parameter_groups.append({
            "params": state_offset_parameters,
            "lr": lr * max(float(ocv_state_learning_rate_multiplier), 0.0),
        })
    if shared_encoder_parameters:
        parameter_groups.append({
            "params": shared_encoder_parameters,
            "lr": lr * max(float(shared_encoder_learning_rate_multiplier), 0.0),
        })
    opt = torch.optim.Adam(parameter_groups, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=3, min_lr=1e-7,
    )
    history: Dict[str, List[float]] = {
        "loss": [], "voltage_mse": [], "val_voltage_mse": [],
        "anomaly_reconstruction_drift": [],
    }
    best_state = None
    best_metric = float("inf")
    initial_validation_mse = float("inf")
    selected_epoch = 0
    selected_anomaly_drift = 0.0

    refinement_loader = loader
    file_balanced_training = False
    train_file_indices = getattr(loader.dataset, "sample_file_indices", None)
    if (
        balance_files and train_file_indices is not None
        and len(train_file_indices) == len(loader.dataset)
        and len(train_file_indices) > 0
    ):
        file_ids = np.asarray(train_file_indices, dtype=np.int64)
        counts = np.bincount(file_ids)
        sample_weights = np.asarray(
            [1.0 / max(int(counts[file_id]), 1) for file_id in file_ids],
            dtype=np.float64,
        )
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights), replacement=True,
            generator=torch.Generator().manual_seed(20260806),
        )
        refinement_loader = DataLoader(
            loader.dataset,
            batch_size=loader.batch_size,
            sampler=sampler,
            num_workers=0,
            collate_fn=loader.collate_fn,
            pin_memory=loader.pin_memory,
            drop_last=loader.drop_last,
        )
        file_balanced_training = True

    def _validation_loaders(source: DataLoader) -> List[DataLoader]:
        sample_file_indices = getattr(source.dataset, "sample_file_indices", None)
        if (
            not balance_files or sample_file_indices is None
            or len(sample_file_indices) != len(source.dataset)
        ):
            return [source]
        file_ids = np.asarray(sample_file_indices, dtype=np.int64)
        grouped = []
        for file_id in np.unique(file_ids):
            indices = np.flatnonzero(file_ids == file_id).tolist()
            grouped.append(DataLoader(
                Subset(source.dataset, indices),
                batch_size=source.batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=source.collate_fn,
                pin_memory=source.pin_memory,
            ))
        return grouped or [source]

    reference_batch = next(iter(loader), None)
    reference_reconstruction = None
    if reference_batch is not None:
        ref_x0, ref_x1 = reference_batch[:2]
        model.eval()
        with torch.no_grad():
            reference_reconstruction = model(
                ref_x0.to(device), ref_x1.to(device), noise_scale=0.0,
            )[0].detach().cpu()

    train_files = getattr(loader.dataset, "files", None) if continuous_files else None
    validation_source = val_loader if val_loader is not None else loader
    validation_files = (
        getattr(validation_source.dataset, "files", None) if continuous_files else None
    )
    use_continuous_files = bool(train_files) and bool(validation_files)

    anomaly_guard = []
    if train_shared_encoder and anomaly_guard_batches > 0:
        model.eval()
        with torch.no_grad():
            for batch_index, batch in enumerate(validation_source):
                if batch_index >= int(anomaly_guard_batches):
                    break
                guard_x0, guard_x1 = batch[:2]
                guard_x0 = guard_x0.to(device)
                guard_x1 = guard_x1.to(device)
                guard_prediction = model(
                    guard_x0, guard_x1, noise_scale=0.0,
                )[0].detach().cpu()
                anomaly_guard.append((
                    guard_x0.detach().cpu(), guard_x1.detach().cpu(),
                    guard_prediction,
                ))

    def _anomaly_reconstruction_drift() -> float:
        if not anomaly_guard:
            return 0.0
        drift = 0.0
        with torch.no_grad():
            for guard_x0, guard_x1, reference in anomaly_guard:
                prediction = model(
                    guard_x0.to(device), guard_x1.to(device), noise_scale=0.0,
                )[0].detach().cpu()
                drift = max(drift, float((prediction - reference).abs().max()))
        return drift

    def _cache_continuous_files(files):
        cached = []
        model.eval()
        for file_data in files:
            x0_cpu = torch.from_numpy(np.asarray(file_data.x0, dtype=np.float32)).unsqueeze(0)
            x1_cpu = torch.from_numpy(np.asarray(file_data.x1, dtype=np.float32)).unsqueeze(0)
            if x0_cpu.size(1) == 0:
                continue
            with torch.no_grad():
                latent = model.encode_full_sequence_mu(
                    x0_cpu.to(device), x1_cpu.to(device),
                    chunk_size=continuous_chunk_size,
                ).detach().cpu()
            vi = max(0, min(voltage_idx, x0_cpu.size(-1) - 1))
            if x0_mean is not None and x0_std is not None:
                voltage = x0_cpu[:, :, vi] * x0_std[vi].cpu() + x0_mean[vi].cpu()
            else:
                voltage = x0_cpu[:, :, vi]
            baseline = getattr(file_data, "x0_baseline", None)
            if baseline is not None and len(baseline) > vi:
                voltage = voltage + float(baseline[vi])
            temperature = getattr(file_data, "ecm_temperature", None)
            if temperature is not None:
                temperature = torch.from_numpy(np.asarray(temperature, dtype=np.float32)).unsqueeze(0)
            context = None
            context_x0 = getattr(file_data, "ecm_context_x0", None)
            context_x1 = getattr(file_data, "ecm_context_x1", None)
            if context_x0 is not None and context_x1 is not None:
                context_x0_cpu = torch.from_numpy(
                    np.asarray(context_x0, dtype=np.float32)
                ).unsqueeze(0)
                context_x1_cpu = torch.from_numpy(
                    np.asarray(context_x1, dtype=np.float32)
                ).unsqueeze(0)
                with torch.no_grad():
                    context_z = model.encode_full_sequence_mu(
                        context_x0_cpu.to(device), context_x1_cpu.to(device),
                        chunk_size=continuous_chunk_size,
                    ).detach().cpu()
                context_temperature = getattr(file_data, "ecm_context_temperature", None)
                if context_temperature is not None:
                    context_temperature = torch.from_numpy(
                        np.asarray(context_temperature, dtype=np.float32)
                    ).unsqueeze(0)
                context = {
                    "x1": context_x1_cpu,
                    "z": context_z,
                    "temperature": context_temperature,
                }
            impedances = {
                float(freq): torch.from_numpy(np.asarray(values, dtype=np.float32))
                for freq, values in (getattr(file_data, "ecm_impedance", None) or {}).items()
            }
            cached.append({
                "name": getattr(file_data, "name", "unknown"),
                "x0": x0_cpu,
                "x1": x1_cpu,
                "z": latent,
                "voltage": voltage,
                "temperature": temperature,
                "impedances": impedances,
                "context": context,
            })
        return cached

    continuous_train_cache = _cache_continuous_files(train_files) if use_continuous_files else []
    continuous_val_cache = _cache_continuous_files(validation_files) if use_continuous_files else []

    def _detach_state(value):
        if isinstance(value, tuple):
            return tuple(item.detach() for item in value)
        return {name: item.detach() for name, item in value.items()}

    def _stable_rest_mask(current: torch.Tensor) -> torch.Tensor:
        mask = torch.abs(current) <= max(float(rest_current_threshold), 0.0)
        min_steps = max(int(ocv_rest_min_consecutive_steps), 1)
        if min_steps > 1 and mask.size(1) > 0:
            stable = mask.clone()
            stable[:, :min_steps - 1] = False
            for lag in range(1, min_steps):
                stable[:, lag:] &= mask[:, :-lag]
            mask = stable
        return mask

    def _continuous_file_objective(
        cached_file, backward: bool, gradient_scale: float = 1.0,
    ):
        n = cached_file["x1"].size(1)
        chunk_size = max(int(continuous_chunk_size), 1)
        n_chunks = max((n + chunk_size - 1) // chunk_size, 1)
        rc_state = None
        parameter_state = None
        previous_pred = None
        previous_true = None
        encoder_state = None
        objective_total = 0.0
        squared_error_sum = 0.0
        valid_count = 0
        mode = str(ocv_update_mode).strip().lower()

        # Warm up the causal state on the preceding training segment when
        # evaluating a temporally held-out validation segment.
        context = cached_file.get("context")
        if context is not None and not backward:
            context_n = context["x1"].size(1)
            context_chunk = max(int(continuous_chunk_size), 1)
            for context_start in range(0, context_n, context_chunk):
                context_end = min(context_start + context_chunk, context_n)
                context_x1 = context["x1"][:, context_start:context_end].to(device)
                context_z = context["z"][:, context_start:context_end].to(device)
                context_temperature = context.get("temperature")
                if context_temperature is not None:
                    context_temperature = context_temperature[:, context_start:context_end].to(device)
                context_out = model.forward_continuous_ecm_chunk(
                    context_z, context_x1, ecm_temperature=context_temperature,
                    rc_state=rc_state, parameter_state=parameter_state,
                    param_smooth_tau_s=param_smooth_tau_s,
                )
                rc_state = _detach_state(context_out["rc_state"])
                parameter_state = _detach_state(context_out["parameter_state"])

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            x1 = cached_file["x1"][:, start:end].to(device)
            source_z = cached_file["z"][:, start:end].to(device)
            if train_shared_encoder:
                x0 = cached_file["x0"][:, start:end].to(device)
                z, encoder_state = model.encode_continuous_chunk_mu(
                    x0, x1, encoder_state=encoder_state,
                )
                encoder_state = encoder_state.detach()
            else:
                z = source_z
            target = cached_file["voltage"][:, start:end].to(device)
            temperature = cached_file["temperature"]
            if temperature is not None:
                temperature = temperature[:, start:end].to(device)
            out = model.forward_continuous_ecm_chunk(
                z, x1, ecm_temperature=temperature,
                rc_state=rc_state, parameter_state=parameter_state,
                param_smooth_tau_s=param_smooth_tau_s,
            )
            rc_state = _detach_state(out["rc_state"])
            parameter_state = _detach_state(out["parameter_state"])

            raw_prediction = out["v_ecm_abs"]
            valid = (
                torch.isfinite(target) & torch.isfinite(raw_prediction)
                & (out["soc_fraction_unclipped"] >= 0.0)
                & (out["soc_fraction_unclipped"] <= 1.0)
            )
            if mode in {"rest_only", "frozen"}:
                prediction = out["v_ecm_abs_base"] + out["ocv_correction_seq"].detach()
            else:
                prediction = raw_prediction
            # Low-SOC, stable-rest samples carry the OCV information that is
            # otherwise diluted by long high-SOC drive segments.  The weight
            # is bounded by the caller and defaults to one for compatibility.
            soc_weight = torch.ones_like(target)
            if float(low_soc_rest_weight) > 1.0:
                low_soc = out["soc_fraction_unclipped"] <= float(
                    low_soc_rest_threshold
                )
                low_soc_rest = low_soc & _stable_rest_mask(out["current_phys"])
                soc_weight = torch.where(
                    low_soc_rest,
                    torch.full_like(soc_weight, float(low_soc_rest_weight)),
                    soc_weight,
                )
            if valid.any():
                valid_weight = soc_weight[valid]
                valid_weight = valid_weight / valid_weight.mean().clamp(min=1e-6)
                voltage_loss = nn.functional.huber_loss(
                    prediction[valid], target[valid], reduction="none",
                    delta=max(float(continuous_huber_delta_v), 1e-6),
                )
                voltage_loss = (voltage_loss * valid_weight).mean()
                voltage_loss = voltage_loss + max(float(continuous_mse_weight), 0.0) * (
                    (prediction[valid] - target[valid]).pow(2) * valid_weight
                ).mean()
                # Penalize the high-error tail within each file.  This keeps
                # the objective file-local and differentiable, so a few
                # difficult low-SOC segments cannot be hidden by a good
                # average voltage fit.
                tail_weight = max(float(continuous_tail_weight), 0.0)
                tail_fraction = min(max(float(continuous_tail_fraction), 1e-3), 1.0)
                mse_values = (prediction[valid] - target[valid]).pow(2)
                if tail_weight > 0.0 and mse_values.numel() > 0:
                    tail_count = max(1, int(np.ceil(mse_values.numel() * tail_fraction)))
                    tail_loss = torch.topk(
                        mse_values, k=min(tail_count, mse_values.numel()), largest=True,
                    ).values.mean()
                    voltage_loss = voltage_loss + tail_weight * tail_loss
                raw_error = raw_prediction[valid] - target[valid]
                squared_error_sum += float(raw_error.detach().pow(2).sum().cpu())
                valid_count += int(valid.sum().item())
            else:
                voltage_loss = raw_prediction.sum() * 0.0

            dv_prediction = prediction
            dv_target = target
            if previous_pred is not None:
                dv_prediction = torch.cat([previous_pred, dv_prediction], dim=1)
                dv_target = torch.cat([previous_true, dv_target], dim=1)
            if dv_prediction.size(1) > 1:
                dv_loss = nn.functional.huber_loss(
                    dv_prediction[:, 1:] - dv_prediction[:, :-1],
                    dv_target[:, 1:] - dv_target[:, :-1],
                    delta=max(float(continuous_huber_delta_v) * 0.2, 1e-6),
                )
            else:
                dv_loss = voltage_loss * 0.0
            previous_pred = prediction[:, -1:].detach()
            previous_true = target[:, -1:].detach()

            rest_loss = voltage_loss * 0.0
            if mode == "rest_only":
                rest_mask = _stable_rest_mask(out["current_phys"]) & valid
                if rest_mask.any():
                    ocv_prediction = out["v_ecm_abs_base"].detach() + out["ocv_correction_seq"]
                    rest_weights = soc_weight[rest_mask]
                    rest_weights = rest_weights / rest_weights.mean().clamp(min=1e-6)
                    rest_loss = nn.functional.huber_loss(
                        ocv_prediction[rest_mask], target[rest_mask], reduction="none",
                        delta=max(float(continuous_huber_delta_v), 1e-6),
                    )
                    rest_loss = (rest_loss * rest_weights).mean()

            impedance_loss = voltage_loss * 0.0
            impedance_terms = 0
            for freq, target_values in cached_file["impedances"].items():
                target_components = target_values[start:end].to(device)
                if target_components.ndim == 1:
                    target_re = target_components
                    target_im = None
                else:
                    target_re = target_components[:, 0]
                    target_im = (
                        target_components[:, 1]
                        if target_components.size(1) > 1 else None
                    )
                    if (
                        target_im is not None
                        and target_components.size(1) > 2
                    ):
                        phase = target_components[:, 2]
                        derived_im = target_re * torch.tan(
                            torch.deg2rad(torch.clamp(phase, -89.0, 89.0))
                        )
                        target_im = torch.where(
                            torch.isfinite(target_im), target_im, derived_im,
                        )
                predicted_re, predicted_im = impedance_complex_from_ecm(
                    out["phys_params"]["R0"][0], out["phys_params"]["R1"][0],
                    out["phys_params"]["tau1"][0], out["phys_params"]["R2"][0],
                    out["phys_params"]["tau2"][0], freq_hz=freq,
                )
                re_valid = (
                    torch.isfinite(target_re) & torch.isfinite(predicted_re)
                    & (target_re > 0.0)
                )
                if re_valid.any():
                    scale = target_re[re_valid].detach().abs().median().clamp(min=1e-5)
                    impedance_loss = impedance_loss + nn.functional.huber_loss(
                        predicted_re[re_valid] / scale,
                        target_re[re_valid] / scale,
                        delta=0.2,
                    )
                    impedance_terms += 1
                    if target_im is not None:
                        # The two-RC model has no inductive branch. Positive
                        # Im(Z) is therefore treated as out-of-model wiring or
                        # fixture behavior instead of distorting R/tau.
                        im_valid = (
                            torch.isfinite(target_im)
                            & torch.isfinite(predicted_im)
                            & (target_im <= 0.0)
                        )
                        if im_valid.any():
                            impedance_loss = impedance_loss + nn.functional.huber_loss(
                                predicted_im[im_valid] / scale,
                                target_im[im_valid] / scale,
                                delta=0.2,
                            )
                            impedance_terms += 1
            if impedance_terms:
                impedance_loss = impedance_loss / impedance_terms
            impedance_contribution = max(float(phys_impedance_weight), 0.0) * impedance_loss
            if impedance_terms and continuous_max_impedance_fraction >= 0.0:
                impedance_cap = (
                    max(float(continuous_max_impedance_fraction), 0.0)
                    * voltage_loss.detach().clamp(min=1e-8)
                )
                impedance_contribution = impedance_contribution * torch.clamp(
                    impedance_cap / impedance_contribution.detach().clamp(min=1e-12),
                    max=1.0,
                )

            chunk_objective = (
                max(float(phys_absolute_voltage_weight), 0.0) * voltage_loss
                + max(float(continuous_dv_weight), 0.0) * dv_loss
                + max(float(ocv_rest_loss_weight), 0.0) * rest_loss
                + impedance_contribution
            )
            if train_shared_encoder:
                chunk_objective = chunk_objective + max(
                    float(latent_anchor_weight), 0.0
                ) * nn.functional.mse_loss(z, source_z)
            state_offset_for_reg = out["ocv_state_offset_seq"]
            if mode == "frozen":
                state_offset_for_reg = state_offset_for_reg.detach()
            chunk_objective = chunk_objective + max(
                float(phys_ocv_regularization_weight), 0.0
            ) * 0.1 * state_offset_for_reg.pow(2).mean()
            file_curve = out.get("ocv_file_curve")
            if file_curve is not None and file_curve.size(-1) >= 3:
                curve_second_difference = (
                    file_curve[..., 2:] - 2.0 * file_curve[..., 1:-1]
                    + file_curve[..., :-2]
                )
                chunk_objective = chunk_objective + max(
                    float(phys_ocv_regularization_weight), 0.0
                ) * curve_second_difference.pow(2).mean()
            soc_offset = out.get("soc_offset")
            soc_scale = out.get("soc_scale")
            if soc_offset is not None and soc_scale is not None:
                soc_calibration_regularizer = (
                    (soc_offset / 0.15).pow(2).mean()
                    + torch.log(torch.clamp(soc_scale, min=1e-6)).pow(2).mean() / 0.04
                )
                chunk_objective = chunk_objective + 0.1 * max(
                    float(phys_ocv_regularization_weight), 0.0
                ) * soc_calibration_regularizer
            scaled_objective = (
                chunk_objective / n_chunks * max(float(gradient_scale), 0.0)
            )
            objective_total += float(chunk_objective.detach().cpu()) / n_chunks
            if backward:
                scaled_objective.backward()

        knots = model.ecm.ocv_correction_values()
        temp_knots = model.ecm.ocv_temperature_coefficient_values()
        if mode == "frozen":
            knots = knots.detach()
            temp_knots = temp_knots.detach()
        ocv_regularizer = 0.1 * knots.pow(2).mean()
        ocv_regularizer = ocv_regularizer + (knots[2:] - 2 * knots[1:-1] + knots[:-2]).pow(2).mean()
        ocv_regularizer = ocv_regularizer + 0.1 * temp_knots.pow(2).mean()
        ocv_regularizer = ocv_regularizer + (
            temp_knots[2:] - 2 * temp_knots[1:-1] + temp_knots[:-2]
        ).pow(2).mean()
        regularization = max(float(phys_ocv_regularization_weight), 0.0) * ocv_regularizer
        objective_total += float(regularization.detach().cpu())
        if backward and regularization.requires_grad:
            (regularization * max(float(gradient_scale), 0.0)).backward()
        mse = squared_error_sum / max(valid_count, 1)
        return objective_total, mse

    def _batch_objective(batch, backward: bool):
        x0, x1 = batch[:2]
        x0_baseline = batch[3] if len(batch) > 3 else None
        ecm_temperature = batch[4] if len(batch) > 4 else None
        x0, x1 = x0.to(device), x1.to(device)
        if x0_baseline is not None:
            x0_baseline = x0_baseline.to(device)
        if ecm_temperature is not None:
            ecm_temperature = ecm_temperature.to(device)

        fwd = model(
            x0, x1, noise_scale=0.0, return_physics=True,
            ecm_temperature=ecm_temperature,
        )
        zeros = torch.zeros_like(fwd["mu"])
        objective, metrics = physics_loss_fn(
            x0.detach(), x0, zeros, zeros, x1=x1,
            v_ecm=fwd.get("v_ecm"), z_ecm=fwd.get("z_ecm"),
            voltage_idx=voltage_idx, impedance_idx=impedance_idx,
            current_idx=current_idx, kl_weight=0.0,
            phys_impedance_weight=phys_impedance_weight,
            phys_rest_weight=phys_rest_weight,
            phys_step_weight=phys_step_weight,
            rest_current_threshold=rest_current_threshold,
            step_current_threshold=step_current_threshold,
            z_ecm_multi=fwd.get("z_ecm_multi"), impedance_map=impedance_map,
            phys_params=fwd.get("phys_params"),
            x0_mean=x0_mean, x0_std=x0_std,
            x1_mean=x1_mean, x1_std=x1_std,
            v_ecm_abs=fwd.get("v_ecm_abs"),
            v_ecm_abs_base=fwd.get("v_ecm_abs_base"),
            ocv_correction_seq=fwd.get("ocv_correction_seq"),
            ocv_state_offset_seq=fwd.get("ocv_state_offset_seq"),
            x0_baseline=x0_baseline,
            phys_absolute_voltage_weight=phys_absolute_voltage_weight,
            ocv_update_mode=ocv_update_mode,
            ocv_rest_loss_weight=ocv_rest_loss_weight,
            ocv_rest_min_consecutive_steps=ocv_rest_min_consecutive_steps,
            ocv_correction_knots=fwd.get("ocv_correction_knots"),
            ocv_temperature_coefficient_knots=fwd.get(
                "ocv_temperature_coefficient_knots"
            ),
            phys_ocv_regularization_weight=phys_ocv_regularization_weight,
        )
        if backward:
            opt.zero_grad()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(
                ecm_parameters + shared_encoder_parameters,
                max_norm=10.0,
            )
            opt.step()
        return float(objective.detach().cpu()), float(metrics["L_phys_V_abs"])

    def _validation_file_metrics() -> List[float]:
        per_file_validation_mse = []
        with torch.no_grad():
            if use_continuous_files:
                for cached_file in continuous_val_cache:
                    _, voltage_mse = _continuous_file_objective(
                        cached_file, backward=False,
                    )
                    per_file_validation_mse.append(voltage_mse)
            else:
                for file_loader in _validation_loaders(validation_source):
                    file_voltage_mse = 0.0
                    file_steps = 0
                    for batch in file_loader:
                        _, voltage_mse = _batch_objective(batch, backward=False)
                        file_voltage_mse += voltage_mse
                        file_steps += 1
                    if file_steps > 0:
                        per_file_validation_mse.append(
                            file_voltage_mse / file_steps
                        )
        return per_file_validation_mse

    def _validation_metric() -> float:
        values = _validation_file_metrics()
        return float(np.mean(values)) if values else float("inf")

    def _validation_worst_metric() -> float:
        values = _validation_file_metrics()
        return float(np.max(values)) if values else float("inf")

    try:
        # eval() keeps the frozen encoder deterministic and disables dropout in
        # the parameter head; gradients for the ECM branch remain enabled.
        model.eval()
        train_file_weights = np.ones(len(continuous_train_cache), dtype=np.float64)
        initial_train_file_mses: List[float] = []
        if use_continuous_files and continuous_file_tail_weight > 0.0:
            with torch.no_grad():
                initial_train_file_mses = [
                    _continuous_file_objective(cached_file, backward=False)[1]
                    for cached_file in continuous_train_cache
                ]
            hard_count = max(1, int(np.ceil(
                len(initial_train_file_mses)
                * np.clip(continuous_file_tail_fraction, 1e-3, 1.0)
            )))
            hard_indices = np.argsort(initial_train_file_mses)[-hard_count:]
            train_file_weights[hard_indices] += max(
                float(continuous_file_tail_weight), 0.0
            )
            train_file_weights /= max(float(train_file_weights.mean()), 1e-12)
        initial_validation_mse = _validation_metric()
        initial_validation_worst_mse = _validation_worst_metric()
        best_metric = initial_validation_mse
        best_worst_metric = initial_validation_worst_mse
        best_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
            if name.startswith(effective_trainable_prefixes)
        }
        for epoch in range(epochs):
            total_loss = 0.0
            total_voltage_mse = 0.0
            steps = 0
            if use_continuous_files:
                order = np.random.default_rng(20260806 + epoch).permutation(
                    len(continuous_train_cache)
                )
                iterator = list(order)
                if tqdm:
                    iterator = tqdm(iterator, desc=f"ECM continuous refine {epoch + 1}/{epochs}")
                files_per_step = int(continuous_files_per_optimizer_step)
                if files_per_step <= 0:
                    files_per_step = len(continuous_train_cache)
                files_per_step = max(1, min(files_per_step, len(continuous_train_cache)))
                ordered_indices = list(iterator)
                for group_start in range(0, len(ordered_indices), files_per_step):
                    group_indices = ordered_indices[group_start:group_start + files_per_step]
                    group_weight_sum = max(
                        float(train_file_weights[group_indices].sum()), 1e-12
                    )
                    opt.zero_grad()
                    for cache_index in group_indices:
                        loss_value, voltage_mse = _continuous_file_objective(
                            continuous_train_cache[cache_index], backward=True,
                            gradient_scale=float(train_file_weights[cache_index])
                            / group_weight_sum,
                        )
                        total_loss += loss_value
                        total_voltage_mse += voltage_mse
                        steps += 1
                    torch.nn.utils.clip_grad_norm_(
                        ecm_parameters + shared_encoder_parameters,
                        max_norm=10.0,
                    )
                    opt.step()
            else:
                iterator = (
                    tqdm(refinement_loader, desc=f"ECM refine {epoch + 1}/{epochs}")
                    if tqdm else refinement_loader
                )
                for batch in iterator:
                    loss_value, voltage_mse = _batch_objective(batch, backward=True)
                    total_loss += loss_value
                    total_voltage_mse += voltage_mse
                    steps += 1
            train_loss = total_loss / max(steps, 1)
            train_voltage_mse = total_voltage_mse / max(steps, 1)
            history["loss"].append(train_loss)
            history["voltage_mse"].append(train_voltage_mse)

            val_voltage_mse = _validation_metric()
            val_worst_voltage_mse = _validation_worst_metric()
            history["val_voltage_mse"].append(val_voltage_mse)
            history.setdefault("val_worst_voltage_mse", []).append(val_worst_voltage_mse)
            anomaly_drift = _anomaly_reconstruction_drift()
            history["anomaly_reconstruction_drift"].append(anomaly_drift)
            scheduler.step(val_voltage_mse)
            drift_is_admissible = (
                not train_shared_encoder
                or anomaly_drift <= max(float(max_anomaly_reconstruction_drift), 0.0)
            )
            worst_is_admissible = (
                val_worst_voltage_mse
                <= best_worst_metric + max(float(max_validation_worsening), 0.0)
            )
            if val_voltage_mse < best_metric and drift_is_admissible and worst_is_admissible:
                best_metric = val_voltage_mse
                best_worst_metric = val_worst_voltage_mse
                selected_epoch = epoch + 1
                selected_anomaly_drift = anomaly_drift
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                    if name.startswith(effective_trainable_prefixes)
                }
            print(
                f"ECM refine [{epoch + 1:03d}/{epochs}] "
                f"loss={train_loss:.6f} train_abs_mse={train_voltage_mse:.6f} "
                f"val_abs_mse={val_voltage_mse:.6f} "
                f"val_worst_mse={val_worst_voltage_mse:.6f} "
                f"anomaly_drift={anomaly_drift:.6f} "
                f"admissible={drift_is_admissible and worst_is_admissible}"
            )

        if best_state is not None:
            current_state = model.state_dict()
            current_state.update(best_state)
            model.load_state_dict(current_state)

        anomaly_max_abs_change = 0.0
        if reference_batch is not None and reference_reconstruction is not None:
            ref_x0, ref_x1 = reference_batch[:2]
            with torch.no_grad():
                refined_reconstruction = model(
                    ref_x0.to(device), ref_x1.to(device), noise_scale=0.0,
                )[0].detach().cpu()
            anomaly_max_abs_change = float(
                (refined_reconstruction - reference_reconstruction).abs().max()
            )
            if not train_shared_encoder and anomaly_max_abs_change != 0.0:
                raise RuntimeError(
                    "ECM-only refinement changed the anomaly reconstruction: "
                    f"max_abs_change={anomaly_max_abs_change:.3e}"
                )

        ocv_max_abs_change = 0.0
        if ocv_before is not None:
            base_change = (
                model.ecm.ocv_correction_raw.detach().cpu() - ocv_before["base"]
            ).abs().max()
            temperature_change = (
                model.ecm.ocv_temperature_coefficient_raw.detach().cpu()
                - ocv_before["temperature"]
            ).abs().max()
            ocv_max_abs_change = float(torch.maximum(base_change, temperature_change))
            state_offset_change = max(
                float((value.detach().cpu() - ocv_before["state_offset"][name]).abs().max())
                for name, value in model.state_dict().items()
                if name in ocv_before["state_offset"]
            )
            ocv_max_abs_change = max(ocv_max_abs_change, state_offset_change)
            if str(ocv_update_mode).strip().lower() == "frozen" and ocv_max_abs_change != 0.0:
                raise RuntimeError(
                    "Frozen OCV changed during ECM-only refinement: "
                    f"max_abs_change={ocv_max_abs_change:.3e}"
                )
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(original_requires_grad[name])

    return history, {
        "enabled": True,
        "epochs": int(epochs),
        "initial_validation_absolute_voltage_mse": float(
            initial_validation_mse
        ),
        "best_validation_absolute_voltage_mse": float(best_metric),
        "initial_validation_worst_voltage_mse": float(initial_validation_worst_mse),
        "best_validation_worst_voltage_mse": float(best_worst_metric),
        "selected_epoch": int(selected_epoch),
        "anomaly_max_abs_change": float(anomaly_max_abs_change),
        "ocv_max_abs_change": float(ocv_max_abs_change),
        "trainable_parameter_count": int(sum(
            p.numel() for p in ecm_parameters + shared_encoder_parameters
        )),
        "shared_encoder_regularization": bool(train_shared_encoder),
        "shared_encoder_parameter_count": int(sum(
            p.numel() for p in shared_encoder_parameters
        )),
        "shared_encoder_learning_rate_multiplier": float(max(
            shared_encoder_learning_rate_multiplier, 0.0
        )),
        "latent_anchor_weight": float(max(latent_anchor_weight, 0.0)),
        "max_anomaly_reconstruction_drift": float(max(
            max_anomaly_reconstruction_drift, 0.0
        )),
        "max_validation_worsening": float(max(max_validation_worsening, 0.0)),
        "anomaly_guard_batches": int(len(anomaly_guard)),
        "selected_anomaly_reconstruction_drift": float(
            selected_anomaly_drift
        ),
        "ocv_state_learning_rate_multiplier": float(max(
            ocv_state_learning_rate_multiplier, 0.0
        )),
        "low_soc_rest_weight": float(max(low_soc_rest_weight, 1.0)),
        "low_soc_rest_threshold": float(np.clip(low_soc_rest_threshold, 0.0, 1.0)),
        "continuous_tail_weight": float(max(continuous_tail_weight, 0.0)),
        "continuous_tail_fraction": float(np.clip(continuous_tail_fraction, 1e-3, 1.0)),
        "continuous_file_tail_weight": float(max(continuous_file_tail_weight, 0.0)),
        "continuous_file_tail_fraction": float(np.clip(
            continuous_file_tail_fraction, 1e-3, 1.0
        )),
        "initial_train_file_mse_max": float(
            max(initial_train_file_mses) if initial_train_file_mses else np.nan
        ),
        "file_balanced_training": bool(file_balanced_training or use_continuous_files),
        "continuous_file_training": bool(use_continuous_files),
        "continuous_chunk_size": int(continuous_chunk_size),
        "continuous_files_per_optimizer_step": int(
            len(continuous_train_cache)
            if use_continuous_files and continuous_files_per_optimizer_step <= 0
            else max(int(continuous_files_per_optimizer_step), 1)
        ),
        "optimizer_steps_per_epoch": int(
            np.ceil(
                len(continuous_train_cache)
                / max(
                    len(continuous_train_cache)
                    if continuous_files_per_optimizer_step <= 0
                    else int(continuous_files_per_optimizer_step),
                    1,
                )
            )
        ) if use_continuous_files else 0,
        "param_smooth_tau_s": float(param_smooth_tau_s),
        "validation_file_count": int(
            len(continuous_val_cache) if use_continuous_files
            else len(_validation_loaders(validation_source))
        ),
    }
