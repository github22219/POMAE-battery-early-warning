"""Low-freedom OCV(SOC, temperature) surface identification."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


def refine_ocv_surface(
    model: nn.Module,
    files: List[object],
    device: torch.device,
    epochs: int = 200,
    lr: float = 5e-3,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    chunk_size: int = 512,
    sample_stride: int = 64,
    param_smooth_tau_s: float = 30.0,
    huber_delta_v: float = 0.05,
    mse_weight: float = 1.0,
    surface_regularization_weight: float = 0.05,
    temperature_regularization_weight: float = 0.2,
    rest_current_threshold: float = 0.5,
    rest_min_consecutive_steps: int = 30,
    rest_only: bool = False,
    patience: int = 20,
) -> Tuple[Dict[str, List[float]], Dict[str, object]]:
    """Fit only the shared OCV-SOC-temperature correction on normal files."""
    if not files:
        raise ValueError("at least one normal file is required")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must leave a test segment")
    stride = max(int(sample_stride), 1)
    original_requires_grad = {
        name: parameter.requires_grad for name, parameter in model.named_parameters()
    }
    surface_names = {
        "ecm.ocv_correction_raw", "ecm.ocv_temperature_coefficient_raw",
    }
    before = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters() if name in surface_names
    }
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in surface_names)
    with torch.no_grad():
        model.ocv_state_offset_head.weight.zero_()
        model.ocv_state_offset_head.bias.zero_()

    vi = int(model.voltage_idx)
    reference = files[0]
    ref_x0 = torch.from_numpy(np.asarray(reference.x0[:256], np.float32)).unsqueeze(0).to(device)
    ref_x1 = torch.from_numpy(np.asarray(reference.x1[:256], np.float32)).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        reconstruction_before = model(ref_x0, ref_x1, noise_scale=0.0)[0].cpu()

    caches: List[Dict[str, object]] = []
    for file_number, file_data in enumerate(files, start=1):
        x0 = torch.from_numpy(np.asarray(file_data.x0, np.float32)).unsqueeze(0).to(device)
        x1 = torch.from_numpy(np.asarray(file_data.x1, np.float32)).unsqueeze(0).to(device)
        temperature = getattr(file_data, "ecm_temperature", None)
        if temperature is not None:
            temperature = torch.from_numpy(np.asarray(temperature, np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            latent = model.encode_full_sequence_mu(x0, x1, chunk_size=chunk_size)
            rc_state = None
            parameter_state = None
            base_parts = []
            soc_parts = []
            for start in range(0, x1.size(1), chunk_size):
                end = min(start + chunk_size, x1.size(1))
                temp_chunk = None if temperature is None else temperature[:, start:end]
                out = model.forward_continuous_ecm_chunk(
                    latent[:, start:end], x1[:, start:end],
                    ecm_temperature=temp_chunk, rc_state=rc_state,
                    parameter_state=parameter_state,
                    param_smooth_tau_s=param_smooth_tau_s,
                )
                rc_state = tuple(value.detach() for value in out["rc_state"])
                parameter_state = {
                    name: value.detach() for name, value in out["parameter_state"].items()
                }
                base_parts.append(out["v_ecm_abs_base"].detach())
                soc_parts.append(out["soc_fraction_unclipped"].detach())
            base = torch.cat(base_parts, dim=1)
            soc = torch.cat(soc_parts, dim=1)
            target = x0[:, :, vi] * model._x0_std[vi] + model._x0_mean[vi]
            if getattr(file_data, "x0_baseline", None) is not None:
                target = target + float(np.asarray(file_data.x0_baseline)[vi])
            delta_t = (
                torch.zeros_like(soc) if temperature is None
                else temperature - 25.0
            )
        if rest_only:
            current_phys = x1[:, :, int(model.current_idx)] * model._x1_std[model.current_idx] + model._x1_mean[model.current_idx]
            rest_mask = torch.abs(current_phys) <= max(float(rest_current_threshold), 0.0)
            min_steps = max(int(rest_min_consecutive_steps), 1)
            if min_steps > 1 and rest_mask.size(1) > 0:
                stable = rest_mask.clone()
                stable[:, :min_steps - 1] = False
                for lag in range(1, min_steps):
                    stable[:, lag:] &= rest_mask[:, :-lag]
                rest_mask = stable
            indices = torch.arange(0, x1.size(1), stride, device=device)
            indices = indices[rest_mask[0, indices]]
        else:
            indices = torch.arange(0, x1.size(1), stride, device=device)
        n = int(indices.numel())
        if n < 3:
            continue
        train_end = max(1, int(np.floor(n * train_ratio)))
        val_end = min(
            max(train_end + 1, int(np.floor(n * (train_ratio + val_ratio)))), n - 1,
        )
        caches.append({
            "name": getattr(file_data, "name", "unknown"),
            "base": base[:, indices].cpu(),
            "soc": soc[:, indices].cpu(),
            "delta_t": delta_t[:, indices].cpu(),
            "target": target[:, indices].cpu(),
            "train_end": train_end,
            "val_end": val_end,
        })
        print(f"Cached OCV surface file {file_number}/{len(files)}: {getattr(file_data, 'name', 'unknown')}")

    def _prediction(cache: Dict[str, object]) -> torch.Tensor:
        soc = cache["soc"].to(device)
        delta_t = cache["delta_t"].to(device)
        return cache["base"].to(device) + model.ecm.ocv_correction_from_soc(
            torch.clamp(soc, 0.0, 1.0), delta_t,
        )

    def _selection(cache: Dict[str, object], segment: str) -> slice:
        if segment == "train":
            return slice(0, int(cache["train_end"]))
        if segment == "val":
            return slice(int(cache["train_end"]), int(cache["val_end"]))
        return slice(int(cache["val_end"]), None)

    def _file_mse(cache: Dict[str, object], segment: str) -> torch.Tensor:
        selection = _selection(cache, segment)
        pred = _prediction(cache)[:, selection]
        target = cache["target"].to(device)[:, selection]
        valid = torch.isfinite(pred) & torch.isfinite(target)
        if not valid.any():
            return torch.tensor(float("nan"), device=device)
        return (pred[valid] - target[valid]).pow(2).mean()

    optimizer = torch.optim.Adam(
        [model.ecm.ocv_correction_raw, model.ecm.ocv_temperature_coefficient_raw],
        lr=lr,
    )
    history: Dict[str, List[float]] = {"loss": [], "train_mse": [], "val_mse": []}
    best_val = float("inf")
    best_state = None
    no_improve = 0
    try:
        for epoch in range(max(int(epochs), 1)):
            optimizer.zero_grad()
            losses = []
            train_values = []
            for cache in caches:
                selection = _selection(cache, "train")
                pred = _prediction(cache)[:, selection]
                target = cache["target"].to(device)[:, selection]
                valid = torch.isfinite(pred) & torch.isfinite(target)
                if not valid.any():
                    continue
                mse = (pred[valid] - target[valid]).pow(2).mean()
                loss = nn.functional.huber_loss(
                    pred[valid], target[valid], delta=max(float(huber_delta_v), 1e-6),
                ) + max(float(mse_weight), 0.0) * mse
                losses.append(loss)
                train_values.append(mse.detach())
            knots = model.ecm.ocv_correction_values()
            temp_knots = model.ecm.ocv_temperature_coefficient_values()
            curvature = (knots[2:] - 2.0 * knots[1:-1] + knots[:-2]).pow(2).mean()
            temp_curvature = (
                temp_knots[2:] - 2.0 * temp_knots[1:-1] + temp_knots[:-2]
            ).pow(2).mean()
            regularization = max(float(surface_regularization_weight), 0.0) * (
                0.1 * knots.pow(2).mean() + curvature
            ) + max(float(temperature_regularization_weight), 0.0) * (
                0.1 * temp_knots.pow(2).mean() + temp_curvature
            )
            objective = torch.stack(losses).mean() + regularization
            objective.backward()
            torch.nn.utils.clip_grad_norm_(
                [model.ecm.ocv_correction_raw, model.ecm.ocv_temperature_coefficient_raw],
                5.0,
            )
            optimizer.step()
            with torch.no_grad():
                val_values = [_file_mse(cache, "val") for cache in caches]
                val_values = [value for value in val_values if torch.isfinite(value)]
                val_mse = float(torch.stack(val_values).mean().cpu())
                train_mse = float(torch.stack(train_values).mean().cpu())
            history["loss"].append(float(objective.detach().cpu()))
            history["train_mse"].append(train_mse)
            history["val_mse"].append(val_mse)
            if val_mse < best_val - 1e-8:
                best_val = val_mse
                best_state = {
                    "base": model.ecm.ocv_correction_raw.detach().cpu().clone(),
                    "temperature": model.ecm.ocv_temperature_coefficient_raw.detach().cpu().clone(),
                }
                no_improve = 0
            else:
                no_improve += 1
            if epoch == 0 or (epoch + 1) % 20 == 0:
                print(
                    f"OCV-surface refine [{epoch + 1:03d}/{epochs}] "
                    f"train_mse={train_mse:.6f} val_mse={val_mse:.6f}"
                )
            if patience > 0 and no_improve >= patience:
                break
        if best_state is not None:
            with torch.no_grad():
                model.ecm.ocv_correction_raw.copy_(best_state["base"].to(device))
                model.ecm.ocv_temperature_coefficient_raw.copy_(best_state["temperature"].to(device))
        segment_metrics: Dict[str, float] = {}
        with torch.no_grad():
            for segment in ("train", "val", "test"):
                values = [_file_mse(cache, segment) for cache in caches]
                rmses = torch.sqrt(torch.stack([v for v in values if torch.isfinite(v)]))
                segment_metrics[f"{segment}_raw_rmse_mean"] = float(rmses.mean().cpu())
                segment_metrics[f"{segment}_raw_rmse_median"] = float(rmses.median().cpu())
                segment_metrics[f"{segment}_raw_rmse_max"] = float(rmses.max().cpu())
            reconstruction_after = model(ref_x0, ref_x1, noise_scale=0.0)[0].cpu()
        anomaly_change = float((reconstruction_after - reconstruction_before).abs().max())
        if anomaly_change != 0.0:
            raise RuntimeError("OCV surface fitting changed anomaly reconstruction")
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(original_requires_grad[name])

    return history, {
        "enabled": True,
        "epochs_completed": len(history["loss"]),
        "file_count": len(caches),
        "sample_stride": stride,
        "rest_only": bool(rest_only),
        "rest_current_threshold": float(rest_current_threshold),
        "rest_min_consecutive_steps": int(max(rest_min_consecutive_steps, 1)),
        "best_validation_mse": best_val,
        "anomaly_max_abs_change": anomaly_change,
        "base_max_abs_change": float(
            (model.ecm.ocv_correction_raw.detach().cpu() - before["ecm.ocv_correction_raw"]).abs().max()
        ),
        "temperature_max_abs_change": float(
            (model.ecm.ocv_temperature_coefficient_raw.detach().cpu()
             - before["ecm.ocv_temperature_coefficient_raw"]).abs().max()
        ),
        **segment_metrics,
    }
