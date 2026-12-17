"""Fast second-stage identification of the bounded slow OCV/SOH state."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


def refine_ocv_state_head(
    model: nn.Module,
    files: List[object],
    device: torch.device,
    epochs: int = 100,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    chunk_size: int = 512,
    sample_stride: int = 8,
    param_smooth_tau_s: float = 30.0,
    huber_delta_v: float = 0.05,
    mse_weight: float = 1.0,
    magnitude_weight: float = 0.01,
    rest_current_threshold: float = 0.5,
    rest_min_consecutive_steps: int = 30,
    rest_only: bool = False,
    patience: int = 15,
    reset_head: bool = True,
) -> Tuple[Dict[str, List[float]], Dict[str, object]]:
    """Fit only the slow OCV state using chronological full-file splits.

    Encoder, decoder, threshold, and RC parameters are frozen. The fixed RC
    prediction is cached once; subsequent epochs update only the bounded state
    head with equal weight per normal file.
    """
    if isinstance(model, nn.DataParallel):
        raise ValueError("refine_ocv_state_head requires an unwrapped model")
    if not files:
        raise ValueError("at least one normal file is required")
    if not 0.0 < train_ratio < 1.0 or not 0.0 < val_ratio < 1.0:
        raise ValueError("train_ratio and val_ratio must be in (0, 1)")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must leave a test segment")

    stride = max(int(sample_stride), 1)
    chunk_size = max(int(chunk_size), 1)
    original_requires_grad = {
        name: parameter.requires_grad for name, parameter in model.named_parameters()
    }
    state_prefixes = (
        "ocv_state_offset_head.",
        "ocv_state_offset_residual_head.",
    )
    head_before = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if name.startswith(state_prefixes)
    }
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(state_prefixes))
    if reset_head:
        with torch.no_grad():
            model.ocv_state_offset_head.weight.zero_()
            model.ocv_state_offset_head.bias.zero_()

    voltage_idx = int(getattr(model, "voltage_idx", 0))
    x0_mean = getattr(model, "_x0_mean", None)
    x0_std = getattr(model, "_x0_std", None)
    if x0_mean is None or x0_std is None:
        raise RuntimeError("normalization statistics are required")

    reference_file = files[0]
    reference_x0 = torch.from_numpy(
        np.asarray(reference_file.x0[:256], dtype=np.float32)
    ).unsqueeze(0).to(device)
    reference_x1 = torch.from_numpy(
        np.asarray(reference_file.x1[:256], dtype=np.float32)
    ).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        reference_reconstruction = model(
            reference_x0, reference_x1, noise_scale=0.0,
        )[0].detach().cpu()

    cached_files: List[Dict[str, object]] = []
    for file_number, file_data in enumerate(files, start=1):
        x0 = torch.from_numpy(
            np.asarray(file_data.x0, dtype=np.float32)
        ).unsqueeze(0).to(device)
        x1 = torch.from_numpy(
            np.asarray(file_data.x1, dtype=np.float32)
        ).unsqueeze(0).to(device)
        temperature = getattr(file_data, "ecm_temperature", None)
        if temperature is not None:
            temperature = torch.from_numpy(
                np.asarray(temperature, dtype=np.float32)
            ).unsqueeze(0).to(device)
        with torch.no_grad():
            latent = model.encode_full_sequence_mu(x0, x1, chunk_size=chunk_size)
            rc_state = None
            parameter_state = None
            fixed_parts = []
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
                    name: value.detach()
                    for name, value in out["parameter_state"].items()
                }
                fixed_parts.append(
                    out["v_ecm_abs"].detach()
                    - out["ocv_state_offset_seq"].detach()
                )
            fixed_prediction = torch.cat(fixed_parts, dim=1)
            target = (
                x0[:, :, voltage_idx] * x0_std[voltage_idx]
                + x0_mean[voltage_idx]
            )
            baseline = getattr(file_data, "x0_baseline", None)
            if baseline is not None:
                target = target + float(np.asarray(baseline)[voltage_idx])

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
        n_sampled = int(indices.numel())
        if n_sampled < 3:
            continue
        train_end = max(1, int(np.floor(n_sampled * train_ratio)))
        val_end = min(
            max(train_end + 1, int(np.floor(n_sampled * (train_ratio + val_ratio)))),
            n_sampled - 1,
        )
        cached_files.append({
            "name": getattr(file_data, "name", "unknown"),
            "z": latent[:, indices].detach().cpu(),
            "fixed": fixed_prediction[:, indices].detach().cpu(),
            "target": target[:, indices].detach().cpu(),
            "train_end": train_end,
            "val_end": val_end,
        })
        print(f"Cached OCV state file {file_number}/{len(files)}: {getattr(file_data, 'name', 'unknown')}")

    if not cached_files:
        raise RuntimeError("normal files contain too few points")

    effective_dt = max(float(getattr(model, "dt", 1.0)) * stride, 1e-9)
    if param_smooth_tau_s > 0.0:
        alpha = 1.0 - float(np.exp(
            -effective_dt / max(float(param_smooth_tau_s), 1e-9)
        ))
        alpha = min(max(alpha, 1e-4), 1.0)
    else:
        alpha = 1.0

    def _offset_sequence(z: torch.Tensor) -> torch.Tensor:
        raw = model._get_ocv_state_offset(z)
        values = [raw[:, 0]]
        for index in range(1, raw.size(1)):
            values.append(alpha * raw[:, index] + (1.0 - alpha) * values[-1])
        return torch.stack(values, dim=1)

    def _segment_mse(cache: Dict[str, object], segment: str) -> torch.Tensor:
        z = cache["z"].to(device)
        fixed = cache["fixed"].to(device)
        target = cache["target"].to(device)
        offset = _offset_sequence(z)
        if segment == "train":
            selection = slice(0, int(cache["train_end"]))
        elif segment == "val":
            selection = slice(int(cache["train_end"]), int(cache["val_end"]))
        else:
            selection = slice(int(cache["val_end"]), None)
        prediction = fixed[:, selection] + offset[:, selection]
        truth = target[:, selection]
        valid = torch.isfinite(prediction) & torch.isfinite(truth)
        if not valid.any():
            return torch.tensor(float("nan"), device=device)
        return (prediction[valid] - truth[valid]).pow(2).mean()

    state_parameters = [
        parameter for name, parameter in model.named_parameters()
        if name.startswith(state_prefixes)
    ]
    optimizer = torch.optim.Adam(
        state_parameters, lr=lr,
        weight_decay=max(float(weight_decay), 0.0),
    )
    history: Dict[str, List[float]] = {
        "loss": [], "train_mse": [], "val_mse": [],
    }
    with torch.no_grad():
        initial_val_values = [
            _segment_mse(cache, "val") for cache in cached_files
        ]
        initial_val_values = [
            value for value in initial_val_values if torch.isfinite(value)
        ]
        initial_val = float(torch.stack(initial_val_values).mean().cpu())
    best_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if name.startswith(state_prefixes)
    }
    best_val = initial_val
    selected_epoch = 0
    no_improve = 0
    anomaly_max_abs_change = float("nan")
    offset_min = float("nan")
    offset_max = float("nan")
    segment_metrics: Dict[str, float] = {}
    try:
        for epoch in range(max(int(epochs), 1)):
            optimizer.zero_grad()
            file_losses = []
            file_train_mse = []
            for cache in cached_files:
                z = cache["z"].to(device)
                fixed = cache["fixed"].to(device)
                target = cache["target"].to(device)
                end = int(cache["train_end"])
                offset = _offset_sequence(z[:, :end])
                prediction = fixed[:, :end] + offset
                truth = target[:, :end]
                valid = torch.isfinite(prediction) & torch.isfinite(truth)
                if not valid.any():
                    continue
                mse = (prediction[valid] - truth[valid]).pow(2).mean()
                objective = nn.functional.huber_loss(
                    prediction[valid], truth[valid],
                    delta=max(float(huber_delta_v), 1e-6),
                ) + max(float(mse_weight), 0.0) * mse
                objective = objective + (
                    max(float(magnitude_weight), 0.0) * offset.pow(2).mean()
                )
                file_losses.append(objective)
                file_train_mse.append(mse.detach())
            if not file_losses:
                raise RuntimeError("no finite normal-file voltage points")
            loss = torch.stack(file_losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                state_parameters, 5.0,
            )
            optimizer.step()

            with torch.no_grad():
                val_values = [_segment_mse(cache, "val") for cache in cached_files]
                val_values = [value for value in val_values if torch.isfinite(value)]
                val_mse = float(torch.stack(val_values).mean().cpu())
                train_mse = float(torch.stack(file_train_mse).mean().cpu())
            history["loss"].append(float(loss.detach().cpu()))
            history["train_mse"].append(train_mse)
            history["val_mse"].append(val_mse)
            if val_mse < best_val - 1e-8:
                best_val = val_mse
                selected_epoch = epoch + 1
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                    if name.startswith(state_prefixes)
                }
                no_improve = 0
            else:
                no_improve += 1
            if epoch == 0 or (epoch + 1) % 10 == 0:
                print(
                    f"OCV-state refine [{epoch + 1:03d}/{epochs}] "
                    f"train_mse={train_mse:.6f} val_mse={val_mse:.6f}"
                )
            if patience > 0 and no_improve >= patience:
                break

        if best_state is not None:
            current_state = model.state_dict()
            current_state.update(best_state)
            model.load_state_dict(current_state)
        with torch.no_grad():
            for segment in ("train", "val", "test"):
                values = [_segment_mse(cache, segment) for cache in cached_files]
                finite = [value for value in values if torch.isfinite(value)]
                rmses = torch.sqrt(torch.stack(finite))
                segment_metrics[f"{segment}_raw_rmse_mean"] = float(rmses.mean().cpu())
                segment_metrics[f"{segment}_raw_rmse_median"] = float(rmses.median().cpu())
                segment_metrics[f"{segment}_raw_rmse_max"] = float(rmses.max().cpu())
            all_offsets = [
                _offset_sequence(cache["z"].to(device)).detach().cpu()
                for cache in cached_files
            ]
            offset_min = min(float(value.min()) for value in all_offsets)
            offset_max = max(float(value.max()) for value in all_offsets)
            refined_reconstruction = model(
                reference_x0, reference_x1, noise_scale=0.0,
            )[0].detach().cpu()
        anomaly_max_abs_change = float(
            (refined_reconstruction - reference_reconstruction).abs().max()
        )
        if anomaly_max_abs_change != 0.0:
            raise RuntimeError(
                "OCV-state refinement changed anomaly reconstruction: "
                f"max_abs_change={anomaly_max_abs_change:.3e}"
            )
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(original_requires_grad[name])

    return history, {
        "enabled": True,
        "epochs_completed": len(history["loss"]),
        "file_count": len(cached_files),
        "sample_stride": stride,
        "rest_only": bool(rest_only),
        "rest_current_threshold": float(rest_current_threshold),
        "rest_min_consecutive_steps": int(max(rest_min_consecutive_steps, 1)),
        "initial_validation_mse": initial_val,
        "best_validation_mse": best_val,
        "selected_epoch": selected_epoch,
        "anomaly_max_abs_change": anomaly_max_abs_change,
        "offset_min_v": offset_min,
        "offset_max_v": offset_max,
        "head_max_abs_change": max(
            float((value.detach().cpu() - head_before[name]).abs().max())
            for name, value in model.state_dict().items()
            if name.startswith(state_prefixes)
        ),
        **segment_metrics,
    }
