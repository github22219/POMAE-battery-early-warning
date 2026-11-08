from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pandas as pd
import torch

from replot_tsne_composite import representative_positions, target_mask


def load_run_module(code_root: Path):
    module_dir = code_root / "outputs_0728_201150"
    sys.path.insert(0, str(module_dir))
    spec = importlib.util.spec_from_file_location("run0728_main", module_dir / "main.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def checkpoint_stats(raw: dict, module):
    values = raw["stats"]
    return module.NormStats(
        x0_mean=np.asarray(values["x0_mean"], dtype=np.float32),
        x0_std=np.asarray(values["x0_std"], dtype=np.float32),
        x1_mean=np.asarray(values["x1_mean"], dtype=np.float32),
        x1_std=np.asarray(values["x1_std"], dtype=np.float32),
    )


def build_model(module, sample, stats, checkpoint: Path, device):
    x0_cols, x1_cols = sample.x0_cols, sample.x1_cols
    infer = module.infer_feature_kind
    voltage_idx = next((i for i, c in enumerate(x0_cols) if infer(c) == "voltage"), 0)
    impedance_idx = next((i for i, c in enumerate(x0_cols) if infer(c) == "rez"), -1)
    soc_idx = next((i for i, c in enumerate(x1_cols) if infer(c) == "soc"), -1)
    current_idx = next((i for i, c in enumerate(x1_cols) if infer(c) == "current"), 0)
    impedance_map = {}
    for index, column in enumerate(x0_cols):
        if infer(column) != "rez":
            continue
        name = str(column).lower().replace(" ", "")
        if "1000hz" in name or "1khz" in name:
            impedance_map[1000.0] = index
        elif "100hz" in name:
            impedance_map[100.0] = index
        elif "10hz" in name:
            impedance_map[10.0] = index
        else:
            impedance_map.setdefault(100.0, index)
    model = module.PhysicalMCAE(
        sample.x0.shape[1], sample.x1.shape[1], x0_cols=x0_cols, x1_cols=x1_cols,
        hidden_dim=64, z_dim=24, num_layers=1, noise_scale=0.01, dropout=0.2,
        soc_idx=soc_idx, current_idx=current_idx, voltage_idx=voltage_idx,
        impedance_idx=impedance_idx, impedance_map=impedance_map or None,
    ).to(device)
    model.set_normalization_stats(stats.x0_mean, stats.x0_std, stats.x1_mean, stats.x1_std)
    module.load_pretrained_weights(model, str(checkpoint), device, strict=False)
    model.eval()
    return model


def normalized_stem(value: str) -> str:
    return "".join(ch.lower() for ch in Path(str(value)).stem if ch.isalnum())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-root", type=Path, default=Path.cwd())
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()

    code_root = args.code_root.resolve()
    checkpoint = (args.checkpoint or code_root / "outputs_0728_201150" / "model_mcae.pth").resolve()
    module = load_run_module(code_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_checkpoint = torch.load(checkpoint, map_location=device, weights_only=False)
    stats = checkpoint_stats(raw_checkpoint, module)

    normal_paths = module.find_normal_files(str(code_root))
    fault_paths = module.find_fault_files(str(code_root))
    if not normal_paths or not fault_paths:
        raise RuntimeError("normal or fault source files were not found")
    schema = module.load_file(normal_paths[0], causal_despike=True,
                              interpolation_direction="both", enable_global_clip=True)
    loaded = {}
    for path in fault_paths:
        file_data = module.load_file(path, schema.x1_cols, schema.x0_cols, causal_despike=True,
                                     interpolation_direction="both", enable_global_clip=True)
        file_data = module._align_response_to_zero([file_data])[0]
        loaded[normalized_stem(file_data.name)] = module.apply_stats([file_data], stats)[0]

    model = build_model(module, next(iter(loaded.values())), stats, checkpoint, device)
    args.output_root.mkdir(parents=True, exist_ok=True)
    exported = 0
    for tsne_path in sorted(args.data_root.glob("predicted_tsne_with_samples_*.xlsx")):
        data = pd.read_excel(tsne_path)
        if not {"anomaly_score", "is_abnormal_pred", "file_name"} <= set(data.columns):
            continue
        target = tsne_path.stem.removeprefix("predicted_tsne_with_samples_").removesuffix("_data")
        history_stem = tsne_path.stem
        mask = target_mask(data, target)
        if not mask.any():
            prefix = re.sub(r"[0-9a-f]{8}$", "", normalized_stem(target))
            names = data["file_name"].astype(str).drop_duplicates().tolist()
            matches = [name for name in names if normalized_stem(name).startswith(prefix)]
            if len(matches) == 1:
                target = matches[0]
                mask = data["file_name"].astype(str).eq(target).to_numpy()
                canonical = args.data_root / f"predicted_tsne_with_samples_test_{target}_data.xlsx"
                if not canonical.exists():
                    shutil.copy2(tsne_path, canonical)
                history_stem = canonical.stem
        if not mask.any():
            raise RuntimeError(f"target rows not found: {tsne_path.name}")
        target_name = str(data.loc[mask, "file_name"].iloc[0])
        file_data = loaded.get(normalized_stem(target_name))
        if file_data is None:
            raise RuntimeError(f"raw fault file not found: {target_name}")
        labels = pd.to_numeric(data["is_abnormal_pred"], errors="coerce").fillna(0).astype(int).to_numpy()
        scores = pd.to_numeric(data["anomaly_score"], errors="coerce").to_numpy(float)
        picks = representative_positions(mask, labels, scores)
        target_rows = np.flatnonzero(mask)
        expected = max(0, (len(file_data.x0) - args.seq_len) // args.stride + 1)
        if expected != len(target_rows):
            raise RuntimeError(f"window count mismatch for {target_name}: raw={expected}, tsne={len(target_rows)}")

        observed_windows, predicted_windows, times, row_indices = [], [], [], []
        with torch.no_grad():
            for marker in ("^", "*", "o"):
                global_row = picks[marker]
                local_window = int(np.flatnonzero(target_rows == global_row)[0])
                start = local_window * args.stride
                stop = start + args.seq_len
                x0 = torch.from_numpy(file_data.x0[start:stop]).float().unsqueeze(0).to(device)
                x1 = torch.from_numpy(file_data.x1[start:stop]).float().unsqueeze(0).to(device)
                predicted = model(x0, x1)[0].squeeze(0).cpu().numpy()
                observed = x0.squeeze(0).cpu().numpy()
                observed = observed * file_data.x0_std + file_data.x0_mean
                predicted = predicted * file_data.x0_std + file_data.x0_mean
                baseline = np.asarray(file_data.x0_baseline, dtype=np.float32)
                observed = observed + baseline
                predicted = predicted + baseline
                time = np.asarray(file_data.time[start:stop], dtype=float)
                observed_windows.append(observed)
                predicted_windows.append(predicted)
                times.append(time - time[0])
                row_indices.append(global_row)

        output = args.output_root / f"{history_stem}_full16.npz"
        np.savez_compressed(
            output, markers=np.asarray(["^", "*", "o"]), row_indices=np.asarray(row_indices, dtype=int),
            obs=np.asarray(observed_windows), pred=np.asarray(predicted_windows), time=np.asarray(times),
            feature_cols=np.asarray(file_data.x0_cols, dtype=str), target_name=np.asarray(target_name),
            x0_baseline=np.asarray(file_data.x0_baseline, dtype=np.float32),
        )
        exported += 1
        print(f"[export] {output.name}")
    print(f"done: {exported} full-window files -> {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
