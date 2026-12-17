#!/usr/bin/env python3
"""消融实验运行器 —— 精简原则：仅保留最能体现算法价值的消融轴。

消融配置（4 组，覆盖三大创新维度）：
  1. Full Model (baseline)    — 完整模型：多模态 + 物理约束 + VAE
  2. w/o Physics Loss         — 去除物理约束 → 纯数据驱动 VAE（证明物理价值）
  3. w/o Impedance            — 去除阻抗模态 → 仅电压+压力（证明多模态融合价值）
  4. w/o Force                — 去除压力模态 → 仅电压+阻抗（证明压力传感价值）

用法：
    python run_ablation.py --root . --cv_folds 4 --epochs 5 --out_dir ablation_results

输出：
    ablation_results/
        summary.csv          — 各消融配置的指标汇总表
        comparison.png        — 关键指标对比柱状图
        <config_name>/        — 各配置的完整输出（模型、曲线、结果表）
"""

import argparse
import datetime
import json
import os
import random
import re
import sys
from typing import Dict, List, Optional, Tuple


def _configure_native_thread_limits() -> None:
    """Cap native math-library threads before NumPy/sklearn/OpenBLAS load."""
    default_threads = "1"
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(name, default_threads)
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", default_threads)


_configure_native_thread_limits()

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcae.config import infer_feature_kind
from mcae.data_utils import (
    FileData, find_normal_files, find_fault_files,
    split_files_temporal, split_files_mixed_temp,
    split_files_custom_5deg_stratified, split_files_custom_5deg_aging,
    split_files_by_file, split_fault_files,
    load_file, _align_response_to_zero, compute_stats, apply_stats,
    _read_fault_onset_map, NormStats,
)
from mcae.dataset import SeqDataset
from mcae.models import PhysicalMCAE
from mcae.training import (
    initialize_ocv_soc_temperature_from_files,
    refine_ecm_branch,
    train_model,
)
from mcae.comparison_baselines import (
    build_neural_baseline, score_neural_baseline, train_neural_baseline,
    DyAD, score_dyad, train_dyad,
    score_pressure_temperature_ensemble,
    train_pressure_temperature_ensemble,
)
from mcae.evaluation import (
    score_file, aggregate_score, save_results,
    _consecutive_exceedance_mask, compute_recon_baseline,
)

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# ---- 消融配置定义 ----

ABLATION_CONFIGS = {
    "full_model": {
        "label": "Full Model",
        "exclude_features": set(),          # 不移除任何模态
        "phys_weight": 0.05,                # bounded shared-latent ECM regularizer
        "description": "完整模型（多模态+物理+VAE）",
    },
    "no_physics": {
        "label": "w/o Physics",
        "exclude_features": set(),
        "phys_weight": 0.0,                 # 不再使用（enable_physics=False 完全跳过）
        "enable_physics": False,            # ★ 完全跳过物理损失计算
        "description": "去除物理约束（纯数据驱动VAE）",
    },
    "no_impedance": {
        "label": "w/o Impedance",
        "exclude_features": {"rez", "phase"},  # ★ 移除阻抗实部+相角
        "phys_weight": 0.05,
        "description": "去除阻抗模态（仅电压+压力）",
    },
    "no_force": {
        "label": "w/o Force",
        "exclude_features": {"force"},          # ★ 移除压力/膨胀力
        "phys_weight": 0.05,
        "description": "去除压力模态（仅电压+阻抗）",
    },
}

# ---- 基线对比算法配置 ----

BASELINE_CONFIGS = {
    "isolation_forest": {
        "label": "Isolation Forest",
        "method": "isolation_forest",
        "description": "孤立森林（经典无监督异常检测）",
    },
    "pca_recon": {
        "label": "PCA Recon",
        "method": "pca_recon",
        "description": "PCA 重构误差（线性基线）",
    },
    "lstm_ae": {
        "label": "LSTM-AE",
        "method": "lstm_ae",
        "description": "Malhotra et al. (2016) LSTM encoder-decoder anomaly detector",
    },
    "tranad": {
        "label": "TranAD",
        "method": "tranad",
        "description": "Tuli et al. (2022) two-phase Transformer anomaly detector",
    },
    "dyad_adapted": {
        "label": "DyAD-adapted",
        "method": "dyad_adapted",
        "description": "Zhang et al. (2023) dynamical VAE: current -> voltage/temperature",
    },
    "pt_ensemble": {
        "label": "P-T Ensemble",
        "method": "pt_ensemble",
        "description": "Cheng et al. (2026) pressure-temperature CNN/ANN/RF ensemble",
    },
}

# 存储各实验的原始分数，用于事后对比绘图
_EXPERIMENT_SCORES: Dict[str, Dict] = {}


def _reset_experiment_seed(seed: int) -> None:
    """Reset all RNGs so every ablation starts from a comparable state."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _build_preprocessed_data_cache(
    root: str,
    args: argparse.Namespace,
) -> Dict[str, object]:
    """Load and preprocess the full-feature dataset once for the whole run."""
    interpolation_direction = "forward" if getattr(args, "strict_causal_preprocess", False) else "both"
    enable_global_clip = not getattr(args, "strict_causal_preprocess", False)

    normal_paths = find_normal_files(root)
    fault_paths = find_fault_files(root)
    max_normal_files = getattr(args, "max_normal_files", None)
    max_fault_files = getattr(args, "max_fault_files", None)
    if max_normal_files is not None:
        normal_paths = normal_paths[:max(1, int(max_normal_files))]
    if max_fault_files is not None:
        fault_paths = fault_paths[:max(2, int(max_fault_files))]
    if not normal_paths:
        raise RuntimeError(f"No normal data files found under: {root}")

    val_fault_paths, test_fault_paths = split_fault_files(
        fault_paths, val_ratio=getattr(args, "fault_val_ratio", 0.2),
    )
    normal_data: List[FileData] = []
    x1_cols: Optional[List[str]] = None
    x0_cols: Optional[List[str]] = None
    print("Loading and preprocessing shared dataset cache...")
    print(f"  Normal files: {len(normal_paths)}, Fault files: {len(fault_paths)}")
    for path in (tqdm(normal_paths) if tqdm else normal_paths):
        fd = load_file(
            path, x1_cols, x0_cols,
            causal_despike=not getattr(args, "noncausal_despike", False),
            interpolation_direction=interpolation_direction,
            enable_global_clip=enable_global_clip,
        )
        if x1_cols is None:
            x1_cols, x0_cols = list(fd.x1_cols), list(fd.x0_cols)
        normal_data.append(fd)

    def _load_fault_paths(paths: List[str]) -> List[FileData]:
        return [
            load_file(
                path, x1_cols, x0_cols,
                causal_despike=not getattr(args, "noncausal_despike", False),
                interpolation_direction=interpolation_direction,
                enable_global_clip=enable_global_clip,
            )
            for path in (tqdm(paths) if tqdm else paths)
        ]

    cache: Dict[str, object] = {
        "normal": _align_response_to_zero(normal_data),
        "test_fault": _align_response_to_zero(_load_fault_paths(test_fault_paths)),
        "val_fault": _align_response_to_zero(_load_fault_paths(val_fault_paths)),
        "normal_paths": normal_paths,
        "fault_paths": fault_paths,
    }
    print("Shared dataset cache ready; subsequent models will reuse it.")
    return cache


def _file_key(file_or_path: object) -> str:
    """Return a stable absolute key for a path or FileData instance."""
    if isinstance(file_or_path, FileData):
        value = file_or_path.original_path or file_or_path.name
    else:
        value = str(file_or_path)
    return os.path.normcase(os.path.abspath(value))


def _normal_file_stratum(file_data: FileData) -> Tuple[str, str, str]:
    """Extract coarse temperature, duty-cycle and aging labels for CV balance."""
    text = str(file_data.original_path or file_data.name).lower()
    temperature = "other_temp"
    for candidate in (5, 25, 50, 75, 100):
        if re.search(rf"(?<!\d){candidate}\s*(?:度|deg|°c)", text):
            temperature = f"{candidate}deg"
            break
    if "dst" in text:
        duty = "dst"
    elif "20c" in text:
        duty = "20c"
    elif "1c" in text:
        duty = "1c"
    else:
        duty = "other_duty"
    aging = "aging" if ("老化" in text or "aging" in text) else "regular"
    return temperature, duty, aging


def _is_25deg_normal_file(f: FileData) -> bool:
    """Return whether a normal sample comes from a 25-degree experiment."""
    source = os.path.normpath(str(f.original_path or f.name))
    return any(part.startswith("25度环境温度") for part in source.split(os.sep))


def _is_25deg_path(path: str) -> bool:
    """Return whether a file path belongs to a 25-degree experiment."""
    source = os.path.normpath(str(path))
    return any(part.startswith("25度环境温度") for part in source.split(os.sep))


def _enforce_25deg_normal_test_set(
    train_data: List[FileData],
    test_normal_data: List[FileData],
) -> Tuple[List[FileData], List[FileData]]:
    """Ensure every normal test sample is from a 25-degree path (consistent with main.py)."""
    invalid = [f for f in test_normal_data if not _is_25deg_normal_file(f)]
    if invalid:
        invalid_ids = {id(f) for f in invalid}
        test_normal_data = [f for f in test_normal_data if id(f) not in invalid_ids]
        train_data.extend(invalid)
        print(
            f"[25DEG TEST] moved {len(invalid)} non-25-degree normal test "
            "segment(s) back to the training set."
        )
    if not test_normal_data:
        raise RuntimeError(
            "The normal test set is empty after enforcing the 25-degree condition. "
            "Check that the normal data paths contain a directory beginning with "
            "'25度环境温度' and choose a split mode that assigns it to test."
        )
    assert all(_is_25deg_normal_file(f) for f in test_normal_data)
    return train_data, test_normal_data


def _make_grouped_cv_folds(
    normal_files: List[FileData],
    fault_files: List[FileData],
    n_splits: int,
    seed: int,
) -> List[Dict[str, List[str]]]:
    """Build grouped normal and fault folds with experiment-level isolation."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if len(normal_files) < n_splits:
        raise ValueError(f"Need at least {n_splits} normal files, found {len(normal_files)}")
    if not fault_files:
        raise ValueError("Need at least one fault file for cross-validation evaluation")

    rng = random.Random(seed)
    grouped: Dict[Tuple[str, str, str], List[FileData]] = {}
    for file_data in normal_files:
        grouped.setdefault(_normal_file_stratum(file_data), []).append(file_data)
    normal_folds: List[List[FileData]] = [[] for _ in range(n_splits)]
    offset = 0
    for stratum in sorted(grouped):
        members = sorted(grouped[stratum], key=_file_key)
        rng.shuffle(members)
        for index, member in enumerate(members):
            normal_folds[(offset + index) % n_splits].append(member)
        offset = (offset + len(members)) % n_splits

    # Rebalance rare-stratum round-robin differences without breaking file isolation.
    while max(map(len, normal_folds)) - min(map(len, normal_folds)) > 1:
        largest = max(range(n_splits), key=lambda i: len(normal_folds[i]))
        smallest = min(range(n_splits), key=lambda i: len(normal_folds[i]))
        normal_folds[smallest].append(normal_folds[largest].pop())

    all_fault_keys = sorted(_file_key(file_data) for file_data in fault_files)
    shuffled_fault_keys = list(all_fault_keys)
    rng.shuffle(shuffled_fault_keys)
    fault_folds = [shuffled_fault_keys[i::n_splits] for i in range(n_splits)]

    folds: List[Dict[str, List[str]]] = []
    all_normal_keys = {_file_key(f) for f in normal_files}
    for fold_index in range(n_splits):
        test_keys = {_file_key(f) for f in normal_folds[fold_index]}
        validation_candidates = sorted(all_normal_keys - test_keys)
        fold_rng = random.Random(seed + 1009 * (fold_index + 1))
        fold_rng.shuffle(validation_candidates)
        n_val = max(1, int(round(len(normal_files) * 0.15)))
        val_keys = set(validation_candidates[:n_val])
        train_keys = set(validation_candidates[n_val:])
        normal_partitions = (train_keys, val_keys, test_keys)
        if any(
            normal_partitions[i] & normal_partitions[j]
            for i in range(len(normal_partitions))
            for j in range(i + 1, len(normal_partitions))
        ):
            raise RuntimeError(
                f"Fold {fold_index + 1} has overlapping normal partitions."
            )
        if set().union(*normal_partitions) != all_normal_keys:
            raise RuntimeError(
                f"Fold {fold_index + 1} does not assign every normal file exactly once."
            )
        test_fault_keys = set(fault_folds[fold_index])
        if not test_fault_keys:
            test_fault_keys = {shuffled_fault_keys[fold_index % len(shuffled_fault_keys)]}
        folds.append({
            "train_normal": sorted(train_keys),
            "val_normal": sorted(val_keys),
            "test_normal": sorted(test_keys),
            "train_fault": sorted(set(all_fault_keys) - test_fault_keys),
            "test_fault": sorted(test_fault_keys),
        })
    return folds


def _split_from_cv_manifest(
    files: List[FileData],
    split_paths: Dict[str, List[str]],
) -> Tuple[List[FileData], List[FileData], List[FileData]]:
    by_key = {_file_key(file_data): file_data for file_data in files}

    def _select(name: str) -> List[FileData]:
        missing = [key for key in split_paths[name] if key not in by_key]
        if missing:
            raise RuntimeError(f"CV split contains {len(missing)} unavailable {name} file(s)")
        return [by_key[key] for key in split_paths[name]]

    train, val, test = _select("train_normal"), _select("val_normal"), _select("test_normal")
    keys = [_file_key(f) for group in (train, val, test) for f in group]
    if len(keys) != len(set(keys)):
        raise RuntimeError("CV normal split contains duplicated or overlapping files")
    assigned = set(keys)
    if len(assigned) != len(files):
        raise RuntimeError("CV normal split does not assign every cached file exactly once")
    return train, val, test


def _write_full_model_audit(df: pd.DataFrame, out_base: str) -> str:
    """Write an explicit pass/fail audit; never silently imply dominance."""
    full_rows = df[df.get("config", pd.Series(dtype=str)) == "full_model"]
    ablated = df[df.get("config", pd.Series(dtype=str)).isin(
        ["no_physics", "no_impedance", "no_force"]
    )]
    rows = []
    specs = [
        ("test_AUC", True), ("test_PRAUC", True), ("test_F1", True),
        ("test_BalancedAccuracy", True), ("test_File_F1", True),
        ("test_FPR_windows", False), ("test_FPR_files", False),
    ]
    if len(full_rows) == 1:
        full = full_rows.iloc[0]
        for metric, higher_is_better in specs:
            if metric not in df.columns or not np.isfinite(pd.to_numeric(full.get(metric), errors="coerce")):
                continue
            full_value = float(full[metric])
            for _, other in ablated.iterrows():
                other_value = pd.to_numeric(other.get(metric), errors="coerce")
                if not np.isfinite(other_value):
                    continue
                delta = full_value - float(other_value)
                tolerance = 1e-12
                passed = delta >= -tolerance if higher_is_better else delta <= tolerance
                rows.append({
                    "metric": metric,
                    "ablation": other.get("config"),
                    "full_value": full_value,
                    "ablation_value": float(other_value),
                    "full_minus_ablation": delta,
                    "higher_is_better": higher_is_better,
                    "full_model_favorable": bool(passed),
                })
    audit = pd.DataFrame(rows)
    path = os.path.join(out_base, "full_model_favorability_audit.csv")
    audit.to_csv(path, index=False, encoding="utf-8-sig")
    if audit.empty:
        print("  Full-model audit: INCOMPLETE (missing comparable metrics/configurations).")
    else:
        passed = int(audit["full_model_favorable"].sum())
        print(f"  Full-model audit: {passed}/{len(audit)} favorable comparisons; see {path}")
    return path


def _write_baseline_comparison_audit(df: pd.DataFrame, out_base: str) -> str:
    """Record every baseline result relative to the full model without filtering."""
    full_rows = df[df.get("config", pd.Series(dtype=str)) == "full_model"]
    baseline_rows = df[df.get("config", pd.Series(dtype=str)).isin(BASELINE_CONFIGS)]
    rows = []
    specs = [
        ("test_AUC", True), ("test_PRAUC", True), ("test_F1", True),
        ("test_BalancedAccuracy", True), ("test_File_F1", True),
        ("test_MeanEarlyTime_s", True),
        ("test_FPR_windows", False), ("test_FPR_files", False),
    ]
    if len(full_rows) == 1:
        full = full_rows.iloc[0]
        for _, baseline in baseline_rows.iterrows():
            for metric, higher_is_better in specs:
                full_value = pd.to_numeric(full.get(metric), errors="coerce")
                baseline_value = pd.to_numeric(baseline.get(metric), errors="coerce")
                if not np.isfinite(full_value) or not np.isfinite(baseline_value):
                    continue
                delta = float(baseline_value) - float(full_value)
                outperforms = delta > 1e-12 if higher_is_better else delta < -1e-12
                rows.append({
                    "baseline": baseline.get("config"), "metric": metric,
                    "full_value": float(full_value),
                    "baseline_value": float(baseline_value),
                    "baseline_minus_full": delta,
                    "higher_is_better": higher_is_better,
                    "baseline_outperforms_full": bool(outperforms),
                })
    path = os.path.join(out_base, "baseline_vs_full_audit.csv")
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    if rows:
        wins = sum(int(row["baseline_outperforms_full"]) for row in rows)
        print(f"  Baseline audit: {wins}/{len(rows)} metrics outperform full model; see {path}")
    return path


def _resolve_data_root(root: str) -> str:
    """Resolve the data root when this script is launched from the code package."""
    candidates = [os.path.abspath(root)]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.abspath(os.path.join(script_dir, os.pardir)))
    candidates.append(script_dir)

    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if find_normal_files(cand) or find_fault_files(cand):
            return cand
    return os.path.abspath(root)


def _stats_to_checkpoint_dict(stats: NormStats) -> Dict[str, np.ndarray]:
    return {
        "x0_mean": np.asarray(stats.x0_mean),
        "x0_std": np.asarray(stats.x0_std),
        "x1_mean": np.asarray(stats.x1_mean),
        "x1_std": np.asarray(stats.x1_std),
    }


def _save_analysis_artifacts(
    out_dir: str,
    config_name: str,
    label: str,
    model_file: str,
    score_data: Dict,
    partitions: Dict[str, List[Dict]],
    metadata: Dict,
) -> None:
    """Persist scored curves in a pickle-free archive for later plotting."""
    arrays: Dict[str, np.ndarray] = {
        "scores_normal": np.asarray(score_data.get("scores_normal", []), dtype=float),
        "scores_fault": np.asarray(score_data.get("scores_fault", []), dtype=float),
        "y_true": np.asarray(score_data.get("y_true", []), dtype=np.int8),
        "scores_all": np.asarray(score_data.get("scores_all", []), dtype=float),
        "threshold": np.asarray([score_data.get("threshold", np.nan)], dtype=float),
        "feature_names": np.asarray(score_data.get("feature_names", []), dtype=str),
        "feature_delta": np.asarray(score_data.get("feature_delta", []), dtype=float),
    }

    partition_manifest: Dict[str, Dict] = {}
    for partition_name, curves in partitions.items():
        names: List[str] = []
        offsets = [0]
        times: List[np.ndarray] = []
        scores: List[np.ndarray] = []
        for curve in curves:
            curve_scores = np.asarray(curve.get("scores", []), dtype=float).reshape(-1)
            curve_times = np.asarray(curve.get("times", []), dtype=float).reshape(-1)
            if len(curve_times) != len(curve_scores):
                raise ValueError(
                    f"{partition_name}: time/score length mismatch for {curve.get('name', '')}"
                )
            names.append(str(curve.get("name", "")))
            times.append(curve_times)
            scores.append(curve_scores)
            offsets.append(offsets[-1] + len(curve_scores))
        arrays[f"{partition_name}_names"] = np.asarray(names, dtype=str)
        arrays[f"{partition_name}_offsets"] = np.asarray(offsets, dtype=np.int64)
        arrays[f"{partition_name}_times"] = (
            np.concatenate(times) if times else np.asarray([], dtype=float)
        )
        arrays[f"{partition_name}_scores"] = (
            np.concatenate(scores) if scores else np.asarray([], dtype=float)
        )
        partition_manifest[partition_name] = {
            "file_count": len(names),
            "window_count": int(offsets[-1]),
        }

    early_by_file = score_data.get("early_by_file", {})
    arrays["early_file_names"] = np.asarray(list(early_by_file.keys()), dtype=str)
    arrays["early_times_s"] = np.asarray(list(early_by_file.values()), dtype=float)
    score_path = os.path.join(out_dir, "analysis_scores.npz")
    np.savez_compressed(score_path, **arrays)

    manifest = {
        "format_version": 1,
        "config": config_name,
        "label": label,
        "model_file": os.path.basename(model_file),
        "analysis_file": os.path.basename(score_path),
        "partitions": partition_manifest,
        "metadata": metadata,
    }
    with open(os.path.join(out_dir, "artifacts_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


# ---- 特征过滤工具 ----

def filter_filedata_features(
    fd: FileData,
    exclude_kinds: set,
    include_kinds: Optional[set] = None,
) -> FileData:
    """从 FileData 中移除指定特征类型的列。

    Args:
        fd: 原始 FileData
        exclude_kinds: 要排除的特征类型集合，如 {"rez", "phase", "force"}

    Returns:
        新的 FileData，x0/x1 中已移除对应列
    """
    # 过滤 x0（响应变量）
    keep_x0 = [
        i for i, c in enumerate(fd.x0_cols)
        if infer_feature_kind(c) not in exclude_kinds
        and (include_kinds is None or infer_feature_kind(c) in include_kinds)
    ]
    if not keep_x0:
        raise ValueError(
            f"No x0 features left after filtering. "
            f"include={include_kinds}, exclude={exclude_kinds}, cols={fd.x0_cols}"
        )
    new_x0 = fd.x0[:, keep_x0] if fd.x0.size > 0 else fd.x0
    new_x0_cols = [fd.x0_cols[i] for i in keep_x0]

    # 过滤统计量
    new_x0_mean = fd.x0_mean[keep_x0] if fd.x0_mean is not None else None
    new_x0_std = fd.x0_std[keep_x0] if fd.x0_std is not None else None
    new_x0_baseline = fd.x0_baseline[keep_x0] if fd.x0_baseline is not None else None

    # x1（输入变量）不移除（电流和 SOC 始终需要）
    return FileData(
        name=fd.name, time=fd.time.copy(),
        x0=new_x0, x1=fd.x1.copy(),
        x0_cols=new_x0_cols, x1_cols=fd.x1_cols,
        raw_x0_cols=fd.raw_x0_cols,
        x0_mean=new_x0_mean, x0_std=new_x0_std, x0_baseline=new_x0_baseline,
        x1_mean=fd.x1_mean, x1_std=fd.x1_std,
        original_path=fd.original_path,
        ecm_impedance=fd.ecm_impedance,
        ecm_temperature=(
            None if fd.ecm_temperature is None
            else np.asarray(fd.ecm_temperature).copy()
        ),
        ecm_temperature_col=fd.ecm_temperature_col,
    )


def apply_feature_filter(
    files: List[FileData],
    exclude_kinds: set,
    include_kinds: Optional[set] = None,
) -> List[FileData]:
    """对文件列表统一应用特征过滤。"""
    if not exclude_kinds and include_kinds is None:
        return files
    return [filter_filedata_features(f, exclude_kinds, include_kinds) for f in files]


def _filter_cols_by_feature_kind(cols: List[str], include_kinds: Optional[set]) -> List[str]:
    if include_kinds is None:
        return cols
    filtered = [c for c in cols if infer_feature_kind(c) in include_kinds]
    if not filtered:
        raise ValueError(f"No columns found for include_features={include_kinds}. Available columns: {cols}")
    return filtered


def _infer_master_cols_for_include(path: str, include_kinds: Optional[set]) -> Tuple[Optional[List[str]], Optional[List[str]]]:
    if include_kinds is None:
        return None, None
    df_head = pd.read_excel(path, nrows=0)
    cols = list(df_head.columns)
    def _pick_one(kind: str, preferred_tokens: List[str]) -> List[str]:
        candidates = [c for c in cols if infer_feature_kind(c) == kind]
        if not candidates:
            return []
        for token in preferred_tokens:
            token_l = token.lower()
            for c in candidates:
                if token_l in str(c).strip().lower():
                    return [c]
        return [candidates[0]]

    x1_cols = (
        _pick_one("current", ["电流", "current"])
        + _pick_one("soc", ["soc"])
    )
    x0_cols: List[str] = []
    if "voltage" in include_kinds:
        x0_cols.extend(_pick_one("voltage", ["电压", "voltage", "u_"]))
    if "temp" in include_kinds:
        x0_cols.extend(_pick_one("temp", ["t5", "temp", "temperature", "温度"]))
    for kind in sorted(include_kinds - {"voltage", "temp"}):
        x0_cols.extend(_pick_one(kind, [kind]))
    if not x0_cols:
        raise ValueError(f"No response columns found for include_features={include_kinds}. Available columns: {cols}")
    return x1_cols, x0_cols


def _paper_feature_columns(path: str, method: str) -> Tuple[List[str], List[str]]:
    """Resolve paper inputs while forcing the physical control-temperature channel."""
    include_kinds = {"voltage", "temp"} if method == "dyad_adapted" else {"force", "temp"}
    x1_cols, x0_cols = _infer_master_cols_for_include(path, include_kinds)
    available = list(pd.read_excel(path, nrows=0).columns)
    control_temp = next((c for c in available if "控制温度" in str(c)), None)
    if control_temp is not None:
        x0_cols = [
            control_temp if infer_feature_kind(col) == "temp" else col
            for col in x0_cols
        ]
    if method == "pt_ensemble":
        x1_cols = []
    return list(x1_cols or []), list(x0_cols or [])


# ---- 基线算法实验 ----

def _flatten_windows(
    files: List[FileData], seq_len: int, stride: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """将 FileData 列表转为扁平窗口特征矩阵。

    Returns:
        X: (N_windows, seq_len * (x0_dim + x1_dim))  扁平特征
        t: (N_windows,)  窗口末尾时间
    """
    samples_x, samples_t = [], []
    for f in files:
        n = len(f.x0)
        for i in range(0, max(0, n - seq_len + 1), stride):
            x0_win = f.x0[i:i + seq_len]
            x1_win = f.x1[i:i + seq_len]
            samples_x.append(np.concatenate([x0_win.flatten(), x1_win.flatten()]))
            samples_t.append(f.time[i + seq_len - 1])
    if not samples_x:
        return np.array([]), np.array([])
    return np.array(samples_x), np.array(samples_t)


def _sequence_windows(
    files: List[FileData], seq_len: int, stride: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sequence inputs, response targets, and window-end times."""
    samples_x, samples_y, samples_t = [], [], []
    for f in files:
        n = len(f.x0)
        for i in range(0, max(0, n - seq_len + 1), stride):
            samples_x.append(np.concatenate(
                [f.x0[i:i + seq_len], f.x1[i:i + seq_len]], axis=1,
            ))
            samples_y.append(f.x0[i:i + seq_len])
            samples_t.append(f.time[i + seq_len - 1])
    if not samples_x:
        input_dim = (files[0].x0.shape[1] + files[0].x1.shape[1]) if files else 0
        output_dim = files[0].x0.shape[1] if files else 0
        return (
            np.empty((0, seq_len, input_dim), dtype=np.float32),
            np.empty((0, seq_len, output_dim), dtype=np.float32),
            np.array([], dtype=float),
        )
    return (
        np.asarray(samples_x, dtype=np.float32),
        np.asarray(samples_y, dtype=np.float32),
        np.asarray(samples_t),
    )


PT_FEATURE_NAMES = [
    "Temperature", "Pressure",
    "Temperature_Mean", "Temperature_Var",
    "Pressure_Mean", "Pressure_Var",
    "Temperature_Diff1", "Pressure_Diff1",
]
PT_AREA_MM2 = 180.0 * 90.0
PT_KPA_PER_KGF = 9.80665 * 1000.0 / PT_AREA_MM2


def _build_pressure_temperature_features(files: List[FileData]) -> List[FileData]:
    """Reproduce Cheng et al.'s causal eight-feature P-T representation."""
    transformed: List[FileData] = []
    for f in files:
        temp_idx = next(
            (i for i, col in enumerate(f.x0_cols) if infer_feature_kind(col) == "temp"),
            None,
        )
        force_idx = next(
            (i for i, col in enumerate(f.x0_cols) if infer_feature_kind(col) == "force"),
            None,
        )
        if temp_idx is None or force_idx is None:
            raise ValueError(
                "P-T Ensemble requires one temperature and one F(Kg) column; "
                f"available response columns: {f.x0_cols}"
            )
        temperature = np.asarray(f.x0[:, temp_idx], dtype=float)
        force = np.asarray(f.x0[:, force_idx], dtype=float)
        pressure = (force - force[0]) * PT_KPA_PER_KGF
        frame = pd.DataFrame({"Temperature": temperature, "Pressure": pressure})
        frame["Temperature_Mean"] = frame["Temperature"].rolling(10, min_periods=10).mean()
        frame["Temperature_Var"] = frame["Temperature"].rolling(10, min_periods=10).var()
        frame["Pressure_Mean"] = frame["Pressure"].rolling(10, min_periods=10).mean()
        frame["Pressure_Var"] = frame["Pressure"].rolling(10, min_periods=10).var()
        frame["Temperature_Diff1"] = frame["Temperature"].diff()
        frame["Pressure_Diff1"] = frame["Pressure"].diff()
        valid = frame[PT_FEATURE_NAMES].notna().all(axis=1).to_numpy()
        values = frame.loc[valid, PT_FEATURE_NAMES].to_numpy(dtype=np.float32)
        if len(values) < 10:
            continue
        transformed.append(FileData(
            name=f.name,
            time=np.asarray(f.time)[valid],
            x0=values,
            x1=np.zeros((len(values), 1), dtype=np.float32),
            x0_cols=list(PT_FEATURE_NAMES),
            x1_cols=["constant"],
            raw_x0_cols=list(f.x0_cols),
            original_path=f.original_path,
        ))
    return transformed


def _dyad_windows(
    files: List[FileData], seq_len: int, stride: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return DyAD system inputs, response targets, and window-end times."""
    inputs, responses, times = [], [], []
    for f in files:
        for start in range(0, max(0, len(f.x0) - seq_len + 1), stride):
            end = start + seq_len
            inputs.append(f.x1[start:end])
            responses.append(f.x0[start:end])
            times.append(f.time[end - 1])
    if not inputs:
        input_dim = files[0].x1.shape[1] if files else 0
        response_dim = files[0].x0.shape[1] if files else 0
        return (
            np.empty((0, seq_len, input_dim), dtype=np.float32),
            np.empty((0, seq_len, response_dim), dtype=np.float32),
            np.array([], dtype=float),
        )
    return np.asarray(inputs, np.float32), np.asarray(responses, np.float32), np.asarray(times)


def _pt_windows(
    files: List[FileData], seq_len: int, stride: int,
) -> Tuple[np.ndarray, np.ndarray]:
    windows, times = [], []
    for f in files:
        for start in range(0, max(0, len(f.x0) - seq_len + 1), stride):
            end = start + seq_len
            windows.append(f.x0[start:end])
            times.append(f.time[end - 1])
    if not windows:
        feature_dim = files[0].x0.shape[1] if files else len(PT_FEATURE_NAMES)
        return np.empty((0, seq_len, feature_dim), np.float32), np.array([], dtype=float)
    return np.asarray(windows, np.float32), np.asarray(times)


def _pt_fault_window_labels(
    files: List[FileData], seq_len: int, stride: int,
    thermal_pressure_threshold_kpa: float = 38.4,
) -> np.ndarray:
    """Apply the paper's 0.0384 MPa thermal-abuse label remapping."""
    labels = []
    pressure_idx = PT_FEATURE_NAMES.index("Pressure")
    for f in files:
        pressure = np.asarray(f.x0[:, pressure_idx], dtype=float)
        if f.x0_mean is not None and f.x0_std is not None:
            pressure = (
                pressure * float(f.x0_std[pressure_idx])
                + float(f.x0_mean[pressure_idx])
            )
        for start in range(0, max(0, len(f.x0) - seq_len + 1), stride):
            labels.append(int(pressure[start + seq_len - 1] >= thermal_pressure_threshold_kpa))
    return np.asarray(labels, dtype=np.int64)


def _slice_filedata(f: FileData, start: int, end: int, suffix: str = "") -> FileData:
    return FileData(
        name=f.name + suffix, time=f.time[start:end].copy(),
        x0=f.x0[start:end].copy(), x1=f.x1[start:end].copy(),
        x0_cols=f.x0_cols, x1_cols=f.x1_cols, raw_x0_cols=f.raw_x0_cols,
        x0_mean=f.x0_mean, x0_std=f.x0_std, x0_baseline=f.x0_baseline,
        x1_mean=f.x1_mean, x1_std=f.x1_std, original_path=f.original_path,
        ecm_impedance={
            float(freq): np.asarray(values[start:end]).copy()
            for freq, values in (f.ecm_impedance or {}).items()
        },
        ecm_temperature=(
            None if f.ecm_temperature is None
            else np.asarray(f.ecm_temperature[start:end]).copy()
        ),
        ecm_temperature_col=f.ecm_temperature_col,
    )


def _split_normal_for_baseline(
    data_files: List[FileData], args: argparse.Namespace,
) -> Tuple[List[FileData], List[FileData], List[FileData]]:
    """Apply the same normal-file split and resting-tail policy as the MCAE runs."""
    cv_split_paths = getattr(args, "_cv_split_paths", None)
    if cv_split_paths is not None:
        train, val, test = _split_from_cv_manifest(data_files, cv_split_paths)
        return train, val, test
    normal_split_mode = getattr(args, "normal_split_mode", "temporal")
    if normal_split_mode == "temporal":
        train, val, test = split_files_temporal(
            data_files, train_ratio=0.7, val_ratio=0.15,
        )
        return train, val, test

    x1_cols = data_files[0].x1_cols
    current_idx = next(
        (i for i, c in enumerate(x1_cols) if infer_feature_kind(c) == "current"), 0,
    )
    all_cur_abs = np.concatenate([np.abs(f.x1[:, current_idx]) for f in data_files])
    rest_threshold = float(np.percentile(all_cur_abs, 8)) * 1.5 if all_cur_abs.size else 0.05
    dynamic_files: List[FileData] = []
    resting_tails: List[FileData] = []
    for f in data_files:
        cur = f.x1[:, current_idx]
        n = len(cur)
        if n < 30:
            dynamic_files.append(f)
            continue
        smooth = np.convolve(np.abs(cur), np.ones(5) / 5.0, mode="same")
        rest_start = n
        consecutive_dynamic = 0
        for i in range(n - 1, -1, -1):
            if smooth[i] > rest_threshold:
                consecutive_dynamic += 1
                if consecutive_dynamic >= 10:
                    rest_start = i + 10
                    break
            else:
                consecutive_dynamic = 0
        if n - rest_start >= 20:
            dynamic_files.append(_slice_filedata(f, 0, rest_start))
            resting_tails.append(_slice_filedata(f, rest_start, n, "【搁置段】"))
        else:
            dynamic_files.append(f)

    if normal_split_mode == "custom_5deg_stratified":
        train, val, test = split_files_custom_5deg_stratified(dynamic_files, val_ratio=0.15)
    elif normal_split_mode == "custom_5deg_aging":
        train, val, test = split_files_custom_5deg_aging(dynamic_files, val_ratio=0.15)
    elif normal_split_mode == "mixed_temp":
        train, val, test = split_files_mixed_temp(dynamic_files, val_ratio=0.15)
    elif normal_split_mode == "file":
        train, val, test = split_files_by_file(
            dynamic_files, train_ratio=0.7, val_ratio=0.15,
        )
    else:
        train, val, test = split_files_temporal(
            dynamic_files, train_ratio=0.7, val_ratio=0.15,
        )
    train.extend(resting_tails)
    return train, val, test


def _compute_feature_delta(normal_outs: List[Dict], fault_outs: List[Dict]) -> np.ndarray:
    """Fault-minus-normal mean per-feature anomaly ratio for model variants."""
    normal_feats = [
        np.asarray(o.get("per_feature", []), dtype=float)
        for o in normal_outs
        if np.asarray(o.get("per_feature", [])).size > 0
    ]
    fault_feats = [
        np.asarray(o.get("per_feature", []), dtype=float)
        for o in fault_outs
        if np.asarray(o.get("per_feature", [])).size > 0
    ]
    if not normal_feats or not fault_feats:
        return np.array([])
    n_arr = np.concatenate(normal_feats, axis=0)
    f_arr = np.concatenate(fault_feats, axis=0)
    if n_arr.ndim != 2 or f_arr.ndim != 2 or n_arr.shape[1] != f_arr.shape[1]:
        return np.array([])
    return np.nanmean(f_arr, axis=0) - np.nanmean(n_arr, axis=0)


def _lookup_fault_onset(f: FileData, fault_onset_map: Optional[Dict[str, float]]) -> Optional[float]:
    """Return annotated onset time for a file, if available."""
    if not fault_onset_map:
        return None
    candidates = [f.name, os.path.basename(f.name)]
    for key in candidates:
        if key in fault_onset_map:
            return float(fault_onset_map[key])
    return None


def _event_times(alert_time: Optional[float], onset_time: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    """Return positive early-warning time and signed latency for one alert."""
    if alert_time is None or onset_time is None:
        return None, None
    signed_latency = float(alert_time) - float(onset_time)
    early_time = max(0.0, -signed_latency)
    return early_time, signed_latency


def run_baseline_experiment(
    config_name: str,
    config: dict,
    root: str,
    args: argparse.Namespace,
    out_base: str,
    preprocessed_data: Optional[Dict[str, object]] = None,
) -> Dict:
    """运行 sklearn 基线算法实验（独立加载数据，与主实验共享相同随机种子）。"""
    label = config["label"]
    method = config["method"]

    out_dir = os.path.join(out_base, config_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  Baseline: {label} ({config_name})")
    print(f"  {config.get('description', '')}")
    print(f"{'='*60}")

    if method == "dyad_adapted":
        seq_len = int(getattr(args, "dyad_seq_len", 128))
        stride = int(getattr(args, "dyad_stride", 128))
    elif method == "pt_ensemble":
        seq_len = 10
        stride = 1
    else:
        seq_len = getattr(args, "seq_len", 16)
        stride = getattr(args, "stride", 4)
    p = getattr(args, "p", 0.1)
    min_consecutive = getattr(args, "min_consecutive_exceedance", 5)
    interpolation_direction = "forward" if getattr(args, "strict_causal_preprocess", False) else "both"
    enable_global_clip = not getattr(args, "strict_causal_preprocess", False)
    fault_onset_map = _read_fault_onset_map(getattr(args, "fault_onset_csv", None))

    # ---- 加载数据 ----
    normal_files = find_normal_files(root)
    fault_files = find_fault_files(root)
    max_normal_files = getattr(args, "max_normal_files", None)
    max_fault_files = getattr(args, "max_fault_files", None)
    if max_normal_files is not None:
        normal_files = normal_files[:max(1, int(max_normal_files))]
    if max_fault_files is not None:
        fault_files = fault_files[:max(2, int(max_fault_files))]
    val_fault_files_list, test_fault_files_list = split_fault_files(
        fault_files, val_ratio=getattr(args, "fault_val_ratio", 0.2)
    )
    cv_split_paths = getattr(args, "_cv_split_paths", None)
    if cv_split_paths is not None and "train_fault" in cv_split_paths:
        # Only supervised P-T may access the six fault-training experiments.
        val_fault_files_list = (
            list(cv_split_paths["train_fault"])
            if method == "pt_ensemble" else []
        )
        test_fault_files_list = list(cv_split_paths["test_fault"])
    elif method != "pt_ensemble":
        val_fault_files_list = []

    data_files: List[FileData] = []
    x1_first, x0_first = None, None
    paper_method = method in {"dyad_adapted", "pt_ensemble"}
    if paper_method:
        preprocessed_data = None
        x1_first, x0_first = _paper_feature_columns(normal_files[0], method)
        print(f"  Paper feature contract - x1: {x1_first}, x0: {x0_first}")
    print("  Loading normal files...")
    for pth in ([] if preprocessed_data is not None else (tqdm(normal_files) if tqdm else normal_files)):
        load_x1, load_x0 = x1_first, x0_first
        if paper_method:
            load_x1, load_x0 = _paper_feature_columns(pth, method)
        fd = load_file(pth, load_x1, load_x0,
                       causal_despike=not getattr(args, "noncausal_despike", False),
                       interpolation_direction=interpolation_direction,
                       enable_global_clip=enable_global_clip)
        if x1_first is None:
            x1_first, x0_first = fd.x1_cols, fd.x0_cols
        data_files.append(fd)

    fault_files_loaded: List[FileData] = []
    print("  Loading fault files...")
    for pth in ([] if preprocessed_data is not None else (tqdm(test_fault_files_list) if tqdm else test_fault_files_list)):
        load_x1, load_x0 = x1_first, x0_first
        if paper_method:
            load_x1, load_x0 = _paper_feature_columns(pth, method)
        fault_files_loaded.append(load_file(pth, load_x1, load_x0,
                                            causal_despike=not getattr(args, "noncausal_despike", False),
                                            interpolation_direction=interpolation_direction,
                                            enable_global_clip=enable_global_clip))

    val_fault_files_loaded: List[FileData] = []
    for pth in ([] if preprocessed_data is not None else val_fault_files_list):
        load_x1, load_x0 = x1_first, x0_first
        if paper_method:
            load_x1, load_x0 = _paper_feature_columns(pth, method)
        val_fault_files_loaded.append(load_file(
            pth, load_x1, load_x0,
            causal_despike=not getattr(args, "noncausal_despike", False),
            interpolation_direction=interpolation_direction,
            enable_global_clip=enable_global_clip,
        ))

    if preprocessed_data is not None:
        data_files = list(preprocessed_data["normal"])
        fault_files_loaded = list(preprocessed_data["test_fault"])
        val_fault_files_loaded = (
            list(preprocessed_data["val_fault"])
            if method == "pt_ensemble" else []
        )
        print("  Using shared preprocessed dataset cache.")
    elif method == "dyad_adapted":
        # DyAD learns absolute current-to-voltage/temperature dynamics after
        # z-score normalization; do not subtract each snippet's first voltage.
        pass
    else:
        data_files = _align_response_to_zero(data_files)
        fault_files_loaded = _align_response_to_zero(fault_files_loaded)
        val_fault_files_loaded = _align_response_to_zero(val_fault_files_loaded)
    if method == "pt_ensemble":
        data_files = _build_pressure_temperature_features(data_files)
        fault_files_loaded = _build_pressure_temperature_features(fault_files_loaded)
        val_fault_files_loaded = _build_pressure_temperature_features(val_fault_files_loaded)
    train_data_raw, val_normal_raw, test_normal_raw = _split_normal_for_baseline(
        data_files, args,
    )
    stats_sources = train_data_raw + val_fault_files_loaded if method == "pt_ensemble" else train_data_raw
    stats = compute_stats(stats_sources)
    train_data = apply_stats(train_data_raw, stats)
    val_normal = apply_stats(val_normal_raw, stats)
    test_normal = apply_stats(test_normal_raw, stats)
    test_fault = apply_stats(fault_files_loaded, stats)
    val_fault = apply_stats(val_fault_files_loaded, stats)

    # 所有基线共享完全相同的窗口和文件划分。
    X_train, t_train = _flatten_windows(train_data, seq_len, stride)
    X_val_n, t_val_n = _flatten_windows(val_normal, seq_len, stride)
    X_test_n, t_test_n = _flatten_windows(test_normal, seq_len, stride)
    X_test_f, t_test_f = _flatten_windows(test_fault, seq_len, stride)
    print(
        f"  Windows - train: {len(X_train)}, val_n: {len(X_val_n)}, "
        f"test_n: {len(X_test_n)}, test_f: {len(X_test_f)}"
    )
    if len(X_train) == 0 or len(X_test_n) == 0 or len(X_test_f) == 0:
        raise RuntimeError("Baseline split produced an empty train or test window set.")

    # ---- 训练 + 推理 ----
    if method == "isolation_forest":
        from sklearn.ensemble import IsolationForest
        model = IsolationForest(
            n_estimators=100, contamination="auto",
            random_state=int(getattr(args, "seed", 42)), n_jobs=-1,
        )
        model.fit(X_train)
        raw_scores_train = -model.decision_function(X_train)
        raw_scores_val = -model.decision_function(X_val_n)
        raw_scores_n = -model.decision_function(X_test_n)
        raw_scores_f = -model.decision_function(X_test_f)
    elif method == "pca_recon":
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_n_s = scaler.transform(X_val_n)
        X_test_n_s = scaler.transform(X_test_n)
        X_test_f_s = scaler.transform(X_test_f)
        n_comp = min(32, X_train_s.shape[1] - 1, X_train_s.shape[0] - 1)
        pca_model = PCA(n_components=max(1, n_comp))
        pca_model.fit(X_train_s)
        train_mse = np.mean((X_train_s - pca_model.inverse_transform(pca_model.transform(X_train_s))) ** 2, axis=1)
        bl = np.median(train_mse) if len(train_mse) > 0 else 1.0
        raw_scores_train = train_mse / max(bl, 1e-12)
        raw_scores_val = np.mean((X_val_n_s - pca_model.inverse_transform(pca_model.transform(X_val_n_s))) ** 2, axis=1) / max(bl, 1e-12)
        raw_scores_n = np.mean((X_test_n_s - pca_model.inverse_transform(pca_model.transform(X_test_n_s))) ** 2, axis=1) / max(bl, 1e-12)
        raw_scores_f = np.mean((X_test_f_s - pca_model.inverse_transform(pca_model.transform(X_test_f_s))) ** 2, axis=1) / max(bl, 1e-12)
    elif method in {"lstm_ae", "tranad"}:
        _reset_experiment_seed(int(getattr(args, "seed", 42)))
        X_train_seq, Y_train_seq, _ = _sequence_windows(train_data, seq_len, stride)
        X_val_seq, Y_val_seq, _ = _sequence_windows(val_normal, seq_len, stride)
        X_test_n_seq, Y_test_n_seq, _ = _sequence_windows(test_normal, seq_len, stride)
        X_test_f_seq, Y_test_f_seq, _ = _sequence_windows(test_fault, seq_len, stride)
        baseline_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        neural_hidden_dim = int(getattr(args, "hidden_dim", 64))
        model = build_neural_baseline(
            method, X_train_seq.shape[-1], Y_train_seq.shape[-1],
            neural_hidden_dim, float(getattr(args, "dropout", 0.1)),
        )
        history = train_neural_baseline(
            model, method, X_train_seq, Y_train_seq, X_val_seq, Y_val_seq,
            baseline_device,
            int(getattr(args, "epochs", 5)),
            int(getattr(args, "batch_size", 32)),
            float(getattr(args, "lr", 1e-4)),
            float(getattr(args, "weight_decay", 1e-4)),
            int(getattr(args, "early_stop_patience", 10)),
            float(getattr(args, "early_stop_min_delta", 1e-4)),
        )
        score_batch_size = int(
            getattr(args, "val_batch_size", None) or getattr(args, "batch_size", 32)
        )
        raw_scores_train, _ = score_neural_baseline(
            model, method, X_train_seq, Y_train_seq, baseline_device, score_batch_size,
        )
        raw_scores_val, _ = score_neural_baseline(
            model, method, X_val_seq, Y_val_seq, baseline_device, score_batch_size,
        )
        raw_scores_n, _ = score_neural_baseline(
            model, method, X_test_n_seq, Y_test_n_seq, baseline_device, score_batch_size,
        )
        raw_scores_f, _ = score_neural_baseline(
            model, method, X_test_f_seq, Y_test_f_seq, baseline_device, score_batch_size,
        )
    elif method == "dyad_adapted":
        _reset_experiment_seed(int(getattr(args, "seed", 42)))
        X_train_seq, Y_train_seq, _ = _dyad_windows(train_data, seq_len, stride)
        X_val_seq, Y_val_seq, _ = _dyad_windows(val_normal, seq_len, stride)
        X_test_n_seq, Y_test_n_seq, _ = _dyad_windows(test_normal, seq_len, stride)
        X_test_f_seq, Y_test_f_seq, _ = _dyad_windows(test_fault, seq_len, stride)
        baseline_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = DyAD(
            system_input_dim=X_train_seq.shape[-1],
            response_dim=Y_train_seq.shape[-1],
            hidden_dim=32, latent_dim=32, num_layers=3,
        )
        history = train_dyad(
            model=model,
            system_inputs=X_train_seq, responses=Y_train_seq,
            val_inputs=X_val_seq, val_responses=Y_val_seq,
            device=baseline_device,
            epochs=int(getattr(args, "dyad_epochs", 10)),
            batch_size=128, lr=1e-3,
        )
        raw_scores_train, _ = score_dyad(
            model, X_train_seq, Y_train_seq, baseline_device, 128,
        )
        raw_scores_val, _ = score_dyad(
            model, X_val_seq, Y_val_seq, baseline_device, 128,
        )
        raw_scores_n, _ = score_dyad(
            model, X_test_n_seq, Y_test_n_seq, baseline_device, 128,
        )
        raw_scores_f, _ = score_dyad(
            model, X_test_f_seq, Y_test_f_seq, baseline_device, 128,
        )
    elif method == "pt_ensemble":
        _reset_experiment_seed(int(getattr(args, "seed", 42)))
        X_train_seq, _ = _pt_windows(train_data, seq_len, stride)
        X_fault_train_seq, _ = _pt_windows(val_fault, seq_len, stride)
        X_val_seq, _ = _pt_windows(val_normal, seq_len, stride)
        X_test_n_seq, _ = _pt_windows(test_normal, seq_len, stride)
        X_test_f_seq, _ = _pt_windows(test_fault, seq_len, stride)
        if len(X_fault_train_seq) == 0:
            raise RuntimeError(
                "P-T Ensemble needs held-out fault training files. Set --fault_val_ratio "
                "above zero or use grouped CV with train_fault/test_fault folds."
            )
        supervised_x = np.concatenate([X_train_seq, X_fault_train_seq], axis=0)
        fault_train_labels = _pt_fault_window_labels(val_fault, seq_len, stride)
        if len(fault_train_labels) != len(X_fault_train_seq):
            raise RuntimeError("P-T fault labels do not align with extracted windows.")
        if not np.any(fault_train_labels == 1):
            raise RuntimeError(
                "No held-out fault training window reaches the paper's 38.4 kPa "
                "thermal-abuse pressure threshold."
            )
        supervised_y = np.concatenate([
            np.zeros(len(X_train_seq), dtype=np.int64),
            fault_train_labels,
        ])
        baseline_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, history = train_pressure_temperature_ensemble(
            supervised_x, supervised_y, baseline_device,
            epochs=int(getattr(args, "pt_epochs", 200)), batch_size=128,
            seed=int(getattr(args, "seed", 42)),
        )
        raw_scores_train, _ = score_pressure_temperature_ensemble(model, X_train_seq, baseline_device, 128)
        raw_scores_val, _ = score_pressure_temperature_ensemble(model, X_val_seq, baseline_device, 128)
        raw_scores_n, _ = score_pressure_temperature_ensemble(model, X_test_n_seq, baseline_device, 128)
        raw_scores_f, _ = score_pressure_temperature_ensemble(model, X_test_f_seq, baseline_device, 128)
    else:
        raise ValueError(f"Unknown baseline: {method}")

    # 平滑
    def _smooth(scores):
        if method == "pt_ensemble":
            return np.asarray(scores)
        if len(scores) <= 5:
            return scores
        center = bool(getattr(args, "noncausal_score_smoothing", False))
        return pd.Series(scores).rolling(5, min_periods=1, center=center).mean().rolling(3, min_periods=1, center=center).median().to_numpy()

    def _smooth_by_file(files, scores):
        counts = [len(range(0, max(0, len(f.x0) - seq_len + 1), stride)) for f in files]
        if sum(counts) != len(scores):
            raise RuntimeError("Score count does not match the source-file window counts.")
        split_idx = np.cumsum(counts[:-1])
        chunks = np.split(np.asarray(scores), split_idx)
        return np.concatenate([_smooth(chunk) for chunk in chunks]) if chunks else np.array([])

    scores_train = _smooth_by_file(train_data, raw_scores_train)
    scores_val = _smooth_by_file(val_normal, raw_scores_val)
    scores_n = _smooth_by_file(test_normal, raw_scores_n)
    scores_f = _smooth_by_file(test_fault, raw_scores_f)

    # 阈值只使用正常训练/验证窗口，禁止读取测试分布。
    train_mu = float(np.mean(scores_train))
    train_sigma = float(np.std(scores_train, ddof=1)) if len(scores_train) > 1 else 0.0
    train_p999 = float(np.quantile(scores_train, 0.999))
    sigma_k = float(getattr(args, "tau_train_sigma", 3.0))
    train_tau = max(train_mu + sigma_k * train_sigma, train_p999)
    q = float(getattr(args, "tau_normal_val_quantile", 0.999))
    if q > 1.0:
        q /= 100.0
    q = min(max(q, 0.0), 1.0)
    val_tau = float(np.quantile(scores_val, q)) if len(scores_val) else train_tau
    tau = max(train_tau, val_tau)
    if method == "pt_ensemble":
        tau = 0.5
    if getattr(args, "tau", None) is not None:
        tau = float(args.tau)
    safety_multiplier = float(getattr(args, "tau_safety_multiplier", 1.0))
    tau = tau * safety_multiplier if tau >= 0 else tau / safety_multiplier

    def _split_flat_scores(files, scores, times):
        counts = [len(range(0, max(0, len(f.x0) - seq_len + 1), stride)) for f in files]
        if files and sum(counts) == len(scores):
            split_idx = np.cumsum(counts[:-1])
            return np.split(scores, split_idx), np.split(times, split_idx)
        if len(files) > 1:
            print("  [WARN] Window count mismatch; flattened baseline scores cannot be split by file exactly.")
        return [scores], [times]

    scores_n_split, t_test_n_split = _split_flat_scores(test_normal, scores_n, t_test_n)
    scores_train_split, t_train_split = _split_flat_scores(train_data, scores_train, t_train)
    scores_val_split, t_val_n_split = _split_flat_scores(val_normal, scores_val, t_val_n)

    # 收集窗口级标签
    all_windows = []
    for t, s in zip(t_test_n, scores_n):
        is_ab = bool(_consecutive_exceedance_mask(np.array([s]), tau, min_consecutive=1)[0])
        all_windows.append({"y_true": 0, "y_pred": 1 if is_ab else 0, "score": float(s)})
    for t, s in zip(t_test_f, scores_f):
        win_true = 1 # 明确所有故障数据的时刻均为正样本
        is_ab = bool(_consecutive_exceedance_mask(np.array([s]), tau, min_consecutive=1)[0])
        all_windows.append({"y_true": win_true, "y_pred": 1 if is_ab else 0, "score": float(s)})

    file_results = []
    for f, sc, tt in zip(test_normal, scores_n_split, t_test_n_split):
        s_agg = aggregate_score(sc, p)
        file_results.append({
            "name": f.name, "label": 0, "pred": 1 if s_agg > tau else 0,
            "score": s_agg, "early_time": None,
            "alert_time_s": None, "onset_time_s": None,
            "latency_after_onset_s": None,
        })
    
    # 计算每个故障文件的窗口数，以便拆分扁平化的 scores_f / t_test_f
    fault_file_window_counts = []
    for f in test_fault:
        n = len(f.x0)
        n_wins = len(range(0, max(0, n - seq_len + 1), stride))
        fault_file_window_counts.append(n_wins)
    # 按文件拆分得分与时间
    if len(test_fault) > 0 and sum(fault_file_window_counts) == len(scores_f):
        split_idx = np.cumsum(fault_file_window_counts[:-1])
        scores_f_split = np.split(scores_f, split_idx)
        t_test_f_split = np.split(t_test_f, split_idx)
    else:
        # 回退：仅处理第一个文件（向后兼容）
        scores_f_split = [scores_f]
        t_test_f_split = [t_test_f]
        if len(test_fault) > 1:
            print(f"  [WARN] Window count mismatch, only processing first fault file.")

    for fi, (f, sc, tt) in enumerate(zip(test_fault, scores_f_split, t_test_f_split)):
        onset_t = _lookup_fault_onset(f, fault_onset_map)
        s_agg = aggregate_score(sc, p)
        mask = _consecutive_exceedance_mask(sc, tau, min_consecutive=min_consecutive)
        
        # 防止算法“作弊”（开局就报警）：忽略前 20 个窗口或前 5% 的报警点
        warmup_skip = min(20, len(mask) // 20)
        mask[:warmup_skip] = False
        
        idx = np.where(mask)[0]
        alert_time = float(tt[idx[0]]) if len(idx) > 0 else None
        
        if onset_t is None and len(f.time) > 0:
            onset_t = float(f.time[-1])
        ewt = None
        latency = None
        if alert_time is not None:
            # 提前时间量 = 数据最后一个时刻点的时间 - 拉响警报的时间
            ewt, latency = _event_times(alert_time, onset_t)
            
        file_results.append({
            "name": f.name, "label": 1, "pred": 1 if s_agg > tau else 0,
            "score": s_agg, "early_time": ewt,
            "alert_time_s": alert_time, "onset_time_s": onset_t,
            "latency_after_onset_s": latency,
        })

    all_windows = []
    for f, sc, tt in zip(test_normal, scores_n_split, t_test_n_split):
        for t, s in zip(tt, sc):
            is_ab = bool(_consecutive_exceedance_mask(np.array([s]), tau, min_consecutive=1)[0])
            all_windows.append({
                "y_true": 0, "y_pred": 1 if is_ab else 0,
                "score": float(s), "time_s": float(t), "name": f.name,
            })
    for f, sc, tt in zip(test_fault, scores_f_split, t_test_f_split):
        onset_t = _lookup_fault_onset(f, fault_onset_map)
        for t, s in zip(tt, sc):
            win_true = 1 if (onset_t is None or float(t) >= onset_t) else 0
            is_ab = bool(_consecutive_exceedance_mask(np.array([s]), tau, min_consecutive=1)[0])
            all_windows.append({
                "y_true": win_true, "y_pred": 1 if is_ab else 0,
                "score": float(s), "time_s": float(t), "name": f.name,
            })

    y_true = np.array([r["y_true"] for r in all_windows])
    y_pred = np.array([r["y_pred"] for r in all_windows])
    scores_arr = np.array([r["score"] for r in all_windows])

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    fpr_windows = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)

    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        if len(set(y_true)) >= 2:
            auc = float(roc_auc_score(y_true, scores_arr))
            pr_auc = float(average_precision_score(y_true, scores_arr))
        else:
            auc = float("nan")
            pr_auc = float("nan")
    except Exception:
        auc = float("nan")
        pr_auc = float("nan")

    fault_res = [r for r in file_results if r["label"] == 1]
    early_times = [r["early_time"] for r in fault_res if r["early_time"] is not None]
    latencies = [r["latency_after_onset_s"] for r in fault_res if r.get("latency_after_onset_s") is not None]
    mean_et = float(np.mean(early_times)) if early_times else float("nan")
    median_et = float(np.median(early_times)) if early_times else float("nan")
    mean_latency = float(np.mean(latencies)) if latencies else float("nan")
    norm_res = [r for r in file_results if r["label"] == 0]
    fpr_files = sum(1 for r in norm_res if r["pred"] == 1) / len(norm_res) if norm_res else 0.0
    file_tp = sum(1 for r in fault_res if r["pred"] == 1)
    file_fn = sum(1 for r in fault_res if r["pred"] == 0)
    file_fp = sum(1 for r in norm_res if r["pred"] == 1)
    file_tn = sum(1 for r in norm_res if r["pred"] == 0)
    file_precision = file_tp / (file_tp + file_fp) if (file_tp + file_fp) > 0 else 0.0
    file_recall = file_tp / (file_tp + file_fn) if (file_tp + file_fn) > 0 else 0.0
    file_f1 = 2 * file_precision * file_recall / (file_precision + file_recall) if (file_precision + file_recall) > 0 else 0.0

    normal_score_var = float(np.var(scores_n)) if len(scores_n) > 0 else 0.0
    normal_max_spike = float(np.max(scores_n)) if len(scores_n) > 0 else 0.0

    summary = {
        "config": config_name, "label": label,
        "description": config.get("description", ""), "method": method,
        "test_TP": tp, "test_FP": fp, "test_FN": fn, "test_TN": tn,
        "test_Precision": precision, "test_Recall": recall,
        "test_F1": f1, "test_Accuracy": accuracy,
        "test_BalancedAccuracy": balanced_accuracy,
        "test_AUC": auc, "test_PRAUC": pr_auc,
        "test_FPR_windows": fpr_windows, "test_Specificity": specificity,
        "test_FPR_files": fpr_files,
        "test_File_TP": file_tp, "test_File_FP": file_fp,
        "test_File_FN": file_fn, "test_File_TN": file_tn,
        "test_File_Precision": file_precision,
        "test_File_Recall": file_recall, "test_File_F1": file_f1,
        "test_MeanEarlyTime_s": mean_et,
        "test_MedianEarlyTime_s": median_et,
        "test_MeanLatencyAfterOnset_s": mean_latency,
        "test_early_times_list": early_times,
        "test_latency_after_onset_list": latencies,
        "test_Threshold": tau,
        "Normal_Score_Var": normal_score_var, "Normal_Max_Spike": normal_max_spike,
        "training_type": "supervised" if method == "pt_ensemble" else "normal-only",
        "fault_train_experiments_used": (
            len(val_fault) if method == "pt_ensemble" else 0
        ),
        "fault_test_experiments": len(test_fault),
        "fault_evaluation_contract": (
            "grouped fault CV: disjoint train/test experiments"
            if getattr(args, "_cv_split_paths", None) is not None
            else "single split"
        ),
        "paper_feature_adaptation": (
            "F(Kg) converted to contact pressure with 180x90 mm area"
            if method == "pt_ensemble" else
            "current+SOC input; single-cell voltage/T5 response; mileage loss omitted"
            if method == "dyad_adapted" else ""
        ),
    }

    _EXPERIMENT_SCORES[label] = {
        "scores_normal": scores_n, "scores_fault": scores_f,
        "y_true": y_true, "scores_all": scores_arr, "threshold": tau,
        "early_by_file": {
            r["name"]: r["early_time"]
            for r in file_results
            if r.get("label") == 1 and r.get("early_time") is not None
        },
        "fault_curves": [
            {"name": f.name, "times": tt, "scores": sc, "threshold": tau}
            for f, sc, tt in zip(test_fault, scores_f_split, t_test_f_split)
        ],
    }

    threshold_config = {
        "p": float(p),
        "seq_len": int(seq_len),
        "stride": int(stride),
        "score_smoothing": "none" if method == "pt_ensemble" else "rolling_mean_5_then_median_3",
        "causal_score_smoothing": bool(not getattr(args, "noncausal_score_smoothing", False)),
        "min_consecutive_exceedance": int(min_consecutive),
        "tau_normal_val_quantile": float(getattr(args, "tau_normal_val_quantile", 0.999)),
        "tau_train_sigma": float(getattr(args, "tau_train_sigma", 3.0)),
        "tau_safety_multiplier": float(getattr(args, "tau_safety_multiplier", 1.0)),
    }
    feature_names = list(train_data_raw[0].x0_cols) if train_data_raw else []
    _EXPERIMENT_SCORES[label]["feature_names"] = feature_names
    if method == "isolation_forest":
        import joblib
        model_path = os.path.join(out_dir, "isolation_forest.joblib")
        joblib.dump({
            "model": model,
            "method": method,
            "stats": _stats_to_checkpoint_dict(stats),
            "feature_names": feature_names,
            "flattened_input_dim": int(X_train.shape[1]),
            "tau": float(tau),
            "threshold_config": threshold_config,
        }, model_path)
    elif method == "pca_recon":
        import joblib
        model_path = os.path.join(out_dir, "pca_recon.joblib")
        joblib.dump({
            "scaler": scaler,
            "pca": pca_model,
            "reconstruction_baseline": float(bl),
            "method": method,
            "stats": _stats_to_checkpoint_dict(stats),
            "feature_names": feature_names,
            "flattened_input_dim": int(X_train.shape[1]),
            "tau": float(tau),
            "threshold_config": threshold_config,
        }, model_path)
    elif method == "pt_ensemble":
        model_path = os.path.join(out_dir, "pt_ensemble.pth")
        torch.save({
            "cnn_state_dict": model["cnn"].state_dict(),
            "ann_state_dict": model["ann"].state_dict(),
            "random_forest": model["rf"],
            "method": method,
            "history": history,
            "stats": _stats_to_checkpoint_dict(stats),
            "feature_names": PT_FEATURE_NAMES,
            "force_to_pressure": {
                "area_mm2": PT_AREA_MM2,
                "kpa_per_kgf": PT_KPA_PER_KGF,
                "initial_force_zeroed": True,
            },
            "tau": float(tau),
            "threshold_config": threshold_config,
        }, model_path)
    elif method == "dyad_adapted":
        model_path = os.path.join(out_dir, f"{method}.pth")
        torch.save({
            "state_dict": model.state_dict(),
            "method": method,
            "history": history,
            "stats": _stats_to_checkpoint_dict(stats),
            "input_dim": int(X_train_seq.shape[-1]),
            "output_dim": int(Y_train_seq.shape[-1]),
            "hidden_dim": 32,
            "latent_dim": 32,
            "num_layers": 3,
            "system_input_features": list(train_data_raw[0].x1_cols),
            "response_features": list(train_data_raw[0].x0_cols),
            "tau": float(tau),
            "threshold_config": threshold_config,
        }, model_path)
    else:
        model_path = os.path.join(out_dir, f"{method}.pth")
        torch.save({
            "state_dict": model.state_dict(),
            "method": method,
            "history": history,
            "stats": _stats_to_checkpoint_dict(stats),
            "input_dim": int(X_train_seq.shape[-1]),
            "output_dim": int(Y_train_seq.shape[-1]),
            "hidden_dim": int(neural_hidden_dim),
            "dropout": float(getattr(args, "dropout", 0.1)),
            "input_features": (
                list(train_data_raw[0].x1_cols) + list(train_data_raw[0].x0_cols)
            ),
            "response_features": list(train_data_raw[0].x0_cols),
            "tau": float(tau),
            "threshold_config": threshold_config,
        }, model_path)

    def _baseline_curves(files, split_scores, split_times):
        return [
            {"name": f.name, "scores": sc, "times": tt}
            for f, sc, tt in zip(files, split_scores, split_times)
        ]

    _save_analysis_artifacts(
        out_dir=out_dir,
        config_name=config_name,
        label=label,
        model_file=model_path,
        score_data=_EXPERIMENT_SCORES[label],
        partitions={
            "train_normal": _baseline_curves(train_data, scores_train_split, t_train_split),
            "val_normal": _baseline_curves(val_normal, scores_val_split, t_val_n_split),
            "test_normal": _baseline_curves(test_normal, scores_n_split, t_test_n_split),
            "test_fault": _baseline_curves(test_fault, scores_f_split, t_test_f_split),
        },
        metadata={
            "method": method,
            "tau": float(tau),
            "threshold_config": threshold_config,
            "normalization_stats_in_model_file": True,
        },
    )
    print(f"  Saved model: {model_path}")
    print(f"  Saved plotting data: {os.path.join(out_dir, 'analysis_scores.npz')}")

    print(f"\n  --- {label} Results ---")
    print(f"  AUC={auc:.4f}, F1={f1:.4f}, Precision={precision:.4f}, Recall={recall:.4f}")
    print(f"  Threshold: {tau:.4f}")
    return summary


# ---- 训练 + 评估流程（单次实验）----

def run_single_experiment(
    config_name: str,
    config: dict,
    root: str,
    args: argparse.Namespace,
    device: torch.device,
    out_base: str,
    preprocessed_data: Optional[Dict[str, object]] = None,
) -> Dict:
    """执行单次消融实验：训练 + 评估，返回关键指标。"""
    _reset_experiment_seed(int(getattr(args, "seed", 42)))
    label = config["label"]
    exclude_kinds = config.get("exclude_features", set())
    include_kinds = config.get("include_features", None)
    phys_weight = config.get("phys_weight", 0.1)
    if config_name == "full_model" and getattr(args, "full_phys_weight", None) is not None:
        phys_weight = float(args.full_phys_weight)
    phys_impedance_weight = config.get(
        "phys_impedance_weight", getattr(args, "ecm_100hz_weight", 0.3),
    )
    phys_rest_weight = config.get("phys_rest_weight", 0.5)
    phys_step_weight = config.get("phys_step_weight", 0.3)
    enable_physics = config.get("enable_physics", True)

    out_dir = os.path.join(out_base, config_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  Ablation: {label} ({config_name})")
    print(f"  {config.get('description', '')}")
    print(f"  Output: {out_dir}")
    print(f"{'='*60}")

    # ---- 加载数据 ----
    interpolation_direction = "forward" if getattr(args, "strict_causal_preprocess", False) else "both"
    enable_global_clip = not getattr(args, "strict_causal_preprocess", False)
    fault_onset_map = _read_fault_onset_map(getattr(args, "fault_onset_csv", None))

    normal_files = find_normal_files(root)
    fault_files = find_fault_files(root)
    max_normal_files = getattr(args, "max_normal_files", None)
    max_fault_files = getattr(args, "max_fault_files", None)
    if max_normal_files is not None:
        normal_files = normal_files[:max(1, int(max_normal_files))]
    if max_fault_files is not None:
        fault_files = fault_files[:max(2, int(max_fault_files))]
    val_fault_files, test_fault_files = split_fault_files(
        fault_files, val_ratio=getattr(args, "fault_val_ratio", 0.2)
    )
    print(f"Normal files: {len(normal_files)}, Fault files: {len(fault_files)}")

    data_files: List[FileData] = []
    x1_cols_first = None
    x0_cols_first = None
    if normal_files and include_kinds is not None:
        x1_cols_first, x0_cols_first = _infer_master_cols_for_include(normal_files[0], include_kinds)
        print(f"  Include-only master x0 columns ({len(x0_cols_first)}): {x0_cols_first}")

    print("Loading normal files...")
    for p in ([] if preprocessed_data is not None else (tqdm(normal_files) if tqdm else normal_files)):
        fd = load_file(
            p, x1_cols_first, x0_cols_first,
            causal_despike=not getattr(args, "noncausal_despike", False),
            interpolation_direction=interpolation_direction,
            enable_global_clip=enable_global_clip,
        )
        if x1_cols_first is None:
            x1_cols_first = fd.x1_cols
            x0_cols_first = _filter_cols_by_feature_kind(fd.x0_cols, include_kinds)
            if include_kinds is not None:
                fd = filter_filedata_features(fd, exclude_kinds=set(), include_kinds=include_kinds)
                print(f"  Include-only x0 features ({len(x0_cols_first)}): {x0_cols_first}")
        data_files.append(fd)

    fault_data_files: List[FileData] = []
    for p in ([] if preprocessed_data is not None else test_fault_files):
        fd = load_file(
            p, x1_cols_first, x0_cols_first,
            causal_despike=not getattr(args, "noncausal_despike", False),
            interpolation_direction=interpolation_direction,
            enable_global_clip=enable_global_clip,
        )
        fault_data_files.append(fd)

    val_fault_data_files: List[FileData] = []
    for p in ([] if preprocessed_data is not None else val_fault_files):
        fd = load_file(
            p, x1_cols_first, x0_cols_first,
            causal_despike=not getattr(args, "noncausal_despike", False),
            interpolation_direction=interpolation_direction,
            enable_global_clip=enable_global_clip,
        )
        val_fault_data_files.append(fd)

    # ---- 预处理（先对齐零点）----
    if preprocessed_data is not None:
        data_files = list(preprocessed_data["normal"])
        fault_data_files = list(preprocessed_data["test_fault"])
        val_fault_data_files = (
            list(preprocessed_data["val_fault"])
            if getattr(args, "ecm_refine_use_fault_calibration", False)
            else []
        )
        print("Using shared preprocessed dataset cache.")
    else:
        data_files = _align_response_to_zero(data_files)
        fault_data_files = _align_response_to_zero(fault_data_files)
        val_fault_data_files = _align_response_to_zero(val_fault_data_files)

    # ---- ★ 特征过滤（消融核心：在归一化之前过滤，确保 stats 维度正确）----
    if exclude_kinds or include_kinds is not None:
        data_files = apply_feature_filter(data_files, exclude_kinds, include_kinds)
        fault_data_files = apply_feature_filter(fault_data_files, exclude_kinds, include_kinds)
        val_fault_data_files = apply_feature_filter(val_fault_data_files, exclude_kinds, include_kinds)
        kept_x0 = data_files[0].x0_cols
        print(f"  Feature filter applied: included {include_kinds}, excluded {exclude_kinds}")
        print(f"  Remaining x0 features ({len(kept_x0)}): {kept_x0}")

    # ---- 归一化（在过滤后的数据上计算 stats）----
    all_normal_data_raw = data_files
    test_fault_data_raw = fault_data_files
    val_fault_data_raw = val_fault_data_files

    # ---- 数据划分（先提取搁置段，再按 normal_split_mode 划分）----
    cv_split_paths = getattr(args, "_cv_split_paths", None)
    normal_split_mode = "grouped_cv" if cv_split_paths is not None else getattr(args, "normal_split_mode", "temporal")
    x0_cols_cur = all_normal_data_raw[0].x0_cols
    x1_cols_cur = all_normal_data_raw[0].x1_cols
    current_idx_cur = next((i for i, c in enumerate(x1_cols_cur)
                            if infer_feature_kind(c) == "current"), 0)
    resting_tails: List[FileData] = []
    if normal_split_mode in {"temporal", "grouped_cv"}:
        dynamic_normal_data = list(all_normal_data_raw)
        tail_scan_files: List[FileData] = []
    else:
        dynamic_normal_data = []
        tail_scan_files = all_normal_data_raw

    def _slice_filedata(f: FileData, start: int, end: int, name_suffix: str = "") -> FileData:
        return FileData(
            name=f.name + name_suffix, time=f.time[start:end].copy(),
            x0=f.x0[start:end].copy(), x1=f.x1[start:end].copy(),
            x0_cols=f.x0_cols, x1_cols=f.x1_cols,
            raw_x0_cols=f.raw_x0_cols,
            x0_mean=f.x0_mean, x0_std=f.x0_std, x0_baseline=f.x0_baseline,
            x1_mean=f.x1_mean, x1_std=f.x1_std,
            original_path=f.original_path,
            ecm_impedance={
                float(freq): np.asarray(values[start:end]).copy()
                for freq, values in (f.ecm_impedance or {}).items()
            },
            ecm_temperature=(
                None if f.ecm_temperature is None
                else np.asarray(f.ecm_temperature[start:end]).copy()
            ),
            ecm_temperature_col=f.ecm_temperature_col,
        )

    REST_MIN_LENGTH = 20
    REST_SUSTAINED_DYNAMIC = 10
    all_cur_abs = np.concatenate([np.abs(f.x1[:, current_idx_cur]) for f in all_normal_data_raw])
    percentile_rest_threshold = (
        float(np.percentile(all_cur_abs, 8)) * 1.5 if all_cur_abs.size else 0.0
    )
    rest_current_threshold = max(
        percentile_rest_threshold,
        float(getattr(args, "ecm_rest_current_floor", 0.5)),
    )
    print(f"  Resting current threshold (raw, P8*1.5): {rest_current_threshold:.4f} A")

    for f in tail_scan_files:
        cur = f.x1[:, current_idx_cur]
        n = len(cur)
        if n < REST_MIN_LENGTH + REST_SUSTAINED_DYNAMIC:
            dynamic_normal_data.append(f)
            continue
        window = np.ones(5) / 5.0
        cur_abs_smooth = np.convolve(np.abs(cur), window, mode="same")
        rest_start = n
        consecutive_dynamic = 0
        for i in range(n - 1, -1, -1):
            if cur_abs_smooth[i] > rest_current_threshold:
                consecutive_dynamic += 1
                if consecutive_dynamic >= REST_SUSTAINED_DYNAMIC:
                    rest_start = i + REST_SUSTAINED_DYNAMIC
                    break
            else:
                consecutive_dynamic = 0
        rest_len = n - rest_start
        if rest_len >= REST_MIN_LENGTH:
            dynamic_normal_data.append(_slice_filedata(f, 0, rest_start))
            # ★ 搁置段文件名加后缀，避免与动态训练段 FileData 同名导致逐文件绘图被覆盖
            resting_tails.append(_slice_filedata(f, rest_start, n, name_suffix="【搁置段】"))
        else:
            dynamic_normal_data.append(f)

    # ★ 根据 normal_split_mode 选择划分策略（与 main.py 一致）
    print(f"  Normal split mode: {normal_split_mode}")
    if normal_split_mode == "grouped_cv":
        train_data, val_normal_data, test_normal_data = _split_from_cv_manifest(
            dynamic_normal_data, cv_split_paths,
        )
    elif normal_split_mode == "custom_5deg_stratified":
        train_data, val_normal_data, test_normal_data = split_files_custom_5deg_stratified(
            dynamic_normal_data, val_ratio=0.15,
        )
    elif normal_split_mode == "custom_5deg_aging":
        train_data, val_normal_data, test_normal_data = split_files_custom_5deg_aging(
            dynamic_normal_data, val_ratio=0.15,
        )
    elif normal_split_mode == "mixed_temp":
        train_data, val_normal_data, test_normal_data = split_files_mixed_temp(
            dynamic_normal_data, val_ratio=0.15,
        )
    elif normal_split_mode == "file":
        train_data, val_normal_data, test_normal_data = split_files_by_file(
            dynamic_normal_data, train_ratio=0.7, val_ratio=0.15,
        )
    else:  # "temporal" or fallback
        train_data, val_normal_data, test_normal_data = split_files_temporal(
            dynamic_normal_data, train_ratio=0.7, val_ratio=0.15,
        )
    if resting_tails:
        train_data.extend(resting_tails)

    print(f"Train points: {sum(len(f.x0) for f in train_data):,}")
    print(f"Val points:   {sum(len(f.x0) for f in val_normal_data):,}")
    print(f"Test points:  {sum(len(f.x0) for f in test_normal_data):,}")

    stats = compute_stats(train_data)
    train_data = apply_stats(train_data, stats)
    val_normal_data = apply_stats(val_normal_data, stats)
    test_normal_data = apply_stats(test_normal_data, stats)
    test_fault_data = apply_stats(test_fault_data_raw, stats)
    val_fault_data = apply_stats(val_fault_data_raw, stats)
    print("  Normalization stats computed from train split only.")

    # ---- DataLoader ----
    seq_len = getattr(args, "seq_len", 16)
    stride = getattr(args, "stride", 4)
    batch_size = getattr(args, "batch_size", 32)

    train_dataset = SeqDataset(
        train_data, seq_len, stride,
        include_file_baseline=True, include_ecm_temperature=True,
    )
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = None
    if val_normal_data:
        val_dataset = SeqDataset(
            val_normal_data, seq_len, stride,
            include_file_baseline=True, include_ecm_temperature=True,
        )
        val_batch_size = getattr(args, "val_batch_size", None) or batch_size
        val_loader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False)

    x0_dim = train_data[0].x0.shape[1]
    x1_dim = train_data[0].x1.shape[1]
    print(f"x0_dim={x0_dim}, x1_dim={x1_dim}")

    # ---- 推断特征索引 ----
    x0_cols = train_data[0].x0_cols
    x1_cols = train_data[0].x1_cols
    voltage_idx = next((i for i, c in enumerate(x0_cols)
                        if infer_feature_kind(c) == "voltage"), 0)
    impedance_idx = next((i for i, c in enumerate(x0_cols)
                          if infer_feature_kind(c) == "rez"), -1)
    soc_idx = next((i for i, c in enumerate(x1_cols)
                    if infer_feature_kind(c) == "soc"), -1)
    current_idx = next((i for i, c in enumerate(x1_cols)
                        if infer_feature_kind(c) == "current"), 0)

    # 多频点阻抗映射（本数据包仅含 100Hz）
    impedance_map: dict = {}
    for i, c in enumerate(x0_cols):
        if infer_feature_kind(c) != "rez":
            continue
        s = str(c).lower().replace(" ", "")
        if "1000hz" in s or "1khz" in s:
            impedance_map[1000.0] = i
        elif "100hz" in s:
            impedance_map[100.0] = i
        elif "10hz" in s:
            impedance_map[10.0] = i
        else:
            impedance_map.setdefault(100.0, i)
    if not impedance_map and impedance_idx >= 0:
        impedance_map[100.0] = impedance_idx

    # ---- 创建模型 ----
    hidden_dim = getattr(args, "hidden_dim", 64)
    z_dim = getattr(args, "z_dim", 24)
    num_layers = getattr(args, "num_layers", 1)
    noise_scale = getattr(args, "noise_scale", 0.0)
    dropout = getattr(args, "dropout", 0.0)

    model = PhysicalMCAE(
        x0_dim, x1_dim,
        x0_cols=x0_cols, x1_cols=x1_cols,
        hidden_dim=hidden_dim, z_dim=z_dim,
        num_layers=num_layers, noise_scale=noise_scale, dropout=dropout,
        soc_idx=soc_idx, current_idx=current_idx,
        voltage_idx=voltage_idx, impedance_idx=impedance_idx,
        impedance_map=impedance_map if impedance_map else None,
        use_physics_temperature=getattr(args, "enable_ecm_temperature", True),
    ).to(device)

    model.set_normalization_stats(
        stats.x0_mean, stats.x0_std,
        stats.x1_mean, stats.x1_std,
    )

    ocv_initialization_state: Dict[str, object] = {"enabled": False}
    if (
        enable_physics
        and getattr(args, "initialize_ocv_soc_temperature", False)
        and getattr(args, "enable_ecm_temperature", True)
    ):
        ocv_initialization_state = initialize_ocv_soc_temperature_from_files(
            model,
            train_data,
            rest_current_threshold=getattr(args, "ecm_ocv_init_rest_current", 0.1),
            min_rest_steps=getattr(args, "ecm_ocv_rest_min_steps", 30),
        )
        print(f"  OCV-SOC-T initialization: {ocv_initialization_state}")

    # ---- 训练 ----
    epochs = getattr(args, "epochs", 50)
    lr = getattr(args, "lr", 1e-4)
    weight_decay = getattr(args, "weight_decay", 1e-4)
    input_noise_std = getattr(args, "input_noise_std", 0.0)
    kl_k = getattr(args, "k", 0.0025)
    kl_x0_steps = getattr(args, "x0_steps", 500.0)
    kl_anneal0 = getattr(args, "anneal0", 0.2)
    early_stop_patience = getattr(args, "early_stop_patience", 10)
    early_stop_min_delta = getattr(args, "early_stop_min_delta", 1e-4)
    enable_early_stop = not getattr(args, "disable_early_stop", False)

    print(f"  Training with enable_physics={enable_physics}, "
          f"phys_weight={phys_weight}, "
          f"phys_imp={phys_impedance_weight}, phys_rest={phys_rest_weight}, "
          f"phys_step={phys_step_weight}")

    history, train_state = train_model(
        model, loader, device,
        epochs=epochs, lr=lr, weight_decay=weight_decay,
        noise_scale=noise_scale,
        input_noise_std=input_noise_std,
        phys_impedance_weight=phys_impedance_weight,
        phys_rest_weight=phys_rest_weight,
        phys_step_weight=phys_step_weight,
        phys_weight=phys_weight,
        physics_warmup_epochs=getattr(args, "physics_warmup_epochs", 10),
        max_physics_fraction=getattr(args, "max_physics_fraction", 0.10),
        phys_absolute_voltage_weight=getattr(args, "ecm_absolute_voltage_weight", 1.0),
        phys_ocv_regularization_weight=getattr(args, "ecm_ocv_regularization_weight", 0.01),
        ocv_update_mode=getattr(args, "ecm_ocv_update_mode", "rest_only"),
        ocv_rest_loss_weight=getattr(args, "ecm_ocv_rest_loss_weight", 1.0),
        ocv_rest_min_consecutive_steps=getattr(args, "ecm_ocv_rest_min_steps", 30),
        rest_current_threshold=rest_current_threshold,
        ecm_checkpoint_weight=getattr(args, "ecm_checkpoint_weight", 0.25),
        ecm_learning_rate_multiplier=getattr(args, "ecm_learning_rate_multiplier", 2.0),
        ocv_learning_rate_multiplier=getattr(args, "ocv_learning_rate_multiplier", 10.0),
        enable_physics=enable_physics,     # ★ 消融开关
        kl_k=kl_k, kl_x0_steps=kl_x0_steps, kl_anneal0=kl_anneal0,
        checkpoint_dir=None, checkpoint_freq=1,
        val_loader=val_loader,
        enable_early_stop=enable_early_stop,
        early_stop_patience=early_stop_patience,
        early_stop_min_delta=early_stop_min_delta,
    )
    train_state["ocv_soc_temperature_initialization"] = ocv_initialization_state

    if enable_physics and getattr(args, "ecm_refine_epochs", 0) > 0:
        print("  Refining ECM branch with anomaly encoder/decoder frozen...")
        refine_train_files = list(train_data)
        refine_val_files = list(val_normal_data)
        calibration_file_names: List[str] = []
        if getattr(args, "ecm_refine_use_fault_calibration", False):
            for fault_file in val_fault_data:
                split_index = int(np.floor(0.8 * len(fault_file.x0)))
                split_index = max(seq_len, min(
                    len(fault_file.x0) - seq_len, split_index,
                ))
                if split_index < seq_len or len(fault_file.x0) - split_index < seq_len:
                    continue
                refine_train_files.append(_slice_filedata(
                    fault_file, 0, split_index, "[ecm_calibration_train]",
                ))
                refine_val_files.append(_slice_filedata(
                    fault_file, split_index, len(fault_file.x0),
                    "[ecm_calibration_validation]",
                ))
                calibration_file_names.append(fault_file.name)
            print(
                f"  ECM fault calibration files: {len(calibration_file_names)}; "
                f"held-out fault test files: {len(test_fault_data)}"
            )
        refine_train_dataset = SeqDataset(
            refine_train_files, seq_len, stride,
            include_file_baseline=True, include_ecm_temperature=True,
        )
        refine_loader = DataLoader(
            refine_train_dataset, batch_size=batch_size, shuffle=True,
        )
        refine_val_loader = None
        if refine_val_files:
            refine_val_dataset = SeqDataset(
                refine_val_files, seq_len, stride,
                include_file_baseline=True, include_ecm_temperature=True,
            )
            refine_val_loader = DataLoader(
                refine_val_dataset,
                batch_size=getattr(args, "val_batch_size", None) or batch_size,
                shuffle=False,
            )
        refine_history, refine_state = refine_ecm_branch(
            model, refine_loader, device,
            epochs=getattr(args, "ecm_refine_epochs", 0),
            lr=getattr(args, "ecm_refine_lr", 2e-4),
            val_loader=refine_val_loader,
            phys_impedance_weight=phys_impedance_weight,
            phys_rest_weight=phys_rest_weight,
            phys_step_weight=phys_step_weight,
            rest_current_threshold=rest_current_threshold,
            phys_absolute_voltage_weight=getattr(args, "ecm_absolute_voltage_weight", 1.0),
            phys_ocv_regularization_weight=getattr(args, "ecm_ocv_regularization_weight", 0.01),
            ocv_update_mode=getattr(args, "ecm_refine_ocv_update_mode", "rest_only"),
            ocv_rest_loss_weight=getattr(args, "ecm_ocv_rest_loss_weight", 1.0),
            ocv_rest_min_consecutive_steps=getattr(args, "ecm_ocv_rest_min_steps", 30),
            continuous_files=getattr(args, "ecm_refine_continuous", True),
            continuous_chunk_size=getattr(args, "ecm_refine_chunk_size", 512),
            param_smooth_tau_s=getattr(args, "ecm_refine_param_smooth_tau_s", 30.0),
            continuous_dv_weight=getattr(args, "ecm_refine_dv_weight", 0.2),
            continuous_huber_delta_v=getattr(args, "ecm_refine_huber_delta_v", 0.05),
            continuous_max_impedance_fraction=getattr(
                args, "ecm_refine_max_impedance_fraction", 0.5,
            ),
            continuous_mse_weight=getattr(args, "ecm_refine_mse_weight", 0.25),
        )
        history["ecm_refine_loss"] = refine_history["loss"]
        history["ecm_refine_voltage_mse"] = refine_history["voltage_mse"]
        history["ecm_refine_val_voltage_mse"] = refine_history["val_voltage_mse"]
        train_state["ecm_refinement"] = refine_state
        train_state["ecm_refinement"]["fault_calibration_files"] = calibration_file_names
        train_state["ecm_refinement"]["held_out_fault_test_files"] = [
            file_data.name for file_data in test_fault_data
        ]

    # ---- 评估 ----
    score_mode = getattr(args, "score_mode", "level")
    score_baseline_key = getattr(args, "score_baseline_key", "p95")

    print("  Computing reconstruction baseline...")
    recon_baseline = compute_recon_baseline(
        model, train_data, seq_len, stride, device,
        score_mode=score_mode,
    )

    # ★ 根据 score_baseline_key 选择评分基线分母（与 main.py 一致）
    if score_baseline_key == "p95":
        score_baseline = dict(recon_baseline)
        score_baseline["median"] = np.asarray(recon_baseline["p95"], dtype=np.float32)
        print("  Scoring baseline denominator: p95 reconstruction MSE.")
    else:
        score_baseline = recon_baseline
        print("  Scoring baseline denominator: median reconstruction MSE.")

    p = getattr(args, "p", 0.1)
    min_consecutive = getattr(args, "min_consecutive_exceedance", 5)
    startup_baseline_seconds = float(getattr(args, "adaptive_baseline_seconds", 0.0))
    startup_baseline_percentile = 95.0 if score_baseline_key == "p95" else 50.0
    startup_baseline_max_multiplier = float(
        getattr(args, "adaptive_baseline_max_multiplier", 3.0)
    )
    # 阈值自动设定
    def _score_files(model, files, seq_len, stride, device, baseline):
        outs = []
        for f in files:
            outs.append(score_file(
                model, f, seq_len, stride, device,
                causal_score_smoothing=not getattr(args, "noncausal_score_smoothing", False),
                baseline=baseline,
                score_mode=score_mode,
                startup_baseline_seconds=startup_baseline_seconds,
                startup_baseline_percentile=startup_baseline_percentile,
                startup_baseline_max_multiplier=startup_baseline_max_multiplier,
            ))
        return outs

    normal_outs = _score_files(model, train_data, seq_len, stride, device, score_baseline)
    val_normal_outs = _score_files(model, val_normal_data, seq_len, stride, device, score_baseline)
    test_normal_outs = _score_files(model, test_normal_data, seq_len, stride, device, score_baseline)
    val_fault_outs = _score_files(model, val_fault_data, seq_len, stride, device, score_baseline)
    fault_outs = _score_files(model, test_fault_data, seq_len, stride, device, score_baseline)

    # ★ tau 计算：验证集主导（与 main.py 一致）
    q = float(getattr(args, "tau_normal_val_quantile", 0.999))
    if q > 1.0:
        q /= 100.0
    q = min(max(q, 0.0), 1.0)
    if val_normal_outs:
        val_window_errs = np.concatenate([
            np.asarray(o["errors"], dtype=float) for o in val_normal_outs
        ])
        val_window_errs = val_window_errs[np.isfinite(val_window_errs)]
        val_tau = float(np.quantile(val_window_errs, q)) if len(val_window_errs) > 0 else float("-inf")
    else:
        val_tau = float("-inf")
    # 训练集窗口分位数作为下限（与 main.py 一致：P99.9 兜底）
    train_window_errs = np.concatenate([
        np.asarray(o["errors"], dtype=float) for o in normal_outs
    ])
    train_window_errs = train_window_errs[np.isfinite(train_window_errs)]
    if len(train_window_errs) > 0:
        train_mu = float(np.mean(train_window_errs))
        train_sigma = float(np.std(train_window_errs, ddof=1)) if len(train_window_errs) > 1 else 0.0
        train_p999 = float(np.quantile(train_window_errs, 0.999))
    else:
        train_mu, train_sigma, train_p999 = 1.0, 0.0, 1.0
    sigma_k = float(getattr(args, "tau_train_sigma", 3.0))
    train_tau = max(train_mu + sigma_k * train_sigma, train_p999)
    tau = max(val_tau, train_tau)
    manual_tau = getattr(args, "tau", None)
    if manual_tau is not None:
        tau = float(manual_tau)
        print(f"  Using manually specified tau: {tau:.4f}")
    else:
        print(
            f"  tau={tau:.4f} (val P{q * 100:.1f}={val_tau:.4f}, "
            f"train floor={train_tau:.4f}, mu={train_mu:.4f}, "
            f"sigma={train_sigma:.4f})"
        )

    # ★ tau_safety_multiplier（与 main.py 对齐）
    tau_safety_multiplier = float(getattr(args, "tau_safety_multiplier", 1.0))
    if np.isfinite(tau_safety_multiplier) and tau_safety_multiplier > 0 and tau_safety_multiplier != 1.0:
        old_tau = tau
        tau = tau * tau_safety_multiplier
        print(f"  tau adjusted: {old_tau:.4f} -> {tau:.4f} (multiplier={tau_safety_multiplier:.4f})")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "history": history,
            "train_state": train_state,
            "tau": float(tau),
            "recon_baseline": {
                k: np.asarray(v) for k, v in recon_baseline.items()
            },
            "stats": _stats_to_checkpoint_dict(stats),
            "model_config": {
                "x0_dim": int(x0_dim),
                "x1_dim": int(x1_dim),
                "x0_cols": list(x0_cols),
                "x1_cols": list(x1_cols),
                "hidden_dim": int(hidden_dim),
                "z_dim": int(z_dim),
                "num_layers": int(num_layers),
                "noise_scale": float(noise_scale),
                "dropout": float(dropout),
                "soc_idx": int(soc_idx),
                "current_idx": int(current_idx),
                "voltage_idx": int(voltage_idx),
                "impedance_idx": int(impedance_idx),
                "impedance_map": impedance_map,
                "soc_scale": getattr(model, "soc_scale", None),
                "use_physics_temperature": bool(
                    getattr(model, "use_physics_temperature", False)
                ),
            },
            "ablation_config": {
                "config": config_name,
                "label": label,
                "enable_physics": bool(enable_physics),
                "phys_weight": float(phys_weight),
                "included_features": sorted(list(include_kinds)) if include_kinds is not None else None,
                "excluded_features": sorted(list(exclude_kinds)),
                "ecm_refine_epochs": int(getattr(args, "ecm_refine_epochs", 0)),
                "ecm_refine_lr": float(getattr(args, "ecm_refine_lr", 2e-4)),
                "ecm_refine_ocv_update_mode": str(
                    getattr(args, "ecm_refine_ocv_update_mode", "frozen")
                ),
                "ecm_refine_use_fault_calibration": bool(
                    getattr(args, "ecm_refine_use_fault_calibration", False)
                ),
            },
            "threshold_config": {
                "p": float(p),
                "seq_len": int(seq_len),
                "stride": int(stride),
                "causal_score_smoothing": bool(not getattr(args, "noncausal_score_smoothing", False)),
                "score_mode": str(score_mode),
                "score_baseline_key": str(score_baseline_key),
                "min_consecutive_exceedance": int(min_consecutive),
                "adaptive_baseline_seconds": startup_baseline_seconds,
                "startup_baseline_percentile": startup_baseline_percentile,
                "adaptive_baseline_max_multiplier": startup_baseline_max_multiplier,
                "tau_normal_val_quantile": float(getattr(args, "tau_normal_val_quantile", 0.999)),
                "tau_train_sigma": float(getattr(args, "tau_train_sigma", 3.0)),
                "tau_safety_multiplier": float(getattr(args, "tau_safety_multiplier", 1.0)),
            },
        },
        os.path.join(out_dir, "model_mcae.pth"),
    )
    print("  Model saved with tau, reconstruction baseline, and normalization stats.")

    # ---- 收集指标 ----
    # 文件级
    def _collect_file_metrics(files, outs, label_val, tau, p, fault_onset_map=None):
        results = []
        for f, out in zip(files, outs):
            s = aggregate_score(out["errors"], p)
            pred = 1 if s > tau else 0
            window_mask = _consecutive_exceedance_mask(out["errors"], tau, min_consecutive=min_consecutive)
            
            # 防止作弊：忽略初始边缘效应导致的前期虚假报警
            warmup_skip = min(20, len(window_mask) // 20)
            window_mask[:warmup_skip] = False
            
            abnormal_idx = np.where(window_mask)[0]
            alert_time = float(out["times"][abnormal_idx[0]]) if len(abnormal_idx) > 0 else None
            
            # 计算真实的提前预警时间 (Early Warning Time = Onset - Alert)
            onset_t = _lookup_fault_onset(f, fault_onset_map)
            if label_val == 1 and onset_t is None and len(f.time) > 0:
                onset_t = float(f.time[-1])
            ewt = None
            latency = None
            if label_val == 1 and alert_time is not None:
                # 提前时间量 = 数据最后一个时刻点的时间 - 拉响警报的时间
                ewt, latency = _event_times(alert_time, onset_t)

            results.append({
                "name": f.name, "label": label_val,
                "pred": pred,
                "persistent_pred": 1 if len(abnormal_idx) > 0 else 0,
                "persistent_alert_windows": int(window_mask.sum()),
                "score": s, "early_time": ewt,
                "alert_time_s": alert_time, "onset_time_s": onset_t,
                "latency_after_onset_s": latency,
            })
        return results

    test_results = []
    test_results += _collect_file_metrics(test_normal_data, test_normal_outs, 0, tau, p, fault_onset_map)
    test_results += _collect_file_metrics(test_fault_data, fault_outs, 1, tau, p, fault_onset_map)

    val_results = []
    if val_normal_data:
        val_results += _collect_file_metrics(val_normal_data, val_normal_outs, 0, tau, p, fault_onset_map)
    if val_fault_data:
        val_results += _collect_file_metrics(val_fault_data, val_fault_outs, 1, tau, p, fault_onset_map)

    # 窗口级
    def _collect_window_metrics(files, outs, label_val, tau, fault_onset_map):
        rows = []
        for f, out in zip(files, outs):
            window_mask = _consecutive_exceedance_mask(out["errors"], tau, min_consecutive=min_consecutive)
            onset_t = _lookup_fault_onset(f, fault_onset_map)
            for t, e, is_abnormal in zip(out["times"], out["errors"], window_mask):
                win_pred = 1 if is_abnormal else 0
                if label_val == 1 and onset_t is not None:
                    win_true = 1 if float(t) >= onset_t else 0
                else:
                    win_true = label_val
                rows.append({
                    "y_true": win_true, "y_pred": win_pred, "score": float(e),
                    "time_s": float(t), "name": f.name,
                })
        return rows

    test_windows = []
    test_windows += _collect_window_metrics(test_normal_data, test_normal_outs, 0, tau, fault_onset_map)
    test_windows += _collect_window_metrics(test_fault_data, fault_outs, 1, tau, fault_onset_map)

    val_windows = []
    if val_normal_data:
        val_windows += _collect_window_metrics(val_normal_data, val_normal_outs, 0, tau, fault_onset_map)
    if val_fault_data:
        val_windows += _collect_window_metrics(val_fault_data, val_fault_outs, 1, tau, fault_onset_map)

    # ---- 计算关键指标 ----
    def compute_metrics(file_results, window_rows, prefix=""):
        """从文件级和窗口级结果计算分类指标。"""
        if not window_rows:
            return {}

        y_true = np.array([r["y_true"] for r in window_rows])
        y_pred = np.array([r["y_pred"] for r in window_rows])
        scores_arr = np.array([r["score"] for r in window_rows])

        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
        fpr_windows = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        balanced_accuracy = 0.5 * (recall + specificity)

        # AUC
        try:
            from sklearn.metrics import average_precision_score, roc_auc_score
            if len(set(y_true)) >= 2:
                auc = float(roc_auc_score(y_true, scores_arr))
                pr_auc = float(average_precision_score(y_true, scores_arr))
            else:
                auc = float("nan")
                pr_auc = float("nan")
        except Exception:
            auc = float("nan")
            pr_auc = float("nan")

        # 早期检测时间（仅故障文件）
        fault_results = [r for r in file_results if r["label"] == 1]
        early_times = [r["early_time"] for r in fault_results if r["early_time"] is not None]
        latencies = [r["latency_after_onset_s"] for r in fault_results if r.get("latency_after_onset_s") is not None]
        mean_early_time = float(np.mean(early_times)) if early_times else float("nan")
        median_early_time = float(np.median(early_times)) if early_times else float("nan")
        mean_latency = float(np.mean(latencies)) if latencies else float("nan")

        # 误报率（正常文件）
        normal_results = [r for r in file_results if r["label"] == 0]
        fp_files = sum(1 for r in normal_results if r["pred"] == 1)
        fpr_files = fp_files / len(normal_results) if normal_results else 0.0
        file_tp = sum(1 for r in fault_results if r["pred"] == 1)
        file_fn = sum(1 for r in fault_results if r["pred"] == 0)
        file_tn = sum(1 for r in normal_results if r["pred"] == 0)
        file_precision = file_tp / (file_tp + fp_files) if (file_tp + fp_files) > 0 else 0.0
        file_recall = file_tp / (file_tp + file_fn) if (file_tp + file_fn) > 0 else 0.0
        file_f1 = 2 * file_precision * file_recall / (file_precision + file_recall) if (file_precision + file_recall) > 0 else 0.0

        persistent_fp = sum(1 for r in normal_results if r.get("persistent_pred", 0) == 1)
        persistent_tn = len(normal_results) - persistent_fp
        persistent_tp = sum(1 for r in fault_results if r.get("persistent_pred", 0) == 1)
        persistent_fn = len(fault_results) - persistent_tp
        persistent_precision = (
            persistent_tp / (persistent_tp + persistent_fp)
            if (persistent_tp + persistent_fp) > 0 else 0.0
        )
        persistent_recall = (
            persistent_tp / (persistent_tp + persistent_fn)
            if (persistent_tp + persistent_fn) > 0 else 0.0
        )
        persistent_f1 = (
            2 * persistent_precision * persistent_recall
            / (persistent_precision + persistent_recall)
            if (persistent_precision + persistent_recall) > 0 else 0.0
        )
        persistent_fpr = (
            persistent_fp / (persistent_fp + persistent_tn)
            if (persistent_fp + persistent_tn) > 0 else 0.0
        )

        metrics = {
            f"{prefix}TP": tp, f"{prefix}FP": fp, f"{prefix}FN": fn, f"{prefix}TN": tn,
            f"{prefix}Precision": precision, f"{prefix}Recall": recall,
            f"{prefix}FalseNegativeRate": 1.0 - recall,
            f"{prefix}F1": f1, f"{prefix}Accuracy": accuracy,
            f"{prefix}BalancedAccuracy": balanced_accuracy,
            f"{prefix}AUC": auc, f"{prefix}PRAUC": pr_auc,
            f"{prefix}FPR_windows": fpr_windows, f"{prefix}Specificity": specificity,
            f"{prefix}FPR_files": fpr_files,
            f"{prefix}File_TP": file_tp, f"{prefix}File_FP": fp_files,
            f"{prefix}File_FN": file_fn, f"{prefix}File_TN": file_tn,
            f"{prefix}File_Precision": file_precision,
            f"{prefix}File_Recall": file_recall, f"{prefix}File_F1": file_f1,
            f"{prefix}Persistent_File_TP": persistent_tp,
            f"{prefix}Persistent_File_FP": persistent_fp,
            f"{prefix}Persistent_File_FN": persistent_fn,
            f"{prefix}Persistent_File_TN": persistent_tn,
            f"{prefix}Persistent_File_Precision": persistent_precision,
            f"{prefix}Persistent_File_Recall": persistent_recall,
            f"{prefix}Persistent_File_F1": persistent_f1,
            f"{prefix}Persistent_File_FPR": persistent_fpr,
            f"{prefix}MeanEarlyTime_s": mean_early_time,
            f"{prefix}MedianEarlyTime_s": median_early_time,
            f"{prefix}MeanLatencyAfterOnset_s": mean_latency,
            f"{prefix}early_times_list": early_times,
            f"{prefix}latency_after_onset_list": latencies,
            f"{prefix}Threshold": tau,
        }
        # Threshold-free diagnostic at matched test-set FPR budgets. These are
        # ROC operating points, not deployment thresholds; they answer whether
        # one representation detects more fault windows at the same false-alarm
        # budget without leaking into training or checkpoint selection.
        normal_scores = scores_arr[y_true == 0]
        fault_scores = scores_arr[y_true == 1]
        for budget, tag in ((0.001, "0p1pct"), (0.005, "0p5pct"), (0.01, "1pct"), (0.02, "2pct")):
            if normal_scores.size and fault_scores.size:
                matched_tau = float(np.quantile(normal_scores, 1.0 - budget))
                matched_fpr = float(np.mean(normal_scores > matched_tau))
                matched_recall = float(np.mean(fault_scores > matched_tau))
            else:
                matched_tau = matched_fpr = matched_recall = float("nan")
            metrics[f"{prefix}PostHoc_RawWindow_Threshold_at_FPR_{tag}"] = matched_tau
            metrics[f"{prefix}PostHoc_RawWindow_FPR_{tag}"] = matched_fpr
            metrics[f"{prefix}PostHoc_RawWindow_Recall_at_FPR_{tag}"] = matched_recall
            metrics[f"{prefix}PostHoc_RawWindow_MissRate_at_FPR_{tag}"] = 1.0 - matched_recall
        return metrics

    val_metrics = compute_metrics(val_results, val_windows, prefix="val_")
    test_metrics = compute_metrics(test_results, test_windows, prefix="test_")

    # 保存结果
    save_results(test_results, os.path.join(out_dir, "results_test.xlsx"))
    save_results(val_results, os.path.join(out_dir, "results_val.xlsx"))

    # 汇总
    train_normal_scores_array = np.concatenate([o["errors"] for o in normal_outs]) if normal_outs else np.array([])
    normal_scores_array = np.concatenate([o["errors"] for o in test_normal_outs]) if test_normal_outs else np.array([])
    normal_score_var = float(np.var(normal_scores_array)) if len(normal_scores_array) > 0 else 0.0
    normal_max_spike = float(np.max(normal_scores_array)) if len(normal_scores_array) > 0 else 0.0
    if len(train_normal_scores_array) > 0 and len(normal_scores_array) > 0:
        from scipy.stats import ks_2samp
        normal_train_test_ks = float(
            ks_2samp(train_normal_scores_array, normal_scores_array).statistic
        )
        normal_mean_shift = float(abs(
            np.mean(normal_scores_array) - np.mean(train_normal_scores_array)
        ))
        normal_p99_shift = float(abs(
            np.quantile(normal_scores_array, 0.99)
            - np.quantile(train_normal_scores_array, 0.99)
        ))
    else:
        normal_train_test_ks = normal_mean_shift = normal_p99_shift = float("nan")

    summary = {
        "config": config_name,
        "label": label,
        "description": config.get("description", ""),
        "enable_physics": enable_physics,
        "phys_weight": phys_weight,
        "included_features": str(include_kinds),
        "excluded_features": str(exclude_kinds),
        "x0_dim": x0_dim,
        "epochs_trained": len(history.get("loss", [])),
        "stopped_early": train_state.get("stopped_early", False),
        "Normal_Score_Var": normal_score_var,
        "Normal_Max_Spike": normal_max_spike,
        "Normal_TrainTest_KS": normal_train_test_ks,
        "Normal_TrainTest_MeanShift": normal_mean_shift,
        "Normal_TrainTest_P99Shift": normal_p99_shift,
    }
    summary.update(val_metrics)
    summary.update(test_metrics)

    # 保存分数供事后对比
    _EXPERIMENT_SCORES[label] = {
        "scores_normal": np.concatenate([o["errors"] for o in test_normal_outs]) if test_normal_outs else np.array([]),
        "scores_fault": np.concatenate([o["errors"] for o in fault_outs]) if fault_outs else np.array([]),
        "y_true": np.array([r["y_true"] for r in test_windows]) if test_windows else np.array([]),
        "scores_all": np.array([r["score"] for r in test_windows]) if test_windows else np.array([]),
        "threshold": tau,
        "early_by_file": {
            r["name"]: r["early_time"]
            for r in test_results
            if r.get("label") == 1 and r.get("early_time") is not None
        },
        "fault_curves": [
            {
                "name": f.name,
                "times": np.asarray(out.get("times", []), dtype=float),
                "scores": np.asarray(out.get("errors", []), dtype=float),
                "threshold": tau,
            }
            for f, out in zip(test_fault_data, fault_outs)
        ],
        "feature_names": list(x0_cols),
        "feature_delta": _compute_feature_delta(test_normal_outs, fault_outs),
    }

    def _mcae_curves(files, outs):
        return [
            {
                "name": f.name,
                "times": np.asarray(out.get("times", []), dtype=float),
                "scores": np.asarray(out.get("errors", []), dtype=float),
            }
            for f, out in zip(files, outs)
        ]

    _save_analysis_artifacts(
        out_dir=out_dir,
        config_name=config_name,
        label=label,
        model_file=os.path.join(out_dir, "model_mcae.pth"),
        score_data=_EXPERIMENT_SCORES[label],
        partitions={
            "train_normal": _mcae_curves(train_data, normal_outs),
            "val_normal": _mcae_curves(val_normal_data, val_normal_outs),
            "val_fault": _mcae_curves(val_fault_data, val_fault_outs),
            "test_normal": _mcae_curves(test_normal_data, test_normal_outs),
            "test_fault": _mcae_curves(test_fault_data, fault_outs),
        },
        metadata={
            "method": "physical_mcae",
            "tau": float(tau),
            "score_mode": str(score_mode),
            "score_baseline_key": str(score_baseline_key),
            "normalization_stats_in_model_file": True,
        },
    )
    print(f"  Saved plotting data: {os.path.join(out_dir, 'analysis_scores.npz')}")

    # 打印关键结果
    print(f"\n  --- {label} Results ---")
    print(f"  Test  AUC={test_metrics.get('test_AUC', 'N/A'):.4f}, "
          f"F1={test_metrics.get('test_F1', 'N/A'):.4f}, "
          f"Precision={test_metrics.get('test_Precision', 'N/A'):.4f}, "
          f"Recall={test_metrics.get('test_Recall', 'N/A'):.4f}")
    if val_metrics:
        print(f"  Valid AUC={val_metrics.get('val_AUC', 'N/A'):.4f}, "
              f"F1={val_metrics.get('val_F1', 'N/A'):.4f}")
    print(f"  Mean Early Detection Time: {test_metrics.get('test_MeanEarlyTime_s', 'N/A')} s")
    print(f"  Threshold (tau): {tau:.4f}")

    return summary


# ---- 主函数 ----

def _run_selected_configs(
    model_configs: List[str],
    baseline_configs: List[str],
    root: str,
    args: argparse.Namespace,
    device: torch.device,
    out_base: str,
    preprocessed_data: Dict[str, object],
) -> List[Dict]:
    """Train and evaluate all selected methods for one split."""
    summaries: List[Dict] = []
    for config_name in model_configs:
        config = ABLATION_CONFIGS[config_name]
        try:
            summaries.append(run_single_experiment(
                config_name=config_name, config=config,
                root=root, args=args, device=device, out_base=out_base,
                preprocessed_data=preprocessed_data,
            ))
        except Exception as exc:
            print(f"\n  *** ERROR in {config_name}: {exc} ***")
            import traceback
            traceback.print_exc()
            summaries.append({
                "config": config_name, "label": config["label"],
                "description": config.get("description", ""), "error": str(exc),
            })

    for config_name in baseline_configs:
        config = BASELINE_CONFIGS[config_name]
        try:
            summaries.append(run_baseline_experiment(
                config_name=config_name, config=config,
                root=root, args=args, out_base=out_base,
                preprocessed_data=preprocessed_data,
            ))
        except Exception as exc:
            print(f"\n  *** ERROR in baseline {config_name}: {exc} ***")
            import traceback
            traceback.print_exc()
            summaries.append({
                "config": config_name, "label": config["label"],
                "description": config.get("description", ""), "error": str(exc),
            })
    return summaries


def _merge_existing_summary(new_df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    """Replace rerun configurations while preserving completed configurations."""
    summary_path = os.path.join(out_dir, "summary.csv")
    if not os.path.isfile(summary_path):
        return new_df
    existing = pd.read_csv(summary_path)
    if existing.empty or "config" not in existing.columns:
        return new_df
    rerun = set(new_df.get("config", pd.Series(dtype=str)).dropna().astype(str))
    retained = existing[~existing["config"].astype(str).isin(rerun)]
    merged = pd.concat([retained, new_df], ignore_index=True, sort=False)
    print(
        f"  Resume merge: retained {len(retained)} existing result(s), "
        f"updated {len(new_df)} result(s)."
    )
    return merged


def _validate_resume_fold(
    manifest_path: str,
    split_paths: Dict[str, List[str]],
    args: argparse.Namespace,
    baseline_configs: List[str],
) -> None:
    """Reject resumed CV runs whose saved evaluation contract is incompatible."""
    if not os.path.isfile(manifest_path):
        raise RuntimeError(f"Resume fold is missing its split manifest: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        saved = json.load(handle)
    if int(saved.get("n_folds", -1)) != int(args.cv_folds):
        raise RuntimeError("Resume directory was created with a different --cv_folds value.")
    if int(saved.get("seed", -1)) != int(args.seed):
        raise RuntimeError("Resume directory was created with a different --seed value.")
    def _partition(paths) -> set:
        return {os.path.normcase(os.path.normpath(str(path))) for path in paths}

    partition_names = (
        "train_normal", "val_normal", "test_normal",
        "train_fault", "test_fault",
    )
    for key in partition_names:
        saved_partition = _partition(saved.get(key, []))
        current_partition = _partition(split_paths.get(key, []))
        if saved_partition != current_partition:
            raise RuntimeError(
                f"Resume split mismatch for {key}: saved={len(saved_partition)}, "
                f"current={len(current_partition)}. Start a new output directory; "
                "results from different evaluation contracts cannot be merged."
            )

    normal_sets = [_partition(saved.get(key, [])) for key in partition_names[:3]]
    if any(
        normal_sets[i] & normal_sets[j]
        for i in range(len(normal_sets))
        for j in range(i + 1, len(normal_sets))
    ):
        raise RuntimeError(
            "Resume manifest has overlapping normal train/validation/test files. "
            "Start a new output directory with the corrected split logic."
        )
    if _partition(saved.get("train_fault", [])) & _partition(saved.get("test_fault", [])):
        raise RuntimeError("Resume manifest has overlapping fault train/test files.")


def _reload_experiment_scores(out_dir: str, df: pd.DataFrame) -> None:
    """Reload saved score artifacts so resumed plots include old and new methods."""
    _EXPERIMENT_SCORES.clear()
    for _, row in df.iterrows():
        config_name = str(row.get("config", ""))
        label = str(row.get("label", config_name))
        path = os.path.join(out_dir, config_name, "analysis_scores.npz")
        if not config_name or not os.path.isfile(path):
            continue
        with np.load(path, allow_pickle=True) as artifact:
            files = set(artifact.files)

            def _array(name: str, dtype=float) -> np.ndarray:
                if name not in files:
                    return np.array([], dtype=dtype)
                return np.asarray(artifact[name], dtype=dtype)

            fault_scores = _array("test_fault_scores")
            fault_times = _array("test_fault_times")
            fault_offsets = _array("test_fault_offsets", np.int64)
            fault_names = _array("test_fault_names", str)
            fault_curves = []
            for index in range(max(0, len(fault_offsets) - 1)):
                start, end = int(fault_offsets[index]), int(fault_offsets[index + 1])
                fault_curves.append({
                    "name": str(fault_names[index]) if index < len(fault_names) else f"fault_{index}",
                    "times": fault_times[start:end],
                    "scores": fault_scores[start:end],
                    "threshold": float(_array("threshold")[0]),
                })
            early_names = _array("early_file_names", str)
            early_times = _array("early_times_s")
            _EXPERIMENT_SCORES[label] = {
                "scores_normal": _array("scores_normal"),
                "scores_fault": _array("scores_fault"),
                "y_true": _array("y_true", np.int8),
                "scores_all": _array("scores_all"),
                "threshold": float(_array("threshold")[0]),
                "feature_names": list(_array("feature_names", str)),
                "feature_delta": _array("feature_delta"),
                "early_by_file": {
                    str(name): float(value)
                    for name, value in zip(early_names, early_times)
                },
                "fault_curves": fault_curves,
            }


def _save_suite_outputs(summaries: List[Dict], out_dir: str) -> pd.DataFrame:
    """Save one fold and its figures."""
    if not summaries:
        return pd.DataFrame()
    df = _merge_existing_summary(pd.DataFrame(summaries), out_dir)
    df.to_csv(os.path.join(out_dir, "summary.csv"), index=False, encoding="utf-8-sig")
    _reload_experiment_scores(out_dir, df)
    _write_full_model_audit(df, out_dir)
    _write_baseline_comparison_audit(df, out_dir)
    _plot_ablation_comparison(df, out_dir)
    _plot_score_distributions(out_dir)
    _plot_combined_roc(out_dir)
    _plot_recon_error_comparison(df, out_dir)
    _plot_early_time_comparison(df, out_dir)
    _plot_metric_drop_from_full(df, out_dir)
    _plot_precision_recall(out_dir)
    _plot_early_time_paired(df, out_dir)
    _plot_representative_fault_scores(out_dir)
    _plot_feature_delta_heatmap(out_dir)
    artifact_entries = []
    for _, summary in df.iterrows():
        config_name = summary.get("config")
        if not config_name:
            continue
        manifest_path = os.path.join(out_dir, str(config_name), "artifacts_manifest.json")
        if os.path.isfile(manifest_path):
            artifact_entries.append(os.path.relpath(manifest_path, out_dir))
    with open(os.path.join(out_dir, "artifacts_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "format_version": 1,
            "models": artifact_entries,
        }, handle, ensure_ascii=False, indent=2)
    return df


def _write_cv_aggregate(all_folds: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    """Write detailed and mean/std cross-validation summaries."""
    all_folds.to_csv(
        os.path.join(out_dir, "all_folds_summary.csv"), index=False, encoding="utf-8-sig",
    )
    group_cols = [c for c in ("config", "label", "description", "method") if c in all_folds.columns]
    numeric_cols = [
        c for c in all_folds.select_dtypes(include=[np.number]).columns if c != "fold"
    ]
    means = all_folds.groupby(group_cols, dropna=False)[numeric_cols].mean().reset_index()
    stds = all_folds.groupby(group_cols, dropna=False)[numeric_cols].std(ddof=1).reset_index()
    stds = stds.rename(columns={column: f"{column}_std" for column in numeric_cols})
    aggregate = means.merge(stds, on=group_cols, how="left")
    aggregate.insert(len(group_cols), "folds_completed", all_folds["fold"].nunique())
    aggregate.to_csv(os.path.join(out_dir, "cv_summary.csv"), index=False, encoding="utf-8-sig")
    aggregate.to_csv(os.path.join(out_dir, "summary.csv"), index=False, encoding="utf-8-sig")
    _write_full_model_audit(aggregate, out_dir)
    _write_baseline_comparison_audit(aggregate, out_dir)
    _plot_ablation_comparison(aggregate, out_dir)
    _plot_metric_drop_from_full(aggregate, out_dir)
    return aggregate


def main():
    parser = argparse.ArgumentParser(description="MC-AE 消融实验")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--z_dim", type=int, default=24)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="MCAE training epoch limit, aligned with main.py (default: 100).",
    )
    parser.add_argument("--dyad_epochs", type=int, default=10,
                        help="DyAD training epochs (official five-fold configuration: 10).")
    parser.add_argument("--dyad_seq_len", type=int, default=128,
                        help="DyAD charging-snippet length (paper: 128 timestamps).")
    parser.add_argument("--dyad_stride", type=int, default=128,
                        help="DyAD snippet stride (default: non-overlapping snippets).")
    parser.add_argument("--pt_epochs", type=int, default=200,
                        help="P-T CNN/ANN training epochs (author code: 200).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Shared random seed reset before every model ablation (default: 42).")
    parser.add_argument("--cv_folds", type=int, default=4,
                        help="Whole-file grouped cross-validation folds; use 1 for a single split.")
    parser.add_argument("--max_normal_files", type=int, default=None,
                        help="Smoke-test only: deterministically limit normal files; default uses all.")
    parser.add_argument("--max_fault_files", type=int, default=None,
                        help="Smoke-test only: deterministically limit fault files; default uses all.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--noise_scale", type=float, default=0.01)
    parser.add_argument("--input_noise_std", type=float, default=0.0)
    parser.add_argument("--ecm_100hz_weight", type=float, default=0.3)
    parser.add_argument("--physics_warmup_epochs", type=int, default=10)
    parser.add_argument("--max_physics_fraction", type=float, default=0.10)
    parser.add_argument("--ecm_absolute_voltage_weight", type=float, default=1.0)
    parser.add_argument("--ecm_ocv_regularization_weight", type=float, default=0.01)
    parser.add_argument(
        "--ecm_ocv_update_mode", type=str, default="rest_only",
        choices=["global", "rest_only", "frozen"],
    )
    parser.add_argument("--ecm_ocv_rest_loss_weight", type=float, default=1.0)
    parser.add_argument("--ecm_ocv_rest_min_steps", type=int, default=30)
    parser.add_argument(
        "--initialize_ocv_soc_temperature",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--ecm_ocv_init_rest_current", type=float, default=0.1)
    parser.add_argument("--ecm_rest_current_floor", type=float, default=0.5)
    parser.add_argument("--ecm_checkpoint_weight", type=float, default=0.25)
    parser.add_argument("--ecm_learning_rate_multiplier", type=float, default=2.0)
    parser.add_argument("--ocv_learning_rate_multiplier", type=float, default=10.0)
    parser.add_argument("--ecm_refine_epochs", type=int, default=0)
    parser.add_argument("--ecm_refine_lr", type=float, default=2e-4)
    parser.add_argument(
        "--ecm_refine_continuous", action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--ecm_refine_chunk_size", type=int, default=512)
    parser.add_argument("--ecm_refine_param_smooth_tau_s", type=float, default=30.0)
    parser.add_argument("--ecm_refine_dv_weight", type=float, default=0.2)
    parser.add_argument("--ecm_refine_huber_delta_v", type=float, default=0.05)
    parser.add_argument("--ecm_refine_max_impedance_fraction", type=float, default=0.5)
    parser.add_argument("--ecm_refine_mse_weight", type=float, default=0.25)
    parser.add_argument(
        "--ecm_refine_ocv_update_mode", type=str, default="rest_only",
        choices=["global", "rest_only", "frozen"],
    )
    parser.add_argument(
        "--ecm_refine_use_fault_calibration", action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--enable_ecm_temperature", action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--full_phys_weight", type=float, default=None,
        help=(
            "Override Full Model's persistent post-normalization physics-loss "
            "multiplier. Intended for validation-only weight selection."
        ),
    )
    parser.add_argument("--k", type=float, default=0.0025)
    parser.add_argument("--x0_steps", type=float, default=500.0)
    parser.add_argument("--anneal0", type=float, default=0.2)
    parser.add_argument("--p", type=float, default=0.1)
    parser.add_argument("--fault_val_ratio", type=float, default=0.2,
                        help="Whole fault experiments reserved for supervised P-T training.")
    parser.add_argument("--disable_early_stop", action="store_true")
    parser.add_argument("--early_stop_patience", type=int, default=10)
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    parser.add_argument("--out_dir", type=str, default="ablation_results")
    parser.add_argument(
        "--resume_dir", type=str, default=None,
        help=(
            "Existing result directory to update in place. Only --configs methods are "
            "rerun; existing summaries/artifacts are retained and all plots are rebuilt."
        ),
    )
    parser.add_argument(
        "--allow_legacy_fault_cv_resume", action="store_true",
        help=(
            "Deprecated: mixed fault-evaluation contracts are no longer allowed."
        ),
    )
    parser.add_argument("--strict_causal_preprocess", action="store_true")
    parser.add_argument("--noncausal_despike", action="store_true")
    parser.add_argument("--noncausal_score_smoothing", action="store_true")
    parser.add_argument("--fault_onset_csv", type=str, default=None)
    parser.add_argument("--score_mode", type=str, default="level",
                        choices=["level", "window_delta_vp", "window_delta_all"],
                        help="异常评分模式（与 main.py 对齐）")
    parser.add_argument("--score_baseline_key", type=str, default="p95",
                        choices=["median", "p95"],
                        help="评分基线分母：median 或 p95")
    parser.add_argument("--adaptive_baseline_seconds", type=float, default=0.0)
    parser.add_argument("--adaptive_baseline_max_multiplier", type=float, default=3.0)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--tau_normal_val_quantile", type=float, default=0.999)
    parser.add_argument(
        "--recalibrate_quantile", type=float, default=None,
        help=(
            "No-retraining validation-normal threshold quantile using the same "
            "train-floor plus validation-quantile rule as main.py."
        ),
    )
    parser.add_argument("--tau_train_sigma", type=float, default=3.0)
    parser.add_argument("--min_consecutive_exceedance", type=int, default=5,
                        help="连续超阈值窗口数（与 main.py 对齐，默认 5）")
    parser.add_argument("--normal_split_mode", type=str, default="temporal",
                        choices=["temporal", "mixed_temp", "custom_5deg_stratified",
                                 "custom_5deg_aging", "file"],
                        help="正常数据划分模式（与 main.py 对齐）")
    parser.add_argument("--tau_safety_multiplier", type=float, default=1.0,
                        help="阈值安全乘数（与 main.py 对齐）")
    parser.add_argument("--configs", type=str, default="all",
                        help="逗号分隔的消融配置名，或 'all' 运行全部（含基线）。"
                             "可选: full_model,no_physics,no_impedance,no_force,"
                             "isolation_forest,pca_recon,lstm_ae,tranad,"
                             "dyad_adapted,pt_ensemble")
    parser.add_argument("--skip_baselines", action="store_true",
                        help="跳过基线对比算法（仅运行模型消融）")
    parser.add_argument(
        "--replot_only", action="store_true",
        help="Recalibrate saved scores and rebuild core plots without training.",
    )
    args = parser.parse_args()

    if args.allow_legacy_fault_cv_resume:
        parser.error(
            "--allow_legacy_fault_cv_resume is disabled because mixing all-fault and "
            "grouped fault-test results invalidates cross-method comparisons."
        )

    if args.physics_warmup_epochs < 0:
        parser.error("--physics_warmup_epochs must be non-negative")
    if not 0.0 <= args.max_physics_fraction <= 1.0:
        parser.error("--max_physics_fraction must be in [0, 1]")
    if args.ecm_ocv_rest_min_steps < 1:
        parser.error("--ecm_ocv_rest_min_steps must be at least 1")
    if args.ecm_refine_epochs < 0:
        parser.error("--ecm_refine_epochs must be non-negative")
    if args.ecm_refine_lr < 0.0:
        parser.error("--ecm_refine_lr must be non-negative")
    if args.ecm_refine_chunk_size < 1:
        parser.error("--ecm_refine_chunk_size must be at least 1")
    if args.ecm_refine_param_smooth_tau_s < 0.0:
        parser.error("--ecm_refine_param_smooth_tau_s must be non-negative")
    if args.ecm_refine_dv_weight < 0.0:
        parser.error("--ecm_refine_dv_weight must be non-negative")
    if args.ecm_refine_huber_delta_v <= 0.0:
        parser.error("--ecm_refine_huber_delta_v must be positive")
    if args.ecm_refine_max_impedance_fraction < 0.0:
        parser.error("--ecm_refine_max_impedance_fraction must be non-negative")
    if args.ecm_refine_mse_weight < 0.0:
        parser.error("--ecm_refine_mse_weight must be non-negative")
    for name in (
        "ecm_absolute_voltage_weight", "ecm_ocv_regularization_weight",
        "ecm_ocv_rest_loss_weight", "ecm_rest_current_floor",
        "ecm_checkpoint_weight", "ecm_learning_rate_multiplier",
        "ocv_learning_rate_multiplier",
    ):
        if getattr(args, name) < 0.0:
            parser.error(f"--{name} must be non-negative")
    if args.full_phys_weight is not None and args.full_phys_weight < 0.0:
        parser.error("--full_phys_weight must be non-negative")
    if args.recalibrate_quantile is not None and not 0.0 < args.recalibrate_quantile <= 1.0:
        parser.error("--recalibrate_quantile must be in (0, 1]")
    if args.cv_folds < 1:
        parser.error("--cv_folds must be at least 1")

    # 输出目录
    if args.resume_dir:
        out_base = os.path.abspath(args.resume_dir)
        if not os.path.isdir(out_base):
            parser.error(f"--resume_dir does not exist: {out_base}")
    else:
        timestamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
        out_base = f"{args.out_dir}_{timestamp}"
        os.makedirs(out_base, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.root = _resolve_data_root(args.root)
    print(f"Device: {device}")
    print(f"Output base: {out_base}")
    print(f"Data root: {args.root}")

    if args.replot_only:
        if not args.resume_dir:
            parser.error("--replot_only requires --resume_dir")
        _plot_core_metrics(
            out_base,
            recalibration_quantile=args.recalibrate_quantile,
            operational_min_consecutive=args.min_consecutive_exceedance,
            fault_onset_map=_read_fault_onset_map(args.fault_onset_csv),
        )
        return

    # 确定要运行的配置
    if args.configs == "all":
        model_configs = list(ABLATION_CONFIGS.keys())
        baseline_configs = [] if args.skip_baselines else list(BASELINE_CONFIGS.keys())
    else:
        requested = [c.strip() for c in args.configs.split(",")]
        model_configs = [c for c in requested if c in ABLATION_CONFIGS]
        baseline_configs = [c for c in requested if c in BASELINE_CONFIGS]

    all_summaries = []
    preprocessed_data = _build_preprocessed_data_cache(args.root, args)

    if args.cv_folds > 1:
        normal_data = list(preprocessed_data["normal"])
        all_fault_data = list(preprocessed_data["test_fault"]) + list(preprocessed_data["val_fault"])
        folds = _make_grouped_cv_folds(
            normal_data, all_fault_data, n_splits=args.cv_folds, seed=args.seed,
        )
        fault_by_key = {_file_key(file_data): file_data for file_data in all_fault_data}
        fold_frames: List[pd.DataFrame] = []

        for fold_number, split_paths in enumerate(folds, start=1):
            fold_dir = os.path.join(out_base, f"fold_{fold_number}")
            os.makedirs(fold_dir, exist_ok=True)
            selected_faults = [fault_by_key[key] for key in split_paths["test_fault"]]
            selected_train_faults = [fault_by_key[key] for key in split_paths["train_fault"]]
            fold_cache: Dict[str, object] = {
                "normal": normal_data,
                "test_fault": selected_faults,
                "val_fault": (
                    selected_train_faults
                    if args.ecm_refine_use_fault_calibration else []
                ),
                "normal_paths": preprocessed_data["normal_paths"],
                "fault_paths": split_paths["test_fault"],
            }
            args._cv_split_paths = split_paths
            manifest = {
                "fold": fold_number,
                "n_folds": args.cv_folds,
                "seed": args.seed,
                "epochs": args.epochs,
                "split_unit": "whole_file",
                "fault_test_policy": "shared grouped experiment-level holdout",
                "fault_training_policy": (
                    "frozen_anomaly_ecm_branch_and_pt_ensemble"
                    if args.ecm_refine_use_fault_calibration else "pt_ensemble_only"
                ),
                "unsupervised_fault_training_files": (
                    len(selected_train_faults)
                    if args.ecm_refine_use_fault_calibration else 0
                ),
                "pt_ensemble_fault_training_files": len(selected_train_faults),
                **split_paths,
            }
            manifest_path = os.path.join(fold_dir, "split_manifest.json")
            if args.resume_dir:
                _validate_resume_fold(
                    manifest_path, split_paths, args, baseline_configs,
                )
            else:
                with open(manifest_path, "w", encoding="utf-8") as handle:
                    json.dump(manifest, handle, ensure_ascii=False, indent=2)

            print(f"\n{'#' * 68}")
            print(f"  GROUPED CV FOLD {fold_number}/{args.cv_folds}")
            print(
                f"  Normal files - train: {len(split_paths['train_normal'])}, "
                f"val: {len(split_paths['val_normal'])}, test: {len(split_paths['test_normal'])}"
            )
            print(
                f"  Fault files - train: {len(selected_train_faults)}, "
                f"test: {len(selected_faults)}"
            )
            print(f"{'#' * 68}")

            _EXPERIMENT_SCORES.clear()
            fold_summaries = _run_selected_configs(
                model_configs, baseline_configs, args.root, args, device, fold_dir, fold_cache,
            )
            fold_df = _save_suite_outputs(fold_summaries, fold_dir)
            if not fold_df.empty:
                fold_df.insert(0, "fold", fold_number)
                fold_frames.append(fold_df)

        if hasattr(args, "_cv_split_paths"):
            delattr(args, "_cv_split_paths")
        if not fold_frames:
            raise RuntimeError("All cross-validation folds failed before producing summaries")
        detailed = pd.concat(fold_frames, ignore_index=True, sort=False)
        aggregate = _write_cv_aggregate(detailed, out_base)
        if args.resume_dir and args.allow_legacy_fault_cv_resume:
            with open(
                os.path.join(out_base, "legacy_fault_cv_resume_contract.json"),
                "w", encoding="utf-8",
            ) as handle:
                json.dump({
                    "legacy_existing_methods": (
                        "saved metrics retained; all fault experiments were evaluated "
                        "in every fold"
                    ),
                    "appended_dyad": (
                        "normal-only training; evaluated on each current fold's held-out "
                        "fault experiments"
                    ),
                    "appended_pt_ensemble": (
                        "supervised training on six fault experiments and evaluation on "
                        "two disjoint held-out fault experiments per fold"
                    ),
                    "warning": (
                        "Existing and appended methods use different fault-evaluation "
                        "contracts; compare aggregate metrics with this limitation stated."
                    ),
                }, handle, ensure_ascii=False, indent=2)
        _plot_core_metrics(
            out_base,
            recalibration_quantile=args.recalibrate_quantile,
            operational_min_consecutive=args.min_consecutive_exceedance,
            fault_onset_map=_read_fault_onset_map(args.fault_onset_csv),
        )
        fold_artifact_manifests = [
            os.path.relpath(
                os.path.join(out_base, f"fold_{fold_number}", "artifacts_manifest.json"),
                out_base,
            )
            for fold_number in range(1, args.cv_folds + 1)
            if os.path.isfile(
                os.path.join(out_base, f"fold_{fold_number}", "artifacts_manifest.json")
            )
        ]
        with open(os.path.join(out_base, "artifacts_manifest.json"), "w", encoding="utf-8") as handle:
            json.dump({
                "format_version": 1,
                "cv_folds": int(args.cv_folds),
                "folds": fold_artifact_manifests,
            }, handle, ensure_ascii=False, indent=2)
        print(f"\nGrouped {args.cv_folds}-fold cross-validation complete.")
        print(f"Detailed results: {os.path.join(out_base, 'all_folds_summary.csv')}")
        print(f"Mean/std results: {os.path.join(out_base, 'cv_summary.csv')}")
        key_cols = [c for c in ("label", "test_AUC", "test_PRAUC", "test_F1") if c in aggregate.columns]
        if key_cols:
            print(aggregate[key_cols].to_string(index=False))
        return

    # ---- 运行模型消融实验 ----
    for config_name in model_configs:
        config = ABLATION_CONFIGS[config_name]
        try:
            summary = run_single_experiment(
                config_name=config_name, config=config,
                root=args.root, args=args, device=device, out_base=out_base,
                preprocessed_data=preprocessed_data,
            )
            all_summaries.append(summary)
        except Exception as e:
            print(f"\n  *** ERROR in {config_name}: {e} ***")
            import traceback
            traceback.print_exc()
            all_summaries.append({
                "config": config_name, "label": config["label"],
                "description": config.get("description", ""), "error": str(e),
            })

    # ---- 运行基线对比实验 ----
    for config_name in baseline_configs:
        config = BASELINE_CONFIGS[config_name]
        try:
            summary = run_baseline_experiment(
                config_name=config_name, config=config,
                root=args.root, args=args, out_base=out_base,
                preprocessed_data=preprocessed_data,
            )
            all_summaries.append(summary)
        except Exception as e:
            print(f"\n  *** ERROR in baseline {config_name}: {e} ***")
            import traceback
            traceback.print_exc()
            all_summaries.append({
                "config": config_name, "label": config["label"],
                "description": config.get("description", ""), "error": str(e),
            })

    # ---- 生成汇总表 ----
    if all_summaries:
        df = _merge_existing_summary(pd.DataFrame(all_summaries), out_base)
        csv_path = os.path.join(out_base, "summary.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        _reload_experiment_scores(out_base, df)
        _write_full_model_audit(df, out_base)
        _write_baseline_comparison_audit(df, out_base)
        print(f"\n{'='*60}")
        print(f"  Ablation summary saved to: {csv_path}")
        print(f"{'='*60}")

        # 打印关键指标对比表
        key_cols = ["label", "test_AUC", "test_PRAUC", "test_F1", "test_Precision", "test_Recall",
                    "test_FPR_windows", "test_FPR_files", "test_File_Recall",
                    "test_MeanEarlyTime_s", "test_MeanLatencyAfterOnset_s",
                    "Normal_Score_Var", "Normal_Max_Spike"]
        available_cols = [c for c in key_cols if c in df.columns]
        if available_cols:
            print("\n  Key Metrics Comparison:")
            print(df[available_cols].to_string(index=False))

        # ---- 生成对比图 ----
        _plot_ablation_comparison(df, out_base)
        _plot_score_distributions(out_base)
        _plot_combined_roc(out_base)
        _plot_recon_error_comparison(df, out_base)
        _plot_early_time_comparison(df, out_base)
        _plot_metric_drop_from_full(df, out_base)
        _plot_precision_recall(out_base)
        _plot_early_time_paired(df, out_base)
        _plot_representative_fault_scores(out_base)
        _plot_feature_delta_heatmap(out_base)
        artifact_entries = []
        for _, summary in df.iterrows():
            config_name = summary.get("config")
            if not config_name:
                continue
            manifest_path = os.path.join(out_base, str(config_name), "artifacts_manifest.json")
            if os.path.isfile(manifest_path):
                artifact_entries.append(os.path.relpath(manifest_path, out_base))
        with open(os.path.join(out_base, "artifacts_manifest.json"), "w", encoding="utf-8") as handle:
            json.dump({
                "format_version": 1,
                "models": artifact_entries,
            }, handle, ensure_ascii=False, indent=2)

    print(f"\nAll ablation experiments done. Results in: {out_base}")


# ---- 对比柱状图 ----

def _plot_ablation_comparison(df, out_base: str) -> None:
    """生成消融实验关键指标对比柱状图（Nature-style）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 指标列表（按优先级排序）
    metric_specs = [
        ("test_AUC", "AUC", "AUC"),
        ("test_PRAUC", "PR-AUC", "PR-AUC"),
        ("test_F1", "F1 Score", "F1"),
        ("test_Precision", "Precision", "Precision"),
        ("test_Recall", "Recall", "Recall"),
        ("test_FPR_windows", "Window FPR", "FPR"),
        ("Normal_Score_Var", "Normal Score Var", "Var"),
        ("Normal_Max_Spike", "Normal Max Spike", "Spike")
    ]

    available = [(col, title, key) for col, title, key in metric_specs if col in df.columns]
    if not available:
        return

    n_metrics = len(available)
    fig, axes = plt.subplots(1, n_metrics, figsize=(3.5 * n_metrics, 4.5), squeeze=False)
    axes = axes[0]

    labels = df["label"].tolist()
    
    # Nature 风格渐变 Teal/Cyan 配色
    base_colors = ["#d0ecef", "#a3dedb", "#62c7c2", "#3aaba6", "#218984", "#106662"]
    colors = base_colors[:len(labels)] if len(labels) <= len(base_colors) else (base_colors * (len(labels)//len(base_colors) + 1))[:len(labels)]

    for ax, (col, title, key) in zip(axes, available):
        values = df[col].tolist()
        # 处理 NaN
        clean_labels = []
        clean_values = []
        clean_colors = []
        for lb, v, c in zip(labels, values, colors):
            if not (isinstance(v, float) and np.isnan(v)):
                clean_labels.append(lb)
                clean_values.append(v)
                clean_colors.append(c)

        if not clean_values:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=12, fontweight="bold")
            continue

        # 设置更宽的柱子和更粗的深色描边
        edge_color = "#186161"
        bars = ax.bar(range(len(clean_values)), clean_values, color=clean_colors, 
                      edgecolor=edge_color, linewidth=1.5, width=0.6, alpha=0.9)
        
        ax.set_xticks(range(len(clean_values)))
        ax.set_xticklabels(clean_labels, rotation=35, ha="right", fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.tick_params(axis='y', labelsize=10, width=1.5)

        # 在柱顶标注数值
        for bar, v in zip(bars, clean_values):
            if isinstance(v, float):
                # 对特别大的方差做科学计数法或截断
                val_str = f"{v:.2e}" if v > 1000 else f"{v:.3f}"
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015 * max(clean_values),
                        val_str, ha="center", va="bottom", fontsize=9, fontweight="bold")

        # Nature Style: 只有粗左底边框，无右顶边框
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.5)
        ax.spines["bottom"].set_linewidth(1.5)

    plt.tight_layout()
    out_path = os.path.join(out_base, "comparison.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Comparison chart saved to: {out_path}")

def _plot_early_time_comparison(df, out_base: str) -> None:
    """绘制Nature风格带有Scatter抖动点的提前预警时间柱状图。"""
    if "test_early_times_list" not in df.columns:
        return
        
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    
    fig, ax = plt.subplots(figsize=(6, 5))
    
    labels = df["label"].tolist()
    # 采用要求的Nature teal的渐变配色
    base_colors = ["#d0ecef", "#a3dedb", "#62c7c2", "#3aaba6", "#218984", "#106662"]
    colors = base_colors[:len(labels)] if len(labels) <= len(base_colors) else (base_colors * (len(labels)//len(base_colors) + 1))[:len(labels)]
    edge_color = "#186161"
    
    x_positions = np.arange(len(labels))
    means = df["test_MeanEarlyTime_s"].tolist()
    lists = df["test_early_times_list"].tolist()
    
    clean_x = []
    clean_labels = []
    clean_means = []
    clean_colors = []
    clean_lists = []
    
    for i, (lb, mean_val, l, c) in enumerate(zip(labels, means, lists, colors)):
        if isinstance(l, list) and len(l) > 0 and not np.isnan(mean_val):
            clean_x.append(x_positions[i])
            clean_labels.append(lb)
            clean_means.append(mean_val)
            clean_colors.append(c)
            clean_lists.append(l)

    if not clean_x:
        return
        
    # 主柱状图
    bars = ax.bar(clean_x, clean_means, color=clean_colors, 
                  edgecolor=edge_color, linewidth=1.5, width=0.6, alpha=0.9, zorder=1)
    
    # 标注点 jitter
    np.random.seed(42)
    for i, l in enumerate(clean_lists):
        x = clean_x[i]
        color = clean_colors[i]
        # 添加轻微的抖动效果 (Jitter)
        jitter = x + np.random.uniform(-0.15, 0.15, size=len(l))
        # 画点 - 空心或半透明边缘加深
        ax.scatter(jitter, l, color=color, edgecolor=edge_color, 
                   s=40, linewidths=1.2, alpha=0.8, zorder=2)
                   
    ax.set_xticks(clean_x)
    ax.set_xticklabels(clean_labels, rotation=30, ha="right", fontsize=11, fontweight="bold")
    ax.set_ylabel("Early Warning Time (s)", fontsize=12, fontweight="bold")
    ax.set_title("Mean Early Warning Time Comparison", fontsize=13, fontweight="bold")
    ax.tick_params(axis='both', labelsize=11, width=1.5)
    
    # 加粗左底边框，无右顶边框
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)
    
    plt.tight_layout()
    out_path = os.path.join(out_base, "early_time_comparison.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Early Time chart saved to: {out_path}")


# ---- 对比图：异常分数分布（小提琴 + 散点图） ----

def _plot_score_distributions(out_base: str) -> None:
    """绘制各变体的正常/故障异常分数分布（半小提琴 + jitter 散点）。

    参考 RMSE 分布图风格：每个变体左右两侧分别显示 Normal (蓝绿) 和 Fault (红橙) 分布。
    """
    if not _EXPERIMENT_SCORES:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(_EXPERIMENT_SCORES.keys())
    valid_labels = []
    normal_data = []
    fault_data = []
    for lb in labels:
        d = _EXPERIMENT_SCORES[lb]
        sn = np.array(d.get("scores_normal", []))
        sf = np.array(d.get("scores_fault", []))
        if len(sn) > 0 or len(sf) > 0:
            normal_data.append(sn)
            fault_data.append(sf)
            valid_labels.append(lb)

    if not valid_labels:
        return

    n = len(valid_labels)
    fig, ax = plt.subplots(figsize=(max(8, n * 1.6), 5))

    colors_n = "#2E86AB"   # 蓝绿 — Normal
    colors_f = "#D64933"   # 红橙 — Fault

    for i, lb in enumerate(valid_labels):
        sn = normal_data[i]
        sf = fault_data[i]

        # 左侧 Normal (x = i - 0.22)
        if len(sn) > 1:
            vp_n = ax.violinplot(
                sn, positions=[i - 0.22], vert=True, showmeans=False,
                showmedians=True, showextrema=False, widths=0.38,
            )
            for body in vp_n["bodies"]:
                body.set_facecolor(colors_n)
                body.set_alpha(0.55)
                body.set_edgecolor("#1a5c78")
                body.set_linewidth(0.8)
            vp_n["cmedians"].set_color("#0d3344")
            vp_n["cmedians"].set_linewidth(1.8)
            # jitter scatter
            jitter_n = np.random.default_rng(42).uniform(-0.08, 0.08, len(sn))
            ax.scatter(np.full_like(sn, i - 0.22) + jitter_n, sn,
                       s=10, c=colors_n, alpha=0.45, edgecolors="none", zorder=3)

        # 右侧 Fault (x = i + 0.22)
        if len(sf) > 1:
            vp_f = ax.violinplot(
                sf, positions=[i + 0.22], vert=True, showmeans=False,
                showmedians=True, showextrema=False, widths=0.38,
            )
            for body in vp_f["bodies"]:
                body.set_facecolor(colors_f)
                body.set_alpha(0.55)
                body.set_edgecolor("#8b2211")
                body.set_linewidth(0.8)
            vp_f["cmedians"].set_color("#5c0f00")
            vp_f["cmedians"].set_linewidth(1.8)
            # jitter scatter
            jitter_f = np.random.default_rng(42).uniform(-0.08, 0.08, len(sf))
            ax.scatter(np.full_like(sf, i + 0.22) + jitter_f, sf,
                       s=10, c=colors_f, alpha=0.45, edgecolors="none", zorder=3)

        # 均值 ± std 参考线
        if len(sn) > 0:
            mn_sn = np.mean(sn)
            std_sn = np.std(sn)
            ax.hlines(mn_sn, i - 0.42, i - 0.02, colors="#0d3344", linewidths=1.5, zorder=4)
            ax.hlines(mn_sn + std_sn, i - 0.42, i - 0.02, colors="#0d3344",
                      linewidths=0.8, linestyles="dashed", alpha=0.5, zorder=4)
            ax.hlines(mn_sn - std_sn, i - 0.42, i - 0.02, colors="#0d3344",
                      linewidths=0.8, linestyles="dashed", alpha=0.5, zorder=4)

    # 自定义图例
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=colors_n, markersize=8, label="Normal"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=colors_f, markersize=8, label="Fault"),
        Line2D([0], [0], color="#0d3344", linewidth=1.5, label="Mean"),
        Line2D([0], [0], color="#0d3344", linewidth=0.8, linestyle="dashed", alpha=0.5, label="Mean ± Std"),
    ]

    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(valid_labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Anomaly Score", fontsize=12)
    ax.legend(handles=legend_elements, loc="upper left", fontsize=8, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out_path = os.path.join(out_base, "score_distributions.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Score distribution chart saved to: {out_path}")


# ---- 对比图：组合 ROC 曲线（参考 visualization.py 风格） ----

# 颜色方案（与 visualization.py 一致，本文方法用红色高亮）
_ROC_COLORS = [
    "#E74C3C", "#2ECC71", "#3498DB", "#F39C12", "#9B59B6",
    "#1ABC9C", "#E67E22", "#34495E", "#7F8C8D", "#C0392B",
]


def _plot_combined_roc(out_base: str) -> None:
    """绘制所有变体的 ROC 曲线叠加图（参考 plot_roc_comparison_with_ci 风格）。

    特点：
    - 统一 FPR 网格插值后计算均值曲线
    - 本文方法 (Full Model) 用红色高亮
    - 图例无框，放右下角
    - 无标题
    """
    if not _EXPERIMENT_SCORES:
        return

    try:
        from sklearn.metrics import roc_curve, auc
    except Exception:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    # 统一坐标轴样式（四轴全显示）
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
    ax.tick_params(direction="out", length=4, width=1)

    mean_fpr = np.linspace(0, 1, 200)
    legend_handles = []

    for idx, (label, data) in enumerate(_EXPERIMENT_SCORES.items()):
        y_true = data.get("y_true", np.array([]))
        scores = data.get("scores_all", np.array([]))
        if len(y_true) == 0 or len(np.unique(y_true)) < 2:
            continue

        # 本文方法用红色，其他用调色板
        if "Full" in label or idx == 0:
            color = _ROC_COLORS[0]
        else:
            color = _ROC_COLORS[(idx % (len(_ROC_COLORS) - 1)) + 1]

        try:
            fpr, tpr, _ = roc_curve(y_true, scores)
            tpr_interp = np.interp(mean_fpr, fpr, tpr)
            tpr_interp[0] = 0.0
            roc_auc = auc(fpr, tpr)
        except Exception:
            continue

        line, = ax.plot(mean_fpr, tpr_interp, color=color, linewidth=2.0,
                        label=f"{label} (AUC={roc_auc:.3f})")
        legend_handles.append(line)

    # 对角线
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.5, label="Random (AUC=0.5)")

    ax.set_xlim([-0.05, 1.05])
    ax.set_ylim([-0.05, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=15)
    ax.set_ylabel("True Positive Rate", fontsize=15)
    ax.tick_params(axis="both", labelsize=13)

    ax.legend(loc="lower right", fontsize=10, frameon=False)
    plt.tight_layout()
    out_path = os.path.join(out_base, "combined_roc.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Combined ROC chart saved to: {out_path}")


# ---- 对比图：重构误差均值对比（分组柱状图） ----

def _plot_metric_drop_from_full(df, out_base: str) -> None:
    """Plot performance loss relative to Full Model."""
    if "label" not in df.columns:
        return
    metrics = [
        ("test_AUC", "AUC drop", False),
        ("test_F1", "F1 drop", False),
        ("test_Recall", "Recall drop", False),
        ("test_MeanEarlyTime_s", "Early-time drop", False),
        ("test_FPR_files", "FPR increase", True),
    ]
    full_rows = df[df["label"].astype(str).str.contains("Full Model", case=False, na=False)]
    if full_rows.empty:
        return
    full = full_rows.iloc[0]
    rows = df[df["label"] != full["label"]].copy()
    if rows.empty:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    available = [(c, name, higher_bad) for c, name, higher_bad in metrics if c in df.columns and c in full]
    if not available:
        return
    fig, axes = plt.subplots(1, len(available), figsize=(3.2 * len(available), 4.3), squeeze=False)
    axes = axes[0]
    palette = ["#a3dedb", "#62c7c2", "#3aaba6", "#218984", "#106662", "#d0ecef"]

    for ax, (col, title, higher_bad) in zip(axes, available):
        base = full[col]
        vals, labels = [], []
        for _, r in rows.iterrows():
            v = r.get(col, np.nan)
            if pd.isna(v) or pd.isna(base):
                continue
            delta = float(v - base) if higher_bad else float(base - v)
            vals.append(delta)
            labels.append(str(r["label"]))
        if not vals:
            ax.axis("off")
            continue
        colors = [palette[i % len(palette)] if v >= 0 else "#E74C3C" for i, v in enumerate(vals)]
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.barh(np.arange(len(vals)), vals, color=colors, edgecolor="#186161", linewidth=0.8)
        ax.set_yticks(np.arange(len(vals)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)
    plt.tight_layout()
    out_path = os.path.join(out_base, "metric_drop_from_full.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Metric drop chart saved to: {out_path}")


def _plot_precision_recall(out_base: str) -> None:
    """Overlay precision-recall curves for all variants."""
    if not _EXPERIMENT_SCORES:
        return
    try:
        from sklearn.metrics import average_precision_score, precision_recall_curve
    except Exception:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    plotted = False
    for idx, (label, data) in enumerate(_EXPERIMENT_SCORES.items()):
        y_true = np.asarray(data.get("y_true", []), dtype=int)
        scores = np.asarray(data.get("scores_all", []), dtype=float)
        mask = np.isfinite(scores)
        y_true, scores = y_true[mask], scores[mask]
        if len(y_true) == 0 or len(np.unique(y_true)) < 2:
            continue
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        color = _ROC_COLORS[0] if ("Full" in label or idx == 0) else _ROC_COLORS[(idx % (len(_ROC_COLORS) - 1)) + 1]
        lw = 2.4 if ("Full" in label or idx == 0) else 1.8
        ax.plot(recall, precision, color=color, linewidth=lw, label=f"{label} (AP={ap:.3f})")
        plotted = True
    if not plotted:
        plt.close()
        return
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=4, width=1)
    plt.tight_layout()
    out_path = os.path.join(out_base, "combined_pr.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Precision-recall chart saved to: {out_path}")


def _plot_early_time_paired(df, out_base: str) -> None:
    """Per-fault paired early warning time across variants."""
    data = {
        label: score_data.get("early_by_file", {})
        for label, score_data in _EXPERIMENT_SCORES.items()
        if score_data.get("early_by_file")
    }
    if len(data) < 2:
        return
    fault_names = sorted(set().union(*[set(v.keys()) for v in data.values()]))
    if not fault_names:
        return
    labels = list(data.keys())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.1), 5))
    x = np.arange(len(labels))
    for name in fault_names:
        y = np.asarray([data[lb].get(name, np.nan) for lb in labels], dtype=float)
        if np.sum(np.isfinite(y)) < 2:
            continue
        ax.plot(x, y, color="#9aa0a6", linewidth=0.8, alpha=0.45, zorder=1)
        ax.scatter(x, y, s=18, color="#5f6f73", alpha=0.6, zorder=2)
    means = [np.nanmean([data[lb].get(n, np.nan) for n in fault_names]) for lb in labels]
    ax.plot(x, means, color="#E74C3C", linewidth=2.5, marker="o", markersize=5, zorder=3, label="Mean")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Early Warning Time (s)", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=4, width=1)
    plt.tight_layout()
    out_path = os.path.join(out_base, "early_time_paired.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Paired early-time chart saved to: {out_path}")


def _plot_representative_fault_scores(out_base: str) -> None:
    """Representative fault time-series score trajectories."""
    curve_data = {
        label: data.get("fault_curves", [])
        for label, data in _EXPERIMENT_SCORES.items()
        if data.get("fault_curves")
    }
    if not curve_data:
        return
    file_counts: Dict[str, int] = {}
    for curves in curve_data.values():
        for c in curves:
            name = c.get("name", "")
            file_counts[name] = file_counts.get(name, 0) + 1
    candidates = [k for k, v in file_counts.items() if k and v >= 2]
    if not candidates:
        return
    selected = candidates[0]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    first_tau = None
    for idx, (label, curves) in enumerate(curve_data.items()):
        curve = next((c for c in curves if c.get("name") == selected), None)
        if curve is None:
            continue
        t = np.asarray(curve.get("times", []), dtype=float)
        s = np.asarray(curve.get("scores", []), dtype=float)
        if len(t) == 0 or len(s) == 0:
            continue
        if first_tau is None:
            first_tau = curve.get("threshold", None)
        color = _ROC_COLORS[0] if ("Full" in label or idx == 0) else _ROC_COLORS[(idx % (len(_ROC_COLORS) - 1)) + 1]
        ax.plot(t, s, color=color, linewidth=2.2 if idx == 0 else 1.6, label=label)
    if first_tau is not None and np.isfinite(first_tau):
        ax.axhline(float(first_tau), color="#333333", linestyle="--", linewidth=1.0, label="Threshold")
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Anomaly Score", fontsize=12)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=4, width=1)
    plt.tight_layout()
    out_path = os.path.join(out_base, "representative_fault_scores.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Representative fault score chart saved to: {out_path}")


def _plot_feature_delta_heatmap(out_base: str) -> None:
    """Heatmap of fault-normal per-feature anomaly contrast for model variants."""
    rows, labels, feature_names = [], [], None
    for label, data in _EXPERIMENT_SCORES.items():
        delta = np.asarray(data.get("feature_delta", []), dtype=float)
        names = data.get("feature_names", None)
        if delta.ndim == 1 and delta.size > 0 and names and len(names) == delta.size:
            if feature_names is None:
                feature_names = list(names)
            if list(names) != feature_names:
                continue
            rows.append(delta)
            labels.append(label)
    if not rows or feature_names is None:
        return
    mat = np.vstack(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(6.2, len(feature_names) * 1.2), max(3.6, len(labels) * 0.55)))
    vmax = np.nanpercentile(np.abs(mat), 95) if np.isfinite(mat).any() else 1.0
    vmax = max(float(vmax), 1e-6)
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(np.arange(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Fault - Normal feature score", fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    plt.tight_layout()
    out_path = os.path.join(out_base, "feature_delta_heatmap.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Feature delta heatmap saved to: {out_path}")


def _plot_recon_error_comparison(df, out_base: str) -> None:
    """绘制各变体的重构误差均值 ± 标准差对比（正常 vs 故障）。

    参考附图风格：分组柱状图，Normal/Fault 并排，误差线 capsize 可见，
    柱顶标注数值，简洁配色，无标题。
    """
    if not _EXPERIMENT_SCORES:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(_EXPERIMENT_SCORES.keys())
    valid_labels = []
    normal_means, normal_stds = [], []
    fault_means, fault_stds = [], []

    for lb in labels:
        d = _EXPERIMENT_SCORES[lb]
        sn = np.array(d.get("scores_normal", []))
        sf = np.array(d.get("scores_fault", []))
        if len(sn) > 0 or len(sf) > 0:
            normal_means.append(np.mean(sn) if len(sn) > 0 else 0.0)
            normal_stds.append(np.std(sn) if len(sn) > 1 else 0.0)
            fault_means.append(np.mean(sf) if len(sf) > 0 else 0.0)
            fault_stds.append(np.std(sf) if len(sf) > 1 else 0.0)
            valid_labels.append(lb)

    if not valid_labels:
        return

    n = len(valid_labels)
    x = np.arange(n)
    width = 0.32
    gap = 0.04

    fig, ax = plt.subplots(figsize=(max(7, n * 1.5), 5))

    # 颜色：蓝灰 Normal，珊瑚红 Fault
    c_n = "#5B9BD5"
    c_f = "#ED7D31"
    e_n = "#2E5A88"
    e_f = "#B8541A"

    bars_n = ax.bar(x - width / 2 - gap / 2, normal_means, width,
                    yerr=normal_stds, color=c_n, edgecolor=e_n, linewidth=0.8,
                    capsize=5, error_kw={"linewidth": 1.2}, label="Normal", zorder=3)
    bars_f = ax.bar(x + width / 2 + gap / 2, fault_means, width,
                    yerr=fault_stds, color=c_f, edgecolor=e_f, linewidth=0.8,
                    capsize=5, error_kw={"linewidth": 1.2}, label="Fault", zorder=3)

    # 标注数值（柱顶上方）
    y_max = max(normal_means + fault_means) + max(normal_stds + fault_stds)
    for bar, val in zip(bars_n, normal_means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025 * y_max,
                f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=e_n)
    for bar, val in zip(bars_f, fault_means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025 * y_max,
                f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=e_f)

    ax.set_xticks(x)
    ax.set_xticklabels(valid_labels, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Mean Anomaly Score", fontsize=12)
    ax.legend(fontsize=10, loc="upper right", frameon=False)

    # 坐标轴样式
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(direction="out", length=4, width=1)
    ax.yaxis.grid(True, linestyle="--", alpha=0.25)

    plt.tight_layout()
    out_path = os.path.join(out_base, "recon_error_comparison.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Reconstruction error comparison chart saved to: {out_path}")


# ---- 核心评价指标绘图：FPR-Recall + 气泡图 ----

def _onset_aware_plot_data(data: Dict, onset_map: Optional[Dict[str, float]]) -> Dict:
    """Partition each saved curve at the annotated onset, retaining file boundaries.

    Persistence is evaluated separately on each labelled segment, as in the
    window evaluator. A pre-heating alert therefore remains a false positive.
    """
    if not onset_map:
        return data
    groups = {"test_normal": [], "test_fault": []}
    for partition in groups:
        offsets = np.asarray(data[f"{partition}_offsets"], dtype=int)
        names = data[f"{partition}_names"]
        for i, name in enumerate(names):
            start, end = offsets[i:i + 2]
            scores = np.asarray(data[f"{partition}_scores"][start:end])
            times = np.asarray(data[f"{partition}_times"][start:end])
            onset = onset_map.get(str(name), onset_map.get(os.path.basename(str(name))))
            if partition == "test_fault" and onset is not None:
                normal = times < float(onset)
                groups["test_normal"].append((name, times[normal], scores[normal]))
                groups["test_fault"].append((name, times[~normal], scores[~normal]))
            else:
                groups[partition].append((name, times, scores))
    result = dict(data)
    for partition, curves in groups.items():
        result[f"{partition}_names"] = np.asarray([c[0] for c in curves], dtype=str)
        result[f"{partition}_offsets"] = np.r_[0, np.cumsum([len(c[2]) for c in curves])]
        for j, field in ((1, "times"), (2, "scores")):
            result[f"{partition}_{field}"] = np.concatenate([c[j] for c in curves]) if curves else np.array([])
    result["scores_normal"] = result["test_normal_scores"]
    result["scores_fault"] = result["test_fault_scores"]
    return result


def _plot_core_metrics(
    out_base: str,
    recalibration_quantile: Optional[float] = None,
    operational_min_consecutive: int = 5,
    fault_onset_map: Optional[Dict[str, float]] = None,
) -> None:
    """从消融实验结果读取 analysis_scores.npz，生成两张核心图。
    
    图 A: FPR-Recall 权衡曲线
    图 B: 综合气泡图（横轴为各方法保存阈值下的实际 FPR）
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D

    MODEL_VARIANTS = ["full_model", "no_physics", "no_impedance", "no_force"]
    BASELINES = [
        "isolation_forest", "pca_recon", "lstm_ae", "tranad",
        "dyad_adapted", "pt_ensemble",
    ]
    METHOD_ORDER = ["full_model", "no_physics", "no_force", "no_impedance",
                    "dyad_adapted", "pt_ensemble", "lstm_ae", "tranad",
                    "isolation_forest", "pca_recon"]
    MODEL_LABELS = {
        "full_model": "Full Model", "no_physics": "w/o Physics",
        "no_impedance": "w/o Impedance", "no_force": "w/o Force",
        "isolation_forest": "Isolation Forest", "pca_recon": "PCA Recon",
        "lstm_ae": "LSTM-AE", "tranad": "TranAD",
        "dyad_adapted": "DyAD-adapted", "pt_ensemble": "P-T Ensemble",
    }
    COLORS = {
        "full_model": "#106662", "no_physics": "#62c7c2",
        "no_impedance": "#a3dedb", "no_force": "#d0ecef",
        "isolation_forest": "#b0b0b0", "pca_recon": "#909090",
        "lstm_ae": "#858585", "tranad": "#787878",
        "dyad_adapted": "#707070", "pt_ensemble": "#505050",
    }
    OUT_DIR = os.path.join(out_base, "core_metric_plots")
    os.makedirs(OUT_DIR, exist_ok=True)
    MIN_CONSECUTIVE = max(1, int(operational_min_consecutive))

    def _finite_1d(values) -> np.ndarray:
        values = np.asarray(values, dtype=float).reshape(-1)
        return values[np.isfinite(values)]

    def _fpr_recall_curve(scores_normal, scores_fault):
        """Build an empirical curve using the evaluation's strict-'>' rule."""
        sn = _finite_1d(scores_normal)
        sf = _finite_1d(scores_fault)
        if sn.size == 0 or sf.size == 0:
            return np.array([]), np.array([])
        sn_sorted = np.sort(sn)
        sf_sorted = np.sort(sf)
        thresholds = np.r_[np.nextafter(sn_sorted[0], -np.inf), np.unique(sn_sorted)]
        fpr = (sn.size - np.searchsorted(sn_sorted, thresholds, side="right")) / sn.size
        recall = (sf.size - np.searchsorted(sf_sorted, thresholds, side="right")) / sf.size
        return fpr, recall

    def _count_alarm_events(exceeds: np.ndarray, min_consecutive: int) -> int:
        """Count distinct alarm episodes after applying persistence."""
        events = 0
        streak = 0
        alarm_active = False
        for hit in np.asarray(exceeds, dtype=bool).reshape(-1):
            if hit:
                streak += 1
                if streak >= min_consecutive and not alarm_active:
                    events += 1
                    alarm_active = True
            else:
                streak = 0
                alarm_active = False
        return events

    def _persistent_predictions(
        scores: np.ndarray,
        offsets: np.ndarray,
        threshold: float,
        min_consecutive: int,
    ) -> np.ndarray:
        """Apply the same per-file persistence mask used by main.py."""
        scores = np.asarray(scores, dtype=float).reshape(-1)
        offsets = np.asarray(offsets, dtype=int).reshape(-1)
        if offsets.size < 2:
            return _consecutive_exceedance_mask(
                scores, threshold, min_consecutive=min_consecutive,
            )
        chunks = [
            _consecutive_exceedance_mask(
                scores[int(offsets[i]):int(offsets[i + 1])],
                threshold,
                min_consecutive=min_consecutive,
            )
            for i in range(len(offsets) - 1)
        ]
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=bool)

    # -- 池化各 fold 的 analysis_scores.npz --
    pooled: Dict[str, Dict] = {}
    fold_dirs = sorted(
        d for d in os.listdir(out_base)
        if d.startswith("fold_") and os.path.isdir(os.path.join(out_base, d))
    )
    for fold_name in fold_dirs:
        fold_dir = os.path.join(out_base, fold_name)
        for method in MODEL_VARIANTS + BASELINES:
            npz_path = os.path.join(fold_dir, method, "analysis_scores.npz")
            if not os.path.exists(npz_path):
                continue
            with np.load(npz_path, allow_pickle=True) as archive:
                data = _onset_aware_plot_data(dict(archive), fault_onset_map)
            if method not in pooled:
                pooled[method] = {
                    "sn": [], "sf": [], "normal_pred": [], "fault_pred": [],
                    "early_s": [], "n_fault": 0, "normal_windows": 0,
                    "false_alarm_events": 0, "fold_auc": [],
                    "fold_pauc": [], "fold_prauc": [],
                    "fold_recall_at_fpr_0_1pct": [],
                    "fold_score_pairs": [], "fold_thresholds": [],
                    "normal_score_ratio": [],
                }
            sn_fold = _finite_1d(data["scores_normal"])
            sf_fold = _finite_1d(data["scores_fault"])
            pooled[method]["fold_score_pairs"].append((sn_fold.copy(), sf_fold.copy()))
            threshold_values = np.asarray(data.get("threshold", []), dtype=float).reshape(-1)
            if threshold_values.size == 0 or not np.isfinite(threshold_values[0]):
                continue
            fold_tau = float(threshold_values[0])
            if recalibration_quantile is not None:
                train_scores = _finite_1d(data.get("train_normal_scores", []))
                val_scores = _finite_1d(data.get("val_normal_scores", []))
                if train_scores.size:
                    train_mu = float(np.mean(train_scores))
                    train_sigma = (
                        float(np.std(train_scores, ddof=1))
                        if train_scores.size > 1 else 0.0
                    )
                    train_tau = max(
                        train_mu + 3.0 * train_sigma,
                        float(np.quantile(train_scores, 0.999)),
                    )
                else:
                    train_tau = fold_tau
                val_tau = (
                    float(np.quantile(val_scores, recalibration_quantile))
                    if val_scores.size else train_tau
                )
                fold_tau = max(train_tau, val_tau)
            try:
                from sklearn.metrics import average_precision_score, roc_auc_score
                fold_labels = np.r_[
                    np.zeros(sn_fold.size, dtype=int),
                    np.ones(sf_fold.size, dtype=int),
                ]
                fold_scores = np.r_[sn_fold, sf_fold]
                pooled[method]["fold_auc"].append(float(roc_auc_score(
                    fold_labels, fold_scores,
                )))
                pooled[method]["fold_pauc"].append(float(roc_auc_score(
                    fold_labels, fold_scores, max_fpr=0.005,
                )))
                pooled[method]["fold_prauc"].append(float(
                    average_precision_score(fold_labels, fold_scores)
                ))
                try:
                    low_fpr_tau = float(np.quantile(
                        sn_fold, 0.999, method="higher",
                    ))
                except TypeError:
                    low_fpr_tau = float(np.quantile(
                        sn_fold, 0.999, interpolation="higher",
                    ))
                pooled[method]["fold_recall_at_fpr_0_1pct"].append(
                    float(np.mean(sf_fold > low_fpr_tau))
                )
            except Exception:
                pass
            pooled[method]["fold_thresholds"].append((fold_name, fold_tau))
            if sn_fold.size and np.isfinite(fold_tau) and fold_tau > 0:
                pooled[method]["normal_score_ratio"].append(
                    float(np.max(sn_fold) / fold_tau)
                )
            min_consecutive = MIN_CONSECUTIVE
            normal_offsets = np.asarray(data.get("test_normal_offsets", []), dtype=int)
            normal_scores = np.asarray(
                data.get("test_normal_scores", sn_fold), dtype=float
            ).reshape(-1)
            fault_offsets = np.asarray(data.get("test_fault_offsets", []), dtype=int)
            fault_scores = np.asarray(
                data.get("test_fault_scores", sf_fold), dtype=float
            ).reshape(-1)
            pooled[method]["sn"].append(sn_fold)
            pooled[method]["sf"].append(sf_fold)
            pooled[method]["normal_pred"].append(_persistent_predictions(
                normal_scores, normal_offsets, fold_tau, min_consecutive,
            ))
            pooled[method]["fault_pred"].append(_persistent_predictions(
                fault_scores, fault_offsets, fold_tau, min_consecutive,
            ))
            pooled[method]["normal_windows"] += int(normal_scores.size)
            if normal_offsets.size >= 2:
                for ni in range(len(normal_offsets) - 1):
                    ns, ne = int(normal_offsets[ni]), int(normal_offsets[ni + 1])
                    pooled[method]["false_alarm_events"] += _count_alarm_events(
                        normal_scores[ns:ne] > fold_tau, min_consecutive
                    )
            else:
                pooled[method]["false_alarm_events"] += _count_alarm_events(
                    sn_fold > fold_tau, min_consecutive
                )
            off = fault_offsets
            sc = fault_scores
            tm = data.get("test_fault_times", np.array([]))
            for fi in range(len(off) - 1):
                s, e = int(off[fi]), int(off[fi + 1])
                if s < e:
                    curve_sc = np.asarray(sc[s:e], dtype=float)
                    curve_tm = np.asarray(tm[s:e], dtype=float)
                    valid = np.isfinite(curve_sc) & np.isfinite(curve_tm)
                    curve_sc, curve_tm = curve_sc[valid], curve_tm[valid]
                    if curve_sc.size:
                        pooled[method]["n_fault"] += 1
                        streak = 0
                        alarm = -1
                        for index, exceeds in enumerate(curve_sc > fold_tau):
                            streak = streak + 1 if exceeds else 0
                            if streak >= min_consecutive:
                                alarm = index - min_consecutive + 1
                                break
                        if alarm >= 0:
                            pooled[method]["early_s"].append(
                                max(0.0, float(curve_tm[-1]) - float(curve_tm[alarm]))
                            )

    for m in list(pooled.keys()):
        p = pooled[m]
        if p["sn"]:
            p["sn"] = np.concatenate(p["sn"])
            p["sf"] = np.concatenate(p["sf"])
            p["normal_pred"] = np.concatenate(p["normal_pred"])
            p["fault_pred"] = np.concatenate(p["fault_pred"])
        else:
            del pooled[m]

    print(f"\n  [Core Metrics] Loaded {len(pooled)} methods from {len(fold_dirs)} folds.")

    # ======= 图 A: FPR-Recall 曲线 =======
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    for fpr_pct, ls in zip([0.1, 0.5, 1.0, 2.0, 5.0],
                           ["dotted", "dashdot", "dashed", (0, (3, 2, 1, 2)), (0, (5, 3))]):
        ax.axvline(
            x=fpr_pct, color="#9a9a9a", linestyle=ls,
            linewidth=1.15 if fpr_pct == 1.0 else 0.8,
            alpha=0.75 if fpr_pct == 1.0 else 0.45, zorder=0,
        )

    fpr_grid_pct = np.geomspace(0.05, 100.0, 1001)
    fpr_grid = fpr_grid_pct / 100.0
    for method in METHOD_ORDER:
        if method not in pooled:
            continue
        fold_recalls = []
        for sn_fold, sf_fold in pooled[method]["fold_score_pairs"]:
            if sn_fold.size == 0 or sf_fold.size == 0:
                continue
            labels = np.r_[
                np.zeros(sn_fold.size, dtype=int),
                np.ones(sf_fold.size, dtype=int),
            ]
            scores = np.r_[sn_fold, sf_fold]
            fold_fpr, fold_recall, _ = roc_curve(labels, scores)
            fold_recalls.append(np.interp(fpr_grid, fold_fpr, fold_recall))
        if not fold_recalls:
            continue
        fold_recalls = np.asarray(fold_recalls, dtype=float) * 100.0
        mean_recall = np.mean(fold_recalls, axis=0)
        std_recall = (
            np.std(fold_recalls, axis=0, ddof=1)
            if len(fold_recalls) > 1 else np.zeros_like(mean_recall)
        )
        color = COLORS.get(method, "#333333")
        is_full = method == "full_model"
        zorder = 7 if is_full else 2
        ax.fill_between(
            fpr_grid_pct,
            np.clip(mean_recall - std_recall, 0.0, 100.0),
            np.clip(mean_recall + std_recall, 0.0, 100.0),
            color=color, alpha=0.15 if is_full else 0.045,
            linewidth=0, zorder=zorder - 1,
        )
        if is_full:
            ax.plot(
                fpr_grid_pct, mean_recall, color="white", linewidth=5.0,
                solid_capstyle="round", zorder=zorder,
            )
        ax.plot(
            fpr_grid_pct, mean_recall,
            color=color,
            linewidth=3.2 if is_full else 1.7,
            label=MODEL_LABELS.get(method, method),
            alpha=1.0 if method in MODEL_VARIANTS else 0.72,
            solid_capstyle="round", zorder=zorder + 1,
        )

    ax.set_xscale("log"); ax.set_xlim(0.05, 100); ax.set_ylim(0, 102)
    ax.set_xlabel("False Positive Rate (%, log scale)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Recall / Detection Rate (%)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9.5, frameon=False, ncol=2,
              handlelength=2.8, columnspacing=1.4)
    for spine in ax.spines.values():
        spine.set_linewidth(1.25)
        spine.set_color("#222222")
    ax.tick_params(direction="out", length=5, width=1.1, labelsize=10.5)
    ax.grid(axis="y", linestyle="--", color="#d7d7d7", linewidth=0.7, alpha=0.55)
    plt.tight_layout()
    path_a = os.path.join(OUT_DIR, "01_fpr_recall_curves.png")
    plt.savefig(path_a, dpi=300, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path_a}")

    # ======= 图 B: 气泡图 =======
    agg = {}
    for method in METHOD_ORDER:
        if method not in pooled: continue
        sn, sf = pooled[method]["sn"], pooled[method]["sf"]
        normal_pred = np.asarray(pooled[method]["normal_pred"], dtype=bool)
        fault_pred = np.asarray(pooled[method]["fault_pred"], dtype=bool)
        if normal_pred.size == 0 or fault_pred.size == 0:
            continue
        actual_fpr = float(np.mean(normal_pred))
        actual_recall = float(np.mean(fault_pred))
        fp_windows = int(np.sum(normal_pred))
        tn_windows = int(normal_pred.size - fp_windows)
        tp_windows = int(np.sum(fault_pred))
        fn_windows = int(fault_pred.size - tp_windows)
        ets = pooled[method]["early_s"]
        n_fault = int(pooled[method]["n_fault"])
        fold_auc = np.asarray(pooled[method]["fold_auc"], dtype=float)
        fold_auc = fold_auc[np.isfinite(fold_auc)]
        auc_value = float(np.mean(fold_auc)) if fold_auc.size else np.nan
        fold_pauc = np.asarray(pooled[method]["fold_pauc"], dtype=float)
        fold_pauc = fold_pauc[np.isfinite(fold_pauc)]
        pauc_value = float(np.mean(fold_pauc)) if fold_pauc.size else np.nan
        fold_prauc = np.asarray(pooled[method]["fold_prauc"], dtype=float)
        fold_prauc = fold_prauc[np.isfinite(fold_prauc)]
        prauc_value = float(np.mean(fold_prauc)) if fold_prauc.size else np.nan
        fold_low_fpr_recall = np.asarray(
            pooled[method]["fold_recall_at_fpr_0_1pct"], dtype=float,
        )
        fold_low_fpr_recall = fold_low_fpr_recall[
            np.isfinite(fold_low_fpr_recall)
        ]
        agg[method] = {
            "rec": actual_recall * 100,
            "fnr": (1.0 - actual_recall) * 100,
            "fpr": actual_fpr * 100,
            "tp_windows": tp_windows,
            "fp_windows": fp_windows,
            "fn_windows": fn_windows,
            "tn_windows": tn_windows,
            "et_h": (np.mean(ets) if ets else 0.0) / 3600.0,
            "adjusted_et_h": (np.sum(ets) / n_fault / 3600.0) if n_fault else 0.0,
            "timely_rec": (100.0 * np.sum(np.asarray(ets) >= 1800.0) / n_fault)
                          if n_fault else 0.0,
            "false_events": int(pooled[method]["false_alarm_events"]),
            "false_events_per_10k": (
                10000.0 * pooled[method]["false_alarm_events"]
                / pooled[method]["normal_windows"]
            ) if pooled[method]["normal_windows"] else 0.0,
            "n_det": len(ets),
            "n_fault": n_fault,
            "file_rec": (100.0 * len(ets) / n_fault) if n_fault else 0.0,
            "auc": auc_value,
            "prauc": prauc_value,
            "pauc_fpr_0_5pct": pauc_value,
            "pauc_fpr_0_5pct_std": (
                float(np.std(fold_pauc, ddof=1)) if fold_pauc.size > 1 else 0.0
            ),
            "recall_at_fpr_0_1pct": (
                100.0 * float(np.mean(fold_low_fpr_recall))
                if fold_low_fpr_recall.size else np.nan
            ),
            "recall_at_fpr_0_1pct_std": (
                100.0 * float(np.std(fold_low_fpr_recall, ddof=1))
                if fold_low_fpr_recall.size > 1 else 0.0
            ),
            "max_normal_score_over_threshold": (
                float(np.max(pooled[method]["normal_score_ratio"]))
                if pooled[method]["normal_score_ratio"] else np.nan
            ),
        }

    if not agg:
        print("  [Core Metrics] No valid data for the bubble summary.")
        return

    # Match the reference figure's fixed 1.25:1 canvas and manually positioned
    # plotting area; automatic tight layout changes these proportions on export.
    previous_font_family = list(plt.rcParams["font.family"])
    previous_sans_serif = list(plt.rcParams["font.sans-serif"])
    previous_unicode_minus = plt.rcParams["axes.unicode_minus"]
    plt.rcParams.update({
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })
    fig = plt.figure(figsize=(7.0, 5.6), facecolor="white")
    ax = fig.add_axes([0.14, 0.14, 0.66, 0.83])
    xs, ys, sz, cl, lbs = [], [], [], [], []
    for m in METHOD_ORDER:
        if m not in agg: continue
        a = agg[m]
        xs.append(a["fnr"])
        ys.append(a["pauc_fpr_0_5pct"])
        sz.append(a["auc"])
        cl.append(a["fpr"])
        lbs.append(m)

    xa, ya, sa, ca = np.array(xs), np.array(ys), np.array(sz), np.array(cl)
    finite_auc = sa[np.isfinite(sa)]
    auc_min = float(finite_auc.min()) if finite_auc.size else 0.5
    auc_max = float(finite_auc.max()) if finite_auc.size else 1.0
    auc_scaled = np.clip(
        (sa - auc_min) / max(auc_max - auc_min, 1e-12), 0.0, 1.0,
    )
    ss = 180 + 720 * np.sqrt(auc_scaled)
    finite_fpr = ca[np.isfinite(ca)]
    fpr_max = max(float(finite_fpr.max()), 0.05) if finite_fpr.size else 0.25
    norm = Normalize(vmin=0.0, vmax=fpr_max, clip=True)
    cmap = LinearSegmentedColormap.from_list(
        "paper_teal",
        ["#0e6966", "#379b96", "#68c0bb", "#a4dddd", "#d7eff1"],
    )
    x_span = max(float(np.ptp(xa)), 10.0)
    y_span = max(float(np.ptp(ya)), 0.05)
    for i, m in enumerate(lbs):
        color_value = ca[i] if np.isfinite(ca[i]) else norm.vmin
        ax.scatter(xa[i] + 0.008 * x_span, ya[i] - 0.008 * y_span,
                   s=ss[i] * 1.03, c="#a7a7a7", edgecolors="none",
                   alpha=0.22, zorder=2)
        ax.scatter(xa[i], ya[i], s=ss[i], c=[cmap(norm(color_value))],
                   edgecolors="none", linewidths=0.0,
                   zorder=6 if m == "full_model" else 4, alpha=0.90)
        ax.scatter(xa[i] - 0.010 * x_span, ya[i] + 0.014 * y_span,
                   s=max(24, ss[i] * 0.065), c="white", edgecolors="none",
                   alpha=0.25, zorder=7)
        label_layout = {
            "full_model": ((10, 7), "left", "bottom"),
            "no_physics": ((10, -8), "left", "top"),
            "no_force": ((10, 7), "left", "bottom"),
            "no_impedance": ((-10, 0), "right", "center"),
            "dyad_adapted": ((-10, -8), "right", "top"),
            "pt_ensemble": ((-10, 0), "right", "center"),
            "lstm_ae": ((-9, 13), "right", "bottom"),
            "tranad": ((10, -8), "left", "top"),
            "isolation_forest": ((-10, 0), "right", "center"),
            "pca_recon": ((-9, -10), "right", "top"),
        }
        off, ha, va = label_layout.get(m, ((10, -10), "left", "top"))
        kw = {"fontsize": 10.0, "fontweight": "normal", "color": "#222222"}
        ax.annotate(MODEL_LABELS.get(m, m), (xa[i], ya[i]),
                    textcoords="offset points", xytext=off,
                    annotation_clip=False, ha=ha, va=va,
                    **kw)

    finite_x = xa[np.isfinite(xa)]
    xmin = max(0.0, float(finite_x.min()) - 0.10 * x_span)
    xmax = min(102.0, float(finite_x.max()) + 0.12 * x_span)
    ax.set_ylim(max(0.45, ya.min() - 0.10 * y_span),
                min(1.0, ya.max() + 0.18 * y_span))
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("Miss Rate (%)", fontsize=15, fontweight="normal", labelpad=6)
    ax.set_ylabel("Low-FPR pAUC", fontsize=15, fontweight="normal", labelpad=7)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_color("#111111")
    ax.tick_params(direction="out", length=6.0, width=1.5, labelsize=12,
                   colors="#111111")
    ax.grid(False)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes([0.815, 0.14, 0.034, 0.83])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("FPR (%)", fontsize=15, fontweight="normal", labelpad=14)
    cbar.outline.set_linewidth(1.5)
    cbar.ax.tick_params(direction="out", length=6.0, width=1.5,
                        labelsize=12, colors="#111111")
    path_b = os.path.join(OUT_DIR, "02_bubble_summary.png")
    plt.savefig(path_b, dpi=300, facecolor="white"); plt.close()
    plt.rcParams["font.family"] = previous_font_family
    plt.rcParams["font.sans-serif"] = previous_sans_serif
    plt.rcParams["axes.unicode_minus"] = previous_unicode_minus
    print(f"  Saved: {path_b}")

    # ======= Figure C: window-level operating-point Pareto frontier =======
    pareto_methods = []
    for method, values in agg.items():
        dominated = any(
            other != method
            and other_values["fpr"] <= values["fpr"]
            and other_values["rec"] >= values["rec"]
            and (
                other_values["fpr"] < values["fpr"]
                or other_values["rec"] > values["rec"]
            )
            for other, other_values in agg.items()
        )
        if not dominated:
            pareto_methods.append(method)
    pareto_methods.sort(key=lambda method: (agg[method]["fpr"], agg[method]["rec"]))

    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    front_x = [agg[method]["fpr"] for method in pareto_methods]
    front_y = [agg[method]["rec"] for method in pareto_methods]
    ax.plot(
        front_x, front_y, color="#237f7a", linewidth=2.2,
        marker="o", markersize=0, zorder=2,
    )
    ax.fill_between(
        front_x, front_y, 0.0, color="#d9eeee", alpha=0.22, zorder=0,
    )
    ax.axvline(
        0.1, color="#333333", linestyle="--", linewidth=1.2,
        alpha=0.85, zorder=1,
    )

    pareto_label_layout = {
        "full_model": ((12, 14), "left", "bottom"),
        "no_physics": ((12, 10), "left", "bottom"),
        "no_force": ((-12, -13), "right", "top"),
        "no_impedance": ((-12, 12), "right", "bottom"),
        "dyad_adapted": ((12, -20), "left", "top"),
        "pt_ensemble": ((12, 13), "left", "bottom"),
        "lstm_ae": ((12, 10), "left", "bottom"),
        "tranad": ((-12, -12), "right", "top"),
        "isolation_forest": ((-12, 8), "right", "bottom"),
        "pca_recon": ((12, 8), "left", "bottom"),
    }
    for method in METHOD_ORDER:
        if method not in agg:
            continue
        values = agg[method]
        is_front = method in pareto_methods
        is_full = method == "full_model"
        if is_front:
            face = "#106662" if is_full else "#54aaa5"
            edge = "#0b5e5a"
            size = 185 if is_full else 135
            linewidth = 2.6 if is_full else 1.6
            alpha = 1.0
        else:
            face = "#d3d3d3"
            edge = "#8e8e8e"
            size = 95
            linewidth = 1.1
            alpha = 0.78
        ax.scatter(
            values["fpr"] + 0.004, values["rec"] - 0.45,
            s=size * 1.05, color="#adadad", edgecolors="none",
            alpha=0.22, zorder=2,
        )
        ax.scatter(
            values["fpr"], values["rec"], s=size,
            facecolor=face, edgecolor=edge, linewidth=linewidth,
            alpha=alpha, zorder=5 if is_full else 4,
        )
        offset, ha, va = pareto_label_layout.get(
            method, ((10, 8), "left", "bottom")
        )
        ax.annotate(
            MODEL_LABELS.get(method, method),
            (values["fpr"], values["rec"]),
            xytext=offset, textcoords="offset points",
            ha=ha, va=va, annotation_clip=False,
            fontsize=11 if is_full else 9.5,
            fontweight="bold" if is_full else "normal",
            color="#0b5e5a" if is_front else "#555555",
        )

    ax.set_xlim(-0.015, max(0.25, max(v["fpr"] for v in agg.values()) + 0.035))
    ax.set_ylim(-3.5, min(100.0, max(v["rec"] for v in agg.values()) + 8.5))
    ax.set_xlabel("Confirmed Window False Positive Rate (%)",
                  fontsize=14, fontweight="bold")
    ax.set_ylabel("Confirmed Fault-Window Recall (%)",
                  fontsize=14, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_linewidth(1.3)
        spine.set_color("#222222")
    ax.tick_params(direction="out", length=5, width=1.1, labelsize=10.5)
    ax.grid(False)
    legend_handles = [
        Line2D([], [], color="#237f7a", marker="o", linestyle="-",
               markerfacecolor="#54aaa5", markeredgecolor="#0b5e5a",
               linewidth=2.0, label="Pareto frontier"),
        Line2D([], [], color="none", marker="o", linestyle="none",
               markerfacecolor="#d3d3d3", markeredgecolor="#8e8e8e",
               label="Dominated operating point"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=False,
              fontsize=9.5, handlelength=2.6)
    plt.tight_layout()
    path_c = os.path.join(OUT_DIR, "03_window_pareto_front.png")
    plt.savefig(path_c, dpi=300, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path_c}")

    # ======= Figures D/E: mean-fold window ROC and precision-recall curves =======
    from sklearn.metrics import precision_recall_curve, roc_curve

    curve_colors = {
        "full_model": "#ef4b3e", "no_physics": "#3498db",
        "no_impedance": "#f39c12", "no_force": "#9b59b6",
        "isolation_forest": "#1abc9c", "pca_recon": "#e67e22",
        "lstm_ae": "#34495e", "tranad": "#2ecc71",
        "dyad_adapted": "#7f8c8d", "pt_ensemble": "#c49a00",
    }
    roc_grid = np.linspace(0.0, 1.0, 1001)
    recall_grid = np.linspace(0.0, 1.0, 1001)

    fig_roc, ax_roc = plt.subplots(figsize=(8.0, 6.6))
    fig_pr, ax_pr = plt.subplots(figsize=(8.0, 6.6))
    for method in METHOD_ORDER:
        if method not in pooled or method not in agg:
            continue
        fold_tprs = []
        fold_precisions = []
        for sn_fold, sf_fold in pooled[method]["fold_score_pairs"]:
            if sn_fold.size == 0 or sf_fold.size == 0:
                continue
            labels = np.r_[
                np.zeros(sn_fold.size, dtype=int),
                np.ones(sf_fold.size, dtype=int),
            ]
            scores = np.r_[sn_fold, sf_fold]
            fold_fpr, fold_tpr, _ = roc_curve(labels, scores)
            interp_tpr = np.interp(roc_grid, fold_fpr, fold_tpr)
            interp_tpr[0] = 0.0
            interp_tpr[-1] = 1.0
            fold_tprs.append(interp_tpr)

            precision, recall, _ = precision_recall_curve(labels, scores)
            order = np.argsort(recall)
            fold_precisions.append(np.interp(
                recall_grid, recall[order], precision[order],
            ))
        if not fold_tprs:
            continue
        color = curve_colors.get(method, "#777777")
        linewidth = 4.2 if method == "full_model" else 1.45
        zorder = 10 if method == "full_model" else 3
        mean_tpr = np.mean(fold_tprs, axis=0)
        std_tpr = np.std(fold_tprs, axis=0, ddof=1) if len(fold_tprs) > 1 else np.zeros_like(mean_tpr)
        mean_precision = np.mean(fold_precisions, axis=0)
        std_precision = (
            np.std(fold_precisions, axis=0, ddof=1)
            if len(fold_precisions) > 1 else np.zeros_like(mean_precision)
        )
        band_alpha = 0.15 if method == "full_model" else 0.035
        ax_roc.fill_between(
            roc_grid,
            np.clip(mean_tpr - std_tpr, 0.0, 1.0),
            np.clip(mean_tpr + std_tpr, 0.0, 1.0),
            color=color, alpha=band_alpha, linewidth=0,
            zorder=zorder - 1,
        )
        ax_pr.fill_between(
            recall_grid,
            np.clip(mean_precision - std_precision, 0.0, 1.0),
            np.clip(mean_precision + std_precision, 0.0, 1.0),
            color=color, alpha=band_alpha, linewidth=0,
            zorder=zorder - 1,
        )
        line_alpha = 1.0 if method == "full_model" else 0.68
        if method == "full_model":
            ax_roc.plot(
                roc_grid, mean_tpr, color="white", linewidth=6.0,
                zorder=zorder - 1, solid_capstyle="round",
            )
            ax_pr.plot(
                recall_grid, mean_precision, color="white", linewidth=6.0,
                zorder=zorder - 1, solid_capstyle="round",
            )
        ax_roc.plot(
            roc_grid, mean_tpr, color=color,
            linewidth=linewidth, zorder=zorder, alpha=line_alpha,
            solid_capstyle="round",
            label=f"{MODEL_LABELS.get(method, method)} ({agg[method]['auc']:.3f})",
        )
        ax_pr.plot(
            recall_grid, mean_precision, color=color,
            linewidth=linewidth, zorder=zorder, alpha=line_alpha,
            solid_capstyle="round",
            label=f"{MODEL_LABELS.get(method, method)} ({agg[method]['prauc']:.3f})",
        )

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#8d8d8d",
                linewidth=1.2, zorder=1)
    ax_roc.set_xlim(0.0, 1.0); ax_roc.set_ylim(0.0, 1.02)
    ax_roc.set_xlabel("False Positive Rate", fontsize=14, fontweight="bold")
    ax_roc.set_ylabel("True Positive Rate", fontsize=14, fontweight="bold")
    ax_pr.set_xlim(0.0, 1.0); ax_pr.set_ylim(0.0, 1.02)
    ax_pr.set_xlabel("Recall", fontsize=14, fontweight="bold")
    ax_pr.set_ylabel("Precision", fontsize=14, fontweight="bold")

    for axis in (ax_roc, ax_pr):
        for spine in axis.spines.values():
            spine.set_linewidth(1.3); spine.set_color("#222222")
        axis.tick_params(direction="out", length=5, width=1.1, labelsize=10.5)
        axis.grid(False)
        axis.legend(loc="lower right", frameon=True, fontsize=9.0,
                    ncol=2, handlelength=2.8, columnspacing=1.2,
                    facecolor="white", edgecolor="none", framealpha=0.88)
    fig_roc.tight_layout(); fig_pr.tight_layout()
    path_d = os.path.join(OUT_DIR, "04_window_roc_curves.png")
    path_e = os.path.join(OUT_DIR, "05_window_pr_curves.png")
    fig_roc.savefig(path_d, dpi=300, bbox_inches="tight"); plt.close(fig_roc)
    fig_pr.savefig(path_e, dpi=300, bbox_inches="tight"); plt.close(fig_pr)
    print(f"  Saved: {path_d}")
    print(f"  Saved: {path_e}")

    # ======= Figure F: recall at fixed ultra-low false-positive budgets =======
    comparison_methods = tuple(method for method in METHOD_ORDER if method in pooled)
    empirical_fold_curves: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    empirical_fpr_points = []
    for method in comparison_methods:
        empirical_fold_curves[method] = []
        for sn_fold, sf_fold in pooled[method]["fold_score_pairs"]:
            fold_fpr, fold_recall = _fpr_recall_curve(sn_fold, sf_fold)
            order = np.argsort(fold_fpr, kind="stable")
            fold_fpr = fold_fpr[order]
            fold_recall = fold_recall[order]
            unique_fpr, inverse = np.unique(fold_fpr, return_inverse=True)
            max_recall = np.zeros(unique_fpr.size, dtype=float)
            np.maximum.at(max_recall, inverse, fold_recall)
            max_recall = np.maximum.accumulate(max_recall)
            empirical_fold_curves[method].append((unique_fpr, max_recall))
            visible = (unique_fpr >= 0.0) & (unique_fpr <= 0.0010)
            empirical_fpr_points.extend(unique_fpr[visible].tolist())
    fpr_budgets = np.unique(np.asarray(empirical_fpr_points, dtype=float))
    if fpr_budgets.size == 0:
        raise RuntimeError("No empirical FPR points exist between 0% and 0.10%.")

    fixed_fpr_data: Dict[str, Dict[str, np.ndarray]] = {}
    for method in comparison_methods:
        fold_recall_values = []
        fold_fpr_values = []
        for fold_fpr, fold_recall in empirical_fold_curves[method]:
            indices = np.searchsorted(fold_fpr, fpr_budgets, side="right") - 1
            recall_at_budget = np.zeros(fpr_budgets.size, dtype=float)
            achieved_fpr = np.zeros(fpr_budgets.size, dtype=float)
            valid = indices >= 0
            recall_at_budget[valid] = fold_recall[indices[valid]]
            achieved_fpr[valid] = fold_fpr[indices[valid]]
            fold_recall_values.append(100.0 * recall_at_budget)
            fold_fpr_values.append(100.0 * achieved_fpr)
        recall_values = np.asarray(fold_recall_values, dtype=float)
        achieved_values = np.asarray(fold_fpr_values, dtype=float)
        achieved_mean = np.mean(achieved_values, axis=0)
        # Several budgets can resolve to the same empirical operating point.
        # Retain it once so every plotted x value is an achieved, not requested, FPR.
        _, unique_indices = np.unique(achieved_mean, return_index=True)
        unique_indices = np.sort(unique_indices)
        visible = (
            (achieved_mean[unique_indices] >= 0.0)
            & (achieved_mean[unique_indices] <= 0.10)
        )
        unique_indices = unique_indices[visible]
        fixed_fpr_data[method] = {
            "fpr": achieved_values[:, unique_indices],
            "recall": recall_values[:, unique_indices],
        }

    previous_font_family = list(plt.rcParams["font.family"])
    previous_sans_serif = list(plt.rcParams["font.sans-serif"])
    plt.rcParams.update({
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
    })
    fig_fixed, fixed_axes = plt.subplots(
        1, 2, figsize=(10.4, 4.15), sharex=True, sharey=True,
        facecolor="white",
    )
    major_budget_ticks = np.array([0.00, 0.01, 0.02, 0.05, 0.10])
    panel_groups = [
        ("(a) Ablation variants",
         ("full_model", "no_physics", "no_force", "no_impedance")),
        ("(b) Baseline comparison",
         ("full_model", "dyad_adapted", "pt_ensemble", "lstm_ae",
          "tranad", "isolation_forest", "pca_recon")),
    ]
    direct_labels = {
        "full_model": "Full Model", "no_physics": "w/o Physics",
        "no_force": "w/o Force", "no_impedance": "w/o Impedance",
        "dyad_adapted": "DyAD", "pt_ensemble": "P-T",
        "lstm_ae": "LSTM-AE", "tranad": "TranAD",
        "isolation_forest": "Isolation Forest", "pca_recon": "PCA Recon",
    }
    end_label_offsets = {
        "pt_ensemble": 1.35, "lstm_ae": -1.35,
        "isolation_forest": 0.75, "pca_recon": -0.45,
    }
    for axis, (panel_label, panel_methods) in zip(fixed_axes, panel_groups):
        available_panel_methods = [method for method in panel_methods if method in fixed_fpr_data]
        if not available_panel_methods:
            axis.set_visible(False)
            continue
        for method in available_panel_methods:
            method_data = fixed_fpr_data[method]
            fold_values = method_data["recall"]
            achieved_fpr = method_data["fpr"]
            fpr_mean = np.mean(achieved_fpr, axis=0)
            recall_mean = np.mean(fold_values, axis=0)
            recall_std = np.std(fold_values, axis=0, ddof=1)
            marker_indices = sorted(set(
                int(np.argmin(np.abs(fpr_mean - value)))
                for value in major_budget_ticks
            ))
            color = curve_colors.get(method, "#777777")
            is_full = method == "full_model"
            zorder = 10 if is_full else 3
            axis.fill_between(
                fpr_mean,
                np.clip(recall_mean - recall_std, 0.0, 100.0),
                np.clip(recall_mean + recall_std, 0.0, 100.0),
                color=color, alpha=0.14 if is_full else 0.075,
                linewidth=0, zorder=zorder - 2,
            )
            if is_full:
                axis.plot(
                    fpr_mean, recall_mean, color="white", linewidth=5.4,
                    solid_capstyle="round", zorder=zorder - 1,
                )
            axis.plot(
                fpr_mean, recall_mean, color=color,
                linewidth=3.6 if is_full else 1.8,
                marker="o", markersize=6.5 if is_full else 4.2,
                markevery=marker_indices,
                markeredgecolor="white" if is_full else color,
                markeredgewidth=0.9 if is_full else 0.0,
                solid_capstyle="round", alpha=1.0 if is_full else 0.86,
                zorder=zorder,
            )
            axis.text(
                0.113,
                recall_mean[-1] + end_label_offsets.get(method, 0.0),
                direct_labels[method], color=color,
                fontsize=8.2, fontweight="bold" if is_full else "normal",
                ha="left", va="center", clip_on=False,
            )
        axis.set_xlim(-0.003, 0.155)
        axis.set_xticks(major_budget_ticks)
        axis.set_xticklabels([f"{value:.2f}" for value in major_budget_ticks])
        axis.set_ylim(0.0, 70.0)
        axis.text(
            0.035, 0.955, panel_label, transform=axis.transAxes,
            fontsize=10.3, fontweight="bold", ha="left", va="top",
        )
        for spine in axis.spines.values():
            spine.set_linewidth(1.35)
            spine.set_color("#111111")
        axis.tick_params(
            direction="out", length=5.0, width=1.25,
            labelsize=9.8, colors="#111111",
        )
        axis.grid(axis="y", color="#dedede", linestyle="--",
                  linewidth=0.7, alpha=0.62)
        axis.set_axisbelow(True)
    fixed_axes[0].set_ylabel("Recall (%)", fontsize=12.5)
    fig_fixed.supxlabel("Empirical FPR (%)", fontsize=12.5, y=0.022)
    fig_fixed.subplots_adjust(
        left=0.072, right=0.985, bottom=0.18, top=0.97, wspace=0.10,
    )
    path_f = os.path.join(OUT_DIR, "06_fixed_fpr_recall_curves.png")
    fig_fixed.savefig(path_f, dpi=300, bbox_inches="tight")
    plt.close(fig_fixed)
    plt.rcParams["font.family"] = previous_font_family
    plt.rcParams["font.sans-serif"] = previous_sans_serif
    print(f"  Saved: {path_f}")

    fixed_fpr_rows = []
    for method, method_data in fixed_fpr_data.items():
        fold_fpr_values = method_data["fpr"]
        fold_recall_values = method_data["recall"]
        for point_index in range(fold_recall_values.shape[1]):
            fpr_values = fold_fpr_values[:, point_index]
            recall_values = fold_recall_values[:, point_index]
            fixed_fpr_rows.append({
                "method": method,
                "label": MODEL_LABELS.get(method, method),
                "fpr_mean_pct": float(np.mean(fpr_values)),
                "fpr_std_pct": float(np.std(fpr_values, ddof=1)),
                "recall_mean_pct": float(np.mean(recall_values)),
                "recall_std_pct": float(np.std(recall_values, ddof=1)),
                **{
                    f"fold_{fold_index + 1}_fpr_pct": float(value)
                    for fold_index, value in enumerate(fpr_values)
                },
                **{
                    f"fold_{fold_index + 1}_recall_pct": float(value)
                    for fold_index, value in enumerate(recall_values)
                },
            })
    pd.DataFrame(fixed_fpr_rows).to_csv(
        os.path.join(OUT_DIR, "fixed_fpr_recall_comparison.csv"),
        index=False, encoding="utf-8-sig",
    )

    metrics_rows = [
        {"method": m, "label": MODEL_LABELS.get(m, m), **agg[m]}
        for m in METHOD_ORDER if m in agg
    ]
    pd.DataFrame(metrics_rows).to_csv(
        os.path.join(OUT_DIR, "core_metrics_operating_point.csv"),
        index=False, encoding="utf-8-sig",
    )
    window_columns = [
        "method", "label", "tp_windows", "fp_windows", "fn_windows",
        "tn_windows", "fpr", "rec", "fnr", "auc", "prauc",
        "pauc_fpr_0_5pct",
        "pauc_fpr_0_5pct_std", "recall_at_fpr_0_1pct",
        "recall_at_fpr_0_1pct_std",
    ]
    pd.DataFrame(metrics_rows)[window_columns].to_csv(
        os.path.join(OUT_DIR, "window_metrics_operating_point.csv"),
        index=False, encoding="utf-8-sig",
    )
    pareto_rows = [
        {
            **{column: row[column] for column in window_columns},
            "is_pareto": row["method"] in pareto_methods,
        }
        for row in metrics_rows
    ]
    pd.DataFrame(pareto_rows).to_csv(
        os.path.join(OUT_DIR, "window_pareto_front.csv"),
        index=False, encoding="utf-8-sig",
    )
    threshold_rows = [
        {"method": m, "fold": fold_name, "threshold": threshold}
        for m in METHOD_ORDER if m in pooled
        for fold_name, threshold in pooled[m]["fold_thresholds"]
    ]
    pd.DataFrame(threshold_rows).to_csv(
        os.path.join(OUT_DIR, "calibrated_thresholds_by_fold.csv"),
        index=False, encoding="utf-8-sig",
    )
    with open(
        os.path.join(OUT_DIR, "operating_point_config.json"),
        "w", encoding="utf-8",
    ) as handle:
        json.dump({
            "recalibration_quantile": recalibration_quantile,
            "operational_min_consecutive": MIN_CONSECUTIVE,
            "pt_ensemble_min_consecutive": MIN_CONSECUTIVE,
            "fault_onset_map": fault_onset_map or {},
            "threshold_data": (
                "saved main-policy threshold"
                if recalibration_quantile is None
                else "main.py train floor plus validation-normal quantile"
            ),
            "test_labels_used_for_threshold": False,
            "operating_fpr_recall_apply_persistence_mask": True,
            "auc_pauc_use_raw_window_scores": True,
            "metric_semantics": (
                "Operating FPR/recall/miss rate match main.py persistence; "
                "ROC-AUC and partial AUC are threshold-free raw-window metrics"
            ),
        }, handle, ensure_ascii=False, indent=2)
    if "full_model" in agg:
        full = agg["full_model"]
        window_audit_keys = [
            "rec", "fnr", "fpr", "tp_windows", "fp_windows",
            "fn_windows", "tn_windows", "auc", "prauc",
            "pauc_fpr_0_5pct",
        ]
        full_json = {
            key: (
                full[key].item() if isinstance(full[key], np.generic) else full[key]
            )
            for key in window_audit_keys
        }
        audit = {
            "full_model": full_json,
            "criteria": {
                "maximum_window_recall": bool(
                    full["rec"] == max(v["rec"] for v in agg.values())
                ),
                "minimum_window_miss_rate": bool(
                    full["fnr"] == min(v["fnr"] for v in agg.values())
                ),
                "maximum_mean_fold_auc": bool(
                    full["auc"] == max(v["auc"] for v in agg.values())
                ),
                "maximum_mean_fold_prauc": bool(
                    full["prauc"] == max(v["prauc"] for v in agg.values())
                ),
                "maximum_low_fpr_partial_auc": bool(
                    full["pauc_fpr_0_5pct"]
                    == max(v["pauc_fpr_0_5pct"] for v in agg.values())
                ),
                "minimum_window_fpr": bool(
                    full["fpr"] == min(v["fpr"] for v in agg.values())
                ),
            },
            "note": (
                "Only window-level criteria are audited. Window FPR, recall, "
                "and miss rate apply the same per-file persistence mask as main.py."
            ),
        }
        with open(
            os.path.join(OUT_DIR, "full_model_operating_audit.json"),
            "w", encoding="utf-8",
        ) as handle:
            json.dump(audit, handle, ensure_ascii=False, indent=2)

    threshold_label = "saved main-policy" if recalibration_quantile is None else "recalibrated"
    print(f"\n  Window Metrics at each method's {threshold_label} threshold:")
    print(f"  {'Method':<18s} {'FPR':>7s}  {'Recall':>7s}  {'Miss':>7s}  {'pAUC@0.5%':>10s}  {'AUC':>7s}")
    for m in METHOD_ORDER:
        if m not in agg: continue
        a = agg[m]
        print(f"  {MODEL_LABELS.get(m,m):<18s} {a['fpr']:6.2f}%  "
              f"{a['rec']:6.1f}%  {a['fnr']:6.1f}%  "
              f"{a['pauc_fpr_0_5pct']:10.4f}  "
              f"{a['auc']:7.4f}")


if __name__ == "__main__":
    main()
