#!/usr/bin/env python3
"""Physical MC-AE 热失控早期诊断 —— 主入口脚本

用法：
    python main.py --root . --epochs 100 --out_dir outputs

所有核心模块位于 mcae/ 包中。
"""

import argparse
import datetime
import os
import sys
from typing import Dict, List, Tuple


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

# 将当前目录加入 sys.path，确保 mcae 包可被导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcae.config import infer_feature_kind
from mcae.data_utils import (
    FileData, find_normal_files, find_fault_files,
    split_files_temporal, split_files_by_file, split_files_custom_5deg_aging,
    split_files_custom_5deg_stratified, split_files_mixed_temp,
    split_fault_files,
    load_file, _align_response_to_zero, compute_stats, apply_stats,
    _read_fault_onset_map, NormStats,
)
from mcae.dataset import SeqDataset
from mcae.models import PhysicalMCAE, load_pretrained_weights
from mcae.training import (
    initialize_ocv_soc_temperature_from_files,
    refine_ecm_branch,
    train_model,
)
from mcae.evaluation import (
    score_file, aggregate_score, save_results,
    _consecutive_exceedance_mask, extract_true_pred_for_model,
    compute_recon_baseline,
)
from mcae.visualization import (
    plot_scores, plot_training, plot_loss_convergence, plot_kld_convergence,
    plot_confusion, plot_roc, plot_feature_contrib,
    generate_fitting_accuracy_plots,
    generate_reconstruction_curve_plots,
    plot_reconstruction_loss_convergence,
    plot_physics_loss_convergence, plot_physics_loss_train_val,
    plot_adaptive_weights, plot_ecm_params_convergence,
    plot_ecm_fitted_params, plot_ecm_params_normal_vs_fault,
    generate_ecm_fit_plots,
    compute_tsne_features_for_all, plot_tsne_target_profile,
)
from mcae.multiview_analysis import run_cca_analysis
from mcae.decision_fusion import (
    score_file_with_fusion, compute_kl_baseline, compute_physics_baseline,
    run_full_ablation_analysis,
)

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


# =========================
# 基于绝对时间戳的文件分割配置
# =========================
# 某些实验工况中，数据文件的前半段为正常循环操作，后半段才进入热失控阶段。
# 通过绝对时间戳边界将单个文件拆分为正常段（用于训练）和故障段（用于测试）。
FILE_TIME_SPLIT_CONFIG = {
    # key: 文件路径中包含的关键词（用于匹配目标文件）
    # boundary: 绝对时间戳边界，此前为正常数据，此后（含）为故障数据
    "10次正常循环后接3C充电20C放电-0kg预紧力-1度线性加热终止温度400": {
        "boundary": pd.Timestamp("2026-06-23 14:42:49"),
        "use_pre_onset_as_normal_history": False,
    },
}


def _find_time_split_boundary(
    original_path: str, boundary: pd.Timestamp
) -> int:
    """通过重读原始 Excel 的绝对时间列，找到边界时间戳对应的行索引。

    返回 split_idx：此索引之前的数据为正常，之后（含）为故障。
    若边界早于文件起始则返回 0，晚于文件结束则返回文件总行数。
    若无法定位时间列则返回 -1（不分割）。
    """
    df_raw = pd.read_excel(original_path)
    from mcae.data_utils import _select_columns
    time_col, _, _ = _select_columns(df_raw)
    if time_col is None:
        return -1

    abs_time = pd.to_datetime(df_raw[time_col])
    if not pd.api.types.is_datetime64_any_dtype(abs_time):
        return -1

    split_idx = int((abs_time >= boundary).idxmax())
    if split_idx <= 0:
        print(f"  [SPLIT] boundary {boundary} is before file start {abs_time.iloc[0]}; all rows treated as fault.")
        return 0
    if split_idx >= len(abs_time):
        print(f"  [SPLIT] 边界 {boundary} 晚于文件结束时间 {abs_time.iloc[-1]}，全文件视为正常数据")
        return len(abs_time)

    before_count = int((abs_time < boundary).sum())
    if before_count != split_idx:
        split_idx = before_count

    print(f"  [SPLIT] boundary {boundary}: first {split_idx} rows normal, "
          f"last {len(abs_time) - split_idx} rows fault.")
    return split_idx


def _auto_populate_fault_onset(
    original_path: str, fd: FileData, fault_onset_map: Dict[str, float]
) -> bool:
    """根据 FILE_TIME_SPLIT_CONFIG 自动填充 fault_onset_map。

    不修改训练数据，仅在 fault_onset_map 中记录故障起始的相对时间（秒），
    供后续评估时修正窗口级标签。这样无需重新训练即可获得正确的评估结果。

    返回 True 表示为该文件设置了故障起始时间。
    """
    for file_key, cfg in FILE_TIME_SPLIT_CONFIG.items():
        if file_key not in original_path:
            continue
        boundary = cfg["boundary"]
        split_idx = _find_time_split_boundary(original_path, boundary)
        if split_idx > 0 and split_idx < len(fd.time):
            onset_sec = float(fd.time[split_idx])
            fault_onset_map[fd.name] = onset_sec
            fault_onset_map[os.path.basename(original_path)] = onset_sec
            print(f"  [ONSET] 故障起始时间自动标注: t={onset_sec:.0f}s（相对）, "
                  f"绝对时间边界={boundary}")
            return True
        elif split_idx <= 0:
            print(f"  [ONSET] boundary {boundary} is before file start; all rows marked fault.")
        else:
            print(f"  [ONSET] boundary {boundary} is after file end; all rows marked normal.")
        break
    return False


def _configured_time_split_idx(
    original_path: str, fd: FileData, force_include_history: bool = False
) -> int:
    """Return the configured normal/fault split index for a fault file, or -1."""
    for file_key, cfg in FILE_TIME_SPLIT_CONFIG.items():
        if file_key not in original_path:
            continue
        if (
            not force_include_history
            and not bool(cfg.get("use_pre_onset_as_normal_history", False))
        ):
            return -1
        split_idx = _find_time_split_boundary(original_path, cfg["boundary"])
        if 0 < split_idx < len(fd.time):
            return split_idx
        return -1
    return -1


def _slice_filedata_segment(
    f: FileData, start: int, end: int, name_suffix: str = ""
) -> FileData:
    return FileData(
        name=f.name + name_suffix,
        time=f.time[start:end].copy(),
        x0=f.x0[start:end].copy(),
        x1=f.x1[start:end].copy(),
        x0_cols=f.x0_cols,
        x1_cols=f.x1_cols,
        raw_x0_cols=f.raw_x0_cols,
        x0_mean=f.x0_mean,
        x0_std=f.x0_std,
        x0_baseline=f.x0_baseline,
        x1_mean=f.x1_mean,
        x1_std=f.x1_std,
        original_path=f.original_path,
        ecm_temperature=(
            None if f.ecm_temperature is None
            else np.asarray(f.ecm_temperature[start:end]).copy()
        ),
        ecm_temperature_col=f.ecm_temperature_col,
    )


# =========================
# Optional direct-output mode
# =========================
# Default is off. Set to True and point POMAE_SAVED_MODEL_PATH to a .pth file to skip training
# and directly generate evaluation/plot outputs from a trained model.
# ★ 注意：模型架构已更新（新增 LayerNorm/Dropout），旧 .pth 文件不兼容。
#    需要设置 USE_SAVED_MODEL_ONLY=False 并重新训练。
USE_SAVED_MODEL_ONLY = False
SAVED_MODEL_PTH = os.environ.get("POMAE_SAVED_MODEL_PATH", "")


def _arrays_from_window_rows(rows: List[Dict]) -> Tuple[List[int], List[int], List[float]]:
    """Extract y_true, y_pred, and scores from window-level result rows."""
    y_true = [int(r.get("window_true_label", 0)) for r in rows]
    y_pred = [1 if str(r.get("pred", "")).strip() == "异常" else 0 for r in rows]
    scores = [float(r.get("score", 0.0)) for r in rows]
    return y_true, y_pred, scores


def _arrays_from_results(
    rows: List[Dict], positive_labels: set, pred_key: str = "pred"
) -> Tuple[List[int], List[int], List[float]]:
    """Extract y_true, y_pred, and scores from file-level result rows."""
    y_true = [1 if str(r.get("label", "")) in positive_labels else 0 for r in rows]
    y_pred = [1 if str(r.get(pred_key, "")) == "异常" else 0 for r in rows]
    scores = [float(r.get("score", 0.0)) for r in rows]
    return y_true, y_pred, scores


def _binary_metrics_summary(
    name: str, y_true: List[int], y_pred: List[int], scores: List[float]
) -> Dict:
    """Binary metrics for fault diagnosis, with Fault/Abnormal fixed as positive class."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    tp = int(((y_true_arr == 1) & (y_pred_arr == 1)).sum())
    tn = int(((y_true_arr == 0) & (y_pred_arr == 0)).sum())
    fp = int(((y_true_arr == 0) & (y_pred_arr == 1)).sum())
    fn = int(((y_true_arr == 1) & (y_pred_arr == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true_arr) if len(y_true_arr) > 0 else 0.0
    auc_value = np.nan
    if len(set(int(y) for y in y_true)) >= 2:
        try:
            from sklearn.metrics import roc_auc_score
            auc_value = float(roc_auc_score(y_true, scores))
        except Exception:
            auc_value = np.nan

    return {
        "dataset": name,
        "positive_class": "Fault/Abnormal (1)",
        "negative_class": "Normal (0)",
        "n_samples": int(len(y_true_arr)),
        "n_fault_true": int((y_true_arr == 1).sum()),
        "n_normal_true": int((y_true_arr == 0).sum()),
        "tp_fault": tp,
        "fp_fault": fp,
        "fn_fault": fn,
        "tn_normal": tn,
        "precision_fault": precision,
        "recall_fault": recall,
        "sensitivity_detection_rate": recall,
        "false_negative_rate": false_negative_rate,
        "specificity_normal": specificity,
        "false_positive_rate": false_positive_rate,
        "balanced_accuracy": 0.5 * (recall + specificity),
        "f1_fault": f1,
        "accuracy": accuracy,
        "auc_fault_score": auc_value,
        "_diag_tpr_at_tau": (tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "_diag_fpr_at_tau": (fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
    }


def _load_history_from_checkpoint(ckpt_path: str, device: torch.device) -> Dict[str, List[float]]:
    """Load training history from a checkpoint saved by this script, if present."""
    if not ckpt_path or not os.path.exists(ckpt_path):
        return {}
    try:
        raw = _torch_load_checkpoint(ckpt_path, device)
    except Exception as exc:
        print(f"Could not read checkpoint history: {exc}")
        return {}
    if isinstance(raw, dict) and isinstance(raw.get("history"), dict):
        return raw["history"]
    return {}


def _torch_load_checkpoint(ckpt_path: str, device: torch.device):
    """Load checkpoints across PyTorch versions, including metadata with numpy arrays."""
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(ckpt_path, map_location=device)


def _stats_to_checkpoint_dict(stats: NormStats) -> Dict[str, np.ndarray]:
    return {
        "x0_mean": np.asarray(stats.x0_mean),
        "x0_std": np.asarray(stats.x0_std),
        "x1_mean": np.asarray(stats.x1_mean),
        "x1_std": np.asarray(stats.x1_std),
    }


def _stats_from_checkpoint(value) -> NormStats:
    if isinstance(value, NormStats):
        return value
    if isinstance(value, dict):
        required = ("x0_mean", "x0_std", "x1_mean", "x1_std")
        if all(k in value for k in required):
            return NormStats(
                x0_mean=np.asarray(value["x0_mean"], dtype=np.float32),
                x0_std=np.asarray(value["x0_std"], dtype=np.float32),
                x1_mean=np.asarray(value["x1_mean"], dtype=np.float32),
                x1_std=np.asarray(value["x1_std"], dtype=np.float32),
            )
    raise ValueError("Checkpoint does not contain valid normalization stats.")


def _baseline_from_checkpoint(value) -> Dict[str, np.ndarray]:
    if isinstance(value, dict) and "median" in value:
        out = {"median": np.asarray(value["median"], dtype=np.float32)}
        if "iqr" in value:
            out["iqr"] = np.asarray(value["iqr"], dtype=np.float32)
        if "p95" in value:
            out["p95"] = np.asarray(value["p95"], dtype=np.float32)
        return out
    raise ValueError("Checkpoint does not contain a valid reconstruction baseline.")


def _load_checkpoint_metadata(ckpt_path: str, device: torch.device) -> Dict:
    """Load saved tau, recon_baseline and stats if the checkpoint contains them."""
    if not ckpt_path or not os.path.exists(ckpt_path):
        return {}
    try:
        raw = _torch_load_checkpoint(ckpt_path, device)
    except Exception as exc:
        print(f"Could not read checkpoint metadata: {exc}")
        return {}
    if not isinstance(raw, dict):
        return {}

    meta: Dict = {}
    if "tau" in raw and raw["tau"] is not None:
        try:
            meta["tau"] = float(raw["tau"])
        except Exception:
            print("Checkpoint tau is invalid; it will be ignored.")
    if "recon_baseline" in raw:
        try:
            meta["recon_baseline"] = _baseline_from_checkpoint(raw["recon_baseline"])
        except Exception as exc:
            print(f"Checkpoint reconstruction baseline is invalid; it will be ignored: {exc}")
    if "stats" in raw:
        try:
            meta["stats"] = _stats_from_checkpoint(raw["stats"])
        except Exception as exc:
            print(f"Checkpoint normalization stats are invalid; they will be ignored: {exc}")
    return meta


def main():
    def str2bool(v):
        if isinstance(v, bool):
            return v
        s = str(v).strip().lower()
        if s in {"true", "1", "yes", "y"}:
            return True
        if s in {"false", "0", "no", "n"}:
            return False
        raise argparse.ArgumentTypeError("Expected True or False.")

    parser = argparse.ArgumentParser(description="Dynamic MC-AE early thermal-runaway diagnosis")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--z_dim", type=int, default=24)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--nll_weight", type=float, default=1.0)
    parser.add_argument("--weight_decay", type=float, default=1e-3,
                        help="★ 泛化修复：权重衰减从 1e-4 提升到 1e-3，增强 L2 正则化")
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="★ 泛化修复：Dropout 从 0.1 提升到 0.2")
    parser.add_argument("--anneal_function", type=str, default="linear",
                        choices=["logistic", "linear", "constant", "adaptive"])
    parser.add_argument("--k", type=float, default=0.0025)
    parser.add_argument("--x0_steps", type=float, default=500.0)
    parser.add_argument("--anneal0", type=float, default=0.2)
    parser.add_argument("--noise_scale", type=float, default=0.01)
    parser.add_argument("--input_noise_std", type=float, default=0.01,
                        help="★ 泛化修复：训练时对 x0/x1 添加高斯噪声标准差（z-score 空间）。"
                             "0.0=关闭。推荐 0.005~0.02，模拟传感器噪声增强泛化性。")
    parser.add_argument("--physics_regularization_weight", type=float, default=0.05,
                        help="Bounded ECM regularization strength after EMA scale matching. "
                             "ECM remains auxiliary; recommended range: 0.02-0.10.")
    parser.add_argument("--physics_warmup_epochs", type=int, default=10,
                        help="Epochs used to ramp ECM regularization from zero to its target weight.")
    parser.add_argument("--max_physics_fraction", type=float, default=0.10,
                        help="Maximum ECM loss contribution relative to the EMA reconstruction/KL loss.")
    parser.add_argument("--ecm_absolute_voltage_weight", type=float, default=1.0)
    parser.add_argument("--ecm_ocv_regularization_weight", type=float, default=0.01)
    parser.add_argument(
        "--ecm_ocv_update_mode", type=str, default="rest_only",
        choices=["global", "rest_only", "frozen"],
        help="Route learned OCV gradients globally, only at rest, or freeze them.",
    )
    parser.add_argument("--ecm_ocv_rest_loss_weight", type=float, default=1.0)
    parser.add_argument("--ecm_ocv_rest_min_steps", type=int, default=30)
    parser.add_argument(
        "--initialize_ocv_soc_temperature",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=("Initialize the bounded OCV-SOC-temperature residual from stable "
              "rest points in normal training files only."),
    )
    parser.add_argument("--ecm_ocv_init_rest_current", type=float, default=0.1)
    parser.add_argument("--ecm_rest_current_floor", type=float, default=0.5)
    parser.add_argument("--ecm_checkpoint_weight", type=float, default=0.25)
    parser.add_argument("--ecm_learning_rate_multiplier", type=float, default=2.0)
    parser.add_argument("--ocv_learning_rate_multiplier", type=float, default=10.0)
    parser.add_argument(
        "--ecm_refine_epochs", type=int, default=0,
        help=("Experimental ECM-only refinement epochs after joint training; "
              "0 disables it until held-out forward-simulation validation passes."),
    )
    parser.add_argument(
        "--ecm_refine_lr", type=float, default=2e-4,
        help="Learning rate for the frozen-anomaly ECM refinement stage.",
    )
    parser.add_argument(
        "--ecm_refine_continuous", action=argparse.BooleanOptionalAction,
        default=True,
        help="Use chronological full-file raw-voltage refinement with carried RC state.",
    )
    parser.add_argument("--ecm_refine_chunk_size", type=int, default=512)
    parser.add_argument("--ecm_refine_param_smooth_tau_s", type=float, default=30.0)
    parser.add_argument("--ecm_refine_dv_weight", type=float, default=0.2)
    parser.add_argument("--ecm_refine_huber_delta_v", type=float, default=0.05)
    parser.add_argument("--ecm_refine_max_impedance_fraction", type=float, default=0.5)
    parser.add_argument("--ecm_refine_mse_weight", type=float, default=0.25)
    parser.add_argument(
        "--ecm_refine_tail_weight", type=float, default=0.0,
        help="Weight for the largest within-file raw-voltage errors.",
    )
    parser.add_argument("--ecm_refine_tail_fraction", type=float, default=0.10)
    parser.add_argument("--ecm_refine_file_tail_weight", type=float, default=0.0)
    parser.add_argument("--ecm_refine_file_tail_fraction", type=float, default=0.25)
    parser.add_argument(
        "--ecm_refine_max_validation_worsening", type=float, default=0.0,
        help="Maximum allowed increase of worst per-file ECM validation MSE.",
    )
    parser.add_argument(
        "--ecm_refine_low_soc_rest_weight", type=float, default=1.0,
        help="Extra weight for stable-rest raw ECM samples below the SOC threshold.",
    )
    parser.add_argument("--ecm_refine_low_soc_rest_threshold", type=float, default=0.15)
    parser.add_argument(
        "--ecm_refine_ocv_update_mode", type=str, default="rest_only",
        choices=["global", "rest_only", "frozen"],
        help="OCV gradient routing during ECM-only refinement.",
    )
    parser.add_argument(
        "--ecm_refine_use_fault_calibration", action=argparse.BooleanOptionalAction,
        default=False,
        help=("Use reserved validation-fault experiments only for the frozen-anomaly "
              "ECM branch; test-fault experiments remain held out."),
    )
    parser.add_argument(
        "--enable_ecm_temperature", action=argparse.BooleanOptionalAction,
        default=True,
        help="Use raw cell temperature only in the ECM branch.",
    )
    parser.add_argument("--p", type=float, default=0.1)
    parser.add_argument("--p_grid", default="0.05,0.1,0.2")
    parser.add_argument("--max_fp_rate", type=float, default=0.02)
    parser.add_argument("--normal_split_mode", type=str, default="mixed_temp",
                        choices=["mixed_temp", "custom_5deg_stratified", "custom_5deg_aging", "file", "temporal"],
                        help="★ 泛化修复：默认 mixed_temp 将部分 5°C 数据纳入训练集。"
                             "mixed_temp: 50%% 5°C 训练 + 50%% 测试；"
                             "custom_5deg_*: 全部 5°C 隔离到测试集（旧行为）。")
    parser.add_argument("--calibrate_tau_with_pre_onset", type=str2bool, default=False,
                        help="Use annotated pre-onset fault-file windows as known-normal "
                             "calibration data for tau: True/False.")
    parser.add_argument("--pre_onset_tau_quantile", type=float, default=0.95,
                        help="Quantile of pre-onset known-normal window scores used as "
                             "a lower bound for tau. Use 0.95 for 95%%.")
    parser.add_argument("--include_pre_onset_normal_history", type=str2bool, default=True,
                        help="Split configured historical pre-onset fault-file prefixes "
                             "into the normal training/validation pool: True/False.")
    parser.add_argument("--force_include_pre_onset_normal_history", type=str2bool, default=False,
                        help="Diagnostic only: include configured pre-onset prefixes even "
                             "when their config disables history usage.")
    parser.add_argument("--tau_normal_val_quantile", type=float, default=0.999,
                        help="★ 验证集正常数据分位数，主导 tau 计算（非训练集）。"
                             "默认 P99.9：仅 0.1%% 验证窗口可超过 tau。"
                             "训练集统计仅作下限兜底。")
    parser.add_argument("--tau_train_sigma", type=float, default=3.0,
                        help="Training-normal sigma multiplier for tau fallback/calibration.")
    parser.add_argument("--tau_safety_multiplier", type=float, default=1.05,
                        help="Multiply automatically calibrated tau by this factor. "
                             "Default 1.05 makes tau slightly more conservative.")
    parser.add_argument("--score_baseline_key", type=str, default="p95",
                        choices=["median", "p95"],
                        help="Reconstruction baseline denominator used for scoring.")
    parser.add_argument("--score_mode", type=str, default="level",
                        choices=["level", "window_delta_vp", "window_delta_all"],
                        help="Reconstruction scoring mode. level is the original "
                             "reconstruction-error scoring rule. window_delta_vp scores "
                             "voltage and pressure by within-window relative change, "
                             "while keeping impedance/phase in level space.")
    parser.add_argument("--min_consecutive_exceedance", type=int, default=5,
                        help="Minimum consecutive over-threshold windows required "
                             "before reporting window-level abnormality.")
    parser.add_argument("--fault_val_ratio", type=float, default=0.2)
    parser.add_argument("--val_batch_size", type=int, default=None)
    parser.add_argument("--early_stop", type=str2bool, default=True,
                        help="Enable early stopping: True/False.")
    parser.add_argument("--disable_early_stop", action="store_true",
                        help="Deprecated alias for --early_stop False.")
    parser.add_argument("--early_stop_patience", type=int, default=10)
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--pretrained_path", type=str, default=None)
    parser.add_argument("--saved_model_path", type=str, default=None,
                        help="Load a trained .pth model and skip training; only generate outputs.")
    parser.add_argument("--strict_load", action="store_true")
    parser.add_argument("--plot_fused_all_features", action="store_true")
    parser.add_argument("--plot_fitting_accuracy", type=lambda x: x.lower() != "false", default=True,
                        help="生成拟合精度密度散点图 (True/False, 默认 False)")
    parser.add_argument("--plot_reconstruction_curves", type=lambda x: x.lower() != "false", default=True,
                        help="生成重构曲线对比图 (True/False, 默认 False)")
    parser.add_argument("--plot_physics_params", type=lambda x: x.lower() != "false", default=True,
                        help="生成物理参数收敛图 (True/False, 默认 True)")
    parser.add_argument("--enable_physics_plots", type=lambda x: x.lower() != "false", default=True,
                        help="启用逐文件 ECM 拟合图/参数对比图 (True/False, 默认 True，耗时较长)")
    parser.add_argument("--max_ecm_fit_files", type=int, default=None,
                        help="Maximum number of files for per-file ECM voltage/impedance fit plots. "
                             "Default: all files. Set 1 to generate only one voltage plot and one impedance plot.")
    parser.add_argument("--ecm_fit_plots_only", type=lambda x: x.lower() != "false", default=False,
                        help="Only generate per-file ECM voltage/impedance fit plots; skip ECM parameter summaries and bean plot.")
    parser.add_argument("--plot_tsne", type=lambda x: x.lower() != "false", default=True,
                        help="生成 t-SNE 可视化图 (True/False, 默认 False)")
    parser.add_argument("--max_tsne_samples", type=int, default=0,
                        help="Deprecated: t-SNE now always uses all windows.")
    parser.add_argument("--tsne_target_splits", type=str, default="validation,test",
                        help="Comma-separated fault splits for per-target t-SNE plots: "
                             "validation,test. Use validation to draw only validation fault targets.")
    parser.add_argument("--enable_ds_fusion", type=lambda x: x.lower() != "false", default=True,
                        help="Enable slow D-S post-hoc fusion analysis and plots (True/False).")
    parser.add_argument("--disable_decoder_z_injection", action="store_true")
    parser.add_argument("--use_compressed_fusion", action="store_true")
    parser.add_argument("--use_seq_static_encoder", action="store_true")
    parser.add_argument("--clamp_logvar_in_reparam", action="store_true")
    parser.add_argument("--noncausal_despike", action="store_true")
    parser.add_argument("--noncausal_score_smoothing", action="store_true")
    parser.add_argument("--strict_causal_preprocess", action="store_true")
    parser.add_argument("--fault_onset_csv", type=str, default=None)
    args = parser.parse_args()
    args.tau = None
    tau_provided_by_user = False
    enable_early_stop = bool(args.early_stop) and not args.disable_early_stop
    if enable_early_stop and args.early_stop_patience <= 0:
        raise ValueError("--early_stop_patience must be > 0 unless --disable_early_stop is set.")
    if args.physics_regularization_weight < 0.0:
        raise ValueError("--physics_regularization_weight must be >= 0.")
    if args.physics_warmup_epochs < 0:
        raise ValueError("--physics_warmup_epochs must be >= 0.")
    if not 0.0 <= args.max_physics_fraction <= 1.0:
        raise ValueError("--max_physics_fraction must be in [0, 1].")
    if args.ecm_ocv_rest_min_steps < 1:
        raise ValueError("--ecm_ocv_rest_min_steps must be >= 1.")
    if args.ecm_refine_epochs < 0:
        raise ValueError("--ecm_refine_epochs must be >= 0.")
    if args.ecm_refine_lr < 0.0:
        raise ValueError("--ecm_refine_lr must be >= 0.")
    if args.ecm_refine_chunk_size < 1:
        raise ValueError("--ecm_refine_chunk_size must be >= 1.")
    if args.ecm_refine_param_smooth_tau_s < 0.0:
        raise ValueError("--ecm_refine_param_smooth_tau_s must be >= 0.")
    if args.ecm_refine_dv_weight < 0.0:
        raise ValueError("--ecm_refine_dv_weight must be >= 0.")
    if args.ecm_refine_huber_delta_v <= 0.0:
        raise ValueError("--ecm_refine_huber_delta_v must be > 0.")
    if args.ecm_refine_max_impedance_fraction < 0.0:
        raise ValueError("--ecm_refine_max_impedance_fraction must be >= 0.")
    if args.ecm_refine_mse_weight < 0.0:
        raise ValueError("--ecm_refine_mse_weight must be >= 0.")
    if args.ecm_refine_tail_weight < 0.0:
        raise ValueError("--ecm_refine_tail_weight must be >= 0.")
    if not 0.0 < args.ecm_refine_tail_fraction <= 1.0:
        raise ValueError("--ecm_refine_tail_fraction must be in (0, 1].")
    if args.ecm_refine_file_tail_weight < 0.0:
        raise ValueError("--ecm_refine_file_tail_weight must be >= 0.")
    if not 0.0 < args.ecm_refine_file_tail_fraction <= 1.0:
        raise ValueError("--ecm_refine_file_tail_fraction must be in (0, 1].")
    if args.ecm_refine_max_validation_worsening < 0.0:
        raise ValueError("--ecm_refine_max_validation_worsening must be >= 0.")
    if args.ecm_refine_low_soc_rest_weight < 1.0:
        raise ValueError("--ecm_refine_low_soc_rest_weight must be >= 1.")
    if not 0.0 <= args.ecm_refine_low_soc_rest_threshold <= 1.0:
        raise ValueError("--ecm_refine_low_soc_rest_threshold must be in [0, 1].")
    for name in (
        "ecm_absolute_voltage_weight", "ecm_ocv_regularization_weight",
        "ecm_ocv_rest_loss_weight", "ecm_rest_current_floor",
        "ecm_checkpoint_weight", "ecm_learning_rate_multiplier",
        "ocv_learning_rate_multiplier",
    ):
        if getattr(args, name) < 0.0:
            raise ValueError(f"--{name} must be >= 0.")
    saved_model_path = args.saved_model_path
    if USE_SAVED_MODEL_ONLY:
        if not SAVED_MODEL_PTH:
            raise ValueError("USE_SAVED_MODEL_ONLY=True, but SAVED_MODEL_PTH is empty.")
        saved_model_path = SAVED_MODEL_PTH

    # 输出目录（带时间戳）
    timestamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
    if saved_model_path and args.out_dir == "outputs":
        args.out_dir = f"outputs_from_model_{timestamp}"
    elif args.pretrained_path and args.out_dir == "outputs":
        args.out_dir = f"outputs_finetuned_{timestamp}"
    elif args.out_dir == "outputs":
        args.out_dir = f"outputs_{timestamp}"
    else:
        args.out_dir = f"{args.out_dir}_{timestamp}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    saved_checkpoint_metadata = (
        _load_checkpoint_metadata(saved_model_path, device)
        if saved_model_path else {}
    )

    root = args.root
    interpolation_direction = "forward" if args.strict_causal_preprocess else "both"
    enable_global_clip = not args.strict_causal_preprocess
    fault_onset_map = _read_fault_onset_map(args.fault_onset_csv)
    if fault_onset_map:
        print(f"Loaded fault onset annotations: {len(fault_onset_map)} entries")

    # 加载文件
    normal_files = find_normal_files(root)
    fault_files = find_fault_files(root)
    val_fault_files, test_fault_files = split_fault_files(
        fault_files, val_ratio=args.fault_val_ratio
    )
    print(f"Normal files (total): {len(normal_files)}")
    print(f"Fault files for validation: {len(val_fault_files)}")
    print(f"Fault files for testing: {len(test_fault_files)}")

    if not normal_files:
        print("No normal files found for training. Exit.")
        return

    data_files: List[FileData] = []
    x1_cols_first = None
    x0_cols_first = None

    print("Loading all normal files...")
    for p in tqdm(normal_files) if tqdm else normal_files:
        fd = load_file(
            p, x1_cols_first, x0_cols_first,
            causal_despike=not args.noncausal_despike,
            interpolation_direction=interpolation_direction,
            enable_global_clip=enable_global_clip,
        )
        if x1_cols_first is None:
            x1_cols_first = fd.x1_cols
            x0_cols_first = fd.x0_cols
        data_files.append(fd)

    print(f"Loaded {len(data_files)} normal files (total).")

    # 加载故障数据
    fault_data_files: List[FileData] = []
    val_fault_data_files: List[FileData] = []
    pre_onset_normal_history: List[FileData] = []
    if test_fault_files:
        print("Loading fault (test) files...")
        for p in tqdm(test_fault_files) if tqdm else test_fault_files:
            fd = load_file(
                p, x1_cols_first, x0_cols_first,
                causal_despike=not args.noncausal_despike,
                interpolation_direction=interpolation_direction,
                enable_global_clip=enable_global_clip,
            )
            # 自动标注故障起始时间（不修改训练数据，仅用于评估时修正窗口标签）
            _auto_populate_fault_onset(p, fd, fault_onset_map)
            if args.include_pre_onset_normal_history:
                split_idx = _configured_time_split_idx(
                    p, fd,
                    force_include_history=args.force_include_pre_onset_normal_history,
                )
                if split_idx > args.seq_len:
                    pre_onset_normal_history.append(
                        _slice_filedata_segment(
                            fd, 0, split_idx,
                            name_suffix="[historical_pre_onset_normal]",
                        )
                    )
            fault_data_files.append(fd)
    if val_fault_files:
        print("Loading fault (validation) files...")
        for p in tqdm(val_fault_files) if tqdm else val_fault_files:
            fd = load_file(
                p, x1_cols_first, x0_cols_first,
                causal_despike=not args.noncausal_despike,
                interpolation_direction=interpolation_direction,
                enable_global_clip=enable_global_clip,
            )
            _auto_populate_fault_onset(p, fd, fault_onset_map)
            if args.include_pre_onset_normal_history:
                split_idx = _configured_time_split_idx(
                    p, fd,
                    force_include_history=args.force_include_pre_onset_normal_history,
                )
                if split_idx > args.seq_len:
                    pre_onset_normal_history.append(
                        _slice_filedata_segment(
                            fd, 0, split_idx,
                            name_suffix="[historical_pre_onset_normal]",
                        )
                    )
            val_fault_data_files.append(fd)
    if fault_onset_map:
        print(f"  → 故障起始时间标注: {len(fault_onset_map)} 条记录（含自动标注）")

    # 预处理（对齐）
    if pre_onset_normal_history:
        data_files.extend(pre_onset_normal_history)
        print(
            f"Added {len(pre_onset_normal_history)} configured historical pre-onset "
            f"normal segment(s) to the normal data pool "
            f"({sum(len(f.x0) for f in pre_onset_normal_history):,} points)."
        )

    data_files = _align_response_to_zero(data_files)
    fault_data_files = _align_response_to_zero(fault_data_files)
    val_fault_data_files = _align_response_to_zero(val_fault_data_files)

    # ★ 数据泄露修复：先按时序划分训练/验证/测试，再仅用训练集计算归一化统计量。
    #    搁置段检测使用原始电流幅值的分位数阈值（无需归一化），避免信息泄露。
    #    首先将原始对齐数据（未归一化）直接传入后续的搁置段提取与划分流程；
    #    划分完成后仅以 train_data 计算 stats，再统一归一化全部数据。
    all_normal_data_raw = data_files  # 对齐但未归一化
    test_fault_data_raw = fault_data_files
    val_fault_data_raw = val_fault_data_files

    # 提前推断特征索引（搁置检测需要 current_idx，infer_feature_kind 已在顶部导入）
    x0_cols = all_normal_data_raw[0].x0_cols if all_normal_data_raw else []
    x1_cols = all_normal_data_raw[0].x1_cols if all_normal_data_raw else []
    current_idx = next((i for i, c in enumerate(x1_cols) if infer_feature_kind(c) == "current"), 0)

    # ---- 提取每个文件末端的搁置段，统一追加到训练集 ----
    def _slice_filedata(f: FileData, start: int, end: int, name_suffix: str = "") -> FileData:
        return FileData(
            name=f.name + name_suffix, time=f.time[start:end].copy(),
            x0=f.x0[start:end].copy(), x1=f.x1[start:end].copy(),
            x0_cols=f.x0_cols, x1_cols=f.x1_cols,
            raw_x0_cols=f.raw_x0_cols,
            x0_mean=f.x0_mean, x0_std=f.x0_std, x0_baseline=f.x0_baseline,
            x1_mean=f.x1_mean, x1_std=f.x1_std,
            original_path=f.original_path,
            ecm_temperature=(
                None if f.ecm_temperature is None
                else np.asarray(f.ecm_temperature[start:end]).copy()
            ),
            ecm_temperature_col=f.ecm_temperature_col,
        )

    # ★ 数据泄露修复：使用原始电流幅值的分位数阈值（无需 z-score 归一化），
    #    避免在划分前引入验证/测试集统计信息。低分位数对应搁置段（I≈0），
    #    高分位数对应动态段，取 P8×1.5 作为自适应分界。
    REST_MIN_LENGTH = 20                # 最少连续搁置点数
    REST_SUSTAINED_DYNAMIC = 10         # 反向扫描连续非搁置点数
    all_cur_abs = np.concatenate([np.abs(f.x1[:, current_idx]) for f in all_normal_data_raw])
    REST_CURRENT_THRESHOLD = max(
        float(np.percentile(all_cur_abs, 8)) * 1.5,
        float(args.ecm_rest_current_floor),
    )
    print(f"Resting current threshold (raw, P8×1.5): {REST_CURRENT_THRESHOLD:.4f} A")

    resting_tails: List[FileData] = []
    dynamic_normal_data: List[FileData] = []

    for f in all_normal_data_raw:
        cur = f.x1[:, current_idx]
        n = len(cur)
        if n < REST_MIN_LENGTH + REST_SUSTAINED_DYNAMIC:
            dynamic_normal_data.append(f)
            continue

        # 平滑 |current| 避免噪声误判（纯 numpy 滑动平均）
        window = np.ones(5) / 5.0
        cur_abs_smooth = np.convolve(np.abs(cur), window, mode="same")

        # 从末尾反向扫描，找搁置→动态的转折点
        rest_start = n
        consecutive_dynamic = 0
        for i in range(n - 1, -1, -1):
            if cur_abs_smooth[i] > REST_CURRENT_THRESHOLD:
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
            resting_tails.append(_slice_filedata(f, rest_start, n, name_suffix="[resting_tail]"))
        else:
            dynamic_normal_data.append(f)

    if resting_tails:
        total_rest = sum(len(r.x0) for r in resting_tails)
        print(f"Extracted {len(resting_tails)} resting tails "
              f"({total_rest:,} points), will append to training set.")
    else:
        print("No resting tails detected — all data appears dynamic.")

    # 动态部分按时序 70:15:15 划分
    if args.normal_split_mode == "custom_5deg_stratified":
        train_data, val_normal_data, test_normal_data = split_files_custom_5deg_stratified(
            dynamic_normal_data, val_ratio=0.15,
        )
    elif args.normal_split_mode == "custom_5deg_aging":
        train_data, val_normal_data, test_normal_data = split_files_custom_5deg_aging(
            dynamic_normal_data, val_ratio=0.15,
        )
    elif args.normal_split_mode == "mixed_temp":
        train_data, val_normal_data, test_normal_data = split_files_mixed_temp(
            dynamic_normal_data, val_ratio=0.15, test_5deg_ratio=0.5,
        )
    elif args.normal_split_mode == "file":
        train_data, val_normal_data, test_normal_data = split_files_by_file(
            dynamic_normal_data, train_ratio=0.7, val_ratio=0.15, seed=42,
        )
    else:
        train_data, val_normal_data, test_normal_data = split_files_temporal(
            dynamic_normal_data, train_ratio=0.7, val_ratio=0.15,
        )

    # 搁置段全部追加到训练集
    if resting_tails:
        train_data.extend(resting_tails)

    print(f"Normal split mode: {args.normal_split_mode}")
    print(f"After normal split - train files/points: {len(train_data)} / {sum(len(f.x0) for f in train_data):,}")
    print(f"After normal split - val files/points:   {len(val_normal_data)} / {sum(len(f.x0) for f in val_normal_data):,}")
    print(f"After normal split - test files/points:  {len(test_normal_data)} / {sum(len(f.x0) for f in test_normal_data):,}")
    if args.normal_split_mode in {"custom_5deg_stratified", "custom_5deg_aging", "mixed_temp"}:
        print("Validation normal files:")
        for f in val_normal_data:
            print(f"  [VAL]  {f.name}")
        print("Test normal files:")
        for f in test_normal_data:
            print(f"  [TEST] {f.name}")

    # ★ 数据泄露修复核心：仅用训练集计算归一化统计量，再统一归一化全部数据
    if saved_model_path and "stats" in saved_checkpoint_metadata:
        stats = saved_checkpoint_metadata["stats"]
        print("Normalization stats loaded from checkpoint.")
    else:
        stats = compute_stats(train_data)
    train_data = apply_stats(train_data, stats)
    val_normal_data = apply_stats(val_normal_data, stats)
    test_normal_data = apply_stats(test_normal_data, stats)
    test_fault_data = apply_stats(test_fault_data_raw, stats)
    val_fault_data = apply_stats(val_fault_data_raw, stats)
    print(f"Normalization stats computed from train set only ({sum(len(f.x0) for f in train_data):,} points).")

    # DataLoader
    train_dataset = SeqDataset(
        train_data, args.seq_len, args.stride,
        include_file_baseline=True, include_ecm_temperature=True,
    )
    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = None
    if val_normal_data:
        val_dataset = SeqDataset(
            val_normal_data, args.seq_len, args.stride,
            include_file_baseline=True, include_ecm_temperature=True,
        )
        val_batch_size = args.val_batch_size or args.batch_size
        val_loader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False)

    x0_dim = train_data[0].x0.shape[1]
    x1_dim = train_data[0].x1.shape[1]
    print(f"x0_dim={x0_dim}, x1_dim={x1_dim}")
    print(f"x0 columns: {train_data[0].x0_cols}")
    print(f"x1 columns: {train_data[0].x1_cols}")

    # 推断特征索引（已在上方导入，此处直接使用）
    x0_cols = train_data[0].x0_cols
    x1_cols = train_data[0].x1_cols
    voltage_idx = next((i for i, c in enumerate(x0_cols) if infer_feature_kind(c) == "voltage"), 0)
    impedance_idx = next((i for i, c in enumerate(x0_cols) if infer_feature_kind(c) == "rez"), -1)
    soc_idx = next((i for i, c in enumerate(x1_cols) if infer_feature_kind(c) == "soc"), -1)
    current_idx = next((i for i, c in enumerate(x1_cols) if infer_feature_kind(c) == "current"), 0)

    # 构建多频点阻抗映射 {freq_hz: x0_col_index}（本数据包仅含 100Hz 阻抗）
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

    print(f"Feature indices - voltage: {voltage_idx}, impedance: {impedance_idx}, soc: {soc_idx}, current: {current_idx}")
    print(f"Impedance map: {impedance_map}")
    # ★ 诊断：SOC 索引为 -1 将导致所有 ECM 前向仿真图无法生成
    if soc_idx < 0:
        print("[DIAG] WARNING: SOC index is -1 (SOC column not found in x1_cols).")
        print("       All per-file ECM forward simulation plots will be SKIPPED.")
        print(f"       x1_cols = {x1_cols}")
        print(f"       x0_cols = {x0_cols}")

    model = PhysicalMCAE(
        x0_dim, x1_dim,
        x0_cols=x0_cols,
        x1_cols=x1_cols,
        hidden_dim=args.hidden_dim,
        z_dim=args.z_dim,
        num_layers=args.num_layers,
        noise_scale=args.noise_scale,
        dropout=args.dropout,
        soc_idx=soc_idx,
        current_idx=current_idx,
        voltage_idx=voltage_idx,
        impedance_idx=impedance_idx,
        impedance_map=impedance_map if impedance_map else None,
        use_physics_temperature=args.enable_ecm_temperature,
    ).to(device)

    # 注册归一化统计量（物理解码器需要量纲信息）
    model.set_normalization_stats(
        stats.x0_mean, stats.x0_std,
        stats.x1_mean, stats.x1_std,
    )

    if args.pretrained_path:
        load_pretrained_weights(model, args.pretrained_path, device, strict=args.strict_load)

    ocv_initialization_state: Dict[str, object] = {"enabled": False}
    if (
        not saved_model_path
        and args.initialize_ocv_soc_temperature
        and args.enable_ecm_temperature
    ):
        ocv_initialization_state = initialize_ocv_soc_temperature_from_files(
            model,
            train_data,
            rest_current_threshold=args.ecm_ocv_init_rest_current,
            min_rest_steps=args.ecm_ocv_rest_min_steps,
        )
        print(f"OCV-SOC-T initialization: {ocv_initialization_state}")

    os.makedirs(args.out_dir, exist_ok=True)

    # ★ 多 GPU 并行：仅训练阶段包装 nn.DataParallel，推理/评估使用原始模型
    #    DataParallel 将 batch 拆分到各 GPU 并行计算 → 梯度聚合，有效 batch 不变
    #    结果与单卡完全一致（MSE/KL 均为 mean 规约，拆分再平均 = 整体平均）
    n_gpus = torch.cuda.device_count()
    use_data_parallel = (n_gpus > 1) and (not saved_model_path)
    if use_data_parallel:
        print(f"Wrapping model with nn.DataParallel across {n_gpus} GPUs for training.")
        model = torch.nn.DataParallel(model)
        # DataParallel 下 model.ecm 需通过 model.module.ecm 访问；
        # training.py 中 hasattr(model, "ecm") 和 getattr 会自动转发，无需修改

    if saved_model_path:
        # ★ 修复：加载预训练模型前先解包 DataParallel（若有），
        #   确保 model 是原始 PhysicalMCAE 而非包装后的 DataParallel，
        #   否则 hasattr(model, "simulate_full_sequence") 等检查可能失败
        if use_data_parallel and isinstance(model, torch.nn.DataParallel):
            model = model.module
            use_data_parallel = False
            print("DataParallel unwrapped before loading saved model.")
        print(f"Loading trained model and skipping training: {saved_model_path}")
        load_pretrained_weights(model, saved_model_path, device, strict=args.strict_load)
        history = _load_history_from_checkpoint(saved_model_path, device)
        train_state: Dict = {"skipped_training": True}
        if not history:
            print("No training history found in checkpoint; loss convergence plots will be skipped.")
        print("Training skipped. Generating outputs from loaded model.")
    else:
        print("Training Physical MC-AE...")
        history, train_state = train_model(
            model, loader, device,
            epochs=args.epochs, lr=args.lr,
            weight_decay=args.weight_decay,
            noise_scale=args.noise_scale,
            input_noise_std=args.input_noise_std,
            phys_weight=args.physics_regularization_weight,
            physics_warmup_epochs=args.physics_warmup_epochs,
            max_physics_fraction=args.max_physics_fraction,
            phys_absolute_voltage_weight=args.ecm_absolute_voltage_weight,
            phys_ocv_regularization_weight=args.ecm_ocv_regularization_weight,
            ocv_update_mode=args.ecm_ocv_update_mode,
            ocv_rest_loss_weight=args.ecm_ocv_rest_loss_weight,
            ocv_rest_min_consecutive_steps=args.ecm_ocv_rest_min_steps,
            rest_current_threshold=REST_CURRENT_THRESHOLD,
            ecm_checkpoint_weight=args.ecm_checkpoint_weight,
            ecm_learning_rate_multiplier=args.ecm_learning_rate_multiplier,
            ocv_learning_rate_multiplier=args.ocv_learning_rate_multiplier,
            kl_k=args.k, kl_x0_steps=args.x0_steps, kl_anneal0=args.anneal0,
            checkpoint_dir=None, checkpoint_freq=1,
            val_loader=val_loader,
            enable_early_stop=enable_early_stop,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_delta=args.early_stop_min_delta,
        )
        train_state["ocv_soc_temperature_initialization"] = ocv_initialization_state

        if train_state.get("stopped_early", False):
            print(f"Training stopped early at epoch {train_state.get('stopped_epoch', 0)}.")
            print("Continuing with evaluation and exporting partial-training results...")
        else:
            print("Training done.")

        # ★ 训练结束后解除 DataParallel 包装，恢复原始模型用于推理/评估
        if use_data_parallel:
            model = model.module
            print("DataParallel unwrapped after training for inference.")

        if args.ecm_refine_epochs > 0:
            print("Refining ECM branch with anomaly encoder/decoder frozen...")
            refine_train_files = list(train_data)
            refine_val_files = list(val_normal_data)
            ecm_calibration_files: List[str] = []
            if args.ecm_refine_use_fault_calibration:
                for fault_file in val_fault_data:
                    split_index = int(np.floor(0.8 * len(fault_file.x0)))
                    split_index = max(args.seq_len, min(
                        len(fault_file.x0) - args.seq_len, split_index,
                    ))
                    if split_index < args.seq_len or len(fault_file.x0) - split_index < args.seq_len:
                        continue
                    refine_train_files.append(_slice_filedata_segment(
                        fault_file, 0, split_index, "[ecm_calibration_train]",
                    ))
                    refine_val_files.append(_slice_filedata_segment(
                        fault_file, split_index, len(fault_file.x0),
                        "[ecm_calibration_validation]",
                    ))
                    ecm_calibration_files.append(fault_file.name)
                print(
                    f"ECM fault calibration files: {len(ecm_calibration_files)}; "
                    f"held-out fault test files: {len(test_fault_data)}."
                )
            refine_train_dataset = SeqDataset(
                refine_train_files, args.seq_len, args.stride,
                include_file_baseline=True, include_ecm_temperature=True,
            )
            refine_loader = DataLoader(
                refine_train_dataset, batch_size=args.batch_size, shuffle=True,
            )
            refine_val_loader = None
            if refine_val_files:
                refine_val_dataset = SeqDataset(
                    refine_val_files, args.seq_len, args.stride,
                    include_file_baseline=True, include_ecm_temperature=True,
                )
                refine_val_loader = DataLoader(
                    refine_val_dataset,
                    batch_size=args.val_batch_size or args.batch_size,
                    shuffle=False,
                )
            ecm_refine_history, ecm_refine_state = refine_ecm_branch(
                model, refine_loader, device,
                epochs=args.ecm_refine_epochs,
                lr=args.ecm_refine_lr,
                weight_decay=0.0,
                val_loader=refine_val_loader,
                rest_current_threshold=REST_CURRENT_THRESHOLD,
                phys_absolute_voltage_weight=args.ecm_absolute_voltage_weight,
                phys_ocv_regularization_weight=args.ecm_ocv_regularization_weight,
                ocv_update_mode=args.ecm_refine_ocv_update_mode,
                ocv_rest_loss_weight=args.ecm_ocv_rest_loss_weight,
                ocv_rest_min_consecutive_steps=args.ecm_ocv_rest_min_steps,
                continuous_files=args.ecm_refine_continuous,
                continuous_chunk_size=args.ecm_refine_chunk_size,
                param_smooth_tau_s=args.ecm_refine_param_smooth_tau_s,
                continuous_dv_weight=args.ecm_refine_dv_weight,
                continuous_huber_delta_v=args.ecm_refine_huber_delta_v,
                continuous_max_impedance_fraction=args.ecm_refine_max_impedance_fraction,
                continuous_mse_weight=args.ecm_refine_mse_weight,
                continuous_tail_weight=args.ecm_refine_tail_weight,
                continuous_tail_fraction=args.ecm_refine_tail_fraction,
                continuous_file_tail_weight=args.ecm_refine_file_tail_weight,
                continuous_file_tail_fraction=args.ecm_refine_file_tail_fraction,
                max_validation_worsening=args.ecm_refine_max_validation_worsening,
                low_soc_rest_weight=args.ecm_refine_low_soc_rest_weight,
                low_soc_rest_threshold=args.ecm_refine_low_soc_rest_threshold,
            )
            history["ecm_refine_loss"] = ecm_refine_history["loss"]
            history["ecm_refine_voltage_mse"] = ecm_refine_history["voltage_mse"]
            history["ecm_refine_val_voltage_mse"] = ecm_refine_history["val_voltage_mse"]
            train_state["ecm_refinement"] = ecm_refine_state
            train_state["ecm_refinement"]["fault_calibration_files"] = ecm_calibration_files
            train_state["ecm_refinement"]["held_out_fault_test_files"] = [
                file_data.name for file_data in test_fault_data
            ]
            print(
                "ECM refinement done; anomaly reconstruction max change="
                f"{ecm_refine_state['anomaly_max_abs_change']:.3e}."
            )

    # ---- 计算正常数据的重构基线（v2 基线归一化评分）----
    checkpoint_score_mode = (
        saved_checkpoint_metadata.get("threshold_config", {}).get("score_mode")
        if saved_checkpoint_metadata else None
    )
    checkpoint_score_mode = checkpoint_score_mode or "level"
    can_reuse_checkpoint_baseline = (
        saved_model_path
        and "recon_baseline" in saved_checkpoint_metadata
        and str(checkpoint_score_mode) == str(args.score_mode)
    )
    if can_reuse_checkpoint_baseline:
        recon_baseline = saved_checkpoint_metadata["recon_baseline"]
        print("\nReconstruction baseline loaded from checkpoint.\n")
    else:
        if saved_model_path and "recon_baseline" in saved_checkpoint_metadata:
            print(
                "\nCheckpoint reconstruction baseline score_mode does not match "
                f"current score_mode={args.score_mode}; recomputing baseline.\n"
            )
        print("\nComputing reconstruction baseline from training data...")
        recon_baseline = compute_recon_baseline(
            model, train_data, args.seq_len, args.stride, device,
            score_mode=args.score_mode,
        )
        print("Baseline computed.\n")

    # 评分（传入 baseline 启用基线归一化）
    score_baseline = recon_baseline
    if args.score_baseline_key == "p95":
        if "p95" not in recon_baseline:
            raise ValueError("score_baseline_key='p95' requires recon_baseline['p95'].")
        score_baseline = dict(recon_baseline)
        score_baseline["median"] = np.asarray(recon_baseline["p95"], dtype=np.float32)
        print("Scoring baseline denominator: p95 reconstruction MSE.")
    else:
        print("Scoring baseline denominator: median reconstruction MSE.")

    normal_outs = [
        score_file(model, f, args.seq_len, args.stride, device,
                   causal_score_smoothing=not args.noncausal_score_smoothing,
                   baseline=score_baseline,
                   score_mode=args.score_mode)
        for f in train_data
    ]
    val_normal_outs = [
        score_file(model, f, args.seq_len, args.stride, device,
                   causal_score_smoothing=not args.noncausal_score_smoothing,
                   baseline=score_baseline,
                   score_mode=args.score_mode)
        for f in val_normal_data
    ] if val_normal_data else []
    test_normal_outs = [
        score_file(model, f, args.seq_len, args.stride, device,
                   causal_score_smoothing=not args.noncausal_score_smoothing,
                   baseline=score_baseline,
                   score_mode=args.score_mode)
        for f in test_normal_data
    ] if test_normal_data else []
    val_fault_outs = [
        score_file(model, f, args.seq_len, args.stride, device,
                   causal_score_smoothing=not args.noncausal_score_smoothing,
                   baseline=score_baseline,
                   score_mode=args.score_mode)
        for f in val_fault_data
    ] if val_fault_data else []
    fault_outs = [
        score_file(model, f, args.seq_len, args.stride, device,
                   causal_score_smoothing=not args.noncausal_score_smoothing,
                   baseline=score_baseline,
                   score_mode=args.score_mode)
        for f in test_fault_data
    ]

    p_grid = [float(x.strip()) for x in str(args.p_grid).split(",") if str(x).strip()]
    if not p_grid:
        p_grid = [args.p]

    # 阈值计算（v2 基线归一化：score ≤ 1.0 为正常水平）
    if (
        args.tau is None
        and saved_model_path
        and "tau" in saved_checkpoint_metadata
    ):
        print(
            f"checkpoint tau ignored for recalibration: "
            f"{float(saved_checkpoint_metadata['tau']):.6f}"
        )

    # =========================================================
    # ★ tau 计算：验证集正常数据主导，训练集仅作兜底
    #
    # 核心认识：纯训练数据无法预测 OOD 工况（如 5°C）的分数量级。
    # 验证集应包含温度多样性（mixed_temp 模式下验证集覆盖 25/50/75/100°C +
    # 老化数据），其高分位数自然反映模型对未见温度区间的泛化能力。
    # 若验证集为空，回退到训练集统计。
    # =========================================================
    if args.tau is None:
        # ---- 训练集统计（仅作参考下限）----
        all_train_window_errs = []
        for out in normal_outs:
            errs = np.asarray(out.get("errors", []), dtype=float)
            errs = errs[np.isfinite(errs)]
            if errs.size > 0:
                all_train_window_errs.append(errs)
        if all_train_window_errs:
            all_train_window_errs = np.concatenate(all_train_window_errs)
            train_mu = float(np.mean(all_train_window_errs))
            train_sigma = float(np.std(all_train_window_errs, ddof=1))
            train_p999 = float(np.quantile(all_train_window_errs, 0.999))
        else:
            train_mu, train_sigma, train_p999 = 1.0, 0.0, 1.0
        sigma_k = float(args.tau_train_sigma)
        tau_train = max(train_mu + sigma_k * train_sigma, train_p999) if train_sigma > 0 else train_p999
        n_train_files = len(normal_outs)
        n_train_windows = len(all_train_window_errs) if isinstance(all_train_window_errs, np.ndarray) else 0

        # ---- 验证集统计（主导 tau）----
        if val_normal_outs:
            val_normal_window_errs = []
            for out in val_normal_outs:
                errs = np.asarray(out.get("errors", []), dtype=float)
                errs = errs[np.isfinite(errs)]
                if errs.size > 0:
                    val_normal_window_errs.append(errs)
            if val_normal_window_errs:
                val_normal_window_errs = np.concatenate(val_normal_window_errs)
                q = float(args.tau_normal_val_quantile)
                if q > 1.0:
                    q = q / 100.0
                q = min(max(q, 0.0), 1.0)
                val_tau = float(np.quantile(val_normal_window_errs, q))
                # ★ 验证集主导：取验证集分位数，训练集 tau 仅作下限
                args.tau = float(max(val_tau, tau_train))
                n_val_files = len(val_normal_outs)
                n_val_windows = len(val_normal_window_errs)
                print(f"tau = {args.tau:.4f}  (validation-driven: "
                      f"val P{q*100:.1f}={val_tau:.4f} from {n_val_files} files/{n_val_windows} windows; "
                      f"train floor={tau_train:.4f} from {n_train_files} files/{n_train_windows} windows; "
                      f"train mu={train_mu:.4f}, sigma={train_sigma:.4f})")
                if val_tau > tau_train:
                    print(f"  ★ validation P{q*100:.1f} ({val_tau:.4f}) > "
                          f"training floor ({tau_train:.4f}) — 泛化边界由验证集确定")
            else:
                args.tau = float(tau_train)
                print(f"tau = {args.tau:.4f}  (training-only: validation windows empty; "
                      f"train mu={train_mu:.4f}, sigma={train_sigma:.4f}, "
                      f"P99.9={train_p999:.4f})")
        else:
            args.tau = float(tau_train)
            print(f"tau = {args.tau:.4f}  (training-only: no validation data; "
                  f"train mu={train_mu:.4f}, sigma={train_sigma:.4f}, "
                  f"P99.9={train_p999:.4f})")

    if args.calibrate_tau_with_pre_onset and fault_onset_map:
        pre_onset_scores = []

        def _append_pre_onset_scores(files: List[FileData], outs: List[Dict]) -> None:
            for f, out in zip(files, outs):
                onset_t = fault_onset_map.get(f.name)
                if onset_t is None:
                    onset_t = fault_onset_map.get(os.path.basename(f.name))
                if onset_t is None:
                    continue
                times = np.asarray(out.get("times", []), dtype=float)
                errors = np.asarray(out.get("errors", []), dtype=float)
                if times.size == 0 or errors.size == 0:
                    continue
                mask = (times < float(onset_t)) & np.isfinite(errors)
                if np.any(mask):
                    pre_onset_scores.append(errors[mask])

        _append_pre_onset_scores(test_fault_data, fault_outs)
        _append_pre_onset_scores(val_fault_data, val_fault_outs)

        if pre_onset_scores:
            q = float(args.pre_onset_tau_quantile)
            if q > 1.0:
                q = q / 100.0
            q = min(max(q, 0.0), 1.0)
            pre_onset_scores_arr = np.concatenate(pre_onset_scores)
            pre_onset_tau = float(np.quantile(pre_onset_scores_arr, q))
            old_tau = float(args.tau)
            args.tau = max(old_tau, pre_onset_tau)
            print(
                f"Pre-onset known-normal tau calibration: "
                f"q={q:.3f}, n={len(pre_onset_scores_arr)}, "
                f"pre_onset_tau={pre_onset_tau:.4f}, "
                f"old_tau={old_tau:.4f}, final_tau={args.tau:.4f}"
            )
        else:
            print(
                "Pre-onset tau calibration skipped: no annotated pre-onset "
                "window scores were found."
            )

    tau_safety_multiplier = float(args.tau_safety_multiplier)
    if np.isfinite(tau_safety_multiplier) and tau_safety_multiplier > 0 and tau_safety_multiplier != 1.0:
        old_tau = float(args.tau)
        args.tau = float(args.tau) * tau_safety_multiplier
        print(
            f"Tau safety multiplier applied: "
            f"old_tau={old_tau:.4f}, multiplier={tau_safety_multiplier:.4f}, "
            f"final_tau={args.tau:.4f}"
        )

    if not saved_model_path:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "history": history,
                "train_state": train_state,
                "tau": float(args.tau),
                "recon_baseline": {
                    k: np.asarray(v) for k, v in recon_baseline.items()
                },
                "stats": _stats_to_checkpoint_dict(stats),
                "model_config": {
                    "x0_dim": int(x0_dim),
                    "x1_dim": int(x1_dim),
                    "x0_cols": list(x0_cols),
                    "x1_cols": list(x1_cols),
                    "hidden_dim": int(args.hidden_dim),
                    "z_dim": int(args.z_dim),
                    "num_layers": int(args.num_layers),
                    "noise_scale": float(args.noise_scale),
                    "dropout": float(args.dropout),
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
                "regularization_config": {
                    "role": "bounded_shared_latent_regularizer",
                    "physics_regularization_weight": float(args.physics_regularization_weight),
                    "physics_warmup_epochs": int(args.physics_warmup_epochs),
                    "max_physics_fraction": float(args.max_physics_fraction),
                    "ecm_absolute_voltage_weight": float(args.ecm_absolute_voltage_weight),
                    "ecm_ocv_regularization_weight": float(args.ecm_ocv_regularization_weight),
                    "ecm_ocv_update_mode": str(args.ecm_ocv_update_mode),
                    "ecm_ocv_rest_loss_weight": float(args.ecm_ocv_rest_loss_weight),
                    "ecm_ocv_rest_min_steps": int(args.ecm_ocv_rest_min_steps),
                    "ecm_rest_current_floor": float(args.ecm_rest_current_floor),
                    "ecm_checkpoint_weight": float(args.ecm_checkpoint_weight),
                    "ecm_learning_rate_multiplier": float(args.ecm_learning_rate_multiplier),
                    "ocv_learning_rate_multiplier": float(args.ocv_learning_rate_multiplier),
                    "ecm_refine_epochs": int(args.ecm_refine_epochs),
                    "ecm_refine_lr": float(args.ecm_refine_lr),
                    "ecm_refine_continuous": bool(args.ecm_refine_continuous),
                    "ecm_refine_chunk_size": int(args.ecm_refine_chunk_size),
                    "ecm_refine_param_smooth_tau_s": float(args.ecm_refine_param_smooth_tau_s),
                    "ecm_refine_dv_weight": float(args.ecm_refine_dv_weight),
                    "ecm_refine_huber_delta_v": float(args.ecm_refine_huber_delta_v),
                    "ecm_refine_max_impedance_fraction": float(
                        args.ecm_refine_max_impedance_fraction
                    ),
                    "ecm_refine_mse_weight": float(args.ecm_refine_mse_weight),
                    "ecm_refine_tail_weight": float(args.ecm_refine_tail_weight),
                    "ecm_refine_tail_fraction": float(args.ecm_refine_tail_fraction),
                    "ecm_refine_file_tail_weight": float(
                        args.ecm_refine_file_tail_weight
                    ),
                    "ecm_refine_file_tail_fraction": float(
                        args.ecm_refine_file_tail_fraction
                    ),
                    "ecm_refine_ocv_update_mode": str(args.ecm_refine_ocv_update_mode),
                    "ecm_refine_use_fault_calibration": bool(
                        args.ecm_refine_use_fault_calibration
                    ),
                    "checkpoint_metric": "normal_validation_reconstruction_plus_absolute_ecm_mse",
                    "standalone_ecm_identification": bool(args.ecm_refine_epochs > 0),
                    "ecm_refinement_freezes_anomaly_path": True,
                },
                "threshold_config": {
                    "p": float(args.p),
                    "p_grid": list(p_grid),
                    "seq_len": int(args.seq_len),
                    "stride": int(args.stride),
                    "score_baseline_key": str(args.score_baseline_key),
                    "score_mode": str(args.score_mode),
                    "normal_split_mode": str(args.normal_split_mode),
                    "tau_normal_val_quantile": float(args.tau_normal_val_quantile),
                    "tau_train_sigma": float(args.tau_train_sigma),
                    "tau_safety_multiplier": float(args.tau_safety_multiplier),
                    "min_consecutive_exceedance": int(args.min_consecutive_exceedance),
                    "causal_score_smoothing": bool(not args.noncausal_score_smoothing),
                },
            },
            os.path.join(args.out_dir, "model_mcae.pth"),
        )
        print("Model saved with tau, reconstruction baseline, and normalization stats.")

    train_results: List[Dict] = []
    val_results: List[Dict] = []
    test_results: List[Dict] = []
    train_window_results: List[Dict] = []
    val_window_results: List[Dict] = []
    test_window_results: List[Dict] = []

    plot_training(history, os.path.join(args.out_dir, "training_curve.png"))
    plot_loss_convergence(history, os.path.join(args.out_dir, "loss_convergence.png"))
    plot_kld_convergence(history, os.path.join(args.out_dir, "kld_convergence.png"))
    plot_reconstruction_loss_convergence(history, os.path.join(args.out_dir, "reconstruction_loss_convergence.png"))
    plot_physics_loss_convergence(history, os.path.join(args.out_dir, "physics_loss_convergence.png"))

    print(f"tau={args.tau:.6f}")

    missing_fault_onset_count = 0

    def _append_metrics(
        group_name: str, files: List[FileData], outs: List[Dict],
        label_value: int, results_store: List[Dict], window_store: List[Dict],
    ) -> None:
        nonlocal missing_fault_onset_count
        if not files or not outs:
            return
        print(f"\n{group_name}:")
        for f, out in zip(files, outs):
            s = aggregate_score(out["errors"], args.p)
            pred = "异常" if s > args.tau else "正常"
            y_true_group.append(label_value)
            y_pred_group.append(1 if s > args.tau else 0)
            score_group.append(s)
            window_mask = _consecutive_exceedance_mask(
                out["errors"], args.tau,
                min_consecutive=args.min_consecutive_exceedance,
            )
            onset_t = None
            if label_value == 1 and fault_onset_map:
                onset_t = fault_onset_map.get(f.name)
                if onset_t is None:
                    onset_t = fault_onset_map.get(os.path.basename(f.name))
                if onset_t is None:
                    missing_fault_onset_count += 1
            for t, e, feat, is_abnormal in zip(
                out["times"], out["errors"], out["per_feature"], window_mask,
            ):
                _finalw = 1 if is_abnormal else 0
                if label_value == 1 and onset_t is not None:
                    window_true_label = 1 if float(t) >= float(onset_t) else 0
                else:
                    window_true_label = label_value
                y_true_window_group.append(window_true_label)
                y_pred_window_group.append(_finalw)
                score_window_group.append(float(e))
                row = {
                    "name": f.name, "label": group_name,
                    "pred": "异常" if _finalw == 1 else "正常",
                    "score": float(e), "time": float(t),
                    "correct": 1 if _finalw == window_true_label else 0,
                    "window_true_label": int(window_true_label),
                    "onset_time_sec": float(onset_t) if onset_t is not None else None,
                }
                for col_name, val in zip(f.x0_cols, feat):
                    row[f"contrib_{col_name}"] = float(val)
                window_store.append(row)
            plot_scores(
                f.name, out["times"], out["errors"], args.tau,
                os.path.join(args.out_dir, "plots", group_name),
            )
            plot_feature_contrib(
                f.name, out["times"], out["per_feature"], f.x0_cols,
                os.path.join(args.out_dir, "plots", "explain", group_name),
            )
            abnormal_idx = np.where(window_mask)[0]
            early_time = float(out["times"][abnormal_idx[0]]) if len(abnormal_idx) > 0 else None
            results_store.append({
                "name": f.name, "label": group_name,
                "pred": pred,
                "persistent_pred": "异常" if len(abnormal_idx) > 0 else "正常",
                "persistent_alert_windows": int(window_mask.sum()),
                "score": s, "early_time": early_time,
            })
            print(f"{f.name}\t{pred}\t{s:.6f}")

    y_true_group: List[int] = []
    y_pred_group: List[int] = []
    score_group: List[float] = []
    y_true_window_group: List[int] = []
    y_pred_window_group: List[int] = []
    score_window_group: List[float] = []

    print("\n正常数据判定(Train):")
    _append_metrics("train_normal", train_data, normal_outs, 0, train_results, train_window_results)
    if val_normal_data:
        _append_metrics("valid_normal", val_normal_data, val_normal_outs, 0, val_results, val_window_results)
    if val_fault_data:
        _append_metrics("valid_fault", val_fault_data, val_fault_outs, 1, val_results, val_window_results)
    print("\n正常数据判定(Test):")
    _append_metrics("test_normal", test_normal_data, test_normal_outs, 0, test_results, test_window_results)
    print("\n热失控数据判定")
    _append_metrics("fault", test_fault_data, fault_outs, 1, test_results, test_window_results)

    # 保存结果
    save_results(train_results, os.path.join(args.out_dir, "results_train.xlsx"))
    save_results(val_results, os.path.join(args.out_dir, "results_validation.xlsx"))
    save_results(test_results, os.path.join(args.out_dir, "results_test.xlsx"))
    save_results(train_window_results, os.path.join(args.out_dir, "results_windows_train.xlsx"))
    save_results(val_window_results, os.path.join(args.out_dir, "results_windows_validation.xlsx"))
    save_results(test_window_results, os.path.join(args.out_dir, "results_windows_test.xlsx"))

    # 混淆矩阵、ROC 与数值指标。故障诊断中固定 Fault/Abnormal 为正类(1)。
    metrics_rows: List[Dict] = []
    if len(test_window_results) > 0:
        tw_y, tw_p, tw_s = _arrays_from_window_rows(test_window_results)
        metrics_rows.append(_binary_metrics_summary("windows_test", tw_y, tw_p, tw_s))
        plot_confusion(tw_y, tw_p, os.path.join(args.out_dir, "confusion_matrix_windows_test.png"))
        plot_roc(tw_s, tw_y, os.path.join(args.out_dir, "roc_curve_windows_test.png"))
    else:
        print("[DIAG] ROC (windows_test): test_window_results is empty; "
              "check if test fault/normal data has sufficient length (>= seq_len)")
    if len(val_window_results) > 0:
        vw_y, vw_p, vw_s = _arrays_from_window_rows(val_window_results)
        metrics_rows.append(_binary_metrics_summary("windows_validation", vw_y, vw_p, vw_s))
        plot_confusion(vw_y, vw_p, os.path.join(args.out_dir, "confusion_matrix_windows_validation.png"))
        plot_roc(vw_s, vw_y, os.path.join(args.out_dir, "roc_curve_windows_validation.png"))
    if len(train_window_results) > 0:
        trw_y, trw_p, trw_s = _arrays_from_window_rows(train_window_results)
        metrics_rows.append(_binary_metrics_summary("windows_train", trw_y, trw_p, trw_s))
        plot_confusion(trw_y, trw_p, os.path.join(args.out_dir, "confusion_matrix_windows_train.png"))
        plot_roc(trw_s, trw_y, os.path.join(args.out_dir, "roc_curve_windows_train.png"))

    if len(train_results) > 0:
        train_y, train_p, train_s = _arrays_from_results(train_results, set())
        metrics_rows.append(_binary_metrics_summary("files_train", train_y, train_p, train_s))
        plot_confusion(train_y, train_p, os.path.join(args.out_dir, "confusion_matrix_train.png"))
        plot_roc(train_s, train_y, os.path.join(args.out_dir, "roc_curve_train.png"))
    if len(test_results) > 0:
        test_y, test_p, test_s = _arrays_from_results(test_results, {"fault"})
        metrics_rows.append(_binary_metrics_summary("files_test", test_y, test_p, test_s))
        test_y_p, test_p_p, test_s_p = _arrays_from_results(
            test_results, {"fault"}, pred_key="persistent_pred"
        )
        metrics_rows.append(_binary_metrics_summary(
            "files_test_persistent_alert", test_y_p, test_p_p, test_s_p
        ))
        plot_confusion(test_y, test_p, os.path.join(args.out_dir, "confusion_matrix_test_only.png"))
        plot_roc(test_s, test_y, os.path.join(args.out_dir, "roc_curve_test_only.png"))
    else:
        print("[DIAG] ROC (files_test): test_results is empty; "
              "check if test_fault_data or test_normal_data is empty")
    if len(val_results) > 0:
        val_y, val_p, val_s = _arrays_from_results(val_results, {"valid_fault"})
        metrics_rows.append(_binary_metrics_summary("files_validation", val_y, val_p, val_s))
        val_y_p, val_p_p, val_s_p = _arrays_from_results(
            val_results, {"valid_fault"}, pred_key="persistent_pred"
        )
        metrics_rows.append(_binary_metrics_summary(
            "files_validation_persistent_alert", val_y_p, val_p_p, val_s_p
        ))
        plot_confusion(val_y, val_p, os.path.join(args.out_dir, "confusion_matrix_validation.png"))
        plot_roc(val_s, val_y, os.path.join(args.out_dir, "roc_curve_validation.png"))

    if metrics_rows:
        metrics_path = os.path.join(args.out_dir, "metrics_summary_fault_positive.xlsx")
        save_results(metrics_rows, metrics_path)
        print(f"Metrics summary saved: {metrics_path}")
        print("Metric convention: positive class = Fault/Abnormal (1), negative class = Normal (0).")
        # ★ 诊断：打印 ROC vs 混淆矩阵对比，解释二者关系
        for m in metrics_rows:
            ds = m.get("dataset", "?")
            auc = m.get("auc_fault_score", float("nan"))
            tpr = m.get("_diag_tpr_at_tau", 0)
            fpr = m.get("_diag_fpr_at_tau", 0)
            tp = m.get("tp_fault", 0)
            fn = m.get("fn_fault", 0)
            fp = m.get("fp_fault", 0)
            tn = m.get("tn_normal", 0)
            n_pos = m.get("n_fault_true", 0)
            n_neg = m.get("n_normal_true", 0)
            print(f"  [{ds}] AUC={auc:.4f} | Confusion(TP={tp},FN={fn},FP={fp},TN={tn}) "
                  f"| TPR@蟿={tpr:.4f}, FPR@蟿={fpr:.4f} | Pos={n_pos}, Neg={n_neg}")
            if not np.isnan(auc) and auc > 0.8 and tpr < 0.5:
                print("         Warning: AUC is high but TPR@tau is low; current tau may be too high/conservative.")

    if fault_onset_map and missing_fault_onset_count > 0:
        print(
            f"Warning: {missing_fault_onset_count} fault files lack onset annotation; "
            "their window-level labels fallback to all-fault assumption."
        )

    # =========================================================
    # CCA 跨模态多视图分析（事后分析，不改原有管线）
    # =========================================================
    run_cca_analysis(
        model, train_data, device, args.out_dir,
        seq_len=args.seq_len, stride=args.stride, max_windows=2000,
    )

    # =========================================================
    # D-S 证据理论事后融合分析（验证训练正则化器的涌现诊断价值）
    #
    # ★ 不修改原有评分决策：POMAE 在线部署仍仅用重构误差 + τ 阈值
    # ★ KL 散度和 ECM 物理参数原本是训练正则化器，此处验证它们
    #   在推理时是否自然产生了独立的 OOD 检测能力（"免费"诊断信号）
    # =========================================================
    if args.enable_ds_fusion:
        print("\n" + "=" * 60)
        print("D-S Post-Hoc Analysis: Quantifying Emergent Diagnostic Value")
        print("  of KL regularizer and Physics regularizer")
        print("=" * 60)

        kl_bl = compute_kl_baseline(model, train_data, args.seq_len, args.stride, device)
        print(f"KL baseline: mu={kl_bl['mu']:.4f}, sigma={kl_bl['sigma']:.4f}")
        phys_bl = compute_physics_baseline(model, train_data, args.seq_len, args.stride, device)

        ds_outs_fault = [
            score_file_with_fusion(
                model, f, args.seq_len, args.stride, device,
                baseline=score_baseline, kl_baseline=kl_bl, phys_baseline=phys_bl,
                score_mode=args.score_mode,
            )
            for f in test_fault_data
        ]
        ds_outs_normal = [
            score_file_with_fusion(
                model, f, args.seq_len, args.stride, device,
                baseline=score_baseline, kl_baseline=kl_bl, phys_baseline=phys_bl,
                score_mode=args.score_mode,
            )
            for f in test_normal_data
        ]

        run_full_ablation_analysis(
            ds_outs_fault, ds_outs_normal,
            recon_threshold=args.tau,
            out_dir=os.path.join(args.out_dir, "ds_fusion"),
            fault_onset_map=fault_onset_map,
            file_names=[f.name for f in test_fault_data],
        )
    else:
        print("D-S post-hoc fusion analysis skipped (--enable_ds_fusion=False).")

    # =========================================================
    # 绘图开关：通过 CLI 参数单独控制
    # 绘图顺序：拟合精度 → 重构曲线 → 物理损失/权重/收敛 → t-SNE → ECM参数图（最后）
    # =========================================================

    # ---- 拟合精度密度散点图 ----
    if args.plot_fitting_accuracy:
        generate_fitting_accuracy_plots(
            model, device, args,
            train_data, val_normal_data, val_fault_data,
            test_normal_data, test_fault_data,
            args.out_dir,
        )
    else:
        print("Fitting accuracy plots disabled (--plot_fitting_accuracy=False)")

    # ---- 重构曲线对比图 ----
    if args.plot_reconstruction_curves:
        generate_reconstruction_curve_plots(
            model, device, args,
            train_data, val_normal_data, val_fault_data,
            test_normal_data, test_fault_data,
            args.out_dir,
        )
    else:
        print("Reconstruction curve plots disabled (--plot_reconstruction_curves=False)")

    # ---- 物理损失/权重/参数收敛图（非 ECM，耗时短，放 t-SNE 前）----
    if args.plot_physics_params and not args.ecm_fit_plots_only:
        print("\nGenerating physics loss/weight/convergence plots...")
        plot_physics_loss_train_val(history, os.path.join(args.out_dir, "physics_loss_train_val.png"))
        plot_adaptive_weights(history, os.path.join(args.out_dir, "adaptive_weights.png"))
        plot_ecm_params_convergence(history, os.path.join(args.out_dir, "ecm_param_convergence.png"))
    elif args.plot_physics_params:
        print("Skipping non-fit physics plots (--ecm_fit_plots_only=True).")

    # ---- t-SNE 可视化 ----
    if args.plot_tsne:
        all_data_for_tsne = (
            train_data + val_normal_data + test_normal_data + test_fault_data + val_fault_data
        )
        if len(all_data_for_tsne) > 0:
            print("\nComputing t-SNE features for all data. This may take a while...")
            print(f"t-SNE tau (same as main eval): {args.tau:.6f}")
            try:
                tsne_res = compute_tsne_features_for_all(
                    model, all_data_for_tsne, args.seq_len, args.stride, device, args.tau,
                    causal_score_smoothing=not args.noncausal_score_smoothing,
                    baseline=score_baseline,
                    score_mode=args.score_mode,
                    max_samples=0,
                    min_consecutive=args.min_consecutive_exceedance,
                )
            except Exception as e:
                print(f"t-SNE computation crashed: {e}")
                import traceback
                traceback.print_exc()
                tsne_res = None
            if tsne_res is None:
                print("Warning: t-SNE computation failed; skipping t-SNE plots (ECM plots will still run).")
            else:
                fault_file_names = set()
                for fd in test_fault_data:
                    fault_file_names.add(fd.name)
                for fd in val_fault_data:
                    fault_file_names.add(fd.name)
                print(
                    f"t-SNE completed: {len(tsne_res['file_names'])} samples, "
                    f"{len(val_fault_data)} validation fault files, "
                    f"{len(test_fault_data)} test fault files, "
                    f"{len(fault_file_names)} fault files as ground truth."
                )
                requested_tsne_splits = {
                    s.strip().lower()
                    for s in str(args.tsne_target_splits).split(",")
                    if s.strip()
                }
                target_fault_groups = []
                if "validation" in requested_tsne_splits or "valid" in requested_tsne_splits:
                    target_fault_groups.append(("validation", val_fault_data))
                if "test" in requested_tsne_splits:
                    target_fault_groups.append(("test", test_fault_data))
                target_fault_files = [
                    (split_name, fault_file)
                    for split_name, files in target_fault_groups
                    for fault_file in files
                ]
                if len(target_fault_files) > 0:
                    for split_name, fault_file in target_fault_files:
                        target_name = fault_file.name
                        safe_name = "".join(
                            [c if c.isalnum() or c in "-_" else "_" for c in target_name]
                        )
                        out_name = f"predicted_tsne_with_samples_{split_name}_{safe_name}.png"
                        print(
                            f"Generating t-SNE plot for {split_name} fault target: "
                            f"{target_name} -> {out_name}"
                        )
                        try:
                            plot_tsne_target_profile(
                                tsne_res, target_name,
                                os.path.join(args.out_dir, out_name),
                                fault_names=fault_file_names,
                            )
                        except Exception as e:
                            print(f"  t-SNE plot failed for {target_name}: {e}")
                else:
                    target_name = all_data_for_tsne[-1].name
                    print(f"Generating t-SNE plot for target: {target_name} -> predicted_tsne_with_samples.png")
                    try:
                        plot_tsne_target_profile(
                            tsne_res, target_name,
                            os.path.join(args.out_dir, "predicted_tsne_with_samples.png"),
                            fault_names=fault_file_names,
                        )
                    except Exception as e:
                        print(f"  t-SNE plot failed: {e}")
    else:
        print("t-SNE plots disabled (--plot_tsne=False)")

    # =========================================================
    # ★ ECM 参数图 —— 放置到最后生成（含逐文件拟合图，耗时最长）
    # =========================================================
    if args.plot_physics_params and args.enable_physics_plots:
        print("\n" + "=" * 60)
        print("  ECM parameter plots and per-file ECM fit plots")
        print("=" * 60)

        # ECM 参数汇总柱状图
        all_data_groups = [
            ("train_normal", train_data),
            ("valid_normal", val_normal_data),
            ("valid_fault", val_fault_data),
            ("test_normal", test_normal_data),
            ("fault", test_fault_data),
        ]
        plot_ecm_fitted_params(model, device, args, all_data_groups,
                               os.path.join(args.out_dir, "plots", "physics_params"))

        # 正常 vs 故障 ECM 参数对比箱线图
        all_normal = train_data + val_normal_data + test_normal_data
        all_fault = val_fault_data + test_fault_data
        plot_ecm_params_normal_vs_fault(model, device, args, all_normal, all_fault,
                                        os.path.join(args.out_dir, "plots", "physics_params"))

        # ★ ECM 电压/阻抗逐文件拟合图（绝对最后生成）
        if args.max_ecm_fit_files is None:
            print("Generating ECM fit plots (voltage + impedance) for all files...")
        else:
            print(f"Generating ECM fit plots (voltage + impedance) for up to {args.max_ecm_fit_files} file(s)...")
        generate_ecm_fit_plots(
            model, device, args,
            train_data, val_normal_data, val_fault_data,
            test_normal_data, test_fault_data,
            args.out_dir,
            max_fit_files=args.max_ecm_fit_files,
        )
    elif args.plot_physics_params and not args.enable_physics_plots:
        print("Per-file ECM fit plots disabled (--enable_physics_plots=False).")
    elif not args.plot_physics_params:
        print("Physics params plots disabled (--plot_physics_params=False).")

    print(f"\nAll done. Results saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
