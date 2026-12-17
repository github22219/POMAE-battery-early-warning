"""数据结构定义、文件查找、数据加载与预处理。"""

import glob
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import infer_feature_kind


@dataclass
class FileData:
    """单个数据文件的内存表示。"""
    name: str
    time: np.ndarray
    x0: np.ndarray          # 响应变量（电压/压力/阻抗等）
    x1: np.ndarray          # 输入变量（电流/SOC等）
    x0_cols: List[str]
    x1_cols: List[str]
    raw_x0_cols: Optional[List[str]] = None
    x0_mean: Optional[np.ndarray] = None
    x0_std: Optional[np.ndarray] = None
    x0_baseline: Optional[np.ndarray] = None
    x1_mean: Optional[np.ndarray] = None
    x1_std: Optional[np.ndarray] = None
    original_path: Optional[str] = None
    # ECM-only impedance targets keyed by frequency in Hz. These arrays are
    # deliberately kept outside x0 so they never enter AE reconstruction or
    # anomaly scoring. Values are either legacy (N,) Re(Z) arrays or new
    # (N, 3) arrays with columns [Re(Z), Im(Z), phase(deg)].
    ecm_impedance: Optional[Dict[float, np.ndarray]] = None
    # Cell-side temperature for ECM only; never part of AE inputs/scores.
    ecm_temperature: Optional[np.ndarray] = None
    ecm_temperature_col: Optional[str] = None
    # Optional preceding segment used to warm up the causal ECM state before
    # evaluating a temporally held-out segment.
    ecm_context_x0: Optional[np.ndarray] = None
    ecm_context_x1: Optional[np.ndarray] = None
    ecm_context_temperature: Optional[np.ndarray] = None


@dataclass
class NormStats:
    """归一化统计量。"""
    x0_mean: np.ndarray
    x0_std: np.ndarray
    x1_mean: np.ndarray
    x1_std: np.ndarray


# ========== 文件查找 ==========

def _is_temp_file(path: str) -> bool:
    """排除 Excel 临时文件（~$ 开头）。"""
    return os.path.basename(path).startswith("~$")


def find_normal_files(root: str) -> List[str]:
    """查找所有正常充放电数据的 Excel 文件。"""
    pattern = os.path.join(root, "无监督学习正常充放电数据", "**", "合并结果", "*.xlsx")
    files = [f for f in glob.glob(pattern, recursive=True) if not _is_temp_file(f)]
    return sorted(files)


def find_fault_files(root: str) -> List[str]:
    """查找所有热失控数据的 Excel 文件。"""
    pattern = os.path.join(root, "无监督学习热失控数据", "**", "合并结果", "*.xlsx")
    files = [f for f in glob.glob(pattern, recursive=True) if not _is_temp_file(f)]
    return sorted(files)


# ========== 数据划分 ==========

def split_files_temporal(
    files: List[FileData],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    min_val_len: int = 1,
    min_test_len: int = 1,
) -> Tuple[List[FileData], List[FileData], List[FileData]]:
    """按时间轴将每个文件的数据点划分为 train/val/test 三段。

    默认严格使用每个文件前 70%、中间 15%、最后 15%，确保每个工况
    在训练/验证/测试中都有代表，而非按文件整体划分。仅当文件短到
    无法为三个集合各保留至少一个点时，才将其全部放入训练集。
    """
    train_files, val_files, test_files = [], [], []
    for f in files:
        n = len(f.time)
        n_train = max(1, int(n * train_ratio))

        # 如果文件太短无法划分三段，全部放入训练集
        n_needed = n_train + min_val_len + min_test_len
        if n < n_needed:
            train_files.append(f)
            continue

        n_val = max(min_val_len, int(n * val_ratio))
        n_val = min(n_val, n - n_train - min_test_len)
        val_end = n_train + n_val

        def _slice(start: int, end: int) -> FileData:
            return FileData(
                name=f.name, time=f.time[start:end].copy(),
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

        train_files.append(_slice(0, n_train))
        val_files.append(_slice(n_train, val_end))
        test_files.append(_slice(val_end, n))
    return train_files, val_files, test_files


def split_files_by_file(
    files: List[FileData],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[FileData], List[FileData], List[FileData]]:
    """Split normal data by whole files instead of slicing each file by time.

    This is a stricter generalization check: validation/test files come from
    experiments that are not present in training.
    """
    if not files:
        return [], [], []
    if len(files) < 3:
        print(
            "[WARN] normal_split_mode='file' needs at least 3 normal files; "
            "falling back to temporal split."
        )
        return split_files_temporal(files, train_ratio=train_ratio, val_ratio=val_ratio)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(files)).tolist()
    shuffled = [files[i] for i in order]

    n_total = len(shuffled)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))
    n_train = min(max(1, n_train), n_total - 2)
    n_val = min(max(1, n_val), n_total - n_train - 1)

    train_files = shuffled[:n_train]
    val_files = shuffled[n_train:n_train + n_val]
    test_files = shuffled[n_train + n_val:]
    return train_files, val_files, test_files


def split_files_custom_5deg_aging(
    files: List[FileData],
    val_ratio: float = 0.15,
) -> Tuple[List[FileData], List[FileData], List[FileData]]:
    """Custom normal split: all 5deg files test, some aging files validation.

    Rules:
      - any file under a path segment starting with "5度环境温度" goes to test;
      - validation is selected only from aging files until it reaches roughly
        val_ratio of total normal points;
      - all remaining normal files go to training.
    """
    if not files:
        return [], [], []

    def _text(f: FileData) -> str:
        return str(getattr(f, "original_path", None) or f.name)

    def _is_5deg(f: FileData) -> bool:
        parts = os.path.normpath(_text(f)).split(os.sep)
        return any(str(part).startswith("5度环境温度") for part in parts)

    def _is_aging(f: FileData) -> bool:
        return "老化" in _text(f)

    test_files = [f for f in files if _is_5deg(f)]
    remaining = [f for f in files if not _is_5deg(f)]
    aging_candidates = sorted(
        [f for f in remaining if _is_aging(f)],
        key=lambda f: _text(f),
    )

    total_points = sum(len(f.x0) for f in files)
    target_val_points = max(1, int(total_points * val_ratio))
    val_files: List[FileData] = []
    val_points = 0
    for f in aging_candidates:
        if val_points >= target_val_points and val_files:
            break
        val_files.append(f)
        val_points += len(f.x0)

    val_ids = {id(f) for f in val_files}
    train_files = [f for f in remaining if id(f) not in val_ids]

    if not test_files:
        print(
            "[WARN] custom_5deg_aging split found no 5deg test files; "
            "falling back to generic file split."
        )
        return split_files_by_file(files, train_ratio=0.7, val_ratio=val_ratio)
    if not val_files:
        print(
            "[WARN] custom_5deg_aging split found no aging validation files; "
            "falling back to generic file split."
        )
        return split_files_by_file(files, train_ratio=0.7, val_ratio=val_ratio)

    return train_files, val_files, test_files


def split_files_custom_5deg_stratified(
    files: List[FileData],
    val_ratio: float = 0.15,
) -> Tuple[List[FileData], List[FileData], List[FileData]]:
    """Custom normal split for low-temperature generalization.

    Rules:
      - all 5deg files are held out as test_normal;
      - valid_normal is sampled from non-5deg files and covers 25/50/75/100deg
        non-aging data plus part of the aging data;
      - all remaining non-5deg files are train_normal.
    """
    if not files:
        return [], [], []

    def _text(f: FileData) -> str:
        return str(getattr(f, "original_path", None) or f.name)

    def _path_parts(f: FileData) -> List[str]:
        return os.path.normpath(_text(f)).split(os.sep)

    def _has_temp(f: FileData, temp: int) -> bool:
        prefix = f"{temp}度环境温度"
        return any(str(part).startswith(prefix) for part in _path_parts(f))

    def _is_5deg(f: FileData) -> bool:
        return _has_temp(f, 5)

    def _is_aging(f: FileData) -> bool:
        return "老化" in _text(f)

    test_files = [f for f in files if _is_5deg(f)]
    remaining = [f for f in files if not _is_5deg(f)]
    total_points = sum(len(f.x0) for f in files)
    target_val_points = max(1, int(total_points * val_ratio))

    val_files: List[FileData] = []
    selected_ids = set()

    def _select_one(candidates: List[FileData]) -> None:
        candidates = sorted(candidates, key=lambda f: _text(f))
        candidates = [f for f in candidates if id(f) not in selected_ids]
        if not candidates:
            return
        chosen = candidates[len(candidates) // 2]
        val_files.append(chosen)
        selected_ids.add(id(chosen))

    for temp in [25, 50, 75, 100]:
        _select_one([
            f for f in remaining
            if _has_temp(f, temp) and not _is_aging(f)
        ])

    aging_candidates = sorted(
        [f for f in remaining if _is_aging(f)],
        key=lambda f: _text(f),
    )
    _select_one(aging_candidates)

    val_points = sum(len(f.x0) for f in val_files)
    for f in aging_candidates:
        if val_points >= target_val_points and val_files:
            break
        if id(f) in selected_ids:
            continue
        val_files.append(f)
        selected_ids.add(id(f))
        val_points += len(f.x0)

    train_files = [f for f in remaining if id(f) not in selected_ids]

    if not test_files:
        print(
            "[WARN] custom_5deg_stratified split found no 5deg test files; "
            "falling back to generic file split."
        )
        return split_files_by_file(files, train_ratio=0.7, val_ratio=val_ratio)
    if not val_files:
        print(
            "[WARN] custom_5deg_stratified split found no validation files; "
            "falling back to generic file split."
        )
        return split_files_by_file(files, train_ratio=0.7, val_ratio=val_ratio)

    return train_files, val_files, test_files


def split_files_mixed_temp(
    files: List[FileData],
    val_ratio: float = 0.15,
    test_5deg_ratio: float = 0.5,
) -> Tuple[List[FileData], List[FileData], List[FileData]]:
    """★ 泛化修复：温度混合划分 —— 仅将部分 5°C 数据放入测试集，其余纳入训练。

    相比 custom_5deg_* 将所有 5°C 数据完全隔离到测试集，
    此模式将 50% 的 5°C 文件保留在训练集中，使模型在训练阶段就能学习低温工况特征，
    同时仍保留 50% 的 5°C 文件作为未见过的测试集评估泛化性能。

    Rules:
      - 5°C 文件按 test_5deg_ratio 比例随机分为测试/训练两部分
      - 验证集从非 5°C 非老化数据中按温度分层抽样
      - 训练集 = 全部非 5°C 非验证数据 + 部分 5°C 数据
    """
    import random as _random
    _random.seed(42)

    if not files:
        return [], [], []

    def _text(f: FileData) -> str:
        return str(getattr(f, "original_path", None) or f.name)

    def _path_parts(f: FileData) -> List[str]:
        return os.path.normpath(_text(f)).split(os.sep)

    def _has_temp(f: FileData, temp: int) -> bool:
        prefix = f"{temp}度环境温度"
        return any(str(part).startswith(prefix) for part in _path_parts(f))

    def _is_5deg(f: FileData) -> bool:
        return _has_temp(f, 5)

    def _is_aging(f: FileData) -> bool:
        return "老化" in _text(f)

    # 分离 5°C 和非 5°C 文件
    files_5deg = [f for f in files if _is_5deg(f)]
    files_other = [f for f in files if not _is_5deg(f)]

    # ★ 核心改动：仅将部分 5°C 文件放入测试集
    _random.shuffle(files_5deg)
    n_test_5deg = max(1, int(len(files_5deg) * test_5deg_ratio))
    test_files = files_5deg[:n_test_5deg]
    train_5deg = files_5deg[n_test_5deg:]  # 剩余 5°C 文件进入训练池

    # 验证集：从非 5°C 数据中分层抽样
    total_points = sum(len(f.x0) for f in files)
    target_val_points = max(1, int(total_points * val_ratio))

    val_files: List[FileData] = []
    selected_ids = set()

    def _select_one(candidates: List[FileData]) -> None:
        candidates = sorted(candidates, key=lambda f: _text(f))
        candidates = [f for f in candidates if id(f) not in selected_ids]
        if not candidates:
            return
        chosen = candidates[len(candidates) // 2]
        val_files.append(chosen)
        selected_ids.add(id(chosen))

    for temp in [25, 50, 75, 100]:
        _select_one([
            f for f in files_other
            if _has_temp(f, temp) and not _is_aging(f)
        ])

    aging_candidates = sorted(
        [f for f in files_other if _is_aging(f)],
        key=lambda f: _text(f),
    )
    _select_one(aging_candidates)

    val_points = sum(len(f.x0) for f in val_files)
    for f in aging_candidates:
        if val_points >= target_val_points and val_files:
            break
        if id(f) in selected_ids:
            continue
        val_files.append(f)
        selected_ids.add(id(f))
        val_points += len(f.x0)

    # 训练集 = 非 5°C 非验证 + 部分 5°C
    train_files = [f for f in files_other if id(f) not in selected_ids]
    train_files.extend(train_5deg)

    if not test_files:
        print(
            "[WARN] mixed_temp split found no 5deg test files; "
            "falling back to generic file split."
        )
        return split_files_by_file(files, train_ratio=0.7, val_ratio=val_ratio)

    if train_5deg:
        print(
            f"[MIXED_TEMP] {len(train_5deg)} 5°C file(s) included in training set "
            f"(out of {len(files_5deg)} total 5°C files); "
            f"{len(test_files)} 5°C file(s) held out for testing."
        )
    else:
        print(
            "[MIXED_TEMP] All 5°C files placed in test set "
            "(only 1 5°C file available, cannot split)."
        )

    return train_files, val_files, test_files


def split_fault_files(
    fault_files: List[str], val_ratio: float = 0.2, seed: int = 42
) -> Tuple[List[str], List[str]]:
    """将故障文件随机划分为验证集和测试集。"""
    if not fault_files:
        return [], []

    if len(fault_files) == 1:
        print("Warning: only one fault file found; using it as test data and leaving validation empty.")
        return [], sorted(fault_files)

    if val_ratio <= 0:
        return [], sorted(fault_files)

    rng = np.random.default_rng(seed)
    indices = np.arange(len(fault_files))
    rng.shuffle(indices)

    val_count = int(round(len(fault_files) * val_ratio))
    val_count = max(1, min(len(fault_files) - 1, val_count))

    val_idx = np.sort(indices[:val_count])
    test_idx = np.sort(indices[val_count:])

    val_files = sorted([fault_files[i] for i in val_idx.tolist()])
    test_files = sorted([fault_files[i] for i in test_idx.tolist()])
    return val_files, test_files


# ========== 列选择 ==========

def _to_seconds(t: pd.Series) -> np.ndarray:
    """将时间列统一转换为秒（浮点数）。"""
    if np.issubdtype(t.dtype, np.datetime64):
        t0 = t.iloc[0]
        return (t - t0).dt.total_seconds().to_numpy()
    try:
        return pd.to_numeric(t, errors="coerce").to_numpy()
    except Exception:
        return np.arange(len(t), dtype=float)


def _select_columns_from_cols(cols: List[str]) -> Tuple[Optional[str], List[str], List[str]]:
    """从列名列表中自动识别时间列、响应列和输入列。"""
    time_col = None
    for c in cols:
        if "时间" in str(c) or str(c).lower() in {"time", "timestamp"}:
            time_col = c
            break

    def is_current(c: str) -> bool:
        s = str(c).strip().lower()
        return "电流" in str(c) or s.startswith("i_") or "current" in s

    def is_soc(c: str) -> bool:
        return "soc" in str(c).lower()

    def is_voltage(c: str) -> bool:
        s = str(c).strip().lower()
        return s == "电压(v)".lower() or "电压" in s or "voltage" in s

    def is_pressure(c: str) -> bool:
        s = str(c).strip().replace(" ", "")
        s_low = s.lower()
        return s == "压力(kg)" or "压力_压力" in s or "f(kg)" in s_low or "pressure" in s_low or "force" in s_low or "expansion" in s_low

    def _pick_first(candidates: List[str], preferred_exact: Optional[str] = None) -> List[str]:
        if not candidates:
            return []
        if preferred_exact is not None:
            for c in candidates:
                if str(c).strip().lower() == preferred_exact.strip().lower():
                    return [c]
        return [candidates[0]]

    def is_100hz_tag(c: str) -> bool:
        return "100hz" in str(c).lower().replace(" ", "")

    def is_real_impedance(c: str) -> bool:
        """检测是否为阻抗实部列（不限频率）。"""
        s = str(c).lower().replace(" ", "")
        return "re(z)" in s or "rez" in s or ("re(" in s and "im" not in s)

    def is_real_100hz(c: str) -> bool:
        s = str(c).lower().replace(" ", "")
        return is_100hz_tag(c) and is_real_impedance(c)

    def is_phase_100hz(c: str) -> bool:
        s = str(c).lower().replace(" ", "")
        return is_100hz_tag(c) and ("phase(z)" in s or "相角" in s or ("phase" in s and "z" in s))

    current_cols = _pick_first([c for c in cols if is_current(c)], preferred_exact="电流(A)")
    soc_cols = [c for c in cols if is_soc(c)]
    voltage_cols = _pick_first([c for c in cols if is_voltage(c)], preferred_exact="电压(V)")
    pressure_cols = _pick_first([c for c in cols if is_pressure(c)], preferred_exact="压力(kg)")
    # ★ 仅加载 100Hz 阻抗（本数据包无 1Hz/0.1Hz 数据）
    real_100hz_cols = _pick_first([c for c in cols if is_real_100hz(c)])
    phase_100hz_cols = _pick_first([c for c in cols if is_phase_100hz(c)])

    input_cols = current_cols + soc_cols
    # ★ SOC 诊断：若数据中无 SOC 列，ECM 电压仿真将完全失准
    if not soc_cols:
        print("  [WARN] No SOC column detected in data! ECM voltage fitting will FAIL.")
        print(f"         Available columns: {cols}")
        print(f"         Ensure Excel has a column with 'soc' or 'SOC' in its name.")
    else:
        print(f"  [OK] SOC column detected: {soc_cols}")
    # ★ 回应变量：仅电压 + 膨胀力 + 100Hz 阻抗（实部+相角）
    response_cols = (voltage_cols + pressure_cols
                     + real_100hz_cols + phase_100hz_cols)

    if len(response_cols) == 0:
        exclude = [time_col] + input_cols if time_col else input_cols
        response_cols = [
            c for c in cols
            if c not in exclude
            and re.search(r"(?<![\d.])0\.1(?:0*)?hz(?![a-z])", str(c).lower().replace(" ", "")) is None
        ]

    response_cols = list(dict.fromkeys(response_cols))
    input_cols = list(dict.fromkeys(input_cols))
    return time_col, response_cols, input_cols


def _match_feature_role(col: str, role: str) -> bool:
    return infer_feature_kind(col) == role


def _impedance_frequency_tag(col: str) -> Optional[str]:
    """Return normalized impedance frequency tag, e.g. '100hz'."""
    text = str(col).strip().lower().replace(" ", "")
    match = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)hz(?![a-z])", text)
    if not match:
        return None
    value = match.group(1)
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return f"{value}hz"


def _preferred_column_for_role(candidates: List[str], role: str) -> Optional[str]:
    if not candidates:
        return None
    preferred_exact = {
        "voltage": "电压(V)",
        "current": "电流(A)",
        "force": "压力(kg)",
    }.get(role)
    if preferred_exact is not None:
        for c in candidates:
            if str(c).strip().lower() == preferred_exact.strip().lower():
                return c
    if role == "temp":
        priority_tokens = ["t5", "控制", "temperature", "temp", "温度"]
        for token in priority_tokens:
            token_l = token.lower()
            for c in candidates:
                c_text = str(c)
                if token_l in c_text.strip().lower() or token in c_text:
                    return c
    return candidates[0]


def _resolve_column_aliases(requested_cols: List[str], available_cols: List[str]) -> List[str]:
    """根据特征角色解析列名别名（跨文件列名不一致时自动匹配）。"""
    if not requested_cols:
        return []

    available_map = {str(c).strip().lower(): c for c in available_cols}
    resolved: List[str] = []

    for col in requested_cols:
        col_key = str(col).strip().lower()
        if col_key in available_map:
            resolved.append(available_map[col_key])
            continue

        role = infer_feature_kind(col)
        if role is not None:
            candidates = [c for c in available_cols if _match_feature_role(c, role)]
            if role in {"rez", "phase"}:
                requested_freq = _impedance_frequency_tag(col)
                if requested_freq is not None:
                    candidates = [
                        c for c in candidates
                        if _impedance_frequency_tag(c) == requested_freq
                    ]
            alias = _preferred_column_for_role(candidates, role)
            if alias is not None:
                resolved.append(alias)
                continue

        resolved.append(col)

    return list(dict.fromkeys(resolved))


def _select_columns(df: pd.DataFrame) -> Tuple[Optional[str], List[str], List[str]]:
    return _select_columns_from_cols(list(df.columns))


def _ensure_columns(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """确保 DataFrame 包含指定列（缺失则填充 NaN）。"""
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df


# ========== 故障起始标注 ==========

def _read_fault_onset_map(path: Optional[str]) -> Dict[str, float]:
    """读取故障起始时间标注文件。"""
    if not path:
        return {}
    if not os.path.exists(path):
        print(f"Warning: fault onset annotation file not found: {path}")
        return {}

    try:
        if path.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path)
    except Exception as e:
        print(f"Warning: failed to read fault onset annotation file: {e}")
        return {}

    if df is None or df.empty:
        return {}

    cols = [str(c).strip() for c in df.columns]
    lower_map = {str(c).strip().lower(): str(c).strip() for c in df.columns}
    name_candidates = ["name", "file", "filename", "样本", "文件", "样本名", "文件名"]
    onset_candidates = ["onset", "onset_time", "onset_time_sec", "fault_onset",
                         "故障起始", "起始时间", "起燃时间", "开始时间"]

    name_col = None
    onset_col = None
    for c in name_candidates:
        if c in lower_map:
            name_col = lower_map[c]
            break
    for c in onset_candidates:
        if c in lower_map:
            onset_col = lower_map[c]
            break

    if name_col is None or onset_col is None:
        print(
            "Warning: fault onset annotation file missing required columns. "
            f"Detected columns: {cols}. Expected name/file + onset_time_sec-like columns."
        )
        return {}

    out: Dict[str, float] = {}
    for _, row in df.iterrows():
        raw_name = str(row[name_col]).strip()
        if not raw_name or raw_name.lower() == "nan":
            continue
        onset_val = pd.to_numeric(row[onset_col], errors="coerce")
        if pd.isna(onset_val):
            continue
        onset_float = float(onset_val)
        out[raw_name] = onset_float
        out[os.path.basename(raw_name)] = onset_float
    return out


# ========== 去尖峰 ==========

def _robust_scale(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return float(1.4826 * mad)


def _is_impedance_col(col: str) -> bool:
    return infer_feature_kind(col) in {"rez", "phase"}


def _remove_impedance_spike_segments(
    series: pd.Series,
    is_phase: bool,
    window: int = 101,
    z_limit: float = 10.0,
    max_segment_len: int = 90,
) -> pd.Series:
    """只去除阻抗/相角的短时尖峰段，保留正常慢变化趋势。"""
    y = pd.to_numeric(series, errors="coerce").astype(float)
    if y.isna().all():
        return y

    y = y.interpolate(limit_direction="both")
    arr = y.to_numpy(dtype=float)
    n = arr.size
    if n < max(7, window):
        return y

    if window % 2 == 0:
        window += 1

    min_abs_residual = 18.0 if is_phase else 0.0
    min_periods = max(5, window // 3)
    med = y.rolling(window=window, center=True, min_periods=min_periods).median()
    med = med.bfill().ffill()
    resid = (y - med).to_numpy(dtype=float)

    local_scale = (
        pd.Series(np.abs(resid), index=y.index)
        .rolling(window=window, center=True, min_periods=min_periods)
        .median()
        .to_numpy(dtype=float)
        * 1.4826
    )

    global_resid_scale = _robust_scale(resid)
    if not np.isfinite(global_resid_scale) or global_resid_scale <= 0:
        global_resid_scale = float(np.nanstd(resid))
    if not np.isfinite(global_resid_scale) or global_resid_scale <= 0:
        return y

    scale = np.where(
        np.isfinite(local_scale) & (local_scale > global_resid_scale * 0.25),
        local_scale,
        global_resid_scale,
    )

    second = np.zeros(n, dtype=float)
    second[1:-1] = np.abs(arr[:-2] - 2.0 * arr[1:-1] + arr[2:])
    second_scale = _robust_scale(second[1:-1])
    if not np.isfinite(second_scale) or second_scale <= 0:
        second_scale = float(np.nanstd(second[1:-1]))
    if not np.isfinite(second_scale) or second_scale <= 0:
        second_scale = global_resid_scale

    enter_threshold = np.maximum(z_limit * scale, min_abs_residual)
    exit_threshold = np.maximum(0.20 * enter_threshold, min_abs_residual * 0.25)
    value_outlier = np.abs(resid) > enter_threshold
    shape_outlier = second > 4.0 * second_scale
    seed = value_outlier & (
        shape_outlier
        | np.r_[False, value_outlier[:-1]]
        | np.r_[value_outlier[1:], False]
    )

    mask = np.zeros(n, dtype=bool)
    visited = np.zeros(n, dtype=bool)
    for seed_idx in np.flatnonzero(seed):
        if visited[seed_idx]:
            continue

        sign = np.sign(resid[seed_idx]) or 1.0
        left = seed_idx
        right = seed_idx

        while left > 0:
            prev = left - 1
            same_side = np.sign(resid[prev]) == sign or abs(resid[prev]) > exit_threshold[prev]
            if abs(resid[prev]) <= exit_threshold[prev] or not same_side:
                break
            left -= 1

        while right < n - 1:
            nxt = right + 1
            same_side = np.sign(resid[nxt]) == sign or abs(resid[nxt]) > exit_threshold[nxt]
            if abs(resid[nxt]) <= exit_threshold[nxt] or not same_side:
                break
            right += 1

        visited[left:right + 1] = True
        segment_len = right - left + 1
        segment_peak = float(np.nanmax(np.abs(resid[left:right + 1])))
        segment_threshold = float(np.nanmax(enter_threshold[left:right + 1]))
        if segment_len <= max_segment_len and segment_peak >= segment_threshold:
            mask[left:right + 1] = True

    if not mask.any():
        return y

    cleaned = y.copy()
    cleaned.iloc[mask] = np.nan
    return cleaned.interpolate(limit_direction="both")


def _despike_impedance_df(df: pd.DataFrame) -> pd.DataFrame:
    """只处理阻抗相关列，不处理电压、压力、电流、SOC 等正常传感器数据。"""
    if df.empty:
        return df

    out = df.copy()
    for c in out.columns:
        if not _is_impedance_col(c):
            continue
        out[c] = _remove_impedance_spike_segments(
            out[c],
            is_phase=(infer_feature_kind(c) == "phase"),
        )
    return out


def _robust_despike_df(
    df: pd.DataFrame,
    window: int = 11,
    n_sigma: float = 6.0,
    q_low: float = 0.001,
    q_high: float = 0.999,
    causal_only: bool = True,
    enable_global_clip: bool = True,
) -> pd.DataFrame:
    """鲁棒去尖峰：基于滚动中位数与 MAD 的方法。"""
    if df.empty:
        return df

    out = df.copy()
    if window < 3:
        window = 3
    if window % 2 == 0:
        window += 1

    min_periods = max(3, window // 2)
    for c in out.columns:
        s = pd.to_numeric(out[c], errors="coerce")
        if s.isna().all():
            out[c] = s
            continue

        med = s.rolling(window=window, center=not causal_only, min_periods=min_periods).median()
        abs_dev = (s - med).abs()
        mad = abs_dev.rolling(window=window, center=not causal_only, min_periods=min_periods).median()
        sigma = 1.4826 * mad
        valid_sigma = sigma > 1e-12
        spike_mask = valid_sigma & (abs_dev > (n_sigma * sigma))
        if spike_mask.any():
            s = s.where(~spike_mask, med)

        if enable_global_clip:
            s_valid = s.dropna()
            if len(s_valid) >= 50:
                lo = float(s_valid.quantile(q_low))
                hi = float(s_valid.quantile(q_high))
                if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                    s = s.clip(lower=lo, upper=hi)

        out[c] = s

    return out


# ========== 核心加载函数 ==========

def load_file(
    path: str,
    x1_cols_master: Optional[List[str]] = None,
    x0_cols_master: Optional[List[str]] = None,
    causal_despike: bool = True,
    interpolation_direction: str = "both",
    enable_global_clip: bool = True,
) -> FileData:
    """加载单个 Excel 数据文件，执行插值、去尖峰等预处理。"""
    df = pd.read_excel(path)
    time_col, x0_cols, x1_cols = _select_columns(df)

    def _temperature_rank(col: str) -> int:
        text = str(col).strip().lower()
        if "t5" in text:
            return 0
        if "正极侧" in text:
            return 1
        if "负极侧" in text:
            return 2
        if "temperature" in text or text == "temp":
            return 3
        if "控制" in text:
            return 4
        if "加热板" in text or "喷出气体" in text:
            return 20
        return 10

    temperature_candidates = [
        c for c in df.columns if infer_feature_kind(c) == "temp"
    ]
    temperature_col = (
        min(temperature_candidates, key=_temperature_rank)
        if temperature_candidates else None
    )
    ecm_temperature = None
    if temperature_col is not None:
        temperature_series = pd.to_numeric(df[temperature_col], errors="coerce")
        temperature_series = (
            temperature_series.interpolate(limit_direction="both").bfill().ffill()
        )
        temperature_values = temperature_series.to_numpy(dtype=np.float32)
        if np.isfinite(temperature_values).any():
            ecm_temperature = np.nan_to_num(
                temperature_values, nan=25.0, posinf=25.0, neginf=25.0
            ).astype(np.float32)

    if time_col is None:
        t = np.arange(len(df), dtype=float)
    else:
        t = _to_seconds(df[time_col])

    x1_cols_use = x1_cols_master if x1_cols_master is not None else x1_cols
    x0_cols_use = x0_cols_master if x0_cols_master is not None else x0_cols

    x1_cols_use = _resolve_column_aliases(x1_cols_use, list(df.columns))
    x0_cols_use = _resolve_column_aliases(x0_cols_use, list(df.columns))

    if x1_cols_use:
        df = _ensure_columns(df, x1_cols_use)
        x1 = df[x1_cols_use].copy()
    else:
        x1 = pd.DataFrame(index=df.index)

    if x0_cols_use:
        df = _ensure_columns(df, x0_cols_use)
        x0 = df[x0_cols_use].copy()
    else:
        x0 = pd.DataFrame(index=df.index)

    raw_x0_cols = list(x0.columns)

    x0 = x0.apply(pd.to_numeric, errors="coerce")
    x1 = x1.apply(pd.to_numeric, errors="coerce")

    interp_dir = "forward" if interpolation_direction == "forward" else "both"
    x0 = x0.interpolate(limit_direction=interp_dir)
    x1 = x1.interpolate(limit_direction=interp_dir)
    if interp_dir == "forward":
        x0 = x0.ffill().bfill().fillna(0)
        x1 = x1.ffill().bfill().fillna(0)
    else:
        x0 = x0.bfill().ffill().fillna(0)
        x1 = x1.bfill().ffill().fillna(0)

    # 只对阻抗/相角列去除短时尖峰，避免改变电压、压力、电流、SOC 等正常数据。
    x0 = _despike_impedance_df(x0)

    # Multi-frequency impedance points used only by the ECM loss. They remain
    # outside x0 so they constrain the physical branch without changing
    # anomaly reconstruction.
    ecm_impedance: Dict[float, np.ndarray] = {}
    component_values_by_frequency: Dict[float, Dict[str, np.ndarray]] = {}
    for col in df.columns:
        text = str(col).strip().lower().replace(" ", "")
        match = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)(?:hz)(?![a-z])", text)
        if match is None:
            continue
        frequency = float(match.group(1))
        if "re(z)" in text or "rez" in text or ("re(" in text and "im" not in text):
            component = "re"
        elif "im(z)" in text or "imz" in text or ("im(" in text and "re" not in text):
            component = "im"
        elif "phase(z)" in text or "phase" in text or "相角" in text:
            component = "phase"
        else:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        # Do not fabricate an absent component. Interpolate only gaps in a
        # component that is actually present in the source file.
        values = values.interpolate(limit_direction="both").bfill().ffill()
        component_values_by_frequency.setdefault(frequency, {})[component] = (
            values.to_numpy(dtype=np.float32)
        )
    n_rows = len(df)
    for frequency, components in component_values_by_frequency.items():
        ecm_impedance[frequency] = np.column_stack([
            components.get("re", np.full(n_rows, np.nan, dtype=np.float32)),
            components.get("im", np.full(n_rows, np.nan, dtype=np.float32)),
            components.get("phase", np.full(n_rows, np.nan, dtype=np.float32)),
        ]).astype(np.float32)

    path_parts = os.path.normpath(path).split(os.sep)
    if len(path_parts) >= 3:
        file_name = f"{path_parts[-3]}_{os.path.splitext(path_parts[-1])[0]}"
    else:
        file_name = os.path.splitext(os.path.basename(path))[0]

    return FileData(
        name=file_name,
        time=t,
        x0=x0.to_numpy(dtype=np.float32),
        x1=x1.to_numpy(dtype=np.float32),
        x0_cols=list(x0.columns),
        x1_cols=list(x1.columns),
        raw_x0_cols=raw_x0_cols,
        x0_baseline=np.zeros((len(x0.columns),), dtype=np.float32),
        original_path=path,
        ecm_impedance=ecm_impedance,
        ecm_temperature=ecm_temperature,
        ecm_temperature_col=(str(temperature_col) if temperature_col is not None else None),
    )


# ========== 对齐与归一化 ==========

def _align_response_to_zero(files: List[FileData]) -> List[FileData]:
    """将响应变量对齐到零点（减去初始值），消除静态偏置。"""
    out = []

    def _is_expansion_force_col(col: str) -> bool:
        return infer_feature_kind(col) == "force"

    def _is_voltage_col(col: str) -> bool:
        return infer_feature_kind(col) == "voltage"

    def _is_real_im_mag_col(col: str) -> bool:
        return infer_feature_kind(col) == "rez"

    def _is_phase_col(col: str) -> bool:
        return infer_feature_kind(col) == "phase"

    for f in files:
        if f.x0.size == 0:
            out.append(f)
            continue

        x0 = f.x0.copy()
        baseline = np.zeros((x0.shape[1],), dtype=np.float32)

        idxs_force = [i for i, c in enumerate(f.x0_cols) if _is_expansion_force_col(c)]
        for idx in idxs_force:
            baseline[idx] = x0[0, idx]
            x0[:, idx] = x0[:, idx] - baseline[idx]

        # 注意：Re(Z)/阻抗幅值列不进行归零对齐！
        # ECM 物理解码预测的是绝对阻抗值（Ω），若数据被对齐到零变化量，
        # 训练时 loss 会迫使 R0/R1/R2 退化至 softplus 下限（~1e-8 Ω），
        # 导致阻抗仿真数量级偏离真实值 4-5 个数量级。
        idxs_rim = [i for i, c in enumerate(f.x0_cols) if _is_real_im_mag_col(c)]
        for idx in idxs_rim:
            pass  # 阻抗列不再归零，保留绝对物理量级

        idxs_phase = [i for i, c in enumerate(f.x0_cols) if _is_phase_col(c)]
        for idx in idxs_phase:
            phase_rad = x0[:, idx] * np.pi / 180.0
            phase_unwrapped_rad = np.unwrap(phase_rad)
            phase_unwrapped_deg = phase_unwrapped_rad * 180.0 / np.pi
            baseline[idx] = phase_unwrapped_deg[0]
            x0[:, idx] = phase_unwrapped_deg - baseline[idx]

        idxs_voltage = [i for i, c in enumerate(f.x0_cols) if _is_voltage_col(c)]
        for idx in idxs_voltage:
            baseline[idx] = x0[0, idx]
            x0[:, idx] = x0[:, idx] - baseline[idx]

        out.append(FileData(
            name=f.name, time=f.time,
            x0=x0.astype(np.float32), x1=f.x1,
            x0_cols=f.x0_cols, x1_cols=f.x1_cols,
            raw_x0_cols=f.raw_x0_cols,
            x0_mean=f.x0_mean, x0_std=f.x0_std,
            x0_baseline=baseline.astype(np.float32),
            original_path=f.original_path,
            ecm_impedance={
                float(freq): np.asarray(values).copy()
                for freq, values in (f.ecm_impedance or {}).items()
            },
            ecm_temperature=(
                None if f.ecm_temperature is None
                else np.asarray(f.ecm_temperature).copy()
            ),
            ecm_temperature_col=f.ecm_temperature_col,
            ecm_context_x0=(
                None if f.ecm_context_x0 is None
                else ((np.asarray(f.ecm_context_x0) - stats.x0_mean) / stats.x0_std).astype(np.float32)
            ),
            ecm_context_x1=(
                None if f.ecm_context_x1 is None
                else ((np.asarray(f.ecm_context_x1) - stats.x1_mean) / stats.x1_std).astype(np.float32)
            ),
            ecm_context_temperature=(
                None if f.ecm_context_temperature is None
                else np.asarray(f.ecm_context_temperature).copy()
            ),
        ))
    return out


def compute_stats(files: List[FileData]) -> NormStats:
    """从文件列表中计算归一化统计量（均值和标准差）。"""
    x0_all = np.concatenate([f.x0 for f in files], axis=0) if files and files[0].x0.size else np.zeros((1, 1))
    x1_all = np.concatenate([f.x1 for f in files], axis=0) if files and files[0].x1.size else np.zeros((1, 1))

    x0_mean = np.nanmean(x0_all, axis=0)
    x0_std = np.nanstd(x0_all, axis=0) + 1e-6
    x1_mean = np.nanmean(x1_all, axis=0)
    x1_std = np.nanstd(x1_all, axis=0) + 1e-6

    x0_mean = np.nan_to_num(x0_mean, nan=0.0)
    x0_std = np.nan_to_num(x0_std, nan=1.0)
    x1_mean = np.nan_to_num(x1_mean, nan=0.0)
    x1_std = np.nan_to_num(x1_std, nan=1.0)

    return NormStats(x0_mean, x0_std, x1_mean, x1_std)


def apply_stats(files: List[FileData], stats: NormStats) -> List[FileData]:
    """对文件列表应用 Z-score 归一化。"""
    out = []
    for f in files:
        x0 = f.x0
        x1 = f.x1
        if x0.size == 0:
            x0 = np.zeros((len(x1), 1), dtype=np.float32)
        if x1.size == 0:
            x1 = np.zeros((len(x0), 1), dtype=np.float32)
        x0 = (x0 - stats.x0_mean) / stats.x0_std
        x1 = (x1 - stats.x1_mean) / stats.x1_std
        out.append(FileData(
            name=f.name, time=f.time,
            x0=x0.astype(np.float32), x1=x1.astype(np.float32),
            x0_cols=f.x0_cols, x1_cols=f.x1_cols,
            raw_x0_cols=f.raw_x0_cols,
            x0_mean=stats.x0_mean, x0_std=stats.x0_std,
            x0_baseline=f.x0_baseline,
            x1_mean=stats.x1_mean, x1_std=stats.x1_std,
            original_path=f.original_path,
            ecm_impedance={
                float(freq): np.asarray(values).copy()
                for freq, values in (f.ecm_impedance or {}).items()
            },
            ecm_temperature=(
                None if f.ecm_temperature is None
                else np.asarray(f.ecm_temperature).copy()
            ),
            ecm_temperature_col=f.ecm_temperature_col,
        ))
    return out
