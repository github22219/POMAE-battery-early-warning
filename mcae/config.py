"""全局配置：matplotlib 样式、特征类型推断、显示名称映射。"""

import os
from typing import Optional

# ---- 环境变量 ----
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

try:
    import joblib
    import joblib.externals.loky.backend.context as loky_context
    if hasattr(loky_context, "_count_physical_cores"):
        loky_context._count_physical_cores = lambda: (os.cpu_count() or 1, None)
    if hasattr(loky_context, "cpu_count_physical"):
        loky_context.cpu_count_physical = lambda: os.cpu_count() or 1
except Exception:
    pass

import warnings
warnings.filterwarnings(
    "ignore",
    message="Could not find the number of physical cores",
    category=UserWarning,
)
# ★ 抑制 Windows 下缺失 Liberation Sans 字体的重复警告
warnings.filterwarnings("ignore", message="Font family.*not found")

import matplotlib.pyplot as plt

# ---- matplotlib 全局样式 ----
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("seaborn-whitegrid")

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Arial",
    "DejaVu Sans", "Helvetica", "Bitstream Vera Sans", "sans-serif"
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 14,
    "axes.grid": False,
    "grid.linestyle": "--",
    "grid.alpha": 0.3,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",
    "legend.frameon": False,
    "font.weight": "normal",
    "axes.labelweight": "normal",
    "axes.titleweight": "normal",
})


# ---- 特征类型推断 ----
def infer_feature_kind(col: str) -> Optional[str]:
    """统一判断列名的特征角色。

    返回值之一：'voltage', 'force', 'rez', 'phase', 'soc', 'current' 或 None。
    规范化：去掉空白并小写，统一匹配关键词。
    """
    if col is None:
        return None
    s = str(col).strip().replace(" ", "").lower()
    if "电压" in s or "voltage" in s or s.startswith("u_") or s == "u":
        return "voltage"
    if (
        s in {"temp", "temperature", "t5"}
        or "temperature" in s
        or "temp" in s
        or "t5" in s
        or "control" in s
        or "控制" in str(col)
        or "温度" in str(col)
    ):
        return "temp"
    if "压力" in s or "force" in s or "pressure" in s or "expansion" in s or "f(" in s:
        return "force"
    if "re(z)" in s or "rez" in s or "re(" in s or "ohm" in s:
        return "rez"
    if "phase(z)" in s or "相角" in s or ("phase" in s and "z" in s):
        return "phase"
    if "soc" in s:
        return "soc"
    if "电流" in s or "current" in s or s.startswith("i_"):
        return "current"
    return None


def t_label(x: str) -> str:
    """将原始列名映射为可读标签。"""
    kind = infer_feature_kind(x)
    if kind == "voltage":
        return "Voltage"
    if kind == "temp":
        return "Temperature T5"
    if kind == "force":
        return "Expansion force"
    if kind == "rez":
        return "Impedance Re(Z)"
    if kind == "phase":
        return "Impedance Phase(Z)"
    if kind == "soc":
        return "SOC"
    if kind == "current":
        return "Current"
    return str(x).capitalize()


def get_display_name(c: str) -> str:
    """等价于 t_label 的别名（用于可视化）。"""
    return t_label(c)


def get_display_unit(display_name: str) -> Optional[str]:
    """根据特征显示名称返回物理单位。"""
    if display_name == "Voltage":
        return "V"
    if display_name == "Temperature T5":
        return "degC"
    if display_name == "Expansion force":
        return "kg"
    if display_name == "Impedance Re(Z)":
        return "mΩ"
    if display_name == "Impedance Phase(Z)":
        return "deg"
    if display_name == "Current":
        return "A"
    if display_name == "SOC":
        return "%"
    return None
