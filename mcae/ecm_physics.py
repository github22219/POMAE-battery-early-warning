"""电池物理模型模块 —— 基于 PIAE-DT 论文思路的物理信息约束。

提供锂电池等效电路模型（ECM）和简化热模型，用于：
1. 构建物理一致性损失（L_physics）
2. 构建微分一致性损失（L_differential）
3. 将隐变量 z 映射为物理可解释的参数

模型描述：
- OCV-SOC 关系：使用实测插值查表（替代原 10 阶多项式）
- 温度修正：基于熵热系数 dU/dT(SOC) 的 OCV 温度校正
- 等效电路：二阶 RC 模型 R0 + (R1//C1) + (R2//C2)

无量纲化基值（论文 Eq.19）：
- 电压基准：U_base = 3.7V
- 阻抗基准：R_base = 1 mΩ = 0.001 Ω
- 压力基准：F_base = 1000 N
- 温度基准：T_base = 298.15 K (25°C)
"""

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# OCV-SOC 插值查找表（实测数据，SOC 0~1，OCV 单位 V）
# 第一列 SOC(0%=0, 100%=1)，第二列 OCV(V)
# OCV(SOC) = 线性插值查表
# ============================================================
OCV_SOC_BREAKPOINTS = np.array([
    0.000000, 0.000062, 0.000249, 0.000561, 0.000997, 0.001557, 0.002241, 0.003050,
    0.003982, 0.005038, 0.006218, 0.007520, 0.008945, 0.010493, 0.012162, 0.013954,
    0.015866, 0.017899, 0.020052, 0.022325, 0.024716, 0.027226, 0.029854, 0.032600,
    0.035461, 0.038439, 0.041531, 0.044738, 0.048058, 0.051491, 0.055036, 0.058691,
    0.062456, 0.066331, 0.070314, 0.074403, 0.078599, 0.082900, 0.087305, 0.091812,
    0.096421, 0.101131, 0.105941, 0.110848, 0.115853, 0.120953, 0.126148, 0.131435,
    0.136815, 0.142285, 0.147845, 0.153492, 0.159225, 0.165044, 0.170946, 0.176930,
    0.182994, 0.189138, 0.195358, 0.201655, 0.208026, 0.214470, 0.220986, 0.227570,
    0.234223, 0.240941, 0.247725, 0.254571, 0.261478, 0.268445, 0.275470, 0.282550,
    0.289685, 0.296872, 0.304110, 0.311396, 0.318730, 0.326109, 0.333531, 0.340994,
    0.348497, 0.356038, 0.363615, 0.371226, 0.378869, 0.386542, 0.394243, 0.401971,
    0.409723, 0.417498, 0.425293, 0.433107, 0.440937, 0.448783, 0.456641, 0.464509,
    0.472387, 0.480272, 0.488161, 0.496053, 0.503947, 0.511839, 0.519728, 0.527613,
    0.535491, 0.543359, 0.551217, 0.559063, 0.566893, 0.574707, 0.582502, 0.590277,
    0.598029, 0.605757, 0.613458, 0.621131, 0.628774, 0.636385, 0.643962, 0.651503,
    0.659006, 0.666469, 0.673891, 0.681270, 0.688604, 0.695890, 0.703128, 0.710315,
    0.717450, 0.724530, 0.731555, 0.738522, 0.745429, 0.752275, 0.759059, 0.765777,
    0.772430, 0.779014, 0.785530, 0.791974, 0.798345, 0.804642, 0.810862, 0.817006,
    0.823070, 0.829054, 0.834956, 0.840775, 0.846508, 0.852155, 0.857715, 0.863185,
    0.868565, 0.873852, 0.879047, 0.884147, 0.889152, 0.894059, 0.898869, 0.903579,
    0.908188, 0.912695, 0.917100, 0.921401, 0.925597, 0.929686, 0.933669, 0.937544,
    0.941309, 0.944964, 0.948509, 0.951942, 0.955262, 0.958469, 0.961561, 0.964539,
    0.967400, 0.970146, 0.972774, 0.975284, 0.977675, 0.979948, 0.982101, 0.984134,
    0.986046, 0.987838, 0.989507, 0.991055, 0.992480, 0.993782, 0.994962, 0.996018,
    0.996950, 0.997759, 0.998443, 0.999003, 0.999439, 0.999751, 0.999938, 1.000000,
], dtype=np.float64)

OCV_VALUES = np.array([
    2.58560000, 2.58921206, 2.59974023, 2.61515454, 2.63415600, 2.65680000, 2.68164397,
    2.70684429, 2.73340121, 2.75735411, 2.78193976, 2.80512542, 2.82909253, 2.85221918,
    2.87543316, 2.89731888, 2.91810008, 2.93915724, 2.95955606, 2.97828873, 2.99738523,
    3.01579321, 3.03311492, 3.05062250, 3.06736968, 3.08275782, 3.09779031, 3.11379831,
    3.12844136, 3.14309951, 3.15569078, 3.16980428, 3.18226181, 3.19395562, 3.20560000,
    3.21700089, 3.22758777, 3.23533951, 3.23849695, 3.24056817, 3.24168205, 3.24197841,
    3.24270522, 3.24341223, 3.24470684, 3.24598001, 3.24781331, 3.25039718, 3.25173864,
    3.25521011, 3.25916095, 3.26060000, 3.26368260, 3.26841918, 3.27234767, 3.27665592,
    3.28020000, 3.28324484, 3.28688800, 3.28978493, 3.29307357, 3.29724125, 3.29950000,
    3.30073748, 3.30427837, 3.30763401, 3.31043320, 3.31369102, 3.31527569, 3.31920003,
    3.32039259, 3.32055283, 3.32355522, 3.32596835, 3.32778684, 3.32815679, 3.33149477,
    3.33100487, 3.33011297, 3.33104949, 3.33130827, 3.33100100, 3.33180104, 3.33204137,
    3.33244748, 3.33290000, 3.33297539, 3.33339562, 3.33400000, 3.33429604, 3.33450437,
    3.33409472, 3.33420578, 3.33519883, 3.33509744, 3.33404699, 3.33528315, 3.33541025,
    3.33600000, 3.33627183, 3.33685545, 3.33685592, 3.33672034, 3.33750273, 3.33890430,
    3.33929997, 3.33901148, 3.33950000, 3.34030000, 3.34076116, 3.34184123, 3.34413739,
    3.34521472, 3.34717346, 3.34828973, 3.35090012, 3.35494043, 3.35759994, 3.35960810,
    3.36300422, 3.36680000, 3.36830100, 3.36979444, 3.36940638, 3.36890000, 3.37023167,
    3.37042164, 3.36788022, 3.36888013, 3.36956613, 3.36899996, 3.36926524, 3.36909746,
    3.36904178, 3.36950248, 3.36993518, 3.36996569, 3.36973714, 3.37027813, 3.37058236,
    3.36970291, 3.37090400, 3.37054627, 3.37051974, 3.37106442, 3.37196068, 3.37178384,
    3.37124430, 3.37080000, 3.37252739, 3.37277798, 3.37277727, 3.37300334, 3.37363161,
    3.37343962, 3.37333226, 3.37291809, 3.37408235, 3.37465950, 3.37487280, 3.37557928,
    3.37540000, 3.37540499, 3.37510000, 3.37559738, 3.37553679, 3.37512162, 3.37490811,
    3.37538008, 3.37620000, 3.37610000, 3.37560004, 3.37699406, 3.37766090, 3.37824461,
    3.37839247, 3.37924440, 3.37930000, 3.38039824, 3.38041175, 3.38142610, 3.38166374,
    3.38377649, 3.38310179, 3.38607553, 3.38979735, 3.39304745, 3.39879348, 3.40435651,
    3.41509902, 3.43071579, 3.45180544, 3.47735531, 3.50742793, 3.53808295, 3.57045077,
    3.59886109, 3.62383470, 3.63986174, 3.64440000,
], dtype=np.float64)

# 预计算 dOCV/dSOC（中心差分，用于微分一致性约束）
_OCV_DOCV_DSOC = np.zeros_like(OCV_VALUES)
_n = len(OCV_SOC_BREAKPOINTS)
# 首点：前向差分
_OCV_DOCV_DSOC[0] = (OCV_VALUES[1] - OCV_VALUES[0]) / (OCV_SOC_BREAKPOINTS[1] - OCV_SOC_BREAKPOINTS[0])
# 中间点：中心差分
for _i in range(1, _n - 1):
    _OCV_DOCV_DSOC[_i] = (OCV_VALUES[_i + 1] - OCV_VALUES[_i - 1]) / (OCV_SOC_BREAKPOINTS[_i + 1] - OCV_SOC_BREAKPOINTS[_i - 1])
# 末点：后向差分
_OCV_DOCV_DSOC[-1] = (OCV_VALUES[-1] - OCV_VALUES[-2]) / (OCV_SOC_BREAKPOINTS[-1] - OCV_SOC_BREAKPOINTS[-2])
OCV_DOCV_DSOC_VALUES = _OCV_DOCV_DSOC

# ============================================================
# 熵热系数 dU/dT(SOC) 查找表（25°C 参考温度下实测）
# OCV(T, SOC) = OCV_poly(SOC) + (T - T_ref) · dU/dT(SOC)
# SOC 断点：0% ~ 100%，dU/dT 单位 V/K
# ============================================================
ENTROPY_SOC_BREAKPOINTS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], dtype=np.float64)
ENTROPY_DUDT_V_K = np.array([
    9.00e-05,      # SOC =   0%
    1.03e-04,      # SOC =  10%
    2.00e-04,      # SOC =  20%
    2.60e-04,      # SOC =  30%
    4.10e-04,      # SOC =  40%
    3.37e-04,      # SOC =  50%
    2.23e-04,      # SOC =  60%
    3.20e-04,      # SOC =  70%
    2.03e-04,      # SOC =  80%
    2.07e-04,      # SOC =  90%
    1.10e-04,      # SOC = 100%
], dtype=np.float64)


def entropy_dudt_from_soc(
    soc: torch.Tensor,
    soc_bp: Optional[torch.Tensor] = None,
    dudt_vals: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """线性插值查表获取熵热系数 dU/dT(SOC)。

    Args:
        soc: SOC 张量 (任意形状)，范围 [0, 1]
        soc_bp: SOC 断点 (11,)，默认 ENTROPY_SOC_BREAKPOINTS
        dudt_vals: dU/dT 值 (11,)，默认 ENTROPY_DUDT_V_K

    Returns:
        dudt: 熵热系数 (V/K)，与 soc 同形状
    """
    if soc_bp is None:
        soc_bp = torch.tensor(ENTROPY_SOC_BREAKPOINTS, dtype=soc.dtype, device=soc.device)
    if dudt_vals is None:
        dudt_vals = torch.tensor(ENTROPY_DUDT_V_K, dtype=soc.dtype, device=soc.device)

    soc = torch.clamp(soc, 0.0, 1.0)
    # 查找左右断点索引
    soc_flat = soc.reshape(-1)
    idx_right = torch.searchsorted(soc_bp, soc_flat)
    idx_right = torch.clamp(idx_right, 1, len(soc_bp) - 1)
    idx_left = idx_right - 1

    soc_left = soc_bp[idx_left]
    soc_right = soc_bp[idx_right]
    v_left = dudt_vals[idx_left]
    v_right = dudt_vals[idx_right]

    # 线性插值（处理断点重合情况）
    denom = soc_right - soc_left
    safe_denom = torch.where(denom < 1e-9, torch.ones_like(denom), denom)
    t = (soc_flat - soc_left) / safe_denom
    t = torch.clamp(t, 0.0, 1.0)
    dudt_flat = v_left + t * (v_right - v_left)
    return dudt_flat.reshape(soc.shape)


def _linear_interp_lookup(
    x: torch.Tensor,
    x_bp: torch.Tensor,
    y_vals: torch.Tensor,
) -> torch.Tensor:
    """通用线性插值查表（与 entropy_dudt_from_soc 相同的插值逻辑）。

    Args:
        x: 查询点 (任意形状)，范围 [x_bp[0], x_bp[-1]]
        x_bp: 断点 (N,)，单调递增
        y_vals: 对应值 (N,)

    Returns:
        y: 插值结果，与 x 同形状
    """
    x = torch.clamp(x, x_bp[0], x_bp[-1])
    x_flat = x.reshape(-1)
    idx_right = torch.searchsorted(x_bp, x_flat)
    idx_right = torch.clamp(idx_right, 1, len(x_bp) - 1)
    idx_left = idx_right - 1

    x_left = x_bp[idx_left]
    x_right = x_bp[idx_right]
    v_left = y_vals[idx_left]
    v_right = y_vals[idx_right]

    denom = x_right - x_left
    safe_denom = torch.where(denom < 1e-12, torch.ones_like(denom), denom)
    t = (x_flat - x_left) / safe_denom
    t = torch.clamp(t, 0.0, 1.0)
    y_flat = v_left + t * (v_right - v_left)
    return y_flat.reshape(x.shape)


def ocv_from_soc(
    soc: torch.Tensor,
    ocv_soc_bp: Optional[torch.Tensor] = None,
    ocv_vals: Optional[torch.Tensor] = None,
    delta_T: Optional[torch.Tensor] = None,
    dudt_vals: Optional[torch.Tensor] = None,
    soc_bp: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """根据 SOC 计算开路电压 OCV（含温度修正）。

    OCV(T, SOC) = OCV_lookup(SOC) + delta_T · dU/dT(SOC)

    使用线性插值查表替代原多项式。

    Args:
        soc: SOC 张量 (任意形状)，范围 [0, 1]
        ocv_soc_bp: OCV 表 SOC 断点 (N,)，默认 OCV_SOC_BREAKPOINTS
        ocv_vals: OCV 值 (N,)，默认 OCV_VALUES
        delta_T: 温度偏差 T - T_ref (K)，与 soc 同形状或可广播。
                 若为 None，回退到纯查表（无温度修正）
        dudt_vals: 熵热系数表，默认 ENTROPY_DUDT_V_K
        soc_bp: 熵热系数 SOC 断点，默认 ENTROPY_SOC_BREAKPOINTS

    Returns:
        ocv: 开路电压 (V)，与 soc 同形状
    """
    if ocv_soc_bp is None:
        ocv_soc_bp = torch.tensor(OCV_SOC_BREAKPOINTS, dtype=soc.dtype, device=soc.device)
    if ocv_vals is None:
        ocv_vals = torch.tensor(OCV_VALUES, dtype=soc.dtype, device=soc.device)

    soc = torch.clamp(soc, 0.0, 1.0)
    result = _linear_interp_lookup(soc, ocv_soc_bp, ocv_vals)

    # 温度修正（熵热系数固定，delta_T 由外部调用方按需提供）
    if delta_T is not None:
        dudt = entropy_dudt_from_soc(soc, soc_bp=soc_bp, dudt_vals=dudt_vals)
        result = result + delta_T * dudt

    return result


def docv_dsoc(
    soc: torch.Tensor,
    ocv_soc_bp: Optional[torch.Tensor] = None,
    docv_dsoc_vals: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """计算 dOCV/dSOC（用于微分一致性约束），基于查表导数插值。

    Args:
        soc: SOC 张量 (任意形状)
        ocv_soc_bp: OCV 表 SOC 断点 (N,)，默认 OCV_SOC_BREAKPOINTS
        docv_dsoc_vals: dOCV/dSOC 预计算值 (N,)，默认 OCV_DOCV_DSOC_VALUES

    Returns:
        dOCV/dSOC 值
    """
    if ocv_soc_bp is None:
        ocv_soc_bp = torch.tensor(OCV_SOC_BREAKPOINTS, dtype=soc.dtype, device=soc.device)
    if docv_dsoc_vals is None:
        docv_dsoc_vals = torch.tensor(OCV_DOCV_DSOC_VALUES, dtype=soc.dtype, device=soc.device)

    soc = torch.clamp(soc, 0.0, 1.0)
    return _linear_interp_lookup(soc, ocv_soc_bp, docv_dsoc_vals)


# ============================================================
# 二阶 RC 等效电路模型
# ============================================================

class BatteryECM(nn.Module):
    """二阶 RC 等效电路模型（含可学习物理先验参数）。

    将隐变量 z 映射为物理参数：R0, R1, τ1, R2, τ2
    并基于输入电流 I 和 SOC 预测端电压 V。

    模型方程：
        V_t = OCV(SOC) + I * R0 + V1 + V2
        dV1/dt = -V1 / τ1 + I · R1 / τ1        (τ1 = R1·C1)
        dV2/dt = -V2 / τ2 + I · R2 / τ2        (τ2 = R2·C2)

    参数化方式（可学习）：
        R0  = softplus(raw_r0 + bias_R0)  * exp(log_scale_R0)
        R1  = softplus(raw_r1 + bias_R1)  * exp(log_scale_R1)
        τ1  = softplus(raw_t1 + bias_T1)  * exp(log_scale_T1)
        R2  = softplus(raw_r2 + bias_R2)  * exp(log_scale_R2)
        τ2  = softplus(raw_t2 + bias_T2)  * exp(log_scale_T2)

    其中 bias 和 log_scale 均为 nn.Parameter，由训练数据自动学习，
    初始值基于典型锂电池物理量级设定。

    注：直接学习 τ 而非分别学习 R 和 C 的好处：
    - τ 直接决定电压瞬态响应的速度（decay = exp(-dt/τ)）
    - 阻抗公式中 R/(1+(ωτ)²) 也只依赖 τ 而非 R·C 的分离值
    - 消除 R 和 C 之间的补偿自由度，避免“阻抗准但电压不准”的欠定问题
    """

    def __init__(
        self,
        soc_idx: int = -1,
        current_idx: int = 0,
        voltage_idx: int = 0,
    ):
        """
        Args:
            soc_idx: SOC 在 x1 中的列索引
            current_idx: 电流在 x1 中的列索引
            voltage_idx: 电压在 x0 中的列索引（用于物理损失计算）
        """
        super().__init__()
        self.soc_idx = soc_idx
        self.current_idx = current_idx
        self.voltage_idx = voltage_idx
        self.register_buffer(
            "ocv_soc_bp", torch.tensor(OCV_SOC_BREAKPOINTS, dtype=torch.float32)
        )
        self.register_buffer(
            "ocv_values", torch.tensor(OCV_VALUES, dtype=torch.float32)
        )
        self.register_buffer("ocv_correction_soc_bp", torch.linspace(0.0, 1.0, 21))
        self.ocv_correction_raw = nn.Parameter(torch.zeros(21, dtype=torch.float32))
        self.ocv_correction_limit_v = 0.45
        # Low-freedom OCV-SOC-temperature residual.  The base correction and
        # the temperature coefficient share the same SOC knots; temperature
        # therefore cannot create an arbitrary per-file voltage offset.
        self.ocv_temperature_coefficient_raw = nn.Parameter(
            torch.zeros(21, dtype=torch.float32)
        )
        self.ocv_temperature_coefficient_limit_v_per_c = 0.006
        self.register_buffer(
            "entropy_soc_bp", torch.tensor(ENTROPY_SOC_BREAKPOINTS, dtype=torch.float32)
        )
        self.register_buffer(
            "entropy_dudt", torch.tensor(ENTROPY_DUDT_V_K, dtype=torch.float32)
        )
        # T_ref = 298.15 K (25°C)，OCV 多项式参考温度
        self.register_buffer("T_ref", torch.tensor(298.15, dtype=torch.float32))

        # ---- 可学习物理先验参数 ----
        # 参数化：(R0, R1, τ1, R2, τ2)，其中 τ = R·C 直接学习
        # 这样电压动态 decay = exp(-dt/τ) 和 阻抗公式 R/(1+(ωτ)²) 都只用 τ
        # 消除 R 和 C 分别学习时的补偿自由度
        #
        # 初始值基于实测电池参数：
        #   R0 ≈ 0.6 mΩ, R1 ≈ 0.5 mΩ, τ1 ≈ 0.5 s (快时间常数)
        #   R2 ≈ 0.5 mΩ, τ2 ≈ 5 s (慢时间常数)
        self.ecm_bias = nn.Parameter(torch.tensor([
            +0.5,   # bias_R0  → softplus(0.5)*exp(-7.4) ≈ 0.00060 Ω
            +0.3,   # bias_R1  → softplus(0.3)*exp(-7.4) ≈ 0.00052 Ω
            -0.5,   # bias_T1  → softplus(-0.5)*exp(0)    ≈ 0.47 s
            +0.3,   # bias_R2  → softplus(0.3)*exp(-7.4) ≈ 0.00052 Ω
            +2.0,   # bias_T2  → softplus(2.0)*exp(0)    ≈ 2.13 s
        ], dtype=torch.float32))
        # log_scale: 输出缩放因子的对数值，exp(log_scale) 确保正值
        self.ecm_log_scale = nn.Parameter(torch.tensor([
            -7.4,   # log_scale_R0 ≈ log(0.0006 Ω)
            -7.4,   # log_scale_R1 ≈ log(0.0006 Ω)
            +0.0,   # log_scale_T1 ≈ log(1 s)
            -7.4,   # log_scale_R2 ≈ log(0.0006 Ω)
            +1.0,   # log_scale_T2 ≈ log(2.72 s)
        ], dtype=torch.float32))
        # Positive activation energies (kJ/mol) for physics-only temperature
        # conditioning. Softplus preserves the Arrhenius monotonic direction.
        self.temperature_ea_R_raw = nn.Parameter(torch.tensor(15.0))
        self.temperature_ea_tau_raw = nn.Parameter(torch.tensor(8.0))

    def arrhenius_temperature_scales(
        self, temperature_c: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return bounded R and tau scales relative to 25 C."""
        temperature_k = torch.clamp(temperature_c + 273.15, min=223.15, max=673.15)
        reference_k = self.T_ref.to(dtype=temperature_k.dtype, device=temperature_k.device)
        inverse_delta = 1.0 / temperature_k - 1.0 / reference_k
        gas_constant = 8.314462618
        ea_R = F.softplus(self.temperature_ea_R_raw) * 1000.0
        ea_tau = F.softplus(self.temperature_ea_tau_raw) * 1000.0
        exponent_R = torch.clamp(ea_R * inverse_delta / gas_constant, -2.3, 2.3)
        exponent_tau = torch.clamp(ea_tau * inverse_delta / gas_constant, -2.3, 2.3)
        return torch.exp(exponent_R), torch.exp(exponent_tau)

    def ocv_correction_values(self) -> torch.Tensor:
        """Bounded 25 C chemistry-level OCV correction."""
        return self.ocv_correction_limit_v * torch.tanh(self.ocv_correction_raw)

    def ocv_temperature_coefficient_values(self) -> torch.Tensor:
        """Bounded SOC-dependent OCV temperature coefficient in V/degC."""
        return (
            self.ocv_temperature_coefficient_limit_v_per_c
            * torch.tanh(self.ocv_temperature_coefficient_raw)
        )

    def ocv_correction_from_soc(
        self,
        soc: torch.Tensor,
        delta_T: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base = _linear_interp_lookup(
            torch.clamp(soc, 0.0, 1.0),
            self.ocv_correction_soc_bp,
            self.ocv_correction_values(),
        )
        if delta_T is None:
            return base
        coefficient = _linear_interp_lookup(
            torch.clamp(soc, 0.0, 1.0),
            self.ocv_correction_soc_bp,
            self.ocv_temperature_coefficient_values(),
        )
        # Restrict extrapolation outside the normal-cell identification range.
        bounded_delta_T = torch.clamp(delta_T, min=-30.0, max=100.0)
        return base + bounded_delta_T * coefficient

    def physical_params_from_z(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """从隐变量 z 的前 5 维提取物理参数（可学习先验 → 有量纲）。

        参数化：R0, R1, τ1, R2, τ2（τ = R·C 为时间常数）

        R0 = softplus(z0 + bias0) × exp(log_scale0)
        R1 = softplus(z1 + bias1) × exp(log_scale1)
        τ1 = softplus(z2 + bias2) × exp(log_scale2)
        R2 = softplus(z3 + bias3) × exp(log_scale3)
        τ2 = softplus(z4 + bias4) × exp(log_scale4)

        注：OCV 使用 25°C 参考查表，不作为可学习参数。
        ECM 电压仿真仅输出极化+欧姆部分 (I·R0 + V1 + V2)，
        训练损失在首点对齐空间中计算，OCV 慢变分量自然抵消。

        Args:
            z: 隐变量 (batch, z_dim)，z[0:5] 由 physics_param_head 投影得到

        Returns:
            R0, R1, tau1, R2, tau2: 物理参数 (batch,)，正值，单位 Ω (R) / s (τ)
        """
        raw_r0 = z[..., 0] if z.shape[-1] >= 1 else torch.zeros(z.shape[0], device=z.device)
        raw_r1 = z[..., 1] if z.shape[-1] >= 2 else torch.zeros(z.shape[0], device=z.device)
        raw_t1 = z[..., 2] if z.shape[-1] >= 3 else torch.zeros(z.shape[0], device=z.device)
        raw_r2 = z[..., 3] if z.shape[-1] >= 4 else torch.zeros(z.shape[0], device=z.device)
        raw_t2 = z[..., 4] if z.shape[-1] >= 5 else torch.zeros(z.shape[0], device=z.device)

        R0  = F.softplus(raw_r0 + self.ecm_bias[0]) * torch.exp(self.ecm_log_scale[0])
        R1  = F.softplus(raw_r1 + self.ecm_bias[1]) * torch.exp(self.ecm_log_scale[1])
        tau1 = F.softplus(raw_t1 + self.ecm_bias[2]) * torch.exp(self.ecm_log_scale[2])
        R2  = F.softplus(raw_r2 + self.ecm_bias[3]) * torch.exp(self.ecm_log_scale[3])
        tau2 = F.softplus(raw_t2 + self.ecm_bias[4]) * torch.exp(self.ecm_log_scale[4])
        return R0, R1, tau1, R2, tau2

    def forward_single_step(
        self,
        soc: torch.Tensor,
        current: torch.Tensor,
        v1_prev: torch.Tensor,
        v2_prev: torch.Tensor,
        dt: torch.Tensor,
        R0: torch.Tensor,
        R1: torch.Tensor,
        tau1: torch.Tensor,
        R2: torch.Tensor,
        tau2: torch.Tensor,
        delta_T: Optional[torch.Tensor] = None,
        include_ocv: bool = True,
        include_ocv_correction: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ECM 单步前向计算（使用时间常数 τ 直接参数化）。

        Args:
            soc: SOC (batch,)
            current: 电流 (batch,)，正=充电
            v1_prev: 上一时刻的极化电压1 (batch,)
            v2_prev: 上一时刻的极化电压2 (batch,)
            dt: 时间步长 (batch,)
            R0, R1, tau1, R2, tau2: 物理参数 (batch,)，单位 Ω / s
            delta_T: 温度偏差 T - T_ref (K)，(batch,)，用于 OCV 温度修正
            include_ocv: 若为 True，返回端电压 V = OCV + I·R0 + V1 + V2；
                        若为 False，仅返回极化+欧姆部分 I·R0 + V1 + V2
            include_ocv_correction: 是否在固定 OCV 表上叠加学习修正。

        Returns:
            V_terminal: 端电压（含或不含 OCV，取决于 include_ocv）(batch,)
            V1_new: 更新后的极化电压1 (batch,)
            V2_new: 更新后的极化电压2 (batch,)
        """
        if include_ocv:
            ocv = ocv_from_soc(
                soc,
                ocv_soc_bp=self.ocv_soc_bp,
                ocv_vals=self.ocv_values,
                delta_T=delta_T,
                dudt_vals=self.entropy_dudt,
                soc_bp=self.entropy_soc_bp,
            )
            if include_ocv_correction:
                ocv = ocv + self.ocv_correction_from_soc(soc, delta_T=delta_T)
        else:
            ocv = torch.zeros_like(soc)

        # 二阶 RC 离散化：decay = exp(-dt/τ)，直接用 τ 无需 C
        decay1 = torch.exp(-dt / torch.clamp(tau1, min=1e-9))
        v1_new = v1_prev * decay1 + current * R1 * (1.0 - decay1)

        decay2 = torch.exp(-dt / torch.clamp(tau2, min=1e-9))
        v2_new = v2_prev * decay2 + current * R2 * (1.0 - decay2)

        # 端电压（正=充电约定）
        v_terminal = ocv + current * R0 + v1_new + v2_new
        return v_terminal, v1_new, v2_new

    # ---- 向后兼容：接受 C1/C2 的旧接口（内部转为 τ = R·C） ----
    def forward_single_step_legacy(
        self,
        soc: torch.Tensor,
        current: torch.Tensor,
        v1_prev: torch.Tensor,
        v2_prev: torch.Tensor,
        dt: torch.Tensor,
        R0: torch.Tensor,
        R1: torch.Tensor,
        C1: torch.Tensor,
        R2: torch.Tensor,
        C2: torch.Tensor,
        delta_T: Optional[torch.Tensor] = None,
        include_ocv: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """向后兼容接口：接受 C1/C2，内部计算 τ = R·C 后调用新接口。"""
        tau1 = R1 * torch.clamp(C1, min=1e-12)
        tau2 = R2 * torch.clamp(C2, min=1e-12)
        return self.forward_single_step(
            soc, current, v1_prev, v2_prev, dt,
            R0, R1, tau1, R2, tau2,
            delta_T=delta_T, include_ocv=include_ocv,
        )

    def forward_sequence(
        self,
        soc_seq: torch.Tensor,
        current_seq: torch.Tensor,
        dt: torch.Tensor,
        R0: torch.Tensor,
        R1: torch.Tensor,
        tau1: torch.Tensor,
        R2: torch.Tensor,
        tau2: torch.Tensor,
        delta_T: Optional[torch.Tensor] = None,
        include_ocv: bool = True,
    ) -> torch.Tensor:
        """ECM 序列前向计算（沿时间维度递推，使用 τ 参数化）。

        Args:
            soc_seq: SOC 序列 (batch, seq_len)
            current_seq: 电流序列 (batch, seq_len)
            dt: 时间步长（标量）
            R0, R1, tau1, R2, tau2: (batch,)，单位 Ω / s
            delta_T: 温度偏差 (batch,)，用于 OCV 温度修正
            include_ocv: 是否包含 OCV 分量

        Returns:
            V_terminal_seq: 端电压序列 (batch, seq_len)
        """
        batch_size, seq_len = soc_seq.shape
        v_terminal_seq = torch.zeros_like(soc_seq)
        v1 = torch.zeros(batch_size, dtype=soc_seq.dtype, device=soc_seq.device)
        v2 = torch.zeros(batch_size, dtype=soc_seq.dtype, device=soc_seq.device)

        for t in range(seq_len):
            v_terminal_seq[:, t], v1, v2 = self.forward_single_step(
                soc_seq[:, t], current_seq[:, t], v1, v2, dt,
                R0, R1, tau1, R2, tau2, delta_T=delta_T, include_ocv=include_ocv,
            )
        return v_terminal_seq


# ============================================================
# 自适应损失权重（论文 Eq.23）
# ============================================================

def expansion_force_from_soc(
    soc: torch.Tensor,
    coeffs: torch.Tensor,
    T_latent: Optional[torch.Tensor] = None,
    k_T: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """根据 SOC 和隐式温度 T_latent 预测膨胀力。

    F_pred = poly(SOC) + k_T · T_latent

    Args:
        soc: SOC 张量 (batch, seq_len)，范围 [0, 1]
        coeffs: 多项式系数 (n_coeffs,)，可学习参数，由 PhysicalMCAE 持有
        T_latent: 从隐空间学习的温度潜在变量 (batch,)，若为 None 则仅用 SOC 多项式
        k_T: 温度耦合系数（标量或 (1,)），可学习参数。若为 None 且 T_latent 非空
             则回退到 k_T=0（即不使用温度修正）

    Returns:
        force_pred: 预测膨胀力 (batch, seq_len)，与数据单位一致
    """
    soc = torch.clamp(soc, 0.0, 1.0)
    force_poly = torch.zeros_like(soc)
    for i, c in enumerate(coeffs):
        force_poly = force_poly + c * (soc ** i)

    if T_latent is not None and k_T is not None:
        # T_latent: (batch,) → (batch, 1) → broadcast to (batch, seq_len)
        force_pred = force_poly + k_T * T_latent.unsqueeze(1)
    else:
        force_pred = force_poly

    return force_pred


# ============================================================
# 电化学阻抗物理模型：基于二阶 RC 等效电路的 Re(Z) 表达式
# ============================================================

def impedance_complex_from_ecm(
    R0: torch.Tensor,
    R1: torch.Tensor,
    tau1: torch.Tensor,
    R2: torch.Tensor,
    tau2: torch.Tensor,
    freq_hz: float = 100.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the real and imaginary impedance of the two-RC ECM.

    The sign convention is ``Z = Re(Z) + j Im(Z)``. A passive RC branch is
    capacitive, so its imaginary component is non-positive:

        Z(ω) = R0 + R1 / (1 + jω·τ1) + R2 / (1 + jω·τ2)    (τ = R·C)
        Re(Z) = R0 + R1 / (1 + (ω·τ1)²) + R2 / (1 + (ω·τ2)²)
        Im(Z) = -R1 ωτ1 / (1 + (ωτ1)²) - R2 ωτ2 / (1 + (ωτ2)²)
    """
    omega = 2.0 * np.pi * freq_hz  # 角频率 (rad/s)
    denominator1 = 1.0 + (omega * tau1) ** 2
    denominator2 = 1.0 + (omega * tau2) ** 2
    real = R0 + R1 / denominator1 + R2 / denominator2
    imag = (
        -R1 * (omega * tau1) / denominator1
        -R2 * (omega * tau2) / denominator2
    )
    return real, imag


def impedance_real_from_ecm(
    R0: torch.Tensor,
    R1: torch.Tensor,
    tau1: torch.Tensor,
    R2: torch.Tensor,
    tau2: torch.Tensor,
    freq_hz: float = 100.0,
) -> torch.Tensor:
    """Return Re(Z), retaining the legacy real-only public API."""
    real, _ = impedance_complex_from_ecm(
        R0, R1, tau1, R2, tau2, freq_hz=freq_hz,
    )
    return real


# ============================================================
# 自适应损失权重（论文 Eq.23）
# ============================================================

class AdaptiveLossWeights(nn.Module):
    """自适应多任务损失权重（EMA 归一化 + 同方差不确定性加权）。

    两步机制：
    1. 用指数滑动均值（EMA）分别追踪 L_recon 和 L_physics 的典型量级
    2. 将两个损失除以各自的 EMA 归一化到 ~1 附近
    3. 对归一化后的损失做同方差不确定性加权

    这样即使原始损失相差 1000 倍（如 P_raw≈50 vs R≈0.05），
    归一化后两者量级相当，自适应权重不会被极端量级差异锁死。

    参考: Kendall et al., CVPR 2018.
    """

    def __init__(
        self,
        init_alpha: float = 1.0,
        init_beta: float = 0.1,
        ema_momentum: float = 0.05,
    ):
        super().__init__()
        import math as _math
        _a0 = max(float(init_alpha), 0.01)
        _b0 = max(float(init_beta), 0.01)
        init_log_sigma_recon = -0.5 * _math.log(2.0 * _a0)
        init_log_sigma_phys = -0.5 * _math.log(2.0 * _b0)
        self.log_sigma_recon = nn.Parameter(torch.tensor(init_log_sigma_recon, dtype=torch.float32))
        self.log_sigma_phys = nn.Parameter(torch.tensor(init_log_sigma_phys, dtype=torch.float32))
        self.ema_momentum = float(ema_momentum)
        # EMA 寄存器（非参数，不参与梯度）
        self.register_buffer('ema_recon', torch.tensor(1.0))
        self.register_buffer('ema_phys', torch.tensor(1.0))

    @property
    def alpha(self) -> torch.Tensor:
        """归一化后的有效重构权重（用于日志，无 clamp）。"""
        return 0.5 * torch.exp(-2.0 * self.log_sigma_recon)

    @property
    def beta(self) -> torch.Tensor:
        """归一化后的有效物理权重（用于日志）。"""
        return 0.5 * torch.exp(-2.0 * self.log_sigma_phys)

    def forward(
        self,
        L_recon: torch.Tensor,
        L_physics: torch.Tensor,
        update_ema: bool = True,
        fixed_physics_weight: Optional[float] = None,
        max_physics_fraction: float = 0.1,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """计算总损失（EMA 归一化 + 不确定性加权）。

        Returns:
            total_loss: 总损失（标量）
            (alpha, beta): 归一化后的有效权重（用于日志记录）
        """
        # Validation must not change the scale statistics used by training.
        if update_ema:
            with torch.no_grad():
                self.ema_recon.mul_(1.0 - self.ema_momentum).add_(
                    self.ema_momentum * L_recon.detach())
                self.ema_phys.mul_(1.0 - self.ema_momentum).add_(
                    self.ema_momentum * L_physics.detach())

        if fixed_physics_weight is not None:
            # ECM is a bounded regularizer, not a second prediction task.
            # EMA scaling only matches units; the detached cap guarantees that
            # a poor ECM fit cannot dominate reconstruction/KL optimization.
            weight = max(float(fixed_physics_weight), 0.0)
            max_fraction = max(float(max_physics_fraction), 0.0)
            scale = self.ema_recon.detach().clamp(min=1e-8) / self.ema_phys.detach().clamp(min=1e-8)
            raw_physics_contribution = weight * scale * L_physics
            cap = max_fraction * self.ema_recon.detach().clamp(min=1e-8)
            cap_scale = torch.clamp(
                cap / raw_physics_contribution.detach().abs().clamp(min=1e-12),
                max=1.0,
            )
            physics_contribution = raw_physics_contribution * cap_scale
            effective_beta = (weight * scale * cap_scale).detach()
            total = L_recon + physics_contribution
            alpha = torch.ones((), device=L_recon.device, dtype=L_recon.dtype)
            return total, (alpha, effective_beta)

        # 归一化损失：量级统一到 ~1
        L_recon_norm = L_recon / self.ema_recon.detach().clamp(min=1e-8)
        L_physics_norm = L_physics / self.ema_phys.detach().clamp(min=1e-8)

        # 同方差不确定性加权（对归一化后的损失）
        precision_recon = torch.exp(-2.0 * self.log_sigma_recon)
        precision_phys = torch.exp(-2.0 * self.log_sigma_phys)

        weighted = 0.5 * precision_recon * L_recon_norm + 0.5 * precision_phys * L_physics_norm
        regularization = self.log_sigma_recon + self.log_sigma_phys
        total = weighted + regularization

        return total, (self.alpha.detach(), self.beta.detach())


