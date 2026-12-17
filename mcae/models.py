"""模型定义：PhysicalMCAE 及权重加载工具。

PhysicalMCAE 基于 PIAE-DT 论文思路：
- 将隐变量 z 映射为物理可解释参数（R0, R1, τ1, R2, τ2）
- 支持物理解码分支用于 ECM 前向计算
- 独立 R/τ 温度缩放头、自适应损失权重等全部内置
"""

import os
from typing import Dict, Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ecm_physics import BatteryECM


class PhysicalMCAE(nn.Module):
    """物理信息增强的多通道自编码器（PIAE-DT） —— v2 因果编码版。

    架构变更（v1 → v2）：
    - 编码器：从末尾隐状态全局编码 → 逐时间步因果编码，z_t 仅依赖 ≤t 的数据
    - 解码器：从整窗共享同一 z → 每步注入对应的因果隐变量 z_t
    - 物理分支：与重构分支共享同一 z（消除梯度路径分裂）
    - 电压解码：从窗口均值 ECM 参数 → 逐时间步 ECM 参数（允许 SOC 缓变）
    - decode() 自动兼容旧式 (B,z_dim) 输入（自动扩展），旧 checkpoint 权重可直接加载

    编码器：x0 + x1 拼接 → Linear proj → GRU → per-step mu/logvar → per-step z
    解码器：per-step z + x1 → GRU → x0_hat（每步注入 z_t）

    物理增强：
    1. 物理参数头：z → (R0, R1, τ1, R2, τ2)，可学习先验；OCV 由 25°C 查表确定
    2. ECM 物理解码：端电压（二阶RC递推，含OCV查表）、阻抗（频域公式）
    3. 独立 R/τ 温度缩放头：从 z 分别学习 R 和 τ 的温度因子
    """

    def __init__(
        self,
        x0_dim: int,
        x1_dim: int,
        x0_cols: Optional[List[str]] = None,
        x1_cols: Optional[List[str]] = None,
        hidden_dim: int = 64,
        z_dim: int = 24,
        num_layers: int = 1,
        noise_scale: float = 0.0,
        dropout: float = 0.0,
        n_physical_params: int = 5,
        soc_idx: int = -1,
        current_idx: int = 0,
        voltage_idx: int = 0,
        impedance_idx: int = -1,
        impedance_freq_hz: float = 100.0,
        impedance_map: Optional[Dict[float, int]] = None,
        dt: float = 1.0,
        soc_scale: Optional[float] = None,
        use_physics_temperature: bool = False,
    ):
        super().__init__()
        self.x0_dim = x0_dim
        self.x1_dim = x1_dim
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim
        self.num_layers = num_layers
        self.noise_scale = noise_scale
        self.hidden_factor = num_layers
        self.clamp_logvar_in_reparam = True
        self.x0_cols = list(x0_cols) if x0_cols else []
        self.x1_cols = list(x1_cols) if x1_cols else []

        # ---- 编码器 ----
        # 使用单层 Linear 投影（匹配已保存模型参数命名）
        # ★ 泛化修复：添加 LayerNorm 稳定中间表示分布，降低对未见工况的敏感度
        self.encoder_proj = nn.Sequential(
            nn.Linear(x0_dim + x1_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.enc_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.enc_h0 = nn.Parameter(torch.zeros(num_layers, 1, hidden_dim))
        self.encoder_gru = nn.GRU(
            hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True
        )
        self.enc_ln = nn.LayerNorm(hidden_dim)
        self.enc_dropout_post_gru = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.enc_mu = nn.Linear(hidden_dim, z_dim)
        self.enc_logvar = nn.Linear(hidden_dim, z_dim)

        # ---- 解码器 ----
        self.z_to_h0 = nn.Linear(z_dim, num_layers * hidden_dim)
        self.decoder_input_proj = nn.Sequential(
            nn.Linear(x1_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.decoder_gru = nn.GRU(
            hidden_dim + z_dim, hidden_dim, num_layers=num_layers, batch_first=True
        )
        self.dec_ln = nn.LayerNorm(hidden_dim)
        self.dec_dropout_post_gru = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.decoder_shared = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout / 2.0) if dropout > 0.0 else nn.Identity(),
            nn.Linear(hidden_dim // 2, x0_dim),
        )
        self.latent_output_proj = nn.Linear(z_dim, x0_dim)

        # ---- 物理参数 ----
        self.n_physical_params = min(n_physical_params, z_dim)
        self.soc_idx = soc_idx
        self.current_idx = current_idx
        self.voltage_idx = voltage_idx
        self.impedance_idx = impedance_idx  # 向后兼容（单频点旧模式）
        self.impedance_freq_hz = impedance_freq_hz  # 向后兼容
        self.dt = dt
        self.soc_scale = float(soc_scale) if soc_scale is not None else None
        self._resolved_soc_scale = self.soc_scale if self.soc_scale is not None else 1.0
        self.use_physics_temperature = bool(use_physics_temperature)

        # 多频点阻抗映射 {freq_hz: x0_col_idx}
        if impedance_map is not None and len(impedance_map) > 0:
            self.impedance_map = dict(sorted(impedance_map.items()))
        elif impedance_idx >= 0:
            # 向后兼容：单频点旧模式自动构建
            self.impedance_map = {impedance_freq_hz: impedance_idx}
        else:
            self.impedance_map: Dict[float, int] = {}

        # ECM 模型（可学习先验）
        self.ecm = BatteryECM(
            soc_idx=soc_idx, current_idx=current_idx, voltage_idx=voltage_idx,
        )

        # 物理参数投影头（z → R0 / R1 / τ1 / R2 / τ2）
        # 加深网络以增强从隐空间提取温度/工况信息的能力
        # ★ 泛化修复：添加 Dropout 防止物理头过拟合训练温度
        self.physics_param_head = nn.Sequential(
            nn.Linear(z_dim, z_dim), nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(z_dim, z_dim // 2), nn.ReLU(),
            nn.Dropout(dropout / 2.0) if dropout > 0.0 else nn.Identity(),
            nn.Linear(z_dim // 2, n_physical_params),
        )

        # 独立 R/τ 温度缩放因子头（匹配已保存模型架构）
        # R 和 τ 对温度有不同的敏感性，使用独立头学习各自的缩放因子
        # 输出范围 [0.15, 3.0]：覆盖 75°C 到 5°C 的参数变化范围
        self.temp_scale_R_head = nn.Sequential(
            nn.Linear(z_dim, z_dim // 2), nn.ReLU(),
            nn.Linear(z_dim // 2, 1),
        )
        self.temp_scale_tau_head = nn.Sequential(
            nn.Linear(z_dim, z_dim // 2), nn.ReLU(),
            nn.Linear(z_dim // 2, 1),
        )

        # ★ 极化初始状态预测头：从 z 预测 V1(0)、V2(0) 的缩放因子
        #   解决搁置段 I0≈0 → V1=V2=0 → ECM 电压平坦的问题
        self.polarization_init_head = nn.Sequential(
            nn.Linear(z_dim, z_dim // 2), nn.ReLU(),
            nn.Linear(z_dim // 2, 2),  # (k1, k2) 原始值
        )

        # Slowly varying cell/SOH OCV state. Zero initialization preserves old
        # checkpoints until this branch is explicitly refined.
        self.ocv_state_offset_limit_v = 0.25
        self.ocv_state_offset_head = nn.Linear(z_dim, 1)
        nn.init.zeros_(self.ocv_state_offset_head.weight)
        nn.init.zeros_(self.ocv_state_offset_head.bias)
        # Optional nonlinear residual for cell/SOH-dependent slow OCV state.
        # The final layer is zero-initialized so legacy checkpoints retain
        # exactly the previous raw open-loop behavior until this branch is fit.
        self.ocv_state_offset_residual_head = nn.Sequential(
            nn.Linear(z_dim, max(z_dim // 2, 1)),
            nn.Tanh(),
            nn.Linear(max(z_dim // 2, 1), 1),
        )
        # File-level chemical/SOH state initialized from the first causal
        # latent and carried through the open-loop simulation.
        self.ocv_file_state_head = nn.Linear(z_dim, 1)
        self.ocv_file_shape_head = nn.Linear(z_dim, 1)
        self.ocv_file_curve_head = nn.Linear(z_dim, 4)
        self.soc_calibration_head = nn.Linear(z_dim, 2)
        # Optional third, very slow polarization branch. Its resistance gate
        # is initialized near zero, so legacy checkpoints keep identical raw
        # behavior until this branch is explicitly refined.
        self.slow_rc_head = nn.Sequential(
            nn.Linear(z_dim, max(z_dim // 2, 1)),
            nn.Tanh(),
            nn.Linear(max(z_dim // 2, 1), 2),
        )
        # Standard current-direction hysteresis state for charge/discharge
        # asymmetry. Zero output amplitude preserves legacy checkpoints.
        self.hysteresis_head = nn.Sequential(
            nn.Linear(z_dim, max(z_dim // 2, 1)),
            nn.Tanh(),
            nn.Linear(max(z_dim // 2, 1), 2),
        )
        nn.init.zeros_(self.slow_rc_head[-1].weight)
        nn.init.zeros_(self.slow_rc_head[-1].bias)
        nn.init.zeros_(self.hysteresis_head[-1].weight)
        nn.init.zeros_(self.hysteresis_head[-1].bias)
        nn.init.zeros_(self.ocv_state_offset_residual_head[-1].weight)
        nn.init.zeros_(self.ocv_state_offset_residual_head[-1].bias)
        nn.init.zeros_(self.ocv_file_state_head.weight)
        nn.init.zeros_(self.ocv_file_state_head.bias)
        nn.init.zeros_(self.ocv_file_shape_head.weight)
        nn.init.zeros_(self.ocv_file_shape_head.bias)
        nn.init.zeros_(self.ocv_file_curve_head.weight)
        nn.init.zeros_(self.ocv_file_curve_head.bias)
        nn.init.zeros_(self.soc_calibration_head.weight)
        nn.init.zeros_(self.soc_calibration_head.bias)
        # Causal one-step OCV/SOH observer. Gain zero preserves legacy raw
        # open-loop behavior until the observer is fitted on normal data.
        self.register_buffer("ocv_observer_tau_s", torch.tensor(10.0))
        self.register_buffer("ocv_observer_gain", torch.tensor(0.0))

        self._has_norm_stats = False

    # ============================================================
    # 编码 / 解码 / 前向
    # ============================================================

    def encode(self, x0: torch.Tensor, x1: torch.Tensor,
               return_gru_all: bool = False):
        """编码为逐时间步隐变量分布参数（因果编码）。

        ★ 修复非因果问题：不再仅取末尾隐状态，而是利用 GRU 每个时间步的输出，
          使得 z_t 只依赖于 ≤t 时刻的观测，保证在线部署时的因果性。

        Args:
            return_gru_all: 若为 True，额外返回完整 GRU 序列输出
                            (batch, seq_len, hidden_dim)，供外部复用。

        Returns:
            mu:      (B, L, z_dim)  逐时间步均值
            logvar:  (B, L, z_dim)  逐时间步对数方差
            gru_out: (B, L, hidden_dim) （仅 return_gru_all=True 时返回）
        """
        dyn_in = torch.cat([x0, x1], dim=-1)                    # (B, L, x0_dim+x1_dim)
        feat = self.encoder_proj(dyn_in)                         # (B, L, hidden_dim) + LayerNorm
        feat = self.enc_dropout(feat)                            # ★ 泛化：GRU 前 dropout
        # 扩展 enc_h0 到 batch 维度
        h0 = self.enc_h0.expand(-1, x0.size(0), -1).contiguous()
        gru_out, _ = self.encoder_gru(feat, h0)                  # (B, L, hidden_dim)
        gru_out = self.enc_ln(gru_out)                           # ★ 泛化：GRU 后 LayerNorm
        gru_out = self.enc_dropout_post_gru(gru_out)             # ★ 泛化：mu/logvar 前 dropout
        mu = self.enc_mu(gru_out)                                 # (B, L, z_dim) — 逐步因果
        logvar = self.enc_logvar(gru_out)                         # (B, L, z_dim)
        if return_gru_all:
            return mu, logvar, gru_out
        return mu, logvar

    def reparameterize(
        self, mu: torch.Tensor, logvar: torch.Tensor,
        noise_scale: Optional[float] = None,
    ) -> torch.Tensor:
        if noise_scale is None:
            noise_scale = self.noise_scale
        logvar = torch.clamp(logvar, min=-12.0, max=12.0)
        std = torch.exp(0.5 * logvar)
        if self.training:
            eps = torch.randn_like(std)
            return mu + eps * std * noise_scale
        return mu

    def decode(self, x1: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """解码器：使用逐时间步隐变量 z_t 逐步重构 x0。

        ★ v2 修复：z 支持两种形状以兼容旧 checkpoint：
          - 新式 (B, L, z_dim)：逐时间步因果隐变量，每步解码使用 z_t
          - 旧式 (B, z_dim)：自动扩展为 (B, L, z_dim) —— 向后兼容，但非因果

        Args:
            x1: 工况条件 (B, L, x1_dim)
            z:  隐变量 (B, z_dim) 旧式 或 (B, L, z_dim) 新式

        Returns:
            x0_hat: 重构输出 (B, L, x0_dim)
        """
        batch_size, seq_len = x1.size(0), x1.size(1)
        # 向后兼容：旧式全局 z (B, z_dim) → 自动扩展
        if z.dim() == 2:
            z = z.unsqueeze(1).expand(-1, seq_len, -1)           # (B, L, z_dim)
        # 解码器初始隐状态由首步 z 确定（首步 z 仅依赖 t=0 数据，因果合法）
        h0 = (
            self.z_to_h0(z[:, 0, :])
            .view(batch_size, self.hidden_factor, self.hidden_dim)
            .transpose(0, 1).contiguous()
        )
        x1_dec = self.decoder_input_proj(x1)                     # (B, L, hidden_dim) + LayerNorm
        dec_in = torch.cat([x1_dec, z], dim=-1)                  # (B, L, hidden_dim+z_dim)
        dec_out, _ = self.decoder_gru(dec_in, h0)
        dec_out = self.dec_ln(dec_out)                           # ★ 泛化：GRU 后 LayerNorm
        dec_out = self.dec_dropout_post_gru(dec_out)             # ★ 泛化：解码器 dropout
        x0_hat = self.decoder_shared(dec_out) + self.latent_output_proj(z)
        return x0_hat

    # ============================================================
    # 逐时间步隐状态编码（利用 GRU 每个时间步的输出）
    # ============================================================

    def get_per_step_latent(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """获取每个时间步的隐状态特征（确定性投影，用于物理参数提取）。

        ★ 现在与 encode() 共享同一因果编码逻辑，不再重复计算 GRU。
        """
        mu, _ = self.encode(x0, x1, return_gru_all=False)
        return mu  # (B, L, z_dim)

    def forward(
        self, x0: torch.Tensor, x1: torch.Tensor,
        noise_scale: Optional[float] = None,
        return_physics: bool = False,
        smooth_ecm_params: bool = False,
        use_per_step_params: bool = False,
        ecm_temperature: Optional[torch.Tensor] = None,
    ):
        """标准前向传播（逐时间步因果编码 + 逐时间步解码）。

        Args:
            return_physics: 若为 True，返回 forward_with_physics 完整字典
                （兼容 nn.DataParallel 多卡并行，DataParallel 仅并行化 forward()）。
            smooth_ecm_params / use_per_step_params: 仅 return_physics=True 时生效。

        Returns:
            若 return_physics=False: x0_hat, mu, logvar
            若 return_physics=True:  Dict（同 forward_with_physics 返回值）
        """
        if return_physics:
            return self.forward_with_physics(
                x0, x1,
                noise_scale=noise_scale,
                return_physics=True,
                smooth_ecm_params=smooth_ecm_params,
                use_per_step_params=use_per_step_params,
                ecm_temperature=ecm_temperature,
            )
        mu, logvar = self.encode(x0, x1)
        z = self.reparameterize(mu, logvar, noise_scale=noise_scale)
        x0_hat = self.decode(x1, z)
        return x0_hat, mu, logvar

    # ============================================================
    # 物理参数提取 & 归一化统计量注册
    # ============================================================

    def _get_temp_scale_R(self, z: torch.Tensor) -> torch.Tensor:
        """从隐变量 z 学习 R 参数（R0, R1, R2）的温度/工况缩放因子。

        输出范围 [0.15, 3.0]：覆盖 75°C 到 5°C 的 R 变化范围。
        """
        raw = self.temp_scale_R_head(z)  # (N, 1)
        scale = 0.15 + 2.85 * torch.sigmoid(raw)
        return scale.squeeze(-1)

    def _get_temp_scale_tau(self, z: torch.Tensor) -> torch.Tensor:
        """从隐变量 z 学习 τ 参数（τ1, τ2）的温度/工况缩放因子。

        输出范围 [0.15, 3.0]：τ 的温度敏感性通常低于 R。
        """
        raw = self.temp_scale_tau_head(z)  # (N, 1)
        scale = 0.15 + 2.85 * torch.sigmoid(raw)
        return scale.squeeze(-1)

    def _get_ocv_state_offset(self, z: torch.Tensor) -> torch.Tensor:
        linear = self.ocv_state_offset_head(z).squeeze(-1)
        residual = self.ocv_state_offset_residual_head(z).squeeze(-1)
        return self.ocv_state_offset_limit_v * torch.tanh(linear + residual)

    def _get_ocv_file_state(self, z: torch.Tensor) -> torch.Tensor:
        """Estimate one causal file-level OCV/SOH offset from initial latent."""
        raw = self.ocv_file_state_head(z).squeeze(-1)
        return self.ocv_state_offset_limit_v * torch.tanh(raw)

    def _get_ocv_file_shape(self, z: torch.Tensor) -> torch.Tensor:
        raw = self.ocv_file_shape_head(z).squeeze(-1)
        return 0.20 * torch.tanh(raw)

    def _get_ocv_file_curve(self, z: torch.Tensor) -> torch.Tensor:
        """Bounded cubic Bernstein coefficients for file-specific OCV shape."""
        return 0.20 * torch.tanh(self.ocv_file_curve_head(z))

    def _get_soc_calibration(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.soc_calibration_head(z)
        offset = 0.15 * torch.tanh(raw[..., 0])
        scale = torch.exp(0.20 * torch.tanh(raw[..., 1]))
        return offset, scale

    @staticmethod
    def _ocv_curve_basis(soc_fraction: torch.Tensor) -> torch.Tensor:
        s = torch.clamp(1.0 - soc_fraction, 0.0, 1.0)
        return torch.stack(((1.0 - s).pow(3), 3.0 * s * (1.0 - s).pow(2),
                            3.0 * s.pow(2) * (1.0 - s), s.pow(3)), dim=-1)

    def _get_slow_rc_params(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return bounded third-branch R3 (ohm) and tau3 (s)."""
        raw = self.slow_rc_head(z)
        # R3 starts at about 3e-5 ohm and can grow to 5 mOhm during fitting;
        # the resulting legacy perturbation is below the raw-voltage audit
        # tolerance while keeping a useful gradient for identification.
        r3 = 0.005 * torch.sigmoid(raw[..., 0] - 5.0)
        tau3 = 30.0 + 9970.0 * torch.sigmoid(raw[..., 1])
        return r3, tau3

    def _get_hysteresis_params(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.hysteresis_head(z)
        magnitude = 0.20 * torch.tanh(raw[..., 0])
        tau_h = 10.0 + 9990.0 * torch.sigmoid(raw[..., 1])
        return magnitude, tau_h

    def get_physical_params(
        self, z: torch.Tensor, temperature_c: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """从隐变量 z 提取物理可解释参数（窗口级）。

        参数化：(R0, R1, τ1, R2, τ2)，使用独立的 R/τ 温度缩放因子。
        """
        raw_params = self.physics_param_head(z)
        R0, R1, tau1, R2, tau2 = self.ecm.physical_params_from_z(raw_params)
        # 独立 R/τ 温度缩放因子
        scale_R = self._get_temp_scale_R(z)      # (B,)
        scale_tau = self._get_temp_scale_tau(z)  # (B,)
        R0 = R0 * scale_R
        R1 = R1 * scale_R
        R2 = R2 * scale_R
        tau1 = tau1 * scale_tau
        tau2 = tau2 * scale_tau
        if self.use_physics_temperature and temperature_c is not None:
            scale_R_T, scale_tau_T = self.ecm.arrhenius_temperature_scales(temperature_c)
            R0 = R0 * scale_R_T
            R1 = R1 * scale_R_T
            R2 = R2 * scale_R_T
            tau1 = tau1 * scale_tau_T
            tau2 = tau2 * scale_tau_T
        else:
            scale_R_T = torch.ones_like(R0)
            scale_tau_T = torch.ones_like(tau1)
        C1 = tau1 / torch.clamp(R1, min=1e-12)
        C2 = tau2 / torch.clamp(R2, min=1e-12)
        return {
            "R0": R0, "R1": R1, "tau1": tau1, "R2": R2, "tau2": tau2,
            "C1": C1, "C2": C2,
            "temp_scale_R": scale_R, "temp_scale_tau": scale_tau,
            "arrhenius_scale_R": scale_R_T,
            "arrhenius_scale_tau": scale_tau_T,
        }

    def get_physical_params_per_step(
        self, z_per_step: torch.Tensor,
        temperature_c: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """从逐时间步隐变量提取逐时间步物理参数（使用独立 R/τ 温度缩放）。

        Args:
            z_per_step: (batch, seq_len, z_dim)

        Returns:
            Dict with keys: R0, R1, tau1, R2, tau2, C1, C2, each (batch, seq_len)
        """
        B, L, _ = z_per_step.shape
        z_flat = z_per_step.reshape(B * L, -1)
        raw_params = self.physics_param_head(z_flat)
        R0, R1, tau1, R2, tau2 = self.ecm.physical_params_from_z(raw_params)
        scale_R = self._get_temp_scale_R(z_flat)
        scale_tau = self._get_temp_scale_tau(z_flat)
        R0 = R0 * scale_R
        R1 = R1 * scale_R
        R2 = R2 * scale_R
        tau1 = tau1 * scale_tau
        tau2 = tau2 * scale_tau
        if self.use_physics_temperature and temperature_c is not None:
            temperature_flat = temperature_c.reshape(B * L)
            scale_R_T, scale_tau_T = self.ecm.arrhenius_temperature_scales(temperature_flat)
            R0 = R0 * scale_R_T
            R1 = R1 * scale_R_T
            R2 = R2 * scale_R_T
            tau1 = tau1 * scale_tau_T
            tau2 = tau2 * scale_tau_T
        else:
            scale_R_T = torch.ones_like(R0)
            scale_tau_T = torch.ones_like(tau1)
        C1 = tau1 / torch.clamp(R1, min=1e-12)
        C2 = tau2 / torch.clamp(R2, min=1e-12)
        return {
            "R0": R0.reshape(B, L),
            "R1": R1.reshape(B, L),
            "tau1": tau1.reshape(B, L),
            "R2": R2.reshape(B, L),
            "tau2": tau2.reshape(B, L),
            "C1": C1.reshape(B, L),
            "C2": C2.reshape(B, L),
            "temp_scale_R": scale_R.reshape(B, L),
            "temp_scale_tau": scale_tau.reshape(B, L),
            "arrhenius_scale_R": scale_R_T.reshape(B, L),
            "arrhenius_scale_tau": scale_tau_T.reshape(B, L),
        }

    def set_normalization_stats(
        self, x0_mean: "np.ndarray", x0_std: "np.ndarray",
        x1_mean: "np.ndarray", x1_std: "np.ndarray",
    ) -> None:
        """注册归一化统计量（物理解码量纲一致性）。"""
        self.register_buffer("_x0_mean", torch.from_numpy(np.asarray(x0_mean, dtype=np.float32)))
        self.register_buffer("_x0_std", torch.from_numpy(np.asarray(x0_std, dtype=np.float32)))
        self.register_buffer("_x1_mean", torch.from_numpy(np.asarray(x1_mean, dtype=np.float32)))
        self.register_buffer("_x1_std", torch.from_numpy(np.asarray(x1_std, dtype=np.float32)))
        self._has_norm_stats = True
        if self.soc_scale is None and 0 <= self.soc_idx < len(x1_mean):
            # Resolve the unit once from dataset-level statistics, never per window.
            soc_upper = float(x1_mean[self.soc_idx]) + 3.0 * float(x1_std[self.soc_idx])
            self._resolved_soc_scale = 100.0 if soc_upper > 2.0 else 1.0

    def _soc_to_fraction(self, soc: torch.Tensor) -> torch.Tensor:
        scale = max(float(self._resolved_soc_scale), 1e-12)
        return torch.clamp(soc / scale, 0.0, 1.0)

    # ============================================================
    # 物理解码分支（电压 / 膨胀力 / 阻抗）
    # ============================================================

    def physics_decode_voltage(self, x1: torch.Tensor, z: torch.Tensor,
                               z_per_step: Optional[torch.Tensor] = None,
                               smooth_params: bool = False,
                               ecm_temperature: Optional[torch.Tensor] = None) -> torch.Tensor:
        """ECM 二阶 RC 递推预测端电压（OCV查表 + 极化）。

        ★ v5：新增 smooth_params 参数。
          当 smooth_params=True（长序列绘图场景）时，对逐时间步 ECM 参数
          做指数滑动平均平滑，消除 encoder 噪声导致的参数高频抖动。
          训练时 smooth_params=False，保留 per-step 学习能力。
        """
        # ★ 修复：SOC 索引安全检查。若 SOC 不在 x1 列中，回退到电流列会
        #   导致 OCV 查表完全错误（电流值被当 SOC 用）。此时应报错而非静默失败。
        if self.soc_idx < 0:
            raise RuntimeError(
                "SOC column not found in x1 features! "
                "ECM voltage prediction requires SOC for OCV lookup. "
                "Ensure x1 columns contain an SOC column (e.g., 'SOC' or 'soc'). "
                f"Available x1 columns: {self.x1_cols}"
            )
        soc_idx = self.soc_idx
        cur_idx = self.current_idx if self.current_idx >= 0 else min(1, x1.shape[-1] - 1)

        if self._has_norm_stats:
            soc_phys = x1[:, :, soc_idx] * self._x1_std[soc_idx] + self._x1_mean[soc_idx]
            cur_phys = x1[:, :, cur_idx] * self._x1_std[cur_idx] + self._x1_mean[cur_idx]
        else:
            soc_phys, cur_phys = x1[:, :, soc_idx], x1[:, :, cur_idx]

        # ★ SOC 诊断：仅在全 NaN 或真正异常时告警（每个 session 一次）
        soc_nan_frac = float(torch.isnan(soc_phys).float().mean().cpu())
        soc_phys = torch.nan_to_num(soc_phys, nan=0.0)
        soc_range = float(soc_phys.max().cpu() - soc_phys.min().cpu())
        # 只在 SOC 全 NaN（数据缺失）时告警；SOC 范围小但非零属于正常现象
        # （如搁置段 SOC 不变、短窗口 SOC 变化 < 0.1%）
        if soc_nan_frac > 0.5:
            if not getattr(self, "_warned_soc_nan", False):
                self._warned_soc_nan = True
                print(f"  [WARN] physics_decode_voltage: SOC is {soc_nan_frac*100:.0f}% NaN! "
                      f"ECM OCV will be unreliable. "
                      f"Check x1 column [{soc_idx}]='{self.x1_cols[soc_idx] if soc_idx < len(self.x1_cols) else '?'}'.")
                print(f"  [HINT] x1 columns: {self.x1_cols}")

        soc_phys = self._soc_to_fraction(soc_phys)

        B, L = soc_phys.shape
        dt_t = torch.full((B,), self.dt, dtype=soc_phys.dtype, device=soc_phys.device)
        temperature_input = None
        if ecm_temperature is not None:
            temperature_input = torch.nan_to_num(
                ecm_temperature.to(dtype=soc_phys.dtype, device=soc_phys.device),
                nan=25.0, posinf=25.0, neginf=25.0,
            )
            if temperature_input.shape != soc_phys.shape:
                raise ValueError(
                    f"ECM temperature shape {tuple(temperature_input.shape)} does not "
                    f"match sequence shape {tuple(soc_phys.shape)}"
                )
        temperature_c = temperature_input if self.use_physics_temperature else None

        # ★ 使用逐时间步 ECM 参数（替代旧版窗口均值）
        if z_per_step is not None:
            phys_ps = self.get_physical_params_per_step(
                z_per_step, temperature_c=temperature_c,
            )
            R0_step = phys_ps["R0"]    # (B, L)
            R1_step = phys_ps["R1"]
            tau1_step = phys_ps["tau1"]
            R2_step = phys_ps["R2"]
            tau2_step = phys_ps["tau2"]
        else:
            window_temperature = (
                temperature_c.mean(dim=1) if temperature_c is not None else None
            )
            phys = self.get_physical_params(z, temperature_c=window_temperature)
            R0_step = phys["R0"].unsqueeze(1).expand(B, L)
            R1_step = phys["R1"].unsqueeze(1).expand(B, L)
            tau1_step = phys["tau1"].unsqueeze(1).expand(B, L)
            R2_step = phys["R2"].unsqueeze(1).expand(B, L)
            tau2_step = phys["tau2"].unsqueeze(1).expand(B, L)

        # ★ v5：绘图模式下对 ECM 参数做 EMA 平滑，消除 encoder 噪声导致的
        #   逐时间步参数高频抖动（表现为 ECM 电压剧烈振荡）
        if smooth_params and L > 32:
            alpha = 0.05  # EMA 平滑系数（越小越平滑）
            for param_tensor in [R0_step, R1_step, tau1_step, R2_step, tau2_step]:
                # 沿时间维度做 causal EMA: y[t] = α·x[t] + (1-α)·y[t-1]
                for t in range(1, L):
                    param_tensor[:, t] = alpha * param_tensor[:, t] + (1 - alpha) * param_tensor[:, t - 1]

        # ★ 修复：用可学习头从 z 预测 V1/V2 初始极化缩放因子。
        #   旧版 V1=I0*R1 在搁置段 (I0≈0) 退化为零 → ECM 电压平坦。
        #   新版：polarization_init_head 从窗口首步隐变量 z[:,0,:] 学习
        #   极化缩放因子 k1/k2，使搁置段也能有非零初始极化。
        I0 = cur_phys[:, 0]                              # (B,)
        z_init = z[:, 0, :] if z.dim() == 3 else z       # (B, z_dim)
        soc_offset, soc_scale = self._get_soc_calibration(z_init)
        soc_phys = torch.clamp(
            soc_phys * soc_scale.unsqueeze(1) + soc_offset.unsqueeze(1), 0.0, 1.0
        )
        raw_pol = self.polarization_init_head(z_init)     # (B, 2)
        k1 = F.softplus(raw_pol[:, 0]) + 0.1             # (B,)，min≈0.1
        k2 = F.softplus(raw_pol[:, 1]) + 0.1             # (B,)，min≈0.1
        # I0_smooth: 平滑 |I0|，当 I0≈0 时退化为 ~0.1A → 保留基础极化
        I0_smooth = torch.sqrt(I0.pow(2) + 0.01)         # (B,)，⊥≈0.1A
        # V1(0) = k1 * R1 * I0_smooth * sign(I0)，V2(0) 同理
        v1_sign = torch.where(I0 >= 0, torch.ones_like(I0), -torch.ones_like(I0))
        v1 = k1 * R1_step[:, 0] * I0_smooth * v1_sign
        v2 = k2 * R2_step[:, 0] * I0_smooth * v1_sign
        v_raw_base = torch.zeros_like(soc_phys)          # (B, L)
        ocv_correction_seq = self.ecm.ocv_correction_from_soc(
            soc_phys,
            delta_T=(temperature_input - 25.0 if temperature_input is not None else None),
        )
        if z_per_step is not None:
            ocv_state_offset_seq = self._get_ocv_state_offset(z_per_step)
        else:
            ocv_state_offset_seq = self._get_ocv_state_offset(z_init).unsqueeze(1).expand(B, L)
        file_state = self._get_ocv_file_state(z_init).unsqueeze(1)
        file_shape = self._get_ocv_file_shape(z_init).unsqueeze(1)
        file_curve = self._get_ocv_file_curve(z_init)
        curve_offset = (
            self._ocv_curve_basis(soc_phys) * file_curve.unsqueeze(1)
        ).sum(dim=-1)
        ocv_state_offset_seq = (
            ocv_state_offset_seq + file_state
            + file_shape * (1.0 - soc_phys).pow(2) + curve_offset
        )
        ocv_correction_seq = ocv_correction_seq + ocv_state_offset_seq

        for t in range(L):
            v_raw_base[:, t], v1, v2 = self.ecm.forward_single_step(
                soc_phys[:, t], cur_phys[:, t], v1, v2, dt_t,
                R0_step[:, t], R1_step[:, t], tau1_step[:, t],
                R2_step[:, t], tau2_step[:, t],
                delta_T=(
                    temperature_c[:, t] - 25.0
                    if temperature_c is not None else None
                ),
                include_ocv=True, include_ocv_correction=False)

        v_raw = v_raw_base + ocv_correction_seq

        # 首点对齐：匹配 _align_response_to_zero 预处理
        v_raw_aligned = v_raw - v_raw[:, 0:1]

        self._last_v_raw = v_raw
        self._last_v_raw_base = v_raw_base
        self._last_ocv_correction_seq = ocv_correction_seq
        self._last_ocv_state_offset_seq = ocv_state_offset_seq
        if self._has_norm_stats:
            vi = self.voltage_idx if self.voltage_idx >= 0 else 0
            v_aligned = (v_raw_aligned - self._x0_mean[vi]) / self._x0_std[vi]
        else:
            v_aligned = v_raw_aligned
        return v_aligned

    def physics_decode_impedance(
        self, z: torch.Tensor,
        z_per_step: Optional[torch.Tensor] = None,
        ecm_temperature: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """向后兼容：单频点阻抗解码（使用 self.impedance_freq_hz）。"""
        if not self.impedance_map:
            return None
        freq = self.impedance_freq_hz
        return self._decode_impedance_at_freq(
            z, freq, z_per_step=z_per_step, ecm_temperature=ecm_temperature,
        )

    def _decode_impedance_at_freq(
        self, z: torch.Tensor, freq_hz: float,
        z_per_step: Optional[torch.Tensor] = None,
        ecm_temperature: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """解码指定频率的阻抗实部 Re(Z) → Z-score 映射。"""
        z_idx = self.impedance_map.get(freq_hz, -1)
        if z_idx < 0 or (self._has_norm_stats and z_idx >= len(self._x0_mean)):
            return None
        from .ecm_physics import impedance_real_from_ecm

        if z_per_step is not None:
            phys_ps = self.get_physical_params_per_step(
                z_per_step, temperature_c=ecm_temperature,
            )
            z_raw = impedance_real_from_ecm(
                phys_ps["R0"], phys_ps["R1"], phys_ps["tau1"],
                phys_ps["R2"], phys_ps["tau2"],
                freq_hz=freq_hz,
            )
        else:
            window_temperature = None
            if ecm_temperature is not None and ecm_temperature.dim() == 2:
                window_temperature = ecm_temperature.mean(dim=1)
            phys = self.get_physical_params(z, temperature_c=window_temperature)
            z_raw = impedance_real_from_ecm(
                phys["R0"], phys["R1"], phys["tau1"],
                phys["R2"], phys["tau2"],
                freq_hz=freq_hz,
            )
        if self._has_norm_stats:
            z_raw = (z_raw - self._x0_mean[z_idx]) / self._x0_std[z_idx]
        return z_raw

    def physics_decode_impedance_multi(
        self, z: torch.Tensor,
        z_per_step: Optional[torch.Tensor] = None,
        ecm_temperature: Optional[torch.Tensor] = None,
    ) -> Dict[float, Optional[torch.Tensor]]:
        """多频点阻抗解码：返回 {freq_hz: tensor} 字典。

        每个 tensor 形状：(B,) 或 (B, L)（取决于是否提供 z_per_step）。
        热失控数据缺失频点 → 对应值为 None。
        """
        result: Dict[float, Optional[torch.Tensor]] = {}
        for freq_hz in sorted(self.impedance_map.keys()):
            result[freq_hz] = self._decode_impedance_at_freq(
                z, freq_hz, z_per_step=z_per_step,
                ecm_temperature=ecm_temperature,
            )
        return result

    def forward_with_physics(
        self, x0: torch.Tensor, x1: torch.Tensor,
        noise_scale: Optional[float] = None, return_physics: bool = True,
        smooth_ecm_params: bool = False,
        use_per_step_params: bool = False,
        ecm_temperature: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """完整前向传播（含物理信息 + 逐时间步隐状态）。

        Args:
            smooth_ecm_params: 若为 True，对逐时间步 ECM 参数做 EMA 平滑。
            use_per_step_params: 若为 False（训练默认），使用窗口均值 z
                提取一组恒定 ECM 参数。逐点模式仅用于兼容性实验。
        """
        mu, logvar, gru_all = self.encode(x0, x1, return_gru_all=True)
        z = self.reparameterize(mu, logvar, noise_scale=noise_scale)  # (B, L, z_dim)
        x0_hat = self.decode(x1, z)
        result = {"x0_hat": x0_hat, "mu": mu, "logvar": logvar, "z": z}
        if return_physics:
            # ★ 根据 use_per_step_params 选择 ECM 参数粒度：
            #   True（训练）→ per-step z → 逐时间步可变参数
            #   False（绘图）→ 窗口均值 z → 恒定参数，消除噪声振荡
            if use_per_step_params:
                z_per_step = z
                z_ecm_input = z  # 用于 impedance 的也是 per-step
            else:
                z_per_step = None      # physics_decode_voltage 收到 None → 窗口级参数
                z_ecm_input = z.mean(dim=1)  # impedance 也用窗口均值
            result["v_ecm"] = self.physics_decode_voltage(
                x1, z_ecm_input, z_per_step=z_per_step,
                smooth_params=smooth_ecm_params,
                ecm_temperature=ecm_temperature,
            )
            result["v_ecm_abs"] = getattr(self, "_last_v_raw", None)
            result["v_ecm_abs_base"] = getattr(self, "_last_v_raw_base", None)
            result["ocv_correction_seq"] = getattr(self, "_last_ocv_correction_seq", None)
            result["ocv_state_offset_seq"] = getattr(
                self, "_last_ocv_state_offset_seq", None
            )
            result["ocv_correction_knots"] = self.ecm.ocv_correction_values()
            result["ocv_temperature_coefficient_knots"] = (
                self.ecm.ocv_temperature_coefficient_values()
            )
            if ecm_temperature is not None and ecm_temperature.dim() == 2:
                phys_temperature = (
                    ecm_temperature if use_per_step_params
                    else ecm_temperature.mean(dim=1)
                )
            else:
                phys_temperature = None
            if use_per_step_params:
                result["phys_params"] = self.get_physical_params_per_step(
                    z, temperature_c=phys_temperature,
                )
            else:
                result["phys_params"] = self.get_physical_params(
                    z_ecm_input, temperature_c=phys_temperature,
                )
            result["z_per_step"] = z  # 保留原始 per-step z 供外部使用
            # 多频点阻抗（主接口）：窗口级参数时也传 z_per_step=None
            z_imp_per_step = z if use_per_step_params else None
            result["z_ecm_multi"] = self.physics_decode_impedance_multi(
                z_ecm_input, z_per_step=z_imp_per_step,
                ecm_temperature=ecm_temperature,
            )
            # 向后兼容：单频点阻抗
            result["z_ecm"] = self.physics_decode_impedance(
                z_ecm_input, z_per_step=z_imp_per_step,
                ecm_temperature=ecm_temperature,
            )
        return result

    def encode_full_sequence_mu(
        self,
        x0_full: torch.Tensor,
        x1_full: torch.Tensor,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """Encode complete files while carrying the causal GRU state."""
        if x0_full.dim() == 2:
            x0_full = x0_full.unsqueeze(0)
            x1_full = x1_full.unsqueeze(0)
        if x0_full.dim() != 3 or x1_full.dim() != 3:
            raise ValueError("x0_full and x1_full must be rank-2 or rank-3 tensors")
        if x0_full.shape[:2] != x1_full.shape[:2]:
            raise ValueError("x0_full and x1_full must share batch and time dimensions")

        chunk_size = max(int(chunk_size), 1)
        dyn_in = torch.cat([x0_full, x1_full], dim=-1)
        feat = self.encoder_proj(dyn_in)
        h = self.enc_h0.expand(-1, x0_full.size(0), -1).contiguous()
        chunks = []
        for start in range(0, x0_full.size(1), chunk_size):
            end = min(start + chunk_size, x0_full.size(1))
            gru_out, h = self.encoder_gru(feat[:, start:end, :], h)
            gru_out = self.enc_ln(gru_out)
            chunks.append(self.enc_mu(gru_out))
        if not chunks:
            return x0_full.new_empty((x0_full.size(0), 0, self.z_dim))
        return torch.cat(chunks, dim=1)

    def encode_continuous_chunk_mu(
        self,
        x0_chunk: torch.Tensor,
        x1_chunk: torch.Tensor,
        encoder_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a chronological chunk while carrying the causal GRU state.

        The returned state can be detached between chunks for truncated
        full-file backpropagation without resetting physical history.
        """
        if x0_chunk.dim() == 2:
            x0_chunk = x0_chunk.unsqueeze(0)
            x1_chunk = x1_chunk.unsqueeze(0)
        if x0_chunk.dim() != 3 or x1_chunk.dim() != 3:
            raise ValueError("x0_chunk and x1_chunk must be rank-2 or rank-3 tensors")
        if x0_chunk.shape[:2] != x1_chunk.shape[:2]:
            raise ValueError("x0_chunk and x1_chunk must share batch and time dimensions")
        if x0_chunk.size(1) == 0:
            raise ValueError("continuous encoder chunk cannot be empty")

        dyn_in = torch.cat([x0_chunk, x1_chunk], dim=-1)
        feat = self.enc_dropout(self.encoder_proj(dyn_in))
        if encoder_state is None:
            encoder_state = self.enc_h0.expand(
                -1, x0_chunk.size(0), -1,
            ).contiguous()
        gru_out, next_state = self.encoder_gru(feat, encoder_state)
        gru_out = self.enc_dropout_post_gru(self.enc_ln(gru_out))
        return self.enc_mu(gru_out), next_state

    def forward_continuous_ecm_chunk(
        self,
        z_chunk: torch.Tensor,
        x1_chunk: torch.Tensor,
        ecm_temperature: Optional[torch.Tensor] = None,
        rc_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        parameter_state: Optional[Dict[str, torch.Tensor]] = None,
        param_smooth_tau_s: float = 30.0,
    ) -> Dict[str, object]:
        """Run differentiable raw ECM recursion for a chronological chunk."""
        if z_chunk.dim() == 2:
            z_chunk = z_chunk.unsqueeze(0)
        if x1_chunk.dim() == 2:
            x1_chunk = x1_chunk.unsqueeze(0)
        if z_chunk.shape[:2] != x1_chunk.shape[:2]:
            raise ValueError("z_chunk and x1_chunk must share batch and time dimensions")
        if z_chunk.size(1) == 0:
            raise ValueError("continuous ECM chunk cannot be empty")
        if self.soc_idx < 0:
            raise RuntimeError("SOC column not found in x1; cannot run ECM simulation")

        soc_idx = self.soc_idx
        cur_idx = self.current_idx if self.current_idx >= 0 else min(1, x1_chunk.shape[-1] - 1)
        if self._has_norm_stats:
            soc_unscaled = x1_chunk[:, :, soc_idx] * self._x1_std[soc_idx] + self._x1_mean[soc_idx]
            cur_phys = x1_chunk[:, :, cur_idx] * self._x1_std[cur_idx] + self._x1_mean[cur_idx]
        else:
            soc_unscaled = x1_chunk[:, :, soc_idx]
            cur_phys = x1_chunk[:, :, cur_idx]
        soc_fraction_unclipped = soc_unscaled / max(float(self._resolved_soc_scale), 1e-12)
        previous_soc_offset = (
            None if parameter_state is None else parameter_state.get("soc_offset")
        )
        previous_soc_scale = (
            None if parameter_state is None else parameter_state.get("soc_scale")
        )
        if previous_soc_offset is None or previous_soc_scale is None:
            soc_offset, soc_scale = self._get_soc_calibration(z_chunk[:, 0, :])
        else:
            soc_offset, soc_scale = previous_soc_offset, previous_soc_scale
        effective_soc_unclipped = soc_fraction_unclipped * soc_scale.unsqueeze(1) + soc_offset.unsqueeze(1)
        soc_phys = torch.clamp(effective_soc_unclipped, 0.0, 1.0)

        temperature_input = None
        if ecm_temperature is not None:
            if ecm_temperature.dim() == 1:
                ecm_temperature = ecm_temperature.unsqueeze(0)
            temperature_input = torch.nan_to_num(
                ecm_temperature.to(device=z_chunk.device, dtype=z_chunk.dtype),
                nan=25.0, posinf=25.0, neginf=25.0,
            )
            if temperature_input.shape != soc_phys.shape:
                raise ValueError("ECM temperature shape must match the chunk time grid")
        temperature_c = temperature_input if self.use_physics_temperature else None

        raw_params = self.get_physical_params_per_step(z_chunk, temperature_c=temperature_c)
        slow_r3_raw, slow_tau3_raw = self._get_slow_rc_params(z_chunk)
        raw_params["R3"] = slow_r3_raw
        raw_params["tau3"] = slow_tau3_raw
        names = ("R0", "R1", "tau1", "R2", "tau2", "R3", "tau3")
        smoothed: Dict[str, torch.Tensor] = {}
        next_parameter_state: Dict[str, torch.Tensor] = {}
        next_parameter_state["soc_offset"] = soc_offset
        next_parameter_state["soc_scale"] = soc_scale
        alpha = 1.0
        if param_smooth_tau_s > 0.0:
            alpha = 1.0 - float(np.exp(-max(float(self.dt), 1e-9) / param_smooth_tau_s))
            alpha = min(max(alpha, 1e-4), 1.0)
        for name in names:
            source_log = torch.log(torch.clamp(raw_params[name], min=1e-12))
            previous = None if parameter_state is None else parameter_state.get(name)
            values = []
            for t in range(source_log.size(1)):
                current = source_log[:, t]
                filtered = current if previous is None else alpha * current + (1.0 - alpha) * previous
                values.append(torch.exp(filtered))
                previous = filtered
            smoothed[name] = torch.stack(values, dim=1)
            next_parameter_state[name] = previous

        raw_ocv_state_offset = self._get_ocv_state_offset(z_chunk)
        previous_offset = (
            None if parameter_state is None
            else parameter_state.get("ocv_state_offset")
        )
        offset_values = []
        for t in range(raw_ocv_state_offset.size(1)):
            current = raw_ocv_state_offset[:, t]
            filtered = (
                current if previous_offset is None
                else alpha * current + (1.0 - alpha) * previous_offset
            )
            offset_values.append(filtered)
            previous_offset = filtered
        ocv_state_offset = torch.stack(offset_values, dim=1)
        next_parameter_state["ocv_state_offset"] = previous_offset
        previous_file_state = (
            None if parameter_state is None
            else parameter_state.get("ocv_file_state")
        )
        file_state = (
            self._get_ocv_file_state(z_chunk[:, 0, :])
            if previous_file_state is None else previous_file_state
        )
        next_parameter_state["ocv_file_state"] = file_state
        previous_file_shape = (
            None if parameter_state is None
            else parameter_state.get("ocv_file_shape")
        )
        file_shape = (
            self._get_ocv_file_shape(z_chunk[:, 0, :])
            if previous_file_shape is None else previous_file_shape
        )
        next_parameter_state["ocv_file_shape"] = file_shape
        previous_file_curve = (
            None if parameter_state is None
            else parameter_state.get("ocv_file_curve")
        )
        file_curve = (
            self._get_ocv_file_curve(z_chunk[:, 0, :])
            if previous_file_curve is None else previous_file_curve
        )
        next_parameter_state["ocv_file_curve"] = file_curve
        low_soc_basis = (1.0 - soc_phys).pow(2)
        curve_offset = (
            self._ocv_curve_basis(soc_phys) * file_curve.unsqueeze(1)
        ).sum(dim=-1)
        ocv_state_offset = (
            ocv_state_offset
            + file_state.unsqueeze(1)
            + file_shape.unsqueeze(1) * low_soc_basis
            + curve_offset
        )

        previous_slow_state = (
            None if parameter_state is None else parameter_state.get("slow_rc_state")
        )
        if rc_state is None:
            current0 = cur_phys[:, 0]
            raw_pol = self.polarization_init_head(z_chunk[:, 0, :])
            k1 = F.softplus(raw_pol[:, 0]) + 0.1
            k2 = F.softplus(raw_pol[:, 1]) + 0.1
            current0_smooth = torch.sqrt(current0.pow(2) + 0.01)
            current0_sign = torch.where(current0 >= 0.0, 1.0, -1.0)
            v1 = k1 * smoothed["R1"][:, 0] * current0_smooth * current0_sign
            v2 = k2 * smoothed["R2"][:, 0] * current0_smooth * current0_sign
        else:
            v1, v2 = rc_state
        if previous_slow_state is None:
            current0 = cur_phys[:, 0]
            current0_smooth = torch.sqrt(current0.pow(2) + 0.01)
            current0_sign = torch.where(current0 >= 0.0, 1.0, -1.0)
            v3 = smoothed["R3"][:, 0] * current0_smooth * current0_sign
        else:
            v3 = previous_slow_state
        hysteresis_magnitude, hysteresis_tau = self._get_hysteresis_params(z_chunk)
        previous_hysteresis = (
            None if parameter_state is None
            else parameter_state.get("hysteresis_state")
        )
        h_state = (
            torch.zeros_like(cur_phys[:, 0])
            if previous_hysteresis is None else previous_hysteresis
        )

        dt_t = torch.full((z_chunk.size(0),), self.dt, dtype=z_chunk.dtype, device=z_chunk.device)
        base_values = []
        for t in range(z_chunk.size(1)):
            base, v1, v2 = self.ecm.forward_single_step(
                soc_phys[:, t], cur_phys[:, t], v1, v2, dt_t,
                smoothed["R0"][:, t], smoothed["R1"][:, t], smoothed["tau1"][:, t],
                smoothed["R2"][:, t], smoothed["tau2"][:, t],
                delta_T=(temperature_c[:, t] - 25.0 if temperature_c is not None else None),
                include_ocv=True, include_ocv_correction=False,
            )
            decay3 = torch.exp(-dt_t / torch.clamp(smoothed["tau3"][:, t], min=1e-6))
            v3 = v3 * decay3 + cur_phys[:, t] * smoothed["R3"][:, t] * (1.0 - decay3)
            base = base + v3
            decay_h = torch.exp(-dt_t / torch.clamp(hysteresis_tau[:, t], min=1e-6))
            h_target = torch.tanh(cur_phys[:, t] / 0.1)
            h_state = decay_h * h_state + (1.0 - decay_h) * h_target
            base = base + hysteresis_magnitude[:, t] * h_state
            base_values.append(base)
        voltage_base = torch.stack(base_values, dim=1)
        next_parameter_state["hysteresis_state"] = h_state
        correction = self.ecm.ocv_correction_from_soc(
            soc_phys,
            delta_T=(temperature_input - 25.0 if temperature_input is not None else None),
        )
        correction = correction + ocv_state_offset
        return {
            "v_ecm_abs": voltage_base + correction,
            "v_ecm_abs_base": voltage_base,
            "ocv_correction_seq": correction,
            "ocv_state_offset_seq": ocv_state_offset,
            "raw_ocv_state_offset_seq": raw_ocv_state_offset,
            "ocv_file_state": file_state,
            "ocv_file_shape": file_shape,
            "ocv_file_curve": file_curve,
            "phys_params": smoothed,
            "raw_phys_params": {name: raw_params[name] for name in names},
            "rc_state": (v1, v2),
            "slow_rc_state": v3,
            "hysteresis_state": h_state,
            "hysteresis_magnitude": hysteresis_magnitude,
            "hysteresis_tau": hysteresis_tau,
            "parameter_state": next_parameter_state,
            "soc_fraction_unclipped": soc_fraction_unclipped,
            "effective_soc_fraction_unclipped": effective_soc_unclipped,
            "soc_offset": soc_offset,
            "soc_scale": soc_scale,
            "current_phys": cur_phys,
        }

    def simulate_full_sequence(
        self,
        x0_full: torch.Tensor,
        x1_full: torch.Tensor,
        chunk_size: int = 512,
        param_smooth_tau_s: float = 30.0,
        ecm_temperature: Optional[torch.Tensor] = None,
        voltage_baseline_v: float = 0.0,
    ) -> Dict[str, object]:
        """全序列 ECM 仿真（可视化专用，GRU 隐状态 + ECM V1/V2 跨块延续）。

        不影响训练/评分任何主代码路径。专供 visualization.py 的 ECM 拟合图使用。

        核心修复：
        - 编码器 GRU 隐状态跨块延续（避免每块从 enc_h0 重置）
        - ECM 极化电压 V1/V2 跨块严格延续（消除滑窗刷新瞬态）
        - ECM 参数：训练辨识逐点参数 → 因果低通平滑轨迹，避免逐点噪声
        - 阻抗：使用平滑后的逐点 ECM 参数 → Re(Z)，避免 chunk 台阶

        Args:
            x0_full: (1, N, x0_dim) 或 (N, x0_dim)
            x1_full: (1, N, x1_dim) 或 (N, x1_dim)
            chunk_size: 每块步数（控制显存）
            param_smooth_tau_s: ECM 参数因果低通时间常数。设为 <=0 可关闭。

        Returns:
            {
              'v_ecm_full':  np.ndarray (N,)   ECM 仿真电压（V，首点对齐到真实首点）
              'v_ecm_raw_full': np.ndarray (N,) unaligned absolute ECM voltage (V)
              'z_ecm_full':  dict {freq_hz: np.ndarray (N,)} ECM 阻抗 Ω
              'v_true_full': np.ndarray (N,)   真实电压（V，物理值）
              'z_true_full': dict {freq_hz: np.ndarray (N,)} 真实阻抗 Ω
            }
        """
        from .ecm_physics import (
            OCV_SOC_BREAKPOINTS, OCV_VALUES,
            ENTROPY_SOC_BREAKPOINTS, ENTROPY_DUDT_V_K,
        )

        if x0_full.dim() == 2:
            x0_full = x0_full.unsqueeze(0)
            x1_full = x1_full.unsqueeze(0)

        device = next(self.parameters()).device
        x0_full = x0_full.to(device)
        x1_full = x1_full.to(device)
        N = x0_full.shape[1]

        if self.soc_idx < 0:
            raise RuntimeError("SOC column not found in x1; cannot run ECM simulation.")

        soc_idx = self.soc_idx
        cur_idx = self.current_idx if self.current_idx >= 0 else min(1, x1_full.shape[-1] - 1)

        if self._has_norm_stats:
            soc_full = x1_full[0, :, soc_idx] * self._x1_std[soc_idx] + self._x1_mean[soc_idx]
            cur_full = x1_full[0, :, cur_idx] * self._x1_std[cur_idx] + self._x1_mean[cur_idx]
        else:
            soc_full = x1_full[0, :, soc_idx]
            cur_full = x1_full[0, :, cur_idx]

        soc_full = self._soc_to_fraction(soc_full)

        vi = self.voltage_idx if self.voltage_idx >= 0 else 0
        if self._has_norm_stats:
            v_true_np = (x0_full[0, :, vi] * self._x0_std[vi] + self._x0_mean[vi]).cpu().numpy().astype(np.float64)
        else:
            v_true_np = x0_full[0, :, vi].cpu().numpy().astype(np.float64)

        z_true_np: Dict[float, np.ndarray] = {}
        for freq_hz, z_idx in self.impedance_map.items():
            if self._has_norm_stats:
                z_arr = (x0_full[0, :, z_idx] * self._x0_std[z_idx] + self._x0_mean[z_idx]).cpu().numpy()
            else:
                z_arr = x0_full[0, :, z_idx].cpu().numpy()
            z_true_np[freq_hz] = z_arr.astype(np.float64)

        # 分块编码器前向，GRU 隐状态延续
        with torch.no_grad():
            z_all = self.encode_full_sequence_mu(
                x0_full, x1_full, chunk_size=chunk_size,
            )[0]

        with torch.no_grad():
            soc_offset_all, soc_scale_all = self._get_soc_calibration(z_all[0:1, :])
            effective_soc_full = torch.clamp(
                soc_full * soc_scale_all[0] + soc_offset_all[0], 0.0, 1.0
            )
            raw_params_all = self.physics_param_head(z_all)
            R0_all, R1_all, tau1_all, R2_all, tau2_all = self.ecm.physical_params_from_z(raw_params_all)
            scale_R_all = self._get_temp_scale_R(z_all)
            scale_tau_all = self._get_temp_scale_tau(z_all)
            R0_all = R0_all * scale_R_all
            R1_all = R1_all * scale_R_all
            R2_all = R2_all * scale_R_all
            tau1_all = tau1_all * scale_tau_all
            tau2_all = tau2_all * scale_tau_all
            slow_r3_all, slow_tau3_all = self._get_slow_rc_params(z_all)
            hysteresis_magnitude_all, hysteresis_tau_all = self._get_hysteresis_params(z_all)
            if ecm_temperature is not None:
                temperature_full = torch.nan_to_num(
                    ecm_temperature.reshape(-1).to(device=device, dtype=torch.float32),
                    nan=25.0, posinf=25.0, neginf=25.0,
                )
                if temperature_full.numel() != N:
                    raise ValueError(
                        f"ECM temperature length {temperature_full.numel()} != sequence length {N}"
                    )
                if self.use_physics_temperature:
                    scale_R_T, scale_tau_T = self.ecm.arrhenius_temperature_scales(
                        temperature_full
                    )
                    R0_all = R0_all * scale_R_T
                    R1_all = R1_all * scale_R_T
                    R2_all = R2_all * scale_R_T
                    tau1_all = tau1_all * scale_tau_T
                    tau2_all = tau2_all * scale_tau_T
            else:
                temperature_full = None
            ocv_state_offset_all = self._get_ocv_state_offset(z_all)
            ocv_file_state_all = self._get_ocv_file_state(z_all[0:1, :]).unsqueeze(1)
            ocv_file_shape_all = self._get_ocv_file_shape(z_all[0:1, :]).unsqueeze(1)
            ocv_file_curve_all = self._get_ocv_file_curve(z_all[0:1, :])
            low_soc_basis_all = (1.0 - effective_soc_full).pow(2).unsqueeze(0)
            curve_offset_all = (
                self._ocv_curve_basis(effective_soc_full) * ocv_file_curve_all
            ).sum(dim=-1).unsqueeze(0)
            ocv_state_offset_all = (
                ocv_state_offset_all
                + ocv_file_state_all
                + ocv_file_shape_all * low_soc_basis_all
                + curve_offset_all
            )

        # 后半段只使用已经由模型辨识出的参数，转 NumPy 后做标量 RC 递推。
        # 这样避免 N 次 PyTorch 单步调用，长文件生图速度明显更快。
        def _to_np_1d(x: torch.Tensor) -> np.ndarray:
            return x.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)

        soc_np = _to_np_1d(effective_soc_full)
        cur_np = _to_np_1d(cur_full)
        R0_np = _to_np_1d(R0_all)
        R1_np = _to_np_1d(R1_all)
        R2_np = _to_np_1d(R2_all)
        tau1_np = np.maximum(_to_np_1d(tau1_all), 1e-9)
        tau2_np = np.maximum(_to_np_1d(tau2_all), 1e-9)
        R3_np = np.maximum(_to_np_1d(slow_r3_all), 1e-12)
        tau3_np = np.maximum(_to_np_1d(slow_tau3_all), 1e-9)
        hysteresis_magnitude_np = _to_np_1d(hysteresis_magnitude_all)
        hysteresis_tau_np = np.maximum(_to_np_1d(hysteresis_tau_all), 1e-9)
        ocv_state_offset_np = _to_np_1d(ocv_state_offset_all)

        def _causal_log_ema_np(values: np.ndarray, tau_s: float) -> np.ndarray:
            if values.size <= 1 or tau_s <= 0:
                return values
            alpha = 1.0 - float(np.exp(-max(float(self.dt), 1e-9) / max(float(tau_s), 1e-9)))
            alpha = min(max(alpha, 1e-4), 1.0)
            src = np.log(np.maximum(values, 1e-12))
            out = np.empty_like(src)
            out[0] = src[0]
            for i in range(1, src.shape[0]):
                out[i] = alpha * src[i] + (1.0 - alpha) * out[i - 1]
            return np.exp(out)

        if param_smooth_tau_s > 0:
            R0_np = _causal_log_ema_np(R0_np, param_smooth_tau_s)
            R1_np = _causal_log_ema_np(R1_np, param_smooth_tau_s)
            R2_np = _causal_log_ema_np(R2_np, param_smooth_tau_s)
            tau1_np = np.maximum(_causal_log_ema_np(tau1_np, param_smooth_tau_s), 1e-9)
            tau2_np = np.maximum(_causal_log_ema_np(tau2_np, param_smooth_tau_s), 1e-9)
            R3_np = np.maximum(_causal_log_ema_np(R3_np, param_smooth_tau_s), 1e-12)
            tau3_np = np.maximum(_causal_log_ema_np(tau3_np, param_smooth_tau_s), 1e-9)
            alpha = 1.0 - float(np.exp(
                -max(float(self.dt), 1e-9) / max(float(param_smooth_tau_s), 1e-9)
            ))
            alpha = min(max(alpha, 1e-4), 1.0)
            for i in range(1, ocv_state_offset_np.shape[0]):
                ocv_state_offset_np[i] = (
                    alpha * ocv_state_offset_np[i]
                    + (1.0 - alpha) * ocv_state_offset_np[i - 1]
                )

        with torch.no_grad():
            z0 = z_all[0:1]
            raw_pol = self.polarization_init_head(z0)
            k1 = float((F.softplus(raw_pol[:, 0]) + 0.1).detach().cpu().item())
            k2 = float((F.softplus(raw_pol[:, 1]) + 0.1).detach().cpu().item())

        I0 = float(cur_np[0])
        I0_smooth = float(np.sqrt(I0 * I0 + 0.01))
        v_sign = 1.0 if I0 >= 0.0 else -1.0
        v1 = k1 * R1_np[0] * I0_smooth * v_sign
        v2 = k2 * R2_np[0] * I0_smooth * v_sign
        v3 = R3_np[0] * I0_smooth * v_sign
        h_state = 0.0

        ocv_np = np.interp(soc_np, OCV_SOC_BREAKPOINTS, OCV_VALUES).astype(np.float64, copy=False)
        temperature_np = (
            _to_np_1d(temperature_full) if temperature_full is not None else None
        )
        if self.use_physics_temperature and temperature_full is not None:
            entropy_np = np.interp(
                soc_np, ENTROPY_SOC_BREAKPOINTS, ENTROPY_DUDT_V_K
            )
            ocv_np = ocv_np + (temperature_np - 25.0) * entropy_np
        correction_bp = self.ecm.ocv_correction_soc_bp.detach().cpu().numpy()
        correction_v = self.ecm.ocv_correction_values().detach().cpu().numpy()
        ocv_np = ocv_np + np.interp(soc_np, correction_bp, correction_v)
        if temperature_full is not None:
            coefficient_v = (
                self.ecm.ocv_temperature_coefficient_values().detach().cpu().numpy()
            )
            bounded_delta_t = np.clip(temperature_np - 25.0, -30.0, 100.0)
            ocv_np = ocv_np + bounded_delta_t * np.interp(
                soc_np, correction_bp, coefficient_v
            )
        ocv_np = ocv_np + ocv_state_offset_np

        v_ecm_np = np.empty(N, dtype=np.float64)
        dt_val = max(float(self.dt), 1e-9)
        for i in range(N):
            decay1 = float(np.exp(-dt_val / tau1_np[i]))
            decay2 = float(np.exp(-dt_val / tau2_np[i]))
            v1 = v1 * decay1 + cur_np[i] * R1_np[i] * (1.0 - decay1)
            v2 = v2 * decay2 + cur_np[i] * R2_np[i] * (1.0 - decay2)
            decay3 = float(np.exp(-dt_val / tau3_np[i]))
            v3 = v3 * decay3 + cur_np[i] * R3_np[i] * (1.0 - decay3)
            decay_h = float(np.exp(-dt_val / hysteresis_tau_np[i]))
            h_target = float(np.tanh(cur_np[i] / 0.1))
            h_state = decay_h * h_state + (1.0 - decay_h) * h_target
            v_ecm_np[i] = (
                ocv_np[i] + cur_np[i] * R0_np[i] + v1 + v2 + v3
                + hysteresis_magnitude_np[i] * h_state
            )

        z_ecm_np: Dict[float, np.ndarray] = {}
        for freq_hz in self.impedance_map:
            omega = 2.0 * np.pi * float(freq_hz)
            z_ecm_np[freq_hz] = (
                R0_np
                + R1_np / (1.0 + (omega * tau1_np) ** 2)
                + R2_np / (1.0 + (omega * tau2_np) ** 2)
                + R3_np / (1.0 + (omega * tau3_np) ** 2)
            ).astype(np.float64, copy=False)

        # Preserve the independent open-loop prediction. The optional observer
        # uses only residuals available strictly before the predicted point.
        v_ecm_open_loop_np = v_ecm_np.copy()
        v_true_absolute_np = v_true_np + float(voltage_baseline_v)
        v_ecm_observer_np = self.apply_causal_voltage_observer(
            v_ecm_open_loop_np,
            v_true_absolute_np,
            tau_s=float(self.ocv_observer_tau_s.detach().cpu()),
            gain=float(self.ocv_observer_gain.detach().cpu()),
            dt_s=float(self.dt),
        )
        v_ecm_raw_np = v_ecm_open_loop_np

        # Legacy first-point alignment retained for existing consumers.
        v_ecm_np = v_ecm_np - v_ecm_np[0] + v_true_np[0]

        return {
            "v_ecm_full": v_ecm_np,
            "v_ecm_raw_full": v_ecm_raw_np,
            "v_ecm_open_loop_full": v_ecm_open_loop_np,
            "v_ecm_observer_full": v_ecm_observer_np,
            "z_ecm_full": z_ecm_np,
            "v_true_full": v_true_np,
            "z_true_full": z_true_np,
            "ecm_params_full": {
                "R0": R0_np, "R1": R1_np, "tau1": tau1_np,
                "R2": R2_np, "tau2": tau2_np,
                "R3": R3_np, "tau3": tau3_np,
                "hysteresis_magnitude": hysteresis_magnitude_np,
                "hysteresis_tau": hysteresis_tau_np,
                "soc_offset": float(soc_offset_all[0].detach().cpu()),
                "soc_scale": float(soc_scale_all[0].detach().cpu()),
                "ocv_state_offset": ocv_state_offset_np,
            },
        }

    @staticmethod
    def apply_causal_voltage_observer(
        open_loop_voltage: np.ndarray,
        measured_voltage: np.ndarray,
        tau_s: float,
        gain: float,
        dt_s: float = 1.0,
    ) -> np.ndarray:
        """Apply a one-step-ahead bias observer without same-step leakage."""
        open_loop = np.asarray(open_loop_voltage, dtype=np.float64)
        measured = np.asarray(measured_voltage, dtype=np.float64)
        if open_loop.shape != measured.shape:
            raise ValueError("open-loop and measured voltage must share shape")
        prediction = np.empty_like(open_loop)
        if open_loop.size == 0:
            return prediction
        alpha = 1.0 if tau_s <= 0.0 else 1.0 - float(
            np.exp(-max(float(dt_s), 1e-9) / max(float(tau_s), 1e-9))
        )
        alpha = min(max(alpha, 1e-6), 1.0)
        state = 0.0
        for index in range(open_loop.size):
            prediction[index] = open_loop[index] + float(gain) * state
            residual = measured[index] - open_loop[index]
            if np.isfinite(residual):
                state = alpha * residual + (1.0 - alpha) * state
        return prediction


def load_pretrained_weights(
    model: nn.Module,
    ckpt_path: str,
    device: torch.device,
    strict: bool = False,
) -> None:
    """加载预训练模型权重（支持部分匹配）。"""
    if not ckpt_path:
        return
    if not os.path.exists(ckpt_path):
        print(f"Pretrained checkpoint not found: {ckpt_path}")
        return

    try:
        raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        raw = torch.load(ckpt_path, map_location=device)
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        ckpt_state = raw["state_dict"]
    elif isinstance(raw, dict):
        ckpt_state = raw
    else:
        print(f"Unsupported checkpoint format: {type(raw)}")
        return

    model_state = model.state_dict()
    if strict:
        model.load_state_dict(ckpt_state, strict=True)
        print(f"Loaded pretrained checkpoint in strict mode: {ckpt_path}")
        return

    loadable = {
        k: v for k, v in ckpt_state.items()
        if (k in model_state and getattr(v, "shape", None) == model_state[k].shape)
    }
    skipped = sorted([k for k in ckpt_state.keys() if k not in loadable])
    model_state.update(loadable)
    model.load_state_dict(model_state, strict=False)
    print(f"Loaded pretrained checkpoint (partial): {ckpt_path}")
    print(f"Matched params: {len(loadable)}, skipped params: {len(skipped)}")
    if skipped:
        preview = ", ".join(skipped[:8])
        suffix = " ..." if len(skipped) > 8 else ""
        print(f"Skipped keys (shape/name mismatch): {preview}{suffix}")
