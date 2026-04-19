"""
Layer-3: GradientGate — 空间梯度门控增强模块

核心流程:
    s = ||diff||₂  (边界强度标量, C维→1ch)
    g = σ(Conv₃([f; s]))  (空间门控信号, 值域(0,1))
    Δ_self = f - AvgPool₃(f)  (自身空间梯度)
    f_out = f + β·g⊙Δ_self

输入:
    interacted_f ∈ R^(B×C×H'×W') — 来自 Layer-2
    diff_map ∈ R^(B×C×H'×W') — 来自 Layer-1

输出:
    f_cd, f_seg ∈ R^(B×C×H'×W') — 分别供 CD/Seg 分支使用
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientGate(nn.Module):
    def __init__(self, channels=128, gate_channels=64):
        """
        Args:
            channels: 输入特征通道数 (默认 128)
            gate_channels: 门控网络中间通道数
        """
        super(GradientGate, self).__init__()
        self.channels = channels

        # Step 2: 空间门控生成网络
        # 输入: Concat(f, s) → (C+1)ch → Conv3x3 → BN → Sigmoid → 1ch
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels + 1, gate_channels, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(gate_channels),
            nn.Conv2d(gate_channels, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        # Step 4: 可学习门控强度参数 β
        self.beta_cd = nn.Parameter(torch.tensor(0.5))   # CD 分支门控系数
        self.beta_seg = nn.Parameter(torch.tensor(0.5))  # Seg 分支门控系数

        # Step 3: 自身梯度的 AvgPool
        self.avgpool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

    def forward(self, interacted_f, diff_map):
        """
        Args:
            interacted_f: 多尺度交互后的特征 (B, C, H', W')
            diff_map: 差异先验特征 (B, C, H', W')

        Returns:
            f_cd: 门控增强特征 for CD 分支 (B, C, H', W')
            f_seg: 门控增强特征 for Seg 分支 (B, C, H', W')
        """
        B, C, H, W = interacted_f.shape

        # Step 1: 边界强度标量 s = ||diff||₂
        # (B, C, H, W) → (B, 1, H, W)
        s = torch.norm(diff_map, p=2, dim=1, keepdim=True)

        # Step 2: 空间门控 g = σ(Conv([f; s]))
        # 拼接: (B, C+1, H, W)
        gate_input = torch.cat([interacted_f, s], dim=1)
        g = self.gate_conv(gate_input)  # (B, 1, H, W), 值域(0,1)

        # Step 3: 自身空间梯度 Δ_self = f - AvgPool₃(f)
        delta_self = interacted_f - self.avgpool(interacted_f)  # (B, C, H, W)

        # Step 4: 门控融合 (CD & Seg 各自独立)
        f_cd = interacted_f + self.beta_cd * g * delta_self
        f_seg = interacted_f + self.beta_seg * g * delta_self

        return f_cd, f_seg
