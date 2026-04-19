"""
Layer-1: DifferenceAttention — 跨时相交叉注意力差异提取模块

核心公式:
    diff = CrossAttn(Q=Wq·fA, K=Wk·fB, V=Wv·fB) - fA

输入: f_A, f_B ∈ R^(B×C×H'×W'), C=128
输出: diff_map ∈ R^(B×C×H'×W')
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferenceAttention(nn.Module):
    def __init__(self, channels=128, num_heads=8):
        """
        Args:
            channels: 输入特征通道数 (默认 128, 对应 backbone head 输出)
            num_heads: 多头注意力的头数
        """
        super(DifferenceAttention, self).__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        assert channels % num_heads == 0, \
            f"channels({channels}) must be divisible by num_heads({num_heads})"

        # 线性投影层: Q 来自 f_A, K/V 来自 f_B
        self.W_q = nn.Linear(channels, channels, bias=False)
        self.W_k = nn.Linear(channels, channels, bias=False)
        self.W_v = nn.Linear(channels, channels, bias=False)
        self.W_out = nn.Linear(channels, channels, bias=False)  # 可学习输出投影层

        # 可学习残差缩放因子，初始化为 0 (训练初期退化为恒等映射)
        self.gamma = nn.Parameter(torch.zeros(1))

        # 可选的 LayerNorm
        self.norm = nn.LayerNorm(channels)

        self._reset_parameters()

    def _reset_parameters(self):
        """Xavier 初始化投影权重"""
        for m in [self.W_q, self.W_k, self.W_v, self.W_out]:
            nn.init.xavier_uniform_(m.weight)

    def forward(self, f_A, f_B):
        """
        Args:
            f_A: 时相A特征 (B, C, H', W')
            f_B: 时相B特征 (B, C, H', W')

        Returns:
            diff_map: 差异特征图 (B, C, H', W')
        """
        B, C, H, W = f_A.shape

        # 将空间维度展平为序列: (B, C, H*W) -> (B, H*W, C)
        f_A_flat = f_A.flatten(2).permute(0, 2, 1)  # (B, N, C), N=H*W
        f_B_flat = f_B.flatten(2).permute(0, 2, 1)  # (B, N, C)

        # 线性投影到 Q/K/V 空间
        Q = self.W_q(f_A_flat)  # (B, N, C), query 从 A 来
        K = self.W_k(f_B_flat)  # (B, N, C), key 从 B 来
        V = self.W_v(f_B_flat)  # (B, N, C), value 从 B 来

        # 多头交叉注意力
        attn_out = F.multi_head_attention_forward(
            query=Q.transpose(0, 1),   # (N, B, C)
            key=K.transpose(0, 1),      # (N, B, C)
            value=V.transpose(0, 1),    # (N, B, C)
            embed_dim_to_check=C,
            num_heads=self.num_heads,
            in_proj_weight=None,  # 已手动投影
            in_proj_bias=None,
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0.0,
            out_proj_weight=self.W_out.weight.t(),  # 可学习输出投影
            out_proj_bias=None,
            training=self.training,
            need_weights=False,
            use_separate_proj_weight=True,
            q_proj_weight=self.W_q.weight.t(),
            k_proj_weight=self.W_k.weight.t(),
            v_proj_weight=self.W_v.weight.t(),
            static_k=None,
            static_v=None,
        )[0].transpose(0, 1)  # (B, N, C)

        # 残差连接 + 缩放
        diff_flat = self.gamma * (attn_out - f_A_flat)

        # LayerNorm
        diff_flat = self.norm(diff_flat)

        # 恢复空间维度: (B, N, C) -> (B, C, H, W)
        diff_map = diff_flat.permute(0, 2, 1).reshape(B, C, H, W)

        return diff_map
