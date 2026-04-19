"""
Layer-2: MultiScaleInteractionBlock — 多尺度深度可分离卷积交互模块

核心流程:
    X = Concat(f, diff) → 256ch
    Y_d = DConv_d(X), d ∈ {1, 2, 4, 8} (4路并行 DWSC)
    out = Fuse(Concat(Y_1;Y_2;Y_4;Y_8)) → 512→128ch

输入: f_A/f_B/diff 各 R^(B×128×H'×W')
输出: interacted_f ∈ R^(B×128×H'×W')
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """单路深度可分离卷积: Depthwise(dilated) + Pointwise + BN + ReLU"""

    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1):
        super(DepthwiseSeparableConv, self).__init__()
        padding = (kernel_size // 2) * dilation

        self.dw_conv = nn.Conv2d(
            in_ch, in_ch, kernel_size=kernel_size,
            stride=1, padding=padding, dilation=dilation,
            groups=in_ch, bias=False
        )
        self.pw_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.dw_conv(x)
        x = self.pw_conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class MultiScaleInteractionBlock(nn.Module):
    def __init__(self, channels=128, dilations=(1, 2, 4, 8)):
        """
        Args:
            channels: 基础通道数 (默认 128)
            dilations: 膨胀率元组，控制多尺度感受野范围
        """
        super(MultiScaleInteractionBlock, self).__init__()
        self.channels = channels

        # 拼接后通道数: f(128) + diff(128) = 256
        concat_ch = channels * 2

        # 4路并行 DWSC，每路独立膨胀率
        self.dconv_branches = nn.ModuleList([
            DepthwiseSeparableConv(
                in_ch=concat_ch,
                out_ch=channels,
                dilation=d
            ) for d in dilations
        ])

        # Fuse 层: 4路拼接 4*128=512 → 128
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * len(dilations), channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, f, diff_map):
        """
        Args:
            f: 单时相特征 (B, C, H', W'), C=128
            diff_map: 差异先验特征 (B, C, H', W')

        Returns:
            interacted_f: 交互后的增强特征 (B, C, H', W')
        """
        # Step 1: 通道拼接 f ⊕ diff → 256ch
        x = torch.cat([f, diff_map], dim=1)  # (B, 256, H', W')

        # Step 2: 4路并行 DWSC
        branch_outputs = []
        for dconv in self.dconv_branches:
            branch_outputs.append(dconv(x))

        # Step 3: 通道维度拼接所有分支输出
        multi_scale_feat = torch.cat(branch_outputs, dim=1)  # (B, 512, H', W')

        # Step 4: Fuse 融合
        out = self.fuse(multi_scale_feat)  # (B, 128, H', W')

        return out
