"""
JBTO (Joint Boundary-Enhanced Task Optimization) 完整模型

架构: Backbone(SSCDl.FCN) → L1(DifferenceAttention) → L2(MultiScaleInteraction) → L3(GradientGate) → Heads

继承 SSCDl 的 backbone 和分类头，在特征流中插入三层 JBTO 创新模块。
输出: (change_map, seg_A, seg_B) 三元组，各上采样至原始分辨率
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.SSCDl import SSCDl, FCN, ResBlock, initialize_weights
from layers.difference_attention import DifferenceAttention
from layers.multiscale_interaction import MultiScaleInteractionBlock
from layers.gradient_gate import GradientGate


class JBTO(nn.Module):
    def __init__(self, in_channels=3, num_classes=7):
        """
        Args:
            in_channels: 输入图像通道数 (默认 3 for RGB)
            num_classes: 语义分割类别数 (SECOND 数据集: 7)
        """
        super(JBTO, self).__init__()
        self.num_classes = num_classes

        # ─── Module 0: Backbone (复用 SSCDl 的 FCN) ───
        # 包含 ResNet34 (layer0~layer4) + head(512→128)
        self.backbone = FCN(in_channels=in_channels, pretrained=True)

        # ─── Module 1: Layer-1 DifferenceAttention ───
        self.l1_diff_attn = DifferenceAttention(channels=128, num_heads=8)

        # ─── Module 2: Layer-2 MultiScaleInteractionBlock ───
        self.l2_multiscale = MultiScaleInteractionBlock(channels=128, dilations=(1, 2, 4, 8))

        # ─── Module 3: Layer-3 GradientGate ───
        self.l3_gate = GradientGate(channels=128)

        # ─── Module 4: Classification Heads (复用SSCDl原有) ───
        # CD 分支: resCD(6层ResBlock) + classifierCD(Conv1x1→1)
        self.resCD = self._make_layer_rescd(256, 128, 6)
        self.classifierCD = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=1)
        )

        # Seg 分支 A/B
        self.classifierA = nn.Conv2d(128, num_classes, kernel_size=1)
        self.classifierB = nn.Conv2d(128, num_classes, kernel_size=1)

        # 初始化新增参数
        initialize_weights(
            self.resCD, self.classifierCD,
            self.classifierA, self.classifierB
        )

    @staticmethod
    def _make_layer_rescd(inplanes, planes, blocks):
        """构建 CD 分支的残差卷积层 (与 SSCDl 一致)"""
        downsample = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=1, bias=False),
            nn.BatchNorm2d(planes)
        )
        layers = [ResBlock(inplanes, planes, stride=1, downsample=downsample)]
        for _ in range(1, blocks):
            layers.append(ResBlock(planes, planes))
        return nn.Sequential(*layers)

    def base_forward(self, x):
        """
        Backbone 前向传播 (与 SSCDl.base_forward 完全一致)
        输入: x ∈ R^(B×3×H×W)
        输出: f ∈ R^(B×128×H'×W'), H'=H/16
        """
        x = self.backbone.layer0(x)   # size: 1/4
        x = self.backbone.maxpool(x)  # size: 1/4
        x = self.backbone.layer1(x)   # size: 1/4
        x = self.backbone.layer2(x)   # size: 1/8
        x = self.backbone.layer3(x)   # size: 1/16
        x = self.backbone.layer4(x)
        x = self.backbone.head(x)
        return x

    def forward(self, x1, x2):
        """
        JBTO 完整前向传播流水线

        Args:
            x1: 时相A图像 (B, 3, H, W)
            x2: 时相B图像 (B, 3, H, W)

        Returns:
            change_up: 变化检测图 (B, 1, H, W), 上采样至原始分辨率
            segA_up:   时相A语义分割图 (B, num_classes, H, W), 上采样至原始分辨率
            segB_up:   时相B语义分割图 (B, num_classes, H, W), 上采样至原始分辨率
        """
        ori_size = x1.size()[2:]

        # ─── Backbone ───
        f_A = self.base_forward(x1)  # (B, 128, H', W')
        f_B = self.base_forward(x2)

        # ─── L1: DifferenceAttention → diff_map ───
        diff_map = self.l1_diff_attn(f_A, f_B)  # (B, 128, H', W')

        # ─── L2: MultiScaleInteractionBlock → interacted_f ───
        interacted_f_A = self.l2_multiscale(f_A, diff_map)
        interacted_f_B = self.l2_multiscale(f_B, diff_map)

        # ─── L3: GradientGate → f_cd / f_seg ───
        f_cd_A, f_seg_A = self.l3_gate(interacted_f_A, diff_map)
        f_cd_B, f_seg_B = self.l3_gate(interacted_f_B, diff_map)

        # ─── Classification Heads ───
        # CD 分支: cat(f_cd_A, f_cd_B) → resCD → classifierCD
        change = self._cd_forward(f_cd_A, f_cd_B)

        # Seg 分支
        seg_A = self.classifierA(f_seg_A)
        seg_B = self.classifierB(f_seg_B)

        # ─── 上采样至原始分辨率 ───
        change_up = F.interpolate(change, size=ori_size, mode='bilinear', align_corners=True)
        segA_up = F.interpolate(seg_A, size=ori_size, mode='bilinear', align_corners=True)
        segB_up = F.interpolate(seg_B, size=ori_size, mode='bilinear', align_corners=True)

        return change_up, segA_up, segB_up

    def _cd_forward(self, f1, f2):
        """
        CD 分支前向传播 (与 SSCDl.CD_forward 结构一致，输入替换为门控后特征)
        """
        x = torch.cat([f1, f2], dim=1)  # (B, 256, H', W')
        x = self.resCD(x)
        change = self.classifierCD(x)
        return change
