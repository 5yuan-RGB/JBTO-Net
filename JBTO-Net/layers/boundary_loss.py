"""
语义边界GT监督损失函数 L_bndy^sem

核心公式:
    L_bndy = (1/CHW) * Σ_c Σ_p w(p) * || ∇P_pred(p,c) - ∇Y_gt(p,c) ||_1

其中:
    - 预测端: P_pred = softmax(z), ∇P_pred = Sobel(P_pred) / max(Sobel(P_pred))
    - GT端:   Y_gt = GaussBlur(OneHot(label)), ∇Y_gt = Sobel(Y_gt) / max(Sobel(Y_gt))
    - 加权:   w(p) = y^cd(p) + δ, y^cd = I[label_A ≠ label_B], δ=0.1
    - 遍历所有类别 c ∈ [0, C-1]，包括 class 0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticBoundaryLoss(nn.Module):
    """
    语义边界GT监督损失

    将预测端 softmax 概率的 Sobel 梯度，对齐到 GT one-hot 标签的 Sobel 梯度，
    通过变化区域 mask 加权缓解类别不平衡。
    """

    def __init__(self,
                 num_classes=7,
                 kernel_size_gauss=7,
                 sigma_gauss=1.0,
                 delta_weight=0.1,
                 eps=1e-8):
        """
        Args:
            num_classes: 语义类别总数（含背景类 class 0）
            kernel_size_gauss: GT 高斯模糊核大小
            sigma_gauss: GT 高斯模糊标准差
            delta_weight: 非变化区域保底权重 δ
            eps: 数值稳定常数
        """
        super(SemanticBoundaryLoss, self).__init__()
        self.num_classes = num_classes
        self.kernel_size_gauss = kernel_size_gauss
        self.sigma_gauss = sigma_gauss
        self.delta_weight = delta_weight
        self.eps = eps

        # Sobel 核 (注册为 buffer，不参与训练)
        sobel_x = torch.tensor([[-1., 0., 1.],
                                 [-2., 0., 2.],
                                 [-1., 0., 1.]], dtype=torch.float32)
        sobel_y = sobel_x.t()
        # 形状: (1, 1, 3, 3)，后续通过 groups=C 对每类独立卷积
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))

        # 高斯模糊核 (预计算)
        self._build_gaussian_kernel()

    def _build_gaussian_kernel(self):
        """构建可分离高斯模糊核"""
        k = self.kernel_size_gauss
        sigma = self.sigma_gauss
        # 1D 高斯核
        coords = torch.arange(k, dtype=torch.float32) - k // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        # 2D 可分离核: 外积
        kernel_2d = g.unsqueeze(1) @ g.unsqueeze(0)
        self.register_buffer('gauss_kernel', kernel_2d.view(1, 1, k, k))

    def _get_sobel_gradient(self, x):
        """
        计算 Sobel 梯度幅值并逐样本 max 归一化到 [0, 1]

        Args:
            x: (B, C, H, W) 连续概率场

        Returns:
            grad_normed: (B, C, H, W), 值域 [0, 1]
        """
        B, C, H, W = x.shape

        # 扩展 Sobel 核到 (C, 1, 3, 3) 以支持 groups 卷积
        sobel_x = self.sobel_x.expand(C, -1, -1, -1)  # (C, 1, 3, 3)
        sobel_y = self.sobel_y.expand(C, -1, -1, -1)

        # groups=C: 每个 channel 独立做 Sobel
        Gx = F.conv2d(x, sobel_x, padding=1, groups=C)
        Gy = F.conv2d(x, sobel_y, padding=1, groups=C)

        # 梯度幅值
        grad_raw = torch.sqrt(Gx ** 2 + Gy ** 2 + self.eps)

        # 逐样本归一化: 除以每个样本每类的最大值
        # (B, C, H, W) -> (B, C, 1, 1)
        max_val = grad_raw.amax(dim=(2, 3), keepdim=True)
        grad_normed = grad_raw / (max_val + self.eps)

        return grad_normed

    def _prepare_gt_gradient(self, label):
        """
        从类别标签索引计算归一化的 GT Sobel 梯度

        Args:
            label: (B, H, W), 类别索引 {0, 1, ..., C-1}

        Returns:
            gt_grad: (B, C, H, W), 归一化后值域 [0, 1]
        """
        B, H, W = label.shape
        C = self.num_classes

        # Step 1: One-hot 编码（保留所有类别含 class 0）
        Y_onehot = F.one_hot(label.long(), C).float()  # (B, H, W, C)
        Y_onehot = Y_onehot.permute(0, 3, 1, 2)       # (B, C, H, W)

        # Step 2: 高斯模糊 (groups=C, 每个 channel 独立平滑)
        gauss_k = self.gauss_kernel.expand(C, -1, -1, -1)  # (C, 1, k, k)
        Y_smooth = F.conv2d(Y_onehot, gauss_k, padding=self.kernel_size_gauss // 2, groups=C)
        Y_smooth = Y_smooth.clamp(0.0, 1.0)

        # Step 3: Sobel 梯度 + 逐样本 max 归一化
        gt_grad = self._get_sobel_gradient(Y_smooth)

        return gt_grad

    def forward(self, pred_logits_A, pred_logits_B, label_A, label_B):
        """
        Args:
            pred_logits_A: (B, C, H, W) 时相A 分割 logits (未 softmax)
            pred_logits_B: (B, C, H, W) 时相B 分割 logits (未 softmax)
            label_A:       (B, H, W) 时相A 语义类别索引
            label_B:       (B, H, W) 时相B 语义类别索引

        Returns:
            loss: 标量，A/B 时相平均的边界损失
        """
        # === 预测端梯度 ===
        P_pred_A = F.softmax(pred_logits_A, dim=1)  # (B, C, H, W)
        P_pred_B = F.softmax(pred_logits_B, dim=1)

        pred_grad_A = self._get_sobel_gradient(P_pred_A)  # (B, C, H, W), [0,1]
        pred_grad_B = self._get_sobel_gradient(P_pred_B)

        # === GT端梯度 ===
        gt_grad_A = self._prepare_gt_gradient(label_A)     # (B, C, H, W), [0,1]
        gt_grad_B = self._prepare_gt_gradient(label_B)

        # === 变化区域 mask 加权 w(p) = y^cd(p) + δ ===
        # y^cd = I[label_A != label_B] ∈ {0, 1}
        y_cd = (label_A != label_B).float().unsqueeze(1)  # (B, 1, H, W)
        w = y_cd + self.delta_weight                       # 变化内≈1.1, 变化外≈0.1

        # === L1 距离 + 加权 ===
        loss_A = (w * torch.abs(pred_grad_A - gt_grad_A)).mean()
        loss_B = (w * torch.abs(pred_grad_B - gt_grad_B)).mean()
        loss = 0.5 * (loss_A + loss_B)

        return loss
