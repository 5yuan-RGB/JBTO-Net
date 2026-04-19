"""
pred_JBTO.py — JBTO 模型推理脚本

继承自 pred_SCD.py，适配 JBTO 模型输出:
    (change_up, segA_up, segB_up) 三输出

用法:
    python pred_JBTO.py --chkpt_path checkpoints/JBTO_XXe.pth --pred_dir results/JBTO/predict/
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from skimage import io, exposure
#################################
from datasets.RS_ST_JBTO import Data_test
from models.JBTO import JBTO as Net
DATA_NAME = 'ST_JBTO'
#################################

# 数据集类别数 (SECOND: 7类，含背景)
NUM_CLASSES = 7


class PredOptions:
    def __init__(self):
        self.initialized = False

    def initialize(self, parser):
        working_path = os.path.dirname(os.path.abspath(__file__))
        parser.add_argument('--pred_batch_size', required=False, default=1, help='prediction batch size')
        parser.add_argument('--test_dir', required=False,
                            default='/storage/public/home/2024013429/Bi_SRNet/data/test/',
                            help='directory to test images')
        parser.add_argument('--pred_dir', required=False,
                            default='/storage/public/home/2024013429/Bi_SRNet/Bi_SRNet_main/results/Second/JBTO/predict/',
                            help='directory to output masks')
        parser.add_argument('--chkpt_path', required=False,
                            default=working_path + '/checkpoints/JBTO_best.pth',
                            help='path to model checkpoint')
        self.initialized = True
        return parser

    def gather_options(self):
        if not self.initialized:
            parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
            parser = self.initialize(parser)
        self.parser = parser
        return parser.parse_args()

    def parse(self):
        self.opt = self.gather_options()
        return self.opt


def predict(net, pred_set, pred_loader, pred_dir, flip=False, index_map=False, intermediate=False):
    """
    JBTO 推理函数

    Args:
        flip: 是否使用测试时增强 (TTA: 4方向翻转)
        index_map: 是否输出单通道灰度索引图
        intermediate: 是否输出中间结果 (语义分割图、变化图)
    """
    pred_A_dir_rgb = os.path.join(pred_dir, 'im1_rgb')
    pred_B_dir_rgb = os.path.join(pred_dir, 'im2_rgb')
    if not os.path.exists(pred_A_dir_rgb):
        os.makedirs(pred_A_dir_rgb)
    if not os.path.exists(pred_B_dir_rgb):
        os.makedirs(pred_B_dir_rgb)
    if index_map:
        pred_A_dir = os.path.join(pred_dir, 'im1')
        pred_B_dir = os.path.join(pred_dir, 'im2')
        if not os.path.exists(pred_A_dir):
            os.makedirs(pred_A_dir)
        if not os.path.exists(pred_B_dir):
            os.makedirs(pred_B_dir)
    if intermediate:
        pred_mA_dir = os.path.join(pred_dir, 'im1_semantic')
        pred_mB_dir = os.path.join(pred_dir, 'im2_semantic')
        pred_change_dir = os.path.join(pred_dir, 'change')
        if not os.path.exists(pred_mA_dir):
            os.makedirs(pred_mA_dir)
        if not os.path.exists(pred_mB_dir):
            os.makedirs(pred_mB_dir)
        if not os.path.exists(pred_change_dir):
            os.makedirs(pred_change_dir)

    # RGB 调色板 (与 RS_ST.Index2Color 对齐)
    palette = np.array([
        [0, 0, 0],      # 0: Background
        [128, 0, 0],    # 1: Building
        [0, 100, 0],    # 2: Woodland
        [0, 100, 100],  # 3: Water
        [128, 100, 0],  # 4: Road
        [128, 100, 100],# 5: Bareland
        [0, 0, 128],    # 6: Agriculture
    ], dtype=np.uint8)

    def index_to_rgb(pred_idx):
        """单通道索引图 → RGB 彩色图"""
        h, w = pred_idx.shape
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        for c in range(NUM_CLASSES):
            mask = (pred_idx == c)
            rgb[mask] = palette[c]
        return rgb

    for vi, data in enumerate(pred_loader):
        imgs_A, imgs_B = data
        imgs_A = imgs_A.cuda().float()
        imgs_B = imgs_B.cuda().float()
        mask_name = pred_set.get_mask_name(vi)

        with torch.no_grad():
            out_change, outputs_A, outputs_B = net(imgs_A, imgs_B)
            out_change = F.sigmoid(out_change)  # (B, 1, H, W)

        if flip:
            # TTA: 4方向翻转平均
            outputs_A = F.softmax(outputs_A, dim=1)
            outputs_B = F.softmax(outputs_B, dim=1)

            for dims in [[2], [3], [2, 3]]:
                imgs_A_f = torch.flip(imgs_A, dims)
                imgs_B_f = torch.flip(imgs_B, dims)
                out_c, out_A, out_B = net(imgs_A_f, imgs_B_f)
                outputs_A += F.softmax(torch.flip(out_A, dims), dim=1)
                outputs_B += F.softmax(torch.flip(out_B, dims), dim=1)
                out_change += F.sigmoid(torch.flip(out_c, dims))
            outputs_A /= 4
            outputs_B /= 4
            out_change /= 4

        # 转换为 numpy
        outputs_A = outputs_A.cpu().detach()
        outputs_B = outputs_B.cpu().detach()
        change_mask_np = (out_change > 0.5).cpu().detach().squeeze().numpy()

        # argmax: (B, num_classes, H, W) → (B, H, W)
        pred_A = torch.argmax(outputs_A, dim=1).squeeze().numpy()
        pred_B = torch.argmax(outputs_B, dim=1).squeeze().numpy()

        # 变化区域裁剪 (仅在变化区域保留语义标签)
        pred_A_changed = (pred_A * change_mask_np.astype(np.int64)).astype(np.uint8)
        pred_B_changed = (pred_B * change_mask_np.astype(np.int64)).astype(np.uint8)

        # 保存 RGB 结果
        io.imsave(os.path.join(pred_A_dir_rgb, mask_name), index_to_rgb(pred_A_changed))
        io.imsave(os.path.join(pred_B_dir_rgb, mask_name), index_to_rgb(pred_B_changed))

        if index_map:
            io.imsave(os.path.join(pred_A_dir, mask_name), pred_A_changed.astype(np.uint8))
            io.imsave(os.path.join(pred_B_dir, mask_name), pred_B_changed.astype(np.uint8))

        if intermediate:
            io.imsave(os.path.join(pred_mA_dir, mask_name), index_to_rgb(pred_A))
            io.imsave(os.path.join(pred_mB_dir, mask_name), index_to_rgb(pred_B))
            change_vis = exposure.rescale_intensity(change_mask_np.astype(np.uint8), 'image', 'dtype')
            io.imsave(os.path.join(pred_change_dir, mask_name), change_vis)

        print(f"[{vi+1}/{len(pred_loader)}] {mask_name}")


def main():
    begin_time = time.time()
    opt = PredOptions().parse()

    # 构建模型
    net = Net(in_channels=3, num_classes=NUM_CLASSES).cuda()
    if os.path.exists(opt.chkpt_path):
        state_dict = torch.load(opt.chkpt_path, map_location='cuda')
        # 兼容 checkpoint 中包含 'module.' 前缀 (DDP 训练)
        if any(k.startswith('module.') for k in state_dict.keys()):
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        net.load_state_dict(state_dict)
        print(f"[OK] Loaded: {opt.chkpt_path}")
    else:
        print(f"[WARN] Checkpoint not found: {opt.chkpt_path}")

    net.eval()

    # 数据加载
    test_set = Data_test(opt.test_dir)
    test_loader = DataLoader(
        test_set,
        batch_size=opt.pred_batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # 推理
    predict(
        net, test_set, test_loader, opt.pred_dir,
        flip=False,        # True: 启用 TTA
        index_map=True,    # True: 输出单通道灰度索引图
        intermediate=False # True: 输出中间语义图和变化图
    )

    print(f"Results saved to: {opt.pred_dir}")
    print(f"Total time: {time.time() - begin_time:.2f}s")


if __name__ == '__main__':
    main()
