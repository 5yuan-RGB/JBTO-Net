"""
Eval_JBTO.py — JBTO 模型评测脚本

评测指标:
    1. mIoU (Mean Intersection over Union) — 语义分割平均IoU
    2. Sek (Structure-sensitive metric) — 边界敏感质量指标
       Sek = kappa * exp(IoU_fg) / e
    3. F_scd (Change Detection F1-score) — 变化检测F1
    4. OA (Overall Accuracy) — 总体准确率

用法:
    python Eval_JBTO.py
    python Eval_JBTO.py --infer_dir /path/to/predictions/ --gt_dir /path/to/gt/
"""

import argparse
import math
import os
import glob
import sys
from PIL import Image
import numpy as np
from scipy import stats
from tqdm import tqdm
from utils.utils import AverageMeter

# 数据集类别数
NUM_CLASSES = 7


def fast_hist(a, b, n):
    """构建 n×n 混淆矩阵"""
    k = (a >= 0) & (a < n)
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n ** 2).reshape(n, n)


def accuracy(pred, label, ignore_zero=False):
    """像素级准确率"""
    valid = (label >= 0)
    if ignore_zero:
        valid = (label > 0)
    acc_sum = (valid * (pred == label)).sum()
    valid_sum = valid.sum()
    return float(acc_sum) / (valid_sum + 1e-10)


def get_hist(image, label):
    """计算单张图的混淆矩阵"""
    return fast_hist(image.flatten(), label.flatten(), NUM_CLASSES)


def cal_kappa(hist):
    """计算 Cohen's Kappa 系数"""
    if hist.sum() == 0:
        return 0.0
    po = np.diag(hist).sum() / hist.sum()
    pe = np.matmul(hist.sum(1), hist.sum(0).T) / hist.sum() ** 2
    if pe == 1:
        return 0.0
    return (po - pe) / (1 - pe)


def Eval(infer_dir, label_dir, split='both'):
    """
    主评测函数

    Args:
        infer_dir: 推理结果目录，需包含 im1/ 和 im2/ 子目录
                   (im1/ 和 im2/ 下分别存时相A和时相B的预测结果)
        label_dir: GT 目录，需包含 label1/ 和 label2/ 子目录
                   (SECOND 数据集原始单通道灰度标签)
        split: 'A' | 'B' | 'both' — 评测哪一时相
    """
    IMAGE_FORMAT = '.png'

    infer_im1_dir = os.path.join(infer_dir, 'im1')
    infer_im2_dir = os.path.join(infer_dir, 'im2')
    label_im1_dir = os.path.join(label_dir, 'label1')
    label_im2_dir = os.path.join(label_dir, 'label2')

    # 获取文件列表
    infer_list1 = sorted(glob.glob(infer_im1_dir + f"/*{IMAGE_FORMAT}"))
    infer_list2 = sorted(glob.glob(infer_im2_dir + f"/*{IMAGE_FORMAT}"))
    label_list1 = sorted(glob.glob(label_im1_dir + f"/*{IMAGE_FORMAT}"))
    label_list2 = sorted(glob.glob(label_im2_dir + f"/*{IMAGE_FORMAT}"))

    if split == 'both':
        infer_list = infer_list1 + infer_list2
        label_list = label_list1 + label_list2
    elif split == 'A':
        infer_list = infer_list1
        label_list = label_list1
    elif split == 'B':
        infer_list = infer_list2
        label_list = label_list2

    assert len(label_list) == len(infer_list), \
        f"Predictions ({len(infer_list)}) != GT ({len(label_list)})"

    # 验证文件名匹配
    for inf, gt in zip(infer_list[:len(infer_list1)], label_list1):
        assert os.path.basename(inf) == os.path.basename(gt), \
            f"Name mismatch: {os.path.basename(inf)} vs {os.path.basename(gt)}"

    acc_meter = AverageMeter()
    hist = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)

    pbar = tqdm(infer_list, desc='Evaluating')
    for infer_path, gt_path in zip(pbar, label_list):
        # 加载图片
        infer_arr = np.array(Image.open(infer_path))
        label_arr = np.array(Image.open(gt_path))

        # 校验
        assert set(np.unique(infer_arr)).issubset(set(range(NUM_CLASSES))), \
            f"Invalid labels in {infer_path}: {np.unique(infer_arr)}"
        assert infer_arr.shape == label_arr.shape, \
            f"Size mismatch: {infer_arr.shape} vs {label_arr.shape}"

        # 像素准确率
        acc = accuracy(infer_arr, label_arr)
        acc_meter.update(acc)

        # 混淆矩阵
        hist += get_hist(infer_arr, label_arr)

    # ══════════════════════════════════════
    # 指标计算
    # ══════════════════════════════════════

    # ── 1. 语义分割指标 ──
    # 混淆矩阵 → IoU
    # hist[true][pred]
    iu = np.diag(hist) / (hist.sum(1) + hist.sum(0) - np.diag(hist) + 1e-10)
    IoU_per_class = {i: iu[i] for i in range(NUM_CLASSES)}
    IoU_mean = np.nanmean(iu)  # 含 NaN-safe
    IoU_fg = iu[1:].mean()     # 前景类平均 IoU

    # Kappa (排除背景后)
    hist_n0 = hist.copy()
    hist_n0[0, 0] = 0
    kappa_n0 = cal_kappa(hist_n0)

    # Sek = kappa * exp(IoU_fg) / e
    Sek = (kappa_n0 * math.exp(IoU_fg)) / math.e

    # Score 综合指标
    Score = 0.3 * IoU_mean + 0.7 * Sek

    # ── 2. 变化检测指标 ──
    # 将多类问题转为变化/非变化二分类
    c2hist = np.zeros((2, 2))
    c2hist[0][0] = hist[0][0]                           # TN
    c2hist[0][1] = hist.sum(1)[0] - hist[0][0]          # FP
    c2hist[1][0] = hist.sum(0)[0] - hist[0][0]         # FN
    c2hist[1][1] = hist[1:, 1:].sum()                   # TP

    # 变化像素比例
    pixel_sum = hist.sum()
    change_pred_sum = pixel_sum - hist.sum(1)[0]
    change_label_sum = pixel_sum - hist.sum(0)[0]
    change_ratio = change_label_sum / pixel_sum

    # F1-score for change detection
    SC_TP = c2hist[1][1]
    SC_Precision = SC_TP / (change_pred_sum + 1e-10)
    SC_Recall = SC_TP / (change_label_sum + 1e-10)
    F_scd = stats.hmean([SC_Precision, SC_Recall]) if (SC_Precision + SC_Recall) > 0 else 0.0

    # Overall Accuracy
    OA = np.diag(hist).sum() / (pixel_sum + 1e-10)

    # ══════════════════════════════════════
    # 打印结果
    # ══════════════════════════════════════
    print("\n" + "=" * 55)
    print(f"  JBTO Evaluation — {split.upper()}")
    print("=" * 55)

    print(f"\n  [Semantic Segmentation — mIoU & Sek]")
    print(f"  IoU per class:")
    class_names = ['BG', 'Building', 'Woodland', 'Water', 'Road', 'Bareland', 'Agriculture']
    for i, name in enumerate(class_names):
        print(f"    {name:<12}: {IoU_per_class[i]*100:6.2f}%")
    print(f"  {'mIoU':<12}: {IoU_mean*100:6.2f}%")
    print(f"  {'Kappa(excl BG)':<12}: {kappa_n0*100:6.2f}%")
    print(f"  {'Sek':<12}: {Sek*100:6.2f}%")
    print(f"  {'Score':<12}: {Score*100:6.2f}%")
    print(f"  {'OA':<12}: {OA*100:6.2f}%")

    print(f"\n  [Change Detection — F_scd]")
    print(f"  TN={c2hist[0][0]:.0f}  FP={c2hist[0][1]:.0f}  FN={c2hist[1][0]:.0f}  TP={c2hist[1][1]:.0f}")
    print(f"  {'Change Ratio':<12}: {change_ratio*100:6.2f}%")
    print(f"  {'Precision':<12}: {SC_Precision*100:6.2f}%")
    print(f"  {'Recall':<12}: {SC_Recall*100:6.2f}%")
    print(f"  {'F_scd':<12}: {F_scd*100:6.2f}%")

    print(f"\n  [Pixel Accuracy]")
    print(f"  {'Avg Acc':<12}: {acc_meter.avg*100:6.2f}%")

    print("=" * 55 + "\n")

    return {
        'mIoU': IoU_mean,
        'IoU_per_class': IoU_per_class,
        'kappa_n0': kappa_n0,
        'Sek': Sek,
        'Score': Score,
        'OA': OA,
        'F_scd': F_scd,
        'SC_Precision': SC_Precision,
        'SC_Recall': SC_Recall,
        'change_ratio': change_ratio,
        'pixel_acc': acc_meter.avg,
    }


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--infer_dir', required=False,
                        default='/storage/public/home/2024013429/Bi_SRNet/Bi_SRNet_main/results/Second/JBTO/predict/',
                        help='inference result directory (with im1/ and im2/ subdirs)')
    parser.add_argument('--gt_dir', required=False,
                        default='/storage/public/home/2024013429/Bi_SRNet/data/test/',
                        help='GT directory (with label1/ and label2/ subdirs)')
    parser.add_argument('--split', required=False, default='both',
                        choices=['A', 'B', 'both'],
                        help='evaluate which time phase')
    args = parser.parse_args()

    Eval(infer_dir=args.infer_dir, label_dir=args.gt_dir, split=args.split)


if __name__ == '__main__':
    main()
