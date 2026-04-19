"""
JBTO 数据集: 支持彩色语义标签 (label1_rgb / label2_rgb) 输入

与原 RS_ST 的区别:
    - 原版使用 label1/label2 (单通道灰度图，像素值=类别索引)
    - JBTO 使用 label1_rgb/label2_rgb (3通道RGB彩色图，需 Color2Index 转换)

数据目录结构:
    data/
      train/
        im1/, im2/, label1, label2, label1_rgb/, label2_rgb/
      val/   (同上)
      test/  (同上)
"""

import os
import numpy as np
import torch
from skimage import io
from torch.utils import data
import utils.transform as transform
from torchvision.transforms import functional as F_t


# ──────────────────────── 与 RS_ST 共享的常量 ────────────────────────
num_classes = 7
ST_COLORMAP = [[255,255,255], [0,0,255], [128,128,128], [0,128,0], [0,255,0], [128,0,0], [255,0,0]]
ST_CLASSES = ['unchanged', 'water', 'ground', 'low vegetation', 'tree', 'building', 'sports field']

MEAN_A = np.array([113.40, 114.08, 116.45])
STD_A  = np.array([48.30,  46.27, 48.14])
MEAN_B = np.array([111.07, 114.04, 118.18])
STD_B  = np.array([49.41,  47.01,  47.94])

root = '/storage/public/home/2024013429/Bi_SRNet/data/'

# RGB 颜色 → 类别索引 查找表
colormap2label = np.zeros(256 ** 3)
for i, cm in enumerate(ST_COLORMAP):
    colormap2label[(cm[0] * 256 + cm[1]) * 256 + cm[2]] = i


def Color2Index(ColorLabel):
    """将 RGB 彩色标签图转换为类别索引图"""
    data = ColorLabel.astype(np.int32)
    idx = (data[:, :, 0] * 256 + data[:, :, 1]) * 256 + data[:, :, 2]
    IndexMap = colormap2label[idx]
    IndexMap = IndexMap * (IndexMap < num_classes)
    return IndexMap


def Index2Color(pred):
    """将类别索引预测图转为 RGB 彩色图（用于可视化）"""
    colormap = np.asarray(ST_COLORMAP, dtype='uint8')
    x = np.asarray(pred, dtype='int32')
    return colormap[x, :]


def normalize_image(im, time='A'):
    assert time in ['A', 'B']
    if time == 'A':
        im = (im - MEAN_A) / STD_A
    else:
        im = (im - MEAN_B) / STD_B
    return im


# ──────────────────────── 数据读取 ────────────────────────

def read_RSimages(mode):
    """
    读取数据路径和标签 (JBTO 版: 使用 label1_rgb / label2_rgb)

    Args:
        mode: 'train' | 'val' | 'test'

    Returns:
        imgs_list_A, imgs_list_B: 图像路径列表
        labels_A, labels_B: 标签 numpy 数组列表 (类别索引格式, H×W int)
    """
    img_A_dir = os.path.join(root, mode, 'im1')
    img_B_dir = os.path.join(root, mode, 'im2')
    label_A_dir = os.path.join(root, mode, 'label1_rgb')   # ★ JBTO: 使用 rgb 标签
    label_B_dir = os.path.join(root, mode, 'label2_rgb')

    data_list = os.listdir(img_A_dir)
    imgs_list_A, imgs_list_B, labels_A, labels_B = [], [], [], []
    count = 0
    for it in data_list:
        if it[-4:] == '.png':
            img_A_path = os.path.join(img_A_dir, it)
            img_B_path = os.path.join(img_B_dir, it)
            label_A_path = os.path.join(label_A_dir, it)
            label_B_path = os.path.join(label_B_dir, it)

            imgs_list_A.append(img_A_path)
            imgs_list_B.append(img_B_path)

            # ★ JBTO: 读取 RGB 彩色标签并转换为类别索引
            label_A = io.imread(label_A_path)
            label_B = io.imread(label_B_path)
            # 确保标签是 RGB 格式
            if label_A.ndim == 2:
                label_A = np.stack([label_A] * 3, axis=-1)
            if label_B.ndim == 2:
                label_B = np.stack([label_B] * 3, axis=-1)
            label_A = Color2Index(label_A)
            label_B = Color2Index(label_B)

            labels_A.append(label_A)
            labels_B.append(label_B)

        count += 1
        if not count % 500:
            print('%d/%d images loaded.' % (count, len(data_list)))

    print(labels_A[0].shape)
    print(str(len(imgs_list_A)) + ' ' + mode + ' images loaded.')

    return imgs_list_A, imgs_list_B, labels_A, labels_B


class Data(data.Dataset):
    """JBTO 训练/验证数据集"""

    def __init__(self, mode, random_flip=False):
        self.random_flip = random_flip
        self.imgs_list_A, self.imgs_list_B, self.labels_A, self.labels_B = read_RSimages(mode)

    def get_mask_name(self, idx):
        return os.path.split(self.imgs_list_A[idx])[-1]

    def __getitem__(self, idx):
        img_A = io.imread(self.imgs_list_A[idx])
        img_A = normalize_image(img_A, 'A')
        img_B = io.imread(self.imgs_list_B[idx])
        img_B = normalize_image(img_B, 'B')
        label_A = self.labels_A[idx].astype(np.int64)  # 类别索引 (H, W)
        label_B = self.labels_B[idx].astype(np.int64)

        if self.random_flip:
            img_A, img_B, label_A, label_B = transform.rand_rot90_flip_MCD(
                img_A, img_B, label_A, label_B
            )

        return (
            F_t.to_tensor(img_A),     # (3, H, W) float tensor
            F_t.to_tensor(img_B),
            torch.from_numpy(label_A),  # (H, W) long tensor
            torch.from_numpy(label_B)
        )

    def __len__(self):
        return len(self.imgs_list_A)


class Data_test(data.Dataset):
    """JBTO 测试数据集 (无需标签)"""

    def __init__(self, test_dir):
        self.imgs_A = []
        self.imgs_B = []
        self.mask_name_list = []
        imgA_dir = os.path.join(test_dir, 'im1')
        imgB_dir = os.path.join(test_dir, 'im2')
        data_list = os.listdir(imgA_dir)
        for it in data_list:
            if it[-4:] == '.png':
                self.imgs_A.append(io.imread(os.path.join(imgA_dir, it)))
                self.imgs_B.append(io.imread(os.path.join(imgB_dir, it)))
                self.mask_name_list.append(it)
        self.len = len(self.imgs_A)

    def get_mask_name(self, idx):
        return self.mask_name_list[idx]

    def __getitem__(self, idx):
        img_A = self.imgs_A[idx]
        img_B = self.imgs_B[idx]
        img_A = normalize_image(img_A, 'A')
        img_B = normalize_image(img_B, 'B')
        return F_t.to_tensor(img_A), F_t.to_tensor(img_B)

    def __len__(self):
        return self.len
