#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
预测脚本 - 生成预测图并保留与原始图像的对应关系
功能：
1. 加载训练好的模型权重
2. 对验证集/测试集进行推理预测
3. 生成预测图文件名包含原始图像ID
4. 生成 mapping.txt 映射文件，记录所有预测与原图的对应关系
5. 可选生成原图+真值+预测的对比图

使用方法：
    python pred_with_original.py
    python pred_with_original.py --mode val
    python pred_with_original.py --chkpt_path checkpoints/ST/best_model.pth
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from skimage import io
import matplotlib.pyplot as plt

# 导入数据集和模型
from datasets import RS_ST as RS
from models.SSCDl import SSCDl as Net


class PredOptions():
    """预测参数配置类"""
    def __init__(self):
        self.initialized = False
        
    def initialize(self, parser):
        working_path = os.path.dirname(os.path.abspath(__file__))
        
        # 数据相关参数
        parser.add_argument('--mode', type=str, default='val', 
                            help='数据集模式: val 或 test')
        parser.add_argument('--data_root', type=str, 
                            default='/storage/public/home/2024013429/Bi_SRNet/data/',
                            help='数据根目录')
        
        # 模型相关参数
        parser.add_argument('--chkpt_path', type=str, 
                            default=working_path + '/checkpoints/ST/SSCDl+SCLoss_28e_mIoU78.91_Fscd73.21.pth',
                            help='模型检查点路径')
        parser.add_argument('--pred_batch_size', type=int, default=1, 
                            help='预测批次大小')
        
        # 输出相关参数
        parser.add_argument('--output_dir', type=str, 
                            default='results_prediction',
                            help='输出目录')
        parser.add_argument('--save_comparison', action='store_true', 
                            help='是否保存原图+真值+预测的对比图')
        parser.add_argument('--save_index_map', action='store_true', 
                            help='是否保存索引图(像素值=类别)')
        parser.add_argument('--save_change_map', action='store_true', 
                            help='是否保存变化检测二值图')
        
        # 推理优化
        parser.add_argument('--flip', action='store_true', 
                            help='是否使用测试时增强(TTA)')
        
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


def predict_with_mapping(net, pred_set, pred_loader, pred_dir, flip=False, 
                         save_comparison=False, save_index_map=False, 
                         save_change_map=False, data_root=None):
    """
    预测函数 - 生成预测图并保存映射关系
    
    Args:
        net: 神经网络模型
        pred_set: 数据集对象
        pred_loader: 数据加载器
        pred_dir: 输出目录
        flip: 是否使用测试时增强
        save_comparison: 是否保存对比图
        save_index_map: 是否保存索引图
        save_change_map: 是否保存变化图
        data_root: 数据根目录(用于加载原图和真值)
    """
    # 创建输出目录
    pred_A_rgb_dir = os.path.join(pred_dir, 'pred', 'rgb', 'imA')
    pred_B_rgb_dir = os.path.join(pred_dir, 'pred', 'rgb', 'imB')
    os.makedirs(pred_A_rgb_dir, exist_ok=True)
    os.makedirs(pred_B_rgb_dir, exist_ok=True)
    
    if save_index_map:
        pred_A_idx_dir = os.path.join(pred_dir, 'pred', 'index', 'imA')
        pred_B_idx_dir = os.path.join(pred_dir, 'pred', 'index', 'imB')
        os.makedirs(pred_A_idx_dir, exist_ok=True)
        os.makedirs(pred_B_idx_dir, exist_ok=True)
    
    if save_change_map:
        change_dir = os.path.join(pred_dir, 'change_map')
        os.makedirs(change_dir, exist_ok=True)
    
    if save_comparison:
        comp_dir = os.path.join(pred_dir, 'comparison')
        os.makedirs(comp_dir, exist_ok=True)
    
    # 存储映射关系
    mapping_records = []
    
    # 预测
    for vi, data in enumerate(pred_loader):
        imgs_A, imgs_B = data
        imgs_A = imgs_A.cuda().float()
        imgs_B = imgs_B.cuda().float()
        
        # 获取原始文件名
        mask_name = pred_set.get_mask_name(vi)
        img_id = os.path.splitext(mask_name)[0]  # 去掉扩展名，如 "00011"
        
        with torch.no_grad():
            out_change, outputs_A, outputs_B = net(imgs_A, imgs_B)
            out_change = F.sigmoid(out_change)
        
        # 测试时增强 (TTA)
        if flip:
            outputs_A = F.softmax(outputs_A, dim=1)
            outputs_B = F.softmax(outputs_B, dim=1)
            
            # 垂直翻转
            imgs_A_v = torch.flip(imgs_A, [2])
            imgs_B_v = torch.flip(imgs_B, [2])
            out_change_v, outputs_A_v, outputs_B_v = net(imgs_A_v, imgs_B_v)
            outputs_A_v = torch.flip(outputs_A_v, [2])
            outputs_B_v = torch.flip(outputs_B_v, [2])
            out_change_v = torch.flip(out_change_v, [2])
            outputs_A += F.softmax(outputs_A_v, dim=1)
            outputs_B += F.softmax(outputs_B_v, dim=1)
            out_change += F.sigmoid(out_change_v)
            
            # 水平翻转
            imgs_A_h = torch.flip(imgs_A, [3])
            imgs_B_h = torch.flip(imgs_B, [3])
            out_change_h, outputs_A_h, outputs_B_h = net(imgs_A_h, imgs_B_h)
            outputs_A_h = torch.flip(outputs_A_h, [3])
            outputs_B_h = torch.flip(outputs_B_h, [3])
            out_change_h = torch.flip(out_change_h, [3])
            outputs_A += F.softmax(outputs_A_h, dim=1)
            outputs_B += F.softmax(outputs_B_h, dim=1)
            out_change += F.sigmoid(out_change_h)
            
            # 对角翻转
            imgs_A_hv = torch.flip(imgs_A, [2, 3])
            imgs_B_hv = torch.flip(imgs_B, [2, 3])
            out_change_hv, outputs_A_hv, outputs_B_hv = net(imgs_A_hv, imgs_B_hv)
            outputs_A_hv = torch.flip(outputs_A_hv, [2, 3])
            outputs_B_hv = torch.flip(outputs_B_hv, [2, 3])
            out_change_hv = torch.flip(out_change_hv, [2, 3])
            outputs_A += F.softmax(outputs_A_hv, dim=1)
            outputs_B += F.softmax(outputs_B_hv, dim=1)
            out_change += F.sigmoid(out_change_hv)
            out_change = out_change / 4
        
        # 获取预测结果
        outputs_A = outputs_A.cpu().detach()
        outputs_B = outputs_B.cpu().detach()
        change_mask = (out_change.cpu().detach() > 0.5).squeeze()
        pred_A = torch.argmax(outputs_A, dim=1).squeeze()
        pred_B = torch.argmax(outputs_B, dim=1).squeeze()
        
        # 应用变化检测mask
        pred_A = (pred_A * change_mask.long()).numpy()
        pred_B = (pred_B * change_mask.long()).numpy()
        
        # 保存RGB预测图
        pred_A_rgb = RS.Index2Color(pred_A)
        pred_B_rgb = RS.Index2Color(pred_B)
        
        pred_A_path = os.path.join(pred_A_rgb_dir, f'{img_id}_A_pred.png')
        pred_B_path = os.path.join(pred_B_rgb_dir, f'{img_id}_B_pred.png')
        io.imsave(pred_A_path, pred_A_rgb)
        io.imsave(pred_B_path, pred_B_rgb)
        
        # 记录映射关系
        mapping_records.append(f'{img_id}_A_pred.png <-- im1/{img_id}.png')
        mapping_records.append(f'{img_id}_B_pred.png <-- im2/{img_id}.png')
        
        print(f'Saved: {img_id}_A_pred.png, {img_id}_B_pred.png')
        
        # 保存索引图
        if save_index_map:
            pred_A_idx_path = os.path.join(pred_A_idx_dir, f'{img_id}_A_idx.png')
            pred_B_idx_path = os.path.join(pred_B_idx_dir, f'{img_id}_B_idx.png')
            io.imsave(pred_A_idx_path, pred_A.astype(np.uint8))
            io.imsave(pred_B_idx_path, pred_B.astype(np.uint8))
        
        # 保存变化检测图
        if save_change_map:
            change_path = os.path.join(change_dir, f'{img_id}_change.png')
            change_img = (change_mask.numpy() * 255).astype(np.uint8)
            io.imsave(change_path, change_img)
        
        # 保存对比图
        if save_comparison and data_root:
            try:
                # 加载原图和真值
                img_A_path = os.path.join(data_root, pred_set.mode, 'im1', mask_name)
                img_B_path = os.path.join(data_root, pred_set.mode, 'im2', mask_name)
                label_A_path = os.path.join(data_root, pred_set.mode, 'label1', mask_name)
                label_B_path = os.path.join(data_root, pred_set.mode, 'label2', mask_name)
                
                img_A = io.imread(img_A_path)
                img_B = io.imread(img_B_path)
                label_A = io.imread(label_A_path)
                label_B = io.imread(label_B_path)
                
                # 转换为索引
                if len(label_A.shape) == 3:
                    label_A = RS.Color2Index(label_A)
                    label_B = RS.Color2Index(label_B)
                
                # 创建对比图 (2行4列: A原图,A真值,A预测,B原图,B真值,B预测)
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))
                fig.suptitle(f'Image ID: {img_id}', fontsize=16)
                
                # 第一行：时相A
                axes[0, 0].imshow(img_A)
                axes[0, 0].set_title('Image A (Original)')
                axes[0, 0].axis('off')
                
                axes[0, 1].imshow(RS.Index2Color(label_A))
                axes[0, 1].set_title('Label A (Ground Truth)')
                axes[0, 1].axis('off')
                
                axes[0, 2].imshow(pred_A_rgb)
                axes[0, 2].set_title('Prediction A')
                axes[0, 2].axis('off')
                
                # 第二行：时相B
                axes[1, 0].imshow(img_B)
                axes[1, 0].set_title('Image B (Original)')
                axes[1, 0].axis('off')
                
                axes[1, 1].imshow(RS.Index2Color(label_B))
                axes[1, 1].set_title('Label B (Ground Truth)')
                axes[1, 1].axis('off')
                
                axes[1, 2].imshow(pred_B_rgb)
                axes[1, 2].set_title('Prediction B')
                axes[1, 2].axis('off')
                
                plt.tight_layout()
                comp_path = os.path.join(comp_dir, f'{img_id}_comparison.png')
                plt.savefig(comp_path, dpi=150, bbox_inches='tight')
                plt.close()
                
            except Exception as e:
                print(f'Warning: Failed to save comparison for {img_id}: {e}')
    
    # 保存映射文件
    mapping_path = os.path.join(pred_dir, 'mapping.txt')
    with open(mapping_path, 'w', encoding='utf-8') as f:
        f.write('# Prediction to Original Image Mapping\n')
        f.write('# Format: prediction_file <-- original_file\n')
        f.write('#='*50 + '\n')
        for record in mapping_records:
            f.write(record + '\n')
    
    print(f'\nMapping file saved to: {mapping_path}')
    print(f'Total predictions: {len(mapping_records)//2}')
    
    return mapping_records


class PredDatasetWithMode:
    """支持mode属性的数据集包装类"""
    def __init__(self, dataset, mode):
        self.dataset = dataset
        self.mode = mode
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        return self.dataset[idx]
    
    def get_mask_name(self, idx):
        return self.dataset.get_mask_name(idx)


def main():
    begin_time = time.time()
    
    # 解析参数
    opt = PredOptions().parse()
    
    # 设置数据路径
    data_root = opt.data_root
    mode = opt.mode
    
    # 创建测试数据集
    test_dir = os.path.join(data_root, mode)
    test_set = RS.Data_test(test_dir)
    
    # 包装数据集以支持mode属性
    test_set = PredDatasetWithMode(test_set, mode)
    
    test_loader = DataLoader(test_set, batch_size=opt.pred_batch_size, shuffle=False)
    
    # 加载模型
    print(f'Loading model from: {opt.chkpt_path}')
    net = Net(3, RS.num_classes).cuda()
    net.load_state_dict(torch.load(opt.chkpt_path))
    net.eval()
    print('Model loaded successfully!')
    
    # 执行预测
    print(f'\nPredicting on {mode} set...')
    mapping_records = predict_with_mapping(
        net=net,
        pred_set=test_set,
        pred_loader=test_loader,
        pred_dir=opt.output_dir,
        flip=opt.flip,
        save_comparison=opt.save_comparison,
        save_index_map=opt.save_index_map,
        save_change_map=opt.save_change_map,
        data_root=data_root
    )
    
    time_use = time.time() - begin_time
    print(f'\nTotal time: {time_use:.2f}s')
    print(f'Results saved to: {opt.output_dir}/')


if __name__ == '__main__':
    main()