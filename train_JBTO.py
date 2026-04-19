"""
JBTO 训练脚本
============

损失函数配置 (plan 4.1 已确认):
    L_total = L_cd(λ=1.0) + L_seg(λ=1.0) + λ_bndy(0.3) * L_bndy^sem

其中:
    - L_cd:   BCE + Dice (变化检测)
    - L_seg:  CE + SDice (语义分割, A/B 平均)
    - L_bndy: SemanticBoundaryLoss (GT监督的语义边界对齐)
"""

import os
import time
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter

from skimage import io

# ──────────────────────── 导入自定义模块 ────────────────────────
# 损失函数
from utils.loss import (
    CrossEntropyLoss2d, weighted_BCE_logits, ChangeSimilarity,
    BinaryDiceLoss, DiceLoss
)

# 工具函数
from utils.utils import accuracy, SCDD_eval_all, AverageMeter

# JBTO 数据集 (使用 label1_rgb 彩色标签)
from datasets import RS_ST_JBTO as RS

# JBTO 模型
from models.JBTO import JBTO

# JBTO 边界损失
from layers.boundary_loss import SemanticBoundaryLoss


# ──────────────────────── 超参数配置 ────────────────────────
args = {
    'train_batch_size': 4,
    'val_batch_size':   4,
    'lr':               0.01,
    'epochs':           50,
    'gpu':              True,
    'lr_decay_power':   1.0,
    'weight_decay':     5e-4,
    'momentum':         0.9,
    'print_freq':       50,
    'predict_step':     2,
    # ─── JBTO 特有超参 ───
    'lambda_bndy':      0.6,        # 边界损失权重 (plan 确认值)
    'gamma_dice':       1.0,        # CD Dice 权重
    'gamma_sdice':      0.5,        # Seg SDice 权重
}

# 路径配置
working_path = os.path.dirname(os.path.abspath(__file__))
NET_NAME = 'JBTO'
DATA_NAME = 'Second'
args['pred_dir'] = os.path.join(working_path, 'results', DATA_NAME)
args['chkpt_dir'] = os.path.join(working_path, 'checkpoints', DATA_NAME)
args['log_dir'] = os.path.join(working_path, 'logs', DATA_NAME, NET_NAME)


# ──────────────────────── 初始化目录 ────────────────────────
for d in [args['pred_dir'], args['chkpt_dir'], args['log_dir']]:
    if not os.path.exists(d):
        os.makedirs(d)

# ──────────────────────── TensorBoard ────────────────────────
writer = SummaryWriter(args['log_dir'])


# ──────────────────────── 主训练入口 ────────────────────────
def main():
    # 创建模型
    net = JBTO(in_channels=3, num_classes=RS.num_classes)
    if args['gpu']:
        net = net.cuda()

    # 数据集
    train_set = RS.Data('train', random_flip=True)
    val_set = RS.Data('val')

    # DataLoader
    train_loader = DataLoader(
        train_set, batch_size=args['train_batch_size'],
        num_workers=4, shuffle=True, pin_memory=True
    )
    val_loader = DataLoader(
        val_set, batch_size=args['val_batch_size'],
        num_workers=4, shuffle=False, pin_memory=True
    )

    # ─── 损失函数 ───
    criterion_seg = CrossEntropyLoss2d(ignore_index=0).cuda()          # CE for Seg
    criterion_sc = ChangeSimilarity().cuda()                           # Change Similarity
    criterion_bndy = SemanticBoundaryLoss(
        num_classes=RS.num_classes,
        kernel_size_gauss=7,
        sigma_gauss=1.0,
        delta_weight=0.1
    ).cuda()
    criterion_dice_binary = BinaryDiceLoss().cuda()                   # Dice for CD
    criterion_dice_multi = DiceLoss().cuda()                          # SDice for Seg

    # ─── 优化器 & 调度器 ───
    optimizer = optim.SGD(
        filter(lambda p: p.requires_grad, net.parameters()),
        lr=args['lr'],
        weight_decay=args['weight_decay'],
        momentum=args['momentum'],
        nesterov=True
    )

    all_iters = float(len(train_loader) * args['epochs'])

    # 启动训练
    train(train_loader, net, criterion_seg, criterion_sc, criterion_bndy,
          criterion_dice_binary, criterion_dice_multi, optimizer, val_loader, all_iters)

    writer.close()
    print('Training finished.')


def train(train_loader, net, ce_loss, sc_loss, bndy_loss,
          dice_binary, dice_multi, optimizer, val_loader, all_iters):
    """训练主循环"""
    bestFscdV = 0.0
    bestaccV = 0.0
    bestloss = 1.0
    bestaccT = 0.0
    begin_time = time.time()
    curr_epoch = 0

    while True:
        torch.cuda.empty_cache()
        net.train()

        start = time.time()

        acc_meter = AverageMeter()
        m_seg = AverageMeter()   # seg loss
        m_bn = AverageMeter()    # cd loss
        m_sc = AverageMeter()    # sc loss
        m_bd = AverageMeter()    # boundary loss
        m_total = AverageMeter() # total loss

        curr_iter = curr_epoch * len(train_loader)

        for i, data in enumerate(train_loader):
            running_iter = curr_iter + i + 1

            # 动态学习率
            _adjust_lr(optimizer, running_iter, all_iters)

            imgs_A, imgs_B, labels_A, labels_B = data

            if args['gpu']:
                imgs_A = imgs_A.cuda().float()
                imgs_B = imgs_B.cuda().float()
                labels_bn = (labels_A > 0).unsqueeze(1).cuda().float()
                labels_A = labels_A.cuda().long()
                labels_B = labels_B.cuda().long()

            optimizer.zero_grad()

            # ─── 前向传播 ───
            out_change, outputs_A, outputs_B = net(imgs_A, imgs_B)
            assert outputs_A.size()[1] == RS.num_classes

            # ─── 损失计算 ───
            # L_seg: CE(A) + CE(B) + γ_sdice * SDice(A,B)
            loss_seg_ce = ce_loss(outputs_A, labels_A) * 0.5 + \
                          ce_loss(outputs_B, labels_B) * 0.5
            
            # Soft Dice Loss for Seg (multi-class)
            pred_A = F.softmax(outputs_A, dim=1)
            pred_B = F.softmax(outputs_B, dim=1)
            labels_A_oh = F.one_hot(labels_A, num_classes=RS.num_classes).permute(0, 3, 1, 2).float()
            labels_B_oh = F.one_hot(labels_B, num_classes=RS.num_classes).permute(0, 3, 1, 2).float()
            
            # SDice per channel, then average over classes
            dice_A = 1 - 2 * (pred_A * labels_A_oh).sum(dim=(2, 3)) / \
                     (pred_A.pow(2).sum(dim=(2, 3)) + labels_A_oh.pow(2).sum(dim=(2, 3)) + 1e-8)
            dice_B = 1 - 2 * (pred_B * labels_B_oh).sum(dim=(2, 3)) / \
                     (pred_B.pow(2).sum(dim=(2, 3)) + labels_B_oh.pow(2).sum(dim=(2, 3)) + 1e-8)
            loss_seg_dice = (dice_A.mean() + dice_B.mean()) * 0.5
            loss_seg = loss_seg_ce + args['gamma_sdice'] * loss_seg_dice

            # L_cd: weighted BCE + γ_dice * BinaryDice
            loss_bn_bce = weighted_BCE_logits(out_change, labels_bn)
            
            # Binary Dice Loss for CD (binary)
            cd_pred = torch.sigmoid(out_change)
            loss_bn_dice = dice_binary(cd_pred, labels_bn)
            loss_bn = loss_bn_bce + args['gamma_dice'] * loss_bn_dice

            # L_sc: Change Similarity (A vs B in changed regions)
            loss_sc = sc_loss(outputs_A[:, 1:], outputs_B[:, 1:], labels_bn)

            # L_bndy: Semantic Boundary Loss (GT监督)
            loss_bndy = bndy_loss(outputs_A, outputs_B,
                                  labels_A, labels_B)

            # Total loss
            loss_total = loss_bn + loss_seg + loss_sc + \
                         args['lambda_bndy'] * loss_bndy

            # 反向传播
            loss_total.backward()
            optimizer.step()

            # ┌─── 指标记录 ───┐
            with torch.no_grad():
                labels_A_cpu = labels_A.cpu().detach().numpy()
                labels_B_cpu = labels_B.cpu().detach().numpy()
                outA = outputs_A.cpu().detach()
                outB = outputs_B.cpu().detach()

                change_mask = F.sigmoid(out_change).cpu().detach() > 0.5
                preds_A = torch.argmax(outA, dim=1)
                preds_B = torch.argmax(outB, dim=1)
                preds_A = (preds_A * change_mask.squeeze().long()).numpy()
                preds_B = (preds_B * change_mask.squeeze().long()).numpy()

                acc_curr = AverageMeter()
                for pA, pB, lA, lB in zip(preds_A, preds_B,
                                            labels_A_cpu, labels_B_cpu):
                    aA, _ = accuracy(pA, lA)
                    aB, _ = accuracy(pB, lB)
                    acc_curr.update((aA + aB) * 0.5)
                acc_meter.update(acc_curr.avg)

            m_seg.update(loss_seg.cpu().detach().item())
            m_bn.update(loss_bn.cpu().detach().item())
            m_sc.update(loss_sc.cpu().detach().item())
            m_bd.update(loss_bndy.cpu().detach().item())
            m_total.update(loss_total.cpu().detach().item())

            curr_time = time.time() - start

            if (i + 1) % args['print_freq'] == 0:
                print(
                    f'[epoch {curr_epoch}] [iter {i+1}/{len(train_loader)} '
                    f'{curr_time:.1f}s] '
                    f'lr {optimizer.param_groups[0]["lr"]:.6f} | '
                    f'seg {m_seg.val:.4f} bn {m_bn.val:.4f} '
                    f'sc {m_sc.val:.4f} bndy {m_bd.val:.4f} '
                    f'total {m_total.val:.4f} acc {acc_meter.val*100:.2f}%'
                )
                # ─── TensorBoard: iteration 级 ───
                writer.add_scalar('train/loss_seg',      m_seg.val,   running_iter)
                writer.add_scalar('train/loss_bn',      m_bn.val,   running_iter)
                writer.add_scalar('train/loss_sc',       m_sc.val,   running_iter)
                writer.add_scalar('train/loss_bndy',    m_bd.val,   running_iter)
                writer.add_scalar('train/loss_total',   m_total.val, running_iter)
                writer.add_scalar('train/accuracy',    acc_meter.val, running_iter)
                writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], running_iter)

        # ─── TensorBoard: epoch 级训练指标 (平均值) ───
        writer.add_scalar('epoch_train/loss_seg',     m_seg.avg,   curr_epoch)
        writer.add_scalar('epoch_train/loss_bn',     m_bn.avg,   curr_epoch)
        writer.add_scalar('epoch_train/loss_sc',     m_sc.avg,   curr_epoch)
        writer.add_scalar('epoch_train/loss_bndy',  m_bd.avg,   curr_epoch)
        writer.add_scalar('epoch_train/loss_total', m_total.avg, curr_epoch)
        writer.add_scalar('epoch_train/accuracy',   acc_meter.avg, curr_epoch)

        # ─── 每个 epoch 结束后验证 ───
        Fscd_v, mIoU_v, Sek_v, acc_v, loss_v = validate(
            val_loader, net, ce_loss, curr_epoch
        )

        if acc_meter.avg > bestaccT:
            bestaccT = acc_meter.avg

        if Fscd_v > bestFscdV:
            bestFscdV = Fscd_v
            bestaccV = acc_v
            bestloss = loss_v
            ckpt_name = (
                f'{NET_NAME}_{curr_epoch}e_'
                f'mIoU{mIoU_v*100:.2f}_'
                f'Sek{Sek_v*100:.2f}_'
                f'Fscd{Fscd_v*100:.2f}_'
                f'OA{acc_v*100:.2f}.pth'
            )
            torch.save(net.state_dict(),
                       os.path.join(args['chkpt_dir'], ckpt_name))

        # ─── TensorBoard: epoch 级验证指标 ───
        writer.add_scalar('val/Fscd',    Fscd_v,  curr_epoch)
        writer.add_scalar('val/mIoU',  mIoU_v,  curr_epoch)
        writer.add_scalar('val/Sek',    Sek_v,   curr_epoch)
        writer.add_scalar('val/OA',     acc_v,   curr_epoch)
        writer.add_scalar('val/loss',   loss_v,  curr_epoch)


        print(
            f'Total time: {time.time()-begin_time:.1f}s | '
            f'Best: Train acc {bestaccT*100:.2f}, '
            f'Val Fscd {bestFscdV*100:.2f} acc {bestaccV*100:.2f} '
            f'loss {bestloss:.4f}'
        )

        curr_epoch += 1
        if curr_epoch >= args['epochs']:
            return


def validate(val_loader, net, criterion, curr_epoch):
    """验证评估"""
    net.eval()
    torch.cuda.empty_cache()
    start = time.time()

    val_loss = AverageMeter()
    acc_meter = AverageMeter()
    preds_all, labels_all = [], []

    for vi, data in enumerate(val_loader):
        imgs_A, imgs_B, labels_A, labels_B = data

        if args['gpu']:
            imgs_A = imgs_A.cuda().float()
            imgs_B = imgs_B.cuda().float()
            labels_A = labels_A.cuda().long()
            labels_B = labels_B.cuda().long()

        with torch.no_grad():
            out_change, outA, outB = net(imgs_A, imgs_B)
            loss_A = criterion(outA, labels_A)
            loss_B = criterion(outB, labels_B)
            loss = loss_A * 0.5 + loss_B * 0.5

        val_loss.update(loss.cpu().detach().item())

        labels_A = labels_A.cpu().detach().numpy()
        labels_B = labels_B.cpu().detach().numpy()
        outA = outA.cpu().detach()
        outB = outB.cpu().detach()
        change_mask = F.sigmoid(out_change).cpu().detach() > 0.5
        preds_A = torch.argmax(outA, dim=1)
        preds_B = torch.argmax(outB, dim=1)
        preds_A = (preds_A * change_mask.squeeze().long()).numpy()
        preds_B = (preds_B * change_mask.squeeze().long()).numpy()

        for pA, pB, lA, lB in zip(preds_A, preds_B, labels_A, labels_B):
            aA, _ = accuracy(pA, lA)
            aB, _ = accuracy(pB, lB)
            acc_meter.update((aA + aB) * 0.5)
            preds_all.append(pA)
            preds_all.append(pB)
            labels_all.append(lA)
            labels_all.append(lB)

        if curr_epoch % args['predict_step'] == 0 and vi == 0:
            pred_color_A = RS.Index2Color(preds_A[0])
            pred_color_B = RS.Index2Color(preds_B[0])
            io.imsave(os.path.join(args['pred_dir'], f'{NET_NAME}_A.png'), pred_color_A)
            io.imsave(os.path.join(args['pred_dir'], f'{NET_NAME}_B.png'), pred_color_B)
            print('Prediction saved!')

    Fscd, IoU_mean, Sek = SCDD_eval_all(preds_all, labels_all, RS.num_classes)
    curr_time = time.time() - start

    print(
        f'{curr_time:.1f}s Val loss: {val_loss.average():.2f} | '
        f'Fscd: {Fscd*100:.2f} IoU: {IoU_mean*100:.2f} '
        f'Sek: {Sek*100:.2f} Accuracy: {acc_meter.average()*100:.2f}'
    )

    return Fscd, IoU_mean, Sek, acc_meter.avg, val_loss.avg


def _adjust_lr(optimizer, curr_iter, all_iter, init_lr=None):
    """多项式学习率衰减"""
    if init_lr is None:
        init_lr = args['lr']
    scale = (1.0 - float(curr_iter) / all_iter) ** args['lr_decay_power']
    for pg in optimizer.param_groups:
        pg['lr'] = init_lr * scale


if __name__ == '__main__':
    main()
