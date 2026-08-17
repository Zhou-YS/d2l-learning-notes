# -*- coding: utf-8 -*-
"""§13.13 Kaggle CIFAR-10 完整数据集训练脚本(notebook 的 demo=False 版)。

与 notebook 的差异仅在工程层:
  - DataLoader 加 num_workers=8 + pin_memory=True + persistent_workers=True
    (完整数据集是流式 png 读取,tiny 时 nw=0 的"spawn 开销大于收益"不再成立);
  - 逐 epoch 日志 + metrics csv 替代 Animator(后台运行,无显示环境);
  - 两阶段各存一份权重(stage1.pt / stage2.pt),提交写 submission_full.csv。

超参取教材练习 1 的完整版:batch=128, epochs=100, lr=0.1, lr_period=50, lr_decay=0.1。
两处工程改动(均为让练习 1 的 lr=0.1 成立,它本是经典 mean-loss CIFAR 配方):
  1. 用 l.mean().backward() 替代 d2l.train_batch_ch13 的 l.sum().backward():
     sum 口径下 batch=128 会把梯度放大 128 倍,等效 lr=12.8,实测 epoch 1 平均
     每样本 CE 冲到 1.4e5(再大就 NaN)——教材 demo 用 lr=2e-4 正是在迁就 sum 口径;
  2. 前 5 个 epoch 线性预热 lr(0.02→0.1),之后仍按教材在 epoch 50 处 x0.1。
用法: E:/Anaconda3/envs/d2l/python.exe 13-kaggle-cifar10-full.py
"""
import collections
import csv
import math
import os
import shutil
import time

import pandas as pd
import torch
import torchvision
from torch import nn
from d2l import torch as d2l

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, '..', 'data', 'cifar-10')   # notebook 的 '../data/cifar-10/'
LOG = print
loss = nn.CrossEntropyLoss(reduction='none')   # notebook 里定义在 get_net 一格,勿漏


# ---------------- 数据组织:与 notebook 完全一致 ----------------
def read_csv_labels(fname):
    """读取fname来给标签字典返回一个文件名"""
    with open(fname, 'r') as f:
        lines = f.readlines()[1:]
    tokens = [l.rstrip().split(',') for l in lines]
    return dict(((name, label) for name, label in tokens))


def copyfile(filename, target_dir):
    os.makedirs(target_dir, exist_ok=True)
    shutil.copy(filename, target_dir)


def reorg_train_valid(data_dir, labels, valid_ratio):
    n = collections.Counter(labels.values()).most_common()[-1][1]
    n_valid_per_label = max(1, math.floor(n * valid_ratio))
    label_count = {}
    for train_file in os.listdir(os.path.join(data_dir, 'train')):
        label = labels[train_file.split('.')[0]]
        fname = os.path.join(data_dir, 'train', train_file)
        copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                     'train_valid', label))
        if label not in label_count or label_count[label] < n_valid_per_label:
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'valid', label))
            label_count[label] = label_count.get(label, 0) + 1
        else:
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'train', label))
    return n_valid_per_label


def reorg_test(data_dir):
    for test_file in os.listdir(os.path.join(data_dir, 'test')):
        copyfile(os.path.join(data_dir, 'test', test_file),
                 os.path.join(data_dir, 'train_valid_test', 'test',
                              'unknown'))


# ---------------- 训练循环:教材 train() 的日志版 ----------------
def train_batch_mean(net, X, y, loss, trainer, devices):
    """d2l.train_batch_ch13 的 mean 版(见文件头说明 1)。
    返回值仍取 (l.sum(), accuracy),保持与 train() 的 metric 累加口径一致。"""
    if isinstance(X, list):
        X = [x.to(devices[0]) for x in X]
    else:
        X = X.to(devices[0])
    y = y.to(devices[0])
    net.train()
    trainer.zero_grad()
    pred = net(X)
    l = loss(pred, y)
    l.mean().backward()
    trainer.step()
    return l.sum(), d2l.accuracy(pred, y)


def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
          lr_decay, tag):
    trainer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9,
                              weight_decay=wd)
    # 5 epoch 线性预热后接教材的 StepLR 语义(epoch>lr_period 处 x lr_decay)
    warmup = 5

    def lr_lambda(epoch):          # LambdaLR 传入的 epoch 从 0 计
        if epoch < warmup:
            return (epoch + 1) / warmup
        return 1.0 if epoch < lr_period else lr_decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(trainer, lr_lambda)
    num_batches, timer = len(train_iter), d2l.Timer()
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    best_valid, best_epoch = 0.0, -1
    t_start = time.time()
    with open(os.path.join(BASE, f'cifar10_full_metrics_{tag}.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'train_loss', 'train_acc', 'valid_acc',
                    'epoch_sec', 'cumulative_ex_per_sec'])
        for epoch in range(num_epochs):
            net.train()
            metric = d2l.Accumulator(3)
            t_ep, timer_prev = time.time(), timer.sum()
            for i, (features, labels) in enumerate(train_iter):
                timer.start()
                l, acc = train_batch_mean(net, features, labels,
                                          loss, trainer, devices)
                metric.add(l, acc, labels.shape[0])
                timer.stop()
            cur_lr = trainer.param_groups[0]['lr']   # 本 epoch 实际用的 lr
            mean_loss = metric[0] / metric[2]
            if math.isnan(mean_loss):
                LOG(f'[{tag}] ABORT at epoch {epoch + 1}: train loss is NaN',
                    flush=True)
                return net
            valid_acc = float('nan')
            if valid_iter is not None:
                valid_acc = d2l.evaluate_accuracy_gpu(net, valid_iter)
                if valid_acc > best_valid:
                    best_valid, best_epoch = valid_acc, epoch + 1
            scheduler.step()
            ep_sec = time.time() - t_ep
            # 本 epoch 的计算吞吐(timer 是跨 epoch 累计,取增量才是当轮口径)
            ep_compute = max(timer.sum() - timer_prev, 1e-6)
            ex_per_sec = metric[2] / ep_compute
            w.writerow([epoch + 1, f'{mean_loss:.4f}',
                        f'{metric[1] / metric[2]:.4f}',
                        f'{valid_acc:.4f}', f'{ep_sec:.1f}',
                        f'{ex_per_sec:.0f}'])
            f.flush()
            v = '' if valid_iter is None else f', valid acc {valid_acc:.3f}'
            LOG(f'[{tag}] epoch {epoch + 1}/{num_epochs} | '
                f'lr {cur_lr:.4f} | '
                f'train loss {mean_loss:.3f} '
                f'acc {metric[1] / metric[2]:.3f}{v} | '
                f'{ep_sec:.1f}s/ep | {ex_per_sec:.0f} ex/s', flush=True)
    LOG(f'[{tag}] finished in {time.time() - t_start:.0f}s; '
        f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec on '
        f'{str(devices)}', flush=True)
    if valid_iter is not None:
        LOG(f'[{tag}] best valid acc {best_valid:.4f} @ epoch {best_epoch}',
            flush=True)
    torch.save(net.module.state_dict(),
               os.path.join(BASE, f'cifar10_full_{tag}.pt'))
    return net


# ---------------- 主流程 ----------------
def main():
    devices = d2l.try_all_gpus()
    LOG(f'devices: {devices}', flush=True)

    # 数据已整理过则跳过(reorg 是复制文件,重复跑浪费时间且会重复复制)
    marker = os.path.join(DATA_DIR, 'train_valid_test', 'test', 'unknown')
    if not os.path.isdir(marker):
        LOG('reorg: organizing dataset (copy ~350k files, a few minutes)...',
            flush=True)
        labels = read_csv_labels(os.path.join(DATA_DIR, 'trainLabels.csv'))
        LOG(f'# train labels: {len(labels)}, '
            f'# classes: {len(set(labels.values()))}', flush=True)
        n_v = reorg_train_valid(DATA_DIR, labels, 0.1)
        reorg_test(DATA_DIR)
        LOG(f'reorg done, n_valid_per_label={n_v}', flush=True)
    else:
        LOG('reorg: already organized, skip', flush=True)

    # 增广与数据集:与 notebook 一致
    transform_train = torchvision.transforms.Compose([
        torchvision.transforms.Resize(40),
        torchvision.transforms.RandomResizedCrop(32, scale=(0.64, 1.0),
                                                 ratio=(1.0, 1.0)),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                         [0.2023, 0.1994, 0.2010])])
    transform_test = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                         [0.2023, 0.1994, 0.2010])])

    batch_size = 128
    train_ds, train_valid_ds = [torchvision.datasets.ImageFolder(
        os.path.join(DATA_DIR, 'train_valid_test', folder),
        transform=transform_train) for folder in ['train', 'train_valid']]
    valid_ds, test_ds = [torchvision.datasets.ImageFolder(
        os.path.join(DATA_DIR, 'train_valid_test', folder),
        transform=transform_test) for folder in ['valid', 'test']]
    LOG(f'train={len(train_ds)} valid={len(valid_ds)} '
        f'train_valid={len(train_valid_ds)} test={len(test_ds)}', flush=True)

    kw = dict(num_workers=8, pin_memory=True, persistent_workers=True)
    train_iter, train_valid_iter = [torch.utils.data.DataLoader(
        ds, batch_size, shuffle=True, drop_last=True, **kw)
        for ds in (train_ds, train_valid_ds)]
    valid_iter = torch.utils.data.DataLoader(
        valid_ds, batch_size, shuffle=False, drop_last=True, **kw)
    test_iter = torch.utils.data.DataLoader(
        test_ds, batch_size, shuffle=False, drop_last=False, **kw)

    # 练习 1 的完整版超参
    num_epochs, lr, wd = 100, 0.1, 5e-4
    lr_period, lr_decay = 50, 0.1

    # ---- 阶段一:train(≈90%) 训练 + valid 评估,按 valid acc 选模型 ----
    LOG('=== STAGE 1: train -> valid ===', flush=True)
    net = d2l.resnet18(10, 3)
    net = train(net, train_iter, valid_iter, num_epochs, lr, wd, devices,
                lr_period, lr_decay, tag='stage1')

    # ---- 阶段二:train_valid(全部标记数据)重训,不再评估 ----
    LOG('=== STAGE 2: train_valid (all labeled data) ===', flush=True)
    net2 = d2l.resnet18(10, 3)
    net2 = train(net2, train_valid_iter, None, num_epochs, lr, wd, devices,
                 lr_period, lr_decay, tag='stage2')

    # ---- 预测测试集 + 生成提交文件 ----
    LOG('predicting test set (300000 images)...', flush=True)
    t_pred = time.time()
    net = nn.DataParallel(net2).to(devices[0])
    preds = []
    with torch.no_grad():
        for X, _ in test_iter:
            y_hat = net(X.to(devices[0]))
            preds.extend(y_hat.argmax(dim=1).type(torch.int32).cpu().numpy())
    sorted_ids = list(range(1, len(test_ds) + 1))
    sorted_ids.sort(key=lambda x: str(x))
    df = pd.DataFrame({'id': sorted_ids, 'label': preds})
    df['label'] = df['label'].apply(lambda x: train_valid_ds.classes[x])
    out = os.path.join(BASE, 'submission_full.csv')
    df.to_csv(out, index=False)
    LOG(f'prediction done in {time.time() - t_pred:.0f}s -> {out}', flush=True)
    LOG(f'class distribution: {dict(collections.Counter(df["label"]))}',
        flush=True)
    LOG('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
