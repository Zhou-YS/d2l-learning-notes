# -*- coding: utf-8 -*-
# 给 d2l 1.0.3 打补丁：补回第一版缺失的 train_ch3 / train_epoch_ch3 /
# evaluate_accuracy / predict_ch3，使第一版 notebook 能直接 d2l.train_ch3(...) 调用。
import shutil, os, glob

p = r'E:\anaconda3\envs\d2l\Lib\site-packages\d2l\torch.py'
bak = p + '.bak'
if not os.path.exists(bak):
    shutil.copyfile(p, bak)
    print('backed up ->', bak)
else:
    print('backup already exists ->', bak)

patch = r'''

# =====================================================================
# 第一版教材脚手架补丁：补回 d2l 1.0.3(第二版包)缺失的第一版函数，
# 供第一版 notebook 直接调用 d2l.train_ch3 等。
# 重装/升级 d2l 会覆盖本补丁——届时重跑补丁脚本即可。
# =====================================================================
def evaluate_accuracy(net, data_iter):  #@save
    """计算在指定数据集上模型的精度"""
    if isinstance(net, torch.nn.Module):
        net.eval()
    metric = Accumulator(2)
    with torch.no_grad():
        for X, y in data_iter:
            metric.add(accuracy(net(X), y), y.numel())
    return metric[0] / metric[1]


def train_epoch_ch3(net, train_iter, loss, updater):  #@save
    """训练模型一个迭代周期（定义见第3章）"""
    if isinstance(net, torch.nn.Module):
        net.train()
    metric = Accumulator(3)
    for X, y in train_iter:
        y_hat = net(X)
        l = loss(y_hat, y)
        if isinstance(updater, torch.optim.Optimizer):
            updater.zero_grad()
            l.mean().backward()
            updater.step()
        else:
            l.sum().backward()
            updater(X.shape[0])
        metric.add(float(l.sum()), accuracy(y_hat, y), y.numel())
    return metric[0] / metric[2], metric[1] / metric[2]


def train_ch3(net, train_iter, test_iter, loss, num_epochs, updater):  #@save
    """训练模型（定义见第3章）"""
    animator = Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0.3, 0.9],
                        legend=['train loss', 'train acc', 'test acc'])
    for epoch in range(num_epochs):
        train_metrics = train_epoch_ch3(net, train_iter, loss, updater)
        test_acc = evaluate_accuracy(net, test_iter)
        animator.add(epoch + 1, train_metrics + (test_acc,))
    train_loss, train_acc = train_metrics
    assert train_loss < 0.5, train_loss
    assert train_acc <= 1 and train_acc > 0.7, train_acc
    assert test_acc <= 1 and test_acc > 0.7, test_acc


def predict_ch3(net, test_iter, n=6):  #@save
    """预测标签（定义见第3章）"""
    for X, y in test_iter:
        break
    trues = get_fashion_mnist_labels(y)
    preds = get_fashion_mnist_labels(net(X).argmax(axis=1))
    titles = [true + '\n' + pred for true, pred in zip(trues, preds)]
    show_images(
        X[0:n].reshape((n, 28, 28)), 1, n, titles=titles[0:n])
'''

with open(p, 'r', encoding='utf-8') as fp:
    src = fp.read()
if 'def train_ch3(' in src:
    print('patch already present, nothing to do')
else:
    with open(p, 'a', encoding='utf-8') as fp:
        fp.write(patch)
    print('patch appended to torch.py')

# 清掉 d2l 的 pyc 缓存，强制下次 import 重新编译
for c in glob.glob(r'E:\anaconda3\envs\d2l\Lib\site-packages\d2l\__pycache__\torch.*.pyc'):
    os.remove(c)
    print('removed cache ->', os.path.basename(c))

# 即时验证（全新进程首次 import，读改后的文件）
import d2l.torch as t
for fn in ['train_ch3', 'train_epoch_ch3', 'evaluate_accuracy', 'predict_ch3']:
    print(f'  {fn:20}', 'OK' if hasattr(t, fn) else 'STILL MISSING')
