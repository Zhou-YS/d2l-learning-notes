# 图像分类数据集(Fashion-MNIST):`image-classification-dataset.ipynb`

> 对应 notebook:`pytorch/03-chapter_linear-networks/05-image-classification-dataset.ipynb`
> 本文是**框架笔记**。代码注释已写进 notebook 各 cell,这里只讲"数据→张量的管线、关键约定、为下一节埋的钩子、练习答案"。

---

## 一、这一节的定位

这是 softmax 三段式实现前的**数据准备节**。它干的事和预备知识的[pandas](../02-chapter_preliminaries/02-pandas.md)节是同一类——**把原始数据变成模型能吃的张量**,只是这次数据是**图像**而非表格。

整节就一个主线:**PIL 图片 → `transforms` 流水线 → DataLoader → `(X, y)` 张量小批量**。后面两节 softmax 实现都直接调 `load_data_fashion_mnist()` 拿数据。

---

## 二、Fashion-MNIST 速览

- **内容**:10 类衣物灰度图(T恤/裤子/套衫/.../短靴),用来替代过于简单的手写数字 MNIST;
- **规模**:训练集 60000、测试集 10000,每类训练 6000 / 测试 1000;
- **尺寸**:每张 28×28 灰度图,单通道;
- **标签**:整数索引 0~9(`get_fashion_mnist_labels` 负责转文本)。

---

## 三、五个关键约定(后面会反复遇到,务必记牢)

### ① `transforms.ToTensor()` 的两件事

不只是类型转换,它同时做了**归一化**:
1. PIL 图片(整数 0~255)→ float32 张量;
2. **除以 255**,像素值落到 `[0, 1]`。

**为什么要归一化**:原始像素最大 255,配合权重初始化(标准差 0.01)和学习率,会让梯度和损失尺度失控,极难训练。归一化到 `[0,1]` 后,输入、权重、梯度都在相近量级,训练才稳定。这是预备知识[ndarray](../02-chapter_preliminaries/01-ndarray.md)节"dtype / 尺度"概念的延伸。

### ② 图像张量形状:NCHW(通道在前)

- 单张图:`(C, H, W)` = `(1, 28, 28)`(灰度 C=1;彩色 RGB C=3);
- 批量:`(N, C, H, W)` —— **NCHW**,PyTorch 的约定。

> 易混点:某些框架(TensorFlow)用 **NHWC**(通道在后)。在 PyTorch 里若看到 `(N,H,W,C)` 形状的图像,多半是错的。画图时 `imshow` 要灰度图,得把通道维 reshape 掉:`(N,1,28,28) → (N,28,28)`。

### ③ 标签是整数索引,不是独热

`y` 是 `int64` 的类别索引(0~9),**不是** [softmax 理论](./04-softmax-regression.md)里讲的独热向量。原因:PyTorch 的 `CrossEntropyLoss` **直接吃整数标签**,内部自动处理,不用你手动独热。理论讲独热是为了讲清交叉熵公式,实现时框架帮你省了这步。

### ④ DataLoader 的两个参数:`shuffle` + `num_workers`

- `shuffle`:训练集 `True`(每个 epoch 打乱,避免有序偏差);测试集 `False`(评估不关心顺序);
- `num_workers`:开多个子进程**并行预取**数据,让数据加载和 GPU 计算重叠,不拖慢训练。本节用 4。

> ⚠️ **Windows 注意**:PyTorch 多进程在 Windows 下用 `spawn` 模式。在 Jupyter notebook 里 `num_workers>0` 偶尔会报 multiprocessing 相关错误。若遇到,先试 `num_workers=0` 或用 `if __name__=='__main__':` 包住训练入口。d2l 的例子通常能跑通,但这是个已知的坑。

### ⑤ `transforms.Compose`:预处理流水线

`Compose([Resize, ToTensor])` 把多个变换**串成流水线**,按顺序执行。`insert(0, ...)` 把缩放插在最前(先缩放、再转张量)。这套"可组合的变换"是图像预处理的标配(后面还会加归一化均值方差、数据增强等)。

---

## 四、为下一节埋的两个钩子

记着这两个数,下一节会用到:

1. **784**:`28×28×1 = 784`。下一节 scratch 会把每张图 `reshape(784)` **展平成一维向量**,作为 softmax 回归的输入特征,`net = nn.Linear(784, 10)`(784 个输入、10 个类别)。
   > 注意:把图像展平成一维向量**丢失了空间结构**(像素的二维相邻关系)。这正是后面 **CNN** 要解决的问题——卷积保留空间结构。
2. **整数标签**:下一节 `CrossEntropyLoss` 直接吃 `y`(int64),不用手动独热。

---

## 五、练习题答案

### 练习 1:把 `batch_size` 减到 1,会影响读取性能吗?

**会,而且影响很大。**

- `batch_size=1` 时每步只取 1 个样本,GPU 几乎喂不饱,**利用率极低**;
- Python 解释器开销、主进程↔子进程通信开销占比急剧上升,**单位时间吞吐骤降**;
- `num_workers` 并行预取的优势也发挥不出来(批量太小,主进程频繁等待单样本)。

单次迭代"返回快",但整体训练慢、GPU 闲置。这就是为什么本节用 `batch_size=256`——大批量充分利用 GPU 并行。太小 GPU 闲、太大撑爆显存,256 是 Fashion-MNIST 上的平衡点。

### 练习 2:如何改进数据迭代器性能?

主要手段(按收益排序):

- **增大 `num_workers`**:更多进程并行预取(但别超过 CPU 核数太多,否则进程切换反成负担);
- **`pin_memory=True`**:把数据放进"锁页内存",CPU→GPU 的拷贝走 DMA 更快,配合 `tensor.to(device, non_blocking=True)` 可异步传输;
- **`persistent_workers=True`**:跨 epoch 复用 worker 进程,省去每个 epoch 重新 spawn 的开销;
- **`prefetch_factor`**:预取更多批次,让数据始终领先于计算;
- **数据放 SSD 或预加载进内存**:减少磁盘 I/O;
- **Windows 注意**:多进程用 `spawn`,需 `if __name__=='__main__':` 保护;必要时退回 `num_workers=0`。

> 判断瓶颈的方法:训练时看 GPU 利用率。若 GPU 经常空等(利用率低、但模型不复杂),多半是数据加载瓶颈,加 `num_workers` / `pin_memory`。

### 练习 3:`torchvision.datasets` 还有哪些数据集?

常见内置数据集(都继承 `Dataset`,用法和 FashionMNIST 一致):

- **手写/字符**:MNIST、KMNIST、EMNIST、QMNIST、USPS;
- **通用图像**:CIFAR-10/100、STL10、ImageNet、Caltech101/256、CelebA、LFW;
- **街景/场景**:SVHN、Cityscapes;
- **检测/分割**:VOC、COCO(带标注框/掩码);
- **图文**:Flickr8k / Flickr30k、SBU、Omniglot;还有 `FakeData`(造测试用假数据)。

自定义:继承 `torch.utils.data.Dataset`,实现 `__len__` 和 `__getitem__`,就能和 `DataLoader` 无缝配合——这是后面用自己数据的标准做法。

---

## 六、下一步

数据和理论都备齐。下一节 **`softmax-regression-scratch.ipynb`**:你会看到从零实现的训练循环和[线性回归从零版](./02-linear-regression-scratch.md)**几乎一字不差**,只是模型从 1 个输出变成 10 个、损失从 MSE 变成交叉熵、评估多了个精度。这会再次印证:**训练骨架不变,只换两个槽**。
