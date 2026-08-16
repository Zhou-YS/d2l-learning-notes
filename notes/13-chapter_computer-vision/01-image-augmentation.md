# 图像增广:`image-augmentation.ipynb`

> 对应 notebook:`pytorch/13-chapter_computer-vision/01-image-augmentation.ipynb`
> 本文是框架笔记。代码注释已写进 notebook 各 cell;这里讲"增广为什么能提升泛化、几何/颜色两大类增广、Compose 组合、训练增广而测试不增广的关键规矩、本章通用训练函数 train_ch13、完整练习答案、实测数据"。这是第 13 章第一节,也是贯穿全章的工程利器之一(另一个是 §13.2 微调)。

---

## 一、定位

第 6-7 章的 CNN 架构(LeNet→ResNet)已经很强,但在**真实数据**上往往过拟合——尤其数据量不够时。图像增广是最便宜的提升泛化手段:**不收集新数据,靠随机变换"造"出新样本**。它与 §13.2 微调并列为 CV 的两大工程杠杆,贯穿本章所有任务。

> 增广的本质:**降低模型对某些属性的依赖**。随机裁剪 → 不依赖物体位置;调亮度 → 不依赖光照;翻转 → 不依赖方向。模型学到"变换下不变的语义"(猫还是猫),丢弃"变换下变化的表面特征"。

---

## 二、增广为什么能提升泛化

训练数据有限时,模型易记住训练集的**表面规律**(特定位置/光照/角度)而非**本质语义**。增广给同一张图施加随机变换,生成"语义不变、外观多变"的样本:

- 等于人工扩大数据集;
- 强迫模型抓住"变换下不变"的特征(=语义),丢弃"变换下变化"的特征(=表面)。

教材原话:**AlexNet 的成功离不开图像增广**——ImageNet 训练时大量用裁剪/翻转。

---

## 三、增广方法(两大类)

教材用一张 400×500 的猫图 + `apply()` 辅助函数(对同一图施加多次增广、排成网格对比)逐个演示。

| 类别 | 方法 | torchvision | 作用 |
|---|---|---|---|
| 几何 | 水平翻转 | `RandomHorizontalFlip` | 50% 概率左右翻转;最常用 |
| 几何 | 垂直翻转 | `RandomVerticalFlip` | 不如水平常用(上下颠倒常变义) |
| 几何 | 随机裁剪缩放 | `RandomResizedCrop` | 面积 10%~100%、宽高比 0.5~2,缩放到 200px |
| 颜色 | 亮度 | `ColorJitter(brightness=)` | 明暗随机,不依赖光照 |
| 颜色 | 对比度 | `ColorJitter(contrast=)` | |
| 颜色 | 饱和度 | `ColorJitter(saturation=)` | |
| 颜色 | 色调 | `ColorJitter(hue=)` | 色彩偏移,范围窄(±0.5) |

**几何增广**改空间位置/形状;**颜色增广**改色彩外观。教材先单独演示(只调亮度/只调色调),再组合。

`ColorJitter` 一次可同时调四维:`color_aug = ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5)`。注意 hue 的 0.5 是很激进的扰动(hue 本身只在 [-0.5, 0.5])。

---

## 四、组合增广(Compose)

```python
augs = torchvision.transforms.Compose([
    torchvision.transforms.RandomHorizontalFlip(), color_aug, shape_aug])
```

`Compose` 把多个增广串成流水线,每次取图依次施加,随机组合出大量"相似但不同"的变体。

---

## 五、训练应用:训练增广、测试不增广(关键规矩)

这是本节最重要的工程原则。实际训练只用最简单的增广:

```python
train_augs = Compose([RandomHorizontalFlip, ToTensor])   # 训练:增广 + 归一化
test_augs  = Compose([ToTensor])                         # 测试:只归一化
```

**为什么测试不增广?**
1. 测试要反映**真实分布**——部署时见到的图没有增广;
2. 增广是随机的,测试带随机性就**不可复现**;
3. `ToTensor` 把 PIL 图(0-255 uint8)归一化成 [0,1] 的 NCHW float32 张量。

---

## 六、训练逻辑(train_ch13 / train_with_data_aug)

本章定义一套通用训练函数(后面检测/分割也复用):

- **`load_cifar10`**:CIFAR-10 加载器,`transform=augs` 在每次取图时施加增广(所以每个 epoch 看到的训练图都不同);仅训练集 shuffle;`num_workers` 多进程并行加速读取。
- **`train_batch_ch13`**:单 batch 一步。数据搬上 `devices[0]`、前向、`loss(reduction="none")` 得逐样本 loss、`l.sum().backward()`、step。
- **`train_ch13`**:多 GPU 训练循环。核心是 `nn.DataParallel(net, device_ids=devices)`——把 net 复制到各卡、前向切分 batch、反传 all-reduce 梯度。**本机单卡自动降级为单卡**。每 epoch 末在 test_iter 上评估 test acc。
- **`train_with_data_aug`**:组装——加载增广 CIFAR-10、Adam(lr=0.001)、调 `train_ch13` 训 10 epoch。模型是 `d2l.resnet18(10, 3)`(ResNet-18,10 类对应 CIFAR-10,3 通道),Xavier 初始化。

> `reduction="none"` + `l.sum().backward()`:逐样本算 loss 再求和反传,等价于 batch 总 loss 反传(数值上比 mean 更直接,大 batch 时不缩放梯度)。

---

## 七、注意点

### 1. 为什么训练用增广、测试不用?
见第五节。训练增广 = 造数据防过拟合;测试不增广 = 反映真实分布、可复现。

### 2. 增广不是越多越激进越好
太激进的增广会**破坏语义**(把猫裁得只剩背景,或色调偏到面目全非),反而伤精度。CIFAR-10 图小(32×32),`RandomResizedCrop` 的 scale 下限不能太低。本节实际训练**只用左右翻转**这一最温和增广,就是平衡后的选择。

### 3. DataParallel 单卡降级
`nn.DataParallel` 设计给多 GPU;本机只有 1 张 4070,`device_ids=[cuda:0]`,自动等价单卡训练,不影响正确性。

### 4. 本节踩坑:CIFAR-10 下载源极慢(重要)
torchvision 默认从多伦多大学服务器下载 CIFAR-10,国内访问极慢(几分钟才下 25MB/163MB),表现为"训练一直跑、GPU 闲置"——其实卡在**数据下载**而非训练。诊断:看 `data/cifar-10-python.tar.gz` 是否在增长但很小。解决:手动从快镜像(brainchip:`https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz`,注意是 `dataset-mirror/cifar10`)下载完整文件放到 `pytorch/data/` 目录,torchvision 检测到完整文件(md5 校验通过)就跳过下载。

---

## 八、练习题答案

### 练习 1:不增广训练,对比增广,能支持"增广减轻过拟合"吗?
`train_with_data_aug(no_aug, no_aug)`(no_aug = 只 ToTensor)做不增广训练。预期对比:
- **不增广**:train acc 很快接近 1.0(死记训练集),test acc 明显更低 → 大 train-test gap = 过拟合。
- **增广**:train acc 略低(增广让训练变难),但 test acc 更高、gap 更小。

**结论:能支持**。增广通过"让训练集更难死记"压制过拟合,把容量逼向学习泛化特征。这是增广最经典的实证。详见第九节实测。

### 练习 2:CIFAR-10 结合多种增广,能提高测试精度吗?
能,但有度。在左右翻转基础上加适度的颜色增广(ColorJitter)和温和的随机裁剪(RandomResizedCrop,scale 下限别低于 0.7)通常能再提 1~2 个点。注意:
- 图小(32×32),激进裁剪会丢主体;
- 颜色增广对 CIFAR 帮助较大(同类物体色彩多变);
- 过度组合(Cutout/MixUp 等叠加)需调参,否则伤精度。

### 练习 3:torchvision 还提供哪些增广?
还有很多:几何类(`RandomRotation` 旋转、`RandomAffine` 仿射、`RandomPerspective` 透视、`Pad` 填充、`CenterCrop`、`FiveCrop`/`TenCrop`)、颜色类(`RandomGrayscale` 灰度、`RandomSolarize` 曝光)、破坏类(`RandomErasing` 随机擦除/Cutout、`GaussianBlur` 高斯模糊)、标准化(`Normalize`)、以及**自动增广**(`AutoAugment`、`RandAugment`、`TrivialAugmentWide`——用强化学习/随机策略自动搜索最优增广组合,是当前 SOTA 增广方法)。MixUp/CutMix 通常在训练循环里实现(混样本/切块)。

---

## 九、实测数据(RTX 4070 Ti SUPER,2026-08-14)

### 增广训练(左右翻转 · ResNet-18 · CIFAR-10 · 10 epoch · Adam lr=0.001 · batch=256 · RTX 4070 Ti SUPER)

| 指标 | 值 |
|---|---|
| loss | 0.200 |
| train acc | 0.931 |
| **test acc** | **0.847** |
| 速度 | 4696.7 examples/sec (cuda:0) |

test acc 0.847 符合 d2l 教材预期(ResNet-18 + 翻转增广 + 10 epoch ≈ 0.85)。**train-test gap 仅 8.4%**(0.931 vs 0.847),增广有效压制了过拟合。

> **数据瓶颈现象**:CIFAR-10 是 32×32 小图,CPU 做增广 + DataLoader worker 数不够,训练时 GPU 计算利用率一度只有 2%(但显存占满 16GB = 模型+数据确实在 GPU 上)。examples/sec 4696 主要是数据加载拖累,非纯算力瓶颈。要加速可把 `load_cifar10` 的 `num_workers` 调大、加 `pin_memory=True`。

### 不增广对比(练习 1)

同配置跑 `train_with_data_aug(no_aug, no_aug)`(no_aug = 只 ToTensor,无任何增广;新初始化干净 ResNet-18):

| 指标 | 增广(左右翻转) | 不增广 | 读法 |
|---|---|---|---|
| loss | 0.200 | 0.093 | 不增广 loss 更低=在训练集上拟合得更狠 |
| train acc | 0.931 | **0.967** | 不增广更高=更死记训练集 |
| **test acc** | **0.847** | 0.818 | **增广高 3 个点** |
| train-test gap | **8.4%** | **14.9%** | 不增广 gap 翻倍=明显过拟合 |
| 速度 | 4696.7 ex/s | 4798.1 ex/s | 几乎相同(增广开销小) |

**实证结论**:不增广时模型 train acc 冲到 0.967、test acc 反而掉到 0.818,gap 14.9%——典型的"死记训练集、泛化差"。加左右翻转后 train acc 降到 0.931(训练变难,逼模型学泛化特征)、test acc 升到 0.847、gap 压到 8.4%。**增广确实减轻过拟合、提升测试精度**,练习 1 的论断被实证支持。

---

## 十、下一步

§13.1 讲了"增广"这个**数据杠杆**。下一节 [§13.2 微调/迁移学习](./02-fine-tuning.md) 讲另一个杠杆——用 ImageNet 预训练的 ResNet 迁移到小数据集(省数据、快、准)。两者常配合使用:增广扩数据 + 微调借预训练。
