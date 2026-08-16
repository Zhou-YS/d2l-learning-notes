# 全卷积网络 FCN:`fcn.ipynb`

> 对应 notebook:`pytorch/13-chapter_computer-vision/11-fcn.ipynb`
> 本文是框架笔记。本节把 §13.9(VOC 数据 + 像素对齐裁剪)和 §13.10(转置卷积上采样)拼成一个**端到端的语义分割网络**:预训练 ResNet-18 抽特征 → 1×1 卷积变 21 类 → 转置卷积上采样回像素级。讲清"怎么用分类网络做分割、为什么砍最后两层、1×1 卷积的作用、双线性初始化、训练与预测、转置卷积尺寸对齐的坑"。本节有训练(5 epoch)。

---

## 一、定位:把分类网络改造成分割网络

CNN 分类器(ResNet 等)末尾是**全局平均池化 + 全连接**,把 H×W×C 的特征图压成一个向量再分类——**丢掉了空间信息**。但分割要的是**每个像素**的类别,空间信息不能丢。

FCN(Long et al. 2015)的核心洞察:**保留卷积部分的空间特征图,把"图像级分类"换成"像素级分类"**。具体三步:

1. **卷积特征提取**(下采样):预训练 ResNet-18(砍掉池化+全连接)把 320×480×3 压成 10×15×512;
2. **1×1 卷积**(逐像素分类器):把 512 维特征变成 21 个类别得分,空间仍是 10×15;
3. **转置卷积**(上采样):把 10×15 放大 32 倍回 320×480,每像素一个 21 类预测。

全程**没有全连接层,全是卷积**——所以叫"全卷积网络"。输入任意尺寸都能跑(卷积不固定尺寸)。

---

## 二、模型架构(自底向上)

### 1. 骨干网络:预训练 ResNet-18

```python
pretrained_net = torchvision.models.resnet18(pretrained=True)   # ImageNet 预训练权重(迁移学习)
net = nn.Sequential(*list(pretrained_net.children())[:-2])       # 砍掉最后 2 层
```

- `list(pretrained_net.children())` 列出 ResNet-18 的顶层模块:conv1→bn1→relu→maxpool→layer1→layer2→layer3→**layer4**(卷积块)→**AvgPool**(全局池化)→**Linear**(1000 类 fc)。
- `[:-2]` 丢掉最后两个:**AvgPool + Linear**——它们负责"压平+分类",正是分割不需要的(会毁掉空间结构)。
- 保留的是**纯卷积特征提取器**。实测 320×480 输入 → `net(X).shape = (1, 512, 10, 15)`:**空间被下采样 32 倍**(320/32=10, 480/32=15),512 个通道。

> ResNet-18 总下采样倍数 = 32(conv1 的 stride 2 + maxpool 的 2 + layer2/3/4 各 2 = 2⁵=32)。这是为什么后面转置卷积 stride=32。

### 2. 1×1 卷积头:逐像素分类器

```python
net.add_module('final_conv', nn.Conv2d(512, num_classes, kernel_size=1))   # 512→21
```

1×1 卷积 = 在**每个空间位置**独立做一个 512→21 的线性映射,不改变 10×15 尺寸。相当于**每个像素配一个分类器**,输出 10×15×21 的类别得分。

### 3. 转置卷积头:上采样回原尺寸

```python
net.add_module('transpose_conv', nn.ConvTranspose2d(21, 21,
                        kernel_size=64, padding=16, stride=32))
```

把 10×15×21 放大回 320×480×21。stride=32 直接放大 32 倍(对应骨干的 32 倍下采样);kernel=64、padding=16 是为让输出尺寸**恰好**等于输入(stride=k−2p=64−32=32,输出 = (输入−1)×stride − 2p + k = 9×32−32+64 = 320 ✓)。

---

## 三、转置卷积的双线性初始化(关键技巧)

随机初始化的转置卷积上采样会产生**棋盘格伪影**(checkerboard artifacts)——某些像素被核覆盖不均。FCN 的技巧:**用双线性插值核初始化转置卷积**,让上采样从"双线性插值"这个好的起点开始。

### `bilinear_kernel`:生成双线性插值核

```python
def bilinear_kernel(in_channels, out_channels, kernel_size):
    ...
    filt = (1 - abs(og[0]-center)/factor) * (1 - abs(og[1]-center)/factor)  # 双线性权重
    weight[range(in), range(out), :, :] = filt   # 只在 in==out 通道填(每通道独立上采样)
```

- 双线性权重 = 水平方向的 (1−|x−c|/f) × 垂直方向的 (1−|y−c|/f),离中心越远权重越小(标准双线性插值)。
- 只在对角(in==out)填权重:每个通道**独立**上采样,不跨通道混合。

### 演示:小转置卷积验证

用一个 3→3、stride=2 的小转置卷积,灌入双线性核,对 catdog.jpg 上采样:

```
input  (561, 728, 3)  →  output (1122, 1456, 3)   # 放大 2 倍
```

结果平滑无锯齿——证明灌入双线性核后,转置卷积 ≈ 双线性插值。

### 应用到 FCN

```python
W = bilinear_kernel(num_classes, num_classes, 64)
net.transpose_conv.weight.data.copy_(W)   # 用 64×64 双线性核初始化 FCN 的上采样层
```

---

## 四、训练

### 损失:逐像素交叉熵

```python
def loss(inputs, targets):
    return F.cross_entropy(inputs, targets, reduction='none').mean(1).mean(1)
```

- `inputs` 是 (batch, 21, 320, 480) 的 logits,`targets` 是 (batch, 320, 480) 的类别索引(§13.9 的 3D 标签)。
- `cross_entropy` 自动把通道维当类别维处理;`reduction='none'` 保留每像素损失 → 先对宽平均、再对高平均 → 每张图一个标量损失。
- 即:**对所有像素的交叉熵取平均**(背景像素占绝大多数,所以损失被背景主导,这也是为什么 test acc 看着高但边缘细节仍粗糙)。

### 超参与训练

```python
num_epochs, lr, wd, devices = 5, 0.001, 1e-3, d2l.try_all_gpus()
trainer = SGD(net.parameters(), lr=0.001, weight_decay=1e-3)
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, 5, devices)
```

- 小 lr(0.001)+ 权重衰减——因为骨干是预训练的,不能大幅扰动;
- `train_ch13` 是第 13 章通用训练循环(同时跟踪 loss、train acc、test acc、examples/sec)。

---

## 五、预测与可视化

### `predict`:单图前向

```python
def predict(img):
    X = test_iter.dataset.normalize_image(img).unsqueeze(0)   # ImageNet 标准化 + batch 维
    pred = net(X.to(devices[0])).argmax(dim=1)                # 每像素取 argmax 类别
    return pred.reshape(pred.shape[1], pred.shape[2])         # → (H,W) 类别索引图
```

### `label2image`:类别索引 → RGB 颜色

```python
def label2image(pred):
    colormap = torch.tensor(d2l.VOC_COLORMAP, ...)   # 21 类 RGB
    return colormap[pred.long(), :]                   # 索引→颜色,便于画图对照
```

### 转置卷积的尺寸对齐坑

测试图尺寸各异,而转置卷积 stride=32 要求输入高宽**能被 32 整除**,否则上采样后尺寸有偏差。教材的处理:从左上角裁 320×480(能被 32 整除)的区域预测。更完整的做法是裁多块 32 整数倍的子区域分别前向、重叠区取平均——本节为简单只裁一块。

可视化输出三列:**原图 / 预测分割 / 真值标签**,直观对比分割质量。

---

## 六、练习题答案

### 练习 1:转置卷积改用 Xavier 随机初始化,结果有何变化?

双线性初始化让上采样从"平滑插值"起步,收敛快、初期无棋盘格。改用 Xavier 随机初始化后:
- **初期上采样是噪声**,输出图会有明显棋盘格伪影,前几个 epoch 分割图斑驳;
- 需要更多 epoch 才能学到平滑边界,**最终精度可能略低**(尤其细节边缘);
- 但训练足够久后,网络会自己学到合理的上采样核,差距缩小。
- 体会:**初始化对上采样层比对普通卷积更敏感**,因为转置卷积的核直接决定输出像素的空间分布。

### 练习 2:调超参数能进一步提升精度吗?

能,方向:
- **更多 epoch**(5→20+):loss 还在降,继续训练提升明显;
- **更大裁剪尺寸 / 原图尺寸输入**(crop 320×480 → 480×640 或更大):更多上下文,边界更准(但显存↑);
- **学习率调度**(cosine/step):比固定 0.001 好;
- **更强的骨干**(ResNet-50/101 代替 ResNet-18):特征更强;
- **加深分类头**(1×1 卷积后加几层 3×3 卷积再上采样):FCN-8s 的思路(见练习 4);
- **数据增强**(多尺度训练、水平翻转):提升泛化。
注意:背景像素主导损失,可给前景类更高权重(类别加权交叉熵)来改善小目标分割。

### 练习 3:预测测试图像中所有像素的类别

教材只裁左上角 320×480。要预测整图:把图划分成若干 32 整数倍(如 320×480)的子区域网格,分别前向;重叠区域把多个预测的 logits 平均后再 argmax(不是对 argmax 平均——先平均 logits 更准)。边界处不足一块的用反射填充补齐到 32 倍数。这样覆盖全图每像素。

### 练习 4:用 CNN 中间层输出(FCN-8s 思路)

原始 FCN 论文不只取最后一层(layer4 的 10×15),还融合**更早、分辨率更高**的特征图:
- **FCN-32s**:只用最后一层,上采样 32×(本节实现);
- **FCN-16s**:把最后一层上采样 2×,与 pool3(分辨率是最后的 1/2)相加,再上采样 16×;
- **FCN-8s**:再融合 pool2,上采样 8×。
融合高分辨率中间层 → **边界更精细**(浅层特征空间细节多、深层特征语义强,两者结合)。实现:在 `net` 里把 layer2/3/4 的输出都取出来,分别 1×1 卷积到 21 类,上采样到同一尺寸相加。

---

## 七、实测(RTX 4070 Ti SUPER · Win11,2026-08-14)

### 训练(FCN · VOC · 21 类 · 5 epoch · SGD lr=0.001 wd=1e-3 · batch=32 · nw=0)

| 指标 | 本机(4070) | d2l 参考 |
|---|---|---|
| loss | **0.424** | ~0.40 |
| train acc | **0.867** | ~0.87 |
| test acc | **0.852** | ~0.85 |
| 速度 | **5.8 examples/sec**(cuda:0) | 较高(Linux fork) |

三项指标与教材一致。test acc 0.85 看似高,但**背景像素占绝大多数**(21 类里背景 0 压倒性多数),所以整体 acc 被背景拉高——真正的分割质量要看预测图边缘是否清晰(看下面的可视化),acc 只是粗略指标。

**5.8 ex/s 偏低的原因**(非算力问题,GPU 训练时 100% 利用、15.9GB/16GB 显存):
- `num_workers=0`(Windows 死锁规避)→ 数据加载与 GPU 计算**串行**,无流水线重叠;
- d2l Animator 每 batch 重绘 SVG 经 Jupyter→PyCharm 传输,有显示开销。
Linux/Colab 用 fork 且数据加载可流水线,ex/s 高得多。本机若想加速,可把数据集改成**懒加载**(`__getitem__` 里才读图)以避开 in-memory pickle 死锁,从而安全开 `num_workers>0`——但教材代码不改的话,nw=0 足够。

### 预测可视化(4 张测试图,各 3 列:原图 / 预测分割 / 真值)

3×4 网格渲染正常。预测图(中间行)的主轮廓(如飞机、人、动物的大块区域)与真值(下行)吻合,但**边缘较粗糙、细节(如细小物体、类间边界)有涂抹感**——这正是 FCN-32s(只用最后一层上采样 32×)的局限,也是练习 4 里 FCN-8s 融合高分辨率中间层要解决的。

### 其他检查

| 检查 | 结果 |
|---|---|
| 预训练 ResNet-18 末 3 层 | layer4 卷积块 + AvgPool + Linear(512→1000)✓ |
| `net(X).shape`(砍末 2 层) | **(1, 512, 10, 15)** ✓(下采样 32×) |
| catdog 双线性上采样 | 561×728 → **1122×1456**(2×,平滑)✓ |
| VOC 数据(nw=0 monkeypatch) | train 1114 / test 1078,无死锁 ✓ |

**Windows 死锁规避(本节关键工程点)**:§13.11 调用的是**包函数** `d2l.load_data_voc`(不是 §13.9 notebook 里改过的 cell),它内部 `get_dataloader_workers()=4` → 在 Windows 上必死锁。我在 `ff06cc24` 加了一行 monkeypatch:`d2l.get_dataloader_workers = lambda: 0`(已验证 torch.py 全局里的 `d2l` 指向 `d2l.torch` 模块本身,故 patch 精确命中 load_data_voc 的内部调用)。代价:数据加载与 GPU 计算串行(无流水线),训练略慢,但 GPU 仍 100% 利用。

---

## 八、下一步

语义分割主线(§13.9 数据 + §13.10 转置卷积 + §13.11 FCN)完成。下一节 [§13.12 神经风格迁移](./12-neural-style.md)用预训练 CNN 做**图像生成**——不是分类/分割,而是把一张图的内容与另一张图的风格融合,是 CNN 特征表示的另一类应用(格拉姆矩阵 + 内容/风格双损失)。
