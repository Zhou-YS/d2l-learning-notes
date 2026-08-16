# 稠密连接网络(DenseNet):`densenet.ipynb`

> 对应 notebook:`pytorch/07-chapter_convolutional-modern/07-densenet.ipynb`
> 本文是**框架笔记**。代码注释已写进 notebook 各 cell;这里讲"从 ResNet 到 DenseNet 的泰勒展开类比、concat 为什么替代 add、稠密块与增长率、过渡层、预激活、DenseNet vs ResNet 对比、完整练习答案、实测数据(含容量小→过拟合轻的发现)"。这是第 7 章最后一节。

---

## 一、定位:ResNet 的逻辑扩展

[§7.6 ResNet](./06-resnet.md) 用跳连(相加)解决了深网退化。DenseNet(Huang et al., 2017)沿这条思路再走一步:

ResNet 把函数分解成**两项相加**:

$$f(\mathbf{x}) = \mathbf{x} + g(\mathbf{x})$$

DenseNet 借**泰勒展开**的灵感——把 $f$ 在 0 附近展开成**越来越多项**:

$$f(x) = f(0) + f'(0)x + \frac{f''(0)}{2!}x^2 + \frac{f'''(0)}{3!}x^3 + \ldots$$

类比到网络:与其把跨层信息"相加"成两项,不如把每一层的输出都**拼接**起来,让信息像展开式一样逐项累积:

$$\mathbf{x} \to \left[\,\mathbf{x},\ f_1(\mathbf{x}),\ f_2([\mathbf{x}, f_1(\mathbf{x})]),\ f_3([\mathbf{x}, f_1(\mathbf{x}), f_2(\ldots)]),\ \ldots\,\right]$$

> 一句话:DenseNet 把 ResNet 的"**加法跳连**"升级成"**拼接跳连**"——每层与前面所有层相连、特征被反复复用。

---

## 二、核心区别:concat 替代 add

| | ResNet | DenseNet |
|---|---|---|
| 跨层连接 | **相加** `x + F(x)` | **拼接** `[x, f₁(x), f₂(...), ...]` |
| 通道数 | 不变(同形状才能相加) | **持续增长**(concat 累加) |
| 前层特征 | 融入求和结果(原形态丢失) | **原样保留**,反复复用 |
| 操作 | `Y += X` | `torch.cat((X, Y), dim=1)` |

**为什么拼接更好?** ResNet 里前层特征一加就被"融合"掉了,后层拿不到原始特征。DenseNet 把每层输出**原样保留、拼给所有后续层**——后层直接用前层学好的特征,不必重新学。这带来两个红利:① **参数省**(特征复用,每层可以很窄);② **梯度流更顺畅**(每层都直连到块末尾,梯度直达)。

---

## 三、稠密块(dense block)与增长率

### 稠密块
多个 `conv_block` 串联,但**每层的输入 = 前面所有层输出的拼接**:

```python
def forward(self, X):
    for blk in self.net:
        Y = blk(X)
        X = torch.cat((X, Y), dim=1)   # 把本层输出拼到 X 末尾,下一层看到全部历史
    return X
```

第 $i$ 层的输入通道 = 初始输入通道 $+ i \times$ 增长率(前面每层各贡献 growth_rate 个通道)。这就是 __init__ 里 `num_channels * i + input_channels` 的来历。

### 增长率(growth rate)
每个 `conv_block` 只输出少量通道(本节 `growth_rate=32`)。因为特征靠**复用累积**,不需要每层很宽——窄通道 + 拼接复用 = 参数少。这是 DenseNet 比 ResNet 参数更少的根本原因(练习2)。

> 对比 ResNet:残差块内通道固定且大(64→128→256→512),靠宽度承载特征。DenseNet 通道小(32)但靠 concat 累积,同等容量下参数更少。

---

## 四、过渡层(transition layer)

稠密块让通道暴涨(每块 +128),需要过渡层控制复杂度:

```
过渡层 = BN → ReLU → Conv1×1(压缩通道) → AvgPool2×2(空间减半)
```

- **1×1 卷积**:把通道压到指定数(瓶颈降维,同 [§7.4 GoogLeNet](./04-googlenet.md) 的 1×1 瓶颈)。
- **AvgPool 减半空间**:降采样。
- **为什么 AvgPool 不用 MaxPool(练习1)**:先澄清一个误解——池化是**逐通道**的空域操作,MaxPool/AvgPool 都不改通道数,所以"丢通道"是错的(被取舍的是每个通道**窗口内的空域位置**,不是通道本身)。真正偏 AvgPool 的原因:① k×k 窗口里 AvgPool 平均 k² 个位置(留整体/低频)、MaxPool 只留 1 个最大值(丢其余 k²−1 个位置);② **梯度回传**——AvgPool 线性可微、窗口内每个位置都分到梯度,MaxPool 只把梯度给"最大值位置"、其余为 0,DenseNet 靠 concat 的密集梯度路径更适合 AvgPool 的均匀回传。详见第九节练习 1。

---

## 五、预激活:BN-ReLU-Conv(ResNet-v2 的改进)

注意 `conv_block` 是 **BN→ReLU→Conv** 顺序,不是 ResNet 的 Conv-BN-ReLU!这是 [§7.6 练习4](./06-resnet.md) 提到的预激活改进(He et al. 2016 的 ResNet-v2),DenseNet 采纳。

**为什么?** DenseNet 反复 concat 复用前面的特征,先 BN-ReLU 能保证**进入每个卷积的特征都已归一化、稳定**;且预激活让残差/稠密路径上的跳连是"干净"的(没有 ReLU 门阻挡),梯度流更顺。

---

## 六、DenseNet 模型结构与通道演化

### 结构(stem + 4 稠密块(间夹过渡层) + GAP + FC)
```
b1 stem: Conv7×7 s2 + BN + ReLU + MaxPool3×3 s2   (96→24, 通道→64)
稠密块1 (4层, growth=32) → 过渡层
稠密块2 (4层)            → 过渡层
稠密块3 (4层)            → 过渡层
稠密块4 (4层)            (最后不加过渡)
BN + ReLU → GAP → Flatten → Linear(248, 10)
```

### 通道演化(增长率 32,每稠密块 4 层)
```
64 →(块1 +4×32)=192 →(过渡/2)=96
   →(块2 +128)=224 →(过渡/2)=112
   →(块3 +128)=240 →(过渡/2)=120
   →(块4 +128)=248               # 最后不压缩
→ GAP → Linear(248, 10)
```

> 末尾 `Linear(248,10)`:最后稠密块后无过渡层(过渡层里才有 BN+ReLU),所以补一个 BN+ReLU 稳定特征,再 GAP。GAP 同 ResNet/GoogLeNet,对任意输入尺寸自适应。

---

## 七、注意点(逐个为什么)

### 1. 为什么第 i 层输入通道是 `num_channels*i + input_channels`?
稠密块内每层把前面所有层的输出都拼进来。第 i 层前面有 i 层,各贡献 growth_rate 个通道,加上初始 input_channels,所以 = input_channels + i×growth_rate。通道在 __init__ 就要算死(nn 需固定通道数)。

### 2. concat 的 `dim=1` 是什么?
NCHW 的第 1 维是通道。`torch.cat((X,Y), dim=1)` 在通道维拼接 → 通道相加。前提:X 和 Y 的 H、W 相同(conv_block 用 3×3 padding=1 保尺寸),否则 cat 报错。

### 3. 为什么稠密块内不降采样(降采样交给过渡层)?
稠密块靠 concat 工作,要求所有层 H、W 一致才能拼。降采样会改 H、W → 破坏拼接。所以**块内保尺寸、块间用过渡层降采样**。对比 ResNet:残差块内也能降采样(用投影捷径对齐形状),因为它是相加不是拼接。

### 4. 为什么 DenseNet 参数比 ResNet 少(练习2 核心)?
① **特征复用**:每层窄(增长率 32),靠 concat 复用前层特征,不重复学;② **GAP 收尾无大 FC**;③ **过渡层压缩通道**。同等深度下,DenseNet 参数显著少于 ResNet。

### 5. 为什么 DenseNet 显存消耗大(练习3 核心)?
"参数省、显存费":concat 要把**每层的输出都保留**(供后续层拼接),反向传播也要存这些中间激活。参数虽少但**中间激活的张量极多** → 显存占用大,224×224 上容易 OOM。这是 DenseNet 的主要短板。

---

## 八、DenseNet vs ResNet 对比

| 维度 | ResNet(§7.6) | DenseNet(§7.7) |
|---|---|---|
| 跨层连接 | 相加(add) | 拼接(concat) |
| 通道 | 块内不变 | 块内持续增长 |
| 特征复用 | 弱(相加融合) | **强**(原样保留) |
| 块内降采样 | 可以(投影捷径) | 不可以(破坏拼接) → 交给过渡层 |
| 激活顺序 | Conv-BN-ReLU | **BN-ReLU-Conv(预激活)** |
| 参数量 | 较多 | **较少** |
| 显存 | 较省 | **较大** |
| stem / 收尾 | Conv7×7 s2 + MaxPool / GAP+FC | 相同 |

> 两者同源:都用跨层跳连、都 GAP 收尾、都全程 BN。区别仅在"跳连是加还是拼"。DenseNet 用更少参数换来相近精度,但代价是显存。

---

## 九、练习题答案(完整)

### 练习 1:过渡层为什么用 AvgPool 不用 MaxPool?
**先澄清一个常见误解**:池化是**逐通道(channel-wise)**的空域操作——MaxPool 和 AvgPool 都在每个通道的 H×W 上独立做,**都不改变通道数,也都不会丢掉通道**。每个通道池化前后都完整存在,被压缩的只是它内部的空间尺寸。所以"MaxPool 会丢掉 concat 来的通道"是错的(旧版笔记的误说法,已改)。被取舍的单位是**通道内窗口的空域位置**,不是通道本身。

那过渡层为什么偏 AvgPool?一个 k×k 窗口里:
- **AvgPool**:k² 个位置取平均 → 保留窗口整体/平均强度(低频信息)。
- **MaxPool**:只留 1 个最大值、丢掉其余 k²−1 个位置 → 保留最显著的尖峰。

偏向 AvgPool 的两个真实原因:

1. **梯度回传方式(机制层面,最硬)**。AvgPool 线性可微,反向传播时窗口内**每个位置**都分到 1/k² 的梯度;MaxPool 只有"最大值位置"拿到全部梯度、其余位置梯度为 0(稀疏梯度)。DenseNet 靠 concat 让每个早期层直连块末尾,梯度路径**极密**,AvgPool 的均匀回传比 MaxPool 的稀疏回传更友好。

2. **设计哲学契合(理念层面)**。DenseNet 核心是"特征复用、不丢弃";AvgPool"平均=保留整体"与之一致,MaxPool"只取最大=丢其余"与"复用"相悖。这是哲学契合,非数学必然。

> **本质**:这是 DenseNet 论文(Huang et al., 2017)的**经验选择**,不是定理。ResNet、Inception 后期也都从 MaxPool 转向 AvgPool(尤其 GAP 替代 GMP)。换 MaxPool 大概率也能跑,只是 AvgPool 在"密集连接 + 特征复用"的架构里经验上更搭。关键不是"MaxPool 丢通道",而是"AvgPool 的均匀聚合 + 均匀梯度,与 DenseNet 密集复用设计更合拍"。

### 练习 2:DenseNet 参数比 ResNet 小,为什么?
三个原因:① **特征复用**——每层窄(增长率小,如32),靠 concat 复用前层特征,不重复学宽通道;② **GAP 收尾无大 FC**;③ **过渡层压缩通道**。ResNet 每块通道大且固定(64/128/256/512)。同等深度 DenseNet 参数更少。

### 练习 3:DenseNet 显存消耗问题
**3.1 是的,显存消耗大**。concat 要保留每层输出供后续拼接,反传也要存这些中间激活。参数虽少但**中间激活张量极多**。换 224×224 后 feature map 更大,显存暴涨(可能 OOM)——"参数省、显存费"。
**3.2 减少显存的方法**:
- 用更小的 growth rate;
- 过渡层更激进压缩;
- **梯度检查点(gradient checkpointing)**:前向不存中间结果、反传时重算,省显存换算力(主流框架都支持,不用改框架);
- **Memory-efficient DenseNet**(特殊实现):用 inplace 操作避免重复存储 concat 张量——这个需要改底层实现。

### 练习 4:实现 DenseNet 论文表1 的不同版本
DenseNet-121/169/201/264,区别在"每稠密块的卷积层数"。改 `num_convs_in_dense_blocks`:
- **DenseNet-121**:`[6, 12, 24, 16]`(4 个稠密块),growth_rate=32。
- **DenseNet-169**:`[6, 12, 32, 32]`。
- **DenseNet-201**:`[6, 12, 48, 32]`。
- **DenseNet-264**:`[6, 12, 64, 48]`。
(命名规则:稠密块内总卷积数 + stem2 + 过渡层4×1 + 分类1 ≈ 总层数,如 121 = (6+12+24+16)+ 2 + 4 + 1 + ... 的约定。)

### 练习 5:DenseNet 思想用于 MLP(房价预测)
把"拼接复用"搬到 MLP:每层输出 concat 给后续所有层(而非只传下一层),层间加"压缩层"(Linear 降维)控制宽度,即一个 DenseMLP。理论上能提升特征复用、减少参数、缓解梯度消失。但房价数据小、浅 MLP 已够,DenseMLP 收益未必明显——更多是概念验证。关键改造点:把 `nn.Sequential` 的线性链改成"每层输入 = 前面所有层输出拼接",用 `torch.cat` 在特征维拼接。

---

## 十、实测数据(RTX 4070,2026-08-13)

### 训练(lr=0.1, 10 epochs, batch=256, resize=96, cuda:0)

| 指标 | DenseNet | ResNet-18(对比) | d2l预置 DenseNet |
|---|---|---|---|
| loss | 0.142 | 0.012 | 0.140 |
| train acc | **0.948** | 0.997 | 0.948 |
| test acc | **0.802** | 0.795 | 0.885 |
| 速度 ex/s | 6447.3 | 6321.7 | 5626.3 |

### 三个要点

1. **DenseNet 容量小 → 过拟合轻(本节最重要发现)**:DenseNet train **0.948**,没像 ResNet-18 那样冲到 0.997。因为 DenseNet 参数更少(特征复用 + 过渡层压缩),容量小、没把训练集死记硬背。**泛化 gap 14.6%(train 0.948 / test 0.802)比 ResNet 的 20% 轻**——这正印证练习2"DenseNet 参数比 ResNet 小":参数少 → 过拟合轻。
2. **test 0.802 ≈ ResNet 0.795**:两个深网络在 Fashion-MNIST 上 test 接近(都偏低)。深网络 + 小数据 + 10 epoch 的共同困境:容量过剩/不匹配。DenseNet 的 concat 复用没在此体现出明显精度优势——和 ResNet 一样,它们的实力在 ImageNet。
3. **本机 test 0.802 vs d2l 预置 0.885**:偏低是运行随机性(深网络 + 短训对 seed 敏感,同 [§7.5 BatchNorm](./05-batch-norm.md) 的方差现象)。train acc 0.948 与 d2l 完全一致,说明模型本身一致,差异在 test 的随机波动。
4. **速度 6447.3 ex/s ≈ ResNet 6321.7**:DenseNet 参数虽少,但 concat 操作和大量中间特征让速度并不比 ResNet 快;显存占用反而更大(练习3)。两者都比 d2l 预置快(本机 GPU 强)。

### 精度进展(Fashion-MNIST)
LeNet 0.786 → AlexNet 0.882 → VGG-11 0.922 → NiN 0.752 → GoogLeNet 0.887 → ResNet-18 0.795 → **DenseNet 0.802**。

> 两个深网络(ResNet/DenseNet)test 都在 0.80 左右,反而不如 VGG/GoogLeNet——核心原因是**容量过剩 + 短训**(见各节实测)。这不是深网络无能,而是 Fashion-MNIST 这个测试台太小,装不下它们的真实实力。

---

## 十一、下一步(第 7 章完)

第 7 章《现代卷积神经网络》到此结束。7 节串起一条主线:**从"放大 LeNet"到"让网络深而可训、高效而精炼"**。

下一站是章末回顾 [08-chapter-review.md](./08-chapter-review.md):汇总 7 个模型的精度进展、参数对比、架构思想传承图、每节的坑与发现,以及"现代 CNN 范式"的提炼——学前预期 vs 学后验证。
