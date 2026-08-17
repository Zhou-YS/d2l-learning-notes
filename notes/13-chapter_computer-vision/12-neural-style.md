# 神经风格迁移:`neural-style.ipynb`

> 对应 notebook:`pytorch/13-chapter_computer-vision/12-neural-style.ipynb`
> 本文是框架笔记。本节做一件和前 12 节都不同的事:**不是分类、不是检测、不是分割,而是图像生成**。把一张内容图(雷尼尔山)的结构和一张风格图(秋日橡树画作)的画风融合成一张新图。最颠覆直觉的点——**这里用梯度下降优化的是"图像本身",网络权重是冻结的**。预训练 VGG-19 只当特征提取器,被迁移的是像素。

---

## 一、定位:优化图像,不优化网络

到目前为止,所有训练都是在**固定数据、优化网络权重**。神经风格迁移(Gatys et al. 2015)反过来:**固定网络、优化输入图像**。

- 内容图 `content_img`(rainier.jpg)+ 风格图 `style_img`(autumn-oak.jpg);
- 合成图 `synthesized` 从内容图**初始化**,作为可学习参数;
- 用一个在 ImageNet 上**预训练好、并冻结**的 VGG-19 抽取三张图的特征;
- 损失 = "合成图的内容特征 靠近 内容图" + "合成图风格的 Gram 矩阵 靠近 风格图" + "平滑项";
- 梯度下降**更新合成图像素**(VGG 不动),直到合成图既像内容图的结构、又有风格图的画风。

这是 **CNN 特征表示的一个非分类应用**:同一套特征,既能识别物体,也能定义"什么是内容""什么是风格"。

---

## 二、预处理:ImageNet 归一化

用预训练 VGG-19,输入分布必须对齐它训练时的 ImageNet 分布(和 §13.2 微调、§13.9 FCN 同理):

```python
rgb_mean = torch.tensor([0.485, 0.456, 0.406])   # ImageNet 三通道均值
rgb_std  = torch.tensor([0.229, 0.224, 0.225])   # ImageNet 三通道方差
```

- `preprocess(img)`:Resize → ToTensor(自动 /255 到 [0,1])→ Normalize((x−μ)/σ)→ unsqueeze(0) 加 batch 维;
- `postprocess(img)`:反归一化 x·σ+μ → clamp[0,1](裁掉越界值)→ ToPILImage,把张量变回可显示的图。

> 预训练网络的输入归一化**不是可选项**——不归一化,特征分布就错位,迁移出来的结果会发暗/发灰。

---

## 三、VGG-19 与层选择

### 为什么要 VGG-19?

风格迁移偏爱 VGG:它结构简单(纯堆叠 3×3 卷积 + 池化)、层数深、特征层次清晰,是 Gatys 原论文用、也成了后续事实标准的骨干。

```python
# torchvision ≥0.13 用 weights= 取代已废弃的 pretrained=True;IMAGENET1K_V1 就是当年 pretrained=True 那套权重
pretrained_net = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1)
```

### 选哪几层?——浅层抓纹理,深层抓结构

VGG-19 的 `features` 是一个长 `Sequential`(共 ~47 层),由 5 个卷积块组成,每块末尾一个 MaxPool 下采样。教材挑了两组层:

```python
style_layers, content_layers = [0, 5, 10, 19, 28], [25]
```

| 层索引 | 是什么 | 通道数 | 作用 |
|---|---|---|---|
| 0 | 第 1 块第 1 个卷积 | 64 | 最浅,**笔触/颜色块** |
| 5 | 第 2 块第 1 个卷积 | 128 | 细纹理 |
| 10 | 第 3 块第 1 个卷积 | 256 | 中尺度图案 |
| 19 | 第 4 块第 1 个卷积 | 512 | 大尺度图案 |
| 28 | 第 5 块第 1 个卷积 | 512 | 最深的风格层 |
| **25** | 第 4 块**最后**一个卷积 | 512 | **内容层**(物体结构) |

- **风格层取每块第 1 个卷积**(浅)→ 捕捉**纹理、笔触、色彩统计**;用 5 层覆盖从粗到细的所有尺度。
- **内容层只取 1 层(第 4 块末层卷积)**(深)→ 捕捉**物体的大致结构和布局**,丢弃浅层的精确像素(允许内容在像素层面被"重绘"成画风)。

### 砍掉用不到的层

```python
net = nn.Sequential(*[pretrained_net.features[i] for i in range(max(content_layers + style_layers) + 1)])
```

最深要用到第 28 层,所以只保留 `features[0:29]`,后面的全砍掉(省计算)。

---

## 四、特征抽取:`extract_features`

```python
def extract_features(X, content_layers, style_layers):
    contents, styles = [], []
    for i in range(len(net)):
        X = net[i](X)                       # 逐层前向
        if i in style_layers:  styles.append(X)
        if i in content_layers: contents.append(X)
    return contents, styles
```

走一遍 `net`,到指定的风格层就把输出塞进 `styles`、到内容层塞进 `contents`。一张图前向一次,同时拿到 5 个风格特征图 + 1 个内容特征图。

`get_contents` / `get_styles`:对内容图、风格图各前向一次,**把目标特征(和风格的 Gram 矩阵)预先算好固定**——它们是优化的"靶子",全程不变。

---

## 五、Gram 矩阵:风格用什么表示(核心)

内容好办:直接比两张特征图。**风格难办**——风格是"纹理/色彩/笔触",它**不该依赖物体在画面里的位置**(同一片秋叶红,画在左上和右下都是"秋叶红")。直接比特征图会把空间位置也固定死,风格就没法迁移了。

**Gram 矩阵**丢掉空间结构、只保留**通道间的统计相关性**:

```python
def gram(X):
    num_channels, n = X.shape[1], X.numel() // X.shape[1]
    X = X.reshape((num_channels, n))        # (c, h, w) → (c, h·w):每通道拉成一行
    return torch.matmul(X, X.T) / (num_channels * n)   # (c,c) 通道两两内积
```

把每张特征图(c 个通道、每个是 h×w)重排成 (c, h·w),再做 $X X^{\top}$——得到 c×c 的矩阵:

$$G = \frac{1}{c \cdot n}\, X X^{\top}, \quad X \in \mathbb{R}^{c \times n}$$

- $G_{ij}$ = 第 i 和第 j 个通道**同时激活的程度**(相关性),与像素在哪个位置无关;
- 这正是"画风"的统计本质:哪些颜色/纹理常一起出现、笔触粗细、色块分布;
- 除以 $c \cdot n$ 是归一化,让大小不同的特征图损失量级一致。

两图的 Gram 矩阵接近 = 两图的**风格统计**接近,无论画的是什么内容。

---

## 六、三个损失 + 权重(注意一个 Python 坑)

### 1. 内容损失:特征 MSE

```python
def content_loss(Y_hat, Y):
    return torch.square(Y_hat - Y.detach()).mean()
```

合成图的内容特征 $Y_{hat}$ 靠近内容图的特征 $Y$。`Y.detach()` 把目标从计算图里摘出来——**目标固定,只让合成图动**。

### 2. 风格损失:Gram 矩阵 MSE

```python
def style_loss(Y_hat, gram_Y):
    return torch.square(gram(Y_hat) - gram_Y.detach()).mean()
```

合成图的 Gram 矩阵 $G(Y_{hat})$ 靠近风格图的 Gram 矩阵 $G(Y)$(同样 detach 固定目标)。对 5 个风格层各算一次。

### 3. 全变分损失(TV):平滑去噪

```python
def tv_loss(Y_hat):
    return 0.5 * ((Y_hat[:, :, 1:, :] - Y_hat[:, :, :-1, :]).abs().mean() +     # 垂直相邻像素差
                  (Y_hat[:, :, :, 1:] - Y_hat[:, :, :, :-1]).abs().mean())      # 水平相邻像素差
```

相邻像素差异越小越平滑。加这一项是为了**抑制优化产生的噪点/高频抖动**,让合成图更干净。这是 d2l 在 Gatys 原文基础上加的工程项。

### 权重与 `compute_loss` 的 Python 坑

```python
content_weight, style_weight, tv_weight = 1, 1e3, 10
...
def compute_loss(features):
    contents_l, styles_l, tv_l = features
    tv_l = tv_l * tv_weight
    contents_l = [cl * content_weight for cl in contents_l]
    styles_l   = [sl * style_weight   for sl in styles_l]
    l = sum(10 * styles_l + contents_l + [tv_l])   # ← 看 10 * styles_l
    return ...
```

**关键细节**:`10 * styles_l` 这里 `styles_l` 是 **list**,`10 * list` 是 **Python 列表重复**(把列表复制 10 份再拼接),不是逐元素乘 10!

`sum([... 10份styles_l ... + contents_l + [tv_l]])` = 10 份 styles_l 的元素之和 + contents_l 之和 + tv_l。因为 styles_l 里每个元素已经乘过 `style_weight=1e3`,再被"重复 10 份求和"等价于**风格总损失再 ×10**。

所以**有效风格权重 = 1e3 × 10 = 1e4**,远大于内容(1)和 TV(10)。这是故意的——风格是"软"目标(Gram 是统计量,容易匹配但需要强推力),要用大权重把它压上去。但写成 `10 * list` 这种隐晦的列表重复,容易让人误以为是逐元素缩放,**读代码时务必当心**。

---

## 七、把图像变成可优化参数

```python
class SynthesizedImage(nn.Module):
    def __init__(self, img_shape, **kwargs):
        super().__init__(**kwargs)
        self.weight = nn.Parameter(torch.rand(*img_shape))   # 图像本身 = 可学习参数
    def forward(self):
        return self.weight
```

把合成图包成一个 `nn.Module`,像素存成 `nn.Parameter`——这样优化器就能对它求梯度、做更新。`forward` 直接返回权重(不经过任何网络,网络在外部调用)。

```python
def get_inits(X, device, lr, styles_Y):
    gen_img = SynthesizedImage(X.shape, device=device)
    gen_img.weight.data.copy_(X)                 # 关键:用内容图初始化(而非随机)
    trainer = torch.optim.Adam(gen_img.parameters(), lr=lr)
    styles_Y_gram = [gram(Y) for Y in styles_Y]  # 风格的 Gram 目标预算一次
    return gen_img(), styles_Y_gram, trainer
```

- **用内容图初始化**(不是随机噪声):给优化一个好起点——内容结构已经对了,只需把风格"画"上去。从随机噪声起步也能收敛,但要更多 epoch。
- Adam 优化器作用在 `gen_img.parameters()`(即图像像素)上——**VGG 不在 optimizer 里,全程冻结**。

> **答疑:合成图像是"这个网络的权重"吗?VGG 不是冻结了吗?** 不是。合成图是被包成 `nn.Parameter` 的**像素张量**,不属于 VGG——它是整个场景里**唯一被优化的量**。梯度链条:每步 `loss.backward()` 穿过冻结的 VGG 一路反传,但梯度只落在 `requires_grad=True` 的**叶子**上——唯一的叶子就是合成图;`trainer.step()` 更新的是像素值,VGG 一根毛都没动。
>
> **为什么必须冻结**:若 VGG 也可训,会找到作弊解——**扭曲自己的特征空间**,让随便一张图都"看起来匹配"(损失降了,迁移没发生)。冻结 = 把评分标准钉死,逼着所有改进发生在图像上。类比:VGG 是不动摇的考官,合成图是反复涂改的答卷。
>
> **注意点**:①每换一对(内容图, 风格图)都要**从头重新优化**,没有可复用的产物——与 §13.2 微调(学到的权重可反复用)正好相反;②优化的是**标准化后的像素**,所以最后要 `postprocess` 反归一化才能看。

---

## 八、训练循环:优化图像 500 轮

```python
def train(X, contents_Y, styles_Y, device, lr, num_epochs, lr_decay_epoch):
    ...
    output, styles_Y_gram, trainer = get_inits(X, device, lr, styles_Y)
    scheduler = StepLR(trainer, lr_decay_epoch, 0.8)    # 每 50 轮 ×0.8
    animator = d2l.Animator(...)
    for epoch in range(num_epochs):
        trainer.zero_grad()
        contents_Y_hat, styles_Y_hat = extract_features(output, content_layers, style_layers)
        contents_l, styles_l, tv_l = compute_loss(...) # 三个损失
        l = ...                                         # 加权求和
        l.backward()                                    # 梯度流回"图像"
        trainer.step()                                  # 更新的是图像像素,不是 VGG!
        scheduler.step()
        ...animator 画 loss 曲线 + 合成图...
    return output
```

- 500 epoch,lr=0.3,每 50 轮 ×0.8 衰减;
- 每个 epoch:**前向抽特征 → 算三损失 → backward → trainer.step 更新图像**(VGG 始终 `requires_grad=False` 等价的冻结态,只当函数用);
- Animator 左边画三条 loss 曲线、右边实时画合成图,能直观看到风格一点点"染"上去。

> 因为只优化一张图(没有 DataLoader、没有 batch 流水线),500 轮在单卡上 ~2 分钟就跑完,和前面按数据集训练的速度完全不同。

> **答疑:这个设计是不是全靠设计者的直觉?** 基本是——而且这是深度学习研究的常态。直觉清单:内容/风格层怎么选、为什么偏偏是 Gram 矩阵(**至今没有完整理论解释**)、三个损失的权重配比、TV 项、初始化方式,全是"直觉 + 试出来的"。
>
> 但"直觉"不等于"瞎猜":整个设计只压在**一个可检验的假设**上——"VGG 特征距离 ≈ 人眼感知相似"。内容/风格的分离是**实验发现**(从不同层特征重建图像,看重建出了什么),不是公理;Gatys 也是先做纹理合成(只用 Gram 统计量),再把"纹理合成 + 保住内容"拼成风格迁移。工作方式是:**直觉提出假设,小实验筛选,结果说话**——我们看到的是幸存者,别的层组合/统计量的"尸体"躺在论文附录和后续工作里。
>
> 这是深度学习的普遍模式:ResNet 跳连("恒等映射总不会更差")、注意力 softmax 加权("该有个可微的检索")同为直觉提案 + 消融验证;理论常在直觉成功之后才追上来,或永远追不上。评价标准不是"能否从公理推导",而是"是否可复现地工作、是否揭示了什么"——本节论文的著名之处恰在于揭示了 CNN 的一个性质(深层特征=内容、特征相关统计=风格)。
>
> **后续工程化**:①Johnson 2016 快速风格迁移——训一个**生成网络**专门做内容图→风格图映射,把"逐图优化"变回正常训练(本节的优化反过来成了那个网络的损失函数);②AdaIN(2017)——发现匹配特征的**均值/方差**能近似替代 Gram,且支持任意风格一次前向。直觉设计若好用,会被更简单的方案迭代掉;迭代不掉的沉淀为经验规律。
>
> **学习启示**:读这种节要带走的不是损失公式,而是**设计者的直觉链**——"相信特征里编码了什么 → 把相信翻译成可优化的损失 → 用小实验便宜地验证"。自己积累的"深层=语义、浅层=纹理、感受野怎么长"这些直觉,就是将来做同样设计决策的原料。

---

## 九、练习题答案

### 练习 1:选择不同的内容和风格层,输出如何变化?

- **风格层往浅处取**(只留 [0,5]):纹理更**细密**(笔触、小色块),但大色块/整体色调不够;
- **风格层往深处取**(只留 [19,28]):出现**大尺度色块、粗犷笔法**,但细节纹理少;
- **内容层取更浅**:结构几乎"焊死"(像素都要和内容图对齐),风格难融入,结果像"给原图加滤镜"而非重绘;
- **内容层取更深或多个**:对结构约束更宽松,允许更大变形,风格更自由但可能跑偏认不出内容。
- 经验:**风格要多层(多尺度)、内容要单层且够深**——这就是教材选 5 个浅风格层 + 1 个深内容层的道理。

### 练习 2:调整损失权重的影响?

- `content_weight` ↑:更像原图,风格淡(极端时就是内容图本身);
- `style_weight` ↑:画风更强、更浓郁,但内容结构可能扭曲到认不出;
- `tv_weight` ↑:更平滑干净(少噪点),但过头会发糊、丢细节;↓ 则噪点多、边缘抖。
- 调参本质是在"像内容 / 有风格 / 够干净"三角里找平衡。本节有效风格权重 1e4 是经验上对这幅画较甜的点。

### 练习 3:换成其他内容图 / 风格图?

可以任意组合。效果好坏取决于:
- **内容图**要有**丰富的结构和层次**(山景、建筑、人像),太平坦(纯色墙)的风格无处附着;
- **风格图**要有**鲜明、统计上稳定的纹理**(梵高星夜的旋涡、点彩派的色点),太"实"的照片(也是风景照)风格统计不够独特、迁移后变化不明显。
- 内容与风格的**色彩/明度差异大**时对比更惊艳;两者相近时效果可能不明显。

### 练习 4:文本的风格迁移?

思路完全可迁移——把"图像"换成"文本嵌入序列":
- 用预训练语言模型(如 BERT)抽 token 的上下文嵌入(类比 VGG 抽特征);
- "内容损失"=嵌入 MSE(保语义);
- "风格损失"=token 嵌入序列的某种**相关性矩阵**(类比 Gram,捕获词与词共现/句式节奏等"风格统计");
- 优化输入句子的嵌入或用解码器生成新句。
- 难点:文本是离散的,不能像像素那样直接梯度下降——通常要配合 Gumbel-softmax、或用连续嵌入 + 事后解码(Hu et al. 2020 等有 surveyed)。思想同源,实现上离散性是主要障碍。

---

## 十、实测(RTX 4070 Ti SUPER · Win11,2026-08-13)

### 训练(神经风格迁移 · VGG-19 冻结 · 单图优化 · 500 epoch · Adam lr=0.3 · StepLR×0.8/50)

| 指标 | 本机(4070) |
|---|---|
| 训练时长 | **~2 分钟**(500 epoch,单图优化无 DataLoader) |
| 最终 content loss(×1) | **0.771** |
| 最终 style loss(×1e3,5 层和) | **0.0377** |
| 最终 TV loss(×10) | **1.172** |
| 总损失 total | **2.321** |
| `output.shape` | **(1, 3, 300, 450)** ✓ |

**损失解读**:
- style loss 0.0377 是"每层原始 Gram MSE ×1e3 的 5 层之和",倒推原始 Gram MSE 极小(~1e-5 量级)——**Gram 矩阵几乎完全匹配**,风格统计已充分迁移;
- 在总损失 2.321 里,各项贡献:TV 1.172(50%)> content 0.771(33%)> style 0.377(16%,即 0.0377×10)。TV 占比最高是因为它的绝对量级大(像素差的均值),不代表它主导了视觉效果——**风格权重的相对推力(1e4)才是让画风显现的关键**。

**视觉结果**(三联对照:内容 rainier | 合成 | 风格 autumn-oak):
- **内容保留**:群山层次、前景针叶林轮廓、山谷雾气、远处小镇布局都清晰可辨;
- **风格迁移**:自然绿蓝色调被换成**秋日暖色**(橙红黄为主),天空变**粉紫**,整体呈**厚涂笔触/色块**质感(impasto),有明显的油画笔法而非照片平滑;
- 无明显棋盘格/撕裂伪影,TV 项起了平滑作用。与 d2l 教材的参考结果一致。

### 工程点

| 检查 | 结果 |
|---|---|
| torchvision API 现代化 | `pretrained=True` → `weights=VGG19_Weights.IMAGENET1K_V1`,0.28.0 无警告 ✓ |
| VGG-19 权重(574MB) | 提前 curl 到 `~/.cache/torch/hub/checkpoints/`,checksum `dcbb9e9d` = IMAGENET1K_V1 ✓ |
| `num_workers` | 不适用(单图优化,无 DataLoader) |
| 优化对象 | 仅 `gen_img.weight`(图像),VGG-19 全程冻结 ✓ |

---

## 十一、下一步

§13.12 用预训练 CNN 做**图像生成**(优化图像本身)完成——这是特征表示的又一类应用(Gram 矩阵 + 内容/风格双损失)。下一节 [§13.13 Kaggle 图像分类(CIFAR-10)](./13-kaggle-cifar10.md)回到**数据驱动**的范式:用完整的 Kaggle 竞赛流程(数据组织、数据增强、调优)在 CIFAR-10 上训练一个**更深的分类网络**,是前面微调(§13.2)和从零训练的综合实战。
