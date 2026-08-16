# 单发多框检测 SSD:`ssd.ipynb`

> 对应 notebook:`pytorch/13-chapter_computer-vision/07-ssd.ipynb`
> 本文是框架笔记。代码注释已写进 notebook 各 cell;这里讲"SSD 怎么把前 4 节(边界框/锚框/多尺度/数据集)拼成一个完整可训练检测器、模型架构自底向上怎么搭、双损失(交叉熵+L1)、训练与推理流程、smooth L1 与 focal loss 改进、实测"。**这是第 13 章目标检测的高潮**——前面所有机制在此落地。

---

## 一、定位:SSD = 前 4 节的集大成

SSD(Single Shot MultiBox Detector,单发多框检测)把前面学的全部串起来:

| 复用自 | 在 SSD 里的作用 |
|---|---|
| §13.3 边界框 | 表示/解码预测框 |
| §13.4 锚框(`multibox_prior`/`multibox_target`/`multibox_detection`) | 生成锚框、分配训练标签、推理解码+NMS |
| §13.5 多尺度 | 不同层生成不同大小锚框 + **卷积预测头** |
| §13.6 香蕉数据 | 训练数据 |

"**单发(single shot)**":一次前向传播同时输出所有尺度的类别 + 偏移预测(不像 R-CNN 要先提候选区域,见 §13.8)→ 快。

---

## 二、模型架构(自底向上搭)

### 1. 预测头:两个 $3\times3$ 卷积(§13.5 卷积预测头的实现)

```python
cls_predictor(num_inputs, num_anchors, num_classes):   # 类别预测
    Conv2d(num_inputs, num_anchors*(num_classes+1), 3, padding=1)
bbox_predictor(num_inputs, num_anchors):               # 偏移预测
    Conv2d(num_inputs, num_anchors*4, 3, padding=1)
```

- 输出通道 = 每位置 $a$ 个锚框 × 每框预测数(类别 $q+1$ 或偏移 4);
- `padding=1` 保持 $h/w$ → 输出空间位置与锚框中心**一一对应**。

### 2. 多尺度预测拼接 `concat_preds`

不同尺度特征图形状不同(Y1: `55×20×20`、Y2: `33×10×10`),没法直接 cat。
`flatten_pred` 先 `permute` 把通道维挪到最后(让同中心的锚框预测挨在一起),再 flatten 成 `(batch, h×w×通道)`,最后 `cat(dim=1)` 拼成统一二维张量算 loss。

### 3. 减半块 `down_sample_blk`(VGG 风格)

```
2×(Conv3×3 → BN → ReLU) → MaxPool2×2(stride=2)
```

高宽减半、通道可变、感受野扩大(每块输出单元感受野 $6\times6$)。这是基础网络的积木。

> **答疑:输出单元的感受野为什么是 $6\times6$?**(教材式 $1\times2+(3-1)+(3-1)=6$ 的来历)
>
> 🖼 可视化版:[07-ssd-receptive-field.html](07-ssd-receptive-field.html)(同目录,浏览器打开):四步回追动画 + 步幅作用的点击演示 + autograd 验证代码。
>
> 感受野递推(从输入往输出数):记 $r$ 为感受野边长,$j$ 为跳距(相邻输出单元在输入上的间距 = 已过各层步幅的累乘)。每穿过一个核大小 $k$、步幅 $s$ 的层:
>
> $$r \leftarrow r + (k-1)\cdot j,\qquad j \leftarrow j \cdot s$$
>
> | 层 | $k$ | $s$ | 感受野 $r$ | 跳距 $j$ |
> |---|---|---|---|---|
> | 块输入 | — | — | 1 | 1 |
> | Conv $3\times3$ | 3 | 1 | $1+2\times1=3$ | 1 |
> | Conv $3\times3$ | 3 | 1 | $3+2\times1=5$ | 1 |
> | MaxPool $2\times2$ | 2 | 2 | $5+1\times1=6$ | 2 |
>
> 教材的 $1\times2+(3-1)+(3-1)$ 是同一件事的**回推**口径:从输出端往输入端走,池化窗口先占 2,每穿回一个 $3\times3$ 卷积再各加 $(3-1)=2$,即 $2+2+2=6$。
>
> **几何直观(错位窗的并集)**:池化把 conv2 输出上相邻 $2\times2$ 个单元合成 1 个。conv2 输出的相邻单元各看 conv1 输出的 $3\times3$,错位 1 像素的两个 $3\times3$ 并成 $4\times4$;这 $4\times4$ 里的相邻单元又各看块输入的 $3\times3$,并成 $6\times6$。规律:**错位 1 像素的两个 $k\times k$ 窗,并集边长是 $k+1$**。
>
> **注意点**
> - 池化的**步幅 2 不贡献当前这步的感受野增长**(增长只由核 2 与之前的跳距 1 决定,加的是 $1\times1=1$);它的作用是把跳距翻倍,留给后续层加倍扩感受野。所以减半块越叠,视野膨胀越快(两块串联是 $16$ 而非 $6+6=12$):
>
> | 串联到 | 块内感受野变化 | 出块跳距 |
> |---|---|---|
> | 块 1 | 1→3→5→6 | 1→2 |
> | 块 2 | 6→10→14→16 | 2→4 |
> | 块 3 | 16→24→32→36 | 4→8 |
> | 块 4 | 36→52→68→76 | 8→16 |
>
> - $6\times6$ 是理论感受野;有效感受野更小且呈中心重、边缘轻的高斯状衰减(越靠边缘的输入像素贡献越被稀释)。

**动手验证(autograd,实测输出 `8 13 8 13`)**——只反传块输出的一个单元,输入上梯度非零的位置就是它的感受野:

```python
import torch, torch.nn as nn

blk = nn.Sequential(
    nn.Conv2d(1, 1, kernel_size=3, padding=1), nn.ReLU(),
    nn.Conv2d(1, 1, kernel_size=3, padding=1), nn.ReLU(),
    nn.AvgPool2d(kernel_size=2, stride=2))   # 用 Avg 而非 Max:让梯度流过窗口里每个格

for m in blk:                               # 权重全设 1,避免随机权重+ReLU 掐死梯度
    if isinstance(m, nn.Conv2d):
        nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

x = torch.ones(1, 1, 20, 20, requires_grad=True)
blk(x)[0, 0, 5, 5].backward()               # 只反传块输出 (5,5) 这一个单元
rows, cols = x.grad[0, 0].nonzero(as_tuple=True)
print(int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max()))
# 8 13 8 13 → 行、列各跨 8..13,恰好 6×6
```

两个细节:①**MaxPool 反传只回给每个 2×2 窗的胜者**,梯度图会缺格,故换核/步幅相同的 AvgPool(感受野不变);②p=1 的卷积窗以输出单元为中心(第 r 行 ← 输入 r−1..r+1 行),每层整体平移 −1,严格公式是行 $2i-2..2i+3$——可视化页里"行 2..7"是省略平移的画图口径,窗口边长 6 与口径无关。

### 4. 基础网络 `base_net`

3 个减半块串联,通道 `3→16→32→64`。256×256 输入 → **32×32** 特征图($256/2^3$)。这是第 0 个多尺度块(最高分辨率、最小目标)。

### 5. 五个多尺度块 `get_blk(i)`

| i | 块 | 输出特征图 | 负责目标 |
|---|---|---|---|
| 0 | base_net | 32×32 | 最小 |
| 1 | down 64→128 | 16×16 | 小 |
| 2 | down 128→128 | 8×8 | 中 |
| 3 | down 128→128 | 4×4 | 大 |
| 4 | AdaptiveMaxPool2d(1,1) | 1×1 | 最大(全局) |

逐层下采样 → 特征图递减、感受野递增、配的锚框越大(§13.5 的多尺度设计)。

### 6. 单块前向 `blk_forward`

```python
Y = blk(X)
anchors = multibox_prior(Y, sizes, ratios)   # 在 Y 上生成锚框(§13.4)
cls_preds = cls_predictor(Y)                  # 预测类别
bbox_preds = bbox_predictor(Y)                # 预测偏移
return (Y, anchors, cls_preds, bbox_preds)
```

### 7. 锚框超参(关键工程点)

```python
sizes = [[0.2,0.272],[0.37,0.447],[0.54,0.619],[0.71,0.79],[0.88,0.961]]
ratios = [[1,2,0.5]] * 5
num_anchors = 2 + 3 - 1 = 4   # 每位置 4 个锚框
```

每层 2 个尺度 + 3 个宽高比 → $n+m-1=4$ 个锚框/位置(§13.4 公式)。
**尺度设计**:5 个"小尺度"在 [0.2, 0.88] 等差分布;每层的"大尺度"取**相邻两个小尺度的几何平均**(如 $\sqrt{0.2 \times 0.37}=0.272$)——保证相邻层尺度平滑过渡,覆盖连续。

### 8. 完整模型 `TinySSD`

5 个块各带 `blk_i / cls_i / bbox_i`(用 `setattr` 动态注册)。前向把 5 块串联(上一块输出 Y 喂下一块),收集所有锚框和预测,最后 `concat` 成:

```
anchors:  (1, 5444, 4)        # 全部锚框
cls_preds:(32, 5444, q+1)     # 每锚框类别 logits
bbox_preds:(32, 21776)        # 5444×4 偏移
```

**锚框总数 $=(32^2+16^2+8^2+4^2+1)\times4 = 5444$**。

> 🖼 结构图:[07-ssd-tinyssd-architecture.html](07-ssd-tinyssd-architecture.html)(同目录,浏览器打开):函数调用分工 → 五尺度×三轨道全景数据流(悬停任一尺度可整列对齐高亮)→ `blk_forward` 单块内部 → `flatten_pred` 的 permute 舞蹈 → 训练/推理输出去向。所有张量形状都是内核实测值,标注在图上。

---

## 三、训练

### 数据 + 优化器
- `load_data_bananas`(§13.6,香蕉,batch=32);
- `TinySSD(num_classes=1)`(香蕉 1 类);
- `SGD(lr=0.2, weight_decay=5e-4)`——较大 lr + 权重衰减。

### 双损失(核心)

```python
cls_loss  = CrossEntropyLoss   # 类别:交叉熵
bbox_loss = L1Loss             # 偏移:L1(绝对值),不用平方损失
```

- **类别损失**:把 `(batch,5444,q+1)` reshape 成 `(-1, q+1)` 对每个锚框算交叉熵;
- **偏移损失**:`bbox_preds * bbox_masks` 对 `bbox_labels * bbox_masks`——**mask 把负类/填充锚框的偏移清零**,使背景锚框不参与回归(它们没有 gt 偏移可学);
- 两项**等权相加**。

> 为什么偏移用 L1 不用平方?平方损失对大误差(异常框)梯度爆炸,L1 梯度恒为 ±1 更稳。改进见练习(smooth L1)。

### 评价指标
- **分类误差** = 1 - 分类正确率(`argmax` 在最后一维);
- **bbox MAE** = 偏移的平均绝对误差(乘 mask 只算正类锚框)。

### 训练循环
每个 batch:前向(生成锚框+预测)→ `multibox_target` 分配标签 → 算双损失 → 反传更新。20 epoch。

---

## 四、推理

```python
cls_probs = softmax(cls_preds, dim=2).permute(0,2,1)   # logits→概率
output = multibox_detection(cls_probs, bbox_preds, anchors)  # §13.4:解码+NMS
idx = [row[0] != -1]    # 丢掉背景/被抑制框
```

最后 `display` 只画**置信度 ≥ 0.9** 的框,坐标 ×(w,h) 从归一化还原成像素。

---

## 五、练习题答案

### 练习 1:改进损失函数——smooth L1 和 focal loss

**(a) 平滑 L1(Smooth L1)**:零点附近($|x|<1/\sigma^2$)用平方(更平滑、梯度趋于 0 不爆炸),远处仍是 L1:

$$f(x)=\begin{cases}(\sigma x)^2/2, & |x|<1/\sigma^2 \\ |x|-0.5/\sigma^2, & \text{otherwise}\end{cases}$$

$\sigma$ 越大越接近 L1;越小平滑区越大。**解决了 L1 在零点不可导 + 平方损失对异常值敏感**的两难,是 Faster R-CNN/SSD 实战默认的回归损失。

**(b) 焦点损失(Focal Loss)**:给交叉熵加权重 $(1-p_j)^\gamma$:

$$-\alpha(1-p_j)^\gamma \log p_j$$

$\gamma$ 增大 → **易分样本(高 $p_j$)的损失被压低**,训练聚焦在难分样本上。检测里**正负锚框极不均衡**(5444 个锚框里只有几个正类),普通交叉熵被大量易分背景主导,focal loss 是缓解类别不平衡的利器(RetinaNet)。

### 练习 2:其他改进方向

1. **目标比图小** → 推理时把输入图放大(高分辨率喂入),检测完再映射回原图坐标;
2. **负锚框过多** → 难例挖掘(hard negative mining):按置信度选最难的一批负样本参与训练,而非全用;或减小负锚框尺寸降密度;
3. **损失加权** → 给类别损失和偏移损失设不同超参(如偏移权重更大),平衡两个量纲不同的损失;
4. **评估指标** → 用 mAP(mean Average Precision,各类别 AP 的平均,AP 综合考虑 precision-recall),这是检测的标准指标(比单纯分类误差/MAE 全面)。论文用 Pascal VOC/COCO 的 mAP。

---

## 六、实测(RTX 4070 Ti SUPER,2026-08-14)

### 训练(TinySSD · 香蕉 · 1 类 · 20 epoch · SGD lr=0.2 wd=5e-4 · batch=32)

| 指标 | 本机(4070) | d2l 参考 |
|---|---|---|
| class err | **3.23e-03**(0.3%) | 3.22e-03 |
| bbox mae | **3.11e-03** | 3.16e-03 |
| 速度 | **10602 examples/sec**(cuda:0) | 3353 ex/s |

分类误差 0.3%(几乎全对)、框偏移 MAE 0.003(极小,框很准)。两者都略优于 d2l 参考,速度 **3 倍**(4070 Ti SUPER vs d2l 环境)。animator 曲线显示两指标随 epoch 平滑下降。

### 推理(banana.jpg)

NMS 后保留 24 个候选框,但**仅 1 个置信度 ≥ 0.9**:

| 类别 | 置信度 | 归一化框 [x1,y1,x2,y2] |
|---|---|---|
| 0(香蕉) | **0.918** | [0.453, 0.573, 0.653, 0.779] |

其余 23 个是低置信度(0.01~0.73)误检,被 0.9 阈值滤掉。模型**正确定位香蕉**(画面中下部),`display` 只画出这一个高置信度框。这正是 NMS + 阈值过滤的价值:5444 个锚框 → 少数候选 → 一个高质量检测。

### 模型构建自检

| 检查 | 结果 |
|---|---|
| cls_predictor 双尺度 Y1/Y2 | `(2,55,20,20)`/`(2,33,10,10)` ✓ |
| concat_preds | `(2, 25300)`(=22000+3300)✓ |
| down_sample_blk | `(2,10,10,10)` ✓ |
| base_net | `(2,64,32,32)` ✓ |
| TinySSD 锚框/cls/bbox | `(1,5444,4)`/`(32,5444,2)`/`(32,21776)` ✓ |
| smooth_l1 / focal_loss 图 | 渲染正常 ✓ |

本机全部跑通,无下载(香蕉数据 §13.6 已下)、无 GPU 问题(纯 cuda:0)。

---

## 七、SSD 全流程一句话总结

**训练**:图 → 5 个多尺度块 → 每块特征图上 `multibox_prior` 生成锚框 + 卷积预测头出类别/偏移 → `multibox_target` 用 gt 给锚框打标签(类别+偏移+mask)→ 交叉熵 + L1 双损失反传。

**推理**:同上前向 → softmax → `multibox_detection`(偏移解码 + NMS)→ 置信度阈值过滤 → 最终检测框。

这就是一个**端到端、单次前向、多尺度**的目标检测器。

---

## 八、下一步

目标检测主线(SSD)完成。下一节 [§13.8 R-CNN](./08-rcnn.md) 讲**两阶段检测**的另一条技术路线(先提候选区域再分类)——和 SSD 的单阶段形成对比,理解检测器的两大流派。之后转向**语义分割**(§13.9 起)。
