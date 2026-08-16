# 实战 Kaggle:狗的品种识别:`kaggle-dog.ipynb`

> 对应 notebook:`pytorch/13-chapter_computer-vision/14-kaggle-dog.ipynb`
> 本文是框架笔记。第 13 章最后一节,流程与 §13.13 完全同构(整理数据 → 增广 → 两阶段训练 → 提交),但换了一个**更难的任务**(120 类细粒度分类、大图)和**另一套迁移策略**:**冻结** ImageNet 预训练 ResNet-34 当特征提取器,只训一个小输出网络——与 §13.2 微调(整网重训)、§13.13(从零训练)构成三种策略的完整对照。本节有训练(tiny 10 epoch ×2)。

---

## 一、定位:三种"用预训练模型"的策略对照

| | §13.13 CIFAR-10 | §13.2 热狗微调 | **本节 狗品种** |
|---|---|---|---|
| 骨干 | ResNet-18 **从零训练** | ResNet-18 **全部参数重训**(微调) | ResNet-34 **冻结**,只训输出头 |
| 数据与 ImageNet 关系 | 无关(32×32 小图) | 二分类,数据少 | **ImageNet 子集**(120 个犬种都是 ImageNet 类!) |
| Normalize 统计量 | CIFAR-10 自己的 | ImageNet 的 | ImageNet 的 |
| 训练开销 | 全网 | 全网(小 lr) | **只有小 MLP**,省时省显存 |
| 适合场景 | 目标域与 ImageNet 差异大 | 数据量中等,想榨精度 | 骨干特征已足够好/算力有限 |

关键洞察:**这个比赛的数据就是 ImageNet 的子集**——ImageNet 预训练的 ResNet-34 本来就"认识"这 120 种狗,它的特征对这个任务近乎完美适配。所以可以放心冻结,只训分类头。

---

## 二、数据与增广:同构 §13.13,两处不同

### 数据

train 10222 / test 10357 张 JPEG,**尺寸不一**(ImageNet 子集的真实形态,不像 CIFAR 整齐的 32×32),120 类。整理代码**原样复用** §13.13 的 `read_csv_labels` / `reorg_train_valid` / `reorg_test`——上一节把流程函数化的回报。

### 增广:更大更野

```python
train: RandomResizedCrop(224, scale=(0.08,1.0), ratio=(3/4,4/3)) → 翻转 → ColorJitter(0.4,0.4,0.4) → ToTensor → Normalize(ImageNet)
test:  Resize(256) → CenterCrop(224) → ToTensor → Normalize(ImageNet)
```

与 §13.13 的不同:

1. **不用先 Resize 放大**——原图本来就大,直接随机裁 224×224;裁剪面积下探到 **0.08**(CIFAR 是 0.64):细粒度分类要看**局部细节**(耳朵形状、毛色纹理),狠裁强迫模型别只看整体轮廓;
2. **加 ColorJitter**(亮度/对比度/饱和度各 ±0.4):犬种毛色是判别特征,但光照不该是——扰动颜色让模型对拍摄条件更鲁棒;
3. **Normalize 用 ImageNet 统计量**——预训练骨干要求输入分布对齐。

---

## 三、模型:`get_net` 的冻结技巧

```python
def get_net(devices):
    finetune_net = nn.Sequential()                      # 空容器
    finetune_net.features = torchvision.models.resnet34(weights=...IMAGENET1K_V1)  # 骨干
    finetune_net.output_new = nn.Sequential(            # 小输出头
        nn.Linear(1000, 256), nn.ReLU(), nn.Linear(256, 120))
    finetune_net = finetune_net.to(devices[0])
    for param in finetune_net.features.parameters():
        param.requires_grad = False                     # 冻结骨干
    return finetune_net
```

- `nn.Sequential()` 空容器再 `.features=...` / `.output_new=...`:给 Module 赋 Module 属性会**注册进子模块表**,Sequential 前向时按注册顺序依次执行——所以 `net(X)` = `output_new(features(X))`,属性写法只是好命名。
- **输出头接在 1000 维 ImageNet 输出之后**(不是 backbone 特征 512 维):直接把 ResNet-34 的 1000 类 logits 当"超特征"用,1000→256→ReLU→120 的小 MLP。
- **冻结 = requires_grad=False**:优化器只收集 requires_grad=True 的参数,骨干不更新、不存梯度状态——省显存省时间(对比 §13.2 的微调)。

### `evaluate_loss`:用 loss 选模型而不是 acc

本节验证指标是**平均交叉熵**而非准确率:120 类细粒度分类里,模型可能把"哈士奇"误判成"阿拉斯加"(错但接近)和误判成"贵宾"(错且离谱),acc 都只记一次错,但 **loss 能区分"错得近"和"错得远"**——logloss 评分的比赛用 loss 选超参更对齐。

---

## 四、训练与提交:两阶段 + 概率提交

训练循环与 §13.13 同构,两处细节:

- **SGD 的参数生成器**:`(param for param in net.parameters() if param.requires_grad)`——只把输出头的参数交给优化器。`l.backward()` 的梯度也只流向未冻结部分。
- 超参:10 epoch,lr=1e-4(只训小头,不需要大 lr),wd=1e-4,StepLR ×0.9/2。

**提交格式与 §13.13 的关键区别**:

```python
output = softmax(net(X), dim=1)   # softmax 概率,不是 argmax!
# submission.csv:表头 = id + 120 个类名;每行 = 图片id + 120 个概率
```

CIFAR-10 比赛按"单标签是否正确"评分(交类名);狗品种比赛按**多分类 logloss**评分(交 120 类概率)——概率让评分函数能奖励"押对方向"的预测。两节的提交代码长得很像,评测语义完全不同。

---

## 五、练习题答案

### 练习 1:完整数据集 + 大超参(batch=128, lr=0.01, lr_period=10, lr_decay=0.1, epochs↑)能到什么结果?

lr 从 1e-4 提到 0.01 合理:数据多了(10222 张)、batch 大了(128),只训小输出头,大 lr 也稳(骨干冻结提供稳定特征)。教材建议的这套超参在完整数据上 valid loss 大约能压到 **0.4~0.6**,对应准确率约 **80%~85%**。进一步提升的方向:epoch 加倍(小头收敛慢)、对 1000→256 的 Linear 加 Dropout、把 ColorJitter 再调强、以及——最有效的——**部分解冻骨干**(解冻 layer4 用小 lr 1e-5 微调),让特征也适配自己的增广管线,可再涨几个点。

### 练习 2:更深的预训练模型会更好吗?超参怎么调?

会。骨干越深特征越强:ResNet-50/101、EfficientNet、ConvNeXt 逐级提升(注意统一换 ImageNet Normalize)。超参调整:

- 输出头不变(可适当加宽,如 1000→512→120),lr 仍可保持 1e-4 量级;
- 若**部分微调**:解冻层用比输出头小 10~100 倍的 lr(分层学习率,§13.2 的 param_group 思路),并加大 weight_decay;
- 更深的网吃更多 epoch 和更强的增广;
- 代价:前向更贵(冻结也要算激活),224×224 下 ResNet-101 的 ex/s 大约只有 ResNet-34 的一半。

---

## 六、实测(RTX 4070 Ti SUPER · Win11,2026-08-14)

### 环境/数据

| 检查 | 结果 |
|---|---|
| dog tiny 下载 | 预先 curl 经代理(34MB),SHA1 与 DATA_HUB 一致 ✓ |
| ResNet-34 权重 | 首次训练时自动下载(resnet34-b627a593.pth,IMAGENET1K_V1)✓ |
| torchvision API | `weights=ResNet34_Weights.IMAGENET1K_V1`,无弃用警告 ✓ |
| 数据整理 | 复用 §13.13 函数,原样跑通 ✓ |
| **拆分实测** | train **880** / valid **120** / train_valid 1000 / test 10;120 类 |
| 拆分说明 | tiny 最稀有类仅 ~8 张 → floor(8×0.1)=0 → `max(1,·)` 钳到 **1 张/类** → valid=120(每类恰好 1 张)。分层逻辑的两个分支(§13.13 的"多张/类"与本节的"钳到 1")都实证了 |

### 训练(tiny · 冻结 ResNet-34 + MLP 头 · 10 epoch · SGD lr=1e-4 wd=1e-4 · StepLR×0.9/2 · batch=32)

| 指标 | 阶段一(train→valid) | 阶段二(train_valid 重训) | d2l 作者(阶段一, 2×GPU) |
|---|---|---|---|
| train loss | **1.092** | **1.061** | 1.237 |
| valid loss | **1.474** | —(无验证集) | 1.503 |
| 速度 | **2127.4 ex/s**(cuda:0) | **2326.9 ex/s** | 442.6 ex/s(2 卡) |
| 耗时 | ~1 分钟 | ~1 分钟 | — |

**解读:**
- loss 与作者环境同量级且略优;valid 1.474 ≈ ln(120)=4.79 的 1/3,说明小头确实学到了(随机猜是 4.79);
- 速度约为作者 2×GPU 的 4.8 倍(单卡 4070 + 无双卡通信);
- 冻结策略的省算力优势体现在:训练只更新 ~28 万参数(1000×256+256×120+偏置),显存和 epoch 时间都远小于整网微调。

### 提交文件

`submission.csv` 格式正确:表头 `id,affenpinscher,afghan_hound,...`(120 个类名)+ 10 行,每行 120 个 **softmax 概率**——符合多分类 logloss 评测要求 ✓。

### 踩坑记录

改 `pretrained=True` → `weights=` 时,我误删了 `finetune_net = nn.Sequential()` 一行 → `UnboundLocalError`。修复后通过。**教训:改完代码必须重跑验证**(那次改动当时只看了语法没执行,直到本节运行才暴露)。

---

## 七、下一步

§13.14 完成,第 13 章全部 14 节(§13.1–§13.14)学完。接下来写[第 13 章回顾](./15-chapter-review.md)(任务 #17):把图像增广、微调、检测(锚框/SSD/R-CNN)、分割(VOC/转置卷积/FCN)、风格迁移、两个 Kaggle 实战串成一条主线,梳理"分类 → 检测 → 分割 → 生成 → 竞赛实战"的技术脉络。之后按计划回第 8 章 §8.2。
