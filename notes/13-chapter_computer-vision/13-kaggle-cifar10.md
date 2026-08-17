# 实战 Kaggle:图像分类(CIFAR-10):`kaggle-cifar10.ipynb`

> 对应 notebook:`pytorch/13-chapter_computer-vision/13-kaggle-cifar10.ipynb`
> 本文是框架笔记。此前所有节的数据都是深度学习框架直接给张量;本节回到**工程现实**:数据集是一堆 png 文件 + 一个 csv 标签表。讲清怎么把它组织成框架能读的结构(按类分目录、train/valid 分层拆分、测试图归入 unknown)、增广怎么配、以及 Kaggle 竞赛的**两阶段训练套路**(先留验证集调超参 → 再用全部数据重训提交)。本节有训练(tiny 样本 20 epoch ×2)。

---

## 一、定位:第一次从"原始文件"组织数据

Kaggle CIFAR-10 竞赛数据:train 50000 张 png + test 300000 张 png(其中 29 万张是防作弊的"陪跑"图,不参与评分)+ `trainLabels.csv`(id,label 表)。全部 32×32×3、10 类。

教材提供 tiny 样本(前 1000 训练图 + 5 测试图)先跑通流程,`demo=False` 切换完整数据。**本节重点不是模型(还是 ResNet-18),而是数据工程 + 竞赛流程。**

---

## 二、整理数据集(本节核心)

### 1. `read_csv_labels`:csv → 标签字典

跳过表头,每行 `"id,label"` 拆开,返回 `{文件名(无扩展名): 标签}`。tiny 下:1000 样本、10 类。

### 2. `reorg_train_valid`:分层拆分 train/valid(关键函数)

目标:把 `train/`(平铺一堆 png)重组成 ImageFolder 能读的**按类分目录**结构:

```
train_valid_test/
  train/airplane/xxx.png ...     # 训练用(90%)
  valid/airplane/xxx.png ...     # 验证用(10%)
  train_valid/airplane/...       # train+valid 全集(最终重训用)
```

两个关键设计:

- **按"最稀有类"定拆分基准**:$n$ = 样本最少的类的张数,每类抽 $\max(\lfloor n \cdot r \rfloor, 1)$ 张进 valid(至少 1 张)。若按各类自身数量拆,某稀有类可能一张都不进 valid,验证集就测不到它。
- **每张图同时进 train_valid**:train_valid 是 train+valid 的合集——超参调好后,用它(全部标记数据)重训再预测,一条标签都不浪费。

实测 tiny 样本:最稀有类只有 **80** 张(1000 张并非每类恰好 100),$\lfloor 80 \times 0.1 \rfloor = 8$ 张/类 → valid 共 **80** 张(不是想当然的 100),train 920 张。这就是"按最稀有类定基准"的真实效果。

### 3. `reorg_test`:测试图归入 unknown/

测试图**没有标签**,但 ImageFolder 要求"每类一个子目录"——把全部测试图塞进 `test/unknown/`,unknown 当它们的"伪类别"(预测时反正 argmax 后再映射回真实类名)。

---

## 三、图像增广:训练随机、测试确定

```python
transform_train: Resize(40) → RandomResizedCrop(32, scale=(0.64,1.0), ratio=(1,1)) → 随机水平翻转 → ToTensor → Normalize
transform_test:  ToTensor → Normalize
```

两个容易忽略的点:

1. **为什么先放大到 40 再裁回 32?** 32×32 的原图上直接随机裁 32×32,几乎裁不动(等于原图)。放大到 40×40 后,裁剪位置才有真正的随机性(裁出面积 64%~100% 再缩放回 32)。
2. **Normalize 用的是 CIFAR-10 自己的统计量**(均值 [0.4914,0.4822,0.4465]),**不是 ImageNet 的** [0.485,0.456,0.406]——因为本节 ResNet-18 **从零训练**,没有预训练分布要对齐(与 §13.2/§13.9/§13.12 用预训练骨干时不同)。

测试/验证只做确定性变换(标准化),不引入随机性——评估结果才可复现、可比。

---

## 四、读取:ImageFolder + DataLoader

- `ImageFolder(root, transform)`:扫描 root 下一级子目录,**子目录名 = 类别名**,自动建类映射(classes 按字母序)。这就是前面费劲按类整理目录的原因。
- 四个数据集:train/train_valid 用训练增广;valid/test 用确定性变换(验证要公平、测试要稳定)。
- DataLoader:训练相关 shuffle+drop_last;valid 不 shuffle;**test 的 drop_last=False**(最后不满的 batch 也要预测,漏了预测就少 id)。

---

## 五、模型与训练函数

### 模型:从零训练的 ResNet-18

`d2l.resnet18(10, 3)`:§8.6 的 ResNet-18,3 通道输入、10 类输出。不用 ImageNet 预训练——32×32 小图与 ImageNet 大图分布差异大,且比赛讲究端到端调优。损失 = 交叉熵。

### `train` 函数:竞赛版训练循环

与 `train_ch13` 的区别在于**面向超参调优**:

- SGD(momentum=0.9)+ weight_decay;**StepLR**:每 `lr_period` 个 epoch 学习率 ×`lr_decay`(先大步收敛、后期小步细调);
- 每个 epoch 结束在**验证集**上算 valid acc 并画进曲线——**竞赛没有 test 标签,valid acc 是选模型/选超参的唯一依据**;
- 有 `valid_iter=None` 的模式:最终重训时用(不评估,省时间)。

---

## 六、两阶段训练套路(竞赛通用范式)

```
阶段一(调参):train(90%) 训练,valid(10%) 评估
  → 反复改超参(lr/epochs/增广/模型),看 valid acc 挑最好的组合
阶段二(提交):超参定稿,用 train_valid(=全部标记数据)重训,valid_iter=None
  → 多出来的 10% 数据让模型再涨一点;然后预测 test,生成 submission.csv
```

为什么阶段二要重训而不是直接用阶段一的模型?因为阶段一的模型只见过 90% 数据;定稿后把验证集那 10% 也喂进去,同等超参下几乎总是更好。代价是没有验证集监控了,所以必须在超参完全定稿之后才做。

### submission.csv 的一个坑

```python
sorted_ids.sort(key=lambda x: str(x))   # 按"字符串"排序!
```

Kaggle 要求 id 按**字典序**排(1, 10, 100, 1000, 2, 20, ...),不是数值序。`key=str` 才是对的。预测的是类别索引,最后用 `train_valid_ds.classes[x]` 映射回类名字符串(airplane/automobile/...)。

---

## 七、练习题答案

### 练习 1:用完整数据集 + 大超参(batch=128, epochs=100, lr=0.1, lr_period=50, lr_decay=0.1)能到什么水平?

教材给的这套"完整版超参"逻辑:**大 batch 配大 lr(0.1)**,前 50 epoch 用大学习率快速收敛,**50 epoch 处 lr×0.1 细调**,共 100 epoch。在 50000 张完整 CIFAR-10 上,ResNet-18 + 本节增广大约能到 **valid acc ~0.89-0.93**、Kaggle 公榜 90% 上下(2015 年比赛水平;当年冠军 ~95%)。**实测回填(2026-08-17,见第八节):best valid acc 0.9121**,落在区间正中;另有两个必须先迈过去的工程坑(`l.sum()` 梯度口径、warmup),记录在实测节。要进一步提升:

- **更强增广**:Cutout/Random Erasing、MixUp、CutMix——小图数据集上收益显著;
- **更强骨干**:ResNet-50/WRN-28-10、或带预训练的 ViT 系;
- **调度**:cosine 退火 + warmup 优于单次 StepLR;
- **测试时增强(TTA)**:同一张测试图多次增广预测取平均;
- **模型集成**:多个不同种子/结构的模型平均;
- 用足 300000 张测试图里可"伪标签"的部分(半监督)。

### 练习 2:不用图像增广,准确度会怎样?

明显更差,且数据越少差得越多。机制:ResNet-18 (~11M 参数) 对 50000 张 32×32 图足够"过参数化",没有增广时**很快过拟合**——train acc 冲到接近 1.0,valid acc 提前到顶然后回落,稳态比有增广低好几个百分点。tiny 样本(1000 张)上更是灾难性地过拟合。增广相当于**免费扩大数据集**(每 epoch 每张图都"长得不一样"),是分类竞赛里性价比最高的正则化。

---

## 八、实测(RTX 4070 Ti SUPER · Win11,tiny 2026-08-14 / 全量 2026-08-17)

### 环境/数据

| 检查 | 结果 |
|---|---|
| tiny 样本下载 | 预先 curl 经代理下载(2.4MB),SHA1 与 DATA_HUB 一致 ✓ |
| 解压位置 | `pytorch/data/kaggle_cifar10_tiny/`(注意:按 **zip 文件名**建目录,不是教材写的 cifar10_tiny) |
| 标签 | 1000 训练样本 / 10 类 ✓ |
| **拆分实测** | train **920** / valid **80** / train_valid 1000 / test 5 |
| 拆分说明 | 最稀有类 80 张 → 每类 8 张进 valid(8×10=80,不是想当然的 100)✓ 分层逻辑实证 |

### 训练(tiny · ResNet-18 从零 · 20 epoch · SGD lr=2e-4 wd=5e-4 · StepLR×0.9/4 · batch=32)

| 指标 | 阶段一(train→valid) | 阶段二(train_valid 重训) | d2l 作者(阶段一, 2×GPU) |
|---|---|---|---|
| train loss | **0.627** | **0.677** | 0.668 |
| train acc | **0.789** | **0.766** | 0.761 |
| valid acc | **0.359** | —(无验证集) | 0.406 |
| 速度 | **3237.9 ex/s**(cuda:0 单卡) | **3601.1 ex/s** | 758.4 ex/s(2 卡) |
| 耗时 | ~1 分钟 | ~1 分钟 | — |

**解读:**
- **valid acc 只有 0.36 是正常的**:1000 张里拿 920 张训 20 epoch,类别每类才 ~90 张,模型对这 10 个类远没学全。教材 tiny 演示本就不追求精度,跑通流程为目的。
- **本机 3237 ex/s 远高于作者 758 ex/s**:作者环境是 2×旧 GPU 的 DataParallel(单卡算力低+双卡通信开销);本机单卡 4070 反而快 4 倍。单卡上 DataParallel 只是透传,无额外开销。
- num_workers 保持 0(tiny 仅 1000 张,Windows 上 spawn 开销大于收益;完整数据集应开 8 + pin_memory,已在 notebook 注释中标明)。

### 提交文件

`submission.csv` 生成正确:5 行(1,ship / 2,deer / 3,horse / 4,frog / 5,cat),id 按字符串序、label 为类名——格式符合 Kaggle 要求 ✓。

### 完整数据集复跑(练习 1 超参,2026-08-17)

数据:Kaggle 原版 cifar-10.zip 手动下载(brainchip 镜像,29s/170MB)后挪进 `pytorch/data/cifar-10/`,`bsdtar`(Windows 自带 tar.exe,原生读 7z,比 py7zr 快得多)解压 train.7z + test.7z,校验 train=50000 / test=300000 / csv=50001 行全对。reorg 复现教材拆分:train **45000** / valid **5000**(每类 500)/ train_valid 50000 / test 300000。

训练用独立脚本 `13-kaggle-cifar10-full.py`(notebook 的 demo=False 等价版;小时级训练放后台脚本跑,规避 Jupyter 内核被回收的风险),差异仅在工程层:nw=8 + pin_memory + persistent_workers、每 epoch 写 metrics csv 替代 Animator、两阶段各存一份权重。

**两个坑(按踩到的顺序):**

1. **`lr=0.1` 第 1 个 epoch 就炸成 NaN。** 查环境里装的 d2l 源码定案:`train_batch_ch13` 用的是 `l.sum().backward()`——按**批求和**反传,batch=128 时梯度放大 128 倍。练习 1 的 `lr=0.1 / wd=5e-4 / StepLR` 本是教科书级 **mean-loss** 配方,套在 sum 口径上等效 `lr=12.8`,必炸;教材 demo 用 `lr=2e-4` 看着偏小,其实正是在迁就 sum 口径(2e-4×128≈0.026)。修复:脚本内置 `train_batch_mean()` 用 `l.mean().backward()`,让 0.1 回归其本来含义。中间还试过只加 5 epoch 线性预热(0.02→0.1)——不够,epoch 1 平均每样本 CE 仍冲到 1.4e5(sum 口径下预热只是把爆炸放慢)。**教训:换 batch_size 或抄别人超参前,先确认 loss 是 sum 还是 mean 反传——两者差一个 batch 因子。**
2. 保留 **5 epoch 线性预热**当保险(mean 口径下 0.1 冷启动仍有风险),其余调度照教材:epoch 50 处 ×0.1。

| 指标 | 阶段一(train 45000→valid) | 阶段二(train_valid 50000 重训) |
|---|---|---|
| 超参 | batch=128, 100 epoch, lr=0.1(mean+5ep 预热), wd=5e-4, StepLR 50×0.1, SGD+momentum | 同左 |
| 最终 train loss / acc | 0.046 / 0.985 | 0.056 / 0.981 |
| **best valid acc** | **0.9121 @ epoch 82** | —(无验证集,设计如此) |
| 耗时 | 944 s(100 epoch) | 985 s(100 epoch) |
| 吞吐 | ~5250 ex/s | ~5250 ex/s |
| 曲线特征 | 高 lr 期 valid 在 73~78% 震荡;epoch 51 降 lr 后跳到 90.1%,再磨到峰值 | 轨迹与阶段一同步复刻 |

预测 + 提交:300000 张 42 秒;`submission_full.csv` 300001 行,id 字典序(1,10,100,…)✓。预测类分布(测试集实际每类 30000):cat 37953 / frog 34838 / deer 32095 偏多,automobile 25891 / truck 25584 偏少——cat-dog-deer 混淆簇的典型形态,与 ~91% 的精度自洽。

---

## 九、下一步

§13.13 把"原始文件 → 组织 → 训练 → 提交"的完整竞赛流水线走通了。下一节 [§13.14 Kaggle 狗品种识别](./14-kaggle-dog.md) 换一个**更大图、更多类(120 类)**的比赛,并换用**另一套迁移策略**:冻结 ImageNet 预训练 ResNet-34 抽特征、只训一个小输出网络——与 §13.2 微调(整网重训)形成对照。
