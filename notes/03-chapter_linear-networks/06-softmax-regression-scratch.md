# softmax 回归(从零实现):`softmax-regression-scratch.ipynb`

> 对应 notebook:`pytorch/03-chapter_linear-networks/06-softmax-regression-scratch.ipynb`
> 本文是**框架笔记**。代码注释已写进 notebook 各 cell,这里只讲"与线性回归从零版的对比(核心)、几个关键注意点、完整练习答案"。

---

## 一、这一节的定位

这是分类任务的**从零实现**,对应回归任务的 [02-从零版](./02-linear-regression-scratch.md)。它要证明一件事:

> **训练骨架一字不差,只换了"模型输出 + 损失函数 + 评估指标"三个槽。**

本节还顺手造了三个**通用工具类**(`Accumulator` / `Animator` / `train_ch3`),后面整本书的分类实验都复用它们。所以这节代码量看着比线性回归多,多出来的全是**可复用脚手架**,不是 softmax 本身的复杂度。

---

## 二、与线性回归从零版的并排对比(本节核心)

| 环节 | 线性回归从零版 | softmax 从零版 | 差异 |
|---|---|---|---|
| 数据 | `synthetic_data`(自己造的 2 维) | `load_data_fashion_mnist`(真图 784 维) | 数据不同,**加载方式照搬** |
| 参数形状 | `w:(2,1)` `b:(1,)` | `W:(784,10)` `b:(10,)` | 输入 2→784、输出 1→10 |
| 前向 | `linreg = matmul(X,w)+b` | `net = softmax(matmul(reshape(X,784),W)+b)` | 多了 **reshape 展平 + softmax 归一化** |
| 损失 | `squared_loss`(带 /2) | `cross_entropy`(负对数似然) | MSE → 交叉熵 |
| 优化 | `d2l.sgd([w,b], lr, bs)` | `d2l.sgd([W,b], lr, bs)` 包装成 `updater` | **完全一样**,只是多了层包装 |
| 评估 | 看参数误差 `true_w - w` | 看**分类精度** `accuracy` | 回归看参数逼近,分类看预测对错 |
| 训练循环 | 前向→反向→sgd | **前向→反向→updater**(同一模板) | **骨架完全一致** |

**结论**:除了"输出变 10 维、损失换交叉熵、多算个精度"这三处,其余和线性回归从零版**逐行对应**。这再次印证四要素的可替换性——**骨架是定式,槽位可换**。

---

## 三、训练循环四步对比(看一眼就明白"没变")

```
线性回归从零版                    softmax 从零版
──────────────────────────       ──────────────────────────
y_hat = linreg(X, w, b)          y_hat = net(X)              # ① 前向
l = loss(y_hat, y)               l = loss(y_hat, y)          # ① 损失(向量)
l.sum().backward()               l.sum().backward()          # ②③ 反向(向量先 sum)
sgd([w,b], lr, bs)               updater(bs)                 # ④ 更新(d2l.sgd 内部清零)
```

四步顺序一模一样:**前向 → 反向 → 更新**。本节 `updater(bs)` 只是把 `d2l.sgd([W,b], lr, bs)` 包了一层(固定参数和学习率,只留 `bs` 当入参),好让 `train_epoch_ch3` 这个通用函数**既能用定制 sgd、也能换成内置 `optim.SGD`**——这就是 `isinstance(updater, torch.optim.Optimizer)` 那条分支的意义。

> 万能模板回顾(见 [02 笔记](./02-linear-regression-scratch.md)第四节、[03 笔记](./03-linear-regression-concise.md)第三节):**前向 → 清零 → 反向 → 更新**。以后 MLP / CNN / RNN / Transformer 全是这个骨架。

---

## 四、几个关键注意点

### ① softmax 的 `keepdim=True` 是广播相除的前提

`softmax` 里 `partition = X_exp.sum(1, keepdim=True)` **必须** keepdim,保持形状 `(n,1)`。这样 `(n,d)/(n,1)` 才能正确广播(把每行的和横向复制、逐元素除)。
若塌缩成 `(n,)`,则 `(n,d)/(n,)` 会按"最后一维对齐"错位相除,结果完全错。这是预备知识 [张量算法](../02-chapter_preliminaries/03-linear-algebra.md) 里"降维求和"概念的实际应用。

### ② 花式索引 `y_hat[range(n), y]`:一次取出所有样本的真实类别概率

交叉熵只需"每个样本、它**真实类别**那个预测概率",不是整张概率表。用**高级索引** `y_hat[[0,1,...,n-1], y]` 一行搞定:第 i 行取第 `y[i]` 列。这避免了 `for` 循环,纯向量化。这是 PyTorch 索引的常用技巧,要记牢。

### ③ ⚠️ 朴素 softmax 有数值不稳定问题(练习 1 的核心)

本节的 `softmax` 是**数学定义的直接翻译**:`exp → sum → div`。它有两个隐患:
- **上溢**:logit 大时 `exp` 爆炸。`exp(50)≈5.18e21`,`exp(1000)` 直接 `inf`(float32 上限 ~3.4e38)。分子分母都 `inf` → `inf/inf = nan`。
- **下溢**:logit 很负时 `exp→0`,虽不致命但损失精度。

本节没处理(数据尺度小,不会触发),但**生产代码绝不能这么写**。正确做法见练习 3 的 **log-sum-exp 技巧**——这也是 `nn.CrossEntropyLoss` 内部的实现。

### ④ ⚠️ 朴素 cross_entropy 有 `log(0)` 隐患(练习 2 的核心)

`cross_entropy` 里 `torch.log(y_hat[..., y])`:若某样本真实类别的预测概率 `y_hat=0`(理论上 softmax 输出恒 >0,但浮点下溢可能精确到 0),则 `log(0) = -inf`,损失和梯度立刻爆炸/变 nan。
所以**先算 softmax 再 log 是有风险的**。正解是不算中间概率,直接在 logit 域用 log-softmax(见练习 3)。

### ⑤ accuracy 不可导,只能"看"不能"优化"

训练用交叉熵(可导),评估用精度(不可导)。`argmax` 和 `==` 都不可导,所以精度无法反向传播、不能当损失。这是 [04 理论笔记](./04-softmax-regression.md) 第七节"评估用精度"的代码体现。**优化目标和评估指标常常不是同一个**,这是 ML 的常态。

### ⑥ 评估/推理时两件事:`no_grad()` + `eval()`

`evaluate_accuracy` 里:`with torch.no_grad()`(评估不算梯度,省内存算力)+ `net.eval()`(切评估模式,关掉 dropout/batchnorm 的训练行为)。本节模型两者都没有,所以 `eval()` 此刻无实际效果——但**养成习惯**,后面 MLP/CNN 里 `eval()` 至关重要。对应训练时是 `net.train()`。

### ⑦ `train_epoch_ch3` 的两条路径:`mean` vs `sum`

- 路径 A(内置优化器):`l.mean().backward()` —— 内置 loss 多返回标量(mean),直接 backward。
- 路径 B(定制 sgd,本节):`l.sum().backward()` —— 手写 loss 返回向量,先 sum 成标量;`d2l.sgd` 内部会清零梯度并按 batch_size 平均化。

两条路等价(见 [03 笔记](./03-linear-regression-concise.md)第四节对 mean/sum 的讨论)。这个 `isinstance` 分支让一个训练函数同时服务从零版和简洁版——**抽象统一接口**的工程示范。

---

## 五、训练结果

10 个 epoch 后,Fashion-MNIST 上:
- 训练损失降到 ~0.4、训练精度 ~83%、测试精度 ~83%。

83% 对线性模型(每个像素一个权重、无隐藏层)已经是**上限**。要再往上必须上**非线性**(MLP)和**空间结构**(CNN)——这就是后面两章的事。`train_ch3` 末尾的三个 `assert` 就是验证"确实收敛到了合理区间",否则说明超参/代码有问题。

---

## 六、练习题答案

### 练习 1:朴素 softmax 函数会有什么问题?(提示:算算 exp(50))

**数值上溢(overflow)。**

`exp(50) ≈ 5.18×10²¹`,`exp(1000)` 直接溢出成 `inf`(float32 最大约 3.4×10³⁸)。当 logit 较大时:
- 分子 `exp(o_j)` 和分母 `Σexp(o_k)` 同时上溢成 `inf`;
- 相除 `inf/inf = nan`,整个 softmax 崩掉;
- 即便没溢出,大数相除也会**丢失有效数字**(下溢一侧的类别概率被截断成 0)。

本节没触发是因为 Fashion-MNIST 的 logit 尺度小,但任何把 softmax 暴露给无界输入的代码都埋着这个雷。

---

### 练习 2:朴素 cross_entropy 会有什么问题?(提示:对数的定义域)

**`log(0) = -inf`(定义域隐患)。**

交叉熵算的是 `-log(y_hat[i, y_i])`——真实类别那个预测概率的负对数。问题:
- `log` 的定义域是 `(0, +∞)`,输入 0 时为 `-inf`;
- softmax 理论输出恒 > 0,但**浮点下溢**可能让小概率精确变成 0(尤其 logit 很负时);
- 一旦 `y_hat[i, y_i]=0`,损失变成 `inf`,梯度 `nan`,训练立刻崩溃。

所以"先 softmax 再 log"这条链路对 0 不鲁棒。

---

### 练习 3:如何同时解决练习 1 和练习 2 两个问题?

**两病同源**——都来自"先在概率/指数域做大数运算"。正解是 **log-sum-exp 技巧**,在 logit 域一步到位,绕开中间的极端概率值。

**(1) 数值稳定的 softmax(解决练习 1)**

利用"减一个常数不改变 softmax"的不变性(c 是任意常数,取每行最大值):

$$\mathrm{softmax}(\mathbf{o})_j = \frac{\exp(o_j)}{\sum_k \exp(o_k)} = \frac{\exp(o_j - c)}{\sum_k \exp(o_k - c)},\quad c=\max_k o_k$$

减去最大值后,最大的指数项变成 `exp(0)=1`,**所有项 ≤ 1,绝不上溢**;分母 ≥ 1,**分子不会下溢成 0**。

```python
def softmax_stable(X):
    X = X - X.max(axis=1, keepdim=True)   # 减每行最大值,防上溢
    X_exp = torch.exp(X)
    return X_exp / X_exp.sum(1, keepdim=True)
```

**(2) log-softmax + 交叉熵(同时解决练习 1、2)**

根本别先算概率再 log。把 softmax 和 log 合并,直接在 logit 域算 **log-softmax**:

$$\log\mathrm{softmax}(\mathbf{o})_j = o_j - \underbrace{c - \log\sum_k \exp(o_k - c)}_{\text{logsumexp,数值稳定}}\;=\; o_j - \mathrm{logsumexp}(\mathbf{o})$$

交叉熵损失就是它的负值,取真实类别那项:

$$l = -\log\mathrm{softmax}(\mathbf{o})_{y} = \mathrm{logsumexp}(\mathbf{o}) - o_{y}$$

全程**不出现中间概率**,既无 `exp` 上溢、也无 `log(0)`。PyTorch 直接提供:

```python
import torch.nn.functional as F
log_probs = F.log_softmax(logits, dim=1)      # 数值稳定的 log-softmax
F.nll_loss(log_probs, y)                      # 负对数似然,等价交叉熵
# 或一行搞定(最常用):内部就是 log_softmax + nll_loss,且吃 logits、不吃概率
loss = nn.CrossEntropyLoss()(logits, y)
```

> **实践准则:永远把 logits 喂给 `nn.CrossEntropyLoss`,绝不要自己 softmax 再 log。** 这正是下一节 [简洁实现](./softmax-regression-concise.md) 要示范的——`net` 输出 logits(不过 softmax),损失直接用 `CrossEntropyLoss`,框架内部用 log-sum-exp 保证数值稳定。

---

### 练习 4:返回概率最大的标签总是最优解吗?医疗诊断场景呢?

**不是。** `argmax` 只挑"概率最高的那个类别",丢掉了概率的**绝对大小**和**代价的不对称性**。在风险不对称的场景下,盲目取最大概率是危险的。

以医疗诊断为例(判"健康 vs 癌症"):
- 模型输出"99% 健康、1% 癌症",`argmax` 判健康。但 1% 的癌症概率对一个**致命、早治早好**的病来说根本不该忽略;
- **漏诊**(癌判成健康)的代价 ≫ **误诊**(健康判成疑似需复查)的代价;
- 正确做法不是 argmax,而是**最小化期望代价 / 风险**:给每个"(预测动作,真实情况)"组合一个代价,选期望代价最小的动作。若"癌症→延迟治疗"代价极高,即便癌症概率只有 1%,最优动作也可能是"建议复查"。

更一般地,以下场景 argmax 单标签都不够:
- **代价不对称**:不同错误代价不同 → 用代价矩阵 + 期望风险;
- **需要"弃权/转人工"**:低置信度时不出结论,而非硬选一个 → 用置信度阈值;
- **多标签**:一个输入可同时属多类(一张图既有猫又有狗)→ 不互斥,不能 argmax 单选;
- **未校准**:模型概率未必反映真实频率,需校准(calibration)后才能当决策依据。

此外,**准确率(accuracy)只数对错,看不到"错得多离谱"**,应辅以召回率/精确率/F1/ROC-AUC 等更细指标。一句话:**softmax 概率是决策的输入,不是决策本身;决策要把概率和代价、不确定性一起算。**

---

### 练习 5:用 softmax 预测下一词,词表过大会有什么问题?

输出层是 `|V|` 维(V = 词表大小)。词表一大(几万到几十万,大模型上百万),全 softmax 代价急剧上升:

1. **参数/内存爆炸**:最终权重 `W:(d, |V|)`。`d=512, |V|=50000` 就 2560 万参数,仅输出层。
2. **计算昂贵**:每步前向要算 `|V|` 个 logit、softmax 分母要对 `|V|` 个 `exp` 求和,反向也要对这么大的 `W` 算梯度——**每个样本都要遍历整个词表**。
3. **归一化代价**:每预测一个词都要在全词表上归一化,词表越大单步越慢,生成时尤甚。
4. **数据稀疏**:绝大多数词出现极少(长尾),对应参数学不好。

**应对方案**(d2l 后面 NLP 章节会讲):
- **分层 softmax**(hierarchical softmax):词表组织成树,复杂度从 `O(|V|)` 降到 `O(log|V|)`;
- **负采样**(negative sampling):只采少量负样本,不遍历全词表(word2vec 核心);
- **噪声对比估计**(NCE):把多分类转成一系列二分类;
- **子词 / BPE**(byte-pair encoding):用更小的子词单元缩小词表规模。

核心矛盾:**词表一大,全 softmax"每个词一个输出 + 全词表归一化"在计算上不可行**,必须用近似或换输出结构。

---

## 七、下一步

softmax 从零版到此。训练骨架与线性回归同构,只是数值稳定性(朴素 softmax/log)留下了两个"坑",引出 log-sum-exp——这恰好是下一节 `softmax-regression-concise.ipynb` 的切入点:

> 简洁版用 `nn.Linear(784,10)` 出 **logits**(不过 softmax),损失直接用 `nn.CrossEntropyLoss`(内部 log-sum-exp),优化器换 `optim.SGD`。你会发现 `train_ch3` 这套脚手架**原封不动**复用——再次验证:从零版看懂原理,简洁版只换"损失/层/优化器"三个组件,骨架不变。
