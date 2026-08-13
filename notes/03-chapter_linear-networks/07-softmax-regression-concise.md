# softmax 回归(简洁实现):`softmax-regression-concise.ipynb`

> 对应 notebook:`pytorch/03-chapter_linear-networks/07-softmax-regression-concise.ipynb`
> 本文是**框架笔记**。代码注释已写进 notebook 各 cell,这里只讲"scratch↔concise 的三处替换、数值稳定性怎么被框架解决、注意点、完整练习答案"。

---

## 一、这一节的定位

softmax 三段式的最后一节,对应回归任务的 [03-简洁版](./03-linear-regression-concise.md)。它要印证和线性回归同样的结论:

> **训练骨架(`train_ch3`)原封不动,只换三个组件:`net` / `loss` / `optimizer`。**

本节额外讲清一个关键工程点——**框架版交叉熵如何解决从零版的数值稳定性隐患**(即 [06 笔记](./06-softmax-regression-scratch.md)练习 1/2/3 的落点):网络末尾**故意不接 softmax 层**,损失函数用 LogSumExp 在 logit 域一步算完。

---

## 二、scratch ↔ concise 三处替换(本节核心)

| 组件 | scratch(06) | concise(本节) | 变化要点 |
|---|---|---|---|
| **网络** | `net = lambda X: softmax(reshape(X) @ W + b)` | `nn.Sequential(nn.Flatten(), nn.Linear(784,10))` | `reshape` → 封进 `Flatten` 层;**softmax 从网络里拿掉**;`W/b` 参数化进 `Linear` |
| **损失** | 手写 `cross_entropy(softmax(logits), y)` | `nn.CrossEntropyLoss(reduction='none')` | softmax + 负对数似然**合并成一步**;吃 logits;内部 LogSumExp |
| **优化** | `d2l.sgd([W,b], lr, bs)` 包成 `updater` | `torch.optim.SGD(net.parameters(), lr)` | 参数**自动收集** |
| **训练** | `train_ch3(net, ..., cross_entropy, ..., updater)` | `train_ch3(net, ..., loss, ..., trainer)` | **同一个函数,只换两个参数** |

一句话:**骨架没动,换了 `net`/`loss`/`trainer` 三件套,结果一样(~83% 精度)。** 这再次证明 [02 笔记](./02-linear-regression-scratch.md)立的"四要素可替换、骨架是定式"。

---

## 三、核心:为什么网络末尾没有 softmax?(数值稳定性的工程解)

这是本节最重要的点,也是 06 练习 3 的落地。

**scratch 版的链路**:`logits → softmax(出概率) → log(算交叉熵)`。两处隐患(06 笔记第四、五节详述):
- softmax 的 `exp` **上溢**:logit 大时 `exp→inf`,分子分母都 inf → `inf/inf = nan`;
- `log` 的**定义域**:`log(0) = -inf`,概率浮点下溢成 0 时损失爆炸。

**concise 版直接绕开**:`net` 只输出 logits,**`nn.CrossEntropyLoss` 内部用 LogSumExp 在 logit 域一步算出 `log-softmax` 的负值**,全程不出现中间概率值——既无 `exp` 上溢,也无 `log(0)`。notebook 里那段推导就是这个:

$$
\log \hat y_j \;=\; o_j - \max(o_k) - \log\!\sum_k \exp(o_k - \max(o_k))
$$

- 减去 `\max(o_k)`:最大的指数项变 `exp(0)=1`,**绝不上溢**;
- 不显式算概率、不显式 `log`:**没有 `log(0)` 的可能**。

> **实践准则(记住):`net` 输出 logits,损失用 `nn.CrossEntropyLoss`,绝不自己 softmax 再 log。** 这正是 06 练习 3 答案里写的"永远把 logits 喂给 CrossEntropyLoss"。

---

## 四、几个注意点

### ① `nn.Flatten()` 是 PyTorch 的"显式 reshape"约定

PyTorch 的 `Linear` 不像 Keras 会自动展平输入,要求输入是 2 维 `(N, features)`,而 Fashion-MNIST 喂进来是 `(N,1,28,28)`。所以加 `nn.Flatten()` 把它摊平成 `(N,784)`——对应 scratch 版的 `X.reshape(-1, 784)`。**把 reshape 封成层的好处**:网络定义自包含,`forward` 时不用每次手动 reshape。

### ② `net.apply(init_weights)` 是模块化初始化

`apply` 遍历 net 的每个子模块并调用函数,`type(m)==nn.Linear` 才初始化权重。网络变复杂(多个 Linear、CNN 的卷积层)时它能自动定位所有线性层,比 scratch 版"直接 `normal_(W)`"更通用。偏置 `b` 用 `Linear` 的默认初始化(均匀分布),没显式设。

### ③ `reduction='none'` 不是随便选的(易踩坑)

`train_ch3` 的训练循环要对损失**求和**并统计**真实样本数**:`reduction='none'` 返回每样本一个损失值的向量 `(N,)`,`sum` 得批量总损失、`numel` 得样本数。
若误用默认 `'mean'`(返回标量),那累加的"样本数"会变成 1,**loss 曲线/平均全算错**。对应 scratch 版 `cross_entropy` 返回向量。

### ④ `CrossEntropyLoss` 吃整数标签,不用独热

`y` 是 `int64` 类别索引([05 节](./05-image-classification-dataset.md)的约定)。框架内部自动处理,**不用手动独热**——理论讲独热只为推导交叉熵公式。

### ⑤ `net.parameters()` 自动收集参数

`SGD(net.parameters())` 自动拿到 `W` 和 `b`,不用像 scratch 版手动列 `[W, b]`。这就是**优化器的普适性**:SGD 不关心模型是回归还是分类,只管沿梯度方向更新参数。

---

## 五、和 03 线性回归简洁版的并排对应

这节和 [03-简洁版](./03-linear-regression-concise.md)几乎是同一个模板换数据:

| | 03 线性回归简洁版 | 本节 softmax 简洁版 |
|---|---|---|
| 网络 | `Sequential(Linear(2,1))` | `Sequential(Flatten, Linear(784,10))` |
| 损失 | `MSELoss()` | `CrossEntropyLoss(reduction='none')` |
| 优化 | `optim.SGD(lr=0.03)` | `optim.SGD(lr=0.1)` |
| 训练 | 手写训练循环 | 复用 `train_ch3`(同一套四步) |

差别只在:**分类要多展平(`Flatten`)、损失换交叉熵、评估看精度而非参数误差**。骨架(`Sequential` + 框架损失 + `optim.SGD` + 四步训练循环)完全同构。

---

## 六、练习题答案

### 练习 1:调整超参(批量大小、epoch 数、学习率),查看结果

三个旋钮的体感(本节模型太简单——单层线性,超参敏感度不高,但趋势通用):

- **学习率(最关键的旋钮)**:太大(如 `>1`)→ loss 震荡甚至变 `nan`(步子太大跨过最优、或数值失稳);太小(如 `<0.01`)→ 收敛极慢,10 个 epoch 还没到位。`0.1` 是这节的舒适点。
- **批量大小**:太大 → 每 epoch 更新次数少、总收敛慢、显存压力大;太小(如 1)→ 梯度噪声大、GPU 利用率低(见 [05 练习 1](./05-image-classification-dataset.md))。`256` 是 Fashion-MNIST 的平衡点。
- **epoch 数**:见练习 2(过多会过拟合)。

> 这节真正值得体会的是:**学习率是深度学习里最敏感、最该先调的超参**。后面 MLP/CNN 章节调参时这一点会反复验证。

### 练习 2:增加 epoch,为什么测试精度会先升后降?怎么解决?

**过拟合(overfitting)**——深度学习最核心的现象之一。

机制:训练损失继续降、训练精度继续升,但**测试精度停滞或下降**。原因是模型容量足够后,开始**记住训练集里的细节(含噪声和偶然规律)**,而这些并不泛化到新数据,于是测试表现变差。

> 本节单层线性模型**容量很小**,要故意过拟合都不容易;但这个现象在 [多层感知机](../04-chapter_multilayer-perceptrons/)、CNN 章节会非常明显,届时会专门讨论。

解决手段(后面章节系统讲,这里先列):

- **早停(early stopping)**:监控**验证集**精度,一停止提升/开始下降就停——最简单有效,本质是"在过拟合发生前停下";
- **正则化**:权重衰减(L2,`optim.SGD(..., weight_decay=λ)`)、Dropout;
- **数据增强**:扩充训练数据的多样性;
- **减小模型容量**:少参数(层数/宽度);
- **用验证集 / 交叉验证**选 epoch 数,而不是无脑训到最大。

关键认知:**训练精度↑ ≠ 测试精度↑**。评估永远看测试/验证集,不能只看训练损失下降——这是从这节起要一直带的习惯。

---

## 七、下一步

softmax 三段式(理论 → 数据 → scratch → concise)全部完成。至此已建立的基石:
- **训练骨架**(四步:前向 → 清零 → 反向 → 更新)及其通用性;
- **四要素**(数据 / 模型 / 损失 / 优化)的可替换性;
- **数值稳定性**(LogSumExp:logits 直接喂 CrossEntropyLoss)。

下一步进入 [04-chapter_multilayer-perceptrons](../04-chapter_multilayer-perceptrons/):多层感知机引入**非线性激活函数**(ReLU / tanh / sigmoid),打破线性模型的 83% 精度上限。训练骨架(从 `train_ch3` 升级到更通用的 `train`)依旧复用——你会看到,从 softmax 到 MLP,变的又只是"网络结构"这一个槽。
