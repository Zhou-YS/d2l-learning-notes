# 多层感知机的简洁实现:`mlp-concise.ipynb`

> 对应 notebook:`pytorch/04-chapter_multilayer-perceptrons/03-mlp-concise.ipynb`
> 本文是**框架笔记**。代码逐行注释已写进 notebook 各 cell;这里讲"简洁版把从零版的哪些手写换成了哪个 API、apply/parameters 两个新机制、整章第四次从零→简洁的收口、完整练习答案"。

---

## 一、这节的定位

承接 [02-mlp-scratch](./02-mlp-scratch.md):把那里手写的 `W1/b1/W2/b2`、`def relu`、`def net`、`params=[...]` 全部换成**高级 API**。一句话:**模型定义用 4 行 `nn.Sequential` 搞定,其余(损失、优化器、`train_ch3`)与从零版一字不差**。

对比 [softmax 简洁版](../03-chapter_linear-networks/07-softmax-regression-concise.md),**唯一区别**是 `Sequential` 里多了 `nn.Linear(784,256)` + `nn.ReLU()` 这一对(隐藏层)。这是整章第四次"从零→简洁"的收口,也是"四步骨架不变、只换模型槽"主线的又一次验证。

---

## 二、核心:一行 `nn.Sequential` 定义整个网络

```python
net = nn.Sequential(nn.Flatten(),      # (B,1,28,28) -> (B,784)
                    nn.Linear(784, 256),  # 隐藏层:自带 W1(784,256)+b1(256)
                    nn.ReLU(),            # 逐元素激活,无参数
                    nn.Linear(256, 10))   # 输出层:输出 10 维 logits
```

`nn.Sequential` 是个**流水线容器**:数据按顺序依次流过里面每个层,上一层的输出自动喂给下一层。四个层分别替代了从零版的 `reshape` / `W1,b1` / `def relu` / `W2,b2`。

---

## 三、注意点(简洁版新增的机制)

### 1. `nn.Linear` 自带参数并自动注册

`nn.Linear(784,256)` 一行就替了从零版的 `W1=randn(784,256)*0.01` + `b1=zeros(256)`。它**自己创建**权重和偏置,并**注册为可训练参数**,无需手动 `nn.Parameter`、无需手动 `requires_grad=True`。

### 2. `net.apply(init_weights)` —— 递归初始化

```python
def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, std=0.01)
net.apply(init_weights)
```

- `net.apply(fn)` 会把 `fn` **递归**应用到 `net` 的每一个子模块(`Flatten`、两个 `Linear`、`ReLU`)。
- `if type(m) == nn.Linear` 确保只初始化线性层(`ReLU`/`Flatten` 无参数,跳过)。
- `nn.init.normal_(m.weight, std=0.01)` 把权重采样为正态(均值0、标准差0.01)——**对应从零版的 `randn()*0.01`**,语义更清晰(直接指定标准差)。偏置由 `Linear` 默认初始化为 0。

> **为什么用 `apply` 而不直接写?** 因为 `Sequential` 里层是动态的,逐个点名初始化很啰嗦;`apply` 递归遍历 + 类型过滤,既省事又能精确命中需要的层。后面更深网络(很多层)时这套机制更关键。

### 3. `net.parameters()` —— 自动收集参数

```python
trainer = torch.optim.SGD(net.parameters(), lr=lr)
```

替代从零版手写 `params=[W1,b1,W2,b2]`。`net.parameters()` **自动遍历**网络里所有注册过的可训练参数(这里是 W1,b1,W2,b2),交给优化器。加层、改结构都不用改这行——这正是"模块化"的好处。

### 4. 损失/训练循环:与从零版完全相同

```python
loss = nn.CrossEntropyLoss(reduction='none')   # 吃 logits+整数标签,reduction='none' 统计样本数(老坑,见 02 笔记)
d2l.train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer)
```

**从零版和简洁版,只有"模型定义"和"参数收集"两处写法不同,训练循环毫无区别。** 这是"骨架不变"的铁证。

---

## 四、从零版 ↔ 简洁版:终极对比(整章第四次收口)

| 从零版([02](./02-mlp-scratch.md)) | 简洁版(本节) |
|---|---|
| `W1=randn(784,256)*0.01; b1=zeros(256)` | `nn.Linear(784,256)`(参数自动创建) |
| `W2=randn(256,10)*0.01; b2=zeros(10)` | `nn.Linear(256,10)` |
| `def relu(X): max(X, zeros)` | `nn.ReLU()` |
| `def net(X): X.reshape...; H=relu(X@W1+b1); return H@W2+b2` | `nn.Sequential(Flatten, Linear, ReLU, Linear)` |
| `params=[W1,b1,W2,b2]` | `net.parameters()` |
| `SGD(params, lr)` | `SGD(net.parameters(), lr)` |
| `CrossEntropyLoss(reduction='none')` | **完全相同** |
| `train_ch3(...)` / `predict_ch3(...)` | **完全相同** |

**读法**:从零版让你看懂"每步在算什么",简洁版让你看到"框架替你封装了什么"。两者互为注释,缺一不可。回看 [线性网络章总结](../03-chapter_linear-networks/08-chapter-summary.md) 的"从零↔简洁对应视图",这套对照法贯穿全书。

---

## 五、整章主线小结:MLP 三连完成

至此 MLP 章前三节闭环:
- [01-mlp 理论](./01-mlp.md):**为什么**要非线性、激活函数怎么选。
- [02-mlp-scratch](./02-mlp-scratch.md):**怎么手写**(W/b/relu/net/params)。
- [03-mlp-concise](./03-mlp-concise.md)(本节):**怎么用框架**(Sequential/Linear/apply/parameters)。

三次都印证同一句话:**训练四步(前向→清零→反向→更新)是定式,四要素是可换的槽**。从 softmax 到 MLP,变的只是"模型"那个槽里多了一个隐藏层 + 一个 ReLU。

---

## 六、练习题答案(完整)

### 练习 1:添加不同数量的隐藏层(也可改学习率),什么效果最好?

- **加深 = 多串几组 `Linear+ReLU`**,如 `784→256→128→10`。
- **初期可能小有提升**(更多非线性组合),但在 Fashion-MNIST 上**增益很快递减**,甚至因过拟合、训练不稳、初始化敏感而略降。
- 实践经验:**1~2 个隐藏层**通常就是这个数据集的最优点;再深必须配套 dropout / 权重衰减 / 批归一化 / 残差连接,否则训不动(见 [练习 5 的随机性挑战](./02-mlp-scratch.md#练习-5为什么涉及多层时随机性是挑战))。
- 配合调 lr:深网络对 lr 更敏感,通常要更小 lr + 更多 epochs。

### 练习 2:不同激活函数,哪个效果最好?

| 激活 | 效果 | 原因 |
|---|---|---|
| **ReLU**(默认) | **最好** | 导数非 0 即 1,不随深度衰减,计算极简 |
| tanh | 中等(略好于 sigmoid) | 零中心,但饱和区仍梯度消失(导数≤1) |
| sigmoid | **最差** | 梯度消失(导数≤0.25),深网络尤其惨 |
| Leaky ReLU / pReLU | 与 ReLU 接近 | 缓解 dying ReLU,但简单任务上未必拉开差距 |

**结论**:隐藏层默认 ReLU;只有在发现大量神经元死亡时才考虑换 Leaky/pReLU。理由见 [01-mlp 理论](./01-mlp.md) 的三个 ReLU 追问。

### 练习 3:不同的方法初始化权重,什么效果最好?

初始化是深网络能不能训起来的关键,这里先建立直觉(系统理论在 [数值稳定性与初始化](./08-numerical-stability-and-init.md)):

- **`normal_(std=0.01)`**(本节用):小尺度正态,训练稳。够用于这种浅 MLP;但层数一多,方差会逐层缩放(信号/梯度逐层衰减或爆炸)。
- **Xavier/Glorot**(方差 ∝ $1/(\text{fan\_in}+\text{fan\_out})$):让前向方差和反向方差都≈1,**适合 tanh/sigmoid** 这类对称、光滑的激活。
- **He/Kaiming**(方差 ∝ $2/\text{fan\_in}$):**专为 ReLU 设计**——ReLU 砍掉负半轴(约一半信号),需要更大的初始方差补偿,深 ReLU 网络首选。
- **全 0 初始化:灾难**。所有神经元初始完全相同 → 反向时收到相同梯度 → 永远同步更新 → 整层等价于一个神经元(对称破缺失败,学不动)。这解释了为什么必须**随机**初始化。
- **实战提示**:PyTorch 的 `nn.Linear` 默认就是 Kaiming uniform 初始化,已经很好;本节显式 `normal_(0.01)` 是为了**和从零版 `randn*0.01` 对照教学**。

---

## 七、下一步

MLP 三连(理论 / 从零 / 简洁)闭环完成。但 MLP 现在已经**有能力过拟合**了(参数量比 softmax 多得多),所以本章接下来正面处理这个新问题:下一节 [04-underfit-overfit](./04-underfit-overfit.md) 讲**如何诊断欠拟合 vs 过拟合**,随后 [05-weight-decay](./05-weight-decay.md)(权重衰减)、[06-dropout](./06-dropout.md)(dropout)给正则化武器——这些都是把模型"既学得会、又不死记硬背"的关键。
