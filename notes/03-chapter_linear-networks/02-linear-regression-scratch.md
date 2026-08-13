# 线性回归(从零实现):`linear-regression-scratch.ipynb`

> 对应 notebook:`pytorch/03-chapter_linear-networks/02-linear-regression-scratch.ipynb`
> 本文是**框架笔记**。代码注释已直接写进 notebook 各 cell,这里只讲"为什么、坑的本质、体系位置、可复用的模板"。不重复 notebook 已有的代码与文字。

---

## 一、这一节的定位

理论节([01-linear-regression](./01-linear-regression.md))讲了四要素**是什么、为什么**。这一节是**第一次把四要素翻译成能跑的 PyTorch 代码**——只用张量 + autograd,不用任何高层 API。

为什么要"从零"?不是为了生产用,而是**逼你看清每一步**:框架的 `nn.Linear`、`MSELoss`、`optimizer.step()` 背后到底替你做了什么。下一节 concise 实现用框架三件套几行搞定,只有看懂了从零版,你才会真正理解框架**省掉了什么、保留了什么**。

所以本节的代码地图就是上一节的四要素,只是换成了函数形式。

---

## 二、代码地图:四要素 → 8 个零件

| 四要素 | 代码 | 关键点 |
|---|---|---|
| 数据 | `synthetic_data` | 造"已知真实 w、b"的假数据,用来验证训练能否把它们还原 |
| 数据 | `data_iter` | `yield` 生成器 + 打乱下标 = 随机小批量 |
| 参数 | `w, b` 初始化 | `requires_grad=True` = 打开 autograd 跟踪开关 |
| 模型 | `linreg` | `Xw + b`,一次算全部样本(向量化) |
| 损失 | `squared_loss` | MSE;`reshape` 对齐形状;`/2` 纯为求导系数变 1 |
| 优化 | `sgd` | 手写 `w -= lr·grad`,**三个坑全在这** |
| 主循环 | `for epoch...` | 把上面串起来反复跑 |

---

## 三、三个坑的本质(不是代码细节,是原理)

详细注释在 notebook 的 `sgd` 和训练循环 cell 里,这里讲它们**为什么是坑**。

### 坑 1:`with torch.no_grad()` —— 更新参数时必须跳出计算图

更新参数 `w -= lr·grad` 本身是**一次运算**。如果此刻 autograd 还在跟踪,它会把这次减法也记进图里,后果:

- **概念上**:参数更新不属于"模型前向",不该参与求导;
- **实际上**:计算图越堆越长,显存爆掉,或报"不能对需要梯度的张量做原地修改"。

`with torch.no_grad():` 就是临时关掉跟踪,让这步"纯粹的数值更新"不被记录。concise 实现里 `optimizer.step()` 内部也这么干,只是被封装起来你看不到。

### 坑 2:梯度累积 —— 每步必须清零

PyTorch 的设计:`backward()` 算出的梯度是**累加**进 `.grad`,不是覆盖。历史原因是为了支持"梯度累加"(用小显存模拟大 batch 的技巧)。

但日常训练每步要的是**当前 batch 的梯度**,所以更新后必须 `param.grad.zero_()`。忘了清零,梯度越叠越大,模型直接发散。这是**全书最高频的 bug 来源**,务必养成肌肉记忆:**反向前永远先清零**(后面会变成 `optimizer.zero_grad()`)。

> 关联预备知识 [autograd](../02-chapter_preliminaries/05-autograd.md) 节的"梯度累积"——那里讲原理,这里是实战。

### 坑 3:`l.sum().backward()` —— 非标量要先求和

`backward()` 默认只对标量(一个数)求导。但这里的损失 `l` 是 `(batch_size, 1)` 的向量(每个样本一个损失)。两条出路:

- `l.sum().backward()`(本节做法):先求和成标量。`sum` 对每个分量偏导为 1,等价于"把 batch 内各样本梯度加起来"。
- `l.backward(torch.ones_like(l))`(等价写法):显式传一个全 1 的权重向量。

concise 实现用 `MSELoss(reduction='mean')` 直接返回标量,就不用手动 sum——这是框架帮你省的事之一。注意 scratch 版本里 `sgd` 手动 `/batch_size` 来"求平均",正是因为损失用的是 sum 而不是 mean。

---

## 四、训练循环:全书万能模板(必须刻进脑子)

这一节最该带走的不是公式,是**这个循环结构**。后面 MLP、CNN、RNN、Transformer 的训练循环,全是它的变体:

```
for epoch in range(num_epochs):          # 外层:把数据集扫几遍
    for X, y in data_iter(...):          # 内层:逐个小批量
        l  = loss(net(X), y)             # ① 前向:算损失
        l.backward()                     # ② 反向:自动算梯度
        optimizer.step()                 # ③ 更新:沿负梯度走一步
        optimizer.zero_grad()            # ④ 清零:为下一步准备
```

scratch 版本里 ③④ 被塞进手写的 `sgd()`,① 里多了一个 `.sum()`。下一节 concise 会把它们展开成框架的标准写法,**一一对应**。

记住这四步顺序:**前向 → 反向 → 更新 → 清零**。

---

## 五、实验结果说明了什么

3 个 epoch 后,w、b 的估计误差降到约 $10^{-4}$。意义:

- 你手搓的整套流程**真的能从噪声数据里把参数还原出来**,四要素第一次"活"了起来;
- 线性回归损失面是**凸的**(只有一个最小值),所以 3 个 epoch 就收敛得很好——**别期待后面的复杂模型也这么快**;
- 真实任务里我们不关心"还原参数",只关心"预测准不准"(**泛化**)。这里能用参数误差评估,纯粹因为数据是我们自己造的、知道真值。

---

## 六、练习题答案

### 练习 1:权重初始化为零会怎样?算法还有效吗?

**线性回归下:仍然有效。** MSE 损失(当 $\mathbf{X}$ 列满秩时)是**严格凸函数**,损失面只有一个全局最小值,从任何起点(包括全 0)出发,梯度下降都能收敛到它。第一步 $\mathbf{w}=0\Rightarrow\hat y$ 全相等 $\Rightarrow$ 损失非零 $\Rightarrow$ 梯度非零,参数就开始更新。

**但深层神经网络不行** —— 这是**对称性问题**(symmetry breaking)。若一层里所有神经元的权重都初始化成同一个值(0 或任何相同值),它们在前向算出相同输出、反向收到**完全相同的梯度**,于是每步更新完全相同 —— 所有神经元永远同步,整层等价于一个神经元,网络表达力被摧毁。所以深层网络必须**随机初始化**来打破对称(本节用 `torch.normal(0, 0.01)` 的小随机数就是这个原因)。偏置初始化为 0 没关系,因为它不涉及"多个神经元复制"的问题。

### 练习 2:电压-电流模型,autograd 能学参数吗?

**能。** 欧姆定律 $V = IR$ 恰好是**线性**关系:把电流 $I$ 当输入特征、电压 $V$ 当标签、电阻 $R$ 当要学的权重(标量),模型 $\hat V = R\cdot I$(无偏置,或带个偏置吸收系统误差)。这完全是线性回归的特例。autograd 自动算 $\partial L/\partial R$,小批量 SGD 能从 $(I,V)$ 数据里还原 $R$。

### 练习 3:能用普朗克定律测温度吗?

**理论上能,实际要小心。** 普朗克定律给出黑体辐射的光谱能量密度(按频率):

$$B(\nu, T) = \frac{2h\nu^3/c^2}{\exp\!\big(h\nu/(kT)\big) - 1}$$

它是温度 $T$ 的**强非线性**函数。只要把它写成可微的 PyTorch 表达式、把 $T$ 设成 `requires_grad=True` 的参数,autograd 就能算 $\partial B/\partial T$,用梯度下降拟合观测光谱反推 $T$。但要注意:

- **非凸**:损失面可能有局部极小,初值敏感(线性回归是凸的,没这问题);
- **数值稳定**:$T\to 0$ 时分母爆炸,$T$ 必须为正(要加约束或重参数化,如 $T=\mathrm{softplus}(\theta)$);
- **更稳的替代**:实际中常先用峰值频率配合维恩位移定律($\nu_{\max}\cdot T=\text{const}$)估 $T$。

> 启示:autograd 万能(任何可微函数都能优化),**但非线性问题远比线性问题难** —— 这正是"为什么深度学习要专门研究优化算法"。

### 练习 4:计算二阶导数会遇到什么问题?如何解决?

**问题:`backward()` 默认会释放计算图。** 算二阶导要先得出一阶导、再反向一次,但默认配置下第一次 `backward()` 后中间缓冲区已被释放,第二次报错:

```
RuntimeError: Trying to backward through the graph a second time,
but the buffers have already been freed.
```

**解决:保留 / 重建计算图。**

- 简单保留:`l.backward(retain_graph=True)`,之后还能再 backward 一次。
- 算二阶导的标准做法用 `torch.autograd.grad` 并 `create_graph=True`,让一阶导本身也带计算图、从而可再求导:

```python
x = torch.tensor([2.0], requires_grad=True)
y = x ** 3
(g,)  = torch.autograd.grad(y, x, create_graph=True)   # 一阶导 g = 3x²,仍可微
(g2,) = torch.autograd.grad(g, x)                      # 二阶导 g2 = 6x
```

**更深的层面:** 二阶导要构造"梯度的计算图",内存和算力开销显著上升;深层网络的 Hessian(二阶导矩阵)更是 $O(\text{参数数}^2)$ 大,根本存不下。所以深度学习几乎只用**一阶方法**(SGD/Adam),二阶方法(牛顿法)极少用。autograd 默认释放图,就是因为绝大多数情况你只需要一阶导。

### 练习 5:`squared_loss` 里为什么需要 `reshape`?

```python
return (y_hat - y.reshape(y_hat.shape)) ** 2 / 2
```

**防止一维 / 二维形状混用导致的错误广播。**

- `y_hat`(预测):`linreg` 返回 `matmul(X, w) + b`。$\mathbf{X}$ 是 `(batch, 2)`、$\mathbf{w}$ 是 `(2,1)` → `y_hat` 形状 **`(batch, 1)`**。
- `y`(标签):`synthetic_data` 虽已把整体 labels 做成 `(n,1)`,但 `reshape(y_hat.shape)` 是**防御性写法**,保证标签和预测形状严格一致。

**经典的坑**:若 `y` 是一维 `(batch,)` 而 `y_hat` 是 `(batch, 1)`,相减时广播规则会把 `(batch,)` 当 `(1, batch)`,与 `(batch, 1)` 广播 → 得到 **`(batch, batch)` 矩阵**!(形状 `(m,)` 与 `(m,1)` 广播结果是 `(m, m)`,这是 NumPy/PyTorch 经典陷阱。)损失瞬间放大、梯度全错。这一行 `reshape` 杜绝了这个隐患。

### 练习 6:用不同学习率观察损失下降快慢

自己改 `lr` 跑一遍,会看到:

- **lr 很小**(如 `0.001`):损失下降**极慢**,3 个 epoch 远没收敛,需要几十个 epoch。
- **lr 合适**(本节 `0.03`):损失快速、平稳下降到很低。
- **lr 偏大**(如 `0.5`):损失开始**震荡**,收敛变慢甚至不收敛。
- **lr 过大**(如 `1.0+`):损失**发散**,变 `NaN/inf` —— 步长太大,每步越过最小值、越走越远。

> 道理:学习率 = 每步走多远。凸问题(线性回归)有个"刚好"的区间,但太大照样发散。这就是为什么学习率是**最重要的超参数**,必须手调。后面优化算法章会讲动量法、Adam 等让训练对学习率更鲁棒的方法,以及学习率调度(训练中逐步减小 lr)。

### 练习 7:样本数不能被批量大小整除时,`data_iter` 行为如何?

**最后一个 batch 会小一点,不影响正确性。**

```python
batch_indices = torch.tensor(indices[i: min(i + batch_size, num_examples)])
```

`min(i + batch_size, num_examples)` 保证切片不越界。例如 1000 个样本、`batch_size=7`:$1000 = 7\times142 + 6$,所以前 142 批各 7 个,**最后一批只有 6 个**。

影响:

- 正确性没问题,所有样本都会被用到一遍。
- **轻微瑕疵**:`sgd` 里固定 `/batch_size`(除以 7),但最后那批只有 6 个样本,梯度被稍微缩小了。严格实现应除以 `len(batch_indices)`(实际批量大小)。影响极小,本节做了简化。
- 工程上,框架的 DataLoader 支持 `drop_last=True`(丢弃不完整的最后一批,保证每批等大、利于 GPU 并行),本实现选择保留。

---

## 七、下一步

进 `linear-regression-concise.ipynb`。用框架三件套——`nn.Sequential`/`nn.Linear`(模型)、`MSELoss`(损失)、`SGD`(优化器)——把手搓的 8 个零件压缩成几行。读完会建立 **scratch ↔ concise 的逐项对应**,从此能读懂任何用框架写的训练代码。
