# 线性回归(简洁实现):`linear-regression-concise.ipynb`

> 对应 notebook:`pytorch/03-chapter_linear-networks/03-linear-regression-concise.ipynb`
> 本文是**框架笔记**。代码注释已写进 notebook 各 cell,这里只讲"框架替你做了什么、scratch↔concise 的逐项对应、关键细节、练习答案"。

---

## 一、这一节的定位

[从零版](./02-linear-regression-scratch.md)用张量 + autograd 手搓了 8 个零件,目的是**看清每一步**。这一节换成**框架高层 API**(nn / optim / data 模块),把那 8 个零件压缩成几行,**目的是学会工程上怎么写**。

一句话:**从零版是"懂原理",简洁版是"会干活"**。真正的价值在二者的一一对应——看懂对应关系,你就能读懂世上任何用 PyTorch 写的训练代码。

---

## 二、scratch ↔ concise 逐项对应表(本节核心)

| 环节 | 从零版 (scratch) | 简洁版 (concise) | 框架替你做了什么 |
|---|---|---|---|
| 数据生成 | 自己写 `synthetic_data` | `d2l.synthetic_data` | 库已封装(同一个函数) |
| 数据迭代 | 手写 `data_iter`(yield + shuffle + 花式索引) | `TensorDataset` + `DataLoader` | 切批量、打乱、多进程加载、内存管理、能读磁盘 |
| 参数创建 | `w=torch.normal(..,requires_grad=True)`<br>`b=torch.zeros(..,requires_grad=True)` | `nn.Linear(2,1)` 一行 | 层自动创建 w、b 并设好 `requires_grad` |
| 前向计算 | 手写 `linreg(X,w,b)=matmul+b` | `net(X)` | 层封装了前向,参数藏在层里 |
| 参数初始化 | 创建时直接 `normal`/`zeros` | `net[0].weight.data.normal_(..)`<br>`net[0].bias.data.fill_(..)` | 提供 `normal_`/`fill_` 等原地替换方法 |
| 损失函数 | 手写 `squared_loss`(向量、带 `/2`) | `nn.MSELoss()`(标量、`mean`) | 标准损失 + `reduction` 选项 |
| 优化算法 | 手写 `sgd`(`no_grad`+更新+`zero_`) | `trainer=SGD(params,lr)`<br>`trainer.step()` / `trainer.zero_grad()` | 封装更新逻辑、自动 `no_grad`、统一管理参数 |
| 训练循环 | `l.sum().backward()` + `sgd(..)` | `zero_grad`→`backward`→`step` | 不用手动 `sum`、清零也语义化 |

结论:**框架把"数据 / 层 / 损失 / 优化器"全部模块化成可插拔的组件**。你从"写算法"变成"选件组装"。

---

## 三、训练循环四步对比(并排看最清楚)

```
从零版 (scratch)                    简洁版 (concise)
─────────────────────────────       ─────────────────────────────
l = loss(net(X, w, b), y)           l = loss(net(X), y)        # ① 前向+损失(net 自带参数)
l.sum().backward()                  trainer.zero_grad()        # ② 清零梯度
sgd([w, b], lr, batch_size)         l.backward()               # ③ 反向(简洁版 l 是标量,不用 sum)
  ├ with torch.no_grad()            trainer.step()             # ④ 更新参数
  ├ param -= lr * grad / bs
  └ param.grad.zero_()
```

- 四步顺序一致:**前向 → 清零 → 反向 → 更新**。
- 区别:从零版把 ②③④ 揉进一个 `sgd()`(其中清零在更新之后);简洁版把它们拆成三个语义清晰的调用(清零在反向之前)。两者都正确——**只要清零发生在反向之前即可**。
- 简洁版 `backward()` 前不用 `.sum()`,因为 `MSELoss` 默认返回标量(均值)。

> 这个"前向→清零→反向→更新"的模板,就是 [从零版笔记](./02-linear-regression-scratch.md)第四节那个万能模板的标准写法。以后所有模型的训练循环都是它。

---

## 四、三个关键细节(易混 / 注意)

**1. `MSELoss` 默认 `reduction='mean'` —— 返回标量**
所以简洁版 `l.backward()` 直接用,不用 `.sum()`。从零版 `squared_loss` 返回的是每个样本的损失(向量),必须 `.sum()` 才能反向。
- 代价:学习率要和"求平均"的方式匹配。本节两者都用 `lr=0.03`,是因为从零版 `sgd` 里 `/batch_size` 已把 sum 平均化、等价于 mean。
- 严格细节:`nn.MSELoss` 没有 `/2`,而从零版 `squared_loss` 有 `/2`,所以 `MSELoss` 的梯度是从零版的 **2 倍**。常数倍不影响最优解(只影响等效学习率),凸问题下都收敛——这正是练习 1 要讨论的。

**2. 为什么初始化要用 `.data`?**
`net[0].weight.data.normal_(..)` 里的 `.data` 取的是"不带梯度信息"的底层张量。`normal_`/`fill_` 是**原地修改**,若直接对带 `requires_grad` 的张量做,会破坏 autograd 跟踪。初始化阶段计算图还没建,走 `.data` 是安全的;训练中要改参数值也应走 `.data` 或 `torch.no_grad()`。

**3. `nn.Linear` 的 weight 形状是 `(out, in) = (1, 2)`**
和从零版的 `w=(2,1)` **互为转置**。`nn.Linear` 内部算的是 $\mathbf{X}\mathbf{W}^\top + b$。所以验证参数时(cell `aa7cef5a`)要 `w.reshape(true_w.shape)` 才能和 `true_w` 对齐比较。

---

## 五、简洁版的真正价值(为什么后面都用它)

线性模型下,简洁版省的代码有限。但模型一旦变复杂(几十层、自定义结构),从零版那种"手动管 w/b、手动写前向"根本不可行。简洁版让你**只关注"用哪些层组装",不关注"层内部怎么算"**。

从下一章(多层感知机)开始,**所有模型都用简洁写法**。本节是这种写法的入门。

---

## 六、练习题答案

### 练习 1:总损失换成平均值,学习率怎么改?

平均损失 = 总损失 / batch_size,所以平均损失的梯度也是总损失梯度的 $1/\text{batch\_size}$。

要保持更新步长 $w \leftarrow w - \eta \cdot \text{grad}$ 不变,用平均值时学习率要**乘以 batch_size**:

$$\eta_{\text{mean}} = \eta_{\text{sum}} \times \text{batch\_size}$$

反过来,从 mean 换回 sum,学习率除以 batch_size。

> 本节恰好印证这一点:从零版用 `sum`(在 `sgd` 里手动 `/batch_size`),简洁版用 `mean`,两者学习率都是 `0.03` 且效果一致——因为"sum + 手动 /batch_size"≈"mean"。

补充:`nn.MSELoss` 无 `/2`、从零版 `squared_loss` 有 `/2`,严格相差 2 倍,属常数倍差异,不影响最优解。

### 练习 2:框架提供哪些损失 / 初始化?用 Huber 损失替代

**损失函数**(`torch.nn`):`MSELoss`(均方)、`L1Loss`(绝对值)、`CrossEntropyLoss`(分类用,后面 softmax)、`BCELoss`/`BCEWithLogitsLoss`(二分类)、`HuberLoss`、`SmoothL1Loss`、`NLLLoss` 等。

**初始化方法**(`torch.nn.init`):`normal_`、`uniform_`、`zeros_`、`ones_`、`constant_`、`xavier_uniform_`/`xavier_normal_`(Xavier,适合 tanh 等)、`kaiming_uniform_`/`kaiming_normal_`(He,适合 ReLU)等。

**用 Huber 替代**:`loss = nn.HuberLoss(delta=σ)`(或等价的 `nn.SmoothL1Loss(beta=σ)`)。题目给的公式就是 Huber 形式:小误差用平方(光滑、稳)、大误差用线性(抗异常值)。

> Huber 的意义连接 [01 理论笔记](./01-linear-regression.md)第四部分:**损失 = 隐含的噪声假设**。MSE 假设高斯噪声、`L1Loss` 假设拉普拉斯噪声,而 Huber 是二者的折中——数据里既有常规波动、又可能混入异常值时最稳。

### 练习 3:如何访问线性回归的梯度?

`backward()` 之后,梯度存在各参数的 `.grad` 属性里:

```python
# 反向后访问(假设刚执行过 l.backward())
print(net[0].weight.grad)   # 权重梯度
print(net[0].bias.grad)     # 偏置梯度

# 或遍历所有参数
for param in net.parameters():
    print(param.grad)
```

**时序陷阱**:必须在 `l.backward()` 之后、下一次 `zero_grad()` 之前访问。`step()` 只用梯度更新参数、不清零;真正清零的是 `zero_grad()`。所以训练循环里若想观察某步梯度,要在 `step()` 之后、下一轮 `zero_grad()` 之前看,否则是 `None` 或已被清零。

---

## 七、下一步

线性回归(回归任务)的三节(理论 → 从零 → 简洁)闭环完成。接下来进入本章第二大块——**softmax 回归(分类任务)**:`softmax-regression.ipynb`。它和线性回归共享同一套训练骨架(四要素 + 训练循环模板),只是模型输出和损失换成"概率 + 交叉熵"。会明显感受到:换了四要素的两个槽,骨架纹丝不动。
