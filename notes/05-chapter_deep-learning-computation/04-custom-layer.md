# 自定义层:`custom-layer.ipynb`

> 对应 notebook:`pytorch/05-chapter_deep-learning-computation/04-custom-layer.ipynb`
> 本文是**框架笔记**。教材两个自定义类的代码不再照抄,逐行注释已写进 **8 个 code cell**;这里讲"为什么自定义层=01块+02参数的合体、形状约定的反例、`.data` 断梯度的坑(真跑铁证)、练习题答案"。承接 [01 层和块](./01-model-construction.md)、[02 参数管理](./02-parameters.md)、[03 延后初始化](./03-deferred-init.md)。

---

## 一、定位:第 5 章的"合体应用"

前 3 节分开学了两套工具:
- [01](./01-model-construction.md):**自定义块**——继承 `nn.Module`,写 `__init__`+`forward`,靠 `_modules` 注册表拼装。
- [02](./02-parameters.md):**参数管理**——`Parameter` 对象、`.data`/`.grad`、初始化、共享。

这节把它们**合起来**:自己造一个**带可训练参数的层**。灵魂动作只有一个——`nn.Parameter(张量)`,它是 02 讲的注册机制的**手动触发开关**。

---

## 二、无参层(CenteredLayer):门槛低到只需 forward

```python
class CenteredLayer(nn.Module):
    def __init__(self): super().__init__()
    def forward(self, X): return X - X.mean()
```

要点:
- 和 01 的自定义块**写法完全一样**(继承 Module + forward),甚至更简单——没有子层、没有参数。
- **无参也能当层用**:它能进 `Sequential`、能被 `net(X)` 调、输出均值严格归零(实测 `Y.mean()=0`)。
- 这说明一件重要的事:**自定义层和官方 `nn.Linear` 地位完全平等**——只要满足 Module 接口,框架不分"亲生的"和"用户写的"。所以后面任何框架没有的层,你都能自己造。

> 呼应 01:它不注册任何 `_parameters`/`_modules`,但仍是合法的 Module。注册表是"让参数/子层被发现"的机制,不是"成为 Module"的前提。

---

## 三、带参层(MyLinear):`nn.Parameter` 是手动开关(核心)

```python
class MyLinear(nn.Module):
    def __init__(self, in_units, units):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_units, units))
        self.bias   = nn.Parameter(torch.randn(units,))
    def forward(self, X):
        return F.relu(torch.matmul(X, self.weight.data) + self.bias.data)  # ⚠ .data 有坑,见五
```

**`nn.Parameter(张量)` 做了三件事**(这就是 02 节 Parameter 对象的"手动创建"方式):
1. 把普通 `tensor` 升级成 `Parameter`(tensor 的子类);
2. 自动 `requires_grad=True`(要算梯度);
3. 赋值给 `self` 时,被 `__setattr__` 钩子登记进 `_parameters` 注册表 → **被优化器发现、被 `state_dict()` 保存、随 `.to(device)` 搬运**。

没有这层包装,`self.weight = torch.randn(...)` 就只是个普通属性(01 节的 `rand_weight` 就是反例),训练时被无视。**`nn.Parameter` 是"我要这个张量参与训练"的声明。**

---

## 四、形状约定的反例:MyLinear 是 (in, out),官方 Linear 是 (out, in)

教材的 MyLinear:
- `weight.shape = (in_units, units)` = **(in, out)**
- forward 用 `X @ weight`(**不转置**)

但官方 `nn.Linear`([02 节刚补的形状约定](./02-parameters.md)):
- `weight.shape = (out_features, in_features)` = **(out, in)**
- forward 用 `x @ W.T + b`(**转置**)

**两者正好相反!** 实测对照:`MyLinear(5,3).weight` 是 `(5,3)`,而 `nn.Linear(5,3).weight` 是 `(3,5)`。

**为什么都能跑**:手写自定义层时,权重形状和 forward 的矩阵乘法只要**自洽**就行——
- 选 (in,out) → forward 写 `X @ W`(d2l 的写法,直观,和数学 `Wx` 的行向量化一致)
- 选 (out,in) → forward 写 `X @ W.T`(官方写法,转置一次)

**坑在混用**:自己写的层若用 (in,out),和官方 Linear 串在一起,看 `state_dict()` 时一个 `(out,in)` 一个 `(in,out)`,极易读反维度。**建议:自己写也遵循官方的 (out,in) 约定**,统一心智模型。记忆口诀仍是 [02 节](./02-parameters.md)那句:`nn.Xxx(in,out)` 的权重 → (out, in),输出在前。

---

## 五、`.data` 断梯度的坑(教材瑕疵,真跑铁证)

教材 forward 写的是 `torch.matmul(X, self.weight.data) + self.bias.data`——带了 `.data`。这是个**会害死训练**的坑。真跑对照(2026-08-13 PyCharm MCP):

| 写法 | 输出 `requires_grad` | 反向传播 | `weight.grad` | 训练时权重 |
|---|---|---|---|---|
| 用 `.data`(教材) | **False** | **直接抛错** `element 0 does not require grad` | 永远 None | **永不更新** |
| 不用 `.data`(正确) | True | 正常 | 范数 2.1555 | 正常更新 |

**原因**:`.data` 取的是 Parameter 的裸数值,**断开 autograd 图**。输入 X 本身不带梯度,weight/bias 又被 `.data` 摘掉 → 输出 `requires_grad=False` → 连 `backward()` 都跑不起来,更别提更新权重。

> 教材这层只做前向演示(`linear(torch.rand(...))`),没走训练循环,所以坑没暴露。**你一旦拿它去 `loss.backward()`,立刻翻车。**

**正确写法**(去掉 `.data`):
```python
def forward(self, X):
    return F.relu(torch.matmul(X, self.weight) + self.bias)
```

> `.data` 什么时候才用:**绕过 autograd 手动改参数值**时(如 02 节自定义初始化 `weight.data *= mask`),**不是**在 forward 里读参数时。读参数参与计算,永远直接用 Parameter 本身。
> 现代 PyTorch 更推荐用 `with torch.no_grad():` 替代 `.data` 改值——`.data` 容易误用(正是本节这个坑),官方已不鼓励。

---

## 六、注意点(易错清单)

1. **`nn.Parameter` 才是参数**,裸 `tensor` 赋给 self 不参与训练(01 的 rand_weight 反例)。
2. **forward 里读参数别加 `.data`**——加了就断梯度,训练废掉(见五)。`.data` 只用于"绕过 autograd 改值",且现代写法更推荐 `torch.no_grad()`。
3. **权重形状两种约定都合法,但要自洽**:weight 形状 ↔ forward 的 `@`/`@.T` 必须配对;和官方层混用时最好统一 (out,in)。
4. **自定义层和官方层地位平等**,只要满足 Module 接口,Sequential/优化器/state_dict 都一视同仁。
5. **`super().__init__()` 不能省**(01 讲过),否则 `nn.Parameter` 赋值时 `_parameters` 还没初始化,登不进去。

---

## 七、练习题答案(2026-08-13 PyCharm MCP 真跑)

### 练习 1:二次型降维层 $y_k = \sum_{i,j} W_{ijk}\, x_i x_j$

参数是个 3 阶张量 `W: (out, in, in)`,forward 用 einsum 双线性型:
```python
class QuadraticLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.W = nn.Parameter(torch.randn(out_features, in_features, in_features))
    def forward(self, X):                 # X:(batch,in) -> (batch,out)
        return torch.einsum('kij,bi,bj->bk', self.W, X, X)
```
真跑:`QuadraticLayer(3,2)` 喂 `[1,2,3]` → shape `(1,2)`;einsum 结果 `-23.6392` 与逐项手算 $\sum_{i,j} W_{0ij}x_i x_j$ **allclose=True**。

这是**二次型/双线性特征层**——把输入的二次项 $x_i x_j$ 当特征,是多项式神经网络、二阶统计特征(如协方差池化)的基础。它对输入是**二次**的(不像 Linear 是一次),表达力更强但参数量 $O(in^2 \cdot out)$ 也大。

### 练习 2:傅里叶系数前半层

实信号的频谱是共轭对称的,后半系数是前半的复共轭(冗余),所以"前半"= 正频率半谱。直接用 `torch.fft.rfft`(专为实序列设计,只返回非冗余部分):
```python
class FFTFrontHalf(nn.Module):
    def __init__(self): super().__init__()
    def forward(self, X):
        return torch.fft.rfft(X, dim=-1)[:, :X.shape[-1]//2]
```
真跑:`(2,8)` 实序列 → `(2,4)` **复数**张量(complex64,含幅值和相位)。`rfft` 对长度 8 返回 5 个系数(`n//2+1`),再取前 `n//2=4` 个即"严格前半"(丢掉 Nyquist 频点)。

意义:把时域信号变成频域特征,是信号/音频/振动分析里的标准操作;作为神经网络预处理层,可让后续层直接在频谱上学习。

---

## 八、下一步:第 5 节「读写」

4 节学会了造层、管参数。第 5 节([05-read-write.md](./05-read-write.md),待写)讲怎么把训练好的参数/整个模型**存盘、加载**——`state_dict()` + `torch.save`/`load`,正好用到这节 `nn.Parameter` 进 state_dict 的机制。训练中断恢复、模型部署都靠它。
