# 延后初始化:`deferred-init.ipynb`

> 对应 notebook:`pytorch/05-chapter_deep-learning-computation/03-deferred-init.ipynb`
> **这节 PyTorch 版原本没有一行代码**(教材演示的是 MXNet 静态图的机制,被删空)。我补了一个 `LazyLinear` 演示 cell(`ec9f81d5`)填上 PyTorch 的对应物。本文讲"为什么这节在 PyTorch 几乎不存在、Lazy 机制怎么补上"。

---

## 一、为什么这节在 PyTorch 版"几乎不存在"

教材讲的**延后初始化**(deferred initialization)是这样的场景:
- 定义网络架构时**不指定输入维度**,
- 框架先不建参数,
- 等数据第一次通过网络时,再**据输入推断**每层形状、才真正初始化参数。

这套机制是**静态图框架**(MXNet/Gluon)的天然产物:先声明计算图结构(维度可缺),后编译执行。教材的演示代码全基于此。

但 PyTorch 是**动态图**——边跑边建图,层在 `__init__` 时就**必须**根据 `in_features` 立即创建参数(`nn.Linear(20,3)` 一写完,`(3,20)` 的权重就存在了)。**没有"延后"这回事**,所以教材的演示在 PyTorch 版无法复现,被删空,只剩文字。

> 呼应 [01 节](./01-model-construction.md):动态图"边跑边建图"既是 forward 里能写控制流的原因,也是"无需延后初始化"的原因——同一枚硬币的两面。

---

## 二、PyTorch 的延后初始化 = `Lazy` 模块(`nn.LazyLinear`)

教材成书时 PyTorch 还没有这个机制,2019 年(Python API 重构后)才引入 `nn.LazyLinear` / `nn.LazyConv2d` / `nn.LazyBatchNorm2d` 等"Lazy 模块",正是为了补上"数据驱动推断维度"的能力。真跑演示:

| 时刻 | `in_features` | weight 类型 |
|---|---|---|
| `LazyLinear(3)` 刚构造 | `0`(未知) | **`UninitializedParameter`**(占位,无真实数据) |
| 第一次 `lazy(x)` 之后 | `20`(据 x 推断) | **`Parameter`**,shape `(3,20)` |

机制:`UninitializedParameter` 是个"占位参数",第一次前向时,模块据输入张量的最后一维推断 `in_features`,然后**就地 materialize** 成真实 `Parameter`(走默认初始化)。这之后它就和普通 `Linear` 无异。

---

## 三、维度不匹配:立即报错(不延后、不静默)

动态图的另一面是**严格**:`nn.Linear(5,3)` 喂入 7 维数据,**当场报错**,不会"延后"着等、也不会静默吞掉:
```
mat1 and mat2 shapes cannot be multiplied (2x7 and 5x3)
```
这比静态图"延迟到编译/运行才暴露"更早失败,调试更直接。

---

## 四、什么时候用 Lazy

- **懒得手算第一层输入维度**:很深的网络里,把第一层写成 `LazyLinear` 让框架自己推断。
- **快速搭原型**:改输入形状时不用回过头改第一层。
- **代价/限制**:Lazy 只能"延后**一次**";第二次前向的维度必须和第一次一致;且序列化(`state_dict`)时若没 materialize 会出问题——生产代码里多数仍显式写维度。

---

## 五、练习题答案(结合 Lazy 机制)

### 练习 1:指定第一层输入尺寸但不指定后续层,会立即初始化吗?
PyTorch 里**每层都要给 `in/out`**,不存在"只给第一层"。但用 **Lazy 链**可层层推断:
```python
net = nn.Sequential(nn.LazyLinear(8), nn.ReLU(), nn.LazyLinear(1))
net(torch.rand(2, 20))   # 第一层据 20 推断 → 第二层据 8 推断 → 全部 materialize
```
第一次前向后,所有 Lazy 层的 `in_features` 都被推断、参数都初始化。

### 练习 2:指定不匹配的维度会怎样?
**立即报错**(见第三节演示)。PyTorch 不延后、不静默修正,`mat1 and mat2 shapes cannot be multiplied` 直接抛出。

### 练习 3:输入维度不同时要怎么做?
线性层一旦 materialize,输入维度就**固定**了,再换维度会报错。要让网络接受变长输入,得靠**对维度不敏感的结构**:卷积层(滑动窗口,对 H/W 不挑)+ 全局池化(把任意 H×W 压成固定向量)再接线性层——这是 CNN/Transformer 处理变长图像/序列的通用套路。提示说的"参数绑定"([02 节](./02-parameters.md))在 PyTorch 是同一 `Linear` 实例复用,维度仍须一致,不能直接解决变维输入。

---

## 六、下一步:第 4 节「自定义层」

03 这节轻量带过(动态图使然)。第 4 节([04-custom-layer.md](./04-custom-layer.md),待写)回到重点:**自己造一个带参数的层**——会用到 01 的"自定义块"和 02 的"参数管理"两套工具,把它们合起来。还会引出 `nn.Parameter`(手动注册参数)和 `register_buffer`(注册常量)。
