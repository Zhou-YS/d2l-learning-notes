# 层和块:`model-construction.ipynb`

> 对应 notebook:`pytorch/05-chapter_deep-learning-computation/01-model-construction.ipynb`
> 本文是**框架笔记**。教材的代码(MLP / MySequential / FixedHiddenMLP / NestMLP 四个类的写法)不再照抄,逐行注释已写进 **8 个 code cell**;这里只讲"为什么要有块、nn.Module 三大机制、易错点、练习题真跑答案"。

---

## 一、定位:第 5 章的"打开引擎盖"

前 4 章(尤其 [04 MLP 章](../04-chapter_multilayer-perceptrons/))你都在**用**现成层拼模型:`nn.Linear`、`nn.Sequential`,像搭积木。第 5 章把这块积木的**设计图**给你看——PyTorch 怎么把"一层""一组层""整个模型"统一成同一个东西。学完你能:**自定义层、控制参数、存读模型、上 GPU**。本章 6 节就是这个顺序。

第 1 节只解决一件事:把"`nn.Module` 是什么、为什么所有东西都是它"讲透。

---

## 二、为什么需要"块"这个抽象

单个 `nn.Linear` 太小,整个 ResNet-152 太大,中间差一层抽象:**块(block)**。

- ResNet-152 有 152 层,但它是几个"层组"(残差块)的重复。若不抽象出"层组",就得手写 152 行 `Sequential`。
- 块 = `nn.Module` 子类,可表示:单个层、一组层、整个模型。**关键:块能套块**(递归组合),`Sequential(块A, 块B)` 里 A、B 本身又可以是 `Sequential`。于是几百层的网络能用几行递归代码写出来。

一句话:块把"任意复杂的子网络"当成一个**可拼装、可复用**的零件。

---

## 三、自定义块,为什么只要 `__init__` + `forward`

写 `class MLP(nn.Module)`,只需两样:

1. `__init__`:声明子层(`self.hidden = nn.Linear(...)`)、调 `super().__init__()`。
2. `forward(self, X)`:写前向怎么算。

**反向传播、参数初始化都不用写**——前者由 autograd(02 章预备知识)自动建图,后者由 PyTorch 默认初始化兜底。这是"只需 forward"的底气:**动态图 + autograd**。

> 这是 PyTorch(动态图)和早期框架(MXNet 静态图需先声明)的核心区别之一。第 5 章第 3 节"延后初始化"在 PyTorch 版内容很少,正是因为动态图不需要那种声明机制。

---

## 四、注册机制:`_modules` 才是灵魂(本节最该懂的 why)

你写 `self.hidden = nn.Linear(20,256)`,PyTorch 怎么"知道"这一层属于你的网络?

**`__setattr__` 钩子**:给 `nn.Module` 实例赋一个 `nn.Module` 类型的属性时,它自动登记进 `self._modules`(一个 `OrderedDict`);赋一个 `nn.Parameter` 时,登记进 `self._parameters`。

这张注册表是所有魔法的根:
- `net.parameters()` —— 遍历 `_modules` 递归收集参数 → 喂优化器。
- `net.state_dict()` —— 同上 → 存模型(第 5 节)。
- `net.to('cuda')` —— 遍历注册表 → 把所有子层/参数搬 GPU(第 6 节)。
- 初始化 —— 遍历注册表逐层 init。

**所以子层必须存进 `_modules`(或用 `nn.Sequential`/`nn.ModuleList`),不能用普通 Python `list`。** 这是练习 1 的全部答案,也是最容易踩的坑。

---

## 五、`net(X)` ≠ `net.forward(X)`(易错,notebook 一笔带过)

`net(X)` 是 `net.__call__(X)` 的语法糖。`nn.Module.__call__` **不是**直接调 forward,它在 forward 前后还会跑:
- forward hooks(注册的钩子函数,用于可视化/调试),
- `_call_impl` 的其他内部逻辑。

直接调 `net.forward(X)` 会**绕过这些 hook**。多数时候结果一样,但用 hook 时(后面章节可视化会用)就会出诡异 bug。**铁律:永远 `net(X)`。**

---

## 六、参数 / 常量 / buffer 三态(承上启下,下一节细讲)

`FixedHiddenMLP` 里 `self.rand_weight = torch.rand(..., requires_grad=False)` 揭示一个区分:

|  | 例子 | 会优化? | 进 state_dict? | 随 `.to(device)`? |
|---|---|---|---|---|
| **参数** | `nn.Linear` 的 weight | 是 | 是 | 是 |
| **buffer**(规范) | `register_buffer('x', t)` | 否 | 是 | 是 |
| **普通 tensor** | `self.rand_weight = torch.rand(...)` | 否 | **否** | **否** |

教材用的 `self.rand_weight` 其实是第三种(普通 tensor),能跑但不规范——它不进 state_dict、不随模型搬 GPU。**规范写法是 `register_buffer`**(常量但要随模型走)。这个区分在第 2 节「参数管理」展开。

---

## 七、forward 里能写任意 Python(动态图的体现)

`FixedHiddenMLP.forward` 里写了 `while X.abs().sum() > 1: X /= 2` 这种控制流。它依赖**张量的运行时值**,所以计算图的形状/深度每次前向可能不同——这就是**动态计算图**:图是边跑边建的,天然支持 if/while/递归。静态图框架要先声明固定结构,做不到这种。

还演示了**权重共享**(`self.linear` 调两次 = 两处用同一套权重),这技巧后面在注意力 / 词嵌入绑定会重出江湖。

---

## 八、注意点(易错清单)

1. **`super().__init__()` 不能省**——不调,`_modules`/`_parameters` 没初始化,后面赋值登不进去,参数静默丢失。
2. **子层进 `_modules`,别进 `list`**——见练习 1。官方的 `nn.ModuleList` 是"能注册的 list"(练习 3)。
3. **`net(X)` 不要 `net.forward(X)`**——见第五节。
4. **常量用 `register_buffer`**,别随手 `self.x = tensor`(真实代码里)。
5. **两个 `nn.Module` 实例参数独立**——`net1=MLP(); net2=MLP()` 不共享权重(每次 `__init__` 新建 Linear)。

---

## 九、练习题答案(2026-08-12 PyCharm MCP 真跑)

### 练习 1:MySequential 改用 Python list 存块,会怎样?
**参数全部丢失,但前向仍能算。** 实测:
- `bad.parameters()` 个数 = **0**,`state_dict()` 键数 = **0**(子层没登记进 `_modules`)
- 但 `bad(X)` 仍输出 `(2,10)`(Python 属性能正常引用、前向逻辑没坏)

后果:优化器 `Adam(bad.parameters())` 收到空列表 → **根本不会训练**;`state_dict()` 存不出权重;`.to('cuda')` 搬不动子层。修复:用 `self._modules` 或 `nn.ModuleList`。

### 练习 2:平行块(两个块各跑一遍,输出拼接)
```python
class Parallel(nn.Module):
    def __init__(self, net1, net2):
        super().__init__()
        self.net1, self.net2 = net1, net2
    def forward(self, X):
        return torch.cat((self.net1(X), self.net2(X)), dim=1)  # 特征维拼接
```
实测:`net1` 出 10 维、`net2` 出 5 维 → 拼成 **(2, 15)**。这是 Inception 网络的雏形(多分支并行)。

### 练习 3:同一块的多个实例串成更大网络
```python
def make_block(): return nn.Linear(20, 20)
class Stack(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.blocks = nn.ModuleList([make_block() for _ in range(n)])  # 关键: ModuleList
        self.act = nn.ReLU()
    def forward(self, X):
        for b in self.blocks:
            X = self.act(b(X))
        return X
```
实测:`Stack(3)` 输出 (2,20)、参数 **6 个**(3 层 × weight+bias),各实例**独立不共享权重**。

**核心:`nn.ModuleList` 正是练习 1 的官方解**——它像 list 一样能 append/索引/遍历,但登记进 `_modules`,所以参数会被注册。类似还有 `nn.ModuleDict`、`nn.ParameterList`。

---

## 十、下一步:第 2 节「参数管理」

第 1 节讲"块怎么搭"。第 2 节([02-parameters.md](./02-parameters.md),待写)讲"块里的参数怎么**访问 / 初始化 / 共享 / 绑定**"——`net[0].state_dict()`、自定义初始化、参数共享。它会用到本节建立的 `_parameters`/`_modules` 注册表概念。
