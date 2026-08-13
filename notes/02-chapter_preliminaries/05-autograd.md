# 自动求导 (autograd):`autograd.ipynb`

> 对应 notebook:`pytorch/02-chapter_preliminaries/05-autograd.ipynb`
> 本文是框架笔记,**不复述** notebook 已有的定义/代码/推导,只讲"为什么、注意点、在体系中的位置"。

---

## 一、这一一节在整本书里的位置

- 上一节(微积分)是**理论**:告诉你梯度是什么、链式法则怎么用。
- 这一节是**工程**:框架用**计算图 + 链式法则**替你把梯度算出来。**你不再手算导数,只需描述前向计算。**
- 上一章说线性回归只能用 SGD,是因为没解析解;而 SGD 需要梯度——**这节就是后面所有模型能被训练的前提**。从这节起:你写 forward,框架帮你 backward。

记住一句话:**autograd 把"求导"从数学题变成了 API 调用。**

---

## 二、几个关键认知点(只讲非显然的)

### ① 计算图 + 反向传播 = autograd 的本质

- **为什么需要"图"**:深度学习模型是一连串嵌套运算。只有把每一步运算记下来(谁 × 谁 + 谁),才能用链式法则从输出端一路拆回每个参数。
- **"反向传播"在 autograd 里的含义**:从输出(标量)开始,沿计算图**反向**,逐节点用链式法则填每个参数的偏导。
- **`grad_fn`**:每个张量都挂着"我是怎么算出来的"——这是计算图留在张量上的痕迹。notebook 里 `y` 显示 `grad_fn=<MulBackward0>`,就是在说"我是一次乘法的输出"。

### ② `requires_grad`:告诉框架"谁是要训练的参数"

- **默认张量不跟踪**,因为不是所有张量都需要梯度(输入数据、标签、很多中间量都不需要)。
- 一旦 `requires_grad=True`,由它派生出来的所有张量**自动**也被跟踪——计算图自动向前延伸。
- 这就是为什么模型参数 `nn.Parameter` 默认 `requires_grad=True`,而输入 `X`、标签 `y` 不需要。**叶子节点**这个概念以后会用到:你显式创建的张量是叶子,反向传播结束后只有叶子的 `.grad` 被保留。

### ③ 梯度默认累加 —— 全节最大的踩坑点

- `backward()` 算出的梯度**不清零会累加**(不是覆盖)到 `x.grad` 上。
- **为什么这么设计**:方便把多个 loss / 多次 mini-batch 的梯度"加起来"再更新(某些算法如梯度累积、GAN 需要这个语义)。
- **代价**:每个 `backward()` 前必须 `x.grad.zero_()`,否则梯度越积越大、训练发散。这是写训练循环**最容易忘的一行**。
- notebook 每次演示前都先 `x.grad.zero_()`,就在反复强调这一点。

### ④ 非标量 `y` 的反传:必须先 `sum()` 或传 `gradient`

- `backward()` 默认只能对**标量**反传(因为 loss 总是标量)。
- 当 `y` 是向量/张量时,必须 `y.sum().backward()` 或 `y.backward(gradient=torch.ones_like(y))`。
- **为什么**:数学上"向量对向量的导数"是矩阵(雅可比),PyTorch 不替你猜怎么把它降回向量,而要你**显式指定用什么权重加权**(即 `gradient` 参数)。深度学习里 99% 的场景就是"批内各样本偏导之和",用 `sum` / `ones` 即可。

### ⑤ `detach()` / `with torch.no_grad()`:把计算移出图外

- **`detach()`**:返回一个**值相同、但脱离计算图**的新张量,梯度不再经它回流。
  - notebook 演示 `z = u * x`(其中 `u = y.detach()`),反传得到 $z$ 对 $x$ 的导数 = $u$,而不是 $3x^2$——因为 $u$ 被当成了常数。
  - 典型用途:① 把中间值当常数;② 从计算图中"取"一个值去做日志/监控而不影响训练;③ 截断梯度流(BPTT、对抗样本生成)。
- **`with torch.no_grad()`**:整个代码块都**不建图**,更快更省内存。**评估指标、显式更新参数时必用**。否则一次验证就在白白建图、占显存。
- 区别:`detach()` 切的是**单个张量**;`no_grad()` 切的是**一段代码区域**。

### ⑥ Python 控制流(if / while / for)也能求导 —— autograd 的杀手锏

- 不像 TensorFlow 1 那种**静态图**,PyTorch 是**动态图(eager)**:每次前向真实跑一遍 Python,**边跑边记录本次实际经过的运算**。
- 所以 `if`/`while`/`for` 怎么走,框架就记什么;**哪条分支被实际执行,梯度就只沿那条分支走**。
- 后果:**同一份代码不同输入会产生不同计算图**。这是 PyTorch 调试方便的根本原因,也是"define-by-run"的含义。
- notebook 的 `f(a)`:不同 $a$ 走不同分支、$k$ 值不同,但每个具体 $a$ 处都是分段线性的 $f(a)=k\cdot a$,梯度就是 $k$——所以能用 `a.grad == d/a` 验证。

---

## 三、训练循环里 autograd 的标准四段式(预告 `scratch` 一节)

```python
# 后面所有模型的训练循环,核心永远是这四步:
optimizer.zero_grad()       # ① 清零梯度(对应本节的 x.grad.zero_())
l = loss(net(X), y)         # ② 前向算 loss(autograd 自动建图)
l.backward()                # ③ 反传填 .grad(只能对标量)
optimizer.step()            # ④ 用 .grad 更新参数
```

本节讲的是 ②③ 的底层机制。等你写到 `linear-regression-scratch.ipynb`,这四步就会真实跑起来。

---

## 四、易错 / 踩坑清单(本节最大的实战价值)

| 错误操作 | 现象 | 解决 |
|---|---|---|
| 忘了 `requires_grad=True` | `x.grad` 是 `None`,`backward()` 没反应 | 创建时指定,或 `x.requires_grad_(True)` |
| 忘了 `grad.zero_()` | 梯度越累越大,训练发散 | 每次 `backward()` 前 `zero_()` |
| 对非标量直接 `backward()` | `RuntimeError: grad can be implicitly created only for scalar outputs` | `y.sum().backward()` 或传 `gradient=` |
| 二次 `backward()` 不 `retain` | `RuntimeError: Trying to backward through the graph a second time` | 第一次时加 `retain_graph=True` |
| 评估 / 推理不 `no_grad()` | 白建图、占显存、慢 | `with torch.no_grad():` 包住 |

---

## 五、练习题答案

### 练习 1:为什么计算二阶导数比一阶导数开销更大?

**(1) 计算量**层面:一阶导只需"前向建图 + 一次反向";二阶导要在反向时**把反向过程本身也建成一张计算图**(这要求 `create_graph=True`),再对这张新图再做一次反向。

**(2) 内存**层面:一阶导反传时框架可以边算边释放中间张量(所以默认 `retain_graph=False`);二阶导为了对一阶导再求导,必须**保留前向 + 一阶反传的全部中间结果**,内存占用从 $O(\text{前向})$ 变为 $O(\text{前向}+\text{反传})$,通常涨好几倍。

**(3) 结论**:二阶导($\nabla^2$ / Hessian)在深度学习里**几乎不用**——参数量 $d$ 一大,Hessian 是 $d\times d$,不可承受。优化算法里只在一阶梯度上做文章(SGD、Adam 都是),原因之一就是这。

> **演示**(已用 conda 环境验证):$y=x^3$ 在 $x=2$ 处,`create_graph=True` 算一阶,再反传算二阶。
> 一阶 $\frac{dy}{dx}=3x^2=12$,二阶 $\frac{d^2y}{dx^2}=6x=12$。

### 练习 2:连续两次 `backward()` 会发生什么

**(1) 默认行为(不 `retain_graph`)**:第一次 `backward()` 后,框架为了省内存**立即释放计算图**;第二次 `backward()` 直接报错:

```
RuntimeError: Trying to backward through the graph a second time
(or directly access saved tensors after they have already been freed ...)
```

**(2) 加 `retain_graph=True`**:两次都能跑,但 `.grad` **默认累加**——值会变成两倍。已验证:

```
第一次 backward 后  x.grad = [0., 4., 8., 12.]   (= 4x)
第二次 backward 后  x.grad = [0., 8., 16., 24.]   (= 8x,两倍)
```

**(3) 教训**:① 要跑两次得 `retain_graph=True`;② 跑第二次前若想要"干净的梯度",还得 `x.grad.zero_()`。

### 练习 3:把控制流例子里的标量 `a` 改成随机向量/矩阵会怎样

**(1) 控制流本身没问题**:`b.norm()`、`b.sum()` 都返回标量,能正常进 `while` / `if`;返回值 `d` 与 `a` 同形状。

**(2) 但 `d.backward()` 会报错**——因为 `d` 不是标量:

```
RuntimeError: grad can be implicitly created only for scalar outputs
```

**(3) 修正**:`d.sum().backward()` 或 `d.backward(gradient=torch.ones_like(d))`。

**(4) 梯度仍然等于 `d / a`**(逐元素)。已验证(取三维随机向量):

```
a = [-0.1051, -0.9165,  1.0952]
d = [-107.60, -938.51, 1121.52]
d.sum().backward() 后  a.grad = [1024., 1024., 1024.]
d / a                  = [1024., 1024., 1024.]   # 完全相等
```

**原因**:对每个分量 $i$ 都满足 $d_i = k_i \cdot a_i$($k_i$ 是该分量处的分段常数,本题里 $k_i=1024$),所以 $\partial d_i/\partial a_i = k_i = d_i/a_i$,与标量情形完全一致。

### 练习 4:自设计一个控制流求导例子

**设计**:$f(x) = \begin{cases} x^2 & x > 1 \\ x & x \le 1 \end{cases}$

**解析**:$x>1$ 时 $f'(x)=2x$;$x\le 1$ 时 $f'(x)=1$。

```python
def g(x):
    if x > 1:
        return x * x
    else:
        return x
```

**验证**(conda 环境实跑):

| $x$ | $f(x)$ | autograd $f'(x)$ | 解析期望 | 一致? |
|---|---|---|---|---|
| 0.5 | 0.50 | 1.00 | 1 | ✓ |
| 2.0 | 4.00 | 4.00 | $2x=4$ | ✓ |
| -1.0 | -1.00 | 1.00 | 1 | ✓ |
| 3.0 | 9.00 | 6.00 | $2x=6$ | ✓ |

**分析**:
- 分段点 $x=1$ 处 $f$ 连续但**不可导**(左导 1、右导 2)。autograd 只反映"本次前向实际走的那条分支"的导数,所以**不会报错**,但拿到的只是单侧导数。这是动态图的特性:梯度跟着实际执行路径走。
- 实用启示:写带控制流的网络时,**别让参数正好落在分段点上**,否则梯度会"跳"。

### 练习 5:$f(x)=\sin(x)$,画 $f(x)$ 和 $\dfrac{df}{dx}$ 的图像,**不准用** $f'(x)=\cos(x)$

**思路**:让 autograd 替我们求导。取一组 $x$,做前向 $y=\sin(x)$,然后 `y.sum().backward()`,**`x.grad` 就是每个点处的导数**——从头到尾没出现 $\cos$。

```python
import torch
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']      # 中文
plt.rcParams['axes.unicode_minus'] = False

x = torch.linspace(-3.14, 3.14, 200, requires_grad=True)
y = torch.sin(x)
y.sum().backward()              # 把整批的偏导之和反传 -> 等价每点各自求导
dfdx = x.grad                   # 形状与 x 相同, dfdx[i] = cos(x[i])

plt.plot(x.detach().numpy(), y.detach().numpy(),  label=r'$f(x)=\sin(x)$')
plt.plot(x.detach().numpy(), dfdx.numpy(),        label=r'$df/dx$(autograd)', ls='--')
plt.xlabel('x'); plt.legend(); plt.grid(alpha=0.3)
plt.show()
```

**数值验证**(已实跑):autograd 得到的 `dfdx` 与解析 $\cos(x)$ 的最大绝对误差为 **$0.0$**——曲线完美重合($\sin$ 的导数确实就是 $\cos$,但这里我们**让框架算出来,而不是手写** $\cos$)。

**关键点**:`y.sum().backward()` 这个技巧以后会反复用——"对一个批量同时求每个分量各自的导数"的标准写法。

---

## 六、下一步

进 `linear-regression-scratch.ipynb`。那一节你会第一次把 autograd 真正用起来:手写模型、手写 MSE、手写小批量 SGD 训练循环——本节的"四段式"会在那里活起来。**如果到时候训练发散 / 梯度异常,99% 是本节"踩坑清单"里某一条。**
