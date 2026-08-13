# 微积分(导数、偏导数、梯度、链式法则):`calculus.ipynb`

> 对应 notebook:`pytorch/02-chapter_preliminaries/04-calculus.ipynb`
> 本文是**框架笔记**,不复述 notebook 已有的定义/法则/代码,只讲"为什么、注意点、体系位置"。

---

## 一、这一节在整本书里的位置

预备知识一章是**工具箱**。微积分这一节是**优化(SGD)的数学引擎**:SGD 的每一步 = "算梯度 → 沿负梯度方向走一小步"。不理解导数/梯度,下一章 `linear-regression-scratch.ipynb` 里的那行梯度更新公式就是黑箱。

一条主线贯穿全书:

> **损失函数 $L(\text{参数})$ 是一个标量 → 求它的梯度 → 沿负梯度更新参数**

本节就是为这条主线**补齐数学**:一元怎么求导(导数)、多元怎么求导(偏导数 + 梯度)、复合函数怎么求导(链式法则)。链式法则尤其关键——它直接为下一节 `autograd`(自动微分)铺路:autograd 干的事,就是把链式法则自动化。

---

## 二、四个要点,只讲"为什么 / 注意点"

### ① 导数:瞬时变化率 = 切线斜率

- **为什么需要它**:优化问题问的是"往哪个方向调参数,损失变小?"。要回答"变小/变大",必须先量化"变化率"——这就是导数。一元情形下,导数 $f'(a)$ 同时是 ① $a$ 处的瞬时变化率,② $a$ 处切线的斜率。这两个解释是一回事。
- **注意点(极限的定义)**:导数是极限 $\lim_{h\to 0}\frac{f(x+h)-f(x)}{h}$,不是差商本身。notebook 里那串 `h=0.1, 0.01, ...` 让数值逼近 2,只是为了**亲眼看到极限过程**,不是证明——别把它当推导。
- **易错点**:符号 $D$、$\frac{d}{dx}$、$\frac{dy}{dx}$ 全是同一个意思(微分算子)。d2l 后面偶尔写 $D_x f$,别被新符号吓到。

### ② 偏导数:把别的变量"冻住"

- **为什么需要它**:真实损失函数依赖成百上千个参数(每个权重都是一个变量)。要单独看"只动第 $i$ 个参数时损失怎么变",就是偏导数 $\frac{\partial f}{\partial x_i}$。
- **操作上的本质**:求 $\frac{\partial f}{\partial x_i}$ = 把 $x_i$ 以外的**所有变量当常数**,然后按一元求导做。会一元求导就会偏导,没有新东西。
- **易错点(记号)**:偏导用**弯的** $\partial$(如 $\frac{\partial f}{\partial x_i}$),一元导数用**直的** $\mathrm{d}$(如 $\frac{\mathrm{d}f}{\mathrm{d}x}$)。混写在数学上不严谨,但平时口语常混——心里区分即可:多变量用 $\partial$,单变量用 $\mathrm{d}$。

### ③ 梯度:把偏导数"打包成向量"——本节真正的核心

- **它是什么**:把 $f$ 对所有变量的偏导数拼成一个向量 $\nabla f = [\frac{\partial f}{\partial x_1},\ldots,\frac{\partial f}{\partial x_n}]^\top$。仅此而已——**梯度不是新运算,是"偏导数的容器"**。
- **方向的意义(踩坑高频)**:
  - 梯度 $\nabla f(\mathbf{x})$ 指向 **$f$ 增长最快**的方向;
  - **负梯度** $-\nabla f(\mathbf{x})$ 指向 **$f$ 下降最快**的方向;
  - 所以 SGD 才写 $\mathbf{w}\leftarrow\mathbf{w}-\eta\nabla L$——沿负梯度走 = 让损失掉得最快。
  - 这一点是整本优化内容的基石,务必记牢。**别把"梯度方向"和"下降方向"搞反。**
- **notebook 给的几条向量求导公式**:$\nabla_{\mathbf{x}}\mathbf{A}\mathbf{x}=\mathbf{A}^\top$、$\nabla_{\mathbf{x}}\|\mathbf{x}\|^2=2\mathbf{x}$ 等。这些后面推导线性回归解析解、设计损失函数的梯度时会直接用到,**当成"对照表"先收下**,用到时回来查。注意 $\nabla_{\mathbf{x}}\mathbf{x}^\top\mathbf{A}\mathbf{x}=(\mathbf{A}+\mathbf{A}^\top)\mathbf{x}$ 这种,**$\mathbf{A}$ 对称时才化简成 $2\mathbf{A}\mathbf{x}$**——不要无脑记 $2\mathbf{A}\mathbf{x}$。
- **维度自检**:输入 $\mathbf{x}\in\mathbb{R}^n$,输出标量,则 $\nabla f\in\mathbb{R}^n$——**梯度和输入同形状**。后面写 autograd 时张量的 `.grad` 形状必须和参数张量一致,出 bug 时第一反应就是查形状。

### ④ 链式法则:为下一节 autograd 铺路

- **为什么需要它**:深度网络 = 多层函数复合($y=f(g(h(x)))$ 这种)。直接对最外层求导不可能,但**逐层拆**就能算。链式法则就是"复合函数求导的乘法律"。
- **单变量**:$\frac{\mathrm{d}y}{\mathrm{d}x}=\frac{\mathrm{d}y}{\mathrm{d}u}\cdot\frac{\mathrm{d}u}{\mathrm{d}x}$。直觉:变化率相乘(两层放大率相乘)。
- **多变量(更接近真实网络)**:$\frac{\partial y}{\partial x_i}=\sum_j\frac{\partial y}{\partial u_j}\frac{\partial u_j}{\partial x_i}$——**对所有中间变量求和**。
- **和 autograd 的关系(承上启下)**:下一节 PyTorch 的 `autograd` 就是把每个算子记成计算图上的一个节点,**反向传播时按链式法则从输出一路乘回输入**。手工推链式法则这一节,是为了理解 autograd 在背后做的事,而不是让你以后手算。

---

## 三、几个非显然的点(容易略读,但重要)

1. **导数存在 ≠ 函数在该点可微到任意阶**。本节只讨论一阶可微,后面优化里"动量""牛顿法"要用到二阶信息。
2. **梯度下降的"最快"是局部的**:某一点的负梯度只是**该点邻域内**下降最快的方向,不是全局最优方向。所以 SGD 才会"震荡、卡在局部最小"。别误以为"沿梯度走一定能到全局最小"。
3. **notebook 的 plot 函数那一大段不是微积分**:那是 d2l 封装的画图工具(本书所有可视化都用它),纯工具代码。理解它的智能输入归一化逻辑(单条/多条、有 x/无 x 都能处理)对以后看图有帮助,但**和微积分无关**,别在它上面花时间。真正和微积分相关的是最后那张图:函数 + 切线 = "导数 = 斜率"的可视化。

---

## 四、练习题答案

### 练习 1:画 $y=f(x)=x^3-\tfrac{1}{x}$ 及其在 $x=1$ 处的切线

**求导**:$f'(x)=3x^2+\dfrac{1}{x^2}$(注意 $-\dfrac{1}{x}=-x^{-1}$ 的导数是 $+x^{-2}=\dfrac{1}{x^2}$,**正负号易错**)。

**在 $x=1$ 处**:$f(1)=1-1=0$,$f'(1)=3+1=4$。

**切线方程**(点斜式):$y-f(1)=f'(1)(x-1)$,即 $y=4x-4$。

```python
# 已用 E:\Anaconda3\envs\d2l\python.exe 验证
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def f(x):  return x**3 - 1/x
def df(x): return 3*x**2 + 1/x**2   # 解析导数

# 数值验证 f'(1)
h = 1e-7
print((f(1+h)-f(1))/h, df(1))       # → 4.000000 4   ✓

x = np.arange(0.1, 3, 0.05)
plt.plot(x, f(x), label=r'$f(x)=x^3 - 1/x$')
plt.plot(x, 4*x - 4, '--', label=r'切线 $y=4x-4$ (x=1)')
plt.scatter([1], [0], color='red', zorder=5)
plt.xlabel('x'); plt.ylabel('y'); plt.legend(); plt.grid(True)
plt.ylim(-5, 25)
```

运行结果:$f(1)=0$,$f'(1)$ 数值 $\approx 4.000000$、解析 $=4$,切线为 $y=4x-4$,在 $(1,0)$ 处与曲线相切。

---

### 练习 2:求 $f(\mathbf{x})=3x_1^2+5e^{x_2}$ 的梯度

对每个变量分别求偏导(另一个当常数):

$$\frac{\partial f}{\partial x_1}=6x_1,\qquad \frac{\partial f}{\partial x_2}=5e^{x_2}$$

$$\boxed{\;\nabla f(\mathbf{x})=\begin{bmatrix}6x_1\\[2pt]5e^{x_2}\end{bmatrix}\;}$$

数值验证(中心差分,误差 $\sim10^{-9}$):$x=(2,0)$ 处解析 $=[12,\,5]$,数值 $=[12,\,5]$,吻合。

---

### 练习 3:求 $f(\mathbf{x})=\|\mathbf{x}\|_2$ 的梯度

$\|\mathbf{x}\|_2=\sqrt{x_1^2+x_2^2+\cdots+x_n^2}$,对 $x_i$ 求偏导:

$$\frac{\partial f}{\partial x_i}=\frac{1}{2\sqrt{\sum x_j^2}}\cdot 2x_i=\frac{x_i}{\|\mathbf{x}\|_2}$$

$$\boxed{\;\nabla f(\mathbf{x})=\frac{\mathbf{x}}{\|\mathbf{x}\|_2}\quad(\mathbf{x}\neq\mathbf{0})\;}$$

**注意点(两处坑,务必写清楚)**:

1. **$\mathbf{x}=\mathbf{0}$ 处不可导**。$\|\cdot\|_2$ 在原点像尖顶($\sqrt{\ }$ 在 0 处斜率无穷),梯度不存在。notebook 代码里 `x/norm` 在 $x=0$ 时会得到 `nan`——这也提醒你:**算梯度前要排除零向量**,否则数值爆炸。
2. **几何意义**:梯度 $\dfrac{\mathbf{x}}{\|\mathbf{x}\|}$ 是**单位向量**,指向 $\mathbf{x}$ 的方向(径向向外)。这说明范数"在径向增长最快",符合直觉。
3. **和 $\|\mathbf{x}\|^2$ 的区别**:notebook 给的 $\nabla_{\mathbf{x}}\|\mathbf{x}\|^2=2\mathbf{x}$ 是**平方范数**(无根号、处处可微);而本题是**未平方的范数**(有根号、原点不可导)。两者只差一个平方,梯度公式和可微性都不同,**别混**。

数值验证($x=(3,4,0)$,$\|\mathbf{x}\|=5$):解析 $=[0.6,0.8,0]$,数值同,误差 $\sim10^{-11}$。

---

### 练习 4:写出 $u=f(x,y,z)$,$x=x(a,b)$,$y=y(a,b)$,$z=z(a,b)$ 的链式法则

这是多元链式法则的标准形式。$u$ 最终是 $(a,b)$ 的函数,对 $a$、$b$ 各做一次"对所有中间变量求和":

$$\boxed{\;
\frac{\partial u}{\partial a}=\frac{\partial f}{\partial x}\frac{\partial x}{\partial a}+\frac{\partial f}{\partial y}\frac{\partial y}{\partial a}+\frac{\partial f}{\partial z}\frac{\partial z}{\partial a}
\;}$$

$$\boxed{\;
\frac{\partial u}{\partial b}=\frac{\partial f}{\partial x}\frac{\partial x}{\partial b}+\frac{\partial f}{\partial y}\frac{\partial y}{\partial b}+\frac{\partial f}{\partial z}\frac{\partial z}{\partial b}
\;}$$

**要点 / 注意**:

- **结构**:每个式子都是"外层 $f$ 对某个中间变量的偏导 × 该中间变量对自变量的偏导,再对所有中间变量($x,y,z$)求和"。这就是 notebook 那条多变量链式法则公式套到具体 3 个中间变量、2 个自变量的情形。
- **口诀**:**"沿计算图的每条路径相乘,再相加"**。这就是反向传播(autograd)在做的——从 $u$ 出发,沿每条路径把偏导连乘累加回 $a$、$b$。
- **几何/线性代数视角**(进阶):若记雅可比矩阵 $J_{f}=\begin{bmatrix}f_x&f_y&f_z\end{bmatrix}$,$J_{(x,y,z)\to(a,b)}=\begin{bmatrix}x_a&x_b\\y_a&y_b\\z_a&z_b\end{bmatrix}$,则 $\begin{bmatrix}u_a&u_b\end{bmatrix}=J_f\cdot J_{(x,y,z)\to(a,b)}$——**链式法则 = 雅可比矩阵相乘**。这正是 autograd 用矩阵运算批量实现的原理。

---

## 五、下一步

理论到这里。接着进 `autograd.ipynb`:PyTorch 用计算图 + 链式法则,把本节这套手算流程**自动化**——你只要写前向 `forward`,它自动算出每个参数的梯度。本节练习 4 的"沿路径相乘再相加",到那时会变成代码里的一行 `loss.backward()`。
