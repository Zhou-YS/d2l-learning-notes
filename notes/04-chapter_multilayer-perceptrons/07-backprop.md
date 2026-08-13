# 前向传播、反向传播和计算图:`backprop.ipynb`

> 对应 notebook:`pytorch/04-chapter_multilayer-perceptrons/07-backprop.ipynb`
> **本节是纯理论,notebook 只有正文无代码格**——所以这份笔记是本节的唯一产出(没有代码注释)。教材已把单隐藏层 MLP(+L2)的前向/反向推导写完整,这里不照抄,只讲"直觉、维度自检、为什么训练吃内存、易卡点、完整练习答案"。

---

## 一、这节的定位

前面每一节都在调 `l.backward()`,却从没讲它**到底干了什么**。这节正面回答:

> **`backward()` = 按链式法则,沿着计算图从输出往输入逆序算梯度,并复用前向传播存下来的中间值。**

一句话抓住全节:**前向传播一边算结果、一边把中间变量存起来;反向传播用链式法则逆序求梯度时,直接拿来用,避免重复计算——代价是要占内存**。

这也是下一节 [08 数值稳定性与初始化](./08-numerical-stability-and-init.md)(梯度消失/爆炸)的直接前置:反向传播里梯度是**层层相乘**传回来的,乘很多次 <1 或 >1 的数,就会消失或爆炸。

---

## 二、前向传播:算结果 + 存中间值

单隐藏层 MLP(无偏置,带 L2),对单样本 $\mathbf{x}\in\mathbb{R}^d$:

| 步骤 | 式子 | 形状 |
|---|---|---|
| 隐藏层预激活 | $\mathbf{z}=\mathbf{W}^{(1)}\mathbf{x}$ | $\mathbb{R}^h$ |
| 隐藏激活 | $\mathbf{h}=\phi(\mathbf{z})$ | $\mathbb{R}^h$ |
| 输出 | $\mathbf{o}=\mathbf{W}^{(2)}\mathbf{h}$ | $\mathbb{R}^q$ |
| 数据损失 | $L=l(\mathbf{o},y)$ | 标量 |
| 正则项 | $s=\tfrac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_F^2+\|\mathbf{W}^{(2)}\|_F^2)$ | 标量 |
| 目标函数 | $J=L+s$ | 标量 |

**前向做两件事**:① 算出这些值;② **把它们存起来**(尤其 $\mathbf{x},\mathbf{z},\mathbf{h}$ 这些中间变量),留给反向用。

---

## 三、计算图(教材那张图的文字版)

```
   x ──W¹──► z = W¹·x ──φ──► h = φ(z) ──W²──► o = W²·h ──l(·,y)──► L
                                                                          │
   W¹ ─────────────────────────────────────────┐   (正则)               │
                                               ▼                       │
   W² ───────────────────────────────────► s = (λ/2)(‖W¹‖²+‖W²‖²) ──► (+) ──► J = L + s
```

- **正方形=变量,圆圈=操作符**;箭头是数据流(前向往右往上)。
- 关键结构:$\mathbf{W}^{(1)},\mathbf{W}^{(2)}$ 各有**两条**路径连到 $J$——一条经数据损失 $L$,一条经正则项 $s$。这决定了反向时它们的梯度是**两条路径相加**(见下)。

---

## 四、反向传播:链式法则逆序 + 维度自检(本节最该过的一关)

反向从 $J$ 出发,逐个往回算。**每一步 = 上游传来的梯度 × 本层的局部导数**。下面把教材推导配上**维度自检**(形状对上才算对):

| 梯度 | 公式 | 形状自检 |
|---|---|---|
| $\partial J/\partial L$、$\partial J/\partial s$ | $=1,\;1$($J=L+s$) | 标量 |
| $\partial J/\partial\mathbf{o}$ | $=\partial L/\partial\mathbf{o}$ | $\mathbb{R}^q$ ✓ |
| $\partial J/\partial\mathbf{W}^{(2)}$ | $=(\partial J/\partial\mathbf{o})\,\mathbf{h}^\top+\lambda\mathbf{W}^{(2)}$ | $\mathbb{R}^{q\times h}$ ✓(两条路径相加) |
| $\partial J/\partial\mathbf{h}$ | $={\mathbf{W}^{(2)}}^\top(\partial J/\partial\mathbf{o})$ | $\mathbb{R}^h$ ✓(**注意是 $\mathbf{W}^{(2)}$ 的转置**) |
| $\partial J/\partial\mathbf{z}$ | $=(\partial J/\partial\mathbf{h})\odot\phi'(\mathbf{z})$ | $\mathbb{R}^h$ ✓(**逐元素乘**) |
| $\partial J/\partial\mathbf{W}^{(1)}$ | $=(\partial J/\partial\mathbf{z})\,\mathbf{x}^\top+\lambda\mathbf{W}^{(1)}$ | $\mathbb{R}^{h\times d}$ ✓ |

形状校验示例:$\partial J/\partial\mathbf{W}^{(2)}$ 应与 $\mathbf{W}^{(2)}$ 同形 $\mathbb{R}^{q\times h}$;$(\partial J/\partial\mathbf{o})\in\mathbb{R}^q$ 乘 $\mathbf{h}^\top\in\mathbb{R}^{1\times h}$ 得 $\mathbb{R}^{q\times h}$ ✓。**会自检形状,推导就不容易错。**

---

## 五、四个关键直觉(易卡点讲透)

### 1. `prod` 运算符是什么?——别被名字吓到

教材用 $\text{prod}(\mathsf{A},\mathsf{B})$ 表示"做必要的转置/换位后,把两个雅可比乘起来"。本质就是**链式法则里的乘法**,只是因为张量形状各异,要适当转置让矩阵乘能对上。对向量 = 矩阵乘;对高维张量 = 对应维度缩并。**它不是新运算,是"形状兼容的链式乘法"的统一记号。**

### 2. 前向左乘 $\mathbf{W}$,反向右乘 $\mathbf{W}^\top$

前向 $\mathbf{o}=\mathbf{W}^{(2)}\mathbf{h}$(权重**左乘**激活);反向 $\partial J/\partial\mathbf{h}={\mathbf{W}^{(2)}}^\top(\partial J/\partial\mathbf{o})$(梯度**右乘**权重的转置)。这是全神经网络最经典的模式:**前向乘 $\mathbf{W}$,反向乘 $\mathbf{W}^\top$**。记牢它,后面 RNN/CNN 的反向都遵循。

### 3. 逐元素激活 → 反向是 $\odot$(Hadamard 积)

激活 $\phi$ 是逐元素的,所以它的导数也是逐元素乘:$\partial J/\partial\mathbf{z}=(\partial J/\partial\mathbf{h})\odot\phi'(\mathbf{z})$。**这里 $\phi'(\mathbf{z})$ 需要 $\mathbf{z}$ 的值——正是前向存下来的中间变量**。ReLU 的 $\phi'$ 非 0 即 1、sigmoid 的 $\phi'\leq0.25$,差异就在这个 $\odot$ 上(为下节梯度消失埋伏笔)。

### 4. 一个参数有多条路径 → 梯度相加

$\mathbf{W}^{(2)}$ 同时影响 $L$(经 $\mathbf{o}$)和 $s$(正则直接含 $\|\mathbf{W}^{(2)}\|^2$),所以 $\partial J/\partial\mathbf{W}^{(2)}$ = 数据路径梯度 $+$ 正则路径梯度 $\lambda\mathbf{W}^{(2)}$。**多分支汇聚到同一参数,梯度相加**——这是计算图求导的基本规则,也解释了 [05 权重衰减](./05-weight-decay.md) 里"梯度同时来自数据损失和惩罚项"。

---

## 六、训练:前向与反向相互依赖、交替进行

一次训练迭代 = **前向 → 反向 → 更新**,循环往复:

- **前向**用**当前参数**($\mathbf{W}^{(1)},\mathbf{W}^{(2)}$ 的最新值)算出中间值($\mathbf{z},\mathbf{h},\mathbf{o}$...)并存下来。
- **反向**用这些**中间值**算出参数的梯度。比如 $\partial J/\partial\mathbf{W}^{(2)}$ 需要 $\mathbf{h}$、$\partial J/\partial\mathbf{W}^{(1)}$ 需要 $\mathbf{x}$ 和 $\phi'(\mathbf{z})$。
- **更新**用梯度改参数,下一轮前向又用新参数...

**前向依赖反向给的新参数,反向依赖前向给的中间值**——两者咬合,缺一不可。

---

## 七、注意点(why & 工程后果)

### 1. 反向传播不是新算法,就是"链式法则 + 复用中间值"

autograd(`l.backward()`)自动建计算图、存中间值、逆序链式求导。手推反向是为了**理解**,实战永远让框架做。

### 2. **训练比推理吃内存**——这是最重要的工程后果

- 推理:前向算完一层就能丢一层的中间值,只留当前需要的;**不算梯度、不存全图**。
- 训练:必须**保留所有中间变量**($\mathbf{x},\mathbf{z},\mathbf{h},\mathbf{o}$...)直到反向完成。
- 中间值大小 $\approx$ **(网络深度 × 批量大小)**。所以**更深网络 + 更大批量**最易触发 **OOM(out of memory)**。

### 3. 三个省内存手段(本书后续会用到)

- **`with torch.no_grad()` / `.eval()`**:推理时不建图、不存中间值(本节训练循环里评估阶段就用)。
- **`detach()`**:切断梯度流,把张量从计算图剥离(不在反传路径上的就不存)。
- **梯度检查点(gradient checkpointing)**:用**时间换空间**——不存全部中间值,反向时按需**重算**部分前向。训练慢一些但能塞下更大的模型/批量。

### 4. 反向传播重复利用前向中间值 = 避免重复计算

如 $\partial J/\partial\mathbf{z}$ 需要 $\phi'(\mathbf{z})$,而 $\mathbf{z}$ 前向就算过了。存下来直接用,不必重算。这是反传"快"的原因,也是"费内存"的原因——**时间省了,空间花了**。

### 5. 为下一节铺路:梯度是层层相乘传回来的

反向每穿一层就把上游梯度乘一次局部导数。穿 $L$ 层 = 连乘 $L$ 次。若每层局部导数 $<1$(如 sigmoid 的 $\leq0.25$)→ $0.25^L\to0$(**梯度消失**);若 $>1$ → 爆炸。这正是 [01-mlp 理论](./01-mlp.md) 里"ReLU 导数非 0 即 1、不随深度衰减"的数学根源,也是 [08 节](./08-numerical-stability-and-init.md) 的主题。

---

## 八、练习题答案(完整)

### 练习 1:标量函数 $f$ 的输入 $\mathbf{X}\in\mathbb{R}^{n\times m}$,$\partial f/\partial\mathbf{X}$ 维度多少?

**与 $\mathbf{X}$ 同形:$n\times m$**。标量函数对矩阵的梯度,其第 $(i,j)$ 个元素是 $\partial f/\partial X_{ij}$,逐元素对应,故与输入矩阵同形。(这是 autograd 里"梯度和参数同形状"的来源。)

### 练习 2:给隐藏层加偏置 $\mathbf{b}$(不正则化 $\mathbf{b}$)

**(a) 计算图**:在 $\mathbf{z}$ 节点前多一个加法节点,输入 $\mathbf{W}^{(1)}\mathbf{x}$ 和 $\mathbf{b}$;$\mathbf{b}$ 是叶子参数,但**不连到正则项 $s$**(只 $\mathbf{W}^{(1)},\mathbf{W}^{(2)}$ 连 $s$)。

**(b) 前向**:$\mathbf{z}=\mathbf{W}^{(1)}\mathbf{x}+\mathbf{b}$($\mathbf{b}\in\mathbb{R}^h$,广播),其余 $\mathbf{h},\mathbf{o},L,s,J$ 同原文。$s$ 不含 $\mathbf{b}$。

**(b) 反向**(只列出变化项):
- $\partial J/\partial\mathbf{b}=\partial J/\partial\mathbf{z}$(因为 $\partial\mathbf{z}/\partial\mathbf{b}=\mathbf{1}$;$\partial J/\partial\mathbf{b}\in\mathbb{R}^h$,与 $\mathbf{b}$ 同形)。**批量时要对 batch 维求和**(广播的逆)。
- $\partial J/\partial\mathbf{W}^{(1)}$、$\partial J/\partial\mathbf{W}^{(2)}$ **不变**(加 $\mathbf{b}$ 不改变 $\mathbf{z}$ 对 $\mathbf{W}^{(1)}$ 的导数;$\mathbf{b}$ 不在 $s$ 里,无正则项)。
- $\partial J/\partial\mathbf{b}$ **只有数据路径、无 $+\lambda\mathbf{b}$**(因为没正则化它)——这正是 [05 节](./05-weight-decay.md)"偏置不衰减"的数学体现。

### 练习 3:训练 vs 预测的内存占用

- **预测**:只需保留**当前一层**的输入/输出,算完即释放;不存梯度。内存 $\approx$ 最大单层中间值。可用 `no_grad()` 进一步省去建图开销。
- **训练**:要存**全部中间变量**($\mathbf{x},\mathbf{z},\mathbf{h},\mathbf{o},L,s$)+ 全部**参数** + 全部**梯度**(与参数同形的副本)。对批量 $B$,中间值部分 $\propto B$。
- **量级**:对本网络,中间变量按样本计约 $d+h+h+q$;参数 $hd+qh$;梯度同参数。训练内存 $\approx$ 预测的(深度相关倍数)$+$ 参数梯度副本,**显著大于预测**——所以"训练时 OOM、推理时不 OOM"很常见。

### 练习 4:想算二阶导数,计算图会怎样?耗时?

- **计算图变化**:需要**保留反向过程本身形成的计算图**,在其上再求一次导。PyTorch 用 `backward(..., create_graph=True)` 实现。
- **耗时**:一次一阶反向 $\approx$ 一次前向的成本;二阶 = 在一阶反向图上**再反向一次** $\approx$ 又一次反向,所以**约为一阶的 2~3 倍**(具体看实现)。
- **内存**:也要存反向过程的中间值,**内存大增**。
- **实战**:深度网络参数量 $P$ 极大,Hessian 是 $P\times P$,根本存不下,所以**几乎不用纯二阶方法(牛顿法)**;多用一阶 SGD/Adam,或拟牛顿/共轭梯度等近似。二阶导主要用于研究或小模型。

### 练习 5:计算图太大单 GPU 装不下

**(a) 划分到多 GPU**(模型并行 model parallelism):
- **层间划分(流水线并行)**:把网络的不同层放不同 GPU,前向时中间值按层跨 GPU 传递。
- **层内划分(张量并行)**:把单层的大矩阵(如 $\mathbf{W}$)切到多 GPU 上分块算。
- 实现上每个 GPU 只存自己那部分的参数和中间值,通过通信(NCCL/all-reduce 等)同步。

**(b) 与小批量训练(数据并行 data parallelism)的优缺点**:
- **数据并行**:每 GPU 拿**不同样本**算、各自前向反向、再聚合梯度。优点:简单、GPU 利用率高;缺点:**单 GPU 仍要装下整个模型+中间值**,装不下就得换模型并行。
- **模型并行**优点:能装下**单个 GPU 装不下的超大模型**、批量可保持;缺点:**GPU 间通信开销大**(中间值跨卡传)、**利用率难打满**(层间有串行依赖,后层等前层)、编程复杂。
- **权衡**:数据并行是首选(简单高效);模型并行(及混合并行)是模型太大装不下时的**不得已手段**。现代大模型训练多用"数据并行 + 张量并行 + 流水线并行"的混合方案。

---

## 九、下一步

反向传播的原理讲清了:链式法则逆序 + 复用前向中间值。下一节 [08-numerical-stability-and-init](./08-numerical-stability-and-init.md) 立刻用这套机制解释**为什么深网络难训**——梯度在反传时层层相乘,导致**消失或爆炸**;并给出对策:**合理的参数初始化**(Xavier/He)从源头控制每层梯度的尺度。本节是 08 的直接前置。
