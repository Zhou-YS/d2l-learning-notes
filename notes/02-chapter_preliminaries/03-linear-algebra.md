# 线性代数:`linear-algebra.ipynb`

> 对应 notebook:`pytorch/02-chapter_preliminaries/03-linear-algebra.ipynb`
> 本文是**框架笔记**,不复述 notebook 已有的定义与代码,只讲"为什么、注意点、体系位置"。

---

## 一、这一节在整本书里的位置

预备知识章是**工具箱**:数据操作、线性代数、求导、autograd、概率。这一节是工具箱里那把**最常被拿起的扳手**。

下一节"线性回归"会写出模型 $\hat{\mathbf{y}}=\mathbf{X}\mathbf{w}+b$——这一行公式在数学上就是**矩阵-向量积 + 标量广播**;后面算损失是 **L2 范数平方**;小批量训练几乎全是 **`@`/`mm` + 广播**。所以本节学的不是孤立的数学,而是**模型与损失函数的母语**。

一句话定位:**标量/向量/矩阵/张量是"数据的形状",点积/矩阵乘/范数是"模型与损失的运算"**。这节把它们配齐。

---

## 二、要点:为什么 / 注意点

### ① "维度"一词的两个含义——最常见的混淆

notebook 提到但容易略过,**这是贯穿全书的高频坑**:

| 上下文 | "维度" 指 |
|---|---|
| 向量 / 某个**轴**的维度 | 该轴的**长度**(元素个数),即 `.shape[k]` |
| **张量**的维度 | 张量的**轴数**(阶数),即 `len(.shape)` |

例如形状 $(2,3,4)$ 的张量:**张量的维度是 3**(三个轴);**轴 1 的维度是 3**。同一个词,两种意思,只能靠上下文分。NumPy / PyTorch 文档里 `ndim` = 轴数、`dim` = 某根轴的长度,代码用属性不会含糊,**心要把这两个概念分开**。

### ② 标量/向量/矩阵/张量是同一族——靠"轴数"递进

零轴=标量、一轴=向量、二轴=矩阵、$\geq$三轴=高阶张量。**别把它们当四种东西,而是同一容器不同轴数**。这也解释为什么 PyTorch 统一叫 `Tensor`。

- **列向量约定**:数学上向量默认列向量 $\mathbf{x}\in\mathbb{R}^{n\times 1}$,但代码里就是一根轴的 1D 张量,**没有横竖之分**。要用成"列"得靠 `reshape(n,1)` 或 `unsqueeze(-1)`。
- **数据矩阵的行规约**:数据集矩阵里**一行 = 一个样本**,一列 = 一个特征。这跟"向量默认列向量"相反,但跟 `DataLoader` 按 batch 取第一批维的实践一致。记住:**模型里批数据永远是 `(batch, features...)`,最外轴是 batch**。

### ③ 转置、对称矩阵

- $(\mathbf{A}^\top)^\top=\mathbf{A}$(练习 1 证)。
- **对称矩阵 $\mathbf{A}=\mathbf{A}^\top$ 必为方阵**;后面协方差矩阵、$\mathbf{X}^\top\mathbf{X}$ 都对称——对称矩阵有实特征值、正交特征向量,是很多数值方法的基础。
- 一个万能构造:**$\mathbf{A}+\mathbf{A}^\top$ 永远对称**(练习 3),哪怕 $\mathbf{A}$ 不是方的对角线都不用管。需要"把任意矩阵对称化"时常用。

### ④ 三种"乘法"——必须分清,全书最易踩

| 写法 | 名字 | 要什么 | 例 |
|---|---|---|---|
| `A * B`(`*`) | **Hadamard 积**(逐元素) | 形状**完全相同** | $\mathbf{A}\odot\mathbf{B}$ |
| `torch.mv(A, x)` / `A @ x` | **矩阵-向量积** | $\mathbf{A}$ 列数 $=$ 向量长度 | $(m\times n)\cdot(n,)\to(m,)$ |
| `torch.mm(A, B)` / `A @ B` | **矩阵-矩阵积** | 内维相等 | $(m\times k)(k\times n)\to(m\times n)$ |

- **PyTorch 的 `@`(`__matmul__`)是万能粘合剂**:两边标量/向量/矩阵它会自动选点积 / mv / mm。方便,**但优先用语义明确的 `torch.mv` / `torch.mm` / `torch.matmul`**,代码可读性更高、出错信息更准。
- **千万不要把 Hadamard 积当成矩阵乘法**。`A*B` 形状不变,`A@B` 形状会变(且要求内维匹配);从概念到结果完全不同。
- `A @ B` 的几何/代数意义:**对 $\mathbf{B}$ 的每一列做一次矩阵-向量积**;也等价于"用 $\mathbf{A}$ 的行去配 $\mathbf{B}$ 的列"——$c_{ij}=\mathbf{a}_i^\top\mathbf{b}_j$。把它拆成"多次 mv"来记就再也不会写错形状。
- **结合律、分配律成立,交换律不成立**:$\mathbf{AB}\neq\mathbf{BA}$ 一般情况下。

### ⑤ 降维:`sum` / `mean` / `axis` / `keepdims` / `cumsum`

这是本节**最重要的实操段**,小批量求损失、归一化、聚合统计都靠它。

- **`axis=` 指定"哪根轴被吃掉"**:沿 axis=k 求和 ⇒ 输出形状里第 k 维消失。别记成"沿哪根轴算"——是"**哪根轴被压扁**"。
- **多个轴一起压**:`axis=[0,1]` 一次性压两根,等价于先压一根再压另一根。
- **`keepdims=True` 是广播搭档**:压扁后保留长度 1 的轴,形状从 $(5,4)$ 沿 axis=1 求和得到 $(5,1)$ 而不是 $(5,)$。后者跟 $(5,4)$ 相除会广播失败(练习 6 实测),前者能广播。**凡是"按行/列归一化"的场景都必须 keepdims**。
- **`mean` = `sum` / 该轴长度**;它本身没新东西,但**注意整数除法陷阱**:PyTorch 里 `.shape[0]` 是 int,某些自定义算要确保张量是浮点(`dtype=torch.float32`)再除。
- **`cumsum` 不降维**:沿轴累加,形状不变,常用于做"前缀和"——后面 RNN、累积奖励会用到。

### ⑥ 广播规则——右对齐

PyTorch 广播从**最右维**逐维对齐:

- 形状 $(5,4)$ 与 $(5,)$ → 对齐为 $(5,4)$ vs $(-,5)$ → 第 1 维 $4\neq5$ → **报错**(练习 6 的坑)。
- $(5,4)$ 与 $(5,1)$ → 第 1 维 $4$ vs $1$ 广播成 $4$,第 0 维 $5$ vs $5$ → OK。
- **直觉**:想"按行(每行内部)操作",就 keepdims 成 `(rows,1)`;想"按列"就 `(1,cols)` 或依赖一维自动补成 `(cols,)` 时的**右对齐**——后者最容易出错,**养成"显式 keepdims / reshape"的习惯**。

### ⑦ 点积的几种等价写法与意义

$$\mathbf{x}^\top\mathbf{y}=\sum_i x_i y_i=\texttt{torch.dot(x,y)}=\texttt{torch.sum(x*y)}$$

- 几何意义:$\mathbf{x}^\top\mathbf{y}=\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$。所以**点积大 = 两向量方向接近**——这是后面 attention、推荐系统相似度的根基。
- 加权和视角:$\mathbf{w}^\top\mathbf{x}$ 就是带权求和;权重和为 1 时就是加权平均。线性回归 $\hat y=\mathbf{w}^\top\mathbf{x}+b$ 用的就是这层意思。

### ⑧ 范数:测"大小"的工具,损失函数的本体

四条公理:齐次性 $f(\alpha\mathbf{x})=|\alpha|f(\mathbf{x})$、三角不等式、非负、零向量且仅零向量范数为 0。

- **$L_2$**(默认):$\|\mathbf{x}\|_2=\sqrt{\sum x_i^2}$,欧氏长度。
- **$L_1$**:$\sum|x_i|$,对**异常值更鲁棒**(单个大值只线性影响,不像 $L_2$ 被平方放大)——这就是回归用 L1 损失抗离群点的原理。
- **$L_p$** 一般化:$\left(\sum|x_i|^p\right)^{1/p}$;$p\to\infty$ 给最大值范数 $\max|x_i|$,$p\to 0$(极限)对应非零元素个数。
- **Frobenius**:把矩阵当"拉平的大向量"求 $L_2$,即 $\sqrt{\sum_{i,j}x_{ij}^2}$。`torch.norm` 默认对矩阵就是 Frobenius。
- **深度学习里更常用 $L_2$ 的平方**(避开 `sqrt`、梯度更稳):MSE 损失、权重衰减都是 $\|\cdot\|_2^2$。
- **为什么要范数**:全书目标函数几乎全是范数或其平方——MSE 是残差 $L_2$ 平方、权重衰减是 $\|\mathbf{w}\|_2^2$、L1 正则是 $\|\mathbf{w}\|_1$。**学范数 = 学怎么写损失**。

---

## 三、练习题答案

> 共 8 题。前 3 题是矩阵代数证明,4-8 题 codex 验证(已用 `E:\Anaconda3\envs\d2l\python.exe` 实跑)。

### 练习 1:证明 $(\mathbf{A}^\top)^\top=\mathbf{A}$

记 $\mathbf{B}=\mathbf{A}^\top$,则 $b_{ij}=a_{ji}$。于是

$$[(\mathbf{A}^\top)^\top]_{ij}=[\mathbf{B}^\top]_{ij}=b_{ji}=a_{ij}=[\mathbf{A}]_{ij}$$

对一切 $i,j$ 成立,所以 $(\mathbf{A}^\top)^\top=\mathbf{A}$。

**直觉**:转置是"沿主对角线翻一次面",翻两次回到原状。

### 练习 2:证明 $\mathbf{A}^\top+\mathbf{B}^\top=(\mathbf{A}+\mathbf{B})^\top$

逐元素比较:

$$[\mathbf{A}^\top+\mathbf{B}^\top]_{ij}=[\mathbf{A}^\top]_{ij}+[\mathbf{B}^\top]_{ij}=a_{ji}+b_{ji}=[\mathbf{A}+\mathbf{B}]_{ji}=[(\mathbf{A}+\mathbf{B})^\top]_{ij}$$

故两端相等。**结论**:转置与加法可交换(线性操作都如此)。

### 练习 3:$\mathbf{A}+\mathbf{A}^\top$ 总是对称的吗?为什么?

**是,对任意方阵都成立。** 证:令 $\mathbf{S}=\mathbf{A}+\mathbf{A}^\top$,利用练习 1 和练习 2,

$$\mathbf{S}^\top=(\mathbf{A}+\mathbf{A}^\top)^\top=\mathbf{A}^\top+(\mathbf{A}^\top)^\top=\mathbf{A}^\top+\mathbf{A}=\mathbf{A}+\mathbf{A}^\top=\mathbf{S}$$

满足 $\mathbf{S}^\top=\mathbf{S}$,故对称。

**实用价值**:这是把**任意方阵"对称化"的标准技巧**(非方阵则 $\mathbf{A}+\mathbf{A}^\top$ 不存在,但 $\mathbf{A}^\top\mathbf{A}$ 总是对称,常用在协方差、$\mathbf{X}^\top\mathbf{X}$ 上)。

### 练习 4:形状 $(2,3,4)$ 的 `X`,`len(X)` 输出?

**`len(X) = 2`**,即**第 0 轴(最外层轴)的长度**。代码实测:

```python
X = torch.arange(24).reshape(2, 3, 4)
len(X)        # -> 2
X.shape       # -> torch.Size([2, 3, 4])
```

### 练习 5:对任意 `X`,`len(X)` 总对应某个特定轴吗?是哪个?

**总是,对应轴 0(最外层轴),即 `X.shape[0]`。**

`len()` 在 Python 里返回对象"长度",PyTorch 把它实现为**第一维的大小**。实测多组形状:

| `X.shape` | `len(X)` | `X.shape[0]` |
|---|---|---|
| $(2,3,4)$ | 2 | 2 |
| $(5,)$ | 5 | 5 |
| $(5,4)$ | 5 | 5 |
| $(3,4,5,6)$ | 3 | 3 |

所以 "**沿第一维切片/遍历**"是 PyTorch 的核心约定——后面 `DataLoader` 沿第 0 维取 batch、`for x in dataset` 都是这条规则的体现。

### 练习 6:运行 `A / A.sum(axis=1)`,会发生什么?为什么?

**会报错**:`RuntimeError: The size of tensor a (4) must match the size of tensor b (5) at non-singleton dimension 1`。

**原因**:
- `A.shape == (5, 4)`。
- `A.sum(axis=1)` 默认 `keepdims=False`,输出形状是 $(5,)$——**轴 1 被压扁后整根轴消失,不是变成 1**。
- 做除法时 PyTorch 按广播"右对齐":$(5,4)$ 与 $(5,)$ 对齐为 $(5,4)$ vs $(-,5)$,第 1 维 $4\neq 5$ → 广播失败。

**正解**:`A.sum(axis=1, keepdims=True)` 得到 $(5,1)$,与 $(5,4)$ 对齐时第 1 维 $4$ vs $1$ 广播成 $4$,成功把每行除以该行之和(行归一化)。

```python
A / A.sum(axis=1, keepdims=True)   # 形状 (5,4),每行和为 1
```

**教训**:做"按某轴聚合后再回去广播"必加 `keepdims=True`,这是 NumPy / PyTorch 共通的高频坑。

### 练习 7:形状 $(2,3,4)$ 的张量,在轴 0、1、2 上求和,输出各是什么形状?

**规则**:沿哪根轴求和,输出形状里**那根轴就消失**。实测:

| 操作 | 输出形状 |
|---|---|
| `X.sum(axis=0)` | $(3,4)$ |
| `X.sum(axis=1)` | $(2,4)$ |
| `X.sum(axis=2)` | $(2,3)$ |
| `X.sum(axis=[0,1,2])` 或 `X.sum()` | $()$(标量) |

形象记法:$(2,3,4)$ 是个"2 张图 × 3 行 × 4 列"的长方体;沿轴 0 求和就是把 2 张图叠成 1 张,剩 $(3,4)$;其他类推。

### 练习 8:给 `linalg.norm` 喂 3 个或更多轴的张量,输出是什么?对任意形状它算什么?

**它算的是 Frobenius 范数**:把张量所有元素拉平后求 $L_2$ 范数,即

$$\|\mathsf{X}\|_F=\sqrt{\sum_{i,j,k,\ldots} x_{ijk\ldots}^{\,2}}$$

**与张量的轴数无关**——任意阶张量都等于 $\sqrt{\sum x^2}$。实测(用全 1 张量,此时等于 $\sqrt{\text{numel}}$):

| 输入形状 | numel | `linalg.norm` | $\sqrt{\text{numel}}$ |
|---|---|---|---|
| $(3,)$ | 3 | 1.7321 | 1.7321 |
| $(4,9)$ | 36 | 6.0000 | 6.0000 |
| $(2,3,4)$ | 24 | 4.8990 | 4.8990 |
| $(2,3,4,5)$ | 120 | 10.9545 | 10.9545 |

```python
torch.linalg.norm(torch.ones(2, 3, 4))        # -> tensor(4.8990)
torch.sqrt((torch.ones(2,3,4) ** 2).sum())    # -> tensor(4.8990)  等价
```

**要点**:`linalg.norm` 默认 `ord=None`,对**任意阶张量都退化为 Frobenius**(即"把张量当一维向量处理")。若想算特定维上的向量范数,要用 `dim=` 或 `ord=` 显式指定(如对一批向量分别算 $L_2$:`torch.linalg.norm(X, dim=1)`)。这正是后面 batch 损失计算里要分清"整批 Frobenius"还是"逐样本 L2 再求和"的地方。
