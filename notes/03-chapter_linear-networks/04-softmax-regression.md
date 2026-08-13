# softmax 回归(理论):`softmax-regression.ipynb`

> 对应 notebook:`pytorch/03-chapter_linear-networks/04-softmax-regression.ipynb`
> 本文是**框架笔记**。本节是纯理论(无代码 cell),不复述 notebook 已有的推导,只讲"为什么、注意点、与线性回归的对比、练习证明"。

---

## 一、这一节的定位

这是分类任务的理论节,和[线性回归理论](./01-linear-regression.md)**共享同一套训练骨架**。差别只有两个槽:

| 四要素 | 线性回归 | softmax 回归 |
|---|---|---|
| 模型 | 1 个输出 $\hat y=\mathbf{w}^\top\mathbf{x}+b$ | $q$ 个输出 logits $\mathbf{o}=\mathbf{W}\mathbf{x}+\mathbf{b}$,再过 **softmax** 转成概率 |
| 损失 | 平方误差 MSE | **交叉熵** |
| 数据 / 优化 / 训练循环 | —— | **完全照搬,一字不改** |

所以学这节的重点是:**为什么分类要换成 softmax + 交叉熵这两个槽**,而其余部分下一节的 scratch/concise 实现会和线性回归几乎一模一样。

---

## 二、分类 vs 回归:标签怎么表示?

回归预测**连续数值**(房价),分类预测**离散类别**(猫/鸡/狗)。

**为什么不直接用整数标签 $y\in\{1,2,3\}$?** 整数会**暗示虚假的顺序和距离**:类别 1 和 2 "差 1",1 和 3 "差 2",但"猫、鸡、狗"之间没有大小顺序。把整数标签当回归做,等于假设"类别 2 比类别 1 大",荒谬。

**独热编码(one-hot)** 才是正解:每个类别一个长度为 $q$ 的向量,只有对应位是 1。$(1,0,0)/(0,1,0)/(0,0,1)$ 两两欧氏距离都是 $\sqrt{2}$,**等距、无序**——这才符合"类别平等"。

> 例外:类别本身有自然顺序时(如年龄档 婴儿→老年),保留整数当回归是合理的。

---

## 三、softmax 运算:本质与"为什么用 exp"

线性层吐出的是 **logits**(未规范化的预测 $\mathbf{o}$),它们:① 可正可负,② 和不为 1。**直接当概率用违反概率公理**(见预备知识[概率](../02-chapter_preliminaries/06-probability.md)节)。

softmax 把 logits 变成合法概率:

$$\hat y_j = \frac{\exp(o_j)}{\sum_k \exp(o_k)}$$

**为什么是 exp(而不是别的)?** 五个理由:

1. **非负**:$\exp(\cdot)>0$,满足概率非负;
2. **和为 1**:除以总和归一化;
3. **保单调**:$\exp$ 单调递增,所以 $\arg\max_j \hat y_j = \arg\max_j o_j$ —— softmax 不改变谁赢,只改变"赢多少";
4. **放大差异**:大的 logit 概率指数级增长,模型对预测更"自信";
5. **可导 + 配合交叉熵梯度优美**(见第五节,这是最实际的原因)。

> 名字由来:softmax 是 **soft(软的)max** —— 一种"光滑的取最大值"。练习 3 会严格证明它在 $\lambda\to\infty$ 时退化为真正的 $\max$。

注意:**softmax 回归仍是线性模型**。虽然 softmax 本身非线性,但决策边界由仿射部分 $\mathbf{W}\mathbf{x}+\mathbf{b}$ 决定($\arg\max$ 不被 softmax 改变)。

---

## 四、【最关键】损失函数:交叉熵及其梯度

### 交叉熵 = 负对数似然

和线性回归"MSE = 高斯噪声下的极大似然"是**同一条逻辑链**:假设模型输出的是类别概率,做极大似然 → 最小化负对数似然 → 化简出交叉熵:

$$l(\mathbf{y},\hat{\mathbf{y}}) = -\sum_{j} y_j \log \hat y_j$$

因为 $\mathbf{y}$ 是独热向量,只有真实类别那一项 $j^*$ 为 1,所以实际上 $l = -\log \hat y_{j^*}$ —— **就是"真实类别的预测概率取负对数"**。预测越准($\hat y_{j^*}\to1$),损失越接近 0。

### 梯度的优美形式(本节最该带走的结论)

把 softmax 代入交叉熵,对 logit $o_j$ 求导:

$$\boxed{\;\partial_{o_j}\, l = \mathrm{softmax}(\mathbf{o})_j - y_j \;=\; \underbrace{\hat y_j}_{\text{预测概率}} - \underbrace{y_j}_{\text{真实标签}}\;}$$

**梯度 = 预测概率 − 真实标签**。这和线性回归的梯度 $\hat y - y$ **形式完全一样**!

这不是巧合,是指数族分布的普遍性质。它的意义:
- **形式优美**:梯度就是"预测与真实之差",直观、易算;
- **自动纠错**:预测对了($\hat y_j=y_j$)梯度为 0,预测错得越离谱梯度越大;
- **数值稳定**:不依赖 logit 的绝对大小,即使预测很自信也不会梯度爆炸/消失。

> 这正是 softmax + 交叉熵被"绑定"使用的根本原因——它们组合后的梯度形式最简洁。下一节 concise 实现用 `CrossEntropyLoss`,内部就是把这两步合在一起算的(还顺便做了数值稳定的 log-sum-exp)。

---

## 五、为什么分类用交叉熵,不用 MSE?

这是最常被问的"为什么"。三个层面:

1. **统计正确性**:交叉熵 = 类别分布的负对数似然 = 最大似然估计。这和"回归用 MSE = 高斯 MLE"是同一套原理,只是噪声/分布模型不同。
2. **梯度**:若用 MSE + softmax,梯度里会多一个 $\mathrm{softmax}'(\cdot)$ 项。当预测**饱和**($\hat y\to0$ 或 $1$)时,softmax 导数趋零 → **梯度消失 → 学习停滞**。而交叉熵的梯度 $\hat y_j - y_j$ 没有这个项,**即使预测很自信,只要错了梯度依然明显**。
3. **敏感性**:概率本身挤在 $[0,1]$,平方差异被压缩,信号弱;交叉熵的对数把"接近 0"的差异放得很大,对小概率错误更敏感。

一句话:**MSE 是为回归(连续、高斯)设计的,硬套到分类上既不统计正确,又会梯度消失**。

---

## 六、信息论直觉(理解交叉熵的另一扇窗)

notebook 用信息论重新诠释交叉熵,三个概念:

- **信息量 / 惊异**:$-\log P(j)$。事件越不可能发生,看到它越"惊讶",信息量越大。
- **熵** $H[P]=\sum_j -P(j)\log P(j)$:**用真实分布 $P$ 编码数据所需的平均最短码长**(不确定性)。
- **交叉熵** $H(P,Q)$:**主观用 $Q$ 去编码真实分布 $P$ 产生的数据时的平均惊异**。当 $Q=P$ 时最小,等于 $H(P)$。

所以最小化交叉熵 = 让**预测分布 $Q$ 逼近真实分布 $P$**。两种等价视角:

| 视角 | 说法 |
|---|---|
| 统计 | 最大化观测数据的似然(MLE) |
| 信息论 | 最小化"看到真实标签时的惊异" |

> 顺带:交叉熵 ≥ 熵,差值就是 **KL 散度** $D_{KL}(P\|Q)=H(P,Q)-H(P)\ge0$,衡量两个分布的差异。最小化交叉熵等价于最小化 KL 散度(因为 $H(P)$ 是常数)。

---

## 七、模型评估:精度(accuracy)

训练用交叉熵(可导,能优化),但**评估**用**精度**:正确预测数 / 总数。注意 accuracy 本身不可导,所以只能用来"看效果",不能直接当损失。下一节实现里会看到训练循环里同时跟踪 loss 和 accuracy。

---

## 八、练习题答案

### 练习 1:softmax 交叉熵的二阶导数 与 softmax 分布的方差

记 $p_j=\mathrm{softmax}(\mathbf{o})_j$。已知一阶导 $\partial l/\partial o_j = p_j - y_j$。

**(1) 二阶导数(Hessian)**

求 softmax 的雅可比 $\partial p_j/\partial o_i$:

$$\frac{\partial p_j}{\partial o_i} = p_j(\delta_{ij}-p_i),\qquad \delta_{ij}=\begin{cases}1,&i=j\\0,&i\ne j\end{cases}$$

所以交叉熵的 Hessian 为:

$$\frac{\partial^2 l}{\partial o_i\,\partial o_j}=p_j(\delta_{ij}-p_i)\;\Rightarrow\;\begin{cases}\text{对角}(i=j):& p_i(1-p_i)\\\text{非对角}(i\ne j):& -p_i p_j\end{cases}$$

**(2) softmax 分布的方差 / 协方差,与(1)匹配**

把 $p$ 视为类别分布,定义指示变量 $Z_j\in\{0,1\}$(样本是否属于类 $j$),则 $E[Z_j]=p_j$:

- 方差:$\mathrm{Var}(Z_j)=p_j(1-p_j)$ —— 与 Hessian 对角元 $p_i(1-p_i)$ **一致**;
- 协方差($j\ne k$,类别互斥):$\mathrm{Cov}(Z_j,Z_k)=-p_j p_k$ —— 与 Hessian 非对角元 $-p_ip_j$ **一致**。

**结论**:交叉熵损失的 Hessian 恰好等于 softmax 分布的**协方差矩阵**。这就是"二阶导数与分布方差匹配"的含义——它也说明 Hessian 半正定(协方差阵半正定),故交叉熵关于 logits 是凸的。

---

### 练习 2:等概率 $(\tfrac13,\tfrac13,\tfrac13)$ 的二进制编码

**(1) 单符号二进制编码的问题**

每个符号的最优码长 $-\log_2\tfrac13=\log_2 3\approx1.585$ 比特。但**单个二进制码字的长度必须是整数比特**:用 1 比特只能区分 2 个符号(不够分给 3 个);用 2 比特有 4 种码但只能用到 3 种(浪费)。无法做到平均 1.585 比特/符号——**单符号编码达不到熵下限**。

**(2) 更好的编码:联合编码多个独立观察**

编码**两个**独立观察:共 $3^2=9$ 种组合,各概率 $\tfrac19$,最优总长 $\log_2 9\approx3.17$ 比特,分摊到每个符号 $\approx1.585$ 比特。9 种组合可用 4 比特(16 种)覆盖,接近最优。

编码 **$n$** 个观察:$3^n$ 种组合,最优总长 $n\log_2 3$,平均每符号 $\log_2 3\approx1.585$ 比特,$n\to\infty$ 时**精确逼近熵** $\log_2 3$。

> 这就是**块编码 / 算术编码**的核心思想:**联合编码足够长的序列,平均码长能任意逼近熵**。香农信源编码定理保证了这一点。

---

### 练习 3:RealSoftMax$(a,b)=\log(e^a+e^b)$ 的证明

记 $S(a,b)=\log(e^a+e^b)$。

**(1) 证明 $S(a,b)>\max(a,b)$**

不妨设 $a\ge b$,则 $\max(a,b)=a$。因 $e^b>0$:

$$S(a,b)=\log(e^a+e^b)>\log(e^a)=a=\max(a,b).\quad\checkmark$$

**(2) 证明 $\lambda^{-1}S(\lambda a,\lambda b)>\max(a,b)$,$\lambda>0$**

设 $a\ge b$。提取公因子:

$$S(\lambda a,\lambda b)=\log\!\big(e^{\lambda a}(1+e^{\lambda(b-a)})\big)=\lambda a+\log(1+e^{\lambda(b-a)})$$

$$\lambda^{-1}S(\lambda a,\lambda b)=a+\underbrace{\tfrac1\lambda\log(1+e^{\lambda(b-a)})}_{>0\ (\text{因指数}>0,\ \lambda>0)}\;>\;a=\max(a,b).\quad\checkmark$$

**(3) 证明 $\lambda\to\infty$ 时 $\lambda^{-1}S(\lambda a,\lambda b)\to\max(a,b)$**

由(2),关键看 $\tfrac1\lambda\log(1+e^{\lambda(b-a)})$。因 $b-a\le0$:

- 若 $a>b$:$\lambda(b-a)\to-\infty$,$e^{\lambda(b-a)}\to0$,$\log(1+0)=0$,$\tfrac1\lambda\cdot0\to0$;
- 若 $a=b$:$e^0=1$,$\log2$,$\tfrac1\lambda\log2\to0$。

两种情况余项都 $\to0$,故极限 $=a=\max(a,b)$。$\checkmark$

> **物理意义**:$S$ 是 $\max$ 的**光滑近似**,参数 $\lambda$ 控制硬度——$\lambda$ 越大越接近真正的(硬)$\max$。这正是 "soft**max**" 名字的来源。

**(4) soft-min**

利用 $\min(a,b)=-\max(-a,-b)$,定义:

$$\mathrm{softmin}(a,b)=-\lambda^{-1}S(-\lambda a,-\lambda b)=-\lambda^{-1}\log(e^{-\lambda a}+e^{-\lambda b})$$

**(5) 扩展到两个以上数**

$$\mathrm{RealSoftMax}(a_1,\dots,a_n)=\log\!\Big(\sum_{i=1}^n e^{a_i}\Big)$$

这就是著名的 **log-sum-exp (LSE)**。它在机器学习里无处不在——softmax 的分母就是它,而**数值稳定的 softmax**(减去最大值再 exp)正是基于 LSE 的恒等变形 $S(\mathbf{o})=c+\log\sum e^{o_i-c}$,$c=\max o_i$。下一节 `CrossEntropyLoss` 内部就是这么做的。

---

## 九、下一步

分类理论到此。接下来三节(和线性回归一样的三段式):
1. `image-classification-dataset.ipynb` —— Fashion-MNIST 数据集(分类任务的真实图像数据);
2. `softmax-regression-scratch.ipynb` —— 从零实现,你会发现训练循环和线性回归几乎一字不差;
3. `softmax-regression-concise.ipynb` —— 简洁实现,只是把 `MSELoss` 换成 `CrossEntropyLoss`、输出层换成多输出。

骨架不变,再次验证四要素的可替换性。
