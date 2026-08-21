# 凸性:`02-convexity.ipynb`

> 对应 notebook:`pytorch/11-chapter_optimization/02-convexity.ipynb`
> 本章理论线的主角:凸集/凸函数的定义、詹森不等式、四个关键性质、以及约束优化的三件工具(拉格朗日/惩罚/投影)。代码只有 2 张图,重心全在数学——这是给后面所有优化算法做"实验台"的一节。

---

## 一、定义

**凸集**:任意两点的连线仍在集合内,λa+(1−λ)b ∈ X。吃豆人图(缺口处连线出界)是非凸的直观形象。
- **交集保持凸**(任意多个),**并集不保持**(两个不相交凸集的连线出界);
- 深度学习的参数空间(如 R^d 或半径 r 的球)天然是凸集——凸不凸取决于**损失函数**。

**凸函数**:定义在凸集上,弦在曲线上方:
λf(x)+(1−λ)f(x') ≥ f(λx+(1−λ)x')。

notebook 的判别实验:三张图同时画曲线和弦(端点 −1.5 与 1)——
- f=0.5x²(抛物线)凸;$h = e^{0.5x}$ 凸(注意:**凸但无最小值点**,x→−∞ 时趋近 0 却取不到);
- g=cos(πx) 弦穿过曲线 → 非凸。

## 二、詹森不等式(凸性定义的概率版)

$$\sum_i \alpha_i f(x_i) \geq f\left(\sum_i \alpha_i x_i\right),\qquad E[f(X)] \geq f(E[X])$$

凸函数的期望 ≥ 期望的凸函数。应用示例(EM/聚类的理论基石):对未观测变量 Y,
$E_{Y \sim P(Y)}[-\log P(X \mid Y)] \geq -\log P(X)$——**用简单表达式给复杂表达式定下界**。变分推断、ELBO 推导全是这一步。

## 三、四个关键性质

1. **局部最小 = 全局最小**(反证法:若存在更优 x',在 x* 与 x' 的连线上取靠 x* 一侧的点,凸性给出 f(连线点) < f(x*),与局部最小矛盾)。注意两个补充:全局最小**可以不唯一**(max(|x|−1,0) 在 [−1,1] 整段都是最小)、**可以不存在**(exp(x));
2. **下水平集 S_b = {x | f(x) ≤ b} 是凸集**(凸性的直接推论)——约束优化里"保持在某个损失水平以下"的区域天然是凸的;
3. **二阶判据**:二次可微 f 凸 ⟺ Hessian 半正定(H ⪰ 0)。一维即 f''≥0;多维的证明思路是**化归**:f 凸 ⟺ 任意两点连线上的截面 g(z)=f(zx+(1−z)y) 凸,而 g'' = (x−y)ᵀH(x−y) ≥ 0 对所有 x,y 成立 ⟺ H ⪰ 0。这与 §11.1 的"驻点分类用 Hessian 特征值"正好接上:凸 = 特征值永不为负 = 永远不会出现鞍点;
4. 凸集的交是凸的(性质回归)。

## 四、约束优化三件工具

问题形如:$\min f(x)$ s.t. $c_i(x) \leq 0$。

### 1. 拉格朗日函数(精确)
$$L(\mathbf{x}, \alpha) = f(\mathbf{x}) + \sum_i \alpha_i c_i(\mathbf{x}),\quad \alpha_i \geq 0$$
物理直觉:球在盒子里,重力的梯度被墙的推力(约束梯度)抵消;不接触墙的约束 $\alpha_i = 0$。这是一个**鞍点问题**:对 $x$ 最小化、对 $\alpha$ 最大化。$L$ 的鞍点 = 原问题最优解。

### 2. 惩罚(近似,实践中最常用)
不加约束,把 $\alpha \cdot c(x)$ 折进目标函数。我们一直在用:**权重衰减 $\lambda/2 \cdot \|w\|^2$ 就是在近似执行 $\|w\|^2 - r^2 \leq 0$ 的约束**——调 $\lambda$ 相当于调允许的 $w$ 半径 $r$。教材观点:实践中**近似惩罚往往比精确满足更可靠**,且非凸问题里精确方法的性质本来就不成立。

### 3. 投影(近似,另一种)
每步更新后把参数拉回可行集:
$$\mathrm{Proj}_\mathcal{X}(\mathbf{x}) = \mathrm{argmin}_{\mathbf{x}' \in \mathcal{X}} \|\mathbf{x} - \mathbf{x}'\|$$
即最近点。我们也一直在用:**§8.5 的梯度裁剪 g·min(1, θ/|g|) 就是把梯度投影到半径 θ 的 L2 球上**。L1 球上的投影则产生稀疏权重向量。注意投影一般**不保方向**(L2 球恰好保,菱形 L1 球不保)。

## 五、练习题答案

**练习 1(验证凸性只需查边界/顶点)**:
(1) 只查边界点充分:若边界上任意两点的连线都在集合内,任一内点 a 与任一点 b 的连线必然先经过边界(沿 b→a 方向延伸交边界于 c)。内点 a 与 c 之间全在集合内(内点的邻域性质+凸组合连续性),而 b 到 c 的段已由边界-边界情形覆盖。对有界闭集(紧集)该论证完备;严格表述需集合是闭的或取闭包。
(2) 只查顶点充分(针对**多面体/多边形**,即有限个半平面之交):多面体的任何边界点都是顶点的凸组合,顶点对的连线在集合内 ⟹ 由凸集交性质与凸组合的传递性,所有点对的连线都在内。注意此条只对多面体类集合成立,对圆盘这样的光滑边界集合没有顶点可用。

**练习 2(Lp 球的凸性)**:取 x, y 满足 $\|x\|_p, \|y\|_p \leq r$,$\lambda \in [0,1]$。对每个坐标 $|\lambda x_i + (1-\lambda)y_i| \leq \lambda|x_i| + (1-\lambda)|y_i|$(三角不等式),于是
$$\|\lambda \mathbf{x} + (1-\lambda)\mathbf{y}\|_p = \left(\sum_i |\lambda x_i + (1-\lambda) y_i|^p\right)^{1/p} \leq \left(\sum_i (\lambda|x_i| + (1-\lambda)|y_i|)^p\right)^{1/p} \leq \lambda\|\mathbf{x}\|_p + (1-\lambda)\|\mathbf{y}\|_p \leq r$$
第二步是范数自身的三角不等式(|·|_p 是范数当且仅当 p≥1,这正是 p≥1 条件的来源;p<1 时单位球内凹、非凸——教材菱形图 p=1 是凸的极端,p=2 圆,p→∞ 方块,全凸)。

**练习 3(max(f,g) 凸、min(f,g) 非凸)**:
- max 凸:h(λx+(1−λ)x') = max(f(·), g(·)) ≤ max(λf(x)+(1−λ)f(x'), λg(x)+(1−λ)g(x')) ≤ λ·max(f(x),g(x)) + (1−λ)·max(f(x'),g(x')) = λh(x)+(1−λ)h(x')。第一个 ≤ 用 f、g 各自的凸性(max 取的两边分别成立),第二个用 max(a+b) ≤ max(a)+max(b) 逐项放大。
- min 非凸的反例:f(x)=x², g(x)=(x−2)²,min 在 x=1 处出现一个**尖峰**(值为 1>0),而 min(0)=min(2)=0——三个点 (0,0),(1,1),(2,0) 违反凸性(中点函数值高于端点插值)。直觉:min 是"下包络",凸函数的交叠处会戳出尖。

**练习 4(log-sum-exp 凸)**:$f(x) = \log \sum_i \exp(x_i)$。一维截面法:任取 x, y 与 λ,记 $a_i = \exp(x_i)$,$b_i = \exp(y_i)$。
$$f(\lambda\mathbf{x}+(1-\lambda)\mathbf{y}) = \log\sum_i a_i^{\lambda} b_i^{1-\lambda} \underset{\text{Hölder}}{\leq} \log\left[\left(\sum_i a_i\right)^{\lambda}\left(\sum_i b_i\right)^{1-\lambda}\right] = \lambda f(\mathbf{x}) + (1-\lambda) f(\mathbf{y})$$
中间一步是 Hölder 不等式($\sum a^{\lambda} b^{1-\lambda} \leq (\sum a)^{\lambda} (\sum b)^{1-\lambda}$)。这就是 Softmax 归一化因子的对数——它凸意味着 cross-entropy 里 log-sum-exp 部分是凸的(对 logits),加上线性的 −y·log_softmax 项后整个损失凸(对线性输出层而言)。

**练习 5(线性子空间凸)**:x, y 满足 Wx=b, Wy=b ⟹ W(λx+(1−λ)y) = λWx+(1−λ)Wy = b。仿射集(比凸更强的性质:整条直线都在内)。

**练习 6(子空间投影是线性映射)**:b=0 时 X={x|Wx=0} 是 W 的零空间(正交于 W 的行空间)。投影到线性子空间的公式 $\mathrm{Proj}(x) = Mx$,其中 $M = I - W^{\top}(W W^{\top})^{-1} W$($W$ 行满秩时)。验证:①$Mx \in X$——$W(Mx) = Wx - W W^{\top}(W W^{\top})^{-1} Wx = 0$;②$x - Mx = W^{\top}(W W^{\top})^{-1} Wx$ 落在行空间,与零空间正交,故 $Mx$ 是 X 中离 x 最近的点(正交分解唯一性)。

**练习 7(带精确余项的泰勒展开)**:$f(x+\epsilon) - f(x) - \epsilon f'(x) = \int_0^{\epsilon} (\epsilon - t)\, f''(x+t)\, dt$(对 f' 的积分余项做分部积分/直接用积分中值定理)。f'' 连续时,由积分中值定理存在 $\xi \in [0, \epsilon]$ 使 $\int_0^{\epsilon} (\epsilon-t) f''(x+t)\,dt = f''(x+\xi) \cdot \int_0^{\epsilon} (\epsilon-t)\,dt = (\epsilon^2/2) f''(x+\xi)$。这就是凸性证明中有限差分 $f(x+\epsilon)+f(x-\epsilon)-2f(x) \approx \epsilon^2 f''$ 的严格版本。

**练习 8(投影非扩张性)**:Proj 到闭凸集 X 是 1-Lipschitz 的。记 p=Proj(x), q=Proj(y)。投影的第一变分性质:$\langle x-p,\ z-p\rangle \le 0$ 对所有 $z \in X$(投影点处,来向向量与集合方向成钝角)。取 z=q 和 z=p 分别得:
$\langle x-p,\ q-p\rangle \le 0$ 与 $\langle y-q,\ p-q\rangle \le 0$。两式相加:$\langle x-y-(p-q),\ p-q\rangle \ge 0$,即 $\|p-q\|^2 \le \langle x-y,\ p-q\rangle \le \|x-y\| \cdot \|p-q\|$,两边除以 $\|p-q\|$ 得 $\|p-q\| \le \|x-y\|$。∎(梯度裁剪正是该非扩张映射的特例:它只会缩短差异、不会放大扰动。)

## 六、承上启下

凸性是理想实验台:局部=全局、鞍点不存在、算法有收敛保证。从下一节开始逐个实现优化算法——先在凸问题(§11.3 的二次函数)上验证它们的理论行为,再带着这套直觉去非凸的深度学习损失面上用。
