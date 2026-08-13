# 权重衰减:`weight-decay.ipynb`

> 对应 notebook:`pytorch/04-chapter_multilayer-perceptrons/05-weight-decay.ipynb`
> 本文是**框架笔记**。理论正文(L2 惩罚项、λ、为什么用平方范数、L2 vs L1、岭/套索回归、衰减更新式)不再复述;这里讲"权重衰减到底在做什么、从零/简洁两版怎么对应、代码里的关键 gotcha、完整练习答案"。代码逐行注释已写进 notebook 各 cell。

---

## 一、这节的定位

[04-underfit-overfit](./04-underfit-overfit.md) 教你**判定**过拟合,这节给**第一把正则化武器**。思路直接对应"模型复杂性三因素"之**②参数取值范围**——过拟合时权重往往会变得很大(去硬记噪声),权重衰减就在损失里加一个**惩罚大权重**的项,把权重拉小。

一句话:**把"权重离 0 多远"当成模型复杂度的度量,塞进损失一起最小化**。函数 $f=0$ 最简单,所以鼓励权重趋近 0。

---

## 二、核心:权重衰减到底在做什么

**训练目标**从"只最小化数据损失"改为"数据损失 + λ·(权重范数惩罚)":

$$L_{\text{new}} = \underbrace{L(\mathbf{w},b)}_{\text{数据损失}} + \underbrace{\frac{\lambda}{2}\|\mathbf{w}\|^2}_{\text{L2 惩罚}}$$

- $\lambda=0$:退化为普通训练(无正则)。
- $\lambda>0$:权重越大,惩罚越重,优化器被迫把权重压小。
- $\lambda$ 越大,约束越强(权重越趋近 0,可能欠拟合)。

**梯度下降时它长什么样**(把惩罚的梯度 $\nabla_w(\tfrac{\lambda}{2}\|\mathbf{w}\|^2)=\lambda\mathbf{w}$ 并入):

$$\mathbf{w} \leftarrow \underbrace{(1-\eta\lambda)\mathbf{w}}_{\text{衰减项: 每步把 w 缩小一点点}} - \underbrace{\frac{\eta}{|\mathcal{B}|}\sum_{i\in\mathcal{B}}\mathbf{x}^{(i)}(\mathbf{w}^\top\mathbf{x}^{(i)}+b-y^{(i)})}_{\text{正常的梯度步}}$$

这就是"权重衰减"名字的由来——每一步更新,权重都先被乘以 $(1-\eta\lambda)<1$ **缩一下**,再走梯度步。所以叫 *decay*(衰减)。

> **为什么用平方范数 $\|\mathbf{w}\|^2$ 而非 $\|\mathbf{w}\|$**:去掉平方根,惩罚 = 各分量平方和,求导干净($=\mathbf{w}$);若用标准范数,导数含 $\mathbf{w}/\|\mathbf{w}\|$ 在 0 处奇异,麻烦。
> **为什么 L2 而非 L1**:L2 惩罚**大分量**(平方放大),倾向把权重**均匀分散**到所有特征(更稳);L1 倾向把权重**集中到少数特征、其余清零**(特征选择,套索回归)。

---

## 三、从零版 ↔ 简洁版:两种实现方式

权重衰减有个特别之处——它**可以两种方式接入**,这是本节最该看清的对照:

| | 从零版 `train(lambd)` | 简洁版 `train_concise(wd)` |
|---|---|---|
| 惩罚怎么加 | **手动**:`l = loss(net(X),y) + lambd*l2_penalty(w)` | **不手动加**:损失仍是纯 `loss(net(X),y)` |
| 衰减在哪发生 | 隐含在 `l.sum().backward()` 的梯度里(惩罚项贡献了 $\lambda\mathbf{w}$ 的梯度) | **内置进优化器**:`weight_decay=wd` 让 SGD 自动做 $(1-\eta\lambda)\mathbf{w}$ 那步 |
| 偏置衰减 | `l2_penalty(w)` 只算 `w`,`b` 天然不衰减 | **需显式分组**才能只衰减 weight(见注意点 4) |
| SGD 写法 | `l.sum().backward()` + `d2l.sgd([w,b],lr,batch_size)`(sgd 内部除 batch) | `l.mean().backward()` + `trainer.step()`(mean 已平均) |
| 结果 | $\lambda=3$ 时 w 范数≈0.36 | wd=3 时 w 范数≈0.39 |

**两版结果几乎相同**,但简洁版更快、更省事(无需手写 `l2_penalty`、无需手动把惩罚加进 loss)。**这是第六次"从零→简洁"对照**,特殊点在于:从零版让你看清"惩罚是损失的一部分",简洁版把它下沉到优化器里成为标准选项。

---

## 四、注意点(代码层面的 gotcha)

### 1. 实验为什么这么造数据:200 维 vs 20 样本

`num_inputs=200`、`n_train=20`——**参数(200)远多于样本(20)**,这是人为制造的过拟合温床。再配 `true_w` 全 0.01、加噪声,目的就是让 $\lambda=0$ 时严重过拟合,好让正则化的效果肉眼可见。测试集给 100(大),便于看清泛化。

### 2. `l2_penalty` 为什么除以 2

```python
return torch.sum(w.pow(2)) / 2   # = (1/2)·||w||²
```
纯为求导好看:对 $\tfrac{1}{2}w^2$ 求导得 $w$,指数的 2 和 $1/2$ 抵消。不除也行(等价于 $\lambda$ 翻倍),但约定俗成除 2,让 $\lambda$ 的语义干净。

### 3. **训练带惩罚,评估不带**(易错重点)

```python
l = loss(net(X), y) + lambd * l2_penalty(w)   # 训练目标:带惩罚
...
animator.add(epoch+1, (evaluate_loss(net, train_iter, loss),   # 评估:传的 loss【不带惩罚】
                        evaluate_loss(net, test_iter, loss)))
```

`evaluate_loss` 传入的是**纯 `loss`**(平方损失),**不是 `loss + λ·penalty`**。原因:惩罚只是**训练目标的一部分**(用来引导优化),但我们关心的泛化好坏 = 纯预测损失。若评估也带惩罚,测出来的误差就被 $\lambda$ 污染了,不能反映真实泛化。**训练目标和评估指标要分开。**

### 4. 简洁版的参数分组:只衰减 weight,不衰减 bias

```python
trainer = torch.optim.SGD([
    {"params":net[0].weight, 'weight_decay': wd},   # 权重:衰减
    {"params":net[0].bias}],                          # 偏置:不衰减(没写 weight_decay)
    lr=lr)
```

- **为什么只衰减权重**:偏置只**平移**函数、不主导"复杂度/振荡",通常不正则(尤其输出层偏置)。教材明说"网络输出层的偏置项不会被正则化"。
- **为什么必须分组**:PyTorch 的 `weight_decay` 默认对该优化器**所有参数**生效(包括 bias)。要想只衰减 weight,就得**显式分组**给 bias 单开一组、不写 `weight_decay`。
- 这正是小结里"同一训练代码中,不同参数集可有不同更新行为"的体现——参数组是 PyTorch 优化器的强大特性(后面不同层用不同学习率也靠它)。

### 5. 简洁版:损失**不需要**手动加惩罚

从零版 `l = loss(...) + lambd*l2_penalty(w)`,简洁版只有 `l = loss(net(X), y)`。因为设了 `weight_decay`,SGD 在 `trainer.step()` 内部自动做衰减那步 $(1-\eta\lambda)\mathbf{w}$,所以惩罚**不进损失、进优化器**。两种实现等价,但接入点不同。从零版看原理,简洁版是工程标配。

### 6. `l.sum()+sgd` 与 `l.mean()+step` 是两套等价写法

- 从零版:`l.sum().backward()` 再 `d2l.sgd([w,b], lr, batch_size)`——sgd 内部按 `batch_size` 除,等价于平均梯度。
- 简洁版:`l.mean().backward()` 再 `trainer.step()`——`mean` 已平均,step 不再除。

两者算出的更新一致,只是"在哪一步做平均"不同。这是 [线性回归从零版](../03-chapter_linear-networks/02-linear-regression-scratch.md) 就讲过的老约定。

### 7. 这节没用 `train_ch3`,而是手写双循环

`train`/`train_concise` 都是 `for epoch: for X,y: ...` 手写,因为:(a) 要每 5 轮拿 `evaluate_loss` 画 train/test 曲线对比;(b) 从零版复用第一版 `d2l.linreg`/`d2l.squared_loss`/`d2l.sgd` 而非 `train_ch3`。**训练四步骨架(前向→清零→反向→更新)依然在**,只是没套 `train_ch3` 的壳。

### 8. $\lambda$ 的两端

- $\lambda=0$:无正则,严重过拟合(w 范数≈13,任意变大记噪声)。
- $\lambda$ 适中:test loss 最低(正则见效)。
- $\lambda$ 过大:权重被压太狠→**欠拟合**(train/test 都高,模型表达力被掐死)。
- 经验:$\lambda$ 常取 $10^{-3}\sim10^{-2}$ 量级,靠验证集定。

---

## 五、和上一节的呼应

[04-underfit-overfit](./04-underfit-overfit.md) 给了"模型复杂性三因素":① 参数数量、② 参数取值范围、③ 训练样本数。本节的权重衰减**正面进攻 ②**——直接约束权重大小。这是正则化最经典的一招,后续:

- [06-dropout](./06-dropout.md):从**结构**上抗过拟合(随机失活神经元)。
- [08-numerical-stability-and-init](./08-numerical-stability-and-init.md):好初始化让深网络可训(间接减少过拟合)。
- 增加数据(③):最根本但最贵;权重衰减是"数据不够时的廉价替代"。

---

## 六、练习题答案(完整)

### 练习 1:用不同 λ 实验,绘 train/test 精度 vs λ,观察到什么?

- **λ 很小**(≈0):过拟合——train loss 低、test loss 高。
- **λ 渐增**:test loss **先降**(过拟合被抑制)、train loss **单调升**(约束变强)。
- **λ 过大**:权重被过度衰减→**欠拟合**,train/test **都升高**。
- **观察到的曲线**:test loss 关于 λ 呈 **U 形**(先降后升),谷底即最佳 λ;train loss 单调升。这正是 [04 节多项式阶数](./04-underfit-overfit.md)那张"容量 vs 误差"图的连续版——λ 是连续的复杂度旋钮。

### 练习 2:用验证集找最佳 λ。它真是最优吗?这有关系吗?

- **标准做法**:在验证集上试一组 λ,选验证误差最低的。这比凭感觉靠谱。
- **"真是最优吗"——不一定**。验证集是有限样本,选出的 λ 是对**这份数据**最优,不保证对真实分布最优;它是真实最优的**估计**。
- **"这有关系吗"——通常不太要紧**:误差曲线在谷底附近往往**平坦**,λ 稍偏一点影响很小。但有两个陷阱要防:
  1. **别滥调验证集**:λ 试得太多,就会**过拟合验证集**(从验证集里"偷"信息)。试到一定程度就该停,或用 **K 折交叉验证**更稳。
  2. **最终评估必须用独立测试集**(只用一次),验证集选出的 λ 不能再用测试集回头调。
- 结论:验证集选 λ 是工程标配,"最优"是估计而非真理,平坦区让这点不太致命,但纪律(不过度搜验证集)要守住。

### 练习 3:用 $L_1$ 惩罚 $\sum_i|w_i|$,更新方程是什么?

$L_1$ 惩罚项 $P=\lambda\sum_i|w_i|$,其(次)梯度 $\partial P/\partial w_i=\lambda\cdot\operatorname{sign}(w_i)$。代入梯度下降:

$$w_i \leftarrow w_i - \eta\,\nabla_{w_i}L - \eta\lambda\,\operatorname{sign}(w_i)$$

对比 $L_2$ 的 $w_i\leftarrow(1-\eta\lambda)w_i-\eta\nabla_{w_i}L$,关键区别:

- **$L_2$**:减去的是 $\eta\lambda\cdot w_i$——**按比例**收缩,和 $w_i$ 大小成正比。小权重被拉得更慢,**永远到不了精确 0**。
- **$L_1$**:减去的是 $\eta\lambda\cdot\operatorname{sign}(w_i)$——**固定大小**(与 $w_i$ 大小无关,只看正负)。这会把小权重**直接推过 0 并清零**,产生**稀疏解**(大量 $w_i=0$),即**特征选择**——这正是套索回归的用途。

> 直觉:$L_2$ 是"把每个权重都打个小折扣",$L_1$ 是"对每个权重收一笔固定过路费,付不起的直接抹零"。

### 练习 4:$\|\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{w}$,类似的矩阵方程?(Frobenius 范数)

权重从向量 $\mathbf{w}$ 推广到**矩阵** $\mathbf{W}$(如多层网络的某层权重),对应的就是 **Frobenius 范数**:

$$\|\mathbf{W}\|_F^2 = \operatorname{tr}(\mathbf{W}^\top\mathbf{W}) = \sum_{i,j} W_{ij}^2$$

- 这就是 $\mathbf{w}^\top\mathbf{w}$ 的矩阵版:把所有元素**平方求和**。
- 深度网络的权重衰减,实际形式就是对**每个权重矩阵**施加 $\frac{\lambda}{2}\|\mathbf{W}\|_F^2$——把"所有层的所有元素平方和"当总惩罚。框架的 `weight_decay` 对每个参数(无论矩阵还是向量)都按这个等价规则衰减。
- Frobenius 范数满足"平方 = 迹 = 元素平方和"三位一体,见预备知识线性代数节的范数部分。

### 练习 5:除了权重衰减、增数据、选合适复杂度,还有什么抗过拟合方法?

- **Dropout**(下节 [06](./06-dropout.md)):训练时随机失活一部分神经元,强制网络不依赖个别神经元。
- **早停**(early stopping):监控验证误差,一旦不再下降就停(在过拟合恶化前收手)。
- **数据增强**(data augmentation):对图像做翻转/裁剪/加噪等,等效扩大训练集。
- **批归一化**(BatchNorm):虽主为稳定训练,但有间接正则效果。
- **集成 / Bagging**:训多个模型平均,降方差。
- **$L_1$ 正则 / 稀疏约束**:做特征选择。
- **噪声注入**:给输入或权重加噪声,提升鲁棒性。
- **减小模型**:直接砍参数量/层数(降复杂度)。
- **参数共享**:CNN(卷积核共享)、RNN(时间步共享)天然约束了有效参数量。
- **偏置不正则**(本节已涉及):偏置不主导复杂度,通常豁免。

> 这些方法大多可归入 [04 节](./04-underfit-overfit.md) 三因素的某一条:增数据/增强→③;减模型/共享参数→①;权重衰减/dropout/早停→② 的变体。

### 练习 6(贝叶斯):后验 $\propto$ 似然×先验,如何得到带正则化的 $P(w)$?

贝叶斯视角下,权重衰减 $=$ **权重服从高斯先验的 MAP(最大后验)估计**。推导:

- 贝叶斯:$P(\mathbf{w}\mid\mathcal{D}) \propto P(\mathcal{D}\mid\mathbf{w})\,P(\mathbf{w})$(后验 ∝ 似然×先验)。
- 取对数:$\log P(\mathbf{w}\mid\mathcal{D}) = \log P(\mathcal{D}\mid\mathbf{w}) + \log P(\mathbf{w}) + \text{const}$。
- **MAP = 最大化对数后验** $=$ 最大化 $(\log\text{似然} + \log\text{先验})$。
- 设先验 $P(\mathbf{w})=\mathcal{N}(\mathbf{0},\tau^2\mathbf{I})$(权重应接近 0,高斯),则 $\log P(\mathbf{w}) = -\frac{1}{2\tau^2}\|\mathbf{w}\|^2 + \text{const}$。
- 最大化它 $=$ 最小化 $(-\log\text{似然}) + \frac{1}{2\tau^2}\|\mathbf{w}\|^2$。

**这正是带 L2 正则的训练目标**,$\lambda = 1/\tau^2$:

$$\underbrace{\text{数据损失}}_{-\log\text{似然}} + \underbrace{\frac{\lambda}{2}\|\mathbf{w}\|^2}_{\text{L2 惩罚} = -\log\text{高斯先验}}$$

含义:
- **惩罚项 = 负对数先验**。权重衰减等价于"先验地相信权重应该小"(高斯先验集中在 0)。
- **先验越窄($\tau^2$ 小 → $\lambda$ 大)→ 正则越强**:你越坚信权重该接近 0,衰减越狠。
- **$L_1$ 对应拉普拉斯先验** $P(w)\propto e^{-\lambda|w|}$,故 $L_1$ 产生稀疏解。
- **纯 MLE(最大似然)= 无先验 = $\lambda=0$**:只信数据,容易过拟合;加先验(Bayes/MAP)就是正则。

> 这是正则化的**概率解释**:正则不是拍脑袋加的项,而是"对参数的先验信念"在优化里的体现。理解了这层,权重衰减、$L_1$、贝叶斯方法就串起来了。

---

## 七、下一步

权重衰减是"压参数取值范围"的经典正则。下一节 [06-dropout](./06-dropout.md) 换个角度抗过拟合——**从网络结构上**随机失活神经元,让网络不依赖任何单个神经元,相当于每次训练一个不同的子网络、推理时平均(和本节练习 5 提的集成思想相通)。
