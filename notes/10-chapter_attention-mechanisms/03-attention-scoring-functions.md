# 注意力评分函数:`03-attention-scoring-functions.ipynb`

> 对应 notebook:`pytorch/10-chapter_attention-mechanisms/03-attention-scoring-functions.ipynb`
> §10.2 的高斯核要求查询和键**同为标量**(才能相减算距离)。高维向量没有这么便宜的"距离",本节把"匹配度"抽象成**评分函数** a(q, k) → 标量,给出两大实现:加性(MLP,允许 q/k 不同维)与缩放点积(纯矩阵乘,Transformer 的选择)。外加处理变长序列的 masked_softmax。

---

## 一、一般框架(把 §10.2 装进模板)

$$f(\mathbf{q}, (\mathbf{k}_1, \mathbf{v}_1), \ldots, (\mathbf{k}_m, \mathbf{v}_m)) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\, \mathbf{v}_i,\qquad \alpha(\mathbf{q}, \mathbf{k}_i) = \mathrm{softmax}\big(a(\mathbf{q}, \mathbf{k}_i)\big)$$

- $\mathbf{q} \in \mathbb{R}^q$,$\mathbf{k}_i \in \mathbb{R}^k$,$\mathbf{v}_i \in \mathbb{R}^v$——**q/k/v 三种维度本来就可以互不相同**;
- §10.2 的高斯核对应 a(x, x_i) = −(x−x_i)²/2(标量特例);
- 注意力的全部自由度就在评分函数 a 上;后面 Bahdanau 用加性、Transformer 用缩放点积。

## 二、masked_softmax:变长序列的正确归一化

小批量训练时短句被 `<pad>` 填充,padding 位置不应参与 softmax(否则注意力被无意义词元稀释)。实现三步:
1. 把 X 展平成 (batch×行, 列);
2. `sequence_mask(..., value=-1e6)` 把每行有效长之后的位置置 −10⁶;
3. reshape 回原形状做 softmax——exp(−10⁶) 下溢为 0,越界权重**严格为 0**。

valid_lens 两种形状:1D (batch,) = 每个样本一个有效长;2D (batch, 查询数) = **每个查询行各自**的有效长(Transformer 解码器后面要用:每个时间步能看到的位置数递增)。

实测:有效长 [2,3] → 样本 0 每行恰好前 2 列归一化、后 2 列精确 0;2D [[1,3],[2,4]] → 同一样本内不同行截断位置不同。

## 三、加性注意力(Bahdanau, 1984 年提出、2014 年进 NLP)

$$a(\mathbf{q}, \mathbf{k}) = \mathbf{w}_v^\top \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k})$$

- $\mathbf{W}_q \in \mathbb{R}^{h \times q}$,$\mathbf{W}_k \in \mathbb{R}^{h \times k}$,$\mathbf{w}_v \in \mathbb{R}^h$——q 和 k **各自投影到同一 h 维空间再相加**,所以 q≠k 维也无所谓,这是它对点积版的唯一优势;
- 等价于"concat 后过单隐层 MLP"(tanh 激活,无偏置);
- 代码形状跟踪(最易糊处):
  ```
  queries (b,n,q) --W_q--> (b,n,h) --unsqueeze(2)--> (b,n,1,h)
  keys    (b,m,k) --W_k--> (b,m,h) --unsqueeze(1)--> (b,1,m,h)
  广播相加 → features (b,n,m,h) → tanh → w_v 压成 (b,n,m) 评分
  → masked_softmax → (b,n,m) 权重 → bmm values (b,m,v) → (b,n,v)
  ```
  隐患:features 是 (b,n,m,h) 的四维张量,n·m·h 都大时内存爆炸——这是加性注意力在实践中被点积取代的原因之一。

## 四、缩放点积注意力

$$a(\mathbf{q}, \mathbf{k}) = \frac{\mathbf{q}^\top \mathbf{k}}{\sqrt{d}},\qquad \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V}$$

**为什么必须除 √d**(Transformer 面试高频题):设 q、k 各分量独立、零均值单位方差,则 q·k 是 d 个独立乘积之和,E=0,**Var = d**。d=64 时评分标准差就有 8——softmax 一进饱和区,梯度趋零、训练不动。除以 √d 把方差拉回 1,与维度无关。这和 §4.4 数值稳定性里"减均值除标准差"是同一思想:别让进入 softmax 的量随便饱和。

**效率对比**:加性版每个 (q,k) 对都要过一遍 MLP(h 维中间量);点积版整个就是两次 bmm——评分 = QK^T,聚合 = 权重×V,都可完全并行、可上 GPU 矩阵乘法库。Transformer 敢把 d 开到 64/256 靠的就是这个。

## 五、实测(2026-08-15,整本跑通)

| 实验 | 结果 |
|---|---|
| masked_softmax 1D [2,3] | 样本0 行内前 2 列归一,越界精确 0 |
| masked_softmax 2D [[1,3],[2,4]] | 逐行各自截断,正常 |
| AdditiveAttention demo(q 20维, k 2维) | 输出 (2,1,4):[2,3,4,5] / [10,11,12,13]——键全相同→权重均匀→输出=前 valid_len 个值的均值(手算可核:样本1 = values[0..5] 均值 = [10..13]) |
| DotProductAttention demo | 同样输出 [2,3,4,5]/[10,11,12,13]——键无差异时两种评分殊途同归 |
| 练习1 补测:随机键(有区分度) | 两种注意力输出显著不同(样本0:加性 [2.56,3.56,...] vs 点积 [1.49,2.49,...]),权重最大差 **0.268**;点积权重样本0 前2列 [0.63, 0.37] 非均匀 |

结论:**键无差异时"均匀权重"掩盖了评分函数的差异;键一旦有区分度,两种评分给出不同的注意力**——加性是学出来的匹配(未训练时近随机),点积是固定的几何对齐(内积大=方向一致)。

另:DotProductAttention **没有任何可学习参数**(dropout 除外)——可学习性全部外置到 q/k/v 的投影矩阵上(§10.5 MultiHeadAttention 会看到)。这使它可以做成无状态的纯函数,Torch 2.x 里甚至有 `F.scaled_dot_product_attention` 专用融合算子。

## 六、练习题答案

**练习 1(改键后两者还一样吗)**:不一样(见上表实测,权重最大差 0.268)。原因:均匀权重是"键全相同"造成的退化解;键有差异后,加性注意力的评分取决于**未训练的随机 MLP 参数**(对同一 (q,k) 是随机函数),点积评分是**确定的内积/√d**(对齐的键得分高)。两者只在"评分对键无差异"这一退化情形重合。

**练习 2(只用矩阵乘设计异维评分)**:可以。令 $a(Q, K) = Q W K^{\top}$,其中 $W \in \mathbb{R}^{q \times k}$ 可学习——Q (n,q) × W (q,k) × $K^{\top}$ (k,m) → (n,m) 评分,Q 和 K 不需同维。这是"双线性注意力"(bilinear attention),不少推荐系统/检索论文用过。相比加性:没有逐对 MLP,纯矩阵乘更高效;相比点积:多一个参数矩阵但容忍异维。

**练习 3(同维时"求和"评分 vs 点积)**:更差。a(q,k) = q + k(逐元素相加,即便再投影)丢弃了 q 与 k 的**交互项**——求和是对称的、逐元素的,无法表达"q 的第 i 维与 k 的第 j 维是否匹配";点积 q·k 恰恰是所有交叉项 q_i k_i 的和,是最低阶也最直接的匹配度度量。而且求和版每个键的评分只依赖 k 的方向与固定 q 的偏置,表达力受限。经验上加性 MLP(tanh(W_q q + W_k k) 再压标量)已经是最省的"带交互"方案——注意它的交互由 w_v^T tanh(·) 的非线性提供,而非求和本身。

## 七、承上启下

- §10.2 的 w(在 softmax 里)→ 本节点积版的"投影矩阵"(同样在 softmax 里,只是高维);
- masked_softmax 的 2D valid_lens 会在 Transformer 解码器(每步可见数递增)复用;
- 下一节 §10.4 Bahdanau:把 AdditiveAttention 装进 §9.7 的 seq2seq 解码器,拆掉定长上下文瓶颈。
