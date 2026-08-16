# 多头注意力:`05-multihead-attention.ipynb`

> 对应 notebook:`pytorch/10-chapter_attention-mechanisms/05-multihead-attention.ipynb`
> 单头注意力再强也只是**一个**加权平均——一组 q/k/v 投影只能学一种"匹配模式"。多头注意力(Vaswani et al. 2017,Transformer 原论文)让 h 组独立投影各自做注意力再融合:同一序列,h 个视角。

---

## 一、模型

$$\mathbf{h}_i = f(\mathbf{W}_i^{(q)}\mathbf{q},\ \mathbf{W}_i^{(k)}\mathbf{k},\ \mathbf{W}_i^{(v)}\mathbf{v}) \in \mathbb{R}^{p_v},\qquad \mathrm{output} = \mathbf{W}_o \begin{bmatrix}\mathbf{h}_1\\ \vdots\\ \mathbf{h}_h\end{bmatrix}$$

- 每个头 i:q/k/v **各自**过一个线性投影(第 i 组),再做注意力汇聚 f(本节实现选缩放点积);
- h 个头的输出 concat 后过 W_o 融合。

**维度预算**(工程上最重要的设计决定):取
$$p_q = p_k = p_v = p_o / h$$
即投影**总输出**仍是 num_hiddens,每个头只分到 num_hiddens/h 维。效果:**多头与单头同参数量、同计算量**——不是"加大模型",是"把同样的预算切成 h 份独立视角"。Transformer 里 h=8、d=512 → 每头 64 维。

## 二、实现:把"头"折进 batch 维

关键技巧不是循环 h 次,而是重排张量让一次批量注意力并行算完所有头:

```
transpose_qkv: (b, 步数, num_hiddens)
  → reshape (b, 步数, h, num_hiddens/h)   # 切头
  → permute (b, h, 步数, 每头维)           # 头提上来
  → reshape (b*h, 步数, 每头维)            # 头折进 batch 维
DotProductAttention 一次算完 (b*h 份)
transpose_output: 逆操作,把 h 份在最后维拼回 (b, 步数, num_hiddens)
```

valid_lens 也要 `repeat_interleave(·, h, dim=0)`——每个头都要知道同样的掩蔽长度。

**一个易踩的坑**(docstring 里已写):`self.attention` 是 h 个头**共享**的 DotProductAttention 实例,其 `attention_weights` 属性每做一次前向就被覆写——类跑完后属性里**只剩最后一个头**的权重。想看每个头的权重,要么逐头单独前传,要么手算(笔记第五节的补测就是手算的)。

另一个值得注意的点:DotProductAttention **无可学习参数**,所以"多头"的全部可学习性都在 W_q/W_k/W_v/W_o 这 4 个投影上(每个都是 num_hiddens×num_hiddens)。"多视角"来自把投影输出切成 h 段后各自独立做 softmax 归一化——每头有自己的归一化,就有自己的分布形状。

## 三、实测(2026-08-15,整本跑通)

| 实验 | 结果 |
|---|---|
| 形状自检 | q/k/v 均 (2,·,100),h=5 → 输出 (2,4,100) ✅ 每头 20 维 |
| 参数清单 | W_q/W_k/W_v/W_o 全是 100×100 无偏置 Linear(与单头同量级) |
| 练习1 补测:逐头权重 | 样本0 查询0 的前 3 键权重分布,5 个头各不相同:头0 [0.51,0.20,0.29]、头2 [0.26,0.44,0.31]、头4 [0.36,0.36,0.28]——**未训练的随机投影就已经让各头注意力分布分化**;训练后分化只会更悬殊(各头特化) |

## 四、练习题答案

**练习 1(可视化多个头的权重)**:不能直接取 `attention.attention_weights`(被覆写只剩最后头,见上)。正确做法:手动按头切片前传——把 W_q(X) reshape 出 (b,h,nq,d) 后 einsum 算每头 scores/softmax。补测结果:5 个头对同一 (查询,键) 对给出 5 种分布(如上表),头与头之间差异清晰可见;若训练后再看,BERT/Transformer 的论文式"头特化"现象(某头专盯相邻位置、某头专盯句法依存)就会出现。

**练习 2(剪掉不重要的头)**:训练完成后,衡量单头重要性的可行实验设计:
1. **置零消融**(最直接):把某头的输出(或该头注意力权重)置零/替换成均值,在验证集上测 PPL/BLEU 掉点——掉得越多越重要。逐头测一遍得重要性排名;
2. **重置消融**:把该头的 W_q/W_k 重新随机初始化(保留其他),微调若干步看恢复速度;重要头难恢复;
3. **代理指标**(免验证集):头输出的平均熵(熵低=尖锐=通常重要)、或头输出对最终输出的梯度范数(灵敏度);
4. 剪枝策略:按重要性升序逐个剪,画"剪头数 vs 验证指标"曲线,取掉点阈值内的最大剪除数。文献结论(Michel et al. 2019 "Are Sixteen Heads Really Better than One?"):训练后 Transformer 的很多头可剪,推理加速可观而质量几乎不降——这也反过来说明训练中会出现冗余头。

## 五、承上启下

- 多头解决"一个视角不够";但它仍需要**外部给定** q/k/v——q 和 k 还得来自不同的(或递归生成的)表示;
- 大胆一步:**让序列自己既当 q 又当 k 又当 v** = 自注意力(§10.6),RNN 就可以整体下岗了;多头就是为自注意力准备的并行视角机制(§10.7 Transformer 的每个块 = 多头自注意力 + FFN)。
