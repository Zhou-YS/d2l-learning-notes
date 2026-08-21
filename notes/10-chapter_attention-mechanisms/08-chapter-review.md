# 第 10 章 注意力机制 · 学后回顾(验证版)

> 对应 `pytorch/10-chapter_attention-mechanisms/` 全部 8 节(§10.1–§10.7 + 本回顾),2026-08-15 在 RTX 4070 Ti SUPER 上全部注释 + 运行完毕(§10.2 核回归 5ep、§10.4 Bahdanau 250ep、§10.7 Transformer 200ep)。
> 本文是**验证版**:对照学前导览([00-chapter-overview.md](./00-chapter-overview.md))的四条学习目标逐项检验,汇总全章实测与环境工程记录。

---

## 一、学前目标逐条验证

**目标 1:注意力汇聚的一般式与 q/k/v 术语** ✅
- $f(\mathbf{q}) = \sum_i \alpha(\mathbf{q}, \mathbf{k}_i)\, \mathbf{v}_i$,$\alpha = \mathrm{softmax}(a(\mathbf{q}, \mathbf{k}_i))$——§10.1 数据库类比给出术语,§10.2 Nadaraya-Watson 给出第一个实例(高斯核,1964);
- "权重可学习"的最小示例:§10.2 的 w 乘在 softmax **里面**,梯度流过权重分布本身;
- 实证:w 学到 22.9(过尖),MSE 反超非参数版(1.87 vs 1.30)——单参数也能过拟合,训练 loss 稳 ≠ 泛化好。

**目标 2:两种评分函数 + masked softmax** ✅
- 加性:MLP 拼接(q/k 可异维,Bahdanau 用);缩放点积:$\mathbf{q}^\top \mathbf{k}/\sqrt{d}$(方差归 1,防 softmax 饱和,Transformer 用);
- masked_softmax:−1e6 掩蔽后 softmax,越界严格 0;1D(每样本有效长)与 2D(每查询行有效长)两种形状——后者正是 Transformer 解码器下三角掩码的实现载体;
- 实证:随机键下两种注意力权重最大差 0.268(键无差异时"均匀权重"是退化解,掩盖评分函数差异)。

**目标 3:Bahdanau 拆定长瓶颈** ✅
- $\mathbf{c}_{t'} = \sum_{t=1}^{T} \alpha(\mathbf{s}_{t'-1}, \mathbf{h}_t)\, \mathbf{h}_t$——上下文从"一个"变"每步一个",软对齐端到端可学;
- 实证:与 §9.7 同配置对比,BLEU 持平(玩具数据没到瓶颈痛点区间),速度慢 2.4×(逐解码步加性评分+GRU 串行)——注意力的收益要长句/大数据才显现,但其代价已经付得起;
- 热图补测:6 个解码步最大权重全落源位置 "home"(一多对应下的软对齐,非对角)。

**目标 4:Transformer 全部件拼装与张量形状** ✅
- 零件到齐:缩放点积(§10.3)+ 多头/头折进 batch 维(§10.5)+ 自注意力/位置编码(§10.6)+ FFN/LN/AddNorm/掩蔽解码块(§10.7);
- 形状主线贯穿:q (b,n,·) × k (b,m,·) → 权重 (b,n,m) → bmm v → (b,n,v);多头 = 切最后维+折进 batch;残差要求子层保形状;
- 实证:上三角严格 0(掩蔽 100% 生效);三张热图(编码器自注意/解码器下三角/交叉对齐)全部正常;位置编码旋转矩阵性质数值验证误差 6e-8。

## 二、全章实测总表(RTX 4070 Ti SUPER,2026-08-15)

| 节 | 实验 | 结果 |
|---|---|---|
| §10.2 | NW 核回归(5ep, lr=0.5) | loss(sum) 39.6→18.73;w=22.9 |
| §10.2 | 测试 MSE 补测 | 基线 1.00 / 非参数 1.30 / 带参数 1.87 |
| §10.3 | masked_softmax 1D/2D | 越界严格 0 ✅ |
| §10.3 | 加性 vs 点积(随机键) | 权重最大差 0.268,输出明显不同 |
| §10.4 | Bahdanau(250ep) | loss 0.021,11,772 词元/s,BLEU 1.0/1.0/0.658/1.0 |
| §10.5 | 逐头权重补测 | 5 头分布各不相同(随机投影即分化) |
| §10.6 | 位置编码 | 旋转矩阵 $P_{i+\delta} = R \cdot P_i$ 误差 5.96e-8 |
| §10.7 | Transformer(200ep, 2层4头) | loss 0.033,14,607 词元/s(教材参考 5,203),BLEU 1.0/1.0/0.000/1.0 |
| §10.7 | 掩蔽验证 | 解码器自注意力上三角最大值 0.0 |

**翻译三模型横向**(同数据同法):

| | GRU seq2seq | +Bahdanau | Transformer |
|---|---|---|---|
| 速度 | 28,178 | 11,772 | 14,607 词元/s |
| 4 句 BLEU | 3/4 满分 | 3/4 | 3/4(he's calm 错法不同) |

结论:toy 数据上质量无区分度,但**速度结构已经定局**——RNN 递归是串行瓶颈,注意力架构全并行;规模上去后差距只会拉大。

## 三、环境工程记录(本章新增,跨章适用)

1. **第七、八批补丁**:新版 d2l 的 `AdditiveAttention`/`MultiHeadAttention` 都改成 LazyLinear 短签名,且 MultiHeadAttention 引用的 `transpose_qkv`/`transpose_output` 在模块里**根本不存在**(新版类离开它的 notebook 就不可调用)。已按第一版签名补齐三类+两函数,固化进 d2l_patch.py。**规律**:新版 d2l 对 §10.3 之后的注意力类改动最大,凡 notebook 里带 `#@save` 又按位置参数调用的 d2l 类,先 `inspect.signature` 核对再跑;
2. **edit_notebook 转义坑(升级版)**:不只自己写的 `\t`/`\n`,**原代码里已有的** `'\n'` 字符串原样传回时也会被二次解释——改格前先扫一遍原码里的反斜杠,有就换 chr(9)/chr(10) 或拆分字符串;
3. **中文引号坑**:注释里写中文双引号(“”)偶发被吃掉一半 → SyntaxError unterminated string。注释里一律不用成对中文引号,用「」或顿号;
4. 共享注意力对象的 `attention_weights` 属性被逐头/逐块覆写,只留最后一次——逐头可视化要手动切片前传。

## 四、各节笔记索引

[00 学前导览](./00-chapter-overview.md) · [01 注意力提示](./01-attention-cues.md) · [02 Nadaraya-Watson](./02-nadaraya-waston.md) · [03 评分函数](./03-attention-scoring-functions.md) · [04 Bahdanau](./04-bahdanau-attention.md) · [05 多头注意力](./05-multihead-attention.md) · [06 自注意力与位置编码](./06-self-attention-and-positional-encoding.md) · [07 Transformer](./07-transformer.md)

## 五、下一步

第 10 章收官。剩余章节:第 11 章优化算法(SGD→Adam 全家桶,12 节)、第 12 章计算性能(多 GPU 节按单卡适配)、第 14 章 NLP 预训练(BERT=本章编码器放大)、第 15 章 NLP 应用、第 16 章附录。其中第 14 章与本章衔接最紧:BERT 的每个块就是 §10.7 的 EncoderBlock(去解码器、换掩码)。
