# Bahdanau 注意力:`04-bahdanau-attention.ipynb`

> 对应 notebook:`pytorch/10-chapter_attention-mechanisms/04-bahdanau-attention.ipynb`
> 第 9 章结尾留的"定长瓶颈"在这里被拆掉:解码器不再只拿编码器**末状态**这一个向量,而是**每个解码步**用加性注意力对编码器**全部时间步的隐状态**做一次加权聚合——上下文从"一个"变成"每步一个"。

---

## 一、动机与模型

§9.7 的 seq2seq 里,不管译到哪个词,上下文 c 都是同一个(编码器末状态)。长句信息被硬塞进一个 h 维向量,§9.7 实测长句 BLEU 掉到 0.658。Bahdanau 等(2014;思想源自 Graves 2013 手写合成的可微对齐)的改法:

$$\mathbf{c}_{t'} = \sum_{t=1}^T \alpha(\mathbf{s}_{t'-1}, \mathbf{h}_t)\, \mathbf{h}_t$$

- **查询** = 上一解码步的解码器隐状态 s_{t'−1}(我现在译到哪了);
- **键 = 值** = 编码器全部时间步隐状态 h_t(源句每个词的表示);
- α 用 §10.3 的**加性注意力**(q/k 同为 h 维,但 Bahdanau 原始设计支持异维)。

词元级对齐:译 "chez" 时权重自动偏向 "home",译 "." 时偏向 "."——对齐不再是硬约定(HMM/GIZA++ 时代),而是嵌在端到端训练里的**软对齐**。

## 二、代码结构(与 §9.7 逐行对照)

新接口 `AttentionDecoder`(继承 §9.6 Decoder):只加一个 `attention_weights` 只读属性——预测后取出来画热图,看模型学到的对齐。

`Seq2SeqAttentionDecoder` 与 §9.7 `Seq2SeqDecoder` 的 diff 就三处:

| | §9.7(无注意力) | §10.4(Bahdanau) |
|---|---|---|
| init_state | 只存 enc 末状态做 context | 存**全部** enc_outputs(转成 (步数,batch,h))+ 末状态 + valid_lens |
| GRU 输入 | embed(w_t) | concat(**c_t'**, embed(w_t)),维度 embed+h |
| context 来源 | 固定 = enc 末状态 | 每步 `AdditiveAttention(s_{t'−1}, enc_outputs, enc_outputs, valid_lens)` |

forward 里 `for x in X` 逐时间步循环——**查询依赖上一步隐状态,解码无法并行**,这是 RNN 解码器与 Transformer 解码器的本质分水岭(§10.7 对照)。

编码器**原封不动**照抄 §9.7(Seq2SeqEncoder 返回全部时间步输出 + 末状态,第一版设计时就留好了接口)。

## 三、环境记录(第七批补丁)

新版 d2l 的 `AdditiveAttention` 签名是 `(num_hiddens, dropout)`(LazyLinear 推断输入维),第一版 notebook 按 `(key_size, query_size, num_hiddens, dropout)` 调用 → TypeError。已把第一版 AdditiveAttention 追加进 site-packages/d2l/torch.py 并固化进 d2l_patch.py(第七批),重启内核后通过。§10.6 多头注意力同样依赖第一版签名,届时直接受益。

## 四、实测(RTX 4070 Ti SUPER,2026-08-15,整本跑通,250 epoch)

| 指标 | §9.7 无注意力 | §10.4 Bahdanau |
|---|---|---|
| 最终 loss | 0.019 | 0.021 |
| 速度 | 28,178 词元/s | **11,772 词元/s(慢 2.4×)** |
| go . | 1.000 | 1.000 |
| i lost . | 1.000 | 1.000 |
| he's calm . | 0.658 | 0.658(仍译作 paresseux) |
| i'm home . | 1.000 | 1.000 |

读数:
- **速度代价**来自每解码步一次 (b,1,h)×(b,T,h) 的加性评分(MLP 逐对算),且解码循环不可并行;
- **质量在这个玩具数据集上没有差距**——600 对短句(num_steps=10)本来就没到定长瓶颈的痛点区间,注意力的收益要在长句/大词表上才显现。教材自己也说"这个数据集太小,注意力的优势体现不出来"级别的结论;真正体现价值的是 §10.7 Transformer 能处理长程依赖;
- loss 0.021 vs 0.019:注意力版多了参数(3 个投影),600 对数据上略微更难压 loss,正常。

**注意力热图定量观察**(内核补测,句子 "i'm home ." +\<eos\>,4 个源键,6 个解码步):

- 每个解码步的最大权重都落在**源位置 2("home")**附近(权重 0.38–0.49),位置 3(".")常居第二(0.2–0.43);
- 前 1–2 列("i'm")权重逐步 0.07–0.3;
- **没有出现教科书理想图那种清晰对角线**——权重相对弥散(最大也就 ~0.49)。

原因分析:① toy 数据集 + 250 epoch,注意力没完全收敛到尖锐对齐;② 法语 "je suis chez moi" 与英语 "i'm home" **词序不一一对应**("i'm"→"je suis" 一对二,"home"→"chez moi" 一对二),软对齐本来就该摊在多个源词上;③ 解码早期(译 "je" 时)模型确实同时需要 "i'm" 的信息。这正是"软对齐≠查表"的直观教材。

## 五、练习题答案

**练习 1(GRU 换 LSTM)**:两处改动——`nn.GRU` → `nn.LSTM`;hidden_state 变 (H,C) 元组,`query = hidden_state[-1]` 要改成 `query = hidden_state[0][-1]`(取 H 的末层),GRU 调用处 state 传递自动兼容元组。预期:这个规模上 BLEU/loss 几乎不变(LSTM 与 GRU 在小语料差距本来就小,§9.2/§9.1 已见),速度略降(LSTM 每步多两组门计算)。

**练习 2(加性换缩放点积)**:本节 q/k 同为 num_hiddens=32 维,可直接换。效率影响:**显著变快**——点积评分 = 一次 bmm(queries×$\mathrm{keys}^{\top}$/$\sqrt{d}$),没有逐对 MLP 和 (b,n,m,h) 四维中间张量;训练瓶颈从注意力的 MLP 转移到 GRU 本身。质量上此处 q=$s_{t'-1}$ 与 k=$h_t$ 语义空间不同(解码器状态 vs 编码器状态),点积"直接内积"假设两者已对齐,通常仍要**先投影再点积**(即 §10.6 多头的 W_q/W_k)——这正是 Bahdanau 选加性、Transformer 选"投影+点积"的原因:后者把"对齐学习"从评分函数搬进了投影矩阵。

## 六、承上启下

- Bahdanau 证明了"注意力接进 seq2seq 就能学出软对齐",但**编码器仍是 RNN、解码仍逐步串行**;
- 两个遗留问题引出后续:① 每步注意力只能看一个视角 → §10.5 多头;② 查询还是 RNN 隐状态,序列内部依赖仍靠递归 → §10.6 自注意力直接让序列元素互相看,§10.7 Transformer 全盘接管。

