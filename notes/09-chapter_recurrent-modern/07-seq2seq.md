# 序列到序列学习(seq2seq):`07-seq2seq.ipynb`

> 对应 notebook:`pytorch/09-chapter_recurrent-modern/07-seq2seq.ipynb`
> §9.6 的三个接口在本节全部填上实体:GRU 编码器 + GRU 解码器,掩码损失,teacher forcing 训练,贪心逐词预测,BLEU 评估。这是第一个**端到端**的"输入序列→输出序列"系统,也是第 10 章注意力要改造的基线。

---

## 一、总体数据流(训练时)

```
X (n,10) 英文索引 ──► Seq2SeqEncoder ──► output (10,n,h), state (L,n,h)
                                              │ state(末步)作解码初态
Y (n,10) 法文索引 ──► [<bos>; Y[:, :-1]] ──► Seq2SeqDecoder ──► Y_hat (n,10,V法)
                                              │
                              MaskedSoftmaxCELoss(Y_hat, Y, Y_valid_len)
```

编码器把整句压进 `state[-1]`(上下文变量 c);解码器**每个时间步**都把 c 与词嵌入拼接喂入 GRU(Cho et al. 设计:S_t' = g(y_t'-1, c, s_t'-1))。

## 二、编码器 Seq2SeqEncoder

- **Embedding(vocab, embed_size)**:取代前几章的 one-hot——可学习的稠密词向量,维度(32)远小于词表(184~10012)。嵌入层是本节新部件,后续所有 NLP 章节的标配;
- GRU(embed→h, 2 层);返回 (output, state):**output(每步隐状态)本节没用,但 §10 注意力需要它**——接口为下一章预留;
- 注意维度约定与语言模型章相反:X 是 (batch, num_steps),内部 permute 成 GRU 要的 (num_steps, batch)。

## 三、解码器 Seq2SeqDecoder

三个设计决定:
1. `init_state` = 编码器 `state`(要求编/解码器**同层数同宽度**);
2. c = `state[-1]`(编码器末层末步),广播到每个时间步,与词嵌入 **cat** 后进 GRU → GRU 输入维 = embed_size + num_hiddens;
3. `dense = Linear(h, vocab)` 把每步隐状态映成目标词表 logits。

输出 (n, num_steps, vocab)——每个位置一个目标词分布。

## 四、掩码损失 MaskedSoftmaxCELoss(本节核心工程件)

问题:`<pad>` 只是垫料,若计入损失,模型会花大量容量学"预测填充",短句被长句绑架。

做法:`sequence_mask` 生成 0/1 掩码(t < valid_len 为 1),乘到逐位置交叉熵上,`<pad>` 位置损失归零。

健全性检查实测:有效长度 4/2/0 → 损失 **2.3026 / 1.1513 / 0.0000**(位置减半损失减半;全屏蔽归零)——精确符合预期。

`sequence_mask` 的通用性:对 (n, T, 任意后维) 张量只动时间步维,后续 §10 掩码注意力(填 -1e6)复用同一函数。

## 五、训练:teacher forcing(强制教学)

```
dec_input = [<bos>, y_1, ..., y_{T'-1}]   # 标签左移一位
目标      = [y_1, ..., y_{T'-1}, <eos>]
```

解码器每步喂**真实标签**而非模型预测。好处:(1) 整句一次前向,并行;(2) 避免训练早期"一步错步步错"的错误雪崩。代价:训练/推理分布不一致(exposure bias)——练习 4 讨论。

其他细节:Xavier 初始化(Linear + GRU 全部权重)、Adam lr=0.005、梯度裁剪 1、loss 按**有效词元数**归一(短句不吃亏)。

## 六、预测:逐词贪心 + <eos> 终止

`predict_seq2seq`:编码源句 → 从 `<bos>` 起,每步 `argmax` 取词、喂回下一步,遇 `<eos>` break。与训练的对称性:训练并行喂真值,预测串行喂自己的输出。

## 七、BLEU(评估指标)

$$\text{BLEU} = \exp\left(\min\left(0, 1 - \frac{\mathrm{len}_{label}}{\mathrm{len}_{pred}}\right)\right) \prod_{n=1}^{k} p_n^{1/2^n}$$

- p_n:预测句 n-gram 出现在标签句的比例,**带配额**(标签中每种 n-gram 计数耗尽即停,防止 "the the the" 刷分);
- 指数项:短预测惩罚——`bleu('a b', 'a b c d e f', 2)` 实测 = **0.1353**(= e^-2):p_1=p_2=1 但长度失衡照样重罚;
- 权重 1/2^n:长 n-gram 更难,命中加权。完全一致 = 1.0。

## 八、练习题答案

**练习 1(调参)**:embed/h 增大 + epoch 增大 → loss 缓降,但 600 对句子上很快过拟合(dropout 0.1 已在抑制);调大 num_examples(更多数据)+ 相应增大模型才是正道。

**练习 2(不用掩码会怎样)**:`<pad>` 位置被强制预测 → 损失被大量"学预测填充"的伪任务稀释,有效词元的梯度被摊薄,收敛变慢且更差;且短句(有效长度 3-4,填充 6-7 个)的损失被填充主导,模型偏向输出 `<pad>`。掩码不是锦上添花,是正确性问题。

**练习 3(编/解码器层数或宽度不同)**:不能直接传 state。方案:(a) 线性投影 $W \in \mathbb{R}^{h_{\mathrm{enc}} \times h_{\mathrm{dec}}}$ 把编码器状态映射到解码器尺寸(层间同样投影);(b) 只用匹配的部分/复制填充;(c) 把编码器末层状态 broadcast 到各层。工程上常见做法是加投影层——Transformer 的 memory 直接是 (T,n,d),无此约束。

**练习 4(训练时喂预测而非真值)**:free-running 训练。问题:早期模型输出接近随机,decoder 输入分布 garbage-in,训练信号极弱、几乎不收敛;且无法并行(必须逐步生成)。折中:scheduled sampling(按概率在真值/预测间切换,课程式退火)——正是为缓解 exposure bias 提出。

**练习 5(LSTM 替换 GRU)**:nn.GRU→nn.LSTM 两处;注意 state 变 (h, c) 元组,init_state/解码器里 state[-1] 取的是 c(LSTM 元组最后一个),语义会变——要么取 h(state[0][...]),要么改用元组处理。PPL/BLEU 在此小数据集上预计与 GRU 相当。

**练习 6(其他输出层设计)**:(a) 每步多个候选(beam,§9.8);(b) 输出层与目标词嵌入**权重共享**(tie embedding,减参数防过拟合,小词表上显著);(c) softmax 因式分解/层级 softmax(大词表);(d) copy 机制(未登录词直接从源句拷)。

## 九、实测(2026-08-15,RTX 4070 Ti SUPER)

| 项 | 结果 |
|---|---|
| 训练(300 epoch, 600 对, Adam) | **loss 0.019**,28,178 词元/s |
| go . → va ! | BLEU **1.000** |
| i lost . → j'ai perdu . | BLEU **1.000** |
| he's calm . → il est paresseux .(真:il est calme .) | BLEU 0.658 |
| i'm home . → je suis chez ici .(真:je suis chez moi .) | BLEU 0.752 |

- 短句完美;三四词句开始"语义漂移"(calm→paresseux 懒惰,home→ici 这里)——600 对语料的覆盖 + 定长瓶颈,长句信息密度超出 32 维上下文的容量;
- 这正是注意力机制的用武之地(解码每个词时按需回看源句),第 10 章开篇。

**环境工程(重要)**:**第六批补丁**——新版 d2l 的 `EncoderDecoder.forward` 只返回解码器输出(单张量),第一版 notebook 的 `Y_hat, _ = net(...)` 解包失败(`ValueError: too many values to unpack`)。已把第一版 `EncoderDecoder`(返回 (output, state) 元组)追加进 site-packages 并固化 d2l_patch.py,重启内核后通过。**教训:try/except 里跑 traceback.print_exc() 输出进 stderr 会被 execute_code_on_kernel 吞掉,复现错误别包 try。**

## 十、下一步

[§9.8 束搜索](./08-beam-search.md):贪心解码每步只留最优一个词——本节 BLEU 0.658 的句子换个词序可能更高。束搜索保留 k 个候选序列,用与 BLEU 同构的对数分数选全局更优的输出。
