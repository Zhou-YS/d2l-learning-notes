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

编码器把整句压进 `state[-1]`(上下文变量 c);解码器**每个时间步**都把 c 与词嵌入拼接喂入 GRU(Cho et al. 设计:$S_{t'} = g(y_{t'-1}, c, s_{t'-1})$)。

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

## 七、BLEU(评估指标;详细拆解补录 2026-08-19)

**要解决的问题**:翻译没有唯一正确答案("i'm home" 译 "je suis chez moi" 或别的说法都行),不能要求逐词相等;但又需要一个 [0,1] 的自动分数比较模型。BLEU(Papineni 等,IBM,2002)的思路:**数连续词块(n-gram)的重合度**——单个词对说明用词对,连续多个词一起对,还说明语序和搭配也对。

### 7.1 部件一:n-gram 精确率 p_n

$$p_n = \frac{m_n}{c_n}$$

- $m_n$:候选句(预测)中能在参考句(标签)里找到、且配额未耗尽的 n-gram 个数;
- $c_n$:候选句的 n-gram 总数,即 $\mathrm{len}_{pred} - n + 1$。

方向要看清:分母是**候选句**的 n-gram 数——这是精确率(precision,"说出去的词有多少对"),不是召回率("该说的说全没有")。漏译不直接扣分,只有下面的短句惩罚间接管长度。为什么这样设计:一句原文可以有很多合法译法,参考句只是其中一种;若按召回率算,"换了一种正确说法"的好翻译会被冤枉。

### 7.2 部件二:配额(防重复词刷分)

朴素数法有个漏洞:候选 "the the the the" 对参考 "the cat is on the mat",4 个 "the" 全部"命中",p_1 = 4/4 = 1。修补规则:**参考句里每种 n-gram 最多被匹配它出现的次数**——"the" 在参考里出现 2 次,至多配 2 个,p_1 = 2/4 = 0.5。代码实现就是查表扣减(标签 n-gram 建计数表,命中一次扣一个,耗尽不再算);本 notebook 与 site-packages 的 `d2l.bleu` 都带配额。

### 7.3 部件三:短句惩罚 BP(Brevity Penalty)

$$\mathrm{BP} = \exp\left(\min\left(0,\ 1 - \frac{\mathrm{len}_{label}}{\mathrm{len}_{pred}}\right)\right)$$

堵另一个漏洞:既然只看精确率,**输出越短越容易全对**——只说一个最有把握的词,p_1 = 1,近乎满分。规则:候选**短于**参考 → 乘一个小于 1 的折扣(短得越多罚得越狠);候选不短于参考 → $\min(0, \cdot)$ 截成 0 → BP = 1,**说长了不罚**。

实测:`bleu('a b', 'a b c d e f', 2)` = **0.1353**。手算:$\mathrm{len}_{pred} = 2$、$\mathrm{len}_{label} = 6$ → $1 - 6/2 = -2$ → BP = $e^{-2}$;两个词全命中,$p_1 = p_2 = 1$;总分 = $e^{-2} \times 1 \times 1$ = 0.1353——词全对,却因"只说了一小半"被重罚。

### 7.4 总公式:BP × 加权几何平均

$$\mathrm{BLEU} = \exp\left(\min\left(0,\ 1 - \frac{\mathrm{len}_{label}}{\mathrm{len}_{pred}}\right)\right) \cdot \prod_{n=1}^{k} p_n^{1/2^n}$$

- **为什么用乘积开方(几何平均)而不是平均**:几何平均有"一票否决"性——任何一个 $p_n = 0$,总分直接归零,逼着模型每一阶都得有命中。算术平均下 $p_1 = 1, p_2 = 0$ 还能拿 0.5,太宽松。
- **权重 $1/2^n$**(1/2, 1/4, 1/8, …):d2l 教学版的设定,一元语法权重最大、阶数越高权重越小——玩具短句上三元以上常常全零,这样分数不至于动辄归零。标准 BLEU 用 k = 4、各阶均匀权重 1/4,并对零命中做平滑。
- **k**:参与计分的最高阶。教材与本 notebook 的评估都用 **k = 2**(句子才 3~5 个词,四元语法没有信息量)。

### 7.5 手算三例(全部为本节实测数据,可复核)

**例 1(完全一致)**:pred = "va !",label = "va !"
长度相等 → BP = 1;$p_1 = 2/2 = 1$,$p_2 = 1/1 = 1$ → BLEU = $1 \times 1^{1/2} \times 1^{1/4}$ = **1.000** ✓

**例 2(错一个实义词)**:pred = "il est paresseux .",label = "il est calme ."
长度相等 → BP = 1。
- 1-gram:候选 {il, est, paresseux, .},只有 paresseux 不在参考 → $p_1 = 3/4$;
- 2-gram:候选 {il est, est paresseux, paresseux .},只有 "il est" 命中 → $p_2 = 1/3$;
- BLEU = $(3/4)^{1/2} \times (1/3)^{1/4}$ = 0.866 × 0.760 = **0.658** ✓

注意**错误的传染性**:4 个词只错 1 个,分数却掉到 0.66——包含 paresseux 的两个二元语法("est paresseux"、"paresseux .")全断。错一个词 ≈ 废掉它前后所有搭配;n-gram 阶数越高,废得越多。

**例 3(错一个词,句子更长)**:pred = "je suis chez ici .",label = "je suis chez moi ."
BP = 1;$p_1 = 4/5$(ici 不在);2-gram 候选 {je suis, suis chez, chez ici, ici .} 命中前两个 → $p_2 = 2/4$;
BLEU = $(4/5)^{1/2} \times (2/4)^{1/4}$ = 0.894 × 0.841 = **0.752** ✓
同样错一个词,句子更长 → 完好的 2-gram 比例更高(2/4 vs 1/3),分数略高。

### 7.6 怎么读这个指标

- 1.0 = 每阶 n-gram 全命中且长度不吃亏;**同一任务内横向比较可靠**(§9.8 束搜索就用它比不同候选序列);
- 它是**表面字符串匹配**:同义替换(calme → paresseux)、等价的语序变换都会被判"错"——BLEU 低不一定翻译差;但同语料同参考下,BLEU 高通常确实更好;
- 与困惑度分工:PPL 是**训练内部指标**(模型给真实句子的概率,低好);BLEU 是**任务外部指标**(输出与参考的重合度,高好)——生成的质量最终要看外部指标;
- 教学简化 vs 标准:d2l 版单参考句、固定权重 $1/2^n$;标准 BLEU 多参考句、均匀权重、零命中平滑;工业界还分 sentence-BLEU(逐句算再平均,训练监控用)与 corpus-BLEU(整个语料合并计数,测试集报告用,更稳)。

### 7.7 版本细节(本仓库)

site-packages 的 `d2l.bleu` 循环上限是 `min(k, len_pred)`——候选比 k 还短时自动降阶,防除零;notebook 里本地定义的 bleu 是 `range(1, k+1)`,**k 超过候选长度会 ZeroDivisionError**(本节评估固定 k=2、句子至少 2 词,从不触发;自己复用时留意)。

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
