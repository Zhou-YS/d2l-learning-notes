# 语言模型和数据集:`03-language-models-and-dataset.ipynb`

> 对应 notebook:`pytorch/08-chapter_recurrent-neural-networks/03-language-models-and-dataset.ipynb`
> 本节定义"语言模型要学什么"(联合概率按链式法则拆成条件概率),用《时间机器》实证**齐普夫定律**,并解决"长序列怎么切成 mini-batch"——**随机采样 vs 顺序分区**两种策略,它们的差别直接影响后面 RNN 训练时要不要跨 batch 传隐藏状态(§8.5/§8.6 的伏笔)。

---

## 一、语言模型:给序列打分

语言模型的目标是学 **P(x\_1, x\_2, ..., x\_T)**——"这句话有多像人话"。按概率链式法则拆:

$$P(x_1, x_2, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \ldots, x_{t-1})$$

例如 "the man who ... ran" 要比 "man the ... who ran" 概率高得多。参数量恐怖的地方在于:**每个条件概率的"前文长度"都不同**——t 越往后,条件里塞的词越多。统计方法(Markov 假设 + n-gram)与神经方法(RNN/Transformer)都是在近似这个乘积。

## 二、n-gram:用 Markov 假设砍条件长度

一阶 Markov 假设:当前词只依赖前 n-1 个词。

| 模型 | 假设 | 公式 |
|---|---|---|
| unigram | 词与词独立 | $P(x_1..x_T) \approx \prod P(x_t)$ |
| bigram | 依赖前 1 词 | $\prod P(x_t \mid x_{t-1})$ |
| trigram | 依赖前 2 词 | $\prod P(x_t \mid x_{t-1}, x_{t-2})$ |

参数量指数增长($|V|^n$),n 大了数据根本不够估——这就是本节实测要暴露的问题。

## 三、齐普夫定律:为什么 n-gram 走不远

对《时间机器》词级语料统计频率并按名次排序,得到:

$$n_i \propto \frac{1}{i^{\alpha}}$$

第 i 常用词的词频与名次的 α 次方成反比(α 经验值约 1;本机 top-100 log-log 拟合:unigram α≈0.91,见第七节)。

**后果:长尾里全是只出现一次的词**(本机实测 hapax:2397/4579 ≈ 52% 的词型只出现一次)。这些词的 bigram/trigram 条件概率几乎全是 0/极端稀疏——n-gram 模型在词级天然稀疏,这就是后面要用神经语言模型的根本原因。注意频率衰减从 unigram→trigram 逐级放缓(top3: 2261→309→59),但那是因为"词组"天然更长尾更分散,不改变稀疏结论。

> 与 §8.2 的衔接:§8.2 的 Vocab 用 min\_freq 滤低频词、`<unk>` 兜底,正是应对这个长尾;本节实证了"为什么要滤"。

## 四、长序列切分:两种采样策略

训练要 mini-batch,但语言是一条长流。把长度 N 的语料切成形状 (batch\_size, num\_steps) 的子序列,有两种切法:

### 4.1 随机采样(seq\_data\_iter\_random)

- 先随机丢弃开头 0~num\_steps-1 个词元(randint(0, num\_steps-1));
- 切成等长子序列后**打乱顺序**,凑 batch;
- **相邻两个 batch 的子序列在原文中不一定相邻**(位置全被打乱)。

### 4.2 顺序分区(seq\_data\_iter_sequential)

- 随机偏移 randint(0, num\_steps)(注意比随机采样多 1 个可取值);
- 语料按行 reshape 成 (batch\_size, -1):**每行是原文连续片段**,行间也是相邻的;
- 切窗口时 batch 内各行同步右移——**相邻 batch 天然首尾相接**。

### 4.3 对 RNN 训练的实际影响(重要伏笔)

| | 随机采样 | 顺序分区 |
|---|---|---|
| 相邻 batch 连续吗 | 否 | 是 |
| 下个 batch 开始时 | **必须 detach/清零隐藏状态**(前文无关) | 理论上可以**沿用上一 batch 的隐藏状态**(前文恰好是连续的) |
| 梯度回传范围 | 单个窗口内 | 跨 batch 也可回传(通常仍 detach 控制成本) |

§8.5 从零实现时会看到一个 `detach_hidden` 开关,§8.6 简洁实现中 `state` 的处理,都源于此。

> 两种策略共同点:Y 都是 X 右移一位——语言模型的自监督目标就是"用前文预测下一个词",标签免费。

## 五、练习题答案

**练习 1(一元语法连续采样约多少 batch 后循环)?** 一元语法下 P(x\_t) 与位置无关,切分方式不影响模型;顺序分区约 $\lfloor N/(b \cdot n) \rfloor$ 个 batch 后语料耗尽一个 epoch(实际因随机偏移略少)。

**练习 2(随机采样对语言建模还适用吗)?** 适用——本节的随机采样本来就是"子序列内部连续、子序列之间乱序"。它牺牲了跨 batch 的连续性,换来每个 epoch 不同的 batch 组成(正则化效果);语言建模完全可用,只是 RNN 隐藏状态不能跨 batch 传递。

**练习 3(hypernym 上位词)?** "chairman"/"chair" 同词干、"company/companies" 屈折变化,这类现象说明词元化策略(§8.2 的 stem/lemma)会影响词表大小与稀疏度;Zipf 长尾里的低频词大量是屈折变体,词干化能把它们并回高频类,缓解稀疏。

**练习 4(绝对词频 vs 相对词频)?** 相对词频 = 绝对词频 / 总词元数,可直接解释为 unigram 概率估计(极大似然);Zipf 拟合用绝对词频与用相对词频只差一个常数因子,log-log 图斜率(α)不变。

**练习 5(近似二阶 n-gram 需要多少内存)?** 词表 V=4579 时 bigram 参数 $V^2 \approx 2.1 \times 10^7$ 个计数,float32 约 84MB,可行;trigram $V^3 \approx 9.6 \times 10^{10}$ × 4B ≈ 383GB,单机放不下——指数增长的直观感受。

**练习 6(读 wiki-dataset.md)** 略(资料题):大意是真实大语料(维基)的 Zipf 更平缓但长尾更重,hapax 比例更高,进一步支持神经语言模型。

## 六、本节函数(第一版接口,已补丁进 d2l)

| 函数 | 输入 | 输出 | 用途 |
|---|---|---|---|
| `seq_data_iter_random(corpus, batch_size, num_steps)` | 词元索引列表, 标量, 标量 | yield (X, Y),各 (b, n) | 随机采样 mini-batch |
| `seq_data_iter_sequential(...)` | 同上 | 同上 | 顺序分区 mini-batch |
| `SeqDataLoader(batch_size, num_steps, use_random_iter, max_tokens)` | 4 个标量 | 迭代器,带 .vocab | 封装上面两者 |
| `load_data_time_machine(batch_size, num_steps, use_random_iter=False, max_tokens=10000)` | 标量 | (data\_iter, vocab) | 一行加载数据+词表(字符级, len(vocab)=28) |

各函数完整 docstring 已写进 notebook 对应 cell。

## 七、实测(2026-08-15,RTX 4070 Ti SUPER 环境,CPU 即可)

| 项目 | 结果 |
|---|---|
| 语料 | 3221 行;词级 unigram 词型 4579 |
| unigram top5 | the 2261 / i 1267 / and 1245 / of 1155 / a 816 |
| bigram top3 | (of,the) 309 / (in,the) 169 / (i,had) 130 |
| trigram top3 | (the,time,traveller) 59 / (the,time,machine) 30 / (the,medical,man) 24 |
| Zipf α(top100 log-log) | unigram 0.914 / bigram 0.592 / trigram 0.408 |
| hapax(只出现一次的词型) | 2397 / 4579 ≈ 52% |
| 采样演示 | my\_seq=range(35), b=2, n=5:随机采样 3 个 batch(子序列乱序)、顺序分区 2 个 batch(行连续、batch 首尾相接),均验证 Y=X 右移一位 |
| zipf 图 | unigram/bigram/trigram 三条 log-log 曲线,斜率逐级变缓 ✓ |

**踩坑记录(新版 d2l 兼容,已全部固化进 `pytorch/d2l_patch.py`)**:
1. 新版 DATA\_HUB 删除了 `time_machine` 键 → 补注册(S3 直链 + SHA1,本地 `data/timemachine.txt` 已存在,sha1 校验通过直接命中缓存);
2. 新版 `Vocab` 用 `sorted(set(...))` 建词表索引,str `<unk>` 与 bigram 元组混排 TypeError → 改成 `key=str` 排序(对 str 词元行为完全不变);
3. 两个补丁都要求**重启内核**才生效(模块已加载进内存)。

## 八、下一步

数据管道就绪(§8.2 词元化+词表 → 本节语言模型目标+mini-batch 切分)。下一节 [§8.4 循环神经网络](./04-rnn.md) 终于请出主角:用**带隐藏状态的循环结构**近似 $P(x_t \mid x_{t-1}, \ldots)$——本节"隐藏状态跨 batch 传递"的伏笔在那里兑现。
