# 预训练数据集:把 WikiText-2 变成 BERT 的"自助餐":`09-bert-dataset.ipynb`

> 对应 notebook:`pytorch/14-chapter_natural-language-processing-pretraining/09-bert-dataset.ipynb`
> 核心一句话:数据集类的唯一职责是把"一篇维基文章的段落"变成一个样本的全部七件套——NSP 的真假句对 + MLM 的 15% 掩蔽(80/10/10)——让 §14.10 的训练循环只管 `for X, segments, valid_lens, pred_positions, mlm_weights, mlm_Y, nsp_y in iter` 吃就行。

---

## 一、管线:段落 → 句对 → 词元 → 三种监督信号

```
wiki.train.tokens(按行=段落)
  → _read_wiki: strip+lower 后按 ' . ' 切句,只留 ≥2 句的段          15,496 段
  → _get_next_sentence: 50% 取真下一句(标1) / 50% 换随机句(标0)     nsp_y
  → get_tokens_and_segments: <cls> A <sep> B <sep> → tokens/segments
  → vocab.to_indices + pad 到 max_len=64                              X, segments, valid_lens
  → _get_mlm_data: 15% 位置 × (80% <mask>/10% 随机/10% 保持)          pred_positions, mlm_weights, mlm_Y
```

**为什么要预先生成**而不是训练时现造:一次遍历把全部样本的 MLM 掩蔽算完存成数组,DataLoader 就退化为纯查表+拼批,训练循环极简。代价见下面"三、取舍"。

## 二、一个样本的七件套(读 `_WikiTextDataset.__getitem__` 的速查表)

| 键 | 形状 | 含义 |
|---|---|---|
| `X` | (B, 64) | 已索引、已 pad 的 token 序列 |
| `X_segments` | (B, 64) | 0=A 段(含 `<cls>`/首 `<sep>`),1=B 段(含尾 `<sep>`),0=pad |
| `valid_lens` | (B,) | pad 前真实长度,给注意力当 mask |
| `pred_positions` | (B, 10) | 被预测词元的位置,**排序后** pad |
| `mlm_weights` | (B, 10) | 1=真预测位,0=补的 pad 位(§14.10 加权损失的权重) |
| `mlm_Y` | (B, 10) | 被挖掉词的原始 id(pad 处无意义,靠 weight 清零) |
| `nsp_y` | (B,) | 1=真相邻句对 |

花式索引技巧与 §14.8 同款:`X[batch_idx, pred_positions]` 里 `batch_idx` 用 `repeat_interleave` 造,一步完成跨批量按位抽取。

## 三、实现里三处"图省事"的取舍(读代码要看出来)

1. **掩蔽在整个数据集构造时一次性算定**——同一位置每个 epoch 都被掩同一个词。真 BERT(及 RoBERTa 论文)是**每个 epoch 动态重采样掩蔽**,等价于免费的数据增强;教材版为了管线简单放弃这点。
2. **句号是唯一分句符**——`' . '` 字面量切分,`!`/`?` 结尾的句子粘在上一句里。见练习 1 的实测。
3. **NSP 负例从全语料均匀抽段落再抽句**——均匀分布意味着高频主题(如年份页)与冷门长句被同概率抽中;负例太难(句子域完全不同)会削弱任务难度,后续 RoBERTa 直接**砍掉 NSP** 只留 MLM,侧面说明这个任务的负例设计争议很大。

## 四、本机实测数字(补测,临时格已删)

| 项 | 实测 | 教材/对照 |
|---|---|---|
| 段落数 | **15,496** | 教材一致 |
| `len(vocab)` (min_freq=5, 含 4 个保留词元) | **20,256** | 教材 20,297,差 41(见下"镜像") |
| 一个 batch (512, max_len=64, 10 预测位) | X/segments (512,64),valid_lens (512),其余三件 (512,10) | 形状全对 |
| min_freq=1 的词表 | **28,886** | vs min_freq=5 的 20,256,只大 1.43× |
| 只出现 1 次的词(hapax) | **仅 45 个** | 正常语料应占词表 40%+ |

**hapax=45 是全节最有信息量的数字**:说明 WikiText-2 发布时**已经把低频词预替换成 `<unk>`**(它是按固定词表预分词的语料,不是生文本)。这回答了一个隐含疑问——为什么 min_freq=1 只比 min_freq=5 多 8630 个词而不是翻几倍:2–4 次的词在,1 次的词早被造库者清掉了。**拿它当"真实语料"做实验时,要记得低频长尾已被人工削平。**

## 五、环境故事:一次死链引发的重建(必记)

- 教材下载源 `wikitext-2-v1.zip` 的 metamind S3 对象 **403 已死**,d2l-data 镜像也无此文件。
- 解法:从 Hugging Face 的 parquet 版 WikiText-2 **逐行重建** `.tokens` 文件 → 按教材 zip 结构打包 → 放 `pytorch/data/wikitext-2-v1.zip`,并用**教材原 sha1**(`857232a64651cb406bf10de4413a464e77e24c85`)注册进 `DATA_HUB`——`d2l.download` 缓存命中时不碰 URL,死链被彻底绕开。
- 重建质量验证:三个 split 行数 36,718/3,760/4,358 **精确一致**;train token 数 2,051,910 vs 官方 2,088,628,差恰 36,718 = 行数(官方统计把换行计作 token,**口径差而非文件差**)。词表差 41 是重建在极低频词上的微小扰动,不影响结论。
- 由此落了**第十四批补丁**(已进 site-packages 和 `d2l_patch.py`):① `DATA_HUB['wikitext-2']` 指向本地镜像;② `load_data_wiki` 强制 `num_workers=0`——`_WikiTextDataset` 是全内存数据集,Windows 上多进程 DataLoader 死锁(PTB/VOC 同款,第三次踩同一类坑,已是肌肉记忆)。
- 为读 parquet `pip install pyarrow`(25.0.1),**不在 environment.yml 快照里**,还原环境后需补装。

## 六、练习题答案

1. **换分句器(NLTK `sent_tokenize`/spaCy)效果如何**:本机用正则把分隔符从 `' . '` 扩成 `' [.!?] '` 实测:段落数 14,424 → 14,477,只 +53(+0.4%)。原因:维基文风里 `!`/`?` 极少,且大多出现在标题/引用里而标题行本来就被"≥2 句"过滤掉。**结论:对这个语料,精细分句器收益接近零,句号规则够用**;换到对话/小说语料(问句感叹句密度高)差距才会拉开。NLTK/spaCy 版本会多切出一些句号规则漏掉的边界(缩写 `Mr.`、小数点),那才是它们真正的价值,但这里体现不出来。
   - 顺带抓到教材实现的一个**隐藏不一致**:`_read_wiki` 的过滤条件在**未 strip 的行**上做(行尾的 `" . \n"` 里恰好含 `' . '`),而取值在 strip 后的行上做(行尾空格被吃掉,末句粘尾)。结果 15,496 段里有 **1,072 个"幽灵段落"**——被保留但实际不足两句,NSP 对数贡献为 0,白占内存。一致口径(都先 strip)下真段落数是 14,424。无碍正确性,但读代码时值得看出这一层。

2. **不过滤低频词元,词表多大**:实测 min_freq=1 → **28,886**(vs 默认 min_freq=5 → 20,256,只大 1.43×)。若在生语料上不过滤,词表通常爆炸数倍(英语 hapax 一般占 40%+);这里增幅小是因为 WikiText-2 造库时已预替换低频词(§四的 hapax=45)。不过滤的直接代价:MLM 输出层 `nn.Linear(num_hiddens, len(vocab))` 的参数和每次 softmax 都按词表线性涨——20,256→28,886 意味着 MLM 头 +43% 参数与计算,而多出来的 8,630 个词每个在语料里只出现 2–4 次,几乎学不出有意义的表示,纯亏。

## 七、承上启下

§14.8 的模型(BERTEncoder + MaskLM + NextSentencePred)和本节的数据(七件套样本流)都齐了。§14.10 把两者接上:按 `mlm_weights` 加权的 MLM 损失 + NSP 损失,画 loss/速度曲线,并做一次**用学到的 MLM 预测还原挖空词**的定性检查——那是"预训练真的学到了东西"的最直观证据。
