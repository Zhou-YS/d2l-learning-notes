# 第 9 章 现代循环神经网络 · 学后回顾(验证版)

> 对应 `pytorch/09-chapter_recurrent-modern/` 全部 8 节(§9.1–§9.8),2026-08-15 在 RTX 4070 Ti SUPER 上全部注释 + 运行完毕(§9.1 GRU、§9.2 LSTM 含两次 500-epoch 训练;§9.7 seq2seq 300-epoch 训练)。
> 本文是**验证版**:对照学前导览([00-chapter-overview.md](./00-chapter-overview.md))的四条学习目标逐项检验,汇总全章实测,记录环境工程问题。

---

## 一、学前目标逐条验证

**目标 1:说清 GRU/LSTM 的门各自挡住什么** ✅
- GRU:重置门管短期(算候选时甩掉多少旧包袱),更新门管长期(新状态里旧记忆占几成);Z≈1 = 梯度高速公路;
- LSTM:三道门 + 双状态线——C 只做加法更新(长程通道),$\mathbf{H} = \mathbf{O} \odot \tanh(\mathbf{C})$(门控读出);F 与 I 解耦比 GRU 的 Z 一箭双雕更灵活;
- 实证:同配置 nn 版 PPL——vanilla RNN 1.3 vs GRU 1.0 vs LSTM 1.1,门控在万词元小语料上优势已可见。

**目标 2:会按需组合 RNN 变体** ✅
- 深度(num_layers=2):实测 PPL 1.2、速度 31.0 万(近乎减半)——小语料上深度是负资产,容量↑数据不足→优化更难;
- 双向:PPL 1.1 好看但生成 "travellerererer..." 崩坏——训练指标测的是"双向条件预测",自回归生成时未来不存在。**双向只用于编码/填空,绝不用于生成**;
- 适用边界记牢:生成任务(语言模型/解码器)单向;理解任务(NER/编码器/§15 情感分析/BERT)可双向。

**目标 3:理解编码器-解码器分工** ✅
- 接口三件套(Encoder/Decoder/EncoderDecoder)→ seq2seq 填实体;
- teacher forcing(标签左移一位喂解码器,整句并行)vs 自回归预测(逐词喂自己的输出,\<eos\> 停);
- 定长瓶颈实锤:600 对句子上 loss 0.019、短句 BLEU 1.0,但 "he's calm ." 只有 0.658——32 维上下文装不下长句;

**目标 4:掌握束搜索** ✅
- 贪心反例:逐步最优 0.048 < 换步次优 0.054,序列概率不可分解;
- 束搜索 O(k|Y|T'),长度归一化 $\frac{1}{L^\alpha}\sum \log P$ 补偿长候选;解码策略选型=任务性质(翻译要束搜索,生成要采样)。

## 二、全章实测总表(RTX 4070 Ti SUPER,2026-08-15)

| 节 | 实验 | 结果 |
|---|---|---|
| §9.1 | 从零 GRU(h=256, 500ep) | PPL 1.1,41,111 词元/s |
| §9.1 | nn.GRU | PPL **1.0**,487,906 词元/s |
| §9.2 | 从零 LSTM(h=256, 500ep) | PPL 1.1,34,010 词元/s |
| §9.2 | nn.LSTM | PPL 1.1,529,093 词元/s |
| §9.3 | 2 层 nn.LSTM | PPL 1.2,310,466 词元/s(层↑速度↓) |
| §9.4 | 2 层双向 nn.LSTM | PPL 1.1,184,758 词元/s,生成崩坏(预期) |
| §9.5 | 数据管线 | 全量 src_vocab 10,012;600 对 (184, 201) |
| §9.7 | seq2seq(600 对, 300ep, Adam) | loss **0.019**,28,178 词元/s;BLEU 1.0/1.0/0.658/0.752 |
| §9.7 | MaskedLoss 健全性 | 有效长 4/2/0 → 2.3026/1.1513/0.0000 |
| §9.7 | bleu 短句惩罚 | ('a b' vs 6 词标签) = e^-2 = 0.1353 |

横向结论:门控(PPL 1.0-1.1 vs 1.3)> 堆深(小数据无效)> 双向(只对训练指标有效);cuDNN 简洁实现普遍比从零快 12-15×。

## 三、环境工程记录(新增,跨章适用)

1. **第六批补丁**:新版 d2l `EncoderDecoder.forward` 只返回解码器输出单张量,第一版 notebook 的 `Y_hat, _ = net(...)` 解包失败 → 把第一版 `EncoderDecoder`(返回 (output, state))追加进 site-packages/d2l/torch.py,固化进 d2l_patch.py,重启内核生效。至此补丁共六批 + Vocab sort 修复;
2. **docstring 转义坑**:edit_notebook 传参时 `\t`/`\n` 字面转义会被解释成真实制表/换行符 → SyntaxError。规避:代码用 `chr(9)`/`chr(10)`,docstring 文字描述;
3. **execute_code_on_kernel 会吞 stderr**:try/except + traceback.print_exc() 的输出看不到,误判"跑通了"。复现错误时**裸跑**让异常直接抛出;
4. d2l 符号要用 `from d2l import torch as d2l` 再取(`import d2l` 拿不到 Animator 等)。

## 四、各节笔记索引

[00 学前导览](./00-chapter-overview.md) · [01 GRU](./01-gru.md) · [02 LSTM](./02-lstm.md) · [03 深度 RNN](./03-deep-rnn.md) · [04 双向 RNN](./04-bi-rnn.md) · [05 机器翻译数据集](./05-machine-translation-and-dataset.md) · [06 编码器-解码器](./06-encoder-decoder.md) · [07 seq2seq](./07-seq2seq.md) · [08 束搜索](./08-beam-search.md)

## 五、下一步

第 9 章留下两个钩子,都是第 10 章的入口:
1. **定长瓶颈**(§9.6/9.7 反复强调)→ §10.1 注意力:解码每步对编码器全量 output 加权聚合,按需回看;
2. **双向 RNN 的"看两侧"思想**(§9.4)→ 自注意力让每个位置直接看所有位置,一步到位——Transformer 登场。
