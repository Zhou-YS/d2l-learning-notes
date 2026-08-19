# 第 8 章 循环神经网络 · 学后回顾(验证版)

> 对应 `pytorch/08-chapter_recurrent-neural-networks/` 全部 7 节(§8.1–§8.7),2026-08-13/15 在 RTX 4070 Ti SUPER 上全部注释 + 运行完毕(§8.1 序列模型、§8.2 文本预处理在更早会话完成)。
> 本文是**验证版**:串起全章技术主线、汇总实测、记录环境工程问题。细节见各节笔记。

---

## 一、技术主线

**从"序列是什么"到"能训练的语言模型"**:

| 节 | 解决的问题 | 关键产出 |
|---|---|---|
| §8.1 序列模型 | 序列预测 = 条件概率链;自回归/隐变量两条路 | $P(x_t) \leftarrow$ 前文;隐变量模型 $h_t = f(x_t, h_{t-1})$ |
| §8.2 文本预处理 | 文本→数字 | tokenize(字符/词)→ Vocab(min\_freq、\<unk\>) |
| §8.3 语言模型与数据 | 目标函数 + mini-batch 切分 | 链式分解、Zipf 实证、随机采样 vs 顺序分区 |
| §8.4 RNN 概念 | 隐变量模型的具体化 | $\mathbf{H}_t = \phi(\mathbf{X}_t \mathbf{W}_{xh} + \mathbf{H}_{t-1} \mathbf{W}_{hh} + \mathbf{b}_h)$;拼接等价 |
| §8.5 从零实现 | 每个部件可见 | 独热、rnn 循环体、预热+自回归预测、梯度裁剪、隐状态三情况 |
| §8.6 简洁实现 | 工程化 | nn.RNN(只含循环层!)+ RNNModel 补两头;cuDNN 5× 速度 |
| §8.7 BPTT | 为什么需要 detach/裁剪 | 梯度含 $\mathbf{W}_{hh}$ 高次幂→消失/爆炸;规则截断=detach 的理论 |

**一条暗线**:§8.3 埋的伏笔(顺序分区可传隐藏状态)→ §8.5 兑现(state 沿用 + detach)→ §8.7 给出数学解释(截断 BPTT)。

## 二、全章实测总表(RTX 4070 Ti SUPER)

| 实验 | 模型/配置 | PPL | 速度 |
|---|---|---|---|
| §8.3 Zipf | 词级 top100 log-log 拟合 | α: unigram 0.914 / bigram 0.592 / trigram 0.408;hapax 52% | — |
| §8.5 从零 | h=512, 顺序分区, 500 epoch | **1.1** | 113,883 词元/s |
| §8.5 从零 | h=512, 随机采样, 500 epoch | 1.2 | 83,029 词元/s |
| §8.6 nn.RNN | h=256, 500 epoch | 1.3 | **592,237 词元/s**(5.2×) |

- 所有 PPL 远低于 28(均匀基线),生成文本是流畅类英语;
- 顺序分区 < 随机采样 PPL(前文连续),Python 循环 < cuDNN 速度(融合内核)——两条理论预期都被实证。

## 三、环境工程记录(重要,跨章适用)

1. **新版 d2l 兼容补丁体系**(已全部固化进 `pytorch/d2l_patch.py`,重装 d2l 后重跑 + 重启内核):
   - 第二批:read\_time\_machine / load\_corpus\_time\_machine / seq\_data\_iter\_\*/ SeqDataLoader / load\_data\_time\_machine;
   - 第三批:DATA\_HUB 注册 time\_machine(新版删了此键);
   - 顺手修:Vocab 的 `sorted(set(...))` → `key=str`(bigram 元组词元兼容);
   - 第四批:train\_ch8 / train\_epoch\_ch8 / predict\_ch8 / grad\_clipping(§8.6 起依赖)。
2. **Windows commit 内存坑**:41 个残留 ipykernel(PyCharm 每个打开过的 notebook 一个,kill\_notebook 不真正杀进程)各占 2.5–18GB 虚拟内存,合计吃满 183GB commit 上限 → 新内核加载 torch 报 `WinError 1455 页面文件太小`。批量跑期间定期清 `ipykernel_launcher` 进程。
3. **改 site-packages 后必须重启内核**——模块已加载进内存,改源码不生效。

## 四、各节笔记索引

[01 序列模型](./01-sequence-models.md) · [02 文本预处理](./02-text-preprocessing.md) · [03 语言模型和数据集](./03-language-models-and-dataset.md) · [04 RNN](./04-rnn.md) · [05 从零实现](./05-rnn-scratch.md) · [06 简洁实现](./06-rnn-concise.md) · [07 BPTT](./07-bptt.md)

## 五、下一步

vanilla RNN 的能力与死穴都已看清(死穴 = BPTT 的梯度消失)。第 9 章现代循环神经网络:GRU/LSTM 用门控修梯度、深度/双向 RNN、机器翻译引出的编码器-解码器与束搜索——是通往第 10 章注意力的必经栈道。
