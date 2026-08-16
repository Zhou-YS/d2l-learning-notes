# 循环神经网络的简洁实现:`06-rnn-concise.ipynb`

> 对应 notebook:`pytorch/08-chapter_recurrent-neural-networks/06-rnn-concise.ipynb`
> 用 `nn.RNN` 替掉 §8.5 的手工 Python 循环。核心认识:**nn.RNN 只是循环层,不含输出层**——还要自己包一层 RNNModel 补独热输入和 h→词表 的输出全连接层。训练复用 §8.5 的 train\_ch8,速度提升数倍。

---

## 一、nn.RNN 接口要点(与从零版的三个差别)

| 维度 | §8.5 从零版 | nn.RNN |
|---|---|---|
| 隐状态形状 | (n, h) | **(层数, n, h)**——多了层数维 |
| 前向 | Python for 循环逐时间步 | 一次喂 (T, n, N),内部 cuDNN 融合算完 |
| 输出 Y 的含义 | 已经是词表 logits (T\*n, N) | **是每个时间步的隐状态 (T, n, h)**,不是 logits |

第 3 点最容易踩:nn.RNN 的"输出"不含输出层计算,必须再过 `Linear(h, N)` 才能当语言模型的预测。双向(bidirectional)时输出维×2,RNNModel 里已按 num\_directions 处理。

## 二、RNNModel 包装类(docstring 见 notebook cell)

结构:`__init__` 存 rnn\_layer + 建 Linear;`forward` 做 独热→循环层→展平→Linear;`begin_state` 按 LSTM(元组)与否(张量)分支返回全 0 状态——这样同一类可直接换 nn.GRU/nn.LSTM(第 9 章复用)。

形状流转:(n,T) 索引 → (T,n,N) 独热 → (T,n,h) → (T\*n, h) → (T\*n, N) logits。

## 三、训练

超参与 §8.5 完全一致(500 epoch, lr=1),直接调 `d2l.train_ch8`(§8.5 的 #@save 函数,已补丁进本机 d2l)。

未训练预测:'time traveller**ksmklmkksk**'(随机权重→随机字符;从零版是复读 a,因初始化差异)。

## 四、练习题答案

**练习 1(能过拟合吗)**:能。语料只有 1 万词元,把 num\_hiddens 加大(如 1024)+ epoch 拉长,训练 PPL 可逼近 1(逐字背书),但生成文本只会复读原文片段——过拟合在语言模型上的表现是"背课文"而非泛化语法。

**练习 2(加隐藏层数)**:`nn.RNN(28, 256, num_layers=2)` 可直接用(隐状态形状自动变 (2,n,h),begin\_state 已兼容)。模型更深、单层更慢,小语料上困惑度改善有限,还更易梯度不稳——深层 RNN 需要配合残差连接等技巧(§9 深度 RNN 节会讲)。

**练习 3(自回归模型)**:把输入从独热字符换成含噪声的标量观测(§17《kaggle house》前的时间序列套路),X 形状 (T, n, 1),输出层 Linear(h, 1) 出回归值,T=1 逐步滚动预测——正弦波合成数据上是标准demo。

## 五、实测(2026-08-15,RTX 4070 Ti SUPER)

| 模型 | 隐藏单元 | PPL | 速度 | 备注 |
|---|---|---|---|---|
| §8.5 从零(h=512, 顺序分区) | 512 | 1.1 | 113,883 词元/s | Python 循环 |
| §8.5 从零(h=512, 随机采样) | 512 | 1.2 | 83,029 词元/s | |
| **§8.6 nn.RNN(h=256)** | 256 | **1.3** | **592,237 词元/s** | cuDNN 融合,**5.2× 加速** |

- nn.RNN 版 PPL 1.3 略高于从零版 1.1——隐藏单元 256 vs 512(容量更小)+ 随机初始化差异,不是 API 本身的劣势;
- 速度 59 万词元/s = 从零版 5.2 倍:cuDNN 把整个序列的循环计算融成一个内核,消掉 Python 逐时间步开销;
- 生成样例:'time traveller held in his hand was a glitteringmetallic framewo'——流畅类英语。

**环境记录**:本 notebook 调用的 `d2l.train_ch8/predict_ch8/grad_clipping/train_epoch_ch8` 也被新版 d2l 删了,已作为第四批补丁追加进 site-packages 并固化到 `pytorch/d2l_patch.py`(打补丁后需重启内核)。

## 六、下一步

实现层面 RNN 闭环(从零+简洁两版)。下一节 [§8.7 通过时间反向传播(BPTT)](./07-bptt.md) 从数学上分析梯度沿时间维的流动——为什么消失/爆炸不可避免、截断 BPTT(§8.5 里 detach 的理论依据)如何取舍。
