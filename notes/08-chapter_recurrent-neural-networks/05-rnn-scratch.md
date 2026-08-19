# 循环神经网络的从零开始实现:`05-rnn-scratch.ipynb`

> 对应 notebook:`pytorch/08-chapter_recurrent-neural-networks/05-rnn-scratch.ipynb`
> 把 §8.4 的公式逐行落成代码:独热编码 → 参数初始化 → rnn 循环体 → 预测(预热期+自回归)→ 梯度裁剪 → 训练循环(隐状态跨 batch 的三种情况)。训练两次 500 epoch(顺序分区 vs 随机采样)对比。

---

## 一、数据与独热编码

`load_data_time_machine(32, 35)`:batch 32、时间步 35,字符级词表 N=28。

索引不能直接进网络,最简单的编码是独热:索引 i → 长 28 的单位向量。两个关键形状变换:

- batch X 是 (n, T)——**先转置** X.T 成 (T, n) 再独热,得 (T, n, N);
- 时间步放最外层的目的:`for X in inputs` 逐时间步推进隐状态。

> 练习 1 的视角:独热 = 一个固定的(不可学习的)嵌入矩阵(单位阵)。nn.Embedding 等价于把"查表"变成可学习的——§8.6 的高价 API 内部就是这么做的。

## 二、五件套代码地图(全部带 docstring,见各 cell)

| 组件 | 签名 | 关键点 |
|---|---|---|
| get\_params | (vocab\_size, num\_hiddens, device) → 5 张量列表 | W\_xh(N,h)/W\_hh(h,h)/b\_h/W\_hq(h,N)/b\_q;randn×0.01 |
| init\_rnn\_state | (batch\_size, num\_hiddens, device) → (H,) | 全 0,**元组包装**兼容 LSTM 多状态 |
| rnn | (inputs, state, params) → ((T\*n, N), (H,)) | $\mathbf{H}=\tanh(\mathbf{X} \mathbf{W}_{xh} + \mathbf{H} \mathbf{W}_{hh} + \mathbf{b}_h)$ 逐时间步;输出沿 dim0 拼 |
| RNNModelScratch | 包装类,非 nn.Module | \_\_call\_\_ 里做独热+float32 转换 |
| predict\_ch8 | (prefix, num\_preds, net, vocab, device) → str | 预热期只更新 state;之后 argmax 自回归 |

形状自检:X(2,5) → Y(10,28),state (2,512) 不变。

## 三、预测:预热期 + 自回归

- **预热期(warm-up)**:把 prefix 的字符逐个喂进去,只更新隐状态、不取输出——让模型"读完前文";
- **生成期**:每步取 argmax 当下一个输入(贪心解码,结果确定);
- 未训练的网只会复读 `'time traveller aaaaaaaaaa'`(众数字符兜底)。

## 四、梯度裁剪:对付梯度爆炸

T 个时间步的反向传播是 O(T) 长的矩阵乘法链,范数易爆。裁剪公式:

$$\mathbf{g} \leftarrow \min\left(1, \frac{\theta}{\|\mathbf{g}\|}\right) \mathbf{g}$$

- ||g|| 是**所有参数梯度拼成一个大向量**的联合 L2 范数(不是逐参数);
- 只缩放、不改方向;norm≤θ 时零开销;
- **只治爆炸,不治消失**(消失要在结构上动手→第 9 章 GRU/LSTM)。

Lipschitz 论证:更新一步的目标变化 ≤ L·η·||g||,裁剪给 ||g|| 封顶 = 给"最坏一步"封顶,坏方向上也走不远。

## 五、训练循环的灵魂:隐状态三种情况(train\_epoch\_ch8)

```
state is None           → 第一个 batch,begin_state 初始化
use_random_iter=True    → 随机采样:batch 乱序,每 batch 都重置
use_random_iter=False   → 顺序分区:沿用上 batch 的 state,但 detach_()
```

detach 的意义:顺序分区下相邻 batch 首尾相接,state 数值上带着历史;但不切断 autograd 链的话,梯度图会跨 batch 无限增长(内存+计算都爆)。detach 只断链、不改数值——**梯度回传限制在本 batch 的 35 个时间步内**。这正是 §8.3"顺序分区可传隐藏状态"伏笔的兑现,也是 BPTT 截断(§8.7)的雏形。

其他细节:y = Y.T.reshape(-1) 展平标签与 rnn 输出行序对齐;指标用 exp(总损失/总词元数)= 困惑度;从零 updater 走 `batch_size=1` 的 sgd(mean 已含批量平均)。

## 六、练习题答案

**练习 1(独热 = 嵌入)**:独热向量乘 W\_xh = 从 W\_xh 取第 i 行——独热编码+线性层 ≡ 一次嵌入查表。换成可学习 Embedding(N,h) 初始化随机,训练中与 W\_xh 一起学,通常困惑度略好(等价容量下参数化更直接)。

**练习 2(调参)**:num\_hiddens↑/epoch↑ 一般能再压一点困惑度(本机 1.0–1.1 量级已接近字符级上限);可学习嵌入略有帮助;换《世界大战》语料,规模相近则困惑度相近,但生成风格随语料变。

**练习 3(采样式生成)**:按分布随机采样而非 argmax → 文本更多样但错误也更多;温度 α>1(按 P^α 采样)压平/削尖分布——α>1 更保守,α<1 更冒险。

**练习 4(不裁剪)**:某些 batch 梯度范数飙升,一步更新把参数推飞,loss 突然变 NaN 或暴涨,训练发散。裁剪是 RNN 的"安全带"。

**练习 5(不 detach)**:计算图跨 batch 累积,显存与时间逐 batch 增长,一个 epoch 都难跑完;困惑度理论上略好(长程梯度),但代价不成比例——这就是截断 BPTT 存在的理由。

**练习 6(ReLU)**:ReLU 无上界,前向激活可无限增大,梯度更易爆,**更需要**裁剪;且 ReLU 在循环里易"死区"传播,循环层惯例用 tanh。

## 七、实测(2026-08-15,RTX 4070 Ti SUPER)

| 实验 | 困惑度 | 速度 | 生成样例('time traveller' 前 50 字) |
|---|---|---|---|
| 顺序分区 500 epoch, h=512, lr=1 | **1.1** | 113,883 词元/s | "for so it will be convenient to speak of himwas e" |
| 随机采样 500 epoch(同超参) | **1.2** | 83,029 词元/s | "proceeded anyreal body must have extension in fou" |

- 未训练:'time traveller aaaaaaaaaa';训练后是流畅的类英语——500 epoch 内完成从复读到组词造句的全过程;
- 顺序分区 PPL(1.1)< 随机采样(1.2),与理论预期一致(前文连续,模型看的上下文更长);
- 'traveller' 前缀也能生成通顺文本 → 学到的是语言规律,不是死记开头。

**踩坑(Windows 内存)**:跑训练时报 `WinError 1455 页面文件太小`——排查发现 41 个**残留 ipykernel 进程**(每个 commit 2.5–18GB 虚拟内存,合计吃满 183GB commit 上限;PyCharm 里打开过的 notebook 各留一个)。清掉后恢复。教训:每个 notebook 用完最好关掉 tab,或定期清理 `ipykernel_launcher` 进程。

## 八、下一步

从零版已验证每个部件。下一节 [§8.6 RNN 简洁实现](./06-rnn-concise.md) 用 `nn.RNN` 三行替掉手工循环(且 cuDNN 融合更快),再下一节 [§8.7 BPTT](./07-bptt.md) 从数学上讲清梯度沿时间的消失/爆炸与截断策略。
