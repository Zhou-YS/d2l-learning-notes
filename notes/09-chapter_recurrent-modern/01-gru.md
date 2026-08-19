# 门控循环单元(GRU):`01-gru.ipynb`

> 对应 notebook:`pytorch/09-chapter_recurrent-modern/01-gru.ipynb`
> §8.7 证明 vanilla RNN 的梯度沿时间连乘 W\_hh 会消失/爆炸。GRU 的回答:给隐状态加**两道可学习的门**——重置门(控制旧状态参与候选计算的比例)和更新门(控制新状态里旧状态的保留比例),让"保留"变成一条近似恒等的**加法通道**,梯度得以长距离存活。

---

## 一、动机:三种序列场景需要"门"

教材列了三个 vanilla RNN 处理不好的场景,分别对应门的三个功能:
1. **早期信息至关重要**(开头是校验和)→ 需要能**长期保存**的记忆 → 更新门≈1 直通;
2. **无关词元**(HTML 噪声)→ 需要**跳过**某些时间步 → 更新门≈1 忽略输入;
3. **逻辑断点**(章节/牛熊转换)→ 需要**重置**内部状态 → 重置门≈0 抹掉历史。

## 二、三步递推(GRU 的全部数学)

每个时间步(输入 $\mathbf{X}_t$ (n,d),旧状态 $\mathbf{H}_{t-1}$ (n,h)):

**① 两道门**(sigmoid 压到 (0,1),当"比例旋钮"):

$$\mathbf{R}_t = \sigma(\mathbf{X}_t \mathbf{W}_{xr} + \mathbf{H}_{t-1} \mathbf{W}_{hr} + \mathbf{b}_r) \qquad \mathbf{Z}_t = \sigma(\mathbf{X}_t \mathbf{W}_{xz} + \mathbf{H}_{t-1} \mathbf{W}_{hz} + \mathbf{b}_z)$$

**② 候选隐状态**(重置门在这里起作用):

$$\tilde{\mathbf{H}}_t = \tanh(\mathbf{X}_t \mathbf{W}_{xh} + (\mathbf{R}_t \odot \mathbf{H}_{t-1}) \mathbf{W}_{hh} + \mathbf{b}_h)$$

R→1 时还原 vanilla RNN;R→0 时 $\mathbf{H}_{t-1}$ 被抹掉,候选只看当前输入——历史被"重置"。

**③ 凸组合更新**(更新门在这里起作用):

$$\mathbf{H}_t = \mathbf{Z}_t \odot \mathbf{H}_{t-1} + (1 - \mathbf{Z}_t) \odot \tilde{\mathbf{H}}_t$$

Z→1 保留旧状态(跳过本步);Z→0 全盘采纳候选。

## 三、为什么这治梯度消失(接 §8.7)

对 ③ 求 $\partial \mathbf{H}_t/\partial \mathbf{H}_{t-1}$:主项就是 **$\mathbf{Z}_t$(逐元素)**。梯度回传不再是"连乘 $\mathbf{W}_{hh}$ 的幂",而是"连乘 Z"——只要模型学到 Z≈1(想保留),梯度就近乎无损直通。**"想记多久"变成了可学习的决策**,而不是被 $\mathbf{W}_{hh}$ 的谱半径听天由命。加法结构 + 门控乘子 = 长程梯度的高速公路。

> 分工口诀:**重置门管短期**(决定算候选时要不要甩掉旧包袱),**更新门管长期**(决定新状态里旧记忆占几成)。

## 四、代码结构(与 §8.5 完全同构)

- `get_params`:11 个张量 = 3 组三件套(Z 门/R 门/候选,形状全同 (N,h)/(h,h)/(h,))+ 输出层 2 个。比 RNN 多 6 个——全部用在两道门上;
- `init_gru_state`:与 init\_rnn\_state 一字不差(GRU 单状态);
- `gru`:三步递推的直译,循环体只比 rnn 多 3 行;
- 训练:`RNNModelScratch` + `train_ch8` 原样复用——**换的只有循环单元本身**,这正是第 8 章抽象设计的回报;
- 简洁版:`nn.GRU` + `RNNModel`,同样三行。

## 五、练习题答案

**练习 1(只用 t' 的输入预测 t)**:最佳配置是 t' 之后所有步 Z≈1(保留 t' 时刻状态、跳过后续输入)、R 任意(候选反正被 Z≈1 屏蔽)。即门控的"跳过"功能完全对应这个场景。

**练习 2(调参)**:h↑→PPL 略降但更慢;epoch↑→PPL 继续降(过拟合风险小,语料就 1 万词元);lr 过大→不稳(有裁剪兜底),过小→收敛慢。输出顺序(生成文本)对这些超参敏感——贪心解码下模型微小变化会发散出完全不同的续写。

**练习 3(RNN vs GRU 实现)**:同 h 同 epoch,GRU 参数多 50%(11 vs 5 组)、单步更慢,但 PPL 相当或更好(本机:RNN 1.3 vs GRU 1.0,nn 版);生成文本 GRU 更连贯。小语料上差距不明显,长依赖任务上 GRU 优势扩大。

**练习 4(只留一道门)**:只有更新门=可学习的"恒等跳过"(leaky 积分),仍有长程通道,通常能用;只有重置门=只能忘不能保,长程梯度仍会消失,接近 vanilla RNN。实验上两门各有贡献,更新门对长依赖更关键。

## 六、实测(2026-08-15,RTX 4070 Ti SUPER)

| 实现 | PPL | 速度 | 生成样例 |
|---|---|---|---|
| 从零 GRU(h=256, 500 epoch) | 1.1 | 41,111 词元/s | "you can show black is white by argument said filby" |
| nn.GRU(h=256, 500 epoch) | **1.0** | **487,906 词元/s** | "for so it will be convenient to speak of himwas e" |

- 对比 §8.5 从零 vanilla RNN(h=512)PPL 1.1:GRU 用一半隐藏单元达到同级 PPL——门控的容量效率;
- nn.GRU 48.8 万词元/s,再次体现 cuDNN 融合(从零版 12× 差距);
- PPL 1.0 意味着平均每步只在 ~1 个候选里犹豫——字符级语言建模接近上限。

**环境**:第五批补丁(RNNModelScratch/RNNModel 类)追加进 d2l 并固化 d2l\_patch.py。

## 七、下一步

[§9.2 LSTM](./02-lstm.md):GRU 的"前辈"(1997 vs 2014),三道门 + 独立的**细胞状态**——多一条不经过输出层的记忆通路。两者公式相近,对照着记。
