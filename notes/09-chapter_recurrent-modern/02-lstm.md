# 长短期记忆网络(LSTM):`02-lstm.ipynb`

> 对应 notebook:`pytorch/09-chapter_recurrent-modern/02-lstm.ipynb`
> LSTM(1997)比 GRU(2014)早 17 年,是门控思想的**原创**;GRU 是它的精简版。LSTM 多了一个独立于隐状态的**细胞状态 C**:一条不直接暴露给输出层、只做加法更新的记忆通路。

---

## 一、结构总览:两条状态线

vanilla RNN / GRU 只有一条状态线 H。LSTM 有两条:

- **细胞状态 C**(长期记忆):只做加法更新 $\mathbf{C}_t = \mathbf{F}_t \odot \mathbf{C}_{t-1} + \mathbf{I}_t \odot \tilde{\mathbf{C}}_t$,从不直接进输出层——梯度沿它回传是纯加法,这就是长程通道;
- **隐状态 H**(工作记忆):$\mathbf{H}_t = \mathbf{O}_t \odot \tanh(\mathbf{C}_t)$,是 C 经输出门"读出"的视图,输出层和下一时刻的门的计算都用 H。

**分工口诀:C 负责"记多久"(加法通道),H 负责"此刻说什么"(门控读出)。**

## 二、五步递推(LSTM 的全部数学)

每个时间步($\mathbf{X}_t$ ∈ (n,d),旧状态 ($\mathbf{H}_{t-1}$, $\mathbf{C}_{t-1}$),H、C 均 (n,h)):

**① 三道门**(sigmoid,全部以 $[\mathbf{X}_t, \mathbf{H}_{t-1}]$ 拼接为输入):

$$\mathbf{I}_t = \sigma(\mathbf{X}_t \mathbf{W}_{xi} + \mathbf{H}_{t-1} \mathbf{W}_{hi} + \mathbf{b}_i) \qquad \mathbf{F}_t = \sigma(\mathbf{X}_t \mathbf{W}_{xf} + \mathbf{H}_{t-1} \mathbf{W}_{hf} + \mathbf{b}_f) \qquad \mathbf{O}_t = \sigma(\mathbf{X}_t \mathbf{W}_{xo} + \mathbf{H}_{t-1} \mathbf{W}_{ho} + \mathbf{b}_o)$$

I 输入门(新信息写入多少)、F 遗忘门(旧记忆保留多少)、O 输出门(C 读出到 H 的比例)。

**② 候选记忆**(tanh,值域 (-1,1) 表示"要写什么"):

$$\tilde{\mathbf{C}}_t = \tanh(\mathbf{X}_t \mathbf{W}_{xc} + \mathbf{H}_{t-1} \mathbf{W}_{hc} + \mathbf{b}_c)$$

**③ 记忆更新**(核心一行,加法通道):

$$\mathbf{C}_t = \mathbf{F}_t \odot \mathbf{C}_{t-1} + \mathbf{I}_t \odot \tilde{\mathbf{C}}_t$$

F→1 保留旧记忆、I→0 不写入 = 该位记忆被"锁存";F→0 抹掉、I→1 写入 = 换新内容。

**④ 隐状态读出**:

$$\mathbf{H}_t = \mathbf{O}_t \odot \tanh(\mathbf{C}_t)$$

**⑤ 输出**:Y_t = H_t W_hq + b_q(训练时才需要,推理自回归也用)。

## 三、与 GRU 对照(记忆卡片)

| | GRU(§9.1) | LSTM(本节) |
|---|---|---|
| 门数 | 2(重置 R、更新 Z) | 3(输入 I、遗忘 F、输出 O) |
| 状态 | 单条 H | 两条 (H, C) |
| "更新"公式 | $\mathbf{H} = \mathbf{Z} \odot \mathbf{H}_{old} + (1-\mathbf{Z}) \odot \tilde{\mathbf{H}}$ | $\mathbf{C} = \mathbf{F} \odot \mathbf{C}_{old} + \mathbf{I} \odot \tilde{\mathbf{C}}$(系数**独立**,更灵活) |
| 读出 | H 直接就是状态 | $\mathbf{H} = \mathbf{O} \odot \tanh(\mathbf{C})$(多一道门控) |
| 参数组数(不含输出层) | 9 | 12 |
| 推出时间 | 2014 | 1997(门控开创者) |

- GRU 的更新门 Z 一箭双雕:Z 既是保留率又是 (1-Z) 写入率;LSTM 的 F 和 I 解耦,理论上表达力更强、参数也更多;
- 两者的长程梯度都靠**加法 + 门控乘子**结构($\partial \mathbf{C}_t/\partial \mathbf{C}_{t-1}$ 主项 = $\mathbf{F}_t$,对应 GRU 的 $\mathbf{Z}_t$)。

## 四、代码结构(骨架仍是 §8.5 那套)

- `get_lstm_params`:**14 个张量** = 4 组三件套(I/F/O 门 + 候选 C~,形状 (N,h)/(h,h)/(h,))+ 输出层 2 个。比 GRU 多 3 个(多一道门);
- `init_lstm_state`:返回 **(H, C) 元组**——这是和 GRU 唯一的接口差异。`train_ch8`/`grad_clipping` 里所有 `isinstance(state, tuple)` 分支就是为 LSTM 准备的(元组→逐个 detach);
- `lstm` 循环体:五步递推直译,拼接 [X, H] 后一次 matmul 再 split 成 4 份(I/F/O/C~),比 4 次小 matmul 快;
- 训练:`RNNModelScratch` + `train_ch8` 原样复用;
- 简洁版:`nn.LSTM(num_inputs, num_hiddens)` + `RNNModel`——RNNModel.begin_state 里 `isinstance(self.rnn, nn.LSTM)` 分支返回 (H, C) 元组零张量,正是第五批补丁里的实现。

## 五、练习题答案

**练习 1(调参)**:与 §9.1 结论一致——h↑/epoch↑ → PPL 缓降;本机 500 epoch 后 PPL 1.1,已接近字符级任务的实用下限;lr 过大有裁剪兜底、过小收敛慢。

**练习 2(LSTM vs GRU 实证)**:同 h=256、同 500 epoch,nn 版本机实测 LSTM PPL 1.1 / 52.9 万词元/s,GRU PPL 1.0 / 48.8 万词元/s——**小语料(1 万词元)上两者无显著差异**,GRU 参数少 25%(9 vs 12 组)略占优。文献结论:大数据/长依赖上 LSTM 略强,中小规模 GRU 性价比更高。

**练习 3(三道门各删一道)**:
- 删输入门 I:C~ 无条件写入,记忆更新变成"永远在换血",失去"锁存"能力,接近"有遗忘的滑动平均";
- 删遗忘门 F:C 只增不减(候选不断累加),tanh(C) 长期饱和 → H 梯度消失,记忆反而"装满失效";
- 删输出门 O:H = tanh(C) 全量读出,无法区分"记着但此刻不用"——工作记忆被长期记忆淹没。
三道门都不可少,遗忘门通常最关键(工程上常初始化 b_f 偏正,让训练早期"先记住")。

## 六、实测(2026-08-15,RTX 4070 Ti SUPER)

| 实现 | PPL | 速度 | 生成样例('time traveller' 续写) |
|---|---|---|---|
| 从零 LSTM(h=256, 500 epoch) | 1.1 | 34,010 词元/s | "you can show black is white by argument said filby" |
| nn.LSTM(h=256, 500 epoch) | 1.1 | **529,093 词元/s** | "for so it will be convenient to speak of himwas e" |

三章横向对比(同为简洁实现、同数据):

| 模型 | 参数组(循环部分) | PPL | 速度 |
|---|---|---|---|
| nn.RNN(§8.6, h=256) | 3 | 1.3 | 592,237 词元/s |
| nn.GRU(§9.1, h=256) | 9 | **1.0** | 487,906 词元/s |
| nn.LSTM(§9.2, h=256) | 12 | 1.1 | 529,093 词元/s |

- cuDNN 对三者的融合度都很高,速度同量级(LSTM 比 GRU 略快属运行波动);
- 从零版:GRU 4.1 万 vs LSTM 3.4 万词元/s——LSTM 每步多 3 个 matmul + 2 条状态线,更慢,符合预期;
- 万词元小语料上门控优势(PPL 1.0/1.1 vs 1.3)已经可见,但尚未拉开数量级差距。

**环境**:无新补丁(第五批的 RNNModel.begin_state LSTM 分支本节正好用上);RNNModelScratch/RNNModel/train_ch8 全部复用。

## 七、下一步

[§9.3 深度 RNN](./03-deep-rnn.md):修好了"记不长",接下来修"不够深"——把循环层堆 L 层,num_layers>1,状态形状从 (1,n,h) 变 (L,n,h)。
