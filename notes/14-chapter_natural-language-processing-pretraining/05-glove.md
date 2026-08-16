# GloVe 全局向量:`05-glove.ipynb`

> 对应 notebook:`pytorch/14-chapter_natural-language-processing-pretraining/05-glove.ipynb`
> 核心一句话:word2vec 在滑动窗口里做"局部预测",GloVe 反过来——先把全语料的共现计数 x_ij 统计好,再用带权平方损失让点积去拟合 log x_ij;归一化分母被整个扔掉,罕见共现被权重函数 h(x) 压制。

---

## 一、三步改造:从跳元交叉熵到 GloVe 损失

**起点**:跳元模型用全局统计重写后,损失是按 $x_i$ 加权的交叉熵 $-\sum_{i} x_i \sum_{j} p_{ij} \log q_{ij}$。交叉熵两宗罪:
1. $q_{ij}$ 要归一化——分母遍历整个词表,§14.2 的老问题;
2. 大语料里大量罕见共现($x_{ij}=1$ 的噪声)在交叉熵里与强信号对几乎同权,被过度建模。

**GloVe 三修改**(每一条都对症):
1. **概率换成计数、取对数**:拟合目标 $\log p_{ij} \to \log x_{ij}$,预测端从 softmax 概率换成裸点积 $\exp(\mathbf{u}_j^\top \mathbf{v}_i)$——平方损失项变成 $(\mathbf{u}_j^\top \mathbf{v}_i - \log x_{ij})^2$,归一化分母**整个消失**(负采样砍"采样",GloVe 砍"归一化",两条路都绕开 $O(|V|)$);
2. **加偏置** $b_i, c_j$:吸收 $\log x_i$(词的热度),点积只管语义;
3. **权重函数** $h(x)=(x/c)^{0.75}\ (x<c)$,否则 1:$h(0)=0$ 使 $x_{ij}=0$ 的项天然出局——训练只需在非零共现对上做小批量 SGD,"全局向量"由此得名。

$$\sum_{i,j} h(x_{ij})\left(\mathbf{u}_j^\top \mathbf{v}_i + b_i + c_j - \log x_{ij}\right)^2$$

**对称性是两家最本质的区别**:$x_{ij}=x_{ji}$(你在我窗口里,我就在你窗口里),GloVe 拟合的是对称量,所以中心/上下文向量数学等价,输出取 $\mathbf{v}_i+\mathbf{u}_i$ 合并;word2vec 拟合的是**非对称**条件概率 $P(w_j|w_i)$,V/U 两套表分工明确(§14.1)。

## 二、比值视角:损失函数不是拍脑袋

单看共现概率 $p_{1k}$ 判别力弱,但**比值** $p_{1k}/p_{2k}$ 一眼分词:solid 对 ice/steam 是 8.9(冰相关),gas 是 0.085(汽相关),water/fashion 都在 1 附近(共同相关/都无关)。教材据此反推损失函数,链条:

1. 要 $f(\mathbf{u}_j, \mathbf{u}_k, \mathbf{v}_i) \approx p_{ij}/p_{ik}$,右边是标量 → $f$ 只能依赖差向量点积 $(\mathbf{u}_j-\mathbf{u}_k)^\top \mathbf{v}_i$;
2. 交换 $j,k$ 比值取倒数 → $f(x)f(-x)=1$ → $f=\exp$;
3. 取 $\exp(\mathbf{u}_j^\top \mathbf{v}_i) \approx \alpha\, p_{ij}$,两边取对数 → $\mathbf{u}_j^\top \mathbf{v}_i \approx \log\alpha + \log x_{ij} - \log x_i$;
4. $\log\alpha - \log x_i$ 与 $j$ 无关,塞进偏置 → $\mathbf{u}_j^\top \mathbf{v}_i + b_i + c_j \approx \log x_{ij}$,加权平方误差正是 GloVe 损失。

**一句话:GloVe 的加权 MSE 是"用向量点积之差拟合概率比值"这一需求推出来的唯一简单形式。**

## 三、本机实测(PTB,42069 句,V=6719,窗口 5 距离加权 1/d,d=100,Adagrad lr=0.05)

本节 PyTorch 版无代码格,补测 cell 从零实现:共现统计 → 稀疏化取非零对 → 小批量拟合 → v+u 合并检索。

| 项 | 实测 |
|---|---|
| 共现矩阵非零项 | 1,666,117(密度 3.69%) |
| 对称性验证 | $\max|\mathbf{X}-\mathbf{X}^\top| = 10^{-6}$(浮点累加误差级,$x_{ij}=x_{ji}$ 实测成立) |
| 训练 | 5 epochs 加权 MSE 0.0156→0.0062,**仅 5 秒**(4096/批,GPU) |

近邻(v+u 合并表,cos):chip→intel (0.668)/microprocessor/blue;computer→systems/compaq/apple;stock→exchange/composite/york;president→vice/executive/chief。与 §14.4 word2vec 的近邻**同族**(两法都把 chip 对到 intel/microprocessor)——两条路线在同一语料上收敛到相近几何。

**比值论断验证**(PTB 无 ice/steam,换 oil/gas 这对对立概念):

| $w_k$ | $P(w_k|\text{oil})$ | $P(w_k|\text{gas})$ | 比值 |
|---|---|---|---|
| crude | 0.0197 | 0.0024 | **8.39**(教材 solid 8.9 的同款信号) |
| utilities | 0.0008 | 0.0007 | 1.19 |
| company | 0.0031 | 0.0026 | 1.19 |
| japan | 0.0008 | 0.0000084 | **224**(分母近零,比值发散) |
| prices | 0.0047 | 0.0033 | 1.40 |

两个如实录:①我原猜 utilities 偏 gas 侧,实测≈1.2 打脸——PTB(1980s 华尔街日报)里油气公司混现,"判别词"要真对立才有信号;②japan 比值爆到 224 暴露比值法的脆弱点:**罕见事件让比值发散,而 GloVe 转入 log 空间 + h(x) 压权恰好是解药**——教材两节内容在此互相印证。

## 四、练习题答案

1. **距离加权设计 $p_{ij}$**(GloVe 论文 §4.2):共现不再计 1,而是计 $w(d)=1/d$($d$=词距),近词贡献大、远词贡献小。本机已实现并对比(同窗口同配置):非零模式**完全相同**(166.6 万对,非零只由窗口决定,差别全在数值);加权版 chip→intel(0.668),无加权 chip→intel(0.803)、computer 从 systems 漂到 software——小语料+窗口 5 下两者近邻同族、无压倒性优劣,1/d 的收益要在**大窗口(10+)远词成噪声**时才显著。注意:无加权 MSE 0.0035 < 加权 0.0062 **不可比**——$x_{ij}$ 数值整体放大约一个窗口宽的倍数,log 目标与 h(x) 分布全变,跨计数方案的 loss 没有可比性。
2. **偏置数学等价吗?等价**。把 $(\mathbf{v}, b)$ 与 $(\mathbf{u}, c)$ 整体互换:由 $x_{ij}=x_{ji}$,损失里 $(i,j)$ 与 $(j,i)$ 项成对出现且互换后重合,总损失不变——最优解在互换下不变,两组偏置地位完全对称(与 $\mathbf{v}/\mathbf{u}$ 等价同理),差别只剩初始化与优化轨迹。进一步,$b_i + c_j$ 只以和出现,还存在全局常数平移不唯一($b+\delta, c-\delta$ 损失不动)。

## 五、承上启下

word2vec(局部预测)与 GloVe(全局分解)两条预训练路线闭环,共同短板:**每个词一个整向量,词形变化(runs/running)与 OOV 全无共享**。§14.6 子词嵌入(BPE)把词拆成子词序列,让"run-ning-s"共享 run 的语义,是通向 §14.8 BERT 词元化的关键一环。
