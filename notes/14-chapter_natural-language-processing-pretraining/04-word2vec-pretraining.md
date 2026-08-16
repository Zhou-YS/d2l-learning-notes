# 预训练word2vec:`04-word2vec-pretraining.ipynb`

> 对应 notebook:`pytorch/14-chapter_natural-language-processing-pretraining/04-word2vec-pretraining.ipynb`
> 核心一句话:word2vec 的"模型"其实只有两张查表(中心词表 V + 上下文表 U),训练循环的全部特殊之处就在"按有效位置归一损失"这一行;训完拿 V 表做余弦检索,近义词就自己排出来了。

---

## 一、模型:两张查表 + 一次批量点积

```python
net = nn.Sequential(
    nn.Embedding(len(vocab), 100),   # net[0] = V:中心词向量(6719,100)
    nn.Embedding(len(vocab), 100))   # net[1] = U:上下文词向量
```

没有 Linear、没有激活——§14.1 推导的两套嵌入矩阵在此落地为两个 Embedding 层。前向传播:

```
v = V[center]            # (B,1,d)
u = U[contexts_negatives]  # (B,L,d)
pred = bmm(v, uᵀ)        # (B,1,L)  每个元素 = v_c·u_j
```

`nn.Embedding` 本质是"可训练的查表":输入索引 (2,3) → 输出权重矩阵对应行堆叠 (2,3,4)。**训练结束后要保存的不是"模型"而是权重表本身**。

## 二、损失:带掩码的二元交叉熵

负采样的损失(§14.2):每个 (v_c, u_j) 对做一次二分类,正例 label=1(上下文),负例 label=0(噪声),填充位不参与。实现三件套:

1. **SigmoidBCELoss**:`binary_cross_entropy_with_logits(pred, label, weight=mask)`——weight=mask 让填充位置损失为 0;with_logits 把 σ 和 log 合并,数值稳定。
2. **归一化**:`l = loss(...) / mask.sum(1) * max_len`——每个样本**按自己的有效位置数**平均(短样本不被填充稀释),再乘回 max_len 统一量纲。手工样例验证:BCE 版 [0.9352, 1.8462] 与手算 −log σ(x) 逐位一致。
3. **训练循环**:其余与第 3-7 章的 train 完全同构(Xavier 初始化、Adam、Animator)。

## 三、实测结果

| 项 | 值 | 教材参考 |
|---|---|---|
| 训练配置 | batch=512, window=5, K=5, embed=100, Adam lr=2e-3, 5 epochs | 同 |
| 最终 loss | **0.410** | 0.410(逐位同量级) |
| 吞吐 | 247,434 tokens/s (RTX 4070 Ti SUPER) | 378,799(V100 级) |
| 训练时间 | ~30s | — |

近邻检索(余弦相似度,V 表):

| 查询词 | top-3 近邻 |
|---|---|
| chip | microprocessor (0.695), intel (0.676), mips (0.645) |
| computer | hardware (0.690), computers (0.669), desktop (0.644) |
| stock | indexes (0.600), slumped (0.596), expiration (0.594) |
| market | equities (0.527), damp (0.525), volatile (0.513) |
| president | quayle (0.681), dan (0.680), succeeding (0.625) |

**语义聚类自发形成**:chip 周围全是半导体词,president 周围是当年副总统 Dan Quayle(PTB 是 1989 年华尔街日报!)——5 分钟训练、6719 词的小语料,分布语义学就已经工作了。

**V 表 vs U 表**:chip 在 U 表(上下文向量)中的近邻是 microprocessor/intel/silicon,与 V 表相近但不相同——两套矩阵确实学到不同的几何(§14.1:V 是"这个词能带出什么上下文",U 是"这个词出现在哪些中心词旁边")。

## 四、练习题答案

1. **换词检索+调参**:见上表。改进方向(未全跑,笔记记录):①增大 epoch 到 10-20(loss 还在降);②embed_size 100→300;③max_window_size 加大(更多远距离上下文);④subsample t 从 1e-4 调到 1e-3(更激进的高频抑制);⑤K 从 5 到 10(更多负例,梯度方差更小)。PTB 只有 100 万词,天花板明显——word2vec 原论文用 Google News 6B 词。
2. **按批重采样**(本机已实现 DynamicPTBDataset 类):`__getitem__` 时现抽随机窗口和噪声词,同一中心词两个 epoch 得到不同上下文(实测 epoch1 [6588,6390,382,...] vs epoch2 [382,5162,...])。三个好处:
   - **数据增强**:同一中心词每轮配不同上下文,相当于对共现分布做无放回采样,缓解过拟合特定共现对;
   - **内存 O(batch)**:静态物化 150 万三元组(本节)尚可,十亿词语料物化列表要数百 GB,动态生成只要 O(batch);
   - **负例常新**:噪声词每轮重新抽,负采样对词表的覆盖更均匀(静态负例会让某些词反复当负例)。
   代价:每个 __getitem__ 都要抽签(Python 循环),GPU 喂料速度下降——实践用 C++ 自定义算子(如 PyTorch 的 `negativesample` 或 Gensim 的 C 内核)补回。

## 五、环境与补丁记录(第十一批)

- **第十一批补丁**:§14.4 首格调 `d2l.load_data_ptb`(d2l 包内是教材原版:局部类 + get_dataloader_workers()=4),在本机连撞两坑(AttributeError 不可 pickle / 多进程死锁)。修复:把 §14.3 的修复版(模块级 PTBDataset + num_workers=0)**直接追加进 site-packages/d2l/torch.py**,与 train_ch3 等第一批补丁同机制;验证 `num_workers=0 in source` 通过。此后 §14.5+ 凡调 load_data_ptb 均自动受益。**d2l 包重装后此补丁需重打**(与其他十批补丁同注意事项)。
- 补测 cell 三轮调试:①f-string 嵌套引号+反引号混入 JSON 转义(重写拆分 verdict 变量);②引用 §14.3 全局变量 counter/corpus(本 notebook 无此名——**notebook 间内核不共享,跨节引用要重建中间产物**);③RandomGenerator 同理。最终版自建 `_s/_vocab2/_sub/counter/corpus` 一气呵成。

## 六、承上启下

至此 word2vec 线的"从零"部分闭环:§14.1 定义任务 → §14.2 砍掉 softmax → §14.3 造数据 → §14.4 训出向量并用余弦检索验证。§14.5 转向 GloVe:不再滑动窗口做"局部预测",而是统计全语料共现矩阵做"全局分解",两条路线在"词向量=共现信息的压缩"这一点上殊途同归。
