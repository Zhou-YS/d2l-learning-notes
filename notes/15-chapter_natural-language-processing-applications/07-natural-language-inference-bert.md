# 自然语言推断:微调 BERT:预训练收益的最后一笔账:`07-natural-language-inference-bert.ipynb`

> 对应 notebook:`pytorch/15-chapter_natural-language-processing-applications/07-natural-language-inference-bert.ipynb`
> 核心一句话:加载官方 bert.small(2 层/256 维,在 WikiText-2 上预训练),接一个 256→3 输出层微调 SNLI——test acc **0.781**,"从零学的新参数 771 个(0.0046%)",全书最后一次训练。

---

## 一、流水线:四步组装一个微调任务

```
① load_pretrained_model('bert.small')     官方 ckpt:45 键 state_dict + vocab.json(60,005 词)
② SNLIBERTDataset(read_snli(train/test))  每对句子 → (token_ids, segments, valid_len) 三元组
      [cls] 前提 [sep] 假设 [sep] + <pad> 补到 max_len=128;segments 0/1/0;valid_len=真实长度
③ BERTClassifier(bert)                     只借 encoder+hidden,新加 output: Linear(256→3)
④ train_ch13:Adam(lr=1e-4), 5 epoch, batch 512   全部参数微调
```

与 §15.4/§15.5 同一份 SNLI(549,367/9,824),但**词表换成 BERT 自己的**(60,005,首 5 位是保留词元 `<unk> <pad> <mask> <cls> <sep>`)——预训练模型的词表是模型的一部分,下游必须迁就它(这也是 §14.9 造 BERT 样本时同一套逻辑)。

截断策略:超长时反复弹出**较长一方**的末词元直到 p+h ≤ max_len−3(−3 留给 cls/sep/sep)。隐含保护:两串长度被贪心均衡,短的(通常是假设)几乎不受伤——练习 2 展开对比。

## 二、实测数字与全书收官账本(第 14 章目标 4 闭环)

训练:5 epoch,batch 512,max_len 128,单卡 RTX 4070(纯训练 8,794 ex/s,全程约 15 分钟)。

| 实测 | 值 |
|---|---|
| loss / train acc / **test acc** | 0.522 / 0.790 / **0.781**(0.7808) |
| net 参数 | **16.61M** = encoder 16.55M(微调)+ hidden 0.066M(微调)+ output **771(从零学)** |
| 从零学占比 | **0.0046%** |
| bert.small 全套 | ≈32M(encoder 16.5M + MLM 头 15.4M + hidden/nsp);MLM/NSP 头不进 net |

**同一 SNLI 任务、三种范式终局对账**:

| | §15.2 BiRNN(IMDb) | §15.5 可分解注意力 | §15.7 BERT-small 微调 |
|---|---|---|---|
| 参数 | 5.34M(嵌入冻结,可训 0.40M) | 2.13M 全训 | 16.61M(771 从零) |
| test acc | 0.848 | **0.825** | 0.781 |
| 吞吐 ex/s | 5,450 | 35,290 | 8,794 |

三行结论,把第 14 章目标 4("预训练↔下游收益")的账算清:

1. **微调不是自动赢**:0.781 < 0.825——bert.small 只是**演示级**预训练(2 层、WikiText-2 的 200 万词元;原版 BERT-base 是 12 层、33 亿词)。预训练收益 = f(语料规模 × 模型容量),演示级预训练的知识密度还不如直接学任务(GloVe 语义 + 任务专用结构);
2. **架构成本照付**:transformer 处理 128 词元的吞吐比可分解注意力(50 词元、无循环)低 4 倍——"微调大模型"的算力门票是结构性的;
3. **"最小架构更改"的定量版**:新任务只引入 771 个参数(0.0046%),其余 16.6M 全靠预训练初始化——当预训练足够强(bert.base 110M,练习 1,教材口径 >0.86),这 0.0046% 就是"一个预训练模型吃遍所有任务"的接口成本。收益何时兑现:**预训练规模过门槛后**。

## 三、本节工程账(全书最后一次排雷,四雷全拆)

1. **权重下载**:accelerate 端点过代理不可用 → 普通端点 `https://d2l-data.s3.amazonaws.com/bert.small.torch.zip` 绕代理直连(curl `--noproxy '*'`),75MB,sha1 与教材注册值**逐字一致** → 内核内 `d2l.download` 缓存命中,零联网。zip 结构 `bert.small.torch/{vocab.json, pretrained.params}`,第十七批补丁的"已解压跳过"直接生效;
2. **state-dict 键名错位(第 14 章立的案,这次真的爆了)**:官方 ckpt 的 FFN 键是第一版 `ffn.dense1/dense2`,而第十三批补丁的 EncoderBlock 用内联 Sequential → 键名 `ffn.0/ffn.2`,`load_state_dict` 必炸。**第十八批补丁**修根因:EncoderBlock 改用 `_PositionWiseFFN_v1`(dense1/relu/dense2 命名,不覆写包内新版 PositionWiseFFN)。跑前先用临时脚本做键+形状全量对照:**45 键 PERFECT MATCH** 才开跑——"先验证再训练"这次直接省掉一轮白跑;
3. **两个多进程雷同格拆掉(第六犯,一次两枚)**:`SNLIBERTDataset._preprocess` 原版 `multiprocessing.Pool(4)`——Windows spawn 要 pickle 绑定方法,类定义在 notebook 里子进程 import 不到 → PicklingError/卡死;DataLoader 原版 `get_dataloader_workers()`=4——全内存张量数据集多进程死锁(PTB/WikiText/VOC/SNLI 同款)。改顺序编码(55 万对约 5 分钟)+ `num_workers=0`;
4. **两处教材遗留**(第六例文字↔代码不一致,良性):markdown 讲 `ignore_stale_grad=True`——那是 Gluon 版机制,PyTorch 版 `net = BERTClassifier(bert)` 只搬 encoder+hidden,MaskLM/NSP 参数根本不在 `net.parameters()` 里,无陈旧梯度问题;`load_pretrained_model` 签名里 `num_heads/num_layers/dropout/devices` 四个形参没被用到(体内硬编码 4/2/0.2)——练习 1 切 bert.base 时**调用处和函数体要两处一起改**,经典陷阱。

另:vocab.json 读取补 `encoding='utf-8'`(中文 Windows GBK 默认,第十二批同款预防);`torch.load` 显式 `weights_only=True`(新 torch 默认只信张量,纯参数文件兼容)。

## 四、练习题答案

1. **微调 bert.base(>0.86?)**:改动点——`load_pretrained_model('bert.base', num_hiddens=768, ffn_num_hiddens=3072, num_heads=12, num_layers=12, ...)` **且函数体内三处硬编码(num_heads=4/num_layers=2/norm_shape=256/ffn_num_input=256 等)全部同步改**,这是本节函数冗余签名埋的雷;epoch 加到 10+,lr 保持 1e-4(或 5e-5 更稳)。资源账:110M 参数 × Adam 状态(fp32 参数+梯度+双动量 ≈ 16 字节/参数)≈ 1.8GB,加 bs512×max_len128 的激活(bert.small 同规模激活约 3.5GB,12 层按比例再乘约 6)——4070 Ti SUPER 16GB 单卡偏紧,优先减 batch;bert.base.torch.zip 约 400MB,同 S3 直连法可下。本机未跑(4070 单卡需数小时),教材口径 >0.86 可达,届时 §15.5 的 0.825 被明确反超——与本节笔记"收益过门槛后兑现"的结论互证。
2. **按长度比截断 vs 弹出较长者**:比例法如 $p' = \lfloor B \cdot m/(m+n) \rfloor$(B 为预算 m+n-3),一次切完,保比例;教材法逐词元弹出当前较长方,贪心均衡。举例 p=200/h=10/预算 122:教材法 → p=112,h=10(前提丢 44%,假设完好);比例法 → p≈116,h≈5(**假设丢一半**)——NLI 里假设承载待判定的断言,丢假设词元直接丢判据。**教材法隐含"保护短句"的偏向,对 NLI 更合理**;比例法的优势是计算一次成型、可向量化,适合在线服务;文献里的第三种:留头留尾(head+tail,各保一半预算)——结论类信息常在句尾,纯 pop 末尾会系统性丢弃,Sun et al. (2019) 实测比 head-only 好。

## 五、承上启下

全书最后一次训练收官。下一步 `08-chapter-review.md`:以本章四节实测(0.848/0.875/0.825/0.781)验证导览的四条学习目标,重点结清第 14 章目标 4 的"预训练↔下游收益"账(本节三行结论 + §15.3 双杀对照),并为整本 d2l 学习画句号(第 16 章附录工具按用户指示跳过)。
