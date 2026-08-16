# 全书回顾:《动手学深度学习》PyTorch 版学习项目总结

> 定位:全书学完后的**总结版**——不看某一章讲了什么,看这趟旅程留下了什么:知识主线怎么串起来、每章实测锚点是多少、工程上打了哪些仗、方法论沉淀了几条。
> 范围:第 2~15 章(预备知识 → NLP 应用)完整学习;第 16 章附录工具按指示跳过。
> 硬件与环境:单卡 RTX 4070 Ti SUPER(16GB)· Win11 · conda d2l 环境(d2l 1.0.3 + 本地补丁)· 全程 PyCharm + jupyter kernel。

---

## 一、项目概览:交付了什么

| 交付物 | 规模 | 说明 |
|---|---|---|
| 章节笔记 | **138 篇** md | 14 个章目录(02-15),每节一篇:提要 + 为什么 + 注意点,不复述教材 |
| 章末回顾 | **12 份**(ch04-15) | 验证版:对照学前导览逐条验收目标 + 全章实测总表;ch02/03 基础章未单独立回顾 |
| 学前导览 | ch08-15 每章一份 00- | 预期版,与回顾构成"预期 vs 验证"双文件闭环 |
| 运行台账 | `RUN-PROGRESS.md` | ch8-15 逐节运行记录:实测数、补丁批次、跳过项 |
| notebook | 02-15 章全部逐节中文注释并整本运行 | 含形状注释、工程坑标注、本机适配改写 |
| d2l 补丁 | **18 批** | `d2l_patch.py`(幂等重打)+ site-packages 双落 |
| 离线数据资产 | `pytorch/data/` 30+ 项 | CIFAR-10、VOC、GloVe、WikiText-2(自建)、SNLI、IMDb、bert.small 权重等,全部 sha1 对拍,断网可复跑 |
| 远程备份 | GitHub `Zhou-YS/d2l-learning-notes` | 含 environment.yml 环境快照 |

工作流(后期定型):**学前导览 → 逐节注释 notebook → 整本运行 → 节笔记 → 章末回顾 → 台账更新 → 清理内核**。

## 二、知识主线:一条"从手搓到微调"的进化链

全书十四章不是并列的专题,是一条严格的依赖链,每一环都被下一环"用掉":

1. **地基(ch2-5)**:张量与自动微分 → 线性/softmax 回归(从零与简洁双轨)→ MLP 确立全套范式(过拟合诊断、dropout、权重衰减、初始化)→ nn.Module 注册表 / state_dict / GPU。后面所有模型都是"在 MLP 底盘上换层连接方式",训练与正则机制全部继承自 ch4。
2. **结构革命·视觉(ch6-7)**:MLP 在图像上参数爆炸(1000×1000 图,MLP $10^{12}$ vs 卷积 9 个)→ CNN 四原理 → LeNet → 七个现代架构的精度阶梯(0.786→0.922),核心成就是"更精"而非"更大"(DenseNet 0.76M 参数做到 AlexNet 46.8M 的精度区间,1/62)。
3. **结构革命·序列(ch8-10)**:n-gram 失效 → RNN(截断 BPTT)→ 门控(GRU/LSTM)→ 编码器-解码器暴露**定长瓶颈** → 注意力拆瓶颈 → Transformer 用"注意力 + 位置编码"彻底去循环。这条线的每一步都是被上一步的实测痛点逼出来的。
4. **训练机理(ch11-12)**:优化(六大优化器 = 六种"记忆"策略)与计算性能(命令式/符号式、异步计时、roofline、多 GPU 伪码)。回望视角:ch11 解释了为什么 ch7 的 NiN lr=0.1 会发散、为什么 lr 调度值 1 个点;ch12 解释了为什么计时必须 synchronize。
5. **应用·CV(ch13)**:增广/微调/检测(SSD、R-CNN 思想)/分割(FCN)/风格迁移/Kaggle 端到端——ch6-7 的骨架 + ch11 的优化直觉在此集成。
6. **应用·NLP 双章(ch14-15)**:ch14 讲"表示怎么来"(word2vec/GloVe/子词/BERT 预训练),ch15 讲"表示怎么用"(四类任务接口)。终局一账:同一 SNLI,任务专用架构 0.825 > 演示级 BERT 微调 0.781——**预训练收益 = f(规模 × 容量),不是自动的**;规模过门槛(bert.base 110M)后微调才接管一切(教材口径 >0.86)。

## 三、全书实测数字总览(单卡 RTX 4070 Ti SUPER)

| 章 | 主题 | 关键实测锚点 |
|---|---|---|
| 02 | 预备知识 | autograd 全书引擎;无训练 |
| 03 | 线性网络 | 线性/softmax 从零与简洁双轨跑通;Kaggle 房价流水线(ch4 收尾) |
| 04 | MLP | 全套范式确立:过拟合诊断 → dropout/权重衰减 → He 初始化 |
| 05 | 深度学习计算 | nn.Module 注册表;state_dict 只存参数值;Lazy 系列对应静态图空壳节 |
| 06 | CNN | 卷积参数压缩 $10^{11}$ 倍;学核 loss 2.174→0.022 得核 ≈[0.98, −1.01];LeNet **0.786**;MaxPool 0.773 vs AvgPool 0.716 |
| 07 | 现代 CNN | 精度阶梯 LeNet 0.786 → AlexNet 0.882 → VGG **0.922**;ResNet train 0.997/test 0.795(容量过剩);DenseNet 0.76M 参数 1/62 of AlexNet |
| 08 | RNN | 从零实现 PPL 1.1 / 11.4 万词元/s;简洁实现 59.2 万(cuDNN **5.2×**) |
| 09 | 现代 RNN | GRU/LSTM PPL 1.1;seq2seq loss 0.019、BLEU 0.752;定长瓶颈实锤:长句 "he's calm ." 仅 0.658 |
| 10 | 注意力 | masked softmax 越界严格 0;加性 vs 点积最大差 0.268;Transformer loss 0.033 / 14,607 词元/s |
| 11 | 优化 | 六优化器 0.243~0.250(该任务分不出高下,分野在病态曲面上);余弦 0.898 / Poly 0.905 vs 常数 0.888;GFLOPS 阶梯 3.6 → 46.6 → 3267 → 4441(整块反超分块);随机矩阵鞍点占非凸驻点 100% |
| 12 | 计算性能 | TorchScript 复跑快 30%;异步计时幻影 272×、synchronize 后真值 180×;roofline 转折 n≈432;lr 随批量线性放大(b512: lr0.4 得 0.581 vs lr0.2 得 0.436) |
| 13 | CV | 增广换泛化(0.931<0.967 但更优);热狗微调 0.297 vs 从零 0.384;SSD class err 3.23e-03;FCN 0.852;风格迁移 500ep≈2 分钟;Kaggle tiny 0.359(tiny 正常) |
| 14 | NLP 预训练 | word2vec loss 0.410 / 247K 词元/s,chip→intel/mips;GloVe oil/gas 比值 8.39;BERT 玩具预训练 MLM 5.92 / **NSP 0.749 不敌抛硬币**;crane 双语境余弦 0.840(静态嵌入恒 1.0) |
| 15 | NLP 应用 | 四范式收官:BiRNN **0.848** / textCNN **0.875** / 可分解注意力 **0.825** / BERT 微调 **0.781**;吞吐 5.4k / 8.5k / 35.3k / 8.8k ex/s——**架构的算力形状直接写在吞吐里** |

> 读法:这些数不是"成绩单",是**每章结论的证据**。例如 ch7 的"ResNet 0.795 < VGG 0.922"不是深网络弱,是 Fashion-MNIST 配 10 epoch 装不下深网络的考场——教学配置 ≠ 真实考场的意识,从 ch7 一直贯到 ch15 的"演示级预训练"。

## 四、工程战场账

教材假设 Linux + 旧版依赖 + 畅通网络,本机是 Win11 + 新版 torch + 代理网络——三大错位全部现形并固化成补丁:

### 4.1 十八批补丁(d2l_patch.py,重装环境必须重打)

- **第一版兼容**(批 1-9):d2l 1.0.3 缺第一版 train_ch3 / MultiHeadAttention / EncoderBlock / BERT 四件套等,按第一版签名补齐覆写;
- **Windows 多进程**(批 10/11/14/16):load_data_ptb / wikitext / snli 全内存数据集强制 num_workers=0,PTBDataset 局部类提到模块级;
- **编码**(批 12):torch.py 三处裸 open 缺 encoding='utf-8',中文 Windows 默认 GBK 必炸;
- **死链与解压**(批 14/17):wikitext-2 自建镜像 + 教材原 sha1 注册;SNLI 的 `Icon\r` macOS 垃圾条目致 extractall 报错,download_extract 改"已解压跳过";
- **权重对齐**(批 18):自制 EncoderBlock 的 FFN 键名对齐官方 ckpt(ffn.dense1/dense2),45 键 + 形状全量 PERFECT MATCH。

### 4.2 同一个坑踩六次:全内存数据集 × Windows 多进程

PTB → VOC(§13.9/13.11)→ WikiText → SNLI(load_data_snli)→ SNLI(§15.7 一格双雷:Pool(4) + DataLoader nw=4)。规律:**数据全量驻留内存时,Windows spawn 多进程只有死锁一个下场**;识别从"排雷"变成"条件反射"。

### 4.3 下载战役:五役全胜,换来断网可复跑

1. CIFAR-10:toronto 源拒连 → brainchip 镜像 29s/170MB;
2. d2l-data 桶:accelerate 端点过代理必死(502/TLS 断)→ 普通 S3 端点 + 绕代理直连,GloVe 134MB 16s、bert.small.torch 75MB,sha1 与注册值逐字一致;
3. wikitext-2:双端死链 → HF parquet 逐行重建 .tokens、按教材 zip 结构打包、**用教材原 sha1 注册** → d2l.download 缓存命中零联网;
4. SNLI:Stanford 源经代理 23s 下完,解压垃圾条目单独处理;
5. IMDb / banana / Kaggle tiny:同思路落地。

方法论:**预先下到 pytorch/data/ + sha1 对上 = 内核内零联网**,pytorch/data/ 已是全书离线语料库。

### 4.4 内核与内存管理

后期全程执行:每节跑完按命令行匹配杀 `python.exe -m ipykernel_launcher`(保留 jupyterlab 服务,它会自动重生 ~70MB 空内核,属正常现象),CreationDate 变化验证击杀。ch15 起内存零事故。

### 4.5 环境还原清单

`conda env create -f environment.yml` 之后还要:① 跑 `python pytorch/d2l_patch.py` 重打 18 批补丁;② `pip install pyarrow`(25.0.1,**不在 environment.yml**,wikitext 重建用);③ GitHub 推送走已配代理 127.0.0.1:7897。

## 五、方法论沉淀(每条都有实测背书)

1. **代码能跑 ≠ 它在做它说的事。** 全书抓到六例"文字↔代码不一致":ch14 三例真伤(pos_embedding.data 冻结、1,072 幽灵段落、MLM reduction='mean' 致 loss 差 28%);ch15 三例翻译残留(avg/max 池化、有文无码的 split_batch、Gluon 的 ignore_stale_grad)。第一版文字与第二版代码的错位在 NLP 章是系统性风险;读法是"文字讲机制、代码讲事实"。
2. **先量化伤害,再定罪。** 同为名实不符:reduction 例重训对比差 28%(真伤,必须改);max-over-time 例 0.875 vs 0.862(噪声级,不必改)。不跑对拍实验就下结论,两个方向都会错。
3. **加载外部权重前,先做键名 + 形状全量对拍。** 第 18 批的教训:结构语义对了、键名错了,load_state_dict 照炸。5 分钟对拍脚本省一轮白跑训练。
4. **平台适配是三层问题**:进程模型(多进程/nw=0)、编码(UTF-8/GBK)、网络(代理/镜像/直连)。三层在 Windows 上各有独立死法,别指望一个补丁解决全部。
5. **教学配置 ≠ 真实考场。** Fashion-MNIST 十个 epoch 评不出深网络,Kaggle tiny 0.359 属正常,bert.small 的 0.781 < 0.825 不否定预训练——判读任何实测数,先问"这个考场配得上这个模型吗"。
6. **预训练收益 = f(规模 × 容量)。** 同一 SNLI 三范式对账(2.13M 任务专用 0.825 / 16.6M 微调仅 771 参数从零学 0.781 / 110M 教材口径 >0.86):收益不是自动的,规模过门槛后"0.0046% 新参数吃遍任务"的接口红利才兑现。
7. **显存按需申请,利用率才算"吃饱"。** 16GB 卡只占 4GB 是正常现象:参数/梯度/优化器状态 + 实际 batch 激活才是占用;计算利用率 92% 才是喂饱的证据。GPU 计时必须 synchronize(ch12 的 272× 幻影加速同源)。

## 六、遗留与可走的路(不催更,只是记账)

| 项 | 状态 | 若要做的成本 |
|---|---|---|
| §14.7 练习 1:wiki.en 全量词向量 fastText | 跳过/待补 | 数 GB 下载 + 数小时训练 |
| §15.7 练习 1:bert.base 微调(>0.86) | 未跑 | ~400MB 权重 + 数小时,16GB 显存偏紧需减 batch |
| 第 16 章附录工具 | 按指示不写不跑 | — |
| `tmp_download_cifar.py`(仓库根历史遗留) | 删除曾被权限拦下 | 手动删即可 |
| GitHub 推送最新进度 | 代理已配,随时可推 | 一条 push |

---

**一句话收官**:从手搓标量求导到微调 BERT,142 本 notebook 逐节跑通、138 篇笔记落盘、18 批补丁把教材的 Linux 假设掰成 Windows 现实、五场下载战役换来断网可复跑——这本书的"动手学"三个字,是字面意义上完成的。
