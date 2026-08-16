# 多GPU的简洁实现:`06-multiple-gpus-concise.ipynb`

> 对应 notebook:`pytorch/12-chapter_computational-performance/06-multiple-gpus-concise.ipynb`
> `nn.DataParallel` 一行包装,把 §12.5 手写的五步全部交给框架;模型换成 ResNet-18(够大,并行收益才显现)。单卡适配后代码路径完整走通,加速部分引用教材双卡数字+通信量推演。

---

## 一、本机适配说明

| 问题 | 教材原码 | 本机适配 |
|---|---|---|
| 新版 d2l Residual 签名变了 | `d2l.Residual(in_c, out_c, use_1x1conv=True, strides=2)` | 新版是 Lazy 版 `(num_channels, use_1x1conv, strides)`,两个位置参数撞上 use_1x1conv 报 multiple values → 改为 `d2l.Residual(out_channels, use_1x1conv=True, strides=2)`,通道匹配交给 1x1conv |
| train 双卡版报错 | `try_gpu(1)` 退回 cpu → DataParallel 拒绝 cpu 设备 | `device_count < num_gpus` 时 devices=[cuda:0]*num_gpus(同卡多副本,与 §12.5 同款) |

**第九批补丁**:resnet18(#@save)已按新版 Lazy Residual 签名重写并固化在 notebook;docstring 里记录了新旧签名差异。这是 d2l 新版与第一版教材代码的又一处不兼容(此前八批见各章记录)。

## 二、实测

### 训练(Fashion-MNIST, ResNet-18, 10 epoch)

| 配置 | 教材双卡机 | 本机单卡 |
|---|---|---|
| train(num_gpus=1, b=256, lr=0.1) | 0.93 / 12.2s/轮 | **0.92 / 17.3s/轮** |
| train(num_gpus=2, b=512, lr=0.2) | 0.93 / **7.4s/轮**(加速 1.65×) | 0.83 / 16.4s/轮(同卡双副本,无加速) |

读数:
1. **单卡基线与教材一致**(0.92 vs 0.93):本机 ResNet-18 每轮 17.3s 比教材机(12.2s)慢——4070 Ti SUPER 跑小图(28×28)ResNet 时 kernel 小、CPU 提交开销占比高,大图上本机会反超;
2. **本机双"卡"版不加速反亏精度**(0.83):同卡双副本 = 批量 512 喂给一个 GPU 的分片排队执行,而 lr 翻倍到 0.2 在"每卡 256"假设下调好,单卡实际是"批量 512 + 大 lr"的普通单卡训练——**模拟改变了有效批量与 lr 的配比**,精度下降不是并行算法的错,是适配副产物(如实记录);
3. 教材双卡 7.4s(1.65× 加速)才是本节要演示的现象:**模型够大(ResNet-18 ≈ 11M 参数)后,同步开销(每轮 2×参数量 ≈ 44MB 走 PCIe,~2ms)相比计算(数百 ms)可忽略**——与 §12.5 LeNet(0.2MB 参数但计算也小,开销占比高)形成对照。

### 练习补测:批量 512 + lr 0.2 单卡 1 轮 = 14.6s,精度 0.685

批量翻倍后单轮步数减半(235→118 步),每轮时间 14.6s < 17.3s×(256/512) 的朴素预期之外还有 DataParallel 无包装的开销差。**16 GPU 外推**(练习 1 后半):DataParallel 的梯度聚合是**星型拓扑**(所有副本把梯度发回主副本,全走 PCIe 过 CPU),通信量 O(k·N);8-16 卡时同步时间反超计算收益——这正是工程界用 **DDP(DistributedDataParallel)替代 DataParallel** 的原因:DDP 用 NCCL ring-allreduce,每卡通信量 O(2(k−1)/k·N) 与卡数无关(§12.5 练习 3 同源结论)。AWS p2.16xlarge(16×K80)跑本节代码:大致能得到 6-10× 的加速而非 16×,瓶颈在老卡的 PCIe 带宽与星型聚合。

## 三、概念要点

### DataParallel 的运行机制(与 §12.5 五步一一对应)

```
net(X) 前向:scatter X 到各卡 → replicate 主副本参数 → 各卡 parallel_apply → gather 输出回主卡
l.backward():各卡反传 → 梯度自动 reduce 回主卡的 .grad
trainer.step():只更新主副本(下一轮 forward 时再重新复制)
```

关键细节:
- **参数更新只发生在主副本**——DataParallel 每次前向都重新 replicate,所以从副本的陈旧参数无影响(但也意味着每轮有参数复制的固定开销);
- **trainer 只需持有主副本参数**(`net.parameters()` 在包装后指向主副本),优化器代码完全不用感知多卡;
- 输出 gather 回主卡后 loss 也在主卡算——loss 的批量是全批量,不是分片;
- 教材小结第二条:"每台设备上的网络需要先初始化再访问该设备参数"——`net.apply(init_weights)` 在 DataParallel 包装**之前**执行,先初始化再复制;顺序反了会拿到未初始化的副本。

### DataParallel vs DDP(工程现状)

| | DataParallel(本节) | DDP(现代标准) |
|---|---|---|
| 实现层 | Python 线程(受 GIL 限制) | 多进程(每卡一进程) |
| 梯度聚合 | 星型 reduce 到主卡 O(k·N) | NCCL ring O(2(k−1)/k·N) |
| GIL 瓶颈 | 有(复制/分发在 Python 层) | 无 |
| 多机 | 不支持 | 支持(后接 §12.7 参数服务器思想) |
| 教材定位 | 教学:三行看懂数据并行 | 生产:单机多卡/多机一律用它 |

## 四、练习题答案

1. **不同轮数/批量/lr/更多 GPU**:见上文练习补测(批量 512+lr 0.2 单卡 1 轮 14.6s/0.685)。16 GPU 的外推:星型聚合通信量随 k 线性涨,预计 6-10×(非 16×)上限;轮数不变时大批量需要 lr 放大+预热(§11.11),否则首几轮发散。
2. **GPU+CPU 混合怎么分工**:把慢速/低算力设备(GPU)留给卷积/矩阵乘等吞吐型算子,CPU 侧跑数据预处理(图像解码/增强)与 GPU 结果的后处理——**分工按算子类型而非按层切**;DataParallel 做不到异构分工(它假设各设备同构),异构要用 pipeline(如 §12.3 的 CPU↔GPU 重叠:CPU 负责 to('cpu') 后的分析,GPU 继续算下一个)。"为什么":CPU 单算子吞吐比 GPU 低 ~100×,但数据预处理是逐样本独立任务,并行度天然高,且预取(§12.2)让它完全藏进 GPU 计算的阴影里。

## 五、承上启下

§12.5-12.6 完成"单机多卡"两级实现:从零版看懂机制,简洁版工程可用;共同的边界是**都在一台机器内**(PCIe/NVLink 互联)。下一节 §12.7 参数服务器把"聚合"从总线搬到网络:server 节点聚合 worker 梯度,异步 SGD 解耦"取参数-算梯度-还梯度"三步,是多机分布式的起点,也是"云上大规模预训练"(第 14 章 BERT)的架构原型。
