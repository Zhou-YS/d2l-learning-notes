# 卷积神经网络(LeNet):`lenet.ipynb`

> 对应 notebook:`pytorch/06-chapter_convolutional-neural-networks/06-lenet.ipynb`(5 个原 code cell + 2 个练习实验 cell 已注释/新增)
> 本文是**整合笔记**。前 5 节凑齐了四个原语——[卷积 §6.2](./02-conv-layer.md)、[填充步幅 §6.3](./03-padding-and-strides.md)、[通道 §6.4](./04-channels.md)、[池化 §6.5](./05-pooling.md)。本节把它们拼成**第一个完整可训练的 CNN——LeNet**,在 Fashion-MNIST 上端到端跑通,复用 [§3 训练循环](../03-chapter_linear-neural-networks/06-softmax-regression-scratch.md)+[§5.6 GPU](../05-chapter_deep-learning-computation/??-gpu.md)。本章收尾。

---

## 一、历史定位

LeNet(LeNet-5)由 Yann LeCun 1989 年提出、1998 年完善,是**最早成功用反向传播训练的 CNN 之一**,当年用于 ATM 识别支票上的手写数字,性能媲美 SVM。它的架构思想——**卷积提特征 + 全连接做分类**——至今未变,后续 AlexNet/VGG/ResNet 都是它的"放大升级版"。

---

## 二、结构:卷积编码器 + 全连接密集块

LeNet 分两段:

- **卷积编码器(2 个卷积块)**:每块 = `Conv2d(5×5) → Sigmoid → AvgPool2d(2×2)`。负责在图像上**提取局部空间特征**,同时逐步压缩空间分辨率。
- **全连接密集块(3 个全连接层)**:`Flatten → Linear(400,120) → Linear(120,84) → Linear(84,10)`。把卷积抽出的一摞特征图**展平成向量**,再做最终分类。

> 一句话:**卷积段负责"看图提特征",全连接段负责"综合判分类"**。中间的 `Flatten` 是从 4D 特征图 `(N,C,H,W)` 到 2D 向量 `(N, features)` 的桥——CNN 的通用范式。

**为什么用 Sigmoid + AvgPool?** 因为这是 1998 年——ReLU(2010)、MaxPool 当时都还没出现。现代网络全换成 ReLU + MaxPool(见练习 1、§7)。

---

## 三、逐层 shape 演变(本机实测,核心要会推)

输入单通道 28×28 图像,逐层输出(呼应 [§6.3 保尺寸公式](./03-padding-and-strides.md)、[§6.5 池化](./05-pooling.md)):

| 层 | 操作 | 输出 shape | 尺寸怎么来的 |
|---|---|---|---|
| 输入 | — | `1×28×28` | Fashion-MNIST 灰度图 |
| Conv 块1 | `Conv2d(1,6,5,padding=2)` | `6×28×28` | 28→28:`⌊(28+2·2−5)/1⌋+1=28`(padding 补回核收缩,**保尺寸 p=(k−1)/2=2**) |
| 激活 | Sigmoid | `6×28×28` | 不变 |
| 池化 | `AvgPool2d(2,2)` | `6×14×14` | 28→14:步幅 2 减半 |
| Conv 块2 | `Conv2d(6,16,5)` | `16×10×10` | 14→10:`14−5+1=10`(无 padding,缩小) |
| 激活 | Sigmoid | `16×10×10` | 不变 |
| 池化 | `AvgPool2d(2,2)` | `16×5×5` | 10→5:减半 |
| 展平 | Flatten | `400` | 16×5×5=400 |
| FC1 | `Linear(400,120)` | `120` | — |
| FC2 | `Linear(120,84)` | `84` | — |
| FC3 | `Linear(84,10)` | `10` | 10 个类别 |

**设计规律**(经典 CNN 通用):
1. **空间分辨率逐步缩小**(28→14→10→5),靠 stride=2 池化;
2. **通道数先增后展平**(1→6→16),用通道深度换空间分辨率([§6.4 直觉](./04-channels.md));
3. 卷积段结束后**展平**,全连接段把维数一路降到类别数(400→120→84→10)。

> ⚠ **易错点**:`Linear(16*5*5, 120)` 里的 `400` 必须**手工由 shape 推演对上**,写错(如忘了第二层卷积会缩到 10×10)就维度不匹配报错。所以搭 CNN 时一定先跑一遍 shape 打印(本节第二个 cell 就是干这个)。

---

## 四、训练:`train_ch6`(复用旧机制 + GPU)

`train_ch6` 是 §3 的 `train_ch3` 的 GPU 升级版,关键点:

- **Xavier 初始化**([§4.8](../04-chapter_multilayer-perceptrons/08-numerical-stability-and-init.md)):`net.apply(init_weights)` 对所有 `Linear`/`Conv2d` 做 `xavier_uniform_`,稳定初始方差。
- **每批数据搬 GPU**:`X, y = X.to(device), y.to(device)`——DataLoader 默认产出 CPU 张量,模型在 GPU,运算前必须同设备([§5.6 铁律](../05-chapter_deep-learning-computation/??-gpu.md))。
- **优化器/损失**:SGD(lr=0.9)+ CrossEntropy(内含 softmax,[§3.4](../03-chapter_linear-neural-networks/04-softmax-regression.md))。
- **动画**:`d2l.Animator` 实时画 train loss / train acc / test acc 三条曲线。

**本机实测(RTX 4070,2026-08-13)**:loss **0.471**, train acc **0.823**, test acc **0.786**, **138885 examples/sec on cuda:0**。
对比教材(0.469 / 0.823 / 0.779 / 55296):精度几乎一致(test acc 还略高),本机速度约教材的 **2.5×**(单卡 RTX 4070,`device_count()=1`,`try_gpu()` 返回 cuda:0)。

> 注意 train acc 只有 0.823——**LeNet 在 Fashion-MNIST 上欠拟合**(容量太小)。这正是 §7 要解决的:加深、加宽、换 ReLU/MaxPool,AlexNet 能到 ~0.9。

---

## 五、注意点(易错)

1. **第一层卷积 `padding=2` 是"保尺寸"**:`p=(k−1)/2=(5−1)/2=2`(PyTorch 每侧语义,见 [§6.3 易混点](./03-padding-and-strides.md))。没有它 28→24,后续全乱。
2. **`Flatten` 后的 `400` 要手算对**,否则 `Linear` 维度报错——养成"先打 shape 再写 FC"的习惯。
3. **lr=0.9 很大**,但 LeNet 小网配 SGD 能收敛;换大网(§7)这个学习率会发散,得调小。
4. **Sigmoid 在深网里梯度消失**——这是 LeNet 不能堆深的主因之一(§7 用 ReLU 解决)。
5. **train_ch6 里 `net.train()`/`net.eval()` 要配对**:训练前 train 模式,评估前 eval(本网没 dropout/BN,但规范设置)。

---

## 六、练习题答案(2026-08-13 PyCharm MCP 真跑)

### 练习 1:平均池化 → 最大池化,会发生什么?

**真跑对比**(同结构、同超参 lr=0.9、各 5 epochs,本机 GPU):
| 池化 | test acc |
|---|---|
| AvgPool(原版) | **0.716** |
| MaxPool | **0.773** |

**MaxPool 明显更好(+0.057)**。原因([§6.5 已分析](./05-pooling.md)):
1. **保留最显著响应**:max 只取窗口最强特征,不被弱响应稀释;avg 会把强响应平均掉、模糊边界。
2. **平移不变性更强**:小幅位移下,max 输出几乎不变;avg 受所有元素影响,更敏感。
3. **梯度更稀疏**:反向传播时 max 只把梯度回传给最大值位置,训练信号更尖锐、更稳。

> 这就是为什么现代 CNN(§7 起)几乎全用 MaxPool。LeNet 用 AvgPool 纯属时代局限。

### 练习 2:构建更复杂的 LeNet 以提高精度

这题是**开放实验**,也是 §7 的引子。可调维度及预期效果:
- **激活函数 Sigmoid→ReLU**:避免梯度消失,深网能训动(最大收益)。
- **AvgPool→MaxPool**:见练习 1,+5 个点。
- **加宽通道**(6→32→64…)、**加深层数**:提容量,治欠拟合。
- **调学习率/初始化/轮数**:lr 调小配合大网,多训几轮。

> 这些改动的集大成就是 §7.1 **AlexNet**(ReLU + MaxPool + 更深更宽),Fashion-MNIST 上能到 ~0.9。LeNet→AlexNet 的跨越,本质就是这题的答案。

### 练习 3:在 MNIST 上试改进网络

MNIST(手写数字 0–9)比 Fashion-MNIST(服装)更简单(灰度数字 vs 多样服饰纹理)。同一架构在 MNIST 上精度会**更高**(LeNet 级别就能 ~99%)。结论:架构不变时,任务越简单、精度天花板越高。

### 练习 4:可视化第一层/第二层激活(毛衣 vs 外套)

**真跑**(取一张 pullover 类=2、一张 coat 类=4,前向到训练好的 net):

| 输入 | 第二层特征图 shape | 平均激活强度 |
|---|---|---|
| pullover(毛衣) | `16×5×5` | **0.296** |
| coat(外套) | `16×5×5` | **0.227** |

观察:
1. **不同输入 → 不同激活模式**:毛衣和外套的第二层平均激活强度就不同(0.296 vs 0.227),特征图差异更大——说明卷积层确实学到了区分性特征。
2. **第一层 6 个通道各不相同**:逐个看 6 张特征图,有的强调垂直边缘、有的强调水平、有的强调纹理斑块——**第一层卷积核自发学成了不同朝向的边缘/纹理检测器**(呼应 [§6.2 手设核](./02-conv-layer.md),但这里是学出来的)。
3. **越深越抽象**:第一层还能看出原图轮廓,第二层就更抽象、更全局了。

> 这是 CNN **可解释性**的经典证据:底层学边缘/纹理、高层学部件/语义。§14 计算机视觉会系统讲特征可视化。

---

## 七、本章收尾 + 下一步:§7 现代卷积神经网络

LeNet 把第 6 章的四个原语拼成了完整 CNN,验证了"卷积提特征 + 全连接分类"的范式。但 LeNet 容量小(在 Fashion-MNIST 只到 0.82)、用着过时的 Sigmoid/AvgPool。

下一章 [**§7 现代卷积神经网络**](../07-chapter_modern-convolutional-networks/) 顺着练习 2 的方向:**AlexNet**(ReLU+MaxPool+深宽,引爆深度学习)→ **VGG**(统一 3×3、更深)→ **NiN**(1×1 卷积、全局平均池化,[§6.4 伏笔](./04-channels.md)闭合)→ **GoogLeNet**(Inception)→ **ResNet**(残差连接,突破深度瓶颈)。它们都是 LeNet 范式的进化。

本章所有节学完,接着写**章末回顾** [`07-chapter-review.md`](./07-chapter-review.md)(汇总六章知识点、前后关联、易混对比、学习目标)。
