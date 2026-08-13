# 第 7 章 现代卷积神经网络 · 学前全景导览

> 学前地图:画架构演进脉络、打通全书逻辑链,**不含细节推导/代码/公式**。章末回顾另写 `08-chapter-review.md`(验证版,与本文不同)。各节笔记学到时单独成文(01-alexnet.md … 07-densenet.md)。

## 一、定位
- **承上**:第 6 章凑齐 CNN 四原语 + LeNet;但 LeNet 浅(7 层)、用 Sigmoid/AvgPool、Fashion-MNIST 上欠拟合。本章回答:**怎么变深、变强、训得动**。
- **性质**:**架构演进史**——AlexNet→VGG→NiN→GoogLeNet→BatchNorm→ResNet→DenseNet,每个模型解决前代一个痛点,多曾是 ImageNet 冠军。
- **启下**:ResNet + BatchNorm 是 §14 计算机视觉几乎所有 backbone 的标配;残差思想延伸到 §10 Transformer。

## 二、主干(每个模型 = 前代痛点 + 一个洞见)
- **A. AlexNet(§7.1)**:LeNet 的放大版([§6.6 练习 2](../06-chapter_convolutional-neural-networks/06-lenet.md) 的答案)——更深宽 + ReLU + MaxPool + GPU。ImageNet 2012 冠军,引爆深度学习。
- **B. VGG(§7.2)**:提出 **VGG 块**(几个 3×3 卷积 + 池化),整网重复堆叠;全用 3×3 小核。思想 = 用重复块简化设计。
- **C. NiN(§7.3)**:1×1 卷积 + **全局平均池化替代全连接**。思想 = 去掉笨重的全连接层,分类头参数 ≈ 0。
- **D. GoogLeNet(§7.4)**:**Inception 块**,不同核(1/3/5×5)+ 池化并行抽取再拼接。思想 = 并行多尺度,让网络自己选核。
- **E. BatchNorm(§7.5)**:训练技巧,归一化每层输入,稳训练、允许更大学习率。易错点:训练用 batch 统计、推理用移动平均。
- **F. ResNet(§7.6)**:**残差块** `H(x)=F(x)+x`,跨层短路相加。解决"加深反而变差"(退化),让上百层可训。CV 最流行 backbone。
- **G. DenseNet(§7.7)**:每层连到后续所有层,靠**拼接(非相加)**复用特征。ResNet 近亲,更强但更贵。

> 主线"**深 → 稳 → 通**":A/B 能堆深 → C/D 去全连接/多分支 → E 稳训练 → F/G 解决极深。

## 三、前后关联
- **前置地基**:§6 全章(1×1 卷积是 NiN/GoogLeNet 积木、LeNet 是 AlexNet 起点);§5.1 层和块(各种"块"都是 `nn.Module`);§4.4 Dropout、§4.7–4.8 反传/初始化(梯度问题背景)。
- **后置拓展**:§14 计算机视觉(几乎全用 ResNet 做 backbone);§13 计算性能(深网算力);§10 注意力(残差子层)。

## 四、解决 / 边界
- **解决**:CNN 能深(LeNet 7 层 → ResNet 上百层)、能稳(BN)、能高效搭(块思想)、少参数(去 FC / 1×1 降维);给出一套架构设计范式。
- **不解决**:下游应用(检测/分割 → §14)、计算优化(剪枝/蒸馏 → §13)、深网泛化理论、NAS / 视觉 Transformer;本章在 Fashion-MNIST 演示,远非 ImageNet SOTA。

## 五、易混对比(极简)
| 对比 | 区别 |
|---|---|
| VGG块 / Inception块 / 残差块 / 稠密块 | 串行同构 / 并行多尺度 / 跨层相加 / 跨层拼接 |
| BatchNorm vs ResNet | BN = 训练技巧(稳分布);ResNet = 架构技巧(稳梯度、解退化);正交,常组合 |
| ResNet 相加 vs DenseNet 拼接 | `F(x)+x`(通道不变) vs `concat`(通道膨胀、特征复用) |
| 全连接 vs 全局平均池化 | FC 参数多易过拟合;GAP 参数 0、输出 = 类别数 |

## 六、学习目标
1. 讲清 LeNet → … → ResNet/DenseNet 的演进,每步解决了什么痛点。
2. 识别并手搭 VGG / Inception / 残差 / 稠密块,能逐层推 shape。
3. 解释 BatchNorm 训练/推理差异、残差连接为何让网络"加深反而更好"。

> 下一步:[§7.1 AlexNet](./01-alexnet.md) 逐节精读。
