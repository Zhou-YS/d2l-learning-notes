# 第 5 章 深度学习计算 · 章节回顾

> 本章 6 节已学完,这是**学后的复盘整合**。各节细节见 [01 层和块](./01-model-construction.md)、[02 参数管理](./02-parameters.md)、[03 延后初始化](./03-deferred-init.md)、[04 自定义层](./04-custom-layer.md)、[05 读写](./05-read-write.md)、[06 GPU](./06-use-gpu.md)。本文不展开细节推导,只打通脉络、汇总易混与踩坑。

---

## 一、定位(承上启下)

- **承上**:前 4 章用现成层(`nn.Linear` / `nn.Sequential`)拼模型,像搭积木。本章打开引擎盖,看 PyTorch 怎么把"层 / 块 / 模型"统一成同一个东西。
- **核心作用**:建立 **`nn.Module` 注册表**的心智模型,获得自定义任意网络、精确控参、存读部署、上 GPU 的全套能力。
- **启下**:§6 起的所有自定义网络(CNN/RNN/Transformer)、§7 现代架构、模型部署,全靠本章这套工具。

---

## 二、核心主干知识点(6 节 + 1 条主线)

1. **§5.1 层和块**([笔记](./01-model-construction.md))——`nn.Module` 抽象:`__init__`+`forward`;`_modules`/`_parameters` 注册表(自动登记);`net(X)`≠`net.forward(X)`(走 hook);参数/buffer/普通 tensor 三态。
2. **§5.2 参数管理**([笔记](./02-parameters.md))——`Parameter` 三合一(值+梯度+requires_grad);`.data`/`.grad` 区分;`net.apply(fn)` 递归初始化;参数共享=同一对象(梯度累加);**权重形状 (out,in) 约定**。
3. **§5.3 延后初始化**([笔记](./03-deferred-init.md))——PyTorch 动态图不需要(空壳节);对应物 `nn.LazyLinear`(`UninitializedParameter`→首次前向 materialize)。
4. **§5.4 自定义层**([笔记](./04-custom-layer.md))——`nn.Parameter(张量)` 是注册机制的手动开关(§5.1+§5.2 合体);教材 `.data` 断梯度坑(实测)。
5. **§5.5 读写**([笔记](./05-read-write.md))——存 `state_dict`(只参数值,不含梯度/图/架构);checkpoint 全套(model+optimizer+epoch+rng);`weights_only=True` 默认(2.6+ 安全);TorchScript 存架构。
6. **§5.6 GPU**([笔记](./06-use-gpu.md))——`device` 抽象;运算须同设备;`net.to()` 遍历注册表搬参;传输+GIL 瓶颈;`map_location` 跨设备加载。

**★ 贯穿主线**:`_modules`/`_parameters` 注册表——`net.parameters()`、`net.state_dict()`、`net.to(device)`、`net.apply(init)` 四大操作全靠它**递归遍历**。抓住这条主线,全章散知识点立刻归位。

> **主次**:§5.1 注册表 + §5.2 Parameter + §5.4 自定义层 是核心(机制层);§5.3 / §5.5 / §5.6 是应用层。

---

## 三、前后章节关联链路

### 【前置知识】
- **§2.1 数据操作 / §2.3 线性代数**(`02-chapter_preliminaries`):tensor 运算、autograd——Parameter 就是带 grad 的 tensor。
- **§3.3–3.7 训练循环**(`03-chapter_linear-networks`):`forward`+`loss`+`backward`+`step` 套路,本章的 net 都在这套里跑。
- **§4.1–4.6 MLP**(`04-chapter_multilayer-perceptrons`):用 `nn.Sequential` 拼 MLP 的经验,是本章"打开看内部"的起点。

### 【后置延伸】
- **§6 卷积神经网络**:自定义 `Conv2d`、LeNet 用 `Sequential` 搭——直接用 §5.1 / §5.2 / §5.6。
- **§7 现代 CNN / §8 RNN / §10 注意力力**:所有自定义架构都继承 `nn.Module`。
- **§13 计算性能**:`.to(device)`、设备并行、混合精度。
- **模型部署**:`state_dict` + `TorchScript` / ONNX(§5.5 练习)。

---

## 四、核心问题 & 边界局限

**解决**
- 看懂框架如何把层/参数/模型统一管理(注册表)。
- 能自定义任意层/块、精确访问与初始化参数、做参数共享。
- 能存读模型、断点续训、跨设备(GPU/CPU)迁移。

**边界(本章不解决)**
- ❌ 具体层的设计原理(卷积为何适合图像→§6;RNN→§8)。
- ❌ 训练效率/分布式(数据并行、混合精度→§13)。
- ❌ 框架底层实现(C++ autograd 引擎细节)。

---

## 五、易混淆与本章踩坑(实测)

| 易混点 | 正解 |
|---|---|
| `net(X)` vs `net.forward(X)` | 前者走 `__call__`+hooks;后者绕过 hook。永远用 `net(X)`。 |
| `Parameter` vs `.data` vs `.grad` | Parameter 三合一对象;`.data` 纯值;`.grad` 梯度(初始 None 不是 0)。 |
| 权重 (out,in) vs (in,out) | PyTorch `nn.Linear` 是 **(out,in)**+转置;手写/Keras 常用 (in,out)+不转置。混用易错。 |
| `.data` 改值 vs forward 读 `.data` | 改值(初始化)OK;forward 读 `.data` **断梯度**(实测 MyLinear 反向直接抛错)。 |
| `state_dict` 存什么 | 只存参数**值**+buffer;不存梯度、计算图、优化器状态、架构。 |
| `save(state_dict)` vs `save(net)` | 前者存参数(安全,推荐);后者存整个对象(pickle,2.6+ `weights_only` 默认拦)。 |
| 参数共享 vs 两份相同权重 | 共享=**同一对象**(`is True`),梯度累加;相同权重是两份独立。 |
| 单卡 vs 多卡 | 本机 RTX 4070 单卡;教材多卡演示用 `try_gpu` 回退 / 改硬编码。 |

---

## 六、学习目标

**获得的能力**
1. 看懂任意 PyTorch 模型代码(继承 `nn.Module`、注册表、`forward`),并能自己定义任意层/块。
2. 精确控制参数:访问(`state_dict`/`named_parameters`)、初始化(`apply`+`nn.init`)、共享、形状判断。
3. 完成模型存读与断点续训,理解 `weights_only` 安全策略与 TorchScript 部署。
4. 把模型与数据正确搬到 GPU,规避传输 / GIL 瓶颈。

**支撑后续**
- §6 起所有自定义网络直接复用本章工具;§7 现代架构、§13 性能优化、模型部署都建立在本章机制理解之上。
