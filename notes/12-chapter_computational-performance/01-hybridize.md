# 编译器和解释器:`01-hybridize.ipynb`

> 对应 notebook:`pytorch/12-chapter_computational-performance/01-hybridize.ipynb`
> 命令式(好写好调)vs 符号式(可优化可移植)的经典权衡;PyTorch 的答案是混合式:平时命令式,部署/要性能时 torch.jit.script 一键转符号式(TorchScript)。

---

## 一、两种编程范式

**命令式**(imperative):`e = add(a, b)` 逐句执行,每句立即计算、立即改状态。Python/PyTorch 默认。优:好写、好调(任何中间变量随时 print/断点);劣:**解释器逐句调度**,三句 `add` 各自触发一次 Python→C++ 的跨界,而且 e/f 必须存到用完为止(程序"看不到后面")。

**符号式**(symbolic):先定义完整流程 → 编译 → 再执行。编译器看得到全貌,可以做:①跳过 Python 解释器(直出指令);②常量折叠(`print((1+2)+(3+4))` → `print(10)`);③内存优化(e 用完即释放/从不分配)。教材的模拟实验:把三段函数源码拼成字符串 → `compile()` → `exec()`——把"先编译后执行"的流程用 Python 自身演了一遍。

| | 命令式 | 符号式 |
|---|---|---|
| 易用性/调试 | ★(print/断点全可用) | 差(中间结果不可见) |
| 性能 | 受解释器拖累 | 编译期优化 |
| 可移植性 | 绑死 Python | 可导出到非 Python 环境(C++/移动端) |
| 框架谱系 | PyTorch、Chainer | Theano、TF1、Keras、CNTK(TF2 后来加了命令式) |

**混合式**:平时命令式开发调试,要性能/部署时转换成符号式。PyTorch 的对应物是 **TorchScript**(torch.jit.script);MXNet 的对应物是 HybridBlock/HybridSequential(教材第一版的名字"hybridize"由此而来,PyTorch 版节名已改叫"编译器和解释器")。更新的对应物还有 torch.compile(PyTorch 2.x 的动态编译,思想一脉相承:命令式写法 + 编译期优化)。

## 二、实测

### MLP(512→256→128→2)前向 1000 次,CPU

| 版本 | 耗时 |
|---|---|
| 无 TorchScript | 0.058 / 0.069 / 0.061 s(三次) |
| 有 TorchScript | **首跑 0.067(含编译开销)** / 复跑 0.044 / 0.042 s |

三个读数:
1. **首跑更慢是常态**:第一次调用要即时编译(把 nn.Sequential 转成中间表示),编译开销摊进去了;复跑才是稳态,**快约 30%**(0.061→0.043);
2. 教材参考机只快 12%(0.136→0.120),本机收益更大——CPU 单核越快、Python 调度占比越大,TorchScript 消除解释器开销的收益越明显。反向同理:**GPU 上跑大模型时,Python 调度相对 GPU 计算占比变小,收益也小**;教材正文"8-GPU 服务器上单线程 Python 解释器喂不饱 GPU"说的就是占比被硬件放大的情形;
3. 转换前后数值不变:同一权重下 net(x) 输出逐位一致(0.000626/0.067362)——符号式是**重写执行方式,不改变计算语义**。

### 序列化

`net.save('my_mlp')` → 652 KB:模型结构+权重打成一个文件,可脱离 Python 加载(TorchScript 的 C++ runtime、LibTorch)。这是"可移植性"优点的落点。教材原码用 `!ls -lh`(Windows 上 ls 不存在,报错),已改为 os.path.getsize 并如实测得大小。

## 三、练习题答案

**练习 1(给前几章的模型提速)**:结论分三档——①**小模型/小 batch CPU 推理**:TorchScript 收益最大(本节 30%),因为 Python 调度占比高;②**GPU 训练大模型**:收益小(通常 <5%),瓶颈在 GPU 计算而非调度,§10.7 Transformer 在 GPU 上 14,607 词元/s,Python 前端远不是瓶颈;③**部署**:无论如何都该 script 化,理由是可移植而非性能。另注意:TorchScript 对动态控制流(数据相关的 if/循环形状)有限制,复杂模型(如带 mask 的注意力)可能 script 失败,需要改写或用 tracing(torch.jit.trace);现代项目更多直接上 torch.compile(mode='reduce-overhead' 配 CUDA Graph),思想相同但自动化程度更高。

## 四、承上启下

编译解决"同一份计算怎么执行得更省";下一节**异步计算**解决另一个浪费:CPU 提交任务后干等 GPU。两者合起来是"前端开销"主题——本章前三节(编译/异步/自动并行)都在压缩"GPU 空转时间"。
