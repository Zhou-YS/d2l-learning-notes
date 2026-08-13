# GPU:`use-gpu.ipynb`

> 对应 notebook:`pytorch/05-chapter_deep-learning-computation/06-use-gpu.ipynb`
> 本文是**框架笔记**。教材代码(device/try_gpu/.cuda/net.to)不再照抄,逐行注释已写进 **13 个 code cell**;这里讲"设备抽象、为什么计算必须在同设备、net.to() 怎么搬参数、CPU vs GPU 真跑数据、传输瓶颈与 GIL 坑、练习答案"。承接 [01 层和块](./01-model-construction.md)(注册表)、[05 读写](./05-read-write.md)(map_location)。本机:**单块 RTX 4070(16GB)**。

---

## 一、定位:第 5 章收尾——设备抽象

前 5 节都在 cpu 上。这节解决最后一件:**把数据和模型搬到 GPU 上算**。核心是一个抽象——**设备(device)**。学完你能:判断 GPU 可用、把张量/模型放上去、跨设备复制、避免传输瓶颈。

---

## 二、本机硬件 & 单卡适配

`nvidia-smi` 实测:本机 **NVIDIA GeForce RTX 4070,16GB 显存**,`torch.cuda.device_count()=1`(单卡)。

教材演示要 2 块 GPU(cuda:0↔cuda:1 复制),单卡下:
- `try_gpu(1)` 自动回退到 cpu(这正是 try_gpu 的容错价值)→ 教材的 Y 落在 cpu
- `X.cuda(1)` 这种硬编码会崩(没第二块卡)→ 我改成 `X.to(Y.device)`,用 **cpu↔cuda:0** 演示同样的"跨设备复制"(其实比 gpu0↔gpu1 更贴近日常)

> 教训:写代码用 `try_gpu(i)` / `.to(device)`,别硬编码 `cuda:1`——换台机器就崩。

---

## 三、设备(device):一切张量的"户口"

每个张量都有 `.device` 属性,标明它在哪:
- `torch.device('cpu')`:所有 CPU 核 + 内存(默认)
- `torch.device('cuda')` ≡ `cuda:0`:第 0 块 GPU + 它的显存
- `torch.device('cuda:i')`:第 i 块 GPU

创建 device 对象**不报错**(`torch.device('cuda:99')` 都能造),只有真把张量放上去才校验存在性。

两种放法:
```python
X = torch.ones(2, 3, device=try_gpu())   # 创建时直接指定(数据不经过 cpu)
X = X.to('cuda')                          # 或事后搬
```

---

## 四、铁律:运算的各方必须在同一设备

不同设备的张量**不能直接运算**——框架不知道在哪算、结果存哪。教材的 X(cuda:0)+ Y(cpu)直接报错。必须先复制到同设备:
```python
Z = X.to(Y.device)   # X 从 gpu 搬到 cpu(=Y 的设备),才能 Y+Z
```

**复制语义**(易错):
- `.to(device)` / `.cuda(i)` 跨设备 → **产生新张量,不共享内存**(X 还在原处,Z 是副本)。
- 若**已在目标设备**,`.to`/`.cuda` 返回**自身**(`Z.to(Y.device) is Z` 为 True),不复制。所以重复 `.to` 不浪费。

---

## 五、神经网络搬到 GPU:`net.to()` 遍历注册表(回扣 01)

```python
net = nn.Sequential(nn.Linear(3, 1))
net = net.to(device=try_gpu())   # 所有参数搬到 cuda:0
net[0].weight.data.device        # → cuda:0
```

**`net.to()` 怎么知道有哪些参数?**——靠 01 节的 `_parameters`/`_modules` 注册表:`.to()` 递归遍历,把每个 Parameter 张量搬到目标设备。这正是 01 节说的"注册表是所有魔法的根"——`.to()` 又一个应用(前面有 `parameters()`/`state_dict()`)。

- `.to()` 就地改并返回 self,`net = net.to(...)` 的赋值可省(但习惯写)。
- 模型在哪,输出就在哪:`net(X)` 时 X 在 cuda:0、参数在 cuda:0 → 输出 cuda:0。**若 X 在 cpu、net 在 cuda,会报错**(设备不匹配)。所以训练前确保 `net.to(device)` 和 `X = X.to(device)` 都做了。

---

## 六、CPU vs GPU:真跑数据(RTX 4070)

| 任务 | CPU | GPU | 加速比 |
|---|---|---|---|
| 大矩阵 2000×2000 乘法 | 14.9ms | **0.6ms** | **26×** |
| 小矩阵 10×10 乘法 | 0.005ms | 0.013ms | **0.39×(GPU 反而慢!)** |

**两个关键启示**:
1. **大计算 GPU 碾压 CPU**(26 倍)。神经网络训练 = 海量矩阵乘,所以 GPU 是刚需。
2. **小任务 GPU 反而慢**——每次算都要"启动 GPU 内核 + 数据走 PCIe 总线",这份**固定开销**对小任务占比极大,比直接 CPU 算还慢。**别把零碎小运算往 GPU 搬**(得不偿失)。

> 神经网络的批大小、模型大小要足够大,才能"喂饱" GPU,否则算力闲置。这是 batch size 调优的底层逻辑之一。

---

## 七、真正的瓶颈是数据传输 + GIL(练习3 真跑)

GPU 算得快,但 **CPU↔GPU 之间搬数据慢**(走 PCIe),且会**阻塞**。最坑的写法:在 GPU 上算,却每次把小结果捞回 CPU:
```python
for _ in range(1000):
    c = a @ b
    norms.append(c.norm().item())   # .item() 强制 GPU→CPU 同步,阻塞!
```
真跑对比(1000 次 100×100 矩阵乘):
- 逐个 `.item()` 传 1000 次:**125.3ms**
- GPU 上累加范数、最后只 `.item()` 一次:**49.7ms** → **快 2.5×**

**原因**:`.item()` / `print(tensor)` / `.numpy()` 都会触发**同步**,逼 GPU 把活干完、把数据传回 CPU,期间 GPU 阻塞、CPU 卡在 GIL。**正确做法**:日志/统计量在 GPU 上累积(torch 标量),循环结束再一次性传回。教材小结里那个"典型的错误"就是这——每个小批量 loss `.item()` 打印,会让所有 GPU 等待。

---

## 八、跨设备存读模型(map_location,呼应 05)

参数存在 GPU 上,`torch.save(net.state_dict())` 存的是**纯数值**(不记设备,呼应 [05 节](./05-read-write.md))。加载到不同设备用 `map_location`:
```python
net_cpu.load_state_dict(torch.load('gpu_net.params', map_location='cpu', weights_only=True))
```
真跑:GPU 存的权重 `map_location='cpu'` 加载,参数落到 cpu,数值 `allclose=True`。部署常见场景:训练机有 GPU、推理机只有 CPU,靠 `map_location` 无缝迁移。

---

## 九、注意点(易错清单)

1. **运算各方同设备**:gpu 张量 + cpu 张量直接报错;`net.to(device)` 和 `X.to(device)` 都要做。
2. **别硬编码 `cuda:i`**,用 `try_gpu(i)` / `.to(device)`,换机器不崩。
3. **`.to` 跨设备是新张量**(不共享内存);已在目标设备则返回自身。
4. **小任务别上 GPU**(本节 10×10 GPU 反而慢 0.39×)。
5. **GPU 计算是异步的**:计时要 `torch.cuda.synchronize()` 再读时间,否则测的是"提交命令"的时间(几乎为 0),不是真实算完时间。
6. **避免循环里 `.item()`/`print`/`.numpy()`**:触发同步阻塞 GPU;日志在 GPU 累积、循环外取一次。
7. **`map_location` 跨设备加载**;`weights_only=True` 仍是默认安全策略(05 节)。

---

## 十、练习题答案(2026-08-13 PyCharm MCP 真跑,RTX 4070)

### 练习 1:大/小任务 CPU vs GPU 速度差
真跑(见第六节表格):大矩阵 2000×2000,GPU 快 **26 倍**;小矩阵 10×10,GPU 反而慢(0.39×)。**结论:GPU 优势随计算量增大而放大;小任务因内核启动+传输的固定开销占比高,GPU 不划算。** warmup 预热和 `cuda.synchronize()` 是测准的前提。

### 练习 2:如何在 GPU 上读写模型参数?
- 写:参数在 GPU 时 `torch.save(net.state_dict(), 'f.params')` 直接存(存的是数值,不记设备)。
- 读:加载到同设备 `torch.load('f.params', weights_only=True)` + `load_state_dict`;加载到**异设备**用 `map_location='cpu'`(GPU 存的权重读进 CPU 机器)。真跑数值一致。

### 练习 3:逐个记录范数 vs GPU 累积只传最终
真跑(见第七节):逐个 `.item()` 传 1000 次 **125.3ms**,GPU 累加只传 1 次 **49.7ms**,快 **2.5×**。差距来自 `.item()` 的同步阻塞——它迫使 GPU 停下、数据过总线、CPU 接 GIL。这正是教材小结强调的"日志要在 GPU 分配内存、只搬最终结果"。

### 练习 4:双 GPU 并行 vs 单 GPU 顺序
**本机单卡,无法真跑**。原理:两个矩阵乘法分别放 cuda:0 和 cuda:1 并行(各自启动内核、独立运算),总时间约等于**较慢那个**(理想=单次 1×);单卡顺序=两次之和(2×)。所以理论**近 2× 加速**(近线性缩放)。多 GPU 训练靠 `DataParallel`/`DistributedDataParallel` 按此理切分 batch(第 13 章计算性能详讲)。真实通信开销使加速低于理想线性。

---

## 十一、第 5 章总结 & 下一章

第 5 章「深度学习计算」6 节打通了"模型引擎":
1. [层和块](./01-model-construction.md):`nn.Module` + `_modules`/`_parameters` 注册表
2. [参数管理](./02-parameters.md):`Parameter` 对象、初始化、共享(附权重形状 (out,in) 约定)
3. [延后初始化](./03-deferred-init.md):PyTorch 动态图不需要,LazyLinear 是对应物
4. [自定义层](./04-custom-layer.md):`nn.Parameter` 手动注册(01+02 合体)
5. [读写](./05-read-write.md):`state_dict` 存参数(不存架构)、weights_only 安全默认
6. [GPU](./06-use-gpu.md):设备抽象、`net.to()` 遍历注册表搬参、传输瓶颈

**一条主线**:注册表(`_modules`/`_parameters`)贯穿全章——`parameters()`、`state_dict()`、`.to(device)`、初始化的 `apply()` 全靠它递归遍历。

下一章 **第 6 章 卷积神经网络**:从 MLP 转向处理图像的 CNN,引出卷积层、填充/步幅、池化、LeNet。计算量上来,GPU(本节学的)开始真正发力。
