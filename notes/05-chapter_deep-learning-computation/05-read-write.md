# 读写文件:`read-write.ipynb`

> 对应 notebook:`pytorch/05-chapter_deep-learning-computation/05-read-write.ipynb`
> 本文是**框架笔记**。教材代码(save/load 张量、state_dict 存取)不再照抄,逐行注释已写进 **8 个 code cell**;这里讲"PyTorch 为什么只存参数不存架构、state_dict 到底存了什么、checkpoint 实战、weights_only 安全默认、练习真跑答案"。承接 [02 参数管理](./02-parameters.md)、[04 自定义层](./04-custom-layer.md)。

---

## 一、核心哲学:存参数,不存架构

这是本节最该记住的设计:**PyTorch 存模型 = 存 `state_dict`(参数字典),不存模型对象本身。**

恢复模型两步走(教材 cell da5e1b3f):
```python
clone = MLP()                                       # ① 用代码重建架构
clone.load_state_dict(torch.load('mlp.params'))     # ② 从磁盘灌参数
```

**为什么不存架构**:模型 `forward` 里可有任意 Python(控制流、动态结构、调用外部库),无法可靠序列化;且**架构(代码)+权重(数据)解耦**更灵活——同一架构换不同权重做对比、迁移学习、跨语言部署(C++ libtorch)都方便。

**唯一例外**:`torch.save(net)` 能用 pickle 存整个对象,但 PyTorch **不推荐**(见七,2.6+ 还默认拦截)。生产里要"架构+参数一起存",用 TorchScript/ONNX(练习3)。

---

## 二、底层就是 pickle:从张量到 state_dict 的铺垫

`torch.save` / `torch.load` 本质是 pickle 序列化,文件就是个字节流(无后缀也行)。教材四个 cell 是逐步铺垫:
1. 单张量 `torch.save(x, 'x-file')`
2. 张量列表 `[x, y]`
3. 字典 `{'x':x, 'y':y}` —— **这正是 state_dict 的结构**(字符串 key → 张量 value)
4. `net.state_dict()` —— 自然延伸:模型参数就是个 `{参数名: 参数张量}` 的大字典

所以"存模型参数"在底层和"存字典"是同一回事,只是 key 是 `'hidden.weight'` 这种参数名,value 是参数的 tensor(不是 Parameter 对象本身)。

---

## 三、state_dict 存了什么 / 没存什么

`net.state_dict()` 返回 `OrderedDict`,内容(以教材 MLP 为例):
```
{'hidden.weight': tensor(...), 'hidden.bias': tensor(...),
 'output.weight': tensor(...), 'output.bias': tensor(...)}
```

| 存了 | 没存 |
|---|---|
| 所有参数(weight/bias)的**值** | **梯度** `.grad`(02 节提过) |
| 所有 buffer(`register_buffer` 注册的常量,如 BN 的 running_mean) | **计算图**(autograd 结构) |
| | **优化器状态**(动量等,见五) |
| | **架构代码**(类定义) |
| | 当前是 train/eval 模式 |

所以 load 出来的模型是"**干净的权重容器**":有权重,无训练历史。这也是为什么断点续训不能只存 state_dict(见五)。

> 呼应 [02 节](./02-parameters.md):Parameter 三合一(值+梯度+requires_grad),但 state_dict 只抽取"值"。load_state_dict 灌进去后,新模型的 Parameter 自动 requires_grad=True(从类定义来),梯度重新从 None 开始。

---

## 四、load_state_dict 的严格性(strict 默认 True)

`load_state_dict(sd)` 默认 **strict=True**:要求传入的 key 和模型**完全匹配**(名字+形状)。多一个、少一个、形状不符,**立即报错**。这是安全设计——防止"静默"装错参数导致诡异结果。

练习 2 的场景(只复用一部分层)就要打破这个严格:
- **法1 `strict=False`**:只加载名字+形状匹配的 key,其余保留原(随机)初始化。真跑:`NewNet` 从 mlp.params 复用 hidden,返回 `missing_keys=['head.weight','head.bias']`(新头没加载),`hidden 权重已复用=True`。
- **法2 手动筛选**:从 sd 里挑 `startswith('hidden.')` 的 key,再 load。更精细,适合跨架构迁移(层名不一致时改名再灌)。

---

## 五、checkpoint 实战:断点续训不只存 state_dict(教材没讲)

教材引言提到"断电不丢训练进度",但只演示了存 state_dict。**真正的训练 checkpoint 要存一整套**才能精确恢复:
```python
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),   # ★ 动量/Adam 的 m,v 状态
    'loss': loss.item(),
    'rng_state': torch.get_rng_state(),               # 随机数状态,保证可复现
}, 'ckpt.pt')
```
恢复:
```python
ckpt = torch.load('ckpt.pt', weights_only=False)     # 含非张量字段,需 weights_only=False
model.load_state_dict(ckpt['model_state_dict'])
optimizer.load_state_dict(ckpt['optimizer_state_dict'])  # 不存的话优化器从零起步,前几步会抖
epoch = ckpt['epoch']
torch.set_rng_state(ckpt['rng_state'])
```

**为什么 optimizer 也要存**:Adam/动量法带有状态(一阶/二阶矩估计),从训练开始累积。只存 model 不存 optimizer,恢复后优化器像"失忆",前几个 step 方向不准。

---

## 六、clone.eval() 为什么(易忽略)

教材加载后调了 `clone.eval()`。它把模块切到推理模式:**Dropout 关闭、BatchNorm 用累积的 running 统计量**而非当前 batch。本节 MLP 没这俩,eval 非必须,但**养成习惯**:加载权重做推理前永远 `.eval()`(训练前 `.train()`)。否则 Dropout 会随机置零你的推理输出。

---

## 七、PyTorch 2.6+ 的 weights_only=True(真跑撞上的安全默认)

验证练习3 时撞上的坑:`torch.save(net)` 存整个对象后,`torch.load('whole_net.pt')` 直接报错:
```
UnpicklingError: Weights only load failed. ... GLOBAL __main__.MLP was not an allowed global
```

**原因**:PyTorch 2.6(2025)把 `torch.load` 的 `weights_only` 默认从 `False` 改成 `True`。pickle 反序列化整个模型对象时需要重建 `MLP` 类——**这等同于执行任意代码**(经典 pickle 反序列化漏洞),所以默认禁止。教材的 `torch.load('mlp.params')` 不报错,是因为 state_dict 只含张量(纯数据),weights_only 安全。

两种解法:
- `torch.load(path, weights_only=False)`:加载任意对象,但**仅信任来源**。
- `torch.serialization.add_safe_globals([MLP])`:把类加白名单。

**这恰恰是"只存 state_dict 不存整个对象"的活证据**——官方用默认值引导你走安全的路。存参数字典永远安全(weights_only=True 能读),存整个模型对象要冒代码执行风险。

---

## 八、注意点(易错清单)

1. **存 state_dict,不存 net**:`torch.save(net.state_dict())` 是正道;`torch.save(net)` 不推荐且默认被 weights_only 拦。
2. **load 前先重建架构**:`load_state_dict` 只灌参数,`class` 定义必须在内存。
3. **strict 默认 True**,跨架构复用层用 `strict=False` 或手动筛选 key(练习2)。
4. **断点续训存全 checkpoint**:model + optimizer + epoch + rng_state(见五)。
5. **推理前 `.eval()`**,训练前 `.train()`(影响 Dropout/BN)。
6. **跨设备 load**:`torch.load(..., map_location='cpu')` 把 GPU 存的权重映射到 CPU(06 节会用)。
7. **weights_only 默认 True**(2.6+):加载含非张量对象的文件要显式 `weights_only=False` 并信任来源。

---

## 九、练习题答案(2026-08-13 PyCharm MCP 真跑)

### 练习 1:存模型参数(不部署)还有什么实际好处?
- **断点续训**:训练崩溃/中断后从最近 checkpoint 恢复,不丢几天算力。
- **实验管理**:存不同轮次/超参的权重快照,对比、回滚、选最优(epoch selection)。
- **迁移学习/微调**:加载预训练权重做下游任务(CV/NLP 常态)。
- **分享权重不分享代码**:只发 `.pth`,对方用自己的代码搭架构(参数兼容即可)。
- **跨语言推理**:Python 训练 → C++ libtorch / ONNX Runtime 部署。
- **复现实验**:配合 rng_state、代码版本,精确复现某次结果。

### 练习 2:只复用网络的前两层
真跑两种姿势(基准:`MLP` 有 hidden+output,`NewNet` 只要 hidden + 新 head):
- **法1 `strict=False`**:`load_state_dict(torch.load('mlp.params'), strict=False)`,自动只加载匹配的 hidden,返回 `missing_keys=['head.weight','head.bias']`(新头保留随机初始化),`hidden 权重已复用=True`。
- **法2 手动筛选**:`{k:v for k,v in sd.items() if k.startswith('hidden.')}`,筛出 `['hidden.weight','hidden.bias']`,再 `strict=False` 灌入。适合层名不一致时改名。

### 练习 3:如何同时保存架构和参数?限制?
真跑三种方式:

| 方式 | 含架构? | load 需类定义? | 限制 |
|---|---|---|---|
| `torch.save(net.state_dict())`(教材) | 否 | **是**(必须先重建) | 最灵活安全,但架构靠代码 |
| `torch.save(net)` 整个对象 | 是(pickle 类引用) | 否 | **不安全**;2.6+ 默认 weights_only 拦截,需显式 `weights_only=False` 且信任来源 |
| `torch.jit.script(net)` TorchScript | 是(编译成计算图) | **否** | 架构须可脚本化;可在 C++ 无 Python 环境运行,部署首选 |

真跑:法A(`weights_only=False`)和法B(TorchScript)存取后 `allclose(load(X), net(X))` 均 **True**。

**限制的本质**:架构含任意 Python 代码,无法"纯数据"序列化。要么靠类定义可导入(state_dict/torch.save(net)),要么把 forward 编译成受限的中间表示(TorchScript/ONNX)。生产部署主流是 **TorchScript / torch.export / ONNX**——架构+参数一体且跨语言。

---

## 十、下一步:第 6 节「GPU」

5 节解决了参数怎么存读。第 6 节([06-use-gpu.md](./06-use-gpu.md),待写)讲怎么把模型和数据**搬到 GPU** 上算——`.to('cuda')`、`tensor.cuda()`、设备间拷贝。它用的还是 01–04 那套注册表(`.to` 遍历 `_parameters`/`_modules` 把所有张量搬设备),只是搬运目标是显存。至此第 5 章收尾。
