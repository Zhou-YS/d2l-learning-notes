# 参数管理:`parameters.ipynb`

> 对应 notebook:`pytorch/05-chapter_deep-learning-computation/02-parameters.ipynb`
> 本文是**框架笔记**。教材的访问/初始化/共享代码不再照抄,逐行注释已写进 **15 个 code cell**;这里讲"为什么这么设计、易错点、练习题真跑答案"。承接 [01 层和块](./01-model-construction.md)的 `_parameters`/`_modules` 注册表概念。

---

## 一、定位:从"块怎么搭"到"参数怎么管"

01 节解决了"块怎么拼"。这节解决三件事:
1. **访问**参数(调试、可视化、诊断)
2. **初始化**参数(呼应 [04-08 数值稳定性与初始化](../04-chapter_multilayer-perceptrons/08-numerical-stability-and-init.md))
3. **共享/绑定**参数(多层复用同一组权重)

底座还是 01 节那张注册表:`net.state_dict()` / `net.parameters()` 都是在递归遍历 `_modules`/`_parameters`。

---

## 二、访问参数:为什么有 `Parameter` 这个对象(核心)

参数不是普通 tensor,而是 **`nn.Parameter`**(tensor 的子类),自带两样东西:
- `requires_grad=True`(默认要算梯度),
- 赋值给 `nn.Module` 时自动进 `_parameters` 注册表 → 被优化器发现。

所以 `net[2].bias` 取到的是 `Parameter` 对象(值 + 梯度 + requires_grad 三合一),要拿纯数值得 `.data`:

| 表达式 | 类型 | 含义 |
|---|---|---|
| `net[2].bias` | `nn.Parameter` | 三合一对象 |
| `net[2].bias.data` | `tensor` | 纯数值(改参数动这个) |
| `net[2].bias.grad` | `tensor` 或 `None` | 梯度 |

**三套等价的访问姿势**:
- `net[2].state_dict()` → 该层 `{weight, bias}` 的 OrderedDict
- `net.state_dict()['2.bias']` → 全局名字键(名字 = 层索引.参数名)
- `net.named_parameters()` → 递归枚举 `(name, Parameter)`,名字如 `0.weight`、`2.bias`(**跳过无参层 ReLU,所以没有 1**)。

嵌套块的名字是路径式:`rgnet[0][1][0]` 对应 `'block 1.0.weight'`,既能用路径名访问,也能像嵌套 list 一样逐层索引。

### 权重形状:`(out, in)` —— 最容易搞反的点

`nn.Linear(in_features, out_features)` 的参数:
- `weight.shape = (out_features, in_features)` —— **输出在前、输入在后**
- `bias.shape = (out_features,)`

前向是 **`y = x @ W.T + b`**(框架对权重转置),不是 `x @ W`。例:`nn.Linear(4,8)` 的 `weight.shape = (8,4)`——本节 cell 输出的 `('0.weight', torch.Size([8, 4]))` 即此(8 输出、4 输入)。

**为什么是 (out, in)**:权重按"每个输出神经元一行"存储,那行是该神经元对所有输入的权重(LAPACK/BLAS 约定,初始化按行算方差也方便)。

**跨框架对照(搞反重灾区)**:

| 框架 | 权重形状 | 前向 |
|---|---|---|
| PyTorch `nn.Linear` | (out, in) | `x @ W.T + b` |
| Keras `Dense` | (in, out) | `x @ kernel + b` |

两边正好相反,从 TF 过来最易搞反。

**串联咬合**:`Linear(20,256) → Linear(256,10)`,后层 in = 前层 out = 256。state_dict 里 `0.weight (256,20)`、`2.weight (10,256)`,数字咬合的就是这俩。

**其他层同约定(输出维度在前)**:
- `Conv2d(in_ch, out_ch, k)`:`weight (out_ch, in_ch, kH, kW)`
- `Embedding(num, dim)`:`weight (num, dim)`
- `BatchNorm2d(n)`:`weight/bias (n,)`(逐通道标量)

**口诀**:`nn.Xxx(in, out)` 的权重 → **(out, in),输出在前**。手动 `nn.Parameter` 时别写 (in, out),否则和 `nn.Linear` 混用形状就乱。

---

## 三、梯度初始是 `None`,不是 0(易错)

没调 `backward()` 前,`net[2].weight.grad is None`(实测 True)。**不是零张量**。`backward()` 后才被填充。误以为初始 0 会写出 `grad += x` 这种 bug(首次 None + tensor 报错,或语义错)。

> 顺带:`state_dict()` **只存参数值,不存梯度**——梯度是训练运行时状态,不持久化(这是第 5 节读写要留意的)。

---

## 四、初始化:`net.apply(fn)` + `nn.init.xxxxx_`

套路:
```python
def init(m):
    if type(m) == nn.Linear:           # 只初始化全连接层
        nn.init.normal_(m.weight, 0, 0.01)
        nn.init.zeros_(m.bias)
net.apply(init)                        # apply 递归套用到每个子模块
```

四个要点:
1. **`apply(fn)` 递归**:把 `fn` 套到 net 及所有子模块;`fn` 收一个 module,靠 `type(m)` 筛选。也可对单层 `net[0].apply(fn)`。
2. **下划线 = in-place**:`normal_`/`zeros_`/`constant_`/`xavier_uniform_` 尾巴的 `_` 表示**直接改原张量、不返回新值**(PyTorch in-place 约定)。
3. **自定义初始化**用 mask 技巧:`uniform_(-10,10)` 后 `weight.data *= weight.data.abs()>=5`,把 |w|<5 清零,实现"稀疏 + 大权重"分布。
4. **直接改值要动 `.data`**:`net[0].weight.data += 1` 可以;直接 `net[0].weight += 1` 会报错(autograd 追踪的张量禁 in-place)。

**Xavier vs Kaiming**(选哪个看激活函数,详见 [04-08](../04-chapter_multilayer-perceptrons/08-numerical-stability-and-init.md)):
- Xavier(`xavier_`):配合 tanh/sigmoid(饱和激活,期望输入输出方差一致)。
- Kaiming/He(`kaiming_`):配合 ReLU(半边置零,方差减半,需补偿)。
- 本节演示用 Xavier,但 ReLU 网络实际更该用 Kaiming。

---

## 五、参数绑定(共享):同一对象 → 梯度累加(最反直觉)

```python
shared = nn.Linear(8, 8)
net = nn.Sequential(..., shared, nn.ReLU(), shared, ...)   # shared 用了两次
```

`shared` 是**同一个对象**被放进两个位置 → `net[2] is net[4]` 为 True、`net[2].weight is net[4].weight` 为 True(同一张量)。改一处另一处立刻变。

**梯度累加**(本节最该懂的 why):反向传播时,这份共享权重在**两条前向路径**上都被用到,autograd 对它求导会把两条路径的梯度**相加**填进同一个 `.grad`。

---

## 六、注意点(易错清单)

1. **改参数动 `.data`,别动 Parameter 本身**(autograd 禁 in-place)。
2. **梯度初始 `None` 不是 0**——别假设它是零张量。
3. **`apply` 递归 + `type(m)` 筛选**——漏筛会把不该初始化的层也改了。
4. **`init.xxx_` 下划线 = in-place**,忘写下划线(如 `nn.init.normal`)会拿到未导出的函数或语义错。
5. **共享参数 = 同一对象**,不是"值相等的两份";改一个另一个变、梯度累加。
6. **`state_dict` 不含梯度**,只含参数值(和 buffer)。

---

## 七、练习题答案(2026-08-12 PyCharm MCP 真跑)

### 练习 1:访问 FancyMLP 各层参数
PyTorch 版 01 节**没有** `FancyMLP`(那是早期版本/其他框架的类)。改用本节的嵌套块 `rgnet` 演示,访问深层参数:
```python
rgnet[0][1][0].bias.data          # 像嵌套 list 逐层索引
rgnet.state_dict()['0.block 1.0.bias']   # 或用全局路径名
```
两种姿势等价(见 cell 939ba4d3)。

### 练习 2:nn.init 的初始化方法
常见清单:`normal_` / `uniform_` / `constant_` / `zeros_` / `ones_` / `eye_` / `xavier_uniform_` / `xavier_normal_` / `kaiming_uniform_` / `kaiming_normal_` / `orthogonal_` / `sparse_`。选型核心是**激活函数**:饱和激活(tanh/sigmoid)用 Xavier,ReLU 系用 Kaiming。

### 练习 3:含共享层的 MLP,观察参数与梯度
**真跑对照实验**(共享版 vs 两个权重相同的独立层):
- 共享版 `shared.weight.grad` 范数 = **0.19398**
- 独立版 A.grad = 0.24753、B.grad = 0.18451
- **A + B = 0.19398**,`allclose(共享.grad, A.grad+B.grad) = True` ✓

严格证明:**共享参数的梯度 = 两条路径梯度之和**。注意 A+B 范数(0.194)反而比 A 单独(0.248)小——梯度是**向量相加、方向会抵消**,不是范数相加。训练中你会看到共享层 `.grad` 比独立层跳得更"中和"。

### 练习 4:为什么共享参数是个好主意?
- **省参数/省内存**:一份权重顶两份,模型更小。
- **表达对称结构**:Siamese 网络两个对称分支共享权重;CNN 卷积核在整张图上共享(平移等变);词嵌入与输出分类头 tying(如语言模型,参数量骤降)。
- **正则化**:等价约束降低了自由度,类似权重衰减,减少过拟合。
- **迁移/多任务**:同一组特征提取器服务多个任务头。
- 代价:表达力下降(强制对称),模型容量变小,并非总是更好。

---

## 八、下一步:第 3 节「延后初始化」

PyTorch 版这节([03-deferred-init.md](./03-deferred-init.md),待写)内容很少——因为 PyTorch 是**动态图**,层在 `__init__` 时就根据 `in_features` 立即建好参数,不需要"延后"。教材讲的主要是 MXNet 静态图的机制。我们会简短对照"动态图为什么不需要延后初始化",然后重点进第 4 节自定义层。
