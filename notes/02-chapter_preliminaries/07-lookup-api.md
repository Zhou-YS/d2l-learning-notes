# 查阅文档(自学能力):`lookup-api.ipynb`

> 对应 notebook:`pytorch/02-chapter_preliminaries/07-lookup-api.ipynb`
> 本文是**工具笔记**,不复述 notebook 里 `dir`/`help` 的输出,只讲"为什么需要这套能力、查东西的可复用套路、踩坑点"。

---

## 一、这一节在整本书里的位置

预备知识这一章前 6 节在塞给你一堆**工具**(张量、线性代数、微积分、autograd、概率)。这一节是收尾,它**不教新知识,只教一件事:遇到不认识的函数/类怎么办**。

定位上它不是"理论",而是**自学能力**。d2l 全书会用到几百个 PyTorch / `d2l` 库的 API,书上只会解释其中一小部分。剩下绝大部分要你自己查。所以这一节的价值不在内容本身(notebook 只有两三格),而在**养成"先查再问"的反射动作**。

后面所有章节(从线性回归到 Transformer)遇到任何不懂的 API,都走这一节的套路。

---

## 二、查 API 的可复用套路(从快到深)

记一个**逐级升级**的流程,先快后深,够用就停:

| 层级 | 工具 | 看什么 | 何时用 |
|---|---|---|---|
| 1 | **Tab 补全** / `dir(module)` | 这个模块下有哪些名字 | 完全不知道有什么可用 |
| 2 | **`help(func)`** / IPython `func?` | 函数签名 + docstring | 知道名字,不知道参数 |
| 3 | **`func??`** | 函数的**源代码** | docstring 不清楚,想看实现 |
| 4 | **官方文档网站** | 完整说明 + 示例 + 相关 API 链接 | 要看例子或上下游函数 |
| 5 | **GitHub 源码 / Issue** | 最权威的真相 | 文档不全或疑似 bug |

**关键认知**:`help`/`?` 给的是**docstring**(作者写的);`??` 给的是**源代码**(实际跑的)。两者偶尔不一致——以**源代码**为准。

---

## 三、几个非显然的注意点

### 1. `dir()` 输出怎么读

- 列表是**字母序**,但你要找的不是字母顺序,而是"按意义分组扫一遍"。例如 `dir(torch.distributions)` 一眼能看出"各种概率分布类 + 一些小写函数"。
- **过滤掉双下划线**(`__xxx__`,Python 特殊方法/协议)和**单下划线开头**(`_xxx`,内部实现)。剩下的才是公开 API。这是 notebook 提到、但容易忽视的实战技巧。
- `dir(module)` 看模块有什么;`dir(obj)` 看实例/类有什么方法。两者用途不同。

### 2. IPython 的 `?` / `??` 比 `help` 更顺手

- `func?` ≈ `help(func)`,但在 Jupyter 里**弹出独立面板**,不打断当前输出。
- `func??` 直接跳到**源码**。这是 notebook 没强调、却最实用的——读懂 PyTorch 源码是这个学习路线的隐藏收益。
- **坑**:`??` 只对**纯 Python 实现**有效。PyTorch 很多核心算子(如 `torch.ones`、`torch.add`)是 **C++/CUDA 实现**,`??` 只能看到函数签名或一句 `return _C.xxx`,看不到真正的实现。这种情况要去 PyTorch GitHub 仓库的 `aten/src/ATen/native/` 目录找。

### 3. 官方文档胜过 `help` 的地方

- **跨版本**:`help` 反映的是**当前安装版本**,与你将来读的书/教程版本可能不一致。pytorch.org 可以切版本。
- **示例代码 + 相关 API 链接**:`help` 只有作者写的那点;官网有完整 tutorial 和上下游函数跳转。
- **地址记法**:PyTorch 主入口 `https://pytorch.org/docs/`;`d2l` 库 API 在 `https://d2l.ai/`(随书网站)。

### 4. 不知道名字怎么办

`dir` / `help` 都要求你**已知函数名**。如果连名字都不知道:
- 官网文档站点的**搜索框**(最常用);
- 搜索引擎 + 关键词(如 `pytorch clamp gradient`);
- GitHub 仓库的全文搜索(找在哪些地方被用过)。

---

## 四、学完这一节,带走的反射动作

> 看到 `torch.nn.functional.cross_entropy` 不懂 → `?` 看签名 → 还不懂 → `??` 看实现 → 还不懂 → 官网搜 → 最后才问人/问 AI。

把"查"放在"问"之前。这是整本书学完后唯一能让你持续进步的能力。

---

## 五、练习题答案

### 练习 1:在深度学习框架中查找任何函数或类的文档,尝试在官方网站上找到

**结论**:这条练习就是让你跑一遍上面的"官网查找"流程,没有标准答案。下面给一个完整示范,挑 `torch.nn.functional.one_hot`(one-hot 编码,后面分类任务常用)做一次端到端查找。

**(1) 用 `dir` + `help` 本地探一下**

```python
import torch.nn.functional as F
help(F.one_hot)
```

可看到签名 `one_hot(tensor, num_classes=-1) -> LongTensor`,以及一段说明。

**(2) 上官网精确定位**

- 打开 `https://pytorch.org/docs/stable/index.html`;
- 顶栏搜索框输入 `one_hot`;
- 命中条目通常在 `torch.nn.functional` 模块下,跳过去即得正式文档页,含参数说明 + 可运行示例 + 上下游函数(如 `F.cross_entropy`、`torch.scatter`)的链接。

**(3) 对比版本差异**

PyTorch 不同小版本会新增/废弃 API,官网右上角可切版本(如 stable / 旧 LTS)。你 `pip` 装的具体版本号可用 `torch.__version__` 查到,与官网对齐。

> 一句话总结:**`help`/`dir` 用于"快速看一眼",官网用于"看全貌和例子",`??`/GitHub 用于"看真相"——三件套配合,任何 API 都查得到。**
