# 数据预处理(pandas):`pandas.ipynb`

> 对应 notebook:`pytorch/02-chapter_preliminaries/02-pandas.ipynb`
> 本文是**框架笔记**,不复述 notebook 已有的代码与解释,只讲"为什么、踩坑点、体系位置"。

---

## 一、这一节在体系中的位置

前面几节(张量、线性代数、autograd、概率)给的是**抽象工具**。但模型要"吃"的是**真实世界的数据**——它们从不长成规整的 `torch.randn(1000, 2)`,而是散落在 CSV / JSON / 数据库 / 日志里,带缺失、带噪声、类型混杂。

这一节就是接上**数据这一要素的来源**:

> **原始文件 → `pandas` 预处理 → 干净张量 → 喂给模型**

整条流水线里,pandas 段负责把"脏数据"变成"能进 `torch.tensor` 的二维数值表"。一旦变成长成这样的张量,**前面学过的所有张量运算就直接可用**——这就是为什么 notebook 最后一行 `torch.tensor(inputs.to_numpy())` 收得这么干脆。

它本身**不是深度学习**,但每次真实训练前都要走一遍。后面 `linear-regression-scratch` / `softmax` / 图像章节里,你会反复看到这条"CSV → DataFrame → 张量"或类似的"(图)→ 张量"管线。

---

## 二、为什么要分清两个"缺失处理"思路

notebook 只提了**插值法**(用均值补),但并列提到**删除法**(整行/整列丢掉)。

| 思路 | 做法 | 何时用 | 代价 |
|---|---|---|---|
| **插值法** | 用均值/中位数/众数/插值模型填进去 | 缺得不多、想保住样本量 | 引入"猜出来的"数据,可能扭曲分布 |
| **删除法** | `dropna` 整行丢,或丢缺得最狠的整列 | 某列缺得太狠(比如缺一半)无法插值 | 丢样本、丢特征 |

**关键认知**:选哪种**没有标准答案**,取决于"缺失是不是随机(MCAR/MAR/MNAR)"和"该列有多重要"。练习 1 让你删缺失最多的列,就是在练这种判断。

---

## 三、踩坑点(本节真正的价值)

### ① `iloc` vs `loc` —— 新手最容易混

notebook 用 `data.iloc[:, 0:2]` 切前两列,但没解释。区别是:

| 索引器 | 按什么 | 切片 |
|---|---|---|
| `iloc` | **位置**(第几行/列,从 0 数) | **左闭右开** `0:2` = 第 0、1 列 |
| `loc` | **标签**(行索引名/列名) | **左闭右闭** `0:2` = 含两端 |

**经典坑**:当 DataFrame 的行索引恰好是 `0,1,2,...` 这种数字时,`df.loc[0:2]` 含 3 行而 `df.iloc[0:2]` 只含 2 行——**结果不一样**,看代码时务必先确认用的是哪个。

### ② `mean(numeric_only=True)` 不是可有可无的修饰

notebook 写的是 `inputs.mean(numeric_only=True)`。**为什么必须加?**

DataFrame 里如果同时有数值列和字符串列(object/str),直接 `.mean()` 在 **pandas 2.0+ 会直接 `TypeError`**(本机 pandas 3.0.5 实测:`Cannot perform reduction 'mean' with string dtype`)。`numeric_only=True` 告诉它"只对数值列算"。d2l 的这个小参数,本质是在**挡掉"混合 dtype"这个类型地雷**。

### ③ `get_dummies` 后的列是 `bool`,不是数值

这是 notebook **没强调但极要命**的一点:`pd.get_dummies(...)` 默认产出的是**布尔型**列(`True/False`),不是 `0.0/1.0`。

- `torch.tensor()` 不能直接吃布尔 numpy 数组——会报错或行为异常。
- notebook 用 `inputs.to_numpy(dtype=float)` **把 bool 一起强转成 float**,这一步是关键,别略过。
- 实测:`to_numpy(dtype='float32')` 能把 `[True, False]` 干净转成 `[1.0, 0.0]`,所以一句搞定。

### ④ `dummy_na=True` —— 缺失也是一种"信息"

`get_dummies(dummy_na=True)` 会把"缺失"单独当作一个类别,生成 `Alley_nan` 这一列。如果传 `dummy_na=False`(默认),缺失样本在所有 one-hot 列里**全是 0**——这等于**告诉模型:这家伙哪个类别都不是**。多数情况下你会想保留缺失信号,所以**默认传 `True`** 更安全。

### ⑤ pandas 3.0 新坑:字符串不再是 `object`

在 pandas 3.0+(本机环境),字符串列的 dtype 从 `object` 变成了独立的 `str`。`select_dtypes(include='object')` 想挑出类别列时,**会对 `str` 列报 deprecation 警告**,提示你显式写 `include='str'`。为兼容两个版本,写 `include=['object','str']`,或干脆不靠 dtype 判断、直接按业务指定列名。

### ⑥ `idxmax()` 并列时**返回第一个**,不是随机

做练习 1 "删缺失最多的列"时,如果两列并列缺最多,`isna().sum().idxmax()` **只会返回靠前的那一列**——可能误删类别列(而非你本想删的数值列)。**别假设它是随机的**;若不确定,先用 `na_counts == na_counts.max()` 看看有几个并列。

### ⑦ 张量 dtype 是 `float64`,不是 `float32`

notebook 转出来的张量是 `torch.float64`(因为 numpy 默认浮点是 `float64`)。后续训练**默认用 `float32`**(显存/速度差一倍),所以工程上要么 `to_numpy(dtype='float32')`,要么 `tensor.float()` 转一下。这是 notebook 没提、但你写 scratch 训练时一定会撞上的细节。

---

## 四、数据流水线的"最小可复用模板"

把 notebook 的步骤抽象成一张可复用清单(不写代码,只列动作):

1. **读**:`pd.read_csv`(或 `read_json` / SQL)
2. **分**:`X = 特征列`,`y = 标签列`(用 `iloc`/`drop` 分开)
3. **删**:若某列缺得太狠 → `drop` 整列;`dropna` 删缺失样本(酌情)
4. **补**:数值列用均值/中位数 `fillna`
5. **编**:类别列用 `get_dummies(dummy_na=True)`(或 `OrdinalEncoder` 做有序编码)
6. **转**:`df.to_numpy(dtype='float32')` → `torch.tensor`

后面真实项目里,这 6 步会扩展(标准化、特征工程、 train/val 划分),但骨架就是这个。

---

## 五、练习题答案

练习题要求:**创建一个包含更多行和列的原始数据集**,然后 ① 删除缺失值最多的列 ② 转为张量。

### 数据集(本机已生成到 `../data/house_big.csv`)

扩展为 6 行 5 列,新增 `Area`(面积,数值)、`Year`(年份,数值),`Alley` 增加更多有效值以体现 one-hot:

```
NumRooms,Alley,Price,Area,Year
NA,     Pave,127500,120, 2005
2,      Pave,106000,NA,  2010
4,      NA, 178100,200, NA
NA,     Pave,140000,NA,  NA
3,      Pave,165000,160, 2018
5,      Pave,220000,NA,  2020
```

各列缺失统计:`NumRooms=2, Alley=1, Price=0, Area=3, Year=2`。

### 练习 1:删除缺失值最多的列

```python
import pandas as pd

data = pd.read_csv('../data/house_big.csv')
na_counts = data.isna().sum()          # 每列 NaN 个数
worst_col = na_counts.idxmax()         # 缺得最多的列名 → 'Area'(缺3个)
data_dropped = data.drop(columns=[worst_col])
```

**结论**:缺失最多的是 `Area`(3 个),删除后剩 `NumRooms, Alley, Price, Year` 四列。

**踩坑提醒**(见踩坑点⑥):若设计数据时让 `Alley` 和 `Area` 并列缺最多,`idxmax()` 会删掉排在前面的 `Alley`(类别列),后续就没类别列可 one-hot 了——这不是 bug,是 `idxmax` 的确定性行为。

### 练习 2:预处理并转换为张量

```python
import torch

# 拆分特征/标签
outputs = data_dropped['Price']
inputs  = data_dropped.drop(columns=['Price'])

# 数值列均值填补(必须 numeric_only=True,否则 pandas 3.x 报 TypeError)
inputs = inputs.fillna(inputs.mean(numeric_only=True))

# 类别列 one-hot(dummy_na=True 把缺失当一类)
inputs = pd.get_dummies(inputs, dummy_na=True)   # 自动对 object/str 列编码

# 转 float32 张量(bool 列靠 to_numpy(dtype=...) 一并强转)
X = torch.tensor(inputs.to_numpy(dtype='float32'))
y = torch.tensor(outputs.to_numpy(dtype='float32'))
```

实跑结果(`pandas 3.0.5` / `torch 2.13.0+cu126`):

```
填补均值后:
   NumRooms Alley     Year
0       3.5  Pave  2005.00
1       2.0  Pave  2010.00
2       4.0   NaN  2013.25
3       3.5  Pave  2013.25
4       3.0  Pave  2018.00
5       5.0  Pave  2020.00

one-hot 后:
   NumRooms     Year  Alley_Pave  Alley_nan
0       3.5  2005.00        True      False
1       2.0  2010.00        True      False
2       4.0  2013.25       False       True
3       3.5  2013.25        True      False
4       3.0  2018.00        True      False
5       5.0  2020.00        True      False

张量 X:
 tensor([[3.5000e+00, 2.0050e+03, 1.0000e+00, 0.0000e+00],
         [2.0000e+00, 2.0100e+03, 1.0000e+00, 0.0000e+00],
         [4.0000e+00, 2.0132e+03, 0.0000e+00, 1.0000e+00],
         [3.5000e+00, 2.0132e+03, 1.0000e+00, 0.0000e+00],
         [3.0000e+00, 2.0180e+03, 1.0000e+00, 0.0000e+00],
         [5.0000e+00, 2.0200e+03, 1.0000e+00, 0.0000e+00]])
张量 y:
 tensor([127500., 106000., 178100., 140000., 165000., 220000.])
X.dtype=torch.float32  y.dtype=torch.float32
```

注意 one-hot 后的 `Alley_Pave/Alley_nan` 列原本是 `bool`,靠 `to_numpy(dtype='float32')` 一并转成了 `1.0/0.0`,这才合法进张量(踩坑点③)。

---

## 六、下一步

数据进张量了。但真实数据集常含**多个类别**(不止"巷子类型"一个),且样本数往往上万——下一节起,我们会用更系统的方式批量处理(标准化、批量化),并在 `linear-regression-scratch` 里第一次让这套数据真正"跑起来"训练。
