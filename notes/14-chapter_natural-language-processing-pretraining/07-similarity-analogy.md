# 词嵌入的相似度与类比考试:`07-similarity-analogy.ipynb`

> 对应 notebook:`pytorch/14-chapter_natural-language-processing-pretraining/07-similarity-analogy.ipynb`
> 核心一句话:训练侧(§14.2–14.6)产出向量,本节是统一的"验收考场"——余弦近邻考相似度,向量偏移 a−b+c 考类比;GloVe 6B 预训练词向量 40 万词在本机全部复现教材结果。

---

## 一、TokenEmbedding:把词向量文件变成可查询对象

- vec.txt 每行 = `token v_1 ... v_50`;首行是词数。加载后 = 词表(40 万词 + `<unk>` → **400,001**)+ 嵌入矩阵 `idx_to_vec`(400001×50),`__getitem__` 单词给 (50,)、给词表给 (n,50)。
- **本节踩的雷(第十二批补丁的由来)**:中文 Windows 的裸 `open()` 默认 GBK 编码,而 vec.txt 是 UTF-8 且含非 ASCII 词元 → `UnicodeDecodeError: 'gbk' codec can't decode byte 0x93`。修复 = 补 `encoding='utf-8'`;同一颗雷在 d2l 包的 `_read_wiki`(§14.9)和 `_read_snli`(第 15 章)还埋着两份,第十二批补丁三处一起修,已固化进 `pytorch/d2l_patch.py`。

## 二、语义相似度:全表余弦 + topk

$$\cos(\mathbf{u},\mathbf{v}) = \frac{\mathbf{u}^\top \mathbf{v}}{\|\mathbf{u}\|\,\|\mathbf{v}\|}$$

- **为什么不直接用内积**:向量的"长度"大致编码了词频/常用度,内积会被长度污染;除以两个范数后只比**方向**——语义方向近才算近。
- knn 实现一行心法:`torch.mv(W, x) / (W.norm(dim=1) * x.norm())` 一次算出全表 40 万个余弦,`topk(k+1)` 取前 k+1 个再**丢掉第一名(查询词自己,余弦恒为 1)**。
- 本机实测(与教材逐字一致):

| 查询词 | 近邻(cos) |
|---|---|
| chip | chips 0.856 / intel 0.749 / electronics 0.749 |
| baby | babies 0.839 / boy 0.800 / girl 0.792 |
| beautiful | lovely 0.921 / gorgeous 0.893 / wonderful 0.830 |

- **一个值得琢磨的现象**:chip 的第一名是 chips(词形变体)而不是 intel(语义搭档)。词形变体共享几乎全部上下文,余弦天然高——相似度考的是**共现几何**,不是人理解的"语义对应"。§14.6 的子词嵌入正是冲这个问题去的。

## 三、词类比:嵌入空间里的"平移方向"

$$\mathbf{v}_b - \mathbf{v}_a + \mathbf{v}_c \approx \mathbf{v}_d$$

- 直觉:man→woman 的差向量近似捕捉"性别方向",beijing→china 捕捉"首都→国家"方向;这些**关系方向在嵌入空间里接近常向量**,所以加到 son 上就落到 daughter。
- 代码两步:拼出预测向量 → **归一化** → 复用同一个 knn。归一化别漏:类比拼出来的向量长度没有意义,不归一化会被长度噪声带偏。
- 本机四组全部复现:man:woman::son→**daughter**;beijing:china::tokyo→**japan**;big:bigger::small→**biggest**;do:did::go→**went**(最后这组是"时态方向",词形完全无共享也能对上——说明捕捉的是共现统计里的语法角色,不是拼写)。

## 四、本机补测(临时格,跑完已删):knn 提速三招

教材 knn 每次查询都**现算全表范数** `W.norm(dim=1)`(40 万×50 全表扫一遍)——这是最大浪费。2000 次随机查询,RTX 4070 Ti SUPER:

| 方案 | 耗时 | 吞吐 | 加速比 |
|---|---|---|---|
| ① 原版(每查询重算范数) | 0.72s | 2,766 q/s | 1× |
| ② 范数只算一次 | 0.30s | 6,689 q/s | **2.4×** |
| ③ 预归一化矩阵 + 批量 matmul | 0.14s | 14,681 q/s | **5.3×** |

③ 把范数吸收进矩阵(一次性 `W/‖W‖`),n 个查询堆成 (n,50) 矩阵,一次 `@` 出 (n,400001),连 topk 都整批做。正确性抽验:批量版的近邻与教材逐字一致(beautiful→lovely 0.921/gorgeous 0.893;chip→chips 0.856/intel 0.749)。

## 五、练习题答案

1. **`TokenEmbedding('wiki.en')` 测 fastText**:wiki.en 是 fastText 在全维基上预训练的 2.5M 词 × 300d,下载 GB 级——按账本"超大下载先跳过"政策待补(记录在 RUN-PROGRESS.md)。定性预期:①300d + 全维基语料,相似度/类比精度普遍高于 6B.50d(50d 是 GloVe 最小的维度,容量最先见顶);②fastText 有子词向量,对**词形变体和 OOV**更稳——§14.6 的理论预测,值得真机验证。
2. **大词表怎么加速找近邻**:本机补测的三招是"精确检索"内的优化(预计算范数、批量化、上 GPU);词表到千万级还要换武器——**近似最近邻索引**(Faiss 的 IVF/HNSW:先聚类/建图粗筛再精算,牺牲一点召回换几个数量级提速)、**降维**(PCA/乘积量化压存储与计算)、**半精度**(fp16 存矩阵,GPU 吞吐翻倍)。topk 本身也可换成"维护最大堆 + 早停"。算法层·精确的经典起点是 **KD 树**(低维主场,一次比较排除一整块区域)——推导、逐步可视化与 10 万点实测见知识补充 [12-kdtree-supplement.md](12-kdtree-supplement.md)。

## 六、承上启下

静态词向量线就此收官:训练(word2vec/GloVe/子词)→ 评估(相似度/类比)。它有两个天花板:**一词一向量无法处理多义**(bank = 银行/河岸同向量),**不看上下文**("苹果手机"和"苹果好吃"里的苹果拿到同一个向量)。§14.8 起,BERT 用"双向 + 上下文"把词向量升级成**每个出现位置一个向量**——预训练也从"无监督嵌入"换挡到"带掩码的自监督Transformer"。
