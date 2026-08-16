# 情感分析与数据集:IMDb 管线打地基:`01-sentiment-analysis-and-dataset.ipynb`

> 对应 notebook:`pytorch/15-chapter_natural-language-processing-applications/01-sentiment-analysis-and-dataset.ipynb`
> 核心一句话:情感分析 = 变长文本 → 固定类别(积极/消极)的分类任务;本节把 IMDb 的 5 万条影评做成"词元→词表→定长 500 的批量迭代器",纯数据工程,模型留给 §15.2/§15.3。

---

## 一、管线五步(每步的形状)

```
aclImdb/{train,test}/{pos,neg}/*.txt     25000+25000 条,类别均衡
  → read_imdb: 'rb'读+decode('utf-8')     data: str 列表, labels: 0/1
  → d2l.tokenize(token='word')            词列表(空格分,标点粘在词里)
  → d2l.Vocab(min_freq=5)                 词表 49,347(本机实测)
  → truncate_pad(num_steps=500)           (25000, 500) int64
  → d2l.load_array(batch 64)              391 批/轮
```

**读文件的安全姿势**:`open(..., 'rb') + f.read().decode('utf-8')`——二进制读再显式解码,绕开中文 Windows 文本模式默认 GBK 的雷(第十二批补丁修的 `vec.txt/wiki.tokens/snli` 就是裸文本模式的坑;IMDb 影评里非 ASCII 字符遍地,裸 open 必炸)。

**两个不显眼的细节**:①`os.listdir` 的顺序因文件系统而异——教材样例打印 Zentropa 开头,本机是 Bromwell High,数据相同顺序不同,对训练无影响(DataLoader 会 shuffle);②`load_data_imdb` 每次调用都重新读盘+分词(train+test 共 5 万条,约 1-2 分钟),§15.2/§15.3 各调一次,重跑 notebook 时这一步是主要等待。

## 二、本机实测:三个旋钮的数字(补测,临时格已删)

| 统计 | 数值 | 说明 |
|---|---|---|
| 评论词元数 | 均值 **233.8** / 中位数 **174** / 最长 2,470 | 长尾分布,直方图右偏 |
| 截断到 500 | 超长 **2,018 条(8.1%)** | num_steps=500 只切 8% 评论的尾巴 |
| 截断到 200 | 超长 10,352 条(41.4%) | 砍到 200 代价陡增 |
| min_freq=5 | 词表 **49,347** | 当前设置(49,345 词 + `<unk>` + `<pad>`) |
| min_freq=20 / 50 | 16,668 / 7,908 | 词表对 min_freq 极敏感(6× 缩水) |
| 词表覆盖率 | **94.40%** 词元实例 | 剩 5.6% 变 `<unk>`(拼写错误/人名/数字为主) |

读法:中位数 174 < 500,说明 500 对大多数评论是"填充多、截断少";损失集中在 8.1% 的长评论尾巴——**num_steps 是"信息保留 vs 计算量"的旋钮**,500 vs 200 是 2.5 倍计算量差 33 个百分点信息差的交易。

## 三、练习题答案

1. **哪些超参数能加速训练**(按杠杆大小排,用上表数字):
   - `num_steps` 500→200:计算量直接 2.5×↓(序列是 RNN/CNN 计算量的第一乘数),代价 41.4% 评论被截——但情感往往在前半句就表态,实验上掉点通常不大,值得在 §15.2/§15.3 试;
   - `min_freq` 5→50:词表 49,347→7,908,嵌入矩阵(及若有的输出层)缩小 6×,GPU 内存带宽压力骤减;覆盖率损失比想象小(高频词承担了绝大多数词元实例);
   - `batch_size` 64→256:此数据集全在内存、张量形状规整,GPU 并行度还有余量;
   - 预训练嵌入初始化(§15.2 的 GloVe)不算超参,但同理属于"省训练步数"的手段;
   - `num_workers`(d2l.load_array 底层 DataLoader):本机全内存张量数据集,收益有限还带 Windows 多进程风险,不动它。
2. **实现 Amazon reviews 加载器**:结构与 `read_imdb` 完全同构,只换"从目录读 txt"为"从 JSON 行读字段"——
   ```python
   def read_amazon(file_path, score_pos=(4,5), score_neg=(1,2)):
       """snap Web-Amazon 数据集:每行一条 JSON,取 review/text 与 review/score。
       4-5 星→1,1-2 星→0,3 星(中性)丢弃。其余管线(tokenize/Vocab/truncate_pad/
       load_array)与 load_data_imdb 完全一致,直接复用。"""
       import json
       data, labels = [], []
       with open(file_path, 'rb') as f:          # 同款二进制读,防 GBK
           for line in f:
               obj = json.loads(line.decode('utf-8'))
               s = float(obj['review/score'])
               if s in score_pos: y = 1
               elif s in score_neg: y = 0
               else: continue                    # 中性评论不进二分类
               data.append(obj['review/text'].replace(chr(10), ' '))
               labels.append(y)
       return data, labels
   ```
   未实测:该数据集约 3,400 万条评论(数 GB),snap.stanford.edu 的老链接也不再是当年的发布形态;真要用今天会走 HF `amazon_polarity`(已按 3/1 分好正负),管线一样。

## 四、环境记录

- IMDb 下载:Stanford 源(ai.stanford.edu)**仍然活着**(2026-08 实测 200/84MB);本机经代理预下载 `pytorch/data/aclImdb_v1.tar.gz`,sha1 `01ada507…e0903` 与教材注册值一致 → 内核缓存命中、全程不碰网络。
- 无新补丁;`load_array` 走的是张量数据集,沿用既有配置无死锁。

## 五、承上启下

批量形状 (64, 500) 已就绪。§15.2 用双向 LSTM 把它编码成句向量(顺便对照 GloVe 初始化 vs 从零训练),§15.3 换 textCNN 看一维卷积怎么做"n-gram 特征选择"。
