# d2l-learning-notes —《动手学深度学习》(PyTorch 版)全流程学习仓库

《动手学深度学习》第二版的**完整学习记录**:第 2~15 章全部 142 本 notebook 逐格中文注释并在 Windows + 单卡 RTX 4070 Ti SUPER 上整本跑通,配套 138 篇学习笔记、12 份章末回顾、全书总结,教材外的 KD 树×kNN 拓展(notebook + 知识补充),以及一个把教材代码在 Windows + 国内网络环境下跑通所需的**19 批兼容补丁**。

> 如果你曾在官方仓库跑教材代码时遇到过"下载卡死 / DataLoader 死锁 / GBK 解码报错 / 类签名对不上",这个仓库就是为你准备的——这些坑在这里全部已修,并附上了每一处的原因分析。

## 一、比直接用官方仓库顺畅在哪

| 常见痛点 | 本仓库的处理 |
|---|---|
| d2l 默认下载端点(`s3-accelerate`)国内无论直连还是代理都挂 | 补丁统一换成普通 S3 端点 `d2l-data.s3.amazonaws.com`,**不开代理即可下载全书数据**(2026-08 对 13 个数据对象逐一验证可达) |
| torchvision CIFAR-10 的多伦多大学源国内极不可靠 | 补丁改用 brainchip 镜像(md5 与官方一致) |
| wikitext-2 官方下载源已死链(d2l 官方至今未修) | 仓库**内置**按官方结构重建的 `pytorch/data/wikitext-2-v1.zip`(sha1 与教材注册值一致),缓存命中零联网 |
| Windows 上全内存数据集 × 多进程 DataLoader = 死锁(PTB / WikiText / SNLI / VOC,全书共 6 处) | 补丁统一 `num_workers=0`,notebook 内亦有标注 |
| 中文 Windows 默认 GBK,读 GloVe / WikiText / SNLI 等 UTF-8 语料直接 `UnicodeDecodeError`(3 处) | 补丁统一补 `encoding='utf-8'` |
| pip 装的 d2l 1.0.3 与第一版式 notebook 接口不兼容(`train_ch3` / 第一版注意力 / BERT 四件套等十余个类与函数) | `d2l_patch.py` 一键补齐全部第一版接口(幂等,重装 d2l 后重跑即可) |
| 官方 `bert.small` 预训练权重与自建模型 state_dict 键名对不上 | FFN 键名按第一版对齐,45 键 + 形状全量对拍通过 |
| SNLI 官方 zip 含 macOS 垃圾条目 `Icon\r`,Windows 解压报 `OSError [Errno 22]` | `download_extract` 改为"已解压跳过",顺带免去重复解压 |
| 教材文字与代码不一致(全书抓到 6 例,含真伤 28% 的 MLM 损失加权错误) | 每例都在笔记中**量化定罪**(重训对比),汇总见 [notes/BOOK-REVIEW.md](notes/BOOK-REVIEW.md) |
| 深度学习环境的 Windows 特有问题排查耗时 | `environment.yml` 是完整环境快照,含全部版本号 |

## 二、快速开始

```bash
git clone https://github.com/Zhou-YS/d2l-learning-notes.git
cd d2l-learning-notes

# 1) 重建环境(Python 3.13 + torch 2.13,约 5 分钟)
conda env create -f environment.yml
conda activate d2l

# 2) 打补丁(关键一步!给 site-packages 里的 d2l 打上 19 批兼容补丁)
python d2l_patch.py

# 3) 在 pytorch/ 目录下启动 notebook(各章 notebook 以 ../data 为数据目录)
cd pytorch && jupyter lab
```

说明:

- **CPU 也能跑完全部 notebook**(教学配置都很小),第 12~15 章会慢一些。要 GPU 的话:

  ```bash
  pip install torch==2.13.0+cu126 torchvision==0.28.0+cu126 \
      --index-url https://download.pytorch.org/whl/cu126
  ```

  然后重跑一次 `python d2l_patch.py`(重装/升级 d2l 或 torch 后都需要)。

- conda/pip 想走国内镜像:`pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple`,conda 可用清华镜像 channel。
- 改完 `d2l_patch.py` 或重打补丁后,**已在运行的 Jupyter 内核要重启**才会生效。

## 三、数据集获取(装好环境即全部可自动下载,**无需代理**)

运行 notebook 时数据自动下载到 `pytorch/data/`(以 notebook 所在章节目录的 `../data` 为准)。第 19 批补丁已把所有下载源换成国内可直连的端点。

| 数据集 | 用于 | 获取方式 | 体积 | 来源与许可 |
|---|---|---|---|---|
| timemachine.txt | §8 | 自动直连 | 175KB | d2l-data |
| Fashion-MNIST | §3/4/6/7 | 自动直连 | 30MB | Zalando(MIT) |
| airfoil / 房价 csv | §4 | 自动直连 | <1MB | UCI / Kaggle,经 d2l-data |
| CIFAR-10 | §13.1/§13.13 | 自动直连(brainchip 镜像) | 163MB | 多伦多大学,**非商业用途** |
| hotdog | §13.2 | 自动直连 | 250MB | d2l-data |
| banana-detection | §13.6 | 自动直连 | 133MB | d2l-data |
| VOC2012 | §13.9/§13.11 | 自动直连,**1.9GB,下载约 10~40 分钟,请耐心** | 1.9GB | 牛津大学,**非商业用途**,仅研究 |
| kaggle_cifar10_tiny / dog_tiny | §13.13/§13.14 | 自动直连 | 2.4/35MB | d2l-data |
| fra-eng | §9 | 自动直连 | 3.3MB | d2l-data |
| ptb | §14.3 | 自动直连 | 1.9MB | LDC/UPenn,经 d2l-data |
| GloVe 6B (50d/100d) | §14.7/§15 | 自动直连 | 66/129MB | Stanford NLP(Apache-2.0) |
| wikitext-2 | §14.9/§14.10 | **仓库已内置**(官方源死链) | 4.3MB | Salesforce/Meta,**CC BY-SA**,本仓库按同构 zip 重建再分发 |
| aclImdb | §15.1 | 自动直连 | 81MB | Stanford,**仅研究用途** |
| SNLI | §15.4/§15.5/§15.7 | 自动直连 | 91MB | Stanford(CC BY-SA) |
| bert.small.torch 权重 | §15.7 | 自动直连 | 72MB | d2l-data |

体积超过 GitHub 单文件 100MB 上限、且直连下载已验证可用的包(VOC/hotdog/banana/GloVe-100d 等)不随仓库分发;唯一例外 wikitext-2 因官方死链内置。各数据集版权归原出品方,仅供学习研究,以各官网条款为准。

## 四、仓库结构与用法

```
├── README.md / LICENSE
├── environment.yml        # conda 环境快照(全部依赖精确版本)
├── d2l_patch.py           # d2l 1.0.3 兼容补丁,19 批,幂等(必跑一次)
├── notes/                 # 学习笔记,与 pytorch/ 章节一一对应
│   ├── RUN-PROGRESS.md    # 运行台账:逐节实测数字、踩坑与修复记录
│   ├── BOOK-REVIEW.md     # 全书总结:知识主线 / 逐章实测总表 / 方法论
│   └── 02~15-chapter_*/   # 每章:00-导览(学前预期) + 逐节笔记 + 章末回顾(学后验证);14 章另有知识补充(KD 树)
└── pytorch/               # 教材 notebook(在官方基础上逐格中文注释、修错、适配)
    ├── 02~15-chapter_*/   # 章节目录编号与教材一致
    ├── 16-chapter_appendix-tools-for-deep-learning/   # 附录工具:未运行(学习路线未覆盖)
    ├── 17-chapter_references/
    ├── extra/             # 教材外拓展 notebook(01:KD 树×kNN,§14.7 的算法层补充)
    └── data/              # 数据缓存(自动下载;仅 wikitext-2-v1.zip 随仓库分发)
```

建议的学习方式(也是本仓库的生成方式):

1. 每章先读 `notes/NN-chapter_*/00-chapter-overview.md`(学前导览:主线、学习目标、本机风险点);
2. 对照 `pytorch/` 对应章节的 notebook 逐节运行——注释里写有形状流水线、工程坑与本机适配原因;
3. 每节读完看同编号笔记(`notes/NN-chapter_*/NN-*.md`),章末看回顾(预期 vs 实测验收);
4. 想快速了解全书脉络与结论,直接读 [notes/BOOK-REVIEW.md](notes/BOOK-REVIEW.md);
5. 遇到教材代码报错,先查 [notes/RUN-PROGRESS.md](notes/RUN-PROGRESS.md) 的对应条目——大概率已修并有原因分析。

## 五、已知教材问题(文字↔代码不一致,共 6 例)

均已在对应笔记中量化验证,详见 [notes/BOOK-REVIEW.md](notes/BOOK-REVIEW.md) 第四节:

| # | 位置 | 问题 | 定性 |
|---|---|---|---|
| 1 | §14.8 | `pos_embedding.data` 脱离计算图,位置嵌入实际从未被训练(教材称"可学习") | 真伤 |
| 2 | §14.9 | `_read_wiki` 过滤/取值口径不一致,1,072 个"幽灵段落"混入 NSP | 真伤 |
| 3 | §14.10 | MLM 损失 `reduction='mean'` 使掩蔽权重失效,pad 位混入平均(实测差 28%) | 真伤 |
| 4 | §15.3 | 文字与论文说 max-over-time,代码是 `AdaptiveAvgPool1d`(重训对比 0.875 vs 0.862) | 噪声级 |
| 5 | §15.5 | markdown 声称定义 `split_batch_multi_inputs`,函数不存在(新版已原生支持) | 良性 |
| 6 | §15.7 | `ignore_stale_grad=True` 是 Gluon 版遗留,PyTorch 版无此问题 | 良性 |

另有 d2l 包层面的接口不一致(第一版 notebook vs 第二版包)、wikitext-2 死链等,全部在 `d2l_patch.py` 头部注释与 RUN-PROGRESS 中有台账。

## 六、版权与致谢

- 本仓库**基于《动手学深度学习》的官方开源内容修改而成**,原书作者:[新加坡]阿斯顿·张(Aston Zhang)、[美]扎卡里·C. 立顿、[德]亚历山大·J. 斯莫拉、[中]李沐,以及社区贡献者。原书官网:<https://zh.d2l.ai>,官方 GitHub:<https://github.com/d2l-ai/d2l-zh>。
- d2l 官方开源仓库代码采用 **Apache License 2.0**;书籍文字内容采用 **CC BY-NC-SA 4.0**。本仓库中的 notebook 在官方 notebook 基础上添加中文注释与修正,按**相同方式共享**原则,本仓库全部内容采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans) 发布(详见 [LICENSE](LICENSE))。
- `d2l_patch.py` 中包含复制自 d2l PyPI 包(MIT-0 许可)并修改的代码片段,继续遵循其原协议。
- 数据集版权归各自出品方(见第三节表格),仓库不再分发任何可从官方渠道获取的数据集;唯一内置的 wikitext-2 重建包遵循其 CC BY-SA 许可再分发。
- 纸质版《动手学深度学习》(人民邮电出版社)版权归出版社所有,本仓库不含其排版内容。
- 本仓库为个人学习记录,仅供学习交流,**非商业用途**;如涉及侵权请联系删除。

## 七、引用

如需引用本仓库的学习成果,建议同时引用原书:

```bibtex
@book{zhang2024d2l,
  title={动手学深度学习(第2版)},
  author={阿斯顿·张 and 扎卡里·C.立顿 and 亚历山大·J.斯莫拉 and 李沐},
  publisher={人民邮电出版社},
  year={2024},
  url={https://zh.d2l.ai}
}
```
