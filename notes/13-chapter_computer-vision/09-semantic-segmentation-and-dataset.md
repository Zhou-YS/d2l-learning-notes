# 语义分割与数据集:`semantic-segmentation-and-dataset.ipynb`

> 对应 notebook:`pytorch/13-chapter_computer-vision/09-semantic-segmentation-and-dataset.ipynb`
> 本文是框架笔记。本节从"框出目标"升级到"**给每个像素分类**"——语义分割(semantic segmentation)。讲清它和图像分割/实例分割的区别、Pascal VOC2012 的颜色编码标签、RGB→类别索引的查找表、像素对齐的随机裁剪、自定义 Dataset,以及一个本机实测踩到的大坑(Windows + DataLoader 死锁)。本节只搭数据管道,网络在 §13.11 FCN。

---

## 一、定位:三个"分割"别混

| 任务 | 粒度 | 要标签吗 | 区分同类不同实例吗 |
|---|---|---|---|
| **图像分割** image segmentation | 像素分区域(按颜色/纹理相关性) | **不要** | 否(纯无监督聚类) |
| **语义分割** semantic segmentation(本节) | 像素级**语义**分类 | 要 | **否**(两只狗都标"狗") |
| **实例分割** instance segmentation | 像素级语义 + 区分实例 | 要 | **是**(标"狗1""狗2") |
| 目标检测(§13.3–§13.8) | 矩形框 | 要 | 框级别 |

语义分割 = 目标检测的"像素级精细版":不是框,而是**轮廓级别的标注**。

---

## 二、Pascal VOC2012 数据集结构

最重要的语义分割数据集之一。解压后 `VOCdevkit/VOC2012/` 下:

```
JPEGImages/         *.jpg   输入图像
SegmentationClass/  *.png   标签(也是图像!尺寸同输入,每像素颜色=类别)
ImageSets/Segmentation/
    train.txt       训练样本名(1464 个)
    val.txt         验证样本名(1449 个)
```

- **标签是 PNG 图像**,不是数字数组——用**颜色**编码类别。同色像素 = 同语义类。
- **21 个类别**(VOC_COLORMAP / VOC_CLASSES):0=background(黑)、1=aeroplane(红)、2=bicycle……20=tv/monitor。每类一个固定 RGB。
- 标签里的**黑白**像素分别是边框轮廓和背景,其他颜色才是语义类。

`read_voc_images` 把**所有**图和标签一次性读进内存(返回两个 list)。注意:标签用 `ImageReadMode.RGB` 读(否则 PNG 调色板模式会出错)。

---

## 三、颜色编码 → 类别索引(查找表)

标签是 RGB 图,但训练要的是每像素一个**类别索引**(0–20)。两步:

### 1. `voc_colormap2label`:建 256³ 查找表

```python
colormap2label = torch.zeros(256**3, dtype=long)   # 1677万项的大表
for i, (r,g,b) in enumerate(VOC_COLORMAP):
    colormap2label[(r*256 + g)*256 + b] = i        # RGB 编码成一个整数 idx → 表[idx]=类别号
```

把 (r,g,b) 用 `r*256² + g*256 + b` 编码成一个**唯一整数**(0–16777215),作为表的下标,存类别号。**O(1) 查表**,比遍历 21 个颜色快得多。

### 2. `voc_label_indices`:整张标签图 RGB → 索引图

```python
colormap = label.permute(1,2,0).numpy()              # CHW→HWC
idx = (colormap[:,:,0]*256 + colormap[:,:,1])*256 + colormap[:,:,2]  # 每像素同样编码
return colormap2label[idx]                           # 查表 → (H,W) 类别索引图
```

**实测**:第一张图飞机头部区域 `y[105:115,130:140]` 是一个 10×10 矩阵,值从 0(背景)渐变为 1(aeroplane),勾出飞机轮廓——验证转换正确。

---

## 四、预处理:像素对齐的随机裁剪(关键)

### 为什么裁剪而不是缩放?

图像分类里把图**缩放**成固定尺寸即可。但语义分割若缩放,预测的像素类别要**重新映射回原始尺寸**,这个映射在不同语义边界处会**不精确**。所以改为**裁剪**成固定尺寸——输入和标签始终保持 1:1 像素对应。

### `voc_rand_crop`:用同一个 rect 裁图和标签

```python
rect = RandomCrop.get_params(feature, (height, width))   # 随机一个裁剪框
feature = crop(feature, *rect)
label   = crop(label,   *rect)        # ← 同一个 rect!
```

**核心:特征图和标签图必须裁同一块区域**,保证像素级对齐。若各裁各的,标签就错位了,训练全废。这是分割数据增强与分类最大的不同(见练习 2)。

---

## 五、`VOCSegDataset` 自定义数据集

```python
class VOCSegDataset(torch.utils.data.Dataset):
    def __init__(self, is_train, crop_size, voc_dir):
        # ImageNet 均值方差标准化——为 §13.11 FCN 的预训练骨干网络对齐输入分布
        self.transform = Normalize(mean=[.485,.456,.406], std=[.229,.224,.225])
        features, labels = read_voc_images(voc_dir, is_train)
        self.features = [normalize_image(f) for f in filter(features)]  # 过滤+标准化
        self.labels   = filter(labels)
        ...
    def normalize_image(self, img):
        return self.transform(img.float() / 255)   # 先 /255 到 [0,1] 再标准化
    def filter(self, imgs):
        # 丢弃比 crop_size 还小的图(随机裁剪要求图 ≥ 裁剪尺寸)
        return [img for img in imgs if img.shape[1]>=h and img.shape[2]>=w]
    def __getitem__(self, idx):
        feature, label = voc_rand_crop(self.features[idx], self.labels[idx], *crop_size)
        return feature, voc_label_indices(label, self.colormap2label)  # 标签 RGB→索引
```

要点:
- **标准化用 ImageNet 的均值/方差**(不是 VOC 自己的统计量)——因为 §13.11 FCN 用在 ImageNet 上**预训练**的 ResNet-18 当骨干,输入分布必须和预训练时一致才能复用其特征。
- **filter**:有些图比 `crop_size` 还小,随机裁剪会报错,直接丢弃。所以 1464→1114(train)、1449→1078(val)。
- **`__getitem__` 返回的标签是 `(H,W)` 的类别索引图(3D,无通道维)**——和分类标签(标量)、检测标签(框)都不同。
- `crop_size=(320,480)`:这是 §13.11 FCN 的输入尺寸(高×宽)。注意 480 能被 32 整除(FCN 的转置卷积 stride=32),320 也能,保证上采样后尺寸对齐。

---

## 六、本机实测的大坑:Windows + DataLoader 死锁(重要)

`VOCSegDataset` 把**全部图读进内存**(`self.features` 是 ~1114 张图的 list)。配合 `torch.utils.data.DataLoader(num_workers>0)`:

- **Linux/Colab(教材环境)**:用 `fork`,子进程**写时复制**共享数据集,几乎零成本。教材默认 `num_workers=4` 没问题。
- **Windows(本机)**:只能 `spawn`,每个 worker 是全新进程,要把**整个数据集(上千张图)重新 pickle 传过去**。首次迭代直接**死锁**——不是慢,是卡死,且内核中断信号无效(只能 kill 整个内核)。

**实测对比**(RTX 4070 Ti SUPER · Win11):
| 设置 | 结果 |
|---|---|
| `num_workers=0` | 0.14s/batch,正常 ✓ |
| `num_workers=4` | 首次 `next(iter(...))` 卡死,interrupt/kill_notebook 才能恢复 ✗ |

**结论与修复**:本机所有 VOC 相关的 DataLoader **必须 `num_workers=0`**。我已把 notebook 里 `0c447d3b` 和 `load_data_voc`(`ce15ca32`,§13.11 复用)都改成 `num_workers=0`。0.14s/batch × ~35 batch/epoch 完全够 §13.11 FCN 的 5 epoch 训练(GPU 计算才是瓶颈,数据加载不是)。

> 这修正了我之前"训练节把 num_workers 调大到 8"的一般建议——那条适用于**流式读取**的数据集(CIFAR/banana)。对**全量驻留内存**的 VOCSegDataset,Windows 上反而要降到 0。

---

## 七、练习题答案

### 练习 1:语义分割在自动驾驶/医疗等领域的应用?

- **自动驾驶**:把车载摄像头画面按像素分为道路、车道线、行人、车辆、交通标志、天空等——直接给出可行驶区域的精确轮廓(比检测框精细,边缘处不会误判)。是自动驾驶感知的核心模块。
- **医疗图像诊断**:CT/MRI 里按像素分割器官(肝脏、肾脏)、肿瘤/病灶、血管——量化病灶体积、辅助放疗定位。标注成本极高(需专家逐像素勾画)。
- **其他**:遥感(卫星图分割建筑/农田/水体/森林)、机器人抓取(分割桌面物体)、AR(分割人体做背景替换)、农业(分割叶片病害区域)、人像抠图(分割发丝级前景)。

### 练习 2:图像分类里哪种数据增强**难以**用于语义分割?

凡是**会改变像素空间位置**的几何增强,分类能用、分割要小心:
- **左右翻转、旋转、缩放**:分类没问题;分割**可以**用,但必须**对特征和标签做完全相同的变换**(本节 `voc_rand_crop` 就是这么做的)。
- **难以直接用的:颜色抖动(亮度/对比度/色调抖动)、色彩空间扰动、加噪/模糊**——这些只作用于**特征图**还说得过去(标签是类别索引,不受亮度影响),但若增强**改变了语义**(如把红色物体调到接近另一类的典型颜色)会引入偏差。更关键的是:**任何会移动像素位置但不能同步作用于标签的增强都不行**。

最典型的"分类能用、分割不能用":**基于整图统计的强色彩增强**(如随机改变色相)——分类标签不变所以无所谓,但分割里若颜色是某些弱类别的判别线索,扰动会破坏。一句话:**空间增强要对齐地作用于图+标签;颜色增强只动图、要克制**。

---

## 八、实测(RTX 4070 Ti SUPER · Win11,2026-08-14)

| 检查 | 结果 |
|---|---|
| VOC2012 下载 | urllib 卡死 → 手动 curl 代理单连接(1.86GB,~5min,15MB/s 稳定),再 `tar -xf` 解压 ✓ |
| Segmentation 样本数 | train.txt 1464 / val.txt 1449 |
| `VOCSegDataset` 过滤后(crop 320×480) | **train 1114 / val 1078** ✓(与教材一致) |
| 飞机头部标签→索引 `y[105:115,130:140]` | 0/1 矩阵勾出轮廓 ✓ |
| 随机裁剪像素对齐 | feature 与 label 同 rect ✓ |
| batch 形状 | X=`(64,3,320,480)` float32,Y=`(64,320,480)` int64(3D 标签)✓ |
| Y 含类别 | {0,1,3,4,6,…,20}(0=背景,部分类本 batch 缺)✓ |
| **DataLoader `num_workers=0`** | 0.14s/batch ✓ |
| **DataLoader `num_workers=4`** | 死锁(已规避,详见第六节) |

数据管道就绪。本节无训练、无 GPU 计算(纯数据加载),瓶颈在 Windows 的 DataLoader 机制而非算力。

---

## 九、下一步

数据(语义分割的 VOC + 像素对齐裁剪 + 颜色→索引转换)和工具(上采样的转置卷积 §13.10)都齐了。下一节 [§13.11 FCN](./11-fcn.md) 把**预训练 ResNet-18(下采样抽特征)+ 1×1 卷积(变 21 类)+ 转置卷积(上采样回像素)**拼成端到端的语义分割网络,在本节的 VOC 数据上训练 5 epoch,预测测试图每像素类别。

---

## 十、附:VOCdevkit 全量解剖(2026-08-17 实测)

第二节只列了本节用到的三个目录。这里把 `pytorch/data/VOCdevkit`(2.0 GB,VOC2012 官方包原样)整个拆开——**一个数据集同时服务四个任务**,看清"一图多标"的设计。

### 10.1 目录结构与计数

```
VOCdevkit/VOC2012/
├── JPEGImages/            17,125 张 jpg ← 全部原图(四个任务共用)
├── Annotations/           检测标注:每图一个 XML(框+类别+pose 等)
├── SegmentationClass/      2,913 张 png ← 语义分割标签(逐像素类别)
├── SegmentationObject/     2,913 张 png ← 实例分割标签(逐像素实例号)
└── ImageSets/             划分清单(txt,每行一个文件名,无扩展名)
    ├── Segmentation/  train 1,464 | val 1,449 | trainval 2,913
    ├── Main/          63 个文件:20 类 × {train,val,trainval} + 总清单
    ├── Layout/  Action/   人体布局、动作识别的清单(d2l 不用)
```

关键事实:

- **17,125 张图,只有 2,913 张有分割标注**——逐像素标注一张图要几十分钟,全标成本受不了。这是"分割是监督最重的任务"的物证(见上文第一节的监督密度对比)。
- **1,464 + 1,449 = 2,913**,train/val 无重叠;**没有带标签的 test**(官方测试标签从不公开,评估需提交官方服务器)。
- `Main/` 下每行是 `文件名 ±1`,表示该图**含有/不含有**该类——这是**分类**的"多标签"划分方式;**检测**训练时则解析全部 `Annotations/` XML。d2l 检测章节没用 VOC(用合成香蕉 + COCO),这些只是背景知识。

### 10.2 三种标注,同一张图:`2007_000032`

![VOC 三种标注对照](./assets/09-voc-annotation-anatomy.png)

同一张 500×281 的图,三种标注实测:

| 标注 | 内容 | 像素/坐标 |
|---|---|---|
| `Annotations/*.xml` | 4 个 object:aeroplane×2 + person×2 | 各带一个 bndbox(图 b 实线=飞机,虚线=人) |
| `SegmentationClass`(图 c) | 语义掩码 | 值 ∈ {0 背景, 1 aeroplane, 15 person, **255 void**} |
| `SegmentationObject`(图 d) | 实例掩码 | 值 ∈ {0, 1, 2, 3, 4, 255}——**恰好 4 个实例号,与 XML 的 4 个 object 空间上一一对应**(官方不保证顺序) |

Class vs Object 正是第一节的"语义/实例"之别:Class 里两架飞机同是"1";Object 里是两个连通区域。**d2l 只用 SegmentationClass**。

这张图的像素占比(类别不均衡的活教材):

| 像素值 | 类别 | 占比 |
|---|---|---|
| 0 | background | **92.2%** |
| 1 | aeroplane | 3.4% |
| 15 | person | 0.6% |
| 255 | void(不计损失) | 3.8% |

分割任务里背景类往往独大——这是 §13.11 训 FCN 时 loss 被背景主导、小物体边缘学不好的根源。

### 10.3 XML 逐字段解读(`2007_000032.xml`)

```xml
<annotation>
  <folder>VOC2012</folder>  <filename>2007_000032.jpg</filename>
  <source><database>The VOC2007 Database</database>
          <annotation>PASCAL VOC2007</annotation>
          <image>flickr</image></source>
  <size><width>500</width> <height>281</height> <depth>3</depth></size>
  <segmented>1</segmented>
  <object>× 4 个,见下表</object>
</annotation>
```

| 字段 | 样本值 | 含义 |
|---|---|---|
| `source` | flickr | 图从 flickr 抓取(版权属原摄影师,VOC 只获使用权) |
| `size` | 500×281×3 | 与 jpg 一致;**想批量取尺寸时解析 XML 即可,不必解码整图** |
| `segmented` | 1 | 该图有分割标注(掩码本身在 SegmentationClass PNG 里,XML 只存开关) |
| `object/name` | aeroplane / person | 20 类之一 |
| `object/pose` | Frontal / Left / Rear | 拍摄视角;只对刚性类别有意义,人/车才认真标 |
| `object/truncated` | 0 | 1 = 物体被**画面边界**截断(探进画面半个车身那种) |
| `object/difficult` | 0 | 1 = 难例(目标太小/遮挡/模糊);**评估时不计入 mAP**,训练一般仍用 |
| `object/bndbox` | xmin=104, ymin=78, xmax=375, ymax=183 | **1-based 闭区间像素坐标**(VOC 惯例;COCO 则是浮点 xywh) |

注意 VOC 的"每任务一种格式"贯彻得很彻底:**XML=框,PNG=掩码,txt=清单**,互不越界。

### 10.4 标签 PNG 的编码(P 模式 / 调色板 / 255 void)

标签是 **P 模式(调色板)PNG**:每像素只存 1 字节的类别号,调色板把号码映射成颜色**仅供显示**。实测 `2007_000032.png` 自带调色板:

```
palette[0]=[0,0,0](背景黑)  [1]=[128,0,0]  [2]=[0,128,0]  [3]=[128,128,0] …
palette[255]=[224,224,192](void 淡白黄)
```

这个 0/128 按位交错就是第三节 `VOColormap` 位运算的来源——**调色板是 21 类颜色按比特生成的固定表**,`label2image` 做的就是"类别号→查表→RGB"的反向可视化。

**255 = void(不确定区)**。实测其空间分布:

| 样本 | void 占比 | 落在前景外扩 5px 环带内的比例 |
|---|---|---|
| 2007_000032 | 3.8% | 89% |
| 2007_000039 | 1.6% | 99% |

即 void 是**描在物体轮廓周围约 5px 宽的"别管我"边界带**——物体边缘像素算机翼还是天空,人自己也标不准,VOC 干脆划为 void;`voc_label_indices` 转 one-hot 时丢掉 255,损失函数对它不计账。

### 10.5 图像规格(决定第四节的裁剪代码)

- **最长边 ≤ 500**(实测宽 318~500、高 230~500),尺寸**不统一** → 无法直接拼 batch → 随机裁剪到 320×480;
- 标签与原图**逐像素同尺寸**(抽 200 张零失配)——这是"图+标签同一 rect 裁剪"能够成立的前提;
- 全量驻留内存 + Windows → `num_workers=0`(第六节的坑)。

**一句话**:本节 notebook 真正用到的只有 `JPEGImages + SegmentationClass + ImageSets/Segmentation` 三样;`Annotations`(检测)与 `SegmentationObject`(实例分割)是同一数据集服务其他任务的旁证,但"P 模式调色板 + 255 void"这两个设计,正好解释了书里 colormap、`label2image`、丢 255 三段代码的存在理由。
