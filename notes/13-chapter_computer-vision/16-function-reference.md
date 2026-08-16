# 第 13 章函数速查(API 参考)

> 汇总第 13 章(`pytorch/13-chapter_computer-vision/`)所有 notebook 中定义/保存的函数:**只管怎么调用**——输入、输出、形状、一句话用途;不含实现细节(细节在各函数 docstring 和各节笔记里)。
> 约定:b=batch,C=通道,q=真实类别数,a=每位置锚框数,n=框数量;所有边界框坐标格式除注明外均为 (左上x, 左上y, 右下x, 右下y)。

---

## §13.3 边界框(检测的地基,后面反复用)

| 函数 | 输入(形状) | 输出(形状) | 用途 |
|---|---|---|---|
| `box_corner_to_center(boxes)` | 角点表示 (n,4) | 中心表示 (n,4) = [cx,cy,w,h] | 两种表示互转;`offset_boxes` 等内部都要先转中心表示 |
| `box_center_to_corner(boxes)` | 中心表示 (n,4) | 角点表示 (n,4) | 上面的逆变换 |
| `bbox_to_rect(bbox, color)` | 单框角点 (4,) + 颜色 | matplotlib Rectangle 对象 | 画单个框,给 `show_bboxes` 内部用 |

## §13.4 锚框(检测核心,SSD §13.7 整套复用)

| 函数 | 输入(形状) | 输出(形状) | 用途 |
|---|---|---|---|
| `multibox_prior(data, sizes, ratios)` | 图像张量 (b,3,H,W)(只用 H,W 和 device,内容占位);sizes n 个、ratios m 个 | (1, H·W·(n+m-1), 4) 归一化角点 | 每像素生成 n+m-1 个锚框。**第 0 维恒为 1 不是 batch**(锚框全批共享);sizes 相对图高;可越界不裁剪 |
| `show_bboxes(axes, bboxes, labels=None, colors=None)` | axes=`plt.imshow(img).axes`;bboxes (N,4) **像素坐标**;labels/colors 列表 | 无,直接画图 | 画框可视化。归一化框先乘 `bbox_scale=(w,h,w,h)` 转像素 |
| `box_iou(boxes1, boxes2)` | (N,4) × (M,4),同尺度 | (N,M) IoU 矩阵 | 成对相似度;标签分配、NMS 的基础 |
| `assign_anchor_to_bbox(ground_truth, anchors, device, iou_threshold=0.5)` | gt (nb,4) **不含类别列**;anchors (na,4),na≫nb | (na,) gt 索引,-1=背景 | 训练标签第一步:每个锚框分给哪个真实框(强制配对保底+阈值) |
| `offset_boxes(anchors, assigned_bb)` | 两组 (N,4) 角点,行行对应 | (N,4) [dx,dy,dw,dh] | 偏移编码:中心偏移×10、log 宽高比×5,供回归 |
| `multibox_target(anchors, labels)` | anchors **(1,na,4)** 带 1 维;labels (b,nb,5)=[类id,角点4] | 三元组:offset (b,4na)、mask (b,4na) 0/1、class (b,na) 0=背景/真实类+1 | 一步生成训练三件套;mask 用于把背景锚框的偏移清出 loss |
| `offset_inverse(anchors, offset_preds)` | (N,4) × (N,4) | (N,4) 预测框角点 | 偏移解码,`offset_boxes` 的逆;偏移全 0 → 输出=锚框 |
| `nms(boxes, scores, iou_threshold)` | (N,4) × (N,) 置信度 | 1D 索引张量(置信度降序) | 非极大抑制去重:同一目标只留最自信的框 |
| `multibox_detection(cls_probs, offset_preds, anchors, nms_threshold=0.5, pos_threshold=0.0099)` | cls_probs (b,q+1,na) **softmax 后概率**(背景占第 0 行);offset_preds (b,4na);anchors (1,na,4) | (b,na,6) 每行 [类id,置信度,x1,y1,x2,y2] | 端到端推理:类概率→解码→NMS→低置信判背景。类id=-1=背景/被抑制;注意类id 是 0 起真实类,与训练标签差 1 |

## §13.5 多尺度

| 函数 | 输入(形状) | 输出(形状) | 用途 |
|---|---|---|---|
| `display_anchors(fmap_w, fmap_h, s)` | 特征图宽、高、锚框尺寸 | 无,画图 | 演示"在特征图上生成锚框"——依赖 notebook 里的 img/w/h 全局变量,主要看图不是通用工具 |

## §13.6 检测数据集(香蕉)

| 函数 | 输入(形状) | 输出(形状) | 用途 |
|---|---|---|---|
| `read_data_bananas(is_train=True)` | 是否训练集 | (features 列表,各 (3,H,W) uint8;labels (n,1,5) = [类id,归一化角点4]) | 从下载好的 csv+png 读全量进内存 |
| `load_data_bananas(batch_size)` | batch 大小 | (train_iter, val_iter);批次 = 特征 (b,3,256,256) float + 标签 (b,1,5) | SSD 训练的数据入口 |

## §13.7 SSD(组装 13.3–13.6 的全部积木)

| 函数 | 输入(形状) | 输出(形状) | 用途 |
|---|---|---|---|
| `cls_predictor(num_inputs, num_anchors, num_classes)` | 3 个 int | nn.Conv2d 模块;(b,C,h,w)→(b, a·(q+1), h, w) | 每位置的每个锚框预测 q+1 类(含背景) |
| `bbox_predictor(num_inputs, num_anchors)` | 2 个 int | nn.Conv2d;(b,C,h,w)→(b, 4a, h, w) | 每锚框预测 4 个偏移量 |
| `flatten_pred(pred)` | (b,C,h,w) | (b, h·w·C) | permute 把通道挪到最后再展平,让同中心锚框预测相邻 |
| `concat_preds(preds)` | 多尺度预测列表 | (b, Σ hᵢ·wᵢ·Cᵢ) | 拼接各尺度,统一算 loss |
| `down_sample_blk(in_channels, out_channels)` | 2 个 int | nn.Sequential;(b,Cin,h,w)→(b,Cout,h/2,w/2) | VGG 风格减半块(2×[3×3卷积+BN+ReLU]+MaxPool) |
| `base_net()` | 无 | nn.Sequential;(b,3,256,256)→(b,64,32,32) | 3 个减半块串成的基础网络 |
| `get_blk(i)` | 块号 0–4 | nn.Module;各块输出特征图 32→16→8→4→1 | TinySSD 的 5 个多尺度块 |
| `blk_forward(X, blk, size, ratio, cls_predictor, bbox_predictor)` | X (b,C,h,w) + 块 + 该尺度的 sizes/ratios + 两个预测头 | 四元组 (Y, anchors (1,a·h·w,4), cls_preds (b,a(q+1),h,w), bbox_preds (b,4a,h,w)) | 单个块的前向:特征图→锚框+两类预测 |
| `TinySSD(num_classes)`(nn.Module) | forward: X (b,3,256,256) | 三元组 (anchors (1,5444,4), cls_preds (b,5444,q+1), bbox_preds (b,5444·4)) | 完整模型:5 尺度共 5444 锚框;训练前向输出直接对接 `multibox_target` |
| `calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks)` | (b,a,q+1) × (b,a) × (b,4a) × (b,4a) × (b,4a) | (b,) 每图损失 | 类别交叉熵 + 偏移 L1(mask 屏蔽背景)等权相加 |
| `cls_eval(cls_preds, cls_labels)` / `bbox_eval(...)` | 同上对应部分 | float 标量 | 累计评估量:分类正确数 / 偏移绝对误差和 |
| `predict(X)`(notebook 局部) | 图 (b,3,256,256) | (k,6) 保留框 [类id,置信度,角点4] | 推理:softmax→`multibox_detection`→滤掉 -1 |
| `display(img, output, threshold)` | img + predict 输出 + 置信度阈值 | 无,画图 | 画置信度≥阈值的预测框(归一化→像素坐标) |

## §13.9 语义分割数据(VOC)

| 函数 | 输入(形状) | 输出(形状) | 用途 |
|---|---|---|---|
| `read_voc_images(voc_dir, is_train=True)` | VOC 目录、是否训练 | (features 列表, labels 列表,各 (3,H,W)) | 读全部图和标签 PNG(标签=RGB 颜色图,每像素颜色=类别) |
| `voc_colormap2label()` | 无 | (256³,) long 查找表 | RGB→类别索引的 O(1) 查表(构造一次反复用) |
| `voc_label_indices(colormap, colormap2label)` | 标签 (3,H,W) + 上面的表 | (H,W) long 类别索引图 | 颜色标签→数字标签 |
| `voc_rand_crop(feature, label, height, width)` | 图+标签 + 裁剪尺寸 | 裁剪后的 (3,h,w) × (3,h,w) | **同一随机区域**裁图和标签(像素对齐,分割增广铁律) |
| `VOCSegDataset`(类) | `__getitem__` → ((3,h,w) ImageNet 标准化特征, (h,w) 索引标签) | — | 也提供 `normalize_image(img)` 和 `filter(imgs)` |
| `load_data_voc(batch_size, crop_size)` | batch、裁剪尺寸 | (train_iter, val_iter) | **Windows 必须 nw=0**(全量驻留内存数据集,worker>0 死锁) |

## §13.10 转置卷积

| 函数 | 输入(形状) | 输出(形状) | 用途 |
|---|---|---|---|
| `trans_conv(X, K)` | X (n,m),K (h,w) | (n+h-1, m+w-1) | 手写转置卷积:输入元素"播散"到输出(与卷积的"聚合"相反),理解用 |
| `kernel2matrix(K)` | K (2,3) | (4,9) 矩阵 | 练习用:把转置卷积改写成矩阵乘,看清"转置"名字的来历 |

## §13.11 FCN

| 函数 | 输入(形状) | 输出(形状) | 用途 |
|---|---|---|---|
| `bilinear_kernel(in_channels, out_channels, kernel_size)` | 3 个 int | (in, out, k, k) 权重张量 | 双线性插值初始化转置卷积(上采样不产生棋盘伪影) |
| `loss(inputs, targets)` | 预测 (b,C,H,W) + 索引标签 (b,H,W) | (b,) 每图损失 | 逐像素交叉熵(先对列平均再对行平均) |
| `predict(img)`(notebook 局部) | 单图 (3,H,W) | (H,W) 类别索引图 | 标准化→前向→argmax 逐像素分类 |
| `label2image(pred)` | (H,W) 索引图 | (H,W,3) RGB 图 | 索引→VOC 颜色,可视化对照真值 |

## §13.12 风格迁移

| 函数 | 输入(形状) | 输出(形状) | 用途 |
|---|---|---|---|
| `preprocess(img, image_shape)` | PIL 图 + (h,w) | (1,3,h,w) 标准化张量 | Resize→ToTensor→Normalize |
| `postprocess(img)` | (1,3,h,w) | PIL 图 | 反标准化+clamp,供显示 |
| `extract_features(X, content_layers, style_layers)` | 图 (1,3,h,w) + 两组层号 | (contents 特征列表, styles 特征列表) | 逐层前向边走边摘指定层输出 |
| `get_contents(image_shape, device)` / `get_styles(...)` | 形状、设备 | (图张量, 目标特征列表) | 算一次内容/风格**固定目标**(训练中不变) |
| `content_loss(Y_hat, Y)` | 同形状特征 | 标量 | 内容特征 MSE(目标 detach) |
| `gram(X)` | 特征 (1,c,h,w) | (c,c) | Gram 矩阵:通道两两相关性 = 与位置无关的"风格"统计量 |
| `style_loss(Y_hat, gram_Y)` | 特征 + 目标 Gram | 标量 | Gram 矩阵 MSE |
| `tv_loss(Y_hat)` | 合成图 (1,3,h,w) | 标量 | 全变分:惩罚相邻像素差异,去噪平滑 |
| `compute_loss(X, contents_Y_hat, styles_Y_hat, contents_Y, styles_Y_gram)` | 合成图+当前特征+固定目标 | (内容损失列表, 风格损失列表, tv 标量) | 三项损失按权重汇总 |
| `SynthesizedImage(img_shape)`(类) | 形状 (1,3,h,w) | `.weight` 就是图像本身;forward() → 该张量 | 把图像注册成可训练参数——优化对象是像素不是权重 |
| `get_inits(X, device, lr, styles_Y)` | 内容图等 | (合成图, 风格 Gram, optimizer) | 用内容图初始化合成图+建优化器 |
| `train(X, contents_Y, styles_Y, device, lr, num_epochs, lr_decay_epoch)` | 固定目标们 | 训练循环(每 50 epoch 显示一次合成图) | 端到端风格迁移 |

## §13.13 / §13.14 Kaggle(两节共用一套整理函数)

| 函数 | 输入(形状) | 输出(形状) | 用途 |
|---|---|---|---|
| `read_csv_labels(fname)` | csv 路径(表头 id,label) | dict {图名(无扩展名): 标签} | 读标签 |
| `copyfile(filename, target_dir)` | 文件、目标目录 | 无(建目录+复制) | 按 ImageFolder 目录结构归置文件 |
| `reorg_train_valid(data_dir, labels, valid_ratio)` | 目录+标签 dict+比例 | 无(复制成 train/valid 子目录) | **分层**拆验证集:每类抽 max(floor(最稀有类数×r),1) 张 |
| `reorg_test(data_dir)` | 目录 | 无 | 测试图全放 unknown/ 伪类别子目录 |
| `reorg_cifar10_data(data_dir, valid_ratio)` | — | — | 上面三个的组合入口(§13.13) |
| `reorg_dog_data(data_dir, valid_ratio)` | — | — | 同上,狗品种版(§13.14,只是换文件名) |
| `get_net()`(§13.13) | 无 | d2l.resnet18(10 类,3 通道) 从零 | CIFAR-10 小图从零训 |
| `get_net(devices)`(§13.14) | 设备列表 | Sequential(features=冻结 ResNet-34, output_new=1000→256→120 MLP) | 冻结骨干只训小头 |
| `evaluate_loss(data_iter, net, devices)`(§13.14) | 数据迭代器 | float 平均交叉熵 | 用 **loss 而非 acc** 选模型(logloss 评测) |
| `train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period, lr_decay)`(两节) | 模型+数据+超参 | 训练循环 | SGD+动量,StepLR 每 lr_period 步 lr×lr_decay;§13.14 版只收集 requires_grad=True 的参数 |
| `apply(img, aug, num_rows=2, num_cols=4, scale=1.5)`(§13.1) | PIL 图 + torchvision 增广 | 无,画 2×4 网格 | 预览增广效果 |
| `train_fine_tuning(net, learning_rate, batch_size=128, num_epochs=5, param_group=True)`(§13.2) | net + lr 等 | 训练循环 | 微调入口;param_group=True 时输出层用 10×lr(新层要快学,旧层要慢改) |
| `train_ch13` / `train_batch_ch13` / `train_with_data_aug` / `load_cifar10` / `init_weights`(§13.1) | 常规训练循环件 | — | 本章通用的多 GPU 训练件;`d2l.train_ch13` 已存进 d2l 包,后续章节直接调 |

---

## 形状速记(最容易搞混的几处)

1. **(1, A, 4) 的 1 不是 batch**:`multibox_prior`/`multibox_detection` 的锚框都带这个恒为 1 的维度;喂给 `multibox_target` 时**必须保留**(labels 则要 unsqueeze 成 (b,nb,5))。
2. **归一化 vs 像素坐标**:`multibox_prior`/`multibox_detection` 吐归一化,`show_bboxes`/`display` 吃像素——中间乘 `(w,h,w,h)`。
3. **类别编号三套**:训练 labels 原始 id 0 起 → `multibox_target` 输出 +1(背景占 0)→ `multibox_detection` 输出又是 0 起真实类(-1=背景/被抑制)。同一个类在三处编号不同。
4. **bananas 标签 (b,1,5)**:中间的 1 是"每图一个目标列表"的维度,VOC 分割标签则是 (b,H,W) 索引图——检测与分割的标签形状完全不同。
5. **SSD 前向输出**:`cls_preds` 是 (b,A,q+1)(锚框维在中间,类别在最后),喂 `multibox_detection` 前要 softmax+permute 成 (b,q+1,A)。
