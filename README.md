# 货柜商品识别算法

面向无人售货柜的纯视觉商品识别与候选结算。一次购物会话可能包含多次拿取或放回；柜内既有占比较高的瓶罐饮料，也有形态多变的盒装、软包与真空包装商品。系统将“看见商品”“确认 SKU”“判断最终拿取数量”分开处理，并对证据不足的会话保留人工复核。

## 全局流程

`柜内视频 → 商品/手部检测 → 商品框裁切为 ROI → DINOv3 特征与 SKU 标准图库匹配 → 跨帧关联商品实例 → 聚合拿取、放回、身份与数量证据 → 候选账单/人工复核建议`

### ROI 捕获与数据闭环

ROI 捕获使用 YOLO26m 六类检测器，前景包括 Cylinder（瓶罐等圆柱形）、Cuboid（硬质方盒）、Pouch（充气或松软袋装）、Flat_Pack（真空扁平包装）、Irregular（不规则形态）和 Phone。检测框裁切后进入 SKU 匹配；静态货架商品不是该 ROI 标注任务的目标。标注系统从多柜视频抽帧，利用已有模型预标注并由人工审核，再将易错帧补入训练库，形成迭代的数据闭环。Irregular 样本稀少，不能仅凭其小样本指标判断泛化。

冻结的域内数据来自 **11 个柜**，含训练 4170 图、验证 200 图、测试 400 图；另有与训练/验证柜隔离的 **12 个外柜、469 图**永久测试集。下表按标注框数统计前景实例，而非含该类的图片数；Phone 是检测类，不计入商品 SKU 类别。

| 类别 | 训练 | 验证 | 域内测试 | 外柜测试 |
| --- | ---: | ---: | ---: | ---: |
| Cylinder | 1940 | 94 | 188 | 280 |
| Cuboid | 719 | 30 | 60 | 87 |
| Pouch | 1425 | 69 | 139 | 161 |
| Flat_Pack | 532 | 30 | 59 | 62 |
| Irregular | 147 | 7 | 14 | 3 |
| Phone | 2171 | 107 | 217 | 241 |
| **前景合计** | **6934** | **337** | **677** | **834** |

数据下载：[域内训练/验证/测试集](https://pan.baidu.com/s/1n5prww9grhy6YRzcZNGTsQ)（提取码 `9799`）；[12 外柜永久测试集](https://pan.baidu.com/s/1veE8oSq9p8ysVxj6s3NmRw)（提取码 `9799`）。这两个资源仅是 ROI 检测数据，不包含下文提到的不公开 SKU 开发集。

当前 RGB 主线为 e140/e150/e160 权重融合模型。六类域内 400 图 mAP50 为 **0.6633**；域外 469 图评测在排除含 Irregular 真值的 3 帧后，以 466 图计算的 mAP50 为 **0.5942**。评测口径和完整指标见 [ROI 捕获模型训练](roi_detection/README.md)。

### SKU 身份匹配

SKU 标准图库与实时裁切的 ROI 分属不同图像域。内部开发数据包含 561 张标准图、5429 张 AOI 图；初始划出 1500 张 AOI 作同柜留出测试，其余 3929 张用于训练。去重、清洗后的有效测试数应以对应评测清单为准。训练样本为 ROI anchor、同 SKU 标准图 positive、异 SKU 标准图 negative 的三元组，负例按普通错误 SKU 与易混 SKU 各 50% 采样。**该开发集属于公司的数据资产，不对外分享；公开的仅是方法和经审核的汇总指标。**

DINOv3-S/16 冻结基座，仅在最后 4 个 Transformer block 的合并 QKV 线性层注入 LoRA（rank 8、alpha 16、dropout 0.1；可训练参数 49,152）。采用**对称跨域多正样本 InfoNCE（ROI→标准图、标准图→ROI）**，只对跨域配对计算损失。强增强对原图等比例缩放、白色填充后，依次采样水平翻转 50%、亮度/对比度或 Gamma 60%、高斯或运动模糊 15%、JPEG 压缩 10%；每图预生成 4 个版本供训练抽取。

推理时，稳定 SKU 图库的标准图特征、聚合中心和共享协方差可预计算并常驻内存；新增图库或切换特征权重时必须重新拟合，不能复用旧矩阵。以下是 80k LoRA EMA 阶段在**同柜留出集**上的后处理消融：

| 匹配方式 | Top1 | Top5 | Top10 | Top20 | Macro Top1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原图 CLS 单图匹配 | 95.92% | 98.73% | 99.33% | 99.67% | 93.25% |
| 四路 TTA CLS + 中心余弦 | 96.25% | 99.20% | 99.53% | 99.80% | 94.06% |
| 四路 TTA CLS + 马氏距离 | 96.12% | 98.93% | 99.33% | 99.80% | 93.53% |
| 四路 TTA CLS + Patch Mean + 马氏距离 | **96.39%** | 99.13% | 99.46% | 99.73% | **94.27%** |

训练与评测限制见 [SKU 匹配模型训练](sku_matching/EXPERIMENTS_AND_FINDINGS.md)。

### 跨帧决策与结算

完整 Pipeline 结合时空位置和 DINO 外观特征建立商品实例，再聚合 SKU、拿取/放回和数量证据。结算策略分别评估**会话完整性、交易归属、SKU 身份、实例数量**四维；任一关键证据不足即转人工复核，而非直接扣费。V2.1 在 64 条已审阅开发视频中产生 15 条影子结算建议，其中 14 条正确；这是开发回放的条件准确数，不代表新柜盲测成绩。规则见 [结算策略](pipeline/settlement/implementation/perception_stack/SETTLEMENT_V2.md)。

项目模块还包括手部识别训练与运动图融合探索；运动图路线目前没有在完整库复测中超过 RGB ROI 主线。

## 目录

```text
vending_cabinet_product_recognition/
├── roi_dataset/          标注工作台、规则和数据位置
├── roi_detection/        训练/测试代码、融合 ROI 权重与报告
├── sku_matching/         LoRA 训练与测试代码、当前匹配资产
├── hand_detection/       手部识别代码与当前推理权重
├── pipeline/             视频输入、决策与结算策略、统一入口
└── motion_experiments/   运动融合实验代码与结果说明
```

## 数据准备

- ROI 六类域内数据放到 `roi_dataset/datasets/roi_6class_domain_fixed400test200val_20261123/`；域外数据放到同级 `roi_external_test_469imgs_20261123/`。目录须含 `dataset.yaml`、`images/`、`labels/` 和对应导出清单。
- SKU 商品标准图和 ROI 属于不分享的内部开发集；获授权使用时放到 `sku_matching/datasets/min_dataset_UBao_37102020/`，三元组清单放在 `sku_matching/config/aoi_finetune_v1/`。
- 新柜源视频放在 `roi_dataset/videos/<柜号>/`，视频推理输入放在 `pipeline/input_videos/`；运行时也可显式传入路径。
- 柜内 ROI 多边形放在 `roi_dataset/resources/cabinet_rois/`，或在推理时通过 `--roi` 指定。

`sku_shape_priors.csv` 只有表头；如需启用形状先验，须先根据实际 SKU 库填写并审核。

## 模型与入口

ROI 的 `current_fused_rgb.pt` 由 e140/e150/e160 阶段权重融合得到；该文件不是三个独立权重。

在项目根目录运行：

```bash
python "roi_detection/training/test_roi_weight.py" --data "roi_dataset/datasets/roi_6class_domain_fixed400test200val_20261123/dataset.yaml"
python "roi_detection/training/train_yolo_detector.py" --data "roi_dataset/datasets/roi_6class_domain_fixed400test200val_20261123/dataset.yaml" --model "roi_detection/artifacts/weights/current_fused_rgb.pt" --name roi_finetune --epochs 40 --imgsz 640 --batch 16 --device 0
python "roi_dataset/annotation/aoi_system/workbench.py"
python "sku_matching/test_sku_matcher.py" --help
python "pipeline/run.py" --video "pipeline/input_videos/example.mp4" --roi "pipeline/assets/rois/example_main.json" --device cuda:0
```

标注工作台可以直接识别 `videos/<柜号>/*.mp4`；无原始订单表时仍可逐柜抽帧。原始数据缺席时，训练库浏览页会提示缺少 manifest。ROI 训练示例从现有融合权重继续微调；若希望从预训练模型重新训练，应另行提供相应预训练权重并通过 `--model` 指定。SKU 测试需补充 query 清单和图片。

完整 Pipeline 需要对应的 ROI、SKU 与手部推理资产。形状重排默认关闭，形状表空白时不会产生可用的 SKU 形状先验。结算结果属于影子建议，不用于自动扣费。

依赖与环境说明见 [ENVIRONMENT.md](ENVIRONMENT.md)，各板块的说明文件位于对应子目录。
