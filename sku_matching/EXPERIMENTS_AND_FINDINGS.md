# SKU 匹配实验结论

## 当前保留的主线

- DINOv3-S/16 冻结基座，在末端 Transformer blocks 上进行 LoRA 微调。
- AOI、同 SKU 05 标准图、异 SKU hard negative 组成训练样本；InfoNCE 版本只对 AOI↔05 跨域正负对施加对比损失。
- 推理使用多视图特征聚合与基于 05 图库重新拟合的共享马氏距离矩阵。每个测试版本应使用其对应图库重算中心与协方差，不能复用其他测试集或旧图库的矩阵。
- 泛化结论以独立柜测试为准；训练留出集用于训练进展和权重筛选，不能替代外部柜验证。

## 已确认的结果

- 未微调 DINO 的初始 SKU Top1 约 47%；加入去噪、多路 TTA 与聚合中心向量后，旧 pipeline Top1 提升约 15%。
- 构建 AOI 正例及易混负例训练对并进行 LoRA 微调后，单张 AOI SKU Top1 达约 95%。一次强增强、显式跨域 InfoNCE 的 32k EMA 实验在对应留出测试上达到 95.72% Top1。
- 当前主线采用 80k LoRA EMA、四视图 CLS/Patch 聚合及共享马氏图库。以上 32k 数字属于早期实验，不能直接视为 80k 或外部柜成绩。

这些是不同数据版本和评测阶段的开发结果，不能据此声称所有新柜 SKU 均有 95% 准确率。详细分 SKU 指标与外测表应以对应实验报告为准。

## 保留入口

- 通用 LoRA 训练：`finetuning/train_lora_supcon.py`
- 显式跨域 InfoNCE 续训：`finetuning/train_lora_cross_domain_continuation.py`
- 损失实现核验：`finetuning/verify_cross_domain_infonce.py`
- 通用 SKU 测试：工程根目录 `test_sku_matcher.py`

早期 ROI head、Ridge/MLP、单特征池化和固定 step 对比的定量结论只保留在本页和相应项目报告。
