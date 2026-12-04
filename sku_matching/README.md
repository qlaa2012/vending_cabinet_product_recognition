# SKU 匹配模型训练

本工程测试不从完整 Pipeline 导入模块；推理原语位于本目录 `runtime/perception/`。训练路线和结果见 `EXPERIMENTS_AND_FINDINGS.md`。

主线使用 DINOv3-S/16 基座、80k LoRA EMA 和四视图 CLS/Patch 马氏距离匹配器。训练实现位于 `finetuning/`，推理复用模块位于 `runtime/perception/`。`artifacts/weights/` 存放当前推理所需的基座、LoRA 和匹配器。

SKU 开发集属于公司的数据资产，不对外分享。获授权使用该数据时，图像放在 `datasets/min_dataset_UBao_37102020/`，索引清单放在 `config/aoi_finetune_v1/`，或给训练入口显式传 `--dataset-root` 与 `--triplets`；没有该数据无法复现训练与留出评测。SKU 形状先验 CSV 只保留表头，需按实际图库审核后填写；主线默认不按形状重排。当前马氏距离匹配器仅覆盖其训练时的 SKU 图库，新 SKU 不能直接映射成已知身份。
