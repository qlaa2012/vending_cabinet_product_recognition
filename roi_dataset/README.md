# ROI 捕获数据集及标注系统

本板块保留标注工作台及六类标注规则。正式类为 Cylinder、Cuboid、Pouch、Flat_Pack、Irregular、Phone；人工审核还可使用 other_products，导出训练时只过滤该类框。标注对象是手持或移动中的商品和手机，不框静态货架商品。细则见 `annotation/aoi_system/PHASE2_ANNOTATION_RULES.md`。

域内与域外冻结数据分别放入 `datasets/` 的两个同名子目录。新视频按 `videos/<柜号>/*.mp4` 放置。运行 `python "roi_dataset/annotation/aoi_system/workbench.py"` 可抽帧、标注和审核。没有原始订单表也能读取按柜号组织的本地视频。外测柜隔离配置在 `annotation/aoi_system/permanent_external_test_cabinets.json`；导入数据后须按实际隔离名单填写。
