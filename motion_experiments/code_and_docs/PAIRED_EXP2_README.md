# 运动通道实验：RGB 与 RGBM 配对对照

原始六类快照为 `roi_6class_domain_fixed400test200val_20261123`，外部隔离快照为 `roi_external_test_reviewed_20261123`。`prepare_exp2.py` 按完整视频抽取训练样本，保证视频 ID 不跨划分。源帧号漂移经前后 40 帧搜索修正 815 帧；21 帧无法严格对齐而排除。最终成对可用：train 948、val 198、域内 test 397、域外 test 459。另有 2 帧为视频首帧，运动图置零并标记 `warmup_no_history`。

运动图由目标源帧和前一源帧转灰度后做 `cv2.absdiff`，再做 3×3 高斯平滑。没有使用 Canny、背景建模、开门清零或特征差分。

`run_paired_exp2.py prepare` 构建成对的 RGB 与 RGBM 数据。两臂从同一 `yolo26m.pt` 初始化；四通道首层 RGB 核复制预训练权重，运动核置零。空间增强同步作用于全部通道，禁用会让两臂不对等的色彩增强。固定 640、batch 4、AdamW、相同 seed 和 epoch 预算。验证集用于模型选择，内外测试集留到方案固定后再评估。

在 WSL `wsl_imgseg` 环境执行：

```bash
python -B product_capture/experiments/roi_motionmap/run_paired_exp2.py prepare
python -B product_capture/experiments/roi_motionmap/run_paired_exp2.py train --kind rgb --epochs 12 --batch 4
python -B product_capture/experiments/roi_motionmap/run_paired_exp2.py train --kind rgba --epochs 12 --batch 4
```

输出目录：`paired_exp2_20261130/runs/`。先比较验证集各类别 P/R/mAP 与静态背景误检，再决定是否扩大样本。12 epoch 只用于架构筛选，不能替代充分收敛的结论。
