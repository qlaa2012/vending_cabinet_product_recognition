# 独立运动分支中层融合实验

本实验使用与 `run_paired_exp2.py` 相同的 948/198/397/459 张配对样本、相同 12 epoch 预算和训练超参数。对照是已有 RGB 与直接四通道权重；不修改主训练工程。

## 结构

1. 预训练 YOLO26m 的 RGB 输入与主干保持原生三通道。
2. 单通道相邻帧差经过四层轻量卷积，分别得到 stride 8 与 stride 16 特征。
3. 在 RGB 主干第 4、6 层输出上分别加入运动残差。空间门由对应 RGB 特征与运动特征共同预测；残差经 `tanh` 和 0.2 系数限制幅度。投影层零初始化，因此模型起点与 RGB 权重完全等价。
4. 若第 4 通道整张图为零，对应样本的运动残差强制为零。训练的运动模态 dropout 本轮设为 0，单独隔离融合结构的影响。

预训练 80 类和训练 6 类两种结构均已用随机输入核验，初始化输出与原生 RGB 模型最大绝对差为 0。1 epoch 冒烟测试验证了四通道加载、反向传播、验证与权重保存。冒烟测试的单轮学习率调度与完整 12 epoch 不同，不能参与性能比较。

## 运行

在 WSL `wsl_imgseg` 环境下：

```bash
python -B product_capture/experiments/roi_motionmap/train_midfusion.py check
python -B product_capture/experiments/roi_motionmap/train_midfusion.py train --epochs 12 --name exp3_midfusion_p3p4_12e_seed20261130
```

结果目录：`paired_exp2_20261130/runs/exp3_midfusion_p3p4_12e_seed20261130/`。

## 判断口径

先用验证集六类 mAP 做初筛。完成后以域内、域外测试上**前五类合并的商品 ROI AP50**和**相同商品召回率时的误检数**判断融合是否有价值，并单独查看 Cuboid、Phone 与低运动分位。测试集不用于调门控和学习率。若中层融合仍损失大量商品召回，再考虑训练时模态 dropout 或更完整的双流结构。
