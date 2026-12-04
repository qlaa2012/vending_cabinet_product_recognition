# 环境配置

项目使用 Python、PyTorch、Ultralytics、OpenCV 与 Albumentations 运行 ROI 检测；SKU 匹配还依赖 timm、safetensors、scikit-learn、SciPy 与 Pillow；标注工作台需要 Tkinter 图形界面。PyTorch/CUDA 应按实际显卡和驱动安装兼容版本。历史 ROI 训练环境包括 Python 3.9.23、PyTorch 2.7.1+cu128、Ultralytics 8.4.199 与 Albumentations 2.0.8。

```bash
conda create -n retail_roi python=3.9 -y
conda activate retail_roi
# 先安装适合本机 GPU 的 torch 与 torchvision
python -m pip install "ultralytics==8.4.199" "albumentations==2.0.8" opencv-python pillow pyyaml timm safetensors scikit-learn scipy pandas
python -c "import torch, ultralytics, cv2, timm, safetensors, albumentations; print(torch.__version__, torch.cuda.is_available())"
```

从 `vending_cabinet_product_recognition/` 根目录执行入口的 `--help` 可检查参数，不会启动训练：

```bash
python "roi_detection/training/train_yolo_detector.py" --help
python "roi_detection/training/test_roi_weight.py" --help
python "sku_matching/test_sku_matcher.py" --help
python "pipeline/run.py" --help
```

数据放置位置见根目录 README。SKU 训练需要包含图片路径的三元组 CSV，SKU 测试需要 query 清单，现有马氏距离匹配器对应其已训练的 SKU 类别。新的 SKU 库需重新制作图库匹配器与形状映射。
