# 模型视频解析

工作台第 **5 页“模型视频解析”** 复用现有 `perception_stack`：六类ROI、手部状态、DINOv3 LoRA + 马氏距离SKU匹配、时序追踪与完整逐帧文本。Phone不进入SKU匹配，商品形状不重排SKU。

## GUI操作

1. 从 `vending_cabinet_product_recognition/` 运行 `python "roi_dataset/annotation/aoi_system/workbench.py"` 并切到第5页。
2. 视频放入 `roi_dataset/videos/`，可按柜号建子目录；也可浏览其他输入目录。点击“刷新视频”。支持mp4/avi/mov/mkv/m4v/wmv/webm/ts，实际可解码性由OpenCV决定。
3. 选择权重，默认列表读取 `roi_detection/artifacts/weights/` 顶层PT文件，默认选当前完整管线配置的融合权重。可浏览其他位置。须为当前六类及顺序：Cylinder / Cuboid / Pouch / Flat_Pack / Irregular / Phone；旧双类、COCO或手部权重会被拒绝。
4. Ctrl/Shift多选同柜同机位视频，选择对应ROI JSON，点击“赋给选中视频”。也可使用第1页当前柜ROI。不同柜子分别赋对应ROI；分辨率相同不代表同一视角。
5. 新视频可点“绘制/检查 ROI”，默认中间帧，可拖动时间轴，左键加顶点、右键撤销或清空重画。沿柜内固定背景描边。保存为独立JSON并赋给选中视频，不覆盖原柜子ROI。
6. 设备填0或cpu。默认商品阈值0.15、手部阈值0.25、检测尺寸960、帧批量4、ROI批量4、SKU最低分-2000。SKU分数为负马氏距离平方，不是概率；低于阈值为unknown。显存不足先将两个批量降为1。
7. 点“解析选中视频”或“解析目录全部视频”。后台显示进度和日志，可停止；已完成视频保留。与第4页后台任务互斥。使用启动工作台的Python环境及现有torch/ultralytics/timm/safetensors等依赖。
8. 完成后选视频点“打开选中文本”或“打开带框视频”；“打开本次结果”进入本批输出目录。一次解析自动生成文本和带框视频，无需另开终端。每次新建时间戳目录，不覆盖旧输出。

## 路径约定

| 路径 | 用途 |
|---|---|
| `roi_dataset/videos/` | 输入视频，可建子目录 |
| `roi_detection/artifacts/weights/` | 默认ROI权重位置 |
| `pipeline/settlement/implementation/perception_stack/configs/default.json` | 手部、DINO、LoRA、SKU库等默认资产配置 |
| `roi_dataset/resources/cabinet_rois/` | 已有柜子/机位ROI |
| `roi_dataset/resources/video_analysis_settings/rois/` | 本栏目为新视频绘制的ROI |
| `roi_dataset/resources/video_analysis_settings/settings.json` | 上次参数、路径和逐视频ROI关系；赋ROI/开始时保存 |
| `roi_dataset/runs/video_analysis/<批次时间戳>/` | 默认输出，可修改 |

每批包含 `request.json` 和 `batch_manifest.json`，记录来源、权重、ROI、逐视频状态和文本位置。每个视频单独存放：

```text
001_<视频名>/
  perception.txt              # 完整时间戳感知文本
  annotated.mp4               # 原视频上叠加商品/手机/手部框和柜区轮廓
  annotated.render.json       # 视频编码、帧数与时间对齐核验记录
  frames.jsonl                # 原始逐帧感知
  tracked_frames.jsonl        # 关联后的逐帧感知
  rois/                       # 商品裁剪图
  perception_metadata.json    # 来源、资产哈希、时间基准
  effective_config.json       # 本次实际配置
  summary.json                # 完成状态/解码统计
  ...                         # 现有轨迹、事件、影子策略诊断
```

文本包括商品/手机框、形状、区域、SKU Top1或unknown、手部位置及事件。时间以**截取源帧时刻**为准，不用推理完成时刻。门状态无观测为unavailable。附带策略输出仅为研究诊断，本栏同时交付感知文本和带框视频。

批次清单逐视频状态 `completed` 表示文本和视频都完成；`render_failed` 表示文本已完成但视频生成失败，仍可打开文本并查看日志。中断局部文件不能当完整结果。解码帧数异常在摘要与批次清单中保留 `decode_warning`。原视频不会修改，解析结果不会自动写入预标草稿或训练库。移动视频后需重新指定ROI。

## 命令行

```powershell
python "roi_dataset/annotation/aoi_system/video_analysis.py" --video "roi_dataset/videos/example.mp4" --roi "roi_dataset/resources/cabinet_rois/example_main.json" --weights "roi_detection/artifacts/weights/current_fused_rgb.pt" --device 0
```

追加 `--check-only` 只验证输入、ROI几何和资产，不加载模型、不写结果。GUI调用同脚本的 `--request` 接口。

## 带框视频显示与时间对齐

- 黄色轮廓：柜内ROI边界，只绘制轮廓；手机为蓝框，SKU有效匹配商品为绿框，unknown商品为橙框，柜内过滤目标为灰框；手部按所在区域着色。
- 商品标签显示实例ID、检测形状、置信度、所在区域和通过相似度阈值的SKU Top1/名称。低相似度候选只显示unknown，不显示被拒绝的原始SKU猜测。手机不匹配SKU。
- 左上角显示源视频时间戳、帧号、目标数量和当帧手部事件。所有框直接取同帧的 `tracked_frames.jsonl`，按frame_index回贴；不会因SKU推理耗时把结果画到后续帧，也不将上一帧框延用到缺失帧。
- 输出保留源视频分辨率、逐帧数量和标称FPS。当前OpenCV输出为**无音频、恒定帧率MP4（mp4v）**；若输入是可变帧率，播放时间按标称FPS重建，原始逐帧PTS仍保留在画面时间标签及文本中。
- 视频生成完成后会重新解码，核验帧数、分辨率和FPS；缺帧、时间不匹配或ROI在推理后被修改会明确报错。渲染失败不会删除已完成文本；未完成MP4不视为交付结果。

已有完整解析结果也可以直接补做视频，无需再次加载模型：

```powershell
python "roi_dataset/annotation/aoi_system/video_analysis_render.py" --result-dir "roi_dataset/runs/video_analysis/<批次>/<序号_视频名>"
```

只适用于包含完整summary.json和tracked_frames.jsonl的结果目录；源视频和原ROI须仍在原位置。默认生成annotated.mp4，若已存在，使用--output指定新的MP4路径。

## 逐帧检查与抽帧（第5页）

1. 解析完成后，在列表中选一个视频，点击“逐帧检查 / 抽帧”。无需用系统播放器逐帧定位。
2. 使用“上一帧 / 下一帧”或左右方向键逐帧查看；时间轴松开后定位，输入帧号可精确跳转，首末帧可直接进入。帧号从0开始。右侧显示该帧商品、手机、手部、SKU、坐标、事件及源时间的完整预测JSON。
3. 勾选/取消“显示预测框”对照原图；“原始尺寸（可滚动）”可按原分辨率检查细节，否则自适应窗口。
4. “保存当前帧”导出当前帧。“按设置抽帧”支持起止帧、每N帧取1张；默认间隔1，即逐帧全部导出，起止帧均包含。内容可选带框图、原图或两者。
5. 默认输出到单视频解析目录下的review_frames/frames_<时间戳>/，也可选择其他输出根目录。每张JPG文件名包含源帧号和毫秒时间戳；frames.jsonl保存每张图片对应的完整预测及精确源时间，frame_manifest.json记录范围、间隔和完成/中断状态。按后台进度可停止导出，保留已导出图片。
6. 重启工作台后也可点“打开历史解析结果”，选择包含summary.json和tracked_frames.jsonl的单视频解析目录。原视频与原ROI文件需要仍在原位置。文本解析完成即可检查，不依赖annotated.mp4是否编码成功。

此功能复用同一套绘框与图片写入方法，仅从源视频读取指定帧，并关联已有逐帧预测，**不重新推理、不修改预测、不自动进入标注或训练库**。不会用附近帧替代读取失败的目标帧；帧号、源时间或ROI版本不匹配会报错。大视频按预测文件偏移索引读取，不把所有图片载入内存。


## 视觉运动证据

`shadow` 只记录运动诊断，不改变商品候选权重；`soft` 在可靠地判定为静态背景候选时，降低该候选的证据权重；`off` 关闭运动分析。运动分数不是概率，测量不可靠时不会据此判定商品为静态背景。三个模式都不修改 SKU 匹配结果。
