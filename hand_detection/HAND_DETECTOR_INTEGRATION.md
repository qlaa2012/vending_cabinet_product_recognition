# 手部检测交接与感知接入（2026-11-12）

## 交接包审视

来源为 `hand_baseline/handoff_UBAO_20261112.zip`，约 109 MB、263 个归档条目。`weights/` 有 4 个 YOLO 检测权重；`models/` 另有 SKU 与帧质量模型；`configs/` 保存训练参数和指标；`samples/`、`outputs/` 是样例和历史结果；`repo_patch/` 是同事的轨迹、事件等代码。这是模型与推理交接包，并非可直接合并到本工程训练库的逐帧人工标注集。检测模型的输入输出如下：

| 权重 | 输入 | 输出类别 | 原交接用途 |
| --- | --- | --- | --- |
| `01_hand_det_count_r3_lr1e3.pt` | 1280×720 整帧，推理 `imgsz=640` | `hand` | 件数链路 |
| `02_hand_det_traj_cabinet_ft2.pt` | 1280×720 整帧，推理 `imgsz=640` | `hand` | 手轨迹与区域事件 |
| `03_product_handcrop_v2_deploy_full.pt` | 以手框为中心的 640×640 裁图 | `product` | 手边商品检测 |
| `04_product_fullframe_ff_coco.pt` | 整帧，推理 `imgsz=1280` | `product/reflection/mobile_phone` | 同事的全帧商品链路 |

本工程已有商品/手机检测器，因此只接入 **02 手部轨迹权重**。其 YOLO 输出是每帧 `hand` 的 `xyxy` 框和检测置信度，权重不直接输出“伸入/伸出”、手 ID、指尖坐标或 SKU。交接包的完整 `hand_track_v6.py` 还做了离线物理手拼接和较多柜型相关的过滤；本工程第一版只接入检测与轻量在线轨迹，**不沿用同事的 124 视频件数指标**。

已校验 02 权重的 MD5 为 `b9d93aa46c280949a193bc0efa19573c`，拷贝到 `product_capture/weights/handoff/hand_det_traj_cabinet_ft2.pt`。在包内 `sample_full.jpg` 上用 CPU、`conf=0.25`、`iou=0.7`、`imgsz=640` 推理，检出 2 个 `hand` 框。交接文档指出，02 权重引用的 291 张验证帧有 124 张与其训练帧重合，因此其报告的验证 mAP 不能作为本工程样本外指标。

## 当前接入方式

`run.py` 完成原有商品检测和 SKU 匹配后，自动运行 [hand_perception.py](hand_perception.py) 对**同一源视频**逐帧做手检测。默认在 CPU 运行，避免占用正在训练的 GPU；训练结束后可通过 `--hand-device 0` 改用 GPU。它读取已有 `frames.jsonl` 中的源帧号和时间戳，按帧号对齐图像，写回手部结果。商品 ROI 与 SKU 的原始捕获时间戳保持不变。

区域来自本视频视角对应的柜内多边形 JSON。手框**顶边中点**作为指尖代理，用多边形带符号距离和 12 px 滞回判断 `Z_shelf`（柜内）、`Z_trans`（临界区）、`Z_out`（柜外）；720p 时柜外/临界区分界约为 y=500，其他高度等比缩放。相邻手框由在线空间匹配保持短轨迹 `track_id`，连续 2 帧确认跨越柜内边界后输出 `enter_cabinet` 或 `exit_cabinet`。事件保留首次观察到变化的**源帧号/时间戳**，另记确认帧号。`track_id` 不等于稳定的物理手身份。

每帧 JSON 新增：

```json
{
  "hands": [{"track_id": 1, "identity_scope": "online_track_only",
             "bbox_xyxy": [450, 590, 580, 660],
             "anchor_xy": [515.0, 590.0], "anchor_type": "bbox_top_center",
             "zone": "Z_out", "zone_label": "柜外", "detector_confidence": 0.80}],
  "hand_events": [{"type": "enter_cabinet", "track_id": 1,
                   "from_zone": "Z_trans", "to_zone": "Z_shelf",
                   "frame_index": 30, "timestamp_s": 1.51,
                   "confirmed_at_frame_index": 31,
                   "inferred_through_occlusion": false}],
  "hand_status": "detected"
}
```

没有手时 `hands=[]`、`hand_events=[]`、`hand_status="none_detected"`。可读文本、GUI 源视频叠框和离线合成视频也显示手框、区域、轨迹 ID 和出入事件；既有商品 `observations` 格式不变。

## 使用与验证

新视频使用 [analyze_video_to_text.py](analyze_video_to_text.py) 或 `run.py`，默认启用手部。可传 `--hand-weights`、`--hand-conf`、`--hand-device`；`run.py --skip-hand` 可生成兼容旧格式的结果。已解析的旧视频可以只补手部，不重跑商品和 SKU：

```powershell
python product_capture/video_demo/hand_perception.py `
  --results product_capture/video_demo/outputs/20260310004658252028019280076809 `
  --device cpu
```

24 帧 CPU 小测输出 21 个逐帧手框；这段视频开头没有穿越柜内边界，所以无出入事件。合成跨区轨迹测试得到各一次 `enter_cabinet` 和 `exit_cabinet`，事件源时间戳与确认帧分开记录。完整 892 帧视频在 CPU 上约 35.7 秒完成手部补录：1288 个逐帧手框、6 次伸入、6 次伸出。这些是**模型输出数量，不是经人工核验的准确率**。结果保存在原演示目录的 `frames.jsonl`、`perception.txt` 与 `summary.json`；外部文本和 0.5 倍速 MP4 也已重建。可查看 [hand_exit_event_preview.jpg](outputs/20260310004658252028019280076809/hand_exit_event_preview.jpg) 复核其中一次出柜边界事件。

## 边界

这一步只报告**手部位置及其跨越柜内区域**。手进入柜内不等于拿取，离开柜内不等于拿走；门状态、拿取/放回和结算尚未推断。顶边中点只是指尖代理，遮挡或轨迹 ID 断裂可能让事件漏报；完整演示中确有一次伸入用 T2 编号、伸出时变为 T7。此版不做交接包中的离线物理手拼接，也不把缺失帧推断成出入事件，不能按 `track_id` 配对出入事件。换柜或换视角时必须使用对应的区域 JSON，且应按视频级留出评估出入事件的 precision/recall 后再用于决策。
