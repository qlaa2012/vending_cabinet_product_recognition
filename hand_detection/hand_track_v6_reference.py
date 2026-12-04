# -*- coding: utf-8 -*-
"""
阶段 A（手部区域判定） + 阶段 B（手部跟踪）一体化脚本
=====================================================================
技术栈：ultralytics 8.4.182 内置 ByteTrack（真 ByteTrack），Windows 零编译依赖。

架构：在线逐帧 + 离线轨迹拼接
----------------------------------------------------------------------
在线阶段（逐帧）：检测 → 框合并 → ByteTrack → 记录每条 track 的观测点
离线阶段（整片）：把 track 拼成"物理手" → 重算区域事件 → 统计进出次数

为什么必须离线拼接
  在线做"接回"必然有歧义：手在柜内被遮挡 30 帧后重新出现时，
  新 track 的位置可能同时接近两只候选手，在线无从判断。
  但离线看全片就能判断——消失时在柜内高处的、重新出现时也在柜内高处的，
  是同一只手；消失时在画面下方的、重新出现时也在下方的，是另一只。

本脚本解决的三个具体问题
----------------------------------------------------------------------
① 同一只手被检出多个框 / 距离太近 / 重叠度过高 → 框合并
   合并发生在**送入 tracker 之前**（逐帧空间去重），保证 tracker 看到
   "一只手 = 一个框"，从源头避免同一只手被分配到多个 track_id。
   判定规则（与 tools/box
   _merge.py 同源，另加一条防误伤护栏）：
     a. IoU >= merge_iou                          → 同一个框的重复检测
     b. 中心距 <= merge_dist_ratio × min(短边)      → 距离过近
        且 合并后面积 <= merge_max_area_ratio × 较大框面积
        （护栏：两只手本来就靠得近时不误并；实测 r2 标注里 67% 的近框是两只真手）
   模式 mode：union（取外接矩形，锚点更准）/ best（只留置信度最高）/ none
   tracker 之后再做一次**同帧 track 级去重**：重复者记 DUP、不另建记录。

② 手进柜被遮挡后再出来变成新编号 → 离线轨迹拼接
   ByteTrack 的 track_buffer 只能兜住短遮挡；长遮挡必然分裂。
   本脚本用**最小代价全局匹配**把 track 拼成物理手：
     cost = 距离(封顶) + 时间间隔惩罚 + 区域亲和度 + 速度合理性惩罚
   每条 track 最多一个前驱、一个后继 → 形成若干条链 = 若干只物理手。

③ 区域判定锚点修正（关键）
   原实现用「框底中点」（手腕）判定区域。手从下往上伸进货架时，
   手腕在货架线**下方** → 大量真手被判成 Z_trans，Z_shelf 事件几乎丢失。
   现改为用**框顶（指尖）**判定（--anchor-mode top）：
   伸柜取货时手在检测框的上端，指尖越过货架线才算真的伸进柜里。
   这也修正了拼接距离——之前用框中心时，手臂框的中心落在货架线下方，
   导致"柜内消失、柜内重现"的两段轨迹被算成距离过远而接不回来。

④ 手持物（手机/瓶子）误检成手 → 可选过滤
   --filter-held 开启后，高瘦竖直且位于画面下半的框标记为 held_object 不计入手数。

区域模型
  Z_shelf  货架区：锚点落在 ROI 多边形内（手伸进货架深处）
  Z_trans  过渡区：ROI 外、且在 door_y（默认 500）之上
  Z_out    柜外/身体区：ROI 外、且在 door_y 之下
  滞回：多边形边界用带符号距离 + margin，边界带内保持原区，避免来回跳。

输出（output/handtrack_<video_id前8位>_<时间>/ 下）
  demo.mp4          带框视频：绿=Z_shelf 黄=Z_trans 灰=Z_out，框上标 H{hand_id}
  hand_summary.txt  物理手数 + 每只手编号 + 进出各区域次数 + 拿货(进柜)次数
  hand_summary.json 同上（机器可读）
  tracks.csv        逐帧逐手：frame_idx, hand_id, track_id, zone, ax, ay, conf
  events.csv        事件流：ENTER / EXIT（含遮挡期推断标记）
  hand_id_repair.csv 编号断裂报告：柜内断尾 → 柜内/柜口续段的匹配与否决理由
  crops/            （可选 --extract-crops）手上拿商品的 ROI 裁图
  --all 批量跑时额外产出 output/hand_summary_all.csv

硬约束提醒
  crops/ 里是**柜内实拍**素材（杂乱域），只能用于查询侧/消融评测，
  严禁拿去建白底特征库（sku_lib_white.npz）或微调特征骨干，否则是第二次数据泄漏。

用法
  python tools/hand_track.py                              # 随机一条
  python tools/hand_track.py --seed 7                      # 可复现
  python tools/hand_track.py --video-id <id>               # 指定片
  python tools/hand_track.py --all --limit 20              # 批量跑前 20 条
  python tools/hand_track.py --extract-crops --crop-per-hand 8
  python tools/hand_track.py --no-video                    # 只出统计不渲染
"""
import argparse
import csv
import json
import math
import os
import random
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

DS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = r"D:/cv/hand_baseline/runs/hand_cabinet_ft2/weights/best.pt"
ROI_JSON = os.path.join(DS, "03_roi_货柜分隔", "37102020.json")
DARK_MEAN = 40
# 面积门槛：以前是一刀切 0.5%（=4608px²，约 68×68），把「手伸进货架深处后变小」的
# 高置信框整段删掉，表现为画面里手明明在、框却突然消失（实测 20260311 视频 f41~51
# 连续 11 帧、conf 0.66~0.80 的框全被这道门槛吃掉）。改成分级：
#   面积 < floor          → 碎框，丢（约 33×33 以下，基本是噪点）
#   floor ≤ 面积 < small  → 只有 conf ≥ small_conf 才留（小手多半是远处/柜内深处，
#                          高置信说明确实检到了手，不该因为小就扔）
MIN_AREA_RATIO = 0.0012      # 绝对下限：约 1100px²
SMALL_AREA_RATIO = 0.005     # 小框区上限（原硬阈值）
SMALL_AREA_CONF = 0.35       # 小框区要求的最低置信度

COL = {
    "Z_shelf": (0, 180, 0),       # 绿
    "Z_trans": (0, 190, 255),     # 黄
    # 灰改品红：手收到柜外下方时背景是深色衣服+地板，灰色框在画面上几乎看不见，
    # 用户会以为"这一帧没检出"（实测 f463 灰虚线框肉眼不可辨）
    "Z_out":   (255, 0, 255),     # 品红
}
UNTRACKED_COL = (255, 210, 0)     # 未跟踪虚线：亮青，与三种实线框都区分得开
ZONES = ("Z_shelf", "Z_trans", "Z_out")


# ===================================================================== #
# 区域判定（阶段 A）
# ===================================================================== #
def load_roi():
    if not os.path.isfile(ROI_JSON):
        return None
    roi = json.load(open(ROI_JSON, encoding="utf-8"))
    return np.array(roi["shapes"][0]["points"], dtype=np.float32)


def zone_of(anchor, poly, door_y, prev, margin):
    """带滞回的区域判定。prev=上一帧区域（None 表示首次）。"""
    x, y = float(anchor[0]), float(anchor[1])
    if poly is not None:
        d = cv2.pointPolygonTest(poly, (x, y), True)   # >0 在多边形内，值为带符号距离
        if prev == "Z_shelf":
            inside = d > -margin                      # 已在货架区：明确出界才离开
        else:
            inside = d > margin                       # 不在货架区：明确入界才进入
        if inside:
            return "Z_shelf"
    if prev == "Z_out":
        return "Z_out" if y > door_y - margin else "Z_trans"
    return "Z_out" if y > door_y + margin else "Z_trans"


def box_center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def box_anchor(b, mode):
    """区域判定锚点。
    top    = 框顶中点（指尖）——推荐。伸柜取货时手在框的上端，
             指尖越过货架线才算真的伸进柜里；框中心会落在手臂中段而误判。
    center = 框中心
    bottom = 框底中点（手腕代理，旧行为）
    """
    if mode == "bottom":
        return ((b[0] + b[2]) / 2.0, b[3])
    if mode == "center":
        return box_center(b)
    return ((b[0] + b[2]) / 2.0, b[1])


def _near_anchors(xyxy, anchors, mode, gate, cur_idx=-1, lookback=3):
    """框的锚点是否紧邻最近几帧已跟踪手的锚点（用于小框的连续性门控）。

    anchors 为 [(frame_idx, x, y)]。gate<=0 或没有历史锚点（视频第一帧）时一律
    返回 False：小框必须"有来历"——凭空出现的小框绝大多数是货架商品、价签、反光。
    """
    if gate <= 0 or not anchors:
        return False
    ax, ay = box_anchor(xyxy, mode)
    g2 = gate * gate
    for (fi, px, py) in anchors:
        if cur_idx >= 0 and fi < cur_idx - lookback:
            continue
        if (ax - px) * (ax - px) + (ay - py) * (ay - py) <= g2:
            return True
    return False


def _rep_points(xyxy, mode):
    """小框的三个代表点：区域锚点 / 框心 / 框底心。

    v6.7 新增。只看锚点会把「手往货架深处/下方伸展」误判成静止：
    20260317… f285..289 手从货架层板往下伸，框是 (813,282,856,321)→(811,287,863,373)，
    框顶 y1 被层板压住几乎不动（282→287），框心却从 301 移到 330、框底从 321 移到 373。
    anchor=top 时三帧位移 <10px → 被判成"货架商品"整段丢弃，
    最后一次拿取就是这样丢的（用户看到的 f14s 附近 unknown）。
    """
    pts = [box_anchor(xyxy, mode), box_center(xyxy),
           ((xyxy[0] + xyxy[2]) / 2.0, xyxy[3])]
    return pts


def _moving_small(xyxy, hist, mode, min_move=10.0, max_move=200.0,
                  cur_idx=-1, lookback=3, multi=True):
    """小框的"运动性"门控：与最近几帧的**原始小框**相比，位置确实在变。

    为什么需要它 —— 破除锚点死锁：
    `_near_anchors` 的锚点只取自「已经画上框的手」，而小框要进画面又必须先有锚点。
    于是连续几帧都是小框时（手往柜外下方收回、离镜头越来越远，框自然变小），
    锚点被 lookback 清空 → 之后再小的框永远进不来 → **整段永久消失**。
    实测 demo 视频 f430..484 共 55 帧（2.8 秒）全丢，用户看到的"f463 没框"就是它。

    「在移动」本身就能区分手和货架商品误检：
      - 手：每帧位移 20~40px（实测 f462→f463 位移 31px）
      - 货架商品/价签/反光：位置几乎不动（位移 <5px 抖动）
    所以用"与最近历史小框的最小位移"判断：太小 = 静止物体，太大 = 跳变，中间 = 手。

    v6.7：判据从「单个锚点」扩到三个代表点（锚点/框心/框底），任一代表点
    充分移动即放行。原理同上：手伸进货架层板下方时框顶被压住不动，
    但框心与框底在动；只看锚点会把手当商品扔掉。
    """
    if not hist:
        return False
    cur_pts = _rep_points(xyxy, mode) if multi else [box_anchor(xyxy, mode)]
    best = 0.0
    for (cx_, cy_) in cur_pts:
        dmin = None                       # 该代表点与最近历史小框的最小位移
        for item in hist:
            fi, hbox = item[0], item[1]
            if cur_idx >= 0 and fi < cur_idx - lookback:
                continue
            for (hx_, hy_) in (_rep_points(hbox, mode) if multi
                               else [box_anchor(hbox, mode)]):
                d = ((cx_ - hx_) ** 2 + (cy_ - hy_) ** 2) ** 0.5
                if dmin is None or d < dmin:
                    dmin = d
        if dmin is not None and dmin > best:
            best = dmin                  # 取"最能证明在动"的那个代表点
    if best <= 0.0:
        return False
    return min_move <= best <= max_move


# ===================================================================== #
# 框合并（问题①）
# ===================================================================== #
def _iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-6)


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _short(b):
    return min(b[2] - b[0], b[3] - b[1])


def is_dup(a, b, iou_thr, dist_ratio, max_area_ratio):
    """a/b = (x1,y1,x2,y2)。True = 两者应视为同一只手。"""
    if _iou_xyxy(a, b) >= iou_thr:
        return True
    s = min(_short(a), _short(b))
    if s <= 0:
        return False
    ca, cb = box_center(a), box_center(b)
    d = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5
    if d > dist_ratio * s:
        # ③ 斜向贴边的两块（v6.4）：检测器会把一条伸出去的小臂拆成
        #    「手/手臂」+「手腕」两个框，两者沿手臂轴线斜向排开——不重叠、
        #    中心距也远，前两条规则都拦不住。
        #    实测 20260317…（1280×720 原图坐标）：
        #      f94  (648,268,743,434) 95×166  conf .86   ← 手 + 小臂
        #           (569,399,641,496) 72×97   conf .72   ← 手腕
        #      面积比 2.26，x 间隙仅 7px；ByteTrack 于是开了 tid17 / tid18
        #      两条 track，f97 起框变小只喂给 tid18 → 同一只手 f91-96 标 H1、
        #      f97 起标 H2。用户原话「右手的编号一直搞混」就是这一段。
        #    判据三条同时成立（否则不动）：
        #      a. 面积比 >= 1.6（一块是手臂+手，另一块是手腕）
        #      b. x、y 两个方向的间隙都 <= 12px（贴边；两只真手会分开更远）
        #      c. union 不至于把两个目标框成一大片（<= 2.6 × 较大框）
        #    反例校验：f205/f208 是左手+右手（x 间隙 56 / 17），不触发；
        #             f99-f106 两块面积比 1.2~1.57，也不触发。
        if os.environ.get("HT_NO_FRAG_MERGE"):
            return False
        aa, bb = _area(a), _area(b)
        big, small = (aa, bb) if aa >= bb else (bb, aa)
        if small <= 0 or big / small < 1.6:
            return False
        gx = max(a[0], b[0]) - min(a[2], b[2])
        gy = max(a[1], b[1]) - min(a[3], b[3])
        if gx > 12 or gy > 12:
            return False
        return _area(_union(a, b)) <= 3.0 * big
    if _area(_union(a, b)) > max_area_ratio * max(_area(a), _area(b), 1e-6):
        return False
    return True


def filter_false_dets(dets, W, H, min_ar=0.35, edge_px=24, edge_conf=0.22,
                      min_conf=0.0):
    """过滤检测器的误检框。

    判据（全部基于实测，见文件头说明）：
      ① 极端横向：ar = 高/宽 < min_ar → 薄条状，几乎必然是画面元素而非手
      ② 边缘低置信：框贴画面边缘(<edge_px) 且 conf < edge_conf → 边缘误检
      ③ 通用低置信：conf < min_conf → 兜底

    返回 (保留的框, 被丢弃数, 丢弃原因统计)
    """
    kept = []
    n_ar = n_edge = n_conf = 0
    for d in dets:
        x1, y1, x2, y2 = d["xyxy"]
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        c = float(d.get("conf", 0.0))
        if min_ar > 0 and h < min_ar * w:
            n_ar += 1
            continue
        if edge_px > 0 and edge_conf > 0:
            margin = min(x1, y1, W - x2, H - y2)
            if margin < edge_px and c < edge_conf:
                n_edge += 1
                continue
        if min_conf > 0 and c < min_conf:
            n_conf += 1
            continue
        kept.append(d)
    return kept, (n_ar + n_edge + n_conf), {"ar": n_ar, "edge": n_edge, "conf": n_conf}


def merge_dets(dets, iou_thr, dist_ratio, max_area_ratio, mode):
    """dets: [{'xyxy','conf'}] → 合并后列表（按 conf 降序处理，高分先占位）。

    合并要迭代到稳定：单遍贪心会漏掉"并完才够格"的一对。
    实测 20260317… f103：4 个框，第一遍把 3 个并成一个大框，剩下那个
    只在并完之后才满足「面积悬殊 + 有交集」，不回头比就漏了——
    于是同一只手留下两个框、两条 track，最后分到两个手号。
    """
    if mode == "none" or len(dets) < 2:
        return list(dets)
    cur = [{"xyxy": tuple(d["xyxy"]), "conf": d["conf"]}
           for d in sorted(dets, key=lambda x: -x["conf"])]
    for _ in range(6):
        kept, changed = [], False
        for d in cur:
            hit = -1
            for i, k in enumerate(kept):
                if is_dup(d["xyxy"], k["xyxy"], iou_thr, dist_ratio, max_area_ratio):
                    hit = i
                    break
            if hit < 0:
                kept.append({"xyxy": tuple(d["xyxy"]), "conf": d["conf"]})
            else:
                changed = True
                if mode == "union":
                    kept[hit]["xyxy"] = _union(kept[hit]["xyxy"], d["xyxy"])
                    kept[hit]["conf"] = max(kept[hit]["conf"], d["conf"])
                # mode == "best"：已按 conf 降序，先到的高分，丢弃当前框
        cur = kept
        if not changed or len(cur) < 2:
            break
    return cur


# ===================================================================== #
# 手持物过滤（问题④）
# ===================================================================== #
def is_held_object(xyxy, W, H, min_aspect, max_area):
    """高瘦竖直 + 面积小 + 位于画面下半 → 多半是手机/瓶子，不是手。"""
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    if w <= 2 or h <= 2:
        return False
    if h / w < min_aspect:
        return False
    if (w * h) / (W * H) > max_area:
        return False
    return (y1 + y2) / 2.0 / H > 0.58


# ===================================================================== #
# 离线轨迹拼接（问题②）
# ===================================================================== #
# 区域亲和度：负值 = 更可能是同一只手
AFFINITY = {
    ("Z_shelf", "Z_shelf"): -150.0,   # 柜内消失、柜内重现 → 几乎必然同一只
    ("Z_shelf", "Z_trans"): -60.0,    # 从柜里出来
    ("Z_shelf", "Z_out"):   40.0,
    ("Z_trans", "Z_shelf"): -60.0,    # 往柜里伸
    ("Z_trans", "Z_trans"): 0.0,
    ("Z_trans", "Z_out"):   30.0,
    ("Z_out", "Z_shelf"):  50.0,
    ("Z_out", "Z_trans"):  30.0,
    ("Z_out", "Z_out"):     0.0,
}

# 禁止的转移：手不会从身体区(Z_out)直接跳进货架深处，也不该反向跳
FORBIDDEN = {
    ("Z_out", "Z_shelf"),
    ("Z_shelf", "Z_out"),
}


class Track:
    """一条 ByteTrack 轨迹的观测集合。"""
    __slots__ = ("tid", "orig_tid", "obs", "max_conf", "first_f", "last_f",
                 "last_anchor", "last_zone", "first_anchor")

    def __init__(self, tid):
        self.tid = tid
        self.orig_tid = tid
        self.obs = []          # [(frame, xyxy, conf, anchor, zone)]
        self.max_conf = 0.0
        self.first_f = None
        self.last_f = None
        self.last_anchor = None
        self.last_zone = None
        self.first_anchor = None

    def add(self, frame, xyxy, conf, anchor, zone, orig_tid=None):
        self.obs.append((frame, xyxy, conf, anchor, zone,
                         self.orig_tid if orig_tid is None else orig_tid))
        self.max_conf = max(self.max_conf, conf)
        if self.first_f is None:
            self.first_f = frame
            self.first_anchor = anchor
        self.last_f = frame
        self.last_anchor = anchor
        self.last_zone = zone

    def resume_after(self, frame):
        """返回该 track 中第一帧 > frame 的观测。"""
        for o in self.obs:
            if o[0] > frame:
                return o
        return None

    def between(self, f0, f1):
        """返回帧号落在 [f0, f1] 内的观测。"""
        return [o for o in self.obs if f0 <= o[0] <= f1]

    def rebuild(self):
        """obs 被外部改过后，同步 first/last/anchor/zone/max_conf。"""
        self.obs.sort(key=lambda o: o[0])
        self.first_f = self.obs[0][0]
        self.first_anchor = self.obs[0][3]
        self.last_f = self.obs[-1][0]
        self.last_anchor = self.obs[-1][3]
        self.last_zone = self.obs[-1][4]
        self.max_conf = max(o[2] for o in self.obs)


def merge_sandwiched(tracks, max_gap=30, max_speed=12.0, max_dist=140.0):
    """把「整体落在另一条 track 空档内」的碎段并进去（v6.1 新增）。

    ## 为什么需要这个

    拼接的所有边都是**正序**关系（`b.first_f > a.last_f`）。但实测有一类
    碎片不是正序关系，而是**夹心**关系：

        原始 track X 的观测帧          { 215,        228,229,230,231,232 }
        ByteTrack 中途 ID 跳变出的 Y    {        223,227 }

    X 的跨度 215..232 **完全包住** Y，而 X 在 216..227 一帧都没有。
    于是 X→Y 违反 `b.first_f > a.last_f`，Y→X 也违反，两条永远接不上，
    f215 那一帧只能单列成一只新手 —— demo 里右手在 f215 突然变成 H2 就是这么来的。
    当时把它判成「身体误检」纯粹是运气，换成更长的片段就会一直错下去。

    这类碎片该**并入**而不是拼接：Y 就是 X 在那段空档里丢检的中间部分。

    ## 判据（四条同时满足，缺一不可）

    1. 区间被严格包含：`a.first_f < b.first_f and b.last_f < a.last_f`
    2. **a 在 [b.first_f, b.last_f] 内一帧观测都没有**（真空档）。
       这一条是安全阀：双手同时在场时 a 一直有框，绝不可能被误并。
    3. 空间连续：b 首帧挨着 a 的前一帧、b 末帧挨着 a 的后一帧（各自 <= max_dist）
    4. 时间紧凑：空档前后各 <= max_gap 帧，且按速率（px/帧）再卡一道 max_speed

    返回 (合并后的列表, 合并次数, 明细)。
    """
    cands = []
    for i, a in enumerate(tracks):
        if a.first_f is None:
            continue
        for j, b in enumerate(tracks):
            if i == j or b.first_f is None:
                continue
            # ① 严格包含
            if not (a.first_f < b.first_f and b.last_f < a.last_f):
                continue
            # ② a 在 b 的区间里必须完全无观测（真空档）
            if a.between(b.first_f, b.last_f):
                continue
            prev_o = next_o = None
            for o in a.obs:
                if o[0] < b.first_f:
                    prev_o = o
                elif o[0] > b.last_f and next_o is None:
                    next_o = o
            if prev_o is None or next_o is None:
                continue
            # ④ 时间紧凑 + ③ 空间连续
            gf, gb = b.first_f - prev_o[0], next_o[0] - b.last_f
            if gf > max_gap or gb > max_gap:
                continue
            d1 = math.hypot(prev_o[3][0] - b.first_anchor[0],
                            prev_o[3][1] - b.first_anchor[1])
            d2 = math.hypot(next_o[3][0] - b.last_anchor[0],
                            next_o[3][1] - b.last_anchor[1])
            if d1 > max_dist or d2 > max_dist:
                continue
            # 速率只在间隔够长时才有意义。相邻帧（gap=1）的 60px 位移是正常手速，
            # 拿 d/1 当"速率"去卡 max_speed 会把最紧的接续全部误杀
            # （实测 tid17 末帧→tid100001 次帧 只隔 1 帧、位移 61px 被拒）。
            if (gf >= 5 and d1 / gf > max_speed) or \
               (gb >= 5 and d2 / gb > max_speed):
                continue
            cands.append((d1 + d2, i, j))

    # 贪心：总位移最小的先并，避免「大轨先抢小轨」导致的错配
    cands.sort()
    dead = set()
    detail = []
    for tot, i, j in cands:
        if i in dead or j in dead:
            continue
        a, b = tracks[i], tracks[j]
        detail.append((a.tid, b.tid, b.first_f, b.last_f, len(b.obs), tot))
        # 只补 a 的空档，**a 自己的观测一律优先**
        # （曾经按 conf 去重：碎片的低层检测把 a 在 f218 的 Z_shelf 观测换成
        #   Z_trans，导致那次进柜整个消失，进柜 4→3。zone 是逐轨带滞回算的，
        #   跨轨替换会让 a 的连续区域序列断裂。）
        own = {o[0] for o in a.obs}
        a.obs.extend(o for o in b.obs if o[0] not in own)
        a.obs.sort(key=lambda o: o[0])
        a.rebuild()
        dead.add(j)
    out = [t for k, t in enumerate(tracks) if k not in dead]
    return out, len(detail), detail


def merge_overlap_short(tracks, max_short=6, max_dist=60.0):
    """把「与长轨时间重叠、位置几乎重合」的短轨并入长轨（v6.2 新增）。

    ## 为什么需要

    ByteTrack 在 track 未激活期会**为同一个检测反复建轨**。实测 demo 视频：

        f351  (815,272,847,318)c0.64  → 建 tid41（只活 3 帧 f351..353）
        f352  (817,263,856,337)c0.67  → 又建 tid42（活 55 帧 f352..407）
        两者重叠期间位置相差 <10px，明明是同一个框

    拼接的所有约束都要求时间不重叠，所以 41 和 42 **永远接不上**；而 41 虽然
    只有 3 帧，却抢走了"前面那条链的唯一接续者"这个位置（`succ` 只能有一个），
    于是 42 从零开始编号 → 一次伸手被切成 H1(41) + H2(42)，
    这条视频的进柜次数从 4 掉到 3（GT=4）。

    ## 判据（三条，缺一不可）

    1. 一条明显更短（`<= max_short` 帧），另一条更长
    2. 时间有重叠
    3. 重叠期间锚点距离中位数 `<= max_dist`（同一位置的重复检测）

    真双手同时在场时，位置不可能持续重合到 60px 以内；即使短暂交叉，
    也不会出现"一边只有 3 帧、另一边 55 帧"这种量级差。
    """
    if os.environ.get("HT_DBG_OVL"):
        print("  [ovl] 段表：" + " ".join(
            f"tid{t.tid}({len(t.obs)}帧 f{t.first_f}..{t.last_f})" for t in tracks))
    dead = set()
    detail = []
    order = sorted(range(len(tracks)), key=lambda i: -len(tracks[i].obs))
    for bi in order:
        if bi in dead:
            continue
        b = tracks[bi]
        if len(b.obs) <= max_short:
            continue
        for ai in range(len(tracks)):
            if ai == bi or ai in dead:
                continue
            a = tracks[ai]
            if len(a.obs) > max_short or a.first_f is None:
                continue
            # ② 时间重叠
            if a.last_f < b.first_f or b.last_f < a.first_f:
                continue
            # ③ 重叠期间位置重合
            ds = []
            for o in a.obs:
                cand = [oo for oo in b.obs if abs(oo[0] - o[0]) <= 2]
                if cand:
                    ds.append(min(math.hypot(oo[3][0] - o[3][0], oo[3][1] - o[3][1])
                                  for oo in cand))
            if not ds:
                continue
            ds.sort()
            if os.environ.get("HT_DBG_OVL"):
                print(f"    [ovl] tid{a.tid}({len(a.obs)}帧) vs tid{b.tid}({len(b.obs)}帧) "
                      f"重叠帧距中位={ds[len(ds)//2]:.0f}px 阈值{max_dist:.0f}")
            if ds[len(ds) // 2] > max_dist:
                continue
            detail.append((a.tid, b.tid, len(a.obs), a.first_f, a.last_f))
            # 合并：同帧只保留 conf 最高的一条，避免计数被重复统计
            b.obs.extend(a.obs)
            b.obs.sort(key=lambda o: (o[0], -o[2]))
            ded, seen = [], set()
            for o in b.obs:
                if o[0] in seen:
                    continue
                seen.add(o[0])
                ded.append(o)
            b.obs = ded
            b.rebuild()
            dead.add(ai)
    out = [t for k, t in enumerate(tracks) if k not in dead]
    return out, len(detail), detail


def _box_gap(b1, b2):
    """两框在 x / y 方向上的间隙（负值 = 该方向重叠的像素数）。"""
    return (max(b1[0], b2[0]) - min(b1[2], b2[2]),
            max(b1[1], b2[1]) - min(b1[3], b2[3]))


def _diag_arm_pair(b1, b2, max_gx=60.0, max_gy=30.0, max_ratio=2.6,
                   max_inter=0.30, max_fill=2.0):
    """同一帧的两个框是否「斜向贴边、属于同一条手臂」（手 + 小臂 / 手 + 手腕）。

    检测器对伸出的手臂经常给出两个框：一个是手，一个是小臂，两者**斜对角
    轻轻碰上**（交集只有几十个像素），既不是 IoU 重复框（is_dup ①），也不是
    居中贴近的重复框（is_dup ②）。v6.4 的 ③ 号规则要求面积比 >= 1.6，
    实测还有 1.2~1.4 的一类（手臂粗细均匀时），漏在外面。

    判据（四条同时成立）：
      1. 两个方向都贴得近：x 间隙 <= 60、y 间隙 <= 30
      2. 不能是"双正间隙"（那是对角分离的两块，可能真是两只手）
      3. 交集极小：inter / min(area) <= 0.30
         （大面积重叠 = 同一只手重复检测，该走 is_dup，不该走这里）
      4. 面积比 <= 2.6，并集不能过分松散（union <= 2.0 * 两者面积和）
    """
    gx, gy = _box_gap(b1, b2)
    if gx > max_gx or gy > max_gy:
        return False
    if gx > 0 and gy > 0:
        return False
    a1, a2 = _area(b1), _area(b2)
    if a1 <= 0 or a2 <= 0:
        return False
    if max(a1, a2) / min(a1, a2) > max_ratio:
        return False
    inter = max(0.0, -gx) * max(0.0, -gy)
    if inter / min(a1, a2) > max_inter:
        return False
    return _area(_union(b1, b2)) <= max_fill * (a1 + a2)


def merge_handover_split(tracks, max_overlap=2, max_time_ratio=0.25):
    """把「同一手臂被切成前后两段」的两条 track 并成一条（v6.5 新增）。

    ## 病灶（20260317… 视频 5 秒处，用户报「右手 H1 变 H2」）

        f 91..104   tid17 吃掉「手」那个框，框一路缩到 84x79，标 H1
        f105        tid17 (517,498,602,578) 与 tid22 (573,420,680,501)
                    斜对角轻轻碰上 —— 同一条手臂的「手」和「小臂」
        f106..112   tid17 再无观测；tid22 框涨到 198x175（手臂整体），标 H2

    tid17 / tid22 只在 f105 共用 **1 帧**，于是 build_links 的硬约束
    「时间不重叠」直接把这条接力边判死。但真正的两只手做物品交接，
    必然要同时在场若干帧（伸手、递、接），**只重叠 1 帧的绝不可能是交接**，
    只可能是同一只手（臂）被检测器切成了两段。

    ## 判据
      1. 时间交集 1~max_overlap 帧，且交集 <= max_time_ratio × 较短那条的帧数
      2. 交集帧上的两个框满足 `_diag_arm_pair`（斜向贴边同臂）

    ## 合并方向
      保留 first_f 更早的那条（手号因此继承**更早**的编号，这正是用户要的
      「右手一直是 H1」），把后一段的观测并入，同帧只留 conf 高的一条。
    """
    dead = set()
    detail = []
    for i in range(len(tracks)):
        a = tracks[i]
        if i in dead or a.first_f is None:
            continue
        for j in range(len(tracks)):
            if j == i or j in dead:
                continue
            b = tracks[j]
            if b.first_f is None:
                continue
            # 谁先谁后：让 a 始终是更早那条
            if b.first_f < a.first_f:
                continue
            if b.first_f > a.last_f + max_overlap:
                continue
            shared = [o for o in a.obs if b.first_f <= o[0] <= b.last_f]
            if not (1 <= len(shared) <= max_overlap):
                continue
            if len(shared) > max_time_ratio * min(len(a.obs), len(b.obs)):
                continue
            bmap = {o[0]: o[1] for o in b.obs}
            ok = 0
            for o in shared:
                bx = bmap.get(o[0])
                if bx is not None and _diag_arm_pair(o[1], bx):
                    ok += 1
            if ok != len(shared):
                continue
            if os.environ.get("HT_DBG_OVL"):
                print(f"    [hand] tid{a.tid} + tid{b.tid} 交集 {len(shared)} 帧 "
                      f"f{[o[0] for o in shared]} → 同一手臂两段，并成一条")
            detail.append((a.tid, b.tid, [o[0] for o in shared]))
            a.obs.extend(b.obs)
            a.obs.sort(key=lambda o: (o[0], -o[2]))
            ded, seen = [], set()
            for o in a.obs:
                if o[0] in seen:
                    continue
                seen.add(o[0])
                ded.append(o)
            a.obs = ded
            a.rebuild()
            dead.add(j)
    out = [t for k, t in enumerate(tracks) if k not in dead]
    return out, len(detail), detail


def _median(v):
    if not v:
        return 0.0
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def recover_untracked_tracks(frame_dets, tracks, min_len=3, max_step=150.0,
                             min_step=3.0, join_gap=6, join_dist=300.0,
                             min_conf=0.30, min_med_conf=0.35, dup_px=80.0,
                             dup_min_len=8,
                             next_tid=800000):
    """把「检出了、但 ByteTrack 从未激活」的连续框序列恢复成轨迹（v6.7）。

    ## 为什么需要这一层

    v6.1~v6.6 的 5 种合并（夹心 / 重叠 / 同臂 / 预过滤 / 拼接）全部作用在
    **已经成轨**的碎片上。但实测有一类断点根本进不了 tracks：

        20260317… f290..296，手从货架里快速向外下方拉，
        检测一直在（conf 0.48~0.67，框 50x90 左右），
        ByteTrack 却每帧都新建一条未确认轨、每帧都被删掉。

    原因是 ByteTrack 关联未确认轨用 `cost = 1 - IoU * conf`，阈值 0.7 硬编码，
    等价于要求 `IoU * conf > 0.3`。这段相邻帧 IoU 只有 0.14~0.27，
    conf 又只有 0.5 → 乘积 0.07~0.14，物理上不可能匹配。
    即使把 fuse_score 关掉也只按 IoU 算，0.14~0.27 仍然过不了 0.3。

    于是画面上一整段是「青色虚线 untracked」——用户说的"对手的检测是 unknown"。
    这些框位置连续、运动合理，只是单帧 IoU 关联不成立，属于可用信息，
    不该整段扔掉。

    ## 判据（宁可漏，不可造）

    1. 链内相邻帧间隔 <= 3 帧（允许漏一两帧），步长 <= max_step*间隔
    2. 链长 >= min_len 帧，平均步长 >= min_step（在动，不是静止商品）
    3. 链内最高 conf >= min_conf
    4. **两端至少一端能贴到已有轨迹**（<= join_gap 帧、<= join_dist px），
       否则视为凭空冒出的误检序列，不建轨。
       这一条是关键安全阀：真正的手只会出现在"某条轨迹断掉的地方"。

    返回 (新增 Track 列表, 明细)。
    """
    dets = []
    for fi, (_recs, untr) in enumerate(frame_dets):
        for u in untr:
            dets.append({"f": fi, "xyxy": tuple(u["xyxy"]),
                         "conf": float(u["conf"]), "anchor": u["center"]})
    if not dets:
        return [], []
    dets.sort(key=lambda d: (d["f"], -d["conf"]))

    # 已有轨迹的「每帧占用」索引：frame -> [(anchor, 该轨迹末帧), ...]
    # 用来判断一条候选链是不是「和真手同时、位置几乎重合」的重复检出。
    occ = defaultdict(list)
    for t in tracks:
        for o in t.obs:
            if o[3] is not None:
                occ[o[0]].append((o[3], t.last_f))

    def _dup_of_tracks(ch, dets, occ, dup_px):
        """候选链是否与「活得更久」的已有轨迹重合。

        只看重合还不够：有些视频里唯一的手证据本身就贴着另一条短轨，
        一刀切会把进柜 1→0（实测 202603101208…）。真正该丢的是
        「真手还在、这条链只是它的影子」——所以还要求对面那条轨迹
        **结束得比本链更晚**，说明本链只是重复/影子，不是新信息。
        """
        f_end = dets[ch[-1]]["f"]
        for i in ch:
            d = dets[i]
            for f in (d["f"] - 1, d["f"], d["f"] + 1):
                for a, t_last in occ.get(f, ()):
                    if t_last is None or t_last <= f_end:
                        continue
                    if math.hypot(d["anchor"][0] - a[0],
                                  d["anchor"][1] - a[1]) <= dup_px:
                        return True
        return False

    chains = []          # [[det_idx, ...], ...]
    for di, d in enumerate(dets):
        best, best_d = None, None
        for ci, ch in enumerate(chains):
            last = dets[ch[-1]]
            gap = d["f"] - last["f"]
            if gap < 1 or gap > 3:
                continue          # gap<1 = 同帧，不允许一条链吃两个框
            dd = math.hypot(d["anchor"][0] - last["anchor"][0],
                            d["anchor"][1] - last["anchor"][1])
            if dd > max_step * gap:
                continue
            if best_d is None or dd < best_d:
                best, best_d = ci, dd
        if best is not None:
            chains[best].append(di)
        else:
            chains.append([di])

    def _nearest(f, anchor, before):
        """找端点最近的已有轨迹及其距离；before=True 找先结束的，否则找后开始的。"""
        best = None
        for t in tracks:
            if t.first_f is None:
                continue
            if before:
                if not (f - join_gap <= t.last_f <= f - 1):
                    continue
                a = t.last_anchor
            else:
                if not (f + 1 <= t.first_f <= f + join_gap):
                    continue
                a = t.first_anchor
            if a is None:
                continue
            dd = math.hypot(anchor[0] - a[0], anchor[1] - a[1])
            if dd <= join_dist and (best is None or dd < best[1]):
                best = (t, dd)
        return best

    out, detail = [], []
    for ch in chains:
        if len(ch) < min_len:
            continue
        if max(dets[i]["conf"] for i in ch) < min_conf:
            continue
        # v6.8：只看「最高分」会被一帧侥幸高分骗过。
        # 实测 20260310… f939~954 的误检链：首帧 conf=0.795（其实是真手的残留框），
        # 其余 8 帧只有 0.15~0.40，中位 0.27。它靠那一帧混过 max 判据，
        # 建出轨迹后把真手该接的那条链抢走 → 结尾右手编号 H2→H1。
        # 但判据不能无条件用：有些视频整段手都只有 0.2~0.3 的置信度，却是唯一证据
        # （实测一刀切后 202603101208… 进柜 1→0、2026031601… 2→3）。
        # 精确的区分在下面：
        #   坏链 = 悬空的尾巴（后面接不上任何轨迹）+ 与已有轨迹重合 → 抢位置的重复检出
        #   好链 = 架在两条轨迹之间的桥（后面有后继）→ 必需的补洞
        # 所以中位置信度只在「有重复 + 无后继」时才拿来否决。
        _med_bad = _median([dets[i]["conf"] for i in ch]) < min_med_conf
        steps = []
        for a, b in zip(ch, ch[1:]):
            da, db = dets[a], dets[b]
            g = max(1, db["f"] - da["f"])
            steps.append(math.hypot(db["anchor"][0] - da["anchor"][0],
                                    db["anchor"][1] - da["anchor"][1]) / g)
        if not steps or sum(steps) / len(steps) < min_step:
            continue
        head, tail = dets[ch[0]], dets[ch[-1]]
        pre = _nearest(head["f"], head["anchor"], True)
        post = _nearest(tail["f"], tail["anchor"], False)
        if pre is None and post is None:
            continue          # 两端都不挨着任何轨迹：疑似误检序列
        # 悬空的低分尾巴，且与已有轨迹重合 → 抢位置的重复检出，丢掉。
        # 再要求链够长（>= dup_min_len）：4~5 帧的碎片本来就由后面的合并层处理，
        # 在这里丢会把「只有这一条证据」的短片段也抹掉（实测 202603101208… 进柜 1→0）。
        if (_med_bad and post is None and len(ch) >= dup_min_len
                and _dup_of_tracks(ch, dets, occ, dup_px)):
            continue
        tr = Track(next_tid + len(out))
        for i in ch:
            dd = dets[i]
            tr.add(dd["f"], dd["xyxy"], dd["conf"], dd["anchor"], "Z_trans")
        out.append(tr)
        detail.append((tr.tid, head["f"], tail["f"], len(ch),
                       pre[0].tid if pre else -1, post[0].tid if post else -1))
    # 链间去重：同一只手臂常被切成「手」和「小臂」两个框，会生成两条几乎同时、
    # 位置重叠的恢复链（实测 f9..13 出现 3 帧 + 5 帧两条）。保留更长的一条。
    if len(out) > 1:
        order = sorted(range(len(out)), key=lambda i: -len(out[i].obs))
        kept, kept_detail = [], []
        for i in order:
            t = out[i]
            dup = False
            for k in kept:
                for o in t.obs:
                    hit = [p for p in k.obs
                           if p[0] == o[0] and _iou_xyxy(p[1], o[1]) > 0.40]
                    if hit:
                        dup = True
                        break
                if dup:
                    break
            if not dup:
                kept.append(t)
                kept_detail.append(detail[i])
        kept.sort(key=lambda t: t.first_f)
        kept_detail.sort(key=lambda d: d[1])
        out, detail = kept, kept_detail
    return out, detail


def drop_body_tracks(tracks, W, H, max_med_area=0.05, max_med_conf=0.40,
                     min_frames=8):
    """丢掉「整个人被检成手」的轨迹（v6.8）。

    ## 为什么不能逐帧按面积砍

    第一版把「面积 > 6% 的框」在检测阶段直接丢掉，结果全量 124 条
    从 55 掉到 51：广角机位下真手能到 11~12%（实测 20260312… f224~245，
    框 286x402，conf 0.85~0.91），一刀切会把真手也切掉。

    ## 轨迹级判据为什么能分开

    人体误检和真手的差别不在单帧面积，而在**整条轨迹的面积与置信分布**：

      | | 中位面积 | 中位置信 | 形状 |
      |---|---|---|---|
      | 人的后背（20260310… f584~618，35 帧） | 10.1% | 0.28 | 330x280，接近正方 |
      | 贴镜头真手（20260312… f224~245） | 10.8% | 0.89 | 286x402，竖长 |

    真人手哪怕占满画面，模型的置信度也是 0.8 以上；把人后背/衣服检成手时
    置信度长期在 0.2~0.5。所以要求「中位面积过大」**且**「中位置信偏低」，
    两条同时成立才判为人体，真手不会被误伤。

    返回 (保留的轨, 被丢弃的明细)。
    """
    kept, dropped = [], []
    for t in tracks:
        if len(t.obs) < min_frames:
            kept.append(t)
            continue
        areas, confs = [], []
        for o in t.obs:
            x1, y1, x2, y2 = o[1][:4]
            areas.append(max(0.0, x2 - x1) * max(0.0, y2 - y1) / (W * H))
            confs.append(o[2])
        a_m, c_m = _median(areas), _median(confs)
        if a_m > max_med_area and c_m < max_med_conf:
            dropped.append((t.tid, t.first_f, t.last_f, len(t.obs),
                            round(a_m * 100, 1), round(c_m, 2)))
        else:
            kept.append(t)
    return kept, dropped


def drop_short_noise(tracks, max_frames=3):
    """拼接前先丢掉「极短且从未进过货架」的原始轨（v6.2 新增）。

    ## 为什么必须在拼接**之前**丢

    `filter_noise_chains` 已经有同样的判据（短促误检），但它在 stitch **之后**执行。
    而 stitch 里每条 track 只能有一个后继（`succ`），一个 3 帧的误检碎片
    只要距离近，就会把"整条主链唯一可接的那个位置"占掉：

        100001 末帧 (777,499)
          ├─→ tid41 (782,475)  距离 25px，3 帧误检，代价极低 ← 被选中
          └─→ tid42 (836,263)  距离 243px，55 帧真手

    41 抢到后自身又接不上任何后续，链就断在 f232；42 只能从零编号 →
    这条视频的进柜次数从 4 掉到 3（GT=4）。

    ## 判据

    只丢**原始轨**（tid < 100000，即不是 split 出来的段）且观测帧数 <= max_frames
    且从未进入 Z_shelf。真手哪怕只是快速掠过柜口，也至少会留下 4~5 帧；
    而货架商品的零星误检通常 1~3 帧。
    """
    out, n = [], 0
    for t in tracks:
        if (t.tid < 100000 and len(t.obs) <= max_frames
                and not any(o[4] == "Z_shelf" for o in t.obs)):
            n += 1
            continue
        out.append(t)
    return out, n


def split_long_gaps(tracks, max_gap):
    """把内部有大空洞的 track 拆成多段。

    ByteTrack 的 track_buffer 会让同一条 track 在丢检期间"续命"，
    于是 f13 和 f56-83 可能被记成同一条 track（中间 42 帧完全没检出）。
    但那其实是**两段不同的物理轨迹**，不拆开会把两只不同的手并成一只。
    拆分后每段单独参与拼接。
    """
    out = []
    next_tid = 100000
    for t in tracks:
        obs = t.obs
        if len(obs) <= 1:
            out.append(t)
            continue
        segs, cur = [], [obs[0]]
        for o in obs[1:]:
            if o[0] - cur[-1][0] > max_gap:
                segs.append(cur)
                cur = [o]
            else:
                cur.append(o)
        segs.append(cur)
        if len(segs) == 1:
            out.append(t)
            continue
        for sg in segs:
            nt = Track(next_tid)
            next_tid += 1
            # 必须先设 orig_tid 再 add：add() 用 self.orig_tid 填观测的来源 tid，
            # 旧代码把赋值放在 add 之后，导致被拆分的段在 obs 里记的是 100000+，
            # 而渲染层按 (帧号, 原始 ByteTrack tid) 查 fallback_hid 查不到 →
            # 这些段**整段不画框**。用户看到的"手在动却没标"就是这个。
            nt.orig_tid = t.tid
            for o in sg:
                nt.add(o[0], o[1], o[2], o[3], o[4])
            out.append(nt)
    return out


class StaticFilter:
    """过滤"固定不动的物体被误检成手"。

    实测（20260310192219918308709089513482 广角机位）两种误检：
      a) 货架右侧商品长期在 [711,295,752,354] 被检出，面积仅 0.3%（真手 4.4%~9.8%）
      b) 另一件商品在 (623,348) 附近连续 97 帧被检出，位置 std 仅 5.3px
    两者共同特征：**位置几乎不动**。真手在取货时位置持续变化。
    判据：一条轨迹连续 N 帧，且这些帧的位置标准差 < 阈值 → 判为静态物体，整条丢弃。
    （用轨迹级判定而不是单框判定，能覆盖任意区域、任意大小的静止误检）
    """

    def __init__(self, min_area, max_area, min_frames, max_std, max_span):
        self.min_area = min_area
        self.max_area = max_area
        self.min_frames = min_frames
        self.max_std = max_std
        self.max_span = max_span
        self.hist = defaultdict(list)     # track_id -> [(frame, cx, cy)]

    def observe(self, tid, frame_idx, xyxy, area):
        """登记一次观测。返回 True = 该轨迹应判为静态物体（丢弃）。"""
        if area > self.max_area:
            return False
        x1, y1, x2, y2 = xyxy
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        h = self.hist[tid]
        h.append((frame_idx, cx, cy))
        if len(h) > self.max_span:
            h.pop(0)
        if len(h) < self.min_frames:
            return False
        arr = np.array([[p[1], p[2]] for p in h], dtype=np.float32)
        return float(arr.std(axis=0).max()) < self.max_std


def _overlap_close(a, b, close_px=60.0, min_shared=1):
    """两条时间重叠的 track 是否其实是「同一只手」。

    重叠意味着两只手同时在场时（用户看到的就是"两个 H1"），不能合并。
    但另有一种情况：同一只手因为框合并不干净，被 ByteTrack 建成两条并行
    轨迹，两者在这一帧的位置几乎重合（相距十几像素）。这种情况合并是对的，
    否则一只手会被算成两只。

    判据：重叠帧里两段锚点的中位距离 < close_px。
    注意 min_shared 默认 1 而不是 3：碎片式重叠往往只有 1~2 帧（实测
    H1∩H3 只共享 f99 一帧、相距 45px），要求 3 帧会把这种碎片当成
    "两只手同时在场"而拒掉，导致一只手被拆成多段、编号从 H1 一路换到 H7。
    """
    fa = {o[0]: o[3] for o in a.obs}
    ds = []
    for o in b.obs:
        p = fa.get(o[0])
        if p is not None:
            ds.append(math.hypot(p[0] - o[3][0], p[1] - o[3][1]))
    if len(ds) < min_shared:
        return False
    ds.sort()
    return ds[len(ds) // 2] < close_px


def _occupied_between(tracks, a, b, near_px=80.0):
    """在 a 结束到 b 开始之间，有没有**别的轨迹**在 a 末位置附近出现过。

    "静止手"长间隔放行的配套护栏：手停着不动时检测会断断续续，碎片之间
    往往相隔十几秒。但如果不检查间隔内有没有别人占用这个位置，就可能把
    先后两个顾客的手接成一只。若间隔期已另有轨迹覆盖该位置，说明那只手
    本来就有更短的接续路径，不该跨越它。
    """
    ax, ay = a.last_anchor
    lim = near_px * near_px
    for t in tracks:
        if t is a or t is b:
            continue
        for o in t.obs:
            if a.last_f < o[0] < b.first_f:
                dx = o[3][0] - ax
                dy = o[3][1] - ay
                if dx * dx + dy * dy <= lim:
                    return True
    return False


def _no_third(tracks, a, b):
    """a 结束到 b 开始之间，是否有第三条轨迹在时间上占着这段区间。

    "单例直通"的前置条件：画面里这段时间只有 a 刚消失、b 刚出现，
    中间没有任何第三只手在场 —— 那么 a、b 在物理上只能是同一只手，
    空间/方向/速度等先验都失去了意义（快速折返时这些先验恰好会误判）。
    """
    fa, lb = a.last_f, b.first_f
    for t in tracks:
        if t is a or t is b:
            continue
        if t.first_f is None or t.last_f is None:
            continue
        if t.last_f >= fa and t.first_f <= lb:
            return False
    return True


def build_links(tracks, max_gap, max_dist, dist_cap, gap_w, max_speed, speed_w,
                max_cost=260.0, min_cos=-0.35, dist_per_frame=150.0,
                dist_base=150.0, static_px=50.0, static_gap=240,
                static_speed=1.2, fast_speed=25.0, unique_gap=300,
                unique_bridge=True, motion_gap=6, motion_speed=90.0):
    """构造 A→B 的候选连接及其代价。

    关键：除了相对阈值，还必须有**绝对代价上限** max_cost。
    否则"距离 400px 但区域亲和度高"的边虽然罚分很重，仍会被贪心选中
    （因为它是唯一候选），造成误并。

    三条硬约束（缺一条就会出现"两只手被编成一个手"）：

    ① 时间不重叠：B 的第一帧必须严格晚于 A 的最后一帧。
       两只手在同一帧同时有框，就不可能是同一只手。
       ——旧版缺这条，导致 59 处"同一帧出现两个 H1"（tid 1 与 tid 5 在 f17
         同时在 Z_out，resume_after 取到 f18 的位置，gap=1 距离又近，直接并了）。

    ② 位移随间隔线性放宽：允许的最大位移 = min(max_dist, 60*gap + 100)。
       固定 420px 的话，隔 1 帧就能跳到另一只手身上。

    ③ 方向一致性（对标 OC-SORT 的 OCM / 观察中心动量）：
       接续方向与链尾运动方向的夹角不能超过约 110°（cos < min_cos 则否决）。
       手往左上收回去的过程中，不可能接到一只正在往右上伸的手。
    """
    links = []
    n_bridge = [0]
    n_motion = [0]
    gap_of = {}
    diag = [] if os.environ.get("HT_DBG_LINKS") else None
    for a in tracks:
        for b in tracks:
            if a is b:
                continue
            # ① 时间不重叠：两只手同时在场，不可能是同一只手。
            #    例外：重叠期间两者位置几乎重合 → 同一只手被拆成两条并行 track。
            if b.first_f is None or a.last_f is None:
                continue
            reason = None
            if b.first_f <= a.last_f and not _overlap_close(a, b):
                reason = "时间重叠"
            res = b.resume_after(a.last_f) if reason is None else None
            if reason is None and res is None:
                reason = "无后续帧"
            gap = (res[0] - a.last_f) if res else -1
            if reason is None and gap <= 0:
                reason = "gap<=0"
            # ② 位移随间隔放宽
            d = -1.0
            if res:
                d = ((a.last_anchor[0] - res[3][0]) ** 2 +
                     (a.last_anchor[1] - res[3][1]) ** 2) ** 0.5
            # ②b 静止手放行：手停在柜口不动时，检测会断很久（实测同一条视频里
            #     有 240 帧间隔、位移仅 1px 的碎片对），按 max_gap=90 全部被拒，
            #     结果左手从 H1 一路换号到 H7。
            #     判据：位移 <= static_px（几乎没动）且间隔 <= static_gap，
            #     且间隔期内没有别的轨迹占用同一位置（防止把先后两人接成一只）。
            if reason is None and gap > max_gap:
                # v6：位移阈值改成**速率**判据。原来固定 50px，导致
                # "gap=111 帧、只移动 78px"（0.7px/帧，明显是慢速/半静止）
                # 这种最该接上的情况被拒，编号因此断裂。
                if d > max(static_px, static_speed * gap):
                    max_gap_eff = max_gap
                    reason = (f"gap={gap}>上限{max_gap}，"
                              f"静止放行需 位移<={static_px:.0f}px（实际 {d:.0f}）")
                elif gap > static_gap:
                    max_gap_eff = max_gap
                    reason = (f"gap={gap}>上限{max_gap}，"
                              f"静止放行需 gap<={static_gap}（实际 {gap}）")
                elif _occupied_between(tracks, a, b):
                    max_gap_eff = max_gap
                    reason = (f"gap={gap}>上限{max_gap}，"
                              f"间隔期内另有轨迹占用该位置（走更短接续）")
                else:
                    max_gap_eff = gap
            else:
                max_gap_eff = max_gap
            if reason is None and gap > max_gap_eff:
                reason = f"gap={gap}>上限{max_gap_eff}"
            if reason is None:
                d_allow = min(max_dist, dist_per_frame * gap + dist_base)
                if d > d_allow:
                    reason = f"位移{d:.0f}>允许{d_allow:.0f}"
            # 禁止的转移：身体区 ↔ 货架深处 直跳（物理上不成立）
            if reason is None and (a.last_zone, res[4]) in FORBIDDEN:
                reason = f"禁区跳转{a.last_zone}->{res[4]}"
            # ③ 方向一致性（对标 OC-SORT 的 OCM / 观察中心动量）
            # 只在相邻 1~3 帧内生效：手在货架里来回取货，方向反转是常态，
            # 隔十几帧再谈"方向一致"没有意义，反而会把正确的接续拒掉
            # （实测：不加 gap 限制时 ≥5 手视频从 28 条涨到 51 条）。
            if reason is None and len(a.obs) >= 3 and gap <= 3 \
                    and (d / max(gap, 1)) <= fast_speed:
                p_prev = a.obs[-3][3]
                p_tail = a.last_anchor
                va = (p_tail[0] - p_prev[0], p_tail[1] - p_prev[1])
                vb = (res[3][0] - p_tail[0], res[3][1] - p_tail[1])
                na = math.hypot(va[0], va[1])
                nb = math.hypot(vb[0], vb[1])
                if na > 3.0 and nb > 10.0:
                    cos = (va[0] * vb[0] + va[1] * vb[1]) / (na * nb)
                    if cos < min_cos:
                        reason = f"方向反转cos={cos:.2f}"
            # ④ 单例直通（v6 新增）：区间内没有第三条轨迹时，a、b 只能是同一只手。
            #    快速折返（2 帧位移 97px、方向 cos=-1）和长间隔慢速（gap=111、
            #    位移 78px）这两个真实断裂点，恰好都被上面的空间/方向先验误杀。
            #    此时唯一性证据强于运动学先验，直接放行。
            uniq = (unique_bridge
                    and gap > 0 and gap <= unique_gap
                    and 0 <= d <= max_dist
                    and (res is None or (a.last_zone, res[4]) not in FORBIDDEN)
                    and _no_third(tracks, a, b))
            rescued = False
            if (reason is not None and uniq
                    and reason.startswith(("gap", "位移", "方向反转"))):
                n_bridge[0] += 1
                reason = None
                rescued = True
            # 距离项：阈值内按实际距离，略微封顶（但不低于 0.7*max_dist）
            cost = -1.0
            if reason is None:
                d_term = min(d, max(dist_cap, 0.7 * max_dist))
                cost = d_term + gap_w * gap
                cost += AFFINITY.get((a.last_zone, res[4]), 30.0)
                # 速度合理性：一步跳太远说明不是同一只手
                if gap > 0 and d / gap > max_speed:
                    cost += speed_w * (d / gap - max_speed)
                # ⑤ 运动补偿（v6.3）：**短间隔 + 高速**时，大位移本身不是
                #    "跳错手"的证据，而是手真的在快速移动。原来的代价把位移
                #    当绝对罚分，于是"拿完货猛地把手抽回来"必然断链：
                #      20260317…：f229→f232 gap=3 位移 244px(81px/帧)
                #                  cost=276 > 260 → 断链 → 同一只手 H2 变 H3
                #    改法：以 a 的尾部速度外推 gap 帧，用**预测残差**代替原始
                #    位移计入代价。匀速前进 → 残差≈0，代价很低；方向突变或
                #    跳到另一只手 → 残差仍然很大，不会误并。
                #    只在 gap<=motion_gap 且 d/gap<=motion_speed 时启用
                #    （motion_speed=90px/帧 ≈ 1800px/s，已是手部速度上限）。
                if 0 < gap <= motion_gap and d / max(gap, 1) <= motion_speed \
                        and len(a.obs) >= 2:
                    f_prev, p_prev = a.obs[-2][0], a.obs[-2][3]
                    dt = max(1, a.last_f - f_prev)
                    vx = (a.last_anchor[0] - p_prev[0]) / dt
                    vy = (a.last_anchor[1] - p_prev[1]) / dt
                    px, py = a.last_anchor[0] + vx * gap, a.last_anchor[1] + vy * gap
                    res_d = math.hypot(res[3][0] - px, res[3][1] - py)
                    cost_motion = (res_d + gap_w * gap
                                   + AFFINITY.get((a.last_zone, res[4]), 30.0))
                    if cost_motion < cost:
                        cost = cost_motion
                        n_motion[0] += 1
                if cost > max_cost:            # 太贵 → 直接否决，不参与匹配
                    reason = f"代价{cost:.0f}>上限{max_cost:.0f}"
            if reason is not None:
                if diag is not None:
                    diag.append((a.tid, b.tid, gap, d, reason,
                                 a.last_zone, res[4] if res else "?"))
                continue
            # pri=0 的边在 stitch 里拥有最高优先级（先于"含货架链"那一阶段）。
            # 原因：原来只把单例边当普通候选，代价算下来 226 > 「更近但更晚」的
            # 134，于是 tid4 越过 f148 的手去接 f196 的手——一次拿取被切成
            # H1/H2 两个号。时间上的**因果唯一性**必须压过空间距离。
            #
            # 但只有「本来会被否决、靠唯一性救回来」的边才配 pri=0。
            # 之前把 `uniq` 直接当 pri，导致一条本来就合格的边也被抬到最前，
            # 抢走别人的后继（实测 20260311022123…：tid18→tid21 cost=68 抢在
            # tid18→tid100000 cost=-141 前面，两只手当场互换编号）。
            links.append((cost, a.tid, b.tid, 0 if uniq else 1))
            gap_of[(a.tid, b.tid)] = gap
    # ⑥ 时间就近优先（v6.3）：同一个前驱有两条候选后继时，"3 帧后就出现"
    #    的那条在物理上压倒性地更可能是同一只手，哪怕它位移更大。
    #    原来的代价 = 位移 + 0.6×间隔，位移项权重是间隔项的两倍多，于是
    #    "3 帧后位移 244px"（真接续）会输给"68 帧后位移 92px"（其实是另一只手
    #    或者同一只手绕了一圈）：
    #      20260317…：tid24 在 f229 结束。→tid32(f232, 244px, cost 239) 与
    #      →tid45(f297, 92px, cost 132) 竞争，后者胜出 → 柜前那只手 f232 起
    #      被迫换号成 H3（用户看到的就是"同一只手 H2 变 H3"）。
    #    规则：若近后继（gap<=near_gap）的代价不超过远后继 + margin，则放弃远后继。
    if links and not os.environ.get("HT_NO_NEAR_FIRST"):
        NEAR_GAP, FAR_GAP, MARGIN = 4, 25, 120.0
        best_near = {}
        for c, at, bt, pri in links:
            g = gap_of.get((at, bt), 999)
            if 0 < g <= NEAR_GAP:
                if at not in best_near or c < best_near[at]:
                    best_near[at] = c
        if best_near:
            kept = []
            n_drop_near = 0
            for c, at, bt, pri in links:
                g = gap_of.get((at, bt), 999)
                if g > FAR_GAP and at in best_near and c >= best_near[at] - MARGIN:
                    n_drop_near += 1
                    if os.environ.get("HT_DBG_LINKLIST"):
                        print(f"  [links] 就近优先丢弃 tid{at}→tid{bt} "
                              f"(gap={g}, cost={c:.0f})：另有 gap<=4 的 "
                              f"tid→cost={best_near[at]:.0f} 候选")
                    continue
                kept.append((c, at, bt, pri))
            links = kept
            if n_drop_near:
                print(f"  [links] 就近优先：丢弃 {n_drop_near} 条远期后继")
    if diag is not None:
        # 只打印"看起来像同一只手"的候选：间隔 300 帧内、位移 150px 内
        near = [x for x in diag if 0 <= x[2] <= 300 and 0 <= x[3] <= 300]
        near.sort(key=lambda x: (x[2], x[3]))
        print(f"  [links] 近邻候选 {len(near)} 对（gap<=300 且 位移<=150px）中被拒的：")
        for tid_a, tid_b, gap, d, why, za, zb in near[:60]:
            print(f"    tid{tid_a:>3} → tid{tid_b:>3}  gap={gap:4d} 位移={d:5.0f}px "
                  f"{za}->{zb}  ✗ {why}")
    # ② 单例直通的护栏：唯一性只说明"这一对可能"，不说明"这一对最优"。
    #    如果 b 另有明显更便宜的前驱、或 a 另有明显更便宜的后继，说明"区间内
    #    无第三条轨迹"并不可靠（真正的接续往往稍晚才出现，落在区间之外），
    #    此时不能强插队，否则会把更优接续挤掉 → 两只手互换编号。
    if links and not os.environ.get("HT_NO_GUARD"):
        MARGIN = 40.0
        # 竞争关系的"时间尺度"限制：b 的另一前驱若比本边晚太多（gap 大 20 帧以上），
        # 说明它属于后面另一轮动作，不构成争抢，不该拿来降级。
        GUARD_LAG = 20
        by_pred, by_succ = {}, {}
        for c, at, bt, _pri in links:
            by_pred.setdefault(bt, []).append((c, at))
            by_succ.setdefault(at, []).append(c)
        fixed = []
        for c, at, bt, pri in links:
            if pri == 0:
                cheaper = [x for x in by_succ[at] if x < c - MARGIN]
                why = "另有更优接续"
                if not cheaper:
                    # 反向竞争（v6.6）：单例直通的语义是「a、b 之间没有第三条
                    # 轨迹」，但 `_no_third` 只看 a、b 之间的空档，不看**有没有
                    # 别的轨迹也能接到 b**。实测 20260317… 11 秒处：
                    #     tid17→tid26  cost=90  gap=1   （被抬成 pri=0，抢在 ① 阶段）
                    #     tid24→tid26  cost=37  gap=15  （真正的前驱，末位置距离 65px）
                    # tid26 被 t17 抢走 → 拿商品的左手继承了右手的编号 H1，
                    # 紧接着 tid26→tid34 又把画面右侧那只手也串进 H1 →
                    # 用户看到的就是「11 秒附近右手和左手编号互换」。
                    #
                    # 只在「时间尺度相当」时才认这个竞争：b 的另一前驱若比本边
                    # 晚很多（gap 大 20 帧以上），那是后面另一轮动作，不构成争抢。
                    g_this = gap_of.get((at, bt), 0)
                    rivals = [cc for cc, aa in by_pred[bt]
                              if aa != at and cc < c - MARGIN
                              and gap_of.get((aa, bt), 9999) <= g_this + GUARD_LAG]
                    if rivals:
                        cheaper = [min(rivals)]
                        why = "另有更优前驱"
                if cheaper:
                    if os.environ.get("HT_DBG_LINKLIST"):
                        print(f"  [links] 直通降级 tid{at}→tid{bt} cost={c:.0f}"
                              f"：{why} cost={min(cheaper):.0f}")
                    pri = 1
            fixed.append((c, at, bt, pri))
        links = fixed
    links.sort(key=lambda x: (x[3], x[0]))
    if n_bridge[0]:
        print(f"  [links] 单例直通补接 {n_bridge[0]} 条边"
              f"（区间内无第三条轨迹 → 强制判定同一只手）")
    if n_motion[0]:
        print(f"  [links] 运动补偿生效 {n_motion[0]} 条边"
              f"（短间隔高速移动按预测残差计费）")
    if os.environ.get("HT_DBG_LINKLIST"):
        print(f"  [links] 全部可用边 {len(links)} 条（按 stitch 顺序）：")
        for cost, at, bt, pri in links:
            print(f"    pri={pri} cost={cost:7.1f}  tid{at:>3} → tid{bt:>3}")
    return links


def filter_noise_chains(chains, poly, min_frames=5, keep_shelf=True,
                        out_ratio=0.5, orphan_max=12):
    """丢弃噪声轨迹链，返回 (保留的链, 被丢弃的链数, 原因统计)。

    三条判据（满足任一即丢弃）：

    A. 短促误检
       整条链观测帧数 <= min_frames，且从未进入 Z_shelf。
       （手可能只在柜口快速一碰就缩回，所以必须加"进过货架区"这个条件，
         否则会误杀真手。）

    B. 身体误检
       Z_out 帧占比 > out_ratio，且从未进过 Z_shelf / Z_trans。
       Z_out 是画面下方的身体区，检测器常把人的身体/腿当成手。
       （真手必然要经过 Z_trans 才能到 Z_shelf，所以这个条件不会误杀真手。）

    C. 孤立货架短链
       整条链观测帧数 <= orphan_max，且**全部**落在 Z_shelf（一次都没出现在
       Z_trans / Z_out）。真手必然从柜外伸进来，不可能凭空出现在货架内部又
       消失，所以这类链基本是货架里的商品、价签、反光被检成了手。
       （实测典型：5 帧、conf 0.35、只在 Z_shelf 的链，把"手数"从 2 抬到 6。）

    实测：全量 490 只手中，51 只判为身体误检（帧数中位 15），
          439 只保留为真手（帧数中位 60），区分度明显。
    """
    kept, dropped = [], 0
    reason = {"short": 0, "body": 0, "orphan": 0}
    for chain in chains:
        n_obs = sum(len(tr.obs) for tr in chain)
        # 统计各区帧数 + 是否进过货架区/过渡区
        zones = []
        for tr in chain:
            for o in tr.obs:
                zones.append(o[4])
        n_out = sum(1 for z in zones if z == "Z_out")
        touched_shelf = any(z == "Z_shelf" for z in zones)
        touched_work = any(z in ("Z_shelf", "Z_trans") for z in zones)
        only_shelf = touched_shelf and not any(z in ("Z_trans", "Z_out") for z in zones)

        is_body = (n_out > out_ratio * max(n_obs, 1)) and not touched_work
        is_short = (n_obs <= min_frames) and not touched_shelf
        if is_body:
            reason["body"] += 1
            dropped += 1
            continue
        if is_short and keep_shelf:
            reason["short"] += 1
            dropped += 1
            continue
        if only_shelf and n_obs <= orphan_max:
            reason["orphan"] += 1
            dropped += 1
            continue
        kept.append(chain)
    return kept, dropped, reason


def _chain_reach(chain, tid, tmap, max_reach=320.0):
    """从链尾出发，预测 tid 段的合理落点范围。

    做法：用链上最后两段的「位置 + 速度」做线性外推，
    返回预测位置；再对比 tid 首位置，若偏差 > max_reach 则判为不自洽。
    """
    if not chain:
        return None
    last = chain[-1]
    if last.tid == tid:
        return None
    # 末段末位置
    p_last = last.last_anchor
    f_last = last.last_f
    # 倒数第二段末位置（用于估速度）
    vel = None
    if len(chain) >= 2:
        prev = chain[-2]
        p_prev = prev.last_anchor
        f_prev = prev.last_f
        if f_last > f_prev:
            vel = ((p_last[0] - p_prev[0]) / (f_last - f_prev),
                   (p_last[1] - p_prev[1]) / (f_last - f_prev))
    tgt = tmap[tid]
    f_new = tgt.first_f
    gap = max(1, f_new - f_last)
    if vel is None:
        return (p_last[0], p_last[1], gap)
    return (p_last[0] + vel[0] * gap, p_last[1] + vel[1] * gap, gap)


def stitch(tracks, links, max_jump=260.0, max_speed_jump=2.2):
    """贪心最小代价匹配：每条 track 最多一个前驱、一个后继。

    两阶段：
      ① 先把"含 Z_shelf 停留"的链确定下来（拿货链）
      ② 再让其余 track 竞争剩余位置
    这样"进柜前后那一小段"（如 f13 的单独一帧）会优先归到拿货链，
    而不是被另一条更便宜的边抢走。
    """
    succ, pred = {}, {}
    # pri=0（单例直通）永远排最前：因果唯一性 > 空间距离
    links_sorted = sorted(links, key=lambda x: (x[3], x[0]))
    tmap = {t.tid: t for t in tracks}

    def has_shelf(tid):
        return any(o[4] == "Z_shelf" for o in tmap[tid].obs)

    # 反查：某个 track 的后继是谁（用于取链）
    def chain_of(tid):
        """从 tid 沿 pred 往回走，返回它所在链的顺序列表。"""
        ch = []
        cur = tid
        guard = 0
        while cur is not None and guard < 500:
            ch.append(cur)
            cur = pred.get(cur)
            guard += 1
        return list(reversed(ch))

    def coherent(at, bt, max_jump=max_jump, max_speed_jump=max_speed_jump):
        """把 bt 接到 at 所在的链尾后，链是否空间自洽。

        判据 1：bt 的首位置与「链尾外推位置」偏差不能太大。
        判据 2：bt 首位置与链尾末位置的实际距离 / 帧间隔，
                不能比链内已有的平均速度高出太多（速度突变 = 换了只手）。
        """
        ch = chain_of(at)
        if not ch:
            return True
        # 链尾
        tail = tmap[ch[-1]]
        tgt = tmap[bt]
        p_tail = tail.last_anchor
        p_new = tgt.first_anchor
        f_tail = tail.last_f
        f_new = tgt.first_f
        gap = max(1, f_new - f_tail)
        d = ((p_tail[0] - p_new[0]) ** 2 + (p_tail[1] - p_new[1]) ** 2) ** 0.5
        # 判据 1 的跳距上限必须**随帧间隔放大**（v6.3）。
        # 固定 260px 对 4 帧的快速抬手是天生的误杀：
        #   实测 20260311… 结尾 f1360→f1364 gap=4 位移 287px，换算 72px/帧，
        #   对 20fps 的视频就是 1440px/s——手抽回来时完全正常的速度，却因为
        #   287 > 260 被判"不是同一只手"，同一条链被切成 H2/H3 两个号。
        # 现在：间隔 <= jump_gap(6) 帧时，允许跳距按 jump_speed(90px/帧) 放宽。
        # 间隔长时仍用 max_jump，因为"隔 20 帧跑了 300px"确实可能是换了只手。
        jump_allow = max_jump
        if gap <= 6 and not os.environ.get("HT_NO_FAST_JUMP"):
            jump_allow = max(max_jump, 90.0 * gap)
        if d > jump_allow:
            return False
        # 链内已有速度（用最后两段）
        #
        # 只在间隔足够长时才用速度突变否决。间隔 <= 3 帧时速度估计本身不可靠：
        # 手快速折返（从柜口猛地伸回货架）实测 f213→f215 只有 2 帧、位移 139px
        # = 69.5px/帧，而前一段因中间停顿平均只有 12.3px/帧，直接被判成"换手"，
        # 于是同一次伸手被拆成两条链、两个手位（进柜 4→3）。
        # 短间隔的可信信息是「位置离得近」，判据1 已经卡了 d <= max_jump。
        if len(ch) >= 2 and gap > 3:
            prev = tmap[ch[-2]]
            if f_tail > prev.last_f:
                v_old = (((tail.last_anchor[0] - prev.last_anchor[0]) /
                          (f_tail - prev.last_f)) ** 2 +
                         ((tail.last_anchor[1] - prev.last_anchor[1]) /
                          (f_tail - prev.last_f)) ** 2) ** 0.5
                v_new = d / gap
                # 同理：速度突变的上限也要给"快速但合理"留出空间。
                # 只在 v_new 超出人手物理上限（90px/帧）时才用该判据否决。
                v_lim = v_old * max_speed_jump + 12.0
                if gap <= 6:
                    v_lim = max(v_lim, 90.0)
                if v_old > 1e-3 and v_new > v_lim:
                    return False
        return True

    # ① 拿货链相关的边优先接受
    #
    # 但「一端摸过货架」不是无条件特权（v6.6）。原来只要 at 或 bt 进过
    # Z_shelf，这条边就能跳过 ② 阶段的代价竞争、直接占位，于是**代价高的
    # 边反而先执行**。实测 20260317… 11 秒处：
    #     tid17→tid26  cost= 89.5  gap= 1  （t17 摸过货架 → ① 阶段抢先占位）
    #     tid24→tid26  cost= 37.0  gap=15  （真正的前驱，只差 65px，不摸货架）
    # 结果拿紫色商品的左手继承了右手的 H1，紧接着 tid26→tid34 又把画面右侧
    # 那只手也串进同一条链 → 用户看到「11 秒附近右手和左手编号互换」。
    # 现在：摸过货架的边若发现目标另有一条明显更便宜的接续、且那条边的源
    # 还没被占用，就让位。「优先」只用来打破平手，不用来推翻证据。
    YIELD_MARGIN = 40.0
    for cost, at, bt, pri in links_sorted:
        if at in succ or bt in pred:
            continue
        if pri != 0 and not (has_shelf(at) or has_shelf(bt)):
            continue
        if pri != 0 and not os.environ.get("HT_NO_YIELD"):
            better = [(c2, a2) for c2, a2, b2, _p in links_sorted
                      if b2 == bt and a2 != at and c2 < cost - YIELD_MARGIN
                      and a2 not in succ]
            if better:
                if os.environ.get("HT_DBG_STITCH"):
                    print(f"    [stitch] yield tid{at}→tid{bt} (cost={cost:.0f})："
                          f"tid{min(better)[1]}→tid{bt} cost={min(better)[0]:.0f} 更优")
                continue
        if not coherent(at, bt):
            continue
        succ[at] = bt
        pred[bt] = at
    # ② 其余边按代价竞争
    for cost, at, bt, pri in links_sorted:
        if at in succ or bt in pred:
            if os.environ.get("HT_DBG_STITCH"):
                print(f"    [stitch] skip tid{at}→tid{bt} (cost={cost:.0f}) "
                      f"succ={succ.get(at,'-')} pred={pred.get(bt,'-')}")
            continue
        if not coherent(at, bt):
            if os.environ.get("HT_DBG_STITCH"):
                print(f"    [stitch] skip tid{at}→tid{bt} (cost={cost:.0f}) coherent=False")
            continue
        if os.environ.get("HT_DBG_STITCH"):
            print(f"    [stitch] take tid{at}→tid{bt} (cost={cost:.0f})")
        succ[at] = bt
        pred[bt] = at

    # 组链
    chains, seen = [], set()
    for t in tracks:                       # 从无前驱的开始
        if t.tid in pred or t.tid in seen:
            continue
        chain = []
        cur = t.tid
        while cur is not None and cur not in seen:
            seen.add(cur)
            chain.append(tmap[cur])
            cur = succ.get(cur)
        chains.append(chain)
    for t in tracks:                       # 兜底：环或孤立
        if t.tid not in seen:
            chains.append([t])
            seen.add(t.tid)
    # 拿货链排前面（编号更靠前，便于阅读）
    chains.sort(key=lambda c: 0 if any(o[4] == "Z_shelf" for t in c for o in t.obs) else 1)
    return chains


def _tail_velocity(tr, at_head=False, k=3):
    """一条 track 的头部/尾部瞬时速度（px/帧）。

    快速抬手/抽手的 4~6 帧里，手的位移能到 70~80px/帧。编号交接如果只看
    "末位置到新链首位置"的绝对距离，就会把这种正常运动误判成"另一只手"，
    于是同一只手在画面上 H2→H3 换号。有了速度就能做外推，用残差判断。
    观测不足 2 帧返回 (0, 0)。
    """
    obs = tr.obs
    if len(obs) < 2:
        return (0.0, 0.0)
    if at_head:
        f0, p0 = obs[0][0], obs[0][3]
        f1, p1 = obs[min(k, len(obs) - 1)][0], obs[min(k, len(obs) - 1)][3]
    else:
        f0, p0 = obs[max(0, len(obs) - 1 - k)][0], obs[max(0, len(obs) - 1 - k)][3]
        f1, p1 = obs[-1][0], obs[-1][3]
    dt = f1 - f0
    if dt <= 0:
        return (0.0, 0.0)
    return ((p1[0] - p0[0]) / dt, (p1[1] - p0[1]) / dt)


def assign_hand_slots(chains, max_handover_px=250.0, gap_w=0.5,
                      motion_gap=6, motion_speed=90.0):
    """给每条物理手链分配一个「手位」编号，让编号在一段视频里保持连续。

    为什么需要这一层：
        编号（H1/H2/…）的唯一职责是**区分同一时刻在场的不同手**。手离开画面
        5~12 秒再回来时，仅凭位置无法判断是否同一只手（实测同一条视频里
        左手断成 6 段，位移 40~140px），靠放宽 gap 拼回去会把不同顾客的手
        接成一只。反过来，把编号当成"一条轨迹链一个号"，就会被用户看到
        "左手从 H1 一路换到 H7"。

    做法（区间着色 + 交接代价）：
        按起始时间排序，每条链找一个**已经结束**的手位接上去，代价 =
        交接位移 + gap_w × 间隔；位移超过 max_handover_px 则宁可开新位。
        严格要求时间不重叠 —— 同时在场的手永远不会共用编号，
        因此 tracks.csv 的"同帧同号"不变量依然成立。

    返回 slot_of：与 chains 等长的 1-based 手位编号列表。

    重要：这里**只改编号，不合并链**。早先的实现把同手位的链拼成一条，
    结果 merge_chain_timeline 把不同链的观测交错排在一起，zone_runs 被
    跨链观测桥接、Z_shelf 段的平均深度被 Z_trans 的 0 深度拉低，
    真实进柜被当成抖动吸收掉——总进柜次数从 383 掉到 355。
    编号只是显示层的事，绝不能动计数口径。
    """
    if len(chains) <= 1:
        return list(range(1, len(chains) + 1))
    info = []
    for idx, ch in enumerate(chains):
        # 头部锚点要连速度一起取：快速交接时，"按速度外推的落点"比"末位置"
        # 更接近新链的真实起点。
        head_t = min(ch, key=lambda t: (t.first_f, t.tid))
        tail_t = max(ch, key=lambda t: (t.last_f, -t.tid))
        info.append({
            "i": idx,
            "first": min(t.first_f for t in ch),
            "last": max(t.last_f for t in ch),
            "head": head_t.first_anchor,
            "head_v": _tail_velocity(head_t, at_head=True),
            "tail": tail_t.last_anchor,
            "tail_v": _tail_velocity(tail_t, at_head=False),
        })
    info.sort(key=lambda x: (x["first"], x["last"]))

    slots = []      # [{"end": 末帧, "tail": 末锚点, "tail_v": 末速度}]
    slot_of = [0] * len(chains)
    _dbg = bool(os.environ.get("HT_DBG_SLOT"))
    for it in info:
        best, best_cost = -1, None
        _cand = []
        for si, s in enumerate(slots):
            if s["end"] >= it["first"]:          # 必须严格不重叠
                continue
            gap = it["first"] - s["end"]
            d = math.hypot(it["head"][0] - s["tail"][0],
                           it["head"][1] - s["tail"][1])
            # 交接位移上限随间隔放大（v6.3）：
            # 间隔 <= motion_gap 帧时，允许 90px/帧 的快速移动，
            # 否则"拿完货快速抽手"这种 3~4 帧移动 250~290px 的交接会被
            # 判成新编号——用户看到的就是同一只手 H2 突然变 H3。
            limit = max_handover_px
            if gap <= motion_gap:
                limit = max(limit, motion_speed * max(gap, 1))
            if d > limit:
                continue
            cost = d + gap_w * gap
            # 快速交接：用速度外推的残差代替原始位移计费，让"继续沿原方向
            # 快速运动"的链更容易接上同一编号（与 build_links ⑤ 同口径）。
            if gap <= motion_gap and s.get("tail_v"):
                vx, vy = s["tail_v"]
                if math.hypot(vx, vy) > 0.0:
                    px, py = s["tail"][0] + vx * gap, s["tail"][1] + vy * gap
                    cost = min(cost, math.hypot(it["head"][0] - px,
                                                it["head"][1] - py)
                               + gap_w * gap)
            if best_cost is None or cost < best_cost:
                best, best_cost = si, cost
            _cand.append((si + 1, round(d, 1), gap, round(cost, 1)))
        if _dbg:
            print(f"    [slot] chain i={it['i']} f{it['first']}~{it['last']} "
                  f"head=({it['head'][0]:.0f},{it['head'][1]:.0f}) "
                  f"cand={_cand} -> slot {(best + 1) if best >= 0 else 'NEW'}")
        if best < 0:
            slots.append({"end": it["last"], "tail": it["tail"],
                          "tail_v": it["tail_v"]})
            best = len(slots) - 1
        else:
            slots[best]["end"] = it["last"]
            slots[best]["tail"] = it["tail"]
            slots[best]["tail_v"] = it["tail_v"]
        slot_of[it["i"]] = best + 1
    return slot_of


# ===================================================================== #
# 阶段 B-2：进柜后编号断裂修复（v6.9）
# ===================================================================== #
def _chain_obs(ch):
    """链内全部观测，按帧排序。"""
    return sorted([o for t in ch for o in t.obs], key=lambda o: (o[0], -o[2]))


def _chain_velocity(obs, at_head, k=3):
    """链头/链尾的瞬时速度(px/帧)，与 _tail_velocity 同口径但作用在整条链上。"""
    if len(obs) < 2:
        return (0.0, 0.0)
    if at_head:
        a, b = obs[0], obs[min(k, len(obs) - 1)]
    else:
        a, b = obs[max(0, len(obs) - 1 - k)], obs[-1]
    dt = b[0] - a[0]
    if dt <= 0:
        return (0.0, 0.0)
    return ((b[3][0] - a[3][0]) / dt, (b[3][1] - a[3][1]) / dt)


def repair_shelf_id_breaks(chains, hid_of_chain, poly,
                           break_min_depth=60.0, head_min_depth=-300.0,
                           max_gap=45, max_px=400.0, speed=180.0,
                           max_area_ratio=25.0, guard_px=80.0,
                           area_per_frame=1.5, size_k=1.5, dir_cos=0.5,
                           third_pen=40.0, gap_w=0.5, dbg=False,
                           merged_max_gap=3, merged_px=25.0, merged_move=150.0):
    """把「伸进柜子在柜内断掉、出来时换了编号」的两段链接回同一个编号。

    问题
    ----
    手伸进货架深处后，检测被货架/商品/自身手臂挡住，轨迹在柜内终止；
    抽手出来时 ByteTrack 已经开了新 id，离线拼接又因为「柜内遮挡期间手其实
    在移动」把这段当成另一只手 —— 结果同一次拿取在下半程换了编号，用户看到
    "H2 伸手进去，出来变成 H5"。`assign_hand_slots()` 的交接位移上限
    (`--slot-max-handover` 250px) 也拦不住：真实抽手 2~3 帧内位移 270~370px。

    与已有策略的分工
    ----------------
    - ByteTrack：单帧 IoU 关联，管不了跨 30+ 帧的遮挡；
    - 5 种碎片合并：只处理**已经成轨且时间相邻**的碎片，管不了「柜内断、柜口续」；
    - stitch ①货架特权：只在 (源尾, 目标头) **双方都能连**时比代价，管不了这里
      —— 断尾之后根本没有对手，是全新的链；
    - 本函数：专门处理「断点在柜内 → 续点在柜内/柜口」这一种拓扑。

    判定规则（R1~R6 全部满足才算一次可修复断裂）
    --------------------------------------------
    R1 断点在柜内：断尾观测 zone == Z_shelf 且 shelf_depth >= break_min_depth(60px)
    R2 续点在柜内或柜口：续点观测 shelf_depth >= head_min_depth(-120px)，
       即不深于柜门外 120px。从画面下方(Z_out 深处)走过来的不算 —— 那是另一个人
    R3 时间相邻：1 <= gap <= max_gap(45 帧 ≈ 2.3s)
    R4 位移可达：dist <= max(max_px=400, speed=180 × gap, size_k × sqrt(框面积))
       —— 抽手 3 帧走 300px 属于正常，用速度而不是绝对距离卡；
       近景大框（占画面 10~26%）的位移本来就有 400px 量级，
       所以上限还要跟框尺寸挂钩（size_k 默认 1.5，24 万 px² → 735px）
    R5 尺度连续：面积比同时受两条上限约束 ——
       ① 绝对上限 max_area_ratio(25)：柜内机位下同一只手的透视差异可以到 20 倍以上
       ② 间隔上限 area_per_frame(默认线性 1.5 倍/帧 → 面积 2.25^gap，下限 6)：
          透视变化是连续的，2 帧之内面积掉 23 倍等于线性尺度掉 4.8 倍，
          物理上做不到 —— 那一定是"另一件东西"（实测 2026031419…f140 的
          贴镜头巨框 24 万 px²，断后接上的是胸前那只橙色商品杯的误检链，
          用户看到的就是"H1 怎么跑到左手去了"）
    R6 不抢号：把续段并入断尾编号后，该编号的其它链不能与续段时间重叠
       （守住「同一帧不会出现两个同号手」的不变量）
    R7 方向一致：gap>=2 且断尾速度 >=20px/帧 时，断尾速度方向与「断点→续点」
       方向的余弦 >= dir_cos(0.5)。放宽 R4 之后它是挡住横向无关链的安全阀
       （抽手是连续的回收动作，不会突然横向平移）

    匹配逻辑
    --------
    所有 R1 链 × 所有 R2 链建候选边，按代价贪心一对一：
        cost = 外推残差 + gap_w*gap + 20*|log(面积比)| + third_pen*第三方占用
    外推残差 = |续点 - (断尾 + 断尾速度 × gap)|，比绝对值位移更贴近"手继续运动"；
    第三方占用 = 断点→续点之间，有别的链的观测落在断点位置 guard_px 内
    （说明那个位置一直有手在，只是被判成了另一只）。

    第四类情况（只识别、不自动改）：断尾之后手并没有消失，而是**续段被并进了
    另一条已存在的链** —— 那条链在断点前在别处，断点后出现在柜内同一位置。
    链层面看不到「新链头」，R1~R6 全部落空，只能按「断点后 <=3 帧、<=25px、
    且对方在接缝处位移 >=150px」识别出来，写进报告的 verdict=merged_into，
    留给人工或后续的链切分环节处理（切分会改游程，必须单独验证计数口径）。

    返回 (new_hid_of_chain, repairs, rejected, merged_into)
    """
    n = len(chains)
    if n < 2 or poly is None:
        return list(hid_of_chain), [], [], []

    def depth_of(o):
        return shelf_depth(poly, o[3])

    ends = []
    for ch in chains:
        obs = _chain_obs(ch)
        if not obs:
            ends.append(None)
            continue
        ho = obs[0]
        to = max(obs, key=lambda o: (o[0], o[2]))
        ends.append({
            "f0": ho[0], "f1": to[0],
            "head": ho[3], "tail": to[3],
            "head_zone": ho[4], "tail_zone": to[4],
            "head_dep": depth_of(ho), "tail_dep": depth_of(to),
            "head_area": _area(ho[1]), "tail_area": _area(to[1]),
            "head_v": _chain_velocity(obs, True),
            "tail_v": _chain_velocity(obs, False),
            "head_c": ho[2], "tail_c": to[2],
        })

    # 每条链的时间跨度（判断"并入后会不会撞号"）
    span = [(e["f0"], e["f1"]) if e else (0, 0) for e in ends]

    def hid_busy(hid, f0, f1, skip):
        for k in range(n):
            if k == skip or hid_of_chain[k] != hid:
                continue
            if span[k][0] <= f1 and f0 <= span[k][1]:
                return True
        return False

    def third_occupied(ti, f0, f1, ia, ja):
        """断点→续点之间，别的链是否占着断点附近（排除 ia/ja 自己）。"""
        for k in range(n):
            if k in (ia, ja):
                continue
            for t in chains[k]:
                for o in t.obs:
                    if f0 < o[0] < f1 and math.hypot(
                            o[3][0] - ti["tail"][0],
                            o[3][1] - ti["tail"][1]) <= guard_px:
                        return True
        return False

    cands, rejected, merged = [], [], []
    for ia, ti in enumerate(ends):
        if ti is None:
            continue
        # R1 断点在柜内
        if not (ti["tail_zone"] == "Z_shelf"
                and ti["tail_dep"] >= break_min_depth):
            continue
        best_rej = None   # (走到第几条规则, 说明, 候选链)；只留"走得最远"的那条
        def note(stage, msg, ja):
            nonlocal best_rej
            if best_rej is None or stage > best_rej[0]:
                best_rej = (stage, msg, ja)
        if dbg:
            _obs = _chain_obs(chains[ia])[-5:]
            _ta = " ".join(f"f{o[0]}:{_area(o[1]):.0f}" for o in _obs)
            print(f"    [idfix] 断尾 H{hid_of_chain[ia]} f{ti['f1']} "
                  f"({ti['tail_zone']} 深{ti['tail_dep']:.0f}) 末5帧面积 {_ta}")
        for ja, hj in enumerate(ends):
            if ja == ia or hj is None:
                continue
            if dbg:
                _obs = _chain_obs(chains[ja])[:5]
                _ha = " ".join(f"f{o[0]}:{_area(o[1]):.0f}" for o in _obs)
                print(f"        H{hid_of_chain[ja]} f{hj['f0']} {hj['head_zone']} "
                      f"深{hj['head_dep']:.0f} gap={hj['f0']-ti['f1']} 首5帧面积 {_ha}")
            # R2 续点在柜内或柜口
            # 必须用**区域**而不是纯深度：Z_trans 是柜口（手抽出来落到柜门前下方，
            # 深度能到 -200 以下），Z_out 是画面下半部（另一个人从远处走过来）。
            # 早期版本只用 depth >= -120，把 202603141927… 的抽手段
            # （Z_trans，深度 -206）整个挡在门外，一处都没修上。
            if hj["head_zone"] not in ("Z_shelf", "Z_trans") \
                    or hj["head_dep"] < head_min_depth:
                note(2, "R2_续点不在柜内/柜口", ja)
                continue
            # R3 时间相邻
            gap = hj["f0"] - ti["f1"]
            if gap < 1 or gap > max_gap:
                if gap >= 1:
                    note(3, "R3_间隔%d帧>%d" % (gap, max_gap), ja)
                continue
            # R4 位移可达（尺度自适应）
            # 手贴到镜头前时，1 帧走 400px 是正常物理：占据 26% 画面的大框
            # （24 万 px²）抽出来必然位移巨大。用绝对阈值卡会把这类全部挡掉
            # —— 全量 21 处断号里有 9 处属于"近景/快速移动"，与遮挡无关。
            # 所以允许位移跟着框尺寸走：手多大，就能走多远。
            dist = math.hypot(hj["head"][0] - ti["tail"][0],
                              hj["head"][1] - ti["tail"][1])
            size_term = size_k * math.sqrt(max(ti["tail_area"], hj["head_area"]))
            limit = max(max_px, speed * max(gap, 1), size_term)
            if dist > limit:
                note(4, "R4_距离%.0f>%.0f" % (dist, limit), ja)
                continue
            # R5 尺度连续（组合判据）
            # 单看面积比不可靠：柜内摄像头下，手伸到镜头前占 25% 画面、
            # 抽到柜口只剩 1%，同一只手能有 23 倍差异（实测 202603141927…）。
            # 但"同一只手"要求这个变化是**连续**的：
            #   ① 面积剧变只有在同时又隔了很久时才可疑 → ar > 8 且 gap > 8 否决；
            #   ② 间隔很短时面积不能突变 —— 每帧线性尺度最多变 area_per_frame(1.5)
            #      倍，即面积最多变 1.5^2 = 2.25 倍/帧。gap=2 时上限 6 倍，
            #      实测那条 23 倍的"续段"其实是胸前商品杯的误检链，不是手。
            ar = (max(ti["tail_area"], hj["head_area"]) /
                  max(1.0, min(ti["tail_area"], hj["head_area"])))
            ar_cap = max(6.0, (area_per_frame ** 2) ** max(gap, 1))
            if ar > max_area_ratio or (ar > 8.0 and gap > 8) or ar > ar_cap:
                note(5, "R5_面积比%.1f/gap%d(上限%.0f)"
                        % (ar, gap, min(max_area_ratio, ar_cap)), ja)
                continue
            # R7 方向一致（把 R4 放宽之后的安全阀）
            # 抽手是"往回收"的连续动作，断尾速度方向与"断点→续点"方向应当一致。
            # 放宽位移上限后，唯一还能挡住"接上别处一条无关链"的就是这条：
            # 横向平移/往身体方向走都不满足 cos>=0.5。速度太小(遮挡期基本不动)
            # 时没有方向可言，直接跳过。
            if gap >= 2:
                vx0, vy0 = ti["tail_v"]
                sp = math.hypot(vx0, vy0)
                if sp >= 20.0 and dist > 1e-6:
                    cosd = ((hj["head"][0] - ti["tail"][0]) * vx0
                            + (hj["head"][1] - ti["tail"][1]) * vy0) \
                        / (dist * sp)
                    if cosd < dir_cos:
                        note(7, "R7_方向不一致cos%.2f" % cosd, ja)
                        continue
            # 已经是同一编号：无需修复
            if hid_of_chain[ia] == hid_of_chain[ja]:
                continue
            # R6 不抢号
            if hid_busy(hid_of_chain[ia], span[ja][0], span[ja][1], ja):
                note(6, "R6_编号已被占用", ja)
                continue
            # 外推残差
            vx, vy = ti["tail_v"]
            px, py = ti["tail"][0] + vx * gap, ti["tail"][1] + vy * gap
            res = math.hypot(hj["head"][0] - px, hj["head"][1] - py)
            res = min(res, dist)
            third = third_occupied(ti, ti["f1"], hj["f0"], ia, ja)
            cost = (res + gap_w * gap + 20.0 * abs(math.log(max(ar, 1e-6)))
                    + (third_pen if third else 0.0))
            cands.append({"ia": ia, "ja": ja, "cost": cost, "gap": gap,
                          "dist": dist, "res": res, "ar": ar, "third": third})
        if best_rej is not None and not any(c["ia"] == ia for c in cands):
            # 匹配不上时再查一种情况：手其实没消失，只是「续段被并进了另一条
            # 已存在的链」—— 那条链在断点之前就在别处，在断点后突然出现在柜内
            # 同一位置。链层面看不到「新链头」，所以 R1~R6 全部落空。
            # 这里只做**识别**并写进报告（verdict=merged_into），不改编号：
            # 要改必须把那条链切开重算游程，会动到进柜计数口径，
            # 不能顺手做（见 docs 里 v6.7/v6.8 的教训）。
            mm = None
            for jb, chb in enumerate(chains):
                if jb == ia:
                    continue
                obs_b = _chain_obs(chb)
                prev = None
                for o in obs_b:
                    if o[0] <= ti["f1"]:
                        prev = o
                        continue
                    if o[0] - ti["f1"] > merged_max_gap:
                        break
                    dd = math.hypot(o[3][0] - ti["tail"][0],
                                    o[3][1] - ti["tail"][1])
                    if dd <= merged_px and prev is not None:
                        mv = math.hypot(o[3][0] - prev[3][0],
                                        o[3][1] - prev[3][1])
                        if mv >= merged_move:
                            mm = {"ja": jb, "f": o[0], "dist": dd, "move": mv,
                                  "hid_b": hid_of_chain[jb]}
                    break
            if mm is not None:
                merged.append({"ia": ia, "hid": hid_of_chain[ia],
                               "hid_b": mm["hid_b"], "f": ti["f1"],
                               "resume_f": mm["f"], "dist": round(mm["dist"], 1),
                               "move": round(mm["move"], 1)})
                continue
            rejected.append({"ia": ia, "ja": best_rej[2], "why": best_rej[1],
                             "f": ti["f1"], "hid": hid_of_chain[ia]})

    cands.sort(key=lambda c: c["cost"])
    used_tail, used_head, repairs = set(), set(), []
    for c in cands:
        ia, ja = c["ia"], c["ja"]
        if ia in used_tail or ja in used_head:
            continue
        if hid_of_chain[ia] == hid_of_chain[ja]:
            continue
        if hid_busy(hid_of_chain[ia], span[ja][0], span[ja][1], ja):
            continue
        old_hid = hid_of_chain[ja]
        hid_of_chain[ja] = hid_of_chain[ia]
        used_tail.add(ia)
        used_head.add(ja)
        ti, hj = ends[ia], ends[ja]
        # 动作方向：断尾在柜内深处 → 续点在柜口 = 取出；反之为放入
        act = "取出" if hj["head_dep"] < ti["tail_dep"] else "放入/移位"
        repairs.append({
            "from_hid": hid_of_chain[ia], "to_hid_before": old_hid,
            "break_f": ti["f1"], "resume_f": hj["f0"],
            "gap": c["gap"], "dist": round(c["dist"], 1),
            "residual": round(c["res"], 1), "area_ratio": round(c["ar"], 2),
            "tail_dep": round(ti["tail_dep"], 1),
            "head_dep": round(hj["head_dep"], 1),
            "third": c["third"], "cost": round(c["cost"], 1), "action": act,
        })
        if dbg:
            print(f"    [idfix] H{repairs[-1]['from_hid']} <- H{old_hid} "
                  f"断于 f{ti['f1']}(深{ti['tail_dep']:.0f}) "
                  f"续于 f{hj['f0']}(深{hj['head_dep']:.0f}) "
                  f"gap={c['gap']} dist={c['dist']:.0f} res={c['res']:.0f} "
                  f"ar={c['ar']:.2f} third={c['third']}")

    # 编号压缩：被腾空的编号不留下空洞（否则产物里出现 H1/H3 没有 H2）
    used = sorted(set(hid_of_chain))
    remap = {h: i + 1 for i, h in enumerate(used)}
    new_hid = [remap[h] for h in hid_of_chain]
    for r in repairs:
        r["from_hid"] = remap.get(r["from_hid"], r["from_hid"])
        r["to_hid_before"] = remap.get(r["to_hid_before"], r["to_hid_before"])
    for r in rejected:
        r["hid"] = remap.get(r["hid"], r["hid"])
    return new_hid, repairs, rejected, merged


def merge_chain_timeline(chain):
    """把链内所有 track 的观测按帧排序合并成一条时间线。

    按帧去重：允许"短暂重叠接续"之后，同一个手位下可能有两条 track 在同一帧
    都留下了观测（重叠的 1~2 帧）。同一帧里同一只手只能在一个位置/一个区域，
    重复观测会让 zone_frames 多算一帧、并把两次观测的深度混在一起。
    这里每帧只保留置信度最高的那条。
    """
    pts = []
    for t in chain:
        for o in t.obs:
            pts.append((o[0], o[1], o[2], o[3], o[4], t.tid, o[5]))
    pts.sort(key=lambda p: (p[0], -p[2], p[5]))
    out = []
    for p in pts:
        if out and p[0] == out[-1][0]:
            continue           # 同帧重复，保留置信度更高的那条（已按 conf 降序）
        out.append(p)
    return out


def zone_runs(timeline, max_gap=3, poly=None):
    """把时间线切成同区连续段。

    注意：同区但**帧号不连续**（中间是遮挡/漏检）不能合并成一段——
    否则"进柜 f48-53"和"再进柜 f84-95"会被并成一次连续停留，
    导致拿货次数少算。断开处由 runs_to_events 标记为"遮挡期推断"。
    """
    runs = []
    for item in timeline:
        f, zone = item[0], item[-3] if len(item) >= 7 else item[2]
        tid = item[-1] if len(item) >= 6 else -1
        anchor = item[3] if len(item) >= 4 else (0.0, 0.0)
        if (runs and runs[-1]["zone"] == zone
                and f - runs[-1]["end"] <= max_gap):
            runs[-1]["end"] = f
            runs[-1]["n"] += 1
            runs[-1]["track"] = tid
            runs[-1]["end_anchor"] = anchor
            runs[-1].setdefault("zone_frames", {zone: 0})
            runs[-1]["zone_frames"][zone] = runs[-1]["zone_frames"].get(zone, 0) + 1
            runs[-1]["depths"].append(
                shelf_depth(poly, anchor) if (poly is not None and zone == "Z_shelf")
                else 0.0)
        else:
            runs.append({"zone": zone, "start": f, "end": f, "n": 1, "track": tid,
                         "start_anchor": anchor, "end_anchor": anchor,
                         "zone_frames": {zone: 1},
                         "depths": [shelf_depth(poly, anchor)
                                    if (poly is not None and zone == "Z_shelf") else 0.0]})
    return runs


def shelf_depth(poly, anchor):
    """锚点伸进货架区的深度(px)。正值=在柜内深处，负值=在柜口外。"""
    if poly is None or anchor is None:
        return -1e9
    return float(cv2.pointPolygonTest(poly, (float(anchor[0]), float(anchor[1])), True))


def merge_runs(runs, min_len, merge_gap, max_run, shelf_min_len=None,
               poly=None, deep_thresh=60.0, shelf_min_depth=35.0,
               depth_mode="hybrid"):
    """区域段去抖 + 合并。

    三个问题（实测于 20260310192219918308709089513482）：
      ① 手在货架线附近抖动 → 产生 2~4 帧的碎段，被误算成一次进柜
      ② 遮挡期把同一次动作切成两段（中间是长时间"看不见"）
      ③ 短间隔的两次进出其实是同一次动作的抖动

    规则：
      - 长度 < min_len 的段视为抖动，合并到相邻段
      - 同区两段之间间隔 <= merge_gap 帧 → 视为同一次动作，合并
      - 合并后单段超过 max_run 帧 → 说明中间有大空洞，按空洞切回多段
        （大空洞通常是"手离开画面又回来"，是真实的两次动作）
    """
    if not runs:
        return runs
    if shelf_min_len is None:
        shelf_min_len = min_len
    # ① 先按"长度不足"合并（短段吸收到前一段；若无前段则吸收到后一段）
    #    阈值按区域区分：Z_shelf 段用较低阈值——真实取货动作可能只持续 0.3 秒
    #    （实测 f48-53 只有 6 帧却是真实的一次进柜），而 Z_trans/Z_out 是抖动重灾区，
    #    用高阈值过滤。
    runs = [dict(r) for r in runs]
    changed = True
    while changed and len(runs) > 2:
        changed = False
        for i, r in enumerate(runs):
            zf = r.get("zone_frames") or {}
            own_n = zf.get(r["zone"], r["n"])
            if r["zone"] == "Z_shelf":
                # Z_shelf 段用双条件：在架内够久 且 真的伸进柜内够深
                # 深度判据：**最大深度**卡门槛 + **平均深度**卡下限（各占一半）。
                #
                # 只用平均：一次「伸进去 → 抓 → 退出来」的动作，退出来那几帧
                # 深度是负的，会把平均拉低。实测 f218..227 伸到 +40px 后退回
                # -14px，平均只有 23.8 < 35，整段被当抖动吃掉（进柜 4→3，GT=4）。
                #
                # 只用最大：又太松。手在柜口浅处擦一下就退，max 也能过线，
                # 全量实测进柜从 360 涨到 388、件数误差 139→153。
                #
                # 两者都卡：max 证明"确实伸进去了"，avg 证明"停留够久没马上退"。
                _depths = r.get("depths") or [0.0]
                max_d = max(_depths)
                avg_d = sum(_depths) / len(_depths)
                # 三种判据可 A/B：
                #   avg    只用平均（v6.1 及以前）——保守，长视频容易少算（浅伸手被吃）
                #   max    只用最大（v6.2）——最松，全量实测进柜 360→388 过度计数
                #   hybrid max 过线 且 avg >= 0.7×阈值（当前默认）
                if depth_mode == "avg":
                    ok_depth = avg_d >= shelf_min_depth
                elif depth_mode == "max":
                    ok_depth = max_d >= shelf_min_depth
                else:
                    ok_depth = (max_d >= shelf_min_depth
                                and avg_d >= shelf_min_depth * 0.7)
                if own_n >= shelf_min_len and ok_depth:
                    continue
                # 否则视为抖动（手只在柜口浅处晃 / 停留太短）→ 吸收到相邻段
            else:
                if own_n >= min_len:
                    continue
            # 抖动段：吸收到相邻段（优先前一段，前段同区时更合理）
            #
            # 重要：depths 是「Z_shelf 段专属」的统计量（柜内深度），
            # 跨区吸收时**绝不能**把别的区的 depths 追加进来——
            # 否则 Z_trans 段（depths 全 0）会把 Z_shelf 段的平均深度拉低，
            # 反而把一段真实的进柜误判成抖动吃掉。
            # 实测：视频A 手#1 的 f48-53 段 avgdepth=39.6（真实进柜），
            # 吸收 Z_trans f9-13 后被拉到 26.7 → 进柜次数 2 变 1。
            same_zone = (runs[i - 1]["zone"] == r["zone"]) if i > 0 \
                else (len(runs) > 1 and runs[1]["zone"] == r["zone"])
            if i > 0:
                tgt = runs[i - 1]
                if same_zone:
                    tgt["end"] = r["end"]
                    tgt["end_anchor"] = r.get("end_anchor", tgt.get("end_anchor"))
            elif len(runs) > 1:
                tgt = runs[1]
                if same_zone:
                    tgt["start"] = r["start"]
                    tgt["start_anchor"] = r.get("start_anchor", tgt.get("start_anchor"))
            else:
                break
            # 帧数与深度按区累加；depths 只在同区时合并
            tgt["n"] = tgt["n"] + r["n"]
            zf = tgt.setdefault("zone_frames", {tgt["zone"]: 0})
            for k, v in (r.get("zone_frames") or {}).items():
                zf[k] = zf.get(k, 0) + v
            if same_zone:
                tgt.setdefault("depths", []).extend(r.get("depths", []))
            runs.pop(i)
            changed = True
            break
    # ② 相邻同区段 → 有条件合并
    #    runs 里相邻的两段若同区，说明中间**没有任何其他区的观测**。
    #    但这既可能是"同一次动作被遮挡切开"，也可能是"手真的离开又回来"，
    #    需用「柜内深度」区分：
    #      - 边界处手在柜内深处 → 手一直在柜内没出来 → 同一次动作 → 合并
    #      - 边界处手在柜口浅处 → 手出来过又回去 → 两次动作 → 不合并
    #    poly 为 None 时退化为"一律合并"（不做深度判断）。
    merged = []
    for r in runs:
        if merged:
            last = merged[-1]
            gap = r["start"] - last["end"] - 1
            same = last["zone"] == r["zone"]
            if same and gap <= merge_gap:
                last["end"] = r["end"]
                last["n"] = last["n"] + r["n"]
                last["end_anchor"] = r.get("end_anchor", last.get("end_anchor"))
                _mz = last.setdefault("zone_frames", {last["zone"]: 0})
                for k, v in (r.get("zone_frames") or {}).items():
                    _mz[k] = _mz.get(k, 0) + v
                last.setdefault("depths", []).extend(r.get("depths", []))
                continue
            if same and poly is not None and last["zone"] == "Z_shelf":
                d1 = shelf_depth(poly, last.get("end_anchor"))
                d2 = shelf_depth(poly, r.get("start_anchor"))
                if d1 >= deep_thresh and d2 >= deep_thresh:
                    last["end"] = r["end"]
                    last["n"] = last["n"] + r["n"]
                    last["end_anchor"] = r.get("end_anchor", last.get("end_anchor"))
                    _mz = last.setdefault("zone_frames", {last["zone"]: 0})
                    for k, v in (r.get("zone_frames") or {}).items():
                        _mz[k] = _mz.get(k, 0) + v
                    last.setdefault("depths", []).extend(r.get("depths", []))
                    continue
        merged.append(dict(r))
    # ③ 合并后单段过长 → 说明中间有大空洞，切成多段（每段都够长才算一次动作）
    out = []
    for r in merged:
        if r["n"] > max_run and r["zone"] == "Z_shelf":
            # 长段本身是"手在柜内很久"，算 1 次进柜即可，不切
            out.append(r)
        else:
            out.append(r)
    return out


def runs_to_events(runs, fps):
    """段 → ENTER/EXIT 事件，间隔大的标记为遮挡期推断。"""
    events = []
    for i, r in enumerate(runs):
        if i == 0:
            events.append({"event": "ENTER", "zone": r["zone"], "frame_idx": r["start"],
                           "t": round(r["start"] / fps, 2), "note": ""})
        else:
            prev = runs[i - 1]
            gap = r["start"] - prev["end"] - 1
            note = "遮挡期推断" if gap > 2 else ""
            events.append({"event": "EXIT", "zone": prev["zone"], "frame_idx": prev["end"],
                           "t": round(prev["end"] / fps, 2), "note": note})
            events.append({"event": "ENTER", "zone": r["zone"], "frame_idx": r["start"],
                           "t": round(r["start"] / fps, 2), "note": note})
    last = runs[-1]
    events.append({"event": "EXIT", "zone": last["zone"], "frame_idx": last["end"],
                   "t": round(last["end"] / fps, 2), "note": "结束"})
    return events


# ===================================================================== #
# 画图
# ===================================================================== #
def draw_zones(vis, poly, door_y, H, W):
    ov = vis.copy()
    if poly is not None:
        cv2.fillPoly(ov, [poly.astype(np.int32)], (255, 225, 120))
    cv2.rectangle(ov, (0, door_y), (W, H), (200, 200, 200))
    out = cv2.addWeighted(ov, 0.14, vis, 0.86, 0)
    if poly is not None:
        cv2.polylines(out, [poly.astype(np.int32)], True, (0, 200, 200), 2)
    cv2.line(out, (0, door_y), (W, door_y), (0, 190, 255), 2)
    return out


def draw_hand(frame, hid, tid, xyxy, zone, anchor):
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    col = COL.get(zone, (200, 200, 200))
    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
    cv2.putText(frame, f"H{hid}", (x1, max(y1 - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.circle(frame, (int(anchor[0]), int(anchor[1])), 3, (0, 0, 255), -1)


def draw_untracked(frame, xyxy, conf, zone, anchor):
    """未被 tracker 采纳的检测框：亮青虚线，表示'这一帧确实检出了手，
    但 tracker 没能把它关联到已有轨迹'。

    颜色固定用 UNTRACKED_COL（不再跟区域色），线宽 2：
    区域色里 Z_out 以前是灰的，手收回柜外时正好压在深色衣服上，
    灰虚线肉眼根本看不见，看起来就像"这一帧漏检了"。
    """
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    col = UNTRACKED_COL
    # 虚线矩形
    step = 8
    for x in range(x1, x2, step * 2):
        cv2.line(frame, (x, y1), (min(x + step, x2), y1), col, 2)
        cv2.line(frame, (x, y2), (min(x + step, x2), y2), col, 2)
    for y in range(y1, y2, step * 2):
        cv2.line(frame, (x1, y), (x1, min(y + step, y2)), col, 2)
        cv2.line(frame, (x2, y), (x2, min(y + step, y2)), col, 2)
    cv2.putText(frame, f"untracked {conf:.2f}", (x1, max(y1 - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)


def hud(frame, idx, total, fps, dets, n_raw, n_merged, n_held, door_y):
    cv2.rectangle(frame, (0, 0), (640, 78), (0, 0, 0), -1)
    cv2.putText(frame, f"f{idx}/{total} t={idx/fps:.2f}s  raw={n_raw} merged={n_merged} "
                       f"held={n_held} dets={len(dets)}",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"绿=Z_shelf 黄=Z_trans 品红=Z_out  青虚线=未跟踪",
                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return frame


def verify_video(mp4_out):
    """抽样检查 demo 里到底有没有画出框。

    原来只统计"绿色像素"（COL 里的 Z_shelf 色），但框是按区域分色的：
    Z_shelf 绿 / Z_trans 黄 / Z_out 灰。一条视频如果手一直在柜口（黄框），
    绿色像素本来就不足 200，会误报"框像素异常"。改成三种框色取最大。
    """
    cap = cv2.VideoCapture(mp4_out)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    hit = -1
    for pos in (n // 2, n // 3, n * 2 // 3):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(pos, 0))
        ok, fr = cap.read()
        if not ok:
            continue
        b, g, r = cv2.split(fr.astype(np.int16))
        green = ((g > 150) & (r < 120) & (b < 120)).sum()     # Z_shelf 绿框
        yellow = ((g > 150) & (b < 120) & (r > 150)).sum()    # Z_trans 黄框
        mv = int(max(green, yellow))
        hit = max(hit, mv)
    cap.release()
    return hit


def pick_random(videos, seed=None, want_qty=0):
    pool = [v for v in videos if (not want_qty or v["qty"] == want_qty)]
    if not pool:
        raise SystemExit(f"没有 qty={want_qty} 的视频")
    rng = random.Random(seed) if seed is not None else random.SystemRandom()
    return rng.choice(pool), len(pool)


# ===================================================================== #
# 单条视频处理
# ===================================================================== #
def process_video(model, v, args, poly):
    vid = v["video_id"]
    mp4 = os.path.join(DS, v["mp4"])
    gt_qty = sum(i["count"] for i in v["gt"])
    gt_items = ", ".join(f"{i['stdSkuCode']}×{i['count']}" for i in v["gt"])

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(DS, "output", f"handtrack_{vid[:8]}_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    crop_dir = os.path.join(out_dir, "crops")
    if args.extract_crops:
        os.makedirs(crop_dir, exist_ok=True)

    print("=" * 78)
    print("手部区域判定 + ByteTrack 跟踪 + 离线轨迹拼接（阶段 A + B）")
    print("=" * 78)
    print(f"  video_id : {vid}")
    print(f"  配置     : imgsz={args.imgsz} conf={args.conf} "
          f"weights={os.path.basename(os.path.dirname(os.path.dirname(args.weights)))}")
    print(f"  面积门槛 : min={args.min_area_ratio:.4f} "
          f"small={args.small_area_ratio:.4f}@conf>={args.small_area_conf} "
          f"gate={args.small_gate_px}px/{args.small_gate_lookback}帧")
    print(f"  GT       : {gt_items}  (共 {gt_qty} 件)")
    print(f"  框合并   : iou={args.merge_iou} dist={args.merge_dist_ratio} "
          f"area={args.merge_max_area_ratio} mode={args.merge_mode}")
    print(f"  区域锚点 : {args.anchor_mode}   滞回={args.zone_margin}px  door_y={args.door_y}")
    print(f"  拼接     : max_gap={args.link_max_gap}帧 max_dist={args.link_max_dist}px "
          f"dist_cap={args.link_dist_cap} max_speed={args.link_max_speed}px/帧")
    print(f"  手持物   : {'过滤' if args.filter_held else '不过滤'}"
          f"{' (aspect>=' + str(args.held_aspect) + ')' if args.filter_held else ''}")
    print(f"  输出目录 : {out_dir}\n")

    cap0 = cv2.VideoCapture(mp4)
    H0 = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W0 = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap0.release()
    print("  ROI      : " + ("已加载（Z_shelf=ROI 多边形内）" if poly is not None else "未找到！Z_shelf 退化为空"))

    from ultralytics.trackers.byte_tracker import BYTETracker
    # 注意：tracker 的三个阈值必须与检测 conf **解耦**。
    # 之前写成 min(0.25, conf)，conf 一降，track_high/new_track 门槛跟着降 →
    # 低分框被拿去建轨却匹配不上，丢弃率反而升高（实测 31.2% → 38.6%）。
    # 正确做法：检测端宽松收框，tracker 端保持严格建轨。
    targs = argparse.Namespace(
        track_high_thresh=args.track_high_thresh,
        track_low_thresh=args.track_low_thresh,
        new_track_thresh=args.new_track_thresh,
        track_buffer=args.track_buffer,
        match_thresh=args.match_thresh,
        # v6.7 fuse_score 默认关闭。
        # ultralytics 的 fuse_cost = 1 - IoU * det_score，未确认轨的匹配阈值被
        # 硬编码为 0.7（byte_tracker._unconfirmed_association，无法通过参数调），
        # 也就是要求 IoU*conf > 0.3。手快速移动时相邻帧 IoU 只有 0.25~0.35，
        # 再乘上 0.5 左右的 conf 就只剩 0.15~0.25 → 每帧都匹配不上 →
        # 每帧新建轨、每帧都停在 is_activated=False → 该段全部输出 untracked
        # （20260317… f280..296，用户看到的「最后一次拿取时手是 unknown」）。
        # 关闭后只按 IoU 判关联（thresh 0.7 → IoU>0.3 即可），这段能接上。
        fuse_score=not args.no_fuse_score,
    )
    btr = BYTETracker(args=targs)

    cap = cv2.VideoCapture(mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 货架区判定线（用 ROI 多边形下界的近似：这里取门线以上）
    static_filter = StaticFilter(min_area=0.0,
                                 max_area=args.static_max_area,
                                 min_frames=args.static_min_frames,
                                 max_std=args.static_max_std,
                                 max_span=int(args.static_window * fps))

    tracks = {}                 # tid -> Track
    frame_dets = []             # 每帧的检测记录，供渲染与裁图
    n_false_total = 0           # 被检测侧过滤掉的误检框总数
    n_tiny = 0                  # 被面积门槛丢掉的小框数
    n_static = 0                # 被判为静止物体而摘掉的观测数（v6.8）
    n_huge = 0                  # 被面积上限丢掉的大框数（v6.8）
    recent_anchors = []         # 最近几帧所有已跟踪手的锚点，用于小框的连续性门控
    recent_small = []           # 最近几帧的**原始小框**（不管最终留没留），用于运动性门控
    idx = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        bright = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        raw_dets = []
        cur_small = []
        if bright >= DARK_MEAN:
            r = model.predict(frame, conf=args.conf, iou=args.nms_iou, imgsz=args.imgsz,
                              device=args.device, verbose=False, max_det=20)[0]
            for xyxy, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = [float(v) for v in xyxy]
                area = max(0.0, x2 - x1) * max(0.0, y2 - y1) / (W0 * H0)
                cf = float(c)
                if area < args.min_area_ratio:
                    n_tiny += 1
                    continue
                # v6.8 面积上限默认关闭（设为 0）。逐帧砍大面积框会误杀
                # 广角/贴镜头机位上的真手（实测某片真手 11~12%，conf 0.85~0.91），
                # 全量 124 条从 55 掉到 51。改用轨迹级判定：drop_body_tracks()。
                if (0 < args.max_area_ratio < area
                        and cf < args.max_area_conf):
                    n_huge += 1
                    continue
                if area < args.small_area_ratio:
                    # 小框分两种：手伸进货架深处后自然变小（该留），
                    # 货架商品/反光被误检成小框（该扔）。
                    #
                    # v6.2 关键修正：**门控只对 Z_shelf 生效**。
                    # 当初加这道门是为了挡"货架里的商品、价签、反光"，它们全在
                    # ROI 多边形内。而手往柜外下方收回时框会自然变小（离镜头远），
                    # 位置在 Z_trans / Z_out —— 那里根本没有货架商品可误检。
                    # 对柜口/柜外的框套用货架门控，只会把手整段拒掉：
                    # 实测 demo f430..484 共 55 帧全丢（用户看到的 f463 没框）。
                    #
                    # 货架区内仍用两条证据：① 邻近已追踪手 ② 与历史原始小框相比在移动
                    _c = box_anchor((x1, y1, x2, y2), args.anchor_mode)
                    cur_small.append((idx, (x1, y1, x2, y2)))
                    if cf < args.small_area_conf:
                        n_tiny += 1
                        continue
                    _z = zone_of(_c, poly, args.door_y, None, args.zone_margin)
                    if (args.small_gate_all_zones or _z == "Z_shelf") and not (
                            _near_anchors((x1, y1, x2, y2), recent_anchors,
                                          args.anchor_mode, args.small_gate_px,
                                          idx, args.small_gate_lookback)
                            or _moving_small((x1, y1, x2, y2), recent_small,
                                             args.anchor_mode,
                                             1e9 if args.no_small_move else args.small_move_px,
                                             args.small_gate_px * 1.6,
                                             idx, args.small_gate_lookback,
                                             multi=not args.small_move_anchor_only)):
                        n_tiny += 1
                        continue
                raw_dets.append({"xyxy": (x1, y1, x2, y2), "conf": cf})
            # 检测侧误检过滤（横向薄条 / 边缘低置信）
            if args.filter_false:
                raw_dets, n_false, _ = filter_false_dets(
                    raw_dets, W0, H0, args.det_min_ar,
                    args.det_edge_px, args.det_edge_conf, args.det_min_conf)
                n_false_total += n_false

        # ① 框合并（tracker 之前）
        merged = merge_dets(raw_dets, args.merge_iou, args.merge_dist_ratio,
                            args.merge_max_area_ratio, args.merge_mode)
        if os.environ.get("HT_DBG_FIDX") and 90 <= idx <= 110:
            f_ = lambda ds: " ".join(f"({int(d['xyxy'][0])},{int(d['xyxy'][1])},"
                                     f"{int(d['xyxy'][2])},{int(d['xyxy'][3])},{d['conf']:.2f})"
                                     for d in ds)
            print(f"    [f{idx}] raw={len(raw_dets)}:{f_(raw_dets)}  =>  merged={len(merged)}:{f_(merged)}")

        # ② 手持物过滤
        kept, n_held = [], 0
        for d in merged:
            if args.filter_held and is_held_object(d["xyxy"], W0, H0,
                                                    args.held_aspect, args.held_max_area):
                n_held += 1
                continue
            kept.append(d)

        # ③ ByteTrack
        recs = []
        untracked = []
        if kept:
            from ultralytics.engine.results import Boxes
            arr = np.array([[b["xyxy"][0], b["xyxy"][1], b["xyxy"][2], b["xyxy"][3],
                             b["conf"], 0.0] for b in kept], dtype=np.float32)
            boxes = Boxes(arr, (H0, W0))
            out = btr.update(boxes, None)
            # adopted_idx = ByteTrack 本帧真正采纳的检测下标（out 每行末位就是 det idx）
            adopted_idx = set()
            for t in out:
                tid = int(t[4])
                adopted_idx.add(int(t[-1]))
                xyxy = tuple(float(v) for v in t[:4])
                conf = float(t[5])
                anchor = box_anchor(xyxy, args.anchor_mode)
                zone = zone_of(anchor, poly, args.door_y, None, args.zone_margin)
                tr = tracks.get(tid)
                if tr is None:
                    tr = Track(tid)
                    tracks[tid] = tr
                tr.add(idx, xyxy, conf, anchor, zone)
                recs.append({"tid": tid, "xyxy": xyxy, "conf": conf,
                             "center": anchor, "zone": zone})
            # 静态物体过滤：轨迹位置长期不动 → 商品误检，整条丢弃
            #
            # v6.8 说明：这里以前只给 rec 打了个 `r["static"]=True` 的标记，
            # **但没有任何地方读这个标记**，而观测早在上面 tr.add() 时
            # 就写进 Track 了 —— 等于整套静态过滤是空转。
            # 现在补上真正摘观测的实现，但**默认关闭**（--static-drop）：
            # 全量 124 条实测开启后 51/124（v6.7 是 55/124），
            # 31 条进柜次数变化，多数是少算——真手停下来摸货时也会被判静止。
            # 需要时再单独开，并配合 --static-max-std / --static-min-frames 调。
            if args.filter_static:
                _st = []
                for r in recs:
                    area = ((r["xyxy"][2] - r["xyxy"][0]) *
                            (r["xyxy"][3] - r["xyxy"][1])) / (W0 * H0)
                    if static_filter.observe(r["tid"], idx, r["xyxy"], area):
                        r["static"] = True
                        if args.static_drop:
                            _st.append(r)
                if _st:
                    for r in _st:
                        trx = tracks.get(r["tid"])
                        if trx is not None:
                            trx.obs = [o for o in trx.obs if o[0] != idx]
                            trx.rebuild()
                        recs.remove(r)
                    n_static += len(_st)
            # ByteTrack 的 is_activated 机制：新建轨迹要等下一帧被匹配上才输出。
            # 所以「被采纳」只能以 out 为准。out 里没有的下标 = 没被采纳，分两种：
            #   ① 未匹配上任何轨迹（纯误检候选 / 漏跟）
            #   ② 新建但尚未激活的轨迹（下一帧才会转正）
            # 两种都用虚线画出，保证画面上不会凭空少一个框；
            # 但都不建轨迹，避免产生大量碎片轨迹。
            # （历史 bug：这里曾把 adopted_idx 清空重建，导致只有未激活的才算"未采纳"，
            #   真正被追踪的框反而全被画成虚线，且与实框完全重合。）
            _dbg_unact = set()
            if os.environ.get("HT_DBG_UNTRACKED"):
                for st in btr.tracked_stracks:
                    if not st.is_activated and st.idx is not None and 0 <= int(st.idx) < len(kept):
                        _dbg_unact.add(int(st.idx))
            for i, b in enumerate(kept):
                if i in adopted_idx:
                    continue
                anchor = box_anchor(b["xyxy"], args.anchor_mode)
                zone = zone_of(anchor, poly, args.door_y, None, args.zone_margin)
                untracked.append({"xyxy": tuple(b["xyxy"]), "conf": b["conf"],
                                  "center": anchor, "zone": zone})
            if os.environ.get("HT_DBG_UNTRACKED"):
                # 诊断：虚线条数中，有多少是"本来已被追踪"（应为 0，否则就是重复画框）
                _dup = sum(1 for i, b in enumerate(kept)
                           if i in adopted_idx
                           and any(abs(b["xyxy"][0] - u["xyxy"][0]) < 1 for u in untracked))
                _maxiou = 0.0
                for u in untracked:
                    for r in recs:
                        _maxiou = max(_maxiou, _iou_xyxy(u["xyxy"], r["xyxy"]))
                print(f"  [dbg] f{idx:4d} kept={len(kept):2d} out={len(out):2d} "
                      f"adopted={len(adopted_idx):2d} unact={len(_dbg_unact):2d} "
                      f"untracked={len(untracked):2d} 重复画框={_dup:2d} "
                      f"虚线vs实框最大IoU={_maxiou:.2f}")
        frame_dets.append((recs, untracked))
        if os.environ.get("HT_DBG_DET"):
            for rr in recs:
                x1, y1, x2, y2 = rr["xyxy"]
                print(f"  [det] f{idx:4d} tid{rr['tid']:>6} "
                      f"box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}) "
                      f"wh=({x2 - x1:.0f}x{y2 - y1:.0f}) conf={rr['conf']:.2f} "
                      f"{rr['zone']}")
        # 维护"最近几帧已跟踪手的锚点"，供下一帧的小框连续性门控使用
        for rr in recs:
            recent_anchors.append((idx, rr["center"][0], rr["center"][1]))
        keep_from = idx - args.small_gate_lookback
        recent_anchors = [a for a in recent_anchors if a[0] >= keep_from]
        # 原始小框历史（含被丢弃的）：运动性门控的判据来源，必须无条件累积，
        # 否则又回到"丢了就再也接不上"的死锁
        recent_small.extend(cur_small)
        recent_small = [a for a in recent_small if a[0] >= keep_from]
        idx += 1
    cap.release()
    print(f"  在线阶段 : {idx} 帧 / {fps:.1f}fps / {time.time() - t0:.1f}s "
          f"→ {len(tracks)} 条原始 track"
          f"（面积门槛丢弃小框 {n_tiny} 个 / 超大框 {n_huge} 个 / 静止误检 {n_static} 帧）")

    # ---------------- 离线：轨迹拼接 ----------------
    tlist = list(tracks.values())
    extra = []
    # v6.8 人体误检过滤：整个人被检成手（中位面积大 + 中位置信低）。
    # 必须在断点回收与所有合并之前做——这个框会被并进主手链，
    # 否则画面上就是"人的后背上打了个 H2"（20260310… f584~618）。
    if not args.no_body_filter:
        tlist, _bd = drop_body_tracks(
            tlist, W0, H0, args.body_max_area, args.body_max_conf,
            args.body_min_frames)
        if _bd:
            print(f"  人体过滤 : 丢弃 {len(_bd)} 条「整人当手」的轨迹")
            for tid, f0, f1, n, a, c in _bd:
                print(f"    tid{tid} f{f0}..{f1}（{n}帧）中位面积 {a}% 中位置信 {c}")
                tracks.pop(tid, None)
    # v6.7 断点回收：把「检出了但从未被 ByteTrack 激活」的连续框补成轨迹。
    # 必须在这里做——后续 5 种合并与 stitch 都只看 tlist，回收前它们看不到这段。
    if not args.no_recover_untracked:
        extra, det = recover_untracked_tracks(
            frame_dets, tlist, min_len=args.recover_min_len,
            max_step=args.recover_max_step, join_gap=args.recover_join_gap,
            join_dist=args.recover_join_dist, min_conf=args.recover_min_conf,
            min_med_conf=args.recover_min_med_conf, dup_px=args.recover_dup_px,
            dup_min_len=args.recover_dup_min_len)
        if extra:
            print(f"  断点回收 : 恢复 {len(extra)} 条未激活轨迹"
                  f"（共 {sum(len(t.obs) for t in extra)} 帧）")
            if os.environ.get("HT_DBG_LINKS"):
                for tid, f0, f1, n, pret, postt in det:
                    print(f"    tid{tid} f{f0}..{f1} ({n}帧) 前驱 tid{pret} 后继 tid{postt}")
            tlist.extend(extra)
    for tr in tlist:      # 每条 track 自己的区域序列（用于亲和度）
        prev = None
        for o in tr.obs:
            o4 = list(o)
            z = zone_of(o[3], poly, args.door_y, prev, args.zone_margin)
            o4[4] = z
            prev = z
            tr.obs[tr.obs.index(o)] = tuple(o4)
    # 把回收到的观测回填到渲染数据：否则这些框在 demo 里仍画成青色虚线
    # untracked（用户看到的"检测是 unknown"不会消失）。zone 用重算后的值。
    if not args.no_recover_untracked and extra:
        for tr in extra:
            for o in tr.obs:
                f = o[0]
                if f >= len(frame_dets):
                    continue
                recs_f, untr_f = frame_dets[f]
                recs_f.append({"tid": tr.tid, "xyxy": o[1], "conf": o[2],
                               "center": o[3], "zone": o[4]})
                untr_f[:] = [u for u in untr_f
                             if _iou_xyxy(u["xyxy"], o[1]) < 0.5]
                if os.environ.get("HT_DBG_RECOVER"):
                    print(f"    [rc] f{f} tid{tr.tid} 回填 {[int(v) for v in o[1]]} "
                          f"{o[4]} 剩 untracked={len(untr_f)}")
    tlist = split_long_gaps(tlist, args.seg_split_gap)

    # v6.2 拼接前丢掉极短误检轨：必须在 stitch 之前，否则 3 帧碎片会
    # 抢走主链的唯一接续位（详见 drop_short_noise 的注释）
    if args.prefilter_short > 0:
        n0 = len(tlist)
        tlist, n_s = drop_short_noise(tlist, args.prefilter_short)
        if n_s:
            print(f"  预过滤   : 丢弃 {n_s} 条极短轨（<= {args.prefilter_short} 帧且未进货架）")
    print(f"  轨道拆分 : {len(tracks)} 条 -> {len(tlist)} 段"
          f"（内部空洞 > {args.seg_split_gap} 帧处切开）")

    # v6.1 夹心合并：先把「整段落在另一条轨空档里」的碎片并进去。
    # 这类碎片与主轨在时间上互相嵌套，正序拼接永远接不上（会产生假手位）。
    if not args.no_sandwich_merge:
        n_before = len(tlist)
        tlist, n_m, det = merge_sandwiched(
            tlist, max_gap=args.sandwich_gap,
            max_speed=args.sandwich_speed, max_dist=args.sandwich_dist)
        if n_m:
            print(f"  夹心合并 : {n_before} 段 -> {len(tlist)} 段（{n_m} 处）")
            if os.environ.get("HT_DBG_LINKS"):
                for atid, btid, f0, f1, n, tot in det:
                    print(f"    tid{btid} f{f0}..{f1} ({n}帧) 并入 tid{atid}"
                          f"  端点偏差合计 {tot:.0f}px")

    # v6.2 重叠短轨合并：ByteTrack 未激活期会为同一个检测反复建轨，
    # 产生的短轨与长轨时间重叠、位置重合，正序拼接接不上，还会抢走接续位置。
    if not args.no_overlap_merge:
        n_before = len(tlist)
        tlist, n_o, det = merge_overlap_short(
            tlist, max_short=args.overlap_short_frames,
            max_dist=args.overlap_short_dist)
        if n_o:
            print(f"  重叠合并 : {n_before} 段 -> {len(tlist)} 段（{n_o} 处）")
            if os.environ.get("HT_DBG_LINKS"):
                for atid, btid, n, f0, f1 in det:
                    print(f"    tid{atid} f{f0}..{f1} ({n}帧) 并入 tid{btid}")

    # v6.5 同臂两段合并：同一只手臂被检测器切成「手」+「小臂」两个框，
    # ByteTrack 建了两条 track，正序拼接因时间重叠被硬约束判死 →
    # 同一只手在切换的那一帧换号（20260317… f105，右手 H1 变 H2）。
    if not args.no_handover_merge:
        n_before = len(tlist)
        tlist, n_h, det = merge_handover_split(
            tlist, max_overlap=args.handover_overlap_frames)
        if n_h:
            print(f"  同臂合并 : {n_before} 段 -> {len(tlist)} 段（{n_h} 处）")
            if os.environ.get("HT_DBG_LINKS"):
                for atid, btid, fs in det:
                    print(f"    tid{btid} 并入 tid{atid}（交集帧 {fs}）")

    if os.environ.get("HT_DBG_ZONE"):
        for t in tlist:
            print(f"    [zn] tid{t.tid} f{t.first_f}..{t.last_f} "
                  + " ".join(f"{o[0]}:{o[4]}{'*' if abs(o[3][1]-258)<3 else ''}" for o in t.obs[:16]))
    links = build_links(tlist, args.link_max_gap, args.link_max_dist,
                        args.link_dist_cap, args.link_gap_w,
                        args.link_max_speed, args.link_speed_w,
                        args.link_max_cost,
                        static_px=args.link_static_px,
                        static_gap=args.link_static_gap,
                        static_speed=args.link_static_speed,
                        fast_speed=args.link_fast_speed,
                        unique_gap=args.link_unique_gap,
                        unique_bridge=not args.no_unique_bridge,
                        motion_gap=args.link_motion_gap,
                        motion_speed=args.link_motion_speed)
    chains = stitch(tlist, links, max_jump=args.chain_max_jump,
                    max_speed_jump=args.chain_max_speed_jump)
    print(f"  离线拼接 : {len(tlist)} 条 track → {len(chains)} 只物理手 "
          f"（{len(links)} 条候选连接）")

    # 噪声链过滤：丢弃「极短且从未进过货架区」的链（检测器误检）
    if not args.keep_noise_chains:
        chains, n_drop, reason = filter_noise_chains(
            chains, poly, args.noise_min_frames, keep_shelf=True,
            out_ratio=args.body_out_ratio, orphan_max=args.shelf_orphan_max)
        if n_drop:
            print(f"  噪声过滤 : 丢弃 {n_drop} 条噪声链 "
                  f"（短促误检 {reason['short']} + 身体误检 {reason['body']}"
                  f" + 孤立货架短链 {reason['orphan']}）"
                  f" → 剩 {len(chains)} 只物理手")

    # 手位编号：只改「编号」，不合并链（合并会改变区域游程，破坏进柜计数口径）
    if args.hand_slots:
        slot_of = assign_hand_slots(chains, args.slot_max_handover, args.slot_gap_w,
                                    args.link_motion_gap, args.link_motion_speed)
    else:
        slot_of = list(range(1, len(chains) + 1))
    hid_of_chain = list(slot_of)      # chains 与 slot_of 一一对应
    if len(set(slot_of)) < len(chains):
        print(f"  手位编号 : {len(chains)} 条链 → {len(set(slot_of))} 个手位编号"
              f"（同时在场的手不共用编号；计数仍按链独立统计，不受影响）")

    # v6.9 进柜后编号断裂修复：手伸进货架被挡住、轨迹在柜内终止，抽手出来时
    # 已经换了一条新链 —— 归位成同一个编号。只改编号、不合并链，
    # 因此 zone_runs / 进柜计数口径完全不变（与手位归并同一原则）。
    id_repairs, id_rejects, id_merged = [], [], []
    if args.id_repair and len(chains) > 1:
        hid_of_chain, id_repairs, id_rejects, id_merged = repair_shelf_id_breaks(
            chains, hid_of_chain, poly,
            break_min_depth=args.break_min_depth,
            head_min_depth=args.break_head_depth,
            max_gap=args.break_max_gap, max_px=args.break_max_px,
            speed=args.break_speed, max_area_ratio=args.break_area_ratio,
            area_per_frame=args.break_area_per_frame,
            size_k=args.break_size_k, dir_cos=args.break_dir_cos,
            guard_px=args.break_guard_px, third_pen=args.break_third_pen,
            dbg=bool(os.environ.get("HT_DBG_IDFIX")))
        if id_repairs:
            print(f"  编号断裂修复 : {len(id_repairs)} 处 柜内断尾 → 柜内/柜口续段")
            for r in id_repairs:
                print(f"        H{r['to_hid_before']} → H{r['from_hid']}  "
                      f"断于 f{r['break_f']}(深{r['tail_dep']:.0f}) "
                      f"续于 f{r['resume_f']}(深{r['head_dep']:.0f}) "
                      f"gap={r['gap']}f dist={r['dist']:.0f} "
                      f"ar={r['area_ratio']:.2f} [{r['action']}]")
        if id_merged:
            print(f"  编号断裂待复核: {len(id_merged)} 处 续段被并进了另一只手"
                  f"（需链切分才能改号，未自动处理）")
            for r in id_merged[:6]:
                print(f"        H{r['hid']} 断于 f{r['f']} → H{r['hid_b']} "
                      f"在 f{r['resume_f']} 接走 距{r['dist']:.0f}px "
                      f"接缝位移{r['move']:.0f}px")
        if id_rejects:
            print(f"  编号断裂未修 : {len(id_rejects)} 处 候选被规则否决，保持原编号")
            if os.environ.get("HT_DBG_IDFIX"):
                for r in id_rejects[:8]:
                    print(f"        H{r['hid']} 断于 f{r['f']} 否决：{r['why']}")

    # 链 → 时间线 → 区域段 → 事件
    tid2hid = {}
    for ci, chain in enumerate(chains):
        for tr in chain:
            tid2hid[tr.tid] = hid_of_chain[ci]
    # 拆分过的 track 段带新 tid（100000+），而渲染时 recs 记的是原始 ByteTrack tid。
    # 这里建立 (帧号, 原始tid) → hand_id 的回退表，保证框能正确显示编号。
    fallback_hid = {}
    for ci, chain in enumerate(chains):
        for tr in chain:
            for o in tr.obs:
                fallback_hid[(o[0], o[5])] = hid_of_chain[ci]

    hands = []
    for ci, chain in enumerate(chains):
        hi = hid_of_chain[ci]
        timeline = merge_chain_timeline(chain)
        runs = zone_runs(timeline, poly=poly)
        runs = merge_runs(runs, args.min_run_len, args.merge_gap, args.max_run,
                          args.shelf_min_run_len, poly=poly,
                          deep_thresh=args.shelf_deep_thresh,
                          shelf_min_depth=args.shelf_min_depth,
                          depth_mode=args.shelf_depth_mode)
        events = runs_to_events(runs, fps)
        if os.environ.get("HT_DBG_EV"):
            print(f"  [ev] hand{hi} chain={[t.tid for t in chain]} timeline={len(timeline)}")
            for r in runs:
                dd = r.get("depths") or [0.0]
                print(f"    [ev]   {r['zone']:8s} f{r['start']}..{r['end']} n={r['n']} "
                      f"avgDepth={sum(dd)/len(dd):.1f}")
        zf = Counter()
        for (f, xyxy, conf, ctr, zone, tid, otid) in timeline:
            zf[zone] += 1
        enter, exit_ = Counter(), Counter()
        for e in events:
            if e["event"] == "ENTER":
                enter[e["zone"]] += 1
            elif e["event"] == "EXIT":
                exit_[e["zone"]] += 1
        shelf_runs = [r for r in runs if r["zone"] == "Z_shelf"]
        # 拿货次数 = 进 Z_shelf 的次数（进/出必须配对，
        # 抖动造成的短段已在 merge_runs 里吸收）
        total_f = sum(zf.values()) or 1
        hands.append({
            "hid": hi,
            "tracks": [tr.tid for tr in chain],
            "timeline": timeline,
            "runs": runs,
            "events": events,
            "zone_frames": dict(zf),
            "zone_enter": {z: enter.get(z, 0) for z in ZONES},
            "zone_exit": {z: exit_.get(z, 0) for z in ZONES},
            "shelf_episodes": len(shelf_runs),
            "shelf_run_frames": sum(r["n"] for r in shelf_runs),
            "first_f": timeline[0][0] if timeline else 0,
            "last_f": timeline[-1][0] if timeline else 0,
            "max_conf": round(max([o[2] for o in timeline], default=0.0), 3),
            "suspect_body": zf.get("Z_out", 0) / total_f > 0.5,
        })

    # 同一个手位编号下可能挂着多条链（它们时间互不重叠）。各条链的区域事件
    # 已经**独立算完**，这里只做展示层面的合并（求和/拼接），
    # 绝不能再跑一遍 zone_runs —— 那会跨链桥接游程、改变进柜次数。
    if len({h["hid"] for h in hands}) < len(hands):
        by_hid = {}
        for h in hands:
            g = by_hid.get(h["hid"])
            if g is None:
                by_hid[h["hid"]] = {
                    "hid": h["hid"], "tracks": list(h["tracks"]),
                    "timeline": list(h["timeline"]), "runs": list(h["runs"]),
                    "events": list(h["events"]),
                    "zone_frames": dict(h["zone_frames"]),
                    "zone_enter": dict(h["zone_enter"]),
                    "zone_exit": dict(h["zone_exit"]),
                    "shelf_episodes": h["shelf_episodes"],
                    "shelf_run_frames": h["shelf_run_frames"],
                    "first_f": h["first_f"], "last_f": h["last_f"],
                    "max_conf": h["max_conf"], "suspect_body": h["suspect_body"],
                }
                continue
            g["tracks"] += h["tracks"]
            g["timeline"] += h["timeline"]
            g["runs"] += h["runs"]
            g["events"] += h["events"]
            for k, v in h["zone_frames"].items():
                g["zone_frames"][k] = g["zone_frames"].get(k, 0) + v
            for k, v in h["zone_enter"].items():
                g["zone_enter"][k] = g["zone_enter"].get(k, 0) + v
            for k, v in h["zone_exit"].items():
                g["zone_exit"][k] = g["zone_exit"].get(k, 0) + v
            g["shelf_episodes"] += h["shelf_episodes"]
            g["shelf_run_frames"] += h["shelf_run_frames"]
            g["first_f"] = min(g["first_f"], h["first_f"])
            g["last_f"] = max(g["last_f"], h["last_f"])
            g["max_conf"] = max(g["max_conf"], h["max_conf"])
        for g in by_hid.values():
            g["events"].sort(key=lambda e: e["frame_idx"])
            g["timeline"].sort(key=lambda p: p[0])
            total_f = sum(g["zone_frames"].values()) or 1
            g["suspect_body"] = g["zone_frames"].get("Z_out", 0) / total_f > 0.5
        hands = sorted(by_hid.values(), key=lambda x: x["hid"])

    # ---------------- 汇总 ----------------
    grabbing = [h for h in hands if h["shelf_episodes"] > 0]
    n_shelf_total = sum(h["shelf_episodes"] for h in hands)
    summary = {
        "video_id": vid, "gt_qty": gt_qty, "gt_items": gt_items,
        "n_raw_tracks": len(tlist), "n_chains": len(chains),
        "physical_hands": len(hands),
        "hands_with_shelf": len(grabbing),
        "total_shelf_entries": n_shelf_total,
        "params": dict(vars(args)),
        "hands": [],
    }
    print("\n" + "=" * 78)
    print(f"原始 track {len(tlist)} 条 → 物理手 {len(hands)} 只"
          f"（其中 {len(grabbing)} 只进过货架区）")
    print(f"总进柜次数（= 拿货次数）：{n_shelf_total}")
    print("=" * 78)
    for h in sorted(hands, key=lambda x: x["hid"]):
        zs = "  ".join(f"{z}:进{h['zone_enter'].get(z, 0)}/出{h['zone_exit'].get(z, 0)}"
                       for z in ZONES)
        flag = "  ⚠疑似身体误检" if h["suspect_body"] else ""
        print(f"  手 #{h['hid']}  (t{h['first_f']/fps:.2f}s~{h['last_f']/fps:.2f}s, "
              f"maxconf={h['max_conf']:.2f}, track={h['tracks']})")
        print(f"        {zs}   进柜×{h['shelf_episodes']}{flag}")
        for e in h["events"]:
            if e["event"] == "ENTER" and e["zone"] == "Z_shelf":
                print(f"        → 进 Z_shelf  f{e['frame_idx']} (t{e['t']}s) {e['note']}")

    # ---------------- 落盘 ----------------
    with open(os.path.join(out_dir, "hand_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"video_id: {vid}\nGT: {gt_items} (共 {gt_qty} 件)\n")
        f.write(f"原始 track {len(tlist)} 条 → 物理手 {len(hands)} 只"
                f"（{len(grabbing)} 只进过货架区）\n")
        f.write(f"总进柜次数（= 拿货次数）：{n_shelf_total}\n\n")
        for h in sorted(hands, key=lambda x: x["hid"]):
            zs = "  ".join(f"{z}:进{h['zone_enter'].get(z, 0)}/出{h['zone_exit'].get(z, 0)}"
                           for z in ZONES)
            f.write(f"手 #{h['hid']}  (t{h['first_f']/fps:.2f}s~{h['last_f']/fps:.2f}s, "
                    f"maxconf={h['max_conf']:.2f}, track={h['tracks']}, "
                    f"进柜×{h['shelf_episodes']})\n    {zs}\n")
            for e in h["events"]:
                f.write(f"    {e['t']:>6.2f}s  {e['event']:<5} {e['zone']:<8} {e['note']}\n")
            f.write("\n")

    # tracks.csv（按物理手）
    # 兜底：同帧同一个 hand_id 不允许出现两次。正常情况下 build_links 的
    # "时间不重叠"硬约束已经保证不会发生；这里再拦一次，避免脏数据流到下游
    # （下游按 hand_id 取手做商品检测时，两个框抢一个编号会直接算错）。
    n_dup = 0
    for h in hands:
        by_frame = defaultdict(list)
        for item in h["timeline"]:
            by_frame[item[0]].append(item)
        dedup = []
        prev = None
        for fr in sorted(by_frame):
            cands = by_frame[fr]
            if len(cands) == 1:
                pick = cands[0]
            else:
                n_dup += len(cands) - 1
                if prev is None:
                    pick = max(cands, key=lambda x: x[2])
                else:
                    pick = min(cands, key=lambda x: (x[3][0] - prev[0]) ** 2 +
                                                  (x[3][1] - prev[1]) ** 2)
            dedup.append(pick)
            prev = pick[3]
        h["timeline"] = dedup
    if n_dup:
        print(f"  ⚠ 编号冲突 : 修正 {n_dup} 处同帧重复 hand_id（已保留空间连续的那个）")

    with open(os.path.join(out_dir, "tracks.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["frame_idx", "hand_id", "track_id",
                                           "zone", "ax", "ay", "conf"])
        w.writeheader()
        for h in sorted(hands, key=lambda x: x["hid"]):
            for (fr, xyxy, conf, ctr, zone, tid, otid) in h["timeline"]:
                w.writerow({"frame_idx": fr, "hand_id": h["hid"], "track_id": tid,
                            "zone": zone, "ax": round(ctr[0], 1), "ay": round(ctr[1], 1),
                            "conf": round(conf, 3)})

    with open(os.path.join(out_dir, "events.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["hand_id", "event", "zone", "frame_idx", "t", "note"])
        w.writeheader()
        for h in sorted(hands, key=lambda x: x["hid"]):
            for e in h["events"]:
                w.writerow({"hand_id": h["hid"], **e})

    # 编号断裂修复报告（v6.9）：既列「改对了哪些」，也列「为什么没改」，
    # 便于逐条复核 —— 只输出汇总数字无法判断规则是否在正常工作。
    if args.id_repair:
        with open(os.path.join(out_dir, "hand_id_repair.csv"), "w",
                  newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=[
                "video_id", "verdict", "hand_before", "hand_after",
                "break_frame", "resume_frame", "gap", "dist", "residual",
                "area_ratio", "tail_depth", "head_depth", "third_party",
                "cost", "action", "reason"])
            w.writeheader()
            for r in id_repairs:
                w.writerow({"video_id": vid, "verdict": "fixed",
                            "hand_before": r["to_hid_before"],
                            "hand_after": r["from_hid"],
                            "break_frame": r["break_f"],
                            "resume_frame": r["resume_f"],
                            "gap": r["gap"], "dist": r["dist"],
                            "residual": r["residual"],
                            "area_ratio": r["area_ratio"],
                            "tail_depth": r["tail_dep"],
                            "head_depth": r["head_dep"],
                            "third_party": int(bool(r["third"])),
                            "cost": r["cost"], "action": r["action"],
                            "reason": "柜内断尾 + 柜内/柜口续段"})
            for r in id_merged:
                w.writerow({"video_id": vid, "verdict": "merged_into",
                            "hand_before": r["hid"], "hand_after": "",
                            "break_frame": r["f"], "resume_frame": r["resume_f"],
                            "gap": r["resume_f"] - r["f"], "dist": r["dist"],
                            "third_party": 1,
                            "reason": "续段被 H%d 接走（接缝位移 %.0fpx）"
                                      % (r["hid_b"], r["move"])})
            for r in id_rejects:
                w.writerow({"video_id": vid, "verdict": "skipped",
                            "hand_before": r["hid"], "hand_after": "",
                            "break_frame": r["f"], "reason": r["why"]})

    # summary.json 放最后写（需剥离 timeline / runs 体积大的字段，
    # 但渲染与裁图还要用 timeline，故延后到渲染之后再剥离）
    summary["hands"] = hands

    # ---------------- 渲染视频 + 裁图 ----------------
    if not args.no_video:
        cap = cv2.VideoCapture(mp4)
        vw = cv2.VideoWriter(os.path.join(out_dir, "demo.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (W0, H0))
        crop_rows = []
        crop_last = defaultdict(lambda: -10 ** 9)
        crop_cnt = Counter()
        # 裁图选帧：优先取"进 Z_shelf 段"内的帧 + 紧随其后的几帧（手里已拿到商品）
        crop_candidates = defaultdict(list)
        for h in hands:
            tl = h["timeline"]
            shelf_frames = [o[0] for o in tl if o[4] == "Z_shelf"]
            if not shelf_frames:
                continue
            want = set()
            for f in shelf_frames:
                want.add(f)
            # 每段货架停留结束后 12 帧内（出柜、手里拿着商品）
            for i, (fr, xyxy, conf, ctr, zone, tid, otid) in enumerate(tl):
                if zone == "Z_shelf":
                    for k in range(0, 12):
                        want.add(fr + k)
            for (fr, xyxy, conf, ctr, zone, tid, otid) in tl:
                if fr in want:
                    crop_candidates[h["hid"]].append((fr, xyxy, conf, zone))
        fi = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fi < len(frame_dets):
                recs, untracked = frame_dets[fi]
            else:
                recs, untracked = [], []
            vis = draw_zones(frame, poly, args.door_y, H0, W0)
            for u in untracked:
                draw_untracked(vis, u["xyxy"], u["conf"], u["zone"], u["center"])
            for rec in recs:
                hid = tid2hid.get(rec["tid"])
                if hid is None:
                    # 该 track 已被拆分过，原始 tid 查不到 → 用帧号回退匹配
                    hid = fallback_hid.get((fi, rec["tid"]))
                if hid is None:
                    continue
                draw_hand(vis, hid, rec["tid"], rec["xyxy"], rec["zone"], rec["center"])
            vis = hud(vis, fi, total, fps, recs, len(recs), len(recs),
                      len(untracked), args.door_y)
            vw.write(vis)
            # 裁图
            if args.extract_crops:
                for hid, cands in crop_candidates.items():
                    for (fr, xyxy, conf, zone) in cands:
                        if fr != fi:
                            continue
                        if (fi - crop_last[hid] < args.crop_gap
                                or crop_cnt[hid] >= args.crop_per_hand):
                            continue
                        bw = xyxy[2] - xyxy[0]
                        bh = xyxy[3] - xyxy[1]
                        px, py = bw * args.crop_pad, bh * args.crop_pad
                        cx1 = max(0, int(xyxy[0] - px)); cy1 = max(0, int(xyxy[1] - py))
                        cx2 = min(W0, int(xyxy[2] + px)); cy2 = min(H0, int(xyxy[3] + py))
                        if cx2 - cx1 > 8 and cy2 - cy1 > 8:
                            fn = f"H{hid}_f{fi:05d}.jpg"
                            cv2.imwrite(os.path.join(crop_dir, fn), frame[cy1:cy2, cx1:cx2])
                            crop_rows.append({"hand_id": hid, "frame_idx": fi, "file": fn,
                                              "zone": zone, "conf": round(conf, 3),
                                              "x1": cx1, "y1": cy1, "x2": cx2, "y2": cy2})
                            crop_last[hid] = fi
                            crop_cnt[hid] += 1
            fi += 1
        vw.release()
        cap.release()
        out_mp4 = os.path.join(out_dir, "demo.mp4")
        gpx = verify_video(out_mp4)
        flag = "" if gpx >= 200 else "  ⚠ 框像素异常"
        print(f"\n  ✔ {out_mp4}  (自检绿色框像素 {gpx}{flag})")
        if crop_rows:
            with open(os.path.join(out_dir, "crops.csv"), "w", newline="",
                      encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=["hand_id", "frame_idx", "file", "zone",
                                                   "conf", "x1", "y1", "x2", "y2"])
                w.writeheader(); w.writerows(crop_rows)
            print(f"  ✔ {crop_dir}  ({len(crop_rows)} 张 ROI 裁图)")
            print("    ⚠ 柜内实拍素材，只能查询侧/消融用，严禁入白底特征库")

    # 渲染完成后剥离大字段并写 summary.json
    for h in hands:
        h.pop("timeline", None)
        h.pop("runs", None)
    with open(os.path.join(out_dir, "hand_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"  ✔ {os.path.join(out_dir, 'hand_summary.txt')}")
    print(f"  ✔ {os.path.join(out_dir, 'hand_summary.json')}")
    print(f"  ✔ {os.path.join(out_dir, 'tracks.csv')}")
    print(f"  ✔ {os.path.join(out_dir, 'events.csv')}")
    print(f"\n  复现加 --video-id {vid}")
    return summary, out_dir


# ===================================================================== #
def main():
    ap = argparse.ArgumentParser(description="手部区域判定 + ByteTrack 跟踪 + 离线轨迹拼接")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--qty", type=int, default=0)
    ap.add_argument("--video-id", default="")
    ap.add_argument("--all", action="store_true", help="批量跑 manifest 里所有视频")
    ap.add_argument("--limit", type=int, default=0, help="配合 --all 限制条数")
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--min-area-ratio", type=float, default=MIN_AREA_RATIO,
                    help="框面积下限(占全图比例)，低于此视为碎框丢弃")
    ap.add_argument("--max-area-ratio", type=float, default=0.0,
                    help="逐帧面积上限(占全图比例)，默认关闭。"
                         "开启会误杀广角/贴镜头的真手（实测真手可达 11~12%%、"
                         "conf 0.85+），全量 124 条从 55 掉到 51。"
                         "要挡「人的身体被检成手」请用轨迹级的 --body-max-area")
    ap.add_argument("--max-area-conf", type=float, default=0.50,
                    help="逐帧面积上限只在 conf 低于此值时才生效")
    ap.add_argument("--small-area-ratio", type=float, default=SMALL_AREA_RATIO,
                    help="小框区上限：面积介于 min-area-ratio 与此值之间时需够高的 conf")
    ap.add_argument("--small-area-conf", type=float, default=SMALL_AREA_CONF,
                    help="小框区要求的最低置信度（低于此丢弃）")
    ap.add_argument("--small-gate-px", type=float, default=140.0,
                    help="小框连续性门控：锚点须距离最近几帧已跟踪手这么近，否则丢弃"
                         "（0=关闭门控，只按置信度判断）")
    ap.add_argument("--small-gate-lookback", type=int, default=3,
                    help="小框连续性门控回看的帧数")
    ap.add_argument("--small-move-px", type=float, default=10.0,
                    help="小框运动性门控：与最近几帧的原始小框相比位移 >= 此值才放行。"
                         "用来破除锚点死锁（连续多帧都是小框时连续性门控失效，"
                         "整段永久丢弃）。设 0 可关闭这条、退回纯连续性门控")
    ap.add_argument("--small-move-anchor-only", action="store_true",
                    help="小框运动性门控只比较锚点（v6.6 及以前行为，A/B 用）。"
                         "默认比较锚点/框心/框底三个点，任一在动即放行")
    ap.add_argument("--no-small-move", action="store_true",
                    help="关闭小框运动性门控（A/B 对照用）")
    ap.add_argument("--small-gate-all-zones", action="store_true",
                    help="小框门控对所有区域生效（v6.1 行为）。"
                         "默认只对 Z_shelf 生效——柜口/柜外没有货架商品可误检，"
                         "对那里套门控会把整段手拒掉（实测 f430..484 共 55 帧全丢）。"
                         "打开此开关可回到 v6.1 的计数表现（件数误差更小，但会丢框）")
    ap.add_argument("--nms-iou", type=float, default=0.70, help="模型自带 NMS 的 IoU 阈值")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    # 框合并
    ap.add_argument("--merge-iou", type=float, default=0.60)
    ap.add_argument("--merge-dist-ratio", type=float, default=0.35)
    ap.add_argument("--merge-max-area-ratio", type=float, default=1.60)
    ap.add_argument("--merge-mode", default="union", choices=["union", "best", "none"])
    # tracker
    ap.add_argument("--track-buffer", type=int, default=10,
                    help="ByteTrack 丢失保留帧数。**不是越大越好**：本场景两只手外观"
                         "完全一样，饿死的 track 一旦复活就会抢走同一只手的新框。"
                         "实测 20260317…：tid18 在 f94 诞生后从 f97 起连续 6 帧没吃到框，"
                         "buffer=60 让它一直苟到 f103 复活，把 f103 的框从 tid17 手里抢走"
                         "→ 同一只手 f91-102 是 H1、f103 起变 H2（用户说的「编号一直搞混」）。"
                         "改成 10 后饿死即销毁，f91-105 编号全程连续；8 条抽样进柜次数零变化。"
                         "长遮挡本来就由离线拼接（build_links）负责，不靠 ByteTrack 兜")
    ap.add_argument("--new-track-thresh", type=float, default=0.25,
                    help="新建轨迹的最低分（独立于 --conf）")
    ap.add_argument("--track-high-thresh", type=float, default=0.25,
                    help="ByteTrack 一级关联阈值（独立于 --conf）")
    ap.add_argument("--track-low-thresh", type=float, default=0.10,
                    help="ByteTrack 二级关联（低分找回）阈值")
    ap.add_argument("--match-thresh", type=float, default=0.80)
    ap.add_argument("--no-fuse-score", action="store_true",
                    help="关闭 ByteTrack 的分数融合（fuse_cost=1-IoU*conf）。"
                         "注意：这会同时放宽『未确认轨』的门槛，实测会把货架商品"
                         "误检也收进来（20260317… 多出一只假手并进了 Z_shelf），"
                         "默认保持开启")
    # 区域
    ap.add_argument("--door-y", type=int, default=500, help="Z_trans/Z_out 分界 y")
    ap.add_argument("--zone-margin", type=int, default=12, help="区域滞回带(px)")
    ap.add_argument("--anchor-mode", default="top", choices=["top", "center", "bottom"],
                    help="区域判定锚点：top=框顶/指尖(推荐) / center=框中心 / bottom=框底")
    # 离线拼接
    ap.add_argument("--link-max-gap", type=int, default=90, help="两条 track 允许的最大帧间隔")
    ap.add_argument("--link-max-dist", type=int, default=420, help="拼接允许的最大位移(px)")
    ap.add_argument("--link-dist-cap", type=int, default=250, help="距离项封顶(px)")
    ap.add_argument("--link-gap-w", type=float, default=0.6, help="时间间隔惩罚系数")
    ap.add_argument("--link-static-px", type=float, default=50.0,
                    help="静止手放行：两条 track 端点位移不超过此值（px）视为'手没动过'")
    ap.add_argument("--link-static-gap", type=int, default=240,
                    help="静止手放行：允许的最大帧间隔（默认 240≈12s）。"
                         "手停着不动时检测会断很久，按 link-max-gap=90 会被切成多只手")
    ap.add_argument("--link-static-speed", type=float, default=1.2,
                    help="静止手放行的速率上限(px/帧)：位移 <= max(static_px, "
                         "本值*gap) 即视为'慢到不可能换手'。固定 50px 会误杀"
                         "「gap=111 只移动 78px」这类真实同手段")
    ap.add_argument("--link-fast-speed", type=float, default=25.0,
                    help="速度超过此值(px/帧)时豁免方向一致性约束——快速折返时"
                         "方向必然反转，硬卡 cos 会把同一只手判成两只")
    ap.add_argument("--link-unique-gap", type=int, default=300,
                    help="单例直通的帧间隔上限：区间内若无第三条轨迹，直接接上")
    ap.add_argument("--no-unique-bridge", action="store_true",
                    help="关闭单例直通（仅用于 A/B 对照）")
    ap.add_argument("--no-sandwich-merge", action="store_true",
                    help="关闭夹心合并（仅用于 A/B 对照）。夹心 = 某条轨的时间区间被"
                         "另一条轨完全包住且后者在该区间无观测；正序拼接接不上，"
                         "会让一次伸手被拆成两只手")
    ap.add_argument("--sandwich-gap", type=int, default=30,
                    help="夹心合并：空档前后允许的最大帧间隔")
    ap.add_argument("--sandwich-speed", type=float, default=12.0,
                    help="夹心合并：连接处允许的最大速率(px/帧)")
    ap.add_argument("--sandwich-dist", type=float, default=140.0,
                    help="夹心合并：连接处允许的最大位移(px)")
    ap.add_argument("--no-overlap-merge", action="store_true",
                    help="关闭重叠短轨合并（A/B 对照用）")
    ap.add_argument("--overlap-short-frames", type=int, default=6,
                    help="重叠短轨合并：短轨的帧数上限")
    ap.add_argument("--overlap-short-dist", type=float, default=60.0,
                    help="重叠短轨合并：重叠期间锚点的最大距离(px)")
    ap.add_argument("--no-handover-merge", action="store_true",
                    help="关闭同臂两段合并（A/B 对照用）")
    ap.add_argument("--handover-overlap-frames", type=int, default=2,
                    help="同臂两段合并：允许的时间交集帧数上限。真双手交接必然同时"
                         "在场多帧，只重叠 1~2 帧的只能是同一手臂被切成两段")
    ap.add_argument("--no-recover-untracked", action="store_true",
                    help="关闭断点回收（A/B 对照用）。断点回收把「检出了、但 "
                         "ByteTrack 每帧新建未确认轨、始终没激活」的连续框序列补成"
                         "轨迹。这类断点的相邻帧 IoU 只有 0.14~0.27，"
                         "cost=1-IoU*conf 永远过不了 0.7，靠调参救不回来")
    ap.add_argument("--recover-min-len", type=int, default=4,
                    help="断点回收：一条候选链至少几帧。实测 3 帧会放进"
                         "「人头/肩膀」的误检碎片（20260317… f9/f11/f13，框 103x103 盖住头部），"
                         "4 帧起这些碎片就进不来")
    ap.add_argument("--no-body-filter", dest="no_body_filter", action="store_true",
                    help="关闭「整人被检成手」的轨迹过滤")
    ap.add_argument("--body-max-area", type=float, default=0.05,
                    help="轨迹级人体过滤：中位面积占全图比例超过此值…（需与 --body-max-conf 同时成立）")
    ap.add_argument("--body-max-conf", type=float, default=0.40,
                    help="…且中位置信低于此值，才判为人体误检整条丢弃。"
                         "实测人的后背 10.1%%/0.28，贴镜头真手 10.8%%/0.89，能分开")
    ap.add_argument("--body-min-frames", type=int, default=8,
                    help="轨迹级人体过滤：轨迹至少几帧才参与判定")
    ap.add_argument("--recover-max-step", type=float, default=150.0,
                    help="断点回收：相邻帧允许的最大步长(px)")
    ap.add_argument("--recover-join-gap", type=int, default=6,
                    help="断点回收：链两端离已有轨迹端点最多几帧")
    ap.add_argument("--recover-join-dist", type=float, default=300.0,
                    help="断点回收：链两端离已有轨迹端点最多几像素")
    ap.add_argument("--recover-min-conf", type=float, default=0.30,
                    help="断点回收：候选链内的**最高** conf 低于此值就不建轨")
    ap.add_argument("--recover-dup-px", type=float, default=80.0,
                    help="断点回收：候选链某帧的框离「已有轨迹同帧观测」小于此值，"
                         "就算重复检出，此时才用中位置信度否决")
    ap.add_argument("--recover-dup-min-len", type=int, default=8,
                    help="断点回收：低分重复链至少几帧才按「影子」丢掉")
    ap.add_argument("--recover-min-med-conf", type=float, default=0.35,
                    help="断点回收：候选链内的**中位** conf 低于此值就不建轨（v6.8）。"
                         "只看最高分会被一帧侥幸高分骗过：实测 20260310… "
                         "f939~954 的误检链首帧 conf=0.795（真手残留框），"
                         "其余 8 帧只有 0.15~0.40、中位 0.27，靠那一帧混过判据，"
                         "建轨后抢走真手该接的链 → 结尾右手编号 H2→H1。"
                         "20260317… 那段真手 conf 0.48~0.67、中位 0.55，不受影响")
    ap.add_argument("--prefilter-short", type=int, default=3,
                    help="拼接前丢弃观测帧数 <= 此值且从未进货架的原始轨。"
                         "必须在 stitch 前丢：3 帧碎片会抢走主链的唯一接续位。"
                         "设 0 关闭")
    ap.add_argument("--no-hand-slots", dest="hand_slots", action="store_false",                    help="关闭手位归并（每个物理手链独占一个编号，长遮挡后会换号）")
    ap.add_argument("--slot-max-handover", type=float, default=250.0,
                    help="手位归并：前后两条链的交接位移上限(px)，超过则开新编号")
    ap.add_argument("--slot-gap-w", type=float, default=0.5,
                    help="手位归并：交接时间间隔的惩罚系数")
    # ---- v6.9 进柜后编号断裂修复 ----
    ap.add_argument("--no-id-repair", dest="id_repair", action="store_false",
                    help="关闭「柜内断尾 → 柜内/柜口续段」的编号接续修复")
    ap.add_argument("--break-min-depth", type=float, default=60.0,
                    help="R1 断点必须至少这么深(px)才算「伸进柜子后在柜内消失」")
    ap.add_argument("--break-head-depth", type=float, default=-300.0,
                    help="R2 续点深度下限(px)：比这更靠柜外的视为另一个人走来。"
                         "默认 -300 允许「手抽到柜门前下方」（实测 -206）；"
                         "另需区域为 Z_shelf/Z_trans，Z_out 画面下半部一律不接受")
    ap.add_argument("--break-max-gap", type=int, default=45,
                    help="R3 断点与续点之间最多隔几帧(默认 45 帧 ≈ 2.3s)")
    ap.add_argument("--break-max-px", type=float, default=400.0,
                    help="R4 断点到续点的位移上限(px)，间隔小时由 --break-speed 放宽")
    ap.add_argument("--break-speed", type=float, default=180.0,
                    help="R4 抽手速度上限(px/帧)：上限取 max(max_px, speed×gap)")
    ap.add_argument("--break-area-ratio", type=float, default=25.0,
                    help="R5 面积比绝对上限。默认 25 很宽：柜内摄像头下，"
                         "手伸到镜头前能占 25%% 画面（实测 240k px），抽到柜口只剩 10k px，"
                         "同一只手能有 23 倍透视差异。绝对上限只拦极端值，"
                         "短间隔内的突变由 --break-area-per-frame 管")
    ap.add_argument("--break-area-per-frame", type=float, default=1.5,
                    help="R5 每帧允许的线性尺度变化倍数（默认 1.5 → 面积最多 2.25 倍/帧，"
                         "下限 6 倍）。透视变化必须连续：gap=2 时面积掉 23 倍等于线性尺度"
                         "掉 4.8 倍，物理上不可能，那是另一件东西（实测 2026031419… 断尾"
                         "贴镜头巨框接上了胸前商品杯的误检链）。设大值可关闭该约束")
    ap.add_argument("--break-size-k", type=float, default=1.5,
                    help="R4 尺度自适应系数：允许位移 >= size_k × sqrt(框面积)。"
                         "近景手占 26%% 画面(24 万 px²)时上限约 735px，"
                         "而绝对阈值 400px 会把「手贴镜头抽出来」误判成不可达。"
                         "默认 1.5，设 0 等于退回纯绝对阈值")
    ap.add_argument("--break-dir-cos", type=float, default=0.5,
                    help="R7 方向一致性下限：断尾速度方向与「断点→续点」的余弦。"
                         "放宽 R4 之后用它挡住横向/反向的无关链。默认 0.5（60°）")
    ap.add_argument("--break-guard-px", type=float, default=80.0,
                    help="断点附近多少像素内有别的链观测，算「第三方占用」（加罚分）")
    ap.add_argument("--break-third-pen", type=float, default=40.0,
                    help="第三方占用的代价罚分")
    ap.add_argument("--link-motion-gap", type=int, default=6,
                    help="运动补偿：只对间隔 <= 此值的边做「预测残差计费」。"
                         "0 关闭")
    ap.add_argument("--link-motion-speed", type=float, default=90.0,
                    help="运动补偿：只对 d/gap <= 此值(px/帧)的边做残差计费，"
                         "超出视为跳到另一只手")
    ap.add_argument("--link-max-speed", type=float, default=120.0,
                    help="合理最大速度(px/帧)：手快速伸出时 1 帧可移动 150px，"
                         "门槛设 45 会把真实碎片判成'跳手'而拼不回去")
    ap.add_argument("--link-speed-w", type=float, default=1.0, help="超速惩罚系数")
    ap.add_argument("--filter-static", action="store_true", default=True,
                    help="过滤货架上固定商品被误检成手（默认开）")
    ap.add_argument("--no-filter-static", dest="filter_static", action="store_false")
    ap.add_argument("--static-drop", action="store_true",
                    help="真正把「判定为静止」的观测从轨迹里摘掉（v6.8 补的实现）。"
                         "默认关：全量 124 条实测开启后 51/124（默认关是 55/124），"
                         "31 条进柜次数变化、多数偏少——手停下来摸货时也会满足"
                         "「25 帧 + std<12px」被判成商品。")
    ap.add_argument("--static-max-area", type=float, default=0.20,
                    help="参与静态判定的最大面积占比")
    ap.add_argument("--static-min-frames", type=int, default=25,
                    help="连续多少帧位置几乎不动才判为静态物体")
    ap.add_argument("--static-max-std", type=float, default=12.0,
                    help="位置标准差小于此值(px)才判为静止")
    ap.add_argument("--static-window", type=float, default=12.0,
                    help="静态判定的观察窗口(秒)")
    ap.add_argument("--min-run-len", type=int, default=12,
                    help="区域段最短帧数，短于此视为抖动并合并（默认12≈0.6s）")
    ap.add_argument("--shelf-min-run-len", type=int, default=6,
                    help="Z_shelf 段的最短帧数（真实取货动作可能只持续 0.3 秒）")
    ap.add_argument("--shelf-min-depth", type=float, default=35.0,
                    help="Z_shelf 段的最小平均柜内深度(px)：手只在柜口浅处晃不算进柜")
    ap.add_argument("--shelf-depth-mode", choices=("avg", "max", "hybrid"),
                    default="avg",
                    help="进柜深度判据：avg=只看平均（默认，全量 360 次最贴近 GT337）"
                         " max=只看最大（宁多勿漏，全量 388 会过度计数）"
                         " hybrid=max 过线且 avg>=0.7×阈值")
    ap.add_argument("--shelf-deep-thresh", type=float, default=60.0,
                    help="柜内深度阈值(px)：边界处手深于此才认为是同一次动作被遮挡切开")
    ap.add_argument("--merge-gap", type=int, default=15,
                    help="同区两段间隔小于此帧数则合并为同一次动作")
    ap.add_argument("--max-run", type=int, default=200,
                    help="单段最长帧数")
    ap.add_argument("--chain-max-jump", type=float, default=260.0,
                    help="拼接时链尾与新段首位置的最大距离(px)，超过判为不同手")
    ap.add_argument("--chain-max-speed-jump", type=float, default=2.2,
                    help="拼接时速度突变倍数上限，超过判为不同手")
    ap.add_argument("--body-out-ratio", type=float, default=0.5,
                    help="身体误检判据：Z_out 帧占比超过此值且从未进过货架/过渡区则丢弃该链")
    ap.add_argument("--noise-min-frames", type=int, default=5,
                    help="噪声链判定：整条链帧数不超过此值且从未进过货架区则丢弃")
    ap.add_argument("--keep-noise-chains", action="store_true",
                    help="保留所有短链（调试用，不做噪声过滤）")
    ap.add_argument("--shelf-orphan-max", type=int, default=12,
                    help="孤立货架短链上限：帧数不超过此值且全程只在 Z_shelf 的链判为"
                         "商品/反光误检丢弃（0=关闭）")
    ap.add_argument("--seg-split-gap", type=int, default=20,
                    help="track 内部空洞超过此帧数则拆成两段（避免把两只手并成一只）")
    ap.add_argument("--link-max-cost", type=float, default=260.0,
                    help="单条连接代价上限，超过直接否决（防误并）")
    # 手持物
    ap.add_argument("--filter-false", action="store_true",
                    help="过滤检测器误检框（横向薄条 / 边缘低置信）")
    ap.add_argument("--det-min-ar", type=float, default=0.35,
                    help="检测框最小长宽比(高/宽)，低于此判为横向薄条误检")
    ap.add_argument("--det-edge-px", type=int, default=24,
                    help="贴画面边缘多少像素内算'贴边'")
    ap.add_argument("--det-edge-conf", type=float, default=0.22,
                    help="贴边框的置信度上限，低于此丢弃")
    ap.add_argument("--det-min-conf", type=float, default=0.0,
                    help="通用置信度下限（0=不启用）")
    ap.add_argument("--filter-held", action="store_true", help="过滤手机/瓶子类手持物框")
    ap.add_argument("--held-aspect", type=float, default=1.35)
    ap.add_argument("--held-max-area", type=float, default=0.03)
    # 裁图
    ap.add_argument("--extract-crops", action="store_true")
    ap.add_argument("--crop-per-hand", type=int, default=8)
    ap.add_argument("--crop-gap", type=int, default=8, help="同一只手相邻裁图最小帧间隔")
    ap.add_argument("--crop-pad", type=float, default=0.35, help="手框外扩比例")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    # A/B 消融开关（都不设 = 新行为）
    #   HT_NO_MOTION     : 关闭运动补偿计费（回到纯位移计费）
    #   HT_NO_FAST_JUMP  : 关闭 coherent 的跳距随间隔放宽
    #   HT_NO_NEAR_FIRST : 关闭"就近优先"（远期后继不再被丢弃）
    if os.environ.get("HT_NO_MOTION"):
        args.link_motion_gap = 0

    from ultralytics import YOLO

    manifest = json.load(open(os.path.join(DS, "manifest.json"), encoding="utf-8"))
    poly = load_roi()
    model = YOLO(args.weights)

    if args.all:
        vids = manifest["videos"]
        if args.video_id:
            vids = [v for v in vids if v["video_id"] == args.video_id]
        if args.limit:
            vids = vids[:args.limit]
        rows = []
        for i, v in enumerate(vids, 1):
            print(f"\n########## [{i}/{len(vids)}] ##########")
            s, out_dir = process_video(model, v, args, poly)
            rows.append({"video_id": s["video_id"], "gt_qty": s["gt_qty"],
                         "raw_tracks": s["n_raw_tracks"], "hands": s["physical_hands"],
                         "hands_shelf": s["hands_with_shelf"],
                         "shelf_entries": s["total_shelf_entries"], "out_dir": out_dir})
        all_csv = os.path.join(DS, "output", "hand_summary_all.csv")
        os.makedirs(os.path.dirname(all_csv), exist_ok=True)
        with open(all_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["video_id", "gt_qty", "raw_tracks", "hands",
                                               "hands_shelf", "shelf_entries", "out_dir"])
            w.writeheader(); w.writerows(rows)
        # 配置指纹：让每份 CSV 都能追溯回是哪组参数跑出来的
        meta = {
            "imgsz": args.imgsz, "conf": args.conf,
            "weights": args.weights,
            "min_area_ratio": args.min_area_ratio,
            "small_area_ratio": args.small_area_ratio,
            "small_area_conf": args.small_area_conf,
            "small_gate_px": args.small_gate_px,
            "small_gate_lookback": args.small_gate_lookback,
            "small_move_px": (None if args.no_small_move else args.small_move_px),
            "sandwich_gap": (None if args.no_sandwich_merge else args.sandwich_gap),
            "link_max_gap": args.link_max_gap, "link_max_dist": args.link_max_dist,
            "link_max_speed": args.link_max_speed,
            "seg_split_gap": args.seg_split_gap,
            "shelf_orphan_max": args.shelf_orphan_max,
            "body_out_ratio": args.body_out_ratio,
            "noise_min_frames": args.noise_min_frames,
            "n_videos": len(rows),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(DS, "output", "hand_summary_all.meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"\n✔ 批量汇总: {all_csv}  ({len(rows)} 条)")
        print(f"✔ 配置指纹: output/hand_summary_all.meta.json  "
              f"(imgsz={args.imgsz} conf={args.conf})")
        return

    if args.video_id:
        v = next((x for x in manifest["videos"] if x["video_id"] == args.video_id), None)
        if v is None:
            raise SystemExit(f"未找到 video_id={args.video_id}")
    else:
        v, _ = pick_random(manifest["videos"], args.seed, args.qty)
    process_video(model, v, args, poly)


if __name__ == "__main__":
    main()
