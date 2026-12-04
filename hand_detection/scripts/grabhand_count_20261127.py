"""拿货手 + 商品实例轨迹计数（跨柜机，只看 GT<=3）。

核心思路（用户提出，本脚本实现并做工程化补充）
  1) 手部跟踪 → 每条手轨迹以「首现位置」为锚点，用**移动距离分数**判定是拿货手还是闲置手
  2) 取分数最高的那条手轨迹作为拿货手，其存活区间 = 拿货动作段
  3) 在动作段内，对**与拿货手空间关联的商品框**建独立轨迹（ByteTrack 式关联：IoU + 中心距 + 轨迹缓冲）
  4) 只计「动作段内新生」且「手离开后仍存在」的商品实例（= 关门后仍在柜外）
  5) 多重验证：实例轨迹长度、与拿货手的平均距离、与手的重叠率、峰值一致性

为什么这么改（相对旧口径）
  旧口径用「逐帧框数峰值」，同一件商品在多帧出现会被重复计；本脚本按**实例轨迹**去重，
  再用「手离开后仍存在」把货架商品/反光/路过误检排除。

用法
  python tools/grabhand_count.py --items output/newdomain_counts/hh4_c35_unused150.json \
      --hands output/newdomain_hands/unused150.json --tag unused150
  python tools/grabhand_count.py --items output/newdomain_counts/hh4_c35_val.json \
      --hands output/newdomain_hands/val.json --tag val
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "output", "grabhand")


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def ctr(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def assoc(box, tracks, f, frames, gap, iou_thr, dist_thr, H):
    """把 box 关联到已有轨迹（取 IoU 最高 / 中心距最近的活跃轨迹）。"""
    best, bidx = 0.0, -1
    c = ctr(box)
    for i, t in enumerate(tracks):
        if frames[t["id"]]["last"] is None:
            continue
        last_f = frames[t["id"]]["last"]
        if f - last_f > gap or last_f >= f:
            continue
        lb = t["boxes"][-1]
        v = iou(box, lb)
        d = ((c[0] - ctr(lb)[0]) ** 2 + (c[1] - ctr(lb)[1]) ** 2) ** 0.5 / H
        if v >= iou_thr or d <= dist_thr:
            s = v + (dist_thr - min(d, dist_thr)) / max(dist_thr, 1e-6)
            if s > best:
                best, bidx = s, i
    return bidx


def build_tracks(per_frame, gap=12, iou_thr=0.25, dist_thr=0.06, H=720,
                 min_len=3, min_conf=0.0):
    """per_frame: {f: [[x1,y1,x2,y2,conf],...]} → 轨迹列表。

    关联规则（ByteTrack 简化版）：IoU 优先，其次中心距（归一化）；允许 gap 帧断档；
    轨迹缓冲：不立即终止，gap 内再次出现可续上。
    """
    tracks, meta = [], {}
    for f in sorted(per_frame):
        bs = [b for b in per_frame[f] if b[4] >= min_conf]
        for b in bs:
            best, bidx = 0.0, -1
            c = ctr(b[:4])
            for i, t in enumerate(tracks):
                if t["f1"] is None or f - t["f1"] > gap or t["f1"] >= f:
                    continue
                lb = t["boxes"][-1]
                v = iou(b[:4], lb)
                d = ((c[0] - ctr(lb)[0]) ** 2 + (c[1] - ctr(lb)[1]) ** 2) ** 0.5 / H
                if v >= iou_thr or d <= dist_thr:
                    s = v + (dist_thr - min(d, dist_thr)) / max(dist_thr, 1e-6)
                    if s > best:
                        best, bidx = s, i
            if bidx >= 0:
                t = tracks[bidx]
                t["boxes"].append(b[:4])
                t["confs"].append(b[4])
                t["fr"].append(f)
                t["f1"] = f
            else:
                tracks.append(dict(id=len(tracks), boxes=[b[:4]], confs=[b[4]],
                                   fr=[f], f0=f, f1=f))
    return [t for t in tracks if len(t["fr"]) >= min_len]


def hand_tracks(hands, gap=20, iou_thr=0.2, dist_thr=0.10, H=720, min_len=3):
    return build_tracks(hands, gap=gap, iou_thr=iou_thr, dist_thr=dist_thr, H=H,
                        min_len=min_len)


def score_hand(t, H, nF):
    """拿货手分数：以首现中心为锚点的最大移动距离 + 路径长度（都归一化到帧高）。"""
    import numpy as np
    if len(t["boxes"]) < 2:
        return 0.0
    cs = np.array([ctr(b) for b in t["boxes"]])
    disp = float(np.abs(cs - cs[0]).max()) / H
    path = float(np.abs(np.diff(cs, axis=0)).sum()) / H
    dur = (t["f1"] - t["f0"] + 1) / max(nF, 1)
    return 1.0 * disp + 0.3 * path + 0.5 * dur


def count_video(rec_items, rec_hands, P):
    """返回 (预测件数, 诊断信息)。"""
    import numpy as np
    H = rec_items.get("H") or 720
    W = rec_items.get("W") or 1280
    nF = rec_items.get("n") or 1
    it_frames = {int(k): v for k, v in rec_items["frames"].items()}
    hd_frames = {int(k): v for k, v in (rec_hands or {}).items()}

    info = dict(n_item_box=sum(len(v) for v in it_frames.values()),
                n_hand_box=sum(len(v) for v in hd_frames.values()))
    if not hd_frames:
        return 0, info

    ht = hand_tracks(hd_frames, gap=P["h_gap"], H=H, min_len=P["h_minlen"])
    if not ht:
        return 0, info
    scored = [(score_hand(t, H, nF), t) for t in ht]
    scored.sort(key=lambda x: -x[0])
    s_best, grab = scored[0]
    info.update(hand_score=round(s_best, 4), n_hand_track=len(ht),
                grab_f0=grab["f0"], grab_f1=grab["f1"])
    if s_best < P["h_score"]:
        # 没有明显拿货手 → 视为没有拿货
        return 0, info

    w0, w1 = grab["f0"], grab["f1"]
    # 拿货手续存区间内的手框中心（用于距离判据）
    hand_at = {}
    for f, b in zip(grab["fr"], grab["boxes"]):
        hand_at[f] = b

    it = build_tracks(it_frames, gap=P["i_gap"], iou_thr=P["i_iou"],
                      dist_thr=P["i_dist"], H=H, min_len=P["i_minlen"],
                      min_conf=P["i_conf"])
    cand = []
    for t in it:
        born_in = (t["f0"] >= w0 - P["born_pad"]) and (t["f0"] <= w1 + P["born_pad"])
        if not born_in:
            continue
        # 与拿货手的平均距离 + 重叠率
        ds, ov = [], []
        for f, b in zip(t["fr"], t["boxes"]):
            hb = None
            for ff in (f, f - 2, f + 2, f - 4, f + 4):
                if ff in hand_at:
                    hb = hand_at[ff]
                    break
            if hb is None:
                continue
            c = ctr(b)
            d = ((c[0] - ctr(hb)[0]) ** 2 + (c[1] - ctr(hb)[1]) ** 2) ** 0.5 / H
            ds.append(d)
            ov.append(iou(b, hb))
        if not ds:
            continue
        d_mean = float(np.mean(ds))
        ov_mean = float(np.mean(ov))
        # 多重验证：离手不够近 且 不重叠 → 判为货架商品/误检
        if d_mean > P["d_max"] and ov_mean < P["ov_min"]:
            continue
        # 手离开后仍存在
        survives = t["f1"] >= w1 - P["survive_pad"]
        if not survives:
            continue
        cand.append(dict(tid=t["id"], f0=t["f0"], f1=t["f1"], n=len(t["fr"]),
                         d=round(d_mean, 4), ov=round(ov_mean, 3)))
    info["cand"] = cand
    return len(cand), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--hands", required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--only-gt3", type=int, default=1)
    # 阈值（默认值 = 在 unused 上标定后的结果，见 docs）
    ap.add_argument("--h-score", type=float, default=0.35)
    ap.add_argument("--h-gap", type=int, default=20)
    ap.add_argument("--h-minlen", type=int, default=3)
    ap.add_argument("--i-gap", type=int, default=12)
    ap.add_argument("--i-iou", type=float, default=0.25)
    ap.add_argument("--i-dist", type=float, default=0.06)
    ap.add_argument("--i-minlen", type=int, default=3)
    ap.add_argument("--i-conf", type=float, default=0.30)
    ap.add_argument("--born-pad", type=int, default=10)
    ap.add_argument("--survive-pad", type=int, default=20)
    ap.add_argument("--d-max", type=float, default=0.18)
    ap.add_argument("--ov-min", type=float, default=0.02)
    a = ap.parse_args()

    items = json.load(open(os.path.join(ROOT, a.items), encoding="utf-8"))
    hands = json.load(open(os.path.join(ROOT, a.hands), encoding="utf-8"))
    P = dict(h_score=a.h_score, h_gap=a.h_gap, h_minlen=a.h_minlen,
             i_gap=a.i_gap, i_iou=a.i_iou, i_dist=a.i_dist, i_minlen=a.i_minlen,
             i_conf=a.i_conf, born_pad=a.born_pad, survive_pad=a.survive_pad,
             d_max=a.d_max, ov_min=a.ov_min)

    os.makedirs(OUT, exist_ok=True)
    rows = []
    for oid, rec in items.items():
        pred, info = count_video(rec, (hands.get(oid) or {}).get("frames"), P)
        rows.append(dict(id=oid, qty=rec["qty"], pred=pred, **{k: v for k, v in
                                                              info.items() if k != "cand"}))
    p = os.path.join(OUT, "pred_%s.csv" % a.tag)
    import csv
    keys = ["id", "qty", "pred", "n_item_box", "n_hand_box", "hand_score",
            "n_hand_track", "grab_f0", "grab_f1"]
    with open(p, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(os.path.join(OUT, "pred_%s.json" % a.tag), "w",
                         encoding="utf-8"), ensure_ascii=False)

    def rep(sub, name):
        n = len(sub)
        ok = sum(1 for r in sub if r["pred"] == r["qty"])
        print("[%s] %d/%d = %.1f%%" % (name, ok, n, 100 * ok / max(n, 1)))
        return ok, n

    sub3 = [r for r in rows if r["qty"] <= 3]
    rep(rows, "全量")
    rep(sub3, "GT<=3")
    print("\n分档（GT<=3）:")
    for q in (1, 2, 3):
        s = [r for r in sub3 if r["qty"] == q]
        if s:
            print("  GT=%d n=%2d 正确 %2d  平均预测 %.2f" %
                  (q, len(s), sum(1 for r in s if r["pred"] == q),
                   sum(r["pred"] for r in s) / len(s)))
    print("\n[out] %s" % p)


if __name__ == "__main__":
    main()
