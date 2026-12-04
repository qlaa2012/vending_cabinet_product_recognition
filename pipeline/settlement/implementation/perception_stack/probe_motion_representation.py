"""Frozen-cache motion probe: geometry, local change and identity continuity.

No training, matching output edits, tracker parameter changes or settlement gates.
Selection is enriched for errors and is not an unbiased performance benchmark.
"""
from pathlib import Path
from collections import Counter
import argparse
import copy
import csv
import hashlib
import json
import math
import sys
import time
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from perception.visual_motion import BackboneFeatureTap, VisualMotion, motion_config

# Separate source intervals retain the original frame IDs and source timestamps.
WINDOWS = [('043', 125, 205), ('054', 435, 515), ('056', 760, 920), ('051', 105, 185)]
TARGETS = {'043': [168], '054': [476], '056': [804, 808, 810, 811, 822, 825, 830, 834, 872], '051': [111, 112]}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def norm(value):
    return value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-8)


def feature_crop(feature, box, size, grid=8):
    height, width = feature.shape[:2]
    source_w, source_h = size
    xs = np.linspace(box[0], box[2], grid, endpoint=False) + (box[2]-box[0])/(grid*2)
    ys = np.linspace(box[1], box[3], grid, endpoint=False) + (box[3]-box[1])/(grid*2)
    mx, my = np.meshgrid(xs/source_w*width-.5, ys/source_h*height-.5)
    crop = cv2.remap(feature, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)
    return norm(crop)


def intersection_over_union(a, b):
    common = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    aa = max(1, (a[2]-a[0])*(a[3]-a[1])); bb = max(1, (b[2]-b[0])*(b[3]-b[1]))
    return common/max(1, aa+bb-common)


def pair_representation(previous, current, frame_motion, image_size):
    a, b = previous['obj'], current['obj']; ab, bb = np.asarray(a['bbox_xyxy'], float), np.asarray(b['bbox_xyxy'], float)
    ac, bc = (ab[:2]+ab[2:])/2, (bb[:2]+bb[2:])/2
    diag = max(1, float(np.linalg.norm(ab[2:]-ab[:2]))); dt = current['time']-previous['time']
    alignment = frame_motion.get('alignment', {}); reliable = bool(alignment.get('reliable'))
    shifted = ac.copy(); compensated_delta = None
    if reliable:
        angle = math.radians(alignment['rotation_degrees']); scale = alignment['scale']
        rotation = scale*np.asarray([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        source_w, _ = image_size; analysis_scale = min(1, 480/source_w)
        shifted = rotation@ac + np.asarray(alignment['translation_xy'])/analysis_scale
        compensated_delta = float(np.linalg.norm(bc-shifted)/diag)
    width_a, height_a = ab[2:]-ab[:2]; width_b, height_b = bb[2:]-bb[:2]
    delta_aspect = abs(math.log((width_b/height_b)/(width_a/height_a)))
    delta_area = abs(math.log((width_b*height_b)/(width_a*height_a)))
    ca, cb = previous['feature'], current['feature']
    crop_change = float(np.mean(np.clip(1-np.sum(ca*cb, axis=-1), 0, 2)))
    vector_a, vector_b = previous.get('dino'), current.get('dino')
    dino_cosine = None
    if vector_a is not None and vector_b is not None:
        dino_cosine = float(np.clip(np.dot(vector_a, vector_b)/(np.linalg.norm(vector_a)*np.linalg.norm(vector_b)), -1, 1))
    measurement = b.get('visual_motion', {}); score = measurement.get('score')
    raw_change = measurement.get('learned_cosine_difference')
    clean = (min(a.get('detector_confidence', 0), b.get('detector_confidence', 0)) >= .35
        and not a.get('association_ambiguous') and not b.get('association_ambiguous'))
    # Descriptive bins only: no rule here changes an identity or a decision.
    displacement = ('unknown' if compensated_delta is None else 'small' if compensated_delta <= .10 else 'visible')
    geometry = 'changed' if delta_aspect >= .12 or delta_area >= .25 else 'similar'
    appearance = 'changed' if crop_change >= .08 else 'similar'
    reliable_motion = bool(measurement.get('reliable'))
    activity = 'unknown' if not reliable_motion else 'high_change' if score >= .28 else 'low_change' if score <= .08 else 'medium_change'
    identity_flip = bool(a.get('sku_top1') and b.get('sku_top1') and a['sku_top1'] != b['sku_top1'])
    raw_flip = bool(a.get('sku_raw_top1') and b.get('sku_raw_top1') and a['sku_raw_top1'] != b['sku_raw_top1'])
    shape_flip = a.get('detector_shape') != b.get('detector_shape')
    compatible = dino_cosine is not None and dino_cosine >= .85
    interpretation = 'unresolved'
    if displacement == 'small' and (appearance == 'changed' or geometry == 'changed'):
        interpretation = 'small_displacement_visual_variation'
    elif displacement == 'small' and activity == 'high_change':
        interpretation = 'small_displacement_scene_change'
    elif displacement == 'small' and activity == 'low_change' and appearance == 'similar':
        interpretation = 'locally_stable_observation'
    if interpretation == 'unresolved' and displacement == 'visible': interpretation = 'visible_displacement'
    if not reliable: interpretation = 'unknown_camera_alignment'
    texts = {'small': '补偿后中心位移较小', 'visible': '补偿后中心位移明显', 'unknown': '相机补偿不可用，位移尚不可判'}
    message = texts[displacement]
    message += '；框几何有变化' if geometry == 'changed' else '；框几何近似稳定'
    message += '；框坐标归一化后的内部特征有变化' if appearance == 'changed' else '；框坐标归一化后的内部特征相近'
    message += '；DINO外观相容' if compatible else '；DINO连续性不足或未记录'
    if identity_flip: message += '；已接受SKU发生跳变，应复核，不能直接沿用旧身份或切换为新身份'
    elif raw_flip: message += '；原始SKU候选跳变（可能已被阈值拒绝）'
    if shape_flip: message += '；检测形状类别跳变不等于真实外形变化'
    if not clean: message += '；检测或关联不稳，不作同一物品确认'
    message += '；内部特征变化不等于真实形变，物理实例是否相同仍需核验'
    return {'previous_ref': {'frame_index': previous['frame'], 'timestamp_s': previous['time'], 'detection_index': a['detection_index']},
        'current_ref': {'frame_index': current['frame'], 'timestamp_s': current['time'], 'detection_index': b['detection_index']},
        'track_id': b.get('track_id'), 'instance_id': b.get('instance_id'), 'dt_s': dt,
        'shape_before': a.get('detector_shape'), 'shape_after': b.get('detector_shape'),
        'sku_before': a.get('sku_top1'), 'sku_after': b.get('sku_top1'),
        'raw_sku_before': a.get('sku_raw_top1'), 'raw_sku_after': b.get('sku_raw_top1'),
        'sku_status_before': a.get('sku_status'), 'sku_status_after': b.get('sku_status'),
        'detector_confidences': [a.get('detector_confidence'), b.get('detector_confidence')],
        'association_clean': clean, 'association_ambiguous': bool(a.get('association_ambiguous') or b.get('association_ambiguous')),
        'bbox_before': ab.tolist(), 'bbox_after': bb.tolist(), 'bbox_iou': intersection_over_union(ab, bb),
        'raw_center_displacement_box_diagonals': float(np.linalg.norm(bc-ac)/diag),
        'camera_compensated_center_displacement_box_diagonals': compensated_delta,
        'bbox_aspect_abs_log_change': delta_aspect, 'bbox_area_abs_log_change': delta_area,
        'bbox_normalized_feature_cosine_change': crop_change, 'dino_adjacent_cosine': dino_cosine,
        'visual_motion_score': score, 'visual_motion_reliable': reliable_motion,
        'local_learned_difference': raw_change, 'local_structural_difference': measurement.get('structural_difference'),
        'motion_reference_frames': measurement.get('reference_frames', []),
        'hand_ids_before': a.get('near_hand_ids', []), 'hand_ids_after': b.get('near_hand_ids', []),
        'camera_alignment': alignment, 'accepted_sku_flip': identity_flip,
        'raw_sku_flip': raw_flip, 'shape_flip': shape_flip,
        'text_representation': {'displacement': displacement, 'box_geometry': geometry,
            'aligned_appearance': appearance, 'activity': activity, 'dino_compatible': compatible,
            'interpretation': interpretation, 'text_zh': message},
        'same_physical_instance': 'unverified', 'score_is_probability': False}


def contact_sheet(source, events, output, key):
    capture = cv2.VideoCapture(str(source)); panels = []
    for row in events:
        views = []
        for side, ref, box, sku in [('BEFORE', row['previous_ref'], row['bbox_before'], row['sku_before']),
                                    ('AFTER', row['current_ref'], row['bbox_after'], row['sku_after'])]:
            capture.set(cv2.CAP_PROP_POS_FRAMES, ref['frame_index']); ok, im = capture.read()
            if not ok: raise RuntimeError('Cannot reread contact sheet source frame')
            x1,y1,x2,y2 = map(int, box); pad=max(20, int(max(x2-x1,y2-y1)*.3))
            xx1,yy1=max(0,x1-pad),max(0,y1-pad); xx2,yy2=min(im.shape[1],x2+pad),min(im.shape[0],y2+pad)
            crop=im[yy1:yy2,xx1:xx2].copy(); cv2.rectangle(crop,(x1-xx1,y1-yy1),(x2-xx1,y2-yy1),(0,255,0),1)
            scale=min(290/crop.shape[1],260/crop.shape[0]); crop=cv2.resize(crop,None,fx=scale,fy=scale)
            tile=np.full((330,310,3),245,np.uint8);tile[60:60+crop.shape[0],10:10+crop.shape[1]]=crop
            cv2.putText(tile,f'{side} f{ref["frame_index"]} T{row["track_id"]}',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.46,(0,0,0),1)
            cv2.putText(tile,f'{ref["timestamp_s"]:.3f}s SKU={sku or "rejected"}',(8,43),cv2.FONT_HERSHEY_SIMPLEX,.40,(0,0,0),1)
            views.append(tile)
        panels.append(np.hstack(views))
    capture.release()
    if panels:
        image=np.vstack(panels);ok,encoded=cv2.imencode('.jpg',image)
        if not ok: raise RuntimeError('Cannot encode contact sheet')
        encoded.tofile(str(output/f'{key}_pairs.jpg'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='0')
    args=parser.parse_args()
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()): raise FileExistsError(output)
    output.mkdir(parents=True,exist_ok=True)
    from ultralytics import YOLO
    cfg=read_json(HERE/'configs/default.json'); weights=ROOT/cfg['assets']['roi_weights']
    detector=YOLO(str(weights)); motion_cfg=motion_config(dict(cfg.get('visual_motion',{}),mode='shadow'))
    start=time.perf_counter(); all_pairs=[]; metadata=[]
    for key,lo,hi in WINDOWS:
        cache=HERE/'outputs/strategy64_feature_cache_20261125/caches'/key
        summary=read_json(cache/'summary.json')
        frozen_weights=Path(summary['yolo_weights'])
        if frozen_weights.resolve()!=weights.resolve(): raise ValueError('Backbone must match cached detector')
        tracked=HERE/'outputs/strategy64_action_revision_verified_20261125'/key/'tracked_frames.jsonl'
        frames=[json.loads(s) for s in tracked.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        if frames[0]['frame_index']!=0 or frames[-1]['frame_index']!=len(frames)-1: raise ValueError('Expected source-complete frame cache')
        with np.load(cache/'roi_features.npz',allow_pickle=False) as data:
            features=dict(zip(data['keys'].tolist(),data['features']))
        source=Path(summary['video']); capture=cv2.VideoCapture(str(source)); vm=VisualMotion(motion_cfg)
        width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)); previous={}
        first=max(0,lo-12);capture.set(cv2.CAP_PROP_POS_FRAMES,first);index=first;window_rows=[];pairs=[]
        while index<=hi:
            batch=[]
            for _ in range(4):
                if index>hi: break
                ok,im=capture.read()
                if not ok: raise RuntimeError('Unexpected source EOF')
                f=copy.deepcopy(frames[index]);batch.append((f,im));index+=1
            if not batch:break
            with BackboneFeatureTap(detector,motion_cfg) as tap:
                # Existing detections remain frozen. This forward supplies features only.
                detector.predict([im for _,im in batch],conf=cfg['inference']['roi_conf'],iou=cfg['inference']['roi_iou'],
                    imgsz=cfg['inference']['roi_imgsz'],device=args.device,verbose=False)
                learned=tap.take([im.shape[:2] for _,im in batch])
            for (f,im),feature in zip(batch,learned):
                state=vm.update(f['frame_index'],f['timestamp_s'],im,f['observations'],f.get('hands',[]),feature)
                f['visual_motion']=state
                if f['frame_index']>=lo:window_rows.append(f)
                for obj in f['observations']:
                    if obj.get('class')!='product' or obj.get('track_id') is None:continue
                    tid=obj['track_id']; entry={'obj':obj,'frame':f['frame_index'],'time':f['timestamp_s'],
                        'feature':feature_crop(feature,obj['bbox_xyxy'],(width,height)),
                        'dino':features.get(f'{f["frame_index"]}:{obj["detection_index"]}')}
                    a=previous.get(tid)
                    if a and f['frame_index']>=lo and a['frame']==f['frame_index']-1 and entry['time']-a['time']<=.15:
                        pair=pair_representation(a,entry,state,(width,height));pair.update(video_id=key,source_video=str(source))
                        pairs.append(pair)
                    previous[tid]=entry
            print(f'[probe] {key} source_frames={index-first}/{hi-first+1} pairs={len(pairs)}',flush=True)
        capture.release();all_pairs.extend(pairs)
        with (output/f'{key}_motion_frames.jsonl').open('w',encoding='utf-8') as handle:
            for frame in window_rows:handle.write(json.dumps(frame,ensure_ascii=False,allow_nan=False)+'\n')
        chosen=[]
        for target in TARGETS[key]:
            options=[p for p in pairs if p['current_ref']['frame_index']==target]
            if options:chosen.append(max(options,key=lambda p:(p['accepted_sku_flip'],p['raw_sku_flip'],p['shape_flip'])))
        if not chosen:chosen=pairs[:2]
        contact_sheet(source,chosen[:6],output,key)
        metadata.append({'video_id':key,'source_video':str(source),'source_frame_window':[lo,hi],
            'source_time_window_s':[frames[lo]['timestamp_s'],frames[hi]['timestamp_s']],
            'frozen_tracked_frames':str(tracked),'frozen_sha256':hashlib.sha256(tracked.read_bytes()).hexdigest(),
            'cached_dino_features':str(cache/'roi_features.npz'),'pairs':len(pairs),'manual_review_pairs':[p['current_ref'] for p in chosen[:6]]})
    with (output/'pairs.jsonl').open('w',encoding='utf-8') as f:
        for row in all_pairs:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    with (output/'motion_perception.txt').open('w',encoding='utf-8') as f:
        for row in all_pairs:
            a,b=row['previous_ref'],row['current_ref'];f.write(f'[{row["video_id"]} / {a["timestamp_s"]:.6f}s -> {b["timestamp_s"]:.6f}s] T{row["track_id"]} {row["text_representation"]["text_zh"]}\n')
    def aggregate(rows):
        def median(name):
            values=[r[name] for r in rows if r[name] is not None];return float(np.median(values)) if values else None
        return {'pairs':len(rows),'accepted_sku_flips':sum(r['accepted_sku_flip'] for r in rows),
            'raw_sku_flips':sum(r['raw_sku_flip'] for r in rows),'shape_flips':sum(r['shape_flip'] for r in rows),
            'motion_reliable':sum(r['visual_motion_reliable'] for r in rows),
            'aligned_feature_change_median':median('bbox_normalized_feature_cosine_change'),
            'local_learned_change_median':median('local_learned_difference'),
            'dino_cosine_median':median('dino_adjacent_cosine'),
            'semantic_patterns':dict(Counter(r['text_representation']['interpretation'] for r in rows)),
            'activity':dict(Counter(r['text_representation']['activity'] for r in rows))}
    small=[r for r in all_pairs if r['text_representation']['displacement']=='small']
    difficult=[r for r in small if r['shape_before'] in ['Pouch','Flat_Pack'] or r['shape_after'] in ['Pouch','Flat_Pack']]
    result={'schema_version':'motion-representation-probe-1','ground_truth_used':False,'diagnostic_only':True,
        'no_predictions_or_strategy_changed':True,'source_windows':metadata,'overall':aggregate(all_pairs),
        'small_displacement':aggregate(small),'small_displacement_difficult':aggregate(difficult),
        'small_displacement_accepted_flip':aggregate([r for r in difficult if r['accepted_sku_flip']]),
        'small_displacement_no_accepted_flip':aggregate([r for r in difficult if not r['accepted_sku_flip']]),
        'thresholds':{'small_displacement_box_diagonals':.10,'box_aspect_abs_log_change':.12,'box_area_abs_log_change':.25,
            'aligned_feature_change':.08,'dino_compatible':.85,'all_thresholds':'descriptive_engineering_bins_not_validated'},
        'limitations':['Selected known jumps: not representative accuracy data.',
            'Frozen track ID is a hypothesis, never physical instance ground truth.',
            'Feature variation may be deformation, rotation, occlusion, lighting or contextual receptive field.',
            'BBox normalization is not dense feature correspondence or physical contour alignment.',
            'Motion score and feature changes are correlated; no independent votes.',
            'Existing motion has 0.1/0.4 second references, pair geometry compares exact adjacent source frames.'],
        'elapsed_seconds':time.perf_counter()-start}
    write_json(output/'summary.json',result)
    print(json.dumps(result,ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':main()
