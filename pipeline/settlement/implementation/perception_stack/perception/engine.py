"""Decode once; align ROI, hand and SKU evidence to source-frame capture time."""
from pathlib import Path
import copy, json, math, time
import cv2
import numpy as np
from .io import read_json,write_json,sha256,roi_polygons,write_jpeg,load_priors,region
from .tracking import InstanceTracker
from .visual_motion import VisualMotion, BackboneFeatureTap, motion_config
from .review import assess,render_frame,render_report
from .strategy import build_strategy,render_actions

SHAPES=('Cylinder','Cuboid','Pouch','Flat_Pack','Irregular','Phone')


def configuration(path):
    path=Path(path).resolve(); cfg=read_json(path)
    root=(path.parent/cfg['asset_root']).resolve()
    for k,v in cfg['assets'].items():
        p=Path(v); cfg['assets'][k]=str(p.resolve() if p.is_absolute() else (root/p).resolve())
    return cfg


def prepare_output(output):
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise FileExistsError(f'Use a new empty output: {output}')
    output.mkdir(parents=True,exist_ok=True)
    return output


def attach_prior(obj,priors):
    code=obj.get('sku_top1')
    obj['matched_sku_shape']=priors.get(code,{}).get('shape_prior') if code else None
    obj['matched_sku_name']=priors.get(code,{}).get('sku_name') if code else None


def finalize(output,cfg,summary,frames,tracker,priors,appearance_available,features=None,identity_matcher=None):
    from collections import Counter
    motion_observations=[o for f in frames for o in f['observations'] if o.get('class')=='product']
    summary['visual_motion_diagnostics']={'mode':cfg.get('visual_motion',{}).get('mode','off'),
        'product_observations':len(motion_observations),
        'reliable_measurements':sum(bool(o.get('visual_motion',{}).get('reliable')) for o in motion_observations),
        'activity_states':dict(Counter(o.get('motion_activity',{}).get('state','unavailable') for o in motion_observations))}
    report=assess(frames,tracker.results(),priors,cfg,appearance_available)
    if summary.get('timestamp_fallback_frames'):
        report['review_reasons']=sorted(set(report['review_reasons']+['source_timestamp_fallback']))
        report['risk_triggered']=True
    if summary.get('decode_warning'):
        report['review_reasons']=sorted(set(report['review_reasons']+['incomplete_or_inconsistent_video_decode']))
        report['risk_triggered']=True
    legacy={'review_reasons':report['review_reasons'],'risk_triggered':report['risk_triggered'],
        'candidate_counts':report['candidate_counts']}
    from .instance_identity import InstanceIdentity,settings
    resolver=None
    if settings(cfg)['enabled']:
        if identity_matcher is None:
            from .matcher import SKUMatcher
            identity_matcher=SKUMatcher.load(cfg['assets']['sku_metric'])
        resolver=InstanceIdentity(identity_matcher,cfg)
    decision=build_strategy(frames,report['tracks'],priors,cfg,features,summary,resolver)
    summary['instance_identity_policy']={'association':'spatiotemporal_and_DINO_no_SKU_or_shape',
        'recognition':'full_gallery_scores_after_grouping' if resolver is not None else 'legacy_top1_votes',
        'raw_frame_predictions_preserved':True}
    report.update(legacy_review=legacy,decision=decision,instances=decision['instances'],
        review_reasons=decision['review_reasons'],risk_triggered=bool(decision['review_reasons']),
        decision_status='shadow_proposal' if decision['would_auto_settle'] else 'manual_review',
        would_auto_settle=decision['would_auto_settle'],settlement_proposal=decision['settlement_proposal'])
    for frame in frames:
        for obj in frame['observations']:
            if obj.get('track_id') is not None:
                obj['instance_id']=decision['track_to_instance'].get(obj['track_id'])
    instance_map={i['instance_id']:i for i in decision['instances']}
    for frame in frames:
        for obj in frame['observations']:
            instance=instance_map.get(obj.get('instance_id'))
            if instance is None:continue
            pooled=instance['identity'].get('fragment_match')
            if pooled is not None:
                eligible=obj['region']!='cabinet_zone' and not obj.get('association_ambiguous') and not obj.get('overlap_warning')
                obj['instance_sku_code']=pooled['candidate_sku'] if eligible else None
                obj['instance_sku_status']=pooled['status'] if eligible else 'observation_ambiguous_or_cabinet'
                obj['instance_sku_scope']='offline_fragment_consensus_not_independent_observation'
                obj['instance_sku_score']=pooled['score']
                obj['instance_sku_margin']=pooled['margin']
    write_json(output/'decision.json',decision)
    write_json(output/'difficulty.json',decision['difficulty_diagnostics'])
    write_json(output/'settlement_dimensions.json',decision['settlement_assessment'])
    write_json(output/'instances.json',decision['instances'])
    write_json(output/'tracklet_links.json',decision['tracklet_links'])
    with (output/'action_events.jsonl').open('w',encoding='utf-8') as event_file:
        all_events=[dict(e,instance_id=i['instance_id'],sku_code=i['identity']['sku_code'])
            for i in decision['instances'] for e in i['action_chain']]
        for e in sorted(all_events,key=lambda e:(e['timestamp_s'],e['instance_id'])):
            event_file.write(json.dumps(e,ensure_ascii=False,allow_nan=False)+'\n')
    (output/'actions.md').write_text(render_actions(decision),encoding='utf-8')
    summary.update(strategy_version=decision['schema_version'],instance_count=len(decision['instances']),
        shadow_action=decision['shadow_action'],would_auto_settle=decision['would_auto_settle'],
        settlement_score=decision['settlement_assessment']['weighted_score'],
        failed_dimensions=decision['settlement_assessment']['failed_dimensions'])
    summary.update(frames_decoded=len(frames),shape_policy='off',
        tracking_method=report['tracking_method'],finished=True,
        product_track_count=len(report['tracks']),candidates=report['candidate_counts'])
    with (output/'track_states.jsonl').open('w',encoding='utf-8') as state_file:
        for state in tracker.frame_states: state_file.write(json.dumps(state,ensure_ascii=False,allow_nan=False)+'\n')
    with (output/'tracked_frames.jsonl').open('w',encoding='utf-8') as f, (output/'perception.txt').open('w',encoding='utf-8') as text:
        for row in frames:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            text.write(render_frame(row,priors))
    write_json(output/'tracks.json',report['tracks'])
    write_json(output/'strategy.json',report)
    (output/'review.md').write_text(render_report(report),encoding='utf-8')
    write_json(output/'summary.json',summary)
    write_json(output/'effective_config.json',cfg)
    print(json.dumps({'output':str(output),'frames':len(frames),'tracks':len(report['tracks']),
        'candidates':report['candidate_counts'],'review_reasons':report['review_reasons']},ensure_ascii=False),flush=True)
    return report


def analyze(video,roi_path,output,cfg):
    from ultralytics import YOLO
    from .sku import SKUEncoder
    from .hands import HandMotionTracker,predict_hands
    started=time.perf_counter(); video=Path(video).resolve(); roi_path=Path(roi_path).resolve()
    if not video.is_file() or not roi_path.is_file(): raise FileNotFoundError('Video and view-specific ROI JSON are required')
    for key,path in cfg['assets'].items():
        if not Path(path).is_file(): raise FileNotFoundError(f'Missing {key}: {path}')
    priors=load_priors(cfg['assets']['sku_shapes'])
    infer=cfg['inference']
    if infer['device'].startswith('cuda'):
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable; use --device cpu')
    capture=cv2.VideoCapture(str(video))
    if not capture.isOpened(): raise RuntimeError(f'Cannot open {video}')
    fps=float(capture.get(cv2.CAP_PROP_FPS)); width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps<=0: raise ValueError('Video has invalid FPS')
    polygons=roi_polygons(roi_path,width,height)
    output=prepare_output(output)
    write_json(output/'RUNNING.json',{'video':str(video),'started':time.strftime('%Y-%m-%d %H:%M:%S'),'finished':False})
    detector=YOLO(cfg['assets']['roi_weights']); names=detector.names
    names=[str(names[i]) for i in range(len(names))]
    if tuple(names)!=SHAPES: raise ValueError(f'Expected local six-class ROI detector, got {names}')
    if cfg.get('visual_motion', {}).get('enabled', True) and cfg.get('visual_motion', {}).get('mode', 'shadow') != 'off':
        detector.predict(np.zeros((height, width, 3), dtype=np.uint8), imgsz=infer['roi_imgsz'],
                         device=infer['detector_device'], verbose=False)
    hand_model=YOLO(cfg['assets']['hand_weights'])
    if list(hand_model.names.values())!=['hand']: raise ValueError('Hand weights must be hand-only')
    encoder=SKUEncoder({**cfg['assets'],'lora':cfg['lora']},infer['device'])
    if priors and set(encoder.matcher.codes.tolist())!=set(priors):
        raise ValueError('SKU shape table and fitted gallery disagree')
    cfg['visual_motion']=motion_config(cfg.get('visual_motion'))
    visual_motion=VisualMotion(cfg['visual_motion'])
    product_tracker=InstanceTracker(width,height,cfg['tracking'],cfg['visual_motion'])
    hand_tracker=HandMotionTracker(polygons,height,**cfg['hand_tracking'])
    rows=[]; feature_keys=[]; feature_values=[]; index=0; previous=-1.; fallback=[]
    source_sha={k:sha256(p) for k,p in cfg['assets'].items()}
    summary={'schema_version':'local-perception-1.0','video':str(video),'source_fps':fps,
        'source_frames_reported':expected,'image_size':[width,height],'roi_polygon':str(roi_path),
        'roi_sha256':sha256(roi_path),'asset_sha256':source_sha,'assets':cfg['assets'],
        'hand_perception':{'weights':cfg['assets']['hand_weights'],'identity_scope':'short_online_track','timing_basis':'source_seconds','recomputed':True},
        'ground_truth_used':False,'source_timestamp_policy':'source_pts_else_explicit_fps_fallback',
        'crop_time_policy':'source_frame_capture_not_inference_completion','finished':False,'frame_step':1,
        'roi_reference_root':str(output),'visual_motion':{'config':cfg['visual_motion'],
            'feature_source':'existing_yolo_backbone','measurement_basis':'source_frame_capture',
            'raw_detections_preserved':True}}
    try:
        with (output/'frames.jsonl').open('w',encoding='utf-8') as raw_file:
            while True:
                batch=[]
                for _ in range(infer['frame_batch']):
                    ok,image=capture.read()
                    if not ok: break
                    pts=float(capture.get(cv2.CAP_PROP_POS_MSEC))/1000
                    valid=math.isfinite(pts) and pts>=0 and pts>previous and (index==0 or pts>0)
                    if valid: seconds=pts; source='source_video_pts'
                    else:
                        seconds=max(index/fps,previous+1/fps); source='fps_fallback'; fallback.append(index)
                    batch.append((index,seconds,source,image)); previous=seconds; index+=1
                if not batch: break
                with BackboneFeatureTap(detector,cfg['visual_motion']) as tap:
                    results=detector.predict([b[3] for b in batch],conf=infer['roi_conf'],iou=infer['roi_iou'],
                        imgsz=infer['roi_imgsz'],device=infer['detector_device'],verbose=False)
                    learned_maps=tap.take([b[3].shape[:2] for b in batch])
                batch_rows=[]; paths=[]; targets=[]
                for (frame_no,seconds,source,image),detected,learned in zip(batch,results,learned_maps):
                    detections=predict_hands(hand_model,image,conf=infer['hand_conf'],imgsz=infer['hand_imgsz'],device=infer['detector_device'])
                    hands,events=hand_tracker.update(frame_no,seconds,detections)
                    row={'schema_version':'local-perception-1.0','frame_index':frame_no,'timestamp_s':seconds,
                        'timestamp_source':source,'image_size':[width,height],'door_state':'unavailable',
                        'observations':[],'hands':hands,'hand_events':events}
                    for di,item in enumerate(detected.boxes):
                        coords=[int(round(float(x))) for x in item.xyxy[0].tolist()]
                        box=[max(0,coords[0]),max(0,coords[1]),min(width,coords[2]),min(height,coords[3])]
                        if box[0]>=box[2] or box[1]>=box[3]: continue
                        shape=names[int(item.cls.item())]
                        zone,near,distance=region(box,polygons,infer['boundary_margin_px_at_720']*height/720)
                        obj={'detection_index':di,'class':'phone' if shape=='Phone' else 'product',
                            'detector_shape':shape,'bbox_xyxy':box,'region':zone,
                            'near_region_boundary':bool(near),'region_signed_distance_px':distance,
                            'detector_confidence':float(item.conf.item()),
                            'roi_capture_frame_index':frame_no,'roi_capture_timestamp_s':seconds}
                        row['observations'].append(obj)
                        if shape!='Phone':
                            crop=output/'rois'/f'f{frame_no:08d}_d{di:02d}.jpg'
                            write_jpeg(crop,image[box[1]:box[3],box[0]:box[2]],95)
                            obj['crop']=crop.relative_to(output).as_posix()
                            paths.append(crop); targets.append((row,obj))
                    row['visual_motion']=visual_motion.update(frame_no,seconds,image,row['observations'],hands,learned)
                    batch_rows.append(row)
                # All product ROIs get appearance features for crossing-region association.
                # Cabinet-only detections never contribute SKU votes or accepted SKU labels.
                matched,vectors=encoder.encode_match(paths,infer['roi_batch'],infer['sku_min_score'],infer['sku_min_margin'])
                vectors_by_frame={row['frame_index']:{} for row in batch_rows}
                for (row,obj),match,vector in zip(targets,matched,vectors):
                    if obj['region']!='cabinet_zone': obj.update(match)
                    else: obj.update(sku_top1=None,sku_raw_top1=None,sku_raw_score=None,sku_margin=None,sku_status='cabinet_filtered')
                    attach_prior(obj,priors)
                    key=f"{row['frame_index']}:{obj['detection_index']}"
                    feature_keys.append(key); feature_values.append(vector)
                    vectors_by_frame[row['frame_index']][obj['detection_index']]=vector
                for row in batch_rows:
                    raw_file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                    row['product_events']=product_tracker.update(row['frame_index'],row['timestamp_s'],row['observations'],
                        vectors_by_frame[row['frame_index']],row['hands'])
                    rows.append(row)
                raw_file.flush()
                if index%100<infer['frame_batch']: print(f'[perception] {index}/{expected} frames, {len(feature_keys)} product ROIs',flush=True)
    finally: capture.release()
    if not rows: raise RuntimeError('No frames decoded')
    # A truncated video is not silently reported as complete.
    summary['reported_frame_count_matches']=expected<=0 or expected==len(rows)
    if expected>0 and expected!=len(rows): summary['decode_warning']='reported_frame_count_differs'
    array=np.stack(feature_values) if feature_values else np.empty((0,768),dtype=np.float32)
    np.savez_compressed(output/'roi_features.npz',keys=np.asarray(feature_keys,dtype=str),features=array)
    summary.update(elapsed_seconds=time.perf_counter()-started,source_duration_s=rows[-1]['timestamp_s']+1/fps,
        timestamp_fallback_frames=fallback,frames_sha256=sha256(output/'frames.jsonl'),
        features_sha256=sha256(output/'roi_features.npz'))
    write_json(output/'perception_metadata.json',summary)
    report=finalize(output,cfg,summary,rows,product_tracker,priors,True,dict(zip(feature_keys,feature_values)),encoder.matcher)
    (output/'RUNNING.json').unlink()
    return report


def replay(folder,output,cfg,stride=1):
    folder=Path(folder).resolve()
    metadata=folder/'perception_metadata.json'
    summary=read_json(metadata if metadata.is_file() else folder/'summary.json')
    if summary.get('frames_sha256') and summary['frames_sha256']!=sha256(folder/'frames.jsonl'):
        raise ValueError('Perception cache changed after generation')
    if summary.get('features_sha256') and summary['features_sha256']!=sha256(folder/'roi_features.npz'):
        raise ValueError('Feature cache changed after generation')
    if summary.get('shape_policy') not in (None,'off'): raise ValueError('Replay requires unmodified SKU ranking')
    frames=[json.loads(s) for s in (folder/'frames.jsonl').read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if not frames or [r['frame_index'] for r in frames]!=list(range(len(frames))): raise ValueError('Replay requires every source frame, including empty frames')
    if summary.get('frames_decoded',len(frames))!=len(frames): raise ValueError('Incomplete frame cache')
    priors=load_priors(cfg['assets']['sku_shapes']); features={}; has_features=(folder/'roi_features.npz').is_file()
    if has_features:
        with np.load(folder/'roi_features.npz',allow_pickle=False) as data:
            if len(data['keys'])!=len(data['features']) or len(set(data['keys'].tolist()))!=len(data['keys']): raise ValueError('Invalid ROI feature keys')
            features=dict(zip(data['keys'].tolist(),data['features']))
    if stride<1: raise ValueError('Replay stride must be positive')
    source_frame_count=len(frames)
    frames=[frame for i,frame in enumerate(frames) if i%stride==0]
    width,height=frames[0]['image_size']; cfg['visual_motion']=motion_config(cfg.get('visual_motion'))
    tracker=InstanceTracker(width,height,cfg['tracking'],cfg['visual_motion'])
    cached_motion=any(o.get('visual_motion',{}).get('reliable') for f in frames for o in f['observations'])
    summary['visual_motion_replay']={'cached_measurements_available':cached_motion,
        'policy':'reuse_source_measurements_no_pixel_recomputation','mode':cfg['visual_motion']['mode']}
    for frame in frames:
        frame_vectors={}
        for obj in frame['observations']:
            if obj['class']!='product': continue
            if abs(obj.get('roi_capture_timestamp_s',frame['timestamp_s'])-frame['timestamp_s'])>1e-6: raise ValueError('ROI timestamp differs from source frame')
            code=obj.get('sku_raw_top1'); score=obj.get('sku_raw_score'); margin=obj.get('sku_margin')
            passed=bool(code) and score is not None and margin is not None and math.isfinite(score) and math.isfinite(margin) and score>=cfg['inference']['sku_min_score'] and margin>=cfg['inference']['sku_min_margin']
            obj['sku_top1']=code if passed and obj['region']!='cabinet_zone' else None
            attach_prior(obj,priors)
            key=f"{frame['frame_index']}:{obj['detection_index']}"
            if key in features: frame_vectors[obj['detection_index']]=features[key]
            elif has_features and not summary.get('strategy_feature_extraction',{}).get('sparse_feature_cache',False):
                raise ValueError(f'Missing appearance feature {key}')
        frame['product_events']=tracker.update(frame['frame_index'],frame['timestamp_s'],frame['observations'],frame_vectors,frame.get('hands',[]))
    output=prepare_output(output)
    summary=copy.deepcopy(summary)
    summary['hand_events_in_replay']='frozen_source_cache_not_reinferred'
    product_keys={f"{f['frame_index']}:{o['detection_index']}" for f in frames for o in f['observations'] if o['class']=='product'}
    missing_keys=product_keys-set(features)
    summary['strategy_input_has_complete_appearance']=has_features and not missing_keys
    summary['strategy_appearance_coverage']={'product_observations':len(product_keys),
        'available':len(product_keys)-len(missing_keys),'missing':len(missing_keys)}
    summary.update(replay_source=str(folder),appearance_available=has_features,
        frame_step=stride,source_frames_available=source_frame_count,replay_stride=stride,
        roi_reference_root=summary.get('roi_reference_root',str(folder)))
    return finalize(output,cfg,summary,frames,tracker,priors,has_features,features)

