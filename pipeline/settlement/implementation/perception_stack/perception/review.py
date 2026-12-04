"""Conservative evidence report; this module never produces settlement decisions."""
from collections import Counter


def assess(frames,tracks,priors,config,appearance_available=True):
    cfg=config['review']; threshold=cfg['sustained_frames']
    reasons=[]; evidence={}; candidates=[]
    def record(reason,frame,obj=None):
        ref={'frame_index':frame['frame_index'],'timestamp_s':frame['timestamp_s']}
        if obj:
            ref.update(detection_index=obj['detection_index'],track_id=obj.get('track_id'),
                detector_shape=obj.get('detector_shape'),matched_sku_shape=obj.get('matched_sku_shape'),
                sku_top1=obj.get('sku_top1'),sku_raw_top1=obj.get('sku_raw_top1'),
                sku_raw_score=obj.get('sku_raw_score'),bbox_xyxy=obj['bbox_xyxy'])
        evidence.setdefault(reason,[]).append(ref)
    for frame in frames:
        for obj in frame['observations']:
            if obj.get('class')!='product' or obj['region']=='cabinet_zone': continue
            shape=obj.get('detector_shape'); mapped=obj.get('matched_sku_shape')
            if shape in cfg['difficult_shapes'] or mapped in cfg['difficult_shapes']: record('difficult_packaging',frame,obj)
            if shape=='Irregular': record('irregular_limited_validation',frame,obj)
            if obj.get('sku_top1') and mapped and mapped!=shape: record('detector_sku_shape_conflict',frame,obj)
            if not obj.get('sku_top1'): record('low_similarity_or_margin',frame,obj)
            if obj.get('near_region_boundary'): record('region_boundary_uncertain',frame,obj)
    for code,items in evidence.items():
        limit=cfg['shape_conflict_frames'] if code=='detector_sku_shape_conflict' else threshold
        if len({e['frame_index'] for e in items})>=limit: reasons.append(code)
    for track in tracks:
        if not track['outside_observations']: continue
        reasons.extend(track['review_reasons'])
        if track['status']=='return_observed': reasons.append('possible_return_requires_temporal_review')
        if track['confirmed'] and track['sku_code'] and track['status']!='return_observed':
            candidates.append({'track_id':track['track_id'],'sku_code':track['sku_code'],
                'sku_name':priors.get(track['sku_code'],{}).get('sku_name',track['sku_code']),'status':track['status'],
                'sku_support_fraction':track['sku_support_fraction'],
                'evidence_is_settlement':False})
    if not candidates: reasons.append('no_reliable_candidate')
    if len(candidates)>cfg['max_candidates']: reasons.append('too_many_candidates')
    if not appearance_available: reasons.append('appearance_unavailable_in_replay')
    if not any(f.get('hands') for f in frames): reasons.append('no_hand_detections')
    # Automatic release deliberately remains disabled until independent evaluation.
    return {'schema_version':'local-perception-strategy-1.0','sku_method':'DINOv3_LoRA_TTA4_CLS_valid_patch_shared_Mahalanobis',
        'tracking_method':'local_variable_dt_kalman_staged_hungarian_appearance_hand',
        'candidates':candidates,'candidate_counts':dict(Counter(c['sku_code'] for c in candidates)),
        'review_reasons':sorted(set(reasons)),'risk_triggered':bool(reasons),
        'manual_review_required':True,'automatic_release_enabled':False,
        'decision_status':'research_candidates_only','final_settlement':None,
        'shape_prior_policy':'risk_only_no_reranking','appearance_available':appearance_available,
        'review_evidence':{k:{'distinct_frames':len({e['frame_index'] for e in v}),
            'first_timestamp_s':v[0]['timestamp_s'],'last_timestamp_s':v[-1]['timestamp_s'],
            'examples':v[:12]} for k,v in evidence.items()},
        'tracks':tracks}


def render_frame(frame,priors):
    lines=[f"[{frame['timestamp_s']:.6f}s] frame={frame['frame_index']} door_state=unavailable"]
    for o in frame['observations']:
        if o['class']=='phone':
            text=f"手机 bbox={o['bbox_xyxy']} 区域={o['region']}"
        else:
            sku=o.get('sku_top1'); name=priors.get(sku,{}).get('sku_name','未匹配')
            score=o.get('sku_raw_score')
            score_text='none' if score is None else f'{score:.3f}'
            text=(f"商品#{o.get('track_id','?')} shape={o['detector_shape']} bbox={o['bbox_xyxy']} "
                f"区域={o['region']} SKU={sku or 'unknown'}({name}) score={score_text} "
                f"crop_t={o.get('roi_capture_timestamp_s',frame['timestamp_s']):.6f}s")
        details=(f" instance={o.get('instance_id','?')} det_conf={o.get('detector_confidence')}"
            f" sku_margin={o.get('sku_margin')} sku_status={o.get('sku_status','not_applicable')}"
            f" near_boundary={o.get('near_region_boundary','unavailable')}"
            f" nearby_hands={o.get('near_hand_ids',[])} ambiguous={o.get('association_ambiguous',False)}"
            f" association={o.get('association',{}).get('method','none')} crop={o.get('crop','none')}")
        if 'instance_sku_status' in o:
            details+=(f" instance_SKU={o.get('instance_sku_code') or 'unknown'}"
                f" instance_SKU_status={o['instance_sku_status']}"
                f" instance_SKU_basis=offline_fragment_consensus")
        motion=o.get('visual_motion',{}); activity=o.get('motion_activity',{})
        if motion:
            details+=(f" visual_motion={motion.get('score')} motion_reliable={motion.get('reliable',False)}"
                f" motion_status={motion.get('status')} activity={activity.get('state','untracked')}"
                f" background_score={activity.get('background_score')} evidence_weight={o.get('candidate_evidence_weight',1.)}")
        lines.append('  '+text+details)
    for h in frame.get('hands',[]):
        lines.append(f"  手#{h['track_id']} bbox={h['bbox_xyxy']} 区域={h['zone']}")
    for e in frame.get('hand_events',[])+frame.get('product_events',[]):
        lines.append(f"  事件={e['type']} track={e['track_id']} t={e['timestamp_s']:.6f}s confirmed_frame={e['confirmed_at_frame_index']}")
    for e in frame.get('hand_events',[])+frame.get('product_events',[]):
        lines.append(f"  event_window={e.get('event_window_s','unavailable')} confirmed_t={e.get('confirmed_at_timestamp_s')}")
    if not frame['observations'] and not frame.get('hands'): lines.append('  无检测目标')
    return '\n'.join(lines)+'\n'


def render_report(report):
    lines=['# 轨迹候选与复核证据','', '本输出不是最终结算；SKU距离不是分类概率。','',
        '## 轨迹候选','']
    if report.get('decision'):
        lines.extend([f"影子策略建议：{report['decision']['shadow_action']}",
            f"已解释拿取候选：{report['decision']['resolved_candidate_counts']}",
            '实例及动作链见 actions.md；逐轨迹候选不等于购买件数。',''])
    if report.get('decision',{}).get('settlement_assessment'):
        assessment=report['decision']['settlement_assessment']
        lines.extend(['## Settlement dimensions','',
            f"Weighted score: {assessment['weighted_score']:.4f} / {assessment['threshold']:.4f}",''])
        for name,value in assessment['dimensions'].items():
            lines.append(f"- {name}: {value['score']:.4f} / {value['threshold']:.4f}; {value['status']}")
        lines.append('')
    for c in report['candidates']: lines.append(f"- #{c['track_id']} {c['sku_code']} {c['sku_name']} ({c['status']})")
    if not report['candidates']: lines.append('- 无可靠候选')
    lines+=['','## 复核原因','']+[f'- {r}' for r in report['review_reasons']]
    if not report['review_reasons']: lines.append('- 未触发当前启发式规则；仍需人工验证。')
    lines+=['','自动放行：关闭。不得将候选件数直接用作支付/结算结果。','']
    return '\n'.join(lines)

