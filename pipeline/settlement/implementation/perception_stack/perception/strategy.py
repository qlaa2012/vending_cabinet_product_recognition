"""Evidence-based offline instance/action ledger; labels never enter this module.
All thresholds are initial engineering values, not calibrated probabilities.
"""
from collections import Counter, defaultdict
from .difficulty import build_difficulty
from . import action_evidence
from .settlement import scoring_config, score_identity, score_action, assess_settlement
import math
import numpy as np

DEFAULTS = {
    'session_complete': False, 'perception_condition': 'actual_roi',
    'link_max_gap_s': 1.5, 'link_min_cosine': 0.85,
    'link_distance_diagonal': 0.18, 'link_speed_diagonal_s': 0.45,
    'link_max_area_ratio': 3.0, 'link_max_cost': 0.45, 'link_margin': 0.08,
    'hand_max_gap_s': 0.18, 'hand_min_duration_s': 0.10, 'hand_min_samples': 3,
    'hand_max_box_gap_scale': 0.45, 'hand_motion_window_s': 0.2, 'hand_min_motion_cosine': 0.6,
    'hand_max_relative_displacement_error': 0.65, 'hand_min_confidence': 0.35,
    'hand_min_motion_diagonal': 0.01, 'hand_competition_margin': 0.08,
    'event_max_gap_s': 0.25, 'region_min_samples': 2, 'region_min_duration_s': 0.04,
    'hand_event_window_s': 0.6, 'sku_vote_interval_s': 0.2,
    'sku_min_votes': 2, 'sku_min_support': 0.75, 'sku_min_coverage': 0.5,
    'difficult_sku_min_votes': 4, 'difficult_sku_min_coverage': 0.7,
    'shape_min_support': 0.65, 'difficult_shape_fraction': 0.3,
    'difficult_shapes': ['Pouch', 'Flat_Pack'],
    'return_dwell_s': 0.35, 'return_hand_clearance_s': 0.15, 'return_stationary_diagonal': 0.015,
    'significant_min_samples': 3, 'significant_min_duration_s': 0.12,
    'untracked_bin_s': 0.25, 'untracked_min_samples': 2, 'max_candidate_items': 8,
    'settlement_score_threshold': 0.68,
    'settlement_score_weights': {'session_integrity': 0.20, 'transaction_attribution': 0.30,
        'sku_identity': 0.35, 'instance_quantity': 0.15},
}

def center(b): return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2],dtype=float)
def area(b): return max(1.,(b[2]-b[0])*(b[3]-b[1]))
def box_gap(a,b):
    return math.hypot(max(0.,a[0]-b[2],b[0]-a[2]),max(0.,a[1]-b[3],b[1]-a[3]))
def unit(v):
    if v is None:return None
    v=np.asarray(v,dtype=float);n=np.linalg.norm(v)
    return v/n if np.isfinite(v).all() and n>1e-8 else None
def ref(r): return {k:r[k] for k in ('frame_index','timestamp_s','detection_index','crop') if k in r}
def clean(r,high):
    return (float(r.get('detector_confidence',0))>=high and not r.get('association_ambiguous',False)
        and not r.get('near_region_boundary',False))


def tracklets(frames,features,high):
    grouped=defaultdict(list);untracked=[]
    for f in frames:
        for o in f.get('observations',[]):
            if o.get('class')!='product':continue
            r=dict(o,frame_index=f['frame_index'],timestamp_s=f['timestamp_s'])
            r['_feature']=features.get(f"{f['frame_index']}:{o['detection_index']}")
            if o.get('track_id') is None:untracked.append(r)
            else:grouped[o['track_id']].append(r)
    result=[]
    for tid,rows in sorted(grouped.items()):
        rows.sort(key=lambda r:(r['timestamp_s'],r['detection_index']))
        vectors=[unit(r['_feature']) for r in rows if clean(r,high)]
        vectors=[v for v in vectors if v is not None]
        result.append({'track_id':tid,'rows':rows,
            'feature':unit(np.mean(vectors,axis=0)) if vectors else None,
            'shapes':Counter(r.get('detector_shape') for r in rows if clean(r,high))})
    return result,untracked


def stitch(parts,diagonal,cfg):
    """Bounded mutual-best linking, not a global min-cost flow solver."""
    edges=[]
    for a in parts:
        end=a['rows'][-1]
        for b in parts:
            start=b['rows'][0];dt=start['timestamp_s']-end['timestamp_s']
            if not 0<dt<=cfg['link_max_gap_s'] or a['feature'] is None or b['feature'] is None:continue
            cosine=float(np.clip(np.dot(a['feature'],b['feature']),-1,1))
            if cosine<cfg['link_min_cosine']:continue
            distance=float(np.linalg.norm(center(start['bbox_xyxy'])-center(end['bbox_xyxy']))/diagonal)
            gate=min(cfg['link_distance_diagonal'],0.035+cfg['link_speed_diagonal_s']*dt)
            ratio=max(area(start['bbox_xyxy']),area(end['bbox_xyxy']))/min(area(start['bbox_xyxy']),area(end['bbox_xyxy']))
            if distance>gate or ratio>cfg['link_max_area_ratio']:continue
            # SKU and shape labels are downstream semantic predictions.
            # They must not veto or bias physical tracklet association.
            cost=.55*(1-cosine)/max(1e-6,1-cfg['link_min_cosine'])+.35*distance/max(1e-6,gate)+.1*dt/cfg['link_max_gap_s']
            edges.append({'from_track_id':a['track_id'],'to_track_id':b['track_id'],'gap_seconds':dt,
                'appearance_cosine':cosine,'distance_diagonal':distance,'cost':float(cost),
                'sku_used_for_association':False,'accepted':False})
    for e in edges:
        alternatives=[a['cost'] for a in edges if a is not e and (a['from_track_id']==e['from_track_id'] or a['to_track_id']==e['to_track_id'])]
        margin=min(alternatives)-e['cost'] if alternatives else None
        e['alternative_cost_margin']=margin
        if e['cost']>cfg['link_max_cost']:e['reason']='cost_above_gate'
        elif margin is not None and margin<cfg['link_margin']:e['reason']='alternative_link_ambiguous'
        else:e.update(accepted=True,reason='mutual_unique_geometry_appearance')
    parent={p['track_id']:p['track_id'] for p in parts}
    def root(t):
        while parent[t]!=t:parent[t]=parent[parent[t]];t=parent[t]
        return t
    by_id={p['track_id']:p for p in parts}
    for e in sorted(edges,key=lambda e:e['cost']):
        if not e['accepted']:continue
        left=root(e['from_track_id']);right=root(e['to_track_id'])
        if left==right:continue
        left_parts=[p for tid,p in by_id.items() if root(tid)==left]
        right_parts=[p for tid,p in by_id.items() if root(tid)==right]
        # Transitive stitching cannot collapse simultaneously visible objects.
        overlap=any(max(a['rows'][0]['timestamp_s'],b['rows'][0]['timestamp_s'])<=
                    min(a['rows'][-1]['timestamp_s'],b['rows'][-1]['timestamp_s'])
                    for a in left_parts for b in right_parts)
        if overlap:e.update(accepted=False,reason='simultaneous_instance_conflict')
        else:parent[right]=left
    groups=defaultdict(list)
    for p in parts:groups[root(p['track_id'])].append(p)
    return list(groups.values()),edges


def hand_relations(rows,frame_map,diagonal,cfg,high):
    """Proximity plus co-motion; never claims true contact or anatomical identity."""
    samples=defaultdict(list);episodes=[]
    for r in rows:
        if not clean(r,high):continue
        for h in frame_map[r['frame_index']].get('hands',[]):
            if float(h.get('detector_confidence',0))<cfg['hand_min_confidence']:continue
            d=box_gap(r['bbox_xyxy'],h['bbox_xyxy'])/math.sqrt(area(r['bbox_xyxy']))
            if d<=cfg['hand_max_box_gap_scale']:samples[h['track_id']].append((r,h,d))
    for hid,items in samples.items():
        runs=[];run=[]
        for item in items:
            if run and item[0]['timestamp_s']-run[-1][0]['timestamp_s']>cfg['hand_max_gap_s']:runs.append(run);run=[]
            run.append(item)
        if run:runs.append(run)
        for run in runs:
            duration=run[-1][0]['timestamp_s']-run[0][0]['timestamp_s'];errors=[];cosines=[];relative_errors=[];motion=0.
            for index,(b,hb,_) in enumerate(run):
                # Compare windowed displacement rather than differentiating bbox jitter.
                older=[v for v in run[:index] if b['timestamp_s']-v[0]['timestamp_s']>=cfg['hand_motion_window_s']-1e-9]
                if not older:continue
                a,ha,_=older[-1];dt=b['timestamp_s']-a['timestamp_s']
                dp=center(b['bbox_xyxy'])-center(a['bbox_xyxy']);dh=center(hb['bbox_xyxy'])-center(ha['bbox_xyxy'])
                scale=max(math.sqrt(area(a['bbox_xyxy'])),math.sqrt(area(ha['bbox_xyxy'])))
                errors.append(float(np.linalg.norm(dp-dh)/scale/dt))
                np_,nh_=float(np.linalg.norm(dp)),float(np.linalg.norm(dh))
                if min(np_,nh_)>=0.05*scale:
                    cosines.append(float(np.clip(np.dot(dp,dh)/np_/nh_,-1,1)))
                    relative_errors.append(float(np.linalg.norm(dp-dh)/max(np_,nh_)))
            if run:
                motion=max(float(np.linalg.norm(center(r['bbox_xyxy'])-center(run[0][0]['bbox_xyxy'])))/diagonal for r,_,_ in run)
            error=float(np.median(errors)) if errors else None
            direction=float(np.median(cosines)) if cosines else None
            relative_error=float(np.median(relative_errors)) if relative_errors else None
            # Direction and relative displacement tolerate coherent camera-box scale changes.
            motion_consistent=bool(direction is not None and direction>=cfg['hand_min_motion_cosine']
                and relative_error<=cfg['hand_max_relative_displacement_error'])
            supported=(len(run)>=cfg['hand_min_samples'] and duration>=cfg['hand_min_duration_s'] and
                motion>=cfg['hand_min_motion_diagonal'] and motion_consistent)
            episodes.append({'hand_track_id':hid,'first_timestamp_s':run[0][0]['timestamp_s'],
                'last_timestamp_s':run[-1][0]['timestamp_s'],'samples':len(run),
                'mean_box_gap_scale':float(np.mean([s[2] for s in run])),
                'median_relative_speed_error':error,'median_motion_cosine':direction,
                'median_relative_displacement_error':relative_error,'motion_path_diagonal':motion,
                'relation':'co_motion_supported' if supported else 'proximity_only',
                'identity_scope':'short_hand_track','ambiguous':False,
                'first_ref':ref(run[0][0]),'last_ref':ref(run[-1][0])})
    for a in episodes:
        if a['relation']!='co_motion_supported':continue
        for b in episodes:
            if a is b or a['hand_track_id']==b['hand_track_id'] or b['relation']!='co_motion_supported':continue
            overlap=min(a['last_timestamp_s'],b['last_timestamp_s'])-max(a['first_timestamp_s'],b['first_timestamp_s'])
            if overlap>0 and abs(a['mean_box_gap_scale']-b['mean_box_gap_scale'])<cfg['hand_competition_margin']:a['ambiguous']=True
    return sorted(episodes,key=lambda e:(e['first_timestamp_s'],e['hand_track_id']))


def sku_evidence(rows,high,priors,cfg):
    opportunities=[];last=-math.inf
    for r in rows:
        if r['region']!='outside_cabinet_zone' or not clean(r,high) or r['timestamp_s']-last<cfg['sku_vote_interval_s']-1e-9:continue
        opportunities.append(r);last=r['timestamp_s']
    votes=Counter()
    raw_votes=Counter(r['sku_top1'] for r in opportunities if r.get('sku_top1'))
    for r in opportunities:
        if r.get('sku_top1'): votes[r['sku_top1']]+=r.get('candidate_evidence_weight',1.)
    winner,count=votes.most_common(1)[0] if votes else (None,0)
    support=count/sum(votes.values()) if votes else 0.;coverage=count/max(1,len(opportunities))
    shapes=Counter(r['detector_shape'] for r in opportunities if r.get('detector_shape'))
    dominant,n=shapes.most_common(1)[0] if shapes else (None,0)
    difficult_fraction=sum(c for s,c in shapes.items() if s in cfg['difficult_shapes'])/max(1,sum(shapes.values()))
    prior=priors.get(winner,{}).get('shape_prior') if winner else None
    difficult=difficult_fraction>=cfg['difficult_shape_fraction'] or prior in cfg['difficult_shapes']
    minimum=cfg['difficult_sku_min_votes'] if difficult else cfg['sku_min_votes']
    min_coverage=cfg['difficult_sku_min_coverage'] if difficult else cfg['sku_min_coverage']
    shape_support=n/max(1,sum(shapes.values()))
    shape_conflict=bool(prior and dominant and prior!=dominant)
    shape_uncertain=shape_support<cfg['shape_min_support']
    if shape_conflict or shape_uncertain:
        minimum=max(minimum,cfg['difficult_sku_min_votes'])
        min_coverage=max(min_coverage,cfg['difficult_sku_min_coverage'])
    valid=bool(winner and winner in priors and count>0)
    stable=bool(valid and count>=minimum and support>=cfg['sku_min_support'] and coverage>=min_coverage)
    identity={'sku_code':winner if valid else None,'leading_sku':winner,'vote_counts':dict(votes),
        'raw_vote_counts':dict(raw_votes),
        'motion_weighting_policy':'soft_evidence_only_no_gate',
        'vote_opportunities':len(opportunities),'winning_votes':count,'accepted_vote_support':support,
        'reliable_coverage':coverage,'values_are_probabilities':False,'dominant_shape':dominant,
        'shape_distribution':dict(shapes),'shape_support':shape_support,
        'shape_prior_conflict':shape_conflict,'shape_uncertain':shape_uncertain,
        'matched_sku_shape':prior,'difficult_packaging':bool(difficult),'difficult_fraction':difficult_fraction,
        'required_votes':minimum,'required_coverage':min_coverage,
        'stable_evidence_thresholds_met':stable,
        'sku_code_semantics':'valid_candidate_not_accepted_bill_identity',
        'vote_refs':[dict(ref(r),sku_code=r.get('sku_top1'),raw_score=r.get('sku_raw_score'),margin=r.get('sku_margin'),evidence_weight=r.get('candidate_evidence_weight',1.)) for r in opportunities]}
    identity['score_evidence']=score_identity(identity,cfg)
    identity['identity_score']=identity['score_evidence']['score']
    return identity


def region_events(rows,high,cfg):
    min_samples=cfg.get('persistence_min_samples',cfg['region_min_samples'])
    min_duration=cfg.get('persistence_min_duration_s',cfg['region_min_duration_s'])
    stable=None;stable_row=None;pending=[];previous=None;events=[]
    for r in rows:
        t=r['timestamp_s']
        if previous is not None and t-previous>cfg['event_max_gap_s']:stable=None;stable_row=None;pending=[]
        if not clean(r,high):pending=[];continue
        previous=t
        zone=r['region']
        if not pending or pending[-1]['region']!=zone:pending=[]
        pending.append(r)
        if stable==zone:stable_row=r
        if len(pending)<min_samples or t-pending[0]['timestamp_s']<min_duration-1e-9:continue
        if stable is not None and stable!=zone:
            first=pending[0]
            events.append({'type':'take_candidate' if zone=='outside_cabinet_zone' else 'return_candidate',
                'source':'persistent_product_region_transition','timestamp_s':first['timestamp_s'],
                'event_window_s':[stable_row['timestamp_s'],first['timestamp_s']],
                'confirmed_at_timestamp_s':t,'from_region':stable,'to_region':zone,
                'evidence_refs':[ref(stable_row),ref(first),ref(r)]})
        stable=zone;stable_row=r
    return events


def action_chain(rows,relations,high,cfg,frame_map,diagonal):
    events=region_events(rows,high,cfg);outside=[r for r in rows if r['region']=='outside_cabinet_zone']
    if outside and (not any(e['type']=='take_candidate' for e in events) or outside[0]['timestamp_s']<min(e['timestamp_s'] for e in events if e['type']=='take_candidate')):
        r=outside[0];events.append({'type':'outside_origin_unknown','timestamp_s':r['timestamp_s'],
            'event_window_s':[r['timestamp_s'],r['timestamp_s']],'source':'first_outside_observation','evidence_refs':[ref(r)]})
    for e in events:
        if e['type'] not in ('take_candidate','return_candidate'):continue
        lo,hi=e['event_window_s']
        related=[a for a in relations if a['relation']=='co_motion_supported' and
            a['first_timestamp_s']<=hi+cfg['hand_event_window_s'] and a['last_timestamp_s']>=lo-cfg['hand_event_window_s']]
        e['related_hand_ids']=sorted({a['hand_track_id'] for a in related})
        e['hand_relation_ambiguous']=any(a['ambiguous'] for a in related)
        e['co_motion_supported']=any(not a['ambiguous'] for a in related)
        if e['type']=='take_candidate':
            e['interpretation']='take_supported' if e['co_motion_supported'] else 'take_without_comotion_support'
        else:
            dwell=[];last=e['confirmed_at_timestamp_s'];clear_start=None;clear_duration=0.;clear_rows=[];withdrawal=False
            for r in rows:
                if r['timestamp_s']<e['confirmed_at_timestamp_s']:continue
                if r['timestamp_s']-last>cfg['event_max_gap_s'] or r['region']!='cabinet_zone' or not clean(r,high):break
                dwell.append(r);last=r['timestamp_s']
                nearby=[h for h in frame_map[r['frame_index']].get('hands',[]) if box_gap(r['bbox_xyxy'],h['bbox_xyxy'])<=cfg['hand_max_box_gap_scale']*math.sqrt(area(r['bbox_xyxy']))]
                # An absent hand detector output is not observed clearance.
                if not nearby and frame_map[r['frame_index']].get('hands'):
                    if clear_start is None:clear_start=last
                    clear_duration=last-clear_start;clear_rows.append(r)
                else:clear_start=None;clear_duration=0.;clear_rows=[]
                for h in frame_map[r['frame_index']].get('hands',[]):
                    if h['track_id'] in e['related_hand_ids'] and h.get('zone') in ('Z_trans','Z_out') and box_gap(r['bbox_xyxy'],h['bbox_xyxy'])>cfg['hand_max_box_gap_scale']*math.sqrt(area(r['bbox_xyxy'])):
                        withdrawal=True
            duration=dwell[-1]['timestamp_s']-e['confirmed_at_timestamp_s'] if dwell else 0.
            spread=max((float(np.linalg.norm(center(r['bbox_xyxy'])-center(clear_rows[0]['bbox_xyxy'])))/diagonal for r in clear_rows),default=math.inf)
            e['cabinet_visible_dwell_s']=duration;e['hand_clearance_s']=clear_duration
            e['observed_hand_withdrawal']=withdrawal;e['stationary_clearance_supported']=spread<=cfg['return_stationary_diagonal']
            components={'dwell':min(1.,duration/max(1e-9,cfg['return_dwell_s'])),
                'hand_clearance':min(1.,clear_duration/max(1e-9,cfg['return_hand_clearance_s'])),
                'withdrawal':float(withdrawal),'stationarity':float(e['stationary_clearance_supported'])}
            scoring=scoring_config(cfg);weights=scoring['return_score_weights']
            e['return_score_components']=components
            e['return_evidence_score']=sum(components[k]*weights[k] for k in components)/sum(weights.values())
            e['interpretation']='return_supported' if e['return_evidence_score']>=scoring['return_score_threshold'] else 'return_unresolved' 
    for a,b in zip(rows,rows[1:]):
        if b['timestamp_s']-a['timestamp_s']>cfg['event_max_gap_s']:
            events.append({'type':'observation_gap','timestamp_s':a['timestamp_s'],
                'event_window_s':[a['timestamp_s'],b['timestamp_s']],'source':'actual_observation_gap','evidence_refs':[ref(a),ref(b)]})
    reliable=[r for r in rows if clean(r,high)]
    for a,b in zip(reliable,reliable[1:]):
        if b['timestamp_s']-a['timestamp_s']>cfg['event_max_gap_s']:
            events.append({'type':'unreliable_observation_gap','timestamp_s':a['timestamp_s'],
                'event_window_s':[a['timestamp_s'],b['timestamp_s']],'source':'clean_evidence_gap','evidence_refs':[ref(a),ref(b)]})
    r=rows[-1];events.append({'type':'last_observed','timestamp_s':r['timestamp_s'],
        'event_window_s':[r['timestamp_s'],r['timestamp_s']],'region':r['region'],
        'source':'observation_only_not_return_or_checkout','evidence_refs':[ref(r)]})
    return sorted(events,key=lambda e:(e['timestamp_s'],e['type']))


def hand_phases(frames,cfg):
    groups=defaultdict(list);phases=[];raw_events=[]
    for frame in frames:
        for hand in frame.get('hands',[]):
            groups[hand['track_id']].append(dict(hand,frame_index=frame['frame_index'],timestamp_s=frame['timestamp_s']))
        for event in frame.get('hand_events',[]):
            raw_events.append(dict(event,source='derived_hand_region_change',is_grasp_truth=False))
    for hid,rows in groups.items():
        run=[]
        for row in rows:
            if run and (row['zone']!=run[-1]['zone'] or row['timestamp_s']-run[-1]['timestamp_s']>cfg['hand_max_gap_s']):
                phases.append(_hand_phase(hid,run));run=[]
            run.append(row)
        if run:phases.append(_hand_phase(hid,run))
    return sorted(phases,key=lambda p:(p['event_window_s'][0],p['hand_track_id'])),raw_events


def _hand_phase(hid,run):
    return {'hand_track_id':hid,'zone':run[0]['zone'],
        'phase':{'Z_shelf':'hand_in_cabinet','Z_trans':'hand_near_boundary','Z_out':'hand_outside'}.get(run[0]['zone'],'unknown'),
        'event_window_s':[run[0]['timestamp_s'],run[-1]['timestamp_s']],
        'source':'observed_hand_zone_run','samples':len(run),'identity_scope':'short_hand_track',
        'first_frame_index':run[0]['frame_index'],'last_frame_index':run[-1]['frame_index']}


def build_strategy(frames,tracks,priors,config,features=None,metadata=None,identity_resolver=None):
    cfg={**DEFAULTS,**action_evidence.DEFAULTS,**config.get('strategy',{})};features=features or {};metadata=metadata or {}
    action_evidence.validate_config(cfg)
    scoring=scoring_config(cfg)
    if not frames:raise ValueError('Strategy needs source observations, including empty frames')
    if not isinstance(cfg['session_complete'],bool):raise ValueError('session_complete must be a boolean')
    if cfg['perception_condition'] not in ('actual_roi','oracle_roi'):raise ValueError('Unknown perception condition')
    for name in ['link_max_gap_s','link_distance_diagonal','hand_max_gap_s','hand_motion_window_s','event_max_gap_s','sku_vote_interval_s','untracked_bin_s']:
        if not math.isfinite(float(cfg[name])) or float(cfg[name])<=0:raise ValueError(f'{name} must be finite and positive')
    previous=-math.inf;seen_frames=set()
    for frame in frames:
        if not math.isfinite(frame['timestamp_s']) or frame['timestamp_s']<=previous:raise ValueError('Strategy requires increasing source timestamps')
        if frame['frame_index'] in seen_frames:raise ValueError('Duplicate frame ID')
        previous=frame['timestamp_s'];seen_frames.add(frame['frame_index'])
        for o in frame.get('observations',[]):
            if abs(o.get('roi_capture_timestamp_s',frame['timestamp_s'])-frame['timestamp_s'])>1e-6:raise ValueError('ROI capture timestamp differs from source frame')
    high=config['tracking']['high_confidence'];diagonal=math.hypot(*frames[0]['image_size'])
    frame_map={f['frame_index']:f for f in frames};track_map={t['track_id']:t for t in tracks}
    parts,untracked=tracklets(frames,features,high)
    untracked,recoveries=action_evidence.recover_predecessors(parts,untracked,frame_map,diagonal,high,
        config['tracking'].get('low_confidence',.15),cfg)
    groups,edges=stitch(parts,diagonal,cfg)
    phases,hand_events=hand_phases(frames,cfg)
    instances=[];reasons=set();mapping={}
    for number,group in enumerate(sorted(groups,key=lambda g:min(p['rows'][0]['timestamp_s'] for p in g)),1):
        iid=f'P{number:04d}';tids=sorted(p['track_id'] for p in group);mapping.update({tid:iid for tid in tids})
        rows=sorted([r for p in group for r in p['rows']],key=lambda r:(r['timestamp_s'],r['detection_index']))
        outside=[r for r in rows if r['region']=='outside_cabinet_zone']
        min_samples=cfg.get('persistence_min_samples',cfg['significant_min_samples']);min_duration=cfg.get('persistence_min_duration_s',cfg['significant_min_duration_s'])
        significant=bool(outside and len(outside)>=min_samples and outside[-1]['timestamp_s']-outside[0]['timestamp_s']>=min_duration)
        relations=hand_relations(rows,frame_map,diagonal,cfg,high)
        identity_rows=rows
        pooled=identity_resolver.resolve(rows) if identity_resolver is not None else None
        if pooled is not None:
            # Reuse the existing four-dimensional score with actual independent
            # anchor evidence. Never turn propagated labels into extra votes.
            identity_rows=[dict(a,region='outside_cabinet_zone',detector_shape=None,
                sku_top1=a['sku_code'],sku_raw_score=a['raw_score'],sku_margin=a['margin'],
                candidate_evidence_weight=a['evidence_weight']) for a in pooled['anchors']]
        identity=sku_evidence(identity_rows,high,priors,cfg)
        if pooled is not None:
            identity['raw_frame_identity']=sku_evidence(rows,high,priors,cfg)
            winner=pooled['candidate_sku']; votes=pooled['evidence_vote_counts']
            count=votes.get(winner,0.) if winner else 0.
            shapes=Counter(r.get('detector_shape') for r in rows if clean(r,high) and r['region']=='outside_cabinet_zone')
            dominant,n=shapes.most_common(1)[0] if shapes else (None,0)
            prior=priors.get(winner,{}).get('shape_prior') if winner else None
            difficult=sum(v for k,v in shapes.items() if k in cfg['difficult_shapes'])/max(1,sum(shapes.values()))
            identity.update(sku_code=winner,leading_sku=winner,vote_counts=votes,
                raw_vote_counts=dict(Counter(a['raw_sku'] for a in pooled['anchors'])),
                winning_votes=count,accepted_vote_support=count/max(1e-8,sum(votes.values())),
                reliable_coverage=count/max(1,pooled['opportunity_bins']),
                vote_opportunities=pooled['opportunity_bins'],dominant_shape=dominant,
                shape_distribution=dict(shapes),shape_support=n/max(1,sum(shapes.values())),
                matched_sku_shape=prior,shape_prior_conflict=bool(prior and dominant and prior!=dominant),
                shape_uncertain=n/max(1,sum(shapes.values()))<cfg['shape_min_support'],
                difficult_fraction=difficult,difficult_packaging=bool(difficult>=cfg['difficult_shape_fraction'] or prior in cfg['difficult_shapes']),
                fragment_match=pooled,sku_code_semantics='instance_candidate_not_ground_truth',
                identity_source='instance_first_full_gallery_pooling',vote_refs=pooled['anchors'])
            identity['required_votes']=cfg['difficult_sku_min_votes'] if identity['difficult_packaging'] or identity['shape_prior_conflict'] or identity['shape_uncertain'] else cfg['sku_min_votes']
            identity['required_coverage']=cfg['difficult_sku_min_coverage'] if identity['difficult_packaging'] or identity['shape_prior_conflict'] or identity['shape_uncertain'] else cfg['sku_min_coverage']
            identity['stable_evidence_thresholds_met']=bool(winner and count>=identity['required_votes'] and identity['accepted_vote_support']>=cfg['sku_min_support'] and identity['reliable_coverage']>=identity['required_coverage'])
            identity['score_evidence']=score_identity(identity,cfg)
            identity['identity_score']=identity['score_evidence']['score']
            identity['legacy_anchor_top1_thresholds_met']=identity['stable_evidence_thresholds_met']
            identity['stable_evidence_thresholds_met']=bool(winner and identity['identity_score']>=scoring_config(cfg)['dimension_thresholds']['sku_identity'])
        events=action_chain(rows,relations,high,cfg,frame_map,diagonal)
        for event in events:
            if event['type'] not in ('take_candidate','return_candidate'):continue
            lo,hi=event['event_window_s'];expected='exit_cabinet' if event['type']=='take_candidate' else 'enter_cabinet'
            event['supporting_hand_events']=[e for e in hand_events if e['type']==expected
                and e['track_id'] in {r['hand_track_id'] for r in relations}
                and lo-cfg['hand_event_window_s']<=e['timestamp_s']<=hi+cfg['hand_event_window_s']]
            event['hand_event_required']=False
        events,role=action_evidence.augment(rows,relations,events,identity,frame_map,diagonal,high,cfg)
        transitions=[e for e in events if e['type'] in ('take_candidate','return_candidate')]
        takes=[e for e in transitions if e['type']=='take_candidate'];returns=[e for e in transitions if e['type']=='return_candidate']
        risks=set();warnings=set();inherited={r for tid in tids for r in track_map.get(tid,{}).get('review_reasons',[])}
        if any(e['accepted'] and e['from_track_id'] in tids for e in edges):warnings.add('offline_tracklet_stitch_used')
        if significant:
            association_warnings=inherited & {'ambiguous_association','overlapping_products'}
            if any(e['reason']=='alternative_link_ambiguous' and (e['from_track_id'] in tids or e['to_track_id'] in tids) for e in edges):association_warnings.add('ambiguous_tracklet_link')
            if cfg.get('association_uncertainty_blocks',True):risks.update(association_warnings)
            else:warnings.update(association_warnings)
            if not identity['sku_code']:risks.add('no_valid_sku_candidate')
            if identity['shape_uncertain']:warnings.add('unstable_detector_shape_stricter_evidence')
            if identity['shape_prior_conflict']:warnings.add('detector_sku_shape_conflict_stricter_evidence')
            if identity['dominant_shape']=='Irregular' or identity['matched_sku_shape']=='Irregular':warnings.add('irregular_shape_prior_unvalidated')
            if identity['difficult_packaging']:warnings.add('difficult_packaging_stricter_evidence')
            if (not takes and not role) or any(e['type']=='outside_origin_unknown' for e in events):risks.add('outside_origin_unknown')
            if role:warnings.add(role['type'])
            if any(e['type']=='outside_prefix_explained' for e in events):warnings.add('outside_prefix_explained')
            if any(e.get('observed_product_crossing') is False for e in takes):warnings.add('inferred_take_from_hand_episode')
            if takes and not all(e['co_motion_supported'] for e in takes):warnings.add('take_missing_comotion_support')
            if any(e['hand_relation_ambiguous'] for e in transitions):warnings.add('ambiguous_hand_relation')
            if any(e['interpretation']=='return_unresolved' for e in returns):risks.add('unresolved_return')
            if any(e['type'] in ('observation_gap','unreliable_observation_gap') for e in events):risks.add('gap_may_hide_action')
        action=score_action(events,outside,cfg)
        disposition='cabinet_only' if not outside else 'unresolved'
        if significant:disposition=action['hypothesis']
        quantity=1 if disposition=='taken_candidate' else (0 if disposition in ('returned_candidate','initial_outside_candidate','weak_object_fragment') else None)
        if outside and not significant:
            disposition='brief_unresolved_observation';warnings.add('below_significance_threshold')
            if any(clean(r,high) for r in outside):
                if cfg.get('brief_outside_blocks', True):
                    risks.add('brief_high_confidence_outside_product');reasons.add('brief_high_confidence_outside_product')
                else:
                    warnings.add('brief_high_confidence_outside_product')
        if significant:reasons.update(risks)
        instances.append({'instance_id':iid,'track_ids':tids,'significant_outside_evidence':significant,
            'first_timestamp_s':rows[0]['timestamp_s'],'last_timestamp_s':rows[-1]['timestamp_s'],
            'observation_count':len(rows),'outside_observation_count':len(outside),'identity':identity,
             'hand_relations':relations,'action_chain':events,'disposition':disposition,'candidate_quantity':quantity,
            'transaction_role':role,'action_evidence':action,'quantity_uncertainty':{
                'ambiguous_fraction':sum(bool(r.get('association_ambiguous')) for r in outside)/max(1,len(outside)),
                'ambiguous_link':'ambiguous_tracklet_link' in (risks|warnings)},
            'review_reasons':sorted(risks),'warnings':sorted(warnings),'observation_refs':[ref(r) for r in rows]})
    clusters=defaultdict(list)
    brief_rows=[r for part in parts for r in part['rows'] if
        any(part['track_id'] in i['track_ids'] and i['disposition']=='brief_unresolved_observation' for i in instances)]
    for r in untracked+brief_rows:
        if r['region']=='outside_cabinet_zone':clusters[int(r['timestamp_s']/cfg['untracked_bin_s'])].append(r)
    unresolved=[]
    for b,rs in sorted(clusters.items()):
        reliable={r['frame_index'] for r in rs if clean(r,high)}
        unresolved.append({'time_bin':b,'event_window_s':[min(r['timestamp_s'] for r in rs),max(r['timestamp_s'] for r in rs)],
            'observations':len(rs),'reliable_frame_count':len(reliable),'evidence_refs':[ref(r) for r in rs],
            'significant':len({r['frame_index'] for r in rs})>=cfg['untracked_min_samples']})
    if any(r['significant'] for r in unresolved):reasons.add('repeated_untracked_outside_products')
    significant=[i for i in instances if i['significant_outside_evidence']];counts=Counter()
    for i in instances:
        if i['disposition']=='taken_candidate' and i['identity']['sku_code'] is not None:counts[i['identity']['sku_code']]+=1
    # Two disjoint take chains with the same SKU might be one item seen twice.
    # Require simultaneous distinct observations before interpreting them as two units.
    multiplicity=[]
    candidates=[i for i in instances if i['disposition']=='taken_candidate' and i['identity']['sku_code'] is not None]
    observations={(f['frame_index'],o['detection_index']):o for f in frames for o in f.get('observations',[])}
    for index,a in enumerate(candidates):
        for b in candidates[index+1:]:
            if a['identity']['sku_code']!=b['identity']['sku_code']:continue
            ar={r['frame_index']:r for r in a['observation_refs']}
            br={r['frame_index']:r for r in b['observation_refs']}
            evidence=[]
            for frame_id in sorted(set(ar)&set(br)):
                oa=observations[(frame_id,ar[frame_id]['detection_index'])]
                ob=observations[(frame_id,br[frame_id]['detection_index'])]
                if not clean(oa,high) or not clean(ob,high):continue
                aa,bb=oa['bbox_xyxy'],ob['bbox_xyxy']
                intersection=max(0.,min(aa[2],bb[2])-max(aa[0],bb[0]))*max(0.,min(aa[3],bb[3])-max(aa[1],bb[1]))
                overlap=intersection/max(1.,area(aa)+area(bb)-intersection)
                if overlap<0.6:evidence.append({'a':ar[frame_id],'b':br[frame_id]})
            distinct=len(evidence)>=cfg.get('persistence_min_samples',cfg['region_min_samples'])
            multiplicity.append({'instance_ids':[a['instance_id'],b['instance_id']],
                'sku_code':a['identity']['sku_code'],'distinct_simultaneous_evidence':distinct,
                'evidence_refs':evidence[:8]})
            if not distinct:reasons.add('same_sku_quantity_not_independently_observed')
    if not significant:reasons.add('no_resolved_product_evidence')
    if sum(counts.values())>cfg['max_candidate_items']:reasons.add('candidate_count_above_v1_scope')
    if not cfg['session_complete']:reasons.add('session_completeness_not_asserted')
    if metadata.get('decode_warning') or metadata.get('reported_frame_count_matches') is False:reasons.add('incomplete_video_decode')
    if metadata.get('timestamp_fallback_frames'):reasons.add('source_timestamp_fallback')
    if int(metadata.get('frame_step',1))>1:reasons.add('sparse_replay_not_release_evidence')
    if not features:reasons.add('appearance_features_unavailable')
    if cfg['perception_condition']!='actual_roi':reasons.add('oracle_diagnostic_only')
    unresolved_ids=[i['instance_id'] for i in significant if i['disposition']=='unresolved']
    unexplained_unresolved=[i for i in significant if i['disposition']=='unresolved' and not i['review_reasons']]
    if unexplained_unresolved:reasons.add('unresolved_significant_instances')
    evidence_reasons=sorted(reasons)
    assessment=assess_settlement(instances,multiplicity,unresolved,reasons,frames,metadata,cfg,bool(features))
    reasons={name+'_below_threshold' for name in assessment['failed_dimensions']}
    if not assessment['score_threshold_passed']:reasons.add('aggregate_settlement_score_below_threshold')
    would_settle=assessment['would_auto_settle']
    for item in instances:
        item['evidence_reason_codes']=sorted(set(item['review_reasons'])|set(item['warnings']))
        item['review_reasons']=[]
        item['warnings']=item['evidence_reason_codes']
    resolved_counts=Counter()
    for item in instances:
        if (item['disposition']=='taken_candidate' and item['identity']['sku_code'] and
            item['action_evidence']['score']>=scoring['dimension_thresholds']['transaction_attribution'] and
            not item['action_evidence']['hard_reasons'] and
            item['identity']['identity_score']>=scoring['dimension_thresholds']['sku_identity']):
            resolved_counts[item['identity']['sku_code']]+=1
    report = {'schema_version':'instance-action-strategy-2.2-instance-first','mode':'shadow','ground_truth_used':False,
        'perception_condition':cfg['perception_condition'],'session_complete_asserted':bool(cfg['session_complete']),
        'source_video':metadata.get('video'),'roi_reference_root':metadata.get('roi_reference_root'),
        'source_asset_sha256':metadata.get('asset_sha256',{}),
        'hand_event_provenance':metadata.get('hand_events_in_replay','live_hand_observations'),
        'instance_count_is_physical_truth':False,'automatic_release_enabled':False,'final_settlement':None,
        'manual_review_required':True,'would_auto_settle':would_settle,
        'shadow_action':'propose_settlement' if would_settle else 'manual_review',
        'settlement_proposal':[{'sku_code':s,'count':n} for s,n in sorted(counts.items())] if would_settle else None,
         'resolved_candidate_counts':dict(resolved_counts),'unresolved_instance_ids':unresolved_ids,'review_reasons':sorted(reasons),
        'candidate_bill':[{'sku_code':s,'count':n} for s,n in sorted(counts.items())],
        'candidate_bill_is_accepted':would_settle,'evidence_reason_codes':evidence_reasons,
        'settlement_assessment':assessment,
        'instances':instances,'track_to_instance':mapping,'tracklet_links':edges,
        'untracked_outside_observations':unresolved,'hand_phases':phases,'hand_events':hand_events,
        'same_sku_multiplicity_checks':multiplicity,
        'deferred_predecessor_recoveries':recoveries,
        'action_evidence_revision':bool(cfg['action_evidence_revision']),'parameters':cfg,
        'limitations':['Shadow evidence is not calibrated settlement confidence.',
            'Completely undetected products cannot be ruled out by these records.',
            '2D cabinet projection does not establish depth.',
            'Track stitching is bounded mutual-best, not global network flow.']}
    report['difficulty_diagnostics']=build_difficulty(report)
    return report


def render_actions(report):
    lines=['# Instance and action evidence V2', '',
        'Shadow evaluation only. No production settlement is executed.',
        f"Shadow action: {report['shadow_action']}",
        f"Resolved subset only (NOT a complete bill): {report['resolved_candidate_counts']}", '']
    assessment=report['settlement_assessment']
    lines.extend(['## Four information dimensions','',
        f"Weighted score: {assessment['weighted_score']:.4f} / {assessment['threshold']:.4f}",''])
    for name,value in assessment['dimensions'].items():
        lines.append(f"- {name}: {value['score']:.4f} / {value['threshold']:.4f}; {value['status']}; hard={value['hard_reasons']}")
    lines.append('')
    for item in report['instances']:
        identity=item['identity']
        lines.extend([f"## {item['instance_id']} / tracks={item['track_ids']}",
            f"SKU={identity['sku_code'] or 'unknown'}; shape={identity['dominant_shape']}; status={item['disposition']}",
            f"Identity score={identity['identity_score']:.4f}; action score={item['action_evidence']['score']:.4f}; evidence={item['evidence_reason_codes']}",''])
        for e in item['action_chain']:
            lo,hi=e['event_window_s']
            lines.append(f"- [{lo:.3f}-{hi:.3f}s] {e['type']} / {e.get('interpretation',e['source'])}")
        lines.append('')
    lines.extend(['## Difficulty diagnostics','',
        'No triggered gate does not guarantee correct settlement. Full evidence is in difficulty.json.',''])
    for incident in report['difficulty_diagnostics']['incidents']:
        lines.append(f"- {incident['severity']} / {incident['category']} / {incident['reason']}; instances={incident['instance_ids']}; source_window={incident['event_window_s']}")
    lines.extend(['','## Whole-order blocking reasons','']+[f'- {r}' for r in report['review_reasons']])
    return chr(10).join(lines)+chr(10)
