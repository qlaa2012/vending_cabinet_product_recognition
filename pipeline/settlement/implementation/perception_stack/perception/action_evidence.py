"""Observable action alternatives for exploratory four-dimension settlement.
No order labels, SKU names, training annotations or video IDs enter these rules.
Raw observations stay immutable. Inferred events retain original source references.
"""
from collections import defaultdict
import math
import numpy as np

DEFAULTS={
    'action_evidence_revision':True, 'action_deferred_prefix':True,
    'action_hand_inference':True,'action_context_roles':True,'action_stage_gap':True,
    'action_reconnected_gap_weight':.25,'action_reconnected_gap_max_s':.6,
    'action_reconnected_gap_min_cosine':.65, 'deferred_predecessor_s':.25,
    'deferred_predecessor_distance':.055,'deferred_predecessor_margin':.08,
    'deferred_predecessor_min_cosine':.55,'inferred_take_window_s':.6,
    'initial_state_window_s':1.0,'action_safe_gap_weight':.2,
    'fragment_max_duration_s':1.0,'fragment_max_samples':6,
}


def validate_config(cfg):
    for name in ('action_evidence_revision','action_deferred_prefix','action_hand_inference',
                 'action_context_roles','action_stage_gap'):
        if not isinstance(cfg[name],bool):raise ValueError(f'{name} must be boolean')
    for name in ('deferred_predecessor_s','deferred_predecessor_distance','inferred_take_window_s',
                 'initial_state_window_s','fragment_max_duration_s','action_reconnected_gap_max_s'):
        if not math.isfinite(float(cfg[name])) or float(cfg[name])<=0:raise ValueError(f'{name} must be finite and positive')
    for name in ('deferred_predecessor_margin','deferred_predecessor_min_cosine','action_safe_gap_weight',
                 'action_reconnected_gap_weight','action_reconnected_gap_min_cosine'):
        if not math.isfinite(float(cfg[name])) or not 0<=float(cfg[name])<=1:raise ValueError(f'{name} must be in [0,1]')
    if isinstance(cfg['fragment_max_samples'],bool) or int(cfg['fragment_max_samples'])!=cfg['fragment_max_samples'] or cfg['fragment_max_samples']<1:
        raise ValueError('fragment_max_samples must be a positive integer')

def center(r):
    b=r['bbox_xyxy'];return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2],dtype=float)
def area(r):
    b=r['bbox_xyxy'];return max(1.,(b[2]-b[0])*(b[3]-b[1]))
def gap(a,b):
    a=a['bbox_xyxy'];b=b['bbox_xyxy']
    return math.hypot(max(0.,a[0]-b[2],b[0]-a[2]),max(0.,a[1]-b[3],b[1]-a[3]))
def ref(r):return {k:r[k] for k in ('frame_index','timestamp_s','detection_index','crop') if k in r}
def reliable(r,high):
    return float(r.get('detector_confidence',0))>=high and not r.get('association_ambiguous',False) and not r.get('near_region_boundary',False)
def hand_ref(h):return {k:h[k] for k in ('frame_index','timestamp_s','track_id','bbox_xyxy','zone','detector_confidence') if k in h}
def near_hands(r,frame_map,cfg):
    return {h['track_id'] for h in frame_map[r['frame_index']].get('hands',[])
        if h.get('detector_confidence',0)>=cfg['hand_min_confidence'] and gap(r,h)<=cfg['hand_max_box_gap_scale']*math.sqrt(area(r))}

def recover_predecessors(parts,untracked,frame_map,diagonal,high,low,cfg):
    """Offline confirmation of short weak prefixes. Never creates tracks or SKU votes."""
    if not cfg['action_evidence_revision'] or not cfg['action_deferred_prefix']:return untracked,[]
    edges=[]
    for part in parts:
        anchors=[r for r in part['rows'][:4] if reliable(r,high)]
        if not anchors:continue
        anchor=anchors[0];first=part['rows'][0]['timestamp_s']
        if anchor['timestamp_s']-first>cfg['deferred_predecessor_s']:continue
        ah=near_hands(anchor,frame_map,cfg)
        for r in untracked:
            dt=anchor['timestamp_s']-r['timestamp_s']
            if not 0<dt<=cfg['deferred_predecessor_s'] or r['timestamp_s']>=first:continue
            if not low<=r.get('detector_confidence',0)<high or r.get('association_ambiguous'):continue
            # A cabinet weak prefix is evidence, not a new independent sale.
            if r['region']!='cabinet_zone':continue
            common=ah&near_hands(r,frame_map,cfg)
            if not common:continue
            dist=float(np.linalg.norm(center(r)-center(anchor)))/diagonal
            ratio=max(area(r),area(anchor))/min(area(r),area(anchor))
            if dist>cfg['deferred_predecessor_distance'] or ratio>4:continue
            cosine=None
            va=r.get('_feature');vb=anchor.get('_feature')
            if va is not None and vb is not None:
                cosine=float(np.dot(va,vb)/max(1e-9,np.linalg.norm(va)*np.linalg.norm(vb)))
                if cosine<cfg['deferred_predecessor_min_cosine']:continue
            cost=.55*dist/cfg['deferred_predecessor_distance']+.2*dt/cfg['deferred_predecessor_s']+.1*math.log(ratio)/math.log(4)+(.15*(1-cosine) if cosine is not None else .075)
            edges.append(dict(track_id=part['track_id'],row=r,anchor=anchor,cost=cost,common_hands=sorted(common),appearance_cosine=cosine))
    accepted=[];used=set();byid={p['track_id']:p for p in parts}
    for e in sorted(edges,key=lambda e:e['cost']):
        r=e['row'];key=(r['frame_index'],r['detection_index'])
        alternatives=[x['cost'] for x in edges if x is not e and ((x['row']['frame_index'],x['row']['detection_index'])==key or (x['track_id']==e['track_id'] and x['row']['frame_index']==r['frame_index']))]
        margin=min(alternatives)-e['cost'] if alternatives else None
        if key in used or (margin is not None and margin<cfg['deferred_predecessor_margin']):continue
        confirmation=dict(source='later_high_confidence_unique_hand_geometry',confirmed_at=ref(e['anchor']),
            original_track_id=None,track_id=e['track_id'],cost=e['cost'],alternative_cost_margin=margin,
            common_hand_ids=e['common_hands'],appearance_cosine=e['appearance_cosine'],used_for_sku_vote=False)
        row=dict(r,_deferred_confirmation=confirmation)
        byid[e['track_id']]['rows'].append(row);used.add(key)
        accepted.append(dict(evidence_ref=ref(r),**confirmation))
    for part in parts:part['rows'].sort(key=lambda r:(r['timestamp_s'],r['detection_index']))
    return [r for r in untracked if (r['frame_index'],r['detection_index']) not in used],accepted

def hand_history(frame_map,cfg):
    histories=defaultdict(list);events=[]
    for f in frame_map.values():
        for h in f.get('hands',[]):
            if h.get('detector_confidence',0)>=cfg['hand_min_confidence']:
                histories[h['track_id']].append(dict(h,frame_index=f['frame_index'],timestamp_s=f['timestamp_s']))
        events.extend(f.get('hand_events',[]))
    return histories,events

def alternative_takes(rows,relations,events,frame_map,diagonal,high,cfg):
    """Score one coherent hand episode; correlated cues are a bounded path score."""
    clean_rows=[r for r in rows if reliable(r,high)]
    runs=[];run=[]
    for r in clean_rows:
        if r['region']!='outside_cabinet_zone':
            if run:runs.append(run);run=[]
            continue
        if run and r['timestamp_s']-run[-1]['timestamp_s']>cfg['event_max_gap_s']:
            runs.append(run);run=[]
        run.append(r)
    if run:runs.append(run)
    stable=[v for v in runs if len(v)>=cfg['region_min_samples'] and
        v[-1]['timestamp_s']-v[0]['timestamp_s']>=cfg['region_min_duration_s']-1e-9]
    if not stable:return []
    onset=stable[0][0];t=onset['timestamp_s'];window=cfg['inferred_take_window_s']
    outside=[r for r in clean_rows if r['region']=='outside_cabinet_zone' and r['timestamp_s']>=t]
    # Existing product transitions remain the primary observed evidence.
    if any(e['type']=='take_candidate' and abs(e['timestamp_s']-t)<=window for e in events):return []
    histories,hand_events=hand_history(frame_map,cfg);paths=[]
    for rel in relations:
        if rel['first_timestamp_s']>t+window or rel['last_timestamp_s']<t-window:continue
        hid=rel['hand_track_id'];hist=histories[hid]
        before=[h for h in hist if t-window<=h['timestamp_s']<t-1e-9 and h.get('zone')=='Z_shelf']
        after=[h for h in hist if t-.1<=h['timestamp_s']<=t+window and h.get('zone') in ('Z_trans','Z_out')]
        exits=[e for e in hand_events if e['type']=='exit_cabinet' and e['track_id']==hid and abs(e['timestamp_s']-t)<=window]
        if not before and not exits:continue
        shelf=before[-1] if before else None
        withdrawal=bool(shelf and any(0<h['timestamp_s']-shelf['timestamp_s']<=cfg['hand_max_gap_s']+.2 for h in after))
        if not exits and not withdrawal:continue
        shared=[r for r in rows if r.get('_deferred_confirmation') and hid in r['_deferred_confirmation']['common_hand_ids'] and 0<t-r['timestamp_s']<=cfg['deferred_predecessor_s']]
        comotion=rel['relation']=='co_motion_supported'
        ev=min(exits,key=lambda e:abs(e['timestamp_s']-t)) if exits else None
        persistence=min(1.,len(outside)/max(1,cfg['significant_min_samples']))*min(1.,(outside[-1]['timestamp_s']-t)/max(1e-6,cfg['significant_min_duration_s']))
        cues={'hand_association':.25*(1. if comotion else .45),
            'hand_exit':.25*(1. if ev else .7),'inside_history':.15*float(bool(before)),
            'onset_alignment':.10*max(0.,1-abs((ev['timestamp_s'] if ev else after[0]['timestamp_s'])-t)/max(window,1e-6)),
            'outside_persistence':.15*persistence,'deferred_prefix':.10*float(bool(shared))}
        penalty=.12 if rel.get('ambiguous') else 0.
        strength=max(0.,min(.95,sum(cues.values())-penalty))
        paths.append(dict(type='take_candidate',source='inferred_same_hand_exit_product_emergence',
            timestamp_s=t,event_window_s=[min([t]+[h['timestamp_s'] for h in before]+[e['timestamp_s'] for e in exits]),max([t]+[e['timestamp_s'] for e in exits])],
            confirmed_at_timestamp_s=max(t,rel['last_timestamp_s'],outside[-1]['timestamp_s']),from_region='cabinet_zone',to_region='outside_cabinet_zone',
            evidence_refs=[ref(onset),ref(outside[-1])]+[ref(r) for r in shared],
            supporting_hand_refs=[hand_ref(h) for h in (before[-2:]+after[:2])],
            related_hand_ids=[hid],co_motion_supported=comotion and not rel.get('ambiguous'),
            hand_relation_ambiguous=bool(rel.get('ambiguous')),supporting_hand_events=exits,
            action_path_score=strength,action_path_components=cues,action_path_penalty=penalty,
            interpretation='inferred_take_supported' if strength>=.6 else 'inferred_take_weak',
            observed_product_crossing=False,is_grasp_truth=False,hand_event_required=False))
    if not paths:return []
    best=max(paths,key=lambda e:e['action_path_score'])
    best['alternative_path_scores']=[{'hand_ids':p['related_hand_ids'],'score':p['action_path_score']} for p in paths if p is not best]
    return [best]

def origin_interpretation(rows,events,high,cfg):
    """Resolve only a brief weak prefix; persistent initial outside remains explicit."""
    takes=[e for e in events if e['type']=='take_candidate'];reliable_rows=[r for r in rows if reliable(r,high)]
    if not takes:return
    first=min(takes,key=lambda e:e['timestamp_s']);t=first['timestamp_s']
    for e in events:
        if e['type']!='outside_origin_unknown':continue
        prefix=[r for r in reliable_rows if r['region']=='outside_cabinet_zone' and r['timestamp_s']<t-1e-9]
        near_onset=t-e['timestamp_s']<=cfg['inferred_take_window_s']
        weak_prefix=not prefix or (len(prefix)<cfg['region_min_samples'] and (prefix[-1]['timestamp_s']-prefix[0]['timestamp_s'])<cfg['region_min_duration_s'])
        if near_onset and weak_prefix:
            e.update(type='outside_prefix_explained',resolved_by=first['source'],source_event_timestamp_s=t,
                interpretation='brief_prefix_not_independent_transaction_origin',original_type='outside_origin_unknown')

def annotate_gaps(rows,events,frame_map,diagonal,high,cfg):
    transitions=[e for e in events if e['type'] in ('take_candidate','return_candidate')]
    histories,_=hand_history(frame_map,cfg)
    for e in events:
        if e['type'] not in ('observation_gap','unreliable_observation_gap'):continue
        lo,hi=e['event_window_s'];a=max((r for r in rows if r['timestamp_s']<=lo+1e-8),key=lambda r:r['timestamp_s'],default=None)
        b=min((r for r in rows if r['timestamp_s']>=hi-1e-8),key=lambda r:r['timestamp_s'],default=None)
        preceding=[v for v in transitions if v['timestamp_s']<=lo];last=preceding[-1] if preceding else None
        same_hand_out=[]
        if a and b and last:
            for hid in last.get('related_hand_ids',[]):
                hs=[h for h in histories[hid] if lo-cfg['hand_max_gap_s']<=h['timestamp_s']<=hi+cfg['hand_max_gap_s']]
                before=[h for h in hs if h['timestamp_s']<=lo+.1];after=[h for h in hs if h['timestamp_s']>=hi-.1]
                if before and after and all(h.get('zone') in ('Z_out','Z_trans') for h in hs):same_hand_out.append(hid)
        def far_out(r):
            if not r or r['region']!='outside_cabinet_zone' or r.get('near_region_boundary'):return False
            d=r.get('region_signed_distance_px')
            return d is not None and d<-.04*diagonal
        safe=bool(last and last['type']=='take_candidate' and a and b and a['region']==b['region']=='outside_cabinet_zone' and
            not any(v['timestamp_s']>lo and v['timestamp_s']<=hi for v in transitions) and
            (same_hand_out or (far_out(a) and far_out(b))))
        association=b.get('association',{}) if b else {}
        cosine=association.get('appearance_cosine')
        # Existing short-gap track association provides weaker continuity than
        # observed outside hand history. This is not evidence of depth or SKU.
        reconnected=bool(last and last['type']=='take_candidate' and a and b and
            a['region']==b['region']=='outside_cabinet_zone' and reliable(a,high) and reliable(b,high) and
            a.get('track_id') is not None and a.get('track_id')==b.get('track_id') and
            0<hi-lo<=cfg['action_reconnected_gap_max_s'] and
            not association.get('ambiguous',False) and cosine is not None and
            cosine>=cfg['action_reconnected_gap_min_cosine'] and
            not any(v['timestamp_s']>lo and v['timestamp_s']<=hi for v in transitions))
        kind='post_take_outside_occlusion' if safe else ('post_take_appearance_reconnection' if reconnected else 'may_hide_boundary_or_handoff')
        weight=cfg['action_safe_gap_weight'] if safe else (cfg['action_reconnected_gap_weight'] if reconnected else 1.)
        e.update(gap_action_risk=kind,action_risk_weight=weight,
            supporting_outside_hand_ids=same_hand_out,reconnection_appearance_cosine=cosine if reconnected else None,
            risk_is_inferred=True,remaining_risk='unobserved_return_or_handoff_not_excluded')

def contextual_role(rows,relations,events,identity,high,cfg):
    clean=[r for r in rows if reliable(r,high)];outside=[r for r in clean if r['region']=='outside_cabinet_zone']
    if not outside or any(e['type'] in ('take_candidate','return_candidate') for e in events):return None
    all_out=len(outside)==len(clean);first=outside[0]['timestamp_s'];duration=outside[-1]['timestamp_s']-first
    moving=any(r['relation']=='co_motion_supported' for r in relations)
    if all_out and first<=cfg['initial_state_window_s']:
        return dict(type='initial_outside_candidate',source='observed_initial_outside_state',timestamp_s=first,
            event_window_s=[first,outside[-1]['timestamp_s']],evidence_refs=[ref(outside[0]),ref(outside[-1])],
            interpretation='probable_carry_in_not_current_take',action_path_score=.72,
            role_is_inferred=True,remaining_risk='video_may_begin_after_actual_take')
    if all_out and not identity['sku_code'] and not moving and (duration<=cfg['fragment_max_duration_s'] or len(clean)<=cfg['fragment_max_samples']):
        return dict(type='weak_object_fragment',source='short_unidentified_without_action_or_comotion',timestamp_s=first,
            event_window_s=[first,outside[-1]['timestamp_s']],evidence_refs=[ref(outside[0]),ref(outside[-1])],
            interpretation='probable_nuisance_fragment',action_path_score=.65,
            role_is_inferred=True,remaining_risk='real_unidentified_product_may_have_been_missed')
    return None

def augment(rows,relations,events,identity,frame_map,diagonal,high,cfg):
    if not cfg['action_evidence_revision']:return events,None
    if cfg['action_hand_inference']:events.extend(alternative_takes(rows,relations,events,frame_map,diagonal,high,cfg))
    events.sort(key=lambda e:(e['timestamp_s'],e['type']))
    origin_interpretation(rows,events,high,cfg)
    if cfg['action_stage_gap']:annotate_gaps(rows,events,frame_map,diagonal,high,cfg)
    role=contextual_role(rows,relations,events,identity,high,cfg) if cfg['action_context_roles'] else None
    if role:
        for e in events:
            if e['type']=='outside_origin_unknown':e.update(type='outside_origin_contextual',original_type='outside_origin_unknown',resolved_by=role['type'])
        events.append(role)
    return sorted(events,key=lambda e:(e['timestamp_s'],e['type'])),role
