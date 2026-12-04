"""Local product instance tracking, independent of classifier probabilities.

Hungarian assignment combines source-time motion, IoU, DINO appearance and
weak hand/SKU consistency. SKU is never an instance ID. Lost tracks expire;
there is no unlimited spatial resurrection or probability-tail rollback.
All thresholds are initial engineering values, not calibrated guarantees.
"""
from collections import Counter
from dataclasses import dataclass, field
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from .motion import MotionFilter
from .visual_motion import TrackActivity


def center(box): return np.asarray([(box[0]+box[2])/2,(box[1]+box[3])/2],dtype=float)
def area(box): return max(1.,float(box[2]-box[0])*float(box[3]-box[1]))
def iou(a,b):
    inter=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    return inter/max(1.,area(a)+area(b)-inter)
def gap(a,b): return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
def unit(a):
    a=np.asarray(a,dtype=np.float32)
    if a.ndim!=1 or not np.isfinite(a).all() or np.linalg.norm(a)<1e-8:
        raise ValueError('Appearance feature must be a finite nonzero vector')
    return a/np.linalg.norm(a)


@dataclass
class ProductTrack:
    track_id:int
    bbox:list
    last_time:float
    last_frame:int
    first_time:float
    motion:object=None
    activity:object=None
    appearance:object=None
    velocity:object=field(default_factory=lambda:np.zeros(2))
    observations:list=field(default_factory=list)
    risks:set=field(default_factory=set)
    votes:Counter=field(default_factory=Counter)
    vote_scores:dict=field(default_factory=dict)
    last_vote_time:float=-1e10
    vote_opportunities:int=0
    stable_region:object=None
    last_stable_region_time:object=None
    pending_region:object=None
    pending_since:float=0.
    pending_first:dict=field(default_factory=dict)
    pending_hits:int=0
    hand_ids:set=field(default_factory=set)
    recent_hand_ids:set=field(default_factory=set)
    events:list=field(default_factory=list)

    def identity(self,cfg):
        if not self.votes: return None,0.,0
        code,count=sorted(self.votes.items(),key=lambda p:(-p[1],p[0]))[0]
        support=count/sum(self.votes.values())
        accepted=count>=cfg['min_sku_votes'] and support>=cfg['min_sku_support']
        return (code if accepted else None),support,count


class InstanceTracker:
    def __init__(self,width,height,cfg,visual_motion_cfg=None):
        self.width,self.height=width,height
        self.diagonal=math.hypot(width,height)
        self.cfg=cfg
        self.visual_motion_cfg=visual_motion_cfg or {"mode":"off"}
        self.pair_details={}
        self.frame_states=[]
        self._last_states=[]
        self.active={}
        self.finished=[]
        self.next_id=1
        self.last_time=-1.
        self.last_frame=-1

    def _cost(self,track,obj,appearance,seconds):
        cfg=self.cfg; dt=seconds-track.last_time
        confidence=float(obj.get('detector_confidence',0.))
        m2,distance,predicted,_=track.motion.innovation(obj['bbox_xyxy'],seconds,confidence)
        gate=self.diagonal*(cfg['position_gate_diagonal']+cfg['max_speed_diagonals_per_second']*min(dt,.4))
        ratio=max(area(track.bbox),area(obj['bbox_xyxy']))/min(area(track.bbox),area(obj['bbox_xyxy']))
        if distance>gate or m2>cfg['motion_gate_squared'] or ratio>cfg['max_area_ratio']: return None
        translated,_=track.motion.bbox(seconds,self.width,self.height)
        similarity=None
        if appearance is not None and track.appearance is not None:
            similarity=float(np.clip(np.dot(track.appearance,appearance),-1,1))
            if similarity<cfg['appearance_min_cosine']: return None
        # Long gaps demand appearance agreement; same SKU is not sufficient.
        if dt>cfg['appearance_required_after_seconds'] and (similarity is None or similarity<cfg['reid_min_cosine']):
            return None
        terms=[(cfg['motion_weight'],min(math.sqrt(max(m2,0)/cfg['motion_gate_squared']),1.)),
               (cfg['iou_weight'],1-iou(translated,obj['bbox_xyxy']))]
        if similarity is not None: terms.append((cfg['appearance_weight'],(1-similarity)/2))
        hands=set(obj.get('near_hand_ids',[]))
        if hands and track.recent_hand_ids:
            terms.append((cfg['hand_weight'],0. if hands & track.recent_hand_ids else 1.))
        # Physical association must not consume SKU predictions or shape labels.
        # SKU recognition runs after instance grouping; a wrong label cannot
        # penalize an otherwise continuous physical observation.
        cost=float(sum(w*v for w,v in terms)/max(1e-8,sum(w for w,_ in terms)))
        self.pair_details[(track.track_id,obj['detection_index'])]={
            'cost':cost,'appearance_cosine':similarity,
            'appearance_cosine_difference':None if similarity is None else 1-similarity,
            'motion_distance_squared':m2,'center_prediction_distance_px':distance,
            'source_gap_seconds':dt,'area_ratio':ratio,
            'association_basis':'spatiotemporal_appearance','sku_used_for_association':False}
        return cost

    def _observe(self,track,obj,appearance,frame,seconds,association):
        cfg=self.cfg; box=obj['bbox_xyxy']
        old_time=track.last_time
        clean=not obj.get('association_ambiguous',False) and float(obj.get('detector_confidence',0))>=cfg['high_confidence']
        if track.observations:
            dt=seconds-track.last_time
            velocity=(center(box)-center(track.bbox))/max(dt,1e-6)
            speed=np.linalg.norm(velocity); cap=self.diagonal*cfg['max_speed_diagonals_per_second']
            if speed>cap: velocity*=cap/speed
            track.velocity=.5*track.velocity+.5*velocity
            if frame-track.last_frame>1 or dt>cfg['normal_observation_gap_seconds']:
                association['reconnected_after_gap_seconds']=round(dt,6)
                track.risks.add('occlusion_reconnection')
        if track.motion is None: track.motion=MotionFilter(box,seconds,self.diagonal,cfg)
        elif not obj.get('association_ambiguous',False): track.motion.update(box,seconds,float(obj.get('detector_confidence',0.)))
        track.bbox=list(box); track.last_time=seconds; track.last_frame=frame
        if appearance is not None and clean and not obj.get('overlap_warning',False):
            alpha=cfg['appearance_ema']
            track.appearance=appearance if track.appearance is None else unit((1-alpha)*track.appearance+alpha*appearance)
        track.hand_ids.update(obj.get('near_hand_ids',[]))
        track.recent_hand_ids=set(obj.get('near_hand_ids',[]))
        if obj.get('association_ambiguous'):
            track.risks.add('ambiguous_association')
        if track.activity is None: track.activity=TrackActivity(self.visual_motion_cfg)
        track.activity.update(obj,seconds,clean)
        region=obj['region']
        if seconds-old_time>cfg['region_max_observation_gap_seconds']:
            track.pending_region=None; track.pending_hits=0
        # Boundary detections remain in raw perception but do not establish transitions.
        if not obj.get('near_region_boundary',False) and clean:
            if region!=track.pending_region:
                track.pending_region=region; track.pending_since=seconds; track.pending_hits=0
                track.pending_first={'frame_index':frame,'timestamp_s':seconds,'previous_observed_timestamp_s':track.last_stable_region_time if track.last_stable_region_time is not None else old_time}
            track.pending_hits+=1
            if region==track.stable_region: track.last_stable_region_time=seconds
            if track.pending_hits>=cfg['region_confirm_hits'] and seconds-track.pending_since>=cfg['region_confirm_seconds']:
                old=track.stable_region
                track.stable_region=region
                if old and old!=region:
                    event={'type':'product_exit_cabinet' if region=='outside_cabinet_zone' else 'product_enter_cabinet',
                        'track_id':track.track_id,**track.pending_first,'confirmed_at_frame_index':frame,
                        'confirmed_at_timestamp_s':seconds,'from_region':old,'to_region':region,
                        'observation_gap_seconds':association.get('reconnected_after_gap_seconds',0.),
                        'event_time_is_point_estimate':False,
                        'event_window_s':[track.pending_first['previous_observed_timestamp_s'],track.pending_first['timestamp_s']],
                        'transition_identity_ambiguous':bool(obj.get('association_ambiguous',False))}
                    track.events.append(event)
                track.last_stable_region_time=seconds
        else:
            track.pending_region=None; track.pending_hits=0
        # Temporal bins reduce near-duplicate influence; clean low-score crops still
        # count as evidence opportunities so one lucky match cannot dominate a chain.
        if clean and obj['region']=='outside_cabinet_zone' and not obj.get('near_region_boundary',False) and seconds-track.last_vote_time>=cfg['sku_vote_interval_seconds']-1e-9:
            track.vote_opportunities+=1; track.last_vote_time=seconds
            if obj.get('sku_top1'):
                code=obj['sku_top1']; track.votes[code]+=obj.get('candidate_evidence_weight',1.)
                track.vote_scores.setdefault(code,[]).append(float(obj['sku_raw_score']))
        observation={k:v for k,v in obj.items() if k!='_feature'}
        observation.update(frame_index=frame,timestamp_s=seconds,association=association)
        track.observations.append(observation)
        obj['track_id']=track.track_id
        obj['track_state']='confirmed' if len(track.observations)>=cfg['min_hits'] and seconds-track.first_time>=cfg['min_duration_seconds'] else 'tentative'
        obj['association']=association

    def update(self,frame,seconds,observations,features=None,hands=None):
        if not math.isfinite(seconds) or seconds<=self.last_time or frame<=self.last_frame:
            raise ValueError('Tracker requires strictly increasing source timestamps/frame IDs')
        self.last_time=seconds; self.last_frame=frame
        self.pair_details={}
        for tid in list(self.active):
            if seconds-self.active[tid].last_time>self.cfg['max_gap_seconds']:
                self.finished.append(self.active.pop(tid))
        products=[o for o in observations if o.get('class')=='product']
        vectors={}
        for obj in products:
            raw=(features or {}).get(obj['detection_index'])
            vectors[obj['detection_index']]=unit(raw) if raw is not None else None
            diag=math.sqrt(area(obj['bbox_xyxy']))
            obj['near_hand_ids']=[h['track_id'] for h in (hands or []) if gap(obj['bbox_xyxy'],h['bbox_xyxy'])<=max(20*self.height/720,.35*diag)]
            obj['association_ambiguous']=False
        tracks=sorted(self.active.values(),key=lambda t:t.track_id)
        cost=np.full((len(tracks),len(products)),1e6)
        for i,track in enumerate(tracks):
            for j,obj in enumerate(products):
                value=self._cost(track,obj,vectors[obj['detection_index']],seconds)
                if value is not None and value<=self.cfg['max_assignment_cost']: cost[i,j]=value
        assigned={}
        used_track_indices=set()
        high=[j for j,o in enumerate(products) if float(o.get('detector_confidence',0))>=self.cfg['high_confidence']]
        low=[j for j,o in enumerate(products) if self.cfg['low_confidence']<=float(o.get('detector_confidence',0))<self.cfg['high_confidence']]
        # High-score detections claim tracks first. Low-score boxes can maintain
        # existing tracks, but cannot create identities or change appearance/SKU.
        for pool in (high,low):
            available=[i for i in range(len(tracks)) if i not in used_track_indices]
            if not available or not pool: continue
            sub=cost[np.ix_(available,pool)]
            rows,cols=linear_sum_assignment(sub)
            for local_i,local_j in zip(rows,cols):
                i,j=available[local_i],pool[local_j]
                if cost[i,j]>=1e6: continue
                alternatives=[cost[i,k] for k in range(len(products)) if k!=j and cost[i,k]<1e6]
                alternatives += [cost[k,j] for k in range(len(tracks)) if k!=i and cost[k,j]<1e6]
                margin=min(alternatives)-cost[i,j] if alternatives else None
                ambiguous=bool(margin is not None and margin<self.cfg['ambiguity_cost_gap'])
                products[j]['association_ambiguous']=ambiguous
                if ambiguous:
                    for k in range(len(tracks)):
                        if cost[k,j]<1e6 and cost[k,j]-cost[i,j]<self.cfg['ambiguity_cost_gap']:
                            tracks[k].risks.add('ambiguous_association')
                used_track_indices.add(i)
                assigned[j]=(tracks[i],{'method':'hungarian_high' if pool is high else 'hungarian_low',
                    **self.pair_details[(tracks[i].track_id,products[j]['detection_index'])],
                    'alternative_cost_gap':None if margin is None else float(margin),'ambiguous':ambiguous})
        # Mark mixed/overlapping observations before appearance memory updates.
        # They remain observed tracks, but cannot become identity anchors.
        for i,a in enumerate(products):
            for b in products[i+1:]:
                if iou(a['bbox_xyxy'],b['bbox_xyxy'])>.6:
                    a['overlap_warning']=True; b['overlap_warning']=True
        for j,obj in enumerate(products):
            if j in assigned: track,association=assigned[j]
            else:
                if float(obj.get('detector_confidence',0))<self.cfg['new_track_confidence']:
                    obj['track_id']=None; obj['track_state']='unconfirmed_detection'
                    obj['association']={'method':'low_confidence_unassigned','ambiguous':False}
                    continue
                track=ProductTrack(self.next_id,list(obj['bbox_xyxy']),seconds,frame,seconds)
                self.next_id+=1; self.active[track.track_id]=track
                association={'method':'new_track','cost':None,'alternative_cost_gap':None,'ambiguous':False}
            self._observe(track,obj,vectors[obj['detection_index']],frame,seconds,association)
        # Preserve overlapping objects; do not merge same-SKU or highly overlapping items.
        for i,a in enumerate(products):
            for b in products[i+1:]:
                if iou(a['bbox_xyxy'],b['bbox_xyxy'])>.6:
                    for obj in (a,b):
                        if obj.get('track_id') is not None: self.active[obj['track_id']].risks.add('overlapping_products')
                        obj['overlap_warning']=True
        self._last_states=[]
        seen={o.get('track_id') for o in products}
        for track in self.active.values():
            observed=track.track_id in seen
            predicted_box,sigma=track.motion.bbox(seconds,self.width,self.height)
            self._last_states.append({'track_id':track.track_id,'lifecycle':('confirmed' if len(track.observations)>=self.cfg['min_hits'] else 'tentative') if observed else 'lost',
                'position_source':'observed' if observed else 'predicted','bbox_xyxy':list(track.bbox) if observed else predicted_box,
                'filtered_bbox_xyxy':predicted_box,'position_uncertainty_px':sigma,'last_observed_timestamp_s':track.last_time,
                'seconds_since_observation':seconds-track.last_time,'eligible_for_SKU_or_event_evidence':bool(observed and any(o.get('track_id')==track.track_id and not o.get('association_ambiguous') and float(o.get('detector_confidence',0))>=self.cfg['high_confidence'] and not o.get('near_region_boundary',False) for o in products)),
                'motion_activity':dict(track.activity.summary) if track.activity is not None else {},
                'association_ambiguous':bool(observed and any(o.get('track_id')==track.track_id and o.get('association_ambiguous') for o in products))})
        self.frame_states.append({'frame_index':frame,'timestamp_s':seconds,'tracks':self._last_states})
        events=[e for t in self.active.values() for e in t.events if e['confirmed_at_frame_index']==frame]
        return events

    def results(self):
        rows=[]
        for track in sorted(self.finished+list(self.active.values()),key=lambda t:t.track_id):
            sku,support,count=track.identity(self.cfg)
            history=track.observations
            outside=[o for o in history if o['region']=='outside_cabinet_zone']
            confirmed=len(history)>=self.cfg['min_hits'] and track.last_time-track.first_time>=self.cfg['min_duration_seconds']
            exits=[e for e in track.events if e['type']=='product_exit_cabinet']
            entries=[e for e in track.events if e['type']=='product_enter_cabinet']
            motion=max((float(np.linalg.norm(center(o['bbox_xyxy'])-center(history[0]['bbox_xyxy']))) for o in history),default=0.)
            risks=set(track.risks)
            if outside and not sku: risks.add('insufficient_sku_evidence')
            reliable_fraction=count/max(1,track.vote_opportunities)
            if outside and reliable_fraction<self.cfg['minimum_reliable_fraction']: risks.add('low_reliable_SKU_coverage')
            if outside and not confirmed: risks.add('short_track')
            if outside and not track.hand_ids: risks.add('no_nearby_hand_evidence')
            if outside and motion<self.diagonal*.015: risks.add('stationary_product_or_background')
            if outside and not exits: risks.add('no_observed_product_exit')
            # A last outside hit alone does not prove that the person kept this item.
            status='cabinet_only'
            if outside:
                if entries and (not exits or entries[-1]['timestamp_s']>exits[-1]['timestamp_s']): status='return_observed'
                elif exits: status='pickup_exit_observed'
                else: status='outside_observation_only'
            rows.append({'track_id':track.track_id,'confirmed':confirmed,'observations':len(history),
                'outside_observations':len(outside),'first_timestamp_s':track.first_time,'last_timestamp_s':track.last_time,
                'sku_code':sku,'sku_vote_counts':dict(track.votes),'sku_support_fraction':support,
                'sku_support_is_probability':False,'winning_sku_votes':count,
                'sku_vote_opportunities':track.vote_opportunities,'reliable_SKU_coverage':reliable_fraction,
                'track_terminal_state':'expired' if track.track_id not in self.active else 'visible_at_last_update' if track.last_time==self.last_time else 'lost_at_end',
                'sku_median_scores':{k:float(np.median(v)) for k,v in track.vote_scores.items()},
                'detector_shape_counts':dict(Counter(o.get('detector_shape') for o in outside)),
                'status':status,'stable_last_region':track.stable_region,'hand_ids':sorted(track.hand_ids),
                'motion_activity':dict(track.activity.summary) if track.activity is not None else {},
                'motion_displacement_px':motion,'events':track.events,'review_reasons':sorted(risks),
                'observation_refs':[{'frame_index':o['frame_index'],'detection_index':o['detection_index']} for o in history]})
        return rows

