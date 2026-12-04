"""Focused checks of local tracker semantics, without model training."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from perception.engine import configuration
from perception.tracking import InstanceTracker
from perception.review import assess

HERE=Path(__file__).resolve().parent
cfg=configuration(HERE/'configs/default.json')
def obj(di,x,sku='A',region='outside_cabinet_zone',y=200):
    return {'class':'product','detection_index':di,'bbox_xyxy':[x,y,x+35,y+60],
        'region':region,'near_region_boundary':False,'detector_shape':'Cylinder',
        'detector_confidence':.9,'sku_top1':sku,'sku_raw_top1':sku,
        'sku_raw_score':-1000.,'sku_margin':1000.,'roi_capture_timestamp_s':0.}

def main():
    passed=[]
    # Two instances with identical SKU remain separate, even with high overlap.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    for f in range(10):
        observations=[obj(0,100+f*2),obj(1,108+f*2)]
        tracker.update(f,f*.1,observations,{0:np.array([1.,0.]),1:np.array([0.,1.])},[])
        assert [o['track_id'] for o in observations]==[1,2]
    assert len(tracker.results())==2
    assert all('overlapping_products' in r['review_reasons'] for r in tracker.results())
    passed.append('same_SKU_overlapping_instances_not_merged')
    # DINO appearance preserves identities when position ordering crosses.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    for f in range(9):
        data=[(100+f*10,np.array([1.,0.]),1),(180-f*10,np.array([0.,1.]),2)]
        data=sorted(data,key=lambda d:d[0])
        observations=[obj(i,x) for i,(x,_,_) in enumerate(data)]
        features={i:v for i,(_,v,_) in enumerate(data)}
        tracker.update(f,f*.1,observations,features,[])
        for o,(_,_,identity) in zip(observations,data): assert o['track_id']==identity
    passed.append('appearance_preserves_crossing_identities')
    # Empty source frames age tracks; appearance can reconnect only within timeout.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    tracker.update(0,0.,[obj(0,100)],{0:np.array([1.,0.])},[])
    tracker.update(1,.1,[],{},[])
    data=[obj(0,105)]; tracker.update(2,.2,data,{0:np.array([1.,0.])},[])
    assert data[0]['track_id']==1
    data=[obj(0,105)]; tracker.update(20,2.,data,{0:np.array([1.,0.])},[])
    assert data[0]['track_id']==2
    passed.append('bounded_occlusion_no_unlimited_resurrection')
    # Two-frame region persistence; return remains an event, not silent deletion.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    for f in range(12):
        region='cabinet_zone' if f<3 or f>=9 else 'outside_cabinet_zone'
        tracker.update(f,f*.1,[obj(0,100+f*4,region=region)],{0:np.array([1.,0.])},[])
    row=tracker.results()[0]
    assert row['status']=='return_observed'
    assert [e['type'] for e in row['events']]==['product_exit_cabinet','product_enter_cabinet']
    assert row['events'][0]['frame_index']==3 and row['events'][0]['confirmed_at_frame_index']==4
    passed.append('source_anchored_exit_return_confirmation')
    # Ambiguous positions do not acquire fabricated confidence.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    tracker.update(0,0.,[obj(0,100),obj(1,100)],{},[])
    tracker.update(1,.1,[obj(0,100),obj(1,100)],{},[])
    assert all('ambiguous_association' in t['review_reasons'] for t in tracker.results())
    passed.append('ambiguous_assignment_flagged')
    # Adjacent-frame repetitions are not independent SKU votes.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    for f in range(10): tracker.update(f,f*.01,[obj(0,100+f)],{},[])
    assert sum(tracker.results()[0]['sku_vote_counts'].values())==1
    passed.append('temporal_SKU_vote_throttling')
    # Phone never creates product track; unavailable SKU remains unknown.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    for f in range(5):
        phone=obj(1,300); phone['class']='phone'
        tracker.update(f,f*.1,[obj(0,100+f,sku=None),phone],{},[])
    assert len(tracker.results())==1 and tracker.results()[0]['sku_code'] is None
    passed.append('phone_exclusion_unknown_SKU')
    try: tracker.update(6,.1,[],{},[])
    except ValueError: pass
    else: raise AssertionError('Nonmonotonic timestamp accepted')
    passed.append('timestamp_monotonicity_enforced')
    # Irregular source intervals and skipped frame IDs preserve instance IDs.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    times=[0.,.05,.12,.24,.45,.58]
    for frame,t in zip([0,1,3,6,10,15],times):
        data=[obj(0,100+int(t*80))]
        tracker.update(frame,t,data,{0:np.array([1.,0.])},[])
        assert data[0]['track_id']==1
    assert len(tracker.results())==1
    passed.append('irregular_timestamps_and_skipped_source_frames')
    # Lost-state predictions do not create observations, SKU votes or region events.
    before=len(tracker.results()[0]['observation_refs'])
    tracker.update(16,.65,[],{},[])
    state=tracker._last_states[0]
    assert state['position_source']=='predicted' and not state['eligible_for_SKU_or_event_evidence']
    assert len(tracker.results()[0]['observation_refs'])==before
    passed.append('predictions_never_count_as_visual_evidence')
    # Long-gap reassociation requires appearance, even with the same SKU/location.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    tracker.update(0,0.,[obj(0,100)],{0:np.array([1.,0.])},[])
    data=[obj(0,100)]; tracker.update(10,.5,data,{},[])
    assert data[0]['track_id']==2
    passed.append('long_gap_same_SKU_not_enough_for_identity')
    # Low-score detections maintain existing IDs but cannot create/vote/poison templates.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    tracker.update(0,0.,[obj(0,100)],{0:np.array([1.,0.])},[])
    data=[obj(0,102),obj(1,500)]
    for item in data: item['detector_confidence']=.2
    tracker.update(1,.1,data,{0:np.array([.8,.6]),1:np.array([0.,1.])},[])
    assert data[0]['track_id']==1 and data[1]['track_id'] is None
    assert np.array_equal(tracker.active[1].appearance,np.array([1.,0.]))
    assert sum(tracker.results()[0]['sku_vote_counts'].values())==1
    passed.append('low_score_maintenance_without_identity_or_SKU_contamination')
    # Large impossible jumps start new tracks, rather than dragging old identities.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    tracker.update(0,0.,[obj(0,100)],{0:np.array([1.,0.])},[])
    data=[obj(0,1100)]; tracker.update(1,.05,data,{0:np.array([1.,0.])},[])
    assert data[0]['track_id']==2
    passed.append('implausible_spatial_jump_rejected')
    # A single box jump cannot establish a region crossing.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    for f in range(7):
        reg='outside_cabinet_zone' if f==3 else 'cabinet_zone'
        tracker.update(f,f*.05,[obj(0,100+f,region=reg)],{0:np.array([1.,0.])},[])
    assert not tracker.results()[0]['events']
    passed.append('single_frame_region_flicker_has_no_exit_event')
    # Moderate frame-to-frame localization jitter keeps identity with appearance.
    tracker=InstanceTracker(1280,720,cfg['tracking'])
    for f,offset in enumerate([0,4,-6,12,-8,3,15,-4,0,8]):
        data=[obj(0,100+f*6+offset)]
        tracker.update(f,f*.05,data,{0:np.array([1.,0.])},[])
        assert data[0]['track_id']==1
    passed.append('moderate_bbox_jitter_identity_stability')
    ambiguous_tracker=InstanceTracker(1280,720,cfg['tracking'])
    for f in range(2):
        data=[obj(0,100),obj(1,100)]
        ambiguous_tracker.update(f,f*.05,data,{},[])
        json.dumps(data,allow_nan=False)
    assert all('ambiguous_association' in t['review_reasons'] for t in ambiguous_tracker.results())
    # Native JSON serialization covers ambiguous association booleans and arrays.
    json.dumps(tracker.results(),allow_nan=False)
    json.dumps(tracker.frame_states,allow_nan=False)
    passed.append('native_JSON_serialization')
    # Hand dataclass can instantiate independently of old demo modules.
    from perception.hands import HandMotionTracker
    hands=HandMotionTracker([np.array([[0,0],[640,0],[640,360],[0,360]],dtype=np.int32)],720)
    observations,_=hands.update(0,0.,[{'bbox_xyxy':[100,100,150,160],'detector_confidence':.9}])
    assert observations[0]['track_id']==1
    passed.append('hand_module_independent')
    print(json.dumps({'passed':passed,'count':len(passed)},indent=2))

if __name__=='__main__':main()

