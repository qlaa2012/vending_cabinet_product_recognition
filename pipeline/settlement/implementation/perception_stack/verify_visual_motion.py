"""Motion safety and integration checks; real backbone smoke is a separate step."""
from pathlib import Path
from copy import deepcopy
import json
import sys
import cv2
import numpy as np
from perception.visual_motion import (VisualMotion, TrackActivity, motion_config,
    structural_features, warp_features)
from perception.tracking import InstanceTracker
from perception.strategy import sku_evidence, DEFAULTS as STRATEGY
from perception.engine import configuration
from perception.review import render_frame


def main():
    checks=[]
    def check(condition, label):
        if not condition: raise AssertionError(label)
        checks.append(label)
    cfg=configuration(Path(__file__).parent/'configs/default.json')
    rng=np.random.default_rng(42)
    base=cv2.GaussianBlur(rng.integers(60,220,(240,400,3),dtype=np.uint8),(3,3),0)
    def features(im):
        _,f=structural_features(im)
        return f/np.maximum(np.linalg.norm(f,axis=2,keepdims=True),1e-6)
    def measure(a,b,box=(150,60,220,180),times=(0.,.15)):
        vm=VisualMotion({'reference_seconds':[.1]})
        first={'bbox_xyxy':list(box)}; obj={'bbox_xyxy':list(box)}
        vm.update(0,times[0],a,[first],learned=features(a))
        frame=vm.update(1,times[1],b,[obj],learned=features(b))
        return obj['visual_motion'],frame
    same,_=measure(base,base.copy())
    check(same['reliable'] and same['score']<.01,'identical image gives negligible motion')
    shifted=cv2.warpAffine(base,np.float32([[1,0,3],[0,1,2]]),(400,240),borderMode=cv2.BORDER_REFLECT)
    compensation,frame=measure(base,shifted)
    check(frame['alignment']['reliable'] and compensation['score']<.15,'global camera translation compensated')
    check(abs(frame['alignment']['translation_xy'][0]-3)<.2,'camera fit has correct transform direction')
    check(all(r['timestamp_s']<compensation['source_timestamp_s'] for r in compensation['reference_frames']),'references are causal source timestamps')
    light,_=measure(base,np.uint8(base*.8))
    check(not light['reliable'] or light['score']<.20,'uniform brightness does not imply active object')
    soft_shadow=base.astype(float)*(0.65+0.35*np.linspace(0,1,400)[None,:,None])
    shadow,_=measure(base,np.uint8(soft_shadow))
    check(not shadow['reliable'] or shadow['score']<.25,'smooth illumination shadow suppressed or unknown')
    moved=base.copy();moved[65:175,155:215]=np.uint8([10,220,30])
    movement,_=measure(base,moved)
    check(movement['reliable'] and movement['score']>.28,'local structural object change detected')
    blank=np.full_like(base,128); unknown,_=measure(blank,blank.copy())
    check(not unknown['reliable'] and unknown['score'] is None,'textureless alignment produces unknown')
    missing=VisualMotion({'reference_seconds':[.1]});a={'bbox_xyxy':[150,60,220,180]}
    missing.update(0,0,base,[deepcopy(a)])
    missing.update(1,.15,base,[a])
    check(a['visual_motion']['score'] is None,'missing learned features cannot establish background')
    cut,_=measure(base,255-base)
    check(not cut['reliable'],'scene change cannot establish background')
    gap,_=measure(base,base,times=(0.,1.))
    check(not gap['reliable'] and gap['status']=='source_gap_or_geometry_change','large time gap resets pixel history')
    try: missing.update(1,.15,base,[])
    except ValueError:check(True,'reject duplicate frame or source timestamp')
    else:check(False,'reject duplicate frame or source timestamp')
    high=np.ones((10,12,512),np.float32)
    check(warp_features(high,np.float32([[1,0,0],[0,1,0]]),(12,10)).shape==high.shape,'high-channel warp stays compatible with OpenCV')
    def obs(score=.0,reliable=True):
        return {'visual_motion':{'score':score,'reliable':reliable},'detector_confidence':.9,
            'class':'product','detection_index':0,'detector_shape':'Cylinder','bbox_xyxy':[150,60,180,100],
            'region':'outside_cabinet_zone','near_region_boundary':False,
            'sku_top1':'A','sku_raw_score':-100.,'sku_margin':100.}
    shadow_track=TrackActivity({'mode':'shadow'})
    for i in range(18): o=obs();shadow_track.update(o,i*.1)
    check(o['motion_activity']['state']=='static_background_candidate','persistent reliable static sequence yields background candidate')
    check(o['candidate_evidence_weight']==1 and o['motion_activity']['proposed_candidate_weight']<1,'shadow records proposal without changing evidence')
    soft=TrackActivity({'mode':'soft'})
    for i in range(18):o=obs();soft.update(o,i*.1)
    check(.34<o['candidate_evidence_weight']<1,'soft mode bounded weight never deletes candidate')
    active=TrackActivity({'mode':'soft'})
    active.update(obs(.9),0)
    for i in range(1,18):o=obs();active.update(o,i*.1)
    check(o['motion_activity']['state']=='active_paused' and o['candidate_evidence_weight']==1,'pause preserves moving item identity')
    o=obs();active.update(o,5.)
    check(o['motion_activity']['state']=='previously_active' and o['candidate_evidence_weight']==1,'previous activity is not reclassified as background')
    hand=TrackActivity({'mode':'soft'})
    for i in range(20):
        o=obs();o['near_hand_ids']=[1];hand.update(o,i*.1)
    check(o['candidate_evidence_weight']==1,'nearby hand protects stationary held item')
    broken=TrackActivity({'mode':'soft'})
    for i in range(30):o=obs(reliable=(i%4!=0));broken.update(o,i*.1)
    check(o['candidate_evidence_weight']==1,'unknown breaks static-duration accumulation')
    ambiguous=TrackActivity({'mode':'soft'})
    for i in range(20):o=obs();ambiguous.update(o,i*.1,clean=False)
    check(o['candidate_evidence_weight']==1,'ambiguous association cannot establish background')
    invalid_track=TrackActivity({'mode':'soft'})
    for i in range(20):o=obs(float('nan'));invalid_track.update(o,i*.1)
    check(o['candidate_evidence_weight']==1 and o['motion_activity']['state']=='unknown','nonfinite motion cannot prove background')
    disabled=TrackActivity({'mode':'off'})
    for i in range(20):o=obs();disabled.update(o,i*.1)
    check(o['motion_activity']['state']=='unknown' and o['candidate_evidence_weight']==1,'off ignores cached motion measurements')
    tracker=InstanceTracker(400,240,cfg['tracking'],{'mode':'soft'})
    observations=[]
    for i in range(20):
        o=obs();tracker.update(i,i*.1,[o],{0:np.array([1.,0.])},[]);observations.append(deepcopy(o))
    check(len(tracker.results())==1 and len(tracker.active[1].observations)==20,'background remains a complete raw track')
    check(tracker.results()[0]['motion_activity']['state']=='static_background_candidate','track summary exposes activity')
    check(tracker.frame_states[-1]['tracks'][0]['motion_activity']['candidate_weight']<1,'frame state exposes optional soft weight')
    priors={'A':{'shape_prior':'Cylinder','sku_name':'A'}}
    rows=[dict(o,frame_index=i,timestamp_s=i*.1) for i,o in enumerate(observations)]
    policy=dict(STRATEGY)
    weighted=sku_evidence(rows,.35,priors,policy)
    unweighted=sku_evidence([dict(r,candidate_evidence_weight=1.) for r in rows],.35,priors,policy)
    check(weighted['winning_votes']<unweighted['winning_votes'],'actual strategy consumes soft vote weights')
    check(weighted['raw_vote_counts']==unweighted['raw_vote_counts'],'raw identity vote counts retained')
    txt=render_frame({'frame_index':19,'timestamp_s':1.9,'observations':[observations[-1]]},priors)
    check('static_background_candidate' in txt and 'evidence_weight=' in txt,'timestamp text exposes motion activity')
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'product_capture/aoi_system'))
    from video_analysis_render import object_annotations
    labels=object_annotations({'observations':[observations[-1]]})
    check('motion=' in str(labels) and 'static_background_candidate' in str(labels),'video and frame viewer expose motion labels')
    for invalid in ({'mode':'invalid'},{'reference_seconds':[1.]},{'active_score':.01,'static_score':.1}):
        try:motion_config(invalid)
        except ValueError:check(True,'invalid motion configuration rejected '+str(invalid))
        else:check(False,'invalid motion configuration rejected')
    check(cfg['visual_motion']['mode']=='shadow','default is diagnostics before calibration')
    print(json.dumps({'passed':len(checks),'checks':checks},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
