from pathlib import Path
import json,sys,copy,contextlib,io,hashlib,time
import numpy as np
base=Path('perception_stack').resolve();sys.path.insert(0,str(base))
from perception.engine import configuration,replay
from perception.tracking import InstanceTracker
from perception.matcher import SKUMatcher
from perception.instance_identity import InstanceIdentity
from perception.strategy import stitch,DEFAULTS
cfg=configuration(base/'configs/default.json');cfg['strategy']['session_complete']=True
from datetime import datetime
out=base/'outputs'/('instance_first_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False)
rows=[]
for key in ['043','054','056']:
 source=base/'outputs/strategy64_feature_cache_20261125/caches'/key
 original={name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in ['frames.jsonl','roi_features.npz']}
 frames=[json.loads(s) for s in (source/'frames.jsonl').read_text(encoding='utf-8-sig').splitlines() if s.strip()]
 with np.load(source/'roi_features.npz',allow_pickle=False) as z:features=dict(zip(z['keys'].tolist(),z['features']))
 def associate(scramble):
  tracker=InstanceTracker(*frames[0]['image_size'],cfg['tracking'],cfg['visual_motion']);signature=[]
  for frame in copy.deepcopy(frames):
   if scramble:
    for o in frame['observations']:
     if o['class']=='product':
      o['sku_top1']='DELIBERATE_WRONG_'+str(frame['frame_index']%7)
      o['sku_raw_top1']=o['sku_top1'];o['detector_shape']='Pouch' if frame['frame_index']%2 else 'Cylinder'
   vectors={o['detection_index']:features[f"{frame['frame_index']}:{o['detection_index']}"] for o in frame['observations'] if f"{frame['frame_index']}:{o['detection_index']}" in features}
   tracker.update(frame['frame_index'],frame['timestamp_s'],frame['observations'],vectors,frame.get('hands',[]))
   signature.extend((frame['frame_index'],o['detection_index'],o.get('track_id'),o.get('association_ambiguous')) for o in frame['observations'] if o['class']=='product')
  return signature
 assert associate(False)==associate(True),'SKU or shape affected association'
 started=time.perf_counter()
 with contextlib.redirect_stdout(io.StringIO()):report=replay(source,out/key,copy.deepcopy(cfg))
 result=json.loads((out/key/'decision.json').read_text(encoding='utf-8'))
 tracked=[json.loads(s) for s in (out/key/'tracked_frames.jsonl').read_text(encoding='utf-8').splitlines()]
 raw_fields=['sku_top1','sku_raw_top1','sku_raw_score','sku_margin','detector_shape','bbox_xyxy','roi_capture_timestamp_s']
 for old,new in zip(frames,tracked):
  assert old['frame_index']==new['frame_index'] and old['timestamp_s']==new['timestamp_s']
  for a,b in zip(old['observations'],new['observations']):
   for name in raw_fields:
    if name in a:assert a[name]==b[name],(key,name)
 assert original=={name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in original}
 assert all(not e.get('sku_used_for_association',False) for e in result['tracklet_links'])
 supported=[i for i in result['instances'] if i['identity']['fragment_match']['candidate_sku']]
 propagated=[o for f in tracked for o in f['observations'] if o.get('instance_sku_code')]
 changed=[o for o in propagated if o.get('sku_top1') and o['sku_top1']!=o['instance_sku_code']]
 item={'video_id':key,'source_frames':len(frames),'instances':len(result['instances']),
       'supported_instance_candidates':len(supported),'observations_with_instance_sku':len(propagated),
       'raw_vs_instance_disagreements':len(changed),'association_invariant_to_SKU_and_shape':True,
       'raw_predictions_and_timestamps_preserved':True,'source_cache_sha256':original,
       'elapsed_seconds':round(time.perf_counter()-started,3),
       'accuracy_not_evaluated':True,'sparse_features':True}
 rows.append(item);print(json.dumps(item),flush=True)
(out/'verification.json').write_text(json.dumps({'schema':'instance-first-check-1','no_training':True,'no_accuracy_claim':True,'videos':rows},indent=2),encoding='utf-8')
# Conflicting semantic labels cannot veto a valid physical fragment link.
parts=[{'track_id':1,'rows':[{'timestamp_s':0.,'bbox_xyxy':[10,10,50,80]}],'feature':np.array([1.,0.]),'shapes':{'Cylinder':2},'skus':{'A':2}}, {'track_id':2,'rows':[{'timestamp_s':.1,'bbox_xyxy':[11,10,51,80]}],'feature':np.array([1.,0.]),'shapes':{'Pouch':2},'skus':{'B':2}}]
a=stitch(parts,1468,{**DEFAULTS,**cfg['strategy']})
parts[1]['skus']={'A':2};parts[1]['shapes']={'Cylinder':2}
b=stitch(parts,1468,{**DEFAULTS,**cfg['strategy']})
assert a[1]==b[1] and a[1][0]['accepted']
# Full-gallery pooling can recover a candidate that never wins a single frame.
class FakeMatcher:
 codes=np.array(['A','B','C']);gallery=np.eye(3)
 def score(self,features,metric):
  return np.array([[-100.,-90.,-1000.],[-100.,-1000.,-90.],[-100.,-90.,-1000.],[-100.,-1000.,-90.]])
fc=copy.deepcopy(cfg);fc['instance_identity']['aggregation']='trimmed_mean'
rr=[dict(frame_index=i,timestamp_s=i*.21,detection_index=0,region='outside_cabinet_zone',detector_confidence=.8,bbox_xyxy=[10,10,50,80],_feature=np.array([1.,0.,0.]),sku_top1='deliberately_wrong',candidate_evidence_weight=1.) for i in range(4)]
r=InstanceIdentity(FakeMatcher(),fc).resolve(rr)
assert r['candidate_sku']=='A' and all(a['raw_sku']!='A' for a in r['anchors'])
assert all(x['sku_top1']=='deliberately_wrong' for x in rr)
print('FULL_GALLERY_NON_TOP1_RECOVERY_AND_STITCH_INVARIANCE_OK')
print('VERIFIED',str(out),flush=True)
