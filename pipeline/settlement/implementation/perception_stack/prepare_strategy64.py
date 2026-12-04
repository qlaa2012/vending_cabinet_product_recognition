from pathlib import Path
import hashlib,json,sys
import numpy as np
from perception.engine import configuration
from perception.io import read_json,write_json
from perception.sku import SKUEncoder,encode_rois
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'product_capture/video_demo/outputs/video_groups1to4_fused_20261124/batch_manifest.json'
OUT=ROOT/'perception_stack/outputs/strategy64_feature_cache_20261125'
CONFIG=ROOT/'perception_stack/configs/default.json'
BATCH_SIZE=8
DEVICE='cuda'
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def main():
 manifest=read_json(SOURCE);cfg=configuration(CONFIG)
 target=OUT/'caches';target.mkdir(parents=True,exist_ok=True)
 encoder=SKUEncoder({**cfg['assets'],'lora':cfg['lora']},DEVICE)
 report=[]
 for index,case in enumerate(manifest['cases']):
  source=Path(case['output']).resolve();frames=source/'frames.jsonl'
  raw=[json.loads(line) for line in frames.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
  paths=[];keys=[]
  for frame in raw:
   for obj in frame.get('observations',[]):
    if obj.get('class')!='product' or not obj.get('crop'):continue
    crop=source/obj['crop']
    if not crop.is_file():raise FileNotFoundError(crop)
    paths.append(crop);keys.append(f"{frame['frame_index']}:{obj['detection_index']}")
  cache=target/f'{index:03d}';cache.mkdir(exist_ok=True)
  npz=cache/'roi_features.npz';tmp=cache/'roi_features.tmp.npz'
  vectors=encode_rois(encoder.model,paths,encoder.device,BATCH_SIZE) if paths else np.empty((0,768),dtype=np.float32)
  np.savez_compressed(tmp,keys=np.asarray(keys,dtype=str),features=vectors)
  tmp.replace(npz)
  (cache/'frames.jsonl').write_bytes(frames.read_bytes())
  summary_path=source/'summary.json'
  summary=read_json(summary_path)
  summary.update(roi_reference_root=str(source),features_sha256=digest(npz),
   strategy_feature_extraction={'method':'local_dinov3_lora_tta4_cls_valid_patch','asset_sha256':{
    'dino_base':digest(Path(cfg['assets']['dino_base'])),'lora_adapter':digest(Path(cfg['assets']['lora_adapter']))},
    'batch_rois':BATCH_SIZE,'features_are_strategy_only_not_sku_rematches':True})
  write_json(cache/'summary.json',summary)
  report.append({'case_id':case['video_id'],'source':str(source),'cache':str(cache),
    'frames':len(raw),'crop_features':len(keys),'duplicate_keys':len(keys)-len(set(keys))})
  if report[-1]['duplicate_keys']:raise ValueError(f"Duplicate feature key for {case['video_id']}")
  print(json.dumps({'progress':index+1,'total':len(manifest['cases']),**report[-1]},ensure_ascii=True),flush=True)
 cases=[]
 for i,(case,detail) in enumerate(zip(manifest['cases'],report)):
  cases.append({'case_id':case['video_id'],'cache':f'../outputs/strategy64_feature_cache_20261125/caches/{i:03d}',
    'ground_truth':[{'sku_code':x['stdSkuCode'],'count':int(x['count'])} for x in case['ground_truth']],
    'session_complete':True})
 replay_manifest=ROOT/'perception_stack/configs/strategy64_development_20261125.json'
 write_json(replay_manifest,{'provenance':'64 previously reviewed development videos, same frozen perception outputs and complete-session assertions for smoke evaluation; not blind; no independent evidence-difficulty labels. DINO appearance features computed from existing ROI crops solely for current tracking strategy; detections and SKU matches are unchanged.',
  'cases':cases})
 write_json(OUT/'feature_cache_summary.json',{'source_manifest':str(SOURCE),'video_count':len(report),
  'feature_count':sum(x['crop_features'] for x in report),'cases':report,'evaluation_manifest':str(replay_manifest)})
 print(json.dumps({'feature_cache_summary':str(OUT/'feature_cache_summary.json'),'evaluation_manifest':str(replay_manifest)},ensure_ascii=True))
if __name__=='__main__':main()
