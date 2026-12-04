"""Ablate missing appearance and boundary metadata with fixed detector outputs."""
import argparse, io, json
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
import cv2
import numpy as np
from perception.engine import configuration, replay, prepare_output
from perception.io import read_json, write_json, sha256, roi_polygons, region, write_jpeg
HERE=Path(__file__).resolve().parent

def summarize(d):
    items=[i for i in d['instances'] if i['significant_outside_evidence']]
    return dict(significant_instances=len(items),origin_unknown=sum('outside_origin_unknown' in i['action_evidence']['hard_reasons'] for i in items),
        take_instances=sum(i['disposition']=='taken_candidate' for i in items),auto=d['would_auto_settle'],
        failed_dimensions=d['settlement_assessment']['failed_dimensions'],
        action_score=d['settlement_assessment']['dimensions']['transaction_attribution']['score'],
        instances=[dict(id=i['instance_id'],tracks=i['track_ids'],observations=i['observation_count'],sku=i['identity']['sku_code'],action=i['action_evidence']) for i in items])

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();out=prepare_output(args.output);cfg=configuration(HERE/'configs/default.json')
    ev=read_json(HERE/'outputs/strategy64_dimensions_v2_final_20261125/evaluation.json')
    selected=[c for c in ev['cases'] if Path(c['output']).name in ('002','004','013','020','027')]
    work=[];paths=[];allkeys=[]
    for case in selected:
        idx=Path(case['output']).name;cache=Path(case['cache']);meta=read_json(cache/'summary.json')
        frames=[json.loads(s) for s in (cache/'frames.jsonl').read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        with np.load(cache/'roi_features.npz',allow_pickle=False) as data:features=dict(zip(data['keys'].tolist(),data['features']))
        polys=roi_polygons(Path(meta['roi_polygon']),*frames[0]['image_size']);cap=cv2.VideoCapture(meta['video']);missing=[]
        try:
            for f in frames:
                targets=[o for o in f['observations'] if o['class']=='product' and f"{f['frame_index']}:{o['detection_index']}" not in features]
                if not targets:continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,f['frame_index']);ok,img=cap.read()
                if not ok:raise RuntimeError(f"Failed frame {idx}:{f['frame_index']}")
                for o in targets:
                    x1,y1,x2,y2=[int(v) for v in o['bbox_xyxy']];key=f"{f['frame_index']}:{o['detection_index']}"
                    path=out/'completed_crops'/idx/f"f{f['frame_index']:08d}_d{o['detection_index']:02d}.jpg"
                    write_jpeg(path,img[y1:y2,x1:x2],95);paths.append(path);allkeys.append((idx,key));missing.append(key)
        finally:cap.release()
        work.append((case,meta,frames,features,polys,missing))
    print(f'[diagnostic] {len(selected)} cases, {len(paths)} missing features',flush=True)
    from perception.sku import SKUEncoder, encode_rois
    enc=SKUEncoder({**cfg['assets'],'lora':cfg['lora']},cfg['inference']['device'])
    vectors=encode_rois(enc.model,paths,enc.device,cfg['inference']['roi_batch']) if paths else np.empty((0,768),np.float32)
    added=dict(zip(allkeys,vectors));results=[]
    for case,meta,frames,features,polys,missing in work:
        idx=Path(case['output']).name;result=dict(case_index=idx,case_id=case['case_id'],missing_features=len(missing),baseline=summarize(read_json(Path(case['output'])/'decision.json')))
        for variant in ('boundary_only','complete_features_only','complete_features_and_boundary'):
            directory=out/'caches'/variant/idx;directory.mkdir(parents=True);rows=deepcopy(frames);feats=dict(features)
            if variant!='boundary_only':feats.update({k:added[(idx,k)] for k in missing})
            if variant!='complete_features_only':
                for f in rows:
                    for o in f['observations']:
                        if o['class']!='product':continue
                        zone,near,distance=region(o['bbox_xyxy'],polys,cfg['inference']['boundary_margin_px_at_720']*f['image_size'][1]/720)
                        assert zone==o['region'];o.update(near_region_boundary=bool(near),region_signed_distance_px=distance)
            with (directory/'frames.jsonl').open('w',encoding='utf-8') as f:
                for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            np.savez_compressed(directory/'roi_features.npz',keys=np.asarray(list(feats)),features=np.stack(list(feats.values())))
            sm=deepcopy(meta);sm.update(frames_sha256=sha256(directory/'frames.jsonl'),features_sha256=sha256(directory/'roi_features.npz'),diagnostic_only=True,diagnostic_cache_variant=variant,original_cache=case['cache'])
            sm.setdefault('strategy_feature_extraction',{})['sparse_feature_cache']=variant=='boundary_only'
            sm['actual_complete_appearance_coverage']=variant!='boundary_only';write_json(directory/'summary.json',sm)
            cc=deepcopy(cfg);cc['strategy']['session_complete']=case['session_complete_asserted']
            with redirect_stdout(io.StringIO()):report=replay(directory,out/'replays'/variant/idx,cc)
            result[variant]=summarize(report['decision'])
        results.append(result);print(json.dumps({'case':idx,'origin_unknown':{v:result[v]['origin_unknown'] for v in ('baseline','boundary_only','complete_features_only','complete_features_and_boundary')}},ensure_ascii=True),flush=True)
    write_json(out/'comparison.json',dict(schema='cache-completion-diagnostic-1',detector_outputs_unchanged=True,sku_outputs_unchanged=True,hand_outputs_unchanged=True,production_rules_unchanged=True,training_started=False,missing_features_completed=len(paths),cases=results))
    print('[done] '+str(out/'comparison.json'),flush=True)
if __name__=='__main__':main()
