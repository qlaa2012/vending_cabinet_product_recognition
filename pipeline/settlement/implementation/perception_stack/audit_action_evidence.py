"""Audit frozen action evidence; no training, label-driven inference or production edits.
Ground truth is used only for retrospective comparisons and reviewed-box recall.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from perception.engine import configuration
from perception.io import read_json, write_json, roi_polygons, region
from perception.strategy import clean, region_events
from perception.settlement import score_action, DIMENSIONS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read_frames(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def iou(a, b):
    cross=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    aa=max(0.,a[2]-a[0])*max(0.,a[3]-a[1]);bb=max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
    return cross/max(1.,aa+bb-cross)


def scalar_center(box):
    return [(box[0]+box[2])/2,(box[1]+box[3])/2]


def spatial_gap(a,b):
    return math.hypot(max(0.,a[0]-b[2],b[0]-a[2]),max(0.,a[1]-b[3],b[1]-a[3]))


def write_csv(path, rows):
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def contact_sheet(case, frames, metadata, output, selected_frames, suffix):
    from PIL import Image,ImageDraw
    cap=cv2.VideoCapture(metadata['video'])
    if not cap.isOpened():raise RuntimeError(metadata['video'])
    ids=sorted(set(max(0,min(len(frames)-1,int(v))) for v in selected_frames))
    width,height=frames[0]['image_size'];polys=roi_polygons(Path(metadata['roi_polygon']),width,height)
    canvas=Image.new('RGB',(1280,400*math.ceil(len(ids)/2)),(30,30,30));draw=ImageDraw.Draw(canvas)
    for j,index in enumerate(ids):
        cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,img=cap.read()
        if not ok:raise RuntimeError(f'Could not decode {index}')
        frame=frames[index]
        cv2.polylines(img,polys,True,(255,160,0),2)
        for h in frame.get('hands',[]):
            b=[int(x) for x in h['bbox_xyxy']];cv2.rectangle(img,tuple(b[:2]),tuple(b[2:]),(0,255,255),2)
            cv2.putText(img,f"H{h['track_id']} {h['zone']}",(b[0],max(16,b[1]-5)),0,.5,(0,255,255),1)
        for o in frame['observations']:
            if o['class']!='product':continue
            b=[int(x) for x in o['bbox_xyxy']];color=(0,0,255) if o['region']=='outside_cabinet_zone' else (255,0,0)
            cv2.rectangle(img,tuple(b[:2]),tuple(b[2:]),color,2)
            text=f"{o.get('instance_id','?')} T{o.get('track_id')} {o['detector_confidence']:.2f} {o.get('sku_top1') or '-'}"
            cv2.putText(img,text,(max(0,b[0]),max(15,b[1]-5)),0,.42,color,1)
        tile=Image.fromarray(cv2.cvtColor(cv2.resize(img,(640,360)),cv2.COLOR_BGR2RGB));x=j%2*640;y=j//2*400
        canvas.paste(tile,(x,y));draw.text((x+5,y+364),f"{case['case_id']} f={index} t={frame['timestamp_s']:.3f}s",fill='white')
        draw.text((x+5,y+380),'red=outside product blue=inside yellow=hand cyan=region',fill='white')
    cap.release();path=output/f"case_{Path(case['output']).name}_{suffix}.jpg";canvas.save(path,quality=91)
    return str(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,default=HERE/'outputs/strategy64_dimensions_v2_final_20261125/evaluation.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    evaluation=read_json(args.evaluation);cfg=configuration(HERE/'configs/default.json');scfg=cfg['strategy'];high=cfg['tracking']['high_confidence']
    totals=Counter();failure_videos=Counter();instance_rows=[];video_rows=[];event_refs=[];case_data={};sensitivity=defaultdict(Counter)
    variant_configs={'gap_0p8':{**scfg,'event_max_gap_s':.8},'confidence_0p15':scfg,'single_inside_sample':{**scfg,'region_min_samples':1,'region_min_duration_s':0}}
    for case in evaluation['cases']:
        folder=Path(case['output']);frames=read_frames(folder/'tracked_frames.jsonl');meta=read_json(folder/'summary.json');d=read_json(folder/'decision.json')
        fm={f['frame_index']:f for f in frames};obs={(f['frame_index'],o['detection_index']):dict(o,frame_index=f['frame_index'],timestamp_s=f['timestamp_s']) for f in frames for o in f['observations']}
        all_events=[dict(e,source_frame=f['frame_index']) for f in frames for e in f.get('hand_events',[])]
        with np.load(Path(case['cache'])/'roi_features.npz',allow_pickle=False) as a:feature_keys=set(a['keys'].tolist())
        polys=roi_polygons(Path(meta['roi_polygon']),*frames[0]['image_size']);boundary_count=0;region_disagreements=0
        for key,o in obs.items():
            if o['class']!='product':continue
            z,near,dist=region(o['bbox_xyxy'],polys,8*frames[0]['image_size'][1]/720)
            totals['product_detections']+=1;totals['region_'+o['region']]+=1
            totals['feature_'+o['region']]+=f'{key[0]}:{key[1]}' in feature_keys
            totals['boundary_fields_present']+='near_region_boundary' in o
            boundary_count+=near;region_disagreements+=z!=o['region']
        totals['near_boundary_reconstructed']+=boundary_count;totals['region_reconstruction_disagreements']+=region_disagreements
        failed='transaction_attribution' in d['settlement_assessment']['failed_dimensions'];origin_items=[];vc=Counter();variant_resolved={k:0 for k in variant_configs}
        for item in d['instances']:
            if not item['significant_outside_evidence']:continue
            rows=[obs[(v['frame_index'],v['detection_index'])] for v in item['observation_refs']];outside=[v for v in rows if v['region']=='outside_cabinet_zone'];inside=[v for v in rows if v['region']=='cabinet_zone']
            clean_rows=[v for v in rows if clean(v,high)];a=item['action_evidence'];unknown='outside_origin_unknown' in a['hard_reasons']
            supported=[h for h in item['hand_relations'] if h['relation']=='co_motion_supported' and not h['ambiguous']]
            associated_ids={h['hand_track_id'] for h in item['hand_relations']}
            same_exits=[e for e in all_events if e['type']=='exit_cabinet' and e['track_id'] in associated_ids and abs(e['timestamp_s']-outside[0]['timestamp_s'])<=.6]
            nearby_exits=[e for e in all_events if e['type']=='exit_cabinet' and abs(e['timestamp_s']-outside[0]['timestamp_s'])<=.6]
            near_window=outside[0]['timestamp_s']>1 and any(h['relation']=='co_motion_supported' and h['first_timestamp_s']<=outside[0]['timestamp_s']+.6 for h in supported)
            signed=[region(v['bbox_xyxy'],polys,0)[2] for v in rows]
            movement=float(np.linalg.norm(np.ptp(np.asarray([scalar_center(v['bbox_xyxy']) for v in rows]),axis=0)))/math.hypot(*frames[0]['image_size'])
            variants={}
            for name,conf in variant_configs.items():
                ts=region_events(rows,.15 if name=='confidence_0p15' else high,conf);variants[name]=any(e['type']=='take_candidate' for e in ts)
                if unknown and variants[name]:variant_resolved[name]+=1
            identity=item['identity'];vc['significant']+=1
            if unknown:
                origin_items.append(item);vc['origin_unknown']+=1
                for k,v in {'has_inside':bool(inside),'has_clean_inside':any(clean(v,high) for v in inside),'first_clean_inside':bool(clean_rows and clean_rows[0]['region']=='cabinet_zone'),'has_take':any(e['type']=='take_candidate' for e in item['action_chain']),'comotion':bool(supported),'identity_candidate':bool(identity['sku_code']),'identity_pass':identity['identity_score']>=.6,'same_hand_exit_near_onset':bool(same_exits),'any_hand_exit_near_onset':bool(nearby_exits),'comotion_and_same_exit':bool(supported and same_exits),'delayed_comotion':near_window,'early_under_1s':outside[0]['timestamp_s']<1.,'no_clean_rows':not clean_rows}.items():vc[k]+=v
            if failed:
                for r in a['hard_reasons']:totals['failed_instance_hard_'+r]+=1
            row={'case_id':case['case_id'],'case_index':folder.name,'action_dimension_failed':failed,'instance_id':item['instance_id'],'track_ids':item['track_ids'],'first_t':rows[0]['timestamp_s'],'last_t':rows[-1]['timestamp_s'],'observations':len(rows),'inside_observations':len(inside),'clean_inside':sum(clean(v,high) for v in inside),'outside_observations':len(outside),'first_outside_t':outside[0]['timestamp_s'],'first_frame':rows[0]['frame_index'],'last_frame':rows[-1]['frame_index'],'first_bbox':rows[0]['bbox_xyxy'],'last_bbox':rows[-1]['bbox_xyxy'],'action_score':a['score'],'hard_reasons':a['hard_reasons'],'sku':identity['sku_code'],'identity_score':identity['identity_score'],'comotion_supported':bool(supported),'same_hand_exit_near_onset':bool(same_exits),'any_hand_exit_near_onset':bool(nearby_exits),'center_range_diagonal':movement,'region_signed_min':min(signed),'region_signed_max':max(signed),'counterfactual_take':variants}
            instance_rows.append(row)
            for event in same_exits:event_refs.append({'case_id':case['case_id'],'instance_id':item['instance_id'],'event':event,'relation_evidence':supported})
        if failed:
            totals.update({'failed_videos':1,**{'failed_video_instances_'+k:v for k,v in vc.items()}})
            for k,v in vc.items():failure_videos[k]+=bool(v)
        for name,n in variant_resolved.items():
            sensitivity[name]['origin_instances_with_take']+=n
            sensitivity[name]['videos_with_any_recovered_transition']+=n>0
            sensitivity[name]['videos_all_origin_instances_have_take']+=bool(origin_items) and n==len(origin_items)
        video_rows.append({'case_id':case['case_id'],'case_index':folder.name,'action_failed':failed,'origin_unknown_instances':vc['origin_unknown'],'significant_instances':vc['significant'],'comotion_origin_instances':vc['comotion'],'same_hand_exit_origin_instances':vc['same_hand_exit_near_onset'],'candidate_bill_exact_match_retrospective':case['candidate_bill_exact_match'],'source_video':meta['video'],'boundary_near_detections':boundary_count,'region_disagreements':region_disagreements,'expected_bill_evaluation_only':case['expected']})
        case_data[case['case_id']]=(case,frames,meta,obs,d)
    # Match frozen detections against currently reviewed rectangles, class agnostic.
    reviewed=Counter();review_by_shape=defaultdict(Counter);miss_examples=[];source_groups=set()
    by_id={c['case_id']:c for c in evaluation['cases']}
    with (ROOT/'product_capture/datasets/aoi_top5_frames/frames.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['cabinet_id']!='37102020':continue
            ann=ROOT/'product_capture/datasets/aoi_top5_frames/annotations'/(Path(row['image']).stem+'.json')
            if not ann.is_file():continue
            data=read_json(ann)
            if not data.get('reviewed'):continue
            reviewed['cabinet_reviewed_images']+=1;source_groups.add(row['video_id'])
            cid=Path(row['source_mp4']).stem
            if cid not in by_id:continue
            case,frames,meta,obs,decision=case_data[cid];fi=int(row['frame_index'])
            if fi>=len(frames):reviewed['frame_out_of_bounds']+=1;continue
            reviewed['overlap_images']+=1
            scale=np.array([frames[fi]['image_size'][0]/data['imageWidth'],frames[fi]['image_size'][1]/data['imageHeight']]*2)
            gt=[]
            for sh in data.get('shapes',[]):
                label=sh['label']
                if label not in ('Cylinder','Cuboid','Pouch','Flat_Pack','Irregular'):continue
                points=np.asarray(sh['points']);box=np.r_[points.min(0),points.max(0)]*scale;gt.append((label,box.tolist()))
            preds=[o for o in frames[fi]['observations'] if o['class']=='product'];reviewed['overlap_product_gt']+=len(gt)
            for threshold in (.15,.35):
                available=[o for o in preds if o['detector_confidence']>=threshold];pairs=sorted([(iou(b,p['bbox_xyxy']),i,j) for i,(_,b) in enumerate(gt) for j,p in enumerate(available)],reverse=True);used=set();used_pred=set()
                for overlap,i,j in pairs:
                    if overlap<.5:break
                    if i in used or j in used_pred:continue
                    used.add(i);used_pred.add(j)
                reviewed[f'matched_conf{threshold}']+=len(used)
                for i,(label,box) in enumerate(gt):
                    review_by_shape[label]['gt']+=threshold==.15;review_by_shape[label][f'matched_conf{threshold}']+=i in used
                    if threshold==.15 and i not in used and len(miss_examples)<20:miss_examples.append({'case_id':cid,'frame_index':fi,'shape':label,'bbox':box,'image':row['image']})
    # Representative source frames selected from actual evidence windows, not SKU answers.
    sheets=[]
    requests={'004':([12,16,20,32,41,46,52,58],'false_positive_and_true_take'),'013':([10,11,14,16,36,38,42,48],'early_unknown_and_true_take'),'027':([205,210,213,216,219,223,226,230],'outside_first_second_item'),'020':([90,95,98,100,104,108,110,115],'gap_after_take'),'002':([134,138,142,146,222,226,232,239],'poor_matching')}
    for case in evaluation['cases']:
        idx=Path(case['output']).name
        if idx not in requests:continue
        _,frames,meta,_,_=case_data[case['case_id']];ids,suffix=requests[idx]
        sheets.append(contact_sheet(case,frames,meta,out,ids,suffix))
    summary={'schema':'action-evidence-audit-1','evaluation_source':str(args.evaluation.resolve()),'evaluation_sha256':hashlib.sha256(args.evaluation.read_bytes()).hexdigest(),'training_started':False,'production_rules_modified':False,'cabinet_id':'37102020','counts':dict(totals),'failed_video_feature_counts':dict(failure_videos),'transition_sensitivity_diagnostic_only':dict(sensitivity),'reviewed_gt_overlap':dict(reviewed),'reviewed_cabinet_video_groups':len(source_groups),'reviewed_recall_by_shape':dict(review_by_shape),'reviewed_missed_examples':miss_examples,'contact_sheets':sheets,'retrospective_labels_never_used_by_inference':True,'reviewed_recall_scope':'Current annotations and prior detector outputs at exact source frame; same-source diagnostic, not blind test. Only class-agnostic product recall reported.'}
    write_json(out/'audit_summary.json',summary);write_json(out/'hand_exit_evidence.json',event_refs);write_csv(out/'instances.csv',instance_rows);write_csv(out/'videos.csv',video_rows)
    print(json.dumps(summary,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
