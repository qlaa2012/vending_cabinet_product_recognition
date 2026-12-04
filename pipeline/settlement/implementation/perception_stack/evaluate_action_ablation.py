"""Compare action mechanisms on identical frozen tracks; labels score only outputs.
This is a development diagnostic, not another detector or a training command.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
from perception.engine import configuration,prepare_output
from perception.io import load_priors,read_json,write_json
from perception.strategy import build_strategy
from evaluate_strategy import bill,metrics

HERE=Path(__file__).resolve().parent
VARIANTS={
    'legacy':{'action_evidence_revision':False},
    'full':{},
    'without_hand_inference':{'action_hand_inference':False},
    'without_context_roles':{'action_context_roles':False},
    'without_deferred_prefix':{'action_deferred_prefix':False},
    'without_stage_gap':{'action_stage_gap':False},
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--config',type=Path,default=HERE/'configs/default.json')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();reference=read_json(a.evaluation);baseline=read_json(a.baseline)
    if reference['split_role']!='development' or baseline['split_role']!='development':
        raise ValueError('These exploratory ablations are development diagnostics only')
    if [r['case_id'] for r in reference['cases']]!=[r['case_id'] for r in baseline['cases']]:
        raise ValueError('Case order mismatch')
    out=prepare_output(a.output);cfg=configuration(a.config);priors=load_priors(cfg['assets']['sku_shapes'])
    all_rows={k:[] for k in VARIANTS};statistics={k:Counter() for k in VARIANTS}
    differences=[];source_hashes=[]
    for index,case in enumerate(reference['cases']):
        folder=Path(case['output']);cache=Path(case['cache'])
        frames=[json.loads(s) for s in (folder/'tracked_frames.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
        raw=json.dumps(frames,sort_keys=True)
        tracks=read_json(folder/'tracks.json');metadata=read_json(folder/'summary.json')
        with np.load(cache/'roi_features.npz',allow_pickle=False) as z:
            features=dict(zip(z['keys'].tolist(),z['features']))
        source_hashes.append({'case_id':case['case_id'],
            'tracked_frames_sha256':hashlib.sha256((folder/'tracked_frames.jsonl').read_bytes()).hexdigest(),
            'features_sha256':hashlib.sha256((cache/'roi_features.npz').read_bytes()).hexdigest()})
        for name,overrides in VARIANTS.items():
            selected=deepcopy(cfg);selected['strategy'].update(overrides)
            selected['strategy']['session_complete']=case['session_complete_asserted']
            d=build_strategy(frames,tracks,priors,selected,features,metadata)
            auto=d['would_auto_settle'];prediction=d['settlement_proposal']
            row={'case_id':case['case_id'],'would_auto_settle':auto,
                'exact_bill_match':bill(prediction)==Counter(case['expected']) if prediction is not None else False,
                'prediction':prediction,'expected':case['expected'],
                'candidate_bill':d['candidate_bill'],'candidate_bill_exact_match':bill(d['candidate_bill'])==Counter(case['expected']),
                'review_reasons':d['review_reasons'],'settlement_assessment':d['settlement_assessment'],
                'audit_requires_manual_review':None,'audit_label_provenance':None}
            all_rows[name].append(row)
            stats=statistics[name]
            stats['deferred_prefixes']+=len(d['deferred_predecessor_recoveries'])
            for item in d['instances']:
                significant=item['significant_outside_evidence']
                if item.get('transaction_role'):
                    stats[item['transaction_role']['type']+'_all']+=1
                    stats[item['transaction_role']['type']+'_significant']+=int(significant)
                for event in item['action_chain']:
                    if event.get('observed_product_crossing') is False:
                        stats['inferred_takes_all']+=1;stats['inferred_takes_significant']+=int(significant)
                    if event.get('action_risk_weight',1.)<1:stats['context_weighted_gaps']+=1
            if name in ('full','legacy'):
                target=case if name=='full' else baseline['cases'][index]
                fields=('would_auto_settle','candidate_bill','review_reasons')
                mismatch={k:{'expected':target[k],'actual':row[k]} for k in fields if target[k]!=row[k]}
                if mismatch:differences.append({'variant':name,'index':index,'case_id':case['case_id'],'differences':mismatch})
        assert raw==json.dumps(frames,sort_keys=True),'Raw observations mutated'
        print(json.dumps({'progress':index+1,'total':len(reference['cases'])}),flush=True)
    result={'scope':'64-video development ablation on identical frozen tracks, not independent evaluation',
        'labels_used_by_inference':False,'raw_observations_preserved':True,'automatic_release_enabled':False,
        'source_evaluation':str(a.evaluation),'baseline_evaluation':str(a.baseline),
        'config_sha256':hashlib.sha256(a.config.read_bytes()).hexdigest(),
        'action_evidence_sha256':hashlib.sha256((HERE/'perception/action_evidence.py').read_bytes()).hexdigest(),
        'variants':{name:{'overrides':VARIANTS[name],'metrics':metrics(rows),
            'candidate_exact_videos':sum(r['candidate_bill_exact_match'] for r in rows),
            'evidence_counts':dict(statistics[name]),'cases':rows} for name,rows in all_rows.items()},
        'reproduction_mismatches':differences,'source_hashes':source_hashes}
    write_json(out/'ablation.json',result)
    print(json.dumps({'variants':{k:{'automatic':v['metrics']['proposed_auto_videos'],
        'correct':v['metrics']['correct_proposed_auto_videos'],'wrong':v['metrics']['wrong_proposed_auto_videos'],
        'candidate_exact':v['candidate_exact_videos']} for k,v in result['variants'].items()},
        'reproduction_mismatches':differences},indent=2))
    if differences:raise AssertionError('Frozen full/legacy reproduction mismatch')

if __name__=='__main__':main()
