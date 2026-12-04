"""Replay a declared cache manifest; score proposals offline, never feed labels to inference.
Run --help for manifest schema and usage. All outputs are shadow evaluation only.
"""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from perception.engine import configuration,prepare_output,replay
from perception.io import read_json,write_json

HERE=Path(__file__).resolve().parent


def bill(items):
    if not isinstance(items,list):raise ValueError('A bill must be an explicit SKU/count list, including [] for zero')
    result=Counter()
    for item in items:
        if not isinstance(item,dict) or set(item)-{'sku_code','stdSkuCode','count'}:raise ValueError('Invalid bill entry')
        sku=item.get('sku_code',item.get('stdSkuCode'));count=item.get('count')
        if not isinstance(sku,str) or not sku or isinstance(count,bool) or not isinstance(count,int) or count<=0:
            raise ValueError('Expected nonempty SKU and positive integer count')
        result[sku]+=count
    return result


def wilson(success,total,z=1.959963984540054):
    if not total:return None
    p=success/total;d=1+z*z/total
    middle=(p+z*z/(2*total))/d
    half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/d
    return [max(0.,middle-half),min(1.,middle+half)]


def difficulty_metrics(rows):
    # Independent human evidence audit, never inferred from our own rejection.
    audited=[r for r in rows if isinstance(r.get('audit_requires_manual_review'),bool)]
    difficult=[r for r in audited if r['audit_requires_manual_review']]
    eligible=[r for r in audited if not r['audit_requires_manual_review']]
    intercepted=sum(not r['would_auto_settle'] for r in difficult)
    missed=len(difficult)-intercepted
    unnecessary=sum(not r['would_auto_settle'] for r in eligible)
    accepted=len(eligible)-unnecessary
    return {'reference':'independent human evidence-sufficiency audit; not a correctness guarantee',
        'audited_videos':len(audited),'unaudited_videos':len(rows)-len(audited),
        'audit_coverage':len(audited)/len(rows),
        'labeled_requires_manual_videos':len(difficult),'labeled_eligible_videos':len(eligible),
        'intercepted_labeled_difficult':intercepted,'released_labeled_difficult':missed,
        'referred_labeled_eligible':unnecessary,'released_labeled_eligible':accepted,
        'difficult_interception_recall':intercepted/len(difficult) if difficult else None,
        'difficult_interception_recall_wilson95':wilson(intercepted,len(difficult)),
        'eligible_referral_rate':unnecessary/len(eligible) if eligible else None,
        'difficulty_not_inferred_from_rejection':True}


def dimension_metrics(rows):
    names=('session_integrity','transaction_attribution','sku_identity','instance_quantity')
    result={}
    for name in names:
        available=[r['settlement_assessment']['dimensions'][name] for r in rows if 'settlement_assessment' in r]
        failed=[r['settlement_assessment']['failed_dimensions'] for r in rows if 'settlement_assessment' in r]
        result[name]={'evaluated_videos':len(available),
            'failed_videos':sum(not v['passed'] for v in available),
            'sole_failed_dimension_videos':sum(v==[name] for v in failed),
            'hard_missing_videos':sum(bool(v['hard_reasons']) for v in available),
            'mean_score':sum(v['score'] for v in available)/len(available) if available else None}
    return result


def metrics(rows):
    if not rows:raise ValueError('Cannot evaluate zero cases')
    total=len(rows);automatic=sum(r['would_auto_settle'] for r in rows)
    correct=sum(r['would_auto_settle'] and r['exact_bill_match'] for r in rows)
    wrong=automatic-correct
    return {'scope':'shadow proposals, not production settlement or blind generalization',
        'videos':total,'proposed_auto_videos':automatic,'correct_proposed_auto_videos':correct,
        'wrong_proposed_auto_videos':wrong,'manual_review_videos':total-automatic,
        'shadow_participation':automatic/total,
        'shadow_auto_exact_order_accuracy':correct/automatic if automatic else None,
        'shadow_auto_exact_order_accuracy_wilson95':wilson(correct,automatic),
        'correct_auto_coverage':correct/total,'wrong_auto_rate':wrong/total,
        'wrong_auto_fraction_among_auto':wrong/automatic if automatic else None,
        'wrong_auto_rate_wilson95':wilson(wrong,total),
        'difficulty_screening':difficulty_metrics(rows),
        'information_dimensions':dimension_metrics(rows),
        'review_reason_video_counts':dict(Counter(c for r in rows for c in set(r['review_reasons'])))}


def parse_manifest(path):
    data=read_json(path);cases=data.get('cases')
    if not isinstance(cases,list) or not cases:raise ValueError('Manifest needs a nonempty cases list')
    seen=set();sources=set();parsed=[]
    for i,case in enumerate(cases):
        identifier=case.get('case_id',case.get('video_id'))
        if not isinstance(identifier,str) or not identifier or identifier in seen:raise ValueError('Missing/duplicate case ID')
        seen.add(identifier)
        cache=Path(case['cache'])
        if not cache.is_absolute():cache=path.parent/cache
        cache=cache.resolve()
        if str(cache).lower() in sources:raise ValueError('Duplicate source cache')
        sources.add(str(cache).lower())
        if not (cache/'frames.jsonl').is_file():raise ValueError(f'Not an original complete-frame cache: {cache}')
        expected=bill(case['ground_truth'])
        session=case.get('session_complete',False)
        if not isinstance(session,bool):raise ValueError('session_complete must be a boolean')
        audit=case.get('audit_requires_manual_review')
        audit_source=case.get('audit_label_provenance')
        if audit is not None and (not isinstance(audit,bool) or not isinstance(audit_source,str) or not audit_source.strip()):
            raise ValueError('Audit label must be boolean with independent audit_label_provenance')
        parsed.append({'case_id':identifier,'cache':cache,'expected':expected,'session_complete':session,
            'audit_requires_manual_review':audit,'audit_label_provenance':audit_source})
    return data,parsed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True,help='JSON cases: case_id, cache, ground_truth:[{sku_code,count}], session_complete:boolean')
    p.add_argument('--config',type=Path,default=HERE/'configs/default.json')
    p.add_argument('--output',type=Path,required=True,help='New empty output directory')
    p.add_argument('--split-role',choices=['development','frozen_evaluation'],required=True)
    p.add_argument('--perception-condition',choices=['actual_roi','oracle_roi'],default='actual_roi')
    args=p.parse_args();manifest=args.manifest.resolve()
    metadata,cases=parse_manifest(manifest)
    cfg=configuration(args.config);cfg.setdefault('strategy',{})['perception_condition']=args.perception_condition
    # Validate everything possible before creating output; failures abort rather than shrink denominators.
    output=prepare_output(args.output);rows=[]
    for index,case in enumerate(cases):
        selected=deepcopy(cfg);selected['strategy']['session_complete']=case['session_complete']
        target=output/f'{index:03d}'
        with redirect_stdout(io.StringIO()):report=replay(case['cache'],target,selected)
        decision=report['decision'];prediction=decision['settlement_proposal']
        exact=bill(prediction)==case['expected'] if prediction is not None else False
        rows.append({'case_id':case['case_id'],'cache':str(case['cache']),'output':str(target),
            'session_complete_asserted':case['session_complete'],
            'would_auto_settle':decision['would_auto_settle'],'exact_bill_match':bool(exact),
            'prediction':prediction,'expected':dict(case['expected']),
            'resolved_candidate_counts':decision['resolved_candidate_counts'],
            'review_reasons':decision['review_reasons'],
            'settlement_assessment':decision['settlement_assessment'],
            'candidate_bill':decision['candidate_bill'],
            'candidate_bill_exact_match':bill(decision['candidate_bill'])==case['expected'],
            'difficulty_status':decision['difficulty_diagnostics']['status'],
            'audit_requires_manual_review':case['audit_requires_manual_review'],
            'audit_label_provenance':case['audit_label_provenance']})
        print(json.dumps({'progress':index+1,'total':len(cases),'case_id':case['case_id'],
            'shadow_action':decision['shadow_action']},ensure_ascii=True),flush=True)
    result={'created':datetime.now().isoformat(timespec='seconds'),'split_role':args.split_role,
        'perception_condition':args.perception_condition,'declared_split_provenance':metadata.get('provenance'),
        'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'strategy_sha256':hashlib.sha256((HERE/'perception/strategy.py').read_bytes()).hexdigest(),
        'settlement_sha256':hashlib.sha256((HERE/'perception/settlement.py').read_bytes()).hexdigest(),
        'action_evidence_sha256':hashlib.sha256((HERE/'perception/action_evidence.py').read_bytes()).hexdigest(),
        'config_sha256':hashlib.sha256(args.config.read_bytes()).hexdigest(),
        'labels_used_by_inference':False,'automatic_release_enabled':False,
        'metrics':metrics(rows),'cases':rows}
    write_json(output/'evaluation.json',result)
    print(json.dumps(result['metrics'],indent=2))

if __name__=='__main__':main()

