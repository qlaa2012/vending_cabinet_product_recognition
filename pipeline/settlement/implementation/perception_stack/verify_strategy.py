"""Behavioral checks for strategy V1. No training, models, or answer labels."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from perception.engine import configuration
from perception.strategy import build_strategy,stitch,tracklets

HERE=Path(__file__).resolve().parent
BASE=configuration(HERE/'configs/default.json')
PRIORS={'A':{'shape_prior':'Cylinder','sku_name':'Synthetic A'},
        'B':{'shape_prior':'Flat_Pack','sku_name':'Synthetic B'}}


def scenario(kind='take',sku='A',shape='Cylinder',two=False,phone=False):
    frames=[];features={}
    for f in range(18):
        t=f*.1
        inside=f<4 or (kind=='return' and f>=10)
        x=100+f*8 if f<10 else 180
        objects=[]
        for j in range(2 if two else 1):
            xx=x+j*180
            o={'class':'phone' if phone else 'product','detection_index':j,'track_id':j+1,
                'bbox_xyxy':[xx,100,xx+35,160], 'region':'cabinet_zone' if inside else 'outside_cabinet_zone',
                'near_region_boundary':False,'detector_confidence':.9,'association_ambiguous':False,
                'detector_shape':'Phone' if phone else shape,'sku_top1':None if inside else sku,
                'sku_raw_top1':None if inside else sku,'sku_raw_score':-1000.,'sku_margin':1000.,
                'near_hand_ids':[] if kind=='return' and f>=12 else [1]}
            objects.append(o);features[f'{f}:{j}']=np.array([1.,0.]) if j==0 else np.array([0.,1.])
        # A single hand can cover and carry both synthetic products.
        hand_box=[x-8,140,x+(225 if two else 45),205]
        if kind=='return' and f>=12:hand_box=[500,450,550,510]
        hand={'track_id':1,'bbox_xyxy':hand_box,'zone':'Z_shelf' if inside and f<12 else 'Z_trans','detector_confidence':.95}
        frames.append({'frame_index':f,'timestamp_s':t,'image_size':[1280,720],
            'observations':objects,'hands':[hand],'hand_events':[]})
    return frames,features


def run(frames,features,config=None):
    cfg=deepcopy(BASE) if config is None else deepcopy(config)
    cfg.setdefault('strategy',{}).setdefault('session_complete',True)
    cfg['strategy']['session_complete']=True
    tracks=[{'track_id':tid,'review_reasons':[]} for tid in sorted({o['track_id'] for f in frames for o in f['observations'] if o.get('track_id') is not None})]
    return build_strategy(frames,tracks,PRIORS,cfg,features,{'reported_frame_count_matches':True})


def main():
    passed=[]
    frames,features=scenario();d=run(frames,features)
    assert d['would_auto_settle'],d['review_reasons']
    assert d['settlement_proposal']==[{'sku_code':'A','count':1}]
    assert not d['automatic_release_enabled'] and d['final_settlement'] is None
    passed.append('clear_take_proposes_one_without_live_release')
    frames,features=scenario(two=True);d=run(frames,features)
    assert len(d['instances'])==2 and d['resolved_candidate_counts']=={'A':2},d['review_reasons']
    assert all(any(r['hand_track_id']==1 for r in i['hand_relations']) for i in d['instances'])
    passed.append('same_SKU_two_instances_one_hand_not_merged')
    frames,features=scenario(kind='return');d=run(frames,features)
    assert d['instances'][0]['disposition']=='returned_candidate',d['instances'][0]
    assert d['settlement_proposal']==[] and d['would_auto_settle']
    passed.append('return_requires_dwell_stationarity_and_observed_withdrawal')
    frames,features=scenario(kind='return')
    for f in frames:
        if f['frame_index']>=12:f['hands']=[]
    d=run(frames,features)
    assert not d['would_auto_settle'] and 'unresolved_return' in d['evidence_reason_codes']
    passed.append('missing_hand_detection_does_not_prove_release')
    frames,features=scenario(kind='return');frames=frames[:12];d=run(frames,features)
    assert 'unresolved_return' in d['evidence_reason_codes'] and not d['would_auto_settle']
    passed.append('entry_then_disappearance_is_not_return')
    frames,features=scenario()
    for f in frames:
        for o in f['observations']:o['region']='outside_cabinet_zone'
    d=run(frames,features)
    assert not d['would_auto_settle'] and d['candidate_bill']==[]
    assert d['instances'][0]['transaction_role']['type']=='initial_outside_candidate'
    passed.append('initial_outside_role_not_assumed_purchased_or_zero_bill_proof')
    frames,features=scenario(sku=None);d=run(frames,features)
    assert 'no_valid_sku_candidate' in d['evidence_reason_codes'] and not d['would_auto_settle']
    passed.append('missing_SKU_candidate_is_a_single_identity_gate')
    frames,features=scenario(phone=True);d=run(frames,features)
    assert not d['instances'] and not d['would_auto_settle']
    passed.append('phone_only_not_product_or_zero_bill_proof')
    frames,features=scenario()
    for f in frames:
        if f['frame_index']!=4:f['observations'][0]['region']='cabinet_zone'
    d=run(frames,features)
    assert not any(e['type']=='take_candidate' for e in d['instances'][0]['action_chain'])
    passed.append('single_frame_region_flicker_not_take')
    frames,features=scenario()
    for f in frames:f['observations'][0]['near_region_boundary']=True
    d=run(frames,features)
    assert not d['would_auto_settle']
    passed.append('boundary_uncertainty_does_not_establish_action')
    frames,features=scenario()
    for f in frames:f['observations'][0]['association_ambiguous']=True
    d=run(frames,features)
    assert not d['would_auto_settle']
    passed.append('ambiguous_association_cannot_vote_or_settle')
    frames,features=scenario();frames=frames[:5]+frames[11:]
    d=run(frames,features)
    assert 'gap_may_hide_action' in d['evidence_reason_codes']
    passed.append('long_observation_gap_is_not_fabricated_transition')
    frames,features=scenario();cfg=deepcopy(BASE);cfg['strategy']['perception_condition']='oracle_roi'
    d=run(frames,features,cfg)
    assert 'oracle_diagnostic_only' in d['evidence_reason_codes'] and not d['would_auto_settle']
    passed.append('oracle_diagnostics_never_actual_release')
    frames,features=scenario();cfg=deepcopy(BASE);cfg['strategy']['session_complete']=False
    tracks=[{'track_id':1,'review_reasons':[]}]
    d=build_strategy(frames,tracks,PRIORS,cfg,features,{})
    assert 'session_completeness_not_asserted' in d['evidence_reason_codes']
    passed.append('EOF_not_complete_session_assertion')
    frames,features=scenario();d=run(frames,{})
    assert 'appearance_features_unavailable' in d['evidence_reason_codes']
    assert d['settlement_assessment']['dimensions']['instance_quantity']['score']<1.
    passed.append('missing_features_reduce_quantity_score_not_input_integrity')
    frames,features=scenario(sku='B',shape='Flat_Pack');d=run(frames,features)
    assert d['instances'][0]['identity']['required_votes']==4
    assert 'difficult_packaging_stricter_evidence' in d['instances'][0]['warnings']
    assert d['would_auto_settle'],d['review_reasons']
    passed.append('difficult_packaging_can_pass_stronger_evidence')
    frames,features=scenario()
    for f in frames:
        for o in f['observations']:
            if o['region']=='outside_cabinet_zone' and f['frame_index']!=4:o['sku_top1']=None
    d=run(frames,features)
    assert not d['would_auto_settle'] and 'sku_identity_below_threshold' in d['review_reasons']
    ident=d['instances'][0]['identity']
    assert not ident['stable_evidence_thresholds_met'] and ident['sku_code']=='A'
    assert d['settlement_assessment']['dimensions']['sku_identity']['score']<1.
    passed.append('single_sparse_SKU_vote_does_not_get_compensated_by_unrelated_dimensions')
    frames,features=scenario()
    for f in frames:
        if f['frame_index']==7:f['observations'][0]['detector_shape']='Flat_Pack'
    d=run(frames,features)
    assert d['would_auto_settle'],d['review_reasons']
    passed.append('one_bad_shape_frame_not_global_packaging_rejection')
    frames,features=scenario()
    for f in frames:
        for o in f['observations']:o['roi_capture_timestamp_s']=f['timestamp_s']
    before=json.dumps(frames,sort_keys=True)
    d=run(frames,features)
    assert before==json.dumps(frames,sort_keys=True)
    json.dumps(d,allow_nan=False)
    passed.append('raw_observations_preserved_and_strict_JSON')
    frames,features=scenario();frames=frames[:4]+frames[8:]
    for f in frames:
        if f['frame_index']>=8:f['observations'][0]['track_id']=2
    cfg=deepcopy(BASE);parts,_=tracklets(frames,features,.35)
    groups,edges=stitch(parts,math_diagonal(),cfg['strategy'])
    assert len(groups)==1 and any(e['accepted'] for e in edges)
    passed.append('bounded_appearance_stitch_joins_unique_nonoverlap_parts')
    groups,edges=stitch(parts,math_diagonal(),{**cfg['strategy'],'link_min_cosine':.99})
    # Identical appearance remains valid; missing features cannot link at all.
    for p in parts:p['feature']=None
    groups,edges=stitch(parts,math_diagonal(),cfg['strategy'])
    assert len(groups)==2 and not edges
    passed.append('same_SKU_without_appearance_cannot_stitch')
    # A same-SKU second take at a later time is not independently established quantity.
    first,features=scenario();second,more=scenario()
    combined=list(first)
    for f in second:
        old=f['frame_index'];f['frame_index']+=20;f['timestamp_s']+=2.
        f['observations'][0]['track_id']=2
        combined.append(f);features[f"{old+20}:0"]=more[f"{old}:0"]
    separated=deepcopy(BASE);separated['strategy']['link_max_gap_s']=0.1
    d=run(combined,features,separated)
    assert not d['would_auto_settle'] and 'same_sku_quantity_not_independently_observed' in d['evidence_reason_codes']
    passed.append('disjoint_same_SKU_takes_do_not_silently_double_bill')
    # Two equally plausible reconnections are retained as alternatives, not fused.
    frames,features=scenario();parts,_=tracklets(frames[:4],features,.35)
    a=deepcopy(parts[0]);b=deepcopy(a);c=deepcopy(a)
    b['track_id']=2;c['track_id']=3
    for part in (b,c):
        for row in part['rows']:row['timestamp_s']+=.8
    groups,edges=stitch([a,b,c],math_diagonal(),BASE['strategy'])
    assert len(groups)==3 and not any(e['accepted'] for e in edges)
    assert any(e['reason']=='alternative_link_ambiguous' for e in edges)
    passed.append('ambiguous_stitch_preserves_alternatives')
    # Time-based hand persistence is independent of arbitrary source frame numbering.
    from perception.hands import HandMotionTracker
    polygon=np.array([[0,0],[640,0],[640,360],[0,360]],dtype=np.int32)
    def hand_box(y):return {'bbox_xyxy':[100,y,150,y+60],'detector_confidence':.9}
    hand=HandMotionTracker([polygon],720)
    seen=[]
    for frame,t,y in [(0,0.,340),(10,.1,380),(20,.2,380)]:
        observations,events=hand.update(frame,t,[hand_box(y)]);seen.extend(events)
        assert observations[0]['track_id']==1
    assert len(seen)==1 and seen[0]['type']=='exit_cabinet'
    assert seen[0]['event_window_s']==[0.,.1] and seen[0]['confirmed_at_timestamp_s']==.2
    observations,_=hand.update(21,.7,[hand_box(380)])
    assert observations[0]['track_id']==2
    passed.append('hand_event_uses_source_seconds_not_frame_count')
    try:hand.update(22,.6,[])
    except ValueError:pass
    else:raise AssertionError('Hand accepted a backwards timestamp')
    passed.append('hand_nonmonotonic_time_rejected')
    frames,features=scenario();frames[0]['observations'][0]['roi_capture_timestamp_s']=99.
    try:run(frames,features)
    except ValueError:pass
    else:raise AssertionError('ROI/source time mismatch accepted')
    passed.append('ROI_capture_time_alignment_required')
    from evaluate_strategy import metrics
    empty=metrics([{'would_auto_settle':False,'exact_bill_match':False,'review_reasons':['unknown']}])
    assert empty['shadow_auto_exact_order_accuracy'] is None
    mixed=metrics([{'would_auto_settle':True,'exact_bill_match':True,'review_reasons':[]},
        {'would_auto_settle':True,'exact_bill_match':False,'review_reasons':[]},
        {'would_auto_settle':False,'exact_bill_match':False,'review_reasons':['unknown']}])
    assert mixed['shadow_auto_exact_order_accuracy']==.5 and mixed['proposed_auto_videos']==2
    passed.append('whole_order_selective_metrics_have_correct_denominators')
    frames,features=scenario(sku=None);d=run(frames,features)
    diag=d['difficulty_diagnostics']
    issue=next(i for i in diag['incidents'] if i['reason']=='no_valid_sku_candidate')
    assert issue['instance_ids']==['P0001'] and issue['evidence_refs'] and issue['event_window_s']
    assert diag['correctness_probability'] is None and diag['difficulty_ground_truth'] is None
    passed.append('difficulty_diagnosis_has_instance_time_and_source_evidence')
    frames,features=scenario();d=run(frames,features)
    assert d['difficulty_diagnostics']['status']=='no_current_gate_triggered'
    assert 'stable high-confidence wrong SKU' in d['difficulty_diagnostics']['unobservable_failure_modes']
    passed.append('unflagged_evidence_never_claims_correctness_or_easy_ground_truth')
    frames,features=scenario();d=run(frames,features)
    assert not d['review_reasons'] and all(i['severity']!='blocking' for i in d['difficulty_diagnostics']['incidents'])
    passed.append('clear_case_diagnostics_do_not_introduce_new_gate')
    from verify_settlement_dimensions import checks as dimension_checks
    passed.extend(dimension_checks())
    from evaluate_strategy import difficulty_metrics
    absent=difficulty_metrics([{'would_auto_settle':False}])
    assert absent['difficult_interception_recall'] is None and absent['eligible_referral_rate'] is None
    assert absent['unaudited_videos']==1
    checked=difficulty_metrics([{'would_auto_settle':False,'audit_requires_manual_review':True},
        {'would_auto_settle':True,'audit_requires_manual_review':True},
        {'would_auto_settle':False,'audit_requires_manual_review':False},
        {'would_auto_settle':True,'audit_requires_manual_review':False}])
    assert checked['difficult_interception_recall']==.5 and checked['eligible_referral_rate']==.5
    assert checked['released_labeled_difficult']==1 and checked['referred_labeled_eligible']==1
    passed.append('difficulty_recall_requires_independent_audit_labels')
    print(json.dumps({'count':len(passed),'passed':passed},indent=2))


def math_diagonal():return float(np.hypot(1280,720))

if __name__=='__main__':main()

