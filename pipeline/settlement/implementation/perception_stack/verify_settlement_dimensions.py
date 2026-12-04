"""Behavioral checks for independent evidence dimensions, without models or labels."""
from copy import deepcopy
import json
import math
from pathlib import Path
from perception.settlement import DIMENSIONS, REASON_DIMENSION, scoring_config, score_action, assess_settlement


def checks():
    from verify_strategy import scenario, run, BASE, PRIORS
    from perception.strategy import build_strategy
    passed=[]
    def dimension(decision,name):return decision['settlement_assessment']['dimensions'][name]
    def build(frames,features,cfg=None,metadata=None):
        cfg=deepcopy(cfg or BASE);cfg['strategy']['session_complete']=True
        tids={o['track_id'] for f in frames for o in f['observations'] if o.get('track_id') is not None}
        return build_strategy(frames,[{'track_id':t,'review_reasons':[]} for t in sorted(tids)],
            PRIORS,cfg,features,metadata or {'reported_frame_count_matches':True})
    frames,features=scenario()
    for f in frames:f['hands']=[]
    d=run(frames,features)
    assert d['would_auto_settle'],d['review_reasons']
    assert dimension(d,'transaction_attribution')['score']==.65
    assert 'take_missing_comotion_support' not in d['review_reasons']
    passed.append('region_and_persistence_accumulate_without_hand_veto')
    frames,features=scenario(sku='B',shape='Flat_Pack')
    for f in frames:
        if f['frame_index'] not in (4,6,8):f['observations'][0]['sku_top1']=None
    d=run(frames,features)
    assert not d['instances'][0]['identity']['stable_evidence_thresholds_met']
    assert d['instances'][0]['identity']['winning_votes']==3
    assert d['would_auto_settle'],d['review_reasons']
    passed.append('three_difficult_packaging_votes_accumulate_without_old_four_vote_veto')
    frames,features=scenario()
    for f in frames:
        if f['frame_index']>=4:
            f['observations'][0]['sku_top1']='A' if (f['frame_index']//2)%2 else 'B'
    d=run(frames,features)
    assert not dimension(d,'sku_identity')['passed'] and not d['would_auto_settle']
    assert all(dimension(d,k)['passed'] for k in DIMENSIONS if k!='sku_identity')
    passed.append('conflicting_SKU_candidates_fail_only_identity_dimension')
    frames,features=scenario(two=True)
    for f in frames:
        if f['frame_index']!=4:f['observations'][1]['sku_top1']=None
    d=run(frames,features)
    assert not dimension(d,'sku_identity')['passed'] and not d['would_auto_settle']
    assert dimension(d,'sku_identity')['score']==min(i['identity']['identity_score'] for i in d['instances'])
    passed.append('strong_instance_cannot_average_away_weak_bill_item')
    frames,features=scenario();d=run(frames,features)
    keys={k:dimension(d,k)['score'] for k in DIMENSIONS}
    missing=build(frames,features,metadata={'reported_frame_count_matches':False})
    assert not dimension(missing,'session_integrity')['passed']
    assert all(dimension(missing,k)['score']==keys[k] for k in DIMENSIONS if k!='session_integrity')
    passed.append('decode_failure_changes_session_dimension_only')
    fallback=build(frames,features,metadata={'timestamp_fallback_frames':[2],'reported_frame_count_matches':True})
    assert fallback['would_auto_settle'] and dimension(fallback,'session_integrity')['score']==.8
    passed.append('monotonic_fps_fallback_is_bounded_session_penalty')
    nofeatures=run(frames,{})
    assert dimension(nofeatures,'session_integrity')['score']==1.
    assert dimension(nofeatures,'instance_quantity')['score']==.8
    passed.append('missing_appearance_affects_quantity_not_source_integrity')
    frames,features=scenario()
    for f in frames:
        if f['frame_index'] in (7,8):f['observations']=[]
    d=run(frames,features)
    assert dimension(d,'session_integrity')['score']==1.
    assert d['would_auto_settle'],d['review_reasons']
    assert d['instances'][0]['action_evidence']['gap_penalty']>0
    passed.append('detection_gap_is_soft_action_evidence_when_source_frames_complete')
    frames,features=scenario(kind='return',sku=None);d=run(frames,features)
    assert d['settlement_proposal']==[] and d['would_auto_settle']
    assert dimension(d,'sku_identity')['score']==1.
    passed.append('confirmed_zero_net_return_does_not_require_SKU_identity')
    frames,features=scenario(kind='return')
    for f in frames:
        if f['frame_index']>=12:f['hands'][0]['track_id']=99
    d=run(frames,features)
    event=next(e for e in d['instances'][0]['action_chain'] if e['type']=='return_candidate')
    assert not event['observed_hand_withdrawal']
    assert event['return_evidence_score']>=.70 and d['would_auto_settle'],event
    passed.append('return_aggregates_alternative_evidence_without_withdrawal_AND_gate')
    events=[{'type':'take_candidate','timestamp_s':1.,'co_motion_supported':True},
        {'type':'return_candidate','timestamp_s':2.,'return_evidence_score':1.,'return_score_components':{}},
        {'type':'take_candidate','timestamp_s':3.,'co_motion_supported':False},
        {'type':'last_observed','timestamp_s':4.}]
    action=score_action(events,[{}, {}, {}],{**BASE['strategy']})
    assert action['hypothesis']=='taken_candidate' and action['score']==.65
    passed.append('terminal_take_not_overruled_by_an_earlier_return')
    # An unexplained later outside arrival remains an explicit origin deficit.
    frames,features=scenario()
    for f in frames:
        f['hands']=[]
        f['timestamp_s']+=2.
        f['observations'][0]['region']='outside_cabinet_zone'
    cfg=deepcopy(BASE);cfg['strategy']['dimension_thresholds']=dict.fromkeys(DIMENSIONS,0.)
    cfg['strategy']['settlement_score_threshold']=0.
    d=run(frames,features,cfg)
    assert not d['would_auto_settle'] and d['settlement_assessment']['hard_gate_triggered']
    passed.append('hard_origin_deficit_cannot_be_compensated_by_total_score')
    frames,features=scenario();cfg=deepcopy(BASE);cfg['strategy']['settlement_score_threshold']=.99
    d=run(frames,features,cfg)
    assert not d['would_auto_settle'] and not d['settlement_assessment']['failed_dimensions']
    assert d['review_reasons']==['aggregate_settlement_score_below_threshold']
    passed.append('order_total_threshold_applies_after_all_dimension_floors')
    cfg=deepcopy(BASE);cfg['strategy']['settlement_score_weights']={'sku_identity':1.}
    d=run(frames,features,cfg)
    assert set(d['settlement_assessment']['weights'])==set(DIMENSIONS)
    passed.append('partial_weight_override_merges_defaults')
    for changes in [
        {'settlement_score_weights':dict.fromkeys(DIMENSIONS,0.)},
        {'settlement_score_weights':{'sku_identity':-1.}},
        {'dimension_thresholds':{'sku_identity':float('nan')}},
        {'settlement_score_threshold':float('inf')},
        {'sku_score_weights':{'unknown':1.}},
        {'settlement_score_weights':{'sku_identity':float('nan')}}]:
        try:scoring_config(changes)
        except ValueError:pass
        else:raise AssertionError(f'Invalid scoring configuration accepted: {changes}')
    passed.append('invalid_nan_negative_zero_or_unknown_scoring_configuration_rejected')
    frames,features=scenario(sku=None);d=run(frames,features)
    diag=d['difficulty_diagnostics']
    blocks=[i for i in diag['incidents'] if i['severity']=='blocking']
    assert len({i['category'] for i in blocks})==len(blocks)
    assert all(i['reason'] in d['review_reasons'] for i in blocks)
    assert not any(i['severity']=='blocking' and i['reason']=='no_valid_sku_candidate' for i in diag['incidents'])
    assert set(d['review_reasons'])<={k+'_below_threshold' for k in DIMENSIONS}|{'aggregate_settlement_score_below_threshold'}
    assert d['candidate_bill']==[] and d['settlement_proposal'] is None
    passed.append('one_block_per_information_dimension_with_raw_evidence_advisory')
    frames,features=scenario();raw=json.dumps(frames,sort_keys=True)
    d=run(frames,features)
    assert raw==json.dumps(frames,sort_keys=True)
    json.dumps(d,allow_nan=False)
    assert not d['automatic_release_enabled'] and d['mode']=='shadow' and d['final_settlement'] is None
    passed.append('raw_evidence_alignment_and_shadow_mode_preserved')
    frames,features=scenario();d=run(frames,features)
    args=(d['instances'],d['same_sku_multiplicity_checks'],d['untracked_outside_observations'])
    known=set(d['evidence_reason_codes'])
    baseline=assess_settlement(*args,known,frames,{'reported_frame_count_matches':True},BASE['strategy'],True)
    unknown=assess_settlement(*args,known|{'new_unclassified_signal'},frames,
        {'reported_frame_count_matches':True},BASE['strategy'],True)
    assert unknown['dimensions']==baseline['dimensions']
    assert unknown['would_auto_settle']==baseline['would_auto_settle']
    assert unknown['weighted_score']==baseline['weighted_score']
    assert 'new_unclassified_signal' in unknown['unmapped_evidence_codes']
    assert unknown['unknown_evidence_policy']=='diagnostic_only_no_implicit_veto'
    passed.append('unknown_signal_remains_visible_without_a_fifth_gate')
    assert set(unknown['dimensions'])==set(DIMENSIONS) and len(DIMENSIONS)==4
    assert all(owner in DIMENSIONS for owner in REASON_DIMENSION.values())
    assert not (known-set(REASON_DIMENSION)),known-set(REASON_DIMENSION)
    try:scoring_config({'dimension_thresholds':{'new_dimension':.5}})
    except ValueError:pass
    else:raise AssertionError('Unexpected fifth dimension accepted')
    passed.append('fixed_four_dimensions_and_single_diagnostic_owner_contract')
    events=[{'type':'take_candidate','timestamp_s':0.,'co_motion_supported':False},
        {'type':'observation_gap','timestamp_s':3.,'event_window_s':[1.,3.]},
        {'type':'unreliable_observation_gap','timestamp_s':4.,'event_window_s':[2.,4.]},
        {'type':'last_observed','timestamp_s':5.}]
    action=score_action(events,[{}, {}, {}],BASE['strategy'])
    assert math.isclose(action['gap_penalty'],.25*3/5),action
    merged=[events[0],{'type':'observation_gap','timestamp_s':4.,'event_window_s':[1.,4.]},events[-1]]
    assert score_action(merged,[{}, {}, {}],BASE['strategy'])['gap_penalty']==action['gap_penalty']
    passed.append('overlapping_detection_gaps_share_one_union_penalty')
    frames,features=scenario(kind='return')
    for f in frames:
        if f['frame_index']<4:f['observations'][0]['region']='outside_cabinet_zone'
    d=run(frames,features)
    assert d['instances'][0]['disposition']=='returned_candidate'
    assert 'outside_origin_unknown' in dimension(d,'transaction_attribution')['hard_reasons']
    assert not d['would_auto_settle']
    passed.append('outside_first_return_preserves_unknown_transaction_origin')
    cfg=deepcopy(BASE['strategy'])
    cfg['action_score_weights']={'region_transition':.6,'hand_comotion':.2,'hand_event':.1,'persistent_outside':.1}
    action=score_action([events[0],events[-1]],[{}, {}, {}],cfg)
    assert math.isclose(action['score'],.7),action
    passed.append('configured_action_weights_control_accumulated_evidence')
    return passed


if __name__=='__main__':
    result=checks();print(json.dumps({'count':len(result),'passed':result},indent=2))
