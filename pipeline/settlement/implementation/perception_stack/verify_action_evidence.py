"""Behavior checks for alternative action paths, using synthetic observations only."""
from copy import deepcopy
import json
import math
import numpy as np
from perception import action_evidence as ae
from perception.settlement import score_action, DIMENSIONS
from perception.strategy import tracklets
from verify_strategy import scenario,run,BASE


def checks():
    passed=[]
    cfg={**BASE['strategy'],**ae.DEFAULTS}
    frames,features=scenario()
    # Occluded product becomes visible outside after its associated hand exits.
    for f in frames:
        if f['frame_index']<4:f['observations']=[]
    frames[4]['hand_events']=[{'type':'exit_cabinet','track_id':1,'timestamp_s':.4}]
    raw=json.dumps(frames,sort_keys=True)
    d=run(frames,features);item=d['instances'][0]
    inferred=[e for e in item['action_chain'] if e.get('observed_product_crossing') is False]
    assert len(inferred)==1 and inferred[0]['related_hand_ids']==[1]
    assert inferred[0]['action_path_score']>=.6 and item['disposition']=='taken_candidate'
    assert d['would_auto_settle'] and item['candidate_quantity']==1
    assert json.dumps(frames,sort_keys=True)==raw
    json.dumps(d,allow_nan=False)
    passed.append('same_hand_exit_and_emergence_form_traceable_alternative_take_without_raw_mutation')
    frames[4]['hand_events'][0]['track_id']=99
    for f in frames:f['hands'][0]['zone']='Z_out'
    d=run(frames,features)
    assert not any(e.get('observed_product_crossing') is False for e in d['instances'][0]['action_chain'])
    assert d['candidate_bill']==[]
    passed.append('unrelated_hand_exit_or_proximity_alone_does_not_fabricate_take')
    frames,features=scenario()
    # A unique weak cabinet prefix is retained without upgrading its confidence.
    for f in frames:
        if f['frame_index']<3:f['observations']=[]
    frames[3]['observations'][0].update(track_id=None,detector_confidence=.2,sku_top1=None)
    fmap={f['frame_index']:f for f in frames}
    parts,untracked=tracklets(frames,features,.35)
    rest,recovered=ae.recover_predecessors(parts,untracked,fmap,math.hypot(1280,720),.35,.15,cfg)
    assert len(recovered)==1 and not rest
    r=parts[0]['rows'][0]
    assert r['detector_confidence']==.2 and not r['_deferred_confirmation']['used_for_sku_vote']
    assert frames[3]['observations'][0]['track_id'] is None
    passed.append('weak_prefix_recovered_by_unique_later_hand_geometry_without_confidence_or_vote_upgrade')
    parts,untracked=tracklets(frames,features,.35)
    competing=deepcopy(parts[0]);competing['track_id']=2
    rest,recovered=ae.recover_predecessors(parts+[competing],untracked,fmap,math.hypot(1280,720),.35,.15,cfg)
    assert not recovered and len(rest)==1
    passed.append('ambiguous_predecessor_candidates_stay_unclaimed')
    rows=[{'timestamp_s':.35,'region':'outside_cabinet_zone','detector_confidence':.2},
          {'timestamp_s':.4,'region':'cabinet_zone','detector_confidence':.9},
          {'timestamp_s':.5,'region':'outside_cabinet_zone','detector_confidence':.9}]
    events=[{'type':'outside_origin_unknown','timestamp_s':.35},
            {'type':'take_candidate','timestamp_s':.5,'source':'persistent_product_region_transition'}]
    ae.origin_interpretation(rows,events,.35,cfg)
    assert events[0]['type']=='outside_prefix_explained'
    passed.append('brief_weak_prefix_does_not_contaminate_later_clean_take')
    rows.insert(0,{'timestamp_s':0.,'region':'outside_cabinet_zone','detector_confidence':.9})
    rows.insert(1,{'timestamp_s':.1,'region':'outside_cabinet_zone','detector_confidence':.9})
    events[0]={'type':'outside_origin_unknown','timestamp_s':0.}
    ae.origin_interpretation(rows,events,.35,cfg)
    assert events[0]['type']=='outside_origin_unknown'
    passed.append('persistent_initial_outside_prefix_not_erased_by_later_observed_take')
    events=[{'type':'take_candidate','timestamp_s':0.,'co_motion_supported':False},
            {'type':'observation_gap','timestamp_s':1.,'event_window_s':[1.,3.],'action_risk_weight':.2},
            {'type':'unreliable_observation_gap','timestamp_s':2.,'event_window_s':[2.,4.],'action_risk_weight':1.},
            {'type':'last_observed','timestamp_s':5.}]
    a=score_action(events,[{},{},{}],cfg)
    assert math.isclose(a['weighted_gap_seconds'],2.2) and a['raw_gap_seconds']==3.
    assert math.isclose(a['gap_penalty'],.25*2.2/5.)
    passed.append('partially_overlapping_gaps_integrate_maximum_risk_once')
    frames,features=scenario()
    for f in frames:
        if f['frame_index'] in (7,8,9):f['observations']=[]
    d=run(frames,features)
    gaps=[e for e in d['instances'][0]['action_chain'] if e['type'].endswith('observation_gap')]
    assert gaps and all(e['action_risk_weight']==.2 for e in gaps)
    assert d['instances'][0]['action_evidence']['gap_penalty']>0
    passed.append('post_take_outside_occlusion_reduces_but_does_not_remove_gap_risk')
    frames,features=scenario()
    for f in frames:f['observations'][0]['region']='outside_cabinet_zone';f['hands']=[]
    d=run(frames,features)
    assert d['instances'][0]['disposition']=='initial_outside_candidate'
    assert not d['would_auto_settle'] and d['candidate_bill']==[]
    assert d['instances'][0]['transaction_role']['remaining_risk']
    passed.append('initial_state_context_has_explicit_risk_and_is_not_current_purchase')
    frames,features=scenario()
    for f in frames:
        f['timestamp_s']+=2.
        f['hands']=[]
        f['observations'][0]['region']='outside_cabinet_zone'
    d=run(frames,features)
    assert d['instances'][0]['disposition']=='unresolved'
    assert 'outside_origin_unknown' in d['settlement_assessment']['dimensions']['transaction_attribution']['hard_reasons']
    passed.append('sustained_later_unexplained_product_retains_action_uncertainty')
    frames,features=scenario(sku=None);frames=frames[:6]
    for f in frames:
        f['timestamp_s']+=2.;f['hands']=[];f['observations'][0]['region']='outside_cabinet_zone'
    d=run(frames,features)
    assert d['instances'][0]['disposition']=='weak_object_fragment'
    assert d['instances'][0]['candidate_quantity']==0 and not d['would_auto_settle']
    passed.append('short_unidentified_fragment_gets_soft_role_not_an_independent_zero_order_proof')
    frames,features=scenario();cfg2=deepcopy(BASE)
    cfg2['strategy']['action_evidence_revision']=False
    d=run(frames,features,cfg2)
    assert not d['deferred_predecessor_recoveries'] and not d['action_evidence_revision']
    assert set(d['settlement_assessment']['dimensions'])==set(DIMENSIONS)
    assert not any(e.get('observed_product_crossing') is False for i in d['instances'] for e in i['action_chain'])
    passed.append('revision_switch_preserves_fixed_four_dimensions_and_legacy_action_path')
    frames,features=scenario()
    for f in frames:
        f['hands']=[]
        if f['frame_index'] in (7,8,9):f['observations']=[]
        elif f['frame_index']==10:
            f['observations'][0]['association']={'appearance_cosine':.8,'ambiguous':False}
    d=run(frames,features)
    gaps=[e for e in d['instances'][0]['action_chain'] if e['type'].endswith('observation_gap')]
    assert gaps and all(e['gap_action_risk']=='post_take_appearance_reconnection' for e in gaps)
    assert all(e['action_risk_weight']==.25 for e in gaps)
    assert d['would_auto_settle']
    frames[10]['observations'][0]['association']['appearance_cosine']=.2
    d=run(frames,features)
    gaps=[e for e in d['instances'][0]['action_chain'] if e['type'].endswith('observation_gap')]
    assert all(e['action_risk_weight']==1. for e in gaps)
    passed.append('short_outside_appearance_reconnection_is_soft_continuity_without_SKU_or_hand_assumption')
    ae.validate_config(cfg)
    for name,value in [('action_safe_gap_weight',-1.),('action_reconnected_gap_max_s',float('nan')),
                       ('action_hand_inference','yes'),('fragment_max_samples',1.5)]:
        try:ae.validate_config({**cfg,name:value})
        except ValueError:pass
        else:raise AssertionError('Invalid action config accepted')
    passed.append('invalid_action_switches_intervals_and_risk_weights_are_rejected')
    return passed

if __name__=='__main__':
    p=checks();print(json.dumps({'count':len(p),'passed':p},indent=2))
