"""Trace dimension failures without turning diagnostics into extra vetoes."""
from collections import Counter
from .settlement import DIMENSIONS, REASON_DIMENSION

EVENT_TYPES = {
    'outside_origin_unknown': {'outside_origin_unknown'},
    'take_missing_comotion_support': {'take_candidate'},
    'ambiguous_hand_relation': {'take_candidate', 'return_candidate'},
    'unresolved_return': {'return_candidate'},
    'gap_may_hide_action': {'observation_gap', 'unreliable_observation_gap'},
}


def category(reason):
    if reason.endswith('_below_threshold') and reason[:-16] in DIMENSIONS:
        return reason[:-16]
    if reason=='aggregate_settlement_score_below_threshold':return 'aggregate_confidence'
    return REASON_DIMENSION.get(reason, 'other_evidence')


def build_difficulty(report):
    incidents=[]
    for instance in report['instances']:
        for reason in instance.get('evidence_reason_codes', instance.get('warnings', [])):
            events=[e for e in instance['action_chain'] if e['type'] in EVENT_TYPES.get(reason,set())]
            refs=[r for e in events for r in e.get('evidence_refs',[])]
            if reason in ('no_valid_sku_candidate','insufficient_stable_sku_evidence'):
                refs=instance['identity']['vote_refs']
            if not refs:refs=instance['observation_refs']
            times=[r['timestamp_s'] for r in refs if 'timestamp_s' in r]
            incidents.append({'severity':'advisory','category':category(reason),'reason':reason,
                'instance_ids':[instance['instance_id']],'track_ids':instance['track_ids'],
                'event_window_s':[min(times),max(times)] if times else
                    [instance['first_timestamp_s'],instance['last_timestamp_s']],
                'evidence_refs':refs[:12],'evidence_ref_count':len(refs),
                'evidence_refs_truncated':len(refs)>12})
    for pair in report['same_sku_multiplicity_checks']:
        if not pair['distinct_simultaneous_evidence']:
            incidents.append({'severity':'advisory','category':'instance_quantity',
                'reason':'same_sku_quantity_not_independently_observed',
                'instance_ids':pair['instance_ids'],'event_window_s':None,
                'evidence_refs':pair['evidence_refs']})
    for group in report['untracked_outside_observations']:
        if group['significant']:
            incidents.append({'severity':'advisory','category':'instance_quantity',
                'reason':'repeated_untracked_outside_products','instance_ids':[],
                'event_window_s':group['event_window_s'],'evidence_refs':group['evidence_refs'][:12]})
    assessment=report['settlement_assessment']
    for name,dimension in assessment['dimensions'].items():
        if dimension['passed']:continue
        related=[i for i in incidents if i['category']==name]
        refs=[r for i in related for r in i['evidence_refs']]
        incidents.append({'severity':'blocking','category':name,'reason':name+'_below_threshold',
            'score':dimension['score'],'threshold':dimension['threshold'],
            'hard_reasons':dimension['hard_reasons'],
            'instance_ids':sorted({v for i in related for v in i['instance_ids']}),
            'event_window_s':None,'evidence_refs':refs[:12],
            'evidence_ref_count':len(refs),'scope':'one_aggregate_dimension'})
    if not assessment['score_threshold_passed']:
        incidents.append({'severity':'blocking','category':'aggregate_confidence',
            'reason':'aggregate_settlement_score_below_threshold',
            'instance_ids':[],'event_window_s':None,'evidence_refs':[],
            'score':assessment['weighted_score'],'threshold':assessment['threshold']})
    categories=Counter(i['category'] for i in incidents if i['severity']=='blocking')
    blocking=not assessment['would_auto_settle']
    return {'schema_version':'difficulty-evidence-2.0',
        'status':'review_required_by_evidence' if blocking else 'no_current_gate_triggered',
        'priority':'manual_review' if blocking else 'shadow_proposal_for_evaluation',
        'difficulty_ground_truth':None,'correctness_probability':None,
        'decision_unit':'whole_order','source_video':report['source_video'],
        'roi_reference_root':report['roi_reference_root'],
        'blocking_reasons':report['review_reasons'],'blocking_category_counts':dict(categories),
        'dimension_scores':{k:v['score'] for k,v in assessment['dimensions'].items()},
        'incidents':incidents,
        'interpretation':'Raw evidence is advisory; only aggregate dimensions and the total score decide referral.',
        'unobservable_failure_modes':['completely undetected item',
            'stable high-confidence wrong SKU','consistent instance merge or split without visible contradiction'],
        'metric_priority':['automatic_exact_order_accuracy','wrong_auto_orders','participation'],
        'thresholds_calibrated':False}
