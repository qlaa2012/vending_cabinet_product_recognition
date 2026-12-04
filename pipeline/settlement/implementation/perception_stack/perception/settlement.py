"""Four orthogonal evidence dimensions; scores are not calibrated probabilities.
No ground truth or evaluation labels are accepted by this module.
"""
import math

# Extend only after recurring missed evidence cannot fit these dimensions, or
# conflicts with their evaluation direction; never add a gate for one bad case.
DIMENSIONS = ('session_integrity', 'transaction_attribution', 'sku_identity', 'instance_quantity')
SCORING_DEFAULTS = {
    'dimension_thresholds': dict.fromkeys(DIMENSIONS, .60),
    'settlement_score_weights': dict(zip(DIMENSIONS, (.20, .30, .35, .15))),
    'settlement_score_threshold': .68,
    'sku_score_weights': {'volume': .35, 'consistency': .35, 'coverage': .20, 'match_quality': .10},
    'sku_shape_conflict_penalty': .08, 'sku_shape_uncertain_penalty': .02,
    'sku_difficult_packaging_penalty': .04, 'sku_margin_scale': 200.,
    'return_score_threshold': .70,
    'return_score_weights': {'dwell': .35, 'hand_clearance': .25, 'withdrawal': .25, 'stationarity': .15},
    'action_gap_penalty_max': .25,
    'action_score_weights': {'region_transition': .55, 'hand_comotion': .25,
        'hand_event': .10, 'persistent_outside': .10},
}

# Each failure code has exactly one owner. Observations can support several
# tasks, but a single diagnostic must not create several independent vetoes.
REASON_DIMENSION = {
    **dict.fromkeys(('session_completeness_not_asserted', 'incomplete_video_decode',
        'source_timestamp_fallback', 'sparse_replay_not_release_evidence',
        'oracle_diagnostic_only', 'source_frame_sequence_incomplete'), 'session_integrity'),
    **dict.fromkeys(('outside_origin_unknown', 'take_missing_comotion_support',
        'ambiguous_hand_relation', 'unresolved_return', 'gap_may_hide_action',
        'below_significance_threshold', 'brief_high_confidence_outside_product',
        'initial_outside_candidate', 'weak_object_fragment', 'outside_prefix_explained',
        'inferred_take_from_hand_episode'), 'transaction_attribution'),
    **dict.fromkeys(('no_valid_sku_candidate', 'insufficient_stable_sku_evidence',
        'unstable_detector_shape_stricter_evidence', 'detector_sku_shape_conflict_stricter_evidence',
        'difficult_packaging_stricter_evidence', 'irregular_shape_prior_unvalidated'), 'sku_identity'),
    **dict.fromkeys(('ambiguous_association', 'overlapping_products', 'ambiguous_tracklet_link',
        'same_sku_quantity_not_independently_observed', 'candidate_count_above_v1_scope',
        'repeated_untracked_outside_products', 'no_resolved_product_evidence',
        'unresolved_significant_instances', 'appearance_features_unavailable',
        'offline_tracklet_stitch_used'), 'instance_quantity'),
}


def clip(value):
    return min(1., max(0., float(value)))


def scoring_config(config):
    result = {}
    for key, default in SCORING_DEFAULTS.items():
        value = config.get(key, default)
        if isinstance(default, dict):
            if not isinstance(value, dict) or set(value) - set(default):
                raise ValueError(f'Invalid keys for {key}')
            value = {k: float(v) for k, v in {**default, **value}.items()}
            if any(not math.isfinite(v) or v < 0 for v in value.values()):
                raise ValueError(f'{key} must contain finite nonnegative values')
            if key == 'dimension_thresholds':
                if any(v > 1 for v in value.values()): raise ValueError('Dimension thresholds must be in [0,1]')
            elif sum(value.values()) <= 0:
                raise ValueError(f'{key} must have a positive sum')
        else:
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{key} must be finite and nonnegative')
            if key != 'sku_margin_scale' and value > 1:
                raise ValueError(f'{key} must be in [0,1]')
            if key == 'sku_margin_scale' and value <= 0:
                raise ValueError('sku_margin_scale must be positive')
        result[key] = value
    return result


def weighted(values, weights):
    return sum(values[k] * weights[k] for k in values) / sum(weights.values())


def score_identity(identity, config):
    cfg = scoring_config(config)
    count = identity['winning_votes']
    votes = sorted(identity['vote_counts'].values(), reverse=True)
    runner = max((value for code,value in identity['vote_counts'].items()
                  if code != identity['leading_sku']), default=0)
    accepted = sum(votes)
    # A shared consistency budget prevents support and lead from double counting.
    # A lone vote cannot obtain full consistency merely by having support=1.
    consistency = max(0., (count - runner) / max(1, accepted)) * accepted / (accepted + 1.)
    refs = [r for r in identity['vote_refs'] if r.get('sku_code') == identity['leading_sku']]
    margins = [max(0., float(r['margin'])) for r in refs
        if r.get('margin') is not None and math.isfinite(float(r['margin']))]
    margin_quality = sum(v / (v + cfg['sku_margin_scale']) for v in margins) / len(margins) if margins else 0.
    fragment=identity.get('fragment_match')
    if fragment is not None:
        # Full-score recognition must not fall back to requiring per-frame Top1.
        # Propagated labels are never additional evidence.
        effective=fragment.get('effective_candidate_support',0.) if fragment.get('candidate_sku') else 0.
        compatibility=fragment.get('candidate_compatibility',0.)
        pooled_margin=max(0.,fragment.get('margin') or 0.)
        consistency=compatibility*effective/(effective+1.)
        margin_quality=pooled_margin/(pooled_margin+cfg['sku_margin_scale'])
        count=effective
    values = {'volume': clip(count / max(1, identity['required_votes'])),
        'consistency': clip(consistency), 'coverage': clip(identity['reliable_coverage']),
        'match_quality': margin_quality}
    if fragment is not None:
        values['coverage']=clip(count/max(1,fragment['opportunity_bins']))
    penalty = cfg['sku_shape_conflict_penalty'] if identity['shape_prior_conflict'] else (
        cfg['sku_shape_uncertain_penalty'] if identity['shape_uncertain'] else 0.)
    if identity['difficult_packaging']: penalty += cfg['sku_difficult_packaging_penalty']
    return {'score': clip(weighted(values, cfg['sku_score_weights']) - penalty),
        'components': values, 'penalty': penalty,
        'weights': cfg['sku_score_weights'], 'values_are_probabilities': False}


def score_action(events, outside_rows, config):
    cfg = scoring_config(config)
    transitions = [e for e in events if e['type'] in ('take_candidate', 'return_candidate')]
    last = transitions[-1] if transitions else None
    origin_unknown = any(e['type'] == 'outside_origin_unknown' for e in events)
    roles = [e for e in events if e['type'] in ('initial_outside_candidate', 'weak_object_fragment')]
    if last is None:
        if roles and config.get('action_evidence_revision', True):
            role = roles[-1]
            return {'score': clip(role['action_path_score']), 'hypothesis': role['type'],
                'components': {'contextual_role': role['action_path_score']}, 'hard_reasons': [],
                'basis': role['source'], 'role_is_inferred': True,
                'remaining_risk': role['remaining_risk'], 'gap_penalty': 0.}
        return {'score': 0., 'hypothesis': 'unresolved', 'components': {},
            'hard_reasons': ['outside_origin_unknown'], 'basis': 'no_observed_or_supported_transition'}
    if last['type'] == 'return_candidate':
        values = last.get('return_score_components', {})
        score = float(last.get('return_evidence_score', 0.))
        hypothesis = 'returned_candidate' if score >= cfg['return_score_threshold'] else 'unresolved'
        hard = [] if hypothesis == 'returned_candidate' else ['unresolved_return']
        if origin_unknown:hard.append('outside_origin_unknown')
    else:
        if 'action_path_score' in last:
            values = dict(last['action_path_components'])
            score = float(last['action_path_score'])
        else:
            weights=cfg['action_score_weights']
            signals={'region_transition':1.,'hand_comotion':float(bool(last.get('co_motion_supported'))),
                'hand_event':float(bool(last.get('supporting_hand_events'))),
                'persistent_outside':float(len(outside_rows)>=config['significant_min_samples'])}
            values={k:signals[k]*weights[k]/sum(weights.values()) for k in signals}
            score = sum(values.values())
        hypothesis = 'taken_candidate'
        hard = ['outside_origin_unknown'] if origin_unknown else []
    # Integrate the maximum risk on overlapping raw/clean gaps: one temporal
    # deficit contributes once, including partially overlapping intervals.
    gaps = [(float(e['event_window_s'][0]), float(e['event_window_s'][1]),
        clip(e.get('action_risk_weight',1.))) for e in events
        if e['type'] in ('observation_gap', 'unreliable_observation_gap')]
    times=[e['timestamp_s'] for e in events]+[v for e in events for v in e.get('event_window_s',[])]
    duration=max(1e-6,max(times)-min(times)) if times else 1.
    endpoints=sorted({t for lo,hi,w in gaps for t in (lo,hi)})
    weighted_seconds=sum((b-a)*max((w for lo,hi,w in gaps if lo<b and hi>a),default=0.)
        for a,b in zip(endpoints,endpoints[1:]))
    raw_seconds=sum((b-a) for a,b in zip(endpoints,endpoints[1:]) if any(lo<b and hi>a for lo,hi,w in gaps))
    penalty = cfg['action_gap_penalty_max'] * min(1.,weighted_seconds/duration)
    return {'score': clip(score - penalty), 'hypothesis': hypothesis,
        'components': values, 'gap_penalty': penalty, 'hard_reasons': hard,
        'weighted_gap_seconds':weighted_seconds,'raw_gap_seconds':raw_seconds,
        'basis': last.get('source','terminal_transition'), 'terminal_event_type': last['type'],
        'observed_product_crossing':last.get('observed_product_crossing',last.get('source')=='persistent_product_region_transition')}


def assess_settlement(instances, multiplicity, untracked_groups, reasons, frames, metadata, config, features_available):
    cfg = scoring_config(config)
    hard = {k: [] for k in DIMENSIONS}
    details = {k: [] for k in DIMENSIONS}
    session_fatal = {'session_completeness_not_asserted', 'incomplete_video_decode',
        'sparse_replay_not_release_evidence', 'oracle_diagnostic_only'}
    hard['session_integrity'] = sorted(set(reasons) & session_fatal)
    frame_ids = [f['frame_index'] for f in frames]
    if any(b != a+1 for a,b in zip(frame_ids, frame_ids[1:])):
        hard['session_integrity'].append('source_frame_sequence_incomplete')
    session_score = .80 if metadata.get('timestamp_fallback_frames') else 1.
    if metadata.get('timestamp_fallback_frames'):
        details['session_integrity'].append({'reason':'source_timestamp_fallback','score':.80,
            'fallback_frame_count':len(metadata['timestamp_fallback_frames'])})
    if hard['session_integrity']: session_score = 0.
    items = [i for i in instances if i['significant_outside_evidence']]
    actions = []
    identities = []
    for item in items:
        action = item['action_evidence']
        actions.append((item['instance_id'], action['score']))
        hard['transaction_attribution'].extend(action['hard_reasons'])
        details['transaction_attribution'].append({'instance_id': item['instance_id'], **action})
        # Returned items have zero net quantity and do not need a bill SKU.
        if item['disposition'] == 'taken_candidate':
            identity = item['identity']
            identities.append((item['instance_id'], identity['identity_score']))
            if not identity.get('sku_code'): hard['sku_identity'].append('no_valid_sku_candidate')
            details['sku_identity'].append({'instance_id': item['instance_id'],
                'candidate_sku': identity.get('sku_code'), **identity['score_evidence']})
    quantity_score = 1.
    if not items or (config.get('action_evidence_revision',True) and not any(
        i['disposition'] in ('taken_candidate','returned_candidate') for i in items)):
        hard['instance_quantity'].append('no_resolved_product_evidence')
    for pair in multiplicity:
        if not pair['distinct_simultaneous_evidence']:
            quantity_score = min(quantity_score, .35)
            details['instance_quantity'].append({'reason': 'same_sku_quantity_not_independently_observed',
                'instance_ids': pair['instance_ids'], 'evidence_refs': pair['evidence_refs']})
    for item in items:
        uncertainty = item.get('quantity_uncertainty', {})
        penalty = min(.30, .20 * uncertainty.get('ambiguous_fraction', 0.) +
            (.10 if uncertainty.get('ambiguous_link') else 0.))
        quantity_score = min(quantity_score, 1. - penalty)
        if penalty: details['instance_quantity'].append({'instance_id': item['instance_id'],
            'reason': 'association_uncertainty', 'penalty': penalty})
    sustained = [g for g in untracked_groups if g['significant']]
    clean_groups = [g for g in sustained if g.get('reliable_frame_count', 0) >= config['untracked_min_samples']]
    if clean_groups:
        quantity_score = min(quantity_score, .45)
        details['instance_quantity'].append({'reason': 'repeated_untracked_outside_products',
            'windows': [g['event_window_s'] for g in clean_groups]})
    elif sustained: quantity_score = min(quantity_score, .85)
    if not features_available:
        quantity_score = max(0., quantity_score - .20)
        details['instance_quantity'].append({'reason': 'appearance_features_unavailable', 'penalty': .20})
    if sum(i['disposition'] == 'taken_candidate' for i in items) > config['max_candidate_items']:
        hard['instance_quantity'].append('candidate_count_above_v1_scope')
    # A strong object must not hide another bill-changing weak object.
    scores = {'session_integrity': session_score,
        'transaction_attribution': min((v for _,v in actions), default=0.),
        'sku_identity': min((v for _,v in identities), default=1.),
        'instance_quantity': quantity_score}
    dimensions = {}
    for name in DIMENSIONS:
        fatal = sorted(set(hard[name]))
        score = 0. if fatal else clip(scores[name])
        threshold = cfg['dimension_thresholds'][name]
        passed = not fatal and score >= threshold
        dimensions[name] = {'score': score, 'threshold': threshold, 'passed': passed,
            'status': 'pass' if passed else 'manual_review', 'hard_reasons': fatal,
            'evidence': details[name], 'values_are_probabilities': False}
    total = weighted({k:v['score'] for k,v in dimensions.items()}, cfg['settlement_score_weights'])
    failed = [k for k in DIMENSIONS if not dimensions[k]['passed']]
    score_passed = total >= cfg['settlement_score_threshold']
    return {'schema_version': 'orthogonal-settlement-2.0', 'dimensions': dimensions,
        'weighted_score': total, 'threshold': cfg['settlement_score_threshold'],
        'weights': cfg['settlement_score_weights'], 'failed_dimensions': failed,
        'hard_gate_triggered': any(v['hard_reasons'] for v in dimensions.values()),
        'hard_gate_reasons': sorted({r for v in dimensions.values() for r in v['hard_reasons']}),
        'score_threshold_passed': score_passed, 'would_auto_settle': not failed and score_passed,
        'values_are_probabilities': False, 'thresholds_calibrated': False,
        'instance_aggregation': 'minimum_relevant_instance_score',
        'dimension_contract':'fixed_four_unique_reason_owner',
        'dimension_extension_policy':'recurring_unrepresented_or_direction_conflicting_evidence_only',
        'unmapped_evidence_codes':sorted(set(reasons)-set(REASON_DIMENSION)),
        'unknown_evidence_policy':'diagnostic_only_no_implicit_veto'}
