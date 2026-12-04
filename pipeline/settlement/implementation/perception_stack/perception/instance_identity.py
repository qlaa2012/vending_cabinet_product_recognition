"""Recognize SKU only after physical instances have been grouped.

Raw per-frame predictions are never overwritten. Scores are distances, not
probabilities. All gallery scores are pooled; correlated frames share a time bin.
"""
import math
from collections import Counter
import numpy as np

DEFAULTS = {'enabled': True, 'temporal_bin_seconds': .2, 'trim_fraction': .1,
            'min_anchors': 2, 'max_anchors_per_instance': 32, 'aggregation': 'weighted_median'}


def settings(config):
    cfg = {**DEFAULTS, **config.get('instance_identity', {})}
    if cfg['aggregation'] not in ('weighted_median','trimmed_mean'):
        raise ValueError('Unknown identity aggregation')
    if not isinstance(cfg['enabled'], bool):
        raise ValueError('instance_identity.enabled must be boolean')
    if not math.isfinite(cfg['temporal_bin_seconds']) or cfg['temporal_bin_seconds'] <= 0:
        raise ValueError('Identity temporal bins must be finite and positive')
    if not 0 <= cfg['trim_fraction'] < .5:
        raise ValueError('Identity trim_fraction must be in [0,.5)')
    for key in ('min_anchors', 'max_anchors_per_instance'):
        if isinstance(cfg[key], bool) or int(cfg[key]) != cfg[key] or cfg[key] < 1:
            raise ValueError('Invalid identity '+key)
    if cfg['max_anchors_per_instance'] < cfg['min_anchors']:
        raise ValueError('Identity maximum anchors below minimum')
    return cfg


class InstanceIdentity:
    def __init__(self, matcher, config):
        self.matcher = matcher
        self.cfg = settings(config)
        self.high = config['tracking']['high_confidence']
        self.min_score = config['inference']['sku_min_score']
        self.min_margin = config['inference']['sku_min_margin']
        self.support_scale = float(config.get('strategy',{}).get('sku_margin_scale',200.))
        if not np.isfinite(self.support_scale) or self.support_scale<=0:
            raise ValueError('SKU candidate support scale must be positive')

    def resolve(self, rows):
        bins = {}; excluded = Counter(); eligible_bins = set()
        for row in rows:
            # Region policy is unchanged: cabinet-only crops cannot identify a purchase.
            if row['region'] != 'outside_cabinet_zone':
                excluded['not_outside'] += 1; continue
            time_bin = math.floor(row['timestamp_s']/self.cfg['temporal_bin_seconds'] + 1e-8)
            eligible_bins.add(time_bin)
            if (row.get('association_ambiguous') or row.get('overlap_warning') or
                    row.get('near_region_boundary') or
                    row.get('detector_confidence', 0) < self.high):
                excluded['unreliable_or_overlapping_observation'] += 1; continue
            raw = row.get('_feature')
            if raw is None:
                excluded['missing_feature'] += 1; continue
            vector = np.asarray(raw, dtype=float)
            if (vector.shape != (self.matcher.gallery.shape[1],) or
                    not np.isfinite(vector).all() or np.linalg.norm(vector) <= 1e-8):
                excluded['invalid_feature'] += 1; continue
            # Select one crop per bin without looking at any SKU prediction.
            box = row['bbox_xyxy']; area = max(1, (box[2]-box[0])*(box[3]-box[1]))
            quality = (float(row['detector_confidence']), area, -row['frame_index'])
            if time_bin not in bins or quality > bins[time_bin][0]:
                bins[time_bin] = (quality, row, vector)
        chosen = [bins[k] for k in sorted(bins)]
        if len(chosen) > self.cfg['max_anchors_per_instance']:
            positions = np.linspace(0, len(chosen)-1, self.cfg['max_anchors_per_instance']).round().astype(int)
            chosen = [chosen[i] for i in positions]
        result = {'method': 'instance_first_full_gallery_scores',
            'association_uses_sku': False, 'values_are_probabilities': False,
            'raw_frame_predictions_preserved': True, 'anchor_count': len(chosen),
            'opportunity_bins': len(eligible_bins)*len(chosen)/max(1,len(bins)),
            'source_opportunity_bins':len(eligible_bins), 'available_anchor_bins':len(bins),
            'coverage_policy':'sampled_anchors_scaled_to_source_bin_coverage',
            'excluded_observations': dict(excluded),
            'min_anchors': self.cfg['min_anchors'], 'anchors': [],
            'candidate_sku': None, 'raw_candidate_sku': None,
            'score': None, 'margin': None, 'evidence_vote_counts': {},
            'status': 'no_reliable_anchors', 'candidate_scores': []}
        if not chosen:
            return result
        all_scores = self.matcher.score(np.stack([x[2] for x in chosen]), metric='mahalanobis')
        order = np.argsort(-all_scores, axis=1, kind='stable')
        votes = Counter(); anchors = []
        for i, (_, row, _) in enumerate(chosen):
            first, second = order[i, :2]
            code = str(self.matcher.codes[first]); score = float(all_scores[i, first])
            margin = float(all_scores[i, first]-all_scores[i, second])
            passed = score >= self.min_score and margin >= self.min_margin
            evidence_weight = max(0., min(1., float(row.get('candidate_evidence_weight', 1.))))
            if passed: votes[code] += evidence_weight
            anchors.append({'frame_index': row['frame_index'], 'timestamp_s': row['timestamp_s'],
                'detection_index': row['detection_index'], 'crop': row.get('crop'),
                'sku_code': code if passed else None, 'raw_sku': code,
                'raw_score': score, 'margin': margin, 'evidence_weight': evidence_weight,
                'detector_confidence': row.get('detector_confidence')})
        weights = np.asarray([a['evidence_weight'] for a in anchors])
        pooled = np.empty(all_scores.shape[1], dtype=float)
        trim = int(len(chosen)*self.cfg['trim_fraction'])
        for j in range(all_scores.shape[1]):
            ix = np.argsort(all_scores[:, j], kind='stable')
            ix = ix[trim:len(ix)-trim] if trim else ix
            if self.cfg['aggregation'] == 'weighted_median':
                ix = np.argsort(all_scores[:, j], kind='stable')
                total = weights[ix].sum()
                pooled[j] = all_scores[ix[np.searchsorted(np.cumsum(weights[ix]),total/2)],j] if total > 0 else -np.inf
            else:
                pooled[j] = np.average(all_scores[ix, j], weights=weights[ix]) if weights[ix].sum() > 0 else -np.inf
        ranking = np.argsort(-pooled, kind='stable')
        first, second = ranking[:2]
        code = str(self.matcher.codes[first]); score = float(pooled[first])
        margin = float(pooled[first]-pooled[second]) if np.isfinite(score) else None
        enough = len(chosen) >= self.cfg['min_anchors']
        passed = enough and np.isfinite(score) and score >= self.min_score and margin >= self.min_margin
        relative_support=[]
        for i, anchor in enumerate(anchors):
            selected_score=float(all_scores[i, first])
            anchor['selected_candidate_score'] = selected_score
            # Continuous compatibility with the winning candidate, including
            # candidates ranked second in a frame. This is not a probability.
            gap=max(0.,anchor['raw_score']-selected_score)
            compatibility=float(np.exp(-gap/self.support_scale))
            absolute_quality=min(1.,abs(self.min_score)/max(abs(selected_score),1e-8)) if selected_score<self.min_score else 1.
            support=anchor['evidence_weight']*compatibility*absolute_quality
            anchor['selected_candidate_support']=support
            relative_support.append(support)
        result['effective_candidate_support']=float(sum(relative_support))
        result['candidate_compatibility']=float(sum(relative_support)/max(1e-8,weights.sum()))
        result.update(candidate_sku=code if passed else None, raw_candidate_sku=code,
            score=score if np.isfinite(score) else None, margin=margin,
            anchors=anchors, evidence_vote_counts=dict(votes),
            status='candidate_supported' if passed else 'insufficient_anchors' if not enough else 'low_similarity_or_margin',
            candidate_scores=[{'sku':str(self.matcher.codes[j]), 'score':float(pooled[j])}
                              for j in ranking[:5] if np.isfinite(pooled[j])],
            aggregation=self.cfg['aggregation']+'_of_per_SKU_negative_squared_mahalanobis',
            score_is_probability=False)
        return result
