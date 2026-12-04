"""Independent image-motion evidence. No masking, new weights, or SKU decisions.

YOLO backbone features are sampled in the existing forward pass. Learned cosine
changes are combined with locally normalized structural/chromatic differences.
Sparse background LK + RANSAC compensates camera motion; invalid alignment, cuts,
missing features and insufficient texture produce UNKNOWN, never static evidence.
All thresholds are engineering starting points and scores are NOT probabilities.
"""
from collections import deque
import math
import cv2
import numpy as np

DEFAULTS = {
    'enabled': True, 'mode': 'shadow', 'feature_layer': 4,
    'analysis_width': 480, 'feature_width': 120, 'feature_channels': 64,
    'reference_seconds': [0.10, 0.40], 'max_gap_seconds': 0.6,
    'max_reference_frames': 48, 'min_background_points': 12,
    'min_inlier_ratio': 0.60, 'min_spatial_cells': 4,
    'max_camera_shift_fraction': 0.08, 'max_camera_rotation_degrees': 4.,
    'max_camera_scale_change': 0.04, 'cut_mean_difference': 0.28,
    'structure_threshold': 0.18, 'learned_threshold': 0.10,
    'active_pixel_fraction': 0.03, 'min_box_pixels': 25,
    'min_valid_fraction': 0.80, 'min_track_samples': 8,
    'static_confirm_seconds': 1.2, 'active_memory_seconds': 2.0,
    'active_score': 0.28, 'static_score': 0.08,
    'max_background_penalty': 0.65, 'hand_protection_seconds': 0.5,
}

def motion_config(cfg=None):
    values = dict(DEFAULTS, **(cfg or {}))
    if values['mode'] not in ('off', 'shadow', 'soft'):
        raise ValueError('visual_motion.mode must be off, shadow or soft')
    if not values['enabled']: values['mode'] = 'off'
    for key in ('analysis_width', 'feature_width', 'max_reference_frames',
                'feature_channels', 'min_background_points', 'min_spatial_cells', 'min_box_pixels', 'min_track_samples'):
        if isinstance(values[key], bool) or int(values[key]) != values[key] or values[key] < 1:
            raise ValueError('Invalid visual motion integer: ' + key)
    if isinstance(values['feature_layer'],bool) or int(values['feature_layer'])!=values['feature_layer'] or values['feature_layer']<0:
        raise ValueError('visual_motion.feature_layer must be a nonnegative integer')
    if values['analysis_width'] < 32 or values['feature_width'] < 8:
        raise ValueError('Motion feature resolutions are too small')
    for key in ('max_gap_seconds', 'static_confirm_seconds', 'active_memory_seconds',
                'structure_threshold', 'learned_threshold', 'active_pixel_fraction',
                'max_camera_shift_fraction', 'max_camera_rotation_degrees',
                'max_camera_scale_change', 'cut_mean_difference'):
        if not math.isfinite(values[key]) or values[key] <= 0:
            raise ValueError('Invalid visual motion value: ' + key)
    for key in ('min_inlier_ratio', 'min_valid_fraction', 'active_score', 'static_score', 'max_background_penalty'):
        if not math.isfinite(values[key]) or not 0 <= values[key] <= 1:
            raise ValueError('Invalid visual motion fraction: ' + key)
    if not math.isfinite(values['hand_protection_seconds']) or values['hand_protection_seconds']<0:
        raise ValueError('Invalid hand_protection_seconds')
    refs = sorted(set(float(x) for x in values['reference_seconds']))
    if not refs or any(not math.isfinite(x) or x <= 0 or x > values['max_gap_seconds'] for x in refs):
        raise ValueError('Motion reference lags must fit max_gap_seconds')
    if values['static_score'] >= values['active_score']:
        raise ValueError('Motion static_score must be below active_score')
    values['reference_seconds'] = refs
    return values


class BackboneFeatureTap:
    """Temporary hook on a single existing YOLO layer; no additional forward pass."""
    def __init__(self, detector, cfg):
        self.cfg = motion_config(cfg); self.detector = detector
        self.maps = []; self.handle = None; self.projection = None

    def __enter__(self):
        if self.cfg['mode'] == 'off': return self
        predictor = getattr(self.detector, 'predictor', None)
        active = getattr(getattr(predictor, 'model', None), 'model', None)
        layers = getattr(active if active is not None else getattr(self.detector, 'model', None), 'model', None)
        layer = int(self.cfg['feature_layer'])
        if layers is None or not 0 <= layer < len(layers):
            raise ValueError('Invalid visual_motion.feature_layer for this detector')
        def capture(module, inputs, output):
            import torch.nn.functional as F
            if not hasattr(output, 'ndim') or output.ndim != 4:
                raise ValueError('Motion feature layer must return BCHW tensor')
            # Pool only downwards. Keep padding until source geometry is known.
            h, w = output.shape[-2:]; factor = min(1., self.cfg['feature_width'] / max(h, w))
            pooled = F.adaptive_avg_pool2d(output.detach().float(), (max(1, round(h*factor)), max(1, round(w*factor))))
            # Fixed signed projection preserves channel differences at bounded cost.
            # Local RNG does not alter training/inference global random state.
            channels = pooled.shape[1]; target = min(channels, self.cfg['feature_channels'])
            if channels > target:
                import torch
                if self.projection is None:
                    rng = np.random.default_rng(20261125)
                    matrix = rng.choice(np.array([-1., 1.], np.float32), (target, channels))/math.sqrt(target)
                    self.projection = torch.from_numpy(matrix).to(pooled.device)
                pooled = F.conv2d(pooled, self.projection[:, :, None, None])
            self.maps.extend(pooled.cpu().numpy())
        self.handle = layers[layer].register_forward_hook(capture)
        return self

    def take(self, shapes):
        if self.cfg['mode'] == 'off': return [None for _ in shapes]
        if len(self.maps) < len(shapes):
            raise RuntimeError('YOLO feature hook did not capture every source frame')
        # First predict may include an internal warmup forward. Use the final batch.
        maps = self.maps[-len(shapes):]; result = []
        for feature, (height, width) in zip(maps, shapes):
            _, h, w = feature.shape; ratio = min(w / width, h / height)
            content_w, content_h = max(1, round(width*ratio)), max(1, round(height*ratio))
            x, y = max(0, (w-content_w)//2), max(0, (h-content_h)//2)
            feature = feature[:, y:y+content_h, x:x+content_w].transpose(1, 2, 0).copy()
            feature /= np.maximum(np.linalg.norm(feature, axis=2, keepdims=True), 1e-6)
            result.append(feature)
        return result

    def __exit__(self, *args):
        if self.handle is not None: self.handle.remove()
        self.maps.clear()


def warp_features(features, matrix, size):
    # OpenCV builds have different maximum supported channel counts.
    parts = []
    for start in range(0, features.shape[2], 64):
        part = cv2.warpAffine(np.ascontiguousarray(features[:, :, start:start+64]), matrix, size)
        parts.append(part[:, :, None] if part.ndim == 2 else part)
    return np.concatenate(parts, axis=2)


def structural_features(image):
    """Suppress smooth multiplicative lighting using log local normalization."""
    bgr = image.astype(np.float32)/255.
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    log_gray = np.log(gray + 0.03)
    local = log_gray - cv2.GaussianBlur(log_gray, (0, 0), 3.)
    energy = np.sqrt(cv2.GaussianBlur(local*local, (0, 0), 3.) + .015)
    norm = np.clip(local/energy, -2., 2.)/2.
    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)/4.
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)/4.
    total = bgr.sum(axis=2) + .09
    chroma = (bgr+.03)/total[..., None]
    return gray, np.dstack((norm, gx, gy, chroma)).astype(np.float32)


class VisualMotion:
    def __init__(self, cfg=None):
        self.cfg = motion_config(cfg); self.history = deque(); self.previous = None
        self.last_frame = -1; self.last_time = -math.inf; self.last_maps = None

    def _alignment(self, older, gray, mask):
        cfg = self.cfg; identity = np.array([[1.,0.,0.],[0.,1.,0.]], np.float32)
        points = cv2.goodFeaturesToTrack(older['gray'], maxCorners=450, qualityLevel=.015,
                                       minDistance=7, mask=older['mask'], blockSize=7)
        if points is None or len(points) < cfg['min_background_points']:
            return identity, {'reliable': False, 'reason': 'insufficient_background_texture'}
        new, status, _ = cv2.calcOpticalFlowPyrLK(older['gray'], gray, points, None, winSize=(21,21), maxLevel=3)
        if new is None: return identity, {'reliable': False, 'reason': 'alignment_failed'}
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, older['gray'], new, None, winSize=(21,21), maxLevel=3)
        if back is None: return identity, {'reliable': False, 'reason': 'alignment_failed'}
        p, q = points[:,0], new[:,0]; h,w = gray.shape
        good = status[:,0].astype(bool) & reverse[:,0].astype(bool) & (np.linalg.norm(back[:,0]-p,axis=1)<1.)
        good &= np.isfinite(q).all(axis=1) & (q[:,0]>=0) & (q[:,0]<w) & (q[:,1]>=0) & (q[:,1]<h)
        positions = np.clip(np.rint(np.nan_to_num(q)).astype(int), [0,0], [w-1,h-1])
        good &= mask[positions[:,1],positions[:,0]] > 0
        p,q = p[good],q[good]
        if len(p)<cfg['min_background_points']:
            return identity, {'reliable':False,'reason':'insufficient_background_matches'}
        affine,inliers = cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=1.5)
        if affine is None or inliers is None or not np.isfinite(affine).all():
            return identity, {'reliable':False,'reason':'affine_fit_failed'}
        inlier = inliers[:,0].astype(bool); ratio = float(np.mean(inlier))
        cells = set((min(3,int(x*4/w)),min(3,int(y*4/h))) for x,y in p[inlier])
        scale = float(np.hypot(affine[0,0],affine[0,1])); angle = math.degrees(math.atan2(affine[1,0],affine[0,0]))
        shift = float(np.linalg.norm(affine[:,2])/math.hypot(w,h))
        reliable = (sum(inlier)>=cfg['min_background_points'] and ratio>=cfg['min_inlier_ratio']
            and len(cells)>=cfg['min_spatial_cells'] and abs(scale-1)<=cfg['max_camera_scale_change']
            and abs(angle)<=cfg['max_camera_rotation_degrees'] and shift<=cfg['max_camera_shift_fraction'])
        info = {'reliable':bool(reliable),'reason':'ok' if reliable else 'camera_alignment_unreliable',
                'inlier_ratio':ratio,'inliers':int(sum(inlier)),'spatial_cells':len(cells),
                'translation_xy':affine[:,2].tolist(),'rotation_degrees':angle,'scale':scale}
        return affine.astype(np.float32),info

    def update(self, frame, seconds, image, observations, hands=(), learned=None):
        cfg = self.cfg
        if frame<=self.last_frame or not math.isfinite(seconds) or seconds<=self.last_time:
            raise ValueError('Visual motion requires increasing source frames and timestamps')
        self.last_frame,self.last_time = frame,seconds; self.last_maps = None
        if cfg['mode']=='off': return {'enabled':False,'status':'disabled'}
        source_h,source_w = image.shape[:2]; factor = min(1.,cfg['analysis_width']/source_w)
        w,h = max(1,round(source_w*factor)),max(1,round(source_h*factor))
        small = cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
        gray_float,features = structural_features(small); gray = np.uint8(np.clip(gray_float*255,0,255))
        mask = np.full((h,w),255,np.uint8)
        for obj in list(observations)+list(hands):
            x1,y1,x2,y2 = np.asarray(obj['bbox_xyxy'])*[w/source_w,h/source_h,w/source_w,h/source_h]
            pad = max(4.,.08*max(x2-x1,y2-y1))
            cv2.rectangle(mask,(max(0,int(x1-pad)),max(0,int(y1-pad))),
                          (min(w-1,int(x2+pad)),min(h-1,int(y2+pad))),0,-1)
        current = {'frame':frame,'time':seconds,'gray':gray,'mask':mask,'features':features,
                   'learned':learned,'to_current':np.eye(3,dtype=np.float32)}
        status = 'warmup'; alignment = {'reliable':False,'reason':status}; references=[]
        if self.previous is not None:
            dt = seconds-self.previous['time']
            if gray.shape != self.previous['gray'].shape or dt>cfg['max_gap_seconds']:
                alignment = {'reliable':False,'reason':'source_gap_or_geometry_change'}; self.history.clear()
            else:
                affine,alignment = self._alignment(self.previous,gray,mask)
                if alignment['reliable']:
                    warped = cv2.warpAffine(self.previous['gray'],affine,(w,h))
                    valid = cv2.warpAffine(np.ones((h,w),np.uint8),affine,(w,h),flags=cv2.INTER_NEAREST)>0
                    residual = float(np.mean(np.abs(gray.astype(float)[valid]-warped.astype(float)[valid]))/255) if valid.any() else 1.
                    if residual>cfg['cut_mean_difference']:
                        alignment.update(reliable=False,reason='scene_cut_or_large_exposure_change')
                if alignment['reliable']:
                    transform = np.vstack((affine,[0,0,1])).astype(np.float32)
                    for item in self.history: item['to_current'] = transform @ item['to_current']
                    status = 'ready'
                else: self.history.clear()
        if status=='ready':
            for lag in cfg['reference_seconds']:
                eligible = [r for r in self.history if lag<=seconds-r['time']<=cfg['max_gap_seconds']]
                if eligible:
                    ref = min(eligible,key=lambda r:seconds-r['time'])
                    if all(ref is not other for other in references): references.append(ref)
        maps=[]; valid_maps=[]; learned_maps=[]; structure_maps=[]; used=[]
        for ref in references:
            if learned is None or ref['learned'] is None: continue
            matrix = ref['to_current'][:2]
            previous = cv2.warpAffine(ref['features'],matrix,(w,h))
            delta = np.abs(features-previous)
            structural = .45*delta[:,:,0]+.25*np.mean(delta[:,:,1:3],axis=2)+.30*np.mean(delta[:,:,3:],axis=2)
            lh,lw = learned.shape[:2]
            if ref['learned'].shape != learned.shape: continue
            scale = np.diag([lw/w,lh/h,1.]).astype(np.float32)
            lm = (scale @ ref['to_current'] @ np.linalg.inv(scale))[:2]
            old_learned = warp_features(ref['learned'],lm,(lw,lh))
            old_learned /= np.maximum(np.linalg.norm(old_learned,axis=2,keepdims=True),1e-6)
            cosine_delta = np.clip(1-np.sum(old_learned*learned,axis=2),0,1)
            learned_delta = cv2.resize(cosine_delta,(w,h),interpolation=cv2.INTER_LINEAR)
            structure_score = np.clip(structural/cfg['structure_threshold'],0,1)
            semantic_score = np.clip(learned_delta/cfg['learned_threshold'],0,1)
            # Smooth illumination changes alone should not dominate learned changes.
            combined = .65*semantic_score*(.25+.75*structure_score)+.35*structure_score
            valid = cv2.warpAffine(np.ones((h,w),np.uint8),matrix,(w,h),flags=cv2.INTER_NEAREST)>0
            valid = cv2.erode(valid.astype(np.uint8),np.ones((5,5),np.uint8))>0
            maps.append(combined); valid_maps.append(valid); learned_maps.append(learned_delta); structure_maps.append(structural)
            used.append({'frame_index':ref['frame'],'timestamp_s':ref['time'],'lag_seconds':seconds-ref['time']})
        if maps:
            # Keep small/slow movements by comparing more than immediate neighbours.
            valid = np.logical_and.reduce(valid_maps)
            score_map = np.maximum.reduce(maps); structure_map = np.maximum.reduce(structure_maps)
            learned_map = np.maximum.reduce(learned_maps)
            self.last_maps = {'score':score_map,'valid':valid}
            status = 'ready'
        else:
            status = 'features_unavailable' if learned is None else alignment['reason'] if not alignment['reliable'] else 'temporal_warmup'
        for obj in observations:
            info = {'status':status,'reliable':False,'score':None,'mode':cfg['mode'],
                    'source_frame_index':frame,'source_timestamp_s':seconds,'reference_frames':used}
            if maps:
                x1,y1,x2,y2 = obj['bbox_xyxy']
                xx1,yy1 = max(0,int(x1*w/source_w)),max(0,int(y1*h/source_h))
                xx2,yy2 = min(w,math.ceil(x2*w/source_w)),min(h,math.ceil(y2*h/source_h))
                sl = np.s_[yy1:yy2,xx1:xx2]; valid_box = valid[sl]; count = int(valid_box.sum())
                fraction = count/max(1,valid_box.size)
                if count>=cfg['min_box_pixels'] and fraction>=cfg['min_valid_fraction']:
                    values = score_map[sl][valid_box]; q = max(1,math.ceil(len(values)*.10))
                    peak = float(np.mean(np.partition(values,-q)[-q:]))
                    moving_fraction = float(np.mean(values>=.45))
                    score = float(np.clip(.5*peak+.5*min(1.,moving_fraction/cfg['active_pixel_fraction']),0,1))
                    info.update(status='measured',reliable=True,score=score,active_fraction=moving_fraction,
                        structural_difference=float(np.mean(structure_map[sl][valid_box])),
                        learned_cosine_difference=float(np.mean(learned_map[sl][valid_box])),valid_fraction=fraction)
                else: info.update(status='insufficient_box_support',valid_fraction=fraction)
            obj['visual_motion'] = info
        self.history.append(current)
        while self.history and (seconds-self.history[0]['time']>cfg['max_gap_seconds'] or len(self.history)>cfg['max_reference_frames']):
            self.history.popleft()
        self.previous = current
        return {'enabled':True,'status':status,'mode':cfg['mode'],'feature_source':'yolo_backbone_plus_normalized_structure',
                'alignment':alignment,'reference_frames':used,'timestamp_s':seconds,'frame_index':frame}


class TrackActivity:
    """Causal score history. Ambiguous/unknown measurements cannot prove background."""
    def __init__(self, cfg=None):
        self.cfg = motion_config(cfg); self.samples = deque(); self.last_active = -math.inf
        self.last_hand = -math.inf; self.ever_active = False; self.last_reliable = -math.inf
        self.summary = {'state':'unknown','background_score':0.,'candidate_weight':1.}

    def update(self, obj, seconds, clean=True):
        cfg = self.cfg; measurement = obj.get('visual_motion',{})
        value = measurement.get('score')
        reliable = (cfg['mode']!='off' and clean and measurement.get('reliable',False)
                    and value is not None and math.isfinite(float(value)) and 0<=float(value)<=1)
        if obj.get('near_hand_ids'): self.last_hand = seconds
        if not reliable and cfg['mode']=='off':
            self.ever_active=False; self.last_active=-math.inf; self.last_hand=-math.inf
        if reliable:
            if seconds-self.last_reliable>cfg['max_gap_seconds']: self.samples.clear()
            score = float(measurement['score']); self.last_reliable = seconds
            self.samples.append((seconds,score))
            if score>=cfg['active_score']:
                self.last_active = seconds; self.ever_active = True
        else:
            # Do not accumulate static duration across unreliable image evidence.
            self.samples.clear()
        while self.samples and seconds-self.samples[0][0]>max(3.,2*cfg['static_confirm_seconds']): self.samples.popleft()
        span = self.samples[-1][0]-self.samples[0][0] if len(self.samples)>1 else 0.
        median = float(np.median([s for _,s in self.samples])) if self.samples else None
        hand_protected = seconds-self.last_hand<=cfg['hand_protection_seconds']
        state='unknown'; background=0.
        if reliable and measurement['score']>=cfg['active_score']: state='active'
        elif self.ever_active and seconds-self.last_active<=cfg['active_memory_seconds']: state='active_paused'
        elif self.ever_active: state='previously_active'
        elif hand_protected: state='hand_nearby_uncertain'
        elif reliable and len(self.samples)>=cfg['min_track_samples'] and span>=cfg['static_confirm_seconds'] and max(s for _,s in self.samples)<=cfg['static_score']:
            state='static_background_candidate'
            background=float(np.clip(1-median/max(cfg['active_score'],1e-6),0,1))
        elif reliable: state='observing'
        proposed = 1-cfg['max_background_penalty']*background
        weight = proposed if cfg['mode']=='soft' else 1.
        self.summary = {'state':state,'background_score':background,'candidate_weight':weight,
            'proposed_candidate_weight':proposed,'median_motion_score':median,
            'reliable_samples':len(self.samples),'reliable_span_seconds':span,
            'ever_active':self.ever_active,'hand_protected':hand_protected,
            'measurement_reliable':bool(reliable),'mode':cfg['mode'],'scores_are_probabilities':False}
        obj['motion_activity'] = dict(self.summary)
        obj['candidate_evidence_weight'] = weight
        return self.summary
