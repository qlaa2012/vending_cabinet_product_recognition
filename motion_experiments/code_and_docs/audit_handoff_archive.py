"""Audit the 160-epoch motion handoff archive without extracting it."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import motion_fusion_model  # noqa: F401 - needed to deserialize the model class


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    args = p.parse_args()
    result = {'archive': str(args.archive.resolve()), 'checks': {}, 'checkpoints': []}
    with zipfile.ZipFile(args.archive) as z:
        files = z.namelist()
        result['checks']['unsafe_member_paths'] = [name for name in files if
            name.startswith('/') or '..' in Path(name).parts]
        result['checks']['duplicate_names'] = len(files) - len(set(files))
        result['checks']['archive_crc_error'] = z.testzip()
        metadata = json.loads(z.read('training/motion_training_metadata.json'))
        curves = list(csv.DictReader(io.StringIO(z.read('training/results.csv').decode())))
        epochs = [int(float(row['epoch'])) for row in curves]
        result['checks']['epochs_contiguous_1_to_160'] = epochs == list(range(1, 161))
        result['checks']['recorded_training_counts'] = metadata.get('counts')
        result['checks']['recorded_train_kwargs'] = {key: metadata['train_kwargs'].get(key)
            for key in ('epochs', 'batch', 'nbs', 'imgsz', 'lr0', 'mosaic', 'device', 'optimizer')}
        result['checks']['archived_model_code_matches_local'] = (
            hashlib.sha256(z.read('code/motion_fusion_model.py')).digest() ==
            hashlib.sha256((HERE/'motion_fusion_model.py').read_bytes()).digest())
        result['checks']['best_logged_epoch'] = max(curves, key=lambda row: float(row['metrics/mAP50-95(B)']))['epoch']
        result['checks']['last_logged_metrics'] = {key: curves[-1].get(key) for key in
            ('metrics/mAP50(B)', 'metrics/mAP50-95(B)')}
        selected = [name for name in files if name.startswith('weights/motion/') and name.endswith('.pt')]
        state_by_name = {}
        for name in sorted(selected):
            payload = z.read(name)
            checkpoint = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=False)
            model = checkpoint.get('ema')
            if model is None:
                model = checkpoint.get('model')
            if model is None:
                raise ValueError(f'{name}: no model or ema in checkpoint')
            state = model.state_dict()
            state_by_name[name] = {key: tensor.detach().cpu().clone() for key, tensor in state.items()
                                   if key.startswith(('motion_', 'gate_'))}
            bad = [key for key, tensor in state.items() if tensor.is_floating_point() and not torch.isfinite(tensor).all()]
            result['checkpoints'].append({
                'name': name, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest(),
                'epoch_field': checkpoint.get('epoch'), 'best_fitness': checkpoint.get('best_fitness'),
                'model_class': type(model).__name__,
                'parameters': int(sum(tensor.numel() for tensor in state.values())),
                'nonfinite_tensor_names': bad,
                'channels': int(model.model[0].conv.in_channels) if hasattr(model.model[0], 'conv') else None,
                'class_names': model.names,
            })
            del checkpoint, model, state, payload
        best = state_by_name['weights/motion/best.pt']
        last = state_by_name['weights/motion/last.pt']
        epoch160 = state_by_name['weights/motion/completed_epoch160.pt']
        def diff(left, right):
            return max(float((left[key].float() - right[key].float()).abs().max()) for key in left)
        result['checks']['best_vs_last_motion_max_abs_diff'] = diff(best, last)
        result['checks']['last_vs_epoch160_motion_max_abs_diff'] = diff(last, epoch160)
        result['checks']['nonzero_motion_projection_norms_last'] = {
            key:float(value.float().norm()) for key,value in last.items()
            if key.startswith(('motion_to_p3.', 'motion_to_p4.', 'gate_p3.', 'gate_p4.'))}
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == '__main__':
    main()
