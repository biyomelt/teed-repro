"""Run a trained model on a test set and save 8-bit edge maps (higher = edge).

  python -m src.infer --model teed --ckpt checkpoints/teed_authors/BIPED_5_model.pth \
      --dataset UDED --out_dir outputs/maps/teed_authors/UDED
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch

from .baselines import add_noise
from .data import list_test_pairs
from .models import TinyEdgeCNN, load_teed, student_edge_map, teed_edge_map


def run(model_type, ckpt, dataset, out_dir, data_root=None, noise=0.0, minmax=True, device=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if model_type == 'teed':
        model = load_teed(ckpt, device)
        fn = lambda im: teed_edge_map(model, im, device, minmax=minmax)
    else:
        model = TinyEdgeCNN().to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device)); model.eval()
        fn = lambda im: student_edge_map(model, im, device)
    os.makedirs(out_dir, exist_ok=True)
    times = []
    for i, (img_p, gt_p) in enumerate(list_test_pairs(dataset, data_root)):
        img = add_noise(cv2.imread(img_p, cv2.IMREAD_COLOR), noise, seed=1000 + i)
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        p = fn(img)
        if device == 'cuda':
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        stem = os.path.splitext(os.path.basename(gt_p))[0]
        cv2.imwrite(os.path.join(out_dir, stem + '.png'), np.round(p * 255).astype(np.uint8))
    info = dict(model=model_type, ckpt=ckpt, dataset=dataset, device=device, n=len(times),
                fps=len(times) / max(1e-9, sum(times[1:]) * len(times) / max(1, len(times) - 1)))
    with open(os.path.join(out_dir, '_infer.json'), 'w') as f:
        json.dump(info, f, indent=1)
    return info


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['teed', 'student'], default='teed')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--dataset', choices=['UDED', 'BIPED'], required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--noise', type=float, default=0.0)
    ap.add_argument('--no_minmax', action='store_true')
    ap.add_argument('--data_root', default=None)
    a = ap.parse_args()
    print(run(a.model, a.ckpt, a.dataset, a.out_dir, a.data_root, a.noise, not a.no_minmax))
