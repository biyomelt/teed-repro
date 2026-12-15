"""Knowledge distillation of Canny into a 4-layer CNN (no edge labels used).

Teacher: Canny(sigma=1, low=0.4*H, high=H) with a fixed H chosen without test labels
(default H=100 on the 0..~1440 L2-Sobel scale of 8-bit images).
Student: TinyEdgeCNN (4 conv layers, 3x3, width 16), trained with class-balanced BCE
on random 256x256 crops of BIPED *training images* (their labels are never read).

  python -m src.distill --run_name distill_canny --iters 3000
"""
import argparse
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .baselines import canny_binary
from .data import ImageCrops, list_train_pairs
from .models import TinyEdgeCNN, count_parameters
from .train_teed import set_seed, worker_init


def collate(batch, high, sigma):
    xs, ys = [], []
    for im in batch:
        ys.append(canny_binary(im, high, sigma).astype(np.float32)[None])
        xs.append(im.astype(np.float32).transpose(2, 0, 1) / 255.0)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def balanced_bce(logits, y):
    pos = y.sum(); neg = y.numel() - pos
    w = torch.where(y > 0.5, neg / (pos + neg), 1.1 * pos / (pos + neg))
    return F.binary_cross_entropy_with_logits(logits, y, weight=w, reduction='sum') / y.shape[0] / 1000


def train(args):
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = os.path.join(args.ckpt_dir, args.run_name); os.makedirs(out, exist_ok=True)
    if args.image_dir:                                                  # any unlabelled images
        import glob
        paths = sorted(p for p in glob.glob(os.path.join(args.image_dir, '*'))
                       if p.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')))
        paths = [p for p in paths if min(cv2.imread(p).shape[:2]) >= args.crop]
    else:
        paths = [p for p, _ in list_train_pairs(args.biped_root)]      # images only (no labels)
    print(f'[distill] {len(paths)} training images')
    ds = ImageCrops(paths, crop=args.crop, samples_per_epoch=args.iters * args.batch_size)
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                    worker_init_fn=worker_init,
                    collate_fn=lambda b: collate(b, args.canny_high, args.canny_sigma))
    model = TinyEdgeCNN(args.width, args.depth).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters)
    t0 = time.time(); losses = []
    for it, (x, y) in enumerate(dl):
        x, y = x.to(device), y.to(device)
        loss = balanced_bce(model(x), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        losses.append(loss.item())
        if it % 250 == 0:
            print(f"  it {it}/{args.iters} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(model.state_dict(), os.path.join(out, 'final.pth'))
    log = dict(config=vars(args), n_params=count_parameters(model), train_minutes=(time.time() - t0) / 60,
               final_loss=float(np.mean(losses[-100:])), device=device,
               gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None)
    with open(os.path.join(out, 'train_log.json'), 'w') as f:
        json.dump(log, f, indent=1)
    print(f"[distill] {log['n_params']} params, {log['train_minutes']:.1f} min -> {out}/final.pth")
    return log


def teacher_maps(dataset, out_dir, high, sigma, data_root=None, noise=0.0):
    """Binary Canny maps of the teacher at its fixed setting (for agreement scores)."""
    from .baselines import add_noise
    from .data import list_test_pairs
    os.makedirs(out_dir, exist_ok=True)
    for i, (img_p, gt_p) in enumerate(list_test_pairs(dataset, data_root)):
        img = add_noise(cv2.imread(img_p, cv2.IMREAD_COLOR), noise, seed=1000 + i)
        m = canny_binary(img, high, sigma).astype(np.uint8) * 255
        cv2.imwrite(os.path.join(out_dir, os.path.splitext(os.path.basename(gt_p))[0] + '.png'), m)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_name', default='distill_canny')
    ap.add_argument('--biped_root', default=None)
    ap.add_argument('--image_dir', default=None,
                    help='folder of unlabelled images to use instead of BIPED train images')
    ap.add_argument('--ckpt_dir', default='checkpoints/runs')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iters', type=int, default=3000)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--crop', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--width', type=int, default=16)
    ap.add_argument('--depth', type=int, default=4)
    ap.add_argument('--canny_high', type=float, default=100.0)
    ap.add_argument('--canny_sigma', type=float, default=1.0)
    ap.add_argument('--workers', type=int, default=4)
    train(ap.parse_args())
