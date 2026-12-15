"""Train TEED from scratch on BIPED (authors' model + losses, our training loop).

Faithful to the authors' main.py / paper:
  Adam, lr 8e-4 -> 8e-5 at epoch index 4 (5th epoch), weight decay 2e-4, batch 8,
  300x300 crops, loss = sum_{i=1..3} bdcn_loss2(out_i, y, w_i) + cats_loss(fused, y)
  with w = [1.1, 0.7, 1.1] and CATS factors (texture, boundary) = (0.01, 3.0).
  6 epochs (paper reports the epoch-6 model; authors release checkpoint 5_model.pth).
Budget knobs (documented in the report): --iters_per_epoch (authors: 7200 = 57,600
  augmented files / batch 8), --fraction (share of the 200 training images).
Ablation knob: --no_tracing sets the CATS texture/boundary factors to 0, so the fused
  output is trained with the class-balanced BCE only.

  python -m src.train_teed --run_name teed_s0 --seed 0 --iters_per_epoch 1800
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import BipedTrainOnTheFly
from .models import count_parameters
from .teed_ref.loss2 import bdcn_loss2, cats_loss
from .teed_ref.ted import TED


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init(wid):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s + wid); np.random.seed((s + wid) % 2 ** 32)


def train(args):
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = os.path.join(args.ckpt_dir, args.run_name)
    os.makedirs(out, exist_ok=True)
    ds = BipedTrainOnTheFly(args.biped_root, crop=args.crop,
                            samples_per_epoch=args.iters_per_epoch * args.batch_size,
                            fraction=args.fraction, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                    worker_init_fn=worker_init, drop_last=True, pin_memory=(device == 'cuda'),
                    persistent_workers=args.workers > 0)
    model = TED().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    l_w_side = [1.1, 0.7, 1.1]
    cats_w = [0.0, 0.0] if args.no_tracing else [0.01, 3.0]
    log = dict(config=vars(args), n_params=count_parameters(model), n_train_images=len(ds.pairs),
               device=device, gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None,
               epochs=[])
    print(f"[train] {args.run_name}: {log['n_params']} params, {len(ds.pairs)} images, "
          f"{args.epochs}x{args.iters_per_epoch} iters, device={device}")
    t_start = time.time()
    for ep in range(args.epochs):
        if ep in args.lr_drop_epochs:
            for g in opt.param_groups:
                g['lr'] = args.lr2
        model.train()
        t0 = time.time(); losses = []
        for it, b in enumerate(dl):
            x = b['images'].to(device, non_blocking=True)
            y = b['labels'].to(device, non_blocking=True)
            preds = model(x)
            loss = sum(bdcn_loss2(p, y, w) for p, w in zip(preds[:-1], l_w_side))
            loss = loss + cats_loss(preds[-1], y, cats_w, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if it % args.log_every == 0:
                print(f"  ep {ep} it {it}/{len(dl)} loss {loss.item():.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if args.max_minutes and (time.time() - t_start) > args.max_minutes * 60:
                print('  [train] time limit reached, stopping early'); break
        ep_time = time.time() - t0
        torch.save(model.state_dict(), os.path.join(out, f'epoch{ep}.pth'))
        log['epochs'].append(dict(epoch=ep, mean_loss=float(np.mean(losses)), seconds=ep_time,
                                  iters=len(losses), lr=opt.param_groups[0]['lr']))
        print(f"[train] epoch {ep}: loss {np.mean(losses):.4f}, {ep_time / 60:.1f} min")
        if args.max_minutes and (time.time() - t_start) > args.max_minutes * 60:
            break
    torch.save(model.state_dict(), os.path.join(out, 'final.pth'))
    log['train_minutes'] = (time.time() - t_start) / 60
    with open(os.path.join(out, 'train_log.json'), 'w') as f:
        json.dump(log, f, indent=1)
    print(f"[train] done in {log['train_minutes']:.1f} min -> {out}/final.pth")
    return log


def get_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_name', required=True)
    ap.add_argument('--biped_root', default=None)
    ap.add_argument('--ckpt_dir', default='checkpoints/runs')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--iters_per_epoch', type=int, default=7200)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--crop', type=int, default=300)
    ap.add_argument('--lr', type=float, default=8e-4)
    ap.add_argument('--lr2', type=float, default=8e-5)
    ap.add_argument('--lr_drop_epochs', type=int, nargs='*', default=[4])
    ap.add_argument('--wd', type=float, default=2e-4)
    ap.add_argument('--fraction', type=float, default=1.0)
    ap.add_argument('--no_tracing', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--log_every', type=int, default=200)
    ap.add_argument('--max_minutes', type=float, default=0)
    return ap


if __name__ == '__main__':
    train(get_parser().parse_args())
