"""Single command that produces every number of the report.

  python run_all.py                       # full pipeline (GPU recommended)
  python run_all.py --only baselines authors   # subset of stages

Stages (in priority order; each is skipped if its output already exists, so the
script can be re-run after an interruption):
  env        library versions, GPU name, seeds            -> results/env.json
  baselines  Canny (sigma 1, 2) and Sobel on UDED + BIPED-test
  authors    TEED with the authors' released checkpoint  (claim check)
  speed      measures training throughput, fixes iters_per_epoch for all runs
  main       TEED retrained from scratch, seed 0         (our reproduction)
  distill    Canny -> 4-layer CNN distillation (no labels)
  abl_trace  ablation: tracing (CATS) terms removed from the fusion loss
  abl_data   ablation: 25 % of the training images
  seed1      TEED retrained, seed 1 (seed variance)
  noise      Gaussian-noise robustness on UDED (sigma 10, 25)
  tables     LaTeX tables + figures                     -> report/tables, report/figs
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import torch

R = 'results'
MET = os.path.join(R, 'metrics')
MAPS = 'outputs/maps'
CK = 'checkpoints/runs'
AUTH = 'checkpoints/teed_authors/BIPED_5_model.pth'
DATASETS = ['UDED', 'BIPED']


def sh(cmd):
    print('>>', cmd, flush=True)
    t = time.time()
    r = subprocess.run(cmd, shell=True)
    if r.returncode:
        raise SystemExit(f'command failed: {cmd}')
    return time.time() - t


def timelog(name, seconds, kind):
    p = os.path.join(R, 'timing.json')
    d = json.load(open(p)) if os.path.isfile(p) else {}
    d[name] = dict(seconds=round(seconds, 1), kind=kind)
    json.dump(d, open(p, 'w'), indent=1)


def metric_path(tag, ds):
    return os.path.join(MET, f'{tag}_{ds}.json')


def evaluate(tag, ds, nms=True, gt_dir=None, maps_tag=None):
    out = metric_path(tag, ds)
    if os.path.isfile(out):
        return
    extra = (' --no_nms' if not nms else '') + (f' --gt_dir {gt_dir}' if gt_dir else '')
    sec = sh(f'{sys.executable} -m src.evaluate --pred_dir {MAPS}/{maps_tag or tag}/{ds} '
             f'--dataset {ds} --tag {tag} --out {out}{extra}')
    timelog(f'eval_{tag}_{ds}', sec, 'cpu-eval')


def infer(tag, ckpt, ds, model='teed', noise=0.0):
    d = f'{MAPS}/{tag}/{ds}'
    if os.path.isfile(os.path.join(d, '_infer.json')):
        return
    sh(f'{sys.executable} -m src.infer --model {model} --ckpt {ckpt} --dataset {ds} --out_dir {d}'
       + (f' --noise {noise}' if noise else ''))


def st_env(a):
    import cv2, numpy, scipy, skimage
    info = dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                opencv=cv2.__version__, numpy=numpy.__version__, scipy=scipy.__version__,
                skimage=skimage.__version__, seeds=[0, 1])
    try:
        import numba; info['numba'] = numba.__version__
    except Exception:
        pass
    json.dump(info, open(os.path.join(R, 'env.json'), 'w'), indent=1)
    sh(f'{sys.executable} -m pip freeze > {R}/pip_freeze.txt')


def st_baselines(a):
    for ds in DATASETS:
        for tag, method, sig in [('canny_s1', 'canny', 1.0), ('canny_s2', 'canny', 2.0),
                                 ('sobel_s1', 'sobel', 1.0)]:
            if a.fast and ds == 'BIPED' and tag != 'canny_s1':
                continue
            d = f'{MAPS}/{tag}/{ds}'
            if not os.path.isdir(d):
                sh(f'{sys.executable} -m src.baselines --method {method} --sigma {sig} '
                   f'--dataset {ds} --out_dir {d}')
            evaluate(tag, ds, nms=(method != 'canny'))


def st_authors(a):
    for ds in DATASETS:
        infer('teed_authors', AUTH, ds)
        evaluate('teed_authors', ds)


def iters_per_epoch():
    p = os.path.join(R, 'schedule.json')
    return json.load(open(p))['iters_per_epoch']


def st_speed(a):
    p = os.path.join(R, 'schedule.json')
    if os.path.isfile(p):
        return
    if a.iters_per_epoch:
        ipe, ips = a.iters_per_epoch, None
    else:
        # short timing run (not used for anything else)
        sh(f'{sys.executable} -m src.train_teed --run_name _speedtest --epochs 1 '
           f'--iters_per_epoch 150 --log_every 50 --workers {a.workers}')
        log = json.load(open(f'{CK}/_speedtest/train_log.json'))
        ips = log['epochs'][0]['iters'] / log['epochs'][0]['seconds']
        ipe = int(min(7200, max(300, ips * a.minutes_per_run * 60 / 6)) // 50 * 50)
        timelog('train_speedtest', log['train_minutes'] * 60, 'gpu-train')
    json.dump(dict(iters_per_epoch=ipe, measured_iters_per_sec=ips, epochs=6,
                   authors_iters_per_epoch=7200, minutes_per_run_target=a.minutes_per_run),
              open(p, 'w'), indent=1)
    print(f'[speed] iters_per_epoch = {ipe}')


def train_and_eval(tag, extra, a, biped=True):
    ck = f'{CK}/{tag}/final.pth'
    if not os.path.isfile(ck):
        sec = sh(f'{sys.executable} -m src.train_teed --run_name {tag} --iters_per_epoch '
                 f'{iters_per_epoch()} --workers {a.workers} {extra}')
        timelog(f'train_{tag}', sec, 'gpu-train')
    for ds in (DATASETS if (biped or not a.fast) else ['UDED']):
        infer(tag, ck, ds)
        evaluate(tag, ds)


def st_main(a):
    train_and_eval('teed_s0', '--seed 0', a)


def st_seed1(a):
    train_and_eval('teed_s1', '--seed 1', a, biped=False)


def st_abl_trace(a):
    train_and_eval('teed_notrace_s0', '--seed 0 --no_tracing', a, biped=False)


def st_abl_data(a):
    train_and_eval('teed_frac25_s0', '--seed 0 --fraction 0.25', a, biped=False)


def st_distill(a):
    ck = f'{CK}/distill_canny/final.pth'
    if not os.path.isfile(ck):
        sec = sh(f'{sys.executable} -m src.distill --run_name distill_canny --iters {a.distill_iters} '
                 f'--workers {a.workers}')
        timelog('train_distill_canny', sec, 'gpu-train')
    for ds in (['UDED'] if a.fast else DATASETS):
        infer('student', ck, ds, model='student')
        evaluate('student', ds)
        tdir = f'{MAPS}/canny_teacher/{ds}'
        if not os.path.isdir(tdir):
            from src.distill import teacher_maps
            teacher_maps(ds, tdir, 100.0, 1.0)
        # agreement of the student with its teacher (teacher map used as "GT")
        evaluate('student_vs_teacher', ds, gt_dir=tdir, maps_tag='student')


def st_noise(a):
    ds = 'UDED'
    for s in [10, 25]:
        d = f'{MAPS}/canny_s1_n{s}/{ds}'
        if not os.path.isdir(d):
            sh(f'{sys.executable} -m src.baselines --method canny --sigma 1 --noise {s} '
               f'--dataset {ds} --out_dir {d}')
        evaluate(f'canny_s1_n{s}', ds, nms=False)
        d = f'{MAPS}/canny_s2_n{s}/{ds}'
        if not os.path.isdir(d):
            sh(f'{sys.executable} -m src.baselines --method canny --sigma 2 --noise {s} '
               f'--dataset {ds} --out_dir {d}')
        evaluate(f'canny_s2_n{s}', ds, nms=False)
        infer(f'teed_authors_n{s}', AUTH, ds, noise=s); evaluate(f'teed_authors_n{s}', ds)
        if os.path.isfile(f'{CK}/teed_s0/final.pth'):
            infer(f'teed_s0_n{s}', f'{CK}/teed_s0/final.pth', ds, noise=s); evaluate(f'teed_s0_n{s}', ds)
        if os.path.isfile(f'{CK}/distill_canny/final.pth'):
            infer(f'student_n{s}', f'{CK}/distill_canny/final.pth', ds, model='student', noise=s)
            evaluate(f'student_n{s}', ds)


def st_tables(a):
    sh(f'{sys.executable} -m src.make_tables')


STAGES = ['env', 'baselines', 'authors', 'speed', 'main', 'distill', 'abl_trace', 'abl_data',
          'seed1', 'noise', 'tables']

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', default=None, choices=STAGES)
    ap.add_argument('--skip', nargs='*', default=[], choices=STAGES)
    ap.add_argument('--iters_per_epoch', type=int, default=0,
                    help='fix the schedule instead of measuring it')
    ap.add_argument('--minutes_per_run', type=float, default=25.0,
                    help='target training minutes per TEED run (sets iters_per_epoch)')
    ap.add_argument('--distill_iters', type=int, default=3000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--fast', action='store_true',
                    help='evaluate on BIPED-test only Canny (sigma 1), the authors\' weights and the main '
                         'run; ablations, seed 1 and the distilled CNN on UDED only (BIPED-test '
                         'evaluation costs ~20 CPU-minutes per method)')
    a = ap.parse_args()
    os.makedirs(MET, exist_ok=True)
    for s in (a.only or STAGES):
        if s in a.skip:
            continue
        print(f'\n========== stage: {s} ==========', flush=True)
        globals()[f'st_{s}'](a)
    print('\nALL DONE')
