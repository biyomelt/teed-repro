"""Edge detection evaluation: ODS / OIS / AP (BSDS-style protocol, Python).

This file re-implements, in Python, the protocol of the BSDS500 benchmark as used
by Piotr Dollar's Structured Edge Detection Toolbox (edgesEvalDir / edgesEvalImg /
edgesNmsMex), which is the evaluation used by HED, RCF, DexiNed, LDC and TEED:

  1. Non-maximum suppression (NMS) of the soft edge map along the local edge
     orientation (orientation from second derivatives of a triangle-smoothed map),
     with r=1, boundary suppression s=5, multiplier m=1.01.
  2. K=99 thresholds t_k = linspace(1/(K+1), 1-1/(K+1), K). For each threshold the
     binary map is thinned to one-pixel width (skimage `thin`, = MATLAB bwmorph thin).
  3. Predicted and ground-truth edge pixels are put in one-to-one correspondence
     when their distance is <= maxDist * image diagonal (maxDist = 0.0075).
     The official code solves a min-cost assignment (CSA) in which an unmatched
     pixel costs 100*maxDist; because any matched pair costs at most maxDist, that
     optimum always has the maximum number of matched pairs. Precision/recall only
     depend on that number, so here it is obtained with Hopcroft-Karp maximum
     bipartite matching (numba) on the radius graph. Remaining differences with
     the MATLAB code are listed in the README ("Degerlendirme kodu").
  4. ODS: counts summed over the dataset per threshold, best F (with the same
     linear interpolation between neighbouring thresholds as findBestRPF).
     OIS: best threshold per image, counts summed, F of the summed counts.
     AP: precision interpolated at recall 0:0.01:1 (as edgesEvalDir).

Usage
  python -m src.evaluate --pred_dir outputs/maps/teed_authors/UDED \
      --dataset UDED --out results/metrics/teed_authors_UDED.json
Pred maps: 8-bit PNG, same file stem as the GT, larger value = more likely edge.
"""
import argparse
import json
import os
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from numba import njit
from skimage.morphology import thin

from .data import list_test_pairs

EPS = 1e-6
cv2.setNumThreads(1)


# ----------------------------------------------------------------- NMS -----
def conv_tri(img, r):
    """Triangle filter of radius r (separable), as Dollar's convTri (r>=1)."""
    if r <= 0:
        return img
    f = np.array(list(range(1, r + 2)) + list(range(r, 0, -1)), np.float32)
    f /= f.sum()
    return cv2.sepFilter2D(img, -1, f, f, borderType=cv2.BORDER_REFLECT)


def edge_orientation(E):
    Es = conv_tri(E, 4)
    Oy, Ox = np.gradient(Es)          # np.gradient: d/drow, d/dcol
    Oxy, Oxx = np.gradient(Ox)
    Oyy, _ = np.gradient(Oy)
    O = np.mod(np.arctan(Oyy * np.sign(-Oxy) / (Oxx + 1e-5)), np.pi)
    return O.astype(np.float32)


def edges_nms(E, r=1, s=5, m=1.01):
    """Vectorised equivalent of edgesNmsMex(E, O, r, s, m)."""
    E = E.astype(np.float32)
    O = edge_orientation(E)
    h, w = E.shape
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    cos_o, sin_o = np.cos(O), np.sin(O)
    keep = np.ones_like(E, dtype=bool)
    Em = E * m
    for d in range(-r, r + 1):
        if d == 0:
            continue
        xs = np.clip(X + d * cos_o, 0, w - 1)
        ys = np.clip(Y + d * sin_o, 0, h - 1)
        e0 = cv2.remap(E, xs, ys, interpolation=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
        keep &= ~(Em < e0)
    out = np.where(keep, E, 0).astype(np.float32)
    # suppress noisy estimates near the image border
    s = min(s, w // 2, h // 2)
    for x in range(s):
        f = x / s
        out[:, x] *= f
        out[:, w - 1 - x] *= f
        out[x, :] *= f
        out[h - 1 - x, :] *= f
    return out


# ------------------------------------------------------------ matching -----
@njit(cache=True)
def _hopcroft_karp(indptr, indices, n_left, n_right):
    """Maximum-cardinality bipartite matching (Hopcroft-Karp, iterative DFS)."""
    INF = 1 << 30
    match_l = -np.ones(n_left, np.int64)
    match_r = -np.ones(n_right, np.int64)
    dist = np.empty(n_left, np.int64)
    queue = np.empty(n_left, np.int64)
    it = np.empty(n_left, np.int64)
    stack = np.empty(n_left + 1, np.int64)
    for u in range(n_left):                      # greedy initialisation
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            if match_r[v] == -1:
                match_l[u] = v; match_r[v] = u
                break
    while True:
        qh = 0; qt = 0
        for u in range(n_left):
            if match_l[u] == -1:
                dist[u] = 0; queue[qt] = u; qt += 1
            else:
                dist[u] = INF
        found = False
        while qh < qt:
            u = queue[qh]; qh += 1
            for k in range(indptr[u], indptr[u + 1]):
                w = match_r[indices[k]]
                if w == -1:
                    found = True
                elif dist[w] == INF:
                    dist[w] = dist[u] + 1; queue[qt] = w; qt += 1
        if not found:
            break
        for u in range(n_left):
            it[u] = indptr[u]
        for s in range(n_left):
            if match_l[s] != -1:
                continue
            sp = 0; stack[0] = s
            while sp >= 0:
                u = stack[sp]
                if it[u] == indptr[u + 1]:
                    dist[u] = INF; sp -= 1
                    if sp >= 0:
                        it[stack[sp]] += 1
                    continue
                v = indices[it[u]]; w = match_r[v]
                if w == -1:
                    for i in range(sp, -1, -1):
                        uu = stack[i]; vv = indices[it[uu]]
                        match_l[uu] = vv; match_r[vv] = uu
                    break
                if dist[w] == dist[u] + 1:
                    sp += 1; stack[sp] = w
                else:
                    it[u] += 1
    cnt = 0
    for u in range(n_left):
        if match_l[u] != -1:
            cnt += 1
    return cnt


def _disk_offsets(radius):
    r = int(np.floor(radius))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    m = dy * dy + dx * dx <= radius * radius
    return dy[m].astype(np.int64), dx[m].astype(np.int64)


def match_count(pred_bin, gt_idx, gt_n, offsets):
    """Number of one-to-one matched pairs between predicted and GT edge pixels
    (maximum bipartite matching on the graph 'distance <= radius').
    gt_idx: HxW int array, index of the GT pixel or -1."""
    py, px = np.nonzero(pred_bin)
    n_p = len(py)
    if n_p == 0 or gt_n == 0:
        return 0, n_p
    h, w = gt_idx.shape
    rows, cols = [], []
    pid = np.arange(n_p)
    for dy, dx in zip(*offsets):
        y = py + dy; x = px + dx
        ok = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        g = np.full(n_p, -1, np.int64)
        g[ok] = gt_idx[y[ok], x[ok]]
        hit = g >= 0
        rows.append(pid[hit]); cols.append(g[hit])
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    if len(rows) == 0:
        return 0, n_p
    graph = csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n_p, gt_n))
    graph.sort_indices()
    c = _hopcroft_karp(graph.indptr.astype(np.int64), graph.indices.astype(np.int64), n_p, gt_n)
    return int(c), n_p


def eval_image(args):
    pred_path, gt_path, K, max_dist, apply_nms = args
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(gt_path)
    gt = gt > 127
    E = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    if E is None:
        raise FileNotFoundError(pred_path)
    if E.shape != gt.shape:
        E = cv2.resize(E, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
    E = E.astype(np.float32) / 255.0
    if apply_nms:
        E = edges_nms(E)
    h, w = gt.shape
    radius = max_dist * np.sqrt(h * h + w * w)
    gt_pts = np.argwhere(gt)
    gt_idx = np.full(gt.shape, -1, np.int64)
    gt_idx[gt_pts[:, 0], gt_pts[:, 1]] = np.arange(len(gt_pts))
    offsets = _disk_offsets(radius)
    thrs = np.linspace(1.0 / (K + 1), 1 - 1.0 / (K + 1), K)
    cntR = np.zeros(K, np.int64); sumR = np.full(K, len(gt_pts), np.int64)
    cntP = np.zeros(K, np.int64); sumP = np.zeros(K, np.int64)
    prev_bin, prev = None, (0, 0)
    for k, t in enumerate(thrs):
        b = E >= max(EPS, t)
        b = thin(b)
        if prev_bin is not None and np.array_equal(b, prev_bin):
            c, n_p = prev
        else:
            c, n_p = match_count(b, gt_idx, len(gt_pts), offsets)
        cntR[k] = c; cntP[k] = c; sumP[k] = n_p
        prev_bin, prev = b, (c, n_p)
    return dict(name=os.path.basename(gt_path), cntR=cntR, sumR=sumR, cntP=cntP, sumP=sumP)


# --------------------------------------------------------- aggregation -----
def fmeasure(R, P):
    return 2 * P * R / np.maximum(EPS, P + R)


def find_best_rpf(T, R, P):
    A = np.linspace(0, 1, 100); B = 1 - A
    best = (-1, 0, 0, 0)
    for j in range(1, len(T)):
        Rj = R[j] * A + R[j - 1] * B
        Pj = P[j] * A + P[j - 1] * B
        Tj = T[j] * A + T[j - 1] * B
        Fj = fmeasure(Rj, Pj)
        k = int(np.argmax(Fj))
        if Fj[k] > best[0]:
            best = (Fj[k], Rj[k], Pj[k], Tj[k])
    F, Rb, Pb, Tb = best
    return float(Rb), float(Pb), float(F), float(Tb)


def aggregate(per_img, K):
    T = np.linspace(1.0 / (K + 1), 1 - 1.0 / (K + 1), K)
    cntR = np.stack([d['cntR'] for d in per_img]); sumR = np.stack([d['sumR'] for d in per_img])
    cntP = np.stack([d['cntP'] for d in per_img]); sumP = np.stack([d['sumP'] for d in per_img])
    # ODS
    R = cntR.sum(0) / np.maximum(EPS, sumR.sum(0))
    P = cntP.sum(0) / np.maximum(EPS, sumP.sum(0))
    odsR, odsP, odsF, odsT = find_best_rpf(T, R, P)
    # OIS
    oR = oSR = oP = oSP = 0
    per_best = []
    for i in range(len(per_img)):
        Ri = cntR[i] / np.maximum(EPS, sumR[i]); Pi = cntP[i] / np.maximum(EPS, sumP[i])
        k = int(np.argmax(fmeasure(Ri, Pi)))
        oR += cntR[i, k]; oSR += sumR[i, k]; oP += cntP[i, k]; oSP += sumP[i, k]
        per_best.append(dict(name=per_img[i]['name'], best_t=float(T[k]),
                             R=float(Ri[k]), P=float(Pi[k]), F=float(fmeasure(Ri[k], Pi[k]))))
    oisR = oR / max(EPS, oSR); oisP = oP / max(EPS, oSP)
    oisF = float(fmeasure(oisR, oisP))
    # AP
    Ru, idx = np.unique(R, return_index=True)
    Pu = P[idx]
    if len(Ru) > 1:
        grid = np.arange(0, 1.0001, 0.01)
        ap_vals = np.interp(grid, Ru, Pu, left=np.nan, right=np.nan)
        AP = float(np.nansum(ap_vals) / 100)
    else:
        AP = 0.0
    return dict(ODS=odsF, ODS_R=odsR, ODS_P=odsP, ODS_T=odsT, OIS=oisF, OIS_R=float(oisR),
                OIS_P=float(oisP), AP=AP, n_images=len(per_img),
                pr_curve=dict(T=T.tolist(), R=R.tolist(), P=P.tolist()), per_image=per_best)


def evaluate(pred_dir, dataset, data_root=None, K=99, max_dist=0.0075, nms=True, workers=None,
             out=None, tag=None, limit=None, gt_dir=None):
    """gt_dir: optional folder of reference maps that replaces the dataset GT
    (used to score the distilled CNN against its Canny teacher)."""
    pairs = list_test_pairs(dataset, data_root)
    if gt_dir:
        pairs = [(a, os.path.join(gt_dir, os.path.splitext(os.path.basename(b))[0] + '.png'))
                 for a, b in pairs]
    if limit:
        pairs = pairs[:limit]
    jobs = []
    for img_path, gt_path in pairs:
        stem = os.path.splitext(os.path.basename(gt_path))[0]
        p = os.path.join(pred_dir, stem + '.png')
        if not os.path.isfile(p):
            raise FileNotFoundError(f'missing prediction {p}')
        jobs.append((p, gt_path, K, max_dist, nms))
    t0 = time.time()
    workers = workers or max(1, (os.cpu_count() or 2))
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) as ex:
            per_img = list(ex.map(eval_image, jobs))
    else:
        per_img = [eval_image(j) for j in jobs]
    res = aggregate(per_img, K)
    res.update(dict(tag=tag, dataset=dataset, pred_dir=pred_dir, gt_dir=gt_dir, nms=nms, K=K, max_dist=max_dist,
                    eval_seconds=round(time.time() - t0, 1),
                    eval_code='src/evaluate.py (Python re-implementation of edgesEvalDir, '
                              'Hopcroft-Karp matching)'))
    if out:
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        with open(out, 'w') as f:
            json.dump(res, f, indent=1)
    print(f"[eval] {tag or pred_dir} on {dataset}: ODS={res['ODS']:.3f} OIS={res['OIS']:.3f} "
          f"AP={res['AP']:.3f} ({res['eval_seconds']} s)")
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--dataset', required=True, choices=['UDED', 'BIPED'])
    ap.add_argument('--data_root', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--no_nms', action='store_true')
    ap.add_argument('--K', type=int, default=99)
    ap.add_argument('--max_dist', type=float, default=0.0075)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--gt_dir', default=None)
    a = ap.parse_args()
    evaluate(a.pred_dir, a.dataset, a.data_root, a.K, a.max_dist, not a.no_nms, a.workers, a.out, a.tag,
             gt_dir=a.gt_dir)
