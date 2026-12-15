"""Classical baselines evaluated with exactly the same protocol as the networks.

Canny: OpenCV Canny on a Gaussian-smoothed grey image, L2 gradient, low = 0.4*high.
  ODS/OIS need a threshold sweep, so the 99 Canny results for high thresholds
  H_1 < ... < H_99 are encoded in one 8-bit map: a pixel gets the value of the
  largest k for which it is a Canny edge, written as ceil(255*k/100). Thresholding
  that map at t_k = k/100 (the evaluation thresholds) gives back Canny(H_k), so the
  sweep over t is a sweep over Canny's hysteresis threshold. Canny output is already
  one pixel wide, so no NMS is applied (evaluate with --no_nms).
Sobel: gradient magnitude (3x3 Sobel) of the smoothed grey image, divided by its
  per-image maximum; evaluated like a network output (with NMS).
"""
import argparse
import math
import os

import cv2
import numpy as np

from .data import list_test_pairs

CANNY_HIGH = np.linspace(5, 495, 99)          # H_k for k=1..99 (gradient units, L2 Sobel)
CANNY_LOW_RATIO = 0.4


def _smooth_gray(img_bgr, sigma):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), sigma)
    return g


def canny_binary(img_bgr, high, sigma=1.0, low_ratio=CANNY_LOW_RATIO):
    g = _smooth_gray(img_bgr, sigma)
    return cv2.Canny(g, low_ratio * high, high, L2gradient=True) > 0


def canny_sweep_map(img_bgr, sigma=1.0):
    g = _smooth_gray(img_bgr, sigma)
    enc = np.zeros(g.shape, np.uint8)
    for k, H in enumerate(CANNY_HIGH, start=1):
        e = cv2.Canny(g, CANNY_LOW_RATIO * H, H, L2gradient=True) > 0
        enc[e] = math.ceil(255 * k / 100)
    return enc


def sobel_map(img_bgr, sigma=1.0):
    g = _smooth_gray(img_bgr, sigma).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = np.sqrt(gx * gx + gy * gy)
    return m / max(1e-6, m.max())


def add_noise(img_bgr, sigma, seed):
    if sigma <= 0:
        return img_bgr
    rng = np.random.default_rng(seed)
    n = rng.normal(0, sigma, img_bgr.shape)
    return np.clip(img_bgr.astype(np.float32) + n, 0, 255).astype(np.uint8)


def run(method, dataset, out_dir, sigma=1.0, data_root=None, noise=0.0):
    os.makedirs(out_dir, exist_ok=True)
    for i, (img_p, gt_p) in enumerate(list_test_pairs(dataset, data_root)):
        img = add_noise(cv2.imread(img_p, cv2.IMREAD_COLOR), noise, seed=1000 + i)
        stem = os.path.splitext(os.path.basename(gt_p))[0]
        if method == 'canny':
            m = canny_sweep_map(img, sigma)
        elif method == 'sobel':
            m = np.round(sobel_map(img, sigma) * 255).astype(np.uint8)
        else:
            raise ValueError(method)
        cv2.imwrite(os.path.join(out_dir, stem + '.png'), m)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=['canny', 'sobel'], required=True)
    ap.add_argument('--dataset', choices=['UDED', 'BIPED'], required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--sigma', type=float, default=1.0)
    ap.add_argument('--noise', type=float, default=0.0)
    ap.add_argument('--data_root', default=None)
    a = ap.parse_args()
    run(a.method, a.dataset, a.out_dir, a.sigma, a.data_root, a.noise)
