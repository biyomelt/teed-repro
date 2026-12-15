"""Datasets: BIPED (train + test) and UDED (test only).

BIPED   https://www.kaggle.com/datasets/xavysp/biped  (Kaggle: Add Input -> "biped")
        layout: .../edges/imgs/{train,test}/rgbr/...*.jpg and
                .../edges/edge_maps/{train,test}/rgbr/...*.png
UDED    https://github.com/xavysp/UDED  (git clone into data/UDED)

The authors train TEED on an *offline* augmented copy of BIPED (57,600 files:
3 crops [full, left half, right half] x 16 rotations x 2 flips x 3 gammas, see
utils/train_pair0.lst in the TEED repo). That copy is not distributed, so this
file draws the same kinds of augmentations *on the fly* from the 200 original
training images (documented deviation, see README / report).
"""
import glob
import json
import math
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

BIPED_MEAN_BGR = [103.939, 116.779, 123.68]          # TEED dataset.py (BIPED_mean[:3])
ROT_ANGLES = [0, 19, 46, 57, 90, 114, 138, 161, 180, 207, 230, 247, 270, 285, 322, 342]
GAMMAS = [None, 0.3030, 0.6060]                       # "ga30", "ga60" folders of BIPED-aug
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')


# ------------------------------------------------------------ locating -----
def _find_biped_edges_dir(root=None):
    cands = []
    if root:
        cands.append(root)
    if os.environ.get('BIPED_ROOT'):
        cands.append(os.environ['BIPED_ROOT'])
    cands += ['data/BIPED', '/kaggle/input']
    for c in cands:
        if not os.path.isdir(c):
            continue
        if os.path.isdir(os.path.join(c, 'edge_maps')) and os.path.isdir(os.path.join(c, 'imgs')):
            return c
        found = [os.path.dirname(d) for d in glob.glob(os.path.join(c, '**', 'edge_maps'), recursive=True)
                 if os.path.isdir(os.path.join(os.path.dirname(d), 'imgs')) and
                 os.path.isdir(os.path.join(d, 'test'))]
        if found:
            # the Kaggle dataset ships BIPED v1 and BIPEDv2 side by side: prefer v2
            return sorted(found, key=lambda p: ('v2' not in p.lower(), p))[0]
    raise FileNotFoundError('BIPED not found. Give --biped_root or set BIPED_ROOT '
                            '(the folder that contains imgs/ and edge_maps/).')


def _find_uded_dir(root=None):
    for c in [root, os.environ.get('UDED_ROOT'), 'data/UDED', '/kaggle/working/data/UDED']:
        if c and os.path.isfile(os.path.join(c, 'test_pair.lst')):
            return c
    raise FileNotFoundError('UDED not found: git clone https://github.com/xavysp/UDED data/UDED')


def _biped_pairs(split, root=None):
    edges = _find_biped_edges_dir(root)
    imgs = sorted(p for p in glob.glob(os.path.join(edges, 'imgs', split, '**', '*'), recursive=True)
                  if p.lower().endswith(IMG_EXT))
    pairs = []
    for p in imgs:
        rel = os.path.relpath(p, os.path.join(edges, 'imgs'))
        g = os.path.join(edges, 'edge_maps', os.path.splitext(rel)[0] + '.png')
        if os.path.isfile(g):
            pairs.append((p, g))
    if not pairs:
        raise FileNotFoundError(f'no BIPED {split} pairs under {edges}')
    return pairs


def list_test_pairs(dataset, root=None):
    """[(image_path, gt_path), ...] for the evaluation set."""
    if dataset.upper() == 'UDED':
        d = _find_uded_dir(root)
        with open(os.path.join(d, 'test_pair.lst')) as f:
            lst = json.load(f)
        return [(os.path.join(d, a), os.path.join(d, b)) for a, b in lst]
    if dataset.upper() == 'BIPED':
        return _biped_pairs('test', root)
    raise ValueError(dataset)


def list_train_pairs(root=None):
    return _biped_pairs('train', root)


# ------------------------------------------------------------ training -----
def _rotate_keep_all(img, angle, interp):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=interp, borderValue=0), M


class BipedTrainOnTheFly(Dataset):
    """Random 300x300 crops from augmented BIPED training images, TEED label rule."""

    def __init__(self, root=None, crop=300, samples_per_epoch=7200 * 8, fraction=1.0, seed=0,
                 mean_bgr=BIPED_MEAN_BGR):
        pairs = list_train_pairs(root)
        if fraction < 1.0:
            rng = random.Random(seed)
            pairs = sorted(rng.sample(pairs, max(1, int(round(len(pairs) * fraction)))))
        self.pairs = pairs
        self.crop = crop
        self.n = samples_per_epoch
        self.mean = np.array(mean_bgr, np.float32)
        # preload (200 x 1280x720x3 uint8 ~ 0.55 GB)
        self.imgs = [cv2.imread(p, cv2.IMREAD_COLOR) for p, _ in pairs]
        self.gts = [cv2.imread(g, cv2.IMREAD_GRAYSCALE) for _, g in pairs]

    def __len__(self):
        return self.n

    def _crop(self, img, gt, angle, src_shape):
        c = self.crop
        H, W = gt.shape
        if H < c or W < c:
            s = c / min(H, W)
            img = cv2.resize(img, (math.ceil(W * s), math.ceil(H * s)))
            gt = cv2.resize(gt, (math.ceil(W * s), math.ceil(H * s)), interpolation=cv2.INTER_NEAREST)
            H, W = gt.shape
        if angle:
            # crop must lie inside the rotated source rectangle (no black borders)
            valid, _ = _rotate_keep_all(np.full(src_shape, 255, np.uint8), angle, cv2.INTER_NEAREST)
            if valid.shape != gt.shape:
                valid = cv2.resize(valid, (W, H), interpolation=cv2.INTER_NEAREST)
            ii = cv2.integral((valid > 0).astype(np.uint8))
            for _ in range(40):
                i = random.randint(0, H - c); j = random.randint(0, W - c)
                if ii[i + c, j + c] - ii[i, j + c] - ii[i + c, j] + ii[i, j] == c * c:
                    return img[i:i + c, j:j + c], gt[i:i + c, j:j + c]
        i = random.randint(0, H - c); j = random.randint(0, W - c)
        return img[i:i + c, j:j + c], gt[i:i + c, j:j + c]

    def __getitem__(self, idx):
        k = random.randrange(len(self.imgs))
        img, gt = self.imgs[k], self.gts[k]
        h, w = gt.shape
        part = random.randrange(3)
        if part == 1:
            img, gt = img[:, : w // 2], gt[:, : w // 2]
        elif part == 2:
            img, gt = img[:, w // 2:], gt[:, w // 2:]
        if random.random() < 0.5:
            img, gt = img[:, ::-1], gt[:, ::-1]
        img = np.ascontiguousarray(img); gt = np.ascontiguousarray(gt)
        src_shape = gt.shape
        angle = random.choice(ROT_ANGLES)
        if angle:
            img, _ = _rotate_keep_all(img, angle, cv2.INTER_LINEAR)
            gt, _ = _rotate_keep_all(gt, angle, cv2.INTER_LINEAR)
        g = random.choice(GAMMAS)
        if g is not None:
            lut = np.clip(((np.arange(256) / 255.0) ** g) * 255.0, 0, 255).astype(np.uint8)
            img = cv2.LUT(img, lut)
        img, gt = self._crop(img, gt, angle, src_shape)
        # TEED label rule (dataset.py): gt/255, +0.2 where >0.1, clip
        gt = gt.astype(np.float32) / 255.0
        gt[gt > 0.1] += 0.2
        gt = np.clip(gt, 0.0, 1.0)
        img = img.astype(np.float32) - self.mean
        return dict(images=torch.from_numpy(img.transpose(2, 0, 1).copy()),
                    labels=torch.from_numpy(gt[None].copy()))


class ImageCrops(Dataset):
    """Unlabelled random crops (used for Canny distillation; labels never read)."""

    def __init__(self, image_paths, crop=256, samples_per_epoch=16000):
        self.imgs = [cv2.imread(p, cv2.IMREAD_COLOR) for p in image_paths]
        self.crop, self.n = crop, samples_per_epoch

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        img = self.imgs[random.randrange(len(self.imgs))]
        H, W = img.shape[:2]; c = self.crop
        i = random.randint(0, H - c); j = random.randint(0, W - c)
        x = img[i:i + c, j:j + c]
        if random.random() < 0.5:
            x = x[:, ::-1]
        return np.ascontiguousarray(x)
