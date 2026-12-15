"""Model helpers: TEED (authors' code, vendored in src/teed_ref) and the small
Canny-distillation CNN, plus the authors' test-time preprocessing."""
import cv2
import numpy as np
import torch
import torch.nn as nn

from .teed_ref.ted import TED
from .data import BIPED_MEAN_BGR


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_teed(ckpt, device='cpu'):
    m = TED().to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    m.eval()
    return m


class TinyEdgeCNN(nn.Module):
    """4-layer fully convolutional student (3x3 convs) for Canny distillation."""

    def __init__(self, width=16, depth=4):
        super().__init__()
        layers, c = [], 3
        for _ in range(depth - 1):
            layers += [nn.Conv2d(c, width, 3, padding=1), nn.ReLU(inplace=True)]
            c = width
        layers += [nn.Conv2d(c, 1, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):              # x: Bx3xHxW, BGR scaled to [0,1]
        return self.net(x)             # logits


def teed_preprocess(img_bgr, upscale_small=True):
    """Exactly the TEED TestDataset.transform: x1.5 if a side < 512, resize to a
    multiple of 8, subtract the BIPED BGR mean."""
    img = img_bgr
    if upscale_small and (img.shape[0] < 512 or img.shape[1] < 512):
        img = cv2.resize(img, (0, 0), fx=1.5, fy=1.5)
    if img.shape[0] % 8 or img.shape[1] % 8:
        img = cv2.resize(img, ((img.shape[1] // 8 + 1) * 8, (img.shape[0] // 8 + 1) * 8))
    x = img.astype(np.float32) - np.array(BIPED_MEAN_BGR, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1).copy())[None]


def _minmax(a):
    a = a.astype(np.float32)
    return (a - a.min()) / max(1e-12, a.max() - a.min())


@torch.no_grad()
def teed_edge_map(model, img_bgr, device='cpu', minmax=True, upscale_small=True):
    """Fused TEED output as float [0,1] map with the input's size.
    minmax=True mirrors the authors' saved maps (image_normalization per image)."""
    h, w = img_bgr.shape[:2]
    x = teed_preprocess(img_bgr, upscale_small).to(device)
    out = model(x)[-1]
    p = torch.sigmoid(out)[0, 0].float().cpu().numpy()
    if minmax:
        p = _minmax(p)
    if p.shape != (h, w):
        p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(p, 0, 1)


@torch.no_grad()
def student_edge_map(model, img_bgr, device='cpu'):
    x = torch.from_numpy(img_bgr.astype(np.float32).transpose(2, 0, 1) / 255.0)[None].to(device)
    return torch.sigmoid(model(x))[0, 0].float().cpu().numpy()
