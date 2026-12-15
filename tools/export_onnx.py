"""Export TEED (fused output, sigmoid included) and the distilled CNN to ONNX for the
browser interface (web/), and check that ONNX Runtime gives the same output as PyTorch.

  python tools/export_onnx.py --teed checkpoints/runs/teed_s0/final.pth \
      --student checkpoints/runs/distill_canny/final.pth --out web/models
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import TinyEdgeCNN, load_teed  # noqa: E402


class TeedFused(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):                 # x: 1x3xHxW, BGR minus BIPED mean, H,W multiple of 8
        return torch.sigmoid(self.m(x)[-1])


class StudentProb(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):                 # x: 1x3xHxW, BGR / 255
        return torch.sigmoid(self.m(x))


def export(model, path, x):
    model.eval()
    torch.onnx.export(model, x, path, input_names=['input'], output_names=['prob'], opset_version=17,
                      dynamic_axes={'input': {2: 'h', 3: 'w'}, 'prob': {2: 'h', 3: 'w'}}, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    for h, w in [(256, 384), (480, 640)]:
        xx = torch.randn(1, 3, h, w) * 50
        with torch.no_grad():
            ref = model(xx).numpy()
        got = sess.run(None, {'input': xx.numpy()})[0]
        print(f'{os.path.basename(path)} {h}x{w}: max |torch-onnx| = {np.abs(ref - got).max():.2e}')
    print(path, round(os.path.getsize(path) / 1e3), 'KB')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--teed', required=True)
    ap.add_argument('--student', default=None)
    ap.add_argument('--out', default='web/models')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    export(TeedFused(load_teed(a.teed)), os.path.join(a.out, 'teed.onnx'), torch.randn(1, 3, 320, 480))
    if a.student:
        s = TinyEdgeCNN(); s.load_state_dict(torch.load(a.student, map_location='cpu'))
        export(StudentProb(s), os.path.join(a.out, 'student.onnx'), torch.randn(1, 3, 320, 480))
