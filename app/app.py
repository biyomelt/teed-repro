"""Web arayüzü: Canny (taban çizgisi) ile TEED (bizim yeniden eğittiğimiz model)
çıktılarını yan yana gösterir. Yalnız çıkarım yapar; yüklenen görüntüler diske
kaydedilmez (görüntü bellekte numpy dizisi olarak işlenir, Gradio önbelleği
kapatılmıştır / kısa sürede silinir).

Yerelde:  pip install -r requirements.txt && python app.py
"""
import os

import cv2
import gradio as gr
import numpy as np
import torch

from teed_ref.ted import TED

torch.set_num_threads(max(1, os.cpu_count() or 1))
HERE = os.path.dirname(os.path.abspath(__file__))
MEAN_BGR = np.array([103.939, 116.779, 123.68], np.float32)
MAX_SIDE = 1024


def _load_teed(path):
    if not os.path.isfile(path):
        return None
    m = TED()
    m.load_state_dict(torch.load(path, map_location='cpu'))
    return m.eval()


def _load_student(path):
    if not os.path.isfile(path):
        return None
    import torch.nn as nn
    layers, c = [], 3
    for _ in range(3):
        layers += [nn.Conv2d(c, 16, 3, padding=1), nn.ReLU(inplace=True)]; c = 16
    layers += [nn.Conv2d(c, 1, 3, padding=1)]
    m = nn.Sequential(*layers)
    sd = torch.load(path, map_location='cpu')
    m.load_state_dict({k.replace('net.', ''): v for k, v in sd.items()})
    return m.eval()


OURS = _load_teed(os.path.join(HERE, 'checkpoints', 'teed_ours.pth'))
AUTHORS = _load_teed(os.path.join(HERE, 'checkpoints', 'teed_authors.pth'))
STUDENT = _load_student(os.path.join(HERE, 'checkpoints', 'student_canny.pth'))
TEED_MODEL = OURS or AUTHORS
TEED_LABEL = ('TEED (bizim yeniden eğittiğimiz model)' if OURS is not None
              else 'TEED (yazarların ağırlıkları)')


@torch.no_grad()
def teed_map(img_bgr):
    h, w = img_bgr.shape[:2]
    x = img_bgr
    if h < 512 or w < 512:                       # authors' test-time rule
        x = cv2.resize(x, (0, 0), fx=1.5, fy=1.5)
    if x.shape[0] % 8 or x.shape[1] % 8:
        x = cv2.resize(x, ((x.shape[1] // 8 + 1) * 8, (x.shape[0] // 8 + 1) * 8))
    t = torch.from_numpy((x.astype(np.float32) - MEAN_BGR).transpose(2, 0, 1).copy())[None]
    p = torch.sigmoid(TEED_MODEL(t)[-1])[0, 0].numpy()
    p = (p - p.min()) / max(1e-12, p.max() - p.min())
    return cv2.resize(p, (w, h))


@torch.no_grad()
def student_map(img_bgr):
    t = torch.from_numpy(img_bgr.astype(np.float32).transpose(2, 0, 1) / 255.0)[None]
    return torch.sigmoid(STUDENT(t))[0, 0].numpy()


def to_view(p):            # white background, black edges
    return (255 - np.clip(p * 255, 0, 255)).astype(np.uint8)


def run(img_rgb, sigma, high):
    if img_rgb is None:
        return None, None, None, ''
    img_rgb = np.asarray(img_rgb)[:, :, :3]
    h, w = img_rgb.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    if s < 1:
        img_rgb = cv2.resize(img_rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    bgr = np.ascontiguousarray(img_rgb[:, :, ::-1])
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), sigma)
    canny = cv2.Canny(g, 0.4 * high, high, L2gradient=True)
    teed = to_view(teed_map(bgr))
    stud = to_view(student_map(bgr)) if STUDENT is not None else None
    info = (f'Görüntü {img_rgb.shape[1]}×{img_rgb.shape[0]} piksel olarak işlendi. '
            f'Canny: σ={sigma:g}, yüksek eşik={high:g}, alçak eşik={0.4 * high:g}.')
    return 255 - canny, teed, stud, info


with gr.Blocks(title='Canny vs TEED: kenar tespiti', delete_cache=(300, 300)) as demo:
    gr.Markdown(
        '## Kenar tespiti: klasik Canny ile TEED\n'
        'BMM6005 vize ödevi: *Tiny and Efficient Edge Detector* (Soria ve diğ., ICCVW 2023) yeniden üretimi. '
        'Bir görüntü yükleyin; solda Canny, ortada BIPED üzerinde yeniden eğittiğimiz TEED, sağda Canny\'yi '
        'taklit etmeyi öğrenen 4 katmanlı CNN (damıtma deneyi) gösterilir. '
        '**Yüklenen görüntüler saklanmaz**; yalnızca çıkarım yapılır (CPU). '
        'Kişisel veri içeren (yüz, plaka) görüntü yüklemeyin.')
    with gr.Row():
        inp = gr.Image(label='Görüntü', type='numpy', sources=['upload', 'clipboard'])
        with gr.Column():
            sigma = gr.Slider(0, 3, value=1.0, step=0.25, label='Canny: Gauss σ')
            high = gr.Slider(10, 400, value=100, step=5, label='Canny: yüksek eşik (alçak = 0.4 × yüksek)')
            btn = gr.Button('Kenarları bul', variant='primary')
            info = gr.Markdown()
    with gr.Row():
        o1 = gr.Image(label='Canny (taban çizgisi)', format='png')
        o2 = gr.Image(label=TEED_LABEL, format='png')
        o3 = gr.Image(label='Damıtılmış 4 katmanlı CNN (Canny öğrencisi)', format='png',
                      visible=STUDENT is not None)
    gr.Examples([[os.path.join(HERE, f), 1.0, 100] for f in
                 ['example_room.png', 'example_tire.png', 'example_elephant.png']],
                inputs=[inp, sigma, high], outputs=[o1, o2, o3, info], fn=run, cache_examples=False)
    btn.click(run, [inp, sigma, high], [o1, o2, o3, info])
    inp.upload(run, [inp, sigma, high], [o1, o2, o3, info])
    gr.Markdown('Kod: GitHub deposu (README). TEED modeli ve yazarların ağırlıkları: '
                '[xavysp/TEED](https://github.com/xavysp/TEED) (MIT). Örnek görüntüler UDED test setinden.')

if __name__ == '__main__':
    demo.launch()
