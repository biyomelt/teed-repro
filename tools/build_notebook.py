"""Builds notebooks/kaggle_teed_repro.ipynb from the repository files, so the Kaggle
notebook always contains exactly the code of this repository (no GitHub access needed).

  python tools/build_notebook.py
"""
import base64
import json
import os

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ['src/__init__.py', 'src/data.py', 'src/evaluate.py', 'src/baselines.py', 'src/models.py',
         'src/infer.py', 'src/train_teed.py', 'src/distill.py', 'src/make_tables.py', 'run_all.py',
         'src/teed_ref/__init__.py', 'src/teed_ref/ted.py', 'src/teed_ref/loss2.py',
         'src/teed_ref/AF/__init__.py', 'src/teed_ref/AF/Fsmish.py', 'src/teed_ref/AF/Xsmish.py',
         'src/teed_ref/LICENSE_TEED_MIT']
CKPT_SHA = '0322caf70f588355aaaf59c2bf5872b21a4b7e9f679971a7a3bb1f69b56a01ba'


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


def build(run_cmd='!python run_all.py --minutes_per_run 20 --workers 4 2>&1 | grep -v " it [0-9]*/"'):
    cells = [md("""# TEED yeniden üretimi: BMM6005 vize ödevi (Kaggle)

Bu notebook raporun bütün sayılarını üretir. **Gerekenler (sağ panel → Settings):**
1. **Accelerator:** GPU T4 x2 (ya da GPU P100)
2. **Internet:** On (UDED test seti GitHub'dan indirilir; telefon doğrulaması gerekebilir)
3. **Add Input:** sağ panelde *Add Input* → arama kutusuna `biped` yaz → **xavysp/biped** veri setini ekle

Sonra sağ üstte **Save Version → Save & Run All (Commit)**. Notebook arka planda çalışır (tarayıcıyı kapatabilirsin).
Bitince sürümün *Output* bölümünden **teed_results.zip** dosyasını indir.

Kod: `src/` (yazarların TEED modeli `src/teed_ref/`, MIT lisansı). Ana komut: `python run_all.py`."""),
             code("""import os, sys, glob, torch
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'YOK - Settings > Accelerator > GPU seçin!')
print('CPU sayısı:', os.cpu_count())
found = glob.glob('/kaggle/input/**/edge_maps', recursive=True)
print('BIPED:', found[:3])
assert found, 'BIPED eklenmemiş: Add Input -> biped (xavysp/biped)'
os.makedirs('/kaggle/working/teed-repro', exist_ok=True)
os.chdir('/kaggle/working/teed-repro')""")]
    for f in FILES:
        src = open(os.path.join(R, f)).read()
        d = os.path.dirname(f)
        cells.append(code((f"import os; os.makedirs('{d}', exist_ok=True)\n" if d else '') +
                          f"open('{f}', 'w').write({src!r});"))
    b64 = base64.b64encode(open(os.path.join(R, 'checkpoints/teed_authors/BIPED_5_model.pth'), 'rb').read()).decode()
    cells.append(code("# Yazarların yayımladığı TEED ağırlıkları (github.com/xavysp/TEED, checkpoints/BIPED/5/5_model.pth)\n"
                      "import base64, hashlib, os\nos.makedirs('checkpoints/teed_authors', exist_ok=True)\n"
                      f"B64 = '{b64}'\n"
                      "open('checkpoints/teed_authors/BIPED_5_model.pth', 'wb').write(base64.b64decode(B64))\n"
                      "h = hashlib.sha256(open('checkpoints/teed_authors/BIPED_5_model.pth', 'rb').read()).hexdigest()\n"
                      f"assert h == '{CKPT_SHA}', h\nprint('checkpoint ok')"))
    cells.append(code("!git clone -q --depth 1 https://github.com/xavysp/UDED data/UDED && git -C data/UDED log -1 --format='UDED commit %H'\n"
                      "!pip install -q numba 2>/dev/null; python -c \"import numba, skimage, scipy, cv2; print('ok', numba.__version__, skimage.__version__, cv2.__version__)\""))
    cells.append(md("## Tüm deneyler\nSıra: taban çizgileri → yazarların ağırlıkları → hız ölçümü → yeniden eğitim → damıtma → "
                    "ablasyonlar → ikinci tohum → gürültü → tablolar. Her aşama çıktısını kaydeder; yarıda kalırsa bu hücreyi "
                    "yeniden çalıştırmak kaldığı yerden devam eder. `--minutes_per_run 20`: her TEED eğitimi ~20 dk olacak "
                    "şekilde iterasyon sayısı bir kez ölçülüp bütün eğitimler için sabitlenir (toplam bütçe ≤ 4 saat)."))
    cells.append(code(run_cmd))
    cells.append(code("""# Sonuçları paketle (rapor, arayüz ve README için gereken her şey)
import zipfile, glob, os
keep = (glob.glob('results/**/*', recursive=True) + glob.glob('report/**/*', recursive=True)
        + glob.glob('checkpoints/runs/*/final.pth') + glob.glob('checkpoints/runs/*/train_log.json')
        + glob.glob('outputs/maps/*/UDED/*.png') + glob.glob('outputs/maps/*/*/_infer.json'))
with zipfile.ZipFile('/kaggle/working/teed_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in keep:
        if os.path.isfile(f):
            z.write(f)
print(len(keep), 'dosya ->', round(os.path.getsize('/kaggle/working/teed_results.zip') / 1e6, 1), 'MB')
print(open('results/summary.csv').read())"""))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    return nb


if __name__ == '__main__':
    out = os.path.join(R, 'notebooks', 'kaggle_teed_repro.ipynb')
    json.dump(build(), open(out, 'w'), indent=1)
    print(out, round(os.path.getsize(out) / 1e3), 'KB')
