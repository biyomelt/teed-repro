# TEED yeniden üretimi: Canny'ye karşı küçük bir derin kenar dedektörü

BMM6005 *Bilgisayarlı Görüde İleri Derin Öğrenme Yöntemleri*, vize ödevi (makale yeniden üretimi).

**Yeniden üretilen iddia:** Soria ve diğ., *Tiny and Efficient Model for the Edge Detection
Generalization*, ICCV Workshops 2023, **Tablo 2**: BIPED üzerinde eğitilen TEED (58K parametre,
~30 dk eğitim) UDED test setinde **ODS 0.828 / OIS 0.842**; aynı tabloda Canny **ODS 0.742 / OIS 0.743**.

| Parça | Ne yapılıyor | Kod |
|---|---|---|
| Taban çizgisi | Canny (σ=1, σ=2) ve Sobel+NMS, aynı veri ve aynı ölçütle | `src/baselines.py` |
| Yeniden üretim | (a) yazarların ağırlıkları bizim değerlendirmemizle, (b) TEED'in BIPED'de sıfırdan eğitilmesi (2 tohum) | `src/train_teed.py`, `src/infer.py` |
| Ablasyon | (1) füzyon kaybından izleme (CATS) terimlerinin çıkarılması, (2) eğitim verisinin %25'i, (3) Canny→4 katmanlı CNN bilgi damıtma, (4) gürültüye dayanıklılık | `src/train_teed.py`, `src/distill.py` |
| Değerlendirme | ODS / OIS / AP, BSDS protokolünün Python uyarlaması | `src/evaluate.py` |
| Web arayüzü | Tarayıcıda çalışan sayfa (ONNX Runtime Web) ve yerel Gradio sürümü; Canny ve TEED çıktıları yan yana | `web/`, `app/` |

## Sonuçlar

Kaggle, Tesla T4; bütün eğitimler toplam ~70 dk (her TEED eğitimi ~17 dk, yazarların iterasyon
sayısının %26'sı). Ayrıntı ve tartışma: `report/main.pdf`.

<!-- results-table:start (tools/readme_table.py tarafından results/summary.csv dosyasından üretildi) -->

| Yöntem | UDED ODS | UDED OIS | BIPED-test ODS | BIPED-test OIS |
|---|---|---|---|---|
| Canny, makale Tablo 2 | 0.742 | 0.743 | – | – |
| TEED, makale Tablo 2 | 0.828 | 0.842 | – | – |
| Canny σ=1 (eşik taramalı) | 0.768 | 0.824 | 0.746 | 0.774 |
| Canny σ=2 | 0.763 | 0.807 | 0.771 | 0.793 |
| Sobel + NMS | 0.784 | 0.828 | 0.766 | 0.788 |
| TEED, yazarların ağırlıkları | 0.825 | 0.842 | 0.851 | 0.861 |
| TEED, yeniden eğitim, tohum 0 | 0.816 | 0.809 | 0.827 | 0.838 |
| TEED, yeniden eğitim, tohum 1 | 0.812 | 0.830 | 0.831 | 0.842 |
| Ablasyon: izleme kaybı yok | 0.794 | 0.802 | 0.830 | 0.842 |
| Ablasyon: verinin %25'i | 0.809 | 0.828 | 0.831 | 0.841 |
| Damıtılmış 4 katmanlı CNN | 0.759 | 0.807 | 0.742 | 0.762 |

<!-- results-table:end -->

Bağlantılar: GitHub <https://github.com/biyomelt/teed-repro> · Web arayüzü: Hugging Face Space (`web/`)

## 1. Ortam

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Sınanan sürümler: `results/env.json` ve `results/pip_freeze.txt` (Kaggle çalıştırmasının kaydı).
Tohumlar: TEED eğitimleri 0 ve 1, damıtma 0; gürültü deneylerinde görüntü i için tohum 1000+i.

## 2. Veri

| Veri | Kullanım | İndirme |
|---|---|---|
| BIPED (v2) | eğitim (200 görüntü) ve BIPED-test (50 görüntü) | <https://www.kaggle.com/datasets/xavysp/biped> → `data/BIPED/` altına açın (içinde `edges/imgs`, `edges/edge_maps` olmalı) ya da `BIPED_ROOT` değişkeniyle yolu verin |
| UDED | makalenin Tablo 2 test seti (30 görüntü) | `git clone https://github.com/xavysp/UDED data/UDED` |

Veri setleri ve model ağırlıkları zip'e ve depoya konmamıştır (ödev kuralı). Yazarların ağırlıkları:
```bash
git clone --depth 1 https://github.com/xavysp/TEED /tmp/TEED
mkdir -p checkpoints/teed_authors
cp /tmp/TEED/checkpoints/BIPED/5/5_model.pth checkpoints/teed_authors/BIPED_5_model.pth
```
Bizim eğittiğimiz ağırlıklar `run_all.py` ile yeniden üretilir; kullandığımız kopyalar Kaggle notebook
çıktısındadır (`teed_results.zip` → `checkpoints/runs/`) ve web arayüzü için ONNX hâlleri Hugging Face
Space'tedir (`web/models/`, `tools/export_onnx.py` ile üretilir).

## 3. Ana sonucu üreten tek komut

```bash
python run_all.py
```
Taban çizgileri, yazarların ağırlıkları, yeniden eğitim, ablasyonlar ve tablolar sırayla üretilir
(`results/metrics/*.json`, `results/summary.csv`, `report/tables/*.tex`, `report/figs/*`). Her aşama
çıktısını kaydeder; yarıda kalırsa komut kaldığı yerden devam eder. Yalnız iddiayı kontrol etmek için
(GPU gerekmez, ~3 dk):
```bash
python run_all.py --only env baselines authors
```
Kaggle'da: `notebooks/kaggle_teed_repro.ipynb` (GPU T4, Internet açık, Input olarak `xavysp/biped`).
Rapordaki sayılar bu notebook'un `python run_all.py --minutes_per_run 20 --workers 4` çalıştırmasından
gelir (BIPEDv2 seçimi için `BIPED_ROOT`; Kaggle'da yaklaşık 5 saat, çoğu CPU'daki BIPED-test
değerlendirmesi). Daha kısa bir sürüm için `--fast`.
Bu notebook depodaki kodun aynısını içerir (`tools/build_notebook.py` ile üretilir).

Rapor: `report/` içinde `latexmk -pdf main.tex`. Rapordaki her sayı `report/numbers.tex` ve
`report/tables/` üzerinden `src/make_tables.py` tarafından sonuç dosyalarından yazılır.

## 4. Değerlendirme kodu

Makalede değerlendirme kodu adıyla belirtilmemiştir. ODS/OIS için yaygın kullanılan protokol BSDS500
benchmark'ı ve Dollár'ın *Structured Edge Detection Toolbox* içindeki `edgesEvalDir` (MATLAB) kodudur.
`src/evaluate.py` bu protokolü Python'da yeniden uygular:

* NMS: `edgesNmsMex` ile aynı (yönelim, triangle filtre r=4 ile yumuşatılmış haritanın ikinci
  türevlerinden; r=1, kenar bastırma s=5, m=1.01).
* 99 eşik, her eşikte inceltme (`skimage.morphology.thin` = MATLAB `bwmorph(...,'thin',inf)`).
* Eşleştirme toleransı maxDist = 0.0075 × köşegen. Resmî kod (CSA) eşleşmeyen piksele 100·maxDist
  maliyet verdiği için en iyi çözüm her zaman en çok eşleşmeli çözümdür; burada aynı sayı
  Hopcroft–Karp en büyük eşleştirmesiyle (numba) bulunur.
* ODS: veri kümesi toplamında en iyi eşik (komşu eşikler arası doğrusal ara değerlemeyle,
  `findBestRPF` gibi). OIS: görüntü başına en iyi eşik. AP: duyarlılık 0:0.01:1'de ara değerlenmiş kesinlik.

Bilinen farklar: resmî kod kesinlik ve duyarlılığı ayrı ayrı sayabilir (birden çok GT varsa); UDED ve
BIPED'de tek GT olduğu için fark yoktur. OIS'te ara değerleme yapılmaz. Doğrulama: yazarların
ağırlıklarıyla UDED'de bu kod makaledeki değere çok yakın sonuç verir (bkz. rapor Tablo 1).

pyEdgeEval paketi denenmiş, Python 3.13'te derlenemediği için kullanılmamıştır.

## 5. Web arayüzü

İki sürüm var, ikisi de yalnız çıkarım yapar:

* **`web/` (yayımlanan, Hugging Face Static Space):** tek HTML sayfası. TEED ve damıtılmış CNN
  ONNX'e çevrilip (`tools/export_onnx.py`, PyTorch ile farkı ~1e-6) ONNX Runtime Web ile **tarayıcıda**
  çalıştırılır; Canny sayfadaki JavaScript uygulamasıdır (Gauss → Sobel → NMS → histerezis; OpenCV
  çıktısıyla piksellerin ~%99'u örtüşür). Görüntü hiçbir sunucuya gönderilmez, dolayısıyla saklanmaz.
  Hugging Face ücretsiz hesaplarda Gradio Space'i ücretli plana bağladığı için bu yol seçildi.
  Yerelde: `cd web && python -m http.server` → <http://localhost:8000>.
* **`app/` (Gradio, yerel çalıştırma için):** `cd app && pip install -r requirements.txt && python app.py`.

## 6. Kullanılan hazır kodlar ve ağırlıklar

* TEED modeli ve kayıpları: <https://github.com/xavysp/TEED> (commit `40fa4b1`, MIT lisansı),
  `src/teed_ref/` altına değiştirilmeden kopyalandı (yalnız import yolları düzeltildi).
  Lisans: `src/teed_ref/LICENSE_TEED_MIT`.
* Yazarların ağırlıkları: aynı depo, `checkpoints/BIPED/5/5_model.pth`
  (SHA-256 `0322caf7…a01ba`), burada `checkpoints/teed_authors/BIPED_5_model.pth`.
* ONNX Runtime Web 1.20.1 (`web/ort/`, MIT, Microsoft): npm paketi `onnxruntime-web`.
* UDED: <https://github.com/xavysp/UDED> (commit `392e215`). BIPED: Kaggle `xavysp/biped`.
* Eğitim döngüsü, veri artırma, taban çizgileri, değerlendirme, damıtma ve arayüz bu depoda yazıldı.

## 7. Yapay zekâ kullanımı

Kodun ilk taslağı, hata ayıklama ve rapor taslağı için Claude (Anthropic) kullanıldı; ayrıntılı beyan
raporun sonundadır. Tablolardaki bütün sayılar `run_all.py` çalıştırmasının ürettiği dosyalardan gelir.

## Dizin

```
run_all.py              tek komut
src/                    veri, model, eğitim, taban çizgisi, değerlendirme, tablolar
src/teed_ref/           yazarların TEED kodu (MIT)
checkpoints/            yazarların ağırlıkları; runs/ altında bizim eğittiklerimiz
notebooks/              Kaggle notebook'u
web/                    tarayıcıda çalışan arayüz (Hugging Face Static Space)
app/                    Gradio arayüzü (yerel)
results/                metrikler, zamanlama, ortam kaydı
report/                 LaTeX rapor (CVPR şablonu)
proposal/               1 sayfalık öneri
```
