# Savunma notları (sunum ve soru-cevap için)

Hoca sunumda kodun herhangi bir parçasını sorabilir. Bu dosya her parçayı sade dille, dosya ve
fonksiyon adıyla anlatıyor. Sunumdan önce bir kez baştan sona oku.

---

## 1. Tek cümlede ödev

TEED makalesinin Tablo 2'sindeki iddiayı (BIPED'de eğitilen 58K parametreli TEED, UDED'de
ODS 0.828 / OIS 0.842 ile Canny'yi (0.742 / 0.743) geçiyor) kendi değerlendirme kodumuzla ve kendi
eğitimimizle sınadık.

## 1b. Ezberlenecek beş sayı (UDED, ODS)

* Makale: TEED **0.828**, Canny **0.742**.
* Yazarların ağırlıkları, bizim ölçüm kodumuz: **0.825** (ölçüm doğrulandı).
* Bizim sıfırdan eğitimimiz (2 tohum ortalaması): **0.814** (yazarların iterasyonunun %26'sı, her eğitim ~17 dk T4).
* Eşik taramalı Canny σ=1: **0.768**; Sobel+NMS: **0.784**.
* Ablasyon: izleme kaybı yok **0.794** (−0.022); verinin %25'i **0.809** (−0.007, tohum gürültüsü mertebesinde).
* Gürültü σ=25: TEED 0.825 → **0.714**, Canny 0.768 → **0.761**.

## 1c. Web arayüzü neden böyle?
Hugging Face ücretsiz hesaplarda Gradio Space'i ücretli plana bağladı. Bu yüzden `web/` klasöründe
tarayıcıda çalışan bir sayfa yaptık: TEED ve öğrenci CNN ONNX'e çevrildi (`tools/export_onnx.py`,
PyTorch ile farkı ~1e-6), ONNX Runtime Web ile kullanıcının tarayıcısında çalışıyor; Canny sayfadaki
JavaScript ile (OpenCV ile piksellerin ~%99'u aynı). Görüntü hiçbir sunucuya gitmediği için
"görüntü saklanmaz" şartı kendiliğinden sağlanıyor. Gradio sürümü `app/` içinde yerel çalıştırma için duruyor.

## 2. Kavramlar (bilmen gerekenler)

| Kavram | Sade anlatım |
|---|---|
| Kenar haritası | Her piksel için "burası kenar mı" olasılığı (0–1). |
| NMS (non-maximum suppression) | Kalın kenar şeridini, kenara dik yönde yerel tepe olmayan pikselleri sıfırlayarak tek piksele indirir. Canny'nin içinde de vardır. |
| İnceltme (thinning) | Eşiklenmiş ikili haritayı 1 piksel kalınlığa indirir (MATLAB `bwmorph thin`). |
| Toleranslı eşleştirme | Tahmin edilen kenar pikseli ile GT pikseli, aralarındaki uzaklık köşegenin %0.75'inden küçükse eşleşebilir; her piksel en fazla bir kez eşleşir. |
| Kesinlik (P) | Tahmin edilen kenar piksellerinin ne kadarı doğru (eşleşti). |
| Duyarlılık (R) | GT kenar piksellerinin ne kadarı bulundu. |
| F | 2PR/(P+R). |
| ODS | Bütün veri seti için **tek bir eşik** seçilir; o eşikte toplam F. "Optimal Dataset Scale". |
| OIS | Her görüntü için **kendi en iyi eşiği** seçilir; sonra toplanır. Her görüntüye kendi eşiği verildiği için OIS ≥ ODS olur. |
| AP | Kesinlik–duyarlılık eğrisinin altındaki alan. |
| Bilgi damıtma | Bir "öğretmen"in (burada Canny) çıktısını hedef alarak bir "öğrenci" ağı eğitmek; etiket gerekmez. |
| Ablasyon | Tek bir bileşeni çıkarıp/küçültüp etkisini ölçmek; geri kalan her şey aynı tutulur. |

## 3. Dosya dosya kod

### `src/evaluate.py`: ölçüm (en çok sorulacak yer)
* `edges_nms(E)`: Dollár'ın `edgesNmsMex` fonksiyonunun Python karşılığı. Önce `edge_orientation`
  haritayı triangle filtreyle (r=4) yumuşatıp ikinci türevlerden kenarın normal yönünü bulur.
  Sonra her piksel, normal yönde ±1 piksel uzaktaki (bilineer ara değerlenmiş) komşularından
  küçükse sıfırlanır. Kenardaki 5 piksel bastırılır.
* `eval_image(...)`: Bir görüntü için 99 eşiğin her birinde: eşikle → inceltme (`thin`) →
  `match_count`. Eşleşen sayısı ve toplam sayılar döner.
* `match_count(...)`: Tahmin pikselleri ile GT pikselleri arasında "uzaklık ≤ yarıçap" grafiğini
  kurar (`_disk_offsets` yarıçap içindeki tüm kaydırmaları verir), sonra `_hopcroft_karp` ile
  **en büyük birebir eşleştirmeyi** bulur.
* **Soru: Neden resmî kodun CSA'sı yerine Hopcroft–Karp?** Resmî kod eşleşmeyen piksele
  100×maxDist ceza verir; bir eşleşmenin maliyeti en fazla maxDist olduğu için bir eşleşme daha
  eklemek her zaman maliyeti düşürür. Yani en ucuz çözüm = en çok eşleşmeli çözüm. P ve R yalnız
  eşleşme **sayısına** bağlı olduğu için sonuç aynıdır. Hopcroft–Karp en büyük eşleştirmeyi bulan
  klasik algoritmadır (1973).
* **Soru: Neden numba?** scipy'nin eşleştirme fonksiyonu bazı eşiklerde dakikalarca takıldı;
  aynı algoritmayı numba ile derleyip rastgele graflarda scipy ile aynı sonucu verdiğini sınadık.
* `aggregate(...)`: ODS (toplam sayılardan, komşu eşikler arasında ara değerlemeyle, resmî
  `findBestRPF` gibi), OIS (görüntü başına en iyi eşik), AP.
* **Doğrulama kanıtı:** yazarların ağırlıklarıyla UDED'de bizim kodumuz makaleye çok yakın sonuç
  veriyor (rapor Tablo 1, "TEED, yazarların ağırlıkları" satırı).

### `src/baselines.py`: Canny ve Sobel
* `canny_sweep_map`: 99 farklı yüksek eşikle Canny çalıştırır ve sonucu tek haritaya kodlar
  (piksel değeri = kenar olduğu en büyük eşik indeksi). Değerlendirmede eşik t_k, tam olarak
  Canny(H_k) çıktısını verir. Böylece Canny de ODS/OIS ile adil biçimde ölçülür.
  Alçak eşik = 0.4 × yüksek eşik; σ Gauss yumuşatması.
* **Soru: Neden makaledeki Canny'den daha iyi çıktı?** Makale Canny ayarını yazmıyor. Makalede
  OIS ≈ ODS olması tek bir sabit ikili harita kullanıldığını düşündürüyor (ikili haritada eşik
  taraması yapılamaz). Biz eşik taraması yaptık: hem ODS'de veri setine en uygun eşiği hem de
  OIS'te görüntü başına eşiği seçebildik. Sabit H=100 ile tek harita değerlendirdiğimizde sonuç
  makaleye yaklaşıyor (rapor Tablo 1).
* `sobel_map`: Gradyan büyüklüğü; NMS değerlendirmede uygulanır.

### `src/data.py`: veri
* `BipedTrainOnTheFly`: 200 eğitim görüntüsünü belleğe alır; her örnekte rastgele: tam/sol yarı/sağ
  yarı, yansıma, 16 açıdan biri, gama (1, 0.303, 0.606), sonra 300×300 kesit (döndürülmüş görüntüde
  siyah köşe içermeyen yerden, `_crop` integral görüntüyle kontrol eder). Etiket kuralı yazarlarınki:
  `gt/255`, >0.1 ise +0.2, [0,1]'e kırp.
* **Soru: Neden on-the-fly?** Yazarların 57.600 dosyalık artırılmış kopyası paylaşılmamış;
  aynı tür artırmaları anlık üretiyoruz. Fark: dağılım aynı türden ama birebir aynı değil.

### `src/train_teed.py`: eğitim
* Model `src/teed_ref/ted.py` (yazarlarınki, değiştirilmedi). Kayıp: 3 yan çıkış için
  `bdcn_loss2` (ağırlıklar 1.1, 0.7, 1.1) + füzyon çıkışı için `cats_loss` (doku 0.01, sınır 3.0).
* Adam lr 8e-4, 5. epokta 8e-5, wd 2e-4, yığın 8, 6 epok.
* `--iters_per_epoch`: bütçe. Yazarların epoğu 7200 iterasyon; biz hız ölçümüne göre daha az
  kullandık (`results/schedule.json`).
* `--no_tracing`: ablasyon, CATS'in doku ve sınır terimlerini 0 yapar.
* `--fraction 0.25`: ablasyon, 200 görüntünün 50'si.

### `src/distill.py`: damıtma
* Öğretmen: Canny(σ=1, H=100) — etiket kullanılmadan seçilmiş sabit ayar.
* Öğrenci: `TinyEdgeCNN` (models.py), 4 adet 3×3 konvolüsyon, ~5K parametre.
* Kayıp: sınıf dengeli ikili çapraz entropi (kenar pikselleri az olduğu için ağırlıklandırılır).
* İki ölçüm: öğrenci–GT (gerçek kenar başarısı) ve öğrenci–öğretmen (ne kadar iyi taklit ediyor).

### `src/infer.py`, `src/models.py`
* `teed_edge_map`: yazarların test ön işlemi (512'den küçükse ×1.5, 8'in katı, ortalama çıkarma),
  sigmoid, görüntü başına min–max, özgün boyuta dönüş.

### `run_all.py`: tek komut
* Aşamalar sırayla: env → baselines → authors → speed → main → distill → abl_trace → abl_data →
  seed1 → noise → tables. Her aşama çıktısı varsa atlanır (kaldığı yerden devam).

### `src/make_tables.py`
* Bütün tabloları ve `report/numbers.tex` makrolarını sonuç dosyalarından yazar. Rapordaki
  hiçbir sayı elle yazılmadı.

### `app/app.py`: arayüz
* Görüntü numpy dizisi olarak bellekte işlenir, diske yazılmaz; Gradio önbelleği 5 dk'da silinir.
* Canny σ ve eşik kaydırıcıları; TEED (bizim ağırlıklar) ve damıtılmış CNN çıktısı yan yana.

## 4. Zor sorular ve kısa cevaplar

1. **"Sonucun makaleden farklı, neden?"** — Önce ölçüm kodunun doğru olduğunu yazarların
   ağırlıklarıyla gösterdik; fark eğitimden geliyor: (a) daha az iterasyon (bütçe), (b) artırmanın
   anlık üretilmesi, (c) tohum değişkenliği (iki tohum arasındaki fark raporda), (d) UDED'in yalnız
   30 görüntü olması (tek görüntü ODS'yi oynatabilir).
2. **"Model seçimini test setiyle mi yaptınız?"** — Hayır. Son epoğun (6.) modelini önceden
   belirledik; test seti eğitim boyunca hiç kullanılmadı. (Yazarların kodu her epok test setinde
   doğrulama yapıyor; bunu raporda belirsizlik olarak not ettik.)
3. **"Canny'yi haksız biçimde mi güçlendirdiniz?"** — Hayır; her iki sürümü de raporladık:
   taramalı (ODS/OIS için doğru protokol) ve sabit eşikli (makalenin muhtemel ayarı).
4. **"Ablasyon neden tek değişkenli?"** — Tohum, takvim, veri sırası aynı; yalnız kayıp terimi ya
   da veri miktarı değişti.
5. **"maxDist neden 0.0075?"** — BSDS ve edgesEvalDir varsayılanı; makale yazmadığı için bunu
   kullandık ve yazarların ağırlıklarıyla doğruladık.
6. **"GPU süresi ne kadar?"** — Rapor Tablo (Eğitim süreleri), `results/timing.json` ve her
   eğitimin `train_log.json` dosyası.
7. **"Yapay zekâyı nasıl kullandın?"** — Kodun ve raporun ilk taslağı, hata ayıklama. Deneyleri ben
   çalıştırdım, sayılar dosyalardan otomatik geldi; beyan raporun sonunda.
