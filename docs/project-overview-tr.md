# Proje Genel Raporu: DNA Metilasyon Profillerinden Kronolojik İnsan Yaşı Tahmini

Bu belge, **Human Age Estimation from DNA Methylation Profiles Using Feature Selection and Regression Models** başlıklı biyoinformatik dönem projesinin genel hatlarını ve iki kişilik görev dağılımını (**Furkan** ve **Sami**) özetler. Hem temel (`k=10..1000`) hem de genişletilmiş (`k=10..5000`, `SVR`, `Gradient Boosting`, bootstrap güven aralıkları ve cinsiyet/etnik köken alt grup analizi) sonuçları kapsar. Final raporu ve sunum slaytları için ortak referans metni olarak hazırlanmıştır.

---

## 1. Projenin Genel Özeti

DNA metilasyonu, DNA dizisini değiştirmeden gen ifadesini düzenleyen epigenetik bir mekanizmadır ve insan yaşamı boyunca belirli CpG bölgelerinde öngörülebilir biçimde değişir. Bu projede, Hannum et al. (2013) çalışmasına ait kamuya açık **NCBI GEO GSE40279** tam kan veri seti kullanılarak kronolojik insan yaşı tahmin edilmiştir.

Projenin üç temel hedefi vardır:
1. Yüksek boyutlu (`656 örnek × 470,043 CpG`) DNA metilasyon matrisini tekrarlanabilir ve veri sızıntısına (data leakage) kapalı bir boru hattıyla işlemek.
2. Özellik sayısı (`10` ile `5000` CpG arası) değiştikçe **Elastic Net**, **SVR**, **Gradient Boosting** ve **Random Forest** regresyon modellerinin tahmin hatasını ortalama yaş taban modeliyle kıyaslamak.
3. Seçilen CpG bölgelerinin çapraz doğrulama katları arasındaki kararlılığını, yaş/cinsiyet/etnik köken bazlı hata ve yaşlanma ivmesi dağılımını, ayrıca biyolojik gen karşılıklarını değerlendirmek.

### Ana Sonuç Özeti (132 Dokunulmamış Hold-Out Test Örneği)

| Model | En İyi CpG Sayısı | 5 Katlı CV MAE (Yıl) | Hold-Out Test MAE (%95 Bootstrap GA) | Test RMSE (Yıl) | Test R² | Wilcoxon (vs. Elastic Net) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean age (Referans) | 0 | 11.89 ± 0.39 | 11.99 (10.55–13.65) | 14.98 | -0.000 | `p < 0.0001` |
| Random Forest | 50 | 4.43 ± 0.12 | 4.32 (3.81–4.86) | 5.32 | 0.874 | `p < 0.0001` |
| Gradient Boosting | 500 | 4.12 ± 0.11 | 4.27 (3.81–4.77) | 5.12 | 0.883 | `p < 0.0001` |
| SVR (RBF) | 500 | 4.08 ± 0.29 | 3.64 (3.18–4.14) | 4.60 | 0.906 | `p = 0.0005` |
| Elastic Net (Temel) | 1000 | 3.61 ± 0.12 | 3.27 | 4.13 | 0.924 | - |
| **Elastic Net (En İyi)** | **5000** | **3.32 ± 0.14** | **2.86 (2.50–3.21)** | **3.53** | **0.945** | Referans |

### Görev ve Anlatım Paylaşımı

| Ekip Üyesi | Sorumluluk Alanı | İlgili Kod Dosyaları | İlgili Çıktı ve Görseller |
| --- | --- | --- | --- |
| **Furkan** | Veri toplama, doğrulama, matris hazırlama, demografik metaveri çıkarma, ön işleme, EDA ve veri bölme | `download_gse40279.py`, `prepare_gse40279.py`, `extract_metadata.py`, `dataset_io.py`, `eda.py` | `data/README.md`, `docs/extended_figures/01_age_distribution.png` |
| **Sami** | Özellik seçimi, modelleme, çapraz doğrulama, kararlılık, istatistiksel testler, biyolojik anotasyon ve değerlendirme | `train.py`, `annotate_cpgs.py`, `statistical_analysis.py`, `plot_results.py`, `run_full_pipeline.py`, `tests/test_pipeline.py` | `docs/extended_figures/02–07_*.png`, `docs/tables/*.csv`, `docs/extended_tables/*.csv` |

---

## 2. Furkan'ın Bölümü: Veri Hazırlama, Ön İşleme ve Keşifsel Analiz

### 2.1 Veri Kaynağı ve Biyolojik Ölçüm Birimi
Çalışmada **NCBI GEO GSE40279** kohortu kullanılmıştır. Bu veri seti, Illumina HumanMethylation450 dizisi ile ölçülmüş **656 sağlıklı yetişkinin tam kan** örneklerini içerir. Her CpG bölgesi için kaydedilen değerler **beta değerleridir** ve `[0, 1]` aralığında yer alır. `0` değeri ilgili bölgenin hiç metillenmediğini, `1` değeri ise tüm kopyalarda tam metillendiğini gösterir.

### 2.2 Veri İndirme ve Bütünlük Doğrulaması (`download_gse40279.py`)
NCBI GEO üzerindeki sıkıştırılmış `GSE40279_series_matrix.txt.gz` dosyası yaklaşık **1.18 GiB (`1,237,679,628` bayt)** boyutundadır.
- Tek bağlantılı indirmede sunucu hız sınırlaması yaşandığı için 8 paralel HTTP Range akışı kullanan ve yarıda kalırsa devam edebilen `download_gse40279.py` betiği yazılmıştır.
- İndirilen ham arşiv SHA-256 özeti (`1f6ef8b5ce08f9a5f1c09b047b36d1f3342757b6e8e19dce0398581bb76807eb`) ile doğrulanmıştır.
- Hızlı geliştirme testleri için 256 KiB önek indiren `--pilot` modu ile Illumina 450K platform anotasyonunu ve Hannum 71-CpG referansını indiren `--annotations` modu eklenmiştir.

### 2.3 Matris Ayrıştırma, Metaveri Çıkarma ve Format Optimizasyonu (`prepare_gse40279.py`, `extract_metadata.py`, `dataset_io.py`)
Ham GEO serisi matris dosyası üst kısımda örnek metaverilerini (`!Sample_geo_accession`, `!Sample_characteristics_ch1`), alt kısımda ise prob × örnek tablosunu barındırır.
- **Örnek, yaş ve demografi eşleştirme:** 656 örneğin GEO erişim numaraları (`GSM...`) ile yaş, cinsiyet (`338` kadın, `318` erkek) ve etnik köken (`426` Caucasian - European, `230` Hispanic - Mexican) metaverileri birebir eşleştirilmiştir.
- **Prob filtreleme:** Yalnızca standart `cg\d{8}` desenine uyan **470,043 CpG probu** alınmıştır.
- **Kalite ve şema kontrolleri:** Tüm beta değerlerinin `[0, 1]` aralığında olduğu, yaş değerlerinin sonlu ve negatif olmadığı doğrulanmış, örnekler `sample_id` sırasına göre deterministik biçimde dizilmiştir.
- **Neden `.npz` formatı seçildi:** 656 × 470,043 boyutundaki matris metin tabanlı CSV olarak kaydedildiğinde ~3.2 GB yer kaplamakta ve okunması dakikalar sürmektedir. İkili `float32` `.npz` formatı boyutu **1.19 GB** düzeyinde tutar ve veriyi 1 saniyenin altında belleğe yükler.

### 2.4 Keşifsel Veri Analizi (EDA) Bulguları (`eda.py`)
- **Örnek ve özellik sayısı:** `656` örnek, `470,043` CpG probu (toplam `308,348,208` ölçüm hücresi).
- **Eksik veri ve sabit prob kontrolü:** Eksik değer oranı `%0.0000` (`0` eksik hücre) ve sıfır varyanslı prob sayısı `0` olarak doğrulanmıştır.
- **Yaş dağılımı:** Katılımcı yaşları `19.0` ile `101.0` yıl arasındadır. Ortalama yaş `64.04 ± 14.74` yıl, medyan yaş `65.0` yıldır (`Q1 = 54.0`, `Q3 = 75.0`). Katılımcıların `%74.2`'si 55 yaş ve üzerindedir:

| Yaş Grubu | Toplam Örnek | Oran (%) | Geliştirme Seti (%80) | Hold-Out Test Seti (%20) |
| --- | ---: | ---: | ---: | ---: |
| `<40` | 35 | 5.34 | 28 | 7 |
| `40-54` | 134 | 20.43 | 105 | 29 |
| `55-69` | 245 | 37.35 | 198 | 47 |
| `70+` | 242 | 36.89 | 193 | 49 |
| **Toplam** | **656** | **100.00** | **524** | **132** |

### 2.5 Veri Bölme ve Sızıntı Önleme Stratejisi
Veri seti **%80 geliştirme (`n=524`)** ve **%20 kilitli final test (`n=132`)** olarak ayrılmıştır (`SEED = 42`).
- Yaş çeyrekliklerine dayalı **katmanlı (stratified) bölme** sayesinde geliştirme ortalaması (`64.0` yıl) ile test ortalaması (`64.3` yıl) neredeyse özdeş kalmıştır (`docs/extended_figures/01_age_distribution.png`).
- Final test seti tüm keşifsel korelasyon taramalarının ve hiperparametre seçimlerinin dışında tutulmuştur.

### Furkan'ın Anlatımda Vurgulayacağı 3 Nokta
1. **Büyük ölçekli veri mühendisliği:** 308 milyon hücrelik ham GEO verisinin doğrulama kontrolleriyle hatasız ve hızlı `.npz` formatına dönüştürülmesi.
2. **Veri dağılımı ve demografi farkındalığı:** Eksik veri olmaması, yaşların 55+ aralığında yoğunlaşması (`%74`) ve cinsiyet/etnik köken metaverisinin çıkarılması.
3. **Veri sızıntısına kapalı hazırlık:** Yaş katmanlı `%80/%20` ayrım sayesinde 132 kişilik test setinin tamamen dokunulmadan modelleme aşamasına devredilmesi.

---

## 3. Sami'nin Bölümü: Özellik Seçimi, Modelleme, İstatistiksel Doğrulama ve Biyolojik Anlam

### 3.1 Sızıntısız Modelleme Boru Hattı (`train.py`)
`p >> n` (`470,043` özellik, `524` geliştirme örneği) probleminde aşırı öğrenmeyi ve veri sızıntısını önlemek için tüm ön işleme adımları **5 katlı yaş katmanlı çapraz doğrulama** döngüsünün içine alınmıştır.
- Her eğitim katında yalnızca o katın eğitim örnekleri kullanılarak medyan doldurma ve tek değişkenli `f_regression` F-skoru hesaplanır.
- 470,043 sütunu her hiperparametre denemesinde yeniden taramak yerine F-skorları her kat için 50,000 sütunluk bellek dostu bloklarla bir kez hesaplanır (otomatik testle `scikit-learn` `f_regression` ile birebir eşitliği doğrulanmıştır).
- `StandardScaler` yalnızca eğitim katında seçilen `k` sütuna fit edilir.

### 3.2 Karşılaştırılan Modeller ve Özellik Alt Kümeleri
Beş model ailesi dokuz farklı CpG alt küme boyutunda (`k ∈ {10, 25, 50, 100, 250, 500, 1000, 2000, 5000}`) karşılaştırılmıştır:
- **Mean age (`DummyRegressor`):** Referans (taban) modeli.
- **Elastic Net:** L1 (seyreklik) ve L2 (korelasyon dengesi) düzenlileştirmeli doğrusal regresyon (`max_iter=50_000, tol=1e-3`, sıfır yakınsama uyarısı). En iyi ayar: `k=5000, alpha=0.1, l1_ratio=0.05` (temel `k <= 1000` aramasında `k=1000, alpha=1.0, l1_ratio=0.1`).
- **SVR (RBF çekirdekli):** Doğrusal olmayan çekirdek regresyonu (`k=500` noktasında en iyi CV).
- **Gradient Boosting:** Artırmalı ağaç topluluğu (`k=500` noktasında en iyi CV).
- **Random Forest:** Paralel ağaç topluluğu (`200` ağaç, `k=50` noktasında en iyi CV).

### 3.3 Özellik Sayısı Ölçeklenmesi, Hold-Out Test ve İstatistiksel Anlamlılık
(`docs/extended_figures/02_mae_vs_cpg_count.png`, `04_predicted_vs_actual_age.png`, `06_bootstrap_test_mae_ci.png`)
- **10 CpG ile büyük sıçrama:** Ortalama yaş modelinin `11.89` yıllık CV hatası yalnızca 10 CpG ile `4.61` yıla (`-%61`) düşer.
- **Doğrusal vs. doğrusal olmayan ölçeklenme:**
  - **Random Forest** `k=50` noktasında zirve yapar (`4.43` yıl CV MAE) ve gürültülü problar eklendikçe `5.55` yıla geriler.
  - **SVR** (`4.08` yıl CV) ve **Gradient Boosting** (`4.12` yıl CV) `k=500` civarında doygunluğa ulaşır.
  - **Elastic Net** zayıf probları sıfırlayıp küçülterek `k=5000` noktasında `3.32` yıl CV MAE ve **`2.86` yıl hold-out test MAE (`%95 GA: 2.50–3.21`, `RMSE = 3.53` yıl, `R² = 0.945`)** değerine ulaşır (`2,506` aktif ağırlık).
- **İstatistiksel anlamlılık (`statistical_analysis.py`):** 132 hold-out örneğinde yapılan eşleştirilmiş Wilcoxon işaretli sıra testleri, Elastic Net'in (`k=5000`) tüm rakip modellere karşı istatistiksel olarak anlamlı biçimde daha düşük hata ürettiğini doğrular (`SVR`'ye karşı `p = 0.0005`, `Random Forest`, `Gradient Boosting` ve `Mean age` modellerine karşı `p < 0.0001`).

### 3.4 CpG Seçim Kararlılığı (Selection Stability)
5 CV katı arasındaki **ikili Jaccard benzerliği** (`docs/extended_figures/03_cpg_selection_stability.png`):
- `k=10`: ortalama Jaccard `0.773` (`7/10` CpG tüm 5 katta ortak)
- `k=50`: ortalama Jaccard `0.649` (`26/50` CpG tüm 5 katta ortak)
- `k=1000`: ortalama Jaccard `0.735` (`731/1000` CpG tüm 5 katta ortak)
- `k=5000`: ortalama Jaccard `0.690` (`3,363/5,000` CpG tüm 5 katta ortak)

### 3.5 Yaş, Cinsiyet ve Etnik Köken Alt Grup Analizi
(`docs/extended_figures/05_residuals_by_age_group.png`, `07_age_acceleration_by_subgroup.png`)

**Yaş grupları (Elastic Net `k=5000`, hold-out test):**

| Yaş Grubu | Test Örnek Sayısı | Elastic Net MAE (Yıl) | Elastic Net Ortalama Sapma (Yıl) | Random Forest MAE (Yıl) |
| --- | ---: | ---: | ---: | ---: |
| `<40` | 7 | 2.72 | +2.22 | 4.04 |
| `40-54` | 29 | 2.77 | +1.67 | 4.69 |
| `55-69` | 47 | **2.33** | +1.03 | **3.02** |
| `70+` | 49 | 3.43 | -1.19 | 5.38 |

- En düşük hata verinin en yoğun olduğu `55–69` grubunda (`2.33` yıl), en yüksek hata ise ileri yaş biyolojik farklılaşması ve ortalamaya dönüş etkisiyle `70+` grubunda (`3.43` yıl, `-1.19` yıl sapma) görülür. Ağaç modelleri 85–101 yaş aralığında tavan etkisine takılırken Elastic Net 101 yaşına kadar `y = x` doğrusunu izler.

**Cinsiyet ve etnik köken (Epigenetik Yaşlanma İvmesi, `gse40279_subgroup_errors.csv`):**
- **Etnik köken:** Tüm 656 örneğin birleşik (OOF + test) Elastic Net tahminlerinde `Hispanic - Mexican` grubu `Caucasian - European` grubuna kıyasla istatistiksel olarak anlamlı biçimde daha düşük epigenetik yaşlanma ivmesi gösterir (`-0.84` yıla karşı `+0.45` yıl, Mann-Whitney `p = 0.0001`). 132 kişilik test alt setinde de yön aynıdır (`-0.61` vs `+0.27` yıl, küçük örneklem nedeniyle `p = 0.34`).
- **Cinsiyet:** Birleşik tahminlerde erkeklerde hafif pozitif yaşlanma ivmesi eğilimi (`+0.15` vs `-0.14` yıl) gözlenmekle birlikte bu fark istatistiksel olarak anlamlı değildir (`p = 0.40` birleşik, `p = 0.95` test).

### 3.6 Biyolojik Anotasyon ve Hannum (2013) Karşılaştırması (`annotate_cpgs.py`)
Seçilen CpG probları resmi NCBI GEO **GPL13534 (Illumina 450K)** manifesti ve **Hannum et al. (2013)** 71 belirteç listesi ile eşleştirilmiştir (`docs/tables/gse40279_top_annotated_cpgs.csv`, `docs/extended_tables/gse40279_extended_hannum_overlap.csv`):
- **Başlıca yaşlanma genleri:** `cg16867657` (**ELOVL2**, `r = +0.855`), `cg22454769` / `cg06639320` (**FHL2**, `r = +0.744 / +0.739`), `cg07553761` (**TRIM59**, `r = +0.706`), `cg19283806` (**CCDC102B**, `r = -0.671`) ve `cg16054275` (**F5**, `r = -0.650`).
- **Hannum (2013) örtüşmesi:** Hannum'un 69 `cg` probundan `k=1000` kümesi **64 tanesini (`%92.75`)**, `k=5000` kümesi ise **68 tanesini (`%98.55`)** yakalamış ve sıfır olmayan ağırlık verdiği `2,506` CpG içinde **65 tanesini (`%94.20`)** korumuştur.

### Sami'nin Anlatımda Vurgulayacağı 3 Nokta
1. **Model mimarisi ve istatistiksel üstünlük:** Elastic Net'in `2.86` yıl MAE (`R² = 0.945`) ile tüm doğrusal olmayan modelleri istatistiksel olarak anlamlı biçimde (`p <= 0.0005`) geçmesi ve 90–101 yaş aralığında tavan etkisine takılmaması.
2. **Güvenilirlik ve alt grup analizi:** Bootstrap güven aralıkları, %70 civarında 5-kat seçim kararlılığı ve etnik köken/yaş grubu artık desenleri.
3. **Biyolojik tutarlılık:** *ELOVL2*, *FHL2*, *TRIM59* gibi ana yaşlanma genlerinin ve Hannum (2013) belirteçlerinin `%93–%99`'unun bağımsız olarak yakalanması.

---

## 4. Anlatım Akışı, Kısıtlılıklar ve Muhtemel Sorular

### Furkan'dan Sami'ye Geçiş Önerisi
> *"Özetle 656 örneklik ve 470,043 CpG'lik veriyi doğrulayarak hızlı `.npz` formatına getirdik, eksik veri, yaş ve demografi dağılımını inceledik, ardından veriyi yaş katmanlı olarak `%80` geliştirme ve `%20` dokunulmamış test seti şeklinde ayırdık. Şimdi Sami bu sızıntısız boru hattı üzerindeki model karşılaştırmalarını, istatistiksel testleri ve biyolojik doğrulama sonuçlarını anlatacak."*

### Çalışmanın Temel Kısıtlılıkları
- **Tek kohort değerlendirmesi:** Sonuçlar GSE40279 içinde elde edilmiştir. Bağımsız kohortlarda, farklı platformlarda (EPIC 850K) veya farklı dokularda dış doğrulama gereklidir.
- **Hücre bileşimi etkisi:** Tam kan metilasyonu yaşla değişen lökosit alt tip oranlarından etkilenir. Hücre tipi düzeltmesi (deconvolution) gelecek çalışma olarak bırakılmıştır.
- **Prob kapsamı:** Yalnızca `cg` probları modellenmiş, Hannum saatindeki 2 adet non-CpG (`ch`) probu kapsam dışında bırakılmıştır.

### Olası Sorular ve Kısa Yanıtlar
1. **Veri sızıntısını nasıl önlediniz?**
   Test seti (`%20`) en başta ayrıldı ve yalnızca final değerlendirmede bir kez kullanıldı. Geliştirme setindeki 5 katlı CV içinde medyan doldurma, `f_regression` özellik seçimi ve `StandardScaler` her katta yalnızca eğitim verisiyle öğrenildi.
2. **Neden Elastic Net, Random Forest, Gradient Boosting ve SVR'den daha başarılı oldu?**
   Epigenetik yaş sinyali çok sayıda CpG'nin küçük ve doğrusal (eklemeli) katkılarının birleşimidir. Elastic Net'in L1+L2 cezası `p >> n` yapısında gürültüyü bastırırken uç yaşlarda (90–101) doğrusal dışkestirim yapabilir. Ağaç ve çekirdek tabanlı modeller ise yüksek boyutta gürültüye daha duyarlıdır ve uç yaşlarda tavan etkisine takılır.
3. **5000 CpG pratikte çok fazla değil mi, daha az CpG ile panel kurulabilir mi?**
   Evet. Yalnızca `50` veya `100` CpG ile (özelliklerin `%99.98`'i elenerek) Elastic Net ~4.0 yıl CV MAE verir. Maliyetin kritik olduğu klinik veya adli panellerde 50–100 CpG, araştırma amaçlı en yüksek doğrulukta ise `k=5000` (`2.86` yıl MAE) tercih edilir.
4. **Cinsiyet ve etnik köken farkları istatistiksel olarak anlamlı mı?**
   Etnik köken farkı birleşik örneklemde oldukça anlamlıdır (`p = 0.0001`, Hispanik grupta daha düşük yaşlanma ivmesi). Cinsiyet farkı yön olarak erkeklerde hafif pozitif çıksa da bu kohortta istatistiksel olarak anlamlı değildir (`p = 0.40`).
5. **Kodun güvenilirliğini nasıl doğruladınız?**
   `tests/test_pipeline.py` altındaki otomatik testler `.npz`/`.csv` tutarlılığını, bloklu `f_regression` hesabının `scikit-learn` ile birebir eşitliğini, genişletilmiş model ve bootstrap/alt grup analizlerini, ayrıca Illumina 450K anotasyon ayrıştırmasını doğrulamaktadır.
