# Proje Genel Raporu: DNA Metilasyon Profillerinden Kronolojik İnsan Yaşı Tahmini

Bu belge, **Human Age Estimation from DNA Methylation Profiles Using Feature Selection and Regression Models** başlıklı biyoinformatik dönem projesinin genel hatlarını ve iki kişilik görev dağılımını (**Furkan** ve **Sami**) özetler. Final raporu ve sunum slaytları için ortak referans metni olarak hazırlanmıştır.

---

## 1. Projenin Genel Özeti

DNA metilasyonu, DNA dizisini değiştirmeden gen ifadesini düzenleyen epigenetik bir mekanizmadır ve insan yaşamı boyunca belirli CpG bölgelerinde öngörülebilir biçimde değişir. Bu projede, Hannum et al. (2013) çalışmasına ait kamuya açık **NCBI GEO GSE40279** tam kan veri seti kullanılarak kronolojik insan yaşı tahmin edilmiştir.

Projenin üç temel hedefi vardır:
1. Yüksek boyutlu (`656 örnek × 470,043 CpG`) DNA metilasyon matrisini tekrarlanabilir ve veri sızıntısına (data leakage) kapalı bir boru hattıyla işlemek.
2. Özellik sayısı (`10` ile `1000` CpG arası) değiştikçe **Elastic Net** ve **Random Forest** regresyon modellerinin tahmin hatasını ortalama yaş taban modeliyle kıyaslamak.
3. Seçilen CpG bölgelerinin çapraz doğrulama katları arasındaki kararlılığını, yaş gruplarına göre hata dağılımını ve biyolojik gen karşılıklarını değerlendirmek.

### Ana Sonuç Özeti

| Model | En İyi CpG Sayısı | En İyi Ayar | 5 Katlı CV MAE (Yıl) | Hold-Out Test MAE (Yıl) | Test RMSE (Yıl) | Test R² |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Mean age (Referans) | 0 | Sabit ortalama | 11.89 ± 0.39 | 11.99 | 14.98 | -0.000 |
| Random Forest | 50 | 200 ağaç | 4.43 ± 0.12 | 4.32 | 5.32 | 0.874 |
| **Elastic Net** | **1000** | `alpha=1.0, l1_ratio=0.1` | **3.61 ± 0.11** | **3.27** | **4.13** | **0.924** |

### Görev ve Anlatım Paylaşımı

| Ekip Üyesi | Sorumluluk Alanı | İlgili Kod Dosyaları | İlgili Çıktı ve Görseller |
| --- | --- | --- | --- |
| **Furkan** | Veri toplama, doğrulama, matris hazırlama, ön işleme, EDA ve veri bölme | `download_gse40279.py`, `prepare_gse40279.py`, `dataset_io.py`, `eda.py` | `data/README.md`, `docs/figures/01_age_distribution.png` |
| **Sami** | Özellik seçimi, modelleme, çapraz doğrulama, kararlılık, biyolojik anotasyon ve değerlendirme | `train.py`, `annotate_cpgs.py`, `plot_results.py`, `run_full_pipeline.py`, `tests/test_pipeline.py` | `docs/figures/02–05_*.png`, `docs/tables/*.csv` |

---

## 2. Furkan'ın Bölümü: Veri Hazırlama, Ön İşleme ve Keşifsel Analiz

### 2.1 Veri Kaynağı ve Biyolojik Ölçüm Birimi
Çalışmada **NCBI GEO GSE40279** kohortu kullanılmıştır. Bu veri seti, Illumina HumanMethylation450 dizisi ile ölçülmüş **656 sağlıklı yetişkinin tam kan** örneklerini içerir. Her CpG bölgesi için kaydedilen değerler **beta değerleridir** ve `[0, 1]` aralığında yer alır. `0` değeri ilgili bölgenin hiç metillenmediğini, `1` değeri ise tüm kopyalarda tam metillendiğini gösterir.

### 2.2 Veri İndirme ve Bütünlük Doğrulaması (`download_gse40279.py`)
NCBI GEO üzerindeki sıkıştırılmış `GSE40279_series_matrix.txt.gz` dosyası yaklaşık **1.18 GiB (`1,237,679,628` bayt)** boyutundadır.
- Tek bağlantılı indirmede sunucu hız sınırlaması yaşandığı için 8 paralel HTTP Range akışı kullanan ve yarıda kalırsa devam edebilen `download_gse40279.py` betiği yazılmıştır.
- İndirilen ham arşiv SHA-256 özeti (`1f6ef8b5ce08f9a5f1c09b047b36d1f3342757b6e8e19dce0398581bb76807eb`) ile doğrulanmıştır.
- Hızlı geliştirme testleri için dosyanın yalnızca ilk 256 KiB'lik kısmını çeken `--pilot` modu ve Illumina 450K platform anotasyonunu indiren `--annotations` modu eklenmiştir.

### 2.3 Matris Ayrıştırma ve Format Optimizasyonu (`prepare_gse40279.py`, `dataset_io.py`)
Ham GEO serisi matris dosyası üst kısımda örnek metaverilerini (`!Sample_geo_accession`, `!Sample_characteristics_ch1`), alt kısımda ise prob × örnek tablosunu barındırır.
- **Örnek ve yaş eşleştirme:** 656 örneğin GEO erişim numaraları (`GSM...`) ile yaş bilgileri birebir eşleştirilmiş, eksik veya tekrarlı kimlik olmadığı doğrulanmıştır.
- **Prob filtreleme:** Yalnızca standart `cg\d{8}` desenine uyan **470,043 CpG probu** alınmıştır.
- **Kalite ve şema kontrolleri:** Tüm beta değerlerinin `[0, 1]` aralığında olduğu, yaş değerlerinin sonlu ve negatif olmadığı kontrol edilmiş, örnekler `sample_id` sırasına göre deterministik biçimde dizilmiştir.
- **Neden `.npz` formatı seçildi:** 656 × 470,043 boyutundaki matris metin tabanlı CSV olarak kaydedildiğinde ~3.2 GB yer kaplamakta ve okunması dakikalar sürmektedir. İkili `float32` `.npz` formatı boyutu **1.19 GB** düzeyinde tutar ve veriyi 1 saniyenin altında belleğe yükler. Küçük pilot tablolar için `.csv` desteği korunmuştur.

### 2.4 Keşifsel Veri Analizi (EDA) Bulguları (`eda.py`)
Hazırlanan tam matris üzerinde yapılan keşifsel analizde şu bulgular elde edilmiştir:
- **Örnek ve özellik sayısı:** `656` örnek, `470,043` CpG probu (toplam `308,348,208` ölçüm hücresi).
- **Eksik veri ve sabit prob kontrolü:** Eksik değer oranı `%0.0000` (`0` eksik hücre) ve sıfır varyanslı prob sayısı `0` olarak doğrulanmıştır. Yine de farklı veri setlerine genellenebilirlik için medyan doldurma adımı boru hattında korunmuştur.
- **Yaş dağılımı:** Katılımcı yaşları `19.0` ile `101.0` yıl arasında değişmektedir. Ortalama yaş `64.04 ± 14.74` yıl, medyan yaş ise `65.0` yıldır (`Q1 = 54.0`, `Q3 = 75.0`). Örneklerin çoğunluğu orta ve ileri yaş gruplarında yoğunlaşmaktadır:

| Yaş Grubu | Toplam Örnek | Oran (%) | Geliştirme Seti (%80) | Hold-Out Test Seti (%20) |
| --- | ---: | ---: | ---: | ---: |
| `<40` | 35 | 5.34 | 28 | 7 |
| `40-54` | 134 | 20.43 | 105 | 29 |
| `55-69` | 245 | 37.35 | 198 | 47 |
| `70+` | 242 | 36.89 | 193 | 49 |
| **Toplam** | **656** | **100.00** | **524** | **132** |

### 2.5 Veri Bölme ve Sızıntı Önleme Stratejisi
Model performansının gerçekçi ölçülebilmesi için veri seti **%80 geliştirme (`n=524`)** ve **%20 final test (`n=132`)** olarak ayrılmıştır (`SEED = 42`).
- Rastgele bölme yerine yaş çeyrekliklerine (quantile) dayalı **katmanlı (stratified) bölme** uygulanmıştır. Böylece geliştirme seti ortalaması (`64.0` yıl) ile test seti ortalaması (`64.3` yıl) neredeyse özdeş kalmıştır (bkz. `docs/figures/01_age_distribution.png`).
- Final test seti tüm keşifsel korelasyon taramalarının ve hiperparametre seçimlerinin tamamen dışında tutulmuştur. Geliştirme seti içindeki tek değişkenli taramada `358` CpG probunun yaşla `|r| >= 0.5` korelasyona ulaştığı görülmüştür.

### Furkan'ın Anlatımda Vurgulayacağı 3 Nokta
1. **Büyük ölçekli veri mühendisliği:** 308 milyon hücrelik ham GEO verisinin doğrulama kontrolleriyle hatasız ve hızlı `.npz` formatına dönüştürülmesi.
2. **Temiz veri tespiti ve dağılım farkındalığı:** Eksik veri olmaması, yaşların özellikle 55+ aralığında yoğunlaşması ve `<40` grubunun azınlıkta (`%5.34`) kalması.
3. **Veri sızıntısına kapalı hazırlık:** Yaş katmanlı `%80/%20` ayrım sayesinde test setinin tamamen dokunulmadan modelleme aşamasına devredilmesi.

---

## 3. Sami'nin Bölümü: Özellik Seçimi, Modelleme, Kararlılık ve Değerlendirme

### 3.1 Sızıntısız Modelleme Boru Hattı (`train.py`)
`p >> n` (`470,043` özellik, `524` eğitim örneği) probleminde aşırı öğrenmeyi ve veri sızıntısını önlemek için tüm ön işleme adımları **5 katlı yaş katmanlı çapraz doğrulama** döngüsünün içine alınmıştır.
- Her eğitim katında yalnızca o katın eğitim örnekleri kullanılarak medyan doldurma ve tek değişkenli `f_regression` F-skoru hesaplanır.
- 470,043 sütunu her hiperparametre denemesinde yeniden taramak yerine, F-skorları her kat için 50,000 sütunluk bellek dostu bloklarla bir kez hesaplanır. Bu yaklaşım `scikit-learn` `f_regression` sonucuyla birebir aynıdır (otomatik birim testiyle doğrulanmıştır) ve tüm CV sürecini 2 dakikanın altına indirir.
- Elastic Net için `StandardScaler` her katta yalnızca seçilen `k` CpG sütununa ve yalnızca eğitim katına fit edilir.

### 3.2 Karşılaştırılan Modeller ve Özellik Alt Kümeleri
Üç model ailesi yedi farklı CpG alt küme boyutunda (`k ∈ {10, 25, 50, 100, 250, 500, 1000}`) karşılaştırılmıştır:
- **Mean age (`DummyRegressor`):** Her kişi için eğitim setinin ortalama yaşını tahmin eden taban model.
- **Elastic Net:** L1 (seyrek özellik seçimi) ve L2 (birbirine korele CpG'ler arasında ağırlık paylaşımı) cezalarını birleştiren doğrusal regresyon. Izgara: `alpha ∈ {0.01, 0.1, 1.0}` ve `l1_ratio ∈ {0.1, 0.5, 0.9}`. Yakınsama kararlılığı için `max_iter=50_000, tol=1e-3` kullanılmıştır ve sıfır uyarı ile yakınsama sağlanmıştır.
- **Random Forest:** Doğrusal olmayan etkileşimleri yakalayan topluluk modeli (`n_estimators=200`, `max_features="sqrt"`, `min_samples_leaf=3`).

### 3.3 Özellik Sayısı ve Hata Dengesi (CV ve Hold-Out Sonuçları)
Geliştirme seti 5 katlı CV sonuçları `docs/figures/02_mae_vs_cpg_count.png` grafiğinde ve `docs/tables/gse40279_cv_and_test_metrics.csv` tablosunda yer almaktadır:
- **Yalnızca 10 CpG ile büyük sıçrama:** Ortalama yaş modelinin `11.89` yıllık CV MAE hatası, en iyi 10 CpG kullanıldığında Elastic Net ile `4.61` yıla, Random Forest ile `4.71` yıla düşer.
- **İki modelin farklı ölçeklenme davranışı:**
  - **Random Forest** en iyi sonucunu **50 CpG** noktasında verir (`CV MAE = 4.43` yıl). Özellik sayısı 250, 500 ve 1000'e çıktıkça ağaç bölünmeleri zayıf ilişkili problardan etkilenerek hata `5.03` yıla yükselir.
  - **Elastic Net** düzenlileştirme (özellikle `alpha=1.0, l1_ratio=0.1`) sayesinde zayıf probların katsayılarını bastırır veya sıfırlar. Bu nedenle CpG sayısı arttıkça hata düzenli biçimde düşer ve **1000 CpG** noktasında `CV MAE = 3.61 ± 0.11` yıl değerine ulaşır (`1000` aday probtan `472` tanesi sıfır olmayan ağırlık alır).
- **Final hold-out test değerlendirmesi (`n = 132`, `docs/figures/04_predicted_vs_actual_age.png`):**
  - **Mean age:** `MAE = 11.99` yıl, `RMSE = 14.98` yıl, `R² = -0.000`
  - **Random Forest (50 CpG):** `MAE = 4.32` yıl, `RMSE = 5.32` yıl, `R² = 0.874`
  - **Elastic Net (1000 CpG):** `MAE = 3.27` yıl, `RMSE = 4.13` yıl, `R² = 0.924`

### 3.4 CpG Seçim Kararlılığı (Selection Stability)
Farklı eğitim alt kümelerinde aynı CpG bölgelerinin ne kadar tutarlı seçildiği 5 CV katı arasındaki **ikili Jaccard benzerliği** ile ölçülmüştür (`docs/figures/03_cpg_selection_stability.png`, `docs/tables/gse40279_cpg_stability.csv`):
- `k=10`: ortalama Jaccard `0.773` (`7/10` CpG tüm 5 katta ortak)
- `k=25`: ortalama Jaccard `0.713` (`19/25` CpG tüm 5 katta ortak)
- `k=50`: ortalama Jaccard `0.649` (`26/50` CpG tüm 5 katta ortak)
- `k=1000`: ortalama Jaccard `0.735` (`731/1000` CpG tüm 5 katta ortak)

Bu değerler, yaşla en güçlü ilişkili çekirdek epigenetik bölgelerin örneklem değişimine rağmen tutarlı biçimde seçildiğini gösterir.

### 3.5 Yaş Gruplarına Göre Artık (Residual) Analizi
Hold-out test setindeki hataların yaş aralıklarına göre dağılımı incelenmiştir (`docs/figures/05_residuals_by_age_group.png`, `docs/tables/gse40279_age_group_residuals.csv`):

| Yaş Grubu | Test Örnek Sayısı | Elastic Net MAE (Yıl) | Elastic Net Ortalama Sapma (Yıl) | Random Forest MAE (Yıl) |
| --- | ---: | ---: | ---: | ---: |
| `<40` | 7 | 2.57 | +1.64 | 4.04 |
| `40-54` | 29 | 3.31 | +2.23 | 4.69 |
| `55-69` | 47 | **2.25** | +0.54 | **3.02** |
| `70+` | 49 | 4.31 | -1.97 | 5.38 |

- En düşük hata örneklemin en yoğun olduğu **55–69** yaş grubunda (`2.25` yıl) görülür.
- **70+** grubunda hata yükselmekte (`4.31` yıl) ve tahminler gerçek yaşın ortalama `1.97` yıl altında kalmaktadır. Genç gruplarda ise hafif pozitif sapma vardır. Bu desen, hem düzenlileştirilmiş regresyondaki **ortalamaya dönüş (regression to the mean)** etkisinden hem de ileri yaşlarda bireyler arası biyolojik yaşlanma hızının daha geniş dağılmasından kaynaklanır.

### 3.6 Biyolojik Anotasyon ve Hannum (2013) Karşılaştırması (`annotate_cpgs.py`)
Seçilen CpG probları resmi NCBI GEO **GPL13534 (Illumina HumanMethylation450)** platform anotasyonu ve **Hannum et al. (2013)** çalışmasındaki 71 biyobelirteç listesi ile eşleştirilmiştir (`docs/tables/gse40279_top_annotated_cpgs.csv`, `docs/tables/gse40279_hannum_overlap.csv`):
- **En yüksek korelasyonlu biyobelirteçler:**
  - `cg16867657` (**ELOVL2**, Chr 6, `TSS1500`, CpG Adası): `r = +0.855` (literatürde insan yaşlanmasının en güçlü tekil epigenetik belirteci). Aynı genin promotorunda `cg24724428` (`r = +0.751`) ve `cg21572722` (`r = +0.689`) da ilk 8 içinde yer alır.
  - `cg22454769`, `cg06639320`, `cg24079702` (**FHL2**, Chr 2, `TSS200;5'UTR`, CpG Adası): `r = +0.715 – +0.744`.
  - `cg07553761` (**TRIM59**, Chr 3, `TSS1500`): `r = +0.706`.
  - `cg19283806` (**CCDC102B**, Chr 18) ve `cg16054275` (**F5**, Chr 1): yaşla birlikte metilasyonu azalan (hipometilasyon gösteren) güçlü negatif belirteçler (`r = -0.671` ve `-0.650`).
- **Hannum (2013) saatiyle örtüşme:** Hannum'un 71 belirtecinden 69 tanesi `cg` probudur (diğer 2 belirteç `ch` non-CpG probudur).
  - Final Elastic Net (`k=1000`) aday kümesi, Hannum'un 69 CpG probundan **64 tanesini (`%92.75`)** yakalamış ve sıfır olmayan ağırlık verdiği 472 CpG içinde **61 tanesini (`%88.41`)** korumuştur.
  - `k=10` düzeyinde 5 katın tamamında ortak seçilen 7 çekirdek CpG'nin **6 tanesi (`%85.71`)** Hannum saatinde yer alır.
  - Bu sonuç, veri sızıntısız boru hattımızın yalnızca istatistiksel doğruluk üretmediğini, biyolojik olarak da literatürle tutarlı yaşlanma bölgelerini yakaladığını kanıtlar.

### Sami'nin Anlatımda Vurgulayacağı 3 Nokta
1. **Model mimarisi ve boyut farkı:** Neden Elastic Net `1000` CpG'de `3.27` yıl MAE ile öne çıkarken Random Forest `50` CpG sonrası geriledi.
2. **Güvenilirlik ve kararlılık:** Tek bir şanslı bölünmeye dayanmak yerine 5 katlı CV kararlılığı (`Jaccard 0.65–0.77`) ve yaş grubu bazlı artık analizi yapılması.
3. **Biyolojik doğrulama:** Modelin ezbere sayı uydurmadığını, *ELOVL2*, *FHL2*, *TRIM59* gibi bilinen yaşlanma genlerini ve Hannum (2013) belirteçlerinin `%92.75`'ini bağımsız biçimde bulduğunu göstermek.

---

## 4. Anlatım Akışı, Kısıtlılıklar ve Muhtemel Sorular

### Furkan'dan Sami'ye Geçiş Önerisi
Furkan bölümünü şu özetle bitirip sözü Sami'ye devredebilir:
> *"Özetle 656 örneklik ve 470,043 CpG'lik veriyi doğrulayarak hızlı `.npz` formatına getirdik, eksik veri ve yaş dağılımını analiz ettik, ardından veriyi yaş katmanlı olarak `%80` geliştirme ve `%20` dokunulmamış test seti şeklinde ayırdık. Şimdi Sami bu geliştirme seti üzerinde sızıntısız özellik seçimi, model karşılaştırmaları ve biyolojik sonuçları anlatacak."*

### Çalışmanın Temel Kısıtlılıkları
- **Tek kohort değerlendirmesi:** Sonuçlar GSE40279 içinde elde edilmiştir. Farklı laboratuvar, platform (EPIC 850K) veya farklı doku kohortlarında dış doğrulama (external validation) yapıldığında hata bir miktar artabilir.
- **Hücre bileşimi etkisi:** Tam kan metilasyonu yaşla değişen lökosit alt tip oranlarından etkilenir. Bu çalışmada hücre tipi düzeltmesi (deconvolution) uygulanmamıştır.
- **Prob kapsamı:** Yalnızca `cg` probları modellenmiş, Hannum saatindeki 2 adet non-CpG (`ch`) probu kapsam dışında bırakılmıştır.

### Olası Sorular ve Kısa Yanıtlar
1. **Veri sızıntısını nasıl önlediniz?**
   Test seti (`%20`) en başta ayrıldı ve yalnızca `--evaluate-test` aşamasında bir kez kullanıldı. Geliştirme setindeki 5 katlı CV içinde medyan doldurma, `f_regression` özellik seçimi ve `StandardScaler` her katta yalnızca eğitim verisiyle öğrenildi.
2. **Neden Elastic Net, Random Forest'tan daha başarılı oldu?**
   Epigenetik yaş sinyali çok sayıda CpG bölgesinin küçük ve doğrusal (eklemeli) katkılarının birleşiminden oluşur. Elastic Net'in L1+L2 cezası `p >> n` yapısında hem gürültüyü bastırır hem de korele probları dengeler. Random Forest ise 500–1000 boyutta zayıf özelliklerden etkilenir ve ağaç yapısı gereği uç yaşlarda dışkestirim (extrapolation) yapamaz.
3. **Neden `k=1000` seçildi, daha az CpG ile pratik bir saat kurulabilir mi?**
   Evet. Yalnızca `50` veya `100` CpG ile Elastic Net CV MAE değeri `3.95 – 4.05` yıl civarındadır. Yani 10 kat daha az CpG kullanarak hatada yalnızca ~0.35 yıllık bir ödün verilir. Maliyetin kritik olduğu klinik panellerde 50–100 CpG tercih edilebilir, en yüksek doğruluk hedeflendiğinde `k=1000` (472 aktif ağırlık) öne çıkar.
4. **70 yaş üstünde hata neden artıyor?**
   Hem regresyonun örneklem ortalamasına (`64` yaş) çekme eğilimi hem de ileri yaşta çevresel etkenler ve hastalıklarla biyolojik yaşlanmanın kronolojik yaştan daha fazla ayrışması nedeniyle artıklar büyümektedir.
5. **Kodun doğru çalıştığını nasıl doğruladınız?**
   `tests/test_pipeline.py` altında 5 otomatik birim ve bütünleşik test (`.npz`/`.csv` tutarlılığı, özel `f_regression` hesabının `scikit-learn` ile birebir eşitliği, pilot ayrıştırma, uçtan uca eğitim/grafik ve Illumina 450K anotasyon ayrıştırması) yazılmış ve tamamı geçmiştir.
