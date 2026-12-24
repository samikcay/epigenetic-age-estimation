# Canlı Sunum Demosu: Epigenetic Age Explorer

Bu klasör, sunumun sonunda göstereceğimiz tarayıcı tabanlı etkileşimli yaş tahmini demosunu (**Epigenetic Age Explorer**) içerir.

Mevcut boru hattından tamamen izole çalışır ve **`requirements.txt` dışında hiçbir ek kütüphane (Flask vb.) gerektirmez**; Python'un yerleşik `http.server` modülünü kullanır.

---

## Hızlı Başlatma (Tek Komut)

Proje kök dizininden (`epigenetic-age-estimation/`) çalıştırın:

```powershell
.venv\Scripts\python.exe demo\app.py --open-browser
```

- **İlk çalıştırma:** Yerelde `outputs/demo/demo_bundle.joblib` henüz yoksa, `data/processed/gse40279_full.npz` üzerinden sızıntısız (%80 geliştirme seti, `n=524`) modelleri `k ∈ {10, 50, 100, 500, 1000, 5000}` boyutları için otomatik eğitip paketler (~1 dk) ve `outputs/demo/sample_profiles/` altına örnek `.csv` profilleri üretir.
- **Sonraki çalıştırmalar (Sunum anı):** Yeniden eğitim yapmaz; hazır paketi **~2 saniyede** belleğe yükler ve tarayıcıda `http://127.0.0.1:8765` adresini açar (internetsiz çalışır).
- **Kapatmak için:** Terminalde `Ctrl + C` tuşlarına basmanız yeterlidir.

*(Not: Model paketini manuel olarak yeniden üretmek isterseniz `.venv\Scripts\python.exe demo\build_demo_bundle.py` komutunu çalıştırabilirsiniz. Üretilen `outputs/demo/` dosyaları `.gitignore` kapsamındadır, Git'e yüklenmez.)*

---

## Arayüz Özellikleri ve Sunumda Gösterim Akışı (~1 Dakika)

1. **Dokunulmamış Test Bireyi Seçimi veya `.csv` DNA Profili Yükleme (Sol Üst):**
   - Eğitimde hiç görülmemiş 132 test örneği arasından hazır hızlı butonlarla (*Young Adult 26y*, *Middle-Aged 52y*, *Older Adult 72y*, *Extreme Age 101y*) veya açılır listeden seçim yapılabilir.
   - Örneğin **`Extreme Age (101y)`** seçildiğinde ağaç ve çekirdek modellerinin `82–84` yaşta tavan etkisine takıldığı, **Elastic Net'in ise `94.8` yaş** tahmin ettiği canlı olarak görülür.
   - `Upload CSV` ile `outputs/demo/sample_profiles/` içindeki örnek birey dosyaları yüklenebilir veya `Export CSV` ile seçili kişinin profili indirilebilir.

2. **Anlık CpG Panel Boyutu (`k`) Değiştirici (Sağ Üst):**
   - `10 | 50 | 100 | 500 | 1K | 5K` butonları arasında geçiş yapıldığında arka planda yeniden eğitim yapılmaz; önceden eğitilmiş ilgili model üzerinden **~25 milisaniyede** yeni tahmin döner.
   - `5K`'dan `50` veya `10` CpG'ye geçilerek, 470.043 özelliğin `%99.98`'i elense bile tahminin ne kadar kararlı kaldığı gösterilebilir.

3. **Etkileşimli Yaşlanma Geni Sürgüleri — What-If Analizi (Sağ Panel):**
   - En güçlü 6 yaşlanma biyobelirtecinin (**ELOVL2**, **FHL2**, **TRIM59**, **Intergenic 1q32**, **CCDC102B**, **F5**) gerçek metilasyon beta değerleri (`0.00 – 1.00`) ve geliştirme kohortu ortalamaları gösterilir.
   - Sürgüler kaydırıldığında gerçek `scikit-learn` modelleri anlık yeni yaş tahminini hesaplar:
     - `k = 10` veya `k = 50` seçiliyken *ELOVL2* (`r = +0.86`) artırıldığında tahmini yaş belirgin biçimde yükselir; negatif korelasyonlu *CCDC102B* (`r = -0.67`) artırıldığında ise düşer.
     - `k = 5K` seçiliyken 2.500'den fazla aktif CpG ağırlığı paylaştığı için tek bir gendeki oynamanın tahmini bozmadığı (gürültüye dayanıklılık) gösterilebilir.
   - **`Reset`** butonu tek tıkla kişinin gerçek DNA değerlerine geri döner.

---

## Dosya Yapısı

- `demo/build_demo_bundle.py`: Sızıntısız modelleri tüm `k` boyutları için bir kez eğitip `outputs/demo/demo_bundle.joblib` ve örnek `.csv` profillerini üreten hazırlık betiği.
- `demo/app.py`: Standart kütüphane (`ThreadingHTTPServer`) tabanlı yerel JSON API ve web sunucusu.
- `demo/index.html`: Tek sayfalık web arayüzü.
