# TKWS Bilgisayar Demosu · Ana Proje Paketi

Türkçe anahtar söz tanıma (TKWS) projesinin bilgisayar demosu. Demo mikrofonu sürekli dinler, **dur**, **söyle** ve **bekle** komutlarını algılayıp ekranda gösterir. Ses kaydetmez; kurulumdan sonra internet gerekmez.

Paket 1 Kasım 2026'da ekip teslimlerinden birleştirildi. Ekip dosyaları değiştirilmedi, yalnızca bu OKUBENI.md eklendi.

## İçindekiler

| Klasör | İçerik |
|---|---|
| `demo/` | Çalışmaya hazır demo: Başak'ın uygulaması, Mert'in `tkws_demo/` çalışma kodu ve `models/` klasörü (v0 ve v1, eksiksiz), İngilizce referans model (`kws_ref_model.tflite`), Caner'in kalibrasyon klibi |
| `ekip_teslimleri/A_Egemen/` | Klip listesi, train/val ayrımı, test dışlama kaydı, `kes.py`, görev föyü, veri kartı |
| `ekip_teslimleri/B_Mert/` | Eğitim ve dışa aktarma kodu, testler, GPU eğitim sonuçları (`results/gpu/`), doğrulama raporları, B ilerleme raporu, görev föyü |
| `ekip_teslimleri/C_Caner/` | Görev föyü, TTS notu, tamamlama raporu |
| `ekip_teslimleri/D_Basak/` | Görev föyü, kurulum notu (uygulamanın kendisi `demo/` içinde) |

## Hızlı başlangıç (Windows, Python 3.12, 64-bit)

1. `demo/` klasörünü bilgisayara kopyala (örnek: `C:\TKWS_demo`).
2. Python 3.12 kurulu mu bak: `py -0`. Python 3.13 ya da 3.14 olmaz, çünkü TensorFlow 2.20 desteklemiyor.
3. Klasörün içinde:

   ```
   py -3.12 -m venv .venv312
   .\.venv312\Scripts\Activate.ps1
   python -m pip install -r requirements_demo.txt
   python kontrol.py
   ```

   Activate.ps1 hata verirse bir kez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` çalıştır. Demo bilgisayarında internet yoksa: internetli bilgisayarda `1_internetli_pc_paketleri_indir.bat`, demo bilgisayarında `2_demo_pc_kur_internetsiz.bat`.
4. Windows ses ayarlarında mikrofonun **Ses geliştirmeleri** seçeneğini kapat (gürültü bastırma ve yankı giderme de kapalı olsun).
5. `run_demo.bat` ile başlat (ya da `python demo.py`). Final model `models/v1` int8 kendiliğinden seçilir.

Tuşlar: **1/2/3** dur/söyle/bekle denemesi, **0** sessiz bekleme denemesi, **U** iptal, **F** yanlış kabul işaretle, **Z** geri al, **R** sıfırla, **Q** çık. Sonuçlar `rehearsal_log.csv` dosyasına yazılır. Ayrıntılar: `demo/KURULUM_OKU.txt` ve `ekip_teslimleri/D_Basak/D_Kurulum_Notu.pdf`.

**Mikrofon adı:** `demo_config.json` içindeki `"device": "Mikrofon Dizisi"` Başak'ın dizüstü bilgisayarına göre yazıldı. Başka bilgisayarda bu ad yoksa demo sistem varsayılanını kullanır, ama `kontrol.py` bunu [HATA] olarak gösterir. Kendi mikrofonunun adından bir parça yaz (`python mic_check.py --list`) ya da `"device": null` yap.

**Mikrofonsuz deneme:** `python demo.py --bundle models/v1 --int8 --wav calibration_dur_soyle_bekle.wav` (`--bundle` verilmezse `--wav` İngilizce modele geçer).

## Model ve sonuçlar

Final model: `models/v1`, int8, seed 44, epoch 17. Dosya 47.536 bayt, ağırlıklar 21.568 bayt (sınır 100 kB).

| Model | dur | söyle | bekle | diğer yanlış kabul |
|---|---:|---:|---:|---:|
| v0 float | %95,0 | %80,0 | %87,5 | %7,69 |
| v1 float | %95,0 | %92,5 | %100 | %9,41 |
| v1 int8 (final) | %95,0 | %97,5 | %100 | %9,25 |

Hedef: her komutta recall en az %80, diğer sınıfında yanlış kabul en çok %10. Bunlar 1.631 kliplik geliştirme doğrulaması; komut kliplerinin 80/96'sı tek konuşmacıdan, yeni konuşmacılar için garanti değil (`ekip_teslimleri/B_Mert/docs/VALIDATION_LIMITATIONS.md`).

Canlı prova (Başak, 31 Ekim, tek kişi, v1 int8): dur 5/5, söyle 7/7, **bekle 6/11** (hedef 8/10). Ortalama gecikme 23 ms, en yüksek 53 ms.

## Pakette olmayanlar

- `TKWS_B_GPU_Final_Private_Input.zip` (757 MB): hazırlanmış korpus sesini içeriyor, paylaşılmamalı. GPU eğitiminin çıktıları `ekip_teslimleri/B_Mert/results/gpu/` altında.
- Common Voice ve ISSAI sesleri ile kesilmiş klipler: lisans gereği paylaşılmıyor, A'nın `kes.py` betiğiyle yeniden üretilir.
- Caner'in 1.600 TTS klibi: yalnızca eğitimde gerekli, Drive › TKWS DEMO › Caner › demo_tts.
- Henüz hazır olmayanlar: iki kişilik tam prova sonuçları, yedek video, A, B ve D'nin Drive'daki tamamlama raporları (boş şablon).

## Paket doğrulaması (1 Kasım 2026)

- `kontrol.py`'nin aradığı dosyaların hepsi `demo/` içinde var. `models/v0` ve `models/v1` model dosyalarının SHA-256 değerleri `bundle.json` ile aynı.
- v1 int8 model yüklendi ve sessizlikte `sessizlik` döndürdü (Linux test ortamı, TensorFlow 2.20.0, Python 3.13). Mikrofon ve ekran bu ortamda denenemedi; canlı deneme Windows bilgisayarda yapılmalı.
- Caner'in kalibrasyon klibi `demo.py --wav` ile aynı akıştan geçirildi (100 ms adım, DC giderme açık, `demo_config.json` ayarları). v1 int8, klipteki 9 sözcüğü sırasıyla dur, söyle, bekle, dur, söyle, bekle, dur, söyle, bekle olarak tanıdı. Akışta 11 tetik oldu: fazladan 2 tetik, 1 s bekleme bittiğinde aynı sözcüğün yeniden tetiklenmesi (klipte sözcükler arasında yalnızca 0,25 s var). v0 float aynı klipte 9 sözcükten 7'sini yakaladı.
- Bu klip TTS sesi ve v1 aynı TTS seslerinin klipleriyle eğitildi. Yani bu bir doğruluk ölçümü değil, paketin uçtan uca çalıştığının kontrolü.
- İngilizce referans model (`kws_ref_model.tflite`) yükleniyor ve çalışıyor.
- Pakette gizli anahtar, `.local/` ya da `.env` dosyası yok.
