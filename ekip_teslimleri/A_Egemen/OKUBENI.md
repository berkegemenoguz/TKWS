# Demo klip listesi ve kesme betiği (A · Egemen, 28.10.2026)

Bilgisayar demosu, Föy A Görev 1. Mert'in paketi (TKWS_DEMO_B_Mert_Kiyar) bu dosyaları doğrudan okur.

## Dosyalar

| Dosya | Ne |
|---|---|
| `klip_listesi.csv` | 18.782 klip: dur, söyle, bekle, diğer, sessizlik; train/val. Mert'in manifest sütunları + `alt_grup`, `kelime_bas`, `kelime_bit`, `sure`, `bitisik` |
| `split_registry.json` | Mert'in dışlama kaydı: 311 test konuşmacısı (CV client_id), CV test kayıtları ve ISSAI Test ifadeleri. `complete: true` |
| `konusmaci_ayrimi.csv` | Her CV konuşmacısının ayrımı ve nedeni |
| `ozet.json` | Sınıf, ayrım, kaynak ve konuşmacı sayıları; sızıntı kontrolü (0 hata) |
| `kes.py` | Listeden klipleri tek komutla keser |
| `klip_listesi_olustur.py` | Listeyi hizalamalardan yeniden üretir (aynı tohum, aynı sonuç) |

## Mert için: tek komut

```bash
# 1) Kes (CV kendi MDC indirmen; ISSAI arşivi akış halinde okunur, diske inmez, ~21 GB trafik)
python kes.py klip_listesi.csv .local/kesim --cv-kok <cv-corpus-27.0-.../tr>
#    Yalnız CV ile başlamak için: --sadece cv   (ISSAI'yi sonra aynı komutla ekle; biten klipler atlanır)

# 2) Mert'in paketinde
cp split_registry.json data/split_registry.json
python run.py prepare --manifest .local/kesim/manifest_kesilmis.csv --registry data/split_registry.json \
    --audio-root .local/kesim/audio --stage v0 --out .local/prepared_v0
```

Gerekenler: Python 3.9+, numpy, ffmpeg (ya da libsndfile >= 1.1 ile soundfile). Kesilen klipler 16 kHz, mono, PCM16 WAV; sözcük sınırına yalnız sessizlik tarafında 0,03 s pay eklenir; bitişik sözcük tarafında pay yok (28.10 dinlemesinde pay komşu sözcüğün sesini içeri alıyordu). `bitisik` sütunu hangi yanın bitişik olduğunu gösterir. En çok 1 s. Mert'in yükleyicisi kalanı ortalayarak 1 s'ye tamamlar.

## Sayılar (ozet.json)

| Sınıf | Train | Val | Train CV konuşmacı | Val CV konuşmacı |
|---|---|---|---|---|
| dur | 152 (CV 62, ISSAI 90) | 40 (CV) | 18 | 7 |
| söyle | 138 (CV 55, ISSAI 83) | 45 (CV 40, ISSAI 5) | 18 | 6 |
| bekle | 49 (CV 22, ISSAI 27) | 16 (CV) | 9 | 4 |
| diğer | 14.171 | 1.771 | 1.074 | 232 |
| sessizlik | 2.000 | 400 | 706 | 139 |

"Diğer" geniş bırakıldı, ek klip turu gerekmesin diye. `alt_grup` sütunuyla örnekleme dengelenir:
train'de G3 6.357, G4a durum 3.426, G4a durdur 275, G2 113, rastgele sözcük 4.000; val'de G3 729, G4a durum 202, G4a durdur 19, G2 21, rastgele 800.

## Kurallar ve kararlar

- Pozitif yalnız çıplak kök. 8 fiilin H1 ve H2 biçimlerinden biri geçen cümle hiç alınmadı (189 satır); kural Mert'in `held_out_forms()` listesiyle birebir aynı. Olumsuz soru (durmaz mısın vb., A grubu) alınmadı.
- 0,10 s altı hizalama atıldı (K3, 28), 1 s üstü sözcük atıldı (301, çoğu uzun G3).
- Ayrım konuşmacıya göre. CV: held-out biçim okuyan 61 konuşmacı test; kalanlar sabit tuzlu SHA-256 ile %15 test, %15 val, %70 train.
- **İstisna (onay bekliyor):** CV çıplak köklerinin yaklaşık yarısını held-out da okumuş iki konuşmacı okuyor. Bunlar teste giderse doğrulamada bekle için 3, dur için 8 klip kalıyordu. Biri eğitime (6cf4dea5), biri doğrulamaya (ba25f19f) bırakıldı; held-out cümleleri yine dışarıda. Bedeli: araştırma testinde CV H1 183 token / 50 konuşmacıdan 116 / 48'e iner (K6 eşiği 100 / 30 sağlanıyor). Geri almak için: `--birak ""`.
- ISSAI'de konuşmacı kimliği yok: resmi Train -> train, Dev -> val (Mert bunu yalnız tanı amaçlı raporlar), Test -> dışarıda. `group_id` Hafta 4 hattının 1000 ifadelik grubudur, konuşmacı değildir.
- Cümle ayrımı uygulanmadı: "Dur." gibi kısa cümleleri çok konuşmacı okuyor, test konuşmacılarının cümleleri dışlanınca pozitiflerin çoğu gidiyordu. Test konuşmacılarıyla ortak cümleli satır: dur 49, söyle 37, bekle 23, diğer 1.289. Train ile val arasında ortak cümle: 452 (Mert'in raporu da sayar).

## Bant genişliği notu (Mert ve Başak için)

Kesme betiği sesi kayıt sitesinin zincirinden geçirir (`--zincir site`, varsayılan): 20 Hz DC giderme, ardından Blackman pencereli sinc ile 16 kHz'e indirme, kesim 7.500 Hz. Bu, `sablon.html`'deki `dcGider` ve `yenidenOrnekle` ile birebir aynı hesap (fark < 1e-8, sınandı). Mert'in `config/demo.json`'unda mel üst sınırı 7.600 Hz; en üstteki mel bandı (7,5–7,6 kHz) bu zincirden gelen seste hep boş kalır. Öneri: `upper_hz` 7.500 yapılsın, böylece eğitimde ve canlıda aynı bantlar dolu olur. ISSAI 16 kHz geldiği için sitede olduğu gibi süzgeçsiz kalır (yalnız DC giderme).

## Bilinen sınırlar

- bekle zayıf: train 49, val 16, 9 eğitim konuşmacısı. v1'de Caner'in TTS klipleri (komut başına en az 200) bunu tamamlar.
- Doğrulamadaki CV pozitiflerinin çoğu tek konuşmacıdan (ba25f19f); recall bu konuşmacıya bağlı kalır, raporda belirtilmeli.
- CV kayıt başlarında dijital sıfır olabilir: deneme kesiminde sessizlik kliplerinin 2/40'ı tamamen sıfır. Mert'in gürültü karıştırması bunu örter.
- Dinleme (28.10, sınıf başına 20 klip): 89/100 doğru; dur 3, söyle 2, bekle 2, diğer 2 kesik; söyle 1, diğer 1 yanlış; sessizlik 20/20. Kesiklerin hepsi bitişik sözcük payından; pay düzeltildi, 15 klip yeniden dinlemede.

## Lisans ve gizlilik

CV: CC0; konuşmacı tanımaya çalışmak ve yeniden yayımlamak yasak, ham ses ve kesilen klipler Drive'a konmaz. Listede yalnız CV'nin takma client_id'leri, dosya adları ve CV'nin kamuya açık cümle metinleri var. ISSAI: veri kartında MIT, sitede CC BY 4.0; atıf verilir. Kod yapay zekâ yardımıyla yazıldı (Claude); held-out ve test konuşmacısı kontrolü betikte ve Mert'in doğrulayıcısında ayrıca yapıldı.
