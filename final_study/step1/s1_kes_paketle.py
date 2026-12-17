#!/usr/bin/env python3
"""Adım 1: s1_bolme.py listelerinden sesi keser ve Colab'a yüklenecek iki ayrı arşiv yapar.

  TKWS_S1_gelistirme.zip  train ve dev klipleri, dev akışları, eğitim gürültüsü. Eğitim, dev seçimi ve eşik
                          ayarı yalnız bununla yapılır.
  TKWS_S1_test.zip        test klipleri ve test akışları. Dondurma kaydı yazılana kadar Colab'a YÜKLENMEZ;
                          notebook bu arşivin SHA-256'sını geliştirme arşivinin denetim dosyasından bilir ve
                          farklı bir dosyayı reddeder.

Kullanım (VERI içindeki Hafta 4 klasörleri ve s1_bolme.py çıktısıyla):
  python3 s1_kes_paketle.py <s1_cikti> <paket_cikti> --cv-kok <.../cv-corpus-27.0-*/tr> \
      [--issai-kaynak <URL | ISSAI_TSC_218.tar.gz | açılmış klasör>] [--cp1-veri <TKWS_CP1_data.zip | klasör>] \
      [--gurultu <Speech Commands gürültü klasörü (source.json + 6 wav)>]

  --cp1-veri   Checkpoint 1 verisinden yalnız TTS klipleri alınır (1.590 klip: dur, söyle, bekle, durdur;
               durma, söyleme, bekleme; durum). Etiketleri sekiz fiile göre yeniden verilir: durdur artık pozitiftir.
  --issai-kaynak verilmezse Hugging Face arşivi akış hâlinde okunur (21,4 GB, diske yazılmaz).

Ses zinciri kes.py ile aynıdır (--zincir site): 20 Hz DC giderme, Blackman pencereli sinc ile 16 kHz.
Klipler sözcüğe ortalanıp sıfırla 1 s'ye tamamlanır (tkws_demo.data.load_segment ile aynı). Akışlar bütün
kayıttır. Ses FLAC (16 bit) olarak saklanır; arşivler yalnız yerel diskte ve Colab oturumunda durur
(CV koşulları: yeniden yayımlama yok, Drive'a konmaz).
Gereken: Python 3.9+, numpy, soundfile (libsndfile >= 1.1, MP3 ve FLAC için); scipy varsa DC süzgeci hızlanır.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import wave
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    import soundfile as sf
except ImportError:                     # pragma: no cover
    sys.exit("HATA: soundfile gerekli (pip install soundfile).")

HEDEF_FS = 16000
ISSAI_URL = "https://huggingface.co/datasets/issai/Turkish_Speech_Corpus/resolve/main/ISSAI_TSC_218.tar.gz"
ISINMA_S = 0.5
LEMMAS = ("aç", "kapat", "dur", "durdur", "başla", "bekle", "geç", "söyle")
HELD_OUT_TEK = {"açın", "açınız", "açsana", "açıver", "kapatın", "kapatınız", "kapatsana", "kapatıver", "durun",
                "durunuz", "dursana", "duruver", "durdurun", "durdurunuz", "durdursana", "durduruver", "başlayın",
                "başlayınız", "başlasana", "başlayıver", "bekleyin", "bekleyiniz", "beklesene", "bekleyiver",
                "geçin", "geçiniz", "geçsene", "geçiver", "söyleyin", "söyleyiniz", "söylesene", "söyleyiver"}
TTS_ETIKET = {"dur": ("dur", "G1", "dur"), "söyle": ("söyle", "G1", "söyle"), "bekle": ("bekle", "G1", "bekle"),
              "durdur": ("durdur", "G1", "durdur"), "durma": ("diğer", "G2", "dur"),
              "söyleme": ("diğer", "G2", "söyle"), "bekleme": ("diğer", "G2", "bekle"),
              "durum": ("diğer", "G4a", "dur")}


# ---------------- kayıt sitesi zinciri (kes.py'den; sablon.html: dcGider, cekirdek, yenidenOrnekle) -----------
def dc_gider(x, fs):
    r = math.exp(-2 * math.pi * 20 / fs)
    try:
        from scipy.signal import lfilter          # aynı özyineleme: y[n] = x[n] - x[n-1] + r*y[n-1]
        return lfilter([1.0, -1.0], [1.0, -r], x)
    except ImportError:
        y = np.empty_like(x)
        px = py = 0.0
        for i, v in enumerate(x.tolist()):
            py = v - px + r * py
            px = v
            y[i] = py
        return y


def yeniden_ornekle(x, fs_in, i0, i1):
    """Sitenin yenidenOrnekle'siyle aynı çekirdek (Blackman pencereli sinc), çok fazlı ve önbellekli hesap.

    kes.py her çıkış örneği için çekirdeği yeniden hesaplıyordu; burada fs_in/16000 = P/Q kesrinin her fazı
    için çekirdek bir kez hesaplanır. Sonuç kes.py ile aynıdır (testler/zincir_esitligi.py, fark < 1e-6).
    """
    if fs_in == HEDEF_FS:
        return x[i0:i1].astype(np.float32)
    from fractions import Fraction
    from numpy.lib.stride_tricks import sliding_window_view
    oran = fs_in / HEDEF_FS
    fc = min(7500, 0.47 * min(fs_in, HEDEF_FS)) / fs_in
    yari = math.ceil(48 * max(1, oran))
    j = np.arange(-yari, yari + 1)
    kesir = Fraction(fs_in, HEDEF_FS)
    P, Q = kesir.numerator, kesir.denominator
    x = np.asarray(x, np.float64)
    xp = np.concatenate([np.zeros(yari), x, np.zeros(yari + P + 2)])
    pencere = sliding_window_view(xp, 2 * yari + 1)        # pencere[b] = x[b - yari : b + yari + 1]
    out = np.zeros(i1 - i0, dtype=np.float64)
    for q in range(min(Q, max(0, i1 - i0))):
        ilk = i0 + ((q - i0) % Q)
        ii = np.arange(ilk, i1, Q, dtype=np.int64)
        if not len(ii):
            continue
        b = (ii * P) // Q
        kes = (int(ii[0]) * P % Q) / Q                      # bu fazdaki bütün örneklerde aynı kesir
        u = j - kes
        with np.errstate(invalid="ignore", divide="ignore"):
            sn = np.where(u == 0, 2 * fc, np.sin(2 * np.pi * fc * u) / (np.pi * u))
        w = 0.42 + 0.5 * np.cos(np.pi * u / yari) + 0.08 * np.cos(2 * np.pi * u / yari)
        h = np.where(np.abs(u) >= yari, 0.0, sn * w)
        for s in range(0, len(ii), 8192):
            out[ii[s:s + 8192] - i0] = pencere[b[s:s + 8192]] @ h
    return out.astype(np.float32)


def bolut(x, fs, bas, bit):
    """Özgün kayıttaki [bas, bit) bölütünü site zinciriyle 16 kHz'te döndürür (kes.py, --zincir site)."""
    i0, i1 = round(bas * HEDEF_FS), round(bit * HEDEF_FS)
    g0 = max(0, int((bas - ISINMA_S) * fs))
    g1 = min(len(x), int(math.ceil(bit * fs)) + 200 * max(1, fs // HEDEF_FS))
    y = dc_gider(x[g0:g1].astype(np.float64), fs)
    if fs == HEDEF_FS:
        return np.asarray(y[i0 - g0:i1 - g0], dtype=np.float32)
    tam = np.zeros(g0 + len(y))
    tam[g0:] = y
    return yeniden_ornekle(tam, fs, i0, i1)


def mp3_oku(yol):
    try:
        x, fs = sf.read(str(yol), dtype="float32", always_2d=True)
        return x.mean(axis=1), fs
    except Exception:
        pass
    if not shutil.which("ffmpeg"):
        raise RuntimeError("MP3 için ffmpeg ya da libsndfile>=1.1 gerekli")
    fs = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
                             "-of", "csv=p=0", str(yol)], capture_output=True, text=True, check=True).stdout.strip())
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(yol), "-ac", "1", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="<f4").copy(), fs


def wav_bayttan(b):
    with wave.open(io.BytesIO(b)) as w:
        fs, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        d = w.readframes(w.getnframes())
    if sw != 2:
        raise RuntimeError("ISSAI WAV'ı 16 bit bekleniyordu")
    x = np.frombuffer(d, dtype="<i2").astype(np.float32) / 32768.0
    return x.reshape(-1, ch).mean(axis=1), fs


class AkisOkuyucu:
    """HTTP akışı; bağlantı koparsa kaldığı bayttan Range ile devam eder (kes.py)."""

    def __init__(self, url):
        self.url, self.konum, self.yanit = url, 0, None

    def _ac(self):
        for deneme in range(1, 9):
            try:
                istek = urllib.request.Request(self.url, headers={"Range": f"bytes={self.konum}-",
                                                                  "User-Agent": "tkws-s1-kes/1"})
                self.yanit = urllib.request.urlopen(istek, timeout=60)
                return
            except OSError as e:
                bekle = min(300, 15 * deneme)
                print(f"!!! bağlantı açılamadı ({e}); {bekle} sn sonra yeniden", flush=True)
                time.sleep(bekle)
        sys.exit("HATA: ISSAI arşivine ulaşılamadı; aynı komutla yeniden başlat (önbellekteki parçalar atlanır).")

    def read(self, n=-1):
        while True:
            if self.yanit is None:
                self._ac()
            try:
                d = self.yanit.read(n if n and n > 0 else 1 << 20)
                self.konum += len(d)
                if self.konum and self.konum % (1 << 30) < len(d):
                    print(f"--- ISSAI okunan: {self.konum / 1024 ** 3:.1f} GB", flush=True)
                return d
            except OSError as e:
                print(f"!!! akış koptu ({e}); {self.konum} bayttan devam", flush=True)
                self.yanit = None


def ortala(y):
    """1 s'ye ortalayarak sıfırla tamamla (tkws_demo.data.load_segment ile aynı)."""
    y = y[:HEDEF_FS]
    p = HEDEF_FS - len(y)
    return np.pad(y, (p // 2, p - p // 2))


def i16(y):
    """[-1, 1] -> PCM16 (soundfile ile aynı ölçek: 32768)."""
    return np.clip(np.round(np.asarray(y, np.float64) * 32768), -32768, 32767).astype(np.int16)


def sha256(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


# ---------------- TTS (Checkpoint 1 verisinden) ----------------
def tts_yukle(kaynak):
    """CP1 hazırlanmış verisindeki TTS satırları: (records, pcm int16)."""
    kaynak = Path(kaynak)
    if kaynak.suffix == ".zip":
        z = zipfile.ZipFile(kaynak)
        ad = next(n for n in z.namelist() if n.endswith("prepared_v1/records.json"))
        kok = ad[: -len("records.json")]
        records = json.loads(z.read(kok + "records.json"))
        with z.open(kok + "audio.npz") as f:
            npz = np.load(io.BytesIO(f.read()), allow_pickle=False)
            pcm, split = npz["pcm"], npz["split"]
    else:
        kok = next(kaynak.rglob("prepared_v1"))
        records = json.loads((kok / "records.json").read_text(encoding="utf-8"))
        with np.load(kok / "audio.npz", allow_pickle=False) as npz:
            pcm, split = npz["pcm"], npz["split"]
    secili = [i for i, r in enumerate(records) if r["source"] == "tts"]
    if any(split[i] != "train" for i in secili):
        raise RuntimeError("CP1 verisinde eğitim dışı TTS satırı var")
    out = []
    for i in secili:
        r = dict(records[i])
        form = r["form"].strip().lower()
        if form not in TTS_ETIKET or form in HELD_OUT_TEK:
            raise RuntimeError(f"beklenmeyen TTS biçimi: {form}")
        etiket, grup, fiil = TTS_ETIKET[form]
        out.append(dict(clip_id=r["clip_id"], source_file=r["source_file"], start=0, end=1, label=etiket,
                        split="train", source="tts", speaker_id="", group_id=r["group_id"],
                        recording_id=r["recording_id"], transcript=r["transcript"], form=form,
                        license=r["license"], alt_grup=grup, lemma=fiil, kelime_bas="", kelime_bit="", sure=1.0,
                        bitisik=""))
    return out, i16(pcm[secili])


# ---------------- ana akış ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("s1_cikti", type=Path, help="s1_bolme.py çıktı klasörü")
    ap.add_argument("paket", type=Path)
    ap.add_argument("--cv-kok", type=Path, required=True)
    ap.add_argument("--issai-kaynak", default=ISSAI_URL)
    ap.add_argument("--cp1-veri", type=Path)
    ap.add_argument("--gurultu", type=Path)
    ap.add_argument("--issai-yok", action="store_true")
    a = ap.parse_args()

    with open(a.s1_cikti / "klip_listesi_s1.csv", encoding="utf-8", newline="") as f:
        klipler = list(csv.DictReader(f))
    with open(a.s1_cikti / "akis_listesi_s1.csv", encoding="utf-8", newline="") as f:
        akislar = list(csv.DictReader(f))
    kayit = json.loads((a.s1_cikti / "split_registry_s1.json").read_text(encoding="utf-8"))
    if not kayit.get("complete"):
        sys.exit("HATA: s1_bolme.py sızıntı hatası bildirdi; önce onu düzelt.")
    if a.issai_yok:
        klipler = [r for r in klipler if r["source"] != "issai"]
        akislar = [r for r in akislar if r["source"] != "issai"]

    # önbellek: her kaynak dosyadan gereken bölütler (kesilen sesler .onbellek/ altında; yeniden başlatılabilir)
    onbellek = a.paket / ".onbellek"
    onbellek.mkdir(parents=True, exist_ok=True)
    gerek = defaultdict(list)                 # source_file -> [(anahtar, bas, bit, ortala_mi)]
    for r in klipler:
        gerek[r["source_file"]].append((r["clip_id"], float(r["start"]), float(r["end"]), True))
    for r in akislar:
        gerek[r["source_file"]].append((r["akis_id"], 0.0, float(r["sure"]), False))

    def yol(anahtar):
        return onbellek / f"{anahtar}.npy"

    hatalar, sayac = [], Counter()

    def isle(dosya, x, fs):
        for anahtar, bas, bit, kirp in gerek[dosya]:
            if yol(anahtar).exists():
                sayac["onbellekte"] += 1
                continue
            try:
                bit = min(bit, len(x) / fs)
                y = bolut(x, fs, bas, bit)
                if len(y) == 0 or not np.isfinite(y).all():
                    raise ValueError("boş ya da geçersiz bölüt")
                np.save(yol(anahtar), i16(ortala(y) if kirp else y))
                sayac["kesildi"] += 1
            except Exception as e:      # tek bölüt yüzünden durma; özette say
                hatalar.append(f"{anahtar}: {e}")

    def eksik_mi(dosya):
        return not all(yol(k).exists() for k, *_ in gerek[dosya])

    cv_dosyalari = sorted(k for k in gerek if k.startswith("cv/") and eksik_mi(k))
    for n, k in enumerate(cv_dosyalari, 1):
        try:
            x, fs = mp3_oku(a.cv_kok / k[len("cv/"):])
        except Exception as e:
            hatalar += [f"{an}: okunamadı ({e})" for an, *_ in gerek[k]]
            continue
        isle(k, x, fs)
        if n % 500 == 0:
            print(f"CV {n}/{len(cv_dosyalari)} kayıt", flush=True)

    issai = {Path(k).stem: k for k in gerek if k.startswith("issai/") and eksik_mi(k)}
    if issai:
        src = a.issai_kaynak
        if Path(src).is_dir():
            for s, k in issai.items():
                isle(k, *wav_bayttan((Path(src) / k.split("/")[1] / f"{s}.wav").read_bytes()))
        else:
            print(f"ISSAI: {len(issai)} ifade için arşiv okunuyor ({src})", flush=True)
            akis = open(src, "rb") if Path(src).exists() else AkisOkuyucu(src)
            with tarfile.open(fileobj=akis, mode="r|gz") as tar:
                for m in tar:
                    p = Path(m.name)
                    if p.suffix != ".wav" or p.stem not in issai or p.parent.name != issai[p.stem].split("/")[1]:
                        continue
                    k = issai.pop(p.stem)
                    isle(k, *wav_bayttan(tar.extractfile(m).read()))
                    if not issai:
                        break
            hatalar += [f"{s}: arşivde bulunamadı" for s in issai]

    # ---------------- arşivler ----------------
    tts_kayit, tts_pcm = ([], np.zeros((0, HEDEF_FS), np.int16))
    if a.cp1_veri:
        tts_kayit, tts_pcm = tts_yukle(a.cp1_veri)
        print(f"TTS: {len(tts_kayit)} klip ({dict(Counter(r['form'] for r in tts_kayit))})")

    def paket_yaz(ad, bolumler, akis_bolumleri, ek_kayit=(), ek_pcm=None, ek=None):
        kok = a.paket / ad
        if kok.exists():
            shutil.rmtree(kok)
        kok.mkdir(parents=True)
        secili = [r for r in klipler if r["split"] in bolumler and yol(r["clip_id"]).exists()]
        eksik = [r["clip_id"] for r in klipler if r["split"] in bolumler and not yol(r["clip_id"]).exists()]
        pcm = np.stack([np.load(yol(r["clip_id"])) for r in secili]) if secili else np.zeros((0, HEDEF_FS), np.int16)
        kayitlar = [dict(r) for r in secili]
        if len(ek_kayit):
            kayitlar += [dict(r) for r in ek_kayit]
            pcm = np.concatenate([pcm, ek_pcm])
        sf.write(kok / "klipler.flac", pcm.reshape(-1), HEDEF_FS, subtype="PCM_16")
        (kok / "klipler.json").write_text(json.dumps(kayitlar, ensure_ascii=False), encoding="utf-8")
        akis_secili = [r for r in akislar if r["split"] in akis_bolumleri and yol(r["akis_id"]).exists()]
        parcalar, konum, akis_meta = [], 0, []
        for r in akis_secili:
            y = np.load(yol(r["akis_id"]))
            parcalar.append(y)
            m = dict(r)
            m["bas_ornek"], m["uzunluk"] = konum, len(y)
            m["hedefler"] = json.loads(r["hedefler"] or "[]")
            akis_meta.append(m)
            konum += len(y)
        sf.write(kok / "akislar.flac", np.concatenate(parcalar) if parcalar else np.zeros(1, np.int16), HEDEF_FS,
                 subtype="PCM_16")
        (kok / "akislar.json").write_text(json.dumps(akis_meta, ensure_ascii=False), encoding="utf-8")
        # aynı ses iki ayrımda olmasın (sessiz olmayan klipler)
        ozet_hash = {}
        for r, x in zip(kayitlar, pcm):
            if np.abs(x).max() > 0:
                ozet_hash[hashlib.sha256(x.tobytes()).hexdigest()] = r["split"]
        denetim = {"ad": ad, "olusturma": time.strftime("%Y-%m-%d %H:%M:%S"), "bolumler": bolumler,
                   "akis_bolumleri": akis_bolumleri, "klip": len(kayitlar), "eksik_klip": len(eksik),
                   "eksik_klip_ornek": eksik[:20],
                   "akis_kayit": len(akis_meta), "akis_saat": round(konum / HEDEF_FS / 3600, 3),
                   "sayim": {f"{s}/{g}/{l}": n for (s, g, l), n in sorted(Counter(
                       (r["split"], r["alt_grup"], r["lemma"] or "-") for r in kayitlar).items())},
                   "akis_sayim": {f"{s}/{t}": n for (s, t), n in sorted(Counter(
                       (r["split"], r["tur"]) for r in akis_meta).items())},
                   "liste_sha256": {"klip_listesi_s1.csv": sha256(a.s1_cikti / "klip_listesi_s1.csv"),
                                    "akis_listesi_s1.csv": sha256(a.s1_cikti / "akis_listesi_s1.csv"),
                                    "split_registry_s1.json": sha256(a.s1_cikti / "split_registry_s1.json")},
                   "dosya_sha256": {p.name: sha256(p) for p in sorted(kok.glob("*.*"))}}
        if ek:
            denetim.update(ek)
        (kok / "denetim.json").write_text(json.dumps(denetim, ensure_ascii=False, indent=1), encoding="utf-8")
        zip_yol = a.paket / f"{ad}.zip"
        with zipfile.ZipFile(zip_yol, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(kok.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(a.paket).as_posix())
        return zip_yol, denetim, set(ozet_hash), kayitlar

    test_zip, test_den, test_hash, test_kayit = paket_yaz("TKWS_S1_test", ["test"], ["test", "test_issai"])
    test_sha = sha256(test_zip)

    # Geliştirme arşivi: train + dev + TTS + gürültü; test arşivinin SHA-256'sı burada saklanır.
    ek = {"test_arsivi_sha256": test_sha, "test_arsivi_bayt": test_zip.stat().st_size,
          "test_konusmaci_sayisi": len(kayit["test_speaker_ids"]),
          "test_konusmaci_ozeti_sha256": hashlib.sha256("\n".join(kayit["test_speaker_ids"]).encode()).hexdigest()}
    gel_zip, gel_den, gel_hash, gel_kayit = paket_yaz("TKWS_S1_gelistirme", ["train", "dev"], ["dev", "dev_issai"],
                                                      tts_kayit, tts_pcm, ek)
    # gürültü klasörünü ekle (eğitim artırması; Speech Commands, CC BY 4.0). Verilmezse CP1 arşivindeki noise/.
    with zipfile.ZipFile(gel_zip, "a", zipfile.ZIP_STORED) as z:
        if a.gurultu:
            for p in sorted(Path(a.gurultu).glob("*")):
                if p.suffix in (".wav", ".json", ".md"):
                    z.write(p, f"TKWS_S1_gelistirme/gurultu/{p.name}")
        elif a.cp1_veri and Path(a.cp1_veri).suffix == ".zip":
            with zipfile.ZipFile(a.cp1_veri) as c:
                for n in c.namelist():
                    if "/noise/" in "/" + n and Path(n).suffix in (".wav", ".json", ".md"):
                        z.writestr(f"TKWS_S1_gelistirme/gurultu/{Path(n).name}", c.read(n))
        elif a.cp1_veri:
            for p in sorted(next(Path(a.cp1_veri).rglob("noise")).glob("*")):
                if p.suffix in (".wav", ".json", ".md"):
                    z.write(p, f"TKWS_S1_gelistirme/gurultu/{p.name}")
    # sızıntı denetimleri
    hata2 = []
    ortak = gel_hash & test_hash
    if ortak:
        hata2.append(f"{len(ortak)} sessiz olmayan klip hem geliştirme hem test arşivinde")
    test_spk = set(kayit["test_speaker_ids"])
    test_rec = set(kayit["test_recording_ids"])
    for r in gel_kayit:
        if r["speaker_id"] in test_spk or r["recording_id"] in test_rec:
            hata2.append(f"{r['clip_id']}: test konuşmacısı/kaydı geliştirme arşivinde")
        if r["alt_grup"] in ("H1", "H2", "H2_soru") or r["form"] in HELD_OUT_TEK:
            hata2.append(f"{r['clip_id']}: held-out biçim geliştirme arşivinde")
        if r["source"] == "tts" and r["split"] != "train":
            hata2.append(f"{r['clip_id']}: TTS eğitim dışında")
    ozet = {"gelistirme_zip": str(gel_zip), "gelistirme_sha256": sha256(gel_zip),
            "gelistirme_bayt": gel_zip.stat().st_size, "test_zip": str(test_zip), "test_sha256": test_sha,
            "test_bayt": test_zip.stat().st_size, "gelistirme_klip": gel_den["klip"], "test_klip": test_den["klip"],
            "gelistirme_akis_saat": gel_den["akis_saat"], "test_akis_saat": test_den["akis_saat"],
            "kesim": dict(sayac), "kesim_hata_sayisi": len(hatalar), "kesim_hatalari": hatalar[:50],
            "sizinti_hatalari": hata2[:50], "sizinti_hata_sayisi": len(hata2)}
    (a.paket / "paket_ozeti.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=1))
    if hata2:
        sys.exit("HATA: sızıntı denetimi başarısız; arşivleri kullanma.")


if __name__ == "__main__":
    main()
