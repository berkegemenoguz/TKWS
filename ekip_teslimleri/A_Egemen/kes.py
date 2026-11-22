#!/usr/bin/env python3
"""Klip listesindeki bölütleri keser: 16 kHz, mono, PCM16 WAV + B'nin paketine hazır manifest.

Kullanım (tek komut):
  python kes.py klip_listesi.csv <cikti_klasoru> --cv-kok <.../cv-corpus-27.0-*/tr> \
      [--issai-kaynak <URL | ISSAI_TSC_218.tar.gz | açılmış klasör>] [--sadece cv|issai] [--zincir site|ham]

  --cv-kok        Common Voice 27.0 tr klasörü (içinde clips/). Her üye kendi MDC indirmesini verir.
  --issai-kaynak  Verilmezse Hugging Face arşivi akış halinde okunur (21,4 GB, diske yazılmaz; yalnız
                  listedeki ifadeler bellekte açılır). Yerel tar.gz ya da açılmış klasör de verilebilir.
  --zincir site   (varsayılan) Ses, kayıt sitesindeki zincirden geçer: 20 Hz DC giderme, ardından
                  Blackman pencereli sinc ile 16 kHz'e indirme, kesim min(7500 Hz, 0,47*fs). Canlı demo
                  da bu zinciri kullandığı için eğitim sesi canlı sesle aynı bant genişliğinde olur.
  --zincir ham    Yalnız 16 kHz'e indirme (aynı çekirdek), DC giderme yok.

Çıktı:
  <cikti>/audio/<sınıf>/<clip_id>.wav
  <cikti>/manifest_kesilmis.csv   B'nin sütunları; source_file audio/ altına göreli, start=0, end=süre.
                                  recording_id, speaker_id, group_id, transcript özgün kayda aittir.
  <cikti>/kes_ozet.json           sınıf başına üretilen, atlanan ve hata sayıları

B'de: python run.py prepare --manifest <cikti>/manifest_kesilmis.csv --registry split_registry.json \
        --audio-root <cikti>/audio --stage v0 --out .local/prepared_v0

Ses hiçbir yere yüklenmez; CV ham sesi ve kesilen klipler yerel diskte kalır (CV koşulları).
Gereken: Python 3.9+, numpy; MP3 için ffmpeg (PATH'te) ya da libsndfile >= 1.1 ile soundfile.
"""
import argparse
import csv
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
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HEDEF_FS = 16000
ISSAI_URL = "https://huggingface.co/datasets/issai/Turkish_Speech_Corpus/resolve/main/ISSAI_TSC_218.tar.gz"
KLASOR = {"dur": "dur", "söyle": "soyle", "bekle": "bekle", "diğer": "diger", "sessizlik": "sessizlik"}
ISINMA_S = 0.5   # DC süzgecinin geçici yanıtı için bölütten önce okunan pay (20 Hz: ~8 ms zaman sabiti)


# ---------------- kayıt sitesi zinciri (sablon.html: dcGider, cekirdek, yenidenOrnekle) ----------------
def dc_gider(x, fs):
    r = math.exp(-2 * math.pi * 20 / fs)
    y = np.empty_like(x)
    px = py = 0.0
    for i, v in enumerate(x.tolist()):
        py = v - px + r * py
        px = v
        y[i] = py
    return y


def yeniden_ornekle(x, fs_in, i0, i1):
    """Çıkış örnekleri [i0, i1) için sitenin yenidenOrnekle'siyle aynı hesap (x: tüm kayıt ya da baştan dilim)."""
    if fs_in == HEDEF_FS:
        return x[i0:i1].astype(np.float32)
    oran = fs_in / HEDEF_FS
    fc = min(7500, 0.47 * min(fs_in, HEDEF_FS)) / fs_in
    yari = math.ceil(48 * max(1, oran))
    j = np.arange(-yari, yari + 1)
    out = np.zeros(i1 - i0, dtype=np.float64)
    for s in range(i0, i1, 2000):
        i = np.arange(s, min(s + 2000, i1))
        t = i * oran
        b = np.floor(t).astype(np.int64)
        u = j[None, :] - (t - b)[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            sn = np.where(u == 0, 2 * fc, np.sin(2 * np.pi * fc * u) / (np.pi * u))
        w = 0.42 + 0.5 * np.cos(np.pi * u / yari) + 0.08 * np.cos(2 * np.pi * u / yari)
        h = np.where(np.abs(u) >= yari, 0.0, sn * w)
        idx = b[:, None] + j[None, :]
        gecerli = (idx >= 0) & (idx < len(x))
        out[s - i0:s - i0 + len(i)] = np.sum(np.where(gecerli, x[np.clip(idx, 0, len(x) - 1)], 0.0) * h, axis=1)
    return out.astype(np.float32)


def bolut(x, fs, bas, bit, zincir):
    """Özgün kayıttaki [bas, bit) bölütünü 16 kHz'te döndürür."""
    i0, i1 = round(bas * HEDEF_FS), round(bit * HEDEF_FS)
    if zincir == "site":
        # DC süzgeci kaydın başından çalışır; bölütten ISINMA_S önce başlatmak sonucu değiştirmez (geçici yanıt söner)
        g0 = max(0, int((bas - ISINMA_S) * fs))
        g1 = min(len(x), int(math.ceil(bit * fs)) + 200 * max(1, fs // HEDEF_FS))
        y = dc_gider(x[g0:g1].astype(np.float64), fs)
        if fs == HEDEF_FS:
            return y[i0 - g0:i1 - g0].astype(np.float32)
        # dilimi tüm kayıttaymış gibi örneklemek için başa sıfır yerine dilimin konumunu hesaba kat
        tam = np.zeros(g0 + len(y))
        tam[g0:] = y
        return yeniden_ornekle(tam, fs, i0, i1)
    return yeniden_ornekle(x.astype(np.float64), fs, i0, i1)


# ---------------- ses okuma ----------------
def mp3_oku(yol):
    try:
        import soundfile as sf
        x, fs = sf.read(str(yol), dtype="float32", always_2d=True)
        return x.mean(axis=1), fs
    except Exception:
        pass
    if not shutil.which("ffmpeg"):
        sys.exit("HATA: MP3 okumak için ffmpeg ya da libsndfile>=1.1 ile soundfile gerekli.")
    fs = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                             "stream=sample_rate", "-of", "csv=p=0", str(yol)],
                            capture_output=True, text=True, check=True).stdout.strip())
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(yol), "-ac", "1", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="<f4").copy(), fs


def wav_bayttan(b):
    with wave.open(io.BytesIO(b)) as w:
        fs, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        d = w.readframes(w.getnframes())
    if sw != 2:
        sys.exit("HATA: ISSAI WAV'ı 16 bit bekleniyordu.")
    x = np.frombuffer(d, dtype="<i2").astype(np.float32) / 32768.0
    return x.reshape(-1, ch).mean(axis=1), fs


def wav_yaz(yol, x):
    yol.parent.mkdir(parents=True, exist_ok=True)
    i16 = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(yol), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(HEDEF_FS)
        w.writeframes(i16.tobytes())
    return len(i16) / HEDEF_FS


class AkisOkuyucu:
    """HTTP akışı; bağlantı koparsa kaldığı bayttan Range ile devam eder."""

    def __init__(self, url):
        self.url, self.konum, self.yanit = url, 0, None

    def _ac(self):
        for deneme in range(1, 9):
            try:
                istek = urllib.request.Request(self.url, headers={"Range": f"bytes={self.konum}-",
                                                                  "User-Agent": "tkws-demo-kes/1"})
                self.yanit = urllib.request.urlopen(istek, timeout=60)
                return
            except OSError as e:
                bekle = min(300, 15 * deneme)
                print(f"!!! bağlantı açılamadı ({e}); {bekle} sn sonra yeniden", flush=True)
                time.sleep(bekle)
        sys.exit("HATA: ISSAI arşivine ulaşılamadı; aynı komutla yeniden başlat (biten klipler atlanır).")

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


# ---------------- ana akış ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("liste", type=Path)
    ap.add_argument("cikti", type=Path)
    ap.add_argument("--cv-kok", type=Path)
    ap.add_argument("--issai-kaynak", default=ISSAI_URL)
    ap.add_argument("--sadece", choices=["cv", "issai"])
    ap.add_argument("--zincir", choices=["site", "ham"], default="site")
    a = ap.parse_args()

    with open(a.liste, encoding="utf-8-sig", newline="") as f:
        satirlar = list(csv.DictReader(f))
    alanlar = list(satirlar[0].keys())
    kaynaga_gore = defaultdict(list)
    for r in satirlar:
        if a.sadece == "cv" and r["source"] != "common_voice" or a.sadece == "issai" and r["source"] != "issai":
            continue
        kaynaga_gore[r["source_file"]].append(r)

    ses_kok = a.cikti / "audio"
    sayac, hatalar = Counter(), []
    uretilen = {}

    def isle(dosya_satirlari, x, fs):
        for r in dosya_satirlari:
            hedef = ses_kok / KLASOR[r["label"]] / f"{r['clip_id']}.wav"
            try:
                if not hedef.exists():
                    y = bolut(x, fs, float(r["start"]), float(r["end"]), a.zincir)
                    if len(y) == 0 or not np.isfinite(y).all():
                        raise ValueError("boş ya da geçersiz bölüt")
                    wav_yaz(hedef, y)
                    sayac["uretildi/" + r["label"]] += 1
                else:
                    sayac["zaten_vardi/" + r["label"]] += 1
                with wave.open(str(hedef)) as w:
                    uretilen[r["clip_id"]] = w.getnframes() / HEDEF_FS
            except Exception as e:  # tek klip yüzünden durma; özette say
                hatalar.append(f"{r['clip_id']}: {e}")
                sayac["hata/" + r["label"]] += 1

    # Common Voice
    cv_dosyalari = [k for k in kaynaga_gore if k.startswith("cv/")]
    if cv_dosyalari:
        if not a.cv_kok:
            sys.exit("HATA: --cv-kok gerekli (cv-corpus-27.0-*/tr).")
        for n, k in enumerate(sorted(cv_dosyalari), 1):
            yol = a.cv_kok / k[len("cv/"):]
            rs = kaynaga_gore[k]
            if all((ses_kok / KLASOR[r["label"]] / f"{r['clip_id']}.wav").exists() for r in rs):
                isle(rs, None, None)
                continue
            try:
                x, fs = mp3_oku(yol)
            except Exception as e:
                hatalar += [f"{r['clip_id']}: okunamadı ({e})" for r in rs]
                continue
            isle(rs, x, fs)
            if n % 500 == 0:
                print(f"CV {n}/{len(cv_dosyalari)} kayıt", flush=True)

    # ISSAI
    issai = {Path(k).stem: k for k in kaynaga_gore if k.startswith("issai/")}
    eksik = {s: k for s, k in issai.items()
             if not all((ses_kok / KLASOR[r["label"]] / f"{r['clip_id']}.wav").exists() for r in kaynaga_gore[k])}
    for s, k in issai.items():
        if s not in eksik:
            isle(kaynaga_gore[k], None, None)
    if eksik:
        src = a.issai_kaynak
        if Path(src).is_dir():
            for s, k in eksik.items():
                bolum = k.split("/")[1]
                b = (Path(src) / bolum / f"{s}.wav").read_bytes()
                isle(kaynaga_gore[k], *wav_bayttan(b))
        else:
            print(f"ISSAI: {len(eksik)} ifade için arşiv okunuyor ({src})", flush=True)
            akis = open(src, "rb") if Path(src).exists() else AkisOkuyucu(src)
            with tarfile.open(fileobj=akis, mode="r|gz") as tar:
                for m in tar:
                    p = Path(m.name)
                    if p.suffix != ".wav" or p.stem not in eksik:
                        continue
                    if p.parent.name != eksik[p.stem].split("/")[1]:
                        continue
                    k = eksik.pop(p.stem)
                    isle(kaynaga_gore[k], *wav_bayttan(tar.extractfile(m).read()))
                    if not eksik:
                        break
            if eksik:
                hatalar += [f"{s}: arşivde bulunamadı" for s in eksik]

    # manifest
    cikan = []
    for r in satirlar:
        if r["clip_id"] in uretilen:
            r2 = dict(r)
            r2["source_file"] = f"{KLASOR[r['label']]}/{r['clip_id']}.wav"
            r2["start"], r2["end"] = 0, round(uretilen[r["clip_id"]], 4)
            r2["ozgun_kaynak"] = r["source_file"]
            r2["ozgun_bas"], r2["ozgun_bit"] = r["start"], r["end"]
            cikan.append(r2)
    with open(a.cikti / "manifest_kesilmis.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar + ["ozgun_kaynak", "ozgun_bas", "ozgun_bit"])
        w.writeheader()
        w.writerows(cikan)
    ozet = {"zincir": a.zincir, "manifest_satiri": len(cikan), "liste_satiri": len(satirlar),
            "sayac": dict(sorted(sayac.items())), "hata_sayisi": len(hatalar), "hatalar": hatalar[:100]}
    (a.cikti / "kes_ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in ozet.items() if k != "hatalar"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
