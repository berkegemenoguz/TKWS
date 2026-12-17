#!/usr/bin/env python3
"""Betikleri ve notebook'u gerçek veriye dokunmadan sınamak için sahte bir Hafta 4 veri ağacı üretir.

Her harf ayrı bir tondur (70 ms), sözcükler harf tonlarının dizisidir. Böylece harf düzeyinde öğrenen E1,
hiç duymadığı çekimli biçimleri (durun) harflerden tanıyabilir; B0 ise yalnız çıplak kökü görür. Bu yalnız
kod yolunu sınar; hiçbir sayısal sonuç gerçek veri için anlam taşımaz.

Kullanım: python3 sahte_veri.py <cikti_klasoru> [--konusmaci 160] [--tohum 7]
Üretilen: <cikti>/ham/cv/cv-corpus-27.0-sahte/tr/{validated.tsv, clips/*.mp3 (içerik WAV)},
          <cikti>/hizalama/{cv,issai}/..., <cikti>/korpus/issai_metinler.tsv, <cikti>/issai_ses/{Train,Dev,Test}/*.wav
"""
import argparse
import csv
import hashlib
import random
import wave
from pathlib import Path

import numpy as np

ALFABE = "abcçdefgğhıijklmnoöprsştuüvyz"
DOLGU = ["kapıyı", "lütfen", "şimdi", "burada", "ev", "araba", "kitap", "masa", "güzel", "hava", "bugün", "yarın",
         "çok", "biraz", "artık", "hemen", "orada", "neden", "nasıl", "okul", "çocuk", "anne", "baba", "su",
         "ekmek", "yol", "deniz", "güneş", "kalem", "kağıt", "sabah", "akşam", "gece", "pencere", "müzik"]
KOKLER = ["aç", "kapat", "dur", "durdur", "başla", "bekle", "geç", "söyle"]
H = {"aç": ["açın", "açınız", "açsana", "açıver"], "kapat": ["kapatın", "kapatınız", "kapatsana", "kapatıver"],
     "dur": ["durun", "durunuz", "dursana", "duruver"], "durdur": ["durdurun", "durdurunuz", "durdursana", "durduruver"],
     "başla": ["başlayın", "başlayınız", "başlasana", "başlayıver"],
     "bekle": ["bekleyin", "bekleyiniz", "beklesene", "bekleyiver"],
     "geç": ["geçin", "geçiniz", "geçsene", "geçiver"], "söyle": ["söyleyin", "söyleyiniz", "söylesene", "söyleyiver"]}
NEG = ["açma", "kapatma", "durma", "durdurma", "başlama", "bekleme", "geçme", "söyleme", "durmayın", "beklemeyin"]
G3 = ["durdu", "duruyor", "açtı", "kapattı", "başladı", "başlıyor", "bekledi", "bekliyor", "geçti", "geçiyor",
      "söyledi", "söylüyor", "durdurdu", "açıyor"]
G4 = ["durum", "başlat", "açık", "kaç", "saç"]


def ton(harf, fs, rng):
    n = int(0.07 * fs)
    f = 220 + 115 * ALFABE.index(harf)
    t = np.arange(n) / fs
    zarf = np.hanning(n)
    return (0.3 * zarf * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))).astype(np.float32)


def sentezle(sozler, fs, rng):
    parcalar, araliklar, t = [], [], 0.0
    bas = rng.uniform(0.3, 0.6)
    parcalar.append(np.zeros(int(bas * fs), np.float32))
    araliklar.append((0.0, bas, ""))
    t = bas
    for i, w in enumerate(sozler):
        x = np.concatenate([ton(h, fs, rng) for h in w if h in ALFABE])
        parcalar.append(x)
        araliklar.append((t, t + len(x) / fs, w))
        t += len(x) / fs
        ara = rng.uniform(0.05, 0.12) if i + 1 < len(sozler) else rng.uniform(0.6, 0.9)
        parcalar.append(np.zeros(int(ara * fs), np.float32))
        araliklar.append((t, t + ara, ""))
        t += ara
    y = np.concatenate(parcalar)
    y += rng.normal(0, 0.003, len(y)).astype(np.float32)
    return y, araliklar, len(y) / fs


def textgrid_yaz(yol, araliklar, xmax):
    yol.parent.mkdir(parents=True, exist_ok=True)
    satir = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0 ", f"xmax = {xmax:.4f} ",
             "tiers? <exists> ", "size = 2 ", "item []: ", "    item [1]:", '        class = "IntervalTier" ',
             '        name = "words" ', "        xmin = 0 ", f"        xmax = {xmax:.4f} ",
             f"        intervals: size = {len(araliklar)} "]
    for i, (a, b, w) in enumerate(araliklar, 1):
        satir += [f"        intervals [{i}]:", f"            xmin = {a:.4f} ", f"            xmax = {b:.4f} ",
                  f'            text = "{w}" ']
    satir += ["    item [2]:", '        class = "IntervalTier" ', '        name = "phones" ', "        xmin = 0 ",
              f"        xmax = {xmax:.4f} ", "        intervals: size = 0 "]
    yol.write_text("\n".join(satir) + "\n", encoding="utf-8")


def wav_yaz(yol, x, fs):
    yol.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(yol), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(np.clip(np.round(x * 32767), -32768, 32767).astype("<i2").tobytes())


def cumle(rng, held_okur):
    r = rng.random()
    dolgu = rng.sample(DOLGU, rng.randint(1, 4))
    if held_okur and r < 0.35:
        k = rng.choice(KOKLER)
        w = rng.choice(H[k][:1] * 3 + H[k][1:])            # H1 daha sık
        if rng.random() < 0.15:
            return dolgu + [k + ("ar" if k in ("aç",) else "er" if k in ("geç", "bekle") else "ur"), "misin"]
        return dolgu + [w]
    if r < 0.30:
        return dolgu[:2] + [rng.choice(KOKLER)]
    if r < 0.40:
        return dolgu[:2] + [rng.choice(NEG)]
    if r < 0.55:
        return [rng.choice(G3)] + dolgu
    if r < 0.62:
        return dolgu + [rng.choice(G4)]
    if r < 0.64:
        return ["durmaz", "mısın"]
    return dolgu + rng.sample(DOLGU, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cikti", type=Path)
    ap.add_argument("--konusmaci", type=int, default=160)
    ap.add_argument("--issai", type=int, default=600)
    ap.add_argument("--tohum", type=int, default=7)
    ap.add_argument("--cp1-gurultu", type=Path, help="verilirse sahte TKWS_CP1_data.zip de üretilir (bu gürültüyle)")
    a = ap.parse_args()
    rng = random.Random(a.tohum)
    nrng = np.random.default_rng(a.tohum)
    kok = a.cikti
    cv_kok = kok / "ham" / "cv" / "cv-corpus-27.0-sahte" / "tr"
    satirlar = []
    n_kayit = 0
    for s in range(a.konusmaci):
        cid = hashlib.sha256(f"sahte{s}".encode()).hexdigest() * 2
        held = rng.random() < 0.18
        n = rng.choice([3, 5, 8, 12, 20]) if rng.random() > 0.03 else 120    # birkaç çok konuşan kişi
        for _ in range(n):
            sozler = cumle(rng, held)
            metin = " ".join(sozler).capitalize() + rng.choice([".", "!", ""])
            path = f"common_voice_tr_{90000000 + n_kayit}.mp3"
            n_kayit += 1
            y, ar, xmax = sentezle(sozler, 48000, nrng)
            wav_yaz(cv_kok / "clips" / path, y, 48000)            # içerik WAV, uzantı mp3 (soundfile içeriğe bakar)
            textgrid_yaz(kok / "hizalama" / "cv" / cid[:16] / (Path(path).stem + ".TextGrid"), ar, xmax)
            satirlar.append({"client_id": cid, "path": path, "sentence_id": str(n_kayit), "sentence": metin,
                             "up_votes": "2", "down_votes": "0"})
    cv_kok.mkdir(parents=True, exist_ok=True)
    with open(cv_kok / "validated.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]), delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
        w.writeheader()
        w.writerows(satirlar)
    metinler = []
    for i in range(a.issai):
        bolum = "Train" if i < a.issai * 0.8 else "Dev" if i < a.issai * 0.9 else "Test"
        stem = f"{i:06d}"
        sozler = cumle(rng, bolum == "Test")
        y, ar, xmax = sentezle(sozler, 16000, nrng)
        wav_yaz(kok / "issai_ses" / bolum / f"{stem}.wav", y, 16000)
        textgrid_yaz(kok / "hizalama" / "issai" / "parca_00" / f"{bolum}_00" / f"{stem}.TextGrid", ar, xmax)
        metinler.append(f"{stem}\t{' '.join(sozler)}")
    (kok / "korpus").mkdir(parents=True, exist_ok=True)
    (kok / "korpus" / "issai_metinler.tsv").write_text("\n".join(metinler) + "\n", encoding="utf-8")
    print(f"sahte veri: {len(satirlar)} CV kaydı, {a.konusmaci} konuşmacı, {a.issai} ISSAI ifadesi -> {kok}")
    if a.cp1_gurultu:
        print("sahte CP1 arşivi:", sahte_cp1(kok, a.cp1_gurultu))



def sahte_cp1(cikti, gurultu, adet=25, tohum=11):
    """Checkpoint 1 veri arşivinin biçiminde (prepared_v1 + noise) yalnız TTS satırları olan sahte bir zip."""
    import io
    import json
    import zipfile
    nrng = np.random.default_rng(tohum)
    kelimeler = ["dur", "söyle", "bekle", "durdur", "durma", "söyleme", "bekleme", "durum"]
    etiket = {"dur": "dur", "söyle": "söyle", "bekle": "bekle"}
    kayit, pcm = [], []
    for w in kelimeler:
        for i in range(adet):
            y, _, _ = sentezle([w], 16000, nrng)
            m = len(y) // 2
            y = y[max(0, m - 8000):m + 8000]
            y = np.pad(y, (0, 16000 - len(y)))
            pcm.append(y.astype(np.float32))
            kayit.append({"clip_id": f"tts_{w}_{i}", "source_file": f"tts/{w}/{i}.wav", "start": "0", "end": "1",
                          "label": etiket.get(w, "diğer"), "split": "train", "speaker_id": "",
                          "group_id": f"synthetic:sahte:{i}", "source": "tts", "transcript": w.capitalize() + ".",
                          "form": w, "license": "Apache-2.0", "recording_id": f"tts:sahte:{i}:{w}", "alt_grup": ""})
    buf = io.BytesIO()
    np.savez_compressed(buf, pcm=np.stack(pcm), y=np.zeros(len(pcm), np.int64), split=np.array(["train"] * len(pcm)))
    with zipfile.ZipFile(Path(cikti) / "TKWS_CP1_data.zip", "w") as z:
        z.writestr("prepared_v1/records.json", json.dumps(kayit, ensure_ascii=False))
        z.writestr("prepared_v1/audio.npz", buf.getvalue())
        for p in sorted(Path(gurultu).glob("*")):
            z.write(p, f"noise/{p.name}")
    return Path(cikti) / "TKWS_CP1_data.zip"


if __name__ == "__main__":
    main()
