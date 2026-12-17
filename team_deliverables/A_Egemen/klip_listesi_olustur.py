#!/usr/bin/env python3
"""Bilgisayar demosu için klip listesini (beş sınıf, eğitim/doğrulama) çıkarır.

Girdi Hafta 4 hattının çıktılarıdır: CV validated.tsv, MFA TextGrid'leri ve ISSAI metinleri.
Ses dosyası açılmaz; yalnızca hizalamalar okunur. Kesmeyi kes.py yapar.

Kullanım:
  python klip_listesi_olustur.py <VERI> <cikti_klasoru> [--tohum 2026]
    VERI: ham/cv/cv-corpus-27.0-*/tr, hizalama/{cv,issai}, korpus/issai_metinler.tsv içeren klasör

Çıktılar:
  klip_listesi.csv      B'nin manifest sütunları + bilgi sütunları (alt_grup, kelime_bas, kelime_bit, sure)
  split_registry.json   B'nin dışlama kaydı (test konuşmacıları, test kayıtları, test cümleleri)
  konusmaci_ayrimi.csv  CV konuşmacısı -> train/val/test (tam client_id)
  ozet.json             sınıf, ayrım ve kaynak başına sayılar, sızıntı kontrolü sonucu

Kurallar (Föy A, proposal Rev 1.3 V-A, V-B, Değişiklik Kaydı K3, K5, K10):
  - Pozitif yalnız çıplak kök: dur, söyle, bekle.
  - Held-out biçim (8 fiil, H1 ve H2) geçen cümle eğitime ve doğrulamaya hiç girmez.
  - 0,10 s'den kısa hizalamalar atılır; sessizlik dışı 1 s'den uzun bölüt atılır (B'nin yükleyicisi).
  - Ayrım konuşmacıya göredir. CV: held-out biçim okuyan her konuşmacı teste ayrılır (araştırma
    test havuzu korunur), kalanlar sabit tuzlu SHA-256 ile %15 test, %15 doğrulama, %70 eğitim.
    ISSAI'de konuşmacı kimliği yok: resmi Train -> eğitim, Dev -> doğrulama (yalnız tanı), Test -> dışarıda.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

TUZ = "tkws-demo-ayrim-v1"
KOMUTLAR = ("dur", "söyle", "bekle")
LISANS_CV = "CC0-1.0 (Common Voice Scripted Speech 27.0 tr; yeniden yayımlama ve konuşmacı tanıma yasak)"
LISANS_ISSAI = "MIT (HF veri kartı) / CC BY 4.0 (site); atıf: ISSAI Turkish Speech Corpus"
KENAR = 0.03          # sözcük sınırına sessizlik tarafında eklenen pay (s); bitişik sözcük tarafında pay yok
MIN_SURE = 0.10       # K3
MAX_SURE = 1.00       # B'nin yükleyicisi 1 s'den uzun bölütü reddeder
SESSIZLIK_MIN = 0.50  # bu kadar uzun konuşmasız aralıktan sessizlik klibi alınır
SESSIZLIK_ICPAY = 0.05
DOSYA_BASI_PAY = 0.15  # CV kayıtlarının başındaki tık sesinden kaçınmak için

# B'nin paketindeki (tkws_demo/data.py) held-out listesiyle birebir aynı tutulmalı.
# Held-out okuyan konuşmacıların çoğu teste gider. CV'deki çıplak köklerin yaklaşık yarısını iki konuşmacı okumuş;
# bu ikisi demoya bırakılır, biri eğitime biri doğrulamaya (yoksa doğrulamada bekle için 3 klip kalıyor).
# Bedeli: araştırma testinde CV H1 183 token / 50 konuşmacıdan 116 / 48'e iner; K6 eşiği (100 token, 30
# konuşmacı) yine sağlanır. Karar: A, 28.10.2026 (veri kapısında onaylanacak).
BIRAKILAN = {"6cf4dea5": "train", "ba25f19f": "val"}

HELD_OUT_KOKLER = {
    "aç": ["açın", "açınız", "açsana", "açıver", "açar", "açabilir"],
    "kapat": ["kapatın", "kapatınız", "kapatsana", "kapatıver", "kapatır", "kapatabilir"],
    "dur": ["durun", "durunuz", "dursana", "duruver", "durur", "durabilir"],
    "durdur": ["durdurun", "durdurunuz", "durdursana", "durduruver", "durdurur", "durdurabilir"],
    "başla": ["başlayın", "başlayınız", "başlasana", "başlayıver", "başlar", "başlayabilir"],
    "bekle": ["bekleyin", "bekleyiniz", "beklesene", "bekleyiver", "bekler", "bekleyebilir"],
    "geç": ["geçin", "geçiniz", "geçsene", "geçiver", "geçer", "geçebilir"],
    "söyle": ["söyleyin", "söyleyiniz", "söylesene", "söyleyiver", "söyler", "söyleyebilir"],
}
SORU = ["mısın", "misin", "musun", "müsün", "mısınız", "misiniz", "musunuz", "müsünüz"]


def held_out_formlar():
    out = []
    for v in HELD_OUT_KOKLER.values():
        out.extend(v[:4])
        for b in v[4:]:
            out.extend(b + " " + q for q in SORU)
    return out


HELD_OUT = held_out_formlar()


def normalize(text):
    return " ".join(re.findall(r"[a-zçğıöşüâîû]+", text.replace("İ", "i").replace("I", "ı").lower()))


def held_out_var(text):
    p = " " + normalize(text) + " "
    return any(" " + f + " " in p for f in HELD_OUT)


# "diğer" alt grupları (V-B Tablo V; K10). G2: olumsuz emir; G3: aynı fiilin komut olmayan çekimi;
# G4a: dur'un komşuları (durum*, durdur*) ve aynı köke benzeyen diğer sözcükler.
G2 = {"durma", "söyleme", "bekleme", "durmayın", "söylemeyin", "beklemeyin", "durmasana",
      "söylemesene", "beklemesene"}
OLUMSUZ_SORU = re.compile(r"^(durmaz|söylemez|beklemez)$")  # + mI -> A grubu, kullanılmaz


def alt_grup(sozcuk, sonraki):
    """Sözcüğün sınıfını döndürür: komut, ('diğer', alt grup) ya da None (kullanılmaz)."""
    if sozcuk in KOMUTLAR:
        return sozcuk, "G1_cıplak_kök"
    if sozcuk in G2:
        return "diğer", "G2"
    if OLUMSUZ_SORU.match(sozcuk) and sonraki in SORU:
        return None  # A grubu: belirsiz, demoya alınmaz
    if sozcuk.startswith("durdur"):
        return "diğer", "G4a_durdur"
    if sozcuk.startswith("durum"):
        return "diğer", "G4a_durum"
    for k in KOMUTLAR:
        if sozcuk.startswith(k):
            return "diğer", "G3"
    if sozcuk.startswith("dur"):
        return "diğer", "G4a_dur_benzeri"
    return None


ARALIK_RE = re.compile(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "(.*)"')


def textgrid_oku(yol):
    """words katmanını [(bas, bit, sozcuk)] olarak, toplam süreyi de döndürür."""
    try:
        t = yol.read_text(encoding="utf-8")
    except OSError:
        return None, None
    i = t.find('name = "words"')
    j = t.find('name = "phones"')
    if i < 0:
        return None, None
    bolum = t[i:j if j > i else None]
    xmax = float(re.search(r"xmax = ([\d.]+)", bolum).group(1))
    araliklar = [(float(a), float(b), s.strip()) for a, b, s in ARALIK_RE.findall(bolum)]
    return araliklar, xmax


def kova(anahtar):
    return int(hashlib.sha256(f"{TUZ}:{anahtar}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def kes_sinirlari(bas, bit, xmax, araliklar):
    """Kesim sınırları ve bitişiklik. Pay yalnız sessizliğe doğru eklenir: 28.10 dinlemesinde kesik ya da
    yanlış işaretlenen 9 klibin hepsinde pay, bitişik sözcüğün ilk ya da son sesini içeri almıştı."""
    once = max((a2 for a1, a2, w in araliklar if w and a2 <= bas + 1e-6), default=None)
    sonra = min((a1 for a1, a2, w in araliklar if w and a1 >= bit - 1e-6), default=None)
    s = max(0.0, bas - KENAR, once if once is not None else 0.0)
    e = min(xmax, bit + KENAR, sonra if sonra is not None else xmax)
    if e - s > MAX_SURE:  # pay 1 s'yi aşarsa sözcüğün kendisini koru
        s, e = bas, min(bit, bas + MAX_SURE)
    bit_once = once is not None and bas - once < KENAR
    bit_sonra = sonra is not None and sonra - bit < KENAR
    bitisik = "iki_yan" if bit_once and bit_sonra else "once" if bit_once else "sonra" if bit_sonra else ""
    return round(s, 3), round(e, 3), bitisik


def sessizlik_al(araliklar, xmax):
    """En uzun konuşmasız aralıktan en çok 1 s'lik orta parça."""
    en = None
    for a, b, s in araliklar:
        if s:
            continue
        a2 = max(a + SESSIZLIK_ICPAY, DOSYA_BASI_PAY)
        b2 = min(b, xmax) - SESSIZLIK_ICPAY
        if b2 - a2 >= SESSIZLIK_MIN and (en is None or b2 - a2 > en[1] - en[0]):
            en = (a2, b2)
    if not en:
        return None
    a, b = en
    if b - a > MAX_SURE:
        m = (a + b) / 2
        a, b = m - MAX_SURE / 2, m + MAX_SURE / 2
    return round(a, 3), round(b, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("veri", type=Path)
    ap.add_argument("cikti", type=Path)
    ap.add_argument("--tohum", type=int, default=2026)
    ap.add_argument("--rastgele-egitim", type=int, default=4000, help="rastgele sözcük, eğitim (CV+ISSAI)")
    ap.add_argument("--rastgele-dogrulama", type=int, default=800)
    ap.add_argument("--sessizlik-egitim", type=int, default=2000)
    ap.add_argument("--sessizlik-dogrulama", type=int, default=400)
    ap.add_argument("--issai-yok", action="store_true", help="yalnız CV")
    ap.add_argument("--birak", default=",".join(f"{k}:{v}" for k, v in BIRAKILAN.items()),
                    help="held-out okusa da demoya bırakılan CV konuşmacıları, 'önek:train,önek:val'; boş = hiçbiri")
    a = ap.parse_args()
    rnd = random.Random(a.tohum)
    a.cikti.mkdir(parents=True, exist_ok=True)

    cv_kok = next((a.veri / "ham" / "cv").glob("cv-corpus-27.0-*/tr"))
    hiz_cv = a.veri / "hizalama" / "cv"
    hiz_issai = a.veri / "hizalama" / "issai"

    # ---------- Common Voice: konuşmacı ayrımı ----------
    cv = []
    with open(cv_kok / "validated.tsv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            cv.append((r["client_id"], r["path"], r["sentence"]))
    birak = dict(x.split(":") for x in a.birak.split(",") if x)
    konusmaci_held = {c for c, _, s in cv if held_out_var(s)}
    birakilan = {c: sp for c in konusmaci_held for k, sp in birak.items() if c.startswith(k)}
    ayrim = {}
    for c in sorted({c for c, _, _ in cv}):
        if c in birakilan:
            ayrim[c] = birakilan[c]
            continue
        if c in konusmaci_held:
            ayrim[c] = "test"
            continue
        k = kova(c)
        ayrim[c] = "test" if k < 0.15 else "val" if k < 0.30 else "train"
    with open(a.cikti / "konusmaci_ayrimi.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["client_id", "ayrim", "neden"])
        for c, s in ayrim.items():
            w.writerow([c, s, "held-out okudu, çıplak kök için demoya bırakıldı" if c in birakilan
                        else "held-out biçim okudu" if c in konusmaci_held else "SHA-256 kovası"])

    satirlar = []
    reddedilen = Counter()
    test_kayitlari = []
    test_cumleleri = set()

    def ekle(**k):
        satirlar.append(k)

    def cumle_isle(kaynak, rec_id, kaynak_dosya, cumle, araliklar, xmax, split, spk, grp, lisans, n):
        """Bir kaydın komut, G2, G3, G4a sözcüklerini ekler."""
        sozler = [x for x in araliklar if x[2]]
        for i, (b, e, s) in enumerate(sozler):
            sonraki = sozler[i + 1][2] if i + 1 < len(sozler) else ""
            g = alt_grup(s, sonraki)
            if not g:
                continue
            etiket, alt = g
            if e - b < MIN_SURE:
                reddedilen["K3_0.10s_alti"] += 1
                continue
            if e - b > MAX_SURE:
                reddedilen["1s_ustu"] += 1
                continue
            cs, ce, bt = kes_sinirlari(b, e, xmax, araliklar)
            ekle(clip_id=f"{n}_{rec_id.split(':')[1].replace('/', '_')}_{i:02d}", source_file=kaynak_dosya,
                 start=cs, end=ce, label=etiket, split=split, source=kaynak, speaker_id=spk, group_id=grp,
                 recording_id=rec_id, transcript=cumle, form=s, license=lisans, alt_grup=alt,
                 kelime_bas=b, kelime_bit=e, sure=round(ce - cs, 3), bitisik=bt)

    hedef_re = re.compile(r"\b(dur|söyle|bekle)")
    cv_hedef, cv_diger = [], []
    for c, p, s in cv:
        sp = ayrim[c]
        if sp == "test":
            test_kayitlari.append("cv:" + Path(p).stem)
            if hedef_re.search(normalize(s)):
                test_cumleleri.add(s)
            continue
        if held_out_var(s):  # olmamalı (bu konuşmacılar teste ayrıldı) ama yine de
            reddedilen["held_out_cumle"] += 1
            continue
        (cv_hedef if hedef_re.search(normalize(s)) else cv_diger).append((c, p, s, sp))

    def cv_tg(c, p):
        return hiz_cv / c[:16] / (Path(p).stem + ".TextGrid")

    for c, p, s, sp in cv_hedef:
        ar, xmax = textgrid_oku(cv_tg(c, p))
        if ar is None:
            reddedilen["hizalama_yok"] += 1
            continue
        cumle_isle("common_voice", "cv:" + Path(p).stem, f"cv/clips/{p}", s, ar, xmax, sp, c, "",
                   LISANS_CV, "cv")

    # ---------- ISSAI ----------
    issai_hedef, issai_diger = [], []
    if not a.issai_yok:
        metin = {}
        with open(a.veri / "korpus" / "issai_metinler.tsv", encoding="utf-8") as f:
            for line in f:
                if "\t" in line:
                    k, v = line.rstrip("\n").split("\t", 1)
                    metin[k] = v
        for tg in sorted(hiz_issai.glob("parca_*/*/*.TextGrid")):
            klasor = tg.parent.name           # Train_03, Dev_00, Test_01 ...
            bolum = klasor.split("_")[0]
            stem = tg.stem
            rec = f"issai:{bolum}/{stem}"
            s = metin.get(stem, "")
            if bolum == "Test":
                test_kayitlari.append(rec)
                if s and hedef_re.search(normalize(s)):
                    test_cumleleri.add(s)
                continue
            sp = {"Train": "train", "Dev": "val"}.get(bolum)
            if not sp or not s:
                continue
            if held_out_var(s):
                reddedilen["held_out_cumle"] += 1
                continue
            grp = f"issai_{bolum}_{tg.parent.parent.name}_{klasor}"
            item = (tg, stem, bolum, s, sp, grp, rec)
            (issai_hedef if hedef_re.search(normalize(s)) else issai_diger).append(item)
        for tg, stem, bolum, s, sp, grp, rec in issai_hedef:
            ar, xmax = textgrid_oku(tg)
            if ar is None:
                continue
            cumle_isle("issai", rec, f"issai/{bolum}/{stem}.wav", s, ar, xmax, sp, "", grp, LISANS_ISSAI, "is")

    # ---------- rastgele sözcükler ve sessizlik ----------
    def ornekle(havuz, n):
        havuz = list(havuz)
        rnd.shuffle(havuz)
        return havuz[:n]

    def rastgele_ve_sessizlik(kaynak, adaylar, n_soz, n_ses, split):
        alinan_soz = alinan_ses = 0
        for item in adaylar:
            if alinan_soz >= n_soz and alinan_ses >= n_ses:
                break
            if kaynak == "common_voice":
                c, p, s, sp = item
                tg, rec, dosya, spk, grp, lis, onek = cv_tg(c, p), "cv:" + Path(p).stem, f"cv/clips/{p}", c, "", LISANS_CV, "cv"
            else:
                tg, stem, bolum, s, sp, grp, rec = item
                dosya, spk, lis, onek = f"issai/{bolum}/{stem}.wav", "", LISANS_ISSAI, "is"
            ar, xmax = textgrid_oku(tg)
            if ar is None:
                continue
            kid = rec.split(":")[1].replace("/", "_")
            if alinan_soz < n_soz:
                uygun = [(i, x) for i, x in enumerate(ar) if x[2] and 0.25 <= x[1] - x[0] <= MAX_SURE
                         and not hedef_re.match(x[2])]
                if uygun:
                    i, (b, e, w) = rnd.choice(uygun)
                    cs, ce, bt = kes_sinirlari(b, e, xmax, ar)
                    ekle(clip_id=f"{onek}_{kid}_r{i:02d}", source_file=dosya, start=cs, end=ce, label="diğer",
                         split=split, source=kaynak, speaker_id=spk, group_id=grp, recording_id=rec,
                         transcript=s, form=w, license=lis, alt_grup="rastgele", kelime_bas=b, kelime_bit=e,
                         sure=round(ce - cs, 3), bitisik=bt)
                    alinan_soz += 1
            if alinan_ses < n_ses:
                ss = sessizlik_al(ar, xmax)
                if ss:
                    ekle(clip_id=f"{onek}_{kid}_s", source_file=dosya, start=ss[0], end=ss[1], label="sessizlik",
                         split=split, source=kaynak, speaker_id=spk, group_id=grp, recording_id=rec,
                         transcript=s, form="", license=lis, alt_grup="sessizlik", kelime_bas="", kelime_bit="",
                         sure=round(ss[1] - ss[0], 3))
                    alinan_ses += 1

    oran_issai = 0.0 if a.issai_yok else 0.35
    for split, n_soz, n_ses in [("train", a.rastgele_egitim, a.sessizlik_egitim),
                                ("val", a.rastgele_dogrulama, a.sessizlik_dogrulama)]:
        n_soz_is, n_ses_is = int(n_soz * oran_issai), int(n_ses * oran_issai)
        # CV: konuşmacı başına en çok 3 kayıt, böylece az sayıda çok konuşan kişi havuzu doldurmaz
        say = Counter()
        cv_aday = []
        for item in ornekle([x for x in cv_diger if x[3] == split], 10 ** 9):
            if say[item[0]] < 3:
                say[item[0]] += 1
                cv_aday.append(item)
        rastgele_ve_sessizlik("common_voice", cv_aday, n_soz - n_soz_is, n_ses - n_ses_is, split)
        if not a.issai_yok:
            rastgele_ve_sessizlik("issai", ornekle([x for x in issai_diger if x[4] == split], 10 ** 9),
                                  n_soz_is, n_ses_is, split)

    # ---------- sızıntı kontrolü ----------
    hatalar = []
    ids = Counter(r["clip_id"] for r in satirlar)
    hatalar += [f"yinelenen clip_id {k}" for k, v in ids.items() if v > 1]
    for r in satirlar:
        if held_out_var(r["transcript"]) or held_out_var(r["form"]):
            hatalar.append(f"{r['clip_id']}: held-out biçim")
        if r["split"] not in ("train", "val"):
            hatalar.append(f"{r['clip_id']}: ayrım {r['split']}")
        if r["source"] == "common_voice" and ayrim.get(r["speaker_id"]) != r["split"]:
            hatalar.append(f"{r['clip_id']}: konuşmacı ayrımı tutmuyor")
        if r["label"] in KOMUTLAR and r["form"] != r["label"]:
            hatalar.append(f"{r['clip_id']}: pozitif çıplak kök değil")
    test_spk = {c for c, s in ayrim.items() if s == "test"}
    hatalar += [f"{r['clip_id']}: test konuşmacısı" for r in satirlar if r["speaker_id"] in test_spk]
    test_rec = set(test_kayitlari)
    hatalar += [f"{r['clip_id']}: test kaydı" for r in satirlar if r["recording_id"] in test_rec]
    for anahtar in ("speaker_id", "group_id", "recording_id"):
        yer = defaultdict(set)
        for r in satirlar:
            if r[anahtar]:
                yer[r[anahtar]].add(r["split"])
        hatalar += [f"{anahtar} {k} iki ayrımda" for k, v in yer.items() if len(v) > 1]
    # Cümle ayrımı (V-A: "sayılar izin verdiği ölçüde"): CV'de "Dur." gibi kısa komut cümlelerini çok
    # konuşmacı okuduğu için test konuşmacılarının cümlelerini dışlamak pozitiflerin çoğunu siler
    # (ilk denemede dur 27 klipten 25'i). Bu yüzden demo ayrımı yalnız konuşmacıya göredir; test
    # konuşmacılarıyla ortak cümle sayısı raporlanır, satırlar çıkarılmaz.
    test_norm = {normalize(s) for s in test_cumleleri}
    ortak = Counter(r["label"] for r in satirlar if normalize(r["transcript"]) in test_norm)

    # Dinlemede sınırı elle düzeltilen klipler (elle_duzeltmeler.csv: bas_kaydir_s, bit_kaydir_s; + sağa kaydırır)
    elle = Path(__file__).resolve().parent / "elle_duzeltmeler.csv"
    if elle.exists():
        with open(elle, encoding="utf-8", newline="") as f:
            duz = {d["clip_id"]: d for d in csv.DictReader(f)}
        for r in satirlar:
            d = duz.get(r["clip_id"])
            if d:
                r["start"] = round(max(0.0, float(r["start"]) + float(d["bas_kaydir_s"])), 3)
                r["end"] = round(float(r["end"]) + float(d["bit_kaydir_s"]), 3)
                r["sure"] = round(r["end"] - r["start"], 3)
                r["elle_duzeltme"] = d["kaynak"]
        reddedilen["elle_duzeltilen"] = sum(1 for r in satirlar if r.get("elle_duzeltme"))

    alanlar = ["clip_id", "source_file", "start", "end", "label", "split", "source", "speaker_id", "group_id",
               "recording_id", "transcript", "form", "license", "alt_grup", "kelime_bas", "kelime_bit", "sure", "bitisik", "elle_duzeltme"]
    sira = {"dur": 0, "söyle": 1, "bekle": 2, "diğer": 3, "sessizlik": 4}
    satirlar.sort(key=lambda r: (r["split"] != "train", sira[r["label"]], r["clip_id"]))
    with open(a.cikti / "klip_listesi.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(satirlar)

    kayit = {
        "complete": not hatalar,
        "provided_by": "A - Berk Egemen Oğuz, demo ayrımı v1 (28.10.2026); veri kapısında araştırma ayrımıyla birlikte onaylanacak",
        "split_rule": "CV: held-out biçim okuyan konuşmacılar test (çıplak kök için demoya bırakılan " + str(len(birakilan)) + " konuşmacı hariç; held-out cümleleri yine reddedilir); kalanlar SHA-256('" + TUZ + ":'+client_id) ile %15 test, %15 val, %70 train. ISSAI: Train->train, Dev->val (konuşmacısız, yalnız tanı), Test->dışarıda.",
        "test_speaker_ids": sorted(test_spk),
        # CV test kayıtları konuşmacı kimliğiyle zaten dışlanıyor; kayıt listesinde yalnız konuşmacısız ISSAI Test var.
        "test_recording_ids": sorted(r for r in test_rec if r.startswith("issai:")),
        "test_sentences": [],
        "test_sentences_note": "Demo ayrımı konuşmacıya göredir; cümle ayrımı uygulanmadı (sayılar izin vermiyor). Test konuşmacılarıyla ortak cümle sayısı ozet.json'da. Held-out biçim içeren her cümle kuralla reddedilir.",
        "note": "Kimlikler CV'nin takma client_id'leri ve ISSAI dosya adlarıdır; isim ya da ses yoktur. CV test kayıtları test_speaker_ids ile dışlanır. Held-out biçim içeren cümleler ayrıca kural gereği reddedilir.",
    }
    (a.cikti / "split_registry.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=1), encoding="utf-8")

    sayim = defaultdict(Counter)
    konusmaci = defaultdict(set)
    for r in satirlar:
        sayim[f"{r['split']}/{r['label']}"][r["source"]] += 1
        sayim[f"{r['split']}/diğer_alt"][r["alt_grup"]] += r["label"] == "diğer"
        if r["speaker_id"]:
            konusmaci[f"{r['split']}/{r['label']}"].add(r["speaker_id"])
    ozet = {
        "satir": len(satirlar),
        "sayim": {k: dict(v) for k, v in sorted(sayim.items())},
        "cv_konusmaci_sayisi_sinif_basina": {k: len(v) for k, v in sorted(konusmaci.items())},
        "cv_ayrim": dict(Counter(ayrim.values())),
        "cv_held_out_okuyan_konusmaci": len(konusmaci_held),
        "cv_demoya_birakilan_konusmaci": {c[:8]: sp for c, sp in birakilan.items()},
        "test_konusmacilariyla_ortak_cumleli_satir": dict(ortak),
        "reddedilen": dict(reddedilen),
        "sizinti_hatalari": hatalar[:50],
        "sizinti_hata_sayisi": len(hatalar),
        "tohum": a.tohum, "tuz": TUZ, "kenar_s": KENAR,
    }
    (a.cikti / "ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=1))
    sys.exit(1 if hatalar else 0)


if __name__ == "__main__":
    main()
