#!/usr/bin/env python3
"""Adım 1 (held-out testi): sekiz fiillik klip ve akış listeleri, konuşmacıya göre üç yollu ayrım.

Hafta 6'daki klip_listesi_olustur.py'nin genelleştirilmiş hâlidir. Ses dosyası açılmaz; yalnız metinler ve
MFA hizalamaları okunur. Kesme ve paketlemeyi s1_kes_paketle.py yapar.

Kullanım:
  python3 s1_bolme.py <VERI> <cikti> [--test-pay 0.10] [--dev-pay 0.20] [--tohum 2026]
  python3 s1_bolme.py <VERI> <cikti> --yalniz-senaryo      # yalnız ayrım senaryolarının sayım tablosu

  VERI: ham/cv/cv-corpus-27.0-*/tr/validated.tsv, hizalama/cv, hizalama/issai, korpus/issai_metinler.tsv
        içeren klasör (Hafta 4 hattının çıktısı, örn. ~/tkws_veri).

Çıktılar (<cikti>/):
  klip_listesi_s1.csv     train, dev ve test klipleri (sözcüğe ortalı bölütler; kes.py ile aynı sınır kuralı)
  akis_listesi_s1.csv     FA/saat ve akışta geri çağırım için bütün kayıtlar (dev ve test)
  konusmaci_ayrimi_s1.csv CV konuşmacısı -> train/dev/test ve nedeni
  split_registry_s1.json  test konuşmacıları ve test kayıtları (eğitim tarafının dışlama kaydı)
  senaryolar_s1.csv       farklı test/dev paylarında fiil başına çıplak kök sayıları (metinden sayım)
  ozet_s1.json            sayımlar, konuşmacı baskınlığı, akış süreleri, sızıntı kontrolü

Kurallar (öneri Rev 1.3, Bölüm III-IV; Checkpoint 2 makalesi Bölüm 2.2 ve 4):
  - Sekiz fiil: aç, kapat, dur, durdur, başla, bekle, geç, söyle. Etiket yüzey biçimine göre kuralla verilir.
    G1 çıplak kök (pozitif); H1 = -(y)In; H2 = -(y)InIz, -sAnA, -(y)Iver (tek sözcük) ve geniş zaman /
    -(y)AbIlIr + soru eki (iki sözcük, H2_soru); G2 olumsuz emir (-mA, -mA(y)In, -mA(y)InIz, -mAsAnA);
    G3 aynı fiilin komut olmayan biçimleri; G4a sesçe komşular (durum, başlat, başlık, açık, kaç, saç);
    A olumsuz soru (durmaz mısın): belirsiz, hiç kullanılmaz.
  - Held-out biçimler (H1, H2) eğitime ve dev'e hiç girmez: bu biçimleri okuyan CV konuşmacıları teste gider,
    ISSAI Train/Dev'de bu biçimleri içeren cümleler bütünüyle atılır.
  - İstisna (--train-zorla, varsayılan 2): held-out okuyanlardan en çok kayıtlı iki konuşmacı train'e gider ve
    held-out cümleleri atılır. Gerçek sayımda (2 Aralık 2026) bu ikisi CV kayıtlarının %30'unu taşıyor ve testte
    held-out belirteçlerin %36'sını oluşturacaklardı (etkin küme sayısı 11; ikisi çıkınca 17). Seçim yalnız
    kayıt sayısına bakar, sonuca değil.
  - Kalan CV konuşmacıları sabit tuzlu SHA-256 kovasıyla: k < test_pay -> test, k < test_pay + dev_pay -> dev,
    diğerleri train. Tuz Hafta 6 ile aynıdır, bu yüzden eski doğrulama konuşmacıları dev'de, eski eğitim
    konuşmacıları train'de kalır; varsayılan paylarda eski test kovasının bir kısmı dev'e geçer (bu
    konuşmacıların sesi hiç yüklenmedi).
  - ISSAI'de konuşmacı kimliği yok: Train -> train, Dev -> dev, Test -> test. ISSAI Dev bölümünde komut
    sözcüğü çok az olduğu için (14 çıplak kök) ISSAI Train parçalarının --issai-dev-pay kadarı (varsayılan 0.25)
    parça bütünüyle, sabit tuzlu kovayla dev'e alınır. ISSAI test sözcükleri her kayıt ayrı bir küme sayılarak
    bootstrap'a girer; konuşmacı eşiklerine sayılmaz.
  - aç ve geç'in çıplak biçimleri sesteş sözcükleri de içerir (aç "aç kalmak", geç "geç kalmak"). Ses tek
    başına bunları ayıramaz; çıplak yüzey biçimi pozitif sayılır ve negatif akışlara hiçbir G1 yüzey biçimi
    içeren kayıt alınmaz. Öneri R4'ten bu sapma OKUBENI'de yazılıdır.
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

TUZ = "tkws-demo-ayrim-v1"          # Hafta 6 ile aynı: eski val -> dev, eski train -> train
LEMMAS = ("aç", "kapat", "dur", "durdur", "başla", "bekle", "geç", "söyle")
LISANS_CV = "CC0-1.0 (Common Voice Scripted Speech 27.0 tr; yeniden yayımlama ve konuşmacı tanıma yasak)"
LISANS_ISSAI = "MIT (HF veri kartı) / CC BY 4.0 (site); atıf: ISSAI Turkish Speech Corpus"
KENAR = 0.03
MIN_SURE = 0.10
MAX_SURE = 1.00
SESSIZLIK_MIN = 0.50
SESSIZLIK_ICPAY = 0.05
DOSYA_BASI_PAY = 0.15

# Ekibin held-out listesi (tkws_demo/data.py held_out_forms ile birebir aynı tutulmalı).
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

# ---------------------------------------------------------------- biçim kuralları (ünlü uyumu, kaynaştırma y)
VOWELS = "aeıioöuü"
HIGH = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}


def realize(stem, template):
    """(y) kaynaştırma; I dört yollu, A iki yollu uyum (Checkpoint 2 notebook'undaki kuralın aynısı)."""
    out, i = stem, 0
    while i < len(template):
        if template.startswith("(y)", i):
            out += "y" if out[-1] in VOWELS else ""
            i += 3
            continue
        last = next(c for c in reversed(out) if c in VOWELS)
        ch = template[i]
        out += HIGH[last] if ch == "I" else ("a" if last in "aıou" else "e") if ch == "A" else ch
        i += 1
    return out


H1_T = ("(y)In",)
H2_T = ("(y)InIz", "sAnA", "(y)Iver")
NEG_T = ("mA", "mA(y)In", "mA(y)InIz", "mAsAnA")

G1 = {s: s for s in LEMMAS}
H1 = {realize(s, t): s for s in LEMMAS for t in H1_T}
H2 = {realize(s, t): s for s in LEMMAS for t in H2_T}
G2 = {realize(s, t): s for s in LEMMAS for t in NEG_T}
SORU_TABANI = {b: s for s, v in HELD_OUT_KOKLER.items() for b in v[4:]}        # açar, açabilir ...
OLUMSUZ_SORU = {realize(s, "mAz"): s for s in LEMMAS}                          # açmaz, beklemez ...
G4A_ONEK = {"durum": "dur", "başlat": "başla", "başlık": "başla", "açık": "aç", "kaç": "aç", "saç": "aç"}
# Ünlüyle biten köklerde şimdiki zaman kökü daraltır: başlıyor, bekliyor, söylüyor.
DAR = {"başla": "başlı", "bekle": "bekli", "söyle": "söylü"}
G3_ONEK = sorted([(s, s) for s in LEMMAS] + [(d, s) for s, d in DAR.items()], key=lambda x: -len(x[0]))

# Kuralın ekibin listesini birebir ürettiğini denetle (tek sözcüklü H1 ve H2).
for _s, _v in HELD_OUT_KOKLER.items():
    assert [realize(_s, t) for t in H1_T + H2_T] == _v[:4], f"biçim kuralı ekip listesinden ayrılıyor: {_s}"


def held_out_formlar():
    out = []
    for v in HELD_OUT_KOKLER.values():
        out.extend(v[:4])
        for b in v[4:]:
            out.extend(b + " " + q for q in SORU)
    return out


HELD_OUT = held_out_formlar()


def normalize(text):
    return " ".join(re.findall(r"[a-zçğıöşüâîû]+", (text or "").replace("İ", "i").replace("I", "ı").lower()))


def held_out_var(text):
    p = " " + normalize(text) + " "
    return any(" " + f + " " in p for f in HELD_OUT)


def etiketle(w, sonraki=""):
    """Sözcüğün (alt_grup, fiil) etiketini döndürür; ilgisiz sözcükte None (rastgele sözcük adayı)."""
    w = w.translate(str.maketrans("âîû", "aiu"))
    if w in G1:
        return "G1", G1[w]
    if w in H1:
        return "H1", H1[w]
    if w in H2:
        return "H2", H2[w]
    if w in SORU_TABANI and sonraki in SORU:
        return "H2_soru", SORU_TABANI[w]
    if w in OLUMSUZ_SORU and sonraki in SORU:
        return "A", OLUMSUZ_SORU[w]
    if w in G2:
        return "G2", G2[w]
    for onek, s in sorted(G4A_ONEK.items(), key=lambda x: -len(x[0])):
        if w.startswith(onek):
            return "G4a", s
    for onek, s in G3_ONEK:
        if w.startswith(onek):
            return "G3", s
    return None


POZITIF = {"G1", "H1", "H2", "H2_soru"}      # komut sesi taşıyan biçimler (negatif akışa giremez)
HEDEF_RE = re.compile(r"(?:^| )(" + "|".join(sorted({p for p, _ in G3_ONEK} | set(G4A_ONEK), key=len,
                                                       reverse=True)) + ")")


def cumle_etiketleri(text):
    """Metindeki sözcüklerin etiketleri (hizalama okunmadan, sayım ve ön eleme için)."""
    ws = normalize(text).split()
    return [(w, etiketle(w, ws[i + 1] if i + 1 < len(ws) else "")) for i, w in enumerate(ws)]


# ---------------------------------------------------------------- hizalama okuma ve kesim sınırları (Hafta 6)
ARALIK_RE = re.compile(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "(.*)"')


def textgrid_oku(yol):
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


def issai_ayrimi(bolum, grup, issai_dev_pay):
    """ISSAI bölümü -> train/dev/test. Train parçalarının bir kısmı, parça bütünüyle, dev'e alınır."""
    sp = {"Train": "train", "Dev": "dev", "Test": "test"}.get(bolum)
    if sp == "train" and kova("issai-dev:" + grup) < issai_dev_pay:
        return "dev"
    return sp


def train_zorlananlar(cv, held, n):
    """Held-out okuyanlardan en çok kayıtlı n konuşmacı (yalnız kayıt sayısına bakılır; eşitlikte client_id)."""
    say = Counter(c for c, _, _ in cv)
    return set(sorted(held, key=lambda c: (-say[c], c))[:n])


def kes_sinirlari(bas, bit, xmax, araliklar):
    once = max((a2 for a1, a2, w in araliklar if w and a2 <= bas + 1e-6), default=None)
    sonra = min((a1 for a1, a2, w in araliklar if w and a1 >= bit - 1e-6), default=None)
    s = max(0.0, bas - KENAR, once if once is not None else 0.0)
    e = min(xmax, bit + KENAR, sonra if sonra is not None else xmax)
    if e - s > MAX_SURE:
        s, e = bas, min(bit, bas + MAX_SURE)
    bit_once = once is not None and bas - once < KENAR
    bit_sonra = sonra is not None and sonra - bit < KENAR
    bitisik = "iki_yan" if bit_once and bit_sonra else "once" if bit_once else "sonra" if bit_sonra else ""
    return round(s, 3), round(e, 3), bitisik


def sessizlik_al(araliklar, xmax):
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


# ---------------------------------------------------------------- kaynaklar
class Kayit:
    """Bir ses kaydı: kaynak, ayrım, konuşmacı, kimlik, dosya yolu, cümle."""
    __slots__ = ("kaynak", "split", "spk", "grp", "rec", "dosya", "cumle", "tg", "onek")

    def __init__(self, **k):
        for a in self.__slots__:
            setattr(self, a, k.get(a, ""))


def cv_oku(veri):
    cv_kok = next((veri / "ham" / "cv").glob("cv-corpus-27.0-*/tr"))
    with open(cv_kok / "validated.tsv", encoding="utf-8", newline="") as f:
        satirlar = [(r["client_id"], r["path"], r["sentence"])
                    for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]
    return cv_kok, satirlar


def issai_oku(veri):
    metin = {}
    yol = veri / "korpus" / "issai_metinler.tsv"
    if not yol.exists():
        return []
    with open(yol, encoding="utf-8") as f:
        for line in f:
            if "\t" in line:
                k, v = line.rstrip("\n").split("\t", 1)
                metin[k] = v
    out = []
    for tg in sorted((veri / "hizalama" / "issai").glob("parca_*/*/*.TextGrid")):
        bolum = tg.parent.name.split("_")[0]          # Train, Dev, Test
        out.append((tg, tg.stem, bolum, metin.get(tg.stem, ""), tg.parent.parent.name, tg.parent.name))
    return out


def ayrim_yap(cv, test_pay, dev_pay, train_zorla=0):
    held = {c for c, _, s in cv if held_out_var(s)}
    zorla = train_zorlananlar(cv, held, train_zorla)
    ayrim, neden = {}, {}
    for c in sorted({c for c, _, _ in cv}):
        if c in zorla:
            ayrim[c], neden[c] = "train", "held-out okudu, en çok kayıtlılardan: train (held-out cümleleri atılır)"
            continue
        if c in held:
            ayrim[c], neden[c] = "test", "held-out biçim okudu"
            continue
        k = kova(c)
        ayrim[c] = "test" if k < test_pay else "dev" if k < test_pay + dev_pay else "train"
        neden[c] = "SHA-256 kovası"
    return ayrim, neden, held, zorla


# ---------------------------------------------------------------- senaryo tablosu (yalnız metinden sayım)
def senaryolar(cv, issai, cikti, train_zorla=0, issai_dev_pay=0.0):
    """Farklı paylarda fiil başına çıplak kök (G1) ve held-out sayıları; hizalama okunmaz, yaklaşık sayımdır.

    Kurallar bölmeyle aynıdır: held-out okuyanlar test; en çok kayıtlı `train_zorla` tanesi train ve held-out
    cümleleri atılır; ISSAI Train parçalarının `issai_dev_pay` kadarı dev'e alınır."""
    held = {c for c, _, s in cv if held_out_var(s)}
    zorla = train_zorlananlar(cv, held, train_zorla)
    per_spk = defaultdict(Counter)            # client_id -> Counter((alt_grup, fiil))
    for c, _, s in cv:
        if c in zorla and held_out_var(s):    # bölmede de atılan cümleler
            continue
        for _, e in cumle_etiketleri(s):
            if e:
                per_spk[c][e] += 1
    issai_g1 = Counter()
    for _, _, bolum, s, parca, klasor in issai:
        if bolum in ("Train", "Dev") and held_out_var(s):
            continue
        sp = issai_ayrimi(bolum, f"issai_{bolum}_{parca}_{klasor}", issai_dev_pay)
        for _, e in cumle_etiketleri(s):
            if e and e[0] == "G1":
                issai_g1[(sp, e[1])] += 1
    satirlar = []
    for tp, dp in [(0.15, 0.15), (0.10, 0.20), (0.10, 0.25), (0.05, 0.25), (0.0, 0.30)]:
        ayr = {c: ("train" if c in zorla else "test" if c in held else "test" if kova(c) < tp
                   else "dev" if kova(c) < tp + dp else "train") for c in per_spk}
        for s in LEMMAS:
            row = {"test_pay": tp, "dev_pay": dp, "train_zorla": train_zorla, "issai_dev_pay": issai_dev_pay,
                   "fiil": s}
            for sp in ("train", "dev", "test"):
                say = {c: per_spk[c][("G1", s)] for c in per_spk if ayr[c] == sp and per_spk[c][("G1", s)]}
                n = sum(say.values())
                row[f"cv_g1_{sp}"] = n
                row[f"cv_g1_{sp}_konusmaci"] = len(say)
                row[f"cv_g1_{sp}_en_buyuk_pay"] = round(max(say.values()) / n, 3) if n else ""
            row["issai_g1_train"] = issai_g1[("train", s)]
            row["issai_g1_dev"] = issai_g1[("dev", s)]
            row["issai_g1_test"] = issai_g1[("test", s)]
            for fam in ("H1", "H2", "H2_soru"):
                say = {c: per_spk[c][(fam, s)] for c in per_spk if ayr[c] == "test" and per_spk[c][(fam, s)]}
                row[f"cv_{fam}_test"] = sum(say.values())
                row[f"cv_{fam}_test_konusmaci"] = len(say)
            satirlar.append(row)
    with open(cikti / "senaryolar_s1.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)
    return satirlar


# ---------------------------------------------------------------- ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("veri", type=Path)
    ap.add_argument("cikti", type=Path)
    ap.add_argument("--test-pay", type=float, default=0.10)
    ap.add_argument("--dev-pay", type=float, default=0.20)
    ap.add_argument("--tohum", type=int, default=2026)
    ap.add_argument("--yalniz-senaryo", action="store_true")
    ap.add_argument("--issai-yok", action="store_true")
    # Kotalar: G1, H1, H2, G2 hep tam alınır; G3 ve G4a fiil başına, rastgele ve sessizlik ayrım başına.
    ap.add_argument("--g3-kota", default="train:800,dev:200,test:300")
    ap.add_argument("--g4a-kota", default="train:800,dev:200,test:300")
    ap.add_argument("--rastgele", default="train:6000,dev:1500,test:2000")
    ap.add_argument("--sessizlik", default="train:2400,dev:500,test:600")
    ap.add_argument("--issai-oran", type=float, default=0.35, help="rastgele ve sessizlikte ISSAI payı")
    ap.add_argument("--train-zorla", type=int, default=2,
                    help="held-out okuyanlardan en çok kayıtlı bu kadar konuşmacı train'e (held-out cümleleri atılır)")
    ap.add_argument("--issai-dev-pay", type=float, default=0.25,
                    help="ISSAI Train parçalarının dev'e alınan payı (parça bütünüyle, sabit tuzlu kovayla)")
    ap.add_argument("--akis-saat", default="dev:4.1,test:5,test_issai:1",
                    help="negatif akış hedef süresi (saat): CV dev, CV test, ISSAI test. dev en az 4 saat olmalı: "
                         "F*=2 FA/saat'te fiil başına 1 dev olayı (2/8 x 4); 0,1 saat pay MP3 çözme uzunluk farkları için")
    ap.add_argument("--akis-konusmaci-sinir", type=int, default=60,
                    help="akışta konuşmacı başına en çok kayıt (60: gerçek veride dev 4 saate, test 5 saate ulaşır; "
                         "en büyük konuşmacının süre payı %%2,2)")
    a = ap.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(a.tohum)

    def kota(metin):
        return {k: float(v) for k, v in (x.split(":") for x in metin.split(","))}

    g3_kota, g4a_kota = kota(a.g3_kota), kota(a.g4a_kota)
    rastgele_kota, sessizlik_kota, akis_saat = kota(a.rastgele), kota(a.sessizlik), kota(a.akis_saat)

    cv_kok, cv = cv_oku(a.veri)
    issai = [] if a.issai_yok else issai_oku(a.veri)
    senaryo = senaryolar(cv, issai, a.cikti, a.train_zorla, a.issai_dev_pay)
    if a.yalniz_senaryo:
        print(f"senaryolar_s1.csv yazıldı ({len(senaryo)} satır)")
        return

    ayrim, neden, held, zorla = ayrim_yap(cv, a.test_pay, a.dev_pay, a.train_zorla)
    with open(a.cikti / "konusmaci_ayrimi_s1.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["client_id", "ayrim", "neden"])
        for c in sorted(ayrim):
            w.writerow([c, ayrim[c], neden[c]])

    hiz_cv = a.veri / "hizalama" / "cv"
    kayitlar = []          # bütün kullanılabilir kayıtlar
    reddedilen = Counter()
    for c, p, s in cv:
        sp = ayrim[c]
        if sp != "test" and held_out_var(s):          # yalnız train'e zorlanan held-out okuyanlarda olur
            reddedilen["held_out_cumle_train_dev"] += 1
            continue
        kayitlar.append(Kayit(kaynak="common_voice", split=sp, spk=c, grp="", rec="cv:" + Path(p).stem,
                              dosya=f"cv/clips/{p}", cumle=s, tg=hiz_cv / c[:16] / (Path(p).stem + ".TextGrid"),
                              onek="cv"))
    for tg, stem, bolum, s, parca, klasor in issai:
        sp = issai_ayrimi(bolum, f"issai_{bolum}_{parca}_{klasor}", a.issai_dev_pay)
        if not sp or not s:
            continue
        if sp != "test" and held_out_var(s):
            reddedilen["held_out_cumle_issai_train_dev"] += 1
            continue
        kayitlar.append(Kayit(kaynak="issai", split=sp, spk="", grp=f"issai_{bolum}_{parca}_{klasor}",
                              rec=f"issai:{bolum}/{stem}", dosya=f"issai/{bolum}/{stem}.wav", cumle=s, tg=tg,
                              onek="is"))

    # ---------- komutla ilgili sözcük içeren kayıtlar: bütün belirteçler ----------
    adaylar = defaultdict(list)            # (split, alt_grup, fiil) -> [satır]
    pozitif_akis = []
    for k in kayitlar:
        etk = cumle_etiketleri(k.cumle)
        if not any(e for _, e in etk):
            continue
        ar, xmax = textgrid_oku(k.tg)
        if ar is None:
            reddedilen["hizalama_yok"] += 1
            continue
        sozler = [x for x in ar if x[2]]
        hedefler = []
        for i, (b, e, w) in enumerate(sozler):
            sonraki = sozler[i + 1][2] if i + 1 < len(sozler) else ""
            et = etiketle(w, sonraki)
            if not et or et[0] == "A":
                continue
            grup, fiil = et
            if grup in ("H1", "H2", "H2_soru") and k.split != "test":
                reddedilen["held_out_train_dev_belirtec"] += 1    # olmamalı (cümle düzeyinde elendi)
                continue
            bas, bit = b, e
            if grup == "H2_soru":                     # iki sözcük: soru ekiyle birlikte
                bit = sozler[i + 1][1]
            if bit - bas < MIN_SURE:
                reddedilen["K3_0.10s_alti"] += 1
                continue
            if bit - bas > MAX_SURE:
                reddedilen[f"1s_ustu_{grup}"] += 1
                continue
            cs, ce, bt = kes_sinirlari(bas, bit, xmax, ar)
            etiket = fiil if grup in POZITIF else "diğer"
            satir = dict(clip_id=f"{k.onek}_{k.rec.split(':')[1].replace('/', '_')}_{i:02d}", source_file=k.dosya,
                         start=cs, end=ce, label=etiket, split=k.split, source=k.kaynak, speaker_id=k.spk,
                         group_id=k.grp, recording_id=k.rec, transcript=k.cumle,
                         form=w if grup != "H2_soru" else f"{w} {sonraki}",
                         license=LISANS_CV if k.kaynak == "common_voice" else LISANS_ISSAI, alt_grup=grup,
                         lemma=fiil, kelime_bas=bas, kelime_bit=bit, sure=round(ce - cs, 3), bitisik=bt)
            adaylar[(k.split, grup, fiil)].append(satir)
            if grup in POZITIF:
                hedefler.append([round(bas, 3), round(bit, 3), satir["form"], grup, fiil])
        if hedefler and k.split in ("dev", "test"):
            pozitif_akis.append(dict(akis_id=f"P_{k.onek}_{k.rec.split(':')[1].replace('/', '_')}",
                                     split=k.split if k.kaynak == "common_voice" else f"{k.split}_issai",
                                     tur="pozitif", source=k.kaynak, speaker_id=k.spk, group_id=k.grp,
                                     recording_id=k.rec, source_file=k.dosya, sure=round(xmax, 3),
                                     transcript=k.cumle, hedefler=json.dumps(hedefler, ensure_ascii=False)))

    # ---------- kotalar ----------
    secilen = []
    for (sp, grup, fiil), satirlar in sorted(adaylar.items()):
        rnd.shuffle(satirlar)
        if grup == "G3":
            satirlar = satirlar[:int(g3_kota.get(sp, 1e9))]
        elif grup == "G4a":
            satirlar = satirlar[:int(g4a_kota.get(sp, 1e9))]
        secilen.extend(satirlar)

    # ---------- rastgele sözcükler ve sessizlik (komut kökü geçmeyen kayıtlardan) ----------
    ilgisiz = defaultdict(list)
    for k in kayitlar:
        if not HEDEF_RE.search(normalize(k.cumle)):
            ilgisiz[(k.split, k.kaynak)].append(k)
    for sp in ("train", "dev", "test"):
        for kaynak, oran in (("common_voice", 1 - a.issai_oran), ("issai", a.issai_oran)):
            havuz = ilgisiz[(sp, kaynak)][:]
            rnd.shuffle(havuz)
            say = Counter()
            n_soz = int(rastgele_kota.get(sp, 0) * oran)
            n_ses = int(sessizlik_kota.get(sp, 0) * oran)
            alinan_soz = alinan_ses = 0
            for k in havuz:
                if alinan_soz >= n_soz and alinan_ses >= n_ses:
                    break
                if kaynak == "common_voice":
                    if say[k.spk] >= 3:        # az sayıda çok konuşan kişi havuzu doldurmasın
                        continue
                    say[k.spk] += 1
                ar, xmax = textgrid_oku(k.tg)
                if ar is None:
                    continue
                kid = k.rec.split(":")[1].replace("/", "_")
                lis = LISANS_CV if kaynak == "common_voice" else LISANS_ISSAI
                if alinan_soz < n_soz:
                    uygun = [(i, x) for i, x in enumerate(ar) if x[2] and 0.25 <= x[1] - x[0] <= MAX_SURE]
                    if uygun:
                        i, (b, e, w) = rnd.choice(uygun)
                        cs, ce, bt = kes_sinirlari(b, e, xmax, ar)
                        secilen.append(dict(clip_id=f"{k.onek}_{kid}_r{i:02d}", source_file=k.dosya, start=cs, end=ce,
                                            label="diğer", split=sp, source=kaynak, speaker_id=k.spk,
                                            group_id=k.grp, recording_id=k.rec, transcript=k.cumle, form=w,
                                            license=lis, alt_grup="rastgele", lemma="", kelime_bas=b,
                                            kelime_bit=e, sure=round(ce - cs, 3), bitisik=bt))
                        alinan_soz += 1
                if alinan_ses < n_ses:
                    ss = sessizlik_al(ar, xmax)
                    if ss:
                        secilen.append(dict(clip_id=f"{k.onek}_{kid}_s", source_file=k.dosya, start=ss[0], end=ss[1],
                                            label="sessizlik", split=sp, source=kaynak, speaker_id=k.spk,
                                            group_id=k.grp, recording_id=k.rec, transcript=k.cumle, form="",
                                            license=lis, alt_grup="sessizlik", lemma="", kelime_bas="",
                                            kelime_bit="", sure=round(ss[1] - ss[0], 3), bitisik=""))
                        alinan_ses += 1

    # ---------- negatif akışlar: hiçbir G1/H biçimi (ve A grubu) içermeyen bütün kayıtlar ----------
    # G2, G3 ve G4a içeren cümleler doğal sıklıklarıyla kalır (öneri E3: "G2-G4 forms kept").
    negatif_akis = []
    akis_hedef = {}
    for akis_split, kaynak, sp in (("dev", "common_voice", "dev"), ("test", "common_voice", "test"),
                                   ("test_issai", "issai", "test")):
        hedef_s = akis_saat.get(akis_split, 0) * 3600
        if hedef_s <= 0:
            continue
        akis_hedef[akis_split] = {"hedef_saat": round(hedef_s / 3600, 3)}
        havuz = [k for k in kayitlar if k.split == sp and k.kaynak == kaynak]
        rnd.shuffle(havuz)
        say, toplam = Counter(), 0.0
        for k in havuz:
            if toplam >= hedef_s:
                break
            etk = cumle_etiketleri(k.cumle)
            if any(e and (e[0] in POZITIF or e[0] == "A") for _, e in etk):
                continue
            if kaynak == "common_voice" and say[k.spk] >= a.akis_konusmaci_sinir:
                continue
            ar, xmax = textgrid_oku(k.tg)
            if ar is None:
                continue
            sozler = [x for x in ar if x[2]]
            # hizalamadaki sözcüklerle de denetle (metin normalleştirmesi kaçırmış olabilir)
            if any((etiketle(w, sozler[i + 1][2] if i + 1 < len(sozler) else "") or ("",))[0] in POZITIF | {"A"}
                   for i, (_, _, w) in enumerate(sozler)):
                continue
            zor = []
            for i, (b, e, w) in enumerate(sozler):
                et = etiketle(w, sozler[i + 1][2] if i + 1 < len(sozler) else "")
                if et:
                    zor.append([round(b, 3), round(e, 3), w, et[0], et[1]])
            say[k.spk] += 1
            toplam += xmax
            negatif_akis.append(dict(akis_id=f"N_{k.onek}_{k.rec.split(':')[1].replace('/', '_')}", split=akis_split,
                                     tur="negatif", source=kaynak, speaker_id=k.spk, group_id=k.grp,
                                     recording_id=k.rec, source_file=k.dosya, sure=round(xmax, 3),
                                     transcript=k.cumle, hedefler=json.dumps(zor, ensure_ascii=False)))
        akis_hedef[akis_split]["ulasilan_saat"] = round(toplam / 3600, 3)
        if toplam < hedef_s * 0.999:
            cozum = "--akis-konusmaci-sinir'i artır ya da " if kaynak == "common_voice" else "havuz yetmedi; "
            print(f"UYARI: {akis_split} negatif akışı {toplam / 3600:.2f} saatte kaldı (hedef {hedef_s / 3600:g}); "
                  f"{cozum}--akis-saat'i düşür", file=sys.stderr)

    # ---------- sızıntı kontrolü ----------
    hatalar = []
    ids = Counter(r["clip_id"] for r in secilen)
    hatalar += [f"yinelenen clip_id {k}" for k, v in ids.items() if v > 1]
    test_spk = {c for c, s in ayrim.items() if s == "test"}
    test_rec = {k.rec for k in kayitlar if k.split == "test"}
    for r in secilen:
        if r["split"] in ("train", "dev"):
            if held_out_var(r["transcript"]) or r["alt_grup"] in ("H1", "H2", "H2_soru"):
                hatalar.append(f"{r['clip_id']}: held-out biçim train/dev'de")
            if r["speaker_id"] in test_spk or r["recording_id"] in test_rec:
                hatalar.append(f"{r['clip_id']}: test konuşmacısı ya da kaydı train/dev'de")
        if r["source"] == "common_voice" and ayrim.get(r["speaker_id"]) != r["split"]:
            hatalar.append(f"{r['clip_id']}: konuşmacı ayrımı tutmuyor")
        if r["alt_grup"] == "G1" and normalize(r["form"]) != r["label"]:
            hatalar.append(f"{r['clip_id']}: pozitif çıplak kök değil")
        if r["label"] not in LEMMAS + ("diğer", "sessizlik"):
            hatalar.append(f"{r['clip_id']}: bilinmeyen etiket {r['label']}")
    for anahtar in ("speaker_id", "group_id", "recording_id"):
        yer = defaultdict(set)
        for r in secilen + pozitif_akis + negatif_akis:
            if r[anahtar]:
                yer[r[anahtar]].add(r["split"].replace("_issai", ""))
        hatalar += [f"{anahtar} {k[:12]} birden çok ayrımda" for k, v in yer.items() if len(v) > 1]
    akis_ids = Counter(r["akis_id"] for r in pozitif_akis + negatif_akis)
    hatalar += [f"yinelenen akis_id {k}" for k, v in akis_ids.items() if v > 1]

    # ---------- yaz ----------
    alanlar = ["clip_id", "source_file", "start", "end", "label", "split", "source", "speaker_id", "group_id",
               "recording_id", "transcript", "form", "license", "alt_grup", "lemma", "kelime_bas", "kelime_bit",
               "sure", "bitisik"]
    sira = {"train": 0, "dev": 1, "test": 2}
    etiket_sira = {s: i for i, s in enumerate(LEMMAS + ("diğer", "sessizlik"))}
    secilen.sort(key=lambda r: (sira[r["split"]], etiket_sira[r["label"]], r["alt_grup"], r["clip_id"]))
    with open(a.cikti / "klip_listesi_s1.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(secilen)
    akis_alan = ["akis_id", "split", "tur", "source", "speaker_id", "group_id", "recording_id", "source_file", "sure",
                 "transcript", "hedefler"]
    with open(a.cikti / "akis_listesi_s1.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=akis_alan)
        w.writeheader()
        w.writerows(sorted(pozitif_akis + negatif_akis, key=lambda r: (r["split"], r["tur"], r["akis_id"])))

    kayit = {
        "complete": not hatalar,
        "provided_by": "Adım 1 held-out bölmesi (s1_bolme.py); test kümesi bir kez açılır",
        "split_rule": (f"CV: held-out biçim okuyan konuşmacılar test; bunlardan en çok kayıtlı {a.train_zorla} tanesi "
                       f"train (held-out cümleleri atıldı); kalanlar SHA-256('{TUZ}:'+client_id) ile "
                       f"%{a.test_pay * 100:.0f} test, %{a.dev_pay * 100:.0f} dev, "
                       f"%{(1 - a.test_pay - a.dev_pay) * 100:.0f} train. ISSAI: Train->train (parçaların "
                       f"%{a.issai_dev_pay * 100:.0f}'i parça bütünüyle dev), Dev->dev, Test->test. Held-out biçim "
                       f"içeren hiçbir cümle train ya da dev'de kullanılmaz; Adım 2 ön eğitimi de bu kurala uyar."),
        "test_speaker_ids": sorted(test_spk),
        "dev_speaker_ids": sorted(c for c, s in ayrim.items() if s == "dev"),
        "test_recording_ids": sorted(r for r in test_rec if r.startswith("issai:")),
        "issai_dev_groups": sorted({k.grp for k in kayitlar if k.kaynak == "issai" and k.split == "dev"}),
        "lemmas": list(LEMMAS),
        "held_out_forms": HELD_OUT,
        "test_pay": a.test_pay, "dev_pay": a.dev_pay, "train_zorla": a.train_zorla,
        "issai_dev_pay": a.issai_dev_pay, "tuz": TUZ,
    }
    (a.cikti / "split_registry_s1.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- özet ----------
    sayim = defaultdict(Counter)
    konusmaci = defaultdict(Counter)
    for r in secilen:
        anahtar = f"{r['split']}/{r['alt_grup']}/{r['lemma'] or '-'}"
        sayim[anahtar][r["source"]] += 1
        if r["speaker_id"]:
            konusmaci[anahtar][r["speaker_id"]] += 1
    baskinlik = {}
    for anahtar, c in konusmaci.items():
        if anahtar.split("/")[1] in ("G1", "H1", "H2", "H2_soru", "G2"):
            n = sum(c.values())
            baskinlik[anahtar] = {"klip": n, "konusmaci": len(c), "en_buyuk_pay": round(max(c.values()) / n, 3)}
    akis_ozet = defaultdict(lambda: {"kayit": 0, "saat": 0.0, "konusmaci": set()})
    for r in pozitif_akis + negatif_akis:
        d = akis_ozet[f"{r['split']}/{r['tur']}"]
        d["kayit"] += 1
        d["saat"] += float(r["sure"]) / 3600
        if r["speaker_id"]:
            d["konusmaci"].add(r["speaker_id"])
    ozet = {
        "satir": len(secilen),
        "sayim": {k: dict(v) for k, v in sorted(sayim.items())},
        "konusmaci_baskinligi": dict(sorted(baskinlik.items())),
        "akislar": {k: {"kayit": v["kayit"], "saat": round(v["saat"], 3), "konusmaci": len(v["konusmaci"])}
                    for k, v in sorted(akis_ozet.items())},
        "cv_ayrim": dict(Counter(ayrim.values())),
        "cv_held_out_okuyan_konusmaci": len(held),
        "train_zorlanan": {"konusmaci": len(zorla),
                           "kayit": sorted((sum(1 for c, _, _ in cv if c == z) for z in zorla), reverse=True),
                           "atilan_held_out_cumle": reddedilen.get("held_out_cumle_train_dev", 0)},
        "issai_dev_parca": len({k.grp for k in kayitlar if k.kaynak == "issai" and k.split == "dev"
                                and k.grp.startswith("issai_Train_")}),
        "akis_hedef": akis_hedef,
        "reddedilen": dict(reddedilen),
        "sizinti_hatalari": hatalar[:50],
        "sizinti_hata_sayisi": len(hatalar),
        "parametreler": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items() if k != "veri"},
        "tuz": TUZ, "kenar_s": KENAR,
    }
    (a.cikti / "ozet_s1.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: ozet[k] for k in ("satir", "akislar", "cv_ayrim", "cv_held_out_okuyan_konusmaci",
                                            "reddedilen", "sizinti_hata_sayisi")}, ensure_ascii=False, indent=1))
    sys.exit(1 if hatalar else 0)


if __name__ == "__main__":
    main()
