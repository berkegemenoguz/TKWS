"""Adapt A/C manifests without changing their assigned train/validation split."""
import csv
import hashlib
import json
import re
from functools import lru_cache
from collections import Counter
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from .common import LABELS, COMMANDS, digest, write_json

ALIASES = {
    "clip_id": ["clip_id", "klip_id", "klip_kimliği", "id"],
    "source_file": ["source_file", "kaynak_dosya", "path", "file", "audio_path"],
    "start": ["start", "başlangıç", "baslangic", "start_s"],
    "end": ["end", "bitiş", "bitis", "end_s"],
    "label": ["label", "etiket", "class"], "split": ["split", "ayrım", "ayrim", "partition"],
    "speaker_id": ["speaker_id", "konuşmacı", "client_id"],
    "group_id": ["group_id", "split_group"], "source": ["source", "kaynak"],
    "transcript": ["transcript", "sentence", "metin"],
    "form": ["form", "surface_form", "word", "sözcük"],
    "license": ["license", "lisans"], "recording_id": ["recording_id", "recording"],
    "alt_grup": ["alt_grup", "subgroup"],
}
LABEL_MAP = {"other": "diğer", "diger": "diğer", "unknown": "diğer",
             "silence": "sessizlik", "_silence_": "sessizlik"}
SPLIT_MAP = {"training": "train", "eğitim": "train", "egitim": "train",
             "validation": "val", "dev": "val", "doğrulama": "val", "dogrulama": "val"}


def normalize(text):
    return " ".join(re.findall(r"[a-zçğıöşüâîû]+", text.replace("İ", "i").replace("I", "ı").lower()))


@lru_cache(maxsize=1)
def held_out_forms():
    stems = {
        "aç": ["açın", "açınız", "açsana", "açıver", "açar", "açabilir"],
        "kapat": ["kapatın", "kapatınız", "kapatsana", "kapatıver", "kapatır", "kapatabilir"],
        "dur": ["durun", "durunuz", "dursana", "duruver", "durur", "durabilir"],
        "durdur": ["durdurun", "durdurunuz", "durdursana", "durduruver", "durdurur", "durdurabilir"],
        "başla": ["başlayın", "başlayınız", "başlasana", "başlayıver", "başlar", "başlayabilir"],
        "bekle": ["bekleyin", "bekleyiniz", "beklesene", "bekleyiver", "bekler", "bekleyebilir"],
        "geç": ["geçin", "geçiniz", "geçsene", "geçiver", "geçer", "geçebilir"],
        "söyle": ["söyleyin", "söyleyiniz", "söylesene", "söyleyiver", "söyler", "söyleyebilir"],
    }
    forms = []
    for values in stems.values():
        forms.extend(values[:4])
        for base in values[4:]:
            forms.extend(base + " " + question for question in
                         ["mısın", "misin", "musun", "müsün", "mısınız", "misiniz", "musunuz", "müsünüz"])
    return forms


def contains_held_out(text):
    padded = " " + normalize(text) + " "
    return any(" " + form + " " in padded for form in held_out_forms())


def read_manifest(path, metadata=None):
    """Read UTF-8 CSV/TSV; optional metadata joins by source filename."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(8192); stream.seek(0)
        delimiter = "\t" if "\t" in sample.split("\n")[0] else ","
        original = list(csv.DictReader(stream, delimiter=delimiter))
    records = []
    for raw in original:
        row = {key: next((raw[k].strip() for k in names if (raw.get(k) or "").strip()), "")
               for key, names in ALIASES.items()}
        row["label"] = LABEL_MAP.get(row["label"], row["label"])
        row["split"] = SPLIT_MAP.get(row["split"].lower(), row["split"].lower())
        records.append(row)
    if metadata:
        meta_rows = read_manifest(metadata)
        lookup = {}
        for m in meta_rows:
            key = Path(m["source_file"]).name
            if key in lookup and lookup[key] != m:
                raise ValueError(f"Ambiguous metadata filename: {key}")
            lookup[key] = m
        for row in records:
            meta = lookup.get(Path(row["source_file"]).name, {})
            for key in ("speaker_id", "group_id", "transcript", "source", "recording_id", "license"):
                row[key] = row[key] or meta.get(key, "")
    return records


def validate_records(records, registry, stage, require_all_classes=True):
    """Reject known leakage before opening any audio file."""
    if stage not in {"v0", "v1"}:
        raise ValueError("Stage must be v0 or v1.")
    if not records:
        raise ValueError("The manifest is empty; A's real clip list is required.")
    if not registry.get("complete"):
        raise ValueError("A's test-speaker/recording exclusion registry is not complete.")
    test_speakers = set(registry.get("test_speaker_ids", []))
    test_recordings = set(registry.get("test_recording_ids", []))
    excluded_sentences = {normalize(s) for s in registry.get("test_sentences", [])}
    ids, speakers, groups, recordings, sentences = set(), {}, {}, {}, {}
    unknown_speaker_rows = 0
    for row in records:
        cid = row["clip_id"]
        if not cid or cid in ids:
            raise ValueError(f"Missing or duplicate clip_id: {cid}")
        ids.add(cid)
        if row["split"] not in {"train", "val"}:
            raise ValueError(f"{cid}: test/reserved/unknown partitions are never loaded.")
        if row["label"] not in LABELS:
            raise ValueError(f"{cid}: unknown label.")
        if row["source"] not in {"common_voice", "issai", "tts"}:
            raise ValueError(f"{cid}: source must be common_voice, issai or tts.")
        if not row["source_file"] or not row["transcript"] or not row["license"]:
            raise ValueError(f"{cid}: source path, full transcript and license are required.")
        if contains_held_out(row["transcript"]) or contains_held_out(row["form"]):
            raise ValueError(f"{cid}: held-out form in source sentence or selected token.")
        if row["label"] in COMMANDS and normalize(row["form"]) != row["label"]:
            raise ValueError(f"{cid}: positive labels require the exact bare stem.")
        if row["source"] == "tts":
            allowed_other = {"durma", "söyleme", "bekleme", "durum", "durdur", "durdu", "söylüyor", "bekliyor"}
            if normalize(row["transcript"]) != normalize(row["form"]) or (row["label"] == "diğer" and normalize(row["form"]) not in allowed_other) or row["label"] == "sessizlik":
                raise ValueError(f"{cid}: TTS must contain one of C's assigned bare/other words.")
            if stage == "v0" or row["split"] != "train":
                raise ValueError(f"{cid}: TTS is allowed only in v1 training.")
        elif row["source"] == "common_voice" and not row["speaker_id"]:
            raise ValueError(f"{cid}: Common Voice client_id is required.")
        elif row["source"] == "issai" and not row["speaker_id"]:
            unknown_speaker_rows += 1
            if not row["group_id"]:
                raise ValueError(f"{cid}: ISSAI needs A's split group; no speaker ID may be invented.")
        rec = row["recording_id"] or row["source_file"]
        if (row["speaker_id"] and row["speaker_id"] in test_speakers) or rec in test_recordings:
            raise ValueError(f"{cid}: excluded test speaker or recording.")
        sentence = normalize(row["transcript"])
        if sentence in excluded_sentences:
            raise ValueError(f"{cid}: sentence reserved for test.")
        for key, store in [(row["speaker_id"], speakers), (row["group_id"], groups),
                           (rec, recordings), (sentence, sentences)]:
            if key:
                store.setdefault((row["source"], key), set()).add(row["split"])
    for name, store in [("speaker", speakers), ("split group", groups),
                         ("recording", recordings)]:
        if any(len(parts) > 1 for parts in store.values()):
            raise ValueError(f"Train/validation {name} overlap; return the split to A.")
    counts = Counter((r["split"], r["label"]) for r in records)
    if require_all_classes and any(counts[(s, label)] == 0 for s in ("train", "val") for label in LABELS):
        raise ValueError("All five classes must be present in both A-assigned partitions.")
    if stage == "v1":
        tts_counts = Counter(r["label"] for r in records if r["source"] == "tts")
        if any(tts_counts[label] < 200 for label in COMMANDS):
            raise ValueError("C's v1 handoff needs at least 200 TTS clips per command.")
    return {"rows": len(records), "stage": stage,
            "counts": {s: {l: counts[(s, l)] for l in LABELS} for s in ("train", "val")},
            "issai_rows_without_verified_speaker": unknown_speaker_rows,
            "shared_sentence_count": sum(len(parts) > 1 for parts in sentences.values()),
            "known_real_speakers_by_class": {s: {label: len({r["speaker_id"] for r in records if r["source"] != "tts" and r["speaker_id"] and r["split"] == s and r["label"] == label}) for label in LABELS} for s in ("train", "val")},
            "speaker_independence": "not fully verifiable for ISSAI" if unknown_speaker_rows else "verified against supplied identities",
            "registry_scope": "Relies on A supplying a complete exclusion registry; metadata and rules do not replace listening checks."}


def load_segment(row, audio_root):
    path = Path(audio_root) / row["source_file"]
    with sf.SoundFile(path) as f:
        rate = f.samplerate
        start = float(row["start"] or 0)
        end = float(row["end"] or len(f) / rate)
        duration = end - start
        if start < 0 or end > len(f) / rate + 1e-6 or duration <= 0 or duration > 1.0001:
            raise ValueError(f"{row['clip_id']}: invalid or longer-than-one-second segment.")
        if row["label"] != "sessizlik" and duration < .1:
            raise ValueError(f"{row['clip_id']}: alignment shorter than 0.10 seconds.")
        if row["source"] == "tts" and (rate != 16000 or f.channels != 1 or f.subtype != "PCM_16"):
            raise ValueError(f"{row['clip_id']}: C's clips must be 16 kHz mono PCM16 WAV.")
        f.seek(round(start * rate))
        audio = f.read(round(duration * rate), dtype="float32", always_2d=True).mean(axis=1)
    if rate != 16000:
        factor = gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // factor, rate // factor).astype(np.float32)
    if len(audio) > 16000:
        audio = audio[:16000]
    padding = 16000 - len(audio)
    audio = np.pad(audio, (padding // 2, padding - padding // 2))
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) > 1.0001:
        raise ValueError(f"{row['clip_id']}: invalid normalized PCM.")
    return audio.astype(np.float32)


def prepare(manifest, registry_path, audio_root, out, stage, metadata=None, tts_manifest=None):
    records = read_manifest(manifest, metadata)
    if tts_manifest:
        records += read_manifest(tts_manifest)
    registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    audit = validate_records(records, registry, stage)
    arrays, hashes = [], {}
    for row in records:
        audio = load_segment(row, audio_root)
        h = hashlib.sha256(audio.tobytes()).hexdigest()
        previous = hashes.get(h)
        pure_silence = row["label"] == "sessizlik" and np.max(np.abs(audio)) < 1e-8
        if previous and previous != (row["split"], row["label"]) and not pure_silence:
            raise ValueError("Identical audio crosses partitions or has conflicting labels.")
        hashes[h] = (row["split"], row["label"])
        arrays.append(audio)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "audio.npz", pcm=np.stack(arrays),
                        y=np.array([LABELS.index(r["label"]) for r in records]),
                        split=np.array([r["split"] for r in records]))
    audit.update({"manifest_sha256": digest(manifest), "registry_sha256": digest(registry_path),
                  "tts_manifest_sha256": digest(tts_manifest) if tts_manifest else None,
                  "audio_sha256": digest(out / "audio.npz"), "purpose": "real_team_data",
                  "unique_audio_label_pairs": len(hashes),
                  "metadata_sha256": digest(metadata) if metadata else None})
    write_json(out / "records.json", records)
    audit["records_sha256"] = digest(out / "records.json")
    write_json(out / "audit.json", audit)
    return audit
