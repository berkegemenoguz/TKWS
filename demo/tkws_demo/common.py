"""Configuration and portable artifact helpers."""
import csv
import hashlib
import json
from pathlib import Path

LABELS = ("dur", "söyle", "bekle", "diğer", "sessizlik")
COMMANDS = LABELS[:3]


def load_config(path="config/demo.json"):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if tuple(cfg["labels"]) != LABELS:
        raise ValueError("Class order must match the B-sheet labels.")
    f = cfg["frontend"]
    if f["sample_rate"] != 16000 or f["duration_s"] != 1.0:
        raise ValueError("The PC-demo input contract is 16 kHz and one second.")
    if f["fft_length"] < round(f["sample_rate"] * f["window_ms"] / 1000):
        raise ValueError("FFT length is shorter than the analysis window.")
    return cfg


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def config_digest(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
