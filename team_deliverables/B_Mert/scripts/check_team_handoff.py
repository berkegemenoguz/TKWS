#!/usr/bin/env python3
"""Verify the received A/C data before the existing B preparation commands."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tkws_demo.handoff import audit_received

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a-root', type=Path, required=True)
    p.add_argument('--c-root', type=Path, required=True)
    p.add_argument('--cv-root', type=Path)
    p.add_argument('--out', type=Path, default=Path('results'))
    a = p.parse_args()
    result = audit_received(a.a_root, a.c_root, a.out, a.cv_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result['C']['technical_violations']:
        raise SystemExit(1)
