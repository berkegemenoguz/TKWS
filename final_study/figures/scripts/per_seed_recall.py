"""Per-seed recall of seen (bare) and held-out command tokens at every operating point (input of fig6_results.py).

Usage: python3 per_seed_recall.py [results/per_token_decisions.npz] [results/derived/per_seed_recall.json]
"""
import json
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[2]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else PKG / 'results' / 'per_token_decisions.npz'
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else PKG / 'results' / 'derived' / 'per_seed_recall.json'
d = np.load(src)
ops = [str(o) for o in d['operating_points']]
lem, grp = d['lemma'], d['group']
held = np.isin(grp, ['H1', 'H2', 'H2_soru'])
bare = grp == 'G1'
out = {}
for kind in ('B0', 'E2', 'E1'):
    runs = sorted((r for r in d.files if r.startswith(kind + '_seed')), key=lambda r: int(r.split('seed')[1]))
    out[kind] = {}
    for o, op in enumerate(ops):
        hit = np.stack([d[r][o] for r in runs]) == lem[None]          # (seeds, tokens): the right lemma fired
        out[kind][op] = {'bare': hit[:, bare].mean(1).tolist(), 'held': hit[:, held].mean(1).tolist()}
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(out), encoding='utf-8')
print('wrote', dst)
