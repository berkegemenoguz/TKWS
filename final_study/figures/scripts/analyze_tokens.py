import numpy as np, json, collections
from pathlib import Path
d = np.load(Path(__file__).resolve().parents[2] / 'results' / 'per_token_decisions.npz')
L = ('aç','kapat','dur','durdur','başla','bekle','geç','söyle')
ops = list(d['operating_points']); print(ops)
lem, grp, fam, src, clu = d['lemma'], d['group'], d['family'], d['source'], d['cluster']
print(collections.Counter(grp))
print('sources', collections.Counter(src))
runs = {k: [r for r in d.files if r.startswith(k + '_')] for k in ('B0', 'E2', 'E1')}
OP = ops.index('2 FA/h')
HO = np.isin(grp, ['H1', 'H2', 'H2_soru'])
G1 = grp == 'G1'
for k, rs in runs.items():
    dec = np.stack([d[r][OP] for r in rs])            # (seeds, N)
    hit = (dec == lem[None]).astype(float)
    print(f'{k}: held-out pooled {hit[:, HO].mean():.4f}  H1 {hit[:, grp=="H1"].mean():.4f}  bare {hit[:, G1].mean():.4f}'
          f'  hits total held-out {int(hit[:, HO].sum())} of {HO.sum()*len(rs)}')
# negatives: false accepts by group (clip fires any lemma), mean over seeds
neg_groups = ['G2', 'G3', 'G4a', 'rastgele', 'sessizlik']
print('\nclip false-accept rate by group at 2 FA/h (any lemma fires); n per group:', {g: int((grp == g).sum()) for g in neg_groups})
for k, rs in runs.items():
    dec = np.stack([d[r][OP] for r in rs])
    row = {g: dec[:, grp == g].__ge__(0).mean() for g in neg_groups}
    # G2: same-lemma firing (negation -> its own verb)
    g2 = grp == 'G2'
    same = (dec[:, g2] == lem[g2][None]).mean()
    print(k, ' '.join(f'{g}:{v*100:.2f}%' for g, v in row.items()), f'| G2 fires own verb: {same*100:.2f}%  total FA clips per seed: {(dec[:, ~(HO|G1)]>=0).sum(1).mean():.1f}')
# wrong-lemma firings on positives
print('\npositives firing a WRONG lemma at 2 FA/h (rate):')
for k, rs in runs.items():
    dec = np.stack([d[r][OP] for r in rs])
    for name, m in (('bare', G1), ('held-out', HO)):
        wrong = ((dec[:, m] >= 0) & (dec[:, m] != lem[m][None])).mean()
        print(k, name, f'{wrong*100:.2f}%')
# E1 held-out hits by lemma and group
print('\nheld-out hits (summed over seeds) by lemma/group at 2 FA/h:')
for k, rs in runs.items():
    dec = np.stack([d[r][OP] for r in rs])
    c = collections.Counter()
    for i in np.flatnonzero(HO):
        h = int((dec[:, i] == lem[i]).sum())
        if h: c[(L[lem[i]], grp[i])] += h
    print(k, dict(c))
# lenient operating point: FRR 10%
for opn in ('20 FA/h', 'FRR 10%'):
    o = ops.index(opn)
    print(f'\n{opn}: held-out outcome shares (correct / wrong lemma / nothing)')
    for k, rs in runs.items():
        dec = np.stack([d[r][o] for r in rs])
        m = HO
        corr = (dec[:, m] == lem[m][None]).mean(); wrong = ((dec[:, m] >= 0) & (dec[:, m] != lem[m][None])).mean()
        print(k, f'{corr*100:.1f} / {wrong*100:.1f} / {(1-corr-wrong)*100:.1f}', ' | bare', f'{(dec[:, G1]==lem[G1][None]).mean()*100:.1f}')
