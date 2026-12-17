import sys, json
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / 'inference')]
from figstyle import *
import numpy as np, pandas as pd

pl = pd.read_csv(RESULTS / 'per_lemma.csv')
pl = pl[pl.family == 'seen (bare stem)'].set_index('lemma')
order = ['aç', 'dur', 'geç', 'kapat', 'başla', 'bekle', 'söyle', 'durdur']
letters = {l: len(l) for l in order}
fr = json.load(open(RECORDS / 'dondurma_kaydi.json', encoding='utf-8'))
thr = np.array([fr['runs'][r]['thresholds']['2 FA/h'] for r in fr['runs'] if r.startswith('E1')])   # (10, 8) log P
P = np.exp(thr)
d = np.load(RESULTS / 'per_token_decisions.npz')
grp = d['group']
ops = list(d['operating_points']); OP = ops.index('2 FA/h')
groups = [('G2', 'negation (G2)'), ('G3', 'same verb (G3)'), ('G4a', 'sound-alike (G4a)'),
          ('rastgele', 'random word'), ('sessizlik', 'silence')]
rates = {}
for k in ('B0', 'E2', 'E1'):
    dec = np.stack([d[r][OP] for r in sorted(d.files) if r.startswith(k + '_')])
    rates[k] = [1000 * (dec[:, grp == g] >= 0).mean() for g, _ in groups]
print({k: [round(v, 2) for v in r] for k, r in rates.items()})
print('n per group', [(g, int((grp == g).sum())) for g, _ in groups])

fig = plt.figure(figsize=(W, 2.6))
a = fig.add_axes([0.065, 0.24, 0.345, 0.6])
b = fig.add_axes([0.478, 0.24, 0.155, 0.6])
c = fig.add_axes([0.795, 0.24, 0.165, 0.6])
x = np.arange(len(order))
w = 0.27
for j, k in enumerate(('B0', 'E2', 'E1')):
    a.bar(x + (j - 1) * w, [pl.loc[l, k] * 100 for l in order], w, color=C[k], label=k, zorder=3)
a.set_xticks(x, [f'{l}\n({pl.loc[l, "tokens"]})' for l in order], fontsize=6.9)
a.set_ylabel('recall of bare stems (%)')
a.set_ylim(0, 50)
a.grid(axis='x', visible=False)
a.set_title('(a) Seen bare stems by verb, test', loc='left', fontsize=8.4)
a.legend(loc='upper left', fontsize=7, ncol=3, handlelength=1.0, columnspacing=0.8)
a.annotate('', xy=(2.45, -11.8), xytext=(-0.45, -11.8), xycoords='data', annotation_clip=False,
           arrowprops=dict(arrowstyle='-', color='#999999', lw=0.8))
a.text(1.0, -14.5, 'short stems (2–3 letters)', ha='center', va='top', fontsize=6.6, color=MUTED, clip_on=False)
a.annotate('', xy=(7.45, -11.8), xytext=(2.55, -11.8), xycoords='data', annotation_clip=False,
           arrowprops=dict(arrowstyle='-', color='#999999', lw=0.8))
a.text(5.0, -14.5, 'long stems (5–6 letters)', ha='center', va='top', fontsize=6.6, color=MUTED, clip_on=False)

idx = [list(fr['protocol']['lemmas']).index(l) for l in order]
med = np.median(P[:, idx], 0)
lo, hi = P[:, idx].min(0), P[:, idx].max(0)
b.vlines(x, lo, hi, color=C['E1'], lw=2.2, alpha=0.45, zorder=2)
b.plot(x, med, 'o', color=C['E1'], ms=5, mec='white', mew=0.8, zorder=3)
b.set_xticks(x, order, fontsize=7.2, rotation=0)
b.tick_params(axis='x', labelsize=6.9)
b.set_ylim(0, 1)
b.set_ylabel('probability needed to fire')
b.set_title('(b) E1 thresholds (dev)', loc='left', fontsize=8.4)
b.grid(axis='x', visible=False)
b.text(0.98, 0.99, 'dot: median of\n10 seeds; bar:\nlowest–highest', transform=b.transAxes, ha='right', va='top',
       fontsize=6.3, color=MUTED, linespacing=1.1)
for lab in b.get_xticklabels():
    lab.set_rotation(55); lab.set_ha('right'); lab.set_rotation_mode('anchor')

y = np.arange(len(groups))[::-1]
h = 0.26
for j, k in enumerate(('B0', 'E2', 'E1')):
    c.barh(y + (1 - j) * h, rates[k], h, color=C[k], zorder=3)
c.set_yticks(y, [g for _, g in groups], fontsize=7.0)
c.set_xlabel('false accepts per 1,000 clips', labelpad=1)
c.set_xlim(0, 12)
c.grid(axis='y', visible=False)

fig.text(0.672, 0.853, '(c) Negatives that fire (test)', fontsize=8.4, fontweight='bold', va='bottom')
save(fig, 'fig7_errors')
