import sys, json
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / 'inference')]
from figstyle import *
import numpy as np, pandas as pd

ps = json.load(open(RESULTS / 'derived' / 'per_seed_recall.json', encoding='utf-8'))
det = pd.read_csv(RESULTS / 'det_points.csv')
t10 = {'B0': (0.1546, 0.0038, 0.001, 0.008), 'E2': (0.1880, 0.0064, 0.001, 0.013), 'E1': (0.1383, 0.0089, 0.002, 0.016)}
fig = plt.figure(figsize=(W, 2.95))
axa = fig.add_axes([0.075, 0.155, 0.36, 0.62])
axb = fig.add_axes([0.555, 0.155, 0.43, 0.62])
x = np.arange(3) * 1.0
bw = 0.36
rng = np.random.default_rng(7)
for i, k in enumerate(('B0', 'E2', 'E1')):
    bare, held, lo, hi = t10[k]
    axa.bar(x[i] - bw / 2 - 0.02, bare * 100, bw, color=C[k], zorder=3)
    axa.bar(x[i] + bw / 2 + 0.02, max(held * 100, 0.0), bw, color='white', edgecolor=C[k], hatch='/////', lw=1.0, zorder=3)
    axa.errorbar(x[i] + bw / 2 + 0.02, held * 100, yerr=[[held * 100 - lo * 100], [hi * 100 - held * 100]], fmt='none',
                 ecolor='#191919', elinewidth=0.9, capsize=2.5, zorder=5)
    sb = np.array(ps[k]['2 FA/h']['bare']) * 100
    sh = np.array(ps[k]['2 FA/h']['held']) * 100
    axa.scatter(x[i] - bw / 2 - 0.02 + rng.uniform(-0.09, 0.09, len(sb)), sb, s=7, color='#191919', alpha=0.55, zorder=4,
                lw=0)
    axa.scatter(x[i] + bw / 2 + 0.02 + rng.uniform(-0.09, 0.09, len(sh)), sh, s=7, color='#191919', alpha=0.55, zorder=4,
                lw=0)
    axa.text(x[i] - bw / 2 - 0.02, bare * 100 + 1.0 if bare * 100 < 26 else 26.5, f'{bare * 100:.1f}%', ha='center',
             va='bottom', fontsize=7.4, fontweight='bold')
    axa.text(x[i] + bw / 2 + 0.02, hi * 100 + 0.7, f'{held * 100:.1f}%', ha='center', va='bottom', fontsize=7.4,
             fontweight='bold')
axa.set_xticks(x, ['B0', 'E2', 'E1'], fontsize=8.5)
axa.set_ylim(0, 30)
axa.set_ylabel('recall on test clips (%)')
axa.grid(axis='x', visible=False)
axa.set_title('(a) Recall at the target: 2 false alarms per hour', loc='left', fontsize=8.6, pad=30)
from matplotlib.patches import Patch
axa.legend(handles=[Patch(fc='#8c8c8c', label='seen bare stem (467 tokens)'),
                    Patch(fc='white', ec='#555555', hatch='/////', label='unseen inflection (157 tokens)')],
           loc='lower left', fontsize=7, bbox_to_anchor=(-0.02, 1.0), handlelength=1.6, ncol=1)

order = ['0.5 FA/h', '2 FA/h', '5 FA/h', '10 FA/h', '20 FA/h', 'FRR 10%', 'FRR 5%']
for k in ('B0', 'E2', 'E1'):
    dd = det[det.model == k].set_index('operating point (set on dev)').loc[order]
    fa = dd['test FA/h'].to_numpy()
    axb.plot(fa, dd['seen-form recall'] * 100, '-o', color=C[k], ms=3.6, lw=1.5, label=f'{k} seen')
    axb.plot(fa, dd['held-out recall'] * 100, '--o', color=C[k], ms=3.6, lw=1.3, mfc='white', label=f'{k} unseen')
axb.set_xscale('log')
axb.set_xlim(0.08, 6000)
axb.set_ylim(0, 100)
axb.axvline(2, color='#191919', lw=0.8, ls=':')
axb.text(2.3, 96, 'target\n2 FA/h', fontsize=6.8, va='top', color='#191919')
axb.axvspan(100, 6000, color='#f2f2f2', zorder=0)
axb.text(760, 2.5, 'over 100 FA/h:\nnot usable', ha='center', va='bottom', fontsize=6.6, color=MUTED, linespacing=1.1)
axb.set_xticks([0.1, 1, 10, 100, 1000], ['0.1', '1', '10', '100', '1,000'])
axb.set_xlabel('false alarms per hour on test speech streams (log scale)')
axb.set_ylabel('recall (%)')
axb.set_title('(b) Trading false alarms for recall (test)', loc='left', fontsize=8.6, pad=30)
h, l = axb.get_legend_handles_labels()
axb.legend(h, l, loc='upper left', ncol=2, fontsize=6.8, bbox_to_anchor=(0.0, 0.86), handlelength=2.2, columnspacing=0.9)
save(fig, 'fig6_results')
