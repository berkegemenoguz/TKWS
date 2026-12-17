import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / 'inference')]
from figstyle import *
import numpy as np, pandas as pd

H = {k: pd.read_csv(LOGS / 'history' / f'{k}.csv') for k in ('B0_seed43', 'E2_seed44', 'E1_seed47')}
best = {'B0_seed43': 31, 'E2_seed44': 30, 'E1_seed47': 43}
sel = {'B0': [0.751, 0.762, 0.724, 0.737, 0.697, 0.753, 0.732, 0.679, 0.712, 0.718],
       'E2': [0.692, 0.758, 0.765, 0.724, 0.733],
       'E1': [0.845, 0.862, 0.722, 0.719, 0.855, 0.870, 0.856, 0.718, 0.732, 0.715]}
seeds = {'B0': list(range(42, 52)), 'E2': list(range(42, 47)), 'E1': list(range(42, 52))}
for k, h in H.items():
    assert abs(h.selection_score.max() - {'B0_seed43': .762, 'E2_seed44': .765, 'E1_seed47': .870}[k]) < 6e-4, k
    assert int(h.selection_score.idxmax()) + 1 == best[k], (k, h.selection_score.idxmax())

fig = plt.figure(figsize=(W, 2.05))
gs = fig.add_gridspec(1, 4, left=0.062, right=0.99, top=0.86, bottom=0.2, wspace=0.42, width_ratios=[1, 1, 1, 1.45])
titles = {'B0_seed43': '(a) B0, seed 43', 'E2_seed44': '(b) E2, seed 44', 'E1_seed47': '(c) E1, seed 47 (CTC)'}
for j, k in enumerate(('B0_seed43', 'E2_seed44', 'E1_seed47')):
    ax = fig.add_subplot(gs[0, j])
    h = H[k]; kind = k[:2]
    ax.plot(h.epoch, h.train_loss, color=C[kind], ls='--', lw=1.2, label='train')
    ax.plot(h.epoch, h.dev_loss, color=C[kind], lw=1.5, label='dev')
    ax.axvline(best[k], color='#555555', lw=0.8, ls=':')
    ax.set_title(titles[k], loc='left', fontsize=8.2)
    ax.set_xlabel('epoch', labelpad=1)
    if j == 0:
        ax.set_ylabel('loss')
    ax.set_xlim(0, len(h) + 1)
    lo, hi = ax.get_ylim()
    ax.text(best[k] - 0.8, hi - 0.02 * (hi - lo), f'kept\nepoch {best[k]}', ha='right', va='top', fontsize=6.6,
            color=MUTED, linespacing=1.05)
    if kind == 'E1':
        ax.legend(['train', 'dev'], loc='center right', bbox_to_anchor=(1.0, 0.33), fontsize=7, handlelength=1.8)
ax2 = fig.add_subplot(gs[0, 3])
rng = np.random.default_rng(3)
for r, kind in enumerate(('B0', 'E2', 'E1')):
    v = np.array(sel[kind]); s = np.array(seeds[kind])
    yy = r + rng.uniform(-0.17, 0.17, len(v))
    chosen = s == {'B0': 43, 'E2': 44, 'E1': 47}[kind]
    ax2.scatter(v[~chosen], yy[~chosen], s=20, color=C[kind], edgecolor='white', lw=0.6, zorder=3)
    ax2.scatter(v[chosen], yy[chosen], s=40, color=C[kind], edgecolor='#191919', lw=0.9, zorder=4)
    ax2.plot([v.mean(), v.mean()], [r - 0.3, r + 0.3], color='#333333', lw=1.0)
ax2.set_yticks([0, 1, 2], ['B0 (10)', 'E2 (5)', 'E1 (10)'], fontsize=7.6)
ax2.set_ylim(-0.55, 2.95)
ax2.set_xlim(0.66, 0.89)
ax2.set_xlabel('dev selection score at kept epoch', labelpad=1)
ax2.set_title('(d) All 25 runs, kept epochs', loc='left', fontsize=8.2)
ax2.grid(axis='y', visible=False)
ax2.text(0.795, 2.62, 'two groups of five', fontsize=6.6, color=MUTED, ha='center', va='center', style='italic')
save(fig, 'fig5_learning')
