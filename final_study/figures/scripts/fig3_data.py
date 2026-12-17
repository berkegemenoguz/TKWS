import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / 'inference')]
from figstyle import *
import numpy as np

nat = np.array([180, 38, 162, 5, 54, 53, 285, 155])
tts = np.array([0, 0, 200, 190, 0, 200, 0, 200])
dev = np.array([43, 8, 32, 6, 14, 13, 66, 30])
tb = np.array([94, 18, 106, 8, 6, 61, 88, 86])
th = np.array([29, 6, 32, 12, 6, 29, 10, 33])
assert nat.sum() == 932 and tts.sum() == 790 and tb.sum() == 467 and th.sum() == 157 and dev.sum() == 212

fig = plt.figure(figsize=(W, 2.85))
axa = fig.add_axes([0.075, 0.135, 0.43, 0.63])
axb = fig.add_axes([0.665, 0.135, 0.32, 0.63])
y = np.arange(8)[::-1] * 1.0
h = 0.36
DARK, TTSC, TESTB, HELD = '#4d4d4d', '#bdbdbd', '#8fa8c8', '#6a4ce2'
axa.barh(y + h / 2, nat, h, color=DARK, label='train: real speech', zorder=3)
axa.barh(y + h / 2, tts, h, left=nat, color=TTSC, hatch='////', edgecolor='white', lw=0, label='train: synthetic (TTS)', zorder=3)
axa.barh(y - h / 2, tb, h, color=TESTB, label='test: seen bare stem', zorder=3)
axa.barh(y - h / 2, th, h, left=tb, color=HELD, label='test: held-out forms', zorder=3)
for yi, a, b in zip(y, nat + tts, tb + th):
    axa.text(a + 6, yi + h / 2, f'{a}', va='center', fontsize=7.2, color='#333333')
for yi, a, b in zip(y, tb, th):
    axa.text(a + b + 6, yi - h / 2, f'{a} + {b}', va='center', fontsize=7.2, color='#333333')
axa.set_yticks(y, LEMMAS, fontsize=8.5)
axa.set_xlim(0, 430)
axa.set_xlabel('word clips')
axa.grid(axis='y', visible=False)
axa.set_title('(a) Command clips per verb', loc='left', pad=27)
axa.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=7.2, handlelength=1.3, columnspacing=1.0, borderaxespad=0.2)

groups = ['same verb, not a command (G3)', 'random other words', 'silence', 'sound-alike words (G4a)',
          'commands: real speech', 'negations (G2)', 'commands: synthetic']
vals = np.array([5517, 5328, 2400, 2220, 932, 888, 790])
assert vals.sum() == 18075
cols = ['#a6a6a6'] * 4 + [DARK, '#a6a6a6', TTSC]
yb = np.arange(len(vals))[::-1]
bars = axb.barh(yb, vals, 0.62, color=cols, zorder=3)
bars[6].set_hatch('////'); bars[6].set_edgecolor('white')
for yi, v in zip(yb, vals):
    axb.text(v + 80, yi, f'{v:,}', va='center', fontsize=7.2, color='#333333')
axb.set_yticks(yb, groups, fontsize=7.6)
axb.set_xlim(0, 7000)
axb.set_xticks([0, 2000, 4000, 6000], ['0', '2,000', '4,000', '6,000'])
axb.set_xlabel('training clips (18,075 in all)')
axb.grid(axis='y', visible=False)
axb.set_title('(b) What the training clips contain', loc='left', x=-0.98, pad=27)
axb.text(6950, 1.5, 'commands are\n9.5% of all\ntraining clips', ha='right', va='center', fontsize=7.4, color=TEXT,
         style='italic')
save(fig, 'fig3_data')
