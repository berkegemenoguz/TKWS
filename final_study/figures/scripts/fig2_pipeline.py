import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / 'inference')]
from figstyle import *

fig, ax, H = canvas(W, 3.12)
TFS, BFS = 7.6, 6.9
DATA_FC, TTS_FC = '#eef3fb', '#fdf0e8'
LH = 1.62                                  # body line height in data units at 6.9 pt


def tbox(x, y, w, h, title, body='', fc='white', ec='#555555', lw=0.8, ls='-'):
    box(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, ls=ls, r=0.7)
    n = body.count('\n') + 1 if body else 0
    block = 1.75 + (0.55 + n * LH if body else 0)
    top = y + h / 2 + block / 2
    ax.text(x + w / 2, top, title, ha='center', va='top', fontsize=TFS, fontweight='bold')
    if body:
        ax.text(x + w / 2, top - 2.3, body, ha='center', va='top', fontsize=BFS, color='#333333', linespacing=1.18)


def lane(y0, y1, label):
    ax.plot([2.6, 2.6], [y0, y1], color='#bbbbbb', lw=0.8)
    ax.text(1.2, (y0 + y1) / 2, label, ha='center', va='center', fontsize=6.8, color=MUTED, fontweight='bold',
            rotation=90)


top = H - 0.6
# ---- data lane ----
h_c = 7.0
d_top = top
tbox(4.0, d_top - h_c, 19.0, h_c, 'Common Voice 27.0', '121,612 read clips\n1,720 speakers', fc=DATA_FC)
tbox(4.0, d_top - 2 * h_c - 1.2, 19.0, h_c, 'ISSAI Turkish corpus', '186,171 read utterances\nno speaker labels', fc=DATA_FC)
mid = d_top - h_c - 0.6
hb = 9.4
tbox(26.0, mid - hb / 2, 18.0, hb, 'Forced alignment', 'Montreal Forced Aligner\n3.4.3 finds the start and\nend of every word')
tbox(47.0, mid - hb / 2, 24.0, hb, 'Label every word by rule', 'bare stem · held-out form ·\nnegation · same verb ·\nsound-alike · random · silence')
tbox(74.0, mid - hb / 2, 25.0, hb, 'Cut clips and streams', 'a 1-s clip around each word;\nnegative streams: recordings\nwith no command form')
arrow(ax, 23.0, d_top - h_c / 2, 26.0, mid + 1.6)
arrow(ax, 23.0, d_top - 1.5 * h_c - 1.2, 26.0, mid - 1.6)
for x0, x1 in ((44.0, 47.0), (71.0, 74.0)):
    arrow(ax, x0, mid, x1, mid)
lane(d_top - 2 * h_c - 1.2, d_top, 'DATA')

# ---- split lane ----
s_top = d_top - 2 * h_c - 1.2 - 5.0
hs = 9.4
ax.text(46.0, s_top + 3.0, 'speaker-disjoint split: no speaker, recording or sentence in two parts (all leakage checks: 0)',
        ha='center', va='center', fontsize=6.8, color=MUTED, style='italic')
yb = s_top + 1.25
ax.plot([37.0, 87.5], [yb, yb], color='#777777', lw=0.9)
ax.plot([86.5, 86.5], [mid - hb / 2, yb], color='#777777', lw=0.9)
for xc in (37.0, 62.0, 87.5):
    arrow(ax, xc, yb, xc, s_top + 0.02, color='#777777')
tbox(4.0, s_top - hs, 19.0, hs, 'Synthetic speech', '1,590 TTS clips, train only:\ndur, söyle, bekle, durdur\nand their negations', fc=TTS_FC, ec='#c0703a')
tbox(26.0, s_top - hs, 22.0, hs, 'TRAIN', '18,075 clips (incl. TTS)\n1,150 Common Voice speakers\nand ISSAI Train shards', ec='#333333')
tbox(51.0, s_top - hs, 22.0, hs, 'DEV', '4,220 clips · 340 speakers\n4.1 h negative streams\npicks epochs and thresholds', ec='#333333')
tbox(76.0, s_top - hs, 23.0, hs, 'TEST (sealed archive)', '5,185 clips · 230 speakers\n157 held-out tokens\n6.0 h negative streams', ec=BAD, lw=1.2, ls='--')
arrow(ax, 23.0, s_top - hs / 2, 26.0, s_top - hs / 2, color='#c0703a')
lane(s_top - hs, s_top, 'SPLIT')

# ---- protocol lane ----
p_top = s_top - hs - 4.2
hp = 10.8
steps = [('1  Train 25 runs', 'B0 ×10, E2 ×5 and\nE1 ×10 seeds; 9 h 50 min\non one T4 GPU', 'dev'),
         ('2  Keep best epoch', 'highest score on dev\nclips; stop after 8\nepochs without gain', 'dev'),
         ('3  Set thresholds', 'one per verb on dev\nstreams, allowing 2 false\nalarms per hour', 'dev'),
         ('4  Freeze record', 'models and thresholds\nhashed (f746d167…)\n4 Dec 2026, 01:31 UTC', 'freeze'),
         ('5  Open test once', '4 Dec 2026, 11:23 UTC;\nall seeds reported,\nnothing re-tuned', 'test')]
g = 2.2
w = (95.0 - 4 * g) / 5
x = 4.0
for i, (t, b, kind) in enumerate(steps):
    ec = {'dev': '#333333', 'freeze': '#333333', 'test': BAD}[kind]
    fc = {'dev': 'white', 'freeze': '#f0f0f0', 'test': '#fbeaea'}[kind]
    tbox(x, p_top - hp, w, hp, t, b, fc=fc, ec=ec, lw=1.0 if kind != 'test' else 1.2)
    if i < len(steps) - 1:
        arrow(ax, x + w, p_top - hp / 2, x + w + g, p_top - hp / 2)
    x += w + g
arrow(ax, 62.0, s_top - hs, 50.0, p_top + 0.05, color='#777777', ls='--')
arrow(ax, 87.5, s_top - hs, 90.0, p_top + 0.05, color=BAD, ls='--')
lane(p_top - hp, p_top, 'PROTOCOL')
print('bottom margin (units):', p_top - hp)
save(fig, 'fig2_pipeline')
