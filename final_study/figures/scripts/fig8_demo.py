import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / 'inference')]
from figstyle import *
import numpy as np
from PIL import Image

LC = {'dur': '#d28e05', 'söyle': '#d6337a', 'bekle': '#6a4ce2'}
e1 = np.load(INFER / 'outputs' / 'demo_E1_seed47.npz')
b0 = np.load(INFER / 'outputs' / 'demo_B0_seed43.npz')
x = e1['x'].astype(np.float32) / 32768.0
t = np.arange(len(x)) / 16000
words = [(0.32, 0.72, 'dur'), (1.5, 1.96, 'söyle'), (2.66, 3.3, 'bekle'), (4.18, 4.44, 'dur'), (5.32, 5.74, 'söyle'),
         (6.4, 7.06, 'bekle'), (7.76, 8.26, 'dur'), (8.92, 9.56, 'söyle'), (10.2, 10.82, 'bekle')]
fig = plt.figure(figsize=(W, 3.05))
a = fig.add_axes([0.065, 0.60, 0.525, 0.30])
b = fig.add_axes([0.065, 0.13, 0.525, 0.40], sharex=a)
a.plot(t, x, color='#9a9a9a', lw=0.4)
a.set_ylim(-0.75, 0.75)
a.set_yticks([])
a.spines['left'].set_visible(False)
a.grid(False)
for s, e, w in words:
    a.text((s + e) / 2, -0.72, w, ha='center', va='bottom', fontsize=7.0, color=LC[w], fontweight='bold')
L = ('aç', 'kapat', 'dur', 'durdur', 'başla', 'bekle', 'geç', 'söyle')
for ev, yv, mk, col, name in ((e1['events'], 0.56, 'v', C['E1'], 'E1 (seed 47)'), (b0['events'], 0.70, 'v', C['B0'], 'B0 (seed 43)')):
    for tt, k, i in ev:
        a.plot(tt - 0.5, yv, mk, color=col, ms=5.5, mec='white', mew=0.5, clip_on=False)
a.text(11.32, 0.70, 'B0: 5 of 9', fontsize=6.9, color=C['B0'], va='center', ha='left', fontweight='bold', clip_on=False)
a.text(11.32, 0.56, 'E1: 7 of 9', fontsize=6.9, color=C['E1'], va='center', ha='left', fontweight='bold', clip_on=False)
a.set_title('(a) Synthetic clip, each verb three times; triangles = detections', loc='left', fontsize=8.2)
plt.setp(a.get_xticklabels(), visible=False)
tw = e1['t_end'] - 0.5                         # plot each 1-s window at its centre
P = np.exp(e1['score'])
g = e1['gate']
for w in ('dur', 'söyle', 'bekle'):
    k = L.index(w)
    pk = np.where(g & (e1['winner'] == k), P[:, k], np.nan)
    b.plot(tw, pk, color=LC[w], lw=1.5, marker='o', ms=2.0, label=w)
    b.axhline(np.exp(e1['th'][k]), color=LC[w], lw=0.9, ls='--')
b.text(11.35, np.exp(e1['th'][2]), 'dur 0.74', fontsize=6.6, color=LC['dur'], va='center', clip_on=False)
b.text(11.35, np.exp(e1['th'][7]) + 0.035, 'söyle 0.09', fontsize=6.6, color=LC['söyle'], va='bottom', clip_on=False)
b.text(11.35, np.exp(e1['th'][5]) - 0.01, 'bekle 0.05', fontsize=6.6, color=LC['bekle'], va='center', clip_on=False)
b.set_ylim(0, 1.0)
b.set_xlim(0, 11.25)
b.set_xlabel('time (s)')
b.set_ylabel('E1: P(best form)')
b.set_title('(b) E1 score of the winning verb per 1-s window (dashed = threshold)', loc='left', fontsize=8.2)
b.legend(loc='upper right', fontsize=7, ncol=3, handlelength=1.4, bbox_to_anchor=(1.0, 1.03), columnspacing=0.8)
b.annotate('first two dur peak at 0.66 and 0.63,\nbelow its strict threshold', xy=(4.3, 0.63), xytext=(0.15, 0.915),
           fontsize=6.6, color='#444444', arrowprops=dict(arrowstyle='->', color='#777777', lw=0.7), ha='left', va='center')
img = Image.open(Path(__file__).resolve().parent / 'inputs' / 'pc_app_screenshot.png').convert('RGB')
ch = 0.285 * W / 3.05 * img.size[1] / img.size[0]
c = fig.add_axes([0.71, 0.27, 0.285, ch])
c.imshow(img)
c.axis('off')
fig.text(0.71, 0.27 + ch + 0.03, '(c) Checkpoint 1 PC app (v1 int8,\n3 commands) on the same clip', fontsize=8.2,
         fontweight='bold', va='bottom', linespacing=1.15)
save(fig, 'fig8_demo')
