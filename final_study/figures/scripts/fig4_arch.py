import sys, os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / 'inference')]
from figstyle import *
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import tkws_infer as T

FH = 3.62
fig = plt.figure(figsize=(W, FH))
# ---------------- (a) architecture ----------------
AW = 0.535
axA = fig.add_axes([0.0, 0.0, AW, 1.0])
UX = 53.0
HA = UX * FH / (W * AW)
axA.set_xlim(0, UX); axA.set_ylim(0, HA); axA.axis('off')
axA.text(0.6, HA - 0.8, '(a) Shared encoder and the three output heads', fontsize=9, fontweight='bold', va='top')
FS, LINE = 7.2, 1.78


def bh(n):
    return n * LINE + 1.1


def lb(x, ytop, w, text, shape='', fc='white', ec='#444444', lw=0.8):
    n = text.count('\n') + 1
    h = bh(n)
    box(axA, x, ytop - h, w, h, fc=fc, ec=ec, lw=lw, r=0.6)
    axA.text(x + w / 2, ytop - h / 2, text, ha='center', va='center', fontsize=FS, linespacing=1.15)
    if shape:
        axA.text(x + w + 0.7, ytop - h / 2, shape, ha='left', va='center', fontsize=6.7, color=MUTED, linespacing=1.12)
    return ytop - h


x0, w0, G = 6.0, 24.5, 1.6
y = HA - 4.0
yb = lb(x0, y, w0, '1 s of audio at 16 kHz', '16,000 samples')
arrow(axA, x0 + w0 / 2, yb, x0 + w0 / 2, yb - G)
yb2 = lb(x0, yb - G, w0, 'log-mel spectrogram', '98 time frames\n× 40 mel bands')
arrow(axA, x0 + w0 / 2, yb2, x0 + w0 / 2, yb2 - G)
enc_top = yb2 - G
yb3 = lb(x0, enc_top, w0, 'Conv 10×4, stride 2, 64 filters\n+ batch norm + ReLU', '49 × 20 × 64')
arrow(axA, x0 + w0 / 2, yb3, x0 + w0 / 2, yb3 - G)
yb4 = lb(x0, yb3 - G, w0, '4 depthwise-separable blocks:\n3×3 depthwise + 1×1 pointwise,\neach + batch norm + ReLU', '49 × 20 × 64\n(24,128 params\nin the encoder)')
axA.plot([x0 - 0.9, x0 - 0.9], [yb4, enc_top], color='#bbbbbb', lw=0.8)
axA.text(x0 - 2.3, (yb4 + enc_top) / 2, 'shared DS-CNN encoder', rotation=90, ha='center', va='center', fontsize=6.7,
         color=MUTED, style='italic')
hy = yb4 - 3.4
bx, bw, ex, ew = 0.8, 21.0, 24.2, 28.0
axA.text(bx + bw / 2, hy, 'B0 / E2 head (classifier)', ha='center', va='center', fontsize=7.4, fontweight='bold',
         color='#1b5fae')
axA.text(ex + ew / 2, hy, 'E1 head (letters, CTC)', ha='center', va='center', fontsize=7.4, fontweight='bold',
         color='#007a62')
arrow(axA, x0 + w0 / 2 - 4, yb4, bx + bw / 2, hy + 1.0)
arrow(axA, x0 + w0 / 2 + 4, yb4, ex + ew / 2, hy + 1.0)
t = hy - 1.3
b1 = lb(bx, t, bw, 'average over time\nand frequency')
arrow(axA, bx + bw / 2, b1, bx + bw / 2, b1 - G)
b2 = lb(bx, b1 - G, bw, 'dense layer + softmax')
arrow(axA, bx + bw / 2, b2, bx + bw / 2, b2 - G)
b3 = lb(bx, b2 - G, bw, 'B0: 8 verbs + other +\nsilence (10 outputs)\nE2: + 8 negations (18)', fc='#f3f7fd', ec=C['B0'], lw=1.1)
e1 = lb(ex, t, ew, '1×1 conv to 16 channels,\none vector per 20 ms frame')
arrow(axA, ex + ew / 2, e1, ex + ew / 2, e1 - G)
e2 = lb(ex, e1 - G, ew, 'dense 64 → dense 30, per frame')
arrow(axA, ex + ew / 2, e2, ex + ew / 2, e2 - G)
e3 = lb(ex, e2 - G, ew, '49 frames × (blank + 29 letters)\n→ suffix-grammar decoder:\n72 allowed forms → 8 verb scores', fc='#ecfaf6', ec=C['E1'], lw=1.1)
axA.text(0.8, min(b3, e3) - 1.0, 'Parameters: B0 24,778 · E2 25,298 · E1 47,726\nMultiply-accumulates per window: 20.8 M (B0, E2) · 22.9 M (E1)',
         fontsize=6.8, color=MUTED, va='top', linespacing=1.2)
print('panel a bottom', min(b3, e3) - 4.5)

# ---------------- (b) what E1 sees in one window ----------------
d = np.load(INFER / 'outputs' / 'demo_E1_seed47.npz')
i = int(np.argmin(np.abs(d['t_end'] - 2.4)))
raw = d['raw'][i]
p = np.exp(raw - raw.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
rows = [0] + [T.CHAR_INDEX[c] for c in 'söyle']
others = [j for j in range(1, 30) if j not in rows]
M = np.vstack([p[:, rows].T, p[:, others].max(1)[None]])
labels = ['blank'] + list('söyle') + ['other letters']
L0 = AW + 0.03
fig.text(L0, 0.985, '(b) Inside E1: letter probabilities in one window', fontsize=9, fontweight='bold', va='top')
fig.text(L0, 0.925, 'Selected checkpoint (E1, seed 47); the synthetic word söyle.\nDarker cells = higher probability (0 to 1).',
         fontsize=7.0, color=MUTED, va='top', linespacing=1.2)
axB = fig.add_axes([L0 + 0.09, 0.45, 0.985 - L0 - 0.09, 0.38])
cmap = LinearSegmentedColormap.from_list('teal', ['#ffffff', '#7fd8c4', '#00806a', '#00473a'])
axB.imshow(M, aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest', extent=(0, 980, len(labels) - 0.5, -0.5))
axB.set_yticks(range(len(labels)), labels, fontsize=7.2)
axB.set_xticks([0, 200, 400, 600, 800])
axB.set_xlabel('time in the 1-s window (ms); 20 ms per column', fontsize=7.0, labelpad=2)
axB.tick_params(axis='x', labelsize=7)
axB.grid(False)
for sp in axB.spines.values():
    sp.set_visible(True); sp.set_color('#999999'); sp.set_linewidth(0.6)
score, best, forms = T.SCORER(d['raw'][i:i + 1])
f = forms[0]
ps = np.exp(f[T.GRAMMAR_FORMS.index((7, 'söyle'))])
lp_in = f[T.GRAMMAR_FORMS.index((7, 'söyleyin'))] / np.log(10)
lp_ot = score[0][:7].max() / np.log(10)
vals = [('most likely symbol in each frame, merged', '"söyle"'),
        ('P(söyle): best allowed form of söyle', f'{ps:.2f}'),
        ('P(söyleyin): next form of söyle', rf'$\approx 10^{{{int(round(lp_in))}}}$'),
        ('best allowed form of another verb (bekle)', rf'$\approx 10^{{{int(round(lp_ot))}}}$'),
        ('threshold of söyle for 2 false alarms per hour', f'{np.exp(d["th"][7]):.2f}'),
        ('decision for this window', 'söyle fires')]
ty = 0.305
fig.text(L0, ty + 0.035, 'Grammar decoder output for this window', fontsize=7.6, fontweight='bold', va='top')
for k, (a, b) in enumerate(vals):
    yy = ty - 0.042 * k
    fig.text(L0 + 0.005, yy, a, fontsize=7.1, va='top', color='#333333')
    fig.text(0.985, yy, b, fontsize=7.1, va='top', ha='right', fontweight='bold' if k in (1, 5) else 'normal',
             color='#007a62' if k == 5 else TEXT)
save(fig, 'fig4_architecture')
