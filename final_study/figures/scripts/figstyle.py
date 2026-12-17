import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
    'font.size': 8.5, 'axes.titlesize': 9, 'axes.titleweight': 'bold', 'axes.labelsize': 8.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#777777', 'axes.linewidth': 0.6,
    'xtick.color': '#333333', 'ytick.color': '#333333', 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'axes.grid': True, 'grid.color': '#e8e8e8', 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'savefig.dpi': 300, 'figure.dpi': 110, 'mathtext.fontset': 'stix', 'axes.titlepad': 4,
    'axes.labelcolor': '#191919', 'text.color': '#191919', 'lines.linewidth': 1.6,
})
C = {'B0': '#257de0', 'E2': '#f47230', 'E1': '#00b894'}       # categorical slots 1-3 (validated all-pairs)
NAME = {'B0': 'B0  surface-form classifier', 'E2': 'E2  B0 + negation classes', 'E1': 'E1  CTC letters + grammar'}
TEXT, MUTED, LIGHT = '#191919', '#666666', '#d9d9d9'
GOOD, BAD = '#008a17', '#c62828'
W = 6.69                                                     # text width in inches (170 mm)
LEMMAS = ('aç', 'kapat', 'dur', 'durdur', 'başla', 'bekle', 'geç', 'söyle')
# Package paths: the package root is two folders above this file (override: TKWS_PKG, TKWS_FIG_OUT)
import os
from pathlib import Path
PKG = Path(os.environ.get('TKWS_PKG', Path(__file__).resolve().parents[2]))
RESULTS, RECORDS, LOGS, INFER = PKG / 'results', PKG / 'records', PKG / 'logs', PKG / 'inference'
OUT = Path(os.environ.get('TKWS_FIG_OUT', PKG / 'figures' / 'generated'))


def box(ax, x, y, w, h, fc='white', ec='#555555', lw=0.8, r=0.8, ls='-', z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls,
                       zorder=z)
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color='#555555', lw=0.9, style='-|>', ms=7, ls='-', z=2):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls,
                        zorder=z, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


def canvas(w_in, h_in, xmax=100, ymax=None):
    ymax = ymax or xmax * h_in / w_in
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis('off')
    return fig, ax, ymax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=300, facecolor='white')
    plt.close(fig)
