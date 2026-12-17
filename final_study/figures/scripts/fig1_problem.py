import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / 'inference')]
from figstyle import *

fig, ax, H = canvas(W, 2.48)
top = H - 1.0
# left: the stem
box(ax, 0.6, top / 2 - 9.5, 13.0, 19, fc='#f4f4f4', ec='#555555', lw=1.0, r=1.2)
ax.text(7.1, top / 2 + 3.2, 'dur', ha='center', va='center', fontsize=17, fontweight='bold')
ax.text(7.1, top / 2 - 2.0, "'stop!'", ha='center', va='center', fontsize=8.5, style='italic', color=MUTED)
ax.text(7.1, top / 2 - 5.8, 'one verb (lemma)', ha='center', va='center', fontsize=7.5, color=MUTED)


def panel(x, w, title, color, icon):
    box(ax, x, 0.8, w, top - 0.8, fc='white', ec=color, lw=1.1, r=1.0)
    ax.add_patch(FancyBboxPatch((x + 0.35, top - 4.75), w - 0.7, 4.4, boxstyle='round,pad=0,rounding_size=0.7',
                                fc=color, ec='none', alpha=0.12, zorder=1.5))
    ax.text(x + 1.3, top - 2.55, icon, ha='left', va='center', fontsize=10, color=color, fontweight='bold',
            family='DejaVu Sans')
    ax.text(x + 4.2, top - 2.55, title, ha='left', va='center', fontsize=8.6, fontweight='bold', color=TEXT)


def group(x, y, label, items, col):
    ax.text(x, y, label, ha='left', va='top', fontsize=7.6, color=MUTED, style='italic')
    yy = y - 3.4
    for form, gloss in items:
        ax.text(x + 0.6, yy, form, ha='left', va='top', fontsize=8.6, fontweight='bold')
        ax.text(x + col, yy, gloss, ha='left', va='top', fontsize=7.8, color='#444444')
        yy -= 2.95
    return yy


panel(16.4, 36.2, 'Must trigger the command dur', GOOD, '✓')
y = group(17.7, top - 6.0, 'Seen in training (bare stem only)', [('dur', "'stop!'")], 16.2)
group(17.7, y - 1.6, 'Held out: never trained on, tested once', [
    ('durun', "'stop!' (plural or polite)"), ('durunuz', "'stop!' (formal)"), ('dursana', "'stop, will you!'"),
    ('duruver', "'just stop'"), ('durur musun', "'will you stop?'"), ('durabilir misin', "'can you stop?'")], 16.2)
panel(54.2, 29.4, 'Must not trigger (no action)', BAD, '✗')
y = group(55.5, top - 6.0, 'Negation (G2)', [('durma', "'don't stop'"), ('durmayın', "'don't stop' (plural)")], 11.0)
y = group(55.5, y - 1.6, 'Same verb, not a command (G3)', [('durdu', "'it stopped'"), ('duruyor', "'it is stopping'")], 11.0)
group(55.5, y - 1.6, 'Sound-alike word (G4a)', [('durum', "'situation'")], 11.0)
panel(85.2, 14.2, 'Other verb', '#257de0', '→')
ax.text(86.5, top - 6.0, 'Its own command', ha='left', va='top', fontsize=7.6, color=MUTED, style='italic')
ax.text(87.1, top - 9.4, 'durdur', ha='left', va='top', fontsize=8.6, fontweight='bold')
ax.text(87.1, top - 12.35, "'make it stop'", ha='left', va='top', fontsize=7.8, color='#444444')
ax.text(86.5, 13.6, 'All 8 verbs share\nthis structure:\naç, kapat, dur,\ndurdur, başla,\nbekle, geç, söyle',
        ha='left', va='top', fontsize=7.4, color=MUTED, linespacing=1.3)
arrow(ax, 13.6, top / 2 + 3.0, 16.4, top / 2 + 9.0, color='#777777')
arrow(ax, 13.6, top / 2 - 3.0, 16.4, top / 2 - 9.0, color='#777777')
save(fig, 'fig1_problem')
