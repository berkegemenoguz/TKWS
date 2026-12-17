#!/usr/bin/env python3
"""TKWS_S1_HeldOut notebook'unun çekirdek işlevleri için birim testleri.

Notebook kaynağının hücrelerini (Bölüm 1-9) sahte geliştirme arşiviyle aynı ad alanında çalıştırır, sonra
puanlama, eşik arama, refrakter sayım, seçim puanı, kapı (gate) ve bootstrap işlevlerini bağımsız hesaplarla
karşılaştırır. Kullanım (ortam değişkenleri notebook'taki gibi):
  TKWS_REPO=... TKWS_RUNS=... TKWS_WORK=... TKWS_DEV_ZIP=... python3 notebook_birim_testleri.py TKWS_S1_HeldOut.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'araclar'))
from notebook_yap import cells_from  # noqa: E402

src = Path(sys.argv[1]).read_text(encoding='utf-8')
cells = [c for c in cells_from(src) if c['cell_type'] == 'code']
ns = {'__name__': '__notebook__'}
for c in cells:
    code = ''.join(c['source'])
    code = '\n'.join(l for l in code.splitlines() if not l.startswith('%'))
    exec(compile(code, '<cell>', 'exec'), ns)
    if 'def thresholds_for' in code:
        break
np, tf = ns['np'], ns['tf']
K, WIN, HOP = ns['K'], ns['WIN'], ns['HOP']
rng = np.random.default_rng(0)
fails = []


def check(name, ok, detail=''):
    print(('OK   ' if ok else 'FAIL ') + name + (f' ({detail})' if detail else ''))
    if not ok:
        fails.append(name)


# 1. log_softmax64: matches the float64 reference and keeps resolution for confident windows
z = rng.normal(0, 3, (500, 18))
ref = z - np.log(np.exp(z).sum(1, keepdims=True))
check('log_softmax64 = reference', np.abs(ns['log_softmax64'](z) - ref).max() < 1e-12)
z = np.array([[40.0, 0.0, 0.0], [45.0, 0.0, 0.0]])
s = ns['log_softmax64'](z)[:, 0]
check('log_softmax64 does not saturate', s[0] < s[1] < 0, f'{s[0]:.3e} < {s[1]:.3e} < 0')
p32 = tf.nn.softmax(tf.constant(z, tf.float32)).numpy()[:, 0]
check('(float32 softmax would saturate at exactly 1)', bool(np.all(p32 == 1.0)))

# 2. GrammarScorer = -tf.nn.ctc_loss for every form, including forms with repeated letters
forms = ['aç', 'açın', 'kapatır mısın', 'bekleyebilir misiniz', 'aal', 'kkk', 'ılık']
lemma_of = [0, 0, 1, 5, 2, 3, 4]
sc = ns['GrammarScorer']([ns['normalize_word'](f) for f in forms], lemma_of)
logits = rng.normal(0, 2, (64, ns['FRAMES'], ns['N_CTC'])).astype(np.float32)
fn = sc.fn(tf.constant(logits)).numpy()
labels, lengths, _ = ns['ctc_targets'](forms)
ref = np.stack([-tf.nn.ctc_loss(np.repeat(labels[j:j + 1], 64, 0), logits, np.repeat(lengths[j:j + 1], 64),
                                np.full(64, ns['FRAMES'], np.int32), logits_time_major=False, blank_index=0).numpy()
                for j in range(len(forms))], 1)
check('CTC forward (float64) = tf.nn.ctc_loss', np.abs(fn - ref).max() < 2e-3, f'max diff {np.abs(fn - ref).max():.2e}')
score, best = sc(logits)
check('lemma score = best form of the lemma', np.allclose(score[:, 0], np.maximum(fn[:, 0], fn[:, 1])) and
      np.all(np.isneginf(score[:, 6:])))
# a confident path keeps a resolvable log-probability (no saturation at 0)
conf = np.full((2, ns['FRAMES'], ns['N_CTC']), -30.0, np.float32)
conf[:, :, 0] = 30.0
for t, ch in zip((10, 11), ns['encode_word']('aç')):
    conf[:, t, :] = -30.0
    conf[:, t, ch] = 30.0
conf[1] *= 1.2
sc2 = ns['GrammarScorer'](['aç'], [0])
v = sc2.fn(tf.constant(conf)).numpy()[:, 0]
check('CTC score does not saturate', v[0] < v[1] < 0, f'{v[0]:.3e} < {v[1]:.3e} < 0')

# 3. refractory: greedy count equals the largest set with spacing >= 1 s, and never rises with the threshold
def brute_max_packing(times, gap=1.0):
    best = 0
    n = len(times)
    for mask in range(1 << n):
        sel = [times[i] for i in range(n) if mask >> i & 1]
        if all(b - a >= gap - 1e-9 for a, b in zip(sel, sel[1:])):
            best = max(best, len(sel))
    return best

ok = True
for _ in range(200):
    t = np.sort(rng.choice(np.arange(1, 60) / 10, size=rng.integers(1, 12), replace=False))
    got = len(ns['refractory'](np.arange(len(t)), np.zeros(len(t), int), t))
    ok &= got == brute_max_packing(list(t))
check('greedy refractory = maximum packing', ok)

def synthetic_ws(n_rec=30, n_win=60):
    rec = np.repeat(np.arange(n_rec), n_win)
    t_end = np.tile((np.arange(n_win) + 1) * 0.1, n_rec)
    winner = rng.integers(-1, K, len(rec))
    score = np.log(rng.uniform(1e-6, 1, (len(rec), K)))
    ws = {'rec': rec, 't_end': t_end, 'winner': winner, 'score': score, 'hours': n_rec * n_win * 0.1 / 3600}
    ws['cand'] = [np.flatnonzero(winner == k) for k in range(K)]
    return ws

ws = synthetic_ws()
mono = True
for k in range(K):
    vals = np.unique(ws['score'][ws['cand'][k], k])
    counts = [len(ns['lemma_events'](ws, k, th)) for th in vals]
    mono &= all(a >= b for a, b in zip(counts, counts[1:]))
check('event count never rises with the threshold', mono)

# 4. calibrate_lemma = brute force: the lowest dev score level with count <= budget
ok = True
for k in range(K):
    vals = np.unique(ws['score'][ws['cand'][k], k])
    for budget in (0, 1, 2, 5, 20):
        th = ns['calibrate_lemma'](ws, k, budget)
        n_at = len(ns['lemma_events'](ws, k, th))
        lower = vals[vals < th]
        ok &= n_at <= budget
        if len(lower):
            ok &= len(ns['lemma_events'](ws, k, lower.max())) > budget     # one step lower breaks the budget
check('threshold search: within budget, and the next lower dev score is not', ok)

# 5. selection score: perfect separation gives 1, no positive above any negative gives 0
y = np.concatenate([np.full(400, -1), np.repeat(np.arange(K), 20)])     # 50 negatives per lemma
win = np.where(y >= 0, y, np.arange(len(y)) % K)
score = np.where((np.arange(K)[None] == y[:, None]) & (y[:, None] >= 0), -1e-3, -5.0) + rng.normal(0, 1e-4, (len(y), K))
s1, _ = ns['selection_score']({'winner': win, 'score': score}, np.ones(len(y), bool), y)
s0, _ = ns['selection_score']({'winner': win, 'score': -score - 10}, np.ones(len(y), bool), y)
check('selection score: separable = 1', abs(s1 - 1) < 1e-12, f'{s1:.3f}')
check('selection score: every negative above every positive = 0', s0 == 0, f'{s0:.3f}')

# 6. gate = direct per-window computation (demo rule)
P = (rng.normal(0, 1, HOP * 300) * np.repeat(10 ** rng.uniform(-5, -1, 300), HOP) * 32768).clip(-32768, 32767).astype(np.int16)
starts = np.arange(0, len(P) - WIN + 1, HOP)
direct = []
for s0_ in starts:
    x = P[s0_:s0_ + WIN].astype(np.float64) / 32768
    direct.append(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12) >= -65 and x.max() > 1e-4)
check('window gate = direct computation', np.array_equal(ns['window_gate'](P, starts), np.array(direct)),
      f'{np.mean(direct):.0%} pass')

# 7. cluster bootstrap and Poisson interval (Part B helpers; the cell's guarded code does not run)
ns['TEST_OPEN'] = False
cell = next(''.join(c['source']) for c in cells if 'def cluster_bootstrap' in ''.join(c['source']))
exec(compile(cell, '<cell>', 'exec'), ns)
lemma = np.zeros(400, int)
cluster = np.arange(400)
h = (rng.random(400) < .7).astype(float)
boot = ns['cluster_bootstrap']({'A': h, 'B': h.copy(), 'C': np.ones(400)}, lemma, cluster, 4000, 1)
sd, expect = boot['A'].std(), math.sqrt(h.mean() * (1 - h.mean()) / 400)
check('bootstrap SD = binomial SD for independent tokens', abs(sd / expect - 1) < .1, f'{sd:.4f} vs {expect:.4f}')
check('bootstrap: identical models differ by exactly 0', np.all(boot['A'] - boot['B'] == 0))
check('bootstrap: all hits give 1', np.all(boot['C'] == 1))
# clustering widens the interval: 40 clusters of 10 identical outcomes
hc = np.repeat((rng.random(40) < .7).astype(float), 10)
bc = ns['cluster_bootstrap']({'A': hc}, lemma, np.repeat(np.arange(40), 10), 4000, 2)['A']
check('bootstrap respects clusters (SD about sqrt(10) x larger)', bc.std() > 2.5 * sd, f'{bc.std():.4f}')
# pooled (primary) and macro (secondary) recall: two lemmas with 300 and 20 tokens
lem2 = np.r_[np.zeros(300, int), np.ones(20, int)]
h2 = np.r_[np.ones(300), np.zeros(20)]
bp = ns['cluster_bootstrap']({'A': h2}, lem2, np.arange(320), 2000, 3)['A']
bm = ns['cluster_bootstrap']({'A': h2}, lem2, np.arange(320), 2000, 3, pooled=False)['A']
check('pooled bootstrap centres on the pooled recall, macro on the mean over lemmas',
      abs(bp.mean() - 300 / 320) < .01 and abs(bm.mean() - .5) < .01, f'{bp.mean():.3f}, {bm.mean():.3f}')
check('pooled_recall and macro_recall', ns['pooled_recall'](h2) == 300 / 320 and ns['macro_recall'](h2, lem2) == .5)
lo, hi = ns['poisson_ci'](0, 1.0)
lo10, hi10 = ns['poisson_ci'](10, 1.0)
check('exact Poisson interval (known values)', lo == 0 and abs(hi - 3.689) < 1e-3 and abs(lo10 - 4.795) < 1e-3
      and abs(hi10 - 18.390) < 1e-3, f'0 -> [0, {hi:.3f}], 10 -> [{lo10:.3f}, {hi10:.3f}]')
y9 = np.array([0, 1, 2, -1, -1, 3])
check('macro-F1 = 1 for perfect decisions', ns['macro_f1'](y9, y9) == 1.0)

print('\n' + ('BÜTÜN TESTLER GEÇTİ' if not fails else f'{len(fails)} TEST BAŞARISIZ: {fails}'))
sys.exit(1 if fails else 0)
