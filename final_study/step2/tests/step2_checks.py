#!/usr/bin/env python3
"""Checks of what step 2 adds to the step-1 code: the E1c decision rule, the C1 bootstrap, seed subsets, the
real-only training rows of B0r and E1r, and the B0w sampler.

Runs the notebook source up to its scoring section on a fake development archive (as
../../step1/testler/notebook_birim_testleri.py does for step 1), then checks the added functions against
independent computations. Usage, with the environment variables of the notebook (TKWS_QUICK=1, TKWS_REPO,
TKWS_RUNS, TKWS_S1_RUNS, TKWS_WORK, TKWS_DEV_ZIP):
  python3 step2_checks.py ../TKWS_S2_Exploratory.py
Prints OK or FAIL for each check and ends with ALL CHECKS PASSED.
"""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'step1' / 'araclar'))
from notebook_yap import cells_from  # noqa: E402

src = Path(sys.argv[1]).read_text(encoding='utf-8')
ns = {'__name__': '__notebook__'}
for cell in [c for c in cells_from(src) if c['cell_type'] == 'code']:
    code = '\n'.join(line for line in ''.join(cell['source']).splitlines() if not line.startswith('%'))
    exec(compile(code, '<cell>', 'exec'), ns)
    if 'def thresholds_for' in code:
        break
# function and class definitions of the later cells (their top-level code trains and opens the test)
tree = ast.parse('\n'.join(line for line in src.splitlines() if not line.startswith('%')))
wanted = {'train_rows', 'fa_bootstrap', 'hits', 'sampling_weights', 'Sampler'}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                              and n.name in wanted], type_ignores=[]), '<definitions>', 'exec'), ns)
np, tf, pd = ns['np'], ns['tf'], ns['pd']
FRAMES, N_CTC, CHAR, LEMMAS = ns['FRAMES'], ns['N_CTC'], ns['CHAR_INDEX'], ns['LEMMAS']
fails = []


def check(name, ok, detail=''):
    print(('OK   ' if ok else 'FAIL ') + name + (f' ({detail})' if detail else ''))
    if not ok:
        fails.append(name)


# 1. E1c: a window that spells a competing form is "no command"; command forms keep their lemma
def spell(word, sharp=12.0):
    """Logits of a confident CTC model that spells `word` (letters in the middle, blanks elsewhere)."""
    z = np.zeros((FRAMES, N_CTC), np.float32)
    z[:, 0] = sharp
    ids = [CHAR[c] for c in ns['normalize_word'](word)]
    per = FRAMES // (len(ids) + 2)
    for i, c in enumerate(ids):
        z[per * (i + 1):per * (i + 2), :] = 0.0
        z[per * (i + 1):per * (i + 2), c] = sharp
    return z


comp = ns['COMP_FORMS']
check('competing forms were found in the train part', len(comp) > 0, f'{len(comp)} forms, e.g. {", ".join(comp[:5])}')
negation = next((w for w in comp if w.startswith('durma')), comp[0])
words = [negation, 'dur', 'söyle', 'bekleyin']
logits = np.stack([spell(w) for w in words])
s, _ = ns['SCORER'](logits)
c = ns['COMP'](logits)[0][:, 0]
winner = np.where(s.max(1) > c, s.argmax(1), -1)
check(f'E1 gives "{negation}" to a lemma (no competing path)', s[0].argmax() >= 0)
check(f'E1c: "{negation}" is no command', winner[0] == -1, f'best command form {s[0].max():.2f}, competing {c[0]:.2f}')
check('E1c: "dur" stays dur', winner[1] == LEMMAS.index('dur'), f'{s[1].max():.2f} against {c[1]:.2f}')
check('E1c: "söyle" stays söyle', winner[2] == LEMMAS.index('söyle'))
check('E1c: held-out "bekleyin" stays bekle', winner[3] == LEMMAS.index('bekle'))
model = tf.keras.Sequential([tf.keras.layers.Input(shape=ns['FRONTEND'].shape), tf.keras.layers.Flatten(),
                             tf.keras.layers.Dense(FRAMES * N_CTC), tf.keras.layers.Reshape((FRAMES, N_CTC))])
P = np.random.default_rng(1).normal(0, 3000, 16000 * 40).astype(np.int16)
starts = np.arange(0, len(P) - 16000, 4000)
e1 = ns['score_windows']('E1', model, P, starts, keep_raw=True)
e1c = ns['score_windows']('E1c', model, P, starts, keep_raw=True)
best_comp = ns['COMP'](e1c['raw'])[0][:, 0]
check('score_windows: E1c keeps E1\'s scores and applies the rule to the winner',
      np.array_equal(e1['score'], e1c['score'])
      and np.array_equal(e1c['winner'], np.where(e1['score'].max(1) > best_comp, e1['winner'], -1)),
      f'the competing form wins {np.mean(e1c["winner"] == -1):.0%} of {len(starts)} windows of a random model')


def constant_model(logits):
    """A model whose output is `logits` for every window."""
    inp = tf.keras.layers.Input(shape=ns['FRONTEND'].shape)
    x = tf.keras.layers.Dense(FRAMES * N_CTC, kernel_initializer='zeros',
                              bias_initializer=tf.keras.initializers.Constant(logits.reshape(-1)))(
        tf.keras.layers.Flatten()(inp))
    return tf.keras.Model(inp, tf.keras.layers.Reshape((FRAMES, N_CTC))(x))


said = {w: constant_model(spell(w)) for w in (negation, 'dur')}
check(f'score_windows: windows that spell "{negation}" go to a lemma in E1 and to no command in E1c',
      np.all(ns['score_windows']('E1', said[negation], P, starts[:6])['winner'] >= 0)
      and np.all(ns['score_windows']('E1c', said[negation], P, starts[:6])['winner'] == -1))
check('score_windows: windows that spell "dur" go to dur in E1 and in E1c',
      all(np.all(ns['score_windows'](kind, said['dur'], P, starts[:6])['winner'] == LEMMAS.index('dur'))
          for kind in ('E1', 'E1c')))

# 2. C1: fa_bootstrap equals an explicit resampling of clusters; a constant rate gives a zero-width interval
cv = {'cluster': np.array([0, 0, 1, 2, 2, 2]), 'rec_hours': np.array([.1, .2, .3, .1, .1, .2])}
issai = {'cluster': np.array([0, 1, 2, 3]), 'rec_hours': np.array([.05, .05, .1, .2])}
ns['TEST_NEG'] = {'Common Voice': cv, 'ISSAI': issai}
counts = {'a': {'Common Voice': np.array([1, 0, 2, 0, 0, 3]), 'ISSAI': np.array([0, 1, 0, 0])},
          'b': {'Common Voice': np.array([0, 0, 0, 1, 1, 0]), 'ISSAI': np.array([2, 0, 0, 1])}}
B = 500
boot = ns['fa_bootstrap'](counts, B, 7)
rng = np.random.default_rng(7)
events, hours = {r: np.zeros(B) for r in counts}, np.zeros(B)
for name, S in (('Common Voice', cv), ('ISSAI', issai)):
    C = S['cluster'].max() + 1
    W = rng.multinomial(C, np.full(C, 1 / C), size=B)
    for i in range(B):
        for p in np.repeat(np.arange(C), W[i]):
            hours[i] += S['rec_hours'][S['cluster'] == p].sum()
            for r in counts:
                events[r][i] += counts[r][name][S['cluster'] == p].sum()
check('fa_bootstrap = explicit resampling of clusters', all(np.allclose(boot[r], events[r] / hours) for r in counts))
g = np.random.default_rng(11)
many = {name: {'cluster': np.repeat(np.arange(n), 3), 'rec_hours': g.uniform(.002, .01, 3 * n)}
        for name, n in (('Common Voice', 300), ('ISSAI', 80))}
ns['TEST_NEG'] = many
fa = {'e': {name: g.poisson(4 * S['rec_hours']) for name, S in many.items()}}
observed = sum(fa['e'][n].sum() for n in many) / sum(S['rec_hours'].sum() for S in many.values())
median = np.median(ns['fa_bootstrap'](fa, 2000, 5)['e'])
check('fa_bootstrap: the resampled rates centre on the observed rate', abs(median / observed - 1) < 0.05,
      f'observed {observed:.2f} FA/h, median of resamples {median:.2f}')
ns['TEST_NEG'] = {'Common Voice': cv, 'ISSAI': issai}
const ={'c': {'Common Voice': 10 * cv['rec_hours'], 'ISSAI': 10 * issai['rec_hours']}}
check('fa_bootstrap: a constant rate gives that rate in every resample',
      np.allclose(ns['fa_bootstrap'](const, 200, 3)['c'], 10.0))

# 3. hits with all seeds and with a subset of seeds
ns['TOK'] = pd.DataFrame({'lemma': [0, 1, 2, -1]})
ns['TEST'] = {('X', 42): {'dec': {'op': np.array([0, 1, 0, -1])}}, ('X', 43): {'dec': {'op': np.array([0, 0, 2, 3])}}}
ns['ALL_SEEDS'] = {'X': [42, 43]}
every = np.ones(4, bool)
check('hits: all seeds', np.array_equal(ns['hits']('X', 'op', every), [[1, 1], [1, 0], [0, 1], [1, 0]]))
check('hits: a subset of seeds', np.array_equal(ns['hits']('X', 'op', every, [43]), [[1], [0], [1], [0]]))

# 4. training rows of B0r and E1r, and the B0w sampler
DF, TRAIN_IDX = ns['DF'], ns['TRAIN_IDX']
real = ns['train_rows']('B0r')
check('B0r and E1r train on the train rows without synthetic clips; B0w on all train rows',
      set(real) == set(TRAIN_IDX[DF.source.to_numpy()[TRAIN_IDX] != 'tts'])
      and ns['train_rows']('E1r') is real and ns['train_rows']('B0w') is TRAIN_IDX)
first = ns['Sampler'](ns['Y10'][TRAIN_IDX], 42, ns['sampling_weights'](DF.iloc[TRAIN_IDX]), 32)
rows = ns['train_rows']('B0w')
second = ns['Sampler'](ns['Y10'][rows], 42, ns['sampling_weights'](DF.iloc[rows]), 32)
check('B0w draws the same clips as the step-1 B0 sampler (seed 42)', np.array_equal(first.indices, second.indices))
weights = ns['sampling_weights'](DF.iloc[real])
labels = DF.label.to_numpy()[real]
totals = [weights[labels == label].sum() for label in sorted(set(labels))]
check('real-only class weights give every class the same total weight', np.allclose(totals, totals[0]))
print('\nALL CHECKS PASSED' if not fails else f'\nFAILED: {", ".join(fails)}')
sys.exit(1 if fails else 0)
