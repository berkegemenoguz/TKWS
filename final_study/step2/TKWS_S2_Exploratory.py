# Source of TKWS_S2_Exploratory.ipynb (percent format: "# %%" starts a code cell, "# %% [markdown]" a text cell).
# Build the notebook with:  python3 ../step1/araclar/notebook_yap.py TKWS_S2_Exploratory.py ../TKWS_S2_Exploratory.ipynb

# %% [markdown]
# # TKWS · Step 2 — Exploratory checks after the Checkpoint 3 reviews
#
# **LCEN360 Deep Learning, Fall 2026** · Berk Egemen Oğuz, Mert Kiyar, Caner Aşılıoğlu, Başak Erdağ
#
# The held-out test of step 1 was opened once, on 4 December 2026, for the 25 runs of B0, E2 and E1
# (`TKWS_S1_HeldOut.ipynb`). The Checkpoint 3 reviews of 14 December 2026 asked for four checks that need new runs or
# a new pass over the test data. This notebook runs them with the step-1 data, code and protocol:
#
# | Check | Review point | What runs | T4 time (estimate) |
# |---|---|---|---|
# | **C1** Test FA/h per seed, with an interval that resamples the test audio | The FA/h intervals counted the false accepts of all seeds on the same audio as independent | the 25 frozen step-1 runs on the test streams; no training | part of Part B |
# | **C2** Parameter-matched B0 (**B0w**) | Is E1's small edge due to its size? E1 has 47,726 parameters, B0 24,778 | B0 with 94 channels instead of 64 (47,668 parameters), 10 seeds | 2–3.5 h |
# | **C3** Synthetic-data ablation (**B0r**, **E1r**) | Synthetic speech supplies 46 % of the command examples in training, and no run was trained without it | B0 and E1 trained without the synthetic clips, 5 seeds each | about 4 h |
# | **C4** Competing grammar paths (**E1c**) | E1's grammar has no path for negations and other suffixes | the 10 frozen E1 runs, not retrained: a lemma wins a window only if its best command form beats the best competing form; thresholds set again on dev | under 1 h |
#
# **Every test number in this notebook is exploratory.** The step-1 results were known when these checks were chosen,
# so they can neither confirm nor overturn them; a confirmatory comparison needs a new test set. The step-1 protocol
# already listed two of the checks for step 2 before its test was opened (a parameter-matched B0 and competing grammar
# paths); the other two follow the reviews. As in step 1, everything that decides a number (models, seeds, training,
# thresholds, competing forms and analyses) is fixed and written to a freeze record before the test archive is
# loaded, and the test pass is appended to the step-1 log `test_acildi.json`.
#
# **How to run on Colab.** Runtime → Change runtime type → **T4 GPU**. The notebook needs the frozen step-1 runs and
# the two archives of step 1. Upload `TKWS_S1_gelistirme.zip` to `/content` with the Files panel, then Runtime →
# **Run all**. Part A (Sections 1–11) trains the new runs, sets their thresholds on dev and writes the step-2 freeze
# record. New runs are saved to Google Drive (`MyDrive/TKWS_S2_runs`: models, thresholds and tables, never audio) and
# are loaded instead of retrained when the notebook runs again, so after a disconnect Run all continues where it
# stopped. The step-1 runs are read from `MyDrive/TKWS_S1_runs` (the folder of the step-1 notebook) or, if that folder
# is not there, from `final_study/` of the repository. Part B (Section 12) runs only when `TEST_OPEN = True` is set in
# Section 12 and the freeze record exists; upload `TKWS_S1_test.zip` only then. `TKWS_S2_CHECKS=C1,C4` limits the
# notebook to the two checks that need no training; `TKWS_QUICK=1` gives a few-minute smoke test of the code path
# whose numbers mean nothing.
#
# **Data access.** As in step 1, the archives stay on the local disk and in the Colab session and never go to Drive.
# Saved results contain no audio, no clip names and no speaker IDs.
#
# **AI assistance.** Claude Code (Anthropic) wrote this notebook's code and text at the team's request; the team
# reviews the design and the results and is responsible for them.

# %% [markdown]
# ## 1. Setup

# %%
# Clone the team repository at the Checkpoint 2 revision (shared log-mel frontend, configuration, data rules)
import os, sys, json, time, math, copy, hashlib, subprocess, zipfile, warnings, platform
from pathlib import Path
from collections import Counter, defaultdict

T_NOTEBOOK = time.time()
IN_COLAB = 'google.colab' in sys.modules
REPO = Path(os.environ.get('TKWS_REPO', '/content/TKWS'))
REVISION = 'e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5'      # Checkpoint 2 revision (e4d3d63), as in step 1
PINNED = {'tensorflow': '2.20.0', 'keras': '3.15.1'}       # versions of the step-1 runs, checked in the next cell
ALLOW_OTHER = os.environ.get('TKWS_ALLOW_OTHER_VERSIONS', '0') == '1'


def setup_problem(message):
    """Stop when the set-up differs from the reported run; TKWS_ALLOW_OTHER_VERSIONS=1 makes it a warning."""
    if not ALLOW_OTHER:
        raise RuntimeError(message + ' Set TKWS_ALLOW_OTHER_VERSIONS=1 to run anyway (results may then differ '
                           'from the reported run).')
    print('WARNING:', message)


if not REPO.exists():
    subprocess.run(['git', 'clone', '-q', 'https://github.com/berkegemenoguz/TKWS.git', str(REPO)], check=True)
    subprocess.run(['git', '-C', str(REPO), 'checkout', '-q', REVISION], check=True)
head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
changed = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--untracked-files=no'],
                         capture_output=True, text=True).stdout.strip()
if head != REVISION or changed:
    setup_problem(f'{REPO} is at revision {head[:7] or "unknown"}' + (' with local changes' if changed else '')
                  + f'; the notebook needs a clean checkout of {REVISION[:7]}.')
if IN_COLAB:
    pip = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'tensorflow==2.20.0', 'keras==3.15.1',
                          'soundfile'], capture_output=True, text=True)
    if pip.returncode == 0:
        print('pip: pinned TensorFlow 2.20.0 / Keras 3.15.1')
    else:
        print(pip.stderr[-1500:])
        setup_problem('pip could not install the pinned TensorFlow 2.20.0 / Keras 3.15.1 (pip output above).')
sys.path.insert(0, str(REPO / 'ekip_teslimleri' / 'B_Mert'))
rev = head[:7]

# New runs, thresholds and tables are kept here (never audio): TKWS_RUNS if it is set, otherwise the default below.
# The frozen step-1 runs are read from TKWS_S1_RUNS if it is set, otherwise from the step-1 notebook's Drive folder
# MyDrive/TKWS_S1_runs or, if that is missing, from final_study/ of the repository (runs, freeze record, test log).
if os.environ.get('TKWS_RUNS'):
    RUNS = Path(os.environ['TKWS_RUNS'])
elif IN_COLAB:
    RUNS = Path('/content/drive/MyDrive/TKWS_S2_runs')
else:
    RUNS = Path('s2_runs').resolve()
S1_ROOT = Path(os.environ.get('TKWS_S1_RUNS') or ('/content/drive/MyDrive/TKWS_S1_runs' if IN_COLAB else 's1_runs'))
if IN_COLAB and any(str(p).startswith('/content/drive/') for p in (RUNS, S1_ROOT)):
    from google.colab import drive
    drive.mount('/content/drive')
RUNS.mkdir(parents=True, exist_ok=True)


def step1_layout(root):
    """Paths of the step-1 freeze record, test log, runs and results: the step-1 notebook's runs folder or the
    repository's final_study/ folder."""
    root = Path(root).resolve()
    if (root / 'dondurma_kaydi.json').exists():
        return {'root': root, 'freeze': root / 'dondurma_kaydi.json', 'opened': root / 'test_acildi.json',
                'runs': root / 'runs', 'results': root / 'test_results'}
    if (root / 'records' / 'dondurma_kaydi.json').exists():
        return {'root': root, 'freeze': root / 'records' / 'dondurma_kaydi.json',
                'opened': root / 'records' / 'test_acildi.json', 'runs': root / 'runs', 'results': root / 'results'}
    return None


S1 = step1_layout(S1_ROOT)
if S1 is None and IN_COLAB and not os.environ.get('TKWS_S1_RUNS'):
    MAIN = Path('/content/TKWS_main')                        # current version of the repository, for final_study/
    if not MAIN.exists():
        subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/berkegemenoguz/TKWS.git', str(MAIN)],
                       check=True)
    S1 = step1_layout(MAIN / 'final_study')
if S1 is None:
    raise FileNotFoundError(f'No step-1 freeze record under {S1_ROOT}. Set TKWS_S1_RUNS to the step-1 runs folder '
                            '(the one with dondurma_kaydi.json) or to final_study/ of the repository.')
print('repository revision', rev or 'unknown', '| new runs and results ->', RUNS, '| step-1 runs <-', S1['root'])

# %%
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
import tensorflow as tf
import keras
from scipy import stats
from IPython.display import display, Markdown

from tkws_demo.common import load_config
from tkws_demo.frontend import LogMelFrontend
from tkws_demo.workflow import load_noise
from tkws_demo.data import held_out_forms

%matplotlib inline
tf.get_logger().setLevel(logging.ERROR)
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': .3})
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 40)
GPUS = tf.config.list_physical_devices('GPU')
for g in GPUS:
    tf.config.experimental.set_memory_growth(g, True)
print('Python', platform.python_version(), '| TensorFlow', tf.__version__, '| NumPy', np.__version__,
      '| GPU:', [g.name for g in GPUS] or 'none (training will be slow; select the T4 runtime)')
for name, loaded in (('tensorflow', tf.__version__), ('keras', keras.__version__)):
    if loaded != PINNED[name]:
        setup_problem(f'{name} {loaded} is loaded, but the reported run used {PINNED[name]}. On Colab, '
                      'restart the session (Runtime > Restart session) and run all cells again.')
cfg = load_config(REPO / 'ekip_teslimleri/B_Mert/config/demo.json')      # Checkpoint 1/2 configuration
SR = 16000


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()

# %% [markdown]
# ## 2. Protocol
#
# The step-1 protocol is read from the step-1 freeze record and checked against its SHA-256. This notebook adds the
# step-2 settings below and changes nothing else: training, epoch selection, the decision rule, the operating points
# and the threshold rules are those of step 1, and Sections 3–10 run the step-1 code.
#
# * **B0w (C2).** B0 with 94 channels in the stem and in every block instead of 64: 47,668 parameters, 0.1 % fewer
#   than E1's 47,726 (Section 7 checks it). It needs 41.6 million multiply-accumulates per window against E1's 22.9
#   million, so it matches E1 in size, not in compute. 10 seeds (42–51); for a given seed its sampler draws the same
#   clips as B0's.
# * **B0r and E1r (C3).** B0 and E1 trained without the 1,590 synthetic (TTS) clips; the sampler's class weights are
#   recomputed on the real clips. 5 seeds (42–46). Dev data, epoch selection and threshold rules are unchanged, since
#   the synthetic clips were training-only.
# * **E1c (C4).** The 10 frozen E1 runs, not retrained. Besides E1's 72 command forms, the decoder scores competing
#   forms: for every lemma, the 40 most frequent words of its negated-imperative (G2) and other same-verb (G3) clips
#   in the train part, ties in alphabetical order, never a command form. A lemma can win a window only if its best
#   command form scores higher than the best competing form; otherwise the window is *no command*, as when B0's
#   *other* class wins. Thresholds are set again on dev with the step-1 rules.
# * **Test analyses (exploratory).** Every model at its frozen thresholds, F\* = 2 FA/h: held-out recall over all
#   held-out tokens (each token averaged over seeds) with a 95 % cluster-bootstrap interval, the macro average over
#   lemmas, H1, H2 and seen-form recall, negation false accepts and test FA/h. Paired differences: B0w − B0 and
#   E1 − B0w (C2); B0r − B0, E1r − E1 and E1r − B0r on seeds 42–46 (C3); E1c − E1 (C4); each for held-out and
#   seen-form recall, with 10,000 paired cluster-bootstrap resamples (clusters: Common Voice speakers; each ISSAI
#   recording is a cluster).
# * **C1.** Test FA/h of every run and of each model's mean over seeds, with a 95 % interval from 10,000 resamples of
#   the test negative streams: Common Voice speakers (with all their recordings) and ISSAI recordings are drawn with
#   replacement within each corpus, and all runs are evaluated on the same draws.

# %%
QUICK = bool(int(os.environ.get('TKWS_QUICK', '0')))    # smoke test of the code path only; never for reporting
S1_FREEZE_SHA_REPORTED = 'f746d167c1aeab6fdd1372c63f9797dc8a1c028b5e63aa214819f090460bc42c'   # reported step-1 record
S1_FREEZE_SHA = sha256_file(S1['freeze'])
S1_FREEZE = json.loads(S1['freeze'].read_text(encoding='utf-8'))
if sha256_json(S1_FREEZE['protocol']) != S1_FREEZE['protocol_sha256']:
    raise RuntimeError(f"{S1['freeze']}: the protocol does not match its hash")
if bool(S1_FREEZE['protocol'].get('quick_smoke_test')) != QUICK:
    raise RuntimeError(f"{S1['root']} holds {'QUICK' if not QUICK else 'real'} step-1 runs: TKWS_QUICK=1 needs QUICK "
                       'step-1 runs, and a real run needs the reported ones.')
if not QUICK and S1_FREEZE_SHA != S1_FREEZE_SHA_REPORTED:
    raise RuntimeError(f"{S1['freeze']} is not the freeze record of the reported step-1 study "
                       f'(SHA-256 {S1_FREEZE_SHA[:16]}…, expected {S1_FREEZE_SHA_REPORTED[:16]}…).')
if QUICK and S1['results'].name == 'test_results':
    S1['results'] = S1['results'].with_name('test_results_QUICK')

LEMMAS = tuple(S1_FREEZE['protocol']['lemmas'])
K = len(LEMMAS)
S1_KINDS, S1_SEEDS = tuple(S1_FREEZE['protocol']['kinds']), S1_FREEZE['protocol']['seeds']
CHECKS = sorted({'C1'} | {c.strip().upper() for c in os.environ.get('TKWS_S2_CHECKS', 'C1,C2,C3,C4').split(',')
                         if c.strip()})
assert set(CHECKS) <= {'C1', 'C2', 'C3', 'C4'}, f'unknown check in TKWS_S2_CHECKS: {CHECKS}'
NEW = {'B0w': ('C2', list(range(42, 52))), 'B0r': ('C3', list(range(42, 47))), 'E1r': ('C3', list(range(42, 47)))}
SEEDS_C3 = list(range(42, 47))
if QUICK:
    NEW = {k: (c, [42]) for k, (c, _) in NEW.items()}
    SEEDS_C3 = [42]

PROTOCOL = copy.deepcopy(S1_FREEZE['protocol'])          # step 1: split, training, selection, scores, thresholds
PROTOCOL.update({
    'study': 'TKWS step 2: exploratory checks after the Checkpoint 3 reviews',
    'step1': {'freeze_sha256': S1_FREEZE_SHA, 'protocol_sha256': S1_FREEZE['protocol_sha256'],
              'kinds': list(S1_KINDS), 'seeds': S1_SEEDS},
    'checks': CHECKS,
    'kinds': [k for k, (c, _) in NEW.items() if c in CHECKS],
    'seeds': {k: s for k, (c, s) in NEW.items() if c in CHECKS},
    'models': {'B0w': {'check': 'C2', 'architecture': 'B0', 'filters': 94,
                       'training_clips': 'all train clips, as B0'},
               'B0r': {'check': 'C3', 'architecture': 'B0', 'filters': 64,
                       'training_clips': 'train clips without the synthetic (TTS) clips; class weights recomputed'},
               'E1r': {'check': 'C3', 'architecture': 'E1', 'filters': 64,
                       'training_clips': 'train clips without the synthetic (TTS) clips; class weights recomputed'}},
    'e1c': {'check': 'C4', 'runs': 'the frozen step-1 E1 runs (every seed), not retrained',
            'competing_forms': 'per lemma, the most frequent words of its G2 (negated imperative) and G3 (other '
                               'same-verb) clips in the train part, ties in alphabetical order; never a command form '
                               'of any lemma; only words that CTC can align in 49 frames',
            'per_lemma': 40, 'groups': ['G2', 'G3'],
            'decision': 'a lemma can win a window only if its best command form scores higher than the best '
                        'competing form; otherwise the window is no command',
            'thresholds': 'set again on the dev streams and dev clips with the step-1 rules'},
    'test': {'status': 'exploratory: the step-1 test was opened on 4 December 2026 and its results were known when '
                       'these checks were chosen, so nothing here can confirm or overturn them',
             'operating_point': 'every run at its frozen thresholds; the tables use F* = 2 FA/h',
             'recall': 'held-out recall over all held-out test tokens, each token averaged over seeds, with a 95 % '
                       'cluster-bootstrap interval; macro over lemmas; H1, H2 and seen-form (bare stem) recall',
             'differences': [d for d in (['B0w', 'B0', 'all', 'C2'], ['E1', 'B0w', 'all', 'C2'],
                                         ['B0r', 'B0', SEEDS_C3, 'C3'], ['E1r', 'E1', SEEDS_C3, 'C3'],
                                         ['E1r', 'B0r', SEEDS_C3, 'C3'], ['E1c', 'E1', 'all', 'C4'])
                             if d[3] in CHECKS],
             'difference_analysis': 'held-out and seen-form recall; paired cluster bootstrap (clusters: Common Voice '
                                    'speakers; each ISSAI recording is a cluster), 95 % percentile interval',
             'fa_interval': 'C1: test FA/h of every run and of the mean over seeds of each model; 95 % percentile '
                            'interval over bootstrap resamples of the test negative streams (Common Voice speakers '
                            'and ISSAI recordings, drawn within each corpus; all runs on the same draws)',
             'bootstrap_resamples': 300 if QUICK else 10000, 'bootstrap_seed': 2026},
})
RUN_KEYS = ('step1', 'lemmas', 'split', 'training', 'selection', 'scores', 'grammar', 'streaming', 'operating_point',
            'models', 'e1c')
RUN_PROTOCOL_SHA = sha256_json({k: PROTOCOL[k] for k in RUN_KEYS})   # what a run depends on (not the set of checks)
PROTOCOL_SHA = sha256_json(PROTOCOL)
TR, OPC, STC = PROTOCOL['training'], PROTOCOL['operating_point'], PROTOCOL['streaming']
KINDS, SEEDS = tuple(PROTOCOL['kinds']), PROTOCOL['seeds']
F_STAR = OPC['F_star_fa_per_hour']
OPS = {f'{f:g} FA/h': ('fa', f) for f in OPC['det_fa_per_hour']}
OPS.update({f'FRR {r:.0%}': ('frr', r) for r in OPC['frr_points']})
PRIMARY_OP = f'{F_STAR:g} FA/h'
assert PRIMARY_OP in OPS and all(list(run['thresholds']) == list(OPS) for run in S1_FREEZE['runs'].values())
print(f"step-1 freeze record {S1_FREEZE_SHA[:16]}… (written {S1_FREEZE['written_utc']} UTC) | checks "
      f"{', '.join(CHECKS)} | new runs: {', '.join(f'{k} x {len(SEEDS[k])} seeds' for k in KINDS) or 'none'} | "
      f"protocol SHA-256 {PROTOCOL_SHA[:16]}…{' | QUICK SMOKE TEST' if QUICK else ''}")

# %% [markdown]
# ## 3. Development data
#
# The step-1 development archive `TKWS_S1_gelistirme.zip` (train and dev clips, dev streams, training noise), loaded
# and verified with the step-1 code, then checked against the SHA-256 values in the step-1 freeze record. With the
# same archives, the leakage checks of step 1 (its Sections 6 and 13) hold unchanged.

# %%
WORK = Path(os.environ.get('TKWS_WORK', '/content/s1_data' if IN_COLAB else 's1_data')).resolve()
DEV_ZIP = Path(os.environ.get('TKWS_DEV_ZIP', '/content/TKWS_S1_gelistirme.zip'))


def open_archive(zip_path, name):
    folder = WORK / name
    if not (folder / 'denetim.json').exists():
        if not zip_path.exists():
            raise FileNotFoundError(f'{zip_path} not found. Upload {zip_path.name} with the Files panel '
                                    f'(it lands in /content), or set TKWS_DEV_ZIP / TKWS_TEST_ZIP.')
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(WORK)
    audit = json.loads((folder / 'denetim.json').read_text(encoding='utf-8'))
    for fname, digest in audit['dosya_sha256'].items():
        if sha256_file(folder / fname) != digest:
            raise ValueError(f'{name}/{fname}: SHA-256 differs from denetim.json; extract the archive again')
    return folder, audit


def load_clips(folder):
    recs = json.loads((folder / 'klipler.json').read_text(encoding='utf-8'))
    pcm, rate = sf.read(folder / 'klipler.flac', dtype='int16')
    if rate != SR or pcm.size != SR * len(recs):
        raise ValueError('clip audio and clip list disagree')
    frame = pd.DataFrame(recs)
    for c in ('label', 'split', 'source', 'speaker_id', 'group_id', 'recording_id', 'alt_grup', 'lemma', 'form'):
        frame[c] = frame[c].fillna('').astype(str)
    return pcm.reshape(len(recs), SR), frame


def load_streams(folder):
    meta = json.loads((folder / 'akislar.json').read_text(encoding='utf-8'))
    pcm, rate = sf.read(folder / 'akislar.flac', dtype='int16')
    if rate != SR or (meta and meta[-1]['bas_ornek'] + meta[-1]['uzunluk'] > len(pcm)):
        raise ValueError('stream audio and stream list disagree')
    return pcm, meta


DEV_DIR, DEV_AUDIT = open_archive(DEV_ZIP, 'TKWS_S1_gelistirme')
DEV_ZIP_SHA = sha256_file(DEV_ZIP) if DEV_ZIP.exists() else None
PCM, DF = load_clips(DEV_DIR)
DEV_SPCM, DEV_STREAMS = load_streams(DEV_DIR)
NOISE = load_noise(DEV_DIR / 'gurultu')                    # verifies the noise provenance hashes
TRAIN, DEV = (DF.split == 'train').to_numpy(), (DF.split == 'dev').to_numpy()
TRAIN_IDX, DEV_IDX = np.flatnonzero(TRAIN), np.flatnonzero(DEV)
print(f"{len(DF):,} clips (train {TRAIN.sum():,}, dev {DEV.sum():,}) | {len(DEV_STREAMS):,} dev stream recordings, "
      f"{DEV_AUDIT['akis_saat']:.2f} h | {len(NOISE)} noise recordings | archive created {DEV_AUDIT['olusturma']}")
print('test archive expected with SHA-256', DEV_AUDIT['test_arsivi_sha256'][:16] + '…',
      f"({DEV_AUDIT['test_arsivi_bayt'] / 1e6:.0f} MB, not loaded)")

# %%
# The development archive must be the one on which the step-1 runs were trained, selected and calibrated
if DEV_AUDIT['dosya_sha256'] != S1_FREEZE['development_files_sha256'] or (
        DEV_ZIP_SHA and S1_FREEZE['development_archive_sha256'] and
        DEV_ZIP_SHA != S1_FREEZE['development_archive_sha256']):
    raise ValueError('This development archive differs from the one in the step-1 freeze record.')
if DEV_AUDIT['test_arsivi_sha256'] != S1_FREEZE['test_archive_sha256']:
    raise ValueError('The development archive expects another test archive than the step-1 freeze record.')
print('OK · the development archive is the one of the step-1 runs (SHA-256 checked against the step-1 freeze record)')

# %% [markdown]
# ## 4. Labels, targets and the suffix grammar
#
# As in step 1: B0 has 10 outputs (the eight lemmas, *other* and *silence*), E2 18 (plus one negation class per
# lemma), and E1 predicts letters that the 72-form command grammar decodes.

# %%
OTHER, SILENCE = 'diğer', 'sessizlik'
B0_LABELS = LEMMAS + (OTHER, SILENCE)
E2_LABELS = LEMMAS + tuple(f'{l}-NEG' for l in LEMMAS) + (OTHER, SILENCE)
POSITIVE_GROUPS = ('G1', 'H1', 'H2', 'H2_soru')
HELD_OUT_GROUPS = ('H1', 'H2', 'H2_soru')
FAMILY = {'G1': 'seen (bare stem)', 'H1': 'H1', 'H2': 'H2', 'H2_soru': 'H2'}
NEG_GROUPS = ('G2', 'G3', 'G4a', 'rastgele', 'sessizlik')
GROUP_NAMES = {'G2': 'G2 negation', 'G3': 'G3 same verb', 'G4a': 'G4a neighbour', 'rastgele': 'random word',
               'sessizlik': 'silence'}

ALPHABET = 'abcçdefgğhıijklmnoöprsştuüvyz'
CHAR_INDEX = {c: i + 1 for i, c in enumerate(ALPHABET)}
N_CTC = len(ALPHABET) + 1


def normalize_word(text):
    # Turkish lower-casing (I -> ı, İ -> i), circumflex vowels to plain vowels, letters only (spaces dropped)
    text = (text or '').replace('İ', 'i').replace('I', 'ı').lower().translate(str.maketrans('âîû', 'aiu'))
    return ''.join(c for c in text if c in CHAR_INDEX)


def encode_word(word):
    return [CHAR_INDEX[c] for c in normalize_word(word)]


VOWELS = 'aeıioöuü'
HIGH = {'a': 'ı', 'ı': 'ı', 'e': 'i', 'i': 'i', 'o': 'u', 'u': 'u', 'ö': 'ü', 'ü': 'ü'}


def realize(stem, template):
    # (y) = buffer y after a vowel; I = four-way (high) harmony, A = two-way harmony with the last vowel
    out, i = stem, 0
    while i < len(template):
        if template.startswith('(y)', i):
            out += 'y' if out[-1] in VOWELS else ''
            i += 3
            continue
        last = next(c for c in reversed(out) if c in VOWELS)
        out += HIGH[last] if template[i] == 'I' else ('a' if last in 'aıou' else 'e') if template[i] == 'A' else template[i]
        i += 1
    return out


SUFFIX_TEMPLATES = ('', '(y)In', '(y)InIz', 'sAnA', '(y)Iver')
# Aorist by the proposal's rule: -Ar for most monosyllabic stems, -Ir for dur and consonant-final polysyllables,
# -r after a vowel
AORIST = {'aç': 'açar', 'kapat': 'kapatır', 'dur': 'durur', 'durdur': 'durdurur', 'başla': 'başlar',
          'bekle': 'bekler', 'geç': 'geçer', 'söyle': 'söyler'}


def allowed_forms(stem):
    single = [realize(stem, t) for t in SUFFIX_TEMPLATES]
    questions = [f'{base} {realize(base, particle)[len(base):]}'
                 for base in (AORIST[stem], realize(stem, '(y)Abilir')) for particle in ('mIsIn', 'mIsInIz')]
    return single + questions


GRAMMAR = {stem: allowed_forms(stem) for stem in LEMMAS}
GRAMMAR_FORMS = [(k, f) for k, stem in enumerate(LEMMAS) for f in GRAMMAR[stem]]
for stem, forms in GRAMMAR.items():
    print(f'{stem:6s} ->', ', '.join(forms))

team = set(held_out_forms())
ours = {f for forms in GRAMMAR.values() for f in forms[1:]}
assert sorted(f for f in team if ' ' not in f) == sorted(f for f in ours if ' ' not in f), 'single-word forms differ'
assert {f for f in ours if ' ' in f} <= team, 'a question form of the grammar is not in the team held-out list'
print(f'OK · {len(GRAMMAR_FORMS)} grammar forms; the {sum(" " not in f for f in ours)} single-word held-out forms '
      f'match the team rule exactly; the {sum(" " in f for f in ours)} question forms are the vowel-harmonic '
      f'members of its {sum(" " in f for f in team)} listed question spellings')

# %%
# Targets of the three configurations
def b0_class(label):
    return B0_LABELS.index(label)


def e2_class(label, group, lemma):
    if label in LEMMAS:
        return LEMMAS.index(label)
    if label == SILENCE:
        return 2 * K + 1
    if group == 'G2' and lemma in LEMMAS:                      # negated imperative -> its lemma's negation class
        return K + LEMMAS.index(lemma)
    return 2 * K


FRAMES = 49                                                    # E1 output frames per window (20 ms each)


def ctc_targets(words, frames=FRAMES):
    ids = [encode_word(w) for w in words]
    width = max(1, max(map(len, ids)))
    labels = np.zeros((len(ids), width), np.int32)
    for j, seq in enumerate(ids):
        labels[j, :len(seq)] = seq
    lengths = np.array([len(s) for s in ids], np.int32)
    feasible = np.array([len(s) + sum(a == b for a, b in zip(s, s[1:])) <= frames for s in ids])
    return labels, lengths, feasible


def add_targets(frame):
    frame['y10'] = [b0_class(l) for l in frame.label]
    frame['y18'] = [e2_class(l, g, m) for l, g, m in zip(frame.label, frame.alt_grup, frame.lemma)]
    frame['y'] = [LEMMAS.index(l) if l in LEMMAS else -1 for l in frame.label]      # lemma index, -1 = no command
    frame['word'] = ['' if l == SILENCE else normalize_word(f) for l, f in zip(frame.label, frame.form)]
    return frame


DF = add_targets(DF)
Y10, Y18, YL = DF.y10.to_numpy(), DF.y18.to_numpy(), DF.y.to_numpy()
CTC_LABELS, CTC_LENGTHS, CTC_OK = ctc_targets(DF.word)
CTC_LENGTHS = np.where(CTC_OK, CTC_LENGTHS, 0)                 # an unalignable word gets no CTC loss (weight 0)
held_words = {normalize_word(f) for f in ours}
assert not set(DF.word) & held_words, 'a held-out form occurs in train or dev'
assert not DF.alt_grup.isin(HELD_OUT_GROUPS).any(), 'a held-out group occurs in train or dev'
print('B0 classes (train):', dict(zip(B0_LABELS, np.bincount(Y10[TRAIN], minlength=len(B0_LABELS)).tolist())))
print('E2 negation classes (train):', dict(zip(E2_LABELS[K:2 * K], np.bincount(Y18[TRAIN], minlength=2 * K + 2)[K:2 * K].tolist())))
print(f'CTC targets: longest {CTC_LENGTHS.max()} letters; {int((~CTC_OK).sum())} words longer than {FRAMES} frames '
      f'(kept in the batches, zero CTC weight); no held-out form in train or dev')

# %% [markdown]
# ## 5. Synthetic clips (C3) and competing forms (C4)
#
# The 1,590 synthetic clips were made with text-to-speech for training only. B0r and E1r train without them; the
# sampler's class weights are recomputed on the remaining clips. The competing forms of E1c come from the train part
# only.

# %%
TTS = (DF.source == 'tts').to_numpy()
assert not (TTS & ~TRAIN).any(), 'a synthetic clip is outside the train part'
REAL_TRAIN_IDX = np.flatnonzero(TRAIN & ~TTS)


def tts_row(name, m):
    return {'class': name, 'train clips': int(m.sum()), 'synthetic (TTS)': int((m & TTS).sum()),
            'real': int((m & ~TTS).sum()), 'synthetic share': float((m & TTS).sum() / max(int(m.sum()), 1))}


rows = [tts_row(c, TRAIN & (DF.label == c).to_numpy()) for c in LEMMAS]
rows += [tts_row('all eight lemmas', TRAIN & DF.label.isin(LEMMAS).to_numpy()),
         tts_row(OTHER, TRAIN & (DF.label == OTHER).to_numpy()), tts_row('all train clips', TRAIN)]
display(Markdown('**Table 1.** Train clips with and without the synthetic ones (B0r and E1r train on the real clips).'))
display(pd.DataFrame(rows).set_index('class').style.format({'synthetic share': '{:.1%}'}))
print(f'{int(TTS.sum()):,} synthetic clips, all in train:',
      ', '.join(f'{w} ×{n}' for w, n in Counter(DF.word[TTS]).most_common()))

# Competing forms of E1c: per lemma, the most frequent G2 and G3 words of the train part that are no command form
EC = PROTOCOL['e1c']
COMMAND_WORDS = {normalize_word(f) for _, f in GRAMMAR_FORMS}
COMPETING, rows = {}, []
for stem in LEMMAS:
    sub = DF[TRAIN & DF.alt_grup.isin(EC['groups']).to_numpy() & (DF.lemma == stem).to_numpy()]
    counts = Counter(w for w in sub.word if w and w not in COMMAND_WORDS)
    counts = Counter({w: n for w, n in counts.items() if ctc_targets([w])[2][0]})   # alignable in 49 frames
    COMPETING[stem] = sorted(counts, key=lambda w: (-counts[w], w))[:EC['per_lemma']]
    rows.append({'lemma': stem, 'G2 + G3 train clips': len(sub), 'distinct words': len(counts),
                 'competing forms': len(COMPETING[stem]),
                 'clips covered': sum(counts[w] for w in COMPETING[stem]) / max(len(sub), 1),
                 'most frequent': ', '.join(COMPETING[stem][:6])})
COMP_FORMS = sorted({w for forms in COMPETING.values() for w in forms})
COMPETING_SHA = sha256_json(COMPETING)
assert not set(COMP_FORMS) & (COMMAND_WORDS | held_words), 'a competing form is a command form'
display(Markdown(f"**Table 2.** Competing forms of E1c (C4): up to {EC['per_lemma']} per lemma, "
                 f'{len(COMP_FORMS)} distinct words in all, chosen on train clips only.'))
display(pd.DataFrame(rows).set_index('lemma').style.format({'clips covered': '{:.1%}'}))

# %% [markdown]
# ## 6. Frontend and windows
#
# The step-1 frontend and stream windows: a one-second window every 100 ms, demo padding, no window scored below
# −65 dBFS. Each stream recording also gets an anonymous cluster number (its Common Voice speaker, or for ISSAI the
# recording itself) for the C1 interval.

# %%
FRONTEND = LogMelFrontend(cfg['frontend'])
FC = cfg['frontend']
WIN, HOP = FRONTEND.samples, round(STC['hop_s'] * SR)
LEAD, TAIL = WIN - HOP, WIN
MEL = tf.constant(FRONTEND.mel)
GAIN = float(10 ** (FC['input_gain_db'] / 20))
GATE_DBFS = -65.0


def logmel_tf(x):
    # x: (batch, 16000) float32 in [-1, 1]; the operations of LogMelFrontend.__call__, inside the graph
    x = tf.clip_by_value(x * GAIN, -1.0, 1.0)
    spec = tf.signal.stft(x, FRONTEND.window, FRONTEND.hop, fft_length=FC['fft_length'],
                          window_fn=tf.signal.hann_window, pad_end=False)
    mel = tf.linalg.matmul(tf.math.square(tf.abs(spec)), MEL)
    return tf.math.log(tf.maximum(mel, FC['log_floor']))[..., None]


def window_gate(P, starts):
    # PC demo rule (demo/engine.py): skip a window if its RMS is below -65 dBFS or its largest sample <= 1e-4
    blocks = P.reshape(-1, HOP)
    energy = np.concatenate([(blocks[i:i + 20000].astype(np.float64) ** 2).sum(1)
                             for i in range(0, len(blocks), 20000)]) / 32768.0 ** 2
    csum = np.concatenate([[0.0], np.cumsum(energy)])
    peak = np.lib.stride_tricks.sliding_window_view(blocks.max(1), WIN // HOP).max(1)
    b = starts // HOP
    rms = np.sqrt(np.maximum(csum[b + WIN // HOP] - csum[b], 0) / WIN)
    return (20 * np.log10(rms + 1e-12) >= GATE_DBFS) & (peak[b] / 32768.0 > 1e-4)


def prepare_streams(spcm, meta, keep):
    """Concatenate the selected recordings with demo padding; one row per 1-s window (hop 100 ms)."""
    rows = [r for r in meta if keep(r)]
    parts, starts, rec, t_end, targets, hard, offset = [], [], [], [], [], [], 0
    for i, r in enumerate(rows):
        x = spcm[r['bas_ornek']:r['bas_ornek'] + r['uzunluk']]
        total = LEAD + len(x) + TAIL
        total += (-total) % HOP
        padded = np.zeros(total, np.int16)
        padded[LEAD:LEAD + len(x)] = x
        w = np.arange((total - WIN) // HOP + 1)
        starts.append(offset + w * HOP)
        rec.append(np.full(len(w), i, np.int32))
        t_end.append((w + 1) * HOP / SR)                     # window end, in seconds from the recording start
        parts.append(padded)
        offset += total
        for bas, bit, form, group, lemma in r['hedefler']:
            item = (i, float(bas), float(bit), form, group, LEMMAS.index(lemma) if lemma in LEMMAS else -1)
            (targets if group in POSITIVE_GROUPS else hard).append(item)
    P = np.concatenate(parts) if parts else np.zeros(WIN, np.int16)
    starts = np.concatenate(starts) if starts else np.zeros(0, np.int64)
    return {'P': P, 'starts': starts, 'rec': np.concatenate(rec) if rec else np.zeros(0, np.int32),
            't_end': np.concatenate(t_end) if t_end else np.zeros(0), 'gate': window_gate(P, starts),
            'hours': sum(r['uzunluk'] for r in rows) / SR / 3600, 'recordings': len(rows),
            'source': [r['source'] for r in rows], 'targets': targets, 'hard': hard,
            # C1: duration of each recording and an anonymous cluster number (Common Voice speaker, else the recording)
            'rec_hours': np.array([r['uzunluk'] / SR / 3600 for r in rows]),
            'cluster': pd.factorize(np.array([('spk:' + r['speaker_id']) if r['speaker_id'] else
                                              ('rec:' + r['recording_id']) for r in rows], dtype=object))[0]}


def clip_set(pcm):
    P = np.ascontiguousarray(pcm).reshape(-1)
    starts = np.arange(len(pcm), dtype=np.int64) * WIN
    return {'P': P, 'starts': starts, 'gate': window_gate(P, starts)}


DEV_CLIPS = clip_set(PCM[DEV_IDX])
DEV_NEG = prepare_streams(DEV_SPCM, DEV_STREAMS, lambda r: r['tur'] == 'negatif')
DEV_POS = prepare_streams(DEV_SPCM, DEV_STREAMS, lambda r: r['tur'] == 'pozitif')

# Parity: graph frontend == LogMelFrontend, and a window cut from a padded stream == the same audio as a clip
sample = PCM[DEV_IDX[:64]].astype(np.float32) / 32768.0
parity = float(np.abs(FRONTEND(sample) - logmel_tf(tf.constant(sample)).numpy()).max())
view = np.lib.stride_tricks.sliding_window_view(DEV_NEG['P'], WIN)
w = DEV_NEG['starts'][len(DEV_NEG['starts']) // 2]
stream_parity = float(np.abs(FRONTEND(view[w].astype(np.float32) / 32768.0)
                             - logmel_tf(tf.constant(view[w:w + 1].astype(np.float32) / 32768.0)).numpy()[0]).max())
assert parity < 1e-3 and stream_parity < 1e-3, 'frontend mismatch'
print(f'OK · graph frontend vs LogMelFrontend: max |difference| {parity:.2e} (clips), {stream_parity:.2e} (stream window)')
print(f"dev negative streams: {DEV_NEG['recordings']:,} recordings, {DEV_NEG['hours']:.2f} h, "
      f"{len(DEV_NEG['starts']):,} windows, {DEV_NEG['gate'].mean():.0%} above the gate | dev clips above the gate: "
      f"{DEV_CLIPS['gate'].mean():.1%}")

# %% [markdown]
# ## 7. Models
#
# The step-1 DS-CNN encoder with the number of channels as a parameter. **B0w** is B0 with 94 channels in the stem
# and in all four blocks; the cell checks that its parameter count is within 1 % of E1's. B0r and E1r have the B0 and
# E1 architectures, and E1c is E1 itself.

# %%
L = tf.keras.layers
MC = cfg['model']


def encoder(inp, filters=None):
    # Identical layers to tkws_demo.model.build_model (Checkpoint 1) up to, not including, the global pooling;
    # filters=None keeps the configured 64 channels (B0w uses 94)
    reg = tf.keras.regularizers.l2(MC['weight_decay'])
    f = filters or MC['filters']
    x = L.Conv2D(f, (10, 4), strides=(2, 2), padding='same', kernel_regularizer=reg, name='stem')(inp)
    x = L.BatchNormalization(name='stem_bn')(x)
    x = L.ReLU(name='stem_relu')(x)
    x = L.Dropout(.2, name='stem_dropout')(x)
    for b in range(MC['blocks']):
        x = L.DepthwiseConv2D(3, padding='same', depthwise_regularizer=reg, name=f'dw_{b}')(x)
        x = L.BatchNormalization(name=f'dw_bn_{b}')(x)
        x = L.ReLU(name=f'dw_relu_{b}')(x)
        x = L.Conv2D(f, 1, padding='same', kernel_regularizer=reg, name=f'pw_{b}')(x)
        x = L.BatchNormalization(name=f'pw_bn_{b}')(x)
        x = L.ReLU(name=f'pw_relu_{b}')(x)
    return L.Dropout(.4, name='encoder_dropout')(x)


def build_classifier(n_classes, seed, name, filters=None):
    tf.keras.utils.set_random_seed(seed)
    inp = L.Input(shape=FRONTEND.shape, name='log_mel')
    x = encoder(inp, filters)
    x = L.AveragePooling2D((math.ceil(FRONTEND.shape[0] / 2), math.ceil(FRONTEND.shape[1] / 2)), name='global_pool')(x)
    out = L.Dense(n_classes, name='logits')(L.Flatten(name='flatten')(x))
    return tf.keras.Model(inp, out, name=name)


def build_ctc(seed, name='E1', reduce_channels=16, hidden=64):
    tf.keras.utils.set_random_seed(seed)
    reg = tf.keras.regularizers.l2(MC['weight_decay'])
    inp = L.Input(shape=FRONTEND.shape, name='log_mel')
    x = encoder(inp)                                                              # (49, 20, 64)
    x = L.Conv2D(reduce_channels, 1, kernel_regularizer=reg, name='ctc_reduce')(x)
    x = L.BatchNormalization(name='ctc_reduce_bn')(x)
    x = L.ReLU(name='ctc_reduce_relu')(x)
    x = L.Reshape((x.shape[1], x.shape[2] * reduce_channels), name='frames')(x)    # (49, 320)
    x = L.Dense(hidden, activation='relu', kernel_regularizer=reg, name='ctc_hidden')(x)
    out = L.Dense(N_CTC, kernel_regularizer=reg, name='letter_logits')(x)        # (49, 30)
    return tf.keras.Model(inp, out, name=name)


ARCH = {'B0': 'B0', 'E2': 'E2', 'E1': 'E1', 'B0w': 'B0', 'B0r': 'B0', 'E1r': 'E1', 'E1c': 'E1'}   # architecture family


def is_ctc(kind):
    return ARCH[kind] == 'E1'


def build(kind, seed):
    return {'B0': lambda: build_classifier(len(B0_LABELS), seed, 'B0'),
            'E2': lambda: build_classifier(len(E2_LABELS), seed, 'E2'),
            'E1': lambda: build_ctc(seed),
            'B0w': lambda: build_classifier(len(B0_LABELS), seed, 'B0w', filters=PROTOCOL['models']['B0w']['filters']),
            'B0r': lambda: build_classifier(len(B0_LABELS), seed, 'B0r'),
            'E1r': lambda: build_ctc(seed, name='E1r')}[kind]()


def count_macs(model):
    total = 0
    for layer in model.layers:
        kind, w = type(layer).__name__, layer.get_weights()
        if kind in {'Conv2D', 'DepthwiseConv2D'}:
            s = layer.output.shape
            total += int(s[1] * s[2] * np.prod(w[0].shape))
        elif kind == 'Dense':
            s = layer.output.shape
            total += (int(np.prod(s[1:-1])) if len(s) > 2 else 1) * int(np.prod(w[0].shape))
    return total


MODEL_INFO = pd.DataFrame([{'run': k, 'output': str(tuple(m.output.shape[1:])), 'parameters': m.count_params(),
                            'MACs per window': count_macs(m)}
                           for k, m in [(k, build(k, 42)) for k in ('B0', 'E2', 'E1', 'B0w', 'B0r', 'E1r')]]
                          ).set_index('run')
display(MODEL_INFO)
assert MODEL_INFO.loc['E1', 'output'] == f'({FRAMES}, {N_CTC})'
P_E1, P_B0W = MODEL_INFO.loc['E1', 'parameters'], MODEL_INFO.loc['B0w', 'parameters']
assert abs(P_B0W - P_E1) / P_E1 < 0.01, 'B0w is not parameter-matched to E1'
MACS = MODEL_INFO['MACs per window'] / 1e6
print(f'OK · B0w has {P_B0W:,} parameters, E1 {P_E1:,} ({(P_B0W - P_E1) / P_E1:+.2%}); multiply-accumulates per window: '
      f"B0w {MACS['B0w']:.1f} M, E1 {MACS['E1']:.1f} M, B0 {MACS['B0']:.1f} M")

# %% [markdown]
# ## 8. Scores, decisions and the operating point
#
# The step-1 code, with one addition for E1c. Its lemma scores are E1's, S_k = log P(best command form of lemma *k* |
# window), computed in float64 with the CTC forward algorithm; the best competing form gets a score C in the same way.
# The winner is the lemma with the highest S_k if that S_k is higher than C, and no command otherwise. A lemma fires
# if it is the winner, the window passes the gate and S_k reaches the lemma's threshold, as in step 1.

# %%
def log_softmax64(z):
    """float64 log-softmax that keeps resolution for the winning class (no saturation at p = 1)."""
    z = np.asarray(z, np.float64)
    top = z.argmax(-1)[..., None]
    m = np.take_along_axis(z, top, -1)
    e = np.exp(z - m)
    np.put_along_axis(e, top, 0.0, -1)
    return (z - m) - np.log1p(e.sum(-1, keepdims=True))      # (z - m) first: exactly 0 for the winning class


def _lse2(a, b):
    m, low = tf.maximum(a, b), tf.minimum(a, b)
    finite = tf.math.is_finite(m)
    m0 = tf.where(finite, m, tf.zeros_like(m))
    return tf.where(finite, m0 + tf.math.log1p(tf.exp(low - m0)), m)


def _lse3(a, b, c):
    m = tf.maximum(tf.maximum(a, b), c)
    finite = tf.math.is_finite(m)
    m0 = tf.where(finite, m, tf.zeros_like(m))
    ea, eb, ec = tf.exp(a - m0), tf.exp(b - m0), tf.exp(c - m0)
    a_top = a >= tf.maximum(b, c)
    b_top = tf.logical_and(tf.logical_not(a_top), b >= c)
    rest = tf.where(a_top, eb + ec, tf.where(b_top, ea + ec, ea + eb))      # the two terms that are not the maximum
    return tf.where(finite, m0 + tf.math.log1p(rest), m)


class GrammarScorer:
    """log P(form | window) of every grammar form by the CTC forward algorithm (float64), and S_k per lemma."""

    def __init__(self, forms, form_lemma):
        ids = [encode_word(f) for f in forms]
        F, S = len(ids), 2 * max(map(len, ids)) + 1
        ext = np.zeros((F, S), np.int32)
        for j, seq in enumerate(ids):
            ext[j, 1:2 * len(seq):2] = seq                     # blank, l1, blank, l2, ..., blank
        length = np.array([2 * len(s) + 1 for s in ids])
        state = np.arange(S)[None, :]
        skip = np.zeros((F, S), bool)
        skip[:, 2:] = (ext[:, 2:] != 0) & (ext[:, 2:] != ext[:, :-2])
        self.F, self.S = F, S
        self.ext = tf.constant(ext.reshape(-1))
        self.valid = tf.constant((state < length[:, None])[None])
        self.skip = tf.constant(skip[None])
        self.init = tf.constant(((state <= 1) & (state < length[:, None]))[None])
        self.last = tf.constant(np.arange(F) * S + length - 1), tf.constant(np.arange(F) * S + length - 2)
        self.form_lemma = np.asarray(form_lemma)
        self.fn = tf.function(self._forward, input_signature=[tf.TensorSpec([None, FRAMES, N_CTC], tf.float32)])

    def _forward(self, logits):
        z = tf.cast(logits, tf.float64)
        top = tf.equal(tf.range(N_CTC), tf.argmax(z, -1, output_type=tf.int32)[..., None])
        m = tf.reduce_max(z, -1, keepdims=True)
        e = tf.exp(z - m)
        logp = (z - m) - tf.math.log1p(tf.reduce_sum(tf.where(top, tf.zeros_like(e), e), -1, keepdims=True))
        n = tf.shape(z)[0]
        neg = tf.constant(-np.inf, tf.float64)
        pad1, pad2 = tf.fill([n, self.F, 1], neg), tf.fill([n, self.F, 2], neg)

        def emit(t):
            return tf.reshape(tf.gather(logp[:, t, :], self.ext, axis=1), [n, self.F, self.S])

        def step(t, alpha):
            a1 = tf.concat([pad1, alpha[:, :, :-1]], 2)
            a2 = tf.where(self.skip, tf.concat([pad2, alpha[:, :, :-2]], 2), neg)
            return t + 1, tf.where(self.valid, _lse3(alpha, a1, a2) + emit(t), neg)

        _, alpha = tf.while_loop(lambda t, a: t < FRAMES, step, (tf.constant(1), tf.where(self.init, emit(0), neg)))
        flat = tf.reshape(alpha, [n, self.F * self.S])
        return _lse2(tf.gather(flat, self.last[0], axis=1), tf.gather(flat, self.last[1], axis=1))

    def __call__(self, logits, batch=1024):
        parts = [self.fn(tf.convert_to_tensor(logits[i:i + batch], tf.float32)).numpy()
                 for i in range(0, len(logits), batch)]
        forms = np.concatenate(parts) if parts else np.zeros((0, self.F))
        score, best = np.full((len(forms), K), -np.inf), np.zeros((len(forms), K), np.int16)
        rows = np.arange(len(forms))
        for k in range(K):
            cols = np.flatnonzero(self.form_lemma == k)
            if not len(cols):
                continue
            j = cols[forms[:, cols].argmax(1)]
            score[:, k], best[:, k] = forms[rows, j], j
        return score, best


SCORER = GrammarScorer([normalize_word(f) for _, f in GRAMMAR_FORMS], [k for k, _ in GRAMMAR_FORMS])
# C4: one scorer over all competing forms; column 0 of its lemma scores is the best competing form of a window
COMP = GrammarScorer(COMP_FORMS, [0] * len(COMP_FORMS)) if COMP_FORMS else None
_FORWARD = {}


def forward_fn(model):
    if id(model) not in _FORWARD:
        @tf.function(input_signature=[tf.TensorSpec([None, WIN], tf.int16)])
        def forward(x):
            return model(logmel_tf(tf.cast(x, tf.float32) / 32768.0), training=False)
        _FORWARD[id(model)] = (model, forward)
    return _FORWARD[id(model)][1]


def score_windows(kind, model, P, starts, keep_raw=False):
    """Winner (lemma index, -1 = a non-command output won) and lemma log-scores (N, 8) of windows P[s:s+16000]."""
    view = np.lib.stride_tricks.sliding_window_view(P, WIN)
    fn, batch = forward_fn(model), (512 if is_ctc(kind) else 2048)
    winner, score, best, raws = [], [], [], []
    for a in range(0, len(starts), batch):
        raw = fn(tf.constant(view[starts[a:a + batch]])).numpy()
        if is_ctc(kind):
            s, b = SCORER(raw)
            if kind == 'E1c':                       # C4: the best command form must beat the best competing form
                comp = COMP(raw)[0][:, 0] if COMP is not None else np.full(len(s), -np.inf)
                winner.append(np.where(s.max(1) > comp, s.argmax(1), -1))
            else:
                winner.append(s.argmax(1))
            best.append(b)
        else:
            s = log_softmax64(raw)[:, :K]
            top = raw.argmax(1)
            winner.append(np.where(top < K, top, -1))
        score.append(s)
        if keep_raw:
            raws.append(raw)
    out = {'winner': np.concatenate(winner) if winner else np.zeros(0, int),
           'score': np.concatenate(score) if score else np.zeros((0, K))}
    if is_ctc(kind):
        out['best'] = np.concatenate(best) if best else np.zeros((0, K), np.int16)
    if keep_raw:
        out['raw'] = np.concatenate(raws)
    return out


def decide(out, gate, thresholds):
    """Per window: the lemma that fires, or -1."""
    w, th = out['winner'], np.asarray(thresholds, np.float64)
    ok = gate & (w >= 0)
    k = np.where(ok, w, 0)
    fire = ok & (out['score'][np.arange(len(k)), k] >= th[k])
    return np.where(fire, w, -1)


def stream_scores(kind, model, S):
    """Scores of the gated windows of a stream set, with each lemma's candidate windows in time order."""
    sel = np.flatnonzero(S['gate'])
    out = score_windows(kind, model, S['P'], S['starts'][sel])
    out.update(rec=S['rec'][sel], t_end=S['t_end'][sel], hours=S['hours'], S=S)
    out['cand'] = [np.flatnonzero(out['winner'] == k) for k in range(K)]
    return out


def refractory(idx, rec, t, gap=STC['refractory_s']):
    keep, last_r, last_t = [], -1, -np.inf
    for i in idx:
        if rec[i] != last_r or t[i] - last_t >= gap - 1e-9:
            keep.append(i)
            last_r, last_t = rec[i], t[i]
    return np.asarray(keep, np.int64)


def lemma_events(ws, k, theta):
    cand = ws['cand'][k]
    return refractory(cand[ws['score'][cand, k] >= theta], ws['rec'], ws['t_end'])


def calibrate_lemma(ws, k, budget):
    """Lowest threshold whose event count on these negative streams is <= budget, halfway between dev scores."""
    vals = np.unique(ws['score'][ws['cand'][k], k])
    vals = vals[np.isfinite(vals)]
    count = lambda th: len(lemma_events(ws, k, th))
    if len(vals) == 0:
        return -np.inf
    if count(vals[0]) <= budget:
        return float(vals[0])
    lo, hi = 0, len(vals)                       # count(vals[lo]) > budget; count(vals[hi]) <= budget (hi = len: none)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if count(vals[mid]) <= budget:
            hi = mid
        else:
            lo = mid
    upper = vals[hi] if hi < len(vals) else 0.0  # 0 = the largest possible log-score
    theta = 0.5 * (vals[lo] + upper)
    return float(theta if theta > vals[lo] else np.nextafter(vals[lo], np.inf))


def frr_threshold(out, gate, y, k, frr):
    """Highest threshold at which the dev recall of lemma k is at least 1 - frr."""
    s = np.where(gate & (out['winner'] == k), out['score'][:, k], -np.inf)[y == k]
    need = math.ceil((1 - frr) * len(s) - 1e-9)
    return float(np.sort(s)[::-1][need - 1]) if len(s) and need > 0 else -np.inf


def selection_score(out, gate, y, sc=PROTOCOL['selection']):
    """Mean over lemmas (>= min_positives) of the mean recall at clip false-accept rates 0..5 %."""
    neg, per = y < 0, {}
    for k in range(K):
        pos = y == k
        if pos.sum() < sc['min_positives']:
            continue
        s = np.where(gate & (out['winner'] == k), out['score'][:, k], -np.inf)
        ns = np.sort(s[neg])[::-1]
        recall = []
        for g in sc['fa_grid']:
            m = int(math.floor(g * len(ns) + 1e-9))
            bar = ns[m] if m < len(ns) else -np.inf
            recall.append(float(np.mean(s[pos] > bar)))
        per[LEMMAS[k]] = float(np.mean(recall))
    return (float(np.mean(list(per.values()))) if per else 0.0), per


def stream_hits(ws, events, S):
    """For every target word of positive streams: did an event of its lemma have a window overlapping it?"""
    by_key = defaultdict(list)
    for k, idx in enumerate(events):
        for i in idx:
            by_key[(int(ws['rec'][i]), k)].append(float(ws['t_end'][i]))
    return np.array([any(bas < t and t - STC['window_s'] < bit for t in by_key.get((r, k), ()))
                     for r, bas, bit, form, group, k in S['targets']], bool)


def thresholds_for(op, neg_ws, clip_out, clip_gate, clip_y):
    kind_, value = OPS[op]
    if kind_ == 'fa':
        budget = int(math.floor(value / K * neg_ws['hours'] + 1e-9))
        return [calibrate_lemma(neg_ws, k, budget) for k in range(K)], budget
    return [frr_threshold(clip_out, clip_gate, clip_y, k, value) for k in range(K)], None

# %% [markdown]
# ## 9. Training (B0w, B0r, E1r)
#
# The step-1 sampler, augmentation, losses, optimizer, epoch selection and early stopping. B0w trains on all train
# clips, so for a given seed its sampler draws the same clips as B0's did; B0r and E1r draw from the real clips only.

# %%
def sampling_weights(frame):
    # Equal total loss weight per class, then per other-class subgroup (tkws_demo.workflow.training_weights)
    keys = [(l, (g or 'unspecified') if l == OTHER else '') for l, g in zip(frame.label, frame.alt_grup)]
    counts = Counter(keys)
    groups = Counter(l for l, _ in counts)
    return np.array([len(keys) / (len(B0_LABELS) * groups[l] * counts[(l, g)]) for l, g in keys], np.float64)


class Sampler:
    # Systematic stratified sampling with importance correction (Checkpoint 2, AugmentedBatches.next_epoch)
    def __init__(self, y, seed, weights, batch):
        self.y, self.seed, self.batch, self.epoch = np.asarray(y), seed, batch, 0
        self.weights = np.asarray(weights, np.float64)
        self.p = self.weights / self.weights.sum()
        self.indices = np.arange(len(self.y))
        self.next_epoch()

    def __len__(self):
        return int(np.ceil(len(self.y) / self.batch))

    def next_epoch(self):
        self.epoch += 1
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(len(self.y))
        order = order[np.argsort(self.y[order], kind='stable')]
        cumulative = np.cumsum(self.p[order])
        cumulative[-1] = 1.0
        for start in range(0, len(self.y), self.batch):
            count = min(self.batch, len(self.y) - start)
            ids = order[np.searchsorted(cumulative, (np.arange(count) + rng.random()) / count, side='right')]
            rng.shuffle(ids)
            self.indices[start:start + count] = ids

    def ids(self, b):
        return self.indices[b * self.batch:(b + 1) * self.batch]

    def corrected(self, ids):
        return (self.weights[ids] / (len(self.y) * self.p[ids])).astype(np.float32)


TC = cfg['training']
NOISE_LEN = np.array([len(n) for n in NOISE], np.int32)
NOISE_BANK = np.zeros((len(NOISE), NOISE_LEN.max()), np.float32)
for i, n in enumerate(NOISE):
    NOISE_BANK[i, :len(n)] = n
NOISE_BANK_TF, NOISE_LEN_TF = tf.constant(NOISE_BANK), tf.constant(NOISE_LEN)


def augment(x, gen):
    """Gain, background noise and clipping on the waveform, then log-mel and SpecAugment (training rows only)."""
    n = tf.shape(x)[0]
    x = x * tf.pow(10.0, gen.uniform([n, 1], TC['gain_db'][0], TC['gain_db'][1]) / 20.0)
    use = gen.uniform([n, 1]) < TC['noise_probability']
    src = gen.uniform([n], 0, len(NOISE), dtype=tf.int32)
    span = tf.gather(NOISE_LEN_TF, src) - WIN + 1
    start = tf.minimum(tf.cast(gen.uniform([n]) * tf.cast(span, tf.float32), tf.int32), span - 1)
    pos = start[:, None] + tf.range(WIN)[None, :]
    bg = tf.gather_nd(NOISE_BANK_TF, tf.stack([tf.broadcast_to(src[:, None], tf.shape(pos)), pos], -1))
    rms = tf.maximum(tf.sqrt(tf.reduce_mean(x * x, 1, keepdims=True)), 1e-5)
    bg_rms = tf.maximum(tf.sqrt(tf.reduce_mean(bg * bg, 1, keepdims=True)), 1e-8)
    snr = gen.uniform([n, 1], TC['snr_db'][0], TC['snr_db'][1])
    x = tf.where(use, x + bg * (rms / bg_rms) * tf.pow(10.0, -snr / 20.0), x)
    f = logmel_tf(tf.clip_by_value(x, -1.0, 1.0))
    T, M = FRONTEND.shape[0], FRONTEND.shape[1]
    fill = tf.reduce_min(f, axis=[1, 2, 3], keepdims=True)
    tw = gen.uniform([n], 0, TC['time_mask_frames'] + 1, dtype=tf.int32)
    ts = tf.minimum(tf.cast(gen.uniform([n]) * tf.cast(T - tw + 1, tf.float32), tf.int32), T - tw)
    fw = gen.uniform([n], 0, TC['frequency_mask_bins'] + 1, dtype=tf.int32)
    fs = tf.minimum(tf.cast(gen.uniform([n]) * tf.cast(M - fw + 1, tf.float32), tf.int32), M - fw)
    t, m = tf.range(T)[None, :], tf.range(M)[None, :]
    tmask = (t >= ts[:, None]) & (t < (ts + tw)[:, None])
    fmask = (m >= fs[:, None]) & (m < (fs + fw)[:, None])
    return tf.where((tmask[:, :, None] | fmask[:, None, :])[..., None], fill, f)


Y_DEV = YL[DEV_IDX]


def train_rows(kind):
    """Rows of DF a run trains on: all train clips, or for B0r and E1r the train clips without the synthetic ones."""
    return REAL_TRAIN_IDX if kind in ('B0r', 'E1r') else TRAIN_IDX


def dev_loss(kind, raw):
    if is_ctc(kind):
        ok = CTC_OK[DEV_IDX]
        loss = tf.nn.ctc_loss(CTC_LABELS[DEV_IDX][ok], raw[ok], CTC_LENGTHS[DEV_IDX][ok],
                              np.full(int(ok.sum()), raw.shape[1], np.int32), logits_time_major=False, blank_index=0)
        return float(np.mean(loss.numpy()))
    y = (Y18 if kind == 'E2' else Y10)[DEV_IDX]
    return float(-np.mean(log_softmax64(raw)[np.arange(len(y)), y]))


def train_run(kind, seed):
    tf.keras.backend.clear_session()
    model = build(kind, seed)
    opt = tf.keras.optimizers.Adam(TR['learning_rate'])
    gen = tf.random.Generator.from_seed(seed)
    rows, ctc = train_rows(kind), is_ctc(kind)
    sampler = Sampler(Y10[rows], seed, sampling_weights(DF.iloc[rows]), TR['batch_size'])
    targets = tf.constant((Y18 if kind == 'E2' else Y10)[rows].astype(np.int32))
    labels = tf.constant(CTC_LABELS[rows])
    lengths = tf.constant(CTC_LENGTHS[rows])
    ctc_ok = CTC_OK[rows].astype(np.float32)

    @tf.function(input_signature=[tf.TensorSpec([None, WIN], tf.int16), tf.TensorSpec([None], tf.int32),
                                  tf.TensorSpec([None], tf.float32)])
    def step(x, ids, w):
        feats = augment(tf.cast(x, tf.float32) / 32768.0, gen)
        with tf.GradientTape() as tape:
            out = model(feats, training=True)
            if ctc:
                per = tf.nn.ctc_loss(tf.gather(labels, ids), out, tf.gather(lengths, ids),
                                     tf.fill([tf.shape(out)[0]], tf.shape(out)[1]), logits_time_major=False,
                                     blank_index=0)
            else:
                per = tf.keras.losses.sparse_categorical_crossentropy(tf.gather(targets, ids), out, from_logits=True)
            loss = tf.reduce_mean(per * w) + tf.add_n(model.losses)
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    history, best, best_weights, wait = [], -1.0, None, 0
    for epoch in range(1, TR['epochs_max'] + 1):
        t0, losses = time.time(), []
        for b in range(min(len(sampler), TR.get('steps_per_epoch') or len(sampler))):
            ids = sampler.ids(b)
            w = sampler.corrected(ids) * (ctc_ok[ids] if ctc else 1.0)
            losses.append(step(PCM[rows[ids]], ids.astype(np.int32), w.astype(np.float32)))
        sampler.next_epoch()
        out = score_windows(kind, model, DEV_CLIPS['P'], DEV_CLIPS['starts'], keep_raw=True)
        score, per = selection_score(out, DEV_CLIPS['gate'], Y_DEV)
        row = {'epoch': epoch, 'train_loss': float(np.mean([float(l) for l in losses])),
               'dev_loss': dev_loss(kind, out['raw']), 'selection_score': score, 'seconds': time.time() - t0,
               **{f'pAUC {l}': v for l, v in per.items()}}
        history.append(row)
        if score > best:
            best, best_weights, wait = score, model.get_weights(), 0
        else:
            wait += 1
        print(f"{kind} seed {seed} epoch {epoch:2d} | loss {row['train_loss']:.3f} dev {row['dev_loss']:.3f} | "
              f"selection {score:.3f} (best {best:.3f}) | {row['seconds']:.0f} s", flush=True)
        if wait >= TR['patience']:
            break
    model.set_weights(best_weights)
    hist = pd.DataFrame(history)
    return model, hist, int(hist.selection_score.idxmax() + 1)

# %% [markdown]
# ## 10. New runs, step-1 runs and E1c thresholds
#
# Every new run sets its thresholds on the dev streams and dev clips with the step-1 rules and is saved to
# `RUNS/runs/<model>/seed_<n>` (weights, history, thresholds; no audio). A saved run is loaded instead of retrained,
# so the cell can be resumed after a disconnect. The 25 step-1 runs are loaded and checked against the step-1 freeze
# record; their thresholds stay frozen. E1c sets new thresholds for each E1 run, because the competing forms take
# some windows away from the lemmas; they are saved to `RUNS/runs/E1c/seed_<n>` (the E1 weights are not copied).

# %%
def weights_sha(model):
    h = hashlib.sha256()
    for w in model.get_weights():
        h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()


def calibrate_run(kind, model):
    clip = score_windows(kind, model, DEV_CLIPS['P'], DEV_CLIPS['starts'])
    neg = stream_scores(kind, model, DEV_NEG)
    pos = stream_scores(kind, model, DEV_POS)
    thresholds, budgets = {}, {}
    for op in OPS:
        thresholds[op], budgets[op] = thresholds_for(op, neg, clip, DEV_CLIPS['gate'], Y_DEV)
    th = thresholds[PRIMARY_OP]
    dec = decide(clip, DEV_CLIPS['gate'], th)
    fa = [len(lemma_events(neg, k, th[k])) for k in range(K)]
    hits = stream_hits(pos, [lemma_events(pos, k, th[k]) for k in range(K)], DEV_POS)
    recall = {LEMMAS[k]: float(np.mean(dec[Y_DEV == k] == k)) if (Y_DEV == k).any() else np.nan for k in range(K)}
    return {'thresholds': thresholds, 'budgets': budgets,
            'dev': {'clip_recall': recall, 'clip_recall_macro': float(np.nanmean(list(recall.values()))),
                    'clip_fa_rate': float(np.mean(dec[Y_DEV < 0] >= 0)),
                    'stream_fa_per_lemma': fa, 'stream_fa_per_hour': sum(fa) / max(neg['hours'], 1e-9),
                    'stream_hours': neg['hours'], 'stream_recall': float(hits.mean()) if len(hits) else np.nan}}


def run_dir(kind, seed):
    return RUNS / 'runs' / kind / f'seed_{seed}'


def load_or_train(kind, seed):
    d = run_dir(kind, seed)
    if (d / 'summary.json').exists():
        summary = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
        if summary['protocol_sha256'] != RUN_PROTOCOL_SHA:
            raise RuntimeError(f'{d} was made under another protocol (e.g. a QUICK run). Use an empty TKWS_RUNS folder.')
        model = tf.keras.models.load_model(d / 'model.keras', compile=False)
        if weights_sha(model) != summary['weights_sha256']:
            raise RuntimeError(f'{d}: weights differ from the saved summary')
        return model, pd.read_csv(d / 'history.csv'), summary
    t0 = time.time()
    model, hist, best_epoch = train_run(kind, seed)
    cal = calibrate_run(kind, model)
    summary = {'kind': kind, 'seed': seed, 'best_epoch': best_epoch, 'epochs_run': int(len(hist)),
               'selection_score': float(hist.selection_score.max()), 'minutes': (time.time() - t0) / 60,
               'weights_sha256': weights_sha(model), 'protocol_sha256': RUN_PROTOCOL_SHA, **cal,
               'tensorflow': tf.__version__, 'gpu': bool(GPUS), 'quick': QUICK,
               'finished_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}
    d.mkdir(parents=True, exist_ok=True)
    model.save(d / 'model.keras')
    hist.to_csv(d / 'history.csv', index=False)
    (d / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    return model, hist, summary


def load_step1(kind, seed):
    """A frozen step-1 run, checked against the step-1 freeze record, and its saved summary."""
    d = S1['runs'] / kind / f'seed_{seed}'
    summary = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    model = tf.keras.models.load_model(d / 'model.keras', compile=False)
    frozen = S1_FREEZE['runs'][f'{kind}/seed_{seed}']
    if weights_sha(model) != frozen['weights_sha256'] or summary['weights_sha256'] != frozen['weights_sha256']:
        raise RuntimeError(f'{d}: weights differ from the step-1 freeze record')
    return model, summary


def load_or_calibrate_e1c(seed):
    """C4: thresholds of E1c on one frozen E1 run, set on dev with the step-1 rules (no training)."""
    d, base = run_dir('E1c', seed), S1_FREEZE['runs'][f'E1/seed_{seed}']
    if (d / 'summary.json').exists():
        summary = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
        if (summary['protocol_sha256'], summary['weights_sha256'], summary['competing_sha256']) != (
                RUN_PROTOCOL_SHA, base['weights_sha256'], COMPETING_SHA):
            raise RuntimeError(f'{d} was made under another protocol, E1 run or list of competing forms. '
                               'Use an empty TKWS_RUNS folder.')
        return summary
    t0, model = time.time(), S1_MODELS['E1', seed]
    clip = score_windows('E1c', model, DEV_CLIPS['P'], DEV_CLIPS['starts'])
    selection, _ = selection_score(clip, DEV_CLIPS['gate'], Y_DEV)
    cal = calibrate_run('E1c', model)
    summary = {'kind': 'E1c', 'seed': seed, 'base_run': f'E1/seed_{seed}', 'best_epoch': base['best_epoch'],
               'epochs_run': S1_SUMMARY['E1', seed]['epochs_run'], 'selection_score': selection,
               'minutes': (time.time() - t0) / 60, 'weights_sha256': base['weights_sha256'],
               'competing_sha256': COMPETING_SHA, 'protocol_sha256': RUN_PROTOCOL_SHA, **cal,
               'tensorflow': tf.__version__, 'gpu': bool(GPUS), 'quick': QUICK,
               'finished_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}
    d.mkdir(parents=True, exist_ok=True)
    (d / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    return summary


print(f"new runs: {', '.join(f'{k} x {len(SEEDS[k])} seeds' for k in KINDS) or 'none'} -> {RUNS / 'runs'}")
MODELS, HIST, SUMMARY = {}, {}, {}
for kind in KINDS:
    for seed in SEEDS[kind]:
        MODELS[kind, seed], HIST[kind, seed], SUMMARY[kind, seed] = load_or_train(kind, seed)
        s = SUMMARY[kind, seed]
        print(f"==> {kind} seed {seed}: epoch {s['best_epoch']} of {s['epochs_run']} | selection "
              f"{s['selection_score']:.3f} | dev clip recall {s['dev']['clip_recall_macro']:.3f} at {PRIMARY_OP} | "
              f"dev stream FA {sum(s['dev']['stream_fa_per_lemma'])} in {s['dev']['stream_hours']:.2f} h | "
              f"{s['minutes']:.1f} min\n", flush=True)

S1_MODELS, S1_SUMMARY = {}, {}
for kind in S1_KINDS:
    for seed in S1_SEEDS[kind]:
        S1_MODELS[kind, seed], S1_SUMMARY[kind, seed] = load_step1(kind, seed)
print(f"OK · {len(S1_MODELS)} step-1 runs loaded from {S1['runs']}; their weights match the step-1 freeze record")

if 'C4' in CHECKS:
    for seed in S1_SEEDS['E1']:
        SUMMARY['E1c', seed] = s = load_or_calibrate_e1c(seed)
        e1 = S1_SUMMARY['E1', seed]
        print(f"==> E1c seed {seed}: dev selection {s['selection_score']:.3f} (E1 {e1['selection_score']:.3f}) | "
              f"dev clip recall {s['dev']['clip_recall_macro']:.3f} (E1 {e1['dev']['clip_recall_macro']:.3f}) at "
              f"{PRIMARY_OP} | dev stream FA {sum(s['dev']['stream_fa_per_lemma'])} | {s['minutes']:.1f} min",
              flush=True)
DEV_KINDS = list(KINDS) + (['E1c'] if 'C4' in CHECKS else [])
ALL_KINDS = list(S1_KINDS) + DEV_KINDS
ALL_SEEDS = {**S1_SEEDS, **SEEDS, **({'E1c': S1_SEEDS['E1']} if 'C4' in CHECKS else {})}

# %%
def run_row(kind, seed, s):
    d = s['dev']
    return {'model': kind, 'seed': seed, 'selected epoch': s['best_epoch'], 'epochs run': s['epochs_run'],
            'dev selection score': s['selection_score'], 'dev clip recall (bare stems)': d['clip_recall_macro'],
            'dev clip FA (other, silence)': d['clip_fa_rate'], 'dev stream FA (count)': sum(d['stream_fa_per_lemma']),
            'dev stream FA/h': d['stream_fa_per_hour'], 'dev stream recall': d['stream_recall'],
            'minutes': s['minutes']}


DEV_SUMMARY = {**S1_SUMMARY, **SUMMARY}
DEV_RUNS = pd.DataFrame([run_row(k, s, DEV_SUMMARY[k, s]) for k in ALL_KINDS for s in ALL_SEEDS[k]]
                        ).set_index(['model', 'seed'])
cols = ['dev selection score', 'dev clip recall (bare stems)', 'dev clip FA (other, silence)', 'dev stream FA/h',
        'dev stream recall']
g = DEV_RUNS[cols].groupby(level='model', sort=False)
display(Markdown(f'**Table 3.** Mean ± standard deviation over seeds on dev at {PRIMARY_OP} (step-1 runs from their '
                 'saved summaries). Thresholds and epochs were chosen on dev, so these are development numbers.'))
display(pd.DataFrame({c: [f'{g.mean().loc[k, c]:.3f} ± {g.std(ddof=1).loc[k, c] if len(ALL_SEEDS[k]) > 1 else 0:.3f}'
                          for k in ALL_KINDS] for c in cols}, index=ALL_KINDS))
if DEV_KINDS:
    display(Markdown('**Table 4.** Every new run and every E1c calibration on dev.'))
    display(DEV_RUNS.loc[DEV_KINDS].style.format(precision=3))

FIG = RUNS / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
if KINDS:
    fig, axes = plt.subplots(len(KINDS), 2, figsize=(14, 3.0 * len(KINDS)), squeeze=False)
    for r, kind in enumerate(KINDS):
        for j, seed in enumerate(SEEDS[kind]):
            h, c = HIST[kind, seed], plt.cm.tab10(j % 10)
            axes[r, 0].plot(h.epoch, h.train_loss, c=c, ls='--', lw=.8)
            axes[r, 0].plot(h.epoch, h.dev_loss, c=c, lw=1.2, label=f'seed {seed}')
            axes[r, 1].plot(h.epoch, h.selection_score, c=c, lw=1.2)
            axes[r, 1].axvline(SUMMARY[kind, seed]['best_epoch'], c=c, lw=.6, alpha=.6)
        axes[r, 0].set(title=f"{kind}: {'CTC' if is_ctc(kind) else 'cross-entropy'} loss (dashed train, solid dev)",
                       xlabel='epoch')
        axes[r, 1].set(title=f'{kind}: dev selection score (mean recall at clip FA 0-5 %); lines mark kept epochs',
                       xlabel='epoch', ylim=(0, 1.02))
        axes[r, 0].legend(fontsize=7, ncol=5)
    plt.tight_layout()
    plt.savefig(FIG / 'learning_curves_step2.png', dpi=160, bbox_inches='tight')
    plt.show()

# %% [markdown]
# ## 11. Freeze record
#
# Written once, after every new run is trained and every E1c threshold is set, and before the test archive is
# loaded. It stores the step-2 protocol and its hash, the hash of the step-1 freeze record, the competing forms, and
# for every new run and E1c calibration the hash of the weights and all thresholds. Part B uses only these thresholds
# and the frozen step-1 ones, and checks every model against its hash. One record is written for each set of checks
# (`TKWS_S2_CHECKS`), so a later pass with more checks gets a record of its own. Send the printed SHA-256 to the
# advisor (or commit it) before opening the test.

# %%
FREEZE_PATH = RUNS / f"dondurma_kaydi_s2_{''.join(CHECKS)}.json"
record = {
    'study': PROTOCOL['study'], 'protocol': PROTOCOL, 'protocol_sha256': PROTOCOL_SHA,
    'run_protocol_sha256': RUN_PROTOCOL_SHA, 'step1_freeze_sha256': S1_FREEZE_SHA,
    'development_archive_sha256': S1_FREEZE['development_archive_sha256'],
    'test_archive_sha256': S1_FREEZE['test_archive_sha256'],
    'competing_forms': COMPETING if 'C4' in CHECKS else None,
    'competing_forms_sha256': COMPETING_SHA if 'C4' in CHECKS else None,
    'runs': {f'{k}/seed_{s}': {'weights_sha256': SUMMARY[k, s]['weights_sha256'], 'best_epoch': SUMMARY[k, s]['best_epoch'],
                               'dev_selection_score': SUMMARY[k, s]['selection_score'],
                               'thresholds': SUMMARY[k, s]['thresholds'],
                               **({'base_run': SUMMARY[k, s]['base_run']} if k == 'E1c' else {})}
             for k in DEV_KINDS for s in ALL_SEEDS[k]},
    'environment': {'tensorflow': tf.__version__, 'python': platform.python_version(), 'gpu': bool(GPUS),
                    'repository_revision': rev},
}
if FREEZE_PATH.exists():
    frozen = json.loads(FREEZE_PATH.read_text(encoding='utf-8'))
    same = all(frozen.get(key) == record[key] for key in ('protocol_sha256', 'step1_freeze_sha256', 'runs'))
    print('freeze record already exists, written', frozen['written_utc'], '| this session',
          'matches it' if same else 'DIFFERS from it: do not open the test with these runs')
else:
    record['written_utc'] = time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())
    FREEZE_PATH.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    print('freeze record written', record['written_utc'], 'UTC')
FREEZE_SHA = sha256_file(FREEZE_PATH)
print(f'{FREEZE_PATH} | SHA-256 {FREEZE_SHA}')

# %% [markdown]
# # Part B · The exploratory test pass
#
# ## 12. Opening the test again (exploratory)
#
# Set `TEST_OPEN = True` below only when the freeze record of Section 11 is written. The cell asks for
# `TKWS_S1_test.zip` (upload it to `/content`), checks its SHA-256 against the step-1 freeze record and every model
# against the two freeze records, and appends the time of opening to the step-1 log `test_acildi.json`, with a copy
# next to the step-2 freeze record. The step-1 runs are scored again first, and their decisions are compared with the
# saved step-1 results.

# %%
TEST_OPEN = False          # <- set to True for the exploratory test pass (after the freeze record of Section 11)
TEST_OPEN = TEST_OPEN or bool(int(os.environ.get('TKWS_TEST_OPEN', '0')))
TEST_ZIP = Path(os.environ.get('TKWS_TEST_ZIP', '/content/TKWS_S1_test.zip'))
OUT = RUNS / (f"test_results_s2_{''.join(CHECKS)}" + ('_QUICK' if QUICK else ''))

if not TEST_OPEN:
    display(Markdown('**The test is closed.** Every number above comes from dev data. Part B runs only after '
                     '`TEST_OPEN = True`.'))
else:
    frozen = json.loads(FREEZE_PATH.read_text(encoding='utf-8'))
    if frozen['protocol_sha256'] != PROTOCOL_SHA or frozen['step1_freeze_sha256'] != sha256_file(S1['freeze']):
        raise RuntimeError('The protocol or the step-1 freeze record differs from the step-2 freeze record.')
    if not TEST_ZIP.exists():
        raise FileNotFoundError(f'Upload TKWS_S1_test.zip to {TEST_ZIP.parent} now (Files panel), then run this cell again.')
    if sha256_file(TEST_ZIP) != S1_FREEZE['test_archive_sha256']:
        raise ValueError('This file is not the test archive recorded when the data were cut.')
    for key, run in S1_FREEZE['runs'].items():
        kind, seed = key.split('/seed_')
        if weights_sha(S1_MODELS[kind, int(seed)]) != run['weights_sha256']:
            raise RuntimeError(f'{key}: model differs from the step-1 freeze record')
    for key, run in frozen['runs'].items():
        kind, seed = key.split('/seed_')
        if weights_sha(S1_MODELS['E1', int(seed)] if kind == 'E1c' else MODELS[kind, int(seed)]) != run['weights_sha256']:
            raise RuntimeError(f'{key}: model differs from the step-2 freeze record')
    log = json.loads(S1['opened'].read_text(encoding='utf-8')) if S1['opened'].exists() else []
    print('earlier openings of the test:',
          ', '.join(f"{e['opened_utc']} UTC ({e.get('study', 'step 1')})" for e in log) or 'none')
    log.append({'opened_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()),
                'study': f"step 2, exploratory ({', '.join(CHECKS)})", 'freeze_sha256': FREEZE_SHA,
                'step1_freeze_sha256': S1_FREEZE_SHA, 'quick': QUICK})
    for path in (S1['opened'], RUNS / 'test_acildi.json'):
        try:
            path.write_text(json.dumps(log, indent=1), encoding='utf-8')
        except OSError as error:
            print(f'WARNING: could not write {path}: {error}')
    TH = {(k, int(s)): {op: np.array(v, np.float64) for op, v in run['thresholds'].items()}
          for runs in (S1_FREEZE['runs'], frozen['runs']) for key, run in runs.items() for k, s in [key.split('/seed_')]}

    TEST_DIR, TEST_AUDIT = open_archive(TEST_ZIP, 'TKWS_S1_test')
    TPCM, TDF = load_clips(TEST_DIR)
    TDF = add_targets(TDF)
    T_SPCM, T_STREAMS = load_streams(TEST_DIR)
    TEST_CLIPS = clip_set(TPCM)
    TEST_NEG = {'Common Voice': prepare_streams(T_SPCM, T_STREAMS, lambda r: r['tur'] == 'negatif' and r['split'] == 'test'),
                'ISSAI': prepare_streams(T_SPCM, T_STREAMS, lambda r: r['tur'] == 'negatif' and r['split'] == 'test_issai')}
    TEST_POS = prepare_streams(T_SPCM, T_STREAMS, lambda r: r['tur'] == 'pozitif')
    print(f"OK · test: {len(TDF):,} clips, {len(T_STREAMS):,} stream recordings "
          f"({TEST_NEG['Common Voice']['hours']:.2f} h + {TEST_NEG['ISSAI']['hours']:.2f} h negative, from "
          f"{len(np.unique(TEST_NEG['Common Voice']['cluster']))} Common Voice speakers and "
          f"{TEST_NEG['ISSAI']['recordings']} ISSAI recordings)")

# %% [markdown]
# ### 12.1 Scoring every run on the test part
#
# Each run's test clips and stream windows are scored once with its frozen thresholds: the 25 step-1 runs, the new
# runs and E1c. Besides the step-1 outputs, every run keeps its false accepts per negative-stream recording at
# F\* (for C1). The step-1 runs must give the decisions saved by the step-1 notebook.

# %%
def test_run(kind, seed, model, th):
    clip = score_windows(kind, model, TEST_CLIPS['P'], TEST_CLIPS['starts'])
    res = {'dec': {op: decide(clip, TEST_CLIPS['gate'], th[op]) for op in OPS}}
    if is_ctc(kind):
        res['best_form'] = clip['best'][np.arange(len(TDF)), np.maximum(TDF.y.to_numpy(), 0)]
    res['fa'], res['fa_rec'], res['attribution'] = {}, {}, Counter()
    for name, S in TEST_NEG.items():
        ws = stream_scores(kind, model, S)
        res['fa'][name] = {op: [len(lemma_events(ws, k, th[op][k])) for k in range(K)] for op in OPS}
        events = [lemma_events(ws, k, th[PRIMARY_OP][k]) for k in range(K)]
        res['fa_rec'][name] = np.bincount(ws['rec'][np.concatenate(events)], minlength=S['recordings'])    # C1
        hard = defaultdict(list)
        for r, bas, bit, form, group, k in S['hard']:
            hard[r].append((bas, bit, group, k))
        for k in range(K):
            for i in events[k]:
                t, words = float(ws['t_end'][i]), hard.get(int(ws['rec'][i]), [])
                over = [(g, kk) for bas, bit, g, kk in words if bas < t and t - STC['window_s'] < bit]
                same = [g for g, kk in over if kk == k]
                res['attribution'][('same-verb ' + min(same, key=('G2', 'G3', 'G4a').index)) if same else
                                   'other verb\'s hard negative' if over else 'no listed word'] += 1
    pos = stream_scores(kind, model, TEST_POS)
    res['stream_hits'] = stream_hits(pos, [lemma_events(pos, k, th[PRIMARY_OP][k]) for k in range(K)], TEST_POS)
    return res


def token_frame(frame):
    t = pd.DataFrame({'lemma': frame.y.to_numpy(), 'group': frame.alt_grup.to_numpy(), 'source': frame.source.to_numpy(),
                      'form': frame.word.to_numpy()})
    t['family'] = [FAMILY.get(g, 'negative') for g in t.group]
    t['cluster'] = pd.factorize(np.where(frame.speaker_id != '', 'spk:' + frame.speaker_id, 'rec:' + frame.recording_id))[0]
    t['cv_speaker'] = np.where(frame.speaker_id != '', t.cluster, -1)
    return t


def hits(kind, op, mask, seeds=None):
    # token x seed matrix: the token's own lemma fired
    y = TOK.lemma.to_numpy()[mask]
    return np.stack([(TEST[kind, s]['dec'][op][mask] == y) for s in (ALL_SEEDS[kind] if seeds is None else seeds)],
                    1).astype(float)


def pooled_recall(hit_mean):
    return float(np.mean(hit_mean)) if len(hit_mean) else np.nan


def macro_recall(hit_mean, lemma):
    per = [hit_mean[lemma == k].mean() for k in range(K) if (lemma == k).any()]
    return float(np.mean(per)) if per else np.nan


def cluster_bootstrap(hit_means, lemma, cluster, B, seed, pooled=True):
    """Paired cluster bootstrap of held-out recall: {kind: (B,) array}. pooled=True gives recall over all tokens
    (the primary endpoint); pooled=False the mean of the per-lemma recalls (macro). The same seed draws the same
    resamples in both."""
    ids, cid = np.unique(cluster, return_inverse=True)
    C = len(ids)
    N = np.zeros((C, K))
    np.add.at(N, (cid, lemma), 1)
    H = {}
    for kind, h in hit_means.items():
        H[kind] = np.zeros((C, K))
        np.add.at(H[kind], (cid, lemma), h)
    W = np.random.default_rng(seed).multinomial(C, np.full(C, 1 / C), size=B).astype(float)
    n = W @ N
    with np.errstate(invalid='ignore', divide='ignore'):
        if pooled:
            return {kind: (W @ h).sum(1) / n.sum(1) for kind, h in H.items()}
        return {kind: np.nanmean(np.where(n > 0, (W @ h) / n, np.nan), 1) for kind, h in H.items()}


def macro_f1(y, pred):
    yt, yp = np.where(y < 0, K, y), np.where(pred < 0, K, pred)
    cm = np.zeros((K + 1, K + 1))
    np.add.at(cm, (yt, yp), 1)
    present = [c for c in range(K + 1) if cm[c].sum() + cm[:, c].sum() > 0]     # classes in truth or decisions
    return float(np.mean([2 * cm[c, c] / (cm[c].sum() + cm[:, c].sum()) for c in present]))


def poisson_ci(n, exposure, alpha=.05):
    lo = stats.chi2.ppf(alpha / 2, 2 * n) / 2 if n > 0 else 0.0
    return lo / exposure, stats.chi2.ppf(1 - alpha / 2, 2 * n + 2) / 2 / exposure


def fa_bootstrap(counts, B, seed):
    """C1: {run: {stream set: false accepts per recording}} -> {run: (B,) FA/h}. Clusters (Common Voice speakers,
    ISSAI recordings) are drawn with replacement within each stream set; every run uses the same draws."""
    rng = np.random.default_rng(seed)
    hours, events = np.zeros(B), {r: np.zeros(B) for r in counts}
    for name, S in TEST_NEG.items():
        C = len(np.unique(S['cluster']))
        if C == 0:
            continue
        W = rng.multinomial(C, np.full(C, 1 / C), size=B).astype(float)
        hours += W @ np.bincount(S['cluster'], weights=S['rec_hours'], minlength=C)
        for r, c in counts.items():
            events[r] += W @ np.bincount(S['cluster'], weights=c[name], minlength=C)
    with np.errstate(invalid='ignore', divide='ignore'):
        return {r: e / hours for r, e in events.items()}


if TEST_OPEN:
    TEST = {}
    for kind in ALL_KINDS:
        for seed in ALL_SEEDS[kind]:
            t0 = time.time()
            model = (S1_MODELS['E1', seed] if kind == 'E1c' else
                     S1_MODELS[kind, seed] if kind in S1_KINDS else MODELS[kind, seed])
            TEST[kind, seed] = test_run(kind, seed, model, TH[kind, seed])
            fa = sum(sum(v[PRIMARY_OP]) for v in TEST[kind, seed]['fa'].values())
            print(f'{kind} seed {seed}: scored in {time.time() - t0:.0f} s | {fa} test stream false accepts at {PRIMARY_OP}',
                  flush=True)

    saved = S1['results'] / 'per_token_decisions.npz'
    if saved.exists():
        z = np.load(saved)
        agree = {(k, s): float(np.mean(z[f'{k}_seed{s}'] == np.stack([TEST[k, s]['dec'][op]
                                                                      for op in z['operating_points']])))
                 for k in S1_KINDS for s in S1_SEEDS[k]}
        print(f'step-1 runs: decisions on all {len(TDF):,} test clips at all {len(OPS)} operating points identical to '
              f'{saved.name} for {sum(v == 1.0 for v in agree.values())} of {len(agree)} runs '
              f'(lowest agreement {min(agree.values()):.4%})')
    else:
        print(f'note: {saved} not found, so the recomputed step-1 decisions were not compared with the saved ones')
    hours_total = sum(S['hours'] for S in TEST_NEG.values())
    saved = S1['results'] / 'table10.csv'
    if saved.exists():
        before = pd.read_csv(saved, index_col=0)['test FA/h (streams)']
        now = {k: np.mean([sum(TEST[k, s]['fa_rec'][n].sum() for n in TEST_NEG) for s in S1_SEEDS[k]]) / hours_total
               for k in S1_KINDS}
        print(f'step-1 test FA/h at {PRIMARY_OP}, saved Table 10 / recomputed:',
              ', '.join(f'{k} {before[k]:.3f} / {now[k]:.3f}' for k in S1_KINDS))

# %% [markdown]
# ### 12.2 C1 · Test FA/h per seed, with an interval that respects the shared audio
#
# Every seed is scored on the same test streams, so the false accepts of different seeds are not independent counts.
# Each run's FA/h is shown on its own, and the interval of a model's mean over seeds comes from resampling the audio:
# Common Voice speakers (with all their stream recordings) and ISSAI recordings are drawn with replacement within each
# corpus, and every run is evaluated on the same draws. The exact Poisson interval of the step-1 Table 14, which
# treated the false accepts of all seeds as independent, is shown for comparison.

# %%
if TEST_OPEN:
    B, BSEED = PROTOCOL['test']['bootstrap_resamples'], PROTOCOL['test']['bootstrap_seed']
    RUNS_ALL = [(k, s) for k in ALL_KINDS for s in ALL_SEEDS[k]]
    FA_COUNT = {(k, s): int(sum(TEST[k, s]['fa_rec'][n].sum() for n in TEST_NEG)) for k, s in RUNS_ALL}
    FA_RUN = {r: FA_COUNT[r] / hours_total for r in RUNS_ALL}
    FA_BOOT = fa_bootstrap({r: TEST[r]['fa_rec'] for r in RUNS_ALL}, B, BSEED)
    rows, per_run = [], []
    for kind in ALL_KINDS:
        seeds = ALL_SEEDS[kind]
        values = np.array([FA_RUN[kind, s] for s in seeds])
        lo, hi = np.nanpercentile(np.mean([FA_BOOT[kind, s] for s in seeds], 0), [2.5, 97.5])
        plo, phi = poisson_ci(sum(FA_COUNT[kind, s] for s in seeds), hours_total * len(seeds))
        rows.append({'model': kind, 'seeds': len(seeds), 'test FA/h, mean over seeds': values.mean(),
                     '95% interval, resampling speakers and recordings': f'[{lo:.2f}, {hi:.2f}]',
                     'lowest–highest seed': f'{values.min():.2f}–{values.max():.2f}',
                     'SD over seeds': values.std(ddof=1) if len(seeds) > 1 else 0.0,
                     'step-1 exact Poisson interval (seeds as independent)': f'[{plo:.2f}, {phi:.2f}]'})
        for s in seeds:
            slo, shi = np.nanpercentile(FA_BOOT[kind, s], [2.5, 97.5])
            per_run.append({'model': kind, 'seed': s,
                            **{f'false accepts, {n}': int(TEST[kind, s]['fa_rec'][n].sum()) for n in TEST_NEG},
                            'test FA/h': FA_RUN[kind, s], '95% interval': f'[{slo:.2f}, {shi:.2f}]'})
    FA_TABLE = pd.DataFrame(rows).set_index('model')
    FA_RUNS = pd.DataFrame(per_run).set_index(['model', 'seed'])
    title = 'QUICK SMOKE TEST: NOT RESULTS. ' if QUICK else 'Exploratory. '
    display(Markdown(f'**{title}Table 5 (C1).** Test FA/h at {PRIMARY_OP} (thresholds set on dev) per model: mean over '
                     f'seeds with a 95% interval from {B:,} resamples of the test negative streams '
                     f'({hours_total:.2f} h).'))
    display(FA_TABLE.style.format(precision=3))
    display(Markdown(f'**{title}Table 6 (C1).** Test FA/h of every run with its own 95% interval.'))
    display(FA_RUNS.style.format(precision=3))

# %% [markdown]
# ### 12.3 Recall of every model and the paired differences (C2–C4)
#
# The step-1 definitions: each held-out token's result is averaged over the seeds of a model, then over all held-out
# tokens (pooled); the macro average takes the mean over lemmas. Intervals come from paired cluster-bootstrap
# resamples, one set of resamples for all models. For the synthetic-data ablation, B0 and E1 are restricted to the
# seeds of B0r and E1r, so that each difference compares the same seeds.

# %%
if TEST_OPEN:
    TOK = token_frame(TDF)
    HELD = TOK.group.isin(HELD_OUT_GROUPS).to_numpy()
    SEEN = (TOK.group == 'G1').to_numpy()
    lemma_h, cluster_h = TOK.lemma.to_numpy()[HELD], TOK.cluster.to_numpy()[HELD]
    lemma_s, cluster_s = TOK.lemma.to_numpy()[SEEN], TOK.cluster.to_numpy()[SEEN]

    def seed_label(kind, which):
        return kind if which == 'all' else f'{kind} (seeds {which[0]}–{which[-1]})'

    GROUPS_OF = {k: (k, ALL_SEEDS[k]) for k in ALL_KINDS}       # label -> (model, seeds)
    for a, b_, which, _ in PROTOCOL['test']['differences']:
        for k in (a, b_):
            if which != 'all':
                GROUPS_OF[seed_label(k, which)] = (k, [s for s in ALL_SEEDS[k] if s in which])
    HIT = {lab: hits(k, PRIMARY_OP, HELD, s).mean(1) for lab, (k, s) in GROUPS_OF.items()}
    HIT_SEEN = {lab: hits(k, PRIMARY_OP, SEEN, s).mean(1) for lab, (k, s) in GROUPS_OF.items()}
    BOOT = cluster_bootstrap(HIT, lemma_h, cluster_h, B, BSEED)
    BOOT_MACRO = cluster_bootstrap(HIT, lemma_h, cluster_h, B, BSEED, pooled=False)
    BOOT_SEEN = cluster_bootstrap(HIT_SEEN, lemma_s, cluster_s, B, BSEED)

    def family_recall(kind, fam):
        m = HELD & (TOK.family == fam).to_numpy()
        return pooled_recall(hits(kind, PRIMARY_OP, m).mean(1)) if m.any() else np.nan

    def ci(boot, lab, fmt='{:.3f}'):
        lo, hi = np.nanpercentile(boot[lab], [2.5, 97.5])
        return '[' + fmt.format(lo) + ', ' + fmt.format(hi) + ']'

    g2 = (TOK.group == 'G2').to_numpy()
    rows = []
    for kind in ALL_KINDS:
        f1 = [macro_f1(TOK.lemma.to_numpy(), TEST[kind, s]['dec'][PRIMARY_OP]) for s in ALL_SEEDS[kind]]
        g2_fa = [np.mean(TEST[kind, s]['dec'][PRIMARY_OP][g2] >= 0) for s in ALL_SEEDS[kind]] if g2.any() else [np.nan]
        rows.append({'model': kind, 'step': 'step 1 (scored again)' if kind in S1_KINDS else 'step 2',
                     'seeds': len(ALL_SEEDS[kind]),
                     'parameters': int(MODEL_INFO.loc['E1' if kind == 'E1c' else kind, 'parameters']),
                     'held-out recall': f'{pooled_recall(HIT[kind]):.3f} {ci(BOOT, kind)}',
                     'held-out recall, macro over lemmas': f'{macro_recall(HIT[kind], lemma_h):.3f} {ci(BOOT_MACRO, kind)}',
                     'H1 recall': family_recall(kind, 'H1'), 'H2 recall': family_recall(kind, 'H2'),
                     'seen-form recall': f'{pooled_recall(HIT_SEEN[kind]):.3f} {ci(BOOT_SEEN, kind)}',
                     'negation false accepts (G2 clips)': float(np.mean(g2_fa)),
                     'test FA/h': FA_TABLE.loc[kind, 'test FA/h, mean over seeds'],
                     'macro-F1': f'{np.mean(f1):.3f} ± {np.std(f1, ddof=1) if len(f1) > 1 else 0:.3f}'})
    MAIN = pd.DataFrame(rows).set_index('model')

    rows = []
    for a, b_, which, check in PROTOCOL['test']['differences']:
        la, lb = seed_label(a, which), seed_label(b_, which)
        row = {'comparison': f'{a} − {b_}', 'check': check,
               'seeds': 'all' if which == 'all' else f'{which[0]}–{which[-1]}'}
        for name, hit, boot in (('held-out', HIT, BOOT), ('seen-form', HIT_SEEN, BOOT_SEEN)):
            d = boot[la] - boot[lb]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            row.update({f'{name} recall, first': pooled_recall(hit[la]), f'{name} recall, second': pooled_recall(hit[lb]),
                        f'{name} difference': pooled_recall(hit[la]) - pooled_recall(hit[lb]),
                        f'{name} 95% interval': f'[{lo:+.3f}, {hi:+.3f}]'})
        row['test FA/h, first / second'] = (f'{np.mean([FA_RUN[a, s] for s in GROUPS_OF[la][1]]):.2f} / '
                                            f'{np.mean([FA_RUN[b_, s] for s in GROUPS_OF[lb][1]]):.2f}')
        rows.append(row)
    DIFF = pd.DataFrame(rows).set_index('comparison') if rows else pd.DataFrame()
    display(Markdown(f'**{title}Table 7.** Every model on the test at {PRIMARY_OP} (mean over seeds; 95% '
                     f'cluster-bootstrap intervals, {B:,} resamples). The step-1 rows recompute Table 10 of step 1.'))
    display(MAIN.style.format(precision=3))
    if len(DIFF):
        display(Markdown(f'**{title}Table 8.** Paired differences (first − second) in held-out and seen-form recall '
                         'with 95% cluster-bootstrap intervals.'))
        display(DIFF.T.style.format(precision=3))

# %% [markdown]
# ### 12.4 Recall per lemma and false accepts by group
#
# Recall per lemma for held-out and seen forms; the share of test clips of each negative group that fire any lemma;
# test stream false accepts by the word under the window; stream-level recall of the positive streams.

# %%
if TEST_OPEN:
    rows = []
    for k_i, lemma in enumerate(LEMMAS):
        for fam, m0 in (('held-out', HELD), ('seen (bare stem)', SEEN)):
            m = m0 & (TOK.lemma == k_i).to_numpy()
            rows.append({'lemma': lemma, 'forms': fam, 'tokens': int(m.sum()),
                         **{k: hits(k, PRIMARY_OP, m).mean() if m.any() else np.nan for k in ALL_KINDS}})
    PER_LEMMA = pd.DataFrame(rows).set_index(['lemma', 'forms'])
    display(Markdown(f'**{title}Table 9.** Recall per lemma at {PRIMARY_OP} (mean over seeds).'))
    display(PER_LEMMA.style.format(precision=3, na_rep='–'))

    groups_t = np.array([g for _, _, _, _, g, _ in TEST_POS['targets']])
    rows = []
    for kind in ALL_KINDS:
        row = {'model': kind}
        for g in NEG_GROUPS:
            m = (TOK.group == g).to_numpy()
            if m.any():
                row[f'{GROUP_NAMES[g]} clips (n={m.sum()})'] = float(np.mean(
                    [np.mean(TEST[kind, s]['dec'][PRIMARY_OP][m] >= 0) for s in ALL_SEEDS[kind]]))
        att = sum((TEST[kind, s]['attribution'] for s in ALL_SEEDS[kind]), Counter())
        row.update({f'stream FA per seed: {a}': v / len(ALL_SEEDS[kind]) for a, v in sorted(att.items())})
        hits_s = np.mean([TEST[kind, s]['stream_hits'] for s in ALL_SEEDS[kind]], 0)
        for fam, gs in (('held-out', HELD_OUT_GROUPS), ('seen', ('G1',))):
            m = np.isin(groups_t, gs)
            row[f'stream recall, {fam} (n={m.sum()})'] = float(hits_s[m].mean()) if m.any() else np.nan
        rows.append(row)
    BY_GROUP = pd.DataFrame(rows).set_index('model').T
    display(Markdown(f'**{title}Table 10.** False accepts by group at {PRIMARY_OP}: share of test clips of each group '
                     'that fire any lemma (mean over seeds); stream false accepts per seed by the word under the window; '
                     'stream-level recall of positive streams.'))
    display(BY_GROUP.style.format(precision=3, na_rep='–'))

# %% [markdown]
# ### 12.5 Figure and saving the results
#
# Tables, the figure and per-run outcomes go to `RUNS/test_results_s2_<checks>`. The per-token file holds the
# decisions of the new runs and of E1c with the anonymous token columns of step 1; the C1 file holds the false
# accepts of every run per negative-stream recording, with anonymous cluster numbers and recording durations. Together
# they recompute every number above without any audio, clip name or speaker ID.

# %%
if TEST_OPEN:
    colors = {'B0': 'tab:blue', 'E2': 'tab:orange', 'E1': 'tab:red', 'B0w': 'tab:cyan', 'B0r': 'tab:purple',
              'E1r': 'tab:pink', 'E1c': 'tab:brown'}
    x = np.arange(len(ALL_KINDS))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, (name, hit, boot) in zip(axes[:2], (('held-out', HIT, BOOT), ('seen-form', HIT_SEEN, BOOT_SEEN))):
        point = np.array([pooled_recall(hit[k]) for k in ALL_KINDS])
        band = np.array([np.nanpercentile(boot[k], [2.5, 97.5]) for k in ALL_KINDS])
        ax.bar(x, 100 * point, color=[colors[k] for k in ALL_KINDS], alpha=.8)
        ax.errorbar(x, 100 * point, yerr=100 * np.clip([point - band[:, 0], band[:, 1] - point], 0, None),
                    fmt='none', c='k', capsize=3)
        ax.set(xticks=x, xticklabels=ALL_KINDS, ylabel='recall (%)', title=f'{name} recall at {PRIMARY_OP} (95% interval)')
    ax = axes[2]
    for i, k in enumerate(ALL_KINDS):
        vals = np.array([FA_RUN[k, s] for s in ALL_SEEDS[k]])
        ax.scatter(i - .12 + np.linspace(-.1, .1, len(vals)), vals, s=12, color=colors[k])
        lo, hi = np.nanpercentile(np.mean([FA_BOOT[k, s] for s in ALL_SEEDS[k]], 0), [2.5, 97.5])
        ax.errorbar(i + .18, vals.mean(), yerr=np.clip([[vals.mean() - lo], [hi - vals.mean()]], 0, None), fmt='o',
                    c='k', ms=4, capsize=3)
    ax.axhline(F_STAR, ls='--', c='gray', lw=.8)
    ax.set(xticks=x, xticklabels=ALL_KINDS, ylabel='false accepts per hour',
           title='C1: test FA/h per seed (dots); mean with 95% interval')
    fig.suptitle(('QUICK SMOKE TEST: NOT RESULTS' if QUICK else 'Exploratory') + ' · step-2 checks on the step-1 test',
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG / 'step2_test_exploratory.png', dpi=160, bbox_inches='tight')
    plt.show()

    OUT.mkdir(parents=True, exist_ok=True)
    FA_TABLE.to_csv(OUT / 'c1_fa_per_hour.csv')
    FA_RUNS.to_csv(OUT / 'c1_fa_per_run.csv')
    MAIN.to_csv(OUT / 'models.csv')
    DIFF.to_csv(OUT / 'differences.csv')
    PER_LEMMA.to_csv(OUT / 'per_lemma.csv')
    BY_GROUP.to_csv(OUT / 'false_accepts_by_group.csv')
    np.savez_compressed(OUT / 'per_token_decisions_s2.npz', lemma=TOK.lemma.to_numpy(),
                        group=TOK.group.to_numpy().astype(str), family=TOK.family.to_numpy().astype(str),
                        source=TOK.source.to_numpy().astype(str), cluster=TOK.cluster.to_numpy(),
                        operating_points=np.array(list(OPS)),
                        **{f'{k}_seed{s}': np.stack([TEST[k, s]['dec'][op] for op in OPS]).astype(np.int8)
                           for k in DEV_KINDS for s in ALL_SEEDS[k]})
    SETS = {'common_voice': 'Common Voice', 'issai': 'ISSAI'}
    np.savez_compressed(OUT / 'c1_false_accepts_per_recording.npz',
                        **{f'{key}_cluster': TEST_NEG[name]['cluster'] for key, name in SETS.items()},
                        **{f'{key}_hours': TEST_NEG[name]['rec_hours'] for key, name in SETS.items()},
                        **{f'{key}_{k}_seed{s}': TEST[k, s]['fa_rec'][name]
                           for key, name in SETS.items() for k, s in RUNS_ALL})
    summary = {'opened': log, 'freeze_sha256': FREEZE_SHA, 'step1_freeze_sha256': S1_FREEZE_SHA, 'checks': CHECKS,
               'quick': QUICK, 'status': PROTOCOL['test']['status'], 'operating_point': PRIMARY_OP,
               'held_out_recall': {k: {'point': pooled_recall(HIT[k]),
                                       'interval': list(np.nanpercentile(BOOT[k], [2.5, 97.5]))} for k in ALL_KINDS},
               'seen_form_recall': {k: {'point': pooled_recall(HIT_SEEN[k]),
                                        'interval': list(np.nanpercentile(BOOT_SEEN[k], [2.5, 97.5]))} for k in ALL_KINDS},
               'test_fa_per_hour': {k: {'mean': float(np.mean([FA_RUN[k, s] for s in ALL_SEEDS[k]])),
                                        'interval': list(np.nanpercentile(np.mean([FA_BOOT[k, s] for s in ALL_SEEDS[k]], 0),
                                                                          [2.5, 97.5])),
                                        'per_seed': {str(s): FA_RUN[k, s] for s in ALL_SEEDS[k]}} for k in ALL_KINDS},
               'differences': DIFF.reset_index().to_dict('records') if len(DIFF) else [],
               'test_hours': {n: S['hours'] for n, S in TEST_NEG.items()}}
    (OUT / 'results_s2.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float),
                                         encoding='utf-8')
    print('saved to', OUT, '|', ', '.join(sorted(p.name for p in OUT.iterdir())))

# %% [markdown]
# ## 13. Notes
#
# * **Exploratory.** The checks were chosen after the step-1 results were known, and the test was used before. A
#   difference found here suggests what a new study could test; it is not a result about the population.
# * **Not covered.** Three systems of the step-2 list in the step-1 protocol need work outside this notebook: B0
#   trained with synthetic inflected forms (new text-to-speech clips), E1 with CTC pretraining on full sentences, and a
#   learned silence gate. The int8 conversion of the eight-lemma models and their use in the PC application are also
#   separate work.
# * **B0w matches E1 in parameters, not in compute.** 94 channels give 47,668 parameters (E1: 47,726) and 41.6 million
#   multiply-accumulates per window (E1: 22.9 million; B0: 20.8 million).
# * **Synthetic-data ablation.** B0r and E1r have five seeds (42–46), and their differences use the same five seeds
#   of B0 and E1; two of these E1 seeds (44 and 45) are among the five E1 runs with low dev scores in step 1. The
#   synthetic clips are bare *dur, söyle, bekle* and *durdur* and the other-class words *durma, söyleme, bekleme* and
#   *durum*. In step 1, 190 of the 195 *durdur* training clips were synthetic (Table 1), so B0r and E1r have almost no
#   *durdur* to learn from; the per-lemma table (Table 9) shows where the differences come from.
# * **E1c.** The competing forms are chosen by frequency in the train part only; no dev or test word is looked at.
#   E1c changes the decoder, not the model, so E1c − E1 shows what the missing competing path cost E1. Its thresholds
#   are new: removing windows from the lemmas lets the same false-accept budget sit at lower scores.
# * **C1.** The resampling interval shows how much the test FA/h depends on which speakers and recordings make up
#   the test streams; the spread over seeds shows the training variation. Neither covers the shift between the dev
#   and test streams that made the test FA/h of step 1 (3.2–3.9) higher than the 2 FA/h set on dev.
#
# Run time: printed below.

# %%
print(f'notebook run time: {(time.time() - T_NOTEBOOK) / 60:.1f} min')
