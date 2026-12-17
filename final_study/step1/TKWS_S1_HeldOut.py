# Source of TKWS_S1_HeldOut.ipynb (percent format: "# %%" starts a code cell, "# %% [markdown]" a text cell).
# Build the notebook with:  python3 araclar/notebook_yap.py TKWS_S1_HeldOut.py TKWS_S1_HeldOut.ipynb

# %% [markdown]
# # TKWS · Step 1 — Eight-lemma models and the one-time held-out test
#
# **LCEN360 Deep Learning, Fall 2026** · Berk Egemen Oğuz, Mert Kiyar, Caner Aşılıoğlu, Başak Erdağ
#
# This notebook runs the final comparison of the approved proposal (Rev. 1.3) on eight lemmas (*aç, kapat, dur,
# durdur, başla, bekle, geç, söyle*) and opens the held-out test **once**. It answers these points of the
# Checkpoint 2 review:
#
# | Review point | What changes here |
# |---|---|
# | A. Table 10 (held-out test) had no measured values | Part B opens the test once, after every model and threshold is frozen, and fills Table 10 |
# | B. One validation set chose thresholds, early stopping, checkpoints and seeds, and also reported the results | Three speaker-disjoint parts. **dev** chooses epochs and thresholds; **test** only reports and is opened once. No seed is selected: every seed is evaluated and recall is averaged over seeds |
# | C. 96 validation command clips from 15 speakers, 80 of them from one speaker | Eight lemmas; a larger dev part; dev and test in separate archives; clips, speakers and the largest speaker's share are printed for every part (Section 5) |
# | H. The E1 score saturated at 1, so a threshold could not trade recall against false accepts | Every score is a log-posterior computed in float64, which does not saturate; thresholds are set in false accepts per hour on dev streams |
#
# The models are those of Checkpoint 2, extended from three to eight lemmas: **B0** (surface-form classifier, 10
# outputs), **E2** (B0 with one negation class per lemma, 18 outputs) and **E1** (CTC letters decoded with the
# command-suffix grammar). Encoder, log-mel frontend, sampler, augmentation, epoch budget and patience are those of
# Checkpoint 2.
#
# **How to run on Colab.** Runtime → Change runtime type → **T4 GPU**. Upload `TKWS_S1_gelistirme.zip` to
# `/content` with the Files panel, then Runtime → **Run all**. Part A (Sections 1–12) trains every run, sets the
# thresholds on dev and writes the **freeze record**. Runs are saved to Google Drive (models, thresholds and tables,
# never audio) and are loaded instead of retrained when the notebook runs again. Part B (Section 13) opens the test.
# It runs only when `TEST_OPEN = True` is set in Section 13, the freeze record exists and `TKWS_S1_test.zip`
# matches the SHA-256 that the development archive recorded when the data were cut. Upload the test archive only
# then. `TKWS_QUICK=1` gives a few-minute smoke test of the code path; its numbers mean nothing.
#
# **Data access.** Common Voice terms forbid re-hosting the audio and identifying speakers. The archives are built
# locally with `s1_bolme.py` and `s1_kes_paketle.py`, stay on the local disk and in the Colab session, and never go
# to Drive. Saved results contain no audio, no clip names and no speaker IDs.
#
# **AI assistance.** Claude Code (Anthropic) wrote this notebook's code and text at the team's request; the team
# reviews the design and the reported results and is responsible for them.
#
# **Changes after submission (December 2026).** After the Checkpoint 3 reviews, Section 1 stops when the repository
# checkout is not a clean `e4d3d63` or when TensorFlow 2.20.0 / Keras 3.15.1 cannot be installed or are not the
# versions loaded (`TKWS_ALLOW_OTHER_VERSIONS=1` turns these stops into warnings); Section 15 no longer sets its own
# Drive path, so Section 1 is the only place that sets the runs folder; and `tkws_infer.py` (Section 16) stops when
# a checkpoint's weights do not match its `summary.json`. No model, threshold or result changed, and the saved
# outputs are those of the submitted notebook. The list is in `final_study/CHANGES.md` of the repository.

# %% [markdown]
# ## 1. Setup

# %%
# Clone the team repository at the Checkpoint 2 revision (shared log-mel frontend, configuration, data rules)
import os, sys, json, time, math, hashlib, subprocess, zipfile, warnings, platform
from pathlib import Path
from collections import Counter, defaultdict

T_NOTEBOOK = time.time()
IN_COLAB = 'google.colab' in sys.modules
REPO = Path(os.environ.get('TKWS_REPO', '/content/TKWS'))
REVISION = 'e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5'      # Checkpoint 2 revision (e4d3d63)
PINNED = {'tensorflow': '2.20.0', 'keras': '3.15.1'}       # versions of the reported run, checked in the next cell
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

# Models, thresholds and tables are kept here (never audio). This is the only place that sets the runs folder:
# TKWS_RUNS if it is set, otherwise the default below. On Colab the default is on Google Drive, so that Parts B
# and C can run in a later session with the same frozen runs; Drive is mounted whenever the folder is on it.
if os.environ.get('TKWS_RUNS'):
    RUNS = Path(os.environ['TKWS_RUNS'])
elif IN_COLAB:
    RUNS = Path('/content/drive/MyDrive/TKWS_S1_runs')
else:
    RUNS = Path('s1_runs').resolve()
if IN_COLAB and str(RUNS).startswith('/content/drive/'):
    from google.colab import drive
    drive.mount('/content/drive')
RUNS.mkdir(parents=True, exist_ok=True)
print('repository revision', rev or 'unknown', '| runs and results ->', RUNS)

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
# Everything that decides a reported number is fixed here, before the test archive is in the session. The freeze
# record (Section 12) stores this dictionary and its SHA-256, and Part B refuses to run if it has changed.
#
# * **Model selection on dev clips only.** After every epoch each lemma gets the mean of its recall at clip
#   false-accept rates of 0, 0.5, …, 5 % (a partial area under the curve; no threshold is fixed during training).
#   The run's score is the mean over lemmas with at least five dev positives. The best epoch is kept; training stops
#   after 8 epochs without improvement (at most 60). No seed is selected.
# * **Operating point on dev streams only.** A lemma fires on a one-second window if it is the model's winner and its
#   score reaches the lemma's threshold; detections of the same lemma less than 1 s apart count once. Per lemma, the
#   threshold is the lowest one at which the dev negative streams (speech without any command form) give at most
#   ⌊F\*/8 × dev hours⌋ detections, with F\* = 2 false accepts per hour in total and an equal share per lemma.
# * **Split.** Speaker-disjoint train, dev and test (`s1_bolme.py`). Common Voice speakers who read a held-out form go
#   to test, except the two with the most recordings (30 % of Common Voice Turkish), who go to train without their
#   held-out sentences; the other speakers are split by a salted SHA-256 bucket. ISSAI keeps its partitions, and a
#   quarter of the ISSAI Train shards (whole shards) move to dev because the ISSAI Dev partition has almost no
#   command words. Negative streams: 4.1 h dev (so that F\* allows one dev detection per lemma), 5 h Common Voice
#   test and 1 h ISSAI test, at most 60 recordings per speaker.
# * **Primary endpoint.** Held-out recall over all held-out test tokens (H1 = ‑(y)In; H2 = ‑(y)InIz, ‑sAnA, ‑(y)Iver
#   and the two-word questions) on test clips at F\*, each token's result averaged over seeds. E1 − B0 is the
#   confirmatory comparison: paired cluster bootstrap with 10,000 resamples (clusters are Common Voice speakers;
#   each ISSAI recording is its own cluster), 95 % percentile interval. The macro average over the eight lemmas,
#   E2 − B0 and an exact McNemar test are secondary; the macro average is not primary because two lemmas have only
#   six held-out test tokens each (157 in all).
# * **Test schedule.** The test is opened once at the end of step 1 (by 15 December 2026) for B0, E2 and E1. Each
#   later system of the roadmap of 2 December 2026 is evaluated once on the same test under this protocol, and no
#   step-2 choice uses these test results.

# %%
QUICK = bool(int(os.environ.get('TKWS_QUICK', '0')))    # smoke test of the code path only; never for reporting
LEMMAS = ('aç', 'kapat', 'dur', 'durdur', 'başla', 'bekle', 'geç', 'söyle')
K = len(LEMMAS)
PROTOCOL = {
    'study': 'TKWS step 1: eight-lemma B0, E2 and E1 and the one-time held-out test',
    'lemmas': list(LEMMAS),
    'kinds': ['B0', 'E2', 'E1'],
    'split': {'common_voice': 'speakers who read a held-out form go to test, except the 2 with the most recordings, '
                              'who go to train without their held-out sentences; the others by salted SHA-256 bucket '
                              '(10 % test, 20 % dev, 70 % train)',
              'issai': 'Train -> train, Dev -> dev, Test -> test; 25 % of the Train shards (whole shards, salted '
                       'SHA-256) -> dev; sentences with a held-out form never in train or dev',
              'streams': 'negative streams of speech without any command form: 4.1 h dev, 5 h Common Voice test, '
                         '1 h ISSAI test; at most 60 recordings per speaker',
              'script': 's1_bolme.py --train-zorla 2 --issai-dev-pay 0.25 --test-pay 0.10 --dev-pay 0.20 '
                        '--akis-saat dev:4.1,test:5,test_issai:1 --akis-konusmaci-sinir 60'},
    'seeds': {'B0': list(range(42, 52)), 'E2': list(range(42, 47)), 'E1': list(range(42, 52))},
    'training': {'epochs_max': 60, 'patience': 8, 'batch_size': 32, 'learning_rate': 0.001, 'optimizer': 'Adam',
                 'weight_decay': 0.0001,
                 'sampler': 'Checkpoint 2: class- and other-subgroup-balanced systematic sampling, importance correction',
                 'augmentation': 'gain -45..+6 dB; Speech Commands noise p=0.8 at 5-20 dB SNR; clip to [-1, 1]; '
                                 'SpecAugment <=8 frames and <=4 mel bands (drawn on the GPU)'},
    'selection': {'data': 'dev clips (Common Voice dev speakers, the ISSAI Dev partition and the ISSAI Train shards '
                          'moved to dev)',
                  'score': 'mean over lemmas with >= 5 dev positives of the mean recall at clip false-accept rates '
                           '0, 0.5, ..., 5 % (negatives: other and silence clips)',
                  'fa_grid': [round(0.005 * i, 3) for i in range(11)], 'min_positives': 5,
                  'checkpoint': 'epoch with the highest score; stop after `patience` epochs without improvement'},
    'scores': {'B0/E2': 'log-softmax of the lemma class, float64',
               'E1': 'log P(best allowed form of the lemma | window): CTC forward algorithm in float64',
               'decision': 'a lemma fires if it is the winner (B0/E2: argmax over all outputs; E1: over the lemma '
                           'scores), the window passes the gate and the score reaches the lemma threshold'},
    'grammar': 'stem + one of: none, -(y)In, -(y)InIz, -sAnA, -(y)Iver, aorist + mI(sInIz), -(y)Abilir + mI(sInIz)',
    'streaming': {'window_s': 1.0, 'hop_s': 0.1, 'smoothing_windows': 1, 'refractory_s': 1.0,
                  'refractory_scope': 'per lemma', 'gate': 'skip windows with RMS < -65 dBFS or max sample <= 1e-4',
                  'lead_zeros_s': 0.9, 'tail_zeros_s': 1.0,
                  'stream_hit': 'an event of the right lemma whose one-second window overlaps the word'},
    'operating_point': {'F_star_fa_per_hour': 2.0, 'share': 'equal per lemma',
                        'rule': 'per lemma, the lowest threshold whose dev negative-stream event count is <= '
                                'floor(F/8 x dev hours), placed halfway between the neighbouring dev scores',
                        'det_fa_per_hour': [0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
                        'frr_points': [0.05, 0.10],
                        'frr_rule': 'per lemma, the highest threshold with dev clip recall >= 1 - FRR'},
    'test': {'opened': 'once per final model, after its freeze record; never used for any choice',
             'schedule': 'opened at the end of step 1 (by 15 December 2026) for B0, E2 and E1; each later system of '
                         'the roadmap of 2 December 2026 (step 2: parameter-matched B0, B0 trained with TTS-inflected '
                         'forms, E1 with CTC pretraining on full sentences without test speakers, competing grammar '
                         'paths, silence/VAD gate) is evaluated once on the same test under this protocol; no step-2 '
                         'choice uses these test results',
             'primary_endpoint': 'held-out recall over all held-out test tokens (H1, H2 and H2 questions pooled) on '
                                 'test clips at F*, each token averaged over seeds',
             'confirmatory': 'E1 - B0 on the primary endpoint: paired cluster bootstrap (clusters: Common Voice '
                             'speakers; each ISSAI recording is a cluster), 95 % percentile interval',
             'secondary': ['macro average over the eight lemmas of held-out recall, and E1 - B0 on it (same bootstrap)',
                           'E2 - B0 (same bootstrap)', 'exact McNemar test on held-out tokens (majority over seeds)',
                           'recall per family and per lemma', 'seen-form (bare stem) recall',
                           'stream-level recall', 'FA/h on test negative streams with exact Poisson intervals',
                           'false accepts by group (clips and streams)', 'macro-F1 over the lemmas and no-command',
                           'DET points',
                           'sensitivity of the primary endpoint and of E1 - B0: Common Voice tokens only, ISSAI tokens '
                           'only, without the largest and without the two largest clusters'],
             'sample_size_rule': 'a family with < 100 tokens or < 30 Common Voice speakers is descriptive only '
                                 '(ISSAI tokens count toward tokens, not speakers)',
             'bootstrap_resamples': 10000, 'bootstrap_seed': 2026},
}
if QUICK:
    PROTOCOL['seeds'] = {'B0': [42], 'E2': [42], 'E1': [42]}
    PROTOCOL['training'].update(epochs_max=int(os.environ.get('TKWS_QUICK_EPOCHS', '2')),
                                patience=int(os.environ.get('TKWS_QUICK_PATIENCE', '2')),
                                steps_per_epoch=int(os.environ.get('TKWS_QUICK_STEPS', '25')))
    PROTOCOL['test']['bootstrap_resamples'] = 300
    PROTOCOL['quick_smoke_test'] = True
PROTOCOL_SHA = sha256_json(PROTOCOL)
TR, OPC, STC = PROTOCOL['training'], PROTOCOL['operating_point'], PROTOCOL['streaming']
KINDS, SEEDS = tuple(PROTOCOL['kinds']), PROTOCOL['seeds']
F_STAR = OPC['F_star_fa_per_hour']
OPS = {f'{f:g} FA/h': ('fa', f) for f in OPC['det_fa_per_hour']}
OPS.update({f'FRR {r:.0%}': ('frr', r) for r in OPC['frr_points']})
PRIMARY_OP = f'{F_STAR:g} FA/h'
assert PRIMARY_OP in OPS
print(f"protocol SHA-256 {PROTOCOL_SHA[:16]}… | seeds {SEEDS} | at most {TR['epochs_max']} epochs, "
      f"patience {TR['patience']} | F* = {F_STAR:g} FA/h{' | QUICK SMOKE TEST' if QUICK else ''}")

# %% [markdown]
# ## 3. Development data
#
# `TKWS_S1_gelistirme.zip` holds the train and dev clips (`klipler.flac` with one-second 16 kHz windows centred on
# the word, `klipler.json`), the dev streams (whole recordings in `akislar.flac`, `akislar.json`), the six
# Speech Commands training-noise recordings and `denetim.json`, which lists the SHA-256 of every file and of the
# separate test archive. Every file is verified before use.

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

# %% [markdown]
# ## 4. Labels, targets and the suffix grammar
#
# * **B0** — 10 outputs: the eight lemmas, *other* and *silence*. Positives are bare stems (G1) only; negated
#   imperatives (G2), other forms of the same verb (G3) and acoustic neighbours (G4a) are *other*.
# * **E2** — 18 outputs: B0 plus one negation class per lemma, which takes that lemma's G2 forms. A negation class
#   means "no action".
# * **E1** — the letters of the word in the window (29 Turkish letters and the CTC blank); silence has an empty target.
#   The decoder accepts a lemma only as stem plus one allowed suffix. The grammar is generated by rule (buffer *y*,
#   two- and four-way vowel harmony): bare, ‑(y)In, ‑(y)InIz, ‑sAnA, ‑(y)Iver, and, as in the proposal, the aorist and
#   ‑(y)Abilir followed by the question particle (*açar mısın*, *açabilir misiniz*), which Checkpoint 2 left out. The
#   cell checks the grammar against the team's held-out list, so the decoder knows every held-out form although no
#   model hears one in training or on dev.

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
# ## 5. What the data contain (review point C)
#
# Positives per lemma, the number of Common Voice speakers behind them and the largest speaker's share, for every
# part that this notebook can see. ISSAI rows have no speaker IDs; synthetic (TTS) rows are training only. The same
# table for the test part is printed in Part B.

# %%
def dominance(frame):
    cv = frame[frame.speaker_id != '']
    top = cv.speaker_id.value_counts()
    return {'clips': len(frame), 'Common Voice': len(cv), 'ISSAI': int((frame.source == 'issai').sum()),
            'TTS': int((frame.source == 'tts').sum()), 'CV speakers': int(top.size),
            'largest speaker share': float(top.iloc[0] / len(cv)) if len(cv) else np.nan}


def positives_table(frame, parts):
    rows = []
    for part in parts:
        for lemma in LEMMAS:
            sub = frame[(frame.split == part) & (frame.label == lemma)]
            rows.append({'part': part, 'lemma': lemma, **dominance(sub)})
        sub = frame[(frame.split == part) & frame.label.isin(LEMMAS)]
        rows.append({'part': part, 'lemma': 'all eight', **dominance(sub)})
    return pd.DataFrame(rows).set_index(['part', 'lemma'])


display(Markdown('**Table 1.** Command clips (bare stems) per lemma in train and dev.'))
display(positives_table(DF, ['train', 'dev']).style.format({'largest speaker share': '{:.1%}'}))

groups = DF[DF.label == OTHER].groupby(['split', 'alt_grup']).size().unstack(0).fillna(0).astype(int)
display(Markdown('**Table 2.** Other-class clips by group (G2 negation, G3 same verb, G4a neighbour, random word).'))
display(groups)

stream_rows = Counter()
for r in DEV_STREAMS:
    stream_rows[(r['split'], r['tur'], 'recordings')] += 1
    stream_rows[(r['split'], r['tur'], 'hours')] += r['uzunluk'] / SR / 3600
display(Markdown('**Table 3.** Dev streams (whole recordings). Negative streams contain no command form of any '
                 'lemma; they keep negations, same-verb forms and neighbours at their natural frequency.'))
display(pd.Series(stream_rows).unstack().round(3))

# %% [markdown]
# ## 6. Speaker split and leakage checks
#
# Train and dev share no Common Voice speaker, no recording and no identical non-silent audio; synthetic clips are
# training only; no held-out form or group is present. The test speakers' IDs are not in this archive. Part B
# repeats every check across the two archives before any test audio is scored.

# %%
real = DF[DF.source != 'tts']
spk = {s: set(real[(real.split == s) & (real.speaker_id != '')].speaker_id) for s in ('train', 'dev')}
rec = {s: set(real[real.split == s].recording_id) for s in ('train', 'dev')}
grp = {s: set(real[(real.split == s) & (real.group_id != '')].group_id) for s in ('train', 'dev')}


def audio_hashes(pcm, rows):
    return {hashlib.sha256(pcm[i].tobytes()).hexdigest() for i in rows if np.abs(pcm[i]).max() > 0}


stream_spk = {r['speaker_id'] for r in DEV_STREAMS if r['speaker_id']}
stream_rec = {r['recording_id'] for r in DEV_STREAMS}
checks = {
    'speakers shared by train and dev': len(spk['train'] & spk['dev']),
    'recordings shared by train and dev': len(rec['train'] & rec['dev']),
    'ISSAI groups shared by train and dev': len(grp['train'] & grp['dev']),
    'identical non-silent audio in train and dev': len(audio_hashes(PCM, TRAIN_IDX) & audio_hashes(PCM, DEV_IDX)),
    'dev stream speakers that are train speakers': len(stream_spk & spk['train']),
    'dev stream recordings that are train recordings': len(stream_rec & rec['train']),
    'TTS clips outside training': int(((DF.source == 'tts') & ~TRAIN).sum()),
    'held-out forms or groups in train or dev': int(DF.word.isin(held_words).sum() + DF.alt_grup.isin(HELD_OUT_GROUPS).sum()),
}
display(pd.Series(checks, name='count'))
assert all(v == 0 for v in checks.values()), 'leakage check failed'
print(f"OK · {len(spk['train'])} train and {len(spk['dev'])} dev Common Voice speakers; "
      f"{DEV_AUDIT['test_konusmaci_sayisi']} test speakers are in the other archive")

# %% [markdown]
# ## 7. Frontend and windows
#
# Training draws its augmentation on the GPU, so the log-mel frontend runs inside the TensorFlow graph. It uses the
# same operations and constants as `tkws_demo.frontend.LogMelFrontend` (25 ms periodic Hann window, 10 ms hop, 512-point
# FFT, 40 mel bands from 20 to 7600 Hz, log floor 10⁻¹²); the cell checks that both give the same features.
# Streams are scored as the PC demo hears them: a one-second window every 100 ms, the buffer starting empty
# (0.9 s of zeros before each recording), 1 s of zeros after it, and no window scored if it is quieter than −65 dBFS.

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
            'source': [r['source'] for r in rows], 'targets': targets, 'hard': hard}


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
# ## 8. Models
#
# All three models share the Checkpoint 2 DS-CNN encoder (MLPerf Tiny reference): a strided 10 × 4 convolution,
# four depthwise separable blocks with 64 channels, batch normalization, ReLU and dropout. B0 and E2 pool over time
# and frequency and end in a linear layer with 10 or 18 outputs; the softmax is applied in the loss and in the
# float64 scoring, so that no score saturates in float32. E1 keeps the 49 time frames and predicts the CTC blank or
# one of 29 letters in each.

# %%
L = tf.keras.layers
MC = cfg['model']


def encoder(inp):
    # Identical layers to tkws_demo.model.build_model (Checkpoint 1) up to, not including, the global pooling
    reg = tf.keras.regularizers.l2(MC['weight_decay'])
    f = MC['filters']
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


def build_classifier(n_classes, seed, name):
    tf.keras.utils.set_random_seed(seed)
    inp = L.Input(shape=FRONTEND.shape, name='log_mel')
    x = encoder(inp)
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


def build(kind, seed):
    return {'B0': lambda: build_classifier(len(B0_LABELS), seed, 'B0'),
            'E2': lambda: build_classifier(len(E2_LABELS), seed, 'E2'),
            'E1': lambda: build_ctc(seed)}[kind]()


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
                           for k, m in [(k, build(k, 42)) for k in KINDS]]).set_index('run')
display(MODEL_INFO)
assert MODEL_INFO.loc['E1', 'output'] == f'({FRAMES}, {N_CTC})'

# %% [markdown]
# ## 9. Scores, decisions and the operating point
#
# * **Scores.** B0 and E2: the log-softmax of each lemma class, computed in float64 with `log1p`, so a confident window
#   keeps a resolvable score (for example −10⁻⁹ instead of a float32 probability of exactly 1). E1: for lemma *k*,
#   S_k = log P(best allowed form of *k* | window), the CTC forward algorithm in float64 over the 72 grammar forms.
#   *durma* scores low for *dur* because its letters *m, a* would have to be explained by blanks.
# * **Decision.** A lemma fires on a window if the window passes the gate, the lemma is the winner (B0, E2: argmax over
#   all outputs, so an *other*, *silence* or negation output blocks it; E1: argmax over the lemma scores) and its score
#   reaches the lemma's threshold. The same rule scores clips and stream windows.
# * **Streams.** Detections of one lemma less than 1 s apart count once (greedy from the start of the recording). This
#   is also the largest set of detections spaced at least 1 s apart, so the count can only fall when the threshold
#   rises, and the threshold search below is exact.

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
    fn, batch = forward_fn(model), (512 if kind == 'E1' else 2048)
    winner, score, best, raws = [], [], [], []
    for a in range(0, len(starts), batch):
        raw = fn(tf.constant(view[starts[a:a + batch]])).numpy()
        if kind == 'E1':
            s, b = SCORER(raw)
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
    if kind == 'E1':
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
# ## 10. Training (all seeds of B0, E2 and E1)
#
# The sampler is the Checkpoint 2 code: batches of 32 drawn systematically in proportion to class- and
# subgroup-balanced loss weights, with importance correction; B0, E2 and E1 use the same weights, so for a given seed
# they see the same clips. Gain, noise and SpecAugment are drawn on the GPU from the same distributions as before.
# Loss: weighted cross-entropy (B0, E2) or CTC (E1) plus L2 10⁻⁴; Adam, learning rate 0.001. After every epoch the
# selection score of Section 2 is computed on the dev clips; the best epoch is kept.
#
# Each run then sets its thresholds on the dev streams (Section 11) and is saved to `RUNS/runs/<model>/seed_<n>`
# (weights, history, thresholds; no audio). A saved run is loaded instead of retrained, so the cell can be resumed
# after a disconnect. At the end of every run the notebook checks that the run was made under this protocol.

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


TRAIN_PCM = PCM[TRAIN_IDX]
TRAIN_WEIGHTS = sampling_weights(DF.iloc[TRAIN_IDX])
TRAIN_CTC_OK = CTC_OK[TRAIN_IDX].astype(np.float32)
Y_DEV = YL[DEV_IDX]


def dev_loss(kind, raw):
    if kind == 'E1':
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
    sampler = Sampler(Y10[TRAIN_IDX], seed, TRAIN_WEIGHTS, TR['batch_size'])
    targets = tf.constant((Y18 if kind == 'E2' else Y10)[TRAIN_IDX].astype(np.int32))
    labels = tf.constant(CTC_LABELS[TRAIN_IDX])
    lengths = tf.constant(CTC_LENGTHS[TRAIN_IDX])

    @tf.function(input_signature=[tf.TensorSpec([None, WIN], tf.int16), tf.TensorSpec([None], tf.int32),
                                  tf.TensorSpec([None], tf.float32)])
    def step(x, rows, w):
        feats = augment(tf.cast(x, tf.float32) / 32768.0, gen)
        with tf.GradientTape() as tape:
            out = model(feats, training=True)
            if kind == 'E1':
                per = tf.nn.ctc_loss(tf.gather(labels, rows), out, tf.gather(lengths, rows),
                                     tf.fill([tf.shape(out)[0]], tf.shape(out)[1]), logits_time_major=False,
                                     blank_index=0)
            else:
                per = tf.keras.losses.sparse_categorical_crossentropy(tf.gather(targets, rows), out, from_logits=True)
            loss = tf.reduce_mean(per * w) + tf.add_n(model.losses)
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    history, best, best_weights, wait = [], -1.0, None, 0
    for epoch in range(1, TR['epochs_max'] + 1):
        t0, losses = time.time(), []
        for b in range(min(len(sampler), TR.get('steps_per_epoch') or len(sampler))):
            ids = sampler.ids(b)
            w = sampler.corrected(ids) * (TRAIN_CTC_OK[ids] if kind == 'E1' else 1.0)
            losses.append(step(TRAIN_PCM[ids], ids.astype(np.int32), w.astype(np.float32)))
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
# ## 11. Thresholds on dev streams and development results
#
# For every run and every operating point the thresholds come from dev data only: the false-accept points (0.5 to
# 20 FA/h, F\* = 2 FA/h among them) from the dev negative streams, the FRR points from the dev clips. With *T* hours of
# dev negative streams, a lemma may produce ⌊F/8 × T⌋ dev detections at F; when that budget is 0, the threshold sits
# just above the lemma's highest dev score on speech without commands.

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
        if summary['protocol_sha256'] != PROTOCOL_SHA:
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
               'weights_sha256': weights_sha(model), 'protocol_sha256': PROTOCOL_SHA, **cal,
               'tensorflow': tf.__version__, 'gpu': bool(GPUS), 'quick': QUICK,
               'finished_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}
    d.mkdir(parents=True, exist_ok=True)
    model.save(d / 'model.keras')
    hist.to_csv(d / 'history.csv', index=False)
    (d / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    return model, hist, summary


print(f"protocol: {', '.join(f'{k} x {len(SEEDS[k])} seeds' for k in KINDS)} -> {RUNS / 'runs'}")
MODELS, HIST, SUMMARY = {}, {}, {}
for kind in KINDS:
    for seed in SEEDS[kind]:
        MODELS[kind, seed], HIST[kind, seed], SUMMARY[kind, seed] = load_or_train(kind, seed)
        s = SUMMARY[kind, seed]
        print(f"==> {kind} seed {seed}: epoch {s['best_epoch']} of {s['epochs_run']} | selection "
              f"{s['selection_score']:.3f} | dev clip recall {s['dev']['clip_recall_macro']:.3f} at {PRIMARY_OP} | "
              f"dev stream FA {sum(s['dev']['stream_fa_per_lemma'])} in {s['dev']['stream_hours']:.2f} h | "
              f"{s['minutes']:.1f} min\n", flush=True)

# %%
budget = SUMMARY[KINDS[0], SEEDS[KINDS[0]][0]]['budgets'][PRIMARY_OP]
hours = SUMMARY[KINDS[0], SEEDS[KINDS[0]][0]]['dev']['stream_hours']
if budget == 0:
    display(Markdown(f'**Note.** {hours:.2f} h of dev negative streams allow ⌊{F_STAR:g}/{K} × {hours:.2f}⌋ = 0 '
                     f'detections per lemma at F\\* = {F_STAR:g} FA/h, so every threshold sits above the lemma\'s '
                     f'highest dev score; the test FA/h shows where this lands. 4 h of dev streams give one '
                     f'detection per lemma, exactly F\\*.'))


def run_row(kind, seed):
    s = SUMMARY[kind, seed]
    d = s['dev']
    return {'model': kind, 'seed': seed, 'selected epoch': s['best_epoch'], 'epochs run': s['epochs_run'],
            'dev selection score': s['selection_score'], 'dev clip recall (bare stems)': d['clip_recall_macro'],
            'dev clip FA (other, silence)': d['clip_fa_rate'], 'dev stream FA (count)': sum(d['stream_fa_per_lemma']),
            'dev stream FA/h': d['stream_fa_per_hour'], 'dev stream recall': d['stream_recall'],
            'minutes': s['minutes']}


DEV_RUNS = pd.DataFrame([run_row(k, s) for k in KINDS for s in SEEDS[k]]).set_index(['model', 'seed'])
display(Markdown(f'**Table 4.** Every run on dev at {PRIMARY_OP} (thresholds and epochs chosen on dev, so these are '
                 'development numbers, not results).'))
display(DEV_RUNS.style.format(precision=3))
cols = ['dev selection score', 'dev clip recall (bare stems)', 'dev clip FA (other, silence)', 'dev stream FA/h',
        'dev stream recall']
g = DEV_RUNS[cols].groupby(level='model', sort=False)
display(Markdown('**Table 5.** Mean ± standard deviation over seeds (dev).'))
display(pd.DataFrame({c: [f'{g.mean().loc[k, c]:.3f} ± {g.std(ddof=1).loc[k, c] if len(SEEDS[k]) > 1 else 0:.3f}'
                          for k in KINDS] for c in cols}, index=list(KINDS)))

THR = pd.DataFrame([{'model': k, 'seed': s, 'operating point': op, **dict(zip(LEMMAS, SUMMARY[k, s]['thresholds'][op]))}
                    for k in KINDS for s in SEEDS[k] for op in OPS]).set_index(['model', 'seed', 'operating point'])
display(Markdown(f'**Table 6.** Thresholds (log-scores) at {PRIMARY_OP}, first seed of each model. All operating '
                 'points of all runs go into the freeze record.'))
display(THR.xs(PRIMARY_OP, level='operating point').groupby(level='model', sort=False).head(1).style.format('{:.3g}'))

# %%
FIG = RUNS / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(len(KINDS), 2, figsize=(14, 3.0 * len(KINDS)), squeeze=False)
for r, kind in enumerate(KINDS):
    for j, seed in enumerate(SEEDS[kind]):
        h, c = HIST[kind, seed], plt.cm.tab10(j % 10)
        axes[r, 0].plot(h.epoch, h.train_loss, c=c, ls='--', lw=.8)
        axes[r, 0].plot(h.epoch, h.dev_loss, c=c, lw=1.2, label=f'seed {seed}')
        axes[r, 1].plot(h.epoch, h.selection_score, c=c, lw=1.2)
        axes[r, 1].axvline(SUMMARY[kind, seed]['best_epoch'], c=c, lw=.6, alpha=.6)
    axes[r, 0].set(title=f"{kind}: {'CTC' if kind == 'E1' else 'cross-entropy'} loss (dashed train, solid dev)",
                   xlabel='epoch')
    axes[r, 1].set(title=f'{kind}: dev selection score (mean recall at clip FA 0-5 %); lines mark kept epochs',
                   xlabel='epoch', ylim=(0, 1.02))
    axes[r, 0].legend(fontsize=7, ncol=5)
plt.tight_layout()
plt.savefig(FIG / 'learning_curves.png', dpi=160, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 12. Freeze record
#
# Written once, after every run is trained and calibrated, and before the test archive is uploaded. It stores the
# protocol and its hash, the hash of the development archive, the expected hash of the test archive, and for every
# run the hash of its weights and all of its thresholds. Part B uses only the thresholds stored here and checks every
# model against its hash. Send the printed SHA-256 to the advisor (or commit it) before opening the test: it shows
# that nothing changed afterwards.

# %%
FREEZE_PATH = RUNS / 'dondurma_kaydi.json'
record = {
    'study': PROTOCOL['study'], 'protocol': PROTOCOL, 'protocol_sha256': PROTOCOL_SHA,
    'development_archive_sha256': DEV_ZIP_SHA, 'development_files_sha256': DEV_AUDIT['dosya_sha256'],
    'split_lists_sha256': DEV_AUDIT['liste_sha256'], 'test_archive_sha256': DEV_AUDIT['test_arsivi_sha256'],
    'runs': {f'{k}/seed_{s}': {'weights_sha256': SUMMARY[k, s]['weights_sha256'], 'best_epoch': SUMMARY[k, s]['best_epoch'],
                               'dev_selection_score': SUMMARY[k, s]['selection_score'],
                               'thresholds': SUMMARY[k, s]['thresholds']}
             for k in KINDS for s in SEEDS[k]},
    'environment': {'tensorflow': tf.__version__, 'python': platform.python_version(), 'gpu': bool(GPUS),
                    'repository_revision': rev},
}
if FREEZE_PATH.exists():
    frozen = json.loads(FREEZE_PATH.read_text(encoding='utf-8'))
    same = all(frozen.get(key) == record[key] for key in ('protocol_sha256', 'test_archive_sha256', 'runs'))
    print('freeze record already exists, written', frozen['written_utc'], '| this session',
          'matches it' if same else 'DIFFERS from it: do not open the test with these runs')
else:
    record['written_utc'] = time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())
    FREEZE_PATH.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    print('freeze record written', record['written_utc'], 'UTC')
FREEZE_SHA = sha256_file(FREEZE_PATH)
print(f'{FREEZE_PATH} | SHA-256 {FREEZE_SHA}')

# %% [markdown]
# # Part B · The held-out test (run once)
#
# ## 13. Opening the test
#
# Set `TEST_OPEN = True` below only when every run is frozen (Section 12) and the advisor has the freeze hash. The
# cell then asks for `TKWS_S1_test.zip` (upload it to `/content`), checks its SHA-256 against the value recorded when
# the data were cut, checks every model against the freeze record, and writes the time of opening to
# `test_acildi.json` next to the freeze record. If the test was opened before, it says so; the numbers below are then
# a re-computation with the same frozen models and thresholds, not a new look.

# %%
TEST_OPEN = False          # <- set to True to open the held-out test (once, after the freeze record)
TEST_OPEN = TEST_OPEN or bool(int(os.environ.get('TKWS_TEST_OPEN', '0')))
TEST_ZIP = Path(os.environ.get('TKWS_TEST_ZIP', '/content/TKWS_S1_test.zip'))
OPENED_PATH = RUNS / 'test_acildi.json'
OUT = RUNS / ('test_results_QUICK' if QUICK else 'test_results')

if not TEST_OPEN:
    display(Markdown('**The held-out test is closed.** Every number above is a development result. Table 10 is filled '
                     'only after `TEST_OPEN = True`.'))
else:
    frozen = json.loads(FREEZE_PATH.read_text(encoding='utf-8'))
    if frozen['protocol_sha256'] != PROTOCOL_SHA:
        raise RuntimeError('The protocol differs from the freeze record; the test cannot be opened with it.')
    if not TEST_ZIP.exists():
        raise FileNotFoundError(f'Upload TKWS_S1_test.zip to {TEST_ZIP.parent} now (Files panel), then run this cell again.')
    if sha256_file(TEST_ZIP) != frozen['test_archive_sha256']:
        raise ValueError('This file is not the test archive recorded when the data were cut.')
    for key, run in frozen['runs'].items():
        kind, seed = key.split('/seed_')
        if weights_sha(MODELS[kind, int(seed)]) != run['weights_sha256']:
            raise RuntimeError(f'{key}: model differs from the freeze record')
    log = json.loads(OPENED_PATH.read_text(encoding='utf-8')) if OPENED_PATH.exists() else []
    if log:
        print('NOTE: the test was already opened at', ', '.join(e['opened_utc'] for e in log),
              '— this is a re-computation with the same frozen runs.')
    log.append({'opened_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), 'freeze_sha256': FREEZE_SHA,
                'quick': QUICK})
    OPENED_PATH.write_text(json.dumps(log, indent=1), encoding='utf-8')
    TH = {(k, int(s)): {op: np.array(v, np.float64) for op, v in run['thresholds'].items()}
          for key, run in frozen['runs'].items() for k, s in [key.split('/seed_')]}

    TEST_DIR, TEST_AUDIT = open_archive(TEST_ZIP, 'TKWS_S1_test')
    TPCM, TDF = load_clips(TEST_DIR)
    TDF = add_targets(TDF)
    T_SPCM, T_STREAMS = load_streams(TEST_DIR)
    TEST_CLIPS = clip_set(TPCM)
    TEST_NEG = {'Common Voice': prepare_streams(T_SPCM, T_STREAMS, lambda r: r['tur'] == 'negatif' and r['split'] == 'test'),
                'ISSAI': prepare_streams(T_SPCM, T_STREAMS, lambda r: r['tur'] == 'negatif' and r['split'] == 'test_issai')}
    TEST_POS = prepare_streams(T_SPCM, T_STREAMS, lambda r: r['tur'] == 'pozitif')

    # Leakage checks across the two archives, before any test audio is scored
    dev_spk = set(DF.speaker_id[DF.speaker_id != '']) | {r['speaker_id'] for r in DEV_STREAMS if r['speaker_id']}
    dev_rec = set(DF.recording_id) | {r['recording_id'] for r in DEV_STREAMS}
    t_spk = set(TDF.speaker_id[TDF.speaker_id != '']) | {r['speaker_id'] for r in T_STREAMS if r['speaker_id']}
    t_rec = set(TDF.recording_id) | {r['recording_id'] for r in T_STREAMS}
    cross = {'speakers in both archives': len(dev_spk & t_spk), 'recordings in both archives': len(dev_rec & t_rec),
             'identical non-silent clips in both archives': len(audio_hashes(PCM, range(len(PCM)))
                                                               & audio_hashes(TPCM, range(len(TPCM)))),
             'test clips outside the test part': int((TDF.split != 'test').sum())}
    display(pd.Series(cross, name='count'))
    assert all(v == 0 for v in cross.values()), 'cross-archive leakage check failed'
    off_grammar = Counter(TDF.form[TDF.alt_grup.isin(HELD_OUT_GROUPS) & ~TDF.word.isin(held_words)])
    print(f"OK · test: {len(TDF):,} clips, {len(T_STREAMS):,} stream recordings "
          f"({TEST_NEG['Common Voice']['hours']:.2f} h + {TEST_NEG['ISSAI']['hours']:.2f} h negative)")
    if off_grammar:
        print(f'note: {sum(off_grammar.values())} held-out tokens are written with a non-harmonic question particle '
              f'({", ".join(f"{f} ×{n}" for f, n in off_grammar.most_common(5))}); they are scored like the others')

# %% [markdown]
# ### 13.1 Scoring every frozen run on the test part
#
# Each run's clips and stream windows are scored once; every operating point uses the thresholds stored in the
# freeze record. Clips give recall (held-out and seen forms) and false accepts by group; negative streams give FA/h;
# positive streams give stream-level recall.

# %%
def test_run(kind, seed, model, th):
    clip = score_windows(kind, model, TEST_CLIPS['P'], TEST_CLIPS['starts'])
    res = {'dec': {op: decide(clip, TEST_CLIPS['gate'], th[op]) for op in OPS}}
    if kind == 'E1':
        res['best_form'] = clip['best'][np.arange(len(TDF)), np.maximum(TDF.y.to_numpy(), 0)]
    res['fa'], res['attribution'] = {}, Counter()
    for name, S in TEST_NEG.items():
        ws = stream_scores(kind, model, S)
        res['fa'][name] = {op: [len(lemma_events(ws, k, th[op][k])) for k in range(K)] for op in OPS}
        hard = defaultdict(list)
        for r, bas, bit, form, group, k in S['hard']:
            hard[r].append((bas, bit, group, k))
        for k in range(K):
            for i in lemma_events(ws, k, th[PRIMARY_OP][k]):
                t, words = float(ws['t_end'][i]), hard.get(int(ws['rec'][i]), [])
                over = [(g, kk) for bas, bit, g, kk in words if bas < t and t - STC['window_s'] < bit]
                same = [g for g, kk in over if kk == k]
                res['attribution'][('same-verb ' + min(same, key=('G2', 'G3', 'G4a').index)) if same else
                                   'other verb\'s hard negative' if over else 'no listed word'] += 1
    pos = stream_scores(kind, model, TEST_POS)
    res['stream_hits'] = stream_hits(pos, [lemma_events(pos, k, th[PRIMARY_OP][k]) for k in range(K)], TEST_POS)
    return res


if TEST_OPEN:
    TEST = {}
    for kind in KINDS:
        for seed in SEEDS[kind]:
            t0 = time.time()
            TEST[kind, seed] = test_run(kind, seed, MODELS[kind, seed], TH[kind, seed])
            fa = sum(sum(v[PRIMARY_OP]) for v in TEST[kind, seed]['fa'].values())
            print(f'{kind} seed {seed}: scored in {time.time() - t0:.0f} s | {fa} test stream false accepts at {PRIMARY_OP}',
                  flush=True)

# %% [markdown]
# ### 13.2 Table 10 and the primary endpoint
#
# Recall is averaged over seeds token by token, then over all held-out tokens (pooled; the primary endpoint). The
# secondary macro average takes the mean over the tokens of each lemma, then over lemmas. Intervals are the 2.5–97.5 %
# range over 10,000 cluster bootstrap resamples (clusters: Common Voice speakers; every ISSAI recording is its own
# cluster); models are resampled together, so differences are paired.

# %%
def token_frame(frame):
    t = pd.DataFrame({'lemma': frame.y.to_numpy(), 'group': frame.alt_grup.to_numpy(), 'source': frame.source.to_numpy(),
                      'form': frame.word.to_numpy()})
    t['family'] = [FAMILY.get(g, 'negative') for g in t.group]
    t['cluster'] = pd.factorize(np.where(frame.speaker_id != '', 'spk:' + frame.speaker_id, 'rec:' + frame.recording_id))[0]
    t['cv_speaker'] = np.where(frame.speaker_id != '', t.cluster, -1)
    return t


def hits(kind, op, mask):
    # token x seed matrix: the token's own lemma fired
    y = TOK.lemma.to_numpy()[mask]
    return np.stack([(TEST[kind, s]['dec'][op][mask] == y) for s in SEEDS[kind]], 1).astype(float)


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


if TEST_OPEN:
    TOK = token_frame(TDF)
    HELD = TOK.group.isin(HELD_OUT_GROUPS).to_numpy()
    SEEN = (TOK.group == 'G1').to_numpy()
    B, BSEED = PROTOCOL['test']['bootstrap_resamples'], PROTOCOL['test']['bootstrap_seed']
    lemma_h, cluster_h = TOK.lemma.to_numpy()[HELD], TOK.cluster.to_numpy()[HELD]
    HIT = {k: hits(k, PRIMARY_OP, HELD).mean(1) for k in KINDS}
    BOOT = cluster_bootstrap(HIT, lemma_h, cluster_h, B, BSEED)
    BOOT_MACRO = cluster_bootstrap(HIT, lemma_h, cluster_h, B, BSEED, pooled=False)
    POINT = {k: pooled_recall(HIT[k]) for k in KINDS}
    POINT_MACRO = {k: macro_recall(HIT[k], lemma_h) for k in KINDS}

    def family_recall(kind, fam, op=PRIMARY_OP):
        m = HELD & (TOK.family == fam).to_numpy()
        return pooled_recall(hits(kind, op, m).mean(1)) if m.any() else np.nan

    hours_total = sum(S['hours'] for S in TEST_NEG.values())
    rows = []
    for kind in KINDS:
        lo, hi = np.nanpercentile(BOOT[kind], [2.5, 97.5])
        mlo, mhi = np.nanpercentile(BOOT_MACRO[kind], [2.5, 97.5])
        g2 = (TOK.group == 'G2').to_numpy()
        fa_runs = [sum(sum(TEST[kind, s]['fa'][n][PRIMARY_OP]) for n in TEST_NEG) for s in SEEDS[kind]]
        f1 = [macro_f1(TOK.lemma.to_numpy(), TEST[kind, s]['dec'][PRIMARY_OP]) for s in SEEDS[kind]]
        rows.append({'model': kind, 'seeds': len(SEEDS[kind]),
                     'held-out recall (primary)': f'{POINT[kind]:.3f} [{lo:.3f}, {hi:.3f}]',
                     'held-out recall, macro over lemmas': f'{POINT_MACRO[kind]:.3f} [{mlo:.3f}, {mhi:.3f}]',
                     'H1 recall': family_recall(kind, 'H1'), 'H2 recall': family_recall(kind, 'H2'),
                     'seen-form recall': pooled_recall(hits(kind, PRIMARY_OP, SEEN).mean(1)),
                     'negation false accepts (G2 clips)': float(np.mean([np.mean(TEST[kind, s]['dec'][PRIMARY_OP][g2] >= 0)
                                                                         for s in SEEDS[kind]])) if g2.any() else np.nan,
                     'test FA/h (streams)': float(np.mean(fa_runs)) / hours_total,
                     'macro-F1': f'{np.mean(f1):.3f} ± {np.std(f1, ddof=1) if len(f1) > 1 else 0:.3f}'})
    T10 = pd.DataFrame(rows).set_index('model')
    diff_rows = []
    for (a, b_), (boot, point, what) in [(pair, est) for est in ((BOOT, POINT, 'pooled'), (BOOT_MACRO, POINT_MACRO, 'macro'))
                                          for pair in (('E1', 'B0'), ('E2', 'B0'))]:
        if a in boot and b_ in boot:
            d = boot[a] - boot[b_]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            diff_rows.append({'comparison': f'{a} − {b_} ({what})', 'difference': point[a] - point[b_],
                              '95% interval': f'[{lo:+.3f}, {hi:+.3f}]', 'share of resamples ≤ 0': float(np.mean(d <= 0)),
                              'role': 'confirmatory' if (a == 'E1' and what == 'pooled') else 'secondary'})
    DIFF = pd.DataFrame(diff_rows).set_index('comparison')
    title = 'QUICK SMOKE TEST: NOT RESULTS. ' if QUICK else ''
    display(Markdown(f'**{title}Table 10.** Held-out test (test speakers, recordings and sentences never used before), '
                     f'operating point {PRIMARY_OP} set on dev streams; mean over seeds. Primary: recall over all '
                     f'held-out tokens with 95% cluster-bootstrap interval ({B:,} resamples); the macro average over '
                     f'lemmas is secondary.'))
    display(T10.style.format(precision=3))
    display(DIFF.style.format(precision=3))

# %% [markdown]
# ### 13.3 Secondary analyses
#
# McNemar test on held-out tokens (a token counts as detected by a model if more than half of its seeds detect it);
# recall per lemma and family with token, speaker and cluster counts and the sample-size rule; false accepts per hour
# on test streams with exact Poisson intervals; false accepts by group; stream-level recall; and, for E1, how often the
# decoded form was exactly the held-out form that was spoken.

# %%
if TEST_OPEN:
    maj = {k: hits(k, PRIMARY_OP, HELD).mean(1) > .5 for k in KINDS}
    mc = []
    for a, b_ in (('E1', 'B0'), ('E2', 'B0')):
        only_b, only_a = int(np.sum(maj[b_] & ~maj[a])), int(np.sum(maj[a] & ~maj[b_]))
        p = stats.binomtest(min(only_a, only_b), only_a + only_b, .5).pvalue if only_a + only_b else 1.0
        mc.append({'comparison': f'{a} vs {b_}', 'detected only by the first': only_a,
                   'detected only by the second': only_b, 'exact McNemar p': p})
    display(Markdown('**Table 11.** Exact McNemar test on the held-out tokens (secondary check).'))
    display(pd.DataFrame(mc).set_index('comparison').style.format(precision=4, na_rep=''))

    rows = []
    for fam in ('H1', 'H2', 'seen (bare stem)'):
        m = (TOK.family == fam).to_numpy()
        sub = TOK[m]
        spk = sub.cv_speaker[sub.cv_speaker >= 0]
        counts = sub.cluster.value_counts()
        ok = len(sub) >= 100 and spk.nunique() >= 30
        rows.append({'family': fam, 'tokens': len(sub), 'Common Voice speakers': spk.nunique(),
                     'ISSAI tokens': int((sub.source == 'issai').sum()),
                     'largest cluster share': counts.iloc[0] / len(sub) if len(sub) else np.nan,
                     'sample-size rule (≥100 tokens, ≥30 speakers)': 'met' if ok else 'not met: descriptive only',
                     **{f'{k} recall': family_recall(k, fam) if fam != 'seen (bare stem)' else
                        pooled_recall(hits(k, PRIMARY_OP, m).mean(1)) for k in KINDS}})
    display(Markdown('**Table 12.** Test tokens per family, clusters, sample-size rule (review point C) and recall.'))
    display(pd.DataFrame(rows).set_index('family').style.format(precision=3))

    rows = []
    for k_i, lemma in enumerate(LEMMAS):
        for fam in ('H1', 'H2', 'seen (bare stem)'):
            m = (TOK.family == fam).to_numpy() & (TOK.lemma == k_i).to_numpy()
            row = {'lemma': lemma, 'family': fam, 'tokens': int(m.sum()),
                   'clusters': TOK.cluster[m].nunique()}
            row.update({k: hits(k, PRIMARY_OP, m).mean() if m.any() else np.nan for k in KINDS})
            rows.append(row)
    PER_LEMMA = pd.DataFrame(rows).set_index(['lemma', 'family'])
    display(Markdown(f'**Table 13.** Recall per lemma and family at {PRIMARY_OP} (mean over seeds).'))
    display(PER_LEMMA.style.format(precision=3, na_rep='–'))

    # Sensitivity (fixed in the protocol): ISSAI has no speaker IDs and its partitions are not documented as
    # speaker-disjoint, and a few clusters can carry many held-out tokens
    sizes = TOK[HELD].cluster.value_counts()
    subsets = {'all test tokens (primary)': np.ones(len(TOK), bool),
               'Common Voice tokens only': (TOK.source == 'common_voice').to_numpy(),
               'ISSAI tokens only': (TOK.source == 'issai').to_numpy(),
               'without the largest cluster': ~TOK.cluster.isin(sizes.index[:1]).to_numpy(),
               'without the two largest clusters': ~TOK.cluster.isin(sizes.index[:2]).to_numpy()}
    rows = []
    for name, keep in subsets.items():
        m = HELD & keep
        if not m.any():
            continue
        lem, clu = TOK.lemma.to_numpy()[m], TOK.cluster.to_numpy()[m]
        hm = {k: hits(k, PRIMARY_OP, m).mean(1) for k in KINDS}
        bt = cluster_bootstrap(hm, lem, clu, B, BSEED)
        row = {'subset': name, 'tokens': int(m.sum()), 'clusters': int(len(np.unique(clu))),
               **{k: pooled_recall(hm[k]) for k in KINDS}}
        if 'E1' in hm and 'B0' in hm:
            d = bt['E1'] - bt['B0']
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            row['E1 − B0'] = f"{row['E1'] - row['B0']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        rows.append(row)
    SENS = pd.DataFrame(rows).set_index('subset')
    display(Markdown('**Table 13b.** Sensitivity of the primary endpoint (held-out recall over all tokens) and of E1 − B0 with its '
                     '95% cluster-bootstrap interval.'))
    display(SENS.style.format(precision=3))

# %%
if TEST_OPEN:
    rows = []
    for kind in KINDS:
        for name, S in list(TEST_NEG.items()) + [('both', None)]:
            names = list(TEST_NEG) if S is None else [name]
            h = sum(TEST_NEG[n]['hours'] for n in names)
            n_runs = [sum(sum(TEST[kind, s]['fa'][n][PRIMARY_OP]) for n in names) for s in SEEDS[kind]]
            lo, hi = poisson_ci(sum(n_runs), h * len(n_runs))
            rows.append({'model': kind, 'streams': name, 'hours': h, 'false accepts per seed': ' / '.join(map(str, n_runs)),
                         'FA/h (mean over seeds)': np.mean(n_runs) / h, 'exact Poisson 95% interval': f'[{lo:.2f}, {hi:.2f}]'})
    display(Markdown(f'**Table 14.** False accepts per hour on test negative streams at {PRIMARY_OP} (target set on dev). '
                     'The interval pools all seeds over the same audio, so it is narrower than the uncertainty of one run.'))
    display(pd.DataFrame(rows).set_index(['model', 'streams']).style.format(precision=3))

    rows = []
    for kind in KINDS:
        row = {'model': kind}
        for g in NEG_GROUPS:
            m = (TOK.group == g).to_numpy()
            if m.any():
                row[f'{GROUP_NAMES[g]} (n={m.sum()})'] = float(np.mean([np.mean(TEST[kind, s]['dec'][PRIMARY_OP][m] >= 0)
                                                                         for s in SEEDS[kind]]))
        att = sum((TEST[kind, s]['attribution'] for s in SEEDS[kind]), Counter())
        row.update({f'stream FA: {a}': v / len(SEEDS[kind]) for a, v in sorted(att.items())})
        hits_s = np.mean([TEST[kind, s]['stream_hits'] for s in SEEDS[kind]], 0)
        groups_t = np.array([g for _, _, _, _, g, _ in TEST_POS['targets']])
        for fam, gs in (('held-out', HELD_OUT_GROUPS), ('seen', ('G1',))):
            m = np.isin(groups_t, gs)
            row[f'stream recall, {fam} (n={m.sum()})'] = float(hits_s[m].mean()) if m.any() else np.nan
        if kind == 'E1':
            det = (np.stack([TEST['E1', s]['dec'][PRIMARY_OP] for s in SEEDS['E1']]) == TOK.lemma.to_numpy()) & HELD
            form_ok = np.array([normalize_word(GRAMMAR_FORMS[j][1]) for j in TEST['E1', SEEDS['E1'][0]]['best_form']]) == TOK.form.to_numpy()
            row['E1: detected held-out tokens decoded as the spoken form'] = float(form_ok[det.any(0)].mean()) if det.any() else np.nan
        rows.append(row)
    display(Markdown(f'**Table 15.** False accepts by group at {PRIMARY_OP}: share of test clips of each group that fire '
                     'any lemma (mean over seeds); stream false accepts per seed by the word under the window; stream-level '
                     'recall of positive streams.'))
    display(pd.DataFrame(rows).set_index('model').T.style.format(precision=3, na_rep='–'))

# %% [markdown]
# ### 13.4 DET points
#
# Thresholds for every operating point were set on dev (false-accept points on dev streams, FRR points on dev clips)
# and frozen; here each point is evaluated on test. A point to the left and above is better.

# %%
if TEST_OPEN:
    rows = []
    for kind in KINDS:
        for op in OPS:
            fa = np.mean([sum(sum(TEST[kind, s]['fa'][n][op]) for n in TEST_NEG) for s in SEEDS[kind]]) / hours_total
            rows.append({'model': kind, 'operating point (set on dev)': op, 'test FA/h': fa,
                         'held-out recall': pooled_recall(hits(kind, op, HELD).mean(1)),
                         'seen-form recall': pooled_recall(hits(kind, op, SEEN).mean(1))})
    DET = pd.DataFrame(rows)
    display(Markdown('**Table 16.** Test FA/h and recall at every frozen operating point (mean over seeds).'))
    display(DET.set_index(['model', 'operating point (set on dev)']).style.format(precision=3))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    colors = {'B0': 'tab:blue', 'E2': 'tab:orange', 'E1': 'tab:red'}
    for ax, col in zip(axes, ('held-out recall', 'seen-form recall')):
        for kind in KINDS:
            part = DET[(DET.model == kind) & DET['operating point (set on dev)'].str.endswith('FA/h')]
            ax.plot(np.maximum(part['test FA/h'], .05), 1 - part[col], 'o-', c=colors.get(kind), label=kind)
            star = part[part['operating point (set on dev)'] == PRIMARY_OP]
            ax.plot(np.maximum(star['test FA/h'], .05), 1 - star[col], '*', ms=14, c=colors.get(kind))
        ax.set(xscale='log', xlabel='test false accepts per hour (log; 0 drawn at 0.05)', ylabel='miss rate (1 − recall)',
               title=f'{col.split()[0]} forms: DET points (star: {PRIMARY_OP})', ylim=(0, 1))
        ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / 'det_test.png', dpi=160, bbox_inches='tight')
    plt.show()

# %% [markdown]
# ### 13.5 Saving the test results
#
# Tables, figures and per-token outcomes go to `RUNS/test_results`. The per-token file holds lemma, family, group,
# source and an anonymous cluster number for each test clip, and the decision of every run at every operating point:
# enough to recompute every number above without any audio, clip name or speaker ID.

# %%
if TEST_OPEN:
    OUT.mkdir(parents=True, exist_ok=True)
    T10.to_csv(OUT / 'table10.csv')
    DIFF.to_csv(OUT / 'table10_differences.csv')
    PER_LEMMA.to_csv(OUT / 'per_lemma.csv')
    SENS.to_csv(OUT / 'sensitivity.csv')
    DET.to_csv(OUT / 'det_points.csv', index=False)
    np.savez_compressed(OUT / 'per_token_decisions.npz', lemma=TOK.lemma.to_numpy(), group=TOK.group.to_numpy().astype(str),
                        family=TOK.family.to_numpy().astype(str), source=TOK.source.to_numpy().astype(str),
                        cluster=TOK.cluster.to_numpy(), operating_points=np.array(list(OPS)),
                        **{f'{k}_seed{s}': np.stack([TEST[k, s]['dec'][op] for op in OPS]).astype(np.int8)
                           for k in KINDS for s in SEEDS[k]})
    summary = {'opened': json.loads(OPENED_PATH.read_text(encoding='utf-8')), 'freeze_sha256': FREEZE_SHA,
               'quick': QUICK, 'primary_endpoint': {k: POINT[k] for k in KINDS},
               'bootstrap_interval': {k: list(np.nanpercentile(BOOT[k], [2.5, 97.5])) for k in KINDS},
               'macro_over_lemmas': {k: POINT_MACRO[k] for k in KINDS},
               'macro_bootstrap_interval': {k: list(np.nanpercentile(BOOT_MACRO[k], [2.5, 97.5])) for k in KINDS},
               'differences': DIFF.reset_index().to_dict('records'), 'test_hours': {n: S['hours'] for n, S in TEST_NEG.items()},
               'tokens': {fam: int((TOK.family == fam).sum()) for fam in ('H1', 'H2', 'seen (bare stem)')}}
    (OUT / 'results.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print('saved to', OUT, '|', ', '.join(sorted(p.name for p in OUT.iterdir())))

# %% [markdown]
# ## 14. Notes and deviations
#
# * **Smoothing.** The PC demo averages the scores of the last two windows. Here every window is scored on its own
#   (`smoothing_windows = 1`), so clips and stream windows share one score definition and the dev-stream thresholds
#   apply to clips unchanged. The demo's thresholds must be recalibrated with its own smoothing.
# * **Refractory period per lemma.** The demo waits 1 s after any detection; here the 1 s applies per lemma, so that each
#   lemma's threshold can be set on its own and the false accepts of the eight lemmas add up.
# * **Homographs.** Bare *aç* and *geç* can be the adjectives "hungry" and "late". Audio alone cannot tell them apart, so
#   every bare form counts as a positive and no stream with a bare form is used as a negative stream. The proposal's
#   separate G4b scoring is not possible on read corpus speech.
# * **Grammar.** E1's grammar now includes the two-word questions (aorist and ‑(y)Abilir + mI), as the proposal
#   specifies; Checkpoint 2 used the single-word forms only.
# * **Outputs.** B0 and E2 end in a linear layer (logits) instead of a softmax layer; the softmax is in the loss and in
#   the scoring. The model is the same function.
# * **Two Common Voice speakers in train.** 61 Common Voice speakers read a held-out form, and together they recorded
#   67 % of Common Voice Turkish. Sending all of them to test left 103 bare-stem clips for training and would have
#   given the two speakers with the most recordings 36 % of the held-out test tokens (11 effective clusters by Kish's
#   formula; 17 without them). These two speakers go to train instead, without their held-out sentences. The choice
#   uses recording counts only, was made before any model was trained, and the test results are not involved.
# * **ISSAI Train shards in dev.** The ISSAI Dev partition holds 14 bare stems of the eight lemmas. A quarter of the
#   ISSAI Train shards (whole shards, 46 of 180) move to dev, so that every lemma has dev positives for epoch selection.
#   ISSAI has no speaker IDs, so a speaker may appear in both ISSAI parts; this can make dev slightly optimistic but
#   does not touch the test.
# * **Pooled primary endpoint.** Held-out test tokens per lemma range from 6 to 33 (157 in all), so a macro average over
#   lemmas would give 12 tokens a quarter of the weight. The primary endpoint pools all held-out tokens; the macro
#   average is reported as a secondary result. The counts come from the transcripts and alignments and were fixed
#   before any test audio was scored.
# * **Selection.** Checkpoint 2 picked the epoch by the worst command recall after per-epoch threshold calibration on the
#   same rows; here the epoch is picked by a threshold-free score on dev clips and the thresholds come from dev streams.
# * **durdur.** In Checkpoint 2, *durdur* was a G4 neighbour of *dur* in the *other* class. With eight lemmas it is a
#   command of its own (TTS clips included), and only *durum*, *başlat*, *başlık*, *açık*, *kaç* and *saç* remain G4a
#   neighbours.
# * **ISSAI and Common Voice.** The ISSAI Turkish Speech Corpus was built from YouTube broadcasts (news, interviews, talk
#   shows, documentaries) transcribed by specialists (Mussakhojayeva et al., *Information* 14(2):74, 2023); Common
#   Voice is crowd-sourced read speech. No clip is identical across the archives (Section 13). ISSAI has no speaker IDs
#   and its paper does not state that its partitions are speaker-disjoint, so Table 13b repeats the primary endpoint on
#   Common Voice test speakers alone, whose disjointness is checked here.
#
# Run time: printed below.

# %%
print(f'notebook run time: {(time.time() - T_NOTEBOOK) / 60:.1f} min')
