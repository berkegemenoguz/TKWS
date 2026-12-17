"""TKWS Step 1 - inference with a frozen checkpoint (standalone; same constants and scoring as TKWS_S1_HeldOut).

Usage: python3 -I tkws_infer.py MODEL.keras SUMMARY.json INPUT.wav OUT.npz [operating point, default '2 FA/h']
                                 [--allow-hash-mismatch]
Prints the weights check, every event (time, lemma, score, best grammar form, greedy letters) and saves the traces.
Stops with exit status 1, before reading the audio, if the weights SHA-256 of MODEL.keras differs from the
weights_sha256 in SUMMARY.json. --allow-hash-mismatch runs anyway and prints a warning; its output then does not
describe the frozen checkpoint.
"""
import hashlib, json, sys
import numpy as np
import soundfile as sf
import tensorflow as tf

SR, WIN, HOP, FRAMES = 16000, 16000, 1600, 49
LEAD, TAIL = WIN - HOP, WIN
GATE_DBFS, REFRACTORY_S = -65.0, 1.0
LEMMAS = ('aç', 'kapat', 'dur', 'durdur', 'başla', 'bekle', 'geç', 'söyle')
K = len(LEMMAS)
ALPHABET = 'abcçdefgğhıijklmnoöprsştuüvyz'
CHAR_INDEX = {c: i + 1 for i, c in enumerate(ALPHABET)}
N_CTC = len(ALPHABET) + 1
VOWELS = 'aeıioöuü'
HIGH = {'a': 'ı', 'ı': 'ı', 'e': 'i', 'i': 'i', 'o': 'u', 'u': 'u', 'ö': 'ü', 'ü': 'ü'}
SUFFIX_TEMPLATES = ('', '(y)In', '(y)InIz', 'sAnA', '(y)Iver')
AORIST = {'aç': 'açar', 'kapat': 'kapatır', 'dur': 'durur', 'durdur': 'durdurur', 'başla': 'başlar',
          'bekle': 'bekler', 'geç': 'geçer', 'söyle': 'söyler'}


def normalize_word(text):
    text = (text or '').replace('İ', 'i').replace('I', 'ı').lower().translate(str.maketrans('âîû', 'aiu'))
    return ''.join(c for c in text if c in CHAR_INDEX)


def encode_word(word):
    return [CHAR_INDEX[c] for c in normalize_word(word)]


def realize(stem, template):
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


def allowed_forms(stem):
    single = [realize(stem, t) for t in SUFFIX_TEMPLATES]
    questions = [f'{base} {realize(base, particle)[len(base):]}'
                 for base in (AORIST[stem], realize(stem, '(y)Abilir')) for particle in ('mIsIn', 'mIsInIz')]
    return single + questions


GRAMMAR = {stem: allowed_forms(stem) for stem in LEMMAS}
GRAMMAR_FORMS = [(k, f) for k, stem in enumerate(LEMMAS) for f in GRAMMAR[stem]]

MEL = tf.signal.linear_to_mel_weight_matrix(40, 257, SR, 20.0, 7600.0, dtype=tf.float32)


def logmel_tf(x):
    x = tf.clip_by_value(x * 1.0, -1.0, 1.0)
    spec = tf.signal.stft(x, 400, 160, fft_length=512, window_fn=tf.signal.hann_window, pad_end=False)
    mel = tf.linalg.matmul(tf.math.square(tf.abs(spec)), MEL)
    return tf.math.log(tf.maximum(mel, 1e-12))[..., None]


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
    rest = tf.where(a_top, eb + ec, tf.where(b_top, ea + ec, ea + eb))
    return tf.where(finite, m0 + tf.math.log1p(rest), m)


class GrammarScorer:
    def __init__(self, forms, form_lemma):
        ids = [encode_word(f) for f in forms]
        F, S = len(ids), 2 * max(map(len, ids)) + 1
        ext = np.zeros((F, S), np.int32)
        for j, seq in enumerate(ids):
            ext[j, 1:2 * len(seq):2] = seq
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

    def __call__(self, logits):
        forms = self.fn(tf.convert_to_tensor(logits, tf.float32)).numpy()
        score, best = np.full((len(forms), K), -np.inf), np.zeros((len(forms), K), np.int16)
        rows = np.arange(len(forms))
        for k in range(K):
            cols = np.flatnonzero(self.form_lemma == k)
            j = cols[forms[:, cols].argmax(1)]
            score[:, k], best[:, k] = forms[rows, j], j
        return score, best, forms


SCORER = GrammarScorer([normalize_word(f) for _, f in GRAMMAR_FORMS], [k for k, _ in GRAMMAR_FORMS])


def log_softmax64(z):
    z = np.asarray(z, np.float64)
    top = z.argmax(-1)[..., None]
    m = np.take_along_axis(z, top, -1)
    e = np.exp(z - m)
    np.put_along_axis(e, top, 0.0, -1)
    return (z - m) - np.log1p(e.sum(-1, keepdims=True))


def weights_sha(model):
    h = hashlib.sha256()
    for w in model.get_weights():
        h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()


def greedy_letters(raw):
    ids = raw.argmax(-1)
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            out.append(ALPHABET[i - 1])
        prev = i
    return ''.join(out)


def window_gate(P, starts):
    blocks = P.reshape(-1, HOP)
    energy = (blocks.astype(np.float64) ** 2).sum(1) / 32768.0 ** 2
    csum = np.concatenate([[0.0], np.cumsum(energy)])
    peak = np.lib.stride_tricks.sliding_window_view(blocks.max(1), WIN // HOP).max(1)
    b = starts // HOP
    rms = np.sqrt(np.maximum(csum[b + WIN // HOP] - csum[b], 0) / WIN)
    return (20 * np.log10(rms + 1e-12) >= GATE_DBFS) & (peak[b] / 32768.0 > 1e-4)


def read_audio(path):
    """Read a WAV file as 16 kHz mono int16 (mix down channels, polyphase resampling if needed)."""
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
        print(f'resampled {sr} Hz -> {SR} Hz')
    return np.round(np.clip(x, -1.0, 32767 / 32768) * 32768).astype(np.int16), SR


def main(model_path, summary_path, wav_path, out_path, op='2 FA/h', allow_hash_mismatch=False):
    summary = json.load(open(summary_path, encoding='utf-8'))
    model = tf.keras.models.load_model(model_path, compile=False)
    sha = weights_sha(model)
    print('weights SHA-256 matches the freeze summary:', sha == summary['weights_sha256'], sha[:16])
    if sha != summary['weights_sha256']:
        if not allow_hash_mismatch:
            raise SystemExit(f'ERROR: the weights of {model_path} do not match {summary_path} (expected '
                             f'{summary["weights_sha256"][:16]}, found {sha[:16]}). Use the model.keras and '
                             'summary.json of the same run, or pass --allow-hash-mismatch to run anyway.')
        print('WARNING: running with weights that do not match the freeze summary (--allow-hash-mismatch); '
              'the output below does not describe the frozen checkpoint.')
    print('parameters:', model.count_params(), '| output', tuple(model.output.shape[1:]))
    th = np.asarray(summary['thresholds'][op], np.float64)
    x, sr = read_audio(wav_path)
    total = LEAD + len(x) + TAIL
    total += (-total) % HOP
    P = np.zeros(total, np.int16)
    P[LEAD:LEAD + len(x)] = x
    w = np.arange((total - WIN) // HOP + 1)
    starts, t_end = w * HOP, (w + 1) * HOP / SR
    gate = window_gate(P, starts)
    view = np.lib.stride_tricks.sliding_window_view(P, WIN)
    feats = logmel_tf(tf.constant(view[starts].astype(np.float32) / 32768.0))
    raw = model(feats, training=False).numpy()
    if summary['kind'] == 'E1':
        score, best, forms = SCORER(raw)
        winner = score.argmax(1)
    else:                                   # B0 / E2: float64 log-softmax; a non-command output that wins blocks
        score = log_softmax64(raw)[:, :K]
        top = raw.argmax(1)
        winner = np.where(top < K, top, -1)
        best = np.zeros((len(raw), K), np.int16)
    kk = np.where(winner >= 0, winner, 0)
    fire = gate & (winner >= 0) & (score[np.arange(len(w)), kk] >= th[kk])
    events = []
    for k in range(K):
        last = -np.inf
        for i in np.flatnonzero(fire & (winner == k)):
            if t_end[i] - last >= REFRACTORY_S - 1e-9:
                events.append((t_end[i], k, i))
                last = t_end[i]
    events.sort()
    print(f'{len(x) / SR:.2f} s input, {len(w)} windows, {gate.sum()} above the gate; thresholds ({op}):',
          ', '.join(f'{l} {t:.2f}' for l, t in zip(LEMMAS, th)))
    for t, k, i in events:
        print(f'event at {t:5.1f} s: {LEMMAS[k]:6s} score {score[i, k]:7.3f} (P = {np.exp(score[i, k]):.4f}) '
              + (f'best form "{GRAMMAR_FORMS[best[i, k]][1]}" | greedy letters "{greedy_letters(raw[i])}"'
                 if summary['kind'] == 'E1' else ''))
    np.savez(out_path, x=x, t_end=t_end, gate=gate, score=score, best=best, winner=winner, raw=raw,
             th=th, events=np.array([(t, k, i) for t, k, i in events]), feats=feats.numpy()[..., 0])


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--allow-hash-mismatch']
    if len(args) not in (4, 5) or any(a.startswith('--') for a in args):
        sys.exit(__doc__)
    main(*args, allow_hash_mismatch='--allow-hash-mismatch' in sys.argv[1:])
