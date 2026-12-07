"""Measurements on one generated utterance, shared by the trainer's probe (sft/probe.py) and the native
listening screen (train/samples.sh). numpy only.

`completion` reads where the speech is: silence before it, after it and inside it, and how long the voiced part
is per word. `pause_meter` reads the pauses for the buzz a fine-tune can add on the decoder's 50 Hz grid
(docs/training.md, Pause buzz). Limits come from the training targets (docs/training.md, Probe).
"""
import re

import numpy as np

SPEECH_DB = 23.0            # a 20 ms frame within this of the speech level is speech (-45 dBFS in a -22 dBFS clip)
SOUND_DB = 40.0             # within this of the speech level is sound (a breath, a soft onset); under it, silence
LIMITS = {'trailing_s': 1.0, 'internal_quiet_s': 2.0, 'voiced_per_word': (0.20, 0.60)}


_CJK_RE = re.compile(r'[\u3040-\u30ff\u3400-\u9fff\u3005]')


def words(text):
    clean = re.sub(r'\[[^\]]*\]', ' ', text)
    cjk = len(_CJK_RE.findall(clean))
    if cjk >= 4:
        return max(1, (cjk + 1) // 2)
    return len(clean.split())


def levels(x, rate, frame_s=0.02):
    """Level of each frame in dB relative to the speech level, and the speech level in dBFS: the RMS of the frames
    within 30 dB of the loudest, the level corpus/manifest_tap.py sets every clip to. Every threshold here is relative
    to it, so a quieter render is not read as a slower one."""
    f = int(frame_s * rate)
    frames = np.asarray(x, np.float64)[: len(x) // f * f].reshape(-1, f)
    if not len(frames):
        return np.zeros(0), -200.0
    db = 10 * np.log10((frames ** 2).mean(1) + 1e-20)
    level = float(10 * np.log10((frames[db >= db.max() - 30] ** 2).mean() + 1e-20))
    return db - level, level


def completion(x, rate, n_words, frame_s=0.02):
    """Silences and voiced time of mono samples `x`; `failures` names every limit the utterance breaks."""
    rel, level = levels(x, rate, frame_s)
    voiced = np.flatnonzero(rel >= -SPEECH_DB)
    if not len(voiced) or not level >= -70:   # nothing but noise floor, or samples that are not numbers
        return {'seconds': round(len(x) / rate, 3), 'voiced_s': 0.0, 'failures': ['no speech']}
    out = {'seconds': round(len(x) / rate, 3), 'voiced_s': round(len(voiced) * frame_s, 3)}
    first, last = voiced[0], voiced[-1]
    gaps = np.diff(voiced) - 1
    out.update(leading_s=round(first * frame_s, 3), trailing_s=round((len(rel) - 1 - last) * frame_s, 3),
               internal_quiet_s=round(float(gaps.max()) * frame_s if len(gaps) else 0.0, 3),
               speech_db=round(level, 2))
    failures = [k for k in ('trailing_s', 'internal_quiet_s') if out[k] > LIMITS[k]]
    if n_words >= 4:
        out['voiced_per_word'] = round(out['voiced_s'] / n_words, 3)
        low, high = LIMITS['voiced_per_word']
        if not low <= out['voiced_per_word'] <= high:
            failures.append('voiced_per_word')
    return {**out, 'failures': failures}


def pause_meter(x, rate, hop=882):
    """Pause level, periodicity at one decoder hop, and the strongest 50 Hz-grid line in 7-9 kHz over its
    neighbourhood. Buzz is periodicity >= 0.6 together with a line >= 20 dB; None when the pauses are too short.
    A pause is the hops 28 dB or more under the speech level after the first one within 18 dB of it. One render
    can miss a buzz another seed shows: read buzz as a count over the stress renders, not per item."""
    x = np.asarray(x, np.float64)
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    rel, level = levels(x, rate, hop / rate)
    loud = np.flatnonzero(rel > -18)
    quiet = [i for i in range(loud[0] if len(loud) else 0, len(rel)) if rel[i] < -28]
    if len(quiet) < 10:
        return None
    q = frames[quiet].ravel()
    d = np.diff(q)
    period = float(d[:-hop] @ d[hop:] / (np.sqrt((d[:-hop] @ d[:-hop]) * (d[hop:] @ d[hop:])) + 1e-30))
    seg, line = 8192, None
    if len(q) >= seg:
        spec = np.mean([np.abs(np.fft.rfft(q[k:k + seg] * np.hanning(seg))) ** 2
                        for k in range(0, len(q) - seg + 1, seg)], 0)
        f = np.fft.rfftfreq(seg, 1 / rate)
        line = float(max(10 * np.log10(spec[abs(f - g) < 15].max() / (np.median(spec[abs(f - g) < 400]) + 1e-30) + 1e-30)
                         for g in range(7000, 9001, 50)))
    return {'pause_dbfs': round(float(np.median(rel[quiet])) + level, 1), 'hop_periodicity': round(period, 3),
            'line_db': None if line is None else round(line, 1),
            'buzz': bool(period >= 0.6 and line is not None and line >= 20)}
