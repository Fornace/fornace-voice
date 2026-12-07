#!/usr/bin/env python3
"""Build the SFT manifest from a `tap` dataset (training-audio-pipeline-native: tools/finalize.py, then tools/compose.py).

Same row contract and output folder as corpus/v4/manifest.py (train.jsonl, eval.jsonl, rows-meta.jsonl, loudness.json,
mix.json, audio/), plus emb/ (speaker embeddings) and probe.jsonl, so train/stage.sh takes it as it is.

Rows per kept clip, each as its mode is called at inference:
  TTS       one row per same-speaker reference, up to two: the closest clips of the same episode and diarized speaker
            that pass the CAMPPlus gate. Two references make the model read the voice from the reference instead of
            memorising one pairing. A clip with no reference trains once on its own speaker slot.
  FREEFORM  one row with one composed direction; by clip hash, half with no speaker block and half with the zero
            speaker slot (the layout upstream documents for FREEFORM).
  EMOTION   a clip whose emotion is one of Fornace Voice's seven by name, and is both the rarest for the corpus (z >= 3) and
            the most intense of those listed for the clip.
  BASIC     half of the other clips: speed from the measured pace. Pitch and volume are always medium: the row
            carries the same speaker's voice, the pitch label is that speaker's register (97.6% of masculine clips
            are "low") and not how the line departs from it, and every clip is set to one speech level.
BASIC and EMOTION carry the reference clip's CAMPPlus embedding, not the clip's own: inference gives these modes a
reference voice and no prompt audio, and the clip's own embedding also carries the delivery the control should set.
A clip with no reference gets neither row. There are no VOICE_DESIGN rows: the composed descriptions say gender,
pitch and pace, not timbre, age or texture.

Kept: quality tier A or B, music under the line at most as loud as the voice (music_db <= 0), Italian text with no
digits (English lines and Japanese songs written down as heard go: 1.4% of the utterances), at least 1 s, no speech
running into the first or last 20 ms (--edge-db), text not already used by another clip.
A clip starts 0.1 s before its first word: the tap cut leaves up to 1.2 s of silence there, and a model trained on
that starts late. Inline tags are mapped to Fornace Voice's set (frontend/toolkit.py), others dropped. [inhale] and [breath]
are dropped too: tap hears them before its restoration pass, and 88% of their spans outside speech are silent in the
delivered audio (1,294 events, 2026-11-10), so [Breathing] would be trained as a pause.
Held out: whole episodes (every --eval-every-th by hash of the episode id). eval.jsonl holds one row per held-out
clip, drawn by hash from the rows that clip would train with, so held-out loss covers every task and layout in the
training proportions; a clip whose text or an 8-word run of it is in train is left out.
Speech level -22 dBFS RMS, peak ceiling 0.85, as corpus/v4/manifest.py. Speaker embeddings come from the trainer's own
CAMPPlus path (train/official-sft), on the CPU. The probe (train/probe.jsonl) is copied in; every clip it names
must be a kept held-out clip.

  python3 corpus/manifest_tap.py --dataset composed.jsonl --out MANIFEST_DIR [--limit N]
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import sys

import numpy as np
import soundfile as sf

# the row contract (manifest.py) and RATE (common.py) are shared with the v4 pipeline
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "v4"))
from manifest import (EMOTION_ZH, LEVEL_ZH, SPEAKER, SPEED_ZH, TRAINER_FIELDS, norm_text, normalize_loudness,  # noqa: E402
                      write_jsonl, write_mix)
from common import RATE  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{REPO}/train/official-sft")
from sft.meter import SOUND_DB, SPEECH_DB, levels  # noqa: E402

# pipeline tag -> Fornace Voice PARALINGUISTIC_TAGS; tags not listed are dropped from the text
VOICE_TAG = {"sigh": "[Sigh]", "laugh": "[Laughter]", "chuckle": "[Laughter]", "giggle": "[Laughter]",
            "snicker": "[Laughter]", "cough": "[Cough]", "throat_clear": "[Cough]", "gasp": "[Surprise-ah]",
            "grunt": "[Dissatisfaction-hnn]", "groan": "[Dissatisfaction-hnn]"}
# pipeline emotion -> Fornace Voice's seven, only where it is the same emotion by name: pain, longing and helplessness are not
# sadness, distress is not fear, contempt is not disgust, awe is not surprise
VOICE_EMOTION = {"elation": "happy", "amusement": "happy", "sadness": "sad", "anger": "angry", "fear": "fearful",
                "disgust": "disgusted", "surprise": "surprised"}
EMOTION_MIN_Z = 3.0
LEAD_S = 0.1         # silence kept before the first word of a clip, or before a quiet sound that leads into it:
LEAD_SOUND_S = 0.2   # this much sound (a sigh, a soft laugh) in the second before the speech
PACE = {"slow": "low", "medium": "medium", "fast": "high"}
# Not Italian: more English function words than Italian ones (words that are not words of the other language), or a
# line of 4 words or more with under a quarter of them among the words 20 utterances of the dataset share (a Japanese
# song written down as heard; of 210 such lines about 1 in 10 is Italian with rare words).
COMMON_IN = 20
ENGLISH = set("the you is are and of it that this what with for was my your have to not we they he she do be on at all "
              "can will there here i'm it's don't".split())
ITALIAN = set("che non di la il è e un una per sono mi ma ho hai ha lo le gli si ti ci se con del della questo come "
              "cosa più anche io tu lui noi".split())


def voice_text(tagged):
    def sub(m):
        return VOICE_TAG.get(m.group(1), "")
    return re.sub(r"\s+", " ", re.sub(r"\[(\w+)\]", sub, tagged)).strip()


def letters(text):
    return re.findall(r"[a-zà-ú]+", text.lower())


def italian(text, common):
    words = re.findall(r"[a-zà-ú']+", text.lower())
    if "<" in text or sum(w in ENGLISH for w in words) > sum(w in ITALIAN for w in words):
        return False
    words = letters(text)
    return len(words) < 4 or 4 * sum(w in common for w in words) >= len(words)


def h32(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def select(rows, limit):
    kept, seen, why, uses = [], set(), {}, {}
    for x in rows:
        for w in set(letters(x["text"])):
            uses[w] = uses.get(w, 0) + 1
    common = {w for w, n in uses.items() if n >= COMMON_IN}
    order = sorted(rows, key=lambda x: (x["quality"]["tier"], -x["duration"]))   # A before B; the longer clip keeps a repeated text
    for x in order:
        def drop(r):
            why[r] = why.get(r, 0) + 1
        if x["quality"]["tier"] not in ("A", "B"):
            drop("tier C"); continue
        if (x.get("music_db") or -99) > 0:
            drop("music louder than the voice"); continue
        if re.search(r"\d", x["text"]):
            drop("digits"); continue
        if not italian(x["text"], common):
            drop("not Italian text"); continue
        if x["duration"] < 1.0:
            drop("shorter than 1 s (the trainer skips them)"); continue
        if not x.get("prompts"):
            drop("no composed directions"); continue
        text = voice_text(x["text_tagged"])
        nt = norm_text(x["text"])   # the words only: a tag must not make a repeated line look new
        if not nt or nt in seen:
            drop("empty or repeated text"); continue
        seen.add(nt)
        item = x["source"]["item"]
        x["cid"] = f"tap-{item}-{int(round(x['source']['start'] * 1000)):08d}"
        x["voice_text"] = text
        kept.append(x)
    kept.sort(key=lambda x: x["cid"])
    ids = [x["cid"] for x in kept]
    assert len(ids) == len(set(ids)), "clip ids are not unique"
    return (kept[:limit] if limit else kept), why


def emotion(x):
    """Fornace Voice's name for the clip's emotion, or None: `emotions` is sorted by z (rarity against the corpus), so the
    first entry must also be the most intense one listed."""
    es = x["emotions"]
    if es and es[0]["name"] in VOICE_EMOTION and es[0]["z"] >= EMOTION_MIN_Z and \
            es[0]["intensity"] >= max(e["intensity"] for e in es):
        return VOICE_EMOTION[es[0]["name"]]
    return None


def prepare(x, out, edge_db):
    """Write the clip as 16-bit WAV, or return why it is dropped. Speech in the first or last 20 ms (within
    `edge_db` of the speech level) is a cut through a word, and a model trained on such clips learns to start or
    stop mid-word. The clip is cut to start LEAD_S before its first word, or before the quiet sound that leads into
    it; `duration` is updated."""
    y, sr = sf.read(x["audio"], dtype="float32", always_2d=True)
    assert sr == RATE and y.shape[1] == 1, f"{x['audio']}: expected mono {RATE} Hz"
    m = y[:, 0].astype(np.float64)
    f = int(0.02 * sr)
    rel, level = levels(m, sr)
    edge = max(10 * np.log10((m[:f] ** 2).mean() + 1e-20), 10 * np.log10((m[-f:] ** 2).mean() + 1e-20)) - level
    if edge > -edge_db:
        return "speech cut at a clip edge"
    start = int(np.argmax(rel >= -SPEECH_DB))
    second = max(0, start - 50)
    sound = second + np.flatnonzero(rel[second:start] >= -SOUND_DB)
    if len(sound) * 0.02 >= LEAD_SOUND_S:
        start = int(sound[0])
    while start and rel[start - 1] >= -SOUND_DB:   # the soft onset of the first word
        start -= 1
    m = m[max(0, start * f - int(LEAD_S * sr)):]
    x["duration"] = len(m) / sr
    if x["duration"] < 1.0:
        return "shorter than 1 s (the trainer skips them)"
    pcm = np.clip(np.round(m * 32768.0), -32768, 32767).astype(np.int16)
    sf.write(os.path.join(out, "audio", x["cid"] + ".wav"), pcm, sr, subtype="PCM_16")
    return None


def embed(out, ids, campplus):
    """CAMPPlus embedding of every clip as the trainer computes it for a row without `speaker_embedding`
    (DenseSFT.campplus: torchaudio resample to 16 kHz, then the model's campplus.onnx)."""
    import torch
    import torchaudio
    from spkemb_extractor import SpkembExtractor
    torch.set_num_threads(1)
    extractor = SpkembExtractor(campplus)

    def one(cid):
        y, sr = sf.read(f"{out}/audio/{cid}.wav", dtype="float32")
        return extractor(torchaudio.functional.resample(torch.from_numpy(y), sr, 16000)[None]).reshape(192).numpy()
    with cf.ThreadPoolExecutor(max(1, (os.cpu_count() or 4) // 2)) as ex:
        return dict(zip(ids, ex.map(one, ids)))


def probe_clips(path):
    """The manifest clips a probe file names."""
    return {item[k] for item in map(json.loads, open(path)) for k in ("prompt_wav", "target_wav") if item.get(k)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="composed dataset from tap's finalize.py and compose.py")
    ap.add_argument("--out", required=True, help="new manifest folder")
    ap.add_argument("--campplus", default=os.path.expanduser("~/Models/fornace-voice-current/campplus.onnx"))
    ap.add_argument("--probe", default=f"{REPO}/train/probe.jsonl", help="free-running probe items (train/official-sft/sft/probe.py)")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--min-pair-cos", type=float, default=0.58)
    ap.add_argument("--prompt-max-s", type=float, default=8.0)
    ap.add_argument("--prompt-min-s", type=float, default=2.0, help="shortest same-speaker reference clip")
    ap.add_argument("--edge-db", type=float, default=15.0, help="drop clips whose first or last 20 ms is within this many dB of the speech level")
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (a trial; the probe is left out)")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.dataset)]
    kept, why = select(rows, a.limit)
    probe = set() if a.limit else probe_clips(a.probe)
    for d in ("audio", "emb"):
        os.makedirs(os.path.join(a.out, d), mode=0o700)
    with cf.ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        dropped = list(ex.map(lambda x: prepare(x, a.out, a.edge_db), kept))
    for reason in filter(None, dropped):
        why[reason] = why.get(reason, 0) + 1
    kept = [x for x, reason in zip(kept, dropped) if not reason]
    print(f"{len(kept)} of {len(rows)} clips kept; dropped: {why}", file=sys.stderr)
    by_item = {}
    for x in kept:
        by_item.setdefault(x["source"]["item"], []).append(x)
    eval_items = {i for i in by_item if h32(i) % a.eval_every == 0}
    # every clip the probe names must be a kept held-out clip, or training would have heard it
    bad = sorted(probe - {f"audio/{x['cid']}.wav" for i in eval_items for x in by_item[i]})
    if bad:
        raise SystemExit(f"{a.probe}: not kept held-out clips: {bad}")
    loud = normalize_loudness(a.out)
    emb = embed(a.out, [x["cid"] for x in kept], a.campplus)
    unit = {cid: e / np.linalg.norm(e) for cid, e in emb.items()}

    by_clip, stats = {}, {"two references": 0, "one reference": 0, "no reference": 0}
    for x in kept:
        cid, item = x["cid"], x["source"]["item"]
        base = {"audio": f"audio/{cid}.wav", "text": x["voice_text"], "language": "Italian", "family": item,
                "clip": cid, "item": item, "collection": x["source"]["collection"], "speaker_cluster": x["speaker"],
                "tier": x["quality"]["tier"], "delivery": x["delivery"], "music_db": x.get("music_db"),
                "split": "eval" if item in eval_items else "train"}
        mine = by_clip.setdefault(cid, [])

        def add(task, suffix="", **kw):
            row = {"id": cid + suffix, "task": task, **base, **kw}
            row.setdefault("speaker_condition", SPEAKER[task])
            mine.append(row)

        def pick(what, n):   # an independent draw per decision, fixed by the clip id
            return h32(f"{cid}:{what}") % n

        refs = sorted(((float(unit[cid] @ unit[p["cid"]]), p["cid"], p) for p in by_item[item]
                       if p is not x and a.prompt_min_s <= p["duration"] <= a.prompt_max_s
                       and p["speaker"] == x["speaker"] and p["speaker_local"] == x["speaker_local"]),
                      key=lambda r: (-r[0], r[1]))
        refs = [r for r in refs if r[0] >= a.min_pair_cos][:2]
        stats[("no reference", "one reference", "two references")[len(refs)]] += 1
        for n, (cos, _, p) in enumerate(refs):
            add("TTS", "-r2" if n else "", prompt_wav=f"audio/{p['cid']}.wav", prompt_text=p.get("fv_text", p.get("ming_text")),
                speaker_condition="reference", pair_campplus_cos=round(cos, 4))
        if not refs:
            add("TTS")
        add("FREEFORM", "-ff", instruction=x["prompts"][pick("direction", len(x["prompts"]))],
            speaker_condition=("none", "zero")[pick("layout", 2)])
        voice = f"emb/{refs[0][1]}.npy" if refs else None
        if voice and emotion(x):
            add("EMOTION", "-emotion", controls={"emotion": EMOTION_ZH[emotion(x)]}, speaker_embedding=voice)
        elif voice and pick("basic", 2):
            add("BASIC", "-basic", controls={"speed": SPEED_ZH[PACE[x["pace"]]], "pitch": LEVEL_ZH["medium"],
                                             "volume": LEVEL_ZH["medium"]}, speaker_embedding=voice)

    train = [r for rs in by_clip.values() for r in rs if r["split"] == "train"]
    def grams(t, n=8):
        w = norm_text(t).split()
        return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    train_texts = {norm_text(r["text"]) for r in train}
    train_grams = set().union(*(grams(t) for t in {r["clip"]: r["text"] for r in train}.values()))
    evalr = [rs[h32(f"{cid}:eval") % len(rs)] for cid, rs in by_clip.items()
             if rs[0]["split"] == "eval" and norm_text(rs[0]["text"]) not in train_texts
             and not grams(rs[0]["text"]) & train_grams]   # no held-out line shares an 8-word run with training (recaps, previews)
    for r in train + evalr:
        if r.get("speaker_embedding"):
            path = os.path.join(a.out, r["speaker_embedding"])
            if not os.path.exists(path):
                np.save(path, emb[os.path.basename(path)[:-4]].astype(np.float32))
                os.chmod(path, 0o600)
    for name, rs in (("train.jsonl", train), ("eval.jsonl", evalr)):
        write_jsonl(os.path.join(a.out, name), [{k: v for k, v in r.items() if k in TRAINER_FIELDS} for r in rs])
    write_jsonl(os.path.join(a.out, "rows-meta.jsonl"),
                [{"id": r["id"], "split": r["split"], "family": r["family"],
                  **{k: v for k, v in r.items() if k not in TRAINER_FIELDS | {"id", "split", "family"}}} for r in train + evalr])
    # the trainer reads only referenced assets; drop WAVs neither a row nor the probe uses
    used = {r["audio"] for r in train + evalr} | {r["prompt_wav"] for r in train + evalr if r.get("prompt_wav")}
    used |= probe
    if not a.limit:
        shutil.copyfile(a.probe, os.path.join(a.out, "probe.jsonl"))
        os.chmod(os.path.join(a.out, "probe.jsonl"), 0o600)
    for f in os.listdir(os.path.join(a.out, "audio")):
        if f"audio/{f}" not in used:
            os.remove(os.path.join(a.out, "audio", f))
    n_mix = write_mix(a.out)
    dur = {x["cid"]: x["duration"] for x in kept}
    hours = lambda rs: round(sum(dur[c] for c in {r["clip"] for r in rs}) / 3600, 2)
    tasks = lambda rs: {t: sum(f"{r['task']}/{r['speaker_condition']}" == t for r in rs)
                        for t in sorted({f"{r['task']}/{r['speaker_condition']}" for r in rs})}
    summary = {"clips": len(kept), "eval_items": sorted(eval_items), "train_rows": len(train), "eval_rows": len(evalr),
               "unique_audio_hours": {"train": hours(train), "eval": hours(evalr)},
               "row_exposure_hours": {"train": round(sum(dur[r["clip"]] for r in train) / 3600, 2)},
               "references": stats, "tasks": {"train": tasks(train), "eval": tasks(evalr)},
               "dropped": why, "loudness": loud, "mix_rows": n_mix}
    json.dump(summary, open(f"{a.out}/manifest-summary.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
