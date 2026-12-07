#!/usr/bin/env python3
"""Build the unified 8-language SFT manifest from one or more `tap` / multilingual composed JSONL datasets.

Self-contained (no external corpus/v4 imports). Produces train.jsonl, eval.jsonl, rows-meta.jsonl,
loudness.json, mix.json, manifest-summary.json, audio/, emb/, and optional probe.jsonl.

Unified v2 English direction contract (zero legacy BASIC task, zero Chinese JSON keys/values):
  Row 1 (50% of rows): FREEFORM + speaker_condition="reference" (same-speaker prompt_wav selected to
      minimize emotion overlap with target, preventing prosody copying) + acting-only English direction.
  Row 2 (50% of rows, split 50 / 30 / 20 by deterministic clip hash):
    - 25% total: FREEFORM + speaker_condition="embedding" (reference CAMPPlus .npy only, no prompt_wav)
      + acting-only English direction (matches explicit -e strong acting without neutral latent damping).
    - 15% total: TTS + speaker_condition="reference" (plain voice cloning, no instruction).
    - 10% total: FREEFORM + speaker_condition="zero"/"none" + full timbre+acting direction (voice design).

Balances every included language up to --max-hours-per-lang (default 45.0 kept speech hours per language,
360 h total across 8 languages: Italian, English, Spanish, French, German, Japanese, Korean, Chinese).

Usage:
  python3 corpus/manifest_tap.py --dataset it.jsonl en.jsonl ... --out MANIFEST_DIR [--max-hours-per-lang 45]
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import unicodedata
import wave

import numpy as np
import soundfile as sf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{REPO}/train/official-sft")
from sft.meter import SOUND_DB, SPEECH_DB, levels  # noqa: E402

RATE = 44100
TRAINER_FIELDS = {
    "id", "audio", "text", "language", "task", "instruction", "controls",
    "instruction_schema", "prompt_wav", "prompt_text", "speaker_condition", "speaker_embedding",
}

LANG_CANONICAL = {
    "it": "Italian", "italian": "Italian",
    "en": "English", "english": "English",
    "es": "Spanish", "spanish": "Spanish",
    "fr": "French", "french": "French",
    "de": "German", "german": "German",
    "ja": "Japanese", "jp": "Japanese", "jpn": "Japanese", "japanese": "Japanese",
    "ko": "Korean", "kor": "Korean", "korean": "Korean",
    "zh": "Chinese", "zh-cn": "Chinese", "zho": "Chinese", "cmn": "Chinese", "chinese": "Chinese",
}
CJK_LANGUAGES = {"Japanese", "Chinese"}

# Pipeline inline vocalization tags -> Fornace Voice PARALINGUISTIC_TAGS.
# [inhale] / [breath] are dropped because restoration silences most non-speech breaths.
VOICE_TAG = {
    "sigh": "[Sigh]", "laugh": "[Laughter]", "chuckle": "[Laughter]", "giggle": "[Laughter]",
    "snicker": "[Laughter]", "cough": "[Cough]", "throat_clear": "[Cough]",
    "gasp": "[Surprise-ah]", "grunt": "[Dissatisfaction-hnn]", "groan": "[Dissatisfaction-hnn]",
}

VOICE_EMOTION = {
    "elation": "happy", "amusement": "happy", "joy": "happy", "happy": "happy",
    "sadness": "sad", "sad": "sad",
    "anger": "angry", "angry": "angry",
    "fear": "fearful", "fearful": "fearful",
    "disgust": "disgusted", "disgusted": "disgusted",
    "surprise": "surprised", "surprised": "surprised",
}
EMOTION_PHRASE = {
    "happy": "warm, cheerful, happy delivery",
    "sad": "tender, somber, sad delivery",
    "angry": "firm, intense, angry delivery",
    "fearful": "tense, anxious, fearful delivery",
    "disgusted": "sharp, disdainful, disgusted delivery",
    "surprised": "animated, startled, surprised delivery",
    "neutral": "natural, calm conversational delivery",
}
PACE_PHRASE = {"slow": "unhurried, slow pace", "medium": "medium pace", "fast": "brisk pace"}

EMOTION_MIN_Z = 2.5
LEAD_S = 0.1
LEAD_SOUND_S = 0.2
COMMON_IN = 20

FUNCTION_WORDS_BY_LANG = {
    "Italian": set(
        "che non di la il è e un una per sono mi ma ho hai ha lo le gli si ti ci se con del della questo come "
        "cosa più anche io tu lui noi".split()
    ),
    "English": set(
        "the you is are and of it that this what with for was my your have to not we they he she do be on at all "
        "can will there here i'm it's don't".split()
    ),
    "Spanish": set(
        "que de no la el en y es un una por con para los las se me te lo le su si pero como más todo esto yo tú".split()
    ),
    "French": set(
        "de la le et les des en un une du que est pas je tu il elle nous vous ne ce qui pour dans sur avec mais plus tout".split()
    ),
    "German": set(
        "der die das und ist nicht ich du er sie wir ihr es ein eine zu in mit von auf für den dem des sich aber auch".split()
    ),
}
LATIN_WORD_RE = re.compile(r"[a-zà-öø-ÿ']+")
CJK_SPACE_RE = re.compile(r"(?<=[\u3040-\u30ff\u3400-\u9fff\u3005])\s+(?=[\u3040-\u30ff\u3400-\u9fff\u3005])")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def h32(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)


def canonical_language(raw: str | None, default: str) -> str:
    key = (raw or "").strip().lower().replace("_", "-")
    if not key:
        return default
    if key not in LANG_CANONICAL:
        raise ValueError(f"Unsupported language {raw!r}; expected one of {sorted(set(LANG_CANONICAL.values()))}")
    return LANG_CANONICAL[key]


def voice_text(tagged: str, lang: str = "Italian") -> str:
    def sub(m: re.Match) -> str:
        return VOICE_TAG.get(m.group(1).lower(), "")
    out = re.sub(r"\s+", " ", re.sub(r"\[(\w+)\]", sub, tagged or "")).strip()
    if lang in CJK_LANGUAGES:
        out = CJK_SPACE_RE.sub("", out)
    return out


def norm_text(s: str) -> str:
    """Unicode-aware text normalizer preserving Latin, Kana, Hanzi, Hangul, and digits."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"\[[^\]]+\]", " ", s)  # strip inline vocal tags for dedup
    chars = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N"):
            chars.append(ch)
        elif ch.isspace():
            chars.append(" ")
        else:
            chars.append(" ")
    return re.sub(r"\s+", " ", "".join(chars)).strip()


def text_grams(text: str, lang: str) -> set[str]:
    """8-word shingles for spaced scripts; 12-char shingles for CJK scripts."""
    nt = norm_text(text)
    if not nt:
        return set()
    if lang in CJK_LANGUAGES:
        compact = nt.replace(" ", "")
        n = 12
        return {compact[i:i + n] for i in range(max(0, len(compact) - n + 1))} if len(compact) >= n else set()
    words = nt.split()
    n = 8
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))} if len(words) >= n else set()


def is_cjk_char(ch: str) -> bool:
    o = ord(ch)
    return 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF


def is_kana_char(ch: str) -> bool:
    o = ord(ch)
    return 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or o == 0x3005


def is_hangul_char(ch: str) -> bool:
    o = ord(ch)
    return 0xAC00 <= o <= 0xD7A3 or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F


def valid_script(text: str, lang: str, common_it: set[str]) -> bool:
    if not text or "<" in text:
        return False
    # Reject raw timestamps or long numeric codes while allowing ordinary spoken numbers.
    if re.search(r"\d+:\d+|\d{5,}", text):
        return False
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if not letters:
        return False
    n = len(letters)
    if lang == "Japanese":
        return sum(is_kana_char(c) or is_cjk_char(c) for c in letters) / n >= 0.55
    if lang == "Chinese":
        if any(is_kana_char(c) or is_hangul_char(c) for c in letters):
            return False
        return sum(is_cjk_char(c) for c in letters) / n >= 0.55
    if lang == "Korean":
        return sum(is_hangul_char(c) for c in letters) / n >= 0.55
    # Latin languages (Italian, English, Spanish, French, German)
    latin = sum("LATIN" in unicodedata.name(c, "") for c in letters)
    if latin / n < 0.70:
        return False
    words = LATIN_WORD_RE.findall(text.lower())
    if lang == "Italian":
        if sum(w in FUNCTION_WORDS_BY_LANG["English"] for w in words) > sum(w in FUNCTION_WORDS_BY_LANG["Italian"] for w in words):
            return False
        plain_w = re.findall(r"[a-zà-ú]+", text.lower())
        if len(plain_w) >= 4 and common_it and 4 * sum(w in common_it for w in plain_w) < len(plain_w):
            return False
    elif len(words) >= 5 and lang in FUNCTION_WORDS_BY_LANG:
        own = sum(w in FUNCTION_WORDS_BY_LANG[lang] for w in words)
        best_other = max(
            sum(w in sw for w in words)
            for other_lg, sw in FUNCTION_WORDS_BY_LANG.items()
            if other_lg != lang
        )
        if best_other > own + 1:
            return False
    return True


def clip_emotion(x: dict) -> str | None:
    """Return strongest mapped basic English emotion across all salient emotions in x['emotions']."""
    es = x.get("emotions") or []
    best: tuple[float, float, str] | None = None
    for e in es:
        name = VOICE_EMOTION.get(str(e.get("name", "")).lower())
        if not name:
            continue
        z = float(e.get("z", 0.0))
        intensity = float(e.get("intensity", 0.0))
        if z >= EMOTION_MIN_Z:
            cand = (intensity, z, name)
            if best is None or cand > best:
                best = cand
    return best[2] if best else None


def acting_direction(x: dict, *, include_timbre: bool, pick_idx: int) -> str:
    """Build English acting direction.

    When include_timbre=False (for reference / embedding conditioning), prefers LLM-composed
    `acting_prompts` from compose.py (varied natural-English acting-only directions with zero
    timbre/gender descriptors that would fight the speaker slot), falling back to structured facts.
    When include_timbre=True (for zero / none voice design), uses full composed `prompts`.
    """
    if include_timbre and x.get("prompts"):
        prompts = x["prompts"]
        return prompts[pick_idx % len(prompts)]
    if not include_timbre and x.get("acting_prompts"):
        act_prompts = x["acting_prompts"]
        return act_prompts[pick_idx % len(act_prompts)]

    emo = clip_emotion(x) or "neutral"
    delivery = str(x.get("delivery") or "").strip().lower()
    pace = PACE_PHRASE.get(str(x.get("pace") or "medium").strip().lower(), "medium pace")

    parts = [EMOTION_PHRASE[emo]]
    if delivery and delivery not in ("neutral", "normal", "conversational"):
        parts.append(f"{delivery} style")
    parts.append(pace)

    # Optional speaker-relative energy/pitch cues if computed upstream (never raw post-norm RMS).
    arousal_z = x.get("arousal_z")
    if isinstance(arousal_z, (int, float)):
        if arousal_z >= 0.8:
            parts.append("high vocal energy")
        elif arousal_z <= -0.8:
            parts.append("soft, restrained energy")
    pitch_z = x.get("pitch_z")
    if isinstance(pitch_z, (int, float)):
        if pitch_z >= 0.8:
            parts.append("elevated pitch inflection")
        elif pitch_z <= -0.8:
            parts.append("lower pitch inflection")

    out = ", ".join(parts)
    return out[0].upper() + out[1:] + "."


def format_prompt_text(text: str, lang: str) -> str:
    """Ensure prompt_text separates cleanly from target text at tokenization boundary."""
    t = (text or "").strip()
    if not t:
        return t
    if lang not in CJK_LANGUAGES and not t.endswith(" "):
        t += " "
    return t


def select(rows: list[dict], *, default_lang: str, max_hours_per_lang: float, limit: int) -> tuple[list[dict], dict]:
    why: dict[str, int] = {}

    def drop(reason: str) -> None:
        why[reason] = why.get(reason, 0) + 1

    # Compute Italian common-word table for Italian-vs-garbled-song filter.
    uses_it: dict[str, int] = {}
    for x in rows:
        lang = canonical_language(x.get("language") or (x.get("source") or {}).get("language"), default_lang)
        x["_lang"] = lang
        if lang == "Italian":
            for w in set(re.findall(r"[a-zà-ú]+", (x.get("text") or "").lower())):
                uses_it[w] = uses_it.get(w, 0) + 1
    common_it = {w for w, n in uses_it.items() if n >= COMMON_IN}

    # Prefer tier A before B, clean non-music before higher music, longer clips before short duplicates.
    order = sorted(
        rows,
        key=lambda x: (
            x["_lang"],
            (x.get("quality") or {}).get("tier", "C"),
            round(float(x.get("music_db") if x.get("music_db") is not None else -99.0), 1),
            -float(x.get("duration", 0.0)),
        ),
    )

    kept_by_lang: dict[str, list[dict]] = collections.defaultdict(list)
    dur_by_lang: dict[str, float] = collections.defaultdict(float)
    seen_text: dict[str, set[str]] = collections.defaultdict(set)
    cap_s = max_hours_per_lang * 3600.0 if max_hours_per_lang > 0 else float("inf")
    select_cap_s = cap_s * 1.15 if cap_s < float("inf") else cap_s

    for x in order:
        lang = x["_lang"]
        tier = (x.get("quality") or {}).get("tier", "C")
        if tier not in ("A", "B"):
            drop("tier C")
            continue
        if (x.get("music_db") if x.get("music_db") is not None else -99.0) > 0:
            drop("music louder than voice")
            continue
        raw_text = x.get("text") or ""
        if not valid_script(raw_text, lang, common_it):
            drop(f"invalid script ({lang})")
            continue
        dur = float(x.get("duration", 0.0))
        if dur < 1.0 or dur > 30.0:
            drop("duration outside [1s, 30s]")
            continue
        vtext = voice_text(x.get("text_tagged") or raw_text, lang)
        nt = norm_text(raw_text)
        if not vtext or not nt or nt in seen_text[lang]:
            drop("empty or repeated text")
            continue
        if dur_by_lang[lang] >= select_cap_s:
            drop(f"over language cap ({lang})")
            continue
        seen_text[lang].add(nt)
        src = x.get("source") or {}
        item = src.get("item") or "item"
        start_ms = int(round(float(src.get("start", 0.0)) * 1000))
        lang_tag = lang[:2].lower()
        x["cid"] = f"tap-{lang_tag}-{item}-{start_ms:08d}"
        x["voice_text"] = vtext
        kept_by_lang[lang].append(x)
        dur_by_lang[lang] += dur

    kept = [x for lang in sorted(kept_by_lang) for x in kept_by_lang[lang]]
    kept.sort(key=lambda x: x["cid"])
    ids = [x["cid"] for x in kept]
    assert len(ids) == len(set(ids)), "clip ids are not unique"
    return (kept[:limit] if limit else kept), why


def prepare(x: dict, out: str, edge_db: float) -> str | None:
    y, sr = sf.read(x["audio"], dtype="float32", always_2d=True)
    if sr != RATE or y.shape[1] != 1:
        return f"expected mono {RATE} Hz, got {y.shape[1]}ch {sr}Hz"
    m = y[:, 0].astype(np.float64)
    f = int(0.02 * sr)
    if len(m) < 2 * f:
        return "shorter than 40 ms"
    rel, level = levels(m, sr)
    edge = max(10 * np.log10((m[:f] ** 2).mean() + 1e-20), 10 * np.log10((m[-f:] ** 2).mean() + 1e-20)) - level
    if edge > -edge_db:
        return "speech cut at clip edge"
    start = int(np.argmax(rel >= -SPEECH_DB))
    second = max(0, start - 50)
    sound = second + np.flatnonzero(rel[second:start] >= -SOUND_DB)
    if len(sound) * 0.02 >= LEAD_SOUND_S:
        start = int(sound[0])
    while start and rel[start - 1] >= -SOUND_DB:
        start -= 1
    m = m[max(0, start * f - int(LEAD_S * sr)):]
    x["duration"] = len(m) / sr
    if x["duration"] < 1.0:
        return "shorter than 1 s after trim"
    pcm = np.clip(np.round(m * 32768.0), -32768, 32767).astype(np.int16)
    sf.write(os.path.join(out, "audio", x["cid"] + ".wav"), pcm, sr, subtype="PCM_16")
    return None


def normalize_loudness(out: str, target_db: float = -22.0, peak_max: float = 0.85) -> dict:
    files = {}
    for p in sorted(glob.glob(os.path.join(out, "audio", "*.wav"))):
        with wave.open(p) as w:
            sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            if (ch, sw) != (1, 2):
                raise SystemExit(f"{p}: expected mono 16-bit, got {ch} ch {sw * 8}-bit")
            x = np.frombuffer(w.readframes(n), np.int16).astype(np.float64) / 32768.0
        f = int(0.02 * sr)
        fr = x[: len(x) // f * f].reshape(-1, f)
        db = 10 * np.log10((fr ** 2).mean(1) + 1e-20)
        active = fr[db >= db.max() - 30]
        level = 10 * np.log10((active ** 2).mean() + 1e-20)
        peak = np.abs(x).max()
        gain_db = min(target_db - level, 20 * np.log10(peak_max / max(peak, 1e-9)))
        y = np.clip(np.round(x * 10 ** (gain_db / 20) * 32768.0), -32768, 32767).astype(np.int16)
        tmp = p + ".tmp"
        with wave.open(tmp, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(y.tobytes())
        os.chmod(tmp, 0o600)
        os.replace(tmp, p)
        files[os.path.basename(p)] = {
            "speech_db": round(float(level), 2),
            "peak_db": round(float(20 * np.log10(max(peak, 1e-9))), 2),
            "gain_db": round(float(gain_db), 2),
            "peak_limited": bool(gain_db < target_db - level - 1e-9),
        }
    gains = np.array([v["gain_db"] for v in files.values()]) if files else np.array([0.0])
    summary = {
        "files": len(files),
        "target_db": target_db,
        "peak": peak_max,
        "gain_db_p5_p50_p95": [round(float(np.percentile(gains, q)), 2) for q in (5, 50, 95)],
        "peak_limited": sum(v["peak_limited"] for v in files.values()),
    }
    with open(os.path.join(out, "loudness.json"), "w") as fo:
        json.dump({"summary": summary, "files": files}, fo, indent=1)
    return summary


def write_jsonl(path: str, rs: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.chmod(path, 0o600)


def write_mix(out: str, languages: list[str]) -> int:
    meta = {}
    with open(os.path.join(out, "rows-meta.jsonl")) as f:
        for line in f:
            m = json.loads(line)
            meta[m["id"]] = m
    row_sources, digests = {}, {}

    def digest(rel: str) -> str:
        if rel not in digests:
            digests[rel] = sha256_file(os.path.join(out, rel))
        return digests[rel]

    for split in ("train", "eval"):
        with open(os.path.join(out, f"{split}.jsonl")) as f:
            for line in f:
                row = json.loads(line)
                assets = {k: digest(row[k]) for k in ("audio", "prompt_wav", "speaker_embedding") if row.get(k)}
                m = meta[row["id"]]
                if m["split"] != split:
                    raise ValueError(f"{row['id']}: rows-meta split {m['split']} != {split}")
                row_sources[row["id"]] = {
                    "split": split,
                    "kind": m.get("language", "multilingual").lower(),
                    "assets": assets,
                    "family": m["family"],
                }
    mix = {
        "schema": "fornace-voice-mix-v2",
        "prompt_schema": "english_freeform",
        "languages": sorted(languages),
        "output_sha256": {
            "train": sha256_file(os.path.join(out, "train.jsonl")),
            "eval": sha256_file(os.path.join(out, "eval.jsonl")),
        },
        "row_sources": row_sources,
        "note": "Unified English FREEFORM multilingual manifest (zero basic task, zero Chinese tags).",
    }
    with open(os.path.join(out, "mix.json"), "w") as f:
        json.dump(mix, f, ensure_ascii=False)
    os.chmod(os.path.join(out, "mix.json"), 0o600)
    return len(row_sources)


def embed(out: str, ids: list[str], campplus: str) -> dict[str, np.ndarray]:
    import torch
    import torchaudio
    from spkemb_extractor import SpkembExtractor

    torch.set_num_threads(1)
    extractor = SpkembExtractor(campplus)

    def one(cid: str) -> np.ndarray:
        y, sr = sf.read(f"{out}/audio/{cid}.wav", dtype="float32")
        return extractor(torchaudio.functional.resample(torch.from_numpy(y), sr, 16000)[None]).reshape(192).numpy()

    with cf.ThreadPoolExecutor(max(1, (os.cpu_count() or 4) // 2)) as ex:
        return dict(zip(ids, ex.map(one, ids)))


def pick_anti_copy_ref(
    x: dict,
    candidates: list[dict],
    unit: dict[str, np.ndarray],
    *,
    min_pair_cos: float,
    prompt_min_s: float,
    prompt_max_s: float,
) -> tuple[float, dict] | None:
    """Select a same-speaker reference above min_pair_cos while preferring a calm/different-emotion clip
    so FREEFORM + prompt_wav teaches mic/room/voice inheritance without copying reference prosody."""
    cid = x["cid"]
    target_emo = clip_emotion(x) or "neutral"
    scored = []
    for p in candidates:
        if p is x:
            continue
        if not (prompt_min_s <= p["duration"] <= prompt_max_s):
            continue
        if p.get("speaker") != x.get("speaker") or p.get("speaker_local") != x.get("speaker_local"):
            continue
        cos = float(unit[cid] @ unit[p["cid"]])
        if cos < min_pair_cos:
            continue
        p_emo = clip_emotion(p) or "neutral"
        # Tier 0: calm/neutral ref for emotional target, or different emotion; Tier 1: neutral->neutral; Tier 2: same non-neutral emotion
        if target_emo != "neutral" and p_emo == "neutral":
            emo_penalty = 0
        elif p_emo != target_emo:
            emo_penalty = 1
        elif target_emo == "neutral":
            emo_penalty = 1
        else:
            emo_penalty = 2
        scored.append((emo_penalty, -cos, p["cid"], cos, p))
    if not scored:
        return None
    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    return scored[0][3], scored[0][4]


def probe_clips(path: str) -> set[str]:
    return {item[k] for item in map(json.loads, open(path)) for k in ("prompt_wav", "target_wav") if item.get(k)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", nargs="+", required=True, help="one or more composed JSONL datasets")
    ap.add_argument("--out", required=True, help="output manifest directory")
    ap.add_argument("--default-language", default="Italian", help="fallback language when a row omits language")
    ap.add_argument("--max-hours-per-lang", type=float, default=45.0, help="kept speech hour cap per language (0=unlimited)")
    ap.add_argument("--campplus", default=os.path.expanduser("~/Models/fornace-voice-current/campplus.onnx"))
    ap.add_argument("--probe", default="", help="optional probe JSONL whose clips must all land in eval")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--min-pair-cos", type=float, default=0.58)
    ap.add_argument("--prompt-max-s", type=float, default=8.0)
    ap.add_argument("--prompt-min-s", type=float, default=2.0)
    ap.add_argument("--edge-db", type=float, default=15.0)
    ap.add_argument("--audio-prefix-map", action="append", default=[], help="remap OLD=NEW path prefix on audio paths")
    ap.add_argument("--limit", type=int, default=0, help="first N kept clips only (trial)")
    a = ap.parse_args()

    prefix_maps = []
    for spec in a.audio_prefix_map:
        if "=" not in spec:
            raise SystemExit(f"Invalid --audio-prefix-map {spec!r}; expected OLD=NEW")
        prefix_maps.append(spec.split("=", 1))

    rows = []
    for ds_path in a.dataset:
        with open(ds_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    for old_p, new_p in prefix_maps:
                        if r.get("audio", "").startswith(old_p):
                            r["audio"] = new_p + r["audio"][len(old_p):]
                    rows.append(r)

    default_lang = canonical_language(a.default_language, "Italian")
    kept, why = select(rows, default_lang=default_lang, max_hours_per_lang=a.max_hours_per_lang, limit=a.limit)
    probe = set() if (a.limit or not a.probe) else probe_clips(a.probe)

    for d in ("audio", "emb"):
        os.makedirs(os.path.join(a.out, d), mode=0o700, exist_ok=True)

    with cf.ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        dropped = list(ex.map(lambda x: prepare(x, a.out, a.edge_db), kept))
    for reason in filter(None, dropped):
        why[reason] = why.get(reason, 0) + 1
    kept = [x for x, reason in zip(kept, dropped) if not reason]
    # Enforce exact post-trim kept-speech-hour cap per language (preserving tier/quality priority).
    if a.max_hours_per_lang > 0:
        exact_cap_s = a.max_hours_per_lang * 3600.0
        trimmed, lang_s = [], collections.defaultdict(float)
        by_prio = sorted(
            kept,
            key=lambda x: (
                x["_lang"],
                (x.get("quality") or {}).get("tier", "C"),
                round(float(x.get("music_db") if x.get("music_db") is not None else -99.0), 1),
                -float(x["duration"]),
            ),
        )
        for x in by_prio:
            lg = x["_lang"]
            if lang_s[lg] >= exact_cap_s:
                why[f"over exact language cap ({lg})"] = why.get(f"over exact language cap ({lg})", 0) + 1
                continue
            lang_s[lg] += x["duration"]
            trimmed.append(x)
        kept = sorted(trimmed, key=lambda x: x["cid"])
    print(f"{len(kept)} of {len(rows)} clips kept; dropped: {why}", file=sys.stderr)

    # Family key includes language so different dubs of the same episode split consistently by episode family.
    by_item: dict[str, list[dict]] = collections.defaultdict(list)
    for x in kept:
        item_name = (x.get("source") or {}).get("item") or "item"
        by_item[f"{x['_lang']}:{item_name}"].append(x)
    eval_items = {k for k in by_item if h32(k.split(":", 1)[1]) % a.eval_every == 0}

    if probe:
        bad = sorted(probe - {f"audio/{x['cid']}.wav" for k in eval_items for x in by_item[k]})
        if bad:
            raise SystemExit(f"{a.probe}: not kept held-out clips: {bad}")

    loud = normalize_loudness(a.out)
    emb = embed(a.out, [x["cid"] for x in kept], a.campplus)
    unit = {cid: e / max(float(np.linalg.norm(e)), 1e-9) for cid, e in emb.items()}

    by_clip: dict[str, list[dict]] = {}
    ref_stats = {"paired": 0, "unpaired": 0}
    for x in kept:
        cid = x["cid"]
        lang = x["_lang"]
        src_obj = x.get("source") or {}
        item = src_obj.get("item") or "item"
        item_key = f"{lang}:{item}"
        base = {
            "audio": f"audio/{cid}.wav",
            "text": x["voice_text"],
            "language": lang,
            "family": item,
            "clip": cid,
            "item": item,
            "collection": src_obj.get("collection", ""),
            "speaker_cluster": x.get("speaker"),
            "tier": (x.get("quality") or {}).get("tier"),
            "delivery": x.get("delivery"),
            "music_db": x.get("music_db"),
            "split": "eval" if item_key in eval_items else "train",
        }
        mine = by_clip.setdefault(cid, [])

        def add(task: str, suffix: str = "", **kw) -> None:
            mine.append({"id": cid + suffix, "task": task, **base, **kw})

        def pick(what: str, n: int) -> int:
            return h32(f"{cid}:{what}") % n

        ref = pick_anti_copy_ref(
            x,
            by_item[item_key],
            unit,
            min_pair_cos=a.min_pair_cos,
            prompt_min_s=a.prompt_min_s,
            prompt_max_s=a.prompt_max_s,
        )
        act_dir = acting_direction(x, include_timbre=False, pick_idx=pick("act", 7))
        full_dir = acting_direction(x, include_timbre=True, pick_idx=pick("full", 7))

        if ref is not None:
            ref_stats["paired"] += 1
            cos, p = ref
            ref_wav = f"audio/{p['cid']}.wav"
            ref_txt = format_prompt_text(p["voice_text"], lang)
            ref_emb = f"emb/{p['cid']}.npy"
            # Row 1 (50%): FREEFORM + reference prompt_wav + acting-only English direction
            add(
                "FREEFORM",
                "-ffref",
                instruction=act_dir,
                prompt_wav=ref_wav,
                prompt_text=ref_txt,
                speaker_condition="reference",
                pair_campplus_cos=round(cos, 4),
            )
            # Row 2 (50%): 50% FREEFORM+embedding (25% total), 30% TTS+reference (15%), 20% FREEFORM+zero/none (10%)
            bucket = pick("row2", 10)
            if bucket < 5:
                add(
                    "FREEFORM",
                    "-ffemb",
                    instruction=act_dir,
                    speaker_condition="embedding",
                    speaker_embedding=ref_emb,
                    pair_campplus_cos=round(cos, 4),
                )
            elif bucket < 8:
                add(
                    "TTS",
                    "-tts",
                    prompt_wav=ref_wav,
                    prompt_text=ref_txt,
                    speaker_condition="reference",
                    pair_campplus_cos=round(cos, 4),
                )
            else:
                add(
                    "FREEFORM",
                    "-ffvd",
                    instruction=full_dir,
                    speaker_condition=("zero", "none")[pick("vdlayout", 2)],
                )
        else:
            ref_stats["unpaired"] += 1
            # Unpaired clip: 1 FREEFORM voice-design row + 1 plain TTS target row.
            add(
                "FREEFORM",
                "-ffvd",
                instruction=full_dir,
                speaker_condition=("zero", "none")[pick("vdlayout", 2)],
            )
            add("TTS", "-tts", speaker_condition="target")

    train = [r for rs in by_clip.values() for r in rs if r["split"] == "train"]

    train_texts_by_lang: dict[str, set[str]] = collections.defaultdict(set)
    train_grams_by_lang: dict[str, set[str]] = collections.defaultdict(set)
    seen_train_clips: set[str] = set()
    for r in train:
        if r["clip"] in seen_train_clips:
            continue
        seen_train_clips.add(r["clip"])
        lg = r["language"]
        train_texts_by_lang[lg].add(norm_text(r["text"]))
        train_grams_by_lang[lg].update(text_grams(r["text"], lg))

    evalr = []
    for cid, rs in by_clip.items():
        if rs[0]["split"] != "eval":
            continue
        lg = rs[0]["language"]
        if norm_text(rs[0]["text"]) in train_texts_by_lang[lg]:
            continue
        if text_grams(rs[0]["text"], lg) & train_grams_by_lang[lg]:
            continue
        evalr.append(rs[h32(f"{cid}:eval") % len(rs)])

    for r in train + evalr:
        if r.get("speaker_embedding"):
            path = os.path.join(a.out, r["speaker_embedding"])
            if not os.path.exists(path):
                np.save(path, emb[os.path.basename(path)[:-4]].astype(np.float32))
                os.chmod(path, 0o600)

    for name, rs in (("train.jsonl", train), ("eval.jsonl", evalr)):
        write_jsonl(os.path.join(a.out, name), [{k: v for k, v in r.items() if k in TRAINER_FIELDS} for r in rs])
    write_jsonl(
        os.path.join(a.out, "rows-meta.jsonl"),
        [
            {
                "id": r["id"],
                "split": r["split"],
                "family": r["family"],
                "language": r["language"],
                **{k: v for k, v in r.items() if k not in TRAINER_FIELDS | {"id", "split", "family", "language"}},
            }
            for r in train + evalr
        ],
    )

    used = {r["audio"] for r in train + evalr} | {r["prompt_wav"] for r in train + evalr if r.get("prompt_wav")}
    used |= probe
    if a.probe and not a.limit:
        shutil.copyfile(a.probe, os.path.join(a.out, "probe.jsonl"))
        os.chmod(os.path.join(a.out, "probe.jsonl"), 0o600)
    elif not a.probe and evalr:
        # Auto-build a balanced multilingual probe (only valid probe speaker_conditions: reference, embedding, zero, none),
        # interleaved round-robin across all languages so slicing [:16] covers every language evenly.
        ref_wav_by_clip = {
            r["clip"]: (r["prompt_wav"], r["prompt_text"])
            for rs in by_clip.values() for r in rs
            if r["split"] == "eval" and r.get("prompt_wav") and r.get("prompt_text")
        }
        slot_order = [("FREEFORM", "reference"), ("FREEFORM", "embedding"), ("TTS", "reference"), ("FREEFORM", "vd")]
        by_lang_slots: dict[str, dict[tuple[str, str], dict]] = {}
        for lg in sorted({r["language"] for r in evalr}):
            lg_tag = lg[:2].lower()
            slots_map: dict[tuple[str, str], dict] = {}
            for r in (x for x in evalr if x["language"] == lg):
                cond = r["speaker_condition"]
                if cond not in {"reference", "embedding", "zero", "none"}:
                    continue
                slot = (r["task"], "vd" if cond in {"zero", "none"} else cond)
                if slot in slots_map:
                    continue
                item_p = {
                    "pid": f"{lg_tag}-{r['task'].lower()}-{cond}",
                    "task": r["task"],
                    "language": lg,
                    "text": r["text"],
                    "speaker_condition": cond,
                    "target_wav": r["audio"],
                }
                if r.get("instruction"):
                    item_p["instruction"] = r["instruction"]
                if cond == "reference":
                    item_p["prompt_wav"] = r["prompt_wav"]
                    item_p["prompt_text"] = r["prompt_text"]
                elif cond == "embedding":
                    if r["clip"] not in ref_wav_by_clip:
                        continue
                    item_p["prompt_wav"] = ref_wav_by_clip[r["clip"]][0]
                    used.add(item_p["prompt_wav"])
                used.add(r["audio"])
                slots_map[slot] = item_p
                if len(slots_map) >= len(slot_order):
                    break
            by_lang_slots[lg] = slots_map
        auto_probe = [
            by_lang_slots[lg][slot]
            for slot in slot_order
            for lg in sorted(by_lang_slots)
            if slot in by_lang_slots[lg]
        ]
        if auto_probe:
            write_jsonl(os.path.join(a.out, "probe.jsonl"), auto_probe)
    for f in os.listdir(os.path.join(a.out, "audio")):
        if f"audio/{f}" not in used:
            os.remove(os.path.join(a.out, "audio", f))

    present_langs = sorted({r["language"] for r in train})
    n_mix = write_mix(a.out, present_langs)
    dur = {x["cid"]: x["duration"] for x in kept}
    hours = lambda rs: round(sum(dur[c] for c in {r["clip"] for r in rs}) / 3600, 2)
    hours_by_lang = lambda rs: {
        lg: round(sum(dur[c] for c in {r["clip"] for r in rs if r["language"] == lg}) / 3600, 2)
        for lg in sorted({r["language"] for r in rs})
    }
    tasks = lambda rs: {
        t: sum(f"{r['task']}/{r['speaker_condition']}" == t for r in rs)
        for t in sorted({f"{r['task']}/{r['speaker_condition']}" for r in rs})
    }
    summary = {
        "clips": len(kept),
        "languages": present_langs,
        "eval_items": len(eval_items),
        "train_rows": len(train),
        "eval_rows": len(evalr),
        "unique_audio_hours": {"train": hours(train), "eval": hours(evalr)},
        "unique_audio_hours_by_language": {"train": hours_by_lang(train), "eval": hours_by_lang(evalr)},
        "row_exposure_hours": {"train": round(sum(dur[r["clip"]] for r in train) / 3600, 2)},
        "references": ref_stats,
        "tasks": {"train": tasks(train), "eval": tasks(evalr)},
        "dropped": why,
        "loudness": loud,
        "mix_rows": n_mix,
    }
    with open(f"{a.out}/manifest-summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
