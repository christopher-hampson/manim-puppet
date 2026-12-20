"""Automatic lip sync: audio file -> :class:`VisemeTrack`.

Two engines:

``"builtin"``
    No extra software. Decodes the audio with PyAV (installed with Manim, so
    MP3, WAV, M4A, OGG... all work), then classifies 10 ms frames into
    Character Animator visemes from loudness, noisiness and vowel formants
    (LPC). Language independent, fast, good for most dialogue.

``"rhubarb"``
    Uses `Rhubarb Lip Sync <https://github.com/DanielSWolf/rhubarb-lip-sync>`_
    if its ``rhubarb`` binary is on ``PATH`` (or given as ``rhubarb_path``).
    Slower but more accurate for English, especially with a transcript.

Results are cached next to nothing: call :meth:`VisemeTrack.save` yourself, or
use :func:`lipsync_cached`, which stores ``<audio>.visemes.json`` and reuses it
until the audio changes.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from .tracks import VisemeTrack

SR = 16000
HOP = 0.010
WIN = 0.025


# --------------------------------------------------------------------------
# audio
# --------------------------------------------------------------------------
def load_audio(path, sr: int = SR) -> np.ndarray:
    """Decode any audio file to mono float32 at ``sr`` Hz (via PyAV)."""
    import av

    chunks = []
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)


def audio_duration(path) -> float:
    return len(load_audio(path)) / SR


def _write_wav(samples: np.ndarray, path, sr: int = SR):
    data = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


# --------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------
def _frames(x, sr):
    win, hop = int(WIN * sr), int(HOP * sr)
    n = max(0, 1 + (len(x) - win) // hop)
    if n == 0:
        return np.zeros((0, win))
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def _lpc(frame, order):
    r = np.correlate(frame, frame, "full")[len(frame) - 1:len(frame) + order]
    if r[0] <= 1e-10:
        return None
    a = np.zeros(order + 1)
    a[0] = 1.0
    e = r[0]
    for i in range(1, order + 1):
        k = -(r[i] + np.dot(a[1:i], r[i - 1:0:-1])) / e
        a[1:i + 1] = a[1:i + 1] + k * a[i - 1::-1][:i]
        e *= 1 - k * k
        if e <= 0:
            return None
    return a


def formants(frame, sr=SR, order=12):
    """First two formant frequencies (Hz) of a voiced frame, or (nan, nan)."""
    pre = np.append(frame[0], frame[1:] - 0.63 * frame[:-1]) * np.hamming(len(frame))
    a = _lpc(pre, order)
    if a is None:
        return np.nan, np.nan
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 0.01]
    freqs = np.angle(roots) * sr / (2 * np.pi)
    bw = -0.5 * sr / np.pi * np.log(np.abs(roots) + 1e-12)
    f = np.sort(freqs[(freqs > 180) & (freqs < 4500) & (bw < 500)])
    if len(f) < 2:
        return (f[0] if len(f) else np.nan), np.nan
    return f[0], f[1]


def features(x, sr=SR):
    """Per-frame features: dict of arrays (rms_db, zcr, hi, lo, f1, f2)."""
    fr = _frames(x, sr)
    rms = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
    rms_db = 20 * np.log10(rms)
    zcr = np.mean(np.abs(np.diff(np.sign(fr), axis=1)) > 0, axis=1)
    spec = np.abs(np.fft.rfft(fr * np.hanning(fr.shape[1]), n=512, axis=1)) ** 2
    hz = np.fft.rfftfreq(512, 1 / sr)
    total = spec.sum(1) + 1e-12
    hi = spec[:, hz >= 3500].sum(1) / total
    lo = spec[:, hz < 400].sum(1) / total
    f1 = np.full(len(fr), np.nan)
    f2 = np.full(len(fr), np.nan)
    loud = rms_db > rms_db.max() - 30 if len(rms_db) else []
    for i in np.flatnonzero(loud):
        f1[i], f2[i] = formants(fr[i], sr)
    return {"rms_db": rms_db, "zcr": zcr, "hi": hi, "lo": lo, "f1": f1, "f2": f2}


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------
def classify(feat, silence_db: float | None = None) -> list[str]:
    """One viseme per 10 ms frame."""
    db = feat["rms_db"]
    if len(db) == 0:
        return []
    peak = np.percentile(db, 98)
    floor = np.percentile(db, 10)
    if silence_db is None:
        silence_db = max(floor + 6, peak - 32)
    quiet_db = silence_db + 0.35 * (peak - silence_db)
    fric_db = peak - 55  # unvoiced fricatives are much quieter than vowels
    out = []
    for i in range(len(db)):
        hi, lo, zcr = feat["hi"][i], feat["lo"][i], feat["zcr"][i]
        if db[i] < silence_db:
            noisy = db[i] > fric_db and hi > 0.35 and zcr > 0.3
            out.append("S" if noisy else "Neutral")
            continue
        f1, f2 = feat["f1"][i], feat["f2"][i]
        if f1 > 1100:  # LPC missed F1 and found F2: unreliable frame
            f1 = f2 = np.nan
        if hi > 0.35 and zcr > 0.25:
            out.append("F" if db[i] < quiet_db and hi < 0.6 else "S")
        elif lo > 0.75 and db[i] < quiet_db:
            out.append("M")              # hum / nasal with closed lips
        elif np.isnan(f1) or np.isnan(f2):
            out.append("D" if db[i] < quiet_db else "Uh")
        elif f1 >= 680:
            out.append("Aa")
        elif f2 >= 1850:
            out.append("Ee")
        elif f2 < 1050 and f1 < 450:
            out.append("W-Oo")
        elif f2 < 1350:
            out.append("Oh")
        elif f1 < 420 and db[i] < quiet_db:
            out.append("L" if f2 < 1600 else "D")
        else:
            out.append("Uh")
    return out


def _mode_filter(labels, radius=2):
    out = list(labels)
    for i in range(len(labels)):
        win = labels[max(0, i - radius):i + radius + 1]
        best = max(set(win), key=win.count)
        if win.count(best) > win.count(labels[i]):
            out[i] = best
    return out


def frames_to_track(labels, hop=HOP, min_hold=0.06, duration=None) -> VisemeTrack:
    """Merge per-frame labels into keys; drop shapes shorter than ``min_hold``."""
    runs = []  # [label, start_frame, length]
    for i, lab in enumerate(labels):
        if runs and runs[-1][0] == lab:
            runs[-1][2] += 1
        else:
            runs.append([lab, i, 1])
    min_frames = max(1, int(round(min_hold / hop)))
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for j, r in enumerate(runs):
            if r[2] < min_frames:
                # give the frames to the longer neighbour
                left = runs[j - 1] if j > 0 else None
                right = runs[j + 1] if j + 1 < len(runs) else None
                tgt = max((n for n in (left, right) if n), key=lambda n: n[2])
                if tgt is left:
                    left[2] += r[2]
                else:
                    right[1] = r[1]
                    right[2] += r[2]
                del runs[j]
                # merge equal neighbours
                k = 0
                while k < len(runs) - 1:
                    if runs[k][0] == runs[k + 1][0]:
                        runs[k][2] += runs[k + 1][2]
                        del runs[k + 1]
                    else:
                        k += 1
                changed = True
                break
    dur = duration if duration is not None else len(labels) * hop
    return VisemeTrack([(r[1] * hop, r[0]) for r in runs], duration=dur)


def analyze_builtin(path, *, min_hold: float = 0.06, silence_db: float | None = None) -> VisemeTrack:
    x = load_audio(path)
    labels = _mode_filter(classify(features(x), silence_db))
    track = frames_to_track(labels, min_hold=min_hold, duration=len(x) / SR)
    track.meta.update({"engine": "builtin", "audio": str(path)})
    return track


# --------------------------------------------------------------------------
# rhubarb
# --------------------------------------------------------------------------
RHUBARB_TO_CH = {"A": "M", "B": "D", "C": "Ee", "D": "Aa", "E": "Oh",
                 "F": "W-Oo", "G": "F", "H": "L", "X": "Neutral"}


def find_rhubarb(path=None):
    return path or shutil.which("rhubarb")


def analyze_rhubarb(path, *, rhubarb_path=None, dialog: str | None = None,
                    recognizer: str = "pocketSphinx") -> VisemeTrack:
    exe = find_rhubarb(rhubarb_path)
    if not exe:
        raise FileNotFoundError("rhubarb not found; install Rhubarb Lip Sync or use engine='builtin'")
    x = load_audio(path)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        _write_wav(x, wav)
        cmd = [exe, "-f", "json", "--extendedShapes", "GHX", "-r", recognizer, "--quiet", str(wav)]
        if dialog:
            dfile = Path(tmp) / "dialog.txt"
            dfile.write_text(dialog)
            cmd[1:1] = ["-d", str(dfile)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    cues = json.loads(res.stdout)["mouthCues"]
    track = VisemeTrack([(c["start"], RHUBARB_TO_CH[c["value"]]) for c in cues],
                        duration=len(x) / SR)
    track.meta.update({"engine": "rhubarb", "audio": str(path)})
    return track


# --------------------------------------------------------------------------
def lipsync(path, engine: str = "auto", **kwargs) -> VisemeTrack:
    """Analyse an audio file. ``engine``: ``"auto"``, ``"builtin"`` or ``"rhubarb"``.

    ``"auto"`` uses Rhubarb when it is installed, otherwise the builtin engine.
    """
    if engine == "auto":
        engine = "rhubarb" if find_rhubarb(kwargs.get("rhubarb_path")) else "builtin"
    if engine == "rhubarb":
        return analyze_rhubarb(path, **kwargs)
    if engine == "builtin":
        return analyze_builtin(path, **{k: v for k, v in kwargs.items() if k in ("min_hold", "silence_db")})
    raise ValueError(f"unknown lipsync engine {engine!r}")


def lipsync_cached(path, engine: str = "auto", cache=None, **kwargs) -> VisemeTrack:
    """Like :func:`lipsync`, but reuse ``<audio>.visemes.json`` while the audio is unchanged.

    Hand-edited cache files are respected as long as the audio is the same.
    """
    path = Path(path)
    cache = Path(cache) if cache else path.with_suffix(path.suffix + ".visemes.json")
    digest = hashlib.sha1(path.read_bytes()).hexdigest()
    if cache.exists():
        try:
            track = VisemeTrack.load(cache)
            if track.meta.get("sha1") == digest:
                return track
        except (ValueError, KeyError, json.JSONDecodeError):
            pass
    track = lipsync(path, engine, **kwargs)
    track.meta["sha1"] = digest
    track.save(cache)
    return track
