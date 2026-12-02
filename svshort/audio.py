"""Učitavanje zvuka, segmentiranje govora (VAD) i izrezivanje uzoraka zadanog trajanja."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.ndimage import binary_closing, binary_opening

SR = 16000


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    """Učitava mono signal kao float32 u rasponu [-1, 1] i po potrebi preuzorkuje."""
    wav, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if file_sr != sr:
        import librosa

        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr).astype(np.float32)
    return wav


# ---------------------------------------------------------------------------
# Segmentiranje govora (Voice Activity Detection)
# ---------------------------------------------------------------------------

def energy_vad(wav: np.ndarray, sr: int = SR, frame_ms: float = 25.0, hop_ms: float = 10.0,
               floor_pct: float = 10.0, margin_db: float = 12.0, max_drop_db: float = 45.0,
               min_speech_ms: float = 100.0, min_gap_ms: float = 200.0,
               pad_ms: float = 60.0) -> list[tuple[int, int]]:
    """Energetski VAD s adaptivnim pragom i morfološkim zaglađivanjem.

    Prag = max(šumni_pod + margin_db, max_energija - max_drop_db), gdje je
    šumni pod procijenjen percentilom energija okvira. Kratki prekidi
    (< min_gap_ms) se popunjavaju, a kratki izboji (< min_speech_ms) brišu.
    Vraća listu (početak, kraj) u uzorcima.
    """
    frame = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    if wav.size < frame:
        return [(0, wav.size)] if wav.size else []
    n = 1 + (wav.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = wav[idx] * np.hanning(frame)[None, :]
    energy_db = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    floor = np.percentile(energy_db, floor_pct)
    thr = max(floor + margin_db, energy_db.max() - max_drop_db)
    speech = energy_db > thr
    if not speech.any():
        # snimke niskog SNR-a (dinamika < margin_db): pričuvni prag na polovici raspona
        speech = energy_db > floor + 0.5 * (energy_db.max() - floor)
    gap = max(1, int(min_gap_ms / hop_ms))
    burst = max(1, int(min_speech_ms / hop_ms))
    speech = binary_closing(speech, structure=np.ones(gap))
    speech = binary_opening(speech, structure=np.ones(burst))
    pad = int(sr * pad_ms / 1000)
    segs: list[tuple[int, int]] = []
    edges = np.diff(np.concatenate([[0], speech.astype(int), [0]]))
    for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        start = int(max(0, s * hop - pad))
        end = int(min(wav.size, (e - 1) * hop + frame + pad))
        if segs and start <= segs[-1][1]:
            segs[-1] = (segs[-1][0], end)
        else:
            segs.append((start, end))
    # sigurnosni ishod: bez razlučivog govora (stalna pozadina) zadrži cijeli signal
    return segs if segs else [(0, int(wav.size))]


@lru_cache(maxsize=1)
def _silero_model():
    from silero_vad import load_silero_vad

    return load_silero_vad()


def silero_vad(wav: np.ndarray, sr: int = SR, threshold: float = 0.5) -> list[tuple[int, int]]:
    """Neuronski VAD (Silero VAD v5, MIT licenca)."""
    import torch
    from silero_vad import get_speech_timestamps

    ts = get_speech_timestamps(torch.from_numpy(wav), _silero_model(), sampling_rate=sr,
                               threshold=threshold, min_silence_duration_ms=200,
                               speech_pad_ms=60)
    return [(int(t["start"]), int(t["end"])) for t in ts]


def run_vad(wav: np.ndarray, method: str = "energy", sr: int = SR) -> list[tuple[int, int]]:
    if method == "none":
        return [(0, wav.size)]
    if method == "energy":
        return energy_vad(wav, sr)
    if method == "silero":
        return silero_vad(wav, sr)
    raise ValueError(f"Nepoznata VAD metoda: {method}")


def apply_segments(wav: np.ndarray, segs: list[tuple[int, int]]) -> np.ndarray:
    """Spaja govorne segmente u jedan signal bez tišina."""
    if not segs:
        return wav[:0]
    return np.concatenate([wav[s:e] for s, e in segs]).astype(np.float32)


def speech_only(wav: np.ndarray, method: str = "energy", sr: int = SR) -> np.ndarray:
    out = apply_segments(wav, run_vad(wav, method, sr))
    return out if out.size >= int(0.1 * sr) else wav  # zaštita od praznog izlaza


def crop(wav: np.ndarray, duration: float | None, sr: int = SR,
         rng: np.random.Generator | None = None, start: int | None = None) -> np.ndarray:
    """Izrezuje uzorak trajanja `duration` sekundi (None = cijeli signal)."""
    if duration is None:
        return wav
    n = int(round(duration * sr))
    if wav.size <= n:
        return wav
    if start is None:
        start = 0 if rng is None else int(rng.integers(0, wav.size - n + 1))
    return wav[start:start + n]
