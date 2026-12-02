"""Dodavanje žamora (babble šuma) testnim uzorcima za eksperiment robusnosti (E7).

Žamor se sastavlja od K iskaza pozadinskih govornika (disjunktnih od dev/eval),
svaki normaliziran na jednaku snagu, i miješa s testnim uzorkom na zadanom SNR-u.
Sjeme se izvodi iz ključa segmenta (CRC32), pa je svaki noisy uzorak ponovljiv.
Ključ noisy segmenta: "<snr>|<ključ čistog segmenta>".
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .protocol import AudioStore


class BabbleMixer:
    def __init__(self, bg_manifest: pd.DataFrame, n_talkers: int = 5):
        self.store = AudioStore(bg_manifest, cache_size=1300)
        self.utts = bg_manifest.utt.tolist()
        self.n = n_talkers

    def babble(self, length: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        out = np.zeros(length, dtype=np.float64)
        for u in rng.choice(self.utts, self.n, replace=False):
            s = self.store.speech(u, "energy").astype(np.float64)
            if s.size < length:
                s = np.tile(s, int(np.ceil(length / max(s.size, 1))) + 1)
            off = int(rng.integers(0, s.size - length + 1))
            seg = s[off:off + length]
            out += seg / (np.sqrt(np.mean(seg ** 2)) + 1e-9)
        return out / (np.sqrt(np.mean(out ** 2)) + 1e-9)

    def mix(self, clean: np.ndarray, snr_db: float, key: str) -> np.ndarray:
        noise = self.babble(clean.size, zlib.crc32(key.encode()))
        p_s = np.mean(clean.astype(np.float64) ** 2) + 1e-12
        noise *= np.sqrt(p_s / (10 ** (snr_db / 10)))
        y = clean + noise
        peak = np.abs(y).max()
        return (y / peak * 0.99 if peak > 1 else y).astype(np.float32)


class NoisyStore:
    """AudioStore za ključeve oblika '<snr>|<čisti ključ>'."""

    def __init__(self, clean: AudioStore, mixer: BabbleMixer):
        self.clean = clean
        self.mixer = mixer

    def get(self, key: str) -> np.ndarray:
        snr, k = key.split("|", 1)
        return self.mixer.mix(self.clean.get(k), float(snr), k)


def noisy_keys(proto, cfg) -> list[str]:
    seed0 = f"{cfg['vad']}|{cfg['crop_seeds'][0]}"
    keys = []
    for snr in cfg["noise_snrs"]:
        for d in cfg["noise_durations"]:
            keys += [f"{snr:g}|{k}" for k in proto.crops[seed0][str(float(d))]]
    return keys


def load_bg_manifest(cfg) -> pd.DataFrame:
    return pd.read_csv(cfg["data_dir"] / "manifest_background.csv", dtype={"spk": str})


__all__ = ["BabbleMixer", "NoisyStore", "noisy_keys", "load_bg_manifest"]
