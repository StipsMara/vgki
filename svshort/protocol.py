"""Specifikacije segmenata i protokol upisa/provjere.

Segment je određen ključem  "utt@vad:start:length"  gdje su start i length u
uzorcima na vremenskoj osi signala NAKON uklanjanja tišine (VAD). length = -1
znači cijeli govorni signal. Više segmenata spojenih u jedan signal zapisuje se
kao ključevi odvojeni znakom '+'.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .audio import SR, apply_segments, load_audio


def seg_key(utt: str, vad: str, start: int, length: int) -> str:
    return f"{utt}@{vad}:{start}:{length}"


def parse_key(key: str):
    utt, rest = key.split("@")
    vad, start, length = rest.split(":")
    return utt, vad, int(start), int(length)


@dataclass
class SplitProtocol:
    split: str
    enrolled: list[str]                       # ID-ovi upisanih govornika (modela)
    test_utts: list[str]                      # testni iskazi (međusesijski)
    test_spk: list[str]                       # govornik svakog testnog iskaza
    # enroll[d_e][spk] = lista ključeva upisnih dijelova (jedan po iskazu)
    enroll: dict = field(default_factory=dict)
    # crops[seed][dur][i] = ključ izreza i-tog testnog iskaza
    crops: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def labels(self) -> np.ndarray:
        """Matrica oznaka (modeli x testovi): True = ciljni pokušaj."""
        return np.array(self.enrolled)[:, None] == np.array(self.test_spk)[None, :]

    def save(self, path: Path):
        path.write_text(json.dumps(self.__dict__, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SplitProtocol":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


class AudioStore:
    """Učitava iskaze i primjenjuje spremljene VAD segmente (s malom LRU memorijom)."""

    def __init__(self, manifest: pd.DataFrame, cache_size: int = 256):
        self.m = manifest.set_index("utt")
        self._cache: dict[str, np.ndarray] = {}
        self._order: list[str] = []
        self.cache_size = cache_size

    def raw(self, utt: str) -> np.ndarray:
        if utt in self._cache:
            return self._cache[utt]
        wav = load_audio(self.m.at[utt, "path"])
        self._cache[utt] = wav
        self._order.append(utt)
        if len(self._order) > self.cache_size:
            self._cache.pop(self._order.pop(0), None)
        return wav

    def speech(self, utt: str, vad: str) -> np.ndarray:
        wav = self.raw(utt)
        if vad == "none":
            return wav
        segs = json.loads(self.m.at[utt, f"vad_{vad}"])
        return apply_segments(wav, segs)

    def get(self, key: str) -> np.ndarray:
        parts = key.split("+")
        out = []
        for p in parts:
            utt, vad, start, length = parse_key(p)
            sig = self.speech(utt, vad)
            out.append(sig[start:] if length < 0 else sig[start:start + length])
        return np.concatenate(out) if len(out) > 1 else out[0]


def concat_key(pieces: list[str]) -> str:
    return "+".join(pieces)


def full_key(utt: str, vad: str) -> str:
    return seg_key(utt, vad, 0, -1)


def chunk_keys(crop: str, chunk_len: float) -> list[str]:
    """Dijeli izrez na nepreklapajuće komade duljine chunk_len sekundi."""
    utt, vad, start, length = parse_key(crop)
    c = secs(chunk_len)
    return [seg_key(utt, vad, start + j * c, c) for j in range(length // c)]


def valid_chunks(total: float, lengths: list[float]) -> list[float]:
    """Duljine komada koje dijele ukupno trajanje bez ostatka (i kraće su od njega)."""
    return [c for c in lengths if c < total and abs(total / c - round(total / c)) < 1e-9]


def required_keys(proto: "SplitProtocol", cfg: dict) -> list[str]:
    """Svi segmenti za koje trebamo ugradnju u dev/eval skupu."""
    keys: set[str] = set()
    for per_spk in proto.enroll.values():
        for pieces in per_spk.values():
            keys.update(pieces)
            keys.add(concat_key(pieces))
    for table in proto.crops.values():
        for lst in table.values():
            keys.update(lst)
    v = cfg["vad"]
    seed0 = f"{v}|{cfg['crop_seeds'][0]}"
    for T in cfg["chunk_totals"]:
        for crop in proto.crops[seed0][str(float(T))]:
            for c in valid_chunks(T, cfg["chunk_lengths"]):
                keys.update(chunk_keys(crop, c))
    keys.update(full_key(u, v) for u in proto.test_utts)
    return sorted(keys)


def speech_len(manifest_row, vad: str) -> int:
    if vad == "none":
        return int(manifest_row["n_samples"])
    return int(manifest_row[f"speech_{vad}"])


def secs(x: float) -> int:
    return int(round(x * SR))
