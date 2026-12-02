"""Pomoćne funkcije za eksperimente nad predmemoriranim ugradnjama."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .audio import SR
from .protocol import SplitProtocol, chunk_keys, concat_key, full_key
from .scoring import as_norm, grouped_scores, l2norm, mean_embedding


class EmbStore:
    """Predmemorirane ugradnje; opcionalno centrirane srednjom vrijednošću pozadinskog skupa."""

    def __init__(self, path: Path, mean: np.ndarray | None = None):
        z = np.load(path, allow_pickle=False)
        self.index = {k: i for i, k in enumerate(z["keys"].tolist())}
        self.emb = z["emb"].astype(np.float32)
        if mean is not None:
            self.emb = self.emb - mean[None, :]

    def get(self, keys) -> np.ndarray:
        return self.emb[[self.index[k] for k in keys]]


_MEANS: dict = {}


def use_centering(cfg: dict, system: str) -> bool:
    """Centriranje po sustavu (odluka donesena na DEV skupu, vidi E0)."""
    c = cfg.get("center_embeddings", True)
    return bool(c.get(system, True)) if isinstance(c, dict) else bool(c)


def background_mean(cfg: dict, system: str) -> np.ndarray:
    """Srednja ugradnja pozadinskih govornika (disjunktni od dev/eval) za centriranje."""
    if system not in _MEANS:
        bgp = json.loads((cfg["data_dir"] / "protocol_background.json").read_text(encoding="utf-8"))
        st = EmbStore(cfg["cache_dir"] / system / "background.npz")
        _MEANS[system] = st.get(bgp["full"]).mean(0)
    return _MEANS[system]


class SplitData:
    """Protokol + ugradnje jednog sustava za jedan skup (dev ili eval)."""

    def __init__(self, cfg: dict, split: str, system: str):
        self.cfg = cfg
        self.split = split
        self.proto = SplitProtocol.load(cfg["data_dir"] / f"protocol_{split}.json")
        mean = background_mean(cfg, system) if use_centering(cfg, system) else None
        self.store = EmbStore(cfg["cache_dir"] / system / f"{split}.npz", mean)
        man = pd.read_csv(cfg["data_dir"] / f"manifest_{split}.csv", dtype={"spk": str})
        self.speech = man.set_index("utt")["speech_energy"].to_dict()
        self.labels = self.proto.labels()
        self.vad = cfg["vad"]

    # -- upis -----------------------------------------------------------------
    def enroll_segments(self, d_e: float, method: str, vad: str | None = None) -> list[np.ndarray]:
        per = self.proto.enroll[f"{vad or self.vad}|{d_e}"]
        if method == "concat":
            return [self.store.get([concat_key(per[s])]) for s in self.proto.enrolled]
        return [self.store.get(per[s]) for s in self.proto.enrolled]

    def enroll_vectors(self, d_e: float, method: str = "emb_mean", vad: str | None = None):
        return np.stack([mean_embedding(e) for e in self.enroll_segments(d_e, method, vad)])

    # -- test -----------------------------------------------------------------
    def test_keys(self, dur, seed: int = 0, vad: str | None = None) -> list[str]:
        v = vad or self.vad
        if dur == "full":
            return [full_key(u, v) for u in self.proto.test_utts]
        return self.proto.crops[f"{v}|{seed}"][str(float(dur))]

    def test_vectors(self, dur, seed: int = 0, vad: str | None = None) -> np.ndarray:
        return l2norm(self.store.get(self.test_keys(dur, seed, vad)))

    def test_durations(self, dur) -> np.ndarray:
        """Stvarno trajanje govora u testu (s) - mjera kvalitete za QMF."""
        if dur == "full":
            return np.array([self.speech[u] / SR for u in self.proto.test_utts])
        return np.full(len(self.proto.test_utts), float(dur))

    def chunk_segments(self, total: float, chunk: float, seed: int = 0) -> list[np.ndarray]:
        crops = self.test_keys(total, seed)
        return [self.store.get(chunk_keys(c, chunk)) for c in crops]

    # -- rezultati ------------------------------------------------------------
    def cosine(self, d_e: float, dur, seed: int = 0, method: str = "emb_mean",
               vad: str | None = None) -> np.ndarray:
        if method in ("concat", "emb_mean"):
            return self.enroll_vectors(d_e, method, vad) @ self.test_vectors(dur, seed, vad).T
        enr = self.enroll_segments(d_e, method, vad)
        tst = [t[None] for t in self.test_vectors(dur, seed, vad)]
        return grouped_scores(enr, tst, method)

    def split_scores(self, S: np.ndarray):
        return S[self.labels], S[~self.labels]


def evaluate(S: np.ndarray, labels: np.ndarray, bootstrap: int = 0, seed: int = 0) -> dict:
    tar, non = S[labels], S[~labels]
    out = M.summarize(tar, non).as_dict()
    if bootstrap:
        clusters = np.repeat(np.arange(S.shape[0]), S.shape[1])
        _, lo, hi = M.cluster_bootstrap(S.ravel(), labels.ravel(), clusters, M.eer, bootstrap, seed)
        out["eer_lo"], out["eer_hi"] = lo, hi
    return out


def asnorm_scores(data: SplitData, bg: dict, d_e: float, dur, seed: int, cohort: str,
                  top_k: int) -> np.ndarray:
    E = data.enroll_vectors(d_e)
    T = data.test_vectors(dur, seed)
    S = E @ T.T
    coh_full = bg["full"]
    coh_test = coh_full if (cohort == "full" or dur == "full") else bg["crops"][str(float(dur))]
    return as_norm(S, E, T, coh_full, coh_test, top_k)


def load_background(cfg: dict, system: str) -> dict:
    bgp = json.loads((cfg["data_dir"] / "protocol_background.json").read_text(encoding="utf-8"))
    mean = background_mean(cfg, system) if use_centering(cfg, system) else None
    st = EmbStore(cfg["cache_dir"] / system / "background.npz", mean)
    return {"full": l2norm(st.get(bgp["full"])),
            "crops": {d: l2norm(st.get(k)) for d, k in bgp["crops"].items()},
            "spk": bgp["spk"]}
