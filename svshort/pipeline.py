"""Prototip: cjevovod upisa i provjere govornika s podesivim trajanjem uzorka.

Tijek provjere:
  zvuk -> VAD (uklanjanje tišine) -> izrez na zadano trajanje -> [segmentiranje u komade]
       -> ugradnja (ECAPA / x-vector / WavLM) -> agregacija -> kosinusni rezultat
       -> kalibracija ovisna o trajanju (QMF) -> LLR -> odluka uz zadani prior

U bazi predložaka čuvaju se SAMO ugradnje (ne i zvučni zapisi) - minimalizacija podataka.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import SR, crop, run_vad, apply_segments
from .calibration import calibrator_from_dict
from .embedders import load_embedder
from .scoring import l2norm

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class VerificationResult:
    claimed: str
    score: float
    llr: float | None
    posterior: float | None
    decision: bool
    threshold_used: str
    speech_seconds: float
    used_seconds: float
    n_segments: int
    timings_ms: dict = field(default_factory=dict)

    def as_dict(self):
        return self.__dict__.copy()


class SpeakerVerifier:
    def __init__(self, system: str = "ecapa", vad: str = "energy", device: str | None = None,
                 db_path: str | Path | None = None, calibration: str = "qmf",
                 results_dir: Path | None = None):
        self.system = system
        self.vad = vad
        self.embedder = load_embedder(system, device)
        self.db_path = Path(db_path) if db_path else ROOT / "voiceprints" / f"{system}.npz"
        self.db: dict[str, np.ndarray] = {}
        self.meta: dict[str, dict] = {}
        self.mean = None
        rd = results_dir or ROOT / "results"
        cal_file = rd / "calibrators" / f"{system}_raw.json"
        self.cal = None
        self.dev_thr = None
        if cal_file.exists():
            d = json.loads(cal_file.read_text())
            self.cal = calibrator_from_dict(d[calibration])
            self.dev_thr = d.get("dev_eer_thresholds")
        mean_file = rd / "calibrators" / f"{system}_mean.npy"
        if mean_file.exists():
            self.mean = np.load(mean_file)
        self.load()

    # -- baza predložaka -------------------------------------------------------
    def load(self):
        if self.db_path.exists():
            z = np.load(self.db_path, allow_pickle=False)
            self.db = {k: z[k] for k in z.files if not k.startswith("__")}
            if "__meta__" in z.files:
                self.meta = json.loads(str(z["__meta__"]))

    def save(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.db_path, __meta__=np.array(json.dumps(self.meta)), **self.db)

    def delete(self, name: str):
        """Pravo na brisanje (GDPR čl. 17): uklanja predložak iz baze."""
        self.db.pop(name, None)
        self.meta.pop(name, None)
        self.save()

    # -- obrada ----------------------------------------------------------------
    def _speech(self, wav: np.ndarray) -> np.ndarray:
        if self.vad == "none":
            return wav
        out = apply_segments(wav, run_vad(wav, self.vad))
        return out if out.size >= int(0.2 * SR) else wav

    def _embed(self, segments: list[np.ndarray]) -> np.ndarray:
        E = self.embedder.embed_many(segments)
        if self.mean is not None:
            E = E - self.mean[None]
        return l2norm(E)

    @staticmethod
    def _chunks(sig: np.ndarray, chunk: float | None) -> list[np.ndarray]:
        if not chunk:
            return [sig]
        n = int(chunk * SR)
        parts = [sig[i:i + n] for i in range(0, max(1, sig.size - n + 1), n)]
        return parts or [sig]

    def enroll(self, name: str, wavs: list[np.ndarray], max_seconds: float | None = None,
               aggregation: str = "emb_mean") -> dict:
        t0 = time.perf_counter()
        segs = [self._speech(w) for w in wavs]
        if max_seconds:
            per = max_seconds / len(segs)
            segs = [crop(s, per) for s in segs]
        if aggregation == "concat":
            E = self._embed([np.concatenate(segs)])
        else:
            E = self._embed(segs)
        self.db[name] = l2norm(E.mean(0))
        self.meta[name] = {"seconds": float(sum(s.size for s in segs) / SR), "n": len(segs),
                           "system": self.system}
        self.save()
        return {"name": name, "speech_seconds": self.meta[name]["seconds"],
                "time_ms": (time.perf_counter() - t0) * 1000}

    def verify(self, name: str, wav: np.ndarray, duration: float | None = None,
               chunk: float | None = None, aggregation: str = "emb_mean",
               p_target: float = 0.01, rng: np.random.Generator | None = None) -> VerificationResult:
        if name not in self.db:
            raise KeyError(f"Govornik '{name}' nije upisan.")
        t = {}
        t0 = time.perf_counter()
        speech = self._speech(wav)
        t["vad"] = (time.perf_counter() - t0) * 1000
        sample = crop(speech, duration, rng=rng)
        segs = self._chunks(sample, chunk)
        t1 = time.perf_counter()
        E = self._embed(segs)
        t["embedding"] = (time.perf_counter() - t1) * 1000
        t2 = time.perf_counter()
        model = self.db[name]
        if aggregation == "score_mean":
            score = float(np.mean(E @ model))
        elif aggregation == "score_max":
            score = float(np.max(E @ model))
        else:
            score = float(l2norm(E.mean(0)) @ model)
        used = sample.size / SR
        llr = post = None
        if self.cal is not None:
            llr = float(self.cal.transform(np.array([score]), np.array([max(used, 0.1)]))[0])
            prior_logit = np.log(p_target / (1 - p_target))
            post = float(1 / (1 + np.exp(-(llr + prior_logit))))
            decision = llr >= -prior_logit
            thr = f"Bayes (P_target={p_target})"
        else:
            decision = score >= 0.5
            thr = "kosinus >= 0.5 (nekalibrirano)"
        t["scoring"] = (time.perf_counter() - t2) * 1000
        t["total"] = (time.perf_counter() - t0) * 1000
        return VerificationResult(name, score, llr, post, bool(decision), thr,
                                  speech.size / SR, used, len(segs), t)
