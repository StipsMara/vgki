"""Duboki ekstraktori govorničkih ugradnji (speaker embeddings).

Svi modeli su javno dostupni i prethodno trenirani isključivo na VoxCelebu
(govornici disjunktni od LibriSpeecha), pa nema curenja testnih identiteta:

  * xvector : TDNN x-vector (Snyder i sur., 2018)  - speechbrain/spkrec-xvect-voxceleb
  * ecapa   : ECAPA-TDNN (Desplanques i sur., 2020) - speechbrain/spkrec-ecapa-voxceleb
  * wavlm   : WavLM Base+ + x-vector glava (Chen i sur., 2022) - microsoft/wavlm-base-plus-sv
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

MODELS_DIR = Path(os.environ.get("SVSHORT_MODELS", Path(__file__).resolve().parents[1] / "pretrained"))

SPEECHBRAIN_IDS = {
    "ecapa": "speechbrain/spkrec-ecapa-voxceleb",
    "xvector": "speechbrain/spkrec-xvect-voxceleb",
}
HF_IDS = {"wavlm": "microsoft/wavlm-base-plus-sv"}
DEEP_SYSTEMS = ["xvector", "ecapa", "wavlm"]


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class Embedder:
    name: str = "base"

    def __init__(self, device: str | None = None):
        self.device = device or default_device()

    @torch.inference_mode()
    def embed_batch(self, wavs: np.ndarray) -> np.ndarray:  # (B, N) -> (B, D)
        raise NotImplementedError

    def embed(self, wav: np.ndarray) -> np.ndarray:
        return self.embed_many([wav])[0]

    def embed_many(self, wavs: list[np.ndarray], max_batch_samples: int = 16000 * 48,
                   max_batch: int = 64) -> np.ndarray:
        """Grupira signale iste duljine u serije (bez nadopunjavanja -> nema utjecaja paddinga)."""
        out = [None] * len(wavs)
        by_len: dict[int, list[int]] = {}
        for i, w in enumerate(wavs):
            by_len.setdefault(len(w), []).append(i)
        for n, idxs in by_len.items():
            bs = int(max(1, min(max_batch, max_batch_samples // max(n, 1))))
            for a in range(0, len(idxs), bs):
                part = idxs[a:a + bs]
                embs = self.embed_batch(np.stack([wavs[i] for i in part]))
                for i, e in zip(part, embs):
                    out[i] = e
        return np.stack(out).astype(np.float32)


class SpeechBrainEmbedder(Embedder):
    def __init__(self, name: str, device: str | None = None):
        super().__init__(device)
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self.name = name
        src = SPEECHBRAIN_IDS[name]
        self.model = EncoderClassifier.from_hparams(
            source=src, savedir=str(MODELS_DIR / src.split("/")[-1]),
            run_opts={"device": self.device}, local_strategy=LocalStrategy.COPY)
        self.model.eval()

    @torch.inference_mode()
    def embed_batch(self, wavs: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(wavs, dtype=np.float32)).to(self.device)
        emb = self.model.encode_batch(x, torch.ones(x.shape[0], device=self.device))
        return emb.squeeze(1).float().cpu().numpy()


class WavLMEmbedder(Embedder):
    def __init__(self, device: str | None = None):
        super().__init__(device)
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.name = "wavlm"
        mid = HF_IDS["wavlm"]
        cache = str(MODELS_DIR / "hf")
        self.fe = AutoFeatureExtractor.from_pretrained(mid, cache_dir=cache)
        self.model = WavLMForXVector.from_pretrained(mid, cache_dir=cache).to(self.device).eval()

    MIN_SAMPLES = 8000  # TDNN glava WavLM-a ne prima ulaze kraće od ~0,3 s

    def embed_many(self, wavs, **kw):
        # degenerirani (vrlo kratki) signali produljuju se ponavljanjem; izrezi >= 0,5 s su netaknuti
        wavs = [w if len(w) >= self.MIN_SAMPLES else
                np.tile(w, int(np.ceil(self.MIN_SAMPLES / max(len(w), 1))))[: self.MIN_SAMPLES]
                for w in wavs]
        return super().embed_many(wavs, **kw)

    @torch.inference_mode()
    def embed_batch(self, wavs: np.ndarray) -> np.ndarray:
        inp = self.fe(list(wavs), sampling_rate=16000, return_tensors="pt", padding=False)
        inp = {k: v.to(self.device) for k, v in inp.items()}
        return self.model(**inp).embeddings.float().cpu().numpy()


def load_embedder(name: str, device: str | None = None) -> Embedder:
    if name in SPEECHBRAIN_IDS:
        return SpeechBrainEmbedder(name, device)
    if name == "wavlm":
        return WavLMEmbedder(device)
    raise ValueError(f"Nepoznat sustav: {name}")
