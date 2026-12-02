"""Klasični sustav: MFCC značajke + GMM-UBM s MAP adaptacijom (Reynolds i sur., 2000).

* MFCC: 20 koeficijenata + Δ + ΔΔ (60 dim.), prozor 25 ms, pomak 10 ms,
  normalizacija srednje vrijednosti i varijance po segmentu (CMVN).
* UBM: dijagonalni GMM s M komponenti treniran EM algoritmom na
  pozadinskim govornicima (disjunktnim od razvojnih i testnih).
* Upis: MAP adaptacija srednjih vrijednosti (faktor relevantnosti r).
* Provjera: prosječni log-omjer izglednosti po okviru uz top-C aproksimaciju.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

from .audio import SR


def mfcc(wav: np.ndarray, sr: int = SR, n_mfcc: int = 20, cmvn: bool = True) -> np.ndarray:
    import librosa

    m = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=n_mfcc, n_fft=512, win_length=400,
                             hop_length=160, n_mels=40, fmin=20, fmax=7600, center=False)
    width = 5 if m.shape[1] >= 5 else (m.shape[1] // 2) * 2 + 1
    if width >= 3:
        d1 = librosa.feature.delta(m, width=width, order=1)
        d2 = librosa.feature.delta(m, width=width, order=2)
    else:
        d1 = d2 = np.zeros_like(m)
    feats = np.vstack([m, d1, d2]).T.astype(np.float32)
    if cmvn and feats.shape[0] > 1:
        feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-5)
    return feats


class GMMUBM:
    def __init__(self, n_components: int = 256, relevance: float = 16.0, top_c: int = 5,
                 seed: int = 0):
        self.M = n_components
        self.r = relevance
        self.top_c = top_c
        self.seed = seed

    # -- UBM ----------------------------------------------------------------
    def fit_ubm(self, feats_list: list[np.ndarray], max_frames: int = 600_000,
                max_iter: int = 60) -> "GMMUBM":
        X = np.concatenate(feats_list)
        rng = np.random.default_rng(self.seed)
        if X.shape[0] > max_frames:
            X = X[rng.choice(X.shape[0], max_frames, replace=False)]
        gmm = GaussianMixture(self.M, covariance_type="diag", max_iter=max_iter, tol=1e-3,
                              reg_covar=1e-3, init_params="k-means++",
                              random_state=self.seed, verbose=0)
        gmm.fit(X)
        self._set_params(gmm.weights_, gmm.means_, gmm.covariances_)
        self.converged_ = bool(gmm.converged_)
        self.n_iter_ = int(gmm.n_iter_)
        return self

    def _set_params(self, w, mu, var):
        self.w = w.astype(np.float64)
        self.mu = mu.astype(np.float64)
        self.var = var.astype(np.float64)
        self.prec = 1.0 / self.var
        D = self.mu.shape[1]
        # konstantni dio log N(x | mu, var) + log w
        self.const = (np.log(self.w) - 0.5 * (D * np.log(2 * np.pi) + np.log(self.var).sum(1)))

    def state_dict(self):
        return {"w": self.w, "mu": self.mu, "var": self.var, "M": self.M, "r": self.r,
                "top_c": self.top_c}

    @classmethod
    def from_state(cls, st) -> "GMMUBM":
        obj = cls(int(st["M"]), float(st["r"]), int(st["top_c"]))
        obj._set_params(st["w"], st["mu"], st["var"])
        return obj

    def _ubm_logp(self, X: np.ndarray) -> np.ndarray:
        """log(w_m) + log N(x_t | m) za sve okvire i komponente -> (T, M)."""
        X = X.astype(np.float64)
        quad = (X ** 2) @ self.prec.T - 2.0 * X @ (self.mu * self.prec).T \
            + (self.mu ** 2 * self.prec).sum(1)
        return self.const - 0.5 * quad

    # -- upis (MAP adaptacija) ---------------------------------------------
    def enroll(self, feats: np.ndarray) -> np.ndarray:
        logp = self._ubm_logp(feats)
        gamma = np.exp(logp - logsumexp(logp, axis=1, keepdims=True))
        n = gamma.sum(0)  # (M,)
        ex = (gamma.T @ feats.astype(np.float64)) / np.maximum(n[:, None], 1e-10)
        alpha = (n / (n + self.r))[:, None]
        return alpha * ex + (1.0 - alpha) * self.mu

    # -- provjera ------------------------------------------------------------
    def score(self, models: np.ndarray, feats: np.ndarray, chunk: int = 1000) -> np.ndarray:
        """Prosječni LLR po okviru za svaki model. models: (S, M, D) -> (S,)."""
        S = models.shape[0]
        total = np.zeros(S)
        T = feats.shape[0]
        for a in range(0, T, chunk):
            X = feats[a:a + chunk].astype(np.float64)
            logp = self._ubm_logp(X)
            idx = np.argpartition(-logp, self.top_c - 1, axis=1)[:, : self.top_c]  # (t, C)
            ubm_ll = logsumexp(np.take_along_axis(logp, idx, 1), axis=1)  # (t,)
            mus = models[:, idx, :]                       # (S, t, C, D)
            prec = self.prec[idx][None]                    # (1, t, C, D)
            quad = (((X[None, :, None, :] - mus) ** 2) * prec).sum(-1)  # (S, t, C)
            spk_ll = logsumexp(self.const[idx][None] - 0.5 * quad, axis=2)  # (S, t)
            total += (spk_ll - ubm_ll[None]).sum(1)
        return total / max(T, 1)
