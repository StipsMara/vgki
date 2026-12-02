"""Usporedba ugradnji, agregacija segmenata i normalizacija rezultata.

Načini agregacije više segmenata (upisnih ili testnih):
  * concat     - signali segmenata se spoje, izvadi se JEDNA ugradnja (agregacija na razini signala)
  * emb_mean   - ugradnja po segmentu, L2-normalizirani prosjek (agregacija na razini ugradnji)
  * score_mean - kosinusni rezultat svakog para segmenata, prosjek (agregacija na razini rezultata)
  * score_max  - najveći rezultat među parovima segmenata
"""
from __future__ import annotations

import numpy as np

AGGREGATIONS = ["concat", "emb_mean", "score_mean", "score_max"]


def l2norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-12)


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return l2norm(a) @ l2norm(b).T


def mean_embedding(segs: np.ndarray) -> np.ndarray:
    """(k, D) -> (D,) prosjek normaliziranih ugradnji."""
    return l2norm(l2norm(segs).mean(0))


def grouped_scores(enr_segs: list[np.ndarray], test_segs: list[np.ndarray],
                   method: str) -> np.ndarray:
    """Matrica rezultata (S modela x N testova) za agregaciju na razini ugradnji/rezultata.

    enr_segs[i]  : (k_i, D) ugradnje segmenata i-tog modela
    test_segs[j] : (m_j, D) ugradnje segmenata j-tog testa
    """
    if method == "emb_mean":
        E = np.stack([mean_embedding(e) for e in enr_segs])
        T = np.stack([mean_embedding(t) for t in test_segs])
        return E @ T.T
    if method not in ("score_mean", "score_max"):
        raise ValueError(method)
    E_all = l2norm(np.concatenate(enr_segs))
    T_all = l2norm(np.concatenate(test_segs))
    full = E_all @ T_all.T
    e_off = np.cumsum([0] + [len(e) for e in enr_segs])
    t_off = np.cumsum([0] + [len(t) for t in test_segs])
    # najprije redukcija po testnim segmentima, zatim po upisnim
    if method == "score_mean":
        col = np.add.reduceat(full, t_off[:-1], axis=1) / np.diff(t_off)[None, :]
        return np.add.reduceat(col, e_off[:-1], axis=0) / np.diff(e_off)[:, None]
    col = np.maximum.reduceat(full, t_off[:-1], axis=1)
    return np.maximum.reduceat(col, e_off[:-1], axis=0)


# ---------------------------------------------------------------------------
# Normalizacija rezultata: adaptivna simetrična normalizacija (AS-norm)
# ---------------------------------------------------------------------------

def _topk_stats(X: np.ndarray, cohort: np.ndarray, k: int):
    s = l2norm(X) @ l2norm(cohort).T
    k = min(k, s.shape[1])
    top = -np.partition(-s, k - 1, axis=1)[:, :k]
    return top.mean(1), top.std(1) + 1e-6


def as_norm(scores: np.ndarray, enr: np.ndarray, test: np.ndarray, cohort_enr: np.ndarray,
            cohort_test: np.ndarray | None = None, top_k: int = 200) -> np.ndarray:
    """AS-norm (Matějka i sur., 2017; Cumani i sur., 2011).

    s' = 0.5 * [(s - mu_e)/sigma_e + (s - mu_t)/sigma_t], gdje su mu/sigma
    statistike top-K najsličnijih kohortnih ugradnji. cohort_test omogućuje
    kohortu usklađenu po trajanju za testnu stranu.
    """
    cohort_test = cohort_enr if cohort_test is None else cohort_test
    mu_e, sd_e = _topk_stats(enr, cohort_enr, top_k)
    mu_t, sd_t = _topk_stats(test, cohort_test, top_k)
    return 0.5 * ((scores - mu_e[:, None]) / sd_e[:, None] + (scores - mu_t[None, :]) / sd_t[None, :])
