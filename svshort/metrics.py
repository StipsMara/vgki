"""Metrike za evaluaciju biometrijske verifikacije govornika.

Sve funkcije primaju dva 1-D niza: rezultate (score) ciljnih pokušaja
(target, isti govornik) i neciljnih pokušaja (non-target, različiti govornici).
Veći rezultat znači veću sličnost.

Implementirano:
  * EER            - Equal Error Rate (linearna interpolacija na DET krivulji)
  * minDCF         - normalizirani minimalni Detection Cost (NIST SRE definicija)
  * actDCF         - stvarni DCF za kalibrirane LLR-ove (Bayesov prag)
  * Cllr / minCllr - log-likelihood-ratio trošak (Brümmer & du Preez, 2006)
  * DET krivulja   - točke u probit prostoru
  * bootstrap CI   - interval pouzdanosti po govornicima (cluster bootstrap)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression


def _as_arrays(tar, non):
    tar = np.asarray(tar, dtype=np.float64).ravel()
    non = np.asarray(non, dtype=np.float64).ravel()
    if tar.size == 0 or non.size == 0:
        raise ValueError("Potrebni su i ciljni i neciljni pokušaji.")
    return tar, non


def error_rates(tar, non):
    """Vraća (p_miss, p_fa, thresholds) za sve pragove između sortiranih rezultata.

    Prag k odbacuje k najnižih rezultata. p_miss raste, p_fa pada s k.
    """
    tar, non = _as_arrays(tar, non)
    scores = np.concatenate([tar, non])
    labels = np.concatenate([np.ones(tar.size), np.zeros(non.size)])
    order = np.argsort(scores, kind="mergesort")
    labels = labels[order]
    sorted_scores = scores[order]
    tar_rej = np.concatenate([[0.0], np.cumsum(labels)])
    non_rej = np.concatenate([[0.0], np.cumsum(1.0 - labels)])
    p_miss = tar_rej / tar.size
    p_fa = (non.size - non_rej) / non.size
    thresholds = np.concatenate([[-np.inf], sorted_scores])
    return p_miss, p_fa, thresholds


def eer(tar, non, return_threshold: bool = False):
    """Equal Error Rate (udio, ne postotak)."""
    p_miss, p_fa, thr = error_rates(tar, non)
    diff = p_miss - p_fa  # monotono neopadajuće
    i = int(np.searchsorted(diff, 0.0))
    if i == 0:
        value, t = p_fa[0], thr[0]
    elif i >= diff.size:
        value, t = p_miss[-1], thr[-1]
    else:
        d0, d1 = diff[i - 1], diff[i]
        w = 0.0 if d1 == d0 else -d0 / (d1 - d0)
        value = p_miss[i - 1] + w * (p_miss[i] - p_miss[i - 1])
        t = thr[i]
    return (float(value), float(t)) if return_threshold else float(value)


def min_dcf(tar, non, p_target: float = 0.01, c_miss: float = 1.0, c_fa: float = 1.0,
            return_threshold: bool = False):
    """Normalizirani minimalni DCF (NIST SRE)."""
    p_miss, p_fa, thr = error_rates(tar, non)
    dcf = c_miss * p_target * p_miss + c_fa * (1.0 - p_target) * p_fa
    c_def = min(c_miss * p_target, c_fa * (1.0 - p_target))
    i = int(np.argmin(dcf))
    value = float(dcf[i] / c_def)
    return (value, float(thr[i])) if return_threshold else value


def bayes_threshold(p_target: float, c_miss: float = 1.0, c_fa: float = 1.0) -> float:
    """Optimalni prag za LLR-ove: -log(c_miss*P_t / (c_fa*(1-P_t)))."""
    return float(-np.log(c_miss * p_target / (c_fa * (1.0 - p_target))))


def act_dcf(tar_llr, non_llr, p_target: float = 0.01, c_miss: float = 1.0, c_fa: float = 1.0):
    """Stvarni (actual) normalizirani DCF uz Bayesov prag na kalibriranim LLR-ovima."""
    tar, non = _as_arrays(tar_llr, non_llr)
    t = bayes_threshold(p_target, c_miss, c_fa)
    p_miss = np.mean(tar < t)
    p_fa = np.mean(non >= t)
    c_def = min(c_miss * p_target, c_fa * (1.0 - p_target))
    return float((c_miss * p_target * p_miss + c_fa * (1 - p_target) * p_fa) / c_def)


def cllr(tar_llr, non_llr) -> float:
    """Cllr u bitovima. 0 = savršeno, 1 = neinformativan sustav."""
    tar, non = _as_arrays(tar_llr, non_llr)
    c_tar = np.mean(np.logaddexp(0.0, -tar)) / np.log(2)
    c_non = np.mean(np.logaddexp(0.0, non)) / np.log(2)
    return float(0.5 * (c_tar + c_non))


def pav_llr(tar, non):
    """Optimalni (PAV / izotonička regresija) LLR-ovi - koristi se za minCllr."""
    tar, non = _as_arrays(tar, non)
    scores = np.concatenate([tar, non])
    labels = np.concatenate([np.ones(tar.size), np.zeros(non.size)])
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    post = iso.fit_transform(scores, labels)
    with np.errstate(divide="ignore"):
        logit = np.log(post) - np.log1p(-post)
    llr = logit - np.log(tar.size / non.size)
    return llr[: tar.size], llr[tar.size:]


def min_cllr(tar, non) -> float:
    t, n = pav_llr(tar, non)
    return cllr(t, n)


def det_curve(tar, non, n_points: int = 400):
    """Točke DET krivulje (p_fa, p_miss) i njihove probit transformacije."""
    p_miss, p_fa, _ = error_rates(tar, non)
    idx = np.unique(np.linspace(0, p_miss.size - 1, n_points * 4).astype(int))
    pm, pf = p_miss[idx], p_fa[idx]
    eps = 1e-6
    return pf, pm, norm.ppf(np.clip(pf, eps, 1 - eps)), norm.ppf(np.clip(pm, eps, 1 - eps))


@dataclass
class Summary:
    n_tar: int
    n_non: int
    eer: float
    min_dcf_01: float
    min_dcf_05: float
    min_cllr: float

    def as_dict(self):
        return self.__dict__.copy()


def summarize(tar, non) -> Summary:
    return Summary(
        n_tar=int(np.size(tar)),
        n_non=int(np.size(non)),
        eer=eer(tar, non),
        min_dcf_01=min_dcf(tar, non, 0.01),
        min_dcf_05=min_dcf(tar, non, 0.05),
        min_cllr=min_cllr(tar, non),
    )


def cluster_bootstrap(scores, labels, clusters, stat=eer, n_boot: int = 500, seed: int = 0,
                      alpha: float = 0.05):
    """Bootstrap interval pouzdanosti uz uzorkovanje *govornika* (klastera).

    Pokušaji istog upisanog govornika nisu neovisni pa se uzorkuju cijeli
    klasteri (svi pokušaji jednog modela) s ponavljanjem.
    Vraća (točkovna procjena, donja granica, gornja granica).
    """
    scores = np.asarray(scores)
    labels = np.asarray(labels).astype(bool)
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(uniq.size)]
    rng = np.random.default_rng(seed)
    point = stat(scores[labels], scores[~labels])
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[p] for p in pick])
        lab = labels[idx]
        if lab.all() or (~lab).all():
            continue
        vals.append(stat(scores[idx][lab], scores[idx][~lab]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)
