"""Kalibracija rezultata u log-omjere izglednosti (LLR).

* GlobalCalibrator : llr = a*s + b                         (linearna logistička regresija)
* QMFCalibrator    : llr = a*s + b + c*q + d*s*q,  q = log(trajanje testa)
                     (funkcija mjere kvalitete, Mandasari i sur., 2013 - proširena
                      interakcijom kako bi nagib ovisio o trajanju)

Treniranje minimizira prior-ponderiranu unakrsnu entropiju (Cllr cilj, BOSARIS),
uz efektivni prior p (zadano 0.5). Izlaz je LLR: logit(posterior) - logit(p).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _fit_logreg(X: np.ndarray, y: np.ndarray, prior: float = 0.5, l2: float = 1e-4) -> np.ndarray:
    n_tar, n_non = y.sum(), (1 - y).sum()
    w = np.where(y == 1, prior / n_tar, (1 - prior) / n_non)
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    offset = np.log(prior / (1 - prior))

    def obj(theta):
        z = Xb @ theta + offset
        # -log sigma(z) za ciljne, -log(1-sigma(z)) za neciljne
        loss = np.where(y == 1, np.logaddexp(0, -z), np.logaddexp(0, z))
        p = expit(z)
        grad = Xb.T @ (w * (p - y))
        return float(np.sum(w * loss) + l2 * theta[:-1] @ theta[:-1]), \
            grad + np.concatenate([2 * l2 * theta[:-1], [0.0]])

    theta0 = np.zeros(Xb.shape[1])
    theta0[0] = 1.0
    res = minimize(obj, theta0, jac=True, method="L-BFGS-B")
    return res.x


class GlobalCalibrator:
    name = "global"

    def fit(self, scores, labels, durations=None, prior: float = 0.5):
        s = np.asarray(scores, float)
        self.mu, self.sd = s.mean(), s.std() + 1e-12
        self.theta = _fit_logreg(((s - self.mu) / self.sd)[:, None], np.asarray(labels, float), prior)
        return self

    def _features(self, scores, durations=None):
        return ((np.asarray(scores, float) - self.mu) / self.sd)[:, None]

    def transform(self, scores, durations=None) -> np.ndarray:
        X = self._features(scores, durations)
        return X @ self.theta[:-1] + self.theta[-1]

    def to_dict(self):
        return {"type": self.name, "mu": float(self.mu), "sd": float(self.sd),
                "theta": self.theta.tolist()}


class QMFCalibrator(GlobalCalibrator):
    name = "qmf"

    def _features(self, scores, durations):
        s = (np.asarray(scores, float) - self.mu) / self.sd
        q = np.log(np.asarray(durations, float)) - self.q_mu
        return np.stack([s, q, s * q], axis=1)

    def fit(self, scores, labels, durations=None, prior: float = 0.5):
        s = np.asarray(scores, float)
        self.mu, self.sd = s.mean(), s.std() + 1e-12
        self.q_mu = float(np.log(np.asarray(durations, float)).mean())
        X = self._features(scores, durations)
        self.theta = _fit_logreg(X, np.asarray(labels, float), prior)
        return self

    def to_dict(self):
        d = super().to_dict()
        d["q_mu"] = self.q_mu
        return d


def calibrator_from_dict(d: dict):
    cls = QMFCalibrator if d["type"] == "qmf" else GlobalCalibrator
    obj = cls()
    obj.mu, obj.sd, obj.theta = d["mu"], d["sd"], np.asarray(d["theta"])
    if d["type"] == "qmf":
        obj.q_mu = d["q_mu"]
    return obj
