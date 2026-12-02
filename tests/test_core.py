"""Jedinični testovi ključnih komponenti (pokretanje: python -m pytest -q)."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svshort import metrics  # noqa: E402
from svshort.audio import SR, crop, energy_vad  # noqa: E402
from svshort.calibration import GlobalCalibrator, QMFCalibrator  # noqa: E402
from svshort.protocol import chunk_keys, parse_key, seg_key  # noqa: E402
from svshort.scoring import as_norm, grouped_scores, l2norm  # noqa: E402


def _gauss_scores(d_prime=2.0, n=20000, seed=0):
    r = np.random.default_rng(seed)
    return r.normal(d_prime, 1, n), r.normal(0, 1, n * 5)


def test_eer_matches_theory():
    # dvije Gaussove razdiobe jednakih varijanci: EER = Phi(-d'/2)
    tar, non = _gauss_scores(2.0)
    assert abs(metrics.eer(tar, non) - norm.cdf(-1.0)) < 0.01


def test_eer_perfect_and_random():
    assert metrics.eer([2, 3, 4], [-1, 0, 1]) == 0.0
    tar, non = _gauss_scores(0.0)
    assert abs(metrics.eer(tar, non) - 0.5) < 0.02


def test_min_dcf_bruteforce():
    tar, non = _gauss_scores(1.5, n=3000)
    p = 0.01
    best = min(
        (p * np.mean(tar < t) + (1 - p) * np.mean(non >= t)) / p
        for t in np.concatenate([tar, non, [np.inf]])
    )
    assert abs(metrics.min_dcf(tar, non, p) - min(best, 1.0)) < 1e-9


def test_cllr_bounds():
    tar, non = _gauss_scores(3.0)
    # savršeno kalibrirani LLR za Gaussove razdiobe: llr = d*s - d^2/2
    d = 3.0
    c = metrics.cllr(d * tar - d * d / 2, d * non - d * d / 2)
    assert 0 < metrics.min_cllr(tar, non) <= c + 0.01
    assert abs(metrics.cllr(np.zeros(10), np.zeros(10)) - 1.0) < 1e-9


def test_calibration_recovers_llr():
    tar, non = _gauss_scores(2.0, n=20000)
    s = np.concatenate([tar, non])
    y = np.concatenate([np.ones_like(tar), np.zeros_like(non)])
    cal = GlobalCalibrator().fit(s, y)
    llr = cal.transform(np.array([0.0, 1.0, 2.0]))
    expected = 2.0 * np.array([0.0, 1.0, 2.0]) - 2.0
    assert np.allclose(llr, expected, atol=0.1)


def test_qmf_uses_duration():
    r = np.random.default_rng(1)
    durs = np.repeat([0.5, 8.0], 20000)
    sep = np.where(durs < 1, 1.0, 4.0)  # kratki uzorci slabije razdvajaju
    y = r.random(durs.size) < 0.2
    s = np.where(y, sep, 0) + r.normal(0, 1, durs.size)
    q = QMFCalibrator().fit(s, y, durs)
    g = GlobalCalibrator().fit(s, y)
    llr_q = q.transform(s, durs)
    llr_g = g.transform(s)
    assert metrics.cllr(llr_q[y], llr_q[~y]) < metrics.cllr(llr_g[y], llr_g[~y])


def test_energy_vad_finds_tone():
    t = np.arange(SR * 3) / SR
    wav = 1e-4 * np.random.default_rng(0).standard_normal(t.size)
    wav[SR:2 * SR] += 0.3 * np.sin(2 * np.pi * 220 * t[SR:2 * SR])
    segs = energy_vad(wav.astype(np.float32))
    assert len(segs) == 1
    s, e = segs[0]
    assert abs(s - SR) < 0.1 * SR and abs(e - 2 * SR) < 0.1 * SR


def test_crop_and_keys():
    w = np.arange(SR * 4, dtype=np.float32)
    assert crop(w, 1.0, start=SR).size == SR
    k = seg_key("1-2-3", "energy", 100, SR * 2)
    assert parse_key(k) == ("1-2-3", "energy", 100, SR * 2)
    ch = chunk_keys(k, 0.5)
    assert len(ch) == 4 and parse_key(ch[1])[2] == 100 + SR // 2


def test_grouped_scores_consistency():
    r = np.random.default_rng(0)
    enr = [r.normal(size=(3, 8)) for _ in range(4)]
    tst = [r.normal(size=(2, 8)) for _ in range(5)]
    sm = grouped_scores(enr, tst, "score_mean")
    mx = grouped_scores(enr, tst, "score_max")
    i, j = 2, 3
    full = l2norm(enr[i]) @ l2norm(tst[j]).T
    assert np.isclose(sm[i, j], full.mean()) and np.isclose(mx[i, j], full.max())
    em = grouped_scores(enr, tst, "emb_mean")
    assert em.shape == (4, 5) and np.all(np.abs(em) <= 1 + 1e-6)


def test_as_norm_shapes():
    r = np.random.default_rng(0)
    e, t, c = r.normal(size=(3, 16)), r.normal(size=(7, 16)), r.normal(size=(50, 16))
    s = l2norm(e) @ l2norm(t).T
    out = as_norm(s, e, t, c, top_k=10)
    assert out.shape == (3, 7) and np.isfinite(out).all()


def test_bootstrap_interval_contains_point():
    tar, non = _gauss_scores(2.0, n=500)
    scores = np.concatenate([tar, non])
    labels = np.concatenate([np.ones(tar.size, bool), np.zeros(non.size, bool)])
    clusters = np.arange(scores.size) % 20
    p, lo, hi = metrics.cluster_bootstrap(scores, labels, clusters, n_boot=100)
    assert lo <= p <= hi
