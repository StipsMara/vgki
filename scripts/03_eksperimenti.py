"""Korak 3: eksperimenti E0-E7 + analiza pogrešaka, i mjerenje vremena odziva.

Spaja prethodne 03_run_experiments.py i 04_latency.py u jedan korak cjevovoda, kao dva podnaredbe.

E1  Utjecaj trajanja testnog uzorka (svi sustavi, 3 sjemena, bootstrap CI)
E2  Mreža trajanje upisa x trajanje testa
E3a Agregacija upisnih segmenata (concat / emb_mean / score_mean / score_max)
E3b Agregacija testnih segmenata (cjeloviti uzorak vs. komadi + agregacija)
E4  Normalizacija (AS-norm) i kalibracija (globalna vs. QMF ovisna o trajanju)
E5  Utjecaj segmentiranja govora (bez VAD-a / energetski / Silero)
E7  Robusnost na žamor (babble) u testnom uzorku
EA  Analiza pogrešaka (spol, govornici, najgori pokušaji)

Primjer:
    python scripts/03_eksperimenti.py run --only e0
    python scripts/03_eksperimenti.py run --systems ecapa wavlm gmm
    python scripts/03_eksperimenti.py latency --n 40
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svshort import metrics as M  # noqa: E402
from svshort.calibration import GlobalCalibrator, QMFCalibrator  # noqa: E402
from svshort.config import load_config  # noqa: E402
from svshort.experiments import (SplitData, asnorm_scores, background_mean,  # noqa: E402
                                 evaluate, load_background, use_centering)
from svshort.protocol import valid_chunks  # noqa: E402
from svshort.scoring import grouped_scores  # noqa: E402
import platform
import time
import torch
from svshort.audio import SR, energy_vad, apply_segments  # noqa: E402
from svshort.embedders import load_embedder  # noqa: E402
from svshort.gmm_ubm import GMMUBM, mfcc  # noqa: E402
from svshort.protocol import AudioStore, SplitProtocol, full_key  # noqa: E402

DEEP = ["xvector", "ecapa", "wavlm"]


def durations(cfg):
    return [float(d) for d in cfg["test_durations"]] + ["full"]


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
def gmm_scores(cfg, split):
    z = np.load(cfg["cache_dir"] / "gmm" / f"{split}_scores.npz")
    return {k: z[k] for k in z.files}


def e1_duration(cfg, systems):
    rows = []
    d_e = cfg["default_enroll_dur"]
    for sysname in systems:
        if sysname == "gmm":
            from svshort.protocol import SplitProtocol
            data, G = None, gmm_scores(cfg, "eval")
            labels = SplitProtocol.load(cfg["data_dir"] / "protocol_eval.json").labels()
        else:
            data, G = SplitData(cfg, "eval", sysname), None
            labels = data.labels
        for dur in durations(cfg):
            seeds = cfg["crop_seeds"] if dur != "full" else cfg["crop_seeds"][:1]
            for seed in seeds:
                S = G[f"{seed}|{dur}"] if G is not None else data.cosine(d_e, dur, seed)
                r = evaluate(S, labels, bootstrap=cfg["n_bootstrap"] if seed == seeds[0] else 0)
                rows.append(dict(system=sysname, dur=str(dur), seed=seed, **r))
            log(f"E1 {sysname:8s} dur={dur!s:5s} EER={rows[-1]['eer']:.2%}")
    return pd.DataFrame(rows)


def e2_grid(cfg, systems):
    rows = []
    for sysname in systems:
        data = SplitData(cfg, "eval", sysname)
        for d_e in cfg["enroll_durations"]:
            for dur in durations(cfg):
                r = evaluate(data.cosine(d_e, dur, 0), data.labels)
                rows.append(dict(system=sysname, enroll_dur=d_e, dur=str(dur), **r))
        log(f"E2 {sysname} gotovo")
    return pd.DataFrame(rows)


def e3a_enroll_agg(cfg, systems):
    rows = []
    for sysname in systems:
        data = SplitData(cfg, "eval", sysname)
        for d_e in cfg["enroll_durations"]:
            for method in ["concat", "emb_mean", "score_mean", "score_max"]:
                for dur in durations(cfg):
                    r = evaluate(data.cosine(d_e, dur, 0, method), data.labels)
                    rows.append(dict(system=sysname, enroll_dur=d_e, method=method,
                                     dur=str(dur), **r))
        log(f"E3a {sysname} gotovo")
    return pd.DataFrame(rows)


def e3b_test_agg(cfg, systems):
    rows = []
    d_e = cfg["default_enroll_dur"]
    for sysname in systems:
        data = SplitData(cfg, "eval", sysname)
        E = data.enroll_vectors(d_e)
        enr = [e[None] for e in E]
        for T in cfg["chunk_totals"]:
            S = data.cosine(d_e, T, 0)
            r = evaluate(S, data.labels)
            rows.append(dict(system=sysname, total=T, chunk=T, n_chunks=1, method="contiguous", **r))
            for c in valid_chunks(T, cfg["chunk_lengths"]):
                segs = data.chunk_segments(T, c, 0)
                for method in ["emb_mean", "score_mean", "score_max"]:
                    S = grouped_scores(enr, segs, method)
                    r = evaluate(S, data.labels)
                    rows.append(dict(system=sysname, total=T, chunk=c, n_chunks=int(round(T / c)),
                                     method=method, **r))
        log(f"E3b {sysname} gotovo")
    return pd.DataFrame(rows)


def _cal_metrics(llr, labels, raw, prefix=""):
    tar, non = llr[labels], llr[~labels]
    return {f"{prefix}cllr": M.cllr(tar, non), f"{prefix}min_cllr": M.min_cllr(raw[labels], raw[~labels]),
            f"{prefix}act_dcf_01": M.act_dcf(tar, non, 0.01),
            f"{prefix}min_dcf_01": M.min_dcf(raw[labels], raw[~labels], 0.01),
            f"{prefix}act_dcf_05": M.act_dcf(tar, non, 0.05),
            f"{prefix}min_dcf_05": M.min_dcf(raw[labels], raw[~labels], 0.05)}


def e4_norm_calib(cfg, systems):
    """Normalizacija i kalibracija. Kalibratori se treniraju na DEV, primjenjuju na EVAL."""
    norm_rows, cal_rows = [], []
    d_e = cfg["default_enroll_dur"]
    durs = durations(cfg)
    k = cfg["cohort_top_k"]
    for sysname in systems:
        is_gmm = sysname == "gmm"
        variants = ["raw"] if is_gmm else ["raw", "asnorm_full", "asnorm_matched"]
        dev = None if is_gmm else SplitData(cfg, "dev", sysname)
        ev = None if is_gmm else SplitData(cfg, "eval", sysname)
        bg = None if is_gmm else load_background(cfg, sysname)
        if is_gmm:
            from svshort.protocol import SplitProtocol
            Gd, Ge = gmm_scores(cfg, "dev"), gmm_scores(cfg, "eval")
            lab_d = SplitProtocol.load(cfg["data_dir"] / "protocol_dev.json").labels()
            lab_e = SplitProtocol.load(cfg["data_dir"] / "protocol_eval.json").labels()
            man_d = pd.read_csv(cfg["data_dir"] / "manifest_dev.csv").set_index("utt")
            man_e = pd.read_csv(cfg["data_dir"] / "manifest_eval.csv").set_index("utt")
            pd_ = SplitProtocol.load(cfg["data_dir"] / "protocol_dev.json")
            pe_ = SplitProtocol.load(cfg["data_dir"] / "protocol_eval.json")
        else:
            lab_d, lab_e = dev.labels, ev.labels

        def scores(split, variant, dur, seed):
            if is_gmm:
                return (Gd if split == "dev" else Ge)[f"{seed}|{dur}"]
            data = dev if split == "dev" else ev
            if variant == "raw":
                return data.cosine(d_e, dur, seed)
            return asnorm_scores(data, bg, d_e, dur, seed, variant.split("_")[1], k)

        def tdur(split, dur):
            if not is_gmm:
                return (dev if split == "dev" else ev).test_durations(dur)
            pr, man = (pd_, man_d) if split == "dev" else (pe_, man_e)
            if dur == "full":
                return np.array([man.at[u, "speech_energy"] / 16000 for u in pr.test_utts])
            return np.full(len(pr.test_utts), float(dur))

        for variant in variants:
            # --- normalizacija: EER/minDCF po trajanju (eval, sva sjemena) ---
            for dur in durs:
                seeds = cfg["crop_seeds"] if dur != "full" else cfg["crop_seeds"][:1]
                for seed in seeds:
                    r = evaluate(scores("eval", variant, dur, seed), lab_e)
                    norm_rows.append(dict(system=sysname, norm=variant, dur=str(dur), seed=seed, **r))
            # --- kalibracija: treniranje na dev (sjeme 0, sva trajanja) ---
            Sd, Yd, Dd = [], [], []
            per_dur_cal = {}
            for dur in durs:
                S = scores("dev", variant, dur, 0)
                Sd.append(S.ravel())
                Yd.append(lab_d.ravel())
                Dd.append(np.broadcast_to(tdur("dev", dur)[None, :], S.shape).ravel())
                per_dur_cal[str(dur)] = GlobalCalibrator().fit(S.ravel(), lab_d.ravel())
            Sd, Yd, Dd = np.concatenate(Sd), np.concatenate(Yd), np.concatenate(Dd)
            glob = GlobalCalibrator().fit(Sd, Yd)
            qmf = QMFCalibrator().fit(Sd, Yd, Dd)
            for dur in durs:
                seeds = cfg["crop_seeds"] if dur != "full" else cfg["crop_seeds"][:1]
                for seed in seeds:
                    S = scores("eval", variant, dur, seed)
                    D = np.broadcast_to(tdur("eval", dur)[None, :], S.shape)
                    for cname, llr in [("global", glob.transform(S.ravel())),
                                       ("qmf", qmf.transform(S.ravel(), D.ravel())),
                                       ("oracle_per_dur", per_dur_cal[str(dur)].transform(S.ravel()))]:
                        llr = llr.reshape(S.shape)
                        cal_rows.append(dict(system=sysname, norm=variant, calib=cname,
                                             dur=str(dur), seed=seed,
                                             **_cal_metrics(llr, lab_e, S)))
            if variant == "asnorm_matched" or (is_gmm and variant == "raw"):
                out = cfg["results_dir"] / "calibrators"
                out.mkdir(exist_ok=True)
                (out / f"{sysname}_{variant}.json").write_text(json.dumps(
                    {"global": glob.to_dict(), "qmf": qmf.to_dict()}, indent=1))
            log(f"E4 {sysname} {variant} gotovo")
        if not is_gmm:
            # sačuvaj dev+raw kalibrator za demo aplikaciju
            Sd = np.concatenate([dev.cosine(d_e, d, 0).ravel() for d in durs])
            Yd = np.concatenate([lab_d.ravel() for _ in durs])
            Dd = np.concatenate([np.broadcast_to(dev.test_durations(d)[None, :],
                                                 lab_d.shape).ravel() for d in durs])
            q = QMFCalibrator().fit(Sd, Yd, Dd)
            g = GlobalCalibrator().fit(Sd, Yd)
            out = cfg["results_dir"] / "calibrators"
            out.mkdir(exist_ok=True)
            thr = {}
            for d in durs:
                S = dev.cosine(d_e, d, 0)
                thr[str(d)] = M.eer(S[lab_d], S[~lab_d], return_threshold=True)[1]
            (out / f"{sysname}_raw.json").write_text(json.dumps(
                {"global": g.to_dict(), "qmf": q.to_dict(), "dev_eer_thresholds": thr}, indent=1))
            mean_file = out / f"{sysname}_mean.npy"
            if use_centering(cfg, sysname):
                np.save(mean_file, background_mean(cfg, sysname))
            elif mean_file.exists():
                mean_file.unlink()
    return pd.DataFrame(norm_rows), pd.DataFrame(cal_rows)


def e0_dev_backend(cfg, systems):
    """Odabir pozadinske obrade na DEV skupu: centriranje ugradnji da/ne (bez gledanja u eval)."""
    import copy

    from svshort import experiments as X
    rows = []
    for sysname in systems:
        for center in (False, True):
            c2 = copy.deepcopy(cfg)
            c2["center_embeddings"] = {sysname: center}
            data = SplitData(c2, "dev", sysname)
            for dur in durations(cfg):
                r = evaluate(data.cosine(cfg["default_enroll_dur"], dur, 0), data.labels)
                rows.append(dict(system=sysname, centered=center, dur=str(dur), **r))
        X._MEANS.clear()
    df = pd.DataFrame(rows)
    summ = df.groupby(["system", "centered"])[["eer", "min_dcf_01"]].mean().reset_index()
    log("E0 (dev, prosjek preko trajanja):\n" + summ.to_string(index=False))
    best = {s: bool(g.sort_values("eer").iloc[0].centered) for s, g in summ.groupby("system")}
    (cfg["results_dir"] / "e0_centering_decision.json").write_text(json.dumps(best, indent=1))
    log(f"E0 odluka o centriranju (unesi u configs/default.yaml): {best}")
    return df


def e5_vad(cfg, systems):
    rows = []
    d_e = cfg["default_enroll_dur"]
    for sysname in systems:
        data = SplitData(cfg, "eval", sysname)
        for vad in ["none", "energy", "silero"]:
            for dur in [float(d) for d in cfg["test_durations"]]:
                S = data.cosine(d_e, dur, 0, vad=vad)
                rows.append(dict(system=sysname, vad=vad, dur=str(dur), **evaluate(S, data.labels)))
        log(f"E5 {sysname} gotovo")
    return pd.DataFrame(rows)


def e7_noise(cfg, systems):
    """Robusnost na žamor: čist upis (24 s), testni uzorak uz babble šum zadanog SNR-a."""
    from svshort.experiments import EmbStore
    from svshort.scoring import l2norm
    rows = []
    d_e = cfg["default_enroll_dur"]
    for sysname in systems:
        p = cfg["cache_dir"] / sysname / "eval_noise.npz"
        if not p.exists():
            continue
        data = SplitData(cfg, "eval", sysname)
        mean = background_mean(cfg, sysname) if use_centering(cfg, sysname) else None
        noisy = EmbStore(p, mean)
        E = data.enroll_vectors(d_e)
        for d in cfg["noise_durations"]:
            d = float(d)
            S = E @ data.test_vectors(d, 0).T
            rows.append(dict(system=sysname, snr="clean", dur=str(d), **evaluate(S, data.labels)))
            for snr in cfg["noise_snrs"]:
                T = l2norm(noisy.get([f"{snr:g}|{k}" for k in data.test_keys(d, 0)]))
                rows.append(dict(system=sysname, snr=str(snr), dur=str(d),
                                 **evaluate(E @ T.T, data.labels)))
        log(f"E7 {sysname} gotovo")
    return pd.DataFrame(rows)


def error_analysis(cfg, system="ecapa"):
    data = SplitData(cfg, "eval", system)
    d_e = cfg["default_enroll_dur"]
    g = data.proto.meta["gender"]
    enr_g = np.array([g[s] for s in data.proto.enrolled])
    tst_g = np.array([g[s] for s in data.proto.test_spk])
    same = enr_g[:, None] == tst_g[None, :]
    rows, worst = [], []
    dist = {}
    for dur in durations(cfg):
        S = data.cosine(d_e, dur, 0)
        L = data.labels
        tar, non = S[L], S[~L]
        thr = M.eer(tar, non, return_threshold=True)[1]
        non_same, non_cross = S[~L & same], S[~L & ~same]
        rows.append(dict(dur=str(dur), eer_all=M.eer(tar, non),
                         eer_same_gender=M.eer(tar, non_same),
                         eer_cross_gender=M.eer(tar, non_cross),
                         fa_share_same_gender=float(np.mean(non_same >= thr) * non_same.size /
                                                    max(1, np.sum(non >= thr))),
                         mean_tar=float(tar.mean()), mean_non=float(non.mean()),
                         std_tar=float(tar.std()), std_non=float(non.std()), threshold=thr))
        dist[str(dur)] = {"tar": tar.tolist(), "non": non.tolist()}
        # po govorniku: FRR uz globalni EER prag
        if dur in (0.5, 1.0, "full"):
            for i, spk in enumerate(data.proto.enrolled):
                t = S[i][L[i]]
                n = S[i][~L[i]]
                rows_spk = dict(dur=str(dur), spk=spk, gender=g[spk], frr=float(np.mean(t < thr)),
                                far=float(np.mean(n >= thr)), mean_tar=float(t.mean()))
                worst.append(("spk", rows_spk))
        if dur in (0.5, 1.0, 2.0):
            keys = data.test_keys(dur, 0)
            ii, jj = np.nonzero(L)
            order = np.argsort(S[ii, jj])[:8]
            for o in order:
                worst.append(("fr", dict(dur=str(dur), model=data.proto.enrolled[ii[o]],
                                         test_key=keys[jj[o]], score=float(S[ii[o], jj[o]]),
                                         threshold=thr)))
            ii, jj = np.nonzero(~L)
            order = np.argsort(-S[ii, jj])[:8]
            for o in order:
                worst.append(("fa", dict(dur=str(dur), model=data.proto.enrolled[ii[o]],
                                         model_gender=enr_g[ii[o]], test_spk=data.proto.test_spk[jj[o]],
                                         test_gender=tst_g[jj[o]], test_key=keys[jj[o]],
                                         score=float(S[ii[o], jj[o]]), threshold=thr)))
    spk = pd.DataFrame([w[1] for w in worst if w[0] == "spk"])
    cases = pd.DataFrame([dict(kind=w[0], **w[1]) for w in worst if w[0] in ("fr", "fa")])
    # putanje rezultata kroz trajanja za isti pokušaj (ugniježđeni izrezi)
    traj = {str(d): data.cosine(d_e, d, 0) for d in durations(cfg)}
    np.savez_compressed(cfg["results_dir"] / f"scores_{system}_eval.npz",
                        labels=data.labels, same_gender=same, **traj)
    (cfg["results_dir"] / f"score_dist_{system}.json").write_text(json.dumps(dist))
    return pd.DataFrame(rows), spk, cases


def dataset_stats(cfg):
    from svshort.protocol import SplitProtocol
    rows = []
    for split in ["background", "dev", "eval"]:
        man = pd.read_csv(cfg["data_dir"] / f"manifest_{split}.csv", dtype={"spk": str})
        r = dict(split=split, subsets=",".join(sorted(man.subset.unique())),
                 speakers=man.spk.nunique(),
                 female=man.groupby("spk").gender.first().eq("F").sum(),
                 sessions=man.chapter.nunique(), utterances=len(man),
                 hours_raw=man.n_samples.sum() / 16000 / 3600,
                 hours_speech=man.speech_energy.sum() / 16000 / 3600,
                 speech_ratio=man.speech_energy.sum() / man.n_samples.sum())
        if split != "background":
            p = SplitProtocol.load(cfg["data_dir"] / f"protocol_{split}.json")
            r.update(enrolled=p.meta["n_enrolled"], impostor_only=p.meta["n_impostor_only"],
                     test_utts=p.meta["n_test_utts"], target_trials=p.meta["n_target"],
                     nontarget_trials=p.meta["n_nontarget"])
        rows.append(r)
    return pd.DataFrame(rows)


def main_run(args):
    cfg = load_config(args.config)
    res = cfg["results_dir"]
    res.mkdir(parents=True, exist_ok=True)
    deep = [s for s in args.systems if s in DEEP]
    todo = set(args.only or ["stats", "e1", "e2", "e3a", "e3b", "e4", "e5", "e7", "ea"])  # e0 se pokreće zasebno

    if "e0" in todo and deep:
        e0_dev_backend(cfg, deep).to_csv(res / "e0_dev_backend.csv", index=False)
    if "stats" in todo:
        dataset_stats(cfg).to_csv(res / "dataset_stats.csv", index=False)
    if "e1" in todo:
        e1_duration(cfg, args.systems).to_csv(res / "e1_duration.csv", index=False)
    if "e2" in todo and deep:
        e2_grid(cfg, deep).to_csv(res / "e2_enroll_test_grid.csv", index=False)
    if "e3a" in todo and deep:
        e3a_enroll_agg(cfg, deep).to_csv(res / "e3a_enroll_aggregation.csv", index=False)
    if "e3b" in todo and deep:
        e3b_test_agg(cfg, deep).to_csv(res / "e3b_test_aggregation.csv", index=False)
    if "e4" in todo:
        n, c = e4_norm_calib(cfg, args.systems)
        n.to_csv(res / "e4_normalization.csv", index=False)
        c.to_csv(res / "e4_calibration.csv", index=False)
    if "e5" in todo and deep:
        e5_vad(cfg, deep).to_csv(res / "e5_vad.csv", index=False)
    if "e7" in todo and deep:
        e7_noise(cfg, deep).to_csv(res / "e7_noise.csv", index=False)
    if "ea" in todo and "ecapa" in deep:
        a, s, c = error_analysis(cfg, "ecapa")
        a.to_csv(res / "ea_gender_duration.csv", index=False)
        s.to_csv(res / "ea_per_speaker.csv", index=False)
        c.to_csv(res / "ea_worst_cases.csv", index=False)
    log("Gotovo.")



def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def main_latency(args):
    cfg = load_config(args.config)
    proto = SplitProtocol.load(cfg["data_dir"] / "protocol_eval.json")
    man = pd.read_csv(cfg["data_dir"] / "manifest_eval.csv", dtype={"spk": str})
    store = AudioStore(man)
    rng = np.random.default_rng(0)
    utts = rng.choice(proto.test_utts, args.n + 5, replace=False)
    raw = [store.raw(u) for u in utts]  # sirovi signal: VAD je dio mjerenja
    durs = [float(d) for d in cfg["test_durations"]]
    torch.set_num_threads(max(1, torch.get_num_threads()))

    rows = []
    for system in args.systems:
        devices = ["cpu"] if system == "gmm" else (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
        for device in devices:
            if system == "gmm":
                ubm = GMMUBM.from_state(dict(np.load(cfg["cache_dir"] / "gmm" / "ubm.npz")))
                model = ubm.mu[None]  # predložak istog oblika kao MAP model
            else:
                emb = load_embedder(system, device)
                model = np.random.default_rng(1).normal(size=emb.embed(raw[0][:SR]).shape)
            for d in durs:
                n = int(d * SR)
                times = []
                for i, wav in enumerate(raw):
                    # ulaz: d sekundi govora + okolna tišina iz izvornog snimka
                    segs = energy_vad(wav)
                    sp = apply_segments(wav, segs)
                    start = max(0, (sp.size - n) // 2)
                    sample_raw = sp[start:start + n]
                    sync(device)
                    t0 = time.perf_counter()
                    s = apply_segments(sample_raw, energy_vad(sample_raw))
                    s = s if s.size >= SR // 10 else sample_raw
                    if system == "gmm":
                        ubm.score(model, mfcc(s))
                    else:
                        e = emb.embed(s)
                        float(e @ model / (np.linalg.norm(e) * np.linalg.norm(model)))
                    sync(device)
                    dt = (time.perf_counter() - t0) * 1000
                    if i >= 5:
                        times.append(dt)
                times = np.array(times)
                rows.append(dict(system=system, device=device, dur=d, median_ms=np.median(times),
                                 p90_ms=np.percentile(times, 90), mean_ms=times.mean(),
                                 rtf=np.median(times) / 1000 / d, n=len(times)))
                print(f"{system:8s} {device:4s} {d:4.1f}s  median {rows[-1]['median_ms']:7.1f} ms",
                      flush=True)
            if system != "gmm":
                del emb
                torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df["cpu"] = platform.processor()
    df["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    df.to_csv(cfg["results_dir"] / "e6_latency.csv", index=False)
    print(df)



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="eksperimenti E0-E7 i analiza pogrešaka")
    r.add_argument("--config", default=None)
    r.add_argument("--systems", nargs="+", default=["gmm", "ecapa", "wavlm"])
    r.add_argument("--only", nargs="*", default=None, help="npr. e1 e4")

    lat = sub.add_parser("latency", help="vrijeme odziva po trajanju i sustavu")
    lat.add_argument("--config", default=None)
    lat.add_argument("--n", type=int, default=40)
    lat.add_argument("--systems", nargs="+", default=["gmm", "ecapa", "wavlm"])

    args = ap.parse_args()
    if args.cmd == "run":
        main_run(args)
    else:
        main_latency(args)


if __name__ == "__main__":
    main()
