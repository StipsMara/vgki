"""Korak 2: ekstrakcija ugradnji (ECAPA/WavLM) i MFCC+GMM-UBM bodovanje.

Spaja prethodne 02_extract_embeddings.py i 02b_gmm_scores.py u jedan korak cjevovoda.

Primjer:
    python scripts/02_znacajke.py
    python scripts/02_znacajke.py --skip-gmm --systems ecapa
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svshort.config import load_config  # noqa: E402
from svshort.embedders import load_embedder  # noqa: E402
from svshort.noise import BabbleMixer, NoisyStore, load_bg_manifest, noisy_keys  # noqa: E402
from svshort.protocol import AudioStore, SplitProtocol, required_keys  # noqa: E402
from joblib import Parallel, delayed
from svshort.gmm_ubm import GMMUBM, mfcc  # noqa: E402
from svshort.protocol import AudioStore, SplitProtocol, full_key  # noqa: E402

def keys_for(split: str, cfg: dict) -> list[str]:
    d = cfg["data_dir"]
    if split == "eval_noise":
        return noisy_keys(SplitProtocol.load(d / "protocol_eval.json"), cfg)
    if split == "background":
        bg = json.loads((d / "protocol_background.json").read_text(encoding="utf-8"))
        keys = set(bg["full"])
        for lst in bg["crops"].values():
            keys.update(lst)
        return sorted(keys)
    return required_keys(SplitProtocol.load(d / f"protocol_{split}.json"), cfg)


def main_embeddings(args, cfg):
    for system in args.systems:
        emb = load_embedder(system, args.device)
        out_dir = cfg["cache_dir"] / system
        out_dir.mkdir(parents=True, exist_ok=True)
        for split in args.splits:
            out = out_dir / f"{split}.npz"
            keys = keys_for(split, cfg)
            if out.exists():
                old = np.load(out, allow_pickle=False)
                if set(old["keys"].tolist()) >= set(keys):
                    print(f"[skip] {system}/{split}: {len(keys)} segmenata već postoji")
                    continue
            src = "eval" if split == "eval_noise" else split
            manifest = pd.read_csv(cfg["data_dir"] / f"manifest_{src}.csv", dtype={"spk": str})
            store = AudioStore(manifest, cache_size=64)
            if split == "eval_noise":
                store = NoisyStore(store, BabbleMixer(load_bg_manifest(cfg)))
            vecs = []
            t0 = time.time()
            for a in tqdm(range(0, len(keys), args.block), desc=f"{system}/{split}"):
                block = keys[a:a + args.block]
                wavs = [store.get(k) for k in block]
                vecs.append(emb.embed_many(wavs))
            E = np.concatenate(vecs)
            np.savez(out, keys=np.array(keys), emb=E)
            print(f"[ok] {system}/{split}: {E.shape} u {time.time() - t0:.0f} s")



def _feats_for(manifest_csv: str, keys: list[str]):
    man = pd.read_csv(manifest_csv, dtype={"spk": str})
    store = AudioStore(man, cache_size=32)
    return [mfcc(store.get(k)) for k in keys]


def _score_block(manifest_csv: str, keys: list[str], ubm_state: dict, models: np.ndarray):
    ubm = GMMUBM.from_state(ubm_state)
    feats = _feats_for(manifest_csv, keys)
    return np.stack([ubm.score(models, f) for f in feats], axis=1)  # (S, n)


def main_gmm(args, cfg):
    g = cfg["gmm"]
    out_dir = cfg["cache_dir"] / "gmm"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = cfg["data_dir"]

    # 1) UBM na pozadinskim govornicima
    ubm_path = out_dir / "ubm.npz"
    if ubm_path.exists():
        ubm = GMMUBM.from_state(dict(np.load(ubm_path)))
        print("[skip] UBM već postoji")
    else:
        bg = json.loads((data / "protocol_background.json").read_text(encoding="utf-8"))
        keys = bg["full"]
        blocks = [keys[i::args.jobs] for i in range(args.jobs)]
        t0 = time.time()
        feats = Parallel(n_jobs=args.jobs)(
            delayed(_feats_for)(str(data / "manifest_background.csv"), b) for b in blocks)
        feats = [f for b in feats for f in b]
        print(f"MFCC pozadine: {sum(len(f) for f in feats)} okvira ({time.time() - t0:.0f} s)")
        t0 = time.time()
        ubm = GMMUBM(g["n_components"], g["relevance"], g["top_c"], cfg["seed"])
        ubm.fit_ubm(feats, max_frames=g["ubm_max_frames"])
        np.savez(ubm_path, **ubm.state_dict())
        print(f"UBM treniran: {ubm.n_iter_} iteracija, konvergirao={ubm.converged_} "
              f"({time.time() - t0:.0f} s)")

    # 2) upis i rezultati za dev i eval
    d_e = cfg["default_enroll_dur"]
    for split in ["dev", "eval"]:
        out = out_dir / f"{split}_scores.npz"
        if out.exists():
            print(f"[skip] {out.name}")
            continue
        proto = SplitProtocol.load(data / f"protocol_{split}.json")
        man_csv = str(data / f"manifest_{split}.csv")
        per = proto.enroll[f"{cfg['vad']}|{d_e}"]
        models = []
        for spk in proto.enrolled:
            fe = np.concatenate(_feats_for(man_csv, per[spk]))  # concat = udruživanje okvira
            models.append(ubm.enroll(fe))
        models = np.stack(models)
        result = {}
        conds = [(s, str(float(d))) for s in cfg["crop_seeds"] for d in cfg["test_durations"]]
        conds.append((cfg["crop_seeds"][0], "full"))
        for seed, dur in tqdm(conds, desc=f"gmm/{split}"):
            if dur == "full":
                keys = [full_key(u, cfg["vad"]) for u in proto.test_utts]
            else:
                keys = proto.crops[f"{cfg['vad']}|{seed}"][dur]
            blocks = np.array_split(np.arange(len(keys)), args.jobs)
            parts = Parallel(n_jobs=args.jobs)(
                delayed(_score_block)(man_csv, [keys[i] for i in b], ubm.state_dict(), models)
                for b in blocks if len(b))
            dname = dur if dur == "full" else str(float(dur))
            result[f"{seed}|{dname}"] = np.concatenate(parts, axis=1)
        np.savez(out, **result)
        print(f"[ok] {out}")



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--systems", nargs="+", default=["ecapa", "wavlm"], help="duboki sustavi za ekstrakciju ugradnji")
    ap.add_argument("--splits", nargs="+", default=["dev", "eval", "background"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--block", type=int, default=3000, help="broj segmenata po bloku (ugradnje)")
    ap.add_argument("--jobs", type=int, default=10, help="broj paralelnih procesa (GMM)")
    ap.add_argument("--skip-embeddings", action="store_true", help="preskoči ekstrakciju dubokih ugradnji")
    ap.add_argument("--skip-gmm", action="store_true", help="preskoči MFCC + GMM-UBM")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if not args.skip_embeddings:
        main_embeddings(args, cfg)
    if not args.skip_gmm:
        main_gmm(args, cfg)


if __name__ == "__main__":
    main()
