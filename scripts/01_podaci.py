"""Korak 1: preuzimanje LibriSpeech podataka + priprema (manifest, VAD, protokol, provjera curenja).

Spaja prethodne 00_download_data.py i 01_prepare_data.py u jedan korak cjevovoda.

  * train-clean-100 + dev-other + test-other -> "background" (UBM za GMM,
    kohorta za AS-norm, žamor)
  * dev-clean   -> razvojni skup (kalibracija, odabir praga)
  * test-clean  -> evaluacijski skup (konačni rezultati)

Protokol unutar dev/eval:
  * upisuju se samo govornici s >= 2 poglavlja (sesije snimanja);
  * upis: n iskaza iz JEDNE nasumično odabrane sesije;
  * test: iskazi iz OSTALIH sesija + svi iskazi neupisanih govornika (varalice).

Primjer:
    python scripts/01_podaci.py
    python scripts/01_podaci.py --skip-download --splits eval
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path
import json
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from tqdm import tqdm
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svshort.audio import SR, energy_vad, load_audio, silero_vad  # noqa: E402
from svshort.config import load_config  # noqa: E402
from svshort.protocol import SplitProtocol, seg_key, secs  # noqa: E402

MIRRORS = [
    "https://openslr.elda.org/resources/12/",   # EU mirror (najbrži iz HR)
    "https://www.openslr.org/resources/12/",
    "https://openslr.trmal.net/resources/12/",
]

SUBSETS = {
    "test-clean": "32fa31d27d2e1cad72775fee3f4849a9",
    "dev-clean": "42e2234ba48799c1f50f24a7926300a1",
    "test-other": "fb5a50374b501bb3bac4815ee91d3135",
    "dev-other": "c8d0bcc9cca99d4f8b62fcc847357931",
    "train-clean-100": "2a93770f6d5c6c964bc36631d331a522",
}


def md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str, dest: Path) -> None:
    """Preuzima arhivu; ako djelomična datoteka postoji, nastavlja (HTTP Range)."""
    for base in MIRRORS:
        url = f"{base}{name}.tar.gz"
        try:
            have = dest.stat().st_size if dest.exists() else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            print(f"[download] {url} (od bajta {have})", flush=True)
            with urllib.request.urlopen(req, timeout=60) as r:
                resumed = have and r.status == 206
                mode = "ab" if resumed else "wb"
                done = have if resumed else 0
                total = int(r.headers.get("Content-Length", 0)) + done
                with open(dest, mode) as f:
                    while True:
                        buf = r.read(1 << 20)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        if total and done % (50 << 20) < (1 << 20):
                            print(f"  {name}: {done / total:6.1%}", flush=True)
            return
        except Exception as exc:  # pragma: no cover - mrežne greške
            print(f"  neuspjeh ({exc}); pokušavam sljedeći mirror", flush=True)
    raise RuntimeError(f"Ne mogu preuzeti {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data", type=Path)
    ap.add_argument("--subsets", nargs="*", default=list(SUBSETS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for name in args.subsets:
        target_dir = args.out / "LibriSpeech" / name
        if target_dir.exists() and any(target_dir.iterdir()):
            print(f"[skip] {name} već postoji")
            continue
        archive = args.out / f"{name}.tar.gz"
        if not archive.exists() or md5(archive) != SUBSETS[name]:
            download(name, archive)
        checksum = md5(archive)
        if checksum != SUBSETS[name]:
            sys.exit(f"MD5 ne odgovara za {name}: {checksum}")
        print(f"[ok] MD5 {name} = {checksum}; raspakiravam...", flush=True)
        with tarfile.open(archive) as tar:
            tar.extractall(args.out, filter="data")
        archive.unlink()
    print("[done] Podaci su spremni u", args.out / "LibriSpeech")



def read_genders(root: Path) -> dict:
    g = {}
    for line in (root / "SPEAKERS.TXT").read_text(encoding="utf-8").splitlines():
        if line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 2:
            g[parts[0]] = parts[1]
    return g


def scan_subset(root: Path, subset: str, genders: dict) -> pd.DataFrame:
    rows = []
    for flac in sorted((root / subset).rglob("*.flac")):
        spk, chap, _ = flac.stem.split("-")
        rows.append(dict(utt=flac.stem, spk=spk, chapter=f"{spk}-{chap}", subset=subset,
                         path=str(flac), n_samples=sf.info(str(flac)).frames,
                         gender=genders.get(spk, "?")))
    return pd.DataFrame(rows)


def _energy(path: str):
    segs = energy_vad(load_audio(path))
    return json.dumps(segs), int(sum(e - s for s, e in segs))


def add_vad(df: pd.DataFrame, silero: bool) -> pd.DataFrame:
    res = Parallel(n_jobs=8)(delayed(_energy)(p) for p in tqdm(df.path, desc="energy VAD"))
    df["vad_energy"] = [r[0] for r in res]
    df["speech_energy"] = [r[1] for r in res]
    if silero:
        sv, sl = [], []
        for p in tqdm(df.path, desc="silero VAD"):
            segs = silero_vad(load_audio(p))
            sv.append(json.dumps(segs))
            sl.append(int(sum(e - s for s, e in segs)))
        df["vad_silero"], df["speech_silero"] = sv, sl
    return df


def centered_starts(length: int, durations: list[float], u: float) -> dict:
    """Ugniježđeni izrezi oko istog središta: kraći izrez je sadržan u duljem."""
    longest = secs(max(durations))
    half = longest // 2
    lo, hi = half, max(half, length - (longest - half))
    center = int(lo + u * (hi - lo))
    out = {}
    for d in durations:
        n = secs(d)
        start = int(np.clip(center - n // 2, 0, max(0, length - n)))
        out[d] = (start, n)
    return out


def build_protocol(df: pd.DataFrame, split: str, cfg: dict, with_vad_variants: bool) -> SplitProtocol:
    rng = np.random.default_rng(cfg["seed"] + (0 if split == "dev" else 1))
    vad = cfg["vad"]
    n_e = cfg["n_enroll_utts"]
    piece_max = secs(max(cfg["enroll_durations"]) / n_e)
    min_test = secs(cfg["min_test_speech"])

    chapters = df.groupby("spk")["chapter"].unique()
    enrolled, enroll_chapter, enroll_utts = [], {}, {}
    for spk in sorted(chapters.index):
        chs = sorted(chapters[spk])
        if len(chs) < 2:
            continue
        cands = [c for c in chs
                 if (df[(df.chapter == c)]["speech_energy"] >= piece_max).sum() >= n_e]
        if not cands:
            continue
        ch = cands[int(rng.integers(len(cands)))]
        pool = df[(df.chapter == ch) & (df.speech_energy >= piece_max)].utt.tolist()
        enrolled.append(spk)
        enroll_chapter[spk] = ch
        enroll_utts[spk] = sorted(rng.choice(pool, n_e, replace=False).tolist())

    used_enroll = {u for v in enroll_utts.values() for u in v}
    test_df = df[(~df.chapter.isin(enroll_chapter.values())) & (df.speech_energy >= min_test)]
    test_df = test_df.sort_values("utt")
    assert not used_enroll & set(test_df.utt), "curenje: upisni iskaz u testu"

    proto = SplitProtocol(split=split, enrolled=enrolled, test_utts=test_df.utt.tolist(),
                          test_spk=test_df.spk.tolist())
    vads = [vad] + (["none", "silero"] if with_vad_variants else [])
    lengths = {v: df.set_index("utt")[("n_samples" if v == "none" else f"speech_{v}")].to_dict()
               for v in vads}

    # --- upis -------------------------------------------------------------
    u_enr = {u: float(rng.random()) for u in sorted(used_enroll)}
    for v in vads:
        for d_e in cfg["enroll_durations"]:
            piece = secs(d_e / n_e)
            per_spk = {}
            for spk in enrolled:
                keys = []
                for u in enroll_utts[spk]:
                    L = lengths[v][u]
                    start = int(u_enr[u] * max(0, L - piece))
                    keys.append(seg_key(u, v, start, min(piece, L)))
                per_spk[spk] = keys
            proto.enroll[f"{v}|{d_e}"] = per_spk

    # --- testni izrezi (ugniježđeni, više sjemena) -------------------------
    durs = cfg["test_durations"]
    for seed in cfg["crop_seeds"]:
        r = np.random.default_rng(10_000 + seed)
        us = r.random(len(proto.test_utts))
        for v in vads if seed == cfg["crop_seeds"][0] else [vad]:
            table = {str(d): [] for d in durs}
            for u, uu in zip(proto.test_utts, us):
                starts = centered_starts(lengths[v][u], durs, float(uu))
                for d in durs:
                    s, n = starts[d]
                    table[str(d)].append(seg_key(u, v, s, n))
            proto.crops[f"{v}|{seed}"] = table

    lab = proto.labels()
    proto.meta = dict(
        enroll_chapter=enroll_chapter, enroll_utts=enroll_utts,
        n_speakers=int(df.spk.nunique()), n_enrolled=len(enrolled),
        n_impostor_only=int(df.spk.nunique() - len(enrolled)),
        n_test_utts=len(proto.test_utts), n_target=int(lab.sum()), n_nontarget=int((~lab).sum()),
        gender={s: g for s, g in df.groupby("spk").gender.first().items()},
    )
    return proto


def main_prepare(args):
    cfg = load_config(args.config)
    root = cfg["data_dir"] / "LibriSpeech"
    out = cfg["data_dir"]
    genders = read_genders(root)

    for split in args.splits:
        subsets = cfg["splits"][split]
        subsets = subsets if isinstance(subsets, list) else [subsets]
        print(f"=== {split}: {subsets}")
        df = pd.concat([scan_subset(root, s, genders) for s in subsets], ignore_index=True)
        if split == "background":
            rng = np.random.default_rng(cfg["seed"] + 7)
            long_enough = df[df.n_samples >= secs(cfg["min_test_speech"] + 2)]
            pick = []
            for spk, g in long_enough.groupby("spk"):
                k = min(cfg["background_utts_per_spk"], len(g))
                pick += rng.choice(g.utt.values, k, replace=False).tolist()
            df = df[df.utt.isin(pick)].reset_index(drop=True)
        df = add_vad(df, silero=(split == "eval"))
        df.to_csv(out / f"manifest_{split}.csv", index=False)
        print(f"  {len(df)} iskaza, {df.spk.nunique()} govornika, "
              f"{df.n_samples.sum() / SR / 3600:.2f} h, govor (VAD) "
              f"{df.speech_energy.sum() / SR / 3600:.2f} h")

        if split == "background":
            durs = cfg["test_durations"]
            r = np.random.default_rng(20_000)
            crops = {str(d): [] for d in durs}
            full = []
            for u, L in zip(df.utt, df.speech_energy):
                st = centered_starts(int(L), durs, float(r.random()))
                for d in durs:
                    crops[str(d)].append(seg_key(u, cfg["vad"], *st[d]))
                full.append(seg_key(u, cfg["vad"], 0, min(int(L), secs(20))))
            bg = dict(utts=df.utt.tolist(), spk=df.spk.tolist(), crops=crops, full=full)
            (out / "protocol_background.json").write_text(json.dumps(bg), encoding="utf-8")
        else:
            proto = build_protocol(df, split, cfg, with_vad_variants=(split == "eval"))
            proto.save(out / f"protocol_{split}.json")
            m = proto.meta
            print(f"  upisano {m['n_enrolled']} govornika, {m['n_impostor_only']} samo varalice, "
                  f"{m['n_test_utts']} testnih iskaza, {m['n_target']} ciljnih / "
                  f"{m['n_nontarget']} neciljnih pokušaja")

    # --- provjera curenja podataka --------------------------------------------
    manifests = {s: pd.read_csv(out / f"manifest_{s}.csv", dtype={"spk": str})
                 for s in ["background", "dev", "eval"] if (out / f"manifest_{s}.csv").exists()}
    report = {}
    names = list(manifests)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = set(manifests[a].spk) & set(manifests[b].spk)
            report[f"speakers_{a}_x_{b}"] = len(inter)
            assert not inter, f"curenje govornika između {a} i {b}: {inter}"
    for s in ("dev", "eval"):
        p = out / f"protocol_{s}.json"
        if p.exists():
            pr = SplitProtocol.load(p)
            enr_ch = pr.meta["enroll_chapter"]
            bad = [u for u, spk in zip(pr.test_utts, pr.test_spk)
                   if spk in enr_ch and u.rsplit("-", 1)[0] == enr_ch[spk]]
            report[f"{s}_test_utts_from_enroll_session"] = len(bad)
            assert not bad
    report["status"] = "OK - nema preklapanja govornika ni sesija"
    (cfg["results_dir"]).mkdir(exist_ok=True, parents=True)
    (cfg["results_dir"] / "leakage_check.json").write_text(json.dumps(report, indent=1))
    print("Provjera curenja:", report)



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data", type=Path, help="mapa za preuzete podatke")
    ap.add_argument("--subsets", nargs="*", default=list(SUBSETS), help="LibriSpeech podskupovi za preuzimanje")
    ap.add_argument("--splits", nargs="+", default=["dev", "eval", "background"],
                    help="koje uloge pripremiti (protokol, VAD)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-download", action="store_true", help="preskoči preuzimanje (podaci već postoje)")
    args = ap.parse_args()
    if not args.skip_download:
        main_download(args)
    main_prepare(args)


if __name__ == "__main__":
    main()
