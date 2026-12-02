"""Korak 4: grafovi, tablice i ključne brojke iz rezultata (za dokumentaciju i prezentaciju).

Spaja prethodne 05_make_figures.py, 06_make_tables.py i 07_key_numbers.py u jedan korak cjevovoda.

Primjer:
    python scripts/04_izvjestaj.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svshort.config import load_config  # noqa: E402
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svshort import metrics as M  # noqa: E402
from svshort.config import load_config  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SYS = {  # entitet -> (oznaka, boja, marker) - fiksno u svim grafovima
    "ecapa": ("ECAPA-TDNN", SLOTS[0], "o"),
    "wavlm": ("WavLM-SV", SLOTS[1], "s"),
    "xvector": ("x-vector", SLOTS[2], "^"),
    "gmm": ("MFCC GMM-UBM", SLOTS[3], "D"),
}
ORDER = ["ecapa", "wavlm", "xvector", "gmm"]
DUR_NUM = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]
FULL_X = 14.0  # položaj točke "cijeli iskaz" na log osi


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.markersize": 6.5, "axes.axisbelow": True,
    })


def dur_x(d):
    return FULL_X if str(d) == "full" else float(d)


def dur_axis(ax, full_label="cijeli\niskaz"):
    ax.set_xscale("log")
    ticks = DUR_NUM + [FULL_X]
    ax.set_xticks(ticks, [f"{d:g}" for d in DUR_NUM] + [full_label])
    ax.minorticks_off()
    ax.set_xlim(0.42, FULL_X * 1.25)
    ax.axvspan(9.5, FULL_X * 1.25, color="#f0efec", zorder=0, lw=0)
    ax.set_xlabel("trajanje testnog uzorka - neto govor (s)")


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=8.5, color=INK, fontweight="bold")


def save(fig, out: Path, name: str):
    fig.tight_layout()
    fig.savefig(out / name, dpi=200)
    plt.close(fig)
    print("  ", name)


# ---------------------------------------------------------------------------
def fig_e1(res, out, metric="eer", fname="fig_e1_eer_vs_duration.png", ylabel="EER (%)"):
    df = pd.read_csv(res / "e1_duration.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for s in ORDER:
        d = df[df.system == s]
        if d.empty:
            continue
        lab, col, mk = SYS[s]
        g = d.groupby("dur", sort=False)[metric].mean()
        xs = [dur_x(k) for k in g.index]
        order = np.argsort(xs)
        xs = np.array(xs)[order]
        ys = g.values[order] * (100 if metric == "eer" else 1)
        ax.plot(xs, ys, marker=mk, color=col, label=lab, markeredgecolor=SURFACE, markeredgewidth=1)
        if metric == "eer" and "eer_lo" in d:
            ci = d.dropna(subset=["eer_lo"]).copy()
            ci["x"] = ci.dur.map(dur_x)
            ci = ci.sort_values("x")
            ax.fill_between(ci.x, np.maximum(ci.eer_lo * 100, 0.01), ci.eer_hi * 100, color=col,
                            alpha=0.12, lw=0)
    dur_axis(ax)
    ax.set_yscale("log")
    if metric == "eer":
        # rezolucija mjerenja: jedna ciljna pogreška od N_tar pokušaja
        n_tar = int(df.n_tar.iloc[0])
        floor = 100.0 / n_tar
        ax.set_ylim(0.01, 40)
        ax.axhspan(0.01, floor, color="#e4e3df", alpha=0.6, lw=0, zorder=0)
        ax.annotate(f"ispod rezolucije mjerenja (< 1 ciljna pogreška od {n_tar})", (0.47, floor * 0.75),
                    fontsize=8.5, color=INK2, va="top")
    else:
        ax.set_ylim(top=1.05)
    ax.set_ylabel(ylabel + " - log skala")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(loc="lower left" if metric == "eer" else "lower left", fontsize=9, ncol=2)
    ax.set_title("Pogreška verifikacije u ovisnosti o trajanju testnog uzorka" if metric == "eer"
                 else "minDCF (P_target = 0,01) u ovisnosti o trajanju testnog uzorka")
    save(fig, out, fname)


def fig_det(res, out, cfg):
    p = res / "scores_ecapa_eval.npz"
    if not p.exists():
        return
    z = np.load(p)
    L = z["labels"]
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    keys = ["0.5", "1.0", "1.5", "2.0", "3.0"]
    shades = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
    for i, k in enumerate(keys):
        S = z[k]
        _, _, x, y = M.det_curve(S[L], S[~L])
        ax.plot(x, y, color=shades[i], lw=2.0, label=f"{float(k):g} s")
    ticks = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
    tv = norm.ppf(ticks)
    ax.set_xticks(tv, [f"{t * 100:g}" for t in ticks])
    ax.set_yticks(tv, [f"{t * 100:g}" for t in ticks])
    ax.set_xlim(norm.ppf(0.0007), norm.ppf(0.5))
    ax.set_ylim(norm.ppf(0.0007), norm.ppf(0.5))
    ax.plot([-5, 5], [-5, 5], color=GRID, lw=1, ls="--")
    ax.set_xlabel("vjerojatnost lažnog prihvaćanja FAR (%)")
    ax.set_ylabel("vjerojatnost lažnog odbijanja FRR (%)")
    ax.set_title("DET krivulje - ECAPA-TDNN po trajanju testa")
    ax.annotate("≥ 5 s: krivulje su ispod donjeg ruba\n(gotovo bez pogrešaka)",
                (norm.ppf(0.02), norm.ppf(0.0012)), fontsize=8, color=INK2)
    ax.legend(title="trajanje", fontsize=8.5, title_fontsize=9, loc="upper right")
    save(fig, out, "fig_det_ecapa.png")


def fig_e2(res, out):
    p = res / "e2_enroll_test_grid.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    systems = [s for s in ORDER if s in df.system.unique()]
    fig, axes = plt.subplots(1, len(systems), figsize=(4.0 * len(systems), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    for ax, s in zip(axes, systems):
        d = df[df.system == s].copy()
        cols = [str(x) for x in DUR_NUM] + ["full"]
        piv = d.pivot(index="enroll_dur", columns="dur", values="eer")[cols] * 100
        im = ax.imshow(np.log10(np.clip(piv.values, 0.05, None)), cmap=cmap, aspect="auto", vmin=np.log10(0.3),
                       vmax=np.log10(40))
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 6 else INK)
        ax.set_xticks(range(len(cols)), [f"{x:g}" for x in DUR_NUM] + ["cij."])
        ax.set_yticks(range(piv.shape[0]), [f"{v:g} s" for v in piv.index])
        ax.set_title(SYS[s][0])
        ax.set_xlabel("trajanje testa (s)")
        ax.grid(False)
    axes[0].set_ylabel("ukupno trajanje upisa")
    fig.suptitle("EER (%) - mreža trajanje upisa × trajanje testa", fontweight="bold", color=INK)
    save(fig, out, "fig_e2_grid.png")


def fig_e3a(res, out):
    p = res / "e3a_enroll_aggregation.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    d = df[(df.system == "ecapa")]
    meth = ["concat", "emb_mean", "score_mean", "score_max"]
    names = {"concat": "spajanje signala", "emb_mean": "prosjek ugradnji",
             "score_mean": "prosjek rezultata", "score_max": "maksimum rezultata"}
    tests = ["1.0", "3.0", "full"]
    fig, axes = plt.subplots(1, len(tests), figsize=(11, 3.6), sharey=False)
    for ax, t in zip(axes, tests):
        x = np.arange(len(sorted(d.enroll_dur.unique())))
        w = 0.2
        for i, m in enumerate(meth):
            dd = d[(d.method == m) & (d.dur == t)].sort_values("enroll_dur")
            ax.bar(x + (i - 1.5) * w, dd.eer * 100, w * 0.9, color=SLOTS[i], label=names[m])
        ax.set_xticks(x, [f"{v:g} s" for v in sorted(d.enroll_dur.unique())])
        ax.set_xlabel("trajanje upisa (3 iskaza)")
        ax.set_title(f"test {'cijeli iskaz' if t == 'full' else f'{float(t):g} s'}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("EER (%)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Agregacija upisnih segmenata (ECAPA-TDNN)", fontweight="bold", color=INK)
    save(fig, out, "fig_e3a_enroll_agg.png")


def fig_e3b(res, out):
    p = res / "e3b_test_aggregation.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    totals = sorted(df.total.unique())
    fig, axes = plt.subplots(1, len(totals), figsize=(11, 3.6))
    meth = ["contiguous", "emb_mean", "score_mean", "score_max"]
    names = {"contiguous": "cjeloviti uzorak", "emb_mean": "komadi + prosjek ugradnji",
             "score_mean": "komadi + prosjek rezultata", "score_max": "komadi + maksimum"}
    d0 = df[df.system == "ecapa"]
    for ax, T in zip(axes, totals):
        d = d0[d0.total == T]
        base = d[d.method == "contiguous"].eer.values[0] * 100
        ax.axhline(base, color=SLOTS[0], lw=1.5, ls="--", label=names["contiguous"])
        chunks = sorted(d[d.method != "contiguous"].chunk.unique())
        x = np.arange(len(chunks))
        for i, m in enumerate(meth[1:]):
            dd = d[d.method == m].sort_values("chunk")
            ax.bar(x + (i - 1) * 0.26, dd.eer * 100, 0.24, color=SLOTS[i + 1], label=names[m])
        ax.set_xticks(x, [f"{int(round(T / c))}×{c:g} s" for c in chunks])
        ax.set_title(f"ukupno {T:g} s govora")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("EER (%)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Agregacija testnih segmenata (ECAPA-TDNN, upis 24 s)", fontweight="bold", color=INK)
    save(fig, out, "fig_e3b_test_agg.png")


def fig_e4(res, out):
    p = res / "e4_normalization.csv"
    if p.exists():
        df = pd.read_csv(p)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
        names = {"raw": "kosinus", "asnorm_full": "AS-norm (kohorta cijeli iskazi)",
                 "asnorm_matched": "AS-norm (kohorta usklađena po trajanju)"}
        for ax, metric, yl in [(axes[0], "eer", "EER (%)"), (axes[1], "min_dcf_01", "minDCF (P=0.01)")]:
            for i, v in enumerate(["raw", "asnorm_full", "asnorm_matched"]):
                d = df[(df.system == "ecapa") & (df.norm == v)]
                g = d.groupby("dur", sort=False)[metric].mean()
                xs = np.array([dur_x(k) for k in g.index])
                o = np.argsort(xs)
                ys = g.values[o] * (100 if metric == "eer" else 1)
                ax.plot(xs[o], ys, marker="osD"[i], color=SLOTS[i], label=names[v])
            dur_axis(ax)
            ax.set_ylabel(yl)
            if metric == "eer":
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axes[0].legend(fontsize=8)
        fig.suptitle("Normalizacija rezultata (ECAPA-TDNN)", fontweight="bold", color=INK)
        save(fig, out, "fig_e4_asnorm.png")
    p = res / "e4_calibration.csv"
    if p.exists():
        df = pd.read_csv(p)
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
        names = {"global": "globalna", "qmf": "QMF (ovisna o trajanju)",
                 "oracle_per_dur": "zasebna po trajanju (granica)"}
        panels = [(axes[0], "ecapa", "asnorm_matched", "cllr", "min_cllr", "Cllr (bit)",
                   "ECAPA-TDNN (AS-norm): Cllr"),
                  (axes[1], "wavlm", "asnorm_matched", "cllr", "min_cllr", "Cllr (bit)",
                   "WavLM-SV (AS-norm): Cllr"),
                  (axes[2], "ecapa", "asnorm_matched", "act_dcf_01", "min_dcf_01", "actDCF (P_target = 0,01)",
                   "ECAPA-TDNN (AS-norm): actDCF")]
        for ax, sy, nm, met, ideal, yl, title in panels:
            d0 = df[(df.system == sy) & (df.norm == nm)]
            for i, c in enumerate(["global", "qmf", "oracle_per_dur"]):
                g = d0[d0.calib == c].groupby("dur", sort=False)[[met, ideal]].mean()
                xs = np.array([dur_x(k) for k in g.index])
                o = np.argsort(xs)
                ax.plot(xs[o], g[met].values[o], marker="osD"[i], color=SLOTS[i], label=names[c])
                if i == 0:
                    ax.plot(xs[o], g[ideal].values[o], color=INK2, ls=":", lw=1.6,
                            label="idealno (" + ("minCllr" if met == "cllr" else "minDCF") + ")")
            if met == "cllr":
                ax.axhline(1.0, color="#e34948", lw=1, ls="--")
                if sy == "wavlm":
                    ax.annotate("neinformativan sustav (Cllr = 1)", (0.47, 1.03), fontsize=8, color=INK2)
            dur_axis(ax, "cijeli")
            ax.set_ylabel(yl)
            ax.set_title(title, fontsize=10.5)
        axes[0].set_ylim(0, 0.45)
        axes[1].legend(fontsize=8, loc="upper right")
        fig.suptitle("Kalibracija: trening na razvojnom skupu, vrednovanje na evaluacijskom skupu",
                     fontweight="bold", color=INK)
        save(fig, out, "fig_e4_calibration.png")


def fig_e5(res, out):
    p = res / "e5_vad.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    names = {"none": "bez VAD-a (tišina ostaje)", "energy": "energetski VAD", "silero": "Silero VAD (neuronski)"}
    for i, v in enumerate(["none", "energy", "silero"]):
        d = df[(df.system == "ecapa") & (df.vad == v)].copy()
        d["x"] = d.dur.astype(float)
        d = d.sort_values("x")
        ax.plot(d.x, d.eer * 100, marker="osD"[i], color=SLOTS[i], label=names[v])
    ax.set_xscale("log")
    ax.set_xticks(DUR_NUM, [f"{x:g}" for x in DUR_NUM])
    ax.minorticks_off()
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("trajanje testnog uzorka (s)")
    ax.set_ylabel("EER (%) - log skala")
    ax.set_title("Utjecaj segmentiranja govora (ECAPA-TDNN)")
    ax.legend(fontsize=8.5)
    save(fig, out, "fig_e5_vad.png")


def fig_e7(res, out):
    p = res / "e7_noise.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    systems = [s for s in ["ecapa", "wavlm", "xvector"] if s in df.system.unique()]
    fig, axes = plt.subplots(1, len(systems), figsize=(4.0 * len(systems), 3.7), sharey=True)
    axes = np.atleast_1d(axes)
    conds = ["clean", "20", "10", "5", "0"]
    shades = ["#0d366b", "#256abf", "#5598e7", "#9ec5f4", "#e34948"]
    names = {"clean": "čisto", "20": "20 dB", "10": "10 dB", "5": "5 dB", "0": "0 dB"}
    for ax, s in zip(axes, systems):
        for i, c in enumerate(conds):
            d = df[(df.system == s) & (df.snr.astype(str) == c)].copy()
            d["x"] = d.dur.astype(float)
            d = d.sort_values("x")
            ax.plot(d.x, d.eer * 100, marker="o", color=shades[i], label=names[c], markersize=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.5, 1, 2, 3, 5, 8], ["0.5", "1", "2", "3", "5", "8"])
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("trajanje testa (s)")
        ax.set_title(SYS[s][0])
    axes[0].set_ylabel("EER (%) - log skala")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, title="SNR žamora", fontsize=8.5, title_fontsize=9, loc="center right",
               frameon=False)
    fig.subplots_adjust(right=0.9)
    fig.suptitle("Robusnost na žamor u testnom uzorku (upis čist, 24 s)", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    fig.savefig(out / "fig_e7_noise.png", dpi=200)
    plt.close(fig)
    print("   fig_e7_noise.png")


def fig_e6(res, out):
    p = res / "e6_latency.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for ax, dev in zip(axes, ["cpu", "cuda"]):
        for s in ORDER:
            d = df[(df.system == s) & (df.device == dev)].sort_values("dur")
            if d.empty:
                continue
            lab, col, mk = SYS[s]
            ax.plot(d.dur, d.median_ms, marker=mk, color=col, label=lab)
            ax.fill_between(d.dur, d.median_ms, d.p90_ms, color=col, alpha=0.12, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(DUR_NUM, [f"{x:g}" for x in DUR_NUM])
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("trajanje testnog uzorka (s)")
        ax.set_title("CPU" if dev == "cpu" else "GPU (RTX 3050 Laptop)")
    axes[0].set_ylabel("vrijeme provjere - medijan (ms)")
    axes[0].legend(fontsize=8.5)
    fig.suptitle("Vrijeme odziva jedne provjere (VAD + ugradnja + usporedba); pojas = medijan–p90",
                 fontweight="bold", color=INK)
    save(fig, out, "fig_e6_latency.png")


def fig_scores(res, out):
    p = res / "score_dist_ecapa.json"
    if not p.exists():
        return
    dist = json.loads(p.read_text())
    keys = ["0.5", "1.0", "2.0", "5.0", "full"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    pos = np.arange(len(keys))
    for i, k in enumerate(keys):
        for j, (kind, col) in enumerate([("non", SLOTS[1]), ("tar", SLOTS[0])]):
            v = np.array(dist[k][kind])
            if v.size > 4000:
                v = np.random.default_rng(0).choice(v, 4000, replace=False)
            parts = ax.violinplot([v], positions=[i + (j - 0.5) * 0.36], widths=0.34,
                                  showextrema=False, showmedians=True)
            for b in parts["bodies"]:
                b.set_facecolor(col)
                b.set_alpha(0.55)
                b.set_edgecolor(col)
            parts["cmedians"].set_color(INK)
    ax.set_xticks(pos, [("cijeli" if k == "full" else f"{float(k):g} s") for k in keys])
    ax.set_ylabel("kosinusni rezultat")
    ax.set_xlabel("trajanje testnog uzorka")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SLOTS[0], alpha=0.55, label="ciljni (isti govornik)"),
                       Patch(color=SLOTS[1], alpha=0.55, label="neciljni (varalica)")], fontsize=8.5,
              loc="upper left")
    ax.set_title("Razdiobe rezultata se preklapaju sve više kako se uzorak skraćuje (ECAPA)")
    save(fig, out, "fig_score_distributions.png")


def fig_gender(res, out):
    p = res / "ea_gender_duration.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df["x"] = df.dur.map(dur_x)
    df = df.sort_values("x")
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for i, (c, lab) in enumerate([("eer_cross_gender", "varalice suprotnog spola"),
                                  ("eer_all", "sve varalice"),
                                  ("eer_same_gender", "varalice istog spola")]):
        y = (df[c] * 100).where(df[c] > 0)
        ax.plot(df.x, y, marker="osD"[i], color=SLOTS[i], label=lab)
    dur_axis(ax)
    ax.set_yscale("log")
    ax.set_ylim(0.005, 15)
    ax.axhspan(0.005, 100 / 260, color="#e4e3df", alpha=0.6, lw=0, zorder=0)
    ax.annotate("ispod rezolucije mjerenja", (0.47, 0.3), fontsize=8, color=INK2, va="top")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("EER (%)")
    ax.set_title("Varalice istog spola su glavni izvor lažnih prihvaćanja (ECAPA)")
    ax.legend(fontsize=8.5)
    save(fig, out, "fig_gender.png")


def fig_speakers(res, out):
    p = res / "ea_per_speaker.csv"
    if not p.exists():
        return
    df = pd.read_csv(p, dtype={"spk": str, "dur": str})
    a = df[df.dur == "0.5"].set_index("spk")
    b = df[df.dur == "1.0"].set_index("spk")
    order = a.frr.sort_values(ascending=False)
    order = order[(order > 0) | (b.frr.reindex(order.index) > 0)].index
    n_all = len(a)
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    x = np.arange(len(order))
    ax.bar(x - 0.2, a.loc[order].frr * 100, 0.38, color=SLOTS[1], label="test 0,5 s")
    ax.bar(x + 0.2, b.loc[order].frr * 100, 0.38, color=SLOTS[0], label="test 1 s")
    ax.set_xticks(x, [f"{s}\n{a.at[s, 'gender']}" for s in order], fontsize=8)
    ax.set_ylabel("FRR (%) uz globalni EER prag")
    ax.set_xlabel(f"upisani govornici s barem jednim lažnim odbijanjem ({len(order)} od {n_all}); "
                  "oznaka i spol")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8.5)
    ax.set_title("Lažna odbijanja koncentrirana su na mali broj govornika (ECAPA)")
    save(fig, out, "fig_per_speaker.png")


def fig_failures(res, out, cfg):
    p = res / "ea_worst_cases.csv"
    if not p.exists():
        return
    import librosa
    from svshort.protocol import AudioStore
    df = pd.read_csv(p, dtype={"model": str, "test_spk": str})
    man = pd.read_csv(cfg["data_dir"] / "manifest_eval.csv", dtype={"spk": str})
    store = AudioStore(man)
    cases = [df[(df.kind == "fr") & (df.dur == 1.0)].iloc[0], df[(df.kind == "fa") & (df.dur == 1.0)].iloc[0],
             df[(df.kind == "fr") & (df.dur == 1.0)].iloc[1], df[(df.kind == "fa") & (df.dur == 1.0)].iloc[1]]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, c in zip(axes, cases):
        wav = store.get(c.test_key)
        S = librosa.amplitude_to_db(np.abs(librosa.stft(wav, n_fft=512, hop_length=80)), ref=np.max)
        ax.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=-70, vmax=0,
                  extent=[0, wav.size / 16000, 0, 8])
        kind = "lažno odbijanje" if c.kind == "fr" else "lažno prihvaćanje"
        extra = "" if c.kind == "fr" else f"\nmodel {c.model} ({c.model_gender}) ← {c.test_spk} ({c.test_gender})"
        ax.set_title(f"{kind}: s={c.score:.2f} (prag {c.threshold:.2f}){extra}", fontsize=8.5,
                     fontweight="normal")
        ax.set_xlabel("vrijeme (s)")
        ax.grid(False)
    axes[0].set_ylabel("frekvencija (kHz)")
    fig.suptitle("Tipični slučajevi neuspjeha pri testu od 1 s (ECAPA-TDNN)", fontweight="bold", color=INK)
    save(fig, out, "fig_failure_cases.png")


def fig_dataset(cfg, out):
    man = pd.concat([pd.read_csv(cfg["data_dir"] / f"manifest_{s}.csv").assign(split=s)
                     for s in ["dev", "eval"]])
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    bins = np.arange(0, 36, 1)
    for i, s in enumerate(["dev", "eval"]):
        ax.hist(man[man.split == s].speech_energy / 16000, bins=bins, color=SLOTS[i], histtype="step",
                label={"dev": "dev-clean (razvojni)", "eval": "test-clean (evaluacijski)"}[s],
                linewidth=2.0)
    ax.axvline(cfg["min_test_speech"], color=INK, ls="--", lw=1.3)
    ax.annotate(f"prag za testne iskaze: {cfg['min_test_speech']:g} s govora",
                (cfg["min_test_speech"], ax.get_ylim()[1] * 0.9), xytext=(6, 0),
                textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xlabel("neto trajanje govora u iskazu nakon VAD-a (s)")
    ax.set_ylabel("broj iskaza")
    ax.legend(fontsize=8.5, loc="center right")
    ax.set_title("Razdioba trajanja iskaza u LibriSpeech skupovima")
    save(fig, out, "fig_dataset_durations.png")


def fig_pipeline(out):
    fig, ax = plt.subplots(figsize=(12, 2.3))
    labels = ["Zvučni\nzapis", "VAD\n(segmentiranje)", "Izrez\nd sekundi", "Komadi +\nagregacija",
              "Ugradnja\nECAPA / WavLM /\nx-vector | GMM", "Usporedba s\npredloškom\n(kosinus)",
              "AS-norm +\nkalibracija\n(QMF → LLR)", "Odluka\nprihvati /\nodbij"]
    w, gap = 1.2, 0.36
    total = len(labels) * w + (len(labels) - 1) * gap
    ax.set_xlim(-0.1, total + 0.1)
    ax.set_ylim(0.05, 2.25)
    ax.axis("off")
    for i, t in enumerate(labels):
        x = i * (w + gap)
        col = SLOTS[0] if i in (1, 2, 3) else ("#184f95" if i in (4, 5, 6) else INK2)
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, 0.62), w, 1.08, boxstyle="round,pad=0.03",
                                                       fc=SURFACE, ec=col, lw=1.8))
        ax.text(x + w / 2, 1.16, t, ha="center", va="center", fontsize=8.8, color=INK)
        if i < len(labels) - 1:
            ax.annotate("", (x + w + gap - 0.03, 1.16), (x + w + 0.05, 1.16),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4, mutation_scale=12))
    ax.text(1 * (w + gap), 0.28, "podesivo: trajanje uzorka, VAD, duljina komada, način agregacije",
            fontsize=8.8, color=INK2)
    ax.text(4 * (w + gap), 2.0, "upis: isti put; predložak = prosjek ugradnji n iskaza (sprema se samo vektor)",
            fontsize=8.8, color=INK2)
    save(fig, out, "fig_pipeline.png")


def main_figures():
    cfg = load_config()
    res, out = cfg["results_dir"], cfg["figures_dir"]
    out.mkdir(parents=True, exist_ok=True)
    style()
    fig_pipeline(out)
    if (cfg["data_dir"] / "manifest_eval.csv").exists():
        fig_dataset(cfg, out)
    if (res / "e1_duration.csv").exists():
        fig_e1(res, out)
        fig_e1(res, out, "min_dcf_01", "fig_e1_mindcf_vs_duration.png", "minDCF (P_target = 0.01)")
    fig_det(res, out, cfg)
    fig_e2(res, out)
    fig_e3a(res, out)
    fig_e3b(res, out)
    fig_e4(res, out)
    fig_e5(res, out)
    fig_e6(res, out)
    fig_e7(res, out)
    fig_scores(res, out)
    fig_gender(res, out)
    fig_speakers(res, out)
    fig_failures(res, out, cfg)



TAB_NAMES = {"ecapa": "ECAPA-TDNN", "wavlm": "WavLM-SV", "xvector": "x-vector", "gmm": "MFCC GMM-UBM"}
TAB_ORDER = ["gmm", "xvector", "ecapa", "wavlm"]
TAB_DURS = ["0.5", "1.0", "1.5", "2.0", "3.0", "5.0", "8.0", "full"]


def dlabel(d):
    return "cijeli" if d == "full" else f"{float(d):g} s".replace(".", ",")


def pct(x, nd=2):
    return f"{100 * x:.{nd}f}".replace(".", ",")


def num(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write(out: Path, name: str, label: str, caption: str, table: str, note: str = ""):
    text = f"Tablica: {{#tab:{label}}} {caption}\n\n{table}\n"
    if note:
        text += f"\n*{note}*\n"
    (out / f"{name}.md").write_text(text, encoding="utf-8")
    print("  ", name)


def main_tables():
    cfg = load_config()
    res = cfg["results_dir"]
    out = res / "tables"
    out.mkdir(parents=True, exist_ok=True)

    # --- skup podataka --------------------------------------------------------
    p = res / "dataset_stats.csv"
    if p.exists():
        d = pd.read_csv(p)
        role = {"background": "trening (pozadinski)", "dev": "validacijski (razvojni)",
                "eval": "testni (evaluacijski)"}
        rows = []
        for _, r in d.iterrows():
            rows.append([role[r.split], r.subsets.replace(",", ", "), f"{r.speakers} ({r.female} Ž)",
                         r.sessions, r.utterances, num(r.hours_speech, 2),
                         "–" if pd.isna(r.get("enrolled")) else int(r.enrolled),
                         "–" if pd.isna(r.get("test_utts")) else int(r.test_utts),
                         "–" if pd.isna(r.get("target_trials")) else
                         f"{int(r.target_trials)} / {int(r.nontarget_trials)}"])
        write(out, "dataset", "dataset", "Razdioba podataka (disjunktni govornici između uloga)",
              md_table(["uloga", "podskupovi", "govornika", "sesija", "iskaza", "sati govora",
                        "upisanih", "testnih iskaza", "pokušaja cilj. / necilj."], rows),
              "Pozadinski skup sadrži 4 nasumično odabrana iskaza po govorniku. Broj pokušaja vrijedi po "
              "jednom uvjetu (trajanje × sjeme).")

    # --- E0 -----------------------------------------------------------------
    p = res / "e0_dev_backend.csv"
    if p.exists():
        d = pd.read_csv(p)
        s = d.groupby(["system", "centered"])[["eer", "min_dcf_01"]].mean().reset_index()
        rows = []
        for sy in [x for x in TAB_ORDER if x in s.system.unique()]:
            a = s[(s.system == sy) & (~s.centered)].iloc[0]
            b = s[(s.system == sy) & (s.centered)].iloc[0]
            rows.append([TAB_NAMES[sy], pct(a.eer), pct(b.eer), num(a.min_dcf_01), num(b.min_dcf_01),
                         "da" if b.eer < a.eer else "ne"])
        write(out, "e0", "e0", "Odabir centriranja ugradnji na razvojnom skupu (prosjek preko 8 trajanja)",
              md_table(["sustav", "EER bez (%)", "EER s centr. (%)", "minDCF bez", "minDCF s centr.",
                        "odabrano centriranje"], rows))

    # --- E1 -----------------------------------------------------------------
    p = res / "e1_duration.csv"
    if p.exists():
        d = pd.read_csv(p)
        rows, rows2 = [], []
        for sy in [x for x in TAB_ORDER if x in d.system.unique()]:
            r, r2 = [TAB_NAMES[sy]], [TAB_NAMES[sy]]
            for du in TAB_DURS:
                x = d[(d.system == sy) & (d.dur == du)]
                m = x.eer.mean()
                sd = x.eer.std() if len(x) > 1 else None
                ci = x.dropna(subset=["eer_lo"]).iloc[0]
                cell = pct(m) + (f" ± {pct(sd)}" if sd is not None else "")
                cell += f"<br>[{pct(ci.eer_lo, 1)}–{pct(ci.eer_hi, 1)}]"
                r.append(cell)
                r2.append(num(x.min_dcf_01.mean()))
            rows.append(r)
            rows2.append(r2)
        hdr = ["sustav"] + [dlabel(x) for x in TAB_DURS]
        write(out, "e1_eer", "e1eer", "EER (%) po sustavu i trajanju testnog uzorka (upis 24 s)",
              md_table(hdr, rows),
              "Srednja vrijednost ± standardna devijacija preko 3 sjemena položaja izreza; u uglatim "
              "zagradama 95 % bootstrap interval pouzdanosti po govornicima (sjeme 0). Uvjet „cijeli” "
              "ne ovisi o sjemenu.")
        write(out, "e1_dcf", "e1dcf", "minDCF (P_target = 0,01) po sustavu i trajanju testnog uzorka",
              md_table(hdr, rows2), "Srednja vrijednost preko 3 sjemena.")
        # relativni pad
        rows = []
        for sy in [x for x in TAB_ORDER if x in d.system.unique()]:
            g = d[d.system == sy].groupby("dur").eer.mean()
            floor = 1.0 / d[d.system == sy].n_tar.iloc[0]   # rezolucija: jedna ciljna pogreška

            def ratio(a, b):
                return "n/p" if b < floor else f"{a / b:.1f}×".replace(".", ",")
            rows.append([TAB_NAMES[sy], pct(g["full"]), pct(g["8.0"]), pct(g["1.0"]), pct(g["0.5"]),
                         ratio(g["1.0"], g["8.0"]), ratio(g["0.5"], g["8.0"])])
        write(out, "e1_ratio", "e1ratio", "Relativni porast EER-a pri skraćivanju uzorka",
              md_table(["sustav", "EER cijeli", "EER 8 s", "EER 1 s", "EER 0,5 s", "1 s / 8 s",
                        "0,5 s / 8 s"], rows),
              "Oznaka n/p: omjer nije procjenjiv jer je EER pri 8 s ispod rezolucije mjerenja "
              "(manje od jedne ciljne pogreške od 260).")

    # --- E2 -----------------------------------------------------------------
    p = res / "e2_enroll_test_grid.csv"
    if p.exists():
        d = pd.read_csv(p)
        for sy in ["ecapa"]:
            x = d[d.system == sy]
            rows = []
            for de in sorted(x.enroll_dur.unique()):
                rows.append([f"{de:g} s"] + [pct(x[(x.enroll_dur == de) & (x.dur == du)].eer.iloc[0])
                                             for du in TAB_DURS])
            write(out, f"e2_{sy}", f"e2{sy}", f"EER (%) za kombinacije trajanja upisa i testa ({TAB_NAMES[sy]})",
                  md_table(["upis \\ test"] + [dlabel(x) for x in TAB_DURS], rows), "Sjeme 0.")

    # --- E3a ----------------------------------------------------------------
    p = res / "e3a_enroll_aggregation.csv"
    if p.exists():
        d = pd.read_csv(p)
        mn = {"concat": "spajanje signala", "emb_mean": "prosjek ugradnji",
              "score_mean": "prosjek rezultata", "score_max": "maksimum rezultata"}
        rows = []
        for sy in [x for x in TAB_ORDER if x in d.system.unique()]:
            for m in mn:
                r = [TAB_NAMES[sy], mn[m]]
                for de, du in [(6.0, "1.0"), (6.0, "full"), (24.0, "1.0"), (24.0, "full")]:
                    r.append(pct(d[(d.system == sy) & (d.method == m) & (d.enroll_dur == de) &
                                   (d.dur == du)].eer.iloc[0]))
                rows.append(r)
        write(out, "e3a", "e3a", "Agregacija upisnih segmenata (3 iskaza): EER (%)",
              md_table(["sustav", "agregacija", "upis 6 s / test 1 s", "upis 6 s / cijeli",
                        "upis 24 s / test 1 s", "upis 24 s / cijeli"], rows))

    # --- E3b ----------------------------------------------------------------
    p = res / "e3b_test_aggregation.csv"
    if p.exists():
        d = pd.read_csv(p)
        mn = {"contiguous": "cjeloviti uzorak", "emb_mean": "prosjek ugradnji",
              "score_mean": "prosjek rezultata", "score_max": "maksimum rezultata"}
        rows = []
        for sy in [x for x in TAB_ORDER if x in d.system.unique()]:
            x = d[d.system == sy]
            for T in sorted(x.total.unique()):
                for c in sorted(x[x.total == T].chunk.unique()):
                    if c == T:
                        r = [TAB_NAMES[sy], f"{T:g} s", "1 × " + f"{T:g} s", mn["contiguous"],
                             pct(x[(x.total == T) & (x.method == "contiguous")].eer.iloc[0]), "–", "–"]
                        rows.append(r)
                        continue
                    xs = x[(x.total == T) & (x.chunk == c)]
                    rows.append([TAB_NAMES[sy], f"{T:g} s", f"{int(round(T / c))} × {c:g} s".replace(".", ","),
                                 "komadi", pct(xs[xs.method == "emb_mean"].eer.iloc[0]),
                                 pct(xs[xs.method == "score_mean"].eer.iloc[0]),
                                 pct(xs[xs.method == "score_max"].eer.iloc[0])])
        write(out, "e3b", "e3b", "Agregacija testnih komada: EER (%) – cjeloviti uzorak naspram komada",
              md_table(["sustav", "ukupno", "komadi", "način", "prosjek ugradnji (ili cjeloviti)",
                        "prosjek rezultata", "maksimum rezultata"], rows))

    # --- E4 -----------------------------------------------------------------
    p = res / "e4_normalization.csv"
    if p.exists():
        d = pd.read_csv(p)
        nn = {"raw": "kosinus", "asnorm_full": "AS-norm (cijeli)", "asnorm_matched": "AS-norm (usklađen)"}
        rows = []
        sel = ["0.5", "1.0", "2.0", "5.0", "full"]
        for sy in [x for x in TAB_ORDER if x in d.system.unique() and x != "gmm"]:
            for v in nn:
                x = d[(d.system == sy) & (d.norm == v)]
                rows.append([TAB_NAMES[sy], nn[v]] + [f"{pct(x[x.dur == du].eer.mean())} / "
                                                  f"{num(x[x.dur == du].min_dcf_01.mean())}" for du in sel])
        write(out, "e4_norm", "e4norm", "Normalizacija rezultata: EER (%) / minDCF(0,01) po trajanju",
              md_table(["sustav", "normalizacija"] + [dlabel(x) for x in sel], rows),
              "Srednja vrijednost preko 3 sjemena.")
    p = res / "e4_calibration.csv"
    if p.exists():
        d = pd.read_csv(p)
        cn = {"global": "globalna", "qmf": "QMF (trajanje)", "oracle_per_dur": "zasebna po trajanju"}
        sel = ["0.5", "1.0", "2.0", "5.0", "full"]
        rows = []
        for sy in [x for x in TAB_ORDER if x in d.system.unique()]:
            norm = "raw" if sy == "gmm" else "asnorm_matched"
            for c in cn:
                x = d[(d.system == sy) & (d.norm == norm) & (d.calib == c)]
                rows.append([TAB_NAMES[sy], cn[c]] + [f"{num(x[x.dur == du].cllr.mean())} / "
                                                  f"{num(x[x.dur == du].act_dcf_01.mean())}" for du in sel])
            x = d[(d.system == sy) & (d.norm == norm) & (d.calib == "global")]
            rows.append([TAB_NAMES[sy], "*idealno (min)*"] + [f"{num(x[x.dur == du].min_cllr.mean())} / "
                                                          f"{num(x[x.dur == du].min_dcf_01.mean())}"
                                                          for du in sel])
        write(out, "e4_calib", "e4calib",
              "Kalibracija (trening na dev, test na eval): Cllr / actDCF(0,01) po trajanju",
              md_table(["sustav", "kalibracija"] + [dlabel(x) for x in sel], rows),
              "Duboki sustavi uz AS-norm s kohortom usklađenom po trajanju, GMM-UBM bez normalizacije. "
              "Redak „idealno” daje minCllr / minDCF, tj. donju granicu koju dostiže savršena kalibracija.")

    # --- E5 -----------------------------------------------------------------
    p = res / "e5_vad.csv"
    if p.exists():
        d = pd.read_csv(p, dtype={"dur": str})
        vn = {"none": "bez VAD-a", "energy": "energetski", "silero": "Silero"}
        sel = ["0.5", "1.0", "2.0", "3.0", "5.0", "8.0"]
        rows = []
        for sy in [x for x in TAB_ORDER if x in d.system.unique()]:
            for v in vn:
                x = d[(d.system == sy) & (d.vad == v)]
                rows.append([TAB_NAMES[sy], vn[v]] + [pct(x[x.dur == du].eer.iloc[0]) for du in sel])
        write(out, "e5", "e5", "Utjecaj segmentiranja govora: EER (%)",
              md_table(["sustav", "VAD"] + [dlabel(x) for x in sel], rows),
              "Upis i test obrađeni istim VAD-om; sjeme 0.")

    # --- E6 -----------------------------------------------------------------
    p = res / "e6_latency.csv"
    if p.exists():
        d = pd.read_csv(p)
        sel = [0.5, 1.0, 3.0, 8.0]
        rows = []
        for sy in [x for x in TAB_ORDER if x in d.system.unique()]:
            for dev in ["cpu", "cuda"]:
                x = d[(d.system == sy) & (d.device == dev)]
                if x.empty:
                    continue
                rows.append([TAB_NAMES[sy], "CPU" if dev == "cpu" else "GPU"] +
                            [f"{x[x.dur == s].median_ms.iloc[0]:.0f}" for s in sel] +
                            [num(x[x.dur == 1.0].rtf.iloc[0], 3)])
        write(out, "e6", "e6", "Vrijeme jedne provjere (medijan, ms) i faktor realnog vremena",
              md_table(["sustav", "uređaj"] + [f"{s:g} s".replace(".", ",") for s in sel] + ["RTF @ 1 s"], rows),
              f"CPU: {d.cpu.iloc[0]}; GPU: {d.gpu.iloc[0]}. Uključuje VAD, ugradnju i usporedbu; "
              "40 mjerenja nakon 5 zagrijavanja.")

    # --- E7 -----------------------------------------------------------------
    p = res / "e7_noise.csv"
    if p.exists():
        d = pd.read_csv(p, dtype={"snr": str, "dur": str})
        sel = ["0.5", "1.0", "2.0", "3.0", "5.0", "8.0"]
        sn = {"clean": "čisto", "20": "20 dB", "10": "10 dB", "5": "5 dB", "0": "0 dB"}
        rows = []
        for sy in [x for x in TAB_ORDER if x in d.system.unique()]:
            for s in sn:
                x = d[(d.system == sy) & (d.snr == s)]
                rows.append([TAB_NAMES[sy], sn[s]] + [pct(x[x.dur == du].eer.iloc[0]) for du in sel])
        write(out, "e7", "e7", "Robusnost na žamor u testnom uzorku: EER (%)",
              md_table(["sustav", "SNR"] + [dlabel(x) for x in sel], rows),
              "Žamor od 5 pozadinskih govornika; upis čist (24 s); sjeme 0.")

    # --- analiza pogrešaka ---------------------------------------------------
    p = res / "ea_gender_duration.csv"
    if p.exists():
        d = pd.read_csv(p)
        rows = [[dlabel(r.dur), pct(r.eer_all), pct(r.eer_same_gender), pct(r.eer_cross_gender),
                 f"{100 * r.fa_share_same_gender:.0f} %"] for _, r in d.iterrows()]
        write(out, "ea_gender", "eagender", "Utjecaj spola varalice na pogreške (ECAPA-TDNN)",
              md_table(["test", "EER sve varalice", "EER varalice istog spola",
                        "EER varalice suprotnog spola", "udio istog spola u lažnim prihvaćanjima"], rows))
    p = res / "leakage_check.json"
    if p.exists():
        j = json.loads(p.read_text())
        rows = [[k, v] for k, v in j.items()]
        write(out, "leakage", "leakage", "Automatska provjera curenja podataka",
              md_table(["provjera", "rezultat"], rows))



DNUM = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]


def min_duration(curve: dict, target: float):
    """Najkraće trajanje (log-interpolacija) uz koje je EER <= target."""
    xs = [d for d in DNUM if str(d) in curve]
    ys = [curve[str(d)] for d in xs]
    if ys[0] <= target:
        return xs[0]
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 > target >= y1:
            t = (np.log(y0) - np.log(target)) / (np.log(y0) - np.log(max(y1, 1e-6)))
            return float(np.exp(np.log(x0) + t * (np.log(x1) - np.log(x0))))
    return None


def main_keynumbers():
    cfg = load_config()
    res = cfg["results_dir"]
    K: dict = {}
    e1 = pd.read_csv(res / "e1_duration.csv")
    K["e1"] = {}
    for s, g in e1.groupby("system"):
        eer = g.groupby("dur").eer.mean().to_dict()
        dcf = g.groupby("dur").min_dcf_01.mean().to_dict()
        K["e1"][s] = {"eer": eer, "min_dcf_01": dcf,
                      "min_dur_eer5": min_duration(eer, 0.05), "min_dur_eer2": min_duration(eer, 0.02),
                      "min_dur_eer1": min_duration(eer, 0.01)}
    for name, fn in [("e2", "e2_enroll_test_grid.csv"), ("e3a", "e3a_enroll_aggregation.csv"),
                     ("e3b", "e3b_test_aggregation.csv"), ("e5", "e5_vad.csv"), ("e7", "e7_noise.csv")]:
        p = res / fn
        if p.exists():
            K[name] = pd.read_csv(p, dtype={"snr": str}).to_dict(orient="records")
    p = res / "e4_calibration.csv"
    if p.exists():
        d = pd.read_csv(p)
        K["e4_calib"] = (d.groupby(["system", "norm", "calib", "dur"])
                         [["cllr", "min_cllr", "act_dcf_01", "min_dcf_01"]].mean().reset_index()
                         .to_dict(orient="records"))
    p = res / "e4_normalization.csv"
    if p.exists():
        d = pd.read_csv(p)
        K["e4_norm"] = (d.groupby(["system", "norm", "dur"])[["eer", "min_dcf_01"]].mean()
                        .reset_index().to_dict(orient="records"))
    p = res / "e6_latency.csv"
    if p.exists():
        K["e6"] = pd.read_csv(p).to_dict(orient="records")
    p = res / "dataset_stats.csv"
    if p.exists():
        K["dataset"] = pd.read_csv(p).to_dict(orient="records")
    def clean(o):  # NaN/inf nisu valjani JSON -> null
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, np.integer):
            return int(o)
        return o

    (res / "key_numbers.json").write_text(json.dumps(clean(K), indent=1, allow_nan=False),
                                          encoding="utf-8")
    for s, v in K["e1"].items():
        print(f"{s:8s} EER<5% od {v['min_dur_eer5']}, <2% od {v['min_dur_eer2']}, <1% od {v['min_dur_eer1']} s")



def main():
    main_figures()
    main_tables()
    main_keynumbers()


if __name__ == "__main__":
    main()
