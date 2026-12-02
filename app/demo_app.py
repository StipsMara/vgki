"""Demo aplikacija (Gradio): upis i provjera govornika s podesivim trajanjem uzorka.

Pokretanje:
    python app/demo_app.py            # otvara http://127.0.0.1:7860

Kartice:
  1. Upis           - snimanje/učitavanje 1-3 uzorka i spremanje predloška (samo ugradnja)
  2. Provjera       - provjera uz klizač trajanja, agregaciju komada i prior
  3. LibriSpeech    - reproducibilna demonstracija na evaluacijskom skupu (bez mikrofona):
                      ciljni ili varalica pokušaj + krivulja rezultata kroz trajanja
  4. Privatnost     - popis i brisanje predložaka
"""
from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr
import gradio_client.utils as _gcu
import matplotlib

# Zaobilazak poznate greške gradio_client 1.7 (JSON shema s booleovim "additionalProperties"
# ruši generiranje API opisa); booleovu shemu tretiramo kao "Any".
_orig_schema_to_type = _gcu._json_schema_to_python_type


def _schema_to_type(schema, defs=None):
    if isinstance(schema, bool):
        return "Any"
    return _orig_schema_to_type(schema, defs)


_gcu._json_schema_to_python_type = _schema_to_type

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from svshort.audio import SR, apply_segments, load_audio, run_vad  # noqa: E402
from svshort.pipeline import SpeakerVerifier  # noqa: E402
from svshort.protocol import AudioStore, SplitProtocol  # noqa: E402

VERIFIERS: dict[str, SpeakerVerifier] = {}


def get_verifier(system: str) -> SpeakerVerifier:
    if system not in VERIFIERS:
        VERIFIERS[system] = SpeakerVerifier(system, db_path=ROOT / "voiceprints" / f"demo_{system}.npz")
    return VERIFIERS[system]


def to_mono16k(audio) -> np.ndarray | None:
    if audio is None:
        return None
    sr, wav = audio
    wav = wav.astype(np.float32)
    if wav.ndim > 1:
        wav = wav.mean(1)
    if np.abs(wav).max() > 1.5:
        wav /= 32768.0
    if sr != SR:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return wav


def plot_signal(wav: np.ndarray, used_seconds: float):
    segs = run_vad(wav, "energy")
    fig, ax = plt.subplots(figsize=(8, 2.2))
    t = np.arange(wav.size) / SR
    ax.plot(t, wav, lw=0.4, color="#555")
    for s, e in segs:
        ax.axvspan(s / SR, e / SR, color="#2a9d8f", alpha=0.18)
    ax.set_xlabel("vrijeme (s)")
    ax.set_yticks([])
    ax.set_title(f"Zeleno: govor (VAD) - korišteno {used_seconds:.2f} s govora", fontsize=9)
    fig.tight_layout()
    return fig


def result_md(r) -> str:
    verdict = "PRIHVAĆENO" if r.decision else "ODBIJENO"
    color = "#2a9d8f" if r.decision else "#e76f51"
    post = None if r.posterior is None else round(100 * r.posterior)
    sure = f" (sustav je {post}% siguran)" if post is not None else ""
    t = r.timings_ms
    plain = (f"<h2 style='color:{color}'>{verdict}</h2>"
            f"<p style='font-size:1.05em'>Sustav je iz <b>{r.used_seconds:.2f} s</b> govora "
            f"zaključio{sure}. Odluka je donesena za <b>{t['total']:.0f} ms</b>.</p>")
    details = (f"\n\n<details><summary>Tehnički detalji</summary>\n\n"
              f"| veličina | vrijednost |\n|---|---|\n"
              f"| kosinusni rezultat | {r.score:.3f} |\n"
              f"| kalibrirani LLR | {'-' if r.llr is None else f'{r.llr:+.2f}'} |\n"
              f"| prag odluke | {r.threshold_used} |\n"
              f"| govor u snimci / korišteno | {r.speech_seconds:.2f} s / {r.used_seconds:.2f} s |\n"
              f"| broj komada | {r.n_segments} |\n"
              f"| vrijeme: VAD / ugradnja / usporedba | {t['vad']:.0f} / {t['embedding']:.0f} / "
              f"{t['scoring']:.1f} ms |\n\n</details>")
    return plain + details


# --- kartica 1 i 2 ----------------------------------------------------------

def do_enroll(system, name, a1, a2, a3, max_s):
    if not name:
        return "Upiši ime.", gr.update()
    wavs = [w for w in (to_mono16k(a) for a in (a1, a2, a3)) if w is not None]
    if not wavs:
        return "Snimi ili učitaj barem jedan uzorak.", gr.update()
    sv = get_verifier(system)
    out = sv.enroll(name.strip(), wavs, max_s or None)
    return (f"Upisan **{out['name']}** ({out['speech_seconds']:.1f} s govora, "
            f"{out['time_ms']:.0f} ms)."), gr.update(choices=sorted(sv.db), value=out["name"])


def do_verify(system, name, audio, dur, full, chunk, agg, p_target):
    wav = to_mono16k(audio)
    if wav is None or not name:
        return "Odaberi govornika i snimi uzorak.", None
    sv = get_verifier(system)
    chunk_v = None if chunk == "bez" else float(chunk)
    r = sv.verify(name, wav, None if full else dur, chunk_v, agg, p_target,
                  rng=np.random.default_rng(0))
    return result_md(r), plot_signal(wav, r.used_seconds)


# --- kartica 3: LibriSpeech -------------------------------------------------
LIB = {}


def lib_state():
    if not LIB:
        proto = SplitProtocol.load(ROOT / "data" / "protocol_eval.json")
        man = pd.read_csv(ROOT / "data" / "manifest_eval.csv", dtype={"spk": str})
        LIB.update(proto=proto, store=AudioStore(man), gender=proto.meta["gender"])
    return LIB


def lib_tests(spk, kind):
    st = lib_state()
    p = st["proto"]
    if kind == "ciljni (isti govornik)":
        utts = [u for u, s in zip(p.test_utts, p.test_spk) if s == spk]
    else:
        utts = [f"{u}  [{s}, {st['gender'][s]}]" for u, s in zip(p.test_utts, p.test_spk)
                if s != spk][::7]
    return gr.update(choices=utts, value=utts[0] if utts else None)


def lib_run(system, spk, test, dur, p_target):
    st = lib_state()
    sv = get_verifier(system)
    key = f"libri_{spk}"
    if key not in sv.db:
        pieces = st["proto"].enroll["energy|24.0"][spk]
        sv.enroll(key, [st["store"].get(k) for k in pieces])
    utt = test.split()[0]
    wav = st["store"].raw(utt)
    speech = apply_segments(wav, run_vad(wav, "energy"))
    r = sv.verify(key, wav, dur, p_target=p_target, rng=np.random.default_rng(0))
    # krivulja kroz trajanja
    ds = [0.5, 1, 1.5, 2, 3, 5, 8]
    llrs = [sv.verify(key, wav, d, p_target=p_target, rng=np.random.default_rng(0)).llr for d in ds]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.plot(ds, llrs, "o-", color="#264653")
    ax.axhline(-np.log(p_target / (1 - p_target)), color="#e76f51", ls="--", label="Bayesov prag")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(ds, [f"{d:g}" for d in ds])
    ax.set_xlabel("trajanje testnog uzorka (s)")
    ax.set_ylabel("LLR")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    n = int(dur * SR)
    start = max(0, (speech.size - n) // 2)
    clip = speech[start:start + n]
    truth = "ISTI govornik" if utt.split("-")[0] == spk else "VARALICA"
    return (f"**Stvarnost:** {truth}\n\n" + result_md(r)), fig, (SR, clip)


def list_templates(system):
    sv = get_verifier(system)
    return pd.DataFrame([{"ime": k, **v} for k, v in sv.meta.items()]) if sv.meta else \
        pd.DataFrame(columns=["ime"])


def delete_template(system, name):
    get_verifier(system).delete(name)
    return list_templates(system)


def build():
    with gr.Blocks(title="Verifikacija govornika - kratki iskazi",
                    css="footer{display:none !important}") as demo:
        gr.Markdown("# Verifikacija govornika pri vrlo kratkim iskazima")
        with gr.Accordion("Napredne postavke", open=False):
            system = gr.Dropdown(["ecapa", "wavlm"], value="ecapa",
                                 label="Sustav za prepoznavanje")
        with gr.Tab("1. Upis"):
            gr.Markdown("Upiši svoje ime i snimi 1-3 kratka uzorka glasa mikrofonom.")
            name = gr.Textbox(label="Ime govornika")
            with gr.Row():
                a1 = gr.Audio(sources=["microphone", "upload"], label="Uzorak 1")
                a2 = gr.Audio(sources=["microphone", "upload"], label="Uzorak 2 (opcionalno)")
                a3 = gr.Audio(sources=["microphone", "upload"], label="Uzorak 3 (opcionalno)")
            with gr.Accordion("Napredno", open=False):
                max_s = gr.Slider(0, 60, value=0, step=1, label="Ograniči ukupni upis na (s), 0 = bez")
            enroll_btn = gr.Button("Upiši", variant="primary")
            enroll_out = gr.Markdown()
        with gr.Tab("2. Provjera"):
            gr.Markdown("Odaberi tko tvrdi da jest, snimi novi uzorak i klizačem izaberi koliko "
                        "sekundi govora sustav smije koristiti.")
            who = gr.Dropdown([], label="Tvrdnja: ja sam ...", allow_custom_value=True)
            audio = gr.Audio(sources=["microphone", "upload"], label="Testni uzorak")
            dur = gr.Slider(0.5, 10, value=1.0, step=0.5, label="Trajanje uzorka (s)")
            full = gr.Checkbox(label="koristi cijeli uzorak umjesto klizača")
            with gr.Accordion("Napredne opcije", open=False):
                chunk = gr.Dropdown(["bez", "0.5", "1", "2"], value="bez",
                                    label="Podijeli uzorak na komade duljine (s)")
                agg = gr.Dropdown(["emb_mean", "score_mean", "score_max"], value="emb_mean",
                                  label="Način spajanja komada")
                prior = gr.Slider(0.001, 0.5, value=0.01, label="Očekivana učestalost napada (P_target)")
            verify_btn = gr.Button("Provjeri", variant="primary")
            v_out = gr.Markdown()
            v_plot = gr.Plot()
        with gr.Tab("3. LibriSpeech demo"):
            gr.Markdown("**Glavna demonstracija** – ne treba mikrofon. Koristi gotove snimke iz "
                        "istraživanja. Odaberi govornika, vrstu pokušaja i trajanje, pa klikni Provjeri.")
            p = lib_state()["proto"]
            with gr.Row():
                with gr.Column(scale=2):
                    spk = gr.Dropdown(p.enrolled, value=p.enrolled[0], label="Upisani govornik")
                    kind = gr.Radio(["ciljni (isti govornik)", "varalica"],
                                    value="ciljni (isti govornik)", label="Vrsta pokušaja")
                    test = gr.Dropdown([], label="Testni iskaz (druga sesija)")
                    ldur = gr.Slider(0.5, 8, value=1.0, step=0.5, label="Trajanje uzorka (s)")
                    with gr.Accordion("Napredno", open=False):
                        lprior = gr.Slider(0.001, 0.5, value=0.01, label="Očekivana učestalost napada (P_target)")
                    lib_btn = gr.Button("Provjeri", variant="primary")
                    l_audio = gr.Audio(label="Korišteni izrez", type="numpy")
                with gr.Column(scale=3):
                    l_out = gr.Markdown()
                    l_plot = gr.Plot(label="Sigurnost odluke kroz trajanje")
        with gr.Tab("4. Privatnost"):
            table = gr.Dataframe()
            del_name = gr.Textbox(label="Ime za brisanje")
            with gr.Row():
                refresh = gr.Button("Osvježi popis")
                del_btn = gr.Button("Obriši predložak", variant="stop")

        enroll_btn.click(do_enroll, [system, name, a1, a2, a3, max_s], [enroll_out, who])
        verify_btn.click(do_verify, [system, who, audio, dur, full, chunk, agg, prior], [v_out, v_plot])
        for comp in (spk, kind):
            comp.change(lib_tests, [spk, kind], test)
        demo.load(lib_tests, [spk, kind], test)
        lib_btn.click(lib_run, [system, spk, test, ldur, lprior], [l_out, l_plot, l_audio])
        refresh.click(list_templates, system, table)
        del_btn.click(delete_template, [system, del_name], table)
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", server_port=7860, show_api=False)
