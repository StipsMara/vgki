"""Naredbeni redak za upis i provjeru govornika.

Primjeri:
    python -m svshort.cli enroll --name ana --audio ana1.wav ana2.wav ana3.wav
    python -m svshort.cli verify --name ana --audio test.wav --duration 1.0
    python -m svshort.cli verify --name ana --audio test.wav --duration 4 --chunk 1 --aggregation score_mean
    python -m svshort.cli list
    python -m svshort.cli delete --name ana
"""
from __future__ import annotations

import argparse
import json

from .audio import load_audio
from .pipeline import SpeakerVerifier


def main():
    ap = argparse.ArgumentParser(prog="svshort", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="ecapa", choices=["ecapa", "wavlm"])
    ap.add_argument("--vad", default="energy", choices=["energy", "silero", "none"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--db", default=None, help="putanja do baze predložaka (.npz)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("enroll", help="upis govornika")
    e.add_argument("--name", required=True)
    e.add_argument("--audio", nargs="+", required=True)
    e.add_argument("--max-seconds", type=float, default=None, help="ukupno trajanje upisa")
    e.add_argument("--aggregation", default="emb_mean", choices=["emb_mean", "concat"])

    v = sub.add_parser("verify", help="provjera tvrdnje o identitetu")
    v.add_argument("--name", required=True)
    v.add_argument("--audio", required=True)
    v.add_argument("--duration", type=float, default=None, help="trajanje uzorka (s), zadano: cijeli")
    v.add_argument("--chunk", type=float, default=None, help="duljina komada za agregaciju (s)")
    v.add_argument("--aggregation", default="emb_mean",
                   choices=["emb_mean", "score_mean", "score_max"])
    v.add_argument("--p-target", type=float, default=0.01)

    sub.add_parser("list", help="popis upisanih govornika")
    d = sub.add_parser("delete", help="brisanje predloška")
    d.add_argument("--name", required=True)

    a = ap.parse_args()
    sv = SpeakerVerifier(a.system, a.vad, a.device, a.db)
    if a.cmd == "enroll":
        out = sv.enroll(a.name, [load_audio(p) for p in a.audio], a.max_seconds, a.aggregation)
    elif a.cmd == "verify":
        out = sv.verify(a.name, load_audio(a.audio), a.duration, a.chunk, a.aggregation,
                        a.p_target).as_dict()
    elif a.cmd == "list":
        out = sv.meta
    else:
        sv.delete(a.name)
        out = {"deleted": a.name}
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
