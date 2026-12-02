"""svshort - verifikacija govornika pri vrlo kratkim iskazima.

Moduli:
  audio        učitavanje, VAD (energetski / Silero), izrezivanje
  gmm_ubm      klasični MFCC + GMM-UBM sustav
  embedders    duboki ekstraktori ugradnji (x-vector, ECAPA-TDNN, WavLM)
  scoring      kosinusna usporedba, agregacija segmenata, AS-norm
  calibration  globalna i o trajanju ovisna (QMF) kalibracija u LLR
  metrics      EER, minDCF, actDCF, Cllr, DET, bootstrap CI
  protocol     ključevi segmenata, protokol upisa/provjere
  pipeline     API za upis i provjeru (koristi ga CLI i demo aplikacija)
"""
import sys as _sys

__version__ = "1.0.0"

# hrvatski znakovi u ispisu i kada je izlaz preusmjeren u datoteku na Windowsima (cp1252)
for _s in (_sys.stdout, _sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
