# Verifikacija govornika pri vrlo kratkim iskazima

**Speaker verification with very short utterances** – projekt iz kolegija *Biometrijski sustavi*
(FOI Varaždin, 2026./2027.). Autor: **Stjepan Marić**.

Koliko kratko smije biti govorni uzorak, a da verifikacija govornika i dalje bude pouzdana?
Projekt mjeri kako trajanje testnog uzorka (0,5–8 s neto govora) utječe na **tri generacije**
sustava (klasični MFCC + GMM-UBM, nadzirano treniran ECAPA-TDNN, samonadzirani WavLM-SV). Uspoređuje
**četiri načina agregacije segmenata**, ispituje **AS-norm** i **kalibraciju ovisnu o trajanju (QMF)**,
mjeri **vrijeme odziva** i **robusnost na žamor**, a sve je zapakirano u **prototip** (CLI + web-aplikacija)
s podesivim trajanjem uzorka.

![Cjevovod](figures/fig_pipeline.png)

## Ključni rezultati (evaluacijski skup `test-clean`, upis 24 s)

| EER (%) | 0,5 s | 1 s | 2 s | 3 s | 8 s | cijeli iskaz |
|---|---|---|---|---|---|---|
| MFCC + GMM-UBM | 13,97 | 6,91 | 4,11 | 3,72 | 2,08 | 1,92 |
| **ECAPA-TDNN** | **5,90** | **1,52** | **0,41** | **0,09** | **0,00** | **0,01** |
| WavLM-SV | 21,12 | 11,53 | 5,48 | 4,23 | 1,92 | 1,83 |

*Prosjek preko 3 sjemena izreza; 260 ciljnih / 13 404 neciljnih pokušaja po uvjetu (rezolucija ≈ 0,4 %).
Intervali pouzdanosti i sve ostale metrike su u `results/tables/`.*

![EER u ovisnosti o trajanju](figures/fig_e1_eer_vs_duration.png)

1. **Trajanje:** pogreška raste nelinearno, s kritičnom granicom oko 1–1,5 s neto govora. ECAPA-TDNN
   postiže EER < 2 % od ~0,9 s, a < 5 % od ~0,55 s govora.
2. **Model je važniji od generacije:** ECAPA-TDNN je ~4,5× točniji od klasičnog GMM-UBM-a, a samonadzirani,
   veći i noviji WavLM-SV je ipak najosjetljiviji na trajanje (21 % EER-a pri 0,5 s).
3. **Agregacija:** cjeloviti uzorak *uvijek* pobjeđuje prosjek kratkih komada istog trajanja
   (ECAPA, 2 s: 0,48 % naspram 1,10 % za 4 × 0,5 s). Na upisnoj strani prosjek ugradnji ≈ spajanje signala.
4. **Kalibracija:** globalna kalibracija je previše samouvjerena na kratkim uzorcima (WavLM-SV: Cllr 1,02 pri 0,5 s –
   lošije od neinformativnog sustava). QMF kalibracija ovisna o trajanju spušta Cllr na ECAPA-TDNN-u na 0,24 pri
   0,5 s, gotovo dostižući zasebnu kalibraciju za svako trajanje.
5. **Realni uvjeti:** bez VAD-a EER pri 0,5 s raste ~35 %. Uz žamor od 10 dB ECAPA treba ~3 s umjesto ~1,2 s za EER ≈ 1 %.
6. **Brzina:** jedna provjera traje ~25 ms na GPU-u (RTX 3050 Laptop) i ~0,12 s na CPU-u za 1 s govora.

| Kalibracija (Cllr / actDCF) | 0,5 s | 1 s | cijeli |
|---|---|---|---|
| WavLM-SV, globalna | 1,022 / 1,000 | 0,392 / 1,000 | 0,247 / 0,996 |
| WavLM-SV, **QMF** | **0,674 / 1,000** | **0,373 / 1,000** | **0,070 / 0,480** |
| ECAPA-TDNN, globalna | 0,349 / 0,703 | 0,065 / 0,204 | 0,042 / 0,004 |
| ECAPA-TDNN, **QMF** | **0,238 / 0,526** | 0,070 / 0,171 | **0,005** / 0,038 |

📄 Cjelovita dokumentacija: [`docs/Dokumentacija_projekta.pdf`](docs/Dokumentacija_projekta.pdf) ·
🎞️ Prezentacija: [`docs/Prezentacija_projekta.pdf`](docs/Prezentacija_projekta.pdf)

![Demo aplikacija](figures/demo_screenshot.png)

## Što je u repozitoriju

```
svshort/            biblioteka: VAD, MFCC+GMM-UBM, ugradnje, agregacija, AS-norm, kalibracija, metrike, prototip
scripts/            4 koraka cjevovoda: 1 podaci (preuzimanje+protokol) · 2 značajke (ugradnje+GMM)
                    · 3 eksperimenti (E0-E7+latencija) · 4 izvještaj (grafovi+tablice+brojke)
app/demo_app.py     web-demo (Gradio): upis, provjera s klizačem trajanja, LibriSpeech demo, brisanje predložaka
configs/            svi parametri i sjemena (default.yaml)
results/            CSV rezultati, tablice, kalibratori, provjera curenja
figures/            svi grafovi
docs/               dokumentacija (.docx/.pdf), prezentacija (.pptx/.pdf), izvori dokumentacije
tests/              jedinični testovi (EER, minDCF, Cllr, kalibracija, VAD, agregacija, AS-norm, bootstrap)
```

## Pokretanje

```powershell
conda env create -f environment.yml      # točne verzije: requirements-lock.txt
conda activate svshort

python -m pytest -q tests                # 11 testova
./run_all.ps1                            # cijeli eksperiment (~1,5–2 h na RTX 3050 Laptop)
python app/demo_app.py                   # demo na http://127.0.0.1:7860
```

Prototip iz naredbenog retka:

```powershell
python -m svshort.cli enroll --name ana --audio ana1.wav ana2.wav ana3.wav
python -m svshort.cli verify --name ana --audio test.wav --duration 1.0
python -m svshort.cli verify --name ana --audio test.wav --duration 4 --chunk 1 --aggregation score_mean
python -m svshort.cli delete --name ana   # pravo na brisanje (GDPR čl. 17)
```

## Metodologija ukratko

- **Podaci:** LibriSpeech (CC BY 4.0). Pozadinski skup `train-clean-100 + dev-other + test-other`
  (UBM, centriranje, kohorta, žamor), razvojni `dev-clean` (kalibracija, odluke), evaluacijski `test-clean`.
- **Protokol:** razdvojen po identitetima *i* sesijama. Upisuju se samo govornici s ≥ 2 poglavlja; upis su
  3 iskaza iz jedne sesije, a test iskazi iz drugih sesija i neupisane varalice.
  Provjera curenja je automatska (`results/leakage_check.json`).
- **Upareni, ugniježđeni izrezi** 0,5–8 s neto govora (nakon VAD-a), 3 sjemena, bootstrap 95 % CI po govornicima.
- **Metrike:** EER, minDCF i actDCF (P_target 0,01 / 0,05), Cllr / minCllr, vrijeme odziva (CPU/GPU).
- Duboki modeli su javno dostupni (SpeechBrain, Microsoft) i trenirani na VoxCelebu, pa nema preklapanja s LibriSpeechom.
  GMM-UBM, centriranje, AS-norm, kalibracija i QMF trenirani su u ovom projektu.

## Etika i privatnost

Nisu prikupljani novi biometrijski podaci. Prototip čuva samo ugradnje (vektore), nikada zvučne
zapise, i omogućuje brisanje predloška. Govornici su označeni isključivo brojčanim oznakama.

## Izvori i licence korištenih resursa

Podaci: LibriSpeech (Panayotov i sur., 2015), CC BY 4.0. Modeli: SpeechBrain
`spkrec-ecapa-voxceleb` (Apache 2.0), `microsoft/wavlm-base-plus-sv`, Silero VAD (MIT).
