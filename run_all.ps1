# Pokretanje cijelog cjevovoda od nule (Windows PowerShell).
# Pretpostavka: aktivirano okruženje `conda activate svshort`.
# Ukupno trajanje na RTX 3050 Laptop + 12-jezgrenom CPU-u: ~1,5-2 h (većinom preuzimanje i ekstrakcija).
$ErrorActionPreference = "Stop"

python -m pytest -q tests                                         # 0) jedinični testovi
python scripts/01_podaci.py                                       # 1) preuzimanje + VAD/protokol/curenje
python scripts/02_znacajke.py --splits background dev eval eval_noise   # 2) ugradnje + MFCC/GMM-UBM
python scripts/03_eksperimenti.py run --only e0                   # 3a) odabir centriranja na DEV skupu
python scripts/03_eksperimenti.py run                             # 3b) E1-E5, E7 + analiza pogrešaka
python scripts/03_eksperimenti.py latency --n 40                  # 3c) vrijeme odziva (neopterećeno računalo)
python scripts/04_izvjestaj.py                                    # 4) grafovi, tablice, ključne brojke

# 5) dokumentacija i prezentacija (potrebni Node.js i `npm install` u docs/build)
python docs/build/assemble.py
node docs/build/build_docx.js
node docs/build/build_pptx.js
powershell -ExecutionPolicy Bypass -File docs/build/office_export.ps1 -Path docs\Dokumentacija_projekta.docx
powershell -ExecutionPolicy Bypass -File docs/build/office_export.ps1 -Path docs\Prezentacija_projekta.pptx
