Tablica: {#tab:e4calib} Kalibracija (trening na dev, test na eval): Cllr / actDCF(0,01) po trajanju

| sustav | kalibracija | 0,5 s | 1 s | 2 s | 5 s | cijeli |
|---|---|---|---|---|---|---|
| MFCC GMM-UBM | globalna | 0,553 / 0,991 | 0,266 / 0,620 | 0,173 / 0,487 | 0,121 / 0,417 | 0,111 / 0,377 |
| MFCC GMM-UBM | QMF (trajanje) | 0,497 / 0,869 | 0,268 / 0,646 | 0,171 / 0,459 | 0,113 / 0,268 | 0,100 / 0,196 |
| MFCC GMM-UBM | zasebna po trajanju | 0,492 / 0,884 | 0,265 / 0,623 | 0,170 / 0,435 | 0,113 / 0,294 | 0,101 / 0,219 |
| MFCC GMM-UBM | *idealno (min)* | 0,460 / 0,847 | 0,242 / 0,571 | 0,149 / 0,343 | 0,090 / 0,160 | 0,079 / 0,107 |
| ECAPA-TDNN | globalna | 0,349 / 0,703 | 0,065 / 0,204 | 0,043 / 0,043 | 0,042 / 0,009 | 0,042 / 0,004 |
| ECAPA-TDNN | QMF (trajanje) | 0,238 / 0,526 | 0,070 / 0,171 | 0,028 / 0,046 | 0,010 / 0,024 | 0,005 / 0,038 |
| ECAPA-TDNN | zasebna po trajanju | 0,239 / 0,463 | 0,059 / 0,161 | 0,020 / 0,074 | 0,013 / 0,029 | 0,011 / 0,035 |
| ECAPA-TDNN | *idealno (min)* | 0,212 / 0,445 | 0,047 / 0,140 | 0,009 / 0,036 | 0,001 / 0,008 | 0,000 / 0,000 |
| WavLM-SV | globalna | 1,022 / 1,000 | 0,392 / 1,000 | 0,273 / 1,000 | 0,252 / 1,000 | 0,247 / 0,996 |
| WavLM-SV | QMF (trajanje) | 0,674 / 1,000 | 0,373 / 1,000 | 0,193 / 0,973 | 0,103 / 0,710 | 0,070 / 0,480 |
| WavLM-SV | zasebna po trajanju | 0,672 / 1,000 | 0,374 / 1,000 | 0,180 / 0,890 | 0,095 / 0,628 | 0,077 / 0,612 |
| WavLM-SV | *idealno (min)* | 0,645 / 0,993 | 0,343 / 0,854 | 0,150 / 0,526 | 0,065 / 0,258 | 0,042 / 0,179 |

*Duboki sustavi uz AS-norm s kohortom usklađenom po trajanju, GMM-UBM bez normalizacije. Redak „idealno” daje minCllr / minDCF, tj. donju granicu koju dostiže savršena kalibracija.*
