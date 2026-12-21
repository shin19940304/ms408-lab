# Voynich Manuscript (`ZL3b-n.txt`) v5.3 Empirical Diagnosis of the Final 3 Structural Residuals

- **Script**: [`analyze_v5_3_final_residuals_diagnosis.py`](analyze_v5_3_final_residuals_diagnosis.py)
- **Execution Log**: [`logs/run_v5_3_final_residuals_diagnosis.log`](logs/run_v5_3_final_residuals_diagnosis.log) (1-to-1 match; elapsed `48.0s`)
- **Environment**: Python `3.12.16` (Linux x86_64), `numpy=2.5.5`, `scipy=1.18.1`, `SEED=42`, `ZL3b-n.txt` read-only (`3,996` lines, `31,893` tokens).

---

## 1. Measured Facts

### 1.1 Part I: Hapax Legomena (`TF=1`) Anatomy (Real Voynich vs `C5` vs `C6`)

| Metric | Real Voynich | `C5` Stitched | `C6` Stitched |
|---|---:|---:|---:|
| Total Types | 7,886 | 6,342 | 8,382 |
| Hapax Types (`TF=1`) | 5,638 (**71.49%** types / 17.68% tok) | 3,850 (60.71% / 12.07%) | 5,026 (59.96% / 15.76%) |
| Mean Length: Hapax (`TF=1`) | 7.187 | 7.344 | 7.463 |
| Mean Length: `TF >= 2` Types | 5.757 | 6.220 | 6.402 |
| Mean Length: `TF >= 2` Tokens | **4.974** | 5.273 | **5.519** |
| Hapax with all `(p, c, s)` in `TF >= 2` | 2,201 / 5,638 (39.0%) | 1,720 / 3,850 (44.7%) | 2,346 / 5,026 (46.7%) |
| Hapax with `(p, c)` & `s` in `TF >= 2` | 1,518 / 5,638 (26.9%) | 1,235 / 3,850 (32.1%) | 1,737 / 5,026 (34.6%) |
| Hapax with novel `core` (`c not in TF>=2`) | **3,437 / 5,638 (61.0%)** | 2,130 / 3,850 (55.3%) | 2,680 / 5,026 (53.3%) |
| Hapax containing unseen `char3` (vs `TF>=2`) | 1,955 / 5,638 (34.7%) | 1,281 / 3,850 (33.3%) | 1,475 / 5,026 (29.3%) |
| Hapax within `Lev <= 1` of `TF>=2` (same folio) | **1,035 / 5,638 (18.4%)** | 515 / 3,850 (13.4%) | 617 / 5,026 (12.3%) |
| Hapax within `Lev <= 1` of `TF>=2` (any corpus) | **3,362 / 5,638 (59.6%)** | 2,023 / 3,850 (52.5%) | 2,637 / 5,026 (52.5%) |
| **Out-of-Fold `char3` Novelty** (TEST vs Real TRAIN) | **2.25%** tok / **7.38%** types | 2.15% tok / 8.75% types | **3.22%** tok / **10.21%** types |

### 1.2 Part II: Word-Bigram Collocation & Space-Split Anatomy (`27,897` bigrams, `24,430` unique)

- **Top Frequency & High-PMI Bigrams (Real Voynich)**:
  - Lang A specific: `chol daiin` (`27`, PMI `+2.03`), `chol chol` (`23`, PMI `+3.02`), `daiin cthy` (`11`, PMI `+2.43`).
  - Both Lang A & B (`X aiin` space-splits): `or aiin` (`26`, A=8/B=18, PMI `+3.79`), `s aiin` (`25`, A=11/B=14, PMI `+4.24`), `ar aiin` (`10`, B=10, PMI `+2.54`).
  - Lang B specific: `chedy qokeey` (`19`, PMI `+2.44`), `shedy qokedy` (`18`, PMI `+2.75`), `qokeedy qokeedy` (`18`, PMI `+2.85`), `shedy qokaiin` (`16`, PMI `+2.62`), `ol chedy` (`16`, PMI `+1.93`), `ol shedy` (`16`, PMI `+2.17`), `qol chedy` (`14`, PMI `+3.44`).
- **Space-Split Diagnostic (`X aiin` vs `Xaiin`)**:
  - Split occurs selectively after standalone short words: `ar aiin` (`10/26 = 38.5%`), `or aiin` (`26/80 = 32.5%`), `s aiin` (`25/166 = 15.1%`), `r aiin` (`9/69 = 13.0%`), `o aiin` (`3/31 = 9.7%`), `ol aiin` (`5/52 = 9.6%`).
  - Split is essentially absent after non-standalone prefixes: `d aiin` (`1/753 = 0.1%`), `qok aiin` (`0/260 = 0.0%`), `ok aiin` (`0/203 = 0.0%`), `ot aiin` (`0/134 = 0.0%`), `ch aiin` (`0/42 = 0.0%`), `sh aiin` (`0/19 = 0.0%`).
- **Out-of-Fold Bigram Generalization (TRAIN -> TEST)**:
  - TRAIN Top-20 bigrams cover `0.91%`, Top-100 cover `2.48%`, Top-250 cover `4.30%`, Top-500 cover `5.46%` of all held-out TEST bigrams.

### 1.3 Part III: `TF2_Z` & Folio-Clustering Anatomy

| Corpus | `TF=2` 1-folio-only | `TF=3..5` 1-folio-only | Full-Corpus `TF2_Z` | `WF_d1` | `WF_d3` | `WF_d10` |
|---|---:|---:|---:|---:|---:|---:|
| **Real Voynich** | **2.6%** (`n=810`) | **0.0%** (`n=730`) | **+5.19** | +0.0088 | +0.0080 | +0.0070 |
| `C5` Stitched | 12.3% (`n=1001`) | 2.5% (`n=840`) | — | — | — | — |
| `C6` Stitched | 7.6% (`n=1260`) | 0.9% (`n=1265`) | +21.66 | +0.0115 | +0.0061 | +0.0045 |
| `C6` (`fol_slot_alpha=0`) | 7.8% (`n=1276`) | 0.8% (`n=1303`) | +24.78 | +0.0110 | +0.0054 | +0.0027 |

---

## 2. Diagnosis & Design Implications for `C7` (v5.4)

*(Separated strictly from the measured facts in Section 1.)*

1. **Root Cause of `Hapax%` Under-Shoot & `TF2_Z` Over-Shoot Identified**: Setting `fol_slot_alpha=0` did NOT reduce `1-folio-only TF=2` (`7.6% -> 7.8%`) or `TF2_Z` (`+21.66 -> +24.78`). The true driver is the hardcoded `0.25` per-folio novel-core reuse pool (`fol_novel_by_p`) inherited from `C3b–C6`, which converts one-off novel cores into 1-folio-only `TF=2` and `TF=3..5` words. Real Voynich has only `2.6%` 1-folio-only `TF=2` words and `0.0%` 1-folio-only `TF=3..5` words. Removing `fol_novel_by_p` reuse should simultaneously raise `Hapax%` toward `71.5%` and lower `TF2_Z` toward Real (`+5.19` full / `+6.29` 2-fold mean).
2. **Root Cause of `C6` Word-Length Bloat & `char3` Creep Identified**: Global tempering (`temp=0.75..0.85`) inflated frequent `TF >= 2` token length (`4.974 -> 5.519`) and increased out-of-fold `char3` novelty (`2.25% -> 3.22%`). Keeping `temp` mild (or `1.0`) for frequent cores/suffixes while filtering novel cores to TRAIN-attested `char3` trigrams and realistic length bounds preserves short frequent tokens (`~4.97`) and tight `char3` orthography.
3. **Root Cause of `word_bigram` Residual (`AUC 0.7865`) Identified**: Real Voynich's recurring bigrams split cleanly into (a) partial space-splits before `aiin` (`s aiin`, `or aiin`, `ar aiin`), (b) genuine Lang A/B high-frequency lexical pairs (`chol daiin`, `chedy qokeey`, `ol chedy`, `qol chedy`), and (c) moderate exact consecutive repeats (`0.90%`, e.g., `chol chol`, `qokeedy qokeedy`). A minimal TRAIN-only sparse word-bigram layer + gentler `rep_brake` should close this gap out-of-fold without overfitting.
