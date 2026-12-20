# Voynich Manuscript (`ZL3b-n.txt`) v5.4 Verification Report: Unified Orthographically-Constrained Coupled Slot-Drift + Sparse Bigram Model (`C7`)

- **Script**: [`analyze_v5_4_unified_c7.py`](analyze_v5_4_unified_c7.py)
- **Execution Log**: [`logs/run_v5_4_unified_c7.log`](logs/run_v5_4_unified_c7.log) (1-to-1 match; elapsed `520.2s`)
- **Environment**: Python `3.12.16` (Linux x86_64), `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`
- **Protocol**: `SEED=42`, 6-leaf block 2-fold CV (`SEEDS_PER_FOLD=6`, 12 runs/model), symmetric `n_shuf=60`, `ZL3b-n.txt` read-only (`3,996` lines, `31,893` tokens, `0` ambiguity retries).

---

## 1. Model Specification (`C6` -> `C7`, Guided Strictly by v5.3 Diagnosis)

`C7` applies four surgical, zero-leakage modifications to `C6`, all learned strictly from the TRAIN fold:
1. **Removal of Hardcoded Per-Folio Novel-Core Reuse (`fol_novel_by_p`)**: Eliminates the inherited `0.25` per-folio novel-core caching loop diagnosed in v5.3 as the cause of `TF2_Z` inflation (`+16.10` / `+17.74`).
2. **TRAIN-Only `char3`-Constrained & Length-Capped Novel Cores**: Novel cores drawn via `p_new_core` must satisfy `1 <= len(core) <= max_core_len` (92nd percentile of TRAIN core length, clamped to `[4, 6]`) and contain only `char3` trigrams attested in TRAIN (`valid_char3`), preventing non-Voynichese `led/oam/kii` artifacts.
3. **Pure Empirical TRAIN-Only Sparse Lexical Bigram Layer (`bigram_mix=1.0`, zero extra free tuning parameter)**: For mid-line positions where `prev_w` has TRAIN `count >= 10` and eligible next words (`w_next != prev_w`, `count >= 3`, `PMI > 1.0`), fires at the empirical TRAIN conditional rate `min(0.35, sum_elig / count(prev_w))`. Captures both selective `X aiin` space-splits (`s aiin`, `or aiin`, `ar aiin`) and Lang A/B collocations (`chol daiin`, `chedy qokeey`, `ol chedy`).
4. **Calibrated Mild Repeat Brake (`rep_brake=0.70`)** with gentle tempering (`temp` tuned strictly on TRAIN `VOY_V47`).

### 1.1 Fresh TRAIN-Only Hyperparameter Selection (`C7`)

- **Fold 0 -> Fold 1**:
  - Lang A (`val=0.925`): `slot_drift_alpha=0.8, fol_slot_alpha=0.5, decay=0.94, core_mix=0.85, p_new_core=0.12, temp=0.95, rep_brake=0.7, bigram_mix=1.0`
  - Lang B (`val=1.613`): `slot_drift_alpha=0.8, fol_slot_alpha=0.5, decay=0.94, core_mix=0.85, p_new_core=0.14, temp=0.9, rep_brake=0.7, bigram_mix=1.0`
- **Fold 1 -> Fold 0**:
  - Lang A (`val=1.310`): `slot_drift_alpha=1.2, fol_slot_alpha=0.5, decay=0.94, core_mix=0.85, p_new_core=0.18, temp=0.95, rep_brake=0.7, bigram_mix=1.0`
  - Lang B (`val=1.134`): `slot_drift_alpha=1.2, fol_slot_alpha=0.5, decay=0.94, core_mix=0.85, p_new_core=0.24, temp=0.95, rep_brake=0.7, bigram_mix=1.0`

---

## 2. Measured Facts (1-to-1 with `logs/run_v5_4_unified_c7.log`)

### 2.1 2-Fold Block-CV Metrics (12 runs/model, symmetric `n_shuf=60`)

| Model | Types | `h2` | Heaps | `L_TVD` | `TF2_Z` | `WrapMI` | `WF_d1` | `WF_d3` | `WF_d10` | `Lev1L` | `y->qo` | `CoreMI` | `ch/sh` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0. Real Voynich (2-Fold Mean)** | **4764** | **2.119** | **0.763** | **0.3828** | **+6.29** | **-0.00180** | **+0.0088** | **+0.0078** | **+0.0073** | **1.33** | **+1.507** | **+0.0314** | **0.666** |
| 2c. Verse-1to1 Codebook (Dante) | 4139 | 2.024 | 0.737 | 0.1078 | +8.92 | +0.00476 | +0.0002 | +0.0000 | -0.0001 | 0.92 | +0.031 | +0.0570 | 0.975 |
| 3. Line-Reset Markov (Base) | 3420 | 2.123 | 0.621 | 0.3807 | +0.06 | -0.00159 | +0.0231 | +0.0027 | +0.0000 | 2.00 | +1.391 | +0.0574 | 0.683 |
| 5. B2 Word-Markov+Drift (tuned) | 4695 | 2.236 | 0.697 | 0.3572 | +9.51 | -0.00361 | +0.0165 | +0.0019 | +0.0010 | 1.90 | +0.845 | +0.0219 | 0.823 |
| 6. Naibbe v2 Official (Dante) | 3864 | 2.108 | 0.690 | 0.0333 | +1.02 | +0.01158 | -0.0010 | +0.0001 | +0.0001 | 0.85 | -0.049 | +0.0087 | 1.008 |
| 7. Timm-Schinner Official (JAR) | 3019 | 2.055 | 0.795 | 0.0290 | +55.03 | -0.00350 | +0.0210 | +0.0058 | +0.0136 | 1.30 | +0.013 | +0.0097 | 1.004 |
| 11. C3b Pooled OpenVocab (tuned) | 5009 | 2.159 | 0.731 | 0.4174 | +10.90 | +0.00083 | +0.0115 | +0.0060 | +0.0047 | 1.40 | +1.349 | +0.0295 | 0.852 |
| 12. C4 Lang-A/B OpenVocab (tuned) | 5354 | 2.179 | 0.751 | 0.4108 | +10.16 | +0.00168 | +0.0109 | +0.0068 | +0.0049 | 1.34 | +1.435 | +0.0153 | 0.900 |
| 13. C5 Coupled + 1-Char + Pend (tuned) | 3583 | 2.023 | 0.697 | 0.4089 | +17.74 | -0.00411 | +0.0102 | +0.0058 | +0.0038 | 1.33 | +1.438 | +0.0273 | 0.769 |
| 14. C6 Tempered C5 + RepBrake (tuned) | 4768 | 2.186 | 0.726 | 0.3989 | +16.10 | -0.00289 | +0.0123 | +0.0063 | +0.0039 | 1.53 | +1.423 | +0.0257 | 0.707 |
| **15. C7 Clean-Hapax + SparseBi (tuned)** | **4073** | **2.084** | **0.718** | **0.4021** | **+2.58** | **+0.00338** | **+0.0122** | **+0.0054** | **+0.0030** | **1.55** | **+1.538** | **+0.0397** | **0.671** |

### 2.2 Composite Distances (`UNIV` 7 metrics & `VOY` 11 metrics, Fair Cross-Fold Floor)

*(Methodological note on scaling convention)*: Unlike `v5.2` (which used `ddof=1` over models-only and reported `±` as 95% CI), `analyze_v5_4_unified_c7.py` computes `sd_map` including Real with `ddof=0` and reports `±` as raw SD across the 12 runs (`SameTpl D_MAD` and `D_NoTimm` are computed on `SameTpl`). Furthermore, `C4–C7` receive the held-out folio's Currier `A/B` label as side information, whereas `2c`, `3`, `5`, `6`, `7`, and `11 (C3b)` do not.

- **Real `Fold0 <-> Fold1` Cross-Fold Floor**:
  - `UNIV (7 metrics)`: `D_SD = 1.190`, `D_MAD = 1.497`, `D_NoTimm = 1.277`
  - `VOY (11 metrics)`: `D_SD = 1.293`, `D_MAD = 1.911`, `D_NoTimm = 1.671`

#### `UNIV` (7 metrics — All Columns Restored 1-to-1)

| Model | SameTpl `D_SD` | CrossFld `D_SD` | SameTpl `D_MAD` | `D_NoTimm` | MeanRk |
|---|---:|---:|---:|---:|---:|
| 14. C6 Tempered C5 + RepBrake | 1.299 ± 0.477 | **1.184 ± 0.466** (#1) | 1.579 ± 0.614 | 1.528 | 4.14 |
| **15. C7 Clean-Hapax + SparseBi** | 1.219 ± 0.540 | **1.186 ± 0.493** (#2) | 1.510 ± 0.681 | 1.397 | 4.86 |
| 11. C3b Pooled OpenVocab | **0.845 ± 0.285** | 1.245 ± 0.381 (#3) | **1.070 ± 0.250** | **0.978** | 4.29 |
| 12. C4 Lang-A/B OpenVocab | 1.176 ± 0.576 | 1.460 ± 0.630 | 1.500 ± 0.675 | 1.259 | **3.57** |
| 13. C5 Coupled + 1-Char + Pend | 1.246 ± 0.298 | 1.486 ± 0.406 | 1.441 ± 0.414 | 1.543 | 6.29 |
| 5. B2 Word-Markov+Drift | 1.850 ± 0.469 | 1.676 ± 0.236 | 2.324 ± 0.626 | 2.055 | 6.00 |
| 3. Line-Reset Markov (Base) | 1.948 ± 0.300 | 1.897 ± 0.503 | 2.319 ± 0.394 | 2.293 | 5.14 |
| 7. Timm-Schinner Official (JAR) | 1.816 ± 0.115 | 1.936 ± 0.124 | 4.070 ± 0.156 | 3.639 | 6.29 |
| 2c. Verse-1to1 Codebook (Dante) | 1.899 ± 0.274 | 2.043 ± 0.576 | 3.599 ± 0.298 | 2.147 | 6.86 |
| 6. Naibbe v2 Official (Dante) | 2.234 ± 0.647 | 2.384 ± 0.442 | 4.418 ± 0.588 | 2.509 | 7.57 |

#### `VOY` (11 metrics — All Columns Restored 1-to-1)

| Model | SameTpl `D_SD` | CrossFld `D_SD` | SameTpl `D_MAD` | `D_NoTimm` | MeanRk |
|---|---:|---:|---:|---:|---:|
| **15. C7 Clean-Hapax + SparseBi** | 1.346 ± 0.433 | **1.202 ± 0.346** (#1) | 1.922 ± 0.732 | 1.729 | **3.91** |
| 11. C3b Pooled OpenVocab | **1.206 ± 0.262** | 1.280 ± 0.348 (#2) | 1.703 ± 0.595 | 1.581 | 4.27 |
| 14. C6 Tempered C5 + RepBrake | 1.524 ± 0.470 | 1.376 ± 0.468 (#3) | 2.120 ± 0.738 | 1.998 | 4.00 |
| 12. C4 Lang-A/B OpenVocab | 1.321 ± 0.432 | 1.674 ± 0.430 | **1.618 ± 0.729** | **1.521** | **3.91** |
| 13. C5 Coupled + 1-Char + Pend | 1.355 ± 0.315 | 1.733 ± 0.427 | 1.832 ± 0.552 | 1.790 | 5.27 |
| 5. B2 Word-Markov+Drift | 1.823 ± 0.390 | 1.757 ± 0.349 | 2.689 ± 0.625 | 2.189 | 6.09 |
| 3. Line-Reset Markov (Base) | 1.943 ± 0.313 | 1.847 ± 0.429 | 2.587 ± 0.614 | 2.458 | 5.64 |
| 2c. Verse-1to1 Codebook (Dante) | 2.048 ± 0.187 | 2.085 ± 0.387 | 4.127 ± 0.171 | 2.397 | 6.73 |
| 6. Naibbe v2 Official (Dante) | 2.294 ± 0.418 | 2.430 ± 0.249 | 4.707 ± 0.381 | 2.655 | 8.00 |
| 7. Timm-Schinner Official (JAR) | 2.811 ± 0.854 | 2.497 ± 0.452 | 5.686 ± 1.219 | 4.604 | 7.18 |

### 2.3 Currier Language A vs Language B Out-of-Sample Check (Stitched 2-Fold `C7`)

| Corpus | Types | `h2` | Heaps | `L_TVD` | `TF2_Z` | `WF_d1` | `WF_d3` | `WF_d10` | `L1L` | `y->qo` | `CoreMI` | `ch/sh` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lang A Real | 3550 | 2.159 | 0.764 | 0.271 | +5.02 | +0.0117 | +0.0078 | +0.0041 | 1.50 | +0.792 | +0.0291 | 0.738 |
| Lang A `C7` | 2913 | 2.169 | 0.715 | 0.293 | +3.32 | +0.0086 | +0.0038 | +0.0030 | 1.32 | +0.685 | +0.0375 | 0.843 |
| Lang B Real | 5333 | 2.009 | 0.736 | 0.470 | +5.95 | +0.0077 | +0.0080 | +0.0086 | 1.25 | +1.672 | +0.0411 | 0.614 |
| Lang B `C7` | 4716 | 1.936 | 0.704 | 0.501 | +1.54 | +0.0127 | +0.0042 | +0.0009 | 1.54 | +1.686 | +0.0348 | 0.531 |

### 2.4 12 Strictly Never-Tuned Structural Diagnostics (`C5 -> C6 -> C7_noBi -> C7`)

| Metric | Real | `C5` | `C6` | `C7_noBi` | **`C7`** | `C7 - Real` |
|---|---:|---:|---:|---:|---:|---:|
| Word Length Mean (chars) | 5.365 | 5.465 | 5.831 | 5.580 | **5.572** | +0.206 |
| Word Length SD (chars) | 1.845 | 1.743 | 1.887 | 1.782 | **1.771** | -0.074 |
| Word Length Histogram TVD (1..15) | 0.0000 | 0.0447 | 0.1051 | 0.0533 | **0.0525** | +0.0525 |
| Top-10 Word Coverage (%) | 11.47 | 15.70 | 10.23 | 13.17 | **14.28** | +2.81 |
| Top-50 Word Coverage (%) | 30.43 | 38.11 | 25.47 | 31.88 | **33.65** | +3.21 |
| Hapax Legomena (% of Types) | **71.49** | 59.50 | 59.35 | 59.84 | **59.28** | **-12.22** |
| Zipf Slope (ranks 5..500) | -0.961 | -1.057 | -0.887 | -0.966 | **-0.991** | -0.031 |
| Exact Consecutive Repeat `d=1` (%) | 0.900 | 1.660 | 0.391 | 0.860 | **0.706** | -0.194 |
| Exact Skip-1 Repeat `d=2` (%) | 1.016 | 1.464 | 0.644 | 0.862 | **1.046** | +0.029 |
| `P1_Start` `p/f`-Initial (%) | 51.34 | 51.63 | 52.05 | 52.90 | **51.06** | -0.28 |
| Regular Line-End `-m` (%) | 16.69 | 14.84 | 15.51 | 15.35 | **15.45** | -1.25 |
| Paragraph-Final `Pend_Last -m` (%) | 9.05 | 9.05 | 7.78 | 6.22 | **6.93** | -2.12 |

### 2.5 Held-Out 2-Fold Folio-Level Discriminators (`Naive Bayes` & `L2 TF-IDF Logistic Regression`)

*(Retracted as primary separability metric; retained solely for auditability — see Section 2.6 for sign-flip-free audit.)*

#### (a) Original Naive Bayes Discriminator (Apples-to-Apples Tracking)

| Target | `word` Acc / AUC (`|AUC-0.5|`) | `word_bigram` Acc / AUC (`|AUC-0.5|`) | `char3` Acc / AUC (`|AUC-0.5|`) |
|---|---|---|---|
| `C4` (v5.0 reference) | — | — | 99.5% / 0.9999 (`0.4999`) |
| `C5` (v5.1 reference) | 18.4% / 0.1025 (`0.3975`) | 65.9% / 0.7442 (`0.2442`) | 61.5% / 0.6532 (`0.1532`) |
| `C6` (v5.2) | 33.1% / 0.0727 (`0.4273`) | 60.5% / 0.7865 (`0.2865`) | 66.2% / 0.7211 (`0.2211`) |
| `C7_noBi` (ablation) | 18.9% / 0.0546 (`0.4454`) | 63.7% / 0.7082 (`0.2082`) | 61.5% / 0.6278 (`0.1278`) |
| **`C7` (v5.4)** | 17.9% / 0.0514 (`0.4486`) | **36.0% / 0.3332 (`0.1668`)** | **57.1% / 0.5985 (`0.0985`)** |

#### (b) Upgraded L2-Regularized TF-IDF Logistic Regression Discriminator (Cross-Fold — Affected by Sign-Flip)

| Target | `word` Acc / AUC | `word_bigram` Acc / AUC | `char3` Acc / AUC | `combined` (word+bi+char3) Acc / AUC |
|---|---|---|---|---|
| `C5` (v5.1) | 45.3% / 0.4136 | 72.8% / 0.7856 | 55.1% / 0.5839 | 52.7% / 0.5372 |
| `C6` (v5.2) | 53.4% / 0.5393 | 71.3% / 0.7996 | 60.0% / 0.6539 | 57.4% / 0.6343 |
| `C7_noBi` (ablation) | 44.4% / 0.3619 | 71.1% / 0.7715 | 53.9% / 0.5694 | 52.0% / 0.4969 |
| **`C7` (v5.4)** | 37.0% / 0.3242 | 45.8% / 0.4225 | 51.5% / 0.5271 | 43.6% / 0.4209 |

### 2.6 Sign-Flip-Free Discriminator Audit (`v5.4b`, `logs/run_v5_4b_discriminator_audit.log`, `87.4s`)

*(Methodological self-audit)*: In Section 2.5, training a discriminator on `Fold 0` (`Real_Fold0` vs `Syn_Fold0` trained on `Fold 1`) learns `Fold0 - Fold1` lexical differences, which **invert sign** when tested on `Fold 1` (`Real_Fold1` vs `Syn_Fold1` trained on `Fold 0`), artificially depressing `AUC` toward `0.50` or `< 0.50`. To eliminate this sign-flip artifact while keeping zero generator leakage, [`analyze_v5_4b_discriminator_audit.py`](analyze_v5_4b_discriminator_audit.py) runs **5-fold folio-grouped CV strictly within each held-out fold** (`Fold 0` alone and `Fold 1` alone, averaged):

| Model | `word` Acc / AUC | `word_bigram` Acc / AUC | `char3` Acc / AUC | `combined` Acc / AUC |
|---|---:|---:|---:|---:|
| `C4` (v5.0) | 99.7% / 0.9992 | 81.7% / 0.8809 | 99.7% / 1.0000 | 99.7% / 1.0000 |
| `C5` (v5.1) | 93.3% / 0.9843 | 78.5% / 0.8590 | 92.6% / 0.9756 | 95.5% / 0.9930 |
| `C6` (v5.2) | 96.8% / 0.9964 | 75.2% / 0.8370 | 92.4% / 0.9752 | 97.3% / 0.9951 |
| `C7_noBi` (ablation) | 95.8% / 0.9919 | 74.3% / 0.8270 | 90.8% / 0.9673 | 96.5% / 0.9891 |
| **`C7` (v5.4)** | **93.5% / 0.9851** | **72.7% / 0.8118** | **92.6% / 0.9655** | **96.2% / 0.9887** |

Top `C7` residual features (Fold 0 within-fold CV):
- `word`: More REAL `or(+1.00), chor(+0.92), shey(+0.76), dy(+0.57), cheor(+0.25)` vs More SYN `dchy(-0.71), oty(-0.69), qoky(-0.68), dchor(-0.42), oky(-0.30)`.
- `word_bigram`: More REAL `chol chol(+0.40), chor chol(+0.31), s or(+0.29)` vs More SYN `daiin daiin(-0.95), daiin chy(-0.63), daiin ckhy(-0.40)`.
- `char3`: More REAL `hek(+0.69), om (+0.41), ody(+0.33)` vs More SYN `kal(-0.81), ly (-0.70), oka(-0.60), hai(-0.53)`.

---

## 3. Interpretation, Caveats & Scientific Conclusions (Revised Post-Peer Review)

*(Separated strictly from the measured facts in Section 2.)*

1. **Best Overall Cross-Fold Composite Fit, With Explicit Residuals**: `C7` achieves #1 on Fair Cross-Fold `VOY (11 metrics)` (`1.202 ± 0.346`, vs Real Floor `1.293` and `C3b 1.280`) and #2 (within `0.002` of `C6`) on Cross-Fold `UNIV` (`1.186 ± 0.493` vs Floor `1.190`), decisively outperforming all published external baselines (`Naibbe v2`, `Timm-Schinner`, `Verse-1to1`, `Line-Reset Markov`, `B2`). However, `C7` does **not** achieve full individual-metric parity: it ranks #3–#4 on `SameTpl D_MAD` and `D_NoTimm` (behind `C3b`/`C4`), and retains measurable residuals on `Types` (`4,073 vs 4,764`), `Heaps` (`0.718 vs 0.763`), `TF2_Z` (`+2.58 vs +6.29`), `WF_d10` (`+0.0030 vs +0.0073`, Lang B `+0.0009 vs +0.0086`), and `Hapax%` (`59.28% vs 71.49%`).
2. **Correction of Cross-Fold Discriminator Sign-Flip & True Remaining Separability**:
   - The near-chance scores in Section 2.5 (`char3 51.5%`, `word_bigram 45.8%`, `combined 43.6%`) are **retracted as an evaluation artifact** caused by cross-fold `(Fold0 - Fold1)` polarity inversion (which also affected v5.0–v5.2 NB scores).
   - Under the polarity-consistent Within-Fold 5-Fold CV audit (Section 2.6), `bigram` AUC (`0.8809 -> 0.8590 -> 0.8370 -> 0.8270 -> 0.8118`) and `char3` AUC (`1.0000 -> 0.9756 -> 0.9752 -> 0.9673 -> 0.9655`) improve monotonically from `C4` to `C7`, while `word` AUC (`0.9851`) and `combined` Acc (`96.2%`) remain near `C5` (`0.9843` / `95.5%`). Note that this within-fold score still combines cross-fold section shift (`Real_Fold0` vs `Real_Fold1`) with true generator error (decomposed explicitly in `v5.5`).
3. **Implementation & Experimental Caveats**:
   - `C7`'s architectural constants (`rep_brake=0.70`, `bigram_mix=1.0`, `cnt>=3`, `PMI>1.0`) were set adaptively after `v5.3` full-corpus diagnosis; `sample_clean_novel_core` checks `^pref+cc` but not the core-suffix `char3` junction (`^pref+cc+suf$`); and `lex_bigrams` excludes `a == b` exact repeats (explaining residual `chol chol` / `shol shol` in `v5.4b`).
4. **Observational Equivalence / Non-Identifiability**:
   - Achieving top performance on aggregate Voynich summary statistics with a coupled slot-drift + sparse-bigram generator proves **statistical sufficiency** for those summary statistics, **not historical or linguistic necessity**. The observed statistical structure remains observationally compatible with both (a) a non-semantic combinatorial/slot-drift production process with scribal habits and (b) a natural, abbreviated, or encoded language with rigid morphological templates and local lexical persistence.
