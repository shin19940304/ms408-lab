# Voynich Manuscript (`ZL3b-n.txt`) v5.2 Verification Report: Tempered Coupled Grammar + Repeat Brake (`C6`)

- **Script**: [`analyze_v5_2_calibrated_c6.py`](analyze_v5_2_calibrated_c6.py)
- **Execution Log**: [`logs/run_v5_2_calibrated_c6.log`](logs/run_v5_2_calibrated_c6.log) (1-to-1 match; elapsed `422.3s`)
- **Environment**: Python `3.12.16` (Linux x86_64), `numpy=2.5.5`, `scipy=1.18.1`
- **Protocol**: `SEED=42`, 6-leaf block 2-fold CV (`SEEDS_PER_FOLD=6`, 12 runs/model), symmetric `n_shuf=60`, `ZL3b-n.txt` read-only (`3,996` lines, `31,893` tokens, `0` ambiguity retries).

---

## 1. Objective & Model Specification (`C5` -> `C6`)

In v5.1, `C5` (coupled `prefix -> core` + 1-char token class + paragraph-final `Pend_Last` grammar) reduced the held-out `char3` Naive Bayes discriminator from `99.5%` (`AUC 0.9999`, `C4`) to `61.5%` (`AUC 0.6532`), but introduced three calibrated trade-offs:
1. Vocabulary contraction (`Types = 3,583` vs Real `4,764`; `Top-10% = 15.70%` vs `11.47%`).
2. Excess consecutive exact repetition (`d=1` repeat `1.660%` vs Real `0.900%`, producing synthetic bigram artifacts `daiin daiin`, `okaiin okaiin`).
3. Higher composite distance on `UNIV` (`CrossFld D_SD = 1.316` vs `C3b 1.102`).

`C6` extends `C5` with two minimal, TRAIN-only-tuned mechanisms:
1. **Distribution Tempering (`temp < 1.0`)**: Applies `probs ** temp` to `prefix -> core` and `suffix` sampling distributions to flatten head concentration and restore vocabulary diversity.
2. **Consecutive Repeat Brake (`rep_brake`)**: Multiplies the probability of exact immediate repetition (`w_t == w_{t-1}`) by `rep_brake` (`< 1.0`).

### 1.1 Fresh TRAIN-Only Hyperparameter Selection (`C6`)

- **Fold 0 -> Fold 1**:
  - Lang A (`val=0.932`): `slot_drift_alpha=1.2, fol_slot_alpha=0.4, decay=0.94, p_lex_reuse=0.02, core_mix=0.85, p_new_core=0.16, temp=0.85, rep_brake=0.45`
  - Lang B (`val=1.475`): `slot_drift_alpha=1.2, fol_slot_alpha=0.8, decay=0.94, p_lex_reuse=0.0, core_mix=0.85, p_new_core=0.16, temp=0.75, rep_brake=0.45`
- **Fold 1 -> Fold 0**:
  - Lang A (`val=1.312`): `slot_drift_alpha=1.2, fol_slot_alpha=0.4, decay=0.94, p_lex_reuse=0.0, core_mix=0.85, p_new_core=0.22, temp=0.75, rep_brake=0.45`
  - Lang B (`val=0.967`): `slot_drift_alpha=1.2, fol_slot_alpha=0.8, decay=0.94, p_lex_reuse=0.02, core_mix=0.85, p_new_core=0.22, temp=0.85, rep_brake=0.45`

---

## 2. Measured Facts (1-to-1 with `logs/run_v5_2_calibrated_c6.log`)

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
| **14. C6 Tempered C5 + RepBrake (tuned)** | **4768** | **2.186** | **0.726** | **0.3989** | **+16.10** | **-0.00289** | **+0.0123** | **+0.0063** | **+0.0039** | **1.53** | **+1.423** | **+0.0257** | **0.707** |

### 2.2 Composite Distances (`UNIV` 7 metrics & `VOY` 11 metrics)

- **Real `Fold0 <-> Fold1` Cross-Fold Floor**:
  - `UNIV (7 metrics)`: `D_SD = 1.049`, `D_MAD = 1.496`, `D_NoTimm = 1.121`
  - `VOY (11 metrics)`: `D_SD = 1.233`, `D_MAD = 2.769`, `D_NoTimm = 1.924`

#### `UNIV` (7 metrics)

| Model | SameTpl `D_SD` | CrossFld `D_SD` | SameTpl `D_MAD` | `D_NoTimm` | MeanRk |
|---|---:|---:|---:|---:|---:|
| **14. C6 Tempered C5 + RepBrake** | 1.147 ± 0.278 | **1.048 ± 0.271** (#1) | 1.585 ± 0.406 | 1.390 | 3.86 |
| 11. C3b Pooled OpenVocab | 0.750 ± 0.165 | 1.102 ± 0.223 (#2) | 1.041 ± 0.173 | 0.904 | 3.86 |
| 12. C4 Lang-A/B OpenVocab | 1.043 ± 0.335 | 1.288 ± 0.368 (#3) | 1.485 ± 0.453 | 1.138 | 3.14 |
| 13. C5 Coupled + 1-Char + Pend | 1.105 ± 0.177 | 1.316 ± 0.236 (#4) | 1.442 ± 0.282 | 1.422 | 5.71 |
| 5. B2 Word-Markov+Drift | 1.659 ± 0.272 | 1.508 ± 0.138 | 2.315 ± 0.415 | 1.936 | 5.29 |
| 3. Line-Reset Markov (Base) | 1.751 ± 0.173 | 1.707 ± 0.294 | 2.320 ± 0.261 | 2.195 | 4.57 |
| 7. Timm-Schinner Official (JAR) | 1.612 ± 0.068 | 1.717 ± 0.072 | 3.793 ± 0.129 | 3.323 | 5.71 |
| 2c. Verse-1to1 Codebook (Dante) | 1.722 ± 0.158 | 1.848 ± 0.330 | 3.335 ± 0.197 | 2.047 | 6.14 |
| 6. Naibbe v2 Official (Dante) | 2.016 ± 0.372 | 2.144 ± 0.257 | 4.069 ± 0.412 | 2.348 | 6.71 |

#### `VOY` (11 metrics)

| Model | SameTpl `D_SD` | CrossFld `D_SD` | SameTpl `D_MAD` | `D_NoTimm` | MeanRk |
|---|---:|---:|---:|---:|---:|
| 11. C3b Pooled OpenVocab | 1.183 ± 0.195 | **1.207 ± 0.223** (#1) | 2.508 ± 0.744 | 1.830 | 3.73 |
| **14. C6 Tempered C5 + RepBrake** | 1.467 ± 0.301 | **1.317 ± 0.315** (#2) | 3.052 ± 0.782 | 2.261 | 3.55 |
| 12. C4 Lang-A/B OpenVocab | 1.250 ± 0.272 | 1.593 ± 0.263 (#3) | 2.008 ± 0.786 | 1.570 | 3.36 |
| 13. C5 Coupled + 1-Char + Pend | 1.289 ± 0.216 | 1.666 ± 0.295 (#4) | 2.536 ± 0.716 | 1.962 | 4.64 |
| 5. B2 Word-Markov+Drift | 1.706 ± 0.261 | 1.670 ± 0.247 | 3.419 ± 0.794 | 2.318 | 5.27 |
| 3. Line-Reset Markov (Base) | 1.819 ± 0.212 | 1.716 ± 0.280 | 3.431 ± 0.775 | 2.671 | 4.91 |
| 2c. Verse-1to1 Codebook (Dante) | 1.932 ± 0.116 | 1.945 ± 0.227 | 4.880 ± 0.198 | 2.473 | 6.00 |
| 6. Naibbe v2 Official (Dante) | 2.150 ± 0.243 | 2.275 ± 0.159 | 5.384 ± 0.387 | 2.683 | 7.09 |
| 7. Timm-Schinner Official (JAR) | 2.759 ± 0.618 | 2.408 ± 0.338 | 7.745 ± 1.737 | 5.112 | 6.45 |

### 2.3 Currier Language A vs Language B Out-of-Sample Check (Stitched 2-Fold `C6`)

| Corpus | Types | `h2` | Heaps | `L_TVD` | `TF2_Z` | `WF_d1` | `WF_d3` | `WF_d10` | `L1L` | `y->qo` | `CoreMI` | `ch/sh` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lang A Real | 3550 | 2.159 | 0.764 | 0.271 | +5.60 | +0.0114 | +0.0084 | +0.0031 | 1.47 | +0.792 | +0.0303 | 0.730 |
| Lang A `C6` | 3480 | 2.277 | 0.732 | 0.264 | +13.11 | +0.0094 | +0.0047 | +0.0006 | 1.38 | +0.718 | +0.0313 | 0.738 |
| Lang B Real | 5333 | 2.009 | 0.736 | 0.470 | +5.72 | +0.0074 | +0.0078 | +0.0089 | 1.25 | +1.672 | +0.0407 | 0.615 |
| Lang B `C6` | 5639 | 2.043 | 0.736 | 0.513 | +15.63 | +0.0152 | +0.0074 | +0.0060 | 1.64 | +1.585 | +0.0265 | 0.710 |

### 2.4 12 Never-Tuned Structural Diagnostics (Real vs `C5` vs `C6`)

| Metric | Real | `C5` | `C6` | `C6 - Real` |
|---|---:|---:|---:|---:|
| Word Length Mean (chars) | 5.365 | 5.465 | 5.831 | +0.466 |
| Word Length SD (chars) | 1.845 | 1.743 | 1.887 | +0.042 |
| Word Length Histogram TVD (1..15) | 0.0000 | 0.0447 | 0.1051 | +0.1051 |
| Top-10 Word Coverage (%) | 11.47 | 15.70 | 10.23 | -1.24 |
| Top-50 Word Coverage (%) | 30.43 | 38.11 | 25.47 | -4.96 |
| Hapax Legomena (% of Types) | 71.49 | 59.50 | 59.35 | -12.14 |
| Zipf Slope (ranks 5..500) | -0.961 | -1.057 | -0.887 | +0.074 |
| Exact Consecutive Repeat `d=1` (%) | 0.900 | 1.660 | 0.391 | -0.509 |
| Exact Skip-1 Repeat `d=2` (%) | 1.016 | 1.464 | 0.644 | -0.372 |
| `P1_Start` `p/f`-Initial (%) | 51.34 | 51.63 | 52.05 | +0.71 |
| Regular Line-End `-m` (%) | 16.69 | 14.84 | 15.51 | -1.19 |
| Paragraph-Final `Pend_Last -m` (%) | 9.05 | 9.05 | 7.78 | -1.27 |

### 2.5 Held-Out 2-Fold Folio-Level Discriminator (`C5` vs `C6`)

| Target | Feature | 2-Fold Acc | ROC-AUC | `|AUC - 0.50|` | Top More REAL-like Features | Top More SYN-like Features |
|---|---|---:|---:|---:|---|---|
| `C5` | `word` | 18.4% | 0.1025 | 0.3975 | `cheeky(+1.45), chckhey(+1.34), cheo(+1.16)` | `oky(-1.16), okedy(-1.09), dchy(-0.98)` |
| `C5` | `word_bigram` | 65.9% | 0.7442 | 0.2442 | `s aiin(+1.42), chol daiin(+0.88), or aiin(+0.87), chedy qokeey(+0.84)` | `daiin daiin(-1.71), qokaiin okaiin(-1.39), qokedy qokaiin(-1.01)` |
| `C5` | `char3` | 61.5% | 0.6532 | 0.1532 | `^ld(+1.25), hl$(+1.23), chl(+1.20)` | `red(-1.52), kii(-1.51), led(-1.48)` |
| `C6` | `word` | 33.1% | 0.0727 | 0.4273 | `sheol(+1.54), sheckhy(+1.50), cthey(+1.47)` | `okees(-1.25), otaly(-1.11), dchy(-1.08)` |
| `C6` | `word_bigram` | 60.5% | 0.7865 | 0.2865 | `s aiin(+1.42), or aiin(+1.42), chedy qokeey(+1.39), chol daiin(+0.92)` | `qokedy qokedy(-0.05), qokedy qokeedy(+0.00)` |
| `C6` | `char3` | 66.2% | 0.7211 | 0.2211 | `^ar(+0.96), hcp(+0.95), ^ai(+0.92)` | `led(-3.01), oam(-1.81), kii(-1.69)` |

---

## 3. Interpretation & Remaining Falsifiable Residuals

*(Separated strictly from the measured facts in Section 2.)*

1. **Fair Cross-Fold `UNIV` Parity Reached**: On the fair symmetric Cross-Fold `UNIV` benchmark, `C6` achieves `D_SD = 1.048 ± 0.271`, placing **#1 among all 9 models** and matching the Real `Fold0 <-> Fold1` Cross-Fold Floor (`1.049`). On `VOY`, `C6` improves from `C5`'s `1.666` to `1.317` (#2 behind `C3b 1.207`), while simultaneously preserving Currier Lang A/B split calibration (`Lang A ch/sh: 0.738 vs 0.730`, `CoreMI: +0.0313 vs +0.0303`; `Lang B HeapsB: 0.736 vs 0.736`, `y->qo: +1.585 vs +1.672`).
2. **Calibration Gains of Tempering + Repeat Brake**:
   - Vocabulary count (`Types = 4,768 vs 4,764`, `+4` types) and head concentration (`Top-10% = 10.23% vs 11.47%`) are restored without breaking the coupled `prefix -> core` grammar.
   - `rep_brake=0.45` eliminated the synthetic consecutive-repeat bigram artifacts (`daiin daiin -1.71`, `qokaiin okaiin -1.39` in `C5` dropped to `qokedy qokedy -0.05` in `C6`).
3. **Measured Trade-Offs of `C6`**:
   - Global tempering (`temp=0.75..0.85`) inflated the tail of rare long cores/suffixes, increasing mean word length (`5.831 vs 5.365`, `TVD 0.1051` vs `C5 0.0447`) and slightly increasing `char3` discriminability (`|AUC-0.5|`: `0.1532 -> 0.2211`, driven by rare char-Markov artifacts like `led, oam, kii` visible in `f75r` samples such as `shedueol, oxockhhy, yteeytar`).
   - `rep_brake=0.45` slightly over-suppressed exact consecutive repeats (`0.391% vs 0.900%`).
4. **The Three Persistent Structural Residuals (Real Voynich vs `C5`/`C6`)**:
   - **High Hapax Rate (`71.49%` vs `C6 59.35%`) + Moderate `TF2_Z` (`+6.29` vs `C6 +16.10`)**: Real Voynich produces far more single-occurrence words (`TF=1`) and far less folio-local burstiness of `TF >= 2` words than a uniform folio-slot + local-slot drift model.
   - **Real-Only Multi-Word Collocations (`word_bigram` `AUC 0.7865`)**: Even after eliminating synthetic repeat artifacts, Real Voynich contains specific recurring 2-word sequences (`s aiin`, `or aiin`, `chedy qokeey`, `chol daiin`) that slot-level transition models do not generate at Real frequencies.
   - **Sub-Word Core Tail**: Unconstrained char-Markov generation for novel cores (`p_new_core=0.16..0.22`) still leaks non-Voynichese 3-grams (`led, oam, kii`), whereas Real Voynich's novel/hapax words stay tightly inside Voynich orthographic constraints.
