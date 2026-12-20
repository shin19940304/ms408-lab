# Phase v8.4 Pre-Registered Experiment Plan: Scribe-1 / `char3` Residual Dissection (Block A) & Unified MDL Bitstream Comparison (Block B)

- **Repository / Branch**: `shin19940304/ms408-lab` / `feat/v8-4-s1-residual-and-mdl` (branched from `feat/v8-3-controls-and-frontier` at `9b94db9`)
- **Primary Corpus**: `ZL3b-n.txt` (strictly read-only; pre/post SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`)
- **Determinism & Resource Constraints**:
  - `SEED = 42`, `PYTHONHASHSEED = 42`
  - Single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`)
  - 2 CPUs (`ProcessPoolExecutor(max_workers=2)`), `< 600s` per script
  - Mandatory active held-out poison-canary zero-leakage test (`100.000%` bit-identical tokens under test-folio overwrite)
  - Strict separation of measured facts from hypothetical interpretations; 1-to-1 report-to-log numeric parity.

---

## 1. Motivation & Established Anchors from v8.3 / v8.3-r

1. **Natural-Language Gate (Closed — PASS)**: At strictly matched `<= 4,493` all-inclusive parameters, clean single-author Dante Italian (`4,491p`) is detected at `97.0 ± 0.3%` (paired `99.8%`, AUC `0.999`) and Latin-native Pliny (`4,490p`) at paired `98.1 ± 0.8%` (`inner_K=5`: `91.1%`), vs Voynich `61.1–61.5%`.
2. **Compression Frontier & Cliff (Closed — Audited)**: `Compact-lambda` holds `62.7 ± 1.9%` down to `2,186` continuous non-zero simplex parameters (`4,484` S2 / `4,527` S1 full all-table mask-inclusive DoF), followed by an immediate cliff at `2,186 -> 1,500` (`60.0% -> 68.9%`, `+8.9pp` Seed-0; `79.4%` at `1,000`; `90.0%` at `500`).
3. **Additive vs. Multi-Way Showdown (Closed — Audited)**: `AddLogLin + Top-2077` plateaus at `71.2 ± 0.7%` (Carbon Audit `C-S2` exact row-renorm + hard-zero Seed-0: `69.1%`), leaving an unclosed `~9–10pp` structural gap vs `Compact-lambda` (`60.0%` Seed-0).
4. **Two Remaining Open Targets**:
   - **Block A**: Why does `Compact-lambda` (`@ <= 4,493` and `@ <= 2,186`) leave a `~11–13pp` residual above `50%` — specifically Scribe 1 (Language A, `112` folios, `9,758` tokens across `10` quires `A–G, O, Q, S`) at `~57–61%` and overall `char3` at `~64–65%`, while Scribe 2 (Language B, `45` folios, `9,707` tokens) is already near `~50%`?
   - **Block B**: Replace parameter-count debates (non-zero simplex `2,186` vs mask-inclusive `4,484`) with a unified information-theoretic **Minimum Description Length (MDL, bits / token)** ledger combining explicit model description bits (continuous values + exact enumerative support/zero-mask bits) and held-out OOF data codelength (`-log2 P_model(w_t | ctx_t)`).

---

## 2. Block A: Scribe-1 & `char3` Residual Dissection (`analyze_v8_4a_s1_residual.py`)

### 2.1 Descriptive Extraction (Quire-Disjoint `GKF(5)` OOF)
1. Reproduce `Compact-lambda @ <= 4,493` and `Compact-lambda @ <= 2,186` under Quire-Disjoint `GKF(5)` (3-seed anchors + Seed-0 full OOF inspection) and report overall + per-scribe (`Hand 1`, `Hand 2`, `Hand 3`) accuracies (`combined`, `char3`, `word`, `word_bigram`, `pos_ent`, `AUC`).
2. **Top-30 Discriminative `char3` Features**:
   - Extract the top 30 `char3` features by mean `|coef|` across the 5 `GKF(5)` folds for both:
     - (a) Overall 204-folio `char3` classifier, and
     - (b) Scribe-1-only 112-folio `char3` classifier.
   - For each feature, report: fold-mean `coef`, sign consistency across the 5 folds (`x/5`), Real vs Synthetic token-rate ratio, direction (`Real-excess` vs `Syn-excess`), word-position class (`^..` initial / `..$` final / internal), and concrete top example words in `ZL3b-n.txt` vs Synthetic output.
3. **Most Detectable Scribe-1 Folios**:
   - Compute per-folio OOF detection margin (`margin_f = P(real | real_f) - P(real | syn_f)`) and paired accuracy across all 112 Scribe-1 folios (`char3` and `combined`).
   - List the Top-20 most detectable Scribe-1 folios with their quire, illustration section (`H` / `P` / `T`), token count, type-token ratio, label-overlap rate, and top contributing `char3` features.

### 2.2 Pre-Registered Falsification Tests for H1, H2, and H3

| Hypothesis | Mechanism Claimed | Pre-Registered Falsification Tests | Quantitative Support / Refutation Gate |
|---|---|---|---|
| **H1 (Lexical / Topic / Label Concentration)** | Scribe-1 herbal/pharma page-specific words, label-to-body links (`Lf/Lp/Lc/L0`), or within-page word burstiness drive the residual. | **H1-a**: Correlate folio `margin_f` with (i) same-folio label overlap rate, (ii) folio-exclusive word rate (`DF=1` folios), (iii) within-folio word burstiness (repeat rate `>= 2` occurrences).<br>**H1-b**: Counterfactual feature ablation — re-run `char3` and `combined` discriminators after masking/removing (1) label-shared words, (2) within-folio repeated words (`TF_folio >= 2`, keeping first occurrence only), and (3) `DF <= 2` folio-rare words. | **SUPPORTED** if removing/controlling H1 words shrinks Scribe-1 `combined` or overall `char3` excess above `50%` by **`>= 30%`** (at least `-4.0pp` on `char3` or `-3.0pp` on S1).<br>**REFUTED** if residual reduction is `< 15%` (`< 2.0pp`) and correlations are weak/non-significant. |
| **H2 (Local Morphological / Spelling Rule Deficit)** | Scribe-1's uncaptured intra-word 3-char transitions or prefix/core/suffix compatibility rules (missing from `Compact-lambda` tables) drive the residual consistently across all quires. | **H2-a**: Decompose Top-30 `char3` errors by fold-sign consistency (`5/5` or `4/5` folds same sign) and by generator origin (`lex_tables` vs `allow_T` template vs free core assembly `d_m3/d_m2/d_m1` + suffix).<br>**H2-b**: Compare `char3` and Scribe-1 accuracy under **Quire-Disjoint `GKF(5)`** vs **Folio-Random `KF(5)`** (removing quire drift).<br>**H2-c**: Targeted diagnostic ablation — (i) drop Top-30 `char3` features from the classifier to measure how much of `char3` signal is concentrated in those 30 trigrams, and (ii) test whether a train-only Scribe-1 morphological expansion (adding unpruned S1 local 2/3-way rows + expanded `T=160` templates on S1) closes S1 `char3` under both `GKF(5)` and `KF(5)`. | **SUPPORTED** if (i) `>= 80%` of Top-30 `char3` features have consistent sign across `>= 4/5` folds, AND (ii) `>= 70%` of the `char3` / S1 residual survives even under `KF(5)` (folio-random split), AND (iii) S1 morphological expansion measurably reduces `char3` (`>= 2.0pp`).<br>**REFUTED** if residual collapses under `KF(5)` or shows no consistent local trigram deficit. |
| **H3 (Inter-Quire Drift)** | Scribe-1's spelling/part ratios shift across quires (e.g., binding order / early herbal `A–G` vs late pharma/herbal `O, Q, S`), causing systematic OOF mismatch on held-out quires. | **H3-a**: Direct **`GKF(5)` vs `KF(5)`** contrast on identical `Compact-lambda @ <= 4,493` and `<= 2,186` (same seeds, same evaluator).<br>**H3-b**: Compute `char3` Jensen-Shannon divergence (JSD) between each Scribe-1 folio/quire and the `GKF(5)` training pool, test correlation with OOF `margin_f` (Spearman), and test early (`A–G`) vs late (`O, Q, S`) and `H` vs `P` section splits. | **SUPPORTED** if `GKF(5) -> KF(5)` reduces Scribe-1 `combined` or overall `char3` excess above `50%` by **`>= 30%`** (`>= 4.0pp` on `char3` or `>= 3.0pp` on S1) AND train-to-folio `char3` JSD significantly predicts `margin_f` (Spearman `p < 0.01`).<br>**REFUTED** if `GKF(5) - KF(5) < 2.0pp`. |

---

## 3. Block B: Unified MDL Bitstream Comparison (`analyze_v8_4b_mdl_comparison.py`)

### 3.1 Exact Two-Part MDL Definition (bits / token)
For every model family and corpus evaluated under Quire-Disjoint `GKF(5)` (`N_tokens` total held-out tokens):
$$\text{MDL}_{\text{total}} = \text{MDL}_{\text{data}} + \text{MDL}_{\text{model}} = \frac{L_{\text{data}} + L_{\text{model}}}{N_{\text{tokens}}} \quad [\text{bits / token}]$$

1. **Exact OOF Data Codelength $L_{\text{data}}$ (Held-Out Cross-Entropy, bits)**:
   - Every model defines a normalized, zero-leakage next-token probability distribution $P_{\text{model}}^{(k)}(w_t \mid \text{context}_t)$ fit **strictly on TRAIN fold $k$** and evaluated on **HELD-OUT test fold $k$** (`k = 0..4`).
   - Exact probability calculation (marginalizing over lexicon vs. morphological assembly mixture $p_{\text{use\_lex}}(\text{slot})$, template vs. free-chain core generation, and exact row-renormalized / softmax conditional distributions for `AddLogLin` and `C-S2`).
   - **Unified OOV / Zero-Probability Escape Code**: Any token $w_t$ that receives $P_{\text{model}} = 0$ (e.g., an unseen word or a hard-zeroed forbidden combination) is explicitly coded via a uniform escape probability $\epsilon_{\text{esc}} = 10^{-3}$ combined with a universal character-level unigram model (fit on TRAIN fold $k$, with Laplace smoothing over the alphabet + `<E>`), ensuring $\sum_{w} \tilde{P}(w \mid \text{ctx}) = 1$ (valid prefix-free Kraft code) and penalizing false hard-zeros fairly.
   - To verify robustness to the escape rate, report sensitivity across $\epsilon_{\text{esc}} \in \{10^{-2}, 10^{-3}, 10^{-4}\}$ (and optimal per-model $\epsilon^*$).
   - **Zero-Leakage Canary**: Active poison-canary test overwriting Fold-0 test folios with `qokedy/daiin` must produce `100.000%` identical trained parameters and identical `L_model` bits.

2. **Explicit Model Description Length $L_{\text{model}}$ (Continuous + Support/Zero-Mask Bits)**:
   - **Structure / Zero-Mask Bits $L_{\text{mask}}$**: For every sparse table or vocabulary subset selecting $k$ non-zero entries out of a candidate universe of size $M$, charge the exact enumerative combinatorial code:
     $$L_{\text{mask}}(M, k) = \log_2(M + 1) + \log_2 \binom{M}{k} \quad [\text{bits}]$$
     (explicitly covering: 6-slot lexicon word masks, `allow_P/M/S/T` inventories, 1-way support masks `d_m0_p/d_m1/d_s_m1/d_slot_p`, surviving 2/3-way row-key masks + cell support masks, `fast_bi_w` masks, ratio-entry masks, and for `AddLogLin`: cluster assignments + non-zero weight masks + Top-$N$ interaction key masks + 1-way/hard-zero support masks).
   - **Continuous Parameter Bits $L_{\text{param}}$**:
     - Primary metric (**Rissanen / BIC asymptotic precision**): $\frac{d}{2}\log_2(N_{\text{train,stratum}})$ bits per continuous free parameter $d$ in each active stratum.
     - Sensitivity ledgers: fixed `8 bits/param` and `16 bits/param` quantization, plus `1 bit/entry` naive mask upper bound.
   - Report both **Total Active-Ensemble MDL** (all strata required to score the 204-folio corpus, averaged across the 5 folds) and **Single-Stratum MDL** (Scribe 2 alone, Scribe 1 alone, and 1-stratum Dante / Pliny) so multi-stratum overhead is completely transparent.

### 3.2 Models & Corpora Compared Under Unified MDL
1. **Voynich (`204f, 31,893 tok`)**:
   - `Compact-lambda @ <= 4,493`
   - `Compact-lambda @ <= 2,186`
   - `Compact-lambda-Deep @ <= 1,500`
   - `AddLogLin + Top-0` (1-way masked additive baseline)
   - `AddLogLin + Top-2077` (v8.3c softmax patch)
   - `AddLogLin + Top-2077 (C-S2)` (Carbon Audit exact row-renorm + hard-zero)
   - Simple reference baselines: `Word Unigram` (with char backoff) and `Char 3-gram` (Markov order-2).
2. **Natural-Language Controls**:
   - `Clean Dante Italian (204f, 31,893 tok, It-native)`: `Compact-lambda @ <= 4,493` and `@ <= 2,186`, plus `Word Unigram` & `Char 3-gram`.
   - `Clean Pliny Latin (107f, 8,994 tok, Lat-native)` vs `Matched-107f Voynich (107f, 8,994 tok)`: `Compact-lambda @ <= 4,493`, plus `Word Unigram` & `Char 3-gram`.

### 3.3 Pre-Registered Block B Decision Gates
- **MDL-1 (Compression Frontier)**: Does `Compact-lambda @ <= 2,186` achieve lower total `MDL (bits/token)` than `@ <= 4,493` (meaning the pruned parameters did not pay for their description bits), while `@ <= 1,500` worsens total `MDL` (confirming the `2,186` cliff in information-theoretic bits)?
- **MDL-2 (`Compact-lambda` vs `AddLogLin + Top-2077 / C-S2`)**: Does `Compact-lambda` (`@ 2,186` and `@ 4,493`) beat `AddLogLin + Top-2077` and `C-S2` in **both** OOF data codelength (`Data bits/tok`) and total MDL (`Total bits/tok`) even after explicitly charging every single zero-mask bit?
- **MDL-3 (Voynich vs Natural Language)**: Under identical `Compact-lambda @ <= 4,493`, how much lower is Voynich's `Total MDL (bits/token)` and `Data bits/token` compared to Dante Italian (`31,893` tok) and Pliny Latin (`8,994` tok vs matched-107f Voynich)?

---

## 4. Deliverables
1. Pre-registered plan: `v8_4_experiment_plan.md` (this document)
2. Block A script & log: `analyze_v8_4a_s1_residual.py` $\leftrightarrow$ `logs/run_v8_4a_s1_residual.log`
3. Block B script & log: `analyze_v8_4b_mdl_comparison.py` $\leftrightarrow$ `logs/run_v8_4b_mdl_comparison.log`
4. Scholarly report: `voynich_v8_4_s1_residual_and_mdl_report.md`
5. Interactive Newspaper HTML (Issue #24) & Archive update: `newspaper_v8_4.py`, `reports/voynich_news_v8_4.html`, `reports/voynich_newspaper_archive.html` (plus standalone `.html` artifact for direct preview)
