# Phase v8.5 Pre-Registered Experiment Plan: Folio-Level Overdispersion (Block A) & Generation-Compression Unified MDL (Block B)

- **Repository / Branch**: `shin19940304/ms408-lab` / `feat/v8-5-folio-dispersion-and-unified-mdl` (branched from `feat/v8-4-s1-residual-and-mdl` at `b02e05a`)
- **Primary Corpus**: `ZL3b-n.txt` (strictly read-only; pre/post SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`)
- **Determinism & Resource Constraints**:
  - `SEED = 42`, `PYTHONHASHSEED = 42`
  - Single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`)
  - 2 CPUs (`ProcessPoolExecutor(max_workers=2)`), `< 600s` per script
  - Mandatory active held-out poison-canary zero-leakage test (`100.000%` bit-identical tokens under test-folio overwrite)
  - Strict separation of measured facts from hypothetical interpretations; 1-to-1 report-to-log numeric parity.

---

## 1. Motivation & Audited Anchors from Phase v8.4 / v8.4-r

1. **Block A Anchor (Scribe-1 `char3` Residual)**:
   - H1 (labels / rare words) and H3 (inter-quire drift: discriminator-free pure held-out cross-entropy difference `-0.134 b/t = -1.04%`, 9x smaller than Scribe 2's `-1.131 b/t`) are cleanly refuted.
   - `98.7%` of Scribe 1's `char3` detection AUC (`65.6%`, `AUC = 0.833`) arises from **folio-level binary presence/absence** (`Binary AUC = 0.822` vs `L1 Rate AUC = 0.575`).
   - Synthetic Scribe-1 folios smear `21 / 22` Top `SYN+` common trigrams (`eod +33f`, `eol +25f`, `eor +21f`, `eey +20f`, `oda/heo/^sa +18f`, `oke +17f`) across a mean of **`+12.6` extra folios**, cutting cross-folio Fano overdispersion from **`4.71` (Real) to `3.01` (Syn)**.
2. **Block B Anchor (Unified Two-Part MDL)**:
   - Adding 1 scalar hierarchical-backoff smoothing parameter (`lam = 0.10–0.15`) to `Compact-lambda @ <= 2,186` slashes hard zeros `40.1% -> 0.8–2.2%`, achieving **`18.415 b/t`** (multi-stratum, beating `AddLogLin-Smooth Top-0` `19.064` and `C-S2` `21.693`) and **`13.492 b/t`** (matched 1-stratum, beating Dante-204f `14.766`, Pliny-107f `23.696`, and `Char 4-gram` `14.359`), sitting only **`+0.550 b/t`** above `Char 3-gram` (`12.942 b/t`).
   - However, in v8.4-r, hierarchical smoothing `lam` was applied **only at MDL scoring time**, not inside the generator itself.

---

## 2. Unified Model Architecture: `Compact-DM-Smooth`

To simultaneously solve folio-level under-dispersion (Block A) and unify generation with compression (Block B), we define a **single, strictly normalized next-token probability model** `Compact-DM-Smooth(lam, alpha_p, alpha_m, alpha_s, alpha_w)` whose `sample_folio()` and `score_folio()` execute the **exact same probability distribution** $P(w_t \mid \text{ctx}_t, h_{<t})$ with zero discrepancy:

1. **1-Parameter Smooth Hierarchical Backoff ($\lambda \in [0, 1)$)**:
   - Every conditional morphological table (prefix $p$, template/none $T$, free core atom chain $m_k$, suffix $s$) interpolates recursively down its hierarchy to uniform $1 / |\mathcal{U}|$:
     $$P_{\text{base}}(x \mid \text{ctx}) = (1 - \lambda) P_{\text{level}_0}(x \mid \text{ctx}) + \lambda P_{\text{parent}}(x \mid \text{ctx})$$
   - Used identically in **both** sampling (Block A & B) and probability scoring (Block B).

2. **Exact Folio-Level Overdispersion via Sequential Dirichlet-Multinomial (Polya Urn)**:
   - Because $\theta_f \sim \text{Dir}(\alpha \cdot \mathbf{p})$ marginalized over a folio is **mathematically identical** (by exchangeability) to a sequential Polya Urn predictive distribution, we maintain per-folio running counts $c_f(\cdot)$ (reset at the start of each folio, zero extra per-folio latent parameters to transmit!):
     $$P_{\text{DM}}(x \mid \text{ctx}, h_{<t}) = \frac{\alpha_k \cdot P_{\text{base}}(x \mid \text{ctx}) + c_f(x)}{\alpha_k + N_f}$$
   - **Strict Kraft Normalization**: $\sum_{x \in \mathcal{U}_k} P_{\text{DM}}(x \mid \text{ctx}, h_{<t}) = \frac{\alpha_k \cdot 1 + N_f}{\alpha_k + N_f} = 1.0$ identically at every token step.
   - **Hierarchical Dispersion Levels** (ablation-tested systematically):
     - **Part-Level Polya Urn (`DM-Part`)**:
       - Prefix $p$: concentration $\alpha_p$
       - First core atom $m_0$ & template $T$: concentration $\alpha_m$ (tracks both `m0` and template `ms` within the folio)
       - Suffix $s$: concentration $\alpha_s$
       - Directly creates folio-specific concentration of stem/core/suffix families (`oke, eol, eod, eor, eey, oda, heo`) while leaving unchosen families at `0` on other pages.
     - **Word-Level Polya Urn (`DM-Word`)**:
       - Outer word-level cache with concentration $\alpha_w$:
         $$P_{\text{unified}}(w_t \mid \text{ctx}_t, h_{<t}) = \frac{\alpha_w \cdot P_{\text{morph/lex}}(w_t \mid \text{ctx}_t, h_{<t}) + c_f(w_t)}{\alpha_w + N_f}$$
       - Captures folio-level word recurrence (burstiness) while preserving exact Kraft normalization and zero per-folio parameter transmission cost.
     - **Full Unified (`DM-Full`)**: Combines `DM-Part` + `DM-Word` (at most `4` dispersion scalars + `1` smoothing scalar = `5` total scalars, explicitly charged $\frac{5}{2}\log_2(N_{\text{train}})$ bits in $L_{\text{model}}$).
     - Note: To keep generation and scoring 100% identical, `Compact-DM-Smooth` replaces ad-hoc generation-only heuristics (`fav_m`, `wave_mults`, `p_echo`, `rep_brake`) with the unified Polya Urn + `loc_m` dynamics in Block B, while Block A also compares adding `DM` on top of the standard `Compact-lambda` generator (with and without `wave_mults`) to isolate the exact contribution of folio overdispersion.

3. **Mandatory Self-Consistency & Integrity Checks**:
   - **Kraft Inequality Verification**: Explicit sum $\sum_w P(w \mid \text{ctx}, h_{<t}) \le 1.0$ verified numerically on held-out contexts.
   - **Generator-Scorer Identity Check**: Verify that `sample_folio` draws from the exact same conditional probabilities computed by `score_folio` (chi-squared / TVD check on 20,000 draws from fixed context).
   - **Active Poison-Canary Zero-Leakage Check**: Overwrite Fold-0 test folios with `qokedy/daiin` and assert `100.000%` bit-identical trained parameters, generated tokens, and `L_model` bits.

---

## 3. Block A: Scribe-1 Folio Overdispersion & `char3 < 60%` Breakthrough (`scripts/analysis/analyze_v8_5a_folio_dispersion.py`)

### 3.1 Experimental Grid & Ablations (Quire-Disjoint `GKF(5)`)
1. **Budgets**: Both `Compact-lambda @ <= 4,493` and `@ <= 2,186`.
2. **Pre-Registered Dispersion Configurations** (evaluated first on Seed-0 ablation sweep, then Top configs + Baselines on full **3-seed `GKF(5)`**):
   - `A0_base`: Standard `Compact-lambda` (reproducing v8.4 anchor: S1 `char3 ~ 65.6%`, `ALL comb ~ 58–61%`).
   - `A1_dm_part`: Part-level Polya Urn (`alpha_p, alpha_m, alpha_s` in `{30, 15, 8}`), no word cache (`alpha_w = inf`).
   - `A2_dm_word`: Word-level Polya Urn (`alpha_w` in `{60, 30, 15}`), no part Polya Urn.
   - `A3_dm_full`: Combined `DM-Part` + `DM-Word` (e.g., `(alpha_p, alpha_m, alpha_s, alpha_w)` = `(15, 10, 15, 30)`, `(10, 6, 10, 20)`, `(8, 5, 8, 15)`).
   - `A4_unified_clean`: Fully unified `Compact-DM-Smooth` (no ad-hoc `wave_mults/p_echo/fav_m`, exact match to Block B scorer) at optimal `(lam, alpha_part, alpha_w)`.
3. **Diagnostic Metrics on Scribe 1 (`112` folios)**:
   - `GKF(5)` `char3`, `combined`, `word`, `word_bigram`, `pos_ent`, and `AUC` (overall + `S1 / S2 / S3`).
   - **Top-22 `SYN+` Trigram Dispersion Audit**: Mean `dDF` (`Syn DF - Real DF`, baseline `+12.6` folios) and mean Fano factor (`Real 4.71` vs `Syn 3.01`), plus individual values for `eod, eol, eor, eey, oda, heo, ^sa, oke`.
   - **Mechanism Split**: S1 `char3` `Binary AUC` (baseline `0.822`) vs `L1 Rate AUC` (baseline `0.575`).
4. **Natural-Language Gate (`Clean Dante Italian`, `204f, 31,893 tok`, Italian-native decomp)**:
   - Run the exact same winning `Compact-DM` configurations on Clean Dante Italian under **3-seed `GKF(5)`** (`apply_voynich_gal=False`) to confirm natural language remains `>= 95.0%` detectable (no gaming of the discriminator).

### 3.2 Pre-Registered Block A Decision Gates
- **PASS**: Under 3-seed Quire-Disjoint `GKF(5)`, S1 `char3 < 60.0%` (and `S1 char3 AUC < 0.70`), overall `combined < 58.0%` (mid-50s), Top-22 `SYN+` mean `|dDF| <= 6.0` folios, AND Clean Dante Italian `combined >= 95.0%`.
- **PARTIAL**: S1 `char3` drops by `>= 3.0pp` and `|dDF|` drops substantially while Dante stays `>= 95.0%`, but S1 `char3` remains `>= 60.0%`.
- **FAIL**: S1 `char3` drops `< 2.0pp`, OR Clean Dante Italian falls `< 95.0%`.

---

## 4. Block B: Complete Generation-Compression Unification & MDL `< 12.94 b/t` Showdown (`scripts/analysis/analyze_v8_5b_unified_mdl.py`)

### 4.1 Simultaneous Evaluation of the Identical Single Model
Using the exact same `Compact-DM-Smooth(lam, alpha_p, alpha_m, alpha_s, alpha_w)` for **both** `sample_folio` (discriminator evaluation) and `score_folio` (two-part MDL evaluation) under Quire-Disjoint `GKF(5)` (`eps_esc = 1e-3`, BIC `0.5 * log2(N_train)` per continuous scalar + exact combinatorial zero-mask bits):

1. **Trade-Off Curve (`lam` Sweep)**:
   - Fix budgets `@ <= 2,186` and `@ <= 4,493`, sweep `lam in {0.00, 0.01, 0.02, 0.05, 0.10, 0.15}` for both `Base-Smooth` (no DM) and `DM-Full` (with folio overdispersion).
   - Measure simultaneously at every `lam`:
     - Generation realism: `ALL comb`, `ALL char3`, `S1 char3`, `S1 char3 AUC` (`GKF(5)`).
     - Multi-stratum MDL: `Data`, `Model BIC`, `Total MDL (b/t)`, `Zero%`.
     - Matched 1-stratum MDL: `Data`, `Model BIC`, `Total MDL (b/t)`, `Zero%`.
2. **`Char 3-gram` (`12.942 b/t`) Showdown & Natural-Language MDL Controls**:
   - Compare 1-stratum `Compact-DM-Smooth @ <= 2,186` directly against:
     - Voynich `Char 3-gram` (`12.942 b/t`), `Char 4-gram` (`14.359 b/t`), `Word Unigram`.
     - Clean Dante Italian (`204f, 31,893 tok`, 1-stratum `Compact-DM-Smooth @ <= 2,186`) to verify Voynich's structural compression advantage persists under folio overdispersion (`Voynich << Dante`).
     - Clean Pliny Latin (`107f, 8,994 tok`) vs Voynich S1 (`112f, 9,758 tok`) and S2 (`45f, 9,707 tok`).
3. **MDL Component Decomposition**:
   - Quantify the exact `Data bits/token` gain attributable to (i) smoothing `lam`, (ii) `DM-Part` folio overdispersion, and (iii) `DM-Word` folio overdispersion, alongside the tiny `Model BIC` cost (`~0.001 b/t` for 5 scalars).

### 4.2 Pre-Registered Block B Decision Gates
- **UNIFIED WIN**: A **single identical model** (`sample == score`) simultaneously achieves (i) 1-stratum `Total MDL < 12.942 b/t` (beating `Char 3-gram`), (ii) Voynich `Total MDL < Dante Total MDL`, and (iii) `ALL comb <= 60.0%` (with `S1 char3 < 60.0%`).
- **MDL WIN / TRADE-OFF**: `Total MDL < 12.942 b/t` is achieved, but optimal `lam` for MDL differs from optimal `lam` for generation realism.
- **NOT YET**: Unified model remains `>= 12.942 b/t`.

---

## 5. Deliverables
1. Pre-registered plan: `docs/planning/v8_5_experiment_plan.md` (this document)
2. Unified model & Block A/B scripts + 1-to-1 logs:
   - `scripts/core/compact_dm_smooth.py` (clean shared module for exact unified `Compact-DM-Smooth` sampler + scorer + Kraft & self-consistency checks)
   - `scripts/analysis/analyze_v8_5a_folio_dispersion.py` $\leftrightarrow$ `logs/run_v8_5a_folio_dispersion.log`
   - `scripts/analysis/analyze_v8_5b_unified_mdl.py` $\leftrightarrow$ `logs/run_v8_5b_unified_mdl.log`
3. Scholarly report: `docs/reports/voynich_v8_5_folio_dispersion_and_unified_mdl_report.md`
4. Interactive Newspaper HTML (Issue #26) & Archive update: `scripts/newspaper/newspaper_v8_5.py`, `reports/voynich_news_v8_5.html`, `reports/voynich_newspaper_archive.html` (plus standalone `.html` artifact for preview)
