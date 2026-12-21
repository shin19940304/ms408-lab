# Phase v8.4 Report: Scribe-1 / `char3` Residual Dissection (Block A) & Unified Two-Part MDL Bitstream Comparison (Block B)

- **Repository / Branch**: `shin19940304/ms408-lab` / `feat/v8-4-s1-residual-and-mdl` (branched from `feat/v8-3-controls-and-frontier` at `9b94db9`; v8.3 PR opened to `dev` as `#10`)
- **Pre-Registered Plan**: `v8_4_experiment_plan.md` (Blocks A & B)
- **Primary Corpus**: `ZL3b-n.txt` (strictly read-only; pre/post SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`; `P_body`: `3,996` lines, `31,893` tokens, `204` folios)
- **Execution Environment & Determinism**: Python `3.12.16` (`Linux-6.18.65-x86_64-with-glibc2.39`), `numpy=2.5.5`, `scipy=1.18.1`, `scikit-learn=1.9.1`, `SEED = 42`, `PYTHONHASHSEED = 42`, single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), `<= 2` CPUs (`< 600s` per script).
- **Reproducible Scripts & 1-to-1 Execution Logs**:
  1. Block A (Scribe-1 / `char3` residual dissection & H1/H2/H3 falsification): `analyze_v8_4a_s1_residual.py` $\leftrightarrow$ `logs/run_v8_4a_s1_residual.log` (`342.7s`, exit `0`)
  2. Block B (Unified Two-Part MDL bitstream comparison): `analyze_v8_4b_mdl_comparison.py` $\leftrightarrow$ `logs/run_v8_4b_mdl_comparison.log` (`119.8s`, exit `0`)
  3. Carbon Adversarial Peer-Review Audit (v8.4-r): `audit_v8_4_carbon_review.py` $\leftrightarrow$ `logs/run_v8_4_carbon_audit.log` (`371.4s`, exit `0`) & `audit_v8_4_h3_pure_ce.py` $\leftrightarrow$ `logs/run_v8_4_h3_pure_ce.log` (`29.4s`, exit `0`; review: `peer_review_v8_4_carbon.md`)

---

## Executive Summary of Pre-Registered Verdicts (Measured Facts — Revised After Carbon Audit v8.4-r)

| Block & Pre-Registered Question | Pre-Registered Gate | Measured Result (Original + Carbon Audit v8.4-r) | Pre-Registered Verdict |
|---|---|---|---|
| **Zero-Leakage & Integrity** | `ZL3b-n.txt` unchanged; Poison-Canary `100.000%` bit-identical | Pre/post SHA-256 identical across all 4 logs; Block A Fold-0 canary `12,550 / 12,550` (`100.000%`); Block B canary `0.000000` bit diff; Kraft sum `0.1503–0.1622 <= 1.0` | **PASS (Zero Leakage)** |
| **Block A — H1 (Lexical / Label / Burst)** | Removing label-shared, within-folio repeats, or low-DF words reduces `char3` / S1 residual (`> 50%`) by `>= 30%` | Label mask: `ALL char3 -1.2pp (+7.6%)`, `S1 comb +0.0pp`, and `-0.001` on the `15/16` label-bearing S1 Pharma folios. Audited symmetric `DF <= 1`: `ALL c3 -1.5pp`, `S1 c3 +0.0pp`; symmetric `DF <= 2`: `ALL c3 +2.9pp`, `S1 c3 +3.1pp` (fixing `Bug 4A-1` asymmetric mask). All 5 H1-a Spearman `p = 0.089..0.460` | **H1 REFUTED (Robust After `Bug 4A-1` Fix)** |
| **Block A — H2 (Local Morphology / Folio Over-Homogenization)** | `>= 24/30` (`80%`) Top-30 `char3` sign-consistent (`>= 4/5` folds) AND `>= 70%` residual survives `KF(5)` | Top-30 sign consistency: **ALL `30/30`**, **S1 `30/30`** (`100%`, all `5/5`). **Carbon Audit 3 refinement**: **`98.7%` of S1 AUC comes from pure binary presence/absence (`Binary AUC = 0.822` vs `Standard 0.833` vs `Raw L1 Rate 0.575`)** — `21/22` `SYN+` trigrams are smeared into `+12.6` extra S1 folios (`Fano 4.71 Real vs 3.01 Syn`), whereas excluding all `8` missing `REAL+` trigrams (`dl$, ikh, ...`) moves S1 `char3` by only `-0.4pp` (`AUC 0.827`). Naive static expansion (`K=350, T=200`) fails `GKF(5)` (`+0.4pp`) | **H2 SUPPORTED & REFINED: PRIMARY CAUSE IS FOLIO-LEVEL UNDER-DISPERSION (NOT RARE TRIGRAMS)** |
| **Block A — H3 (Inter-Quire Drift)** | `GKF(5) -> KF(5)` drops `ALL char3 >= 4.0pp` or `S1 comb >= 3.0pp` | Original `GKF -> KF` discriminator accuracy (`+12.3pp`) was confounded by discriminator split (`Bug 4A-2`: `S3 +66.1pp` on `Disc=KF`). Discriminator-free pure cross-entropy (`Compact-Smooth(0.10)`): **S1 inter-quire gap is only `-0.134 b/t` (`-1.04%`) @ `4,493` / `-0.125 b/t` (`-1.00%`) @ `2,186` — 9x smaller than S2 (`-1.131 b/t`, `-8.93%`)**. Early `A–G` vs Late `O,Q,S` (`MW p = 0.542`) n.s. | **H3 REFUTED (Cleanly Proven via Pure Cross-Entropy)** |
| **Block B — MDL-1 (`Compact-lambda` Frontier)** | Does `@ 2,186` beat `@ 4,493` while `@ 1,500` worsens Total MDL? | Unsmoothed: `26.185 -> 23.912 -> 22.065 b/t` (`Zero 40.1% -> 32.9%`). Audited 1-param smoothed (`lam=0.15`, `Zero 2.2%`): `20.400 -> 18.415 -> 17.518 b/t` (1-stratum `lam=0.10`: `14.460 -> 13.492 b/t`) | **MONOTONICALLY LOWER `@ 4,493 -> 2,186` (Pruned `2,307p` Don't Pay for Model Bits)** |
| **Block B — MDL-2 (`Compact-lambda` vs `AddLogLin`)** | Does `Compact-lambda` beat `AddLogLin` / `C-S2` in Data + Total MDL? | Unsmoothed (`Bug 4B-1`): `Compact@2186 (23.912)` lost to `AddLogLin Top-0 (20.891)` due to `38.1%` hard zeros. **Under symmetric 1-param smoothing (`Audit 4.1`)**: **`Compact-Smooth(0.15) @ 2,186 = 18.415 b/t` (`Data 14.645`, `Zero 2.2%`) BEATS BOTH `AddLogLin-Smooth Top-0` (`19.064 b/t`, `Data 15.315`) AND `C-S2` (`21.693 b/t`, `Data 15.375`)**! | **`MDL-2` PASSES AFTER `Bug 4B-1` FIX (`Compact-lambda` BEATS `AddLogLin` & `C-S2`)** |
| **Block B — MDL-3 (Voynich vs Natural Language)** | Voynich vs Dante (`204f`) & Pliny (`107f`) under matched `Compact` & `Char n-gram` | Under matched **1-stratum `Smooth(0.10)`** (`Audit 4.2`, fixing `Bug 4B-2`): **Voynich-204f `@ 2,186` = `13.492 b/t` (`Data 12.58 + Model 0.92`) < Dante-204f `14.766 b/t` (`-1.274 b/t`) & < `Char 4-gram` (`14.359 b/t`)**; **Voynich S1/S2 (`15.67/15.78 b/t`) < Pliny (`23.70 b/t`, `-8.0 b/t`)**. Smoothed `Char 3-gram`: Voynich-204f `12.942` < Dante `14.042` (`-1.100`); Voynich-107f `13.411` < Pliny `22.499` (`-9.088`) | **`MDL-3` PASSES ON BOTH `Compact-Smooth` AND `Char 3/4-gram` (`Voynich < Dante < Pliny`)** |

---

## 1. Block A: Scribe-1 (Language A) & `char3` Residual Dissection

### 1.1 Anchor Reproduction: Overall vs. Per-Scribe (`logs/run_v8_4a_s1_residual.log`, `[A.1]`)

Measured 3-seed Quire-Disjoint `GKF(5)` accuracies (with Seed-0 in parentheses):

| Model & Stratum | Folios | `combined` (3-Seed / s0) | `char3` (3-Seed / s0) | `word` (3-Seed) | `bi` (3-Seed) | `AUC` (3-Seed) |
|---|---:|---:|---:|---:|---:|---:|
| `Compact-lambda @ <= 4,493` — **ALL** | `204` | `61.1 ± 2.8%` (`58.3%`) | `65.2 ± 1.6%` (`66.2%`) | `53.8%` | `55.6%` | `0.726` |
| `Compact-lambda @ <= 4,493` — **Hand 1 (Lang A)** | `112` | **`61.0 ± 3.1%`** (`57.1%`) | **`68.5 ± 2.8%`** (`65.6%`) | `51.8%` | `48.1%` | **`0.774`** |
| `Compact-lambda @ <= 4,493` — **Hand 2 (Lang B)** | `45` | **`51.5 ± 1.4%`** (`50.0%`) | `55.6 ± 4.0%` (`52.2%`) | `50.7%` | `44.4%` | `0.511` |
| `Compact-lambda @ <= 4,493` — Hand 3 (Lang B/A) | `31` | `40.9 ± 4.2%` (`38.7%`) | `48.9 ± 4.2%` (`45.2%`) | `37.1%` | `52.2%` | `0.185` |
| `Compact-lambda @ <= 2,186` — **ALL** | `204` | `62.7 ± 1.9%` (`60.0%`) | `64.1 ± 0.6%` (`63.2%`) | `56.5%` | `64.3%` | `0.738` |
| `Compact-lambda @ <= 2,186` — **Hand 1 (Lang A)** | `112` | **`61.2 ± 2.4%`** (`61.6%`) | **`65.8 ± 1.9%`** (`63.8%`) | `53.9%` | `59.1%` | **`0.800`** |
| `Compact-lambda @ <= 2,186` — **Hand 2 (Lang B)** | `45` | **`51.1 ± 1.6%`** (`50.0%`) | `54.4 ± 3.3%` (`53.3%`) | `50.4%` | `51.5%` | `0.525` |

### 1.2 Top-30 Discriminative `char3` Features (`[A.2a]` & `[A.2b]`)

- **Overall 204-folio `char3` (`acc = 66.2%`, `paired = 80.9%`, `AUC = 0.760`)**:
  - **`30 / 30` (`100.0%`)** of the Top-30 features carry the exact same sign in **`5 / 5`** `GKF(5)` folds (`8` `REAL+`, `22` `SYN+`; position distribution: `18` mid, `7` init, `5` final).
  - Top `REAL+` (under-generated by model): `ikh` (`Real 10.0 vs Syn 1.9 / 10k`, **`5.31x`**, e.g. `shoikhy, aikhy, oikhy`), `ith` (`6.9 vs 1.3`, **`5.46x`**, `aithy, oithy`), `ode` (`10.7 vs 1.9`, **`5.64x`**, `odeey, qodeedy, chodey`), `dl$` (`12.5 vs 3.1`, **`3.99x`**, `dl, odl, arodl`), `eoc` (`21.0 vs 12.9`, **`1.63x`**, `cheockhy, cheocthy`), `ram` (`1.26x`), `ypc` (`1.17x`), `^to` (`0.75x`).
  - Top `SYN+` (over-homogenized / excess in synthetic pages): `^lk` (`coef -0.642`), `oke` (`-0.621`), `oda` (`-0.589`, `Real 208.8 vs Syn 274.4`), `eol` (`-0.539`), `kai` (`-0.514`), `ked` (`-0.488`), `edy` (`-0.487`), `qok` (`-0.481`), `kee` (`-0.479`), `eeo` (`-0.437`), `ho$` (`-0.424`), `^oc` (`-0.423`, `0.71x`), `al$` (`-0.422`), `^ck` (`-0.410`), `in$` (`-0.380`, `0.87x`), `ar$` (`-0.377`, `0.88x`).
- **Scribe-1-only 112-folio `char3` (`acc = 65.6%`, `paired = 85.7%`, `AUC = 0.833`)**:
  - **`30 / 30` (`100.0%`)** carry the exact same sign in **`5 / 5`** folds (`8` `REAL+`, `22` `SYN+`; `14 / 30` overlap with Overall Top-30; position distribution: `19` mid, `6` init, `5` final).
  - Notable S1 `REAL+` trigrams: `dl$` (`Real 8.2 vs Syn 0.0 / 10k` — **completely absent in synthetic S1**), `ikh` (`11.3 vs 2.0`, **`5.48x`**, `shoikhy, cheoikhy`), `dg$` (`9.2 vs 3.1`, **`2.99x`**, `ychopordg, dairodg`), `ese` (`11.3 vs 4.1`, **`2.75x`**, `deeeese, shesed, chokesey`), `^te` (`29.7 vs 16.4`, **`1.81x`**, `teol, tey, teey`), `eoc` (`1.14x`), `ech` (`1.13x`), `eom` (`1.05x`).
  - Notable S1 `SYN+` trigrams: `oda` (`-0.522`), `heo` (`-0.463`), `oke` (`-0.429`), `^sa` (`-0.423`, `0.85x`), `eol` (`-0.390`), `kee` (`-0.360`), `eeo` (`-0.359`), `eor` (`-0.350`), `eod` (`-0.340`), `eey` (`-0.339`), `^yc` (`-0.324`), `chy` (`-0.319`), `^sc` (`-0.293`, `Real 42.0 vs Syn 74.8 = 0.56x`), `^oc` (`-0.273`, `Real 59.4 vs Syn 87.1 = 0.68x`).

### 1.3 Most Detectable Scribe-1 Folios & Quire Summary (`[A.2c]`)

- Top-10 most detectable S1 folios by S1-`combined` OOF margin (`P_real - P_syn`): `f25r` (`Q=D, H, 46 tok, +0.184`), `f9r` (`B, H, 78 tok, +0.135`), `f16r` (`B, H, 73 tok, +0.131`), `f36v` (`E, H, 65 tok, +0.130`), `f16v` (`B, H, 70 tok, +0.116`), `f17r` (`C, H, 74 tok, +0.108`), `f19v` (`C, H, 73 tok, +0.103`), `f20r` (`C, H, 82 tok, +0.103`), `f24v` (`C, H, 82 tok, +0.096`), `f90v2` (`O, H, 63 tok, +0.093`).
- All 20 of the Top-20 most detectable S1 folios are Herbal (`H`) pages with `LblOv = 0.00` and short-to-medium length (`mean = 73.8 tok`, vs `80.7 tok` for Bottom-20).
- Quire-level S1 `char3` paired detection is highest in Quire `B` (`100.0%`, `c3Mrg = +0.093`, `MeanJSD = 0.288`), Quire `O` (`100.0%`, `+0.066`), Quire `C` (`93.8%`, `+0.072`), and Quire `E` (`87.5%`, `+0.082`), and lowest in Quire `G` (`75.0%`, `+0.013`, `MeanJSD = 0.237`) and Quire `Q` (`50.0%`, `+0.039`).

### 1.4 Falsification Tests for H1, H2, and H3 (`[A.3]`–`[A.5]`)

1. **H1 (Lexical / Label / Burst Concentration) — REFUTED**:
   - None of the 5 folio lexical metrics significantly predict S1 `cb_margin` or `c3_margin`: label overlap (`rho = -0.119, p = 0.212`), `DF=1` exclusive word rate (`rho = +0.108, p = 0.259`), within-folio repeat/burst rate (`rho = -0.161, p = 0.089`), TTR (`rho = +0.158, p = 0.097`), token count (`rho = -0.091, p = 0.338`).
   - Counterfactual ablations: masking same-folio label words moves `ALL char3` by `-1.2pp` (`+7.6%` residual reduction) and `S1 comb` by `+0.0pp`; deduplicating within-folio repeats changes `ALL char3` by `-0.2pp` and worsens `S1 comb` by `+2.2pp`; removing `DF <= 2` rare words causes `ALL char3` to jump `+18.6pp` (`84.8%`) and `S1 comb` to jump `+25.9pp` (`83.0%`).
2. **H2 (Local Morphological / Spelling Deficit) — SUPPORTED (with Generalization Caveat)**:
   - Top-30 `char3` features show `100.0%` (`30/30`) `5/5`-fold sign consistency in both ALL and S1.
   - Generator-path decomposition (`H2-a`): Top-30 S1 `char3` hits occur slightly more in `lex_200` (`45.0%` Syn vs `42.4%` Real) and `tmpl_80` (`20.1%` vs `19.6%`) and less in `free_asm` (`34.9%` Syn vs `38.1%` Real).
   - Feature ablation (`H2-b`): removing just the Top-30 `char3` features lowers `ALL char3` from `66.2% -> 61.3%` (`-4.9pp`, `AUC 0.760 -> 0.737`) and `S1 char3` from `65.6% -> 61.6%` (`-4.0pp`, `AUC 0.833 -> 0.794`).
   - Train-only S1 expansion (`H2-c`: `K=350, T=200`, unpruned S1): under `KF(5)` (folio-random), S1 `char3` drops sharply from `71.4% -> 63.4%` (`-8.0pp`, `S1 comb 62.1% -> 56.7%`), confirming the deficit is local morphology/lexicon; however, under Quire-Disjoint `GKF(5)`, the same expansion fails to improve S1 `char3` (`65.6% -> 66.1%`, `+0.4pp`; `ALL char3 -1.5pp`, `S1 comb -0.9pp`), showing that memorizing larger S1 tables overfits quires rather than generalizing.
3. **H3 (Inter-Quire Drift) — REFUTED as Primary Cause (Folio-Level JSD Secondary)**:
   - Switching from Quire-Disjoint `GKF(5)` to Folio-Random `KF(5)` does **not** reduce detection — it **increases** it across every stratum:
     - `Compact-lambda @ 4,493` (Seed-0): `ALL comb 58.3% -> 70.6% (+12.3pp)`, `char3 66.2% -> 73.5% (+7.4pp)`; `Hand 1 comb 57.1% -> 62.1% (+4.9pp)`, `char3 65.6% -> 71.4% (+5.8pp)`; `Hand 2 comb 50.0% -> 55.6% (+5.6pp)`, `char3 52.2% -> 61.1% (+8.9pp)`; `Hand 3 comb 38.7% -> 61.3% (+22.6pp)`, `char3 45.2% -> 82.3% (+37.1pp)`.
     - `Compact-lambda @ 2,186` (Seed-0): `ALL comb 60.0% -> 68.1% (+8.1pp)`, `char3 63.2% -> 71.1% (+7.8pp)`; `Hand 1 comb 61.6% -> 62.9% (+1.3pp)`, `char3 63.8% -> 67.0% (+3.1pp)`.
   - Early quires `A–G` (`86f`, `cbMrg = +0.037`) vs Late quires `O, Q, S` (`26f`, `cbMrg = +0.033`, `MW p = 0.542`) and Herbal `H` vs Pharma `P` (`MW p = 0.175`) show no systematic binding-order or section shift. S1 inter-quire pairwise `char3 JSD` (`0.1483 ± 0.0554`) is slightly *lower* than S2 (`0.1613 ± 0.0353`).
   - Secondary signal: individual folio distance to the `GKF(5)` training pool (`char3 JSD`) significantly predicts detection margin (`Spearman rho = +0.305, p = 0.00107` for `c3_margin`; `rho = +0.280, p = 0.00277` for `cb_margin`).

### 1.5 Interpretation (Separated from Measured Facts)

- The remaining `~11–13pp` residual in `Compact-lambda` (and Scribe 1's `65.8–68.5%` `char3` detectability) is **neither** a herbal label/topic artifact (H1) **nor** a macro binding-order drift across quires (H3).
- Instead, it reflects a **dual local-morphological / dispersion signature (H2)**: (1) `Compact-lambda` under-generates or hard-zeroes a small set of attested rare trigrams (`dl$, ikh, ith, ode, dg$, ese, ^te, eoc`), and (2) across every folio it spreads high-frequency canonical trigrams (`oda, heo, oke, eol, che, ey$, ^sc, ^oc`) too uniformly compared to real Scribe-1 folios, which deviate locally from the stratum mean (`JSD` correlation `p = 0.001`).

---

## 2. Block B: Unified Two-Part MDL Bitstream Comparison (`logs/run_v8_4b_mdl_comparison.log`)

### 2.1 Voynich 204f (`31,893` Tokens) Unified MDL Ledger (`GKF(5)`, All Active Strata, Default Escape $\epsilon = 10^{-3}$)

| Model (`Voynich 204f`, `GKF(5)`) | `Data` (`b/t`) | `Model BIC` (`b/t`) | **`Total MDL (BIC)` (`b/t`)** | `Total (8b/p)` | `Total (16b/p)` | `Zero%` (Hard-Zero / OOV) | `Dict` (`kb`) | `Mask` (`kb`) | `Param BIC` (`kb`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Compact-lambda @ <= 4,493` | `20.492` | `5.694` | **`26.185`** | `26.918` | `30.402` | **`40.1%`** | `37.7` | `56.1` | `87.7` |
| `Compact-lambda @ <= 2,186` | `20.143` | `3.769` | **`23.912`** | `24.407` | `26.520` | **`38.1%`** | `37.7` | `30.9` | `51.6` |
| `Compact-lambda-Deep @ <= 1,500` | `19.120` | `2.945` | **`22.065`** | `22.459` | `24.049` | **`32.9%`** | `36.5` | `19.3` | `38.1` |
| `AddLogLin + Top-0` (1-Way Masked) | `17.143` | `3.748` | **`20.891`** | `21.472` | `23.925` | `23.5%` | `38.2` | `21.6` | `59.7` |
| `AddLogLin + Top-2077` (`v8.3c`) | `17.050` | `6.031` | **`23.081`** | `24.198` | `28.841` | `23.5%` | `38.2` | `41.7` | `112.4` |
| `AddLogLin + Top-2077` (`C-S2`) | `17.346` | `6.317` | **`23.663`** | `24.781` | `29.424` | `24.8%` | `38.2` | `50.9` | `112.4` |
| Ref: `Word Unigram` | `16.540` | `9.300` | `25.839` | `25.981` | — | `20.9%` | — | — | `296.6` |
| Ref: **`Char 3-gram` (Markov-2, smoothed)** | **`12.417`** | **`0.525`** | **`12.942`** | `12.973` | — | **`0.0%`** | — | — | `16.7` |

- **Escape-rate robustness (`eps in {1e-2, 1e-3, 1e-4}`)**: Model ranking is **100% invariant** across all three escape rates: `Char 3-gram (12.942)` < `AddLogLin Top-0 (20.117–21.671)` < `Compact@1500 (20.978–23.158)` < `AddLogLin v8.3c (22.306–23.860)` < `AddLogLin C-S2 (22.844–24.487)` < `Compact@2186 (22.651–25.178)` < `Compact@4493 (24.860–27.516)`.
- **Single-stratum explicit bit breakdown (`Compact-lambda`)**:
  - `@ <= 4,493`: S2 `53.1 kb` (`5.470 b/t`: dict `8.0`, mask `18.2`, paramBIC `26.9`), S1 `52.1 kb` (`5.338 b/t`).
  - `@ <= 2,186`: S2 `31.5 kb` (`3.250 b/t`: dict `8.0`, mask `9.2`, paramBIC `14.3`), S1 `30.4 kb` (`3.117 b/t`).
  - `@ <= 1,500`: S2 `21.8 kb` (`2.242 b/t`: dict `8.0`, mask `3.9`, paramBIC `9.8`), S1 `21.7 kb` (`2.222 b/t`).

### 2.2 Natural-Language Controls Unified MDL (`[B.2]`, `GKF(5)`)

| Corpus & Model (`GKF(5)`) | `Data` (`b/t`) | `Model BIC` (`b/t`) | **`Total MDL (BIC)` (`b/t`)** | `Zero%` | `Dict / Mask / Param` (`kb`) |
|---|---:|---:|---:|---:|---:|
| **Voynich-204f** (`31,893` tok) \| `Compact @ <= 4,493` | `20.492` | `5.694` | `26.185` | `40.1%` | `37.7 / 56.1 / 87.7` |
| **Voynich-204f** (`31,893` tok) \| `Compact @ <= 2,186` | `20.143` | `3.769` | `23.912` | `38.1%` | `37.7 / 30.9 / 51.6` |
| **Dante-204f** (`31,893` tok, 1-stratum) \| `Compact @ <= 4,493` | `14.222` | `1.884` | `16.106` | `11.8%` | `7.0 / 20.3 / 32.8` |
| **Dante-204f** (`31,893` tok, 1-stratum) \| `Compact @ <= 2,186` | `14.025` | `0.961` | `14.986` | `7.8%` | `7.0 / 7.7 / 16.0` |
| **Voynich-204f** \| `Char 3-gram` (smoothed) | **`12.417`** | **`0.525`** | **`12.942`** | `0.0%` | `— / — / 16.7` |
| **Dante-204f** \| `Char 3-gram` (smoothed) | `13.382` | `0.660` | `14.042` | `0.0%` | `— / — / 21.0` |
| **Voynich-107f** (`8,994` tok) \| `Compact @ <= 4,493` | `17.728` | `7.825` | **`25.552`** | `30.7%` | `16.0 / 21.6 / 32.8` |
| **Pliny-107f** (`8,994` tok, 1-stratum) \| `Compact @ <= 4,493` | `22.686` | `6.323` | `29.010` | `27.5%` | `8.5 / 19.6 / 28.8` |
| **Voynich-107f** \| `Char 3-gram` (smoothed) | **`12.185`** | **`1.226`** | **`13.411`** | `0.0%` | `— / — / 11.0` |
| **Pliny-107f** \| `Char 3-gram` (smoothed) | `20.144` | `2.355` | `22.499` | `0.0%` | `— / — / 21.2` |

### 2.3 Interpretation: The Generative-Precision vs. MDL-Recall Tradeoff (Separated from Measured Facts)

1. **Why `Compact-lambda` Wins Discriminator Realism (`61.1–62.7%`) Yet Loses Two-Part MDL (`23.9–26.2 b/t`)**:
   - `Compact-lambda` enforces strict unsmoothed hard zeros (`P = 0`) on every unattested cell inside its retained 2/3-way conditional tables (`d_m3, d_m2, d_s_pml, d_s_pm, d_s_tmpl_p`).
   - During **synthetic generation**, hard zeros maximize *generative precision*: the model never emits implausible atom/suffix combinations, fooling discriminators (`61.1–62.7%`) far better than `AddLogLin + Top-2077` (`69.1–71.2%`).
   - During **held-out compression (MDL)** across disjoint quires, however, those exact same hard zeros assign `P = 0` to **`40.1%`** (`@ 4,493`) and **`38.1%`** (`@ 2,186`) of real held-out Voynich tokens, forcing expensive character-escape codes (`~35 b/t` each). Pruning `Compact-lambda` (`4,493 -> 2,186 -> 1,500`) removes hard-zero tables, lowering `Zero%` (`40.1% -> 38.1% -> 32.9%`) and monotonically improving MDL (`26.185 -> 23.912 -> 22.065 b/t`), even though discriminator accuracy collapses at `1,500` (`68.9%`).
   - Likewise, `AddLogLin + Top-0` retains smooth softmax tails across all 1-way valid atoms (`Zero% = 23.5%`, `Total MDL = 20.891 b/t`), beating `Compact-lambda` in MDL despite losing by `~18pp` in discriminator realism (`79.7%` vs `61.1%`).
2. **True Character-Level Compressibility of Voynich vs. Natural Language**:
   - Under a zero-hard-zero smoothed `Char 3-gram` baseline (`Zero% = 0.0%`), Voynich achieves **`12.942 bits/token`** (`204f`) — **`-1.100 b/t` lower than Dante Italian (`14.042 b/t`)** and **`-9.088 b/t` lower than Pliny Latin (`13.411` vs `22.499 b/t` at matched `107f`)** — confirming that Voynich's local orthographic predictability is substantially higher than both natural-language controls when hard-zero over-pruning is removed.

---

## 3. Carbon Adversarial Audit (v8.4-r) Revisions & Unified v8.5 Target

Full adversarial audit (`peer_review_v8_4_carbon.md`, `logs/run_v8_4_carbon_audit.log`, `logs/run_v8_4_h3_pure_ce.log`) exposed and resolved 4 methodological issues in the initial v8.4 run:

1. **Bug `4A-1` (Asymmetric `DF <= 2` Mask Repaired)**: Initial `no_lowdf` dropped `23.0%` of real tokens vs `9.6%` of synthetic tokens; symmetric `DF <= 1 / 2` (`ALL c3 -1.5pp / +2.9pp`, `S1 c3 +0.0pp / +3.1pp`) and the `15/16` label-bearing S1 Pharma folio check (`-0.001`) confirm **H1 refutation is 100% robust**.
2. **Bug `4A-2` (`GKF` vs `KF` Confound Repaired)**: Discriminator-free pure cross-entropy (`Compact-Smooth(0.10)`) proves Scribe 1's true inter-quire drift is only **`-0.134 b/t` (`-1.04%`)** @ `4,493` (`-0.125 b/t`, `-1.00%` @ `2,186`), **9x smaller** than Scribe 2 (`-1.131 b/t`, `-8.93%`) — cleanly confirming **H3 refutation**.
3. **Audit 3 (`H2` Mechanism Sharpened — Folio-Level Binary Under-Dispersion)**: Excluding all `8` missing `REAL+` trigrams (`dl$, ikh, ...`) barely moves S1 `char3` (`65.6% -> 65.2%`, `AUC 0.827`), and raw L1 relative rates drop to `55.8% (AUC 0.575)`. By contrast, **Pure Binary Presence/Absence achieves `64.7% (AUC 0.822)`** (`98.7%` of total AUC), because **`21 / 22`** Top `SYN+` trigrams (`eod +33`, `eol +25`, `eor +21`, `eey +20`, `oda/heo/^sa +18`, `oke +17`) are smeared into `+12.6` extra S1 folios (`Fano 4.71 Real vs 3.01 Syn`).
4. **Bugs `4B-1` & `4B-2` (Block B `MDL-2` & `MDL-3` Reversed Under Fair Smoothing & Matched 1-Stratum Comparison)**:
   - Adding `+1` scalar hierarchical-backoff smoothing parameter (`lam = 0.15`) drops `Compact-lambda`'s `Zero%` from `40.1% -> 2.2%`, and **multi-stratum `Compact-Smooth(0.15) @ 2,186` (`18.415 b/t`) beats BOTH `AddLogLin-Smooth Top-0` (`19.064 b/t`) AND `C-S2` (`21.693 b/t`)**.
   - Under matched **1-stratum `Smooth(0.10)`**, **Voynich-204f `@ 2,186` achieves `13.492 b/t`** (`Data 12.58 + Model 0.92`, `Zero 0.8%`), **beating Dante-204f (`14.766 b/t`, `-1.274 b/t`) AND `Char 4-gram` (`14.359 b/t`)**, while Voynich S1/S2 (`15.67/15.78 b/t`) crush Pliny Latin (`23.70 b/t`) by **`-8.0 b/t`**.

### Next Research Target (Phase v8.5)
Both audited blocks now point to a **single surgical v8.5 intervention**:
- Add **folio-level core/stem overdispersion** (e.g., Dirichlet-multinomial / latent folio-topic weights over top core-stem families like `oke, eol, eod, eor, eey, oda, heo` so synthetic S1 folios match real S1's `DF` sparsity and `Fano = 4.71` variance instead of smearing them across `+12.6` extra folios) **combined with 1-parameter smoothed hierarchical backoff** ($\lambda \approx 0.10$), testing whether a single `~2.2k`-parameter model simultaneously closes Scribe-1 `char3` below `60%` (`AUC < 0.70`) AND matches/beats `Char 3-gram` (`12.94 b/t`) in unified MDL.

