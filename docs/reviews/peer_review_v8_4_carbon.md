# Carbon Adversarial Peer-Review Audit: Phase v8.4 (Blocks A & B, Commit `2d4d689`)

- **Audit Target**: `shin19940304/ms408-lab`, branch `feat/v8-4-s1-residual-and-mdl`, commit `2d4d689`
- **Audited Artifacts**:
  - Plan: `v8_4_experiment_plan.md`
  - Report: `voynich_v8_4_s1_residual_and_mdl_report.md`
  - Block A: `analyze_v8_4a_s1_residual.py` $\leftrightarrow$ `logs/run_v8_4a_s1_residual.log`
  - Block B: `analyze_v8_4b_mdl_comparison.py` $\leftrightarrow$ `logs/run_v8_4b_mdl_comparison.log`
- **Independent Audit Scripts & 1-to-1 Logs**:
  1. Main audit (Audits 0–4): `audit_v8_4_carbon_review.py` $\leftrightarrow$ `logs/run_v8_4_carbon_audit.log` (`371.4s`, exit `0`, 2 CPUs, single-thread BLAS, `SEED = 42`, `PYTHONHASHSEED = 42`)
  2. Discriminator-free pure H3 cross-entropy check: `audit_v8_4_h3_pure_ce.py` $\leftrightarrow$ `logs/run_v8_4_h3_pure_ce.log` (`29.4s`, exit `0`)
- **Primary Corpus Integrity**: `ZL3b-n.txt` read-only pre/post SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc` (verified unchanged)
- **Overall Audit Verdict**: **FAIL ON ORIGINAL BLOCK B CONCLUSIONS & MAJOR METHODOLOGICAL REVISIONS REQUIRED ON BLOCK A (`4` concrete code/design bugs exposed: `Bug 4A-1`, `Bug 4A-2`, `Bug 4B-1`, `Bug 4B-2`; Block B `MDL-2` and `MDL-3` headlines REVERSED once smoothing and stratum counts are deconfounded; Block A `H2` mechanism sharpened from "rare-trigram deficit" to "folio-level binary over-homogenization / under-dispersion")**.

---

## Executive Summary of Audit Findings (Measured Facts)

| Audit Target | Vulnerability / Question Tested | Measured Audit Result (`logs/run_v8_4_carbon_audit.log` & `run_v8_4_h3_pure_ce.log`) | Verdict |
|---|---|---|---|
| **Audit 0**: Integrity, Zero-Leakage & Log Parity | Did v8.4 modify `ZL3b-n.txt` or leak test folios, and do report tables match logs? | `ZL3b-n.txt` SHA-256 unchanged; Block A/B poison-canaries `100.000%` bit-identical (`12,550/12,550` tok; `0.000000` bit diff); Kraft sum check `<= 1.0` (`0.1622` raw / `0.1503` smoothed over top-400 S2 types). All v8.4 tables match v8.4 logs, **but 4 methodological bugs invalidate/skew 3 major claims**. | **INTEGRITY PASS / METHODOLOGY REVISIONS REQUIRED** |
| **Audit 1 (`Bug 4A-1`)**: Asymmetric H1 `no_lowdf` Mask & Pharma Labels | Did v8.4's `no_lowdf` compute `DF <= 2` ONLY on real words, creating artificial `+18.6pp/+25.9pp` explosion? | **CONFIRMED BUG**: v8.4 dropped **`23.0%` of REAL tokens vs ONLY `9.6%` of SYN tokens**. Repaired symmetric `DF <= 1` (`R 17.8%, S 11.4%`): `ALL c3 = 64.7% (-1.5pp)`, `S1 c3 = 65.6% (+0.0pp)`; symmetric `DF <= 2`: `ALL c3 = 69.1% (+2.9pp)`, `S1 c3 = 68.8% (+3.1pp)`. On `15/16` label-bearing S1 Pharma folios, `no_label` changes mean `c3_margin` by `-0.001` (`+0.043 -> +0.042`). | **BUG FIXED; H1 REFUTATION ROBUST** |
| **Audit 2 (`Bug 4A-2`)**: 2-Factor Confound in H3 (`GKF` vs `KF`) | Did v8.4's `GKF -> KF` `+12.3pp` jump confound generator quire-drift with discriminator split (and Hand-3 Quire-T inversion)? | **CONFIRMED CONFOUND**: Holding generator fixed (`Gen=GKF`), switching `Disc=GKF -> Disc=KF` jumps `S3 cb` by **`+66.1pp` (`AUC 0.063 -> 0.924`)** and `ALL cb` by **`+29.2pp`**. Using discriminator-free pure held-out cross-entropy (`Compact-Smooth(0.10)`), S1's true inter-quire drift is **only `-0.134 b/t` (`-1.04%`)** @ `4,493` and **`-0.125 b/t` (`-1.00%`)** @ `2,186` — **9x smaller than Scribe 2 (`-1.131 b/t`, `-8.93%`)**. | **CONFOUND EXPOSED; H3 REFUTATION NOW CLEANLY PROVEN** |
| **Audit 3 (Top-30 `SYN+` Paradox)**: Rare Trigrams vs. Folio Over-Homogenization | Why did `oke`, `^lk`, `kee`, `edy` get `SYN+` negative weights despite `Real/10k >= Syn/10k`? | **MAJOR DISCOVERY**: Across **21 / 22** Top `SYN+` S1 trigrams, synthetic folios spread the trigram into **`+12.6` MORE folios** (`eod +33`, `eol +25`, `eor +21`, `eey +20`, `oda/heo/^sa +18`, `oke +17`), slashing Fano overdispersion (**`4.71` Real vs `3.01` Syn**, higher in `19/22`). S1 `char3` mechanism split: **Pure Binary Presence/Absence = `64.7% (AUC 0.822)`** vs Standard `65.6% (AUC 0.833)` vs **Raw L1 Frequency = `55.8% (AUC 0.575)`**. Excluding all `8` missing `REAL+` trigrams (`dl$, ikh, ...`) barely moves S1 `char3` (**`65.6% -> 65.2%`, `AUC 0.827`**)! | **H2 DIAGNOSIS REFINED: PRIMARY CAUSE IS FOLIO-LEVEL UNDER-DISPERSION (NOT RARE TRIGRAMS)** |
| **Audit 4 (`Bugs 4B-1` & `4B-2`)**: Fair Smoothed MDL & Matched 1-Stratum Comparison | Did v8.4 Block B unfairly penalize unsmoothed `Compact-lambda` (`40.1%` hard zeros, 6 strata) against smoothed `Char 3-gram` (`0%` zeros) and 1-stratum Dante? | **BOTH `MDL-2` AND `MDL-3` REVERSED!** Adding `+1` smoothing scalar (`lam = 0.15`) cuts `Compact-lambda` `Zero%` **`40.1% -> 2.2%`**, dropping 6-stratum `@ 2,186` from `23.912 -> 18.415 b/t` — **BEATING `AddLogLin-Smooth Top-0` (`19.064 b/t`) AND `C-S2` (`21.693 b/t`)**! Under matched **1-stratum** `Smooth(0.10)`, **Voynich-204f `@ 2,186` = `13.492 b/t`** (`Data 12.58 + Model 0.92`, `Zero 0.8%`), **BEATING Dante-204f (`14.766 b/t`, `-1.274 b/t`) AND `Char 4-gram` (`14.359 b/t`)**, and **Voynich S1/S2 (`15.67/15.78 b/t`) crush Pliny (`23.70 b/t`) by `-8.0 b/t`**! | **MAJOR REVERSAL OF v8.4 BLOCK B HEADLINES (`MDL-2` & `MDL-3` NOW PASS FOR `Compact-lambda`)** |

---

## 1. Audit 1 (`Bug 4A-1`): Asymmetric Rare-Word Masking in Block A `H1-b`

### 1.1 Measured Facts (`logs/run_v8_4_carbon_audit.log`, `[AUDIT 1]`)
- Static audit of `analyze_v8_4a_s1_residual.py` (L376–380) revealed that `low_df_words` (`DF <= 2`) was computed **solely on the real corpus `r_map`** and then applied to both real and synthetic folios. Because synthetic-only rare words have `DF_real == 0` (not in `low_df_words`), v8.4 deleted **`23.0%`** of REAL tokens while deleting only **`9.6%`** of SYNTHETIC tokens — causing an artificial length/vocabulary gap that inflated `ALL char3` to `84.8%` (`+18.6pp`) and `S1 comb` to `83.0%` (`+25.9pp`).
- Computing `DF <= k` **independently inside real vs. synthetic corpora** repairs this bug:
  - **Symmetric `DF <= 1`** (token drop: Real `17.8%`, Syn `11.4%`): `ALL char3 = 64.7% (-1.5pp)`, `ALL comb = 61.5% (+3.2pp)`; `S1 char3 = 65.6% (+0.0pp)`, `S1 comb = 60.3% (+3.1pp)`.
  - **Symmetric `DF <= 2`** (token drop: Real `23.0%`, Syn `15.1%`): `ALL char3 = 69.1% (+2.9pp)`, `ALL comb = 66.4% (+8.1pp)`; `S1 char3 = 68.8% (+3.1pp)`, `S1 comb = 68.8% (+11.6pp)`.
- **Label-Bearing S1 Sub-Audit**: Only `19 / 112` S1 folios carry labels (`4 / 95` Herbal `H` folios, `15 / 16` Pharma `P` folios). Even restricting strictly to the `15` label-bearing S1 Pharma folios, masking same-folio label words moves mean S1 `c3_margin` from **`+0.043` to `+0.042` (`-0.001`)**.

### 1.2 Audit Verdict
- `Bug 4A-1` must be corrected in `voynich_v8_4_s1_residual_and_mdl_report.md` (replace the bogus `+18.6pp / +25.9pp` numbers with symmetric `DF <= 1 / 2` results). The substantive refutation of **H1** remains **100% intact**.

---

## 2. Audit 2 (`Bug 4A-2`): Unconfounding H3 (`GKF` vs `KF` 2×2 Factorial & Pure Cross-Entropy)

### 2.1 Measured Facts (`logs/run_v8_4_carbon_audit.log`, `[AUDIT 2]` & `logs/run_v8_4_h3_pure_ce.log`)
- In `analyze_v8_4a_s1_residual.py` `[A.5]`, testing H3 by comparing `(Gen=GKF, Disc=GKF)` vs `(Gen=KF, Disc=KF)` changed **both** generator training and discriminator CV splits simultaneously.
- Under `OOF-matched` 2×2 decomposition (`Compact-lambda @ <= 4,493`, Seed 0), holding the generator fixed (`Gen=GKF`) and switching ONLY `Disc=GKF -> Disc=KF` shifts `S3 comb` by **`+66.1pp` (`9.7% -> 75.8%`, `AUC 0.063 -> 0.924`)** and `ALL comb` by **`+29.2pp` (`33.3% -> 62.5%`)**, confirming a severe discriminator confound (driven in Hand 3 by 22/31 folios sitting inside Quire `T`, and in OOF-matched `GKF` by leave-one-quire-out negative bias).
- **Clean Discriminator-Free H3 Test (`logs/run_v8_4_h3_pure_ce.log`)**: Comparing single-stratum `Compact-Smooth(0.10)` held-out cross-entropy under Quire-Disjoint `GKF(5)` vs Folio-Random `KF(5)` removes the discriminator entirely:
  - **Scribe 1 (Lang A, `112f, 9,758t`)**:
    - `@ <= 4,493`: `GKF = 12.888 b/t` $\to$ `KF = 12.754 b/t` (**`Delta = -0.134 b/t`, `-1.04%`**)
    - `@ <= 2,186`: `GKF = 12.560 b/t` $\to$ `KF = 12.435 b/t` (**`Delta = -0.125 b/t`, `-1.00%`**)
  - **Scribe 2 (Lang B, `45f, 9,707t`)**:
    - `@ <= 4,493`: `GKF = 12.672 b/t` $\to$ `KF = 11.541 b/t` (**`Delta = -1.131 b/t`, `-8.93%`**)
    - `@ <= 2,186`: `GKF = 12.564 b/t` $\to$ `KF = 11.429 b/t` (**`Delta = -1.135 b/t`, `-9.03%`**)

### 2.2 Audit Verdict
- `Bug 4A-2` proved that v8.4's `GKF -> KF` discriminator accuracy jump (`+12.3pp`) was confounded by discriminator split geometry and cannot by itself be cited as a clean H3 test.
- However, the discriminator-free cross-entropy audit cleanly **confirms H3's refutation on Scribe 1**: Scribe 1's inter-quire generalization gap is only **`~0.13 b/t` (`1.0%`)**, nearly **9x smaller** than Scribe 2's (`1.13 b/t`, `9.0%`).

---

## 3. Audit 3: Resolving the Top-30 `SYN+` Paradox — Folio-Level Under-Dispersion Is the True S1 Residual

### 3.1 Measured Facts (`logs/run_v8_4_carbon_audit.log`, `[AUDIT 3]`)
- Inspection of v8.4 `[A.2a]` flagged an unexplained paradox: trigrams like `^lk`, `oke`, `edy`, `kee` had **higher** raw token counts in Real (`Real/10k > Syn/10k`) yet received strongly **negative (`SYN+`)** `LogisticRegression` weights in `5/5` folds.
- Measuring per-folio Document Frequency (`DF` out of `112` S1 folios) and **Fano factor** ($\text{Var} / \text{Mean}$ across folios) across all `22` `SYN+` Top-30 S1 trigrams completely solves the paradox:
  - In **`21 / 22`** `SYN+` trigrams, Synthetic S1 appears in **substantially more folios than Real S1** (mean **`dDF = +12.6` folios**): `eod` (`59` Real vs `92` Syn, **`+33` folios** despite fewer tokens `251` vs `270`!), `eol` (`70` vs `95`, **`+25`**), `eor` (`70` vs `91`, **`+21`**), `eey` (`81` vs `101`, **`+20`**), `oda` (`86` vs `104`, **`+18`**), `heo` (`90` vs `108`, **`+18`**), `^sa` (`50` vs `68`, **`+18`**), `oke` (`68` vs `85`, **`+17`** despite fewer tokens `356` vs `394`!), `eeo` (`54` vs `71`, **`+17`**), `^ck` (`60` vs `74`, **`+14`**).
  - In **`19 / 22`** `SYN+` trigrams, Real S1 exhibits much higher cross-folio overdispersion (**mean Fano factor `4.71` Real vs `3.01` Syn**; e.g., `oke`: `11.50` vs `7.36`; `eol`: `10.64` vs `7.60`; `ey$`: `8.51` vs `3.99`; `eod`: `5.76` vs `2.67`).
- **S1 `char3` Discriminator Mechanism Split (`GKF(5)`, `112` folios)**:
  - Standard `sublinear TF-IDF`: **`acc = 65.6%`, `AUC = 0.833`**
  - **Pure Binary Presence/Absence (`binary=True`)**: **`acc = 64.7%`, `AUC = 0.822`** (`98.7%` of full AUC!)
  - **Raw L1 Relative Frequency (`sublinear_tf=False, use_idf=False, norm='l1'`)**: drops to **`acc = 55.8%`, `AUC = 0.575`**!
  - **Only 8 `REAL+` missing rare trigrams** (`dl$, ikh, dg$, ese, ...`): `acc = 56.2%, AUC = 0.579`; **excluding all 8 `REAL+` trigrams barely changes detection (`65.6% -> 65.2%`, `AUC = 0.827`)**!
  - **Only 22 `SYN+` over-spread trigrams**: `acc = 60.3%, AUC = 0.685`.

### 3.2 Interpretation
- This refines v8.4 Block A's primary conclusion: **Scribe 1's `65.6%` (`AUC = 0.833`) `char3` residual is NOT primarily caused by missing rare trigrams (`dl$, ikh, ode`) or average trigram-rate errors (`L1 AUC = 0.575`)**.
- Instead, **`98.7%` of the AUC signal (`binary AUC = 0.822`) comes from folio-level presence/absence under-dispersion**: real Scribe-1 folios concentrate specific core/stem families (`oke, eol, eod, eor, eey, oda, heo`) on particular pages while leaving them completely absent (`0` tokens) on `20–45%` of other pages, whereas `Compact-lambda`'s 14 coarse `wave_params` smear them across `+12.6` extra folios. This directly explains why expanding static S1 tables (`H2-c`: `K=350, T=200`) failed under `GKF(5)` (`+0.4pp`).

---

## 4. Audit 4 (`Bugs 4B-1` & `4B-2`): Fair Smoothed MDL & Matched 1-Stratum Reversal of Block B

### 4.1 Measured Facts (`logs/run_v8_4_carbon_audit.log`, `[AUDIT 4]`)
Two severe design asymmetries biased v8.4 Block B against `Compact-lambda`:
1. **`Bug 4B-1` (Unsmoothed Hard-Zero Sampler vs. Smoothed `Char 3-gram` / Softmax `AddLogLin`)**: Scoring `Compact-lambda` with zero smoothing produced `40.1%` hard-zero tokens (up to `60.6–64.0%` on tiny Fold-0 strata `('hl', ('3','B'))` and `('pri', ('2','B','T'))`), while `Char 3-gram` used Laplace $\alpha = 0.5$ (`0.0%` zeros).
2. **`Bug 4B-2` (6-Stratum Voynich vs. 1-Stratum Dante)**: Comparing 6-stratum Voynich (`ModelBIC = 5.694 b/t`, `181.5 kb`) directly to 1-stratum Dante (`ModelBIC = 1.884 b/t`, `60.1 kb`) charged Voynich `~3x` the model overhead.

Adding **1 scalar hierarchical-backoff smoothing parameter** ($\lambda \in \{0.05, 0.10, 0.15\}$, preserving strict Kraft normalization verified at `0.1503 <= 1.0` over top-400 types) yields:

| Regime & Model (`GKF(5)`, `eps=1e-3`) | `Data` (`b/t`) | `Model BIC` (`b/t`) | **`Total MDL (BIC)` (`b/t`)** | `Zero%` | vs. v8.4 Unsmoothed |
|---|---:|---:|---:|---:|---:|
| **Multi-Stratum Voynich-204f** (`~6` strata): | | | | | |
| `Compact-Smooth(0.15) @ <= 4,493` | `14.706` | `5.694` | `20.400` | `2.2%` | `-5.785 b/t` (`26.185 -> 20.400`) |
| **`Compact-Smooth(0.15) @ <= 2,186`** | `14.645` | `3.770` | **`18.415`** | `2.2%` | **`-5.497 b/t` (BEATS `AddLogLin` & `C-S2`!)** |
| `Compact-Smooth(0.15) @ <= 1,500` | `14.572` | `2.946` | `17.518` | `2.2%` | `-4.547 b/t` |
| `AddLogLin-Smooth(0.05) + Top-0` | `15.315` | `3.749` | `19.064` | `7.1%` | `-1.827 b/t` (`+0.649` worse than `Compact@2186`) |
| `AddLogLin-Smooth(0.05) + C-S2` | `15.375` | `6.318` | `21.693` | `8.4%` | `-1.970 b/t` (`+3.278` worse than `Compact@2186`) |
| **Matched 1-Stratum (`31,893` tok, `lam=0.10`)**: | | | | | |
| **Voynich-204f `1-Stratum Smooth @ 4,493`** | `12.61` | `1.85` | **`14.460`** | `0.8%` | Raw `16.638` (`Zero 13.7%`) |
| **Voynich-204f `1-Stratum Smooth @ 2,186`** | **`12.58`** | **`0.92`** | **`13.492`** | `0.8%` | **BEATS Dante (`14.766`) & `Char 4-gram` (`14.359`)!** |
| Dante-204f `1-Stratum Smooth @ 4,493` | `13.50` | `1.88` | `15.381` | `5.2%` | Voynich `-0.921 b/t` lower! |
| Dante-204f `1-Stratum Smooth @ 2,186` | `13.80` | `0.96` | `14.766` | `5.2%` | Voynich `-1.274 b/t` lower! |
| Ref: `Char 3-gram` / `Char 4-gram` (Voynich-204f) | `12.42` / `12.60` | `0.53` / `1.76` | `12.942` / `14.359` | `0.0%` | Dante `Char 4-gram`: `15.095 b/t` |
| **Matched 1-Stratum (`~9–10k` tok, `lam=0.10`)**: | | | | | |
| **Voynich-S1 (`112f, 9,758t`) `Smooth @ 2,186`** | `12.56` | `3.11` | **`15.668`** | `0.8%` | Raw `@ 4493`: `21.986` (`Z 22.9%`) |
| **Voynich-S2 (`45f, 9,707t`) `Smooth @ 2,186`** | `12.56` | `3.22` | **`15.779`** | `0.7%` | Raw `@ 4493`: `21.900` (`Z 25.3%`) |
| Pliny-107f (`8,994t`) `Smooth @ 2,186` | `20.35` | `3.35` | `23.696` | `8.1%` | Voynich S1/S2 `-8.0 b/t` lower! (`Char 4-gram`: `27.425`) |

### 4.2 Interpretation (Block B Verdict Reversal)
- **Both `MDL-2` and `MDL-3` reverse cleanly once `Bugs 4B-1` & `4B-2` are fixed**:
  1. **`MDL-2` REVERSED (`Compact-lambda` WINS)**: Under symmetric 1-parameter smoothing, `Compact-lambda @ 2,186` (`18.415 b/t`, `Data = 14.645 b/t`) **beats BOTH `AddLogLin-Smooth Top-0` (`19.064 b/t`, `Data = 15.315 b/t`) AND `AddLogLin-Smooth C-S2` (`21.693 b/t`, `Data = 15.375 b/t`, `-3.28 b/t` advantage!)** — even after charging every single binary zero-mask bit!
  2. **`MDL-3` REVERSED (`Voynich < Dante < Pliny` ON `Compact-lambda` TOO!)**: Under matched 1-stratum `Smooth(0.10)`, **Voynich-204f (`13.492 b/t` @ `2,186`, `14.460 b/t` @ `4,493`) beats Dante-204f (`14.766` / `15.381 b/t`) by `-0.92` to `-1.27 b/t`**, beats `Char 4-gram` (`14.359 b/t`), and sits within `+0.55 b/t` of `Char 3-gram` (`12.942 b/t`) while also capturing word/slot structure. And matched 1-stratum Voynich S1/S2 (`15.67–15.78 b/t`) beat Pliny Latin (`23.70 b/t`) by **`-8.0 b/t`**.
  3. **What survives from `MDL-1`**: Even after smoothing, `Compact @ 2,186` (`13.492 b/t` 1-stratum; `18.415 b/t` multi-stratum) remains **strictly lower MDL** than `Compact @ 4,493` (`14.460` / `20.400 b/t`), confirming that the `2,307` pruned parameters from `4,493 -> 2,186` do not pay for their model bits on held-out quires (`Data` improves slightly `12.61 -> 12.58 b/t` while `Model` drops by half `1.85 -> 0.92 b/t`).

---

## 5. Mandatory Revisions Applied to Phase v8.4 Report

1. **Fix `Bug 4A-1`**: Replace the asymmetric `DF <= 2` (`+18.6pp / +25.9pp`) claim in `voynich_v8_4_s1_residual_and_mdl_report.md` with the audited symmetric `DF <= 1 / 2` results and S1 Pharma label-folio check (`-0.001`).
2. **Fix `Bug 4A-2`**: Qualify the `GKF -> KF` discriminator accuracy table as confounded by the discriminator split (`+66.1pp` on Hand 3), and anchor H3's refutation on the discriminator-free pure cross-entropy audit (`S1 Delta = -0.13 b/t = -1.0%`, 9x smaller than `S2 -1.13 b/t`).
3. **Update `H2` Diagnosis with Audit 3**: State explicitly that **folio-level binary presence/absence under-dispersion** (`Binary AUC = 0.822` vs `L1 Rate AUC = 0.575`; `21/22` `SYN+` trigrams smeared into `+12.6` extra folios; `Fano 4.71 vs 3.01`), **not** missing rare trigrams (`-0.4pp` when excluded), drives Scribe 1's `65.6%` (`AUC 0.833`) residual.
4. **Revise Block B Headlines (`Bugs 4B-1` & `4B-2`)**: Present both the unsmoothed hard-zero MDL ledger AND the audited 1-parameter smoothed & matched 1-stratum MDL ledger, updating `MDL-2` and `MDL-3` verdicts so `Compact-lambda @ 2,186` (`18.415 b/t` multi-stratum; `13.492 b/t` 1-stratum) is properly recorded as beating `AddLogLin`, `C-S2`, `Char 4-gram`, `Dante`, and `Pliny`.
