# Independent Third-Party Peer Review & Adversarial Stress-Test Report: Phase `v8.2` (`Carbon` Audit of True Parameter Compression, Non-Additive Part Phonotactics & Single-Scribe Quire Asymmetry)

- **Reviewed Target (`feat/v8-2-compact-additive-and-s1`, HEAD `cfe701a`, base `2a8911e` / `9b3ed53`)**:
  - **Phase `v8.2` (`cfe701a`)**: [`analyze_v8_2_compact_additive_and_s1.py`](analyze_v8_2_compact_additive_and_s1.py) / [`logs/run_v8_2_compact_additive_and_s1.log`](logs/run_v8_2_compact_additive_and_s1.log) (`581.6s`, `SEED = 42`, `PYTHONHASHSEED = 42`) / [`voynich_v8_2_compact_additive_report.md`](voynich_v8_2_compact_additive_report.md)
- **Independent Adversarial Verification Script & Log**:
  - [`audit_v8_2_carbon_review.py`](audit_v8_2_carbon_review.py) / [`logs/run_v8_2_carbon_audit.log`](logs/run_v8_2_carbon_audit.log) (`578.2s`, `exit=0`, `SEED = 42`, `PYTHONHASHSEED = 42`, `Python 3.12.16`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `ZL3b-n.txt` read-only invariance verified before and after execution via SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`)
- **Overall Final Verdict**: **PASS ON CORE FALSIFICATION (`<= 2,500`-PARAM CORPUS CLOSURE REFUTED) & `-60%` HARD-ZERO COMPRESSION (`61.5 ± 2.0%`), SUBJECT TO 4 CONCRETE CODE/ACCOUNTING FIXES & 4 MANDATORY SCIENTIFIC RECALIBRATIONS**
  - Zero test-quire leakage (`2,487 / 2,487` `100.000%` bit-identical poison-canary tokens across all 3 repaired/steel-man models), 1-to-1 log-to-report numerical parity (`14/14` headline anchors in `v8.2`), cross-process `PYTHONHASHSEED=1 vs 2` bit-determinism (`f0af1a7d863d1e3d == f0af1a7d863d1e3d`), and zero reliance on retracted hypotheses (`AGENTS.md` Rule 5) are verified.
  - **Core positive & negative empirical findings survive—and sharpen—after bug and confound repair**:
    1. **Clean `-60%` Hard-Zero Compression (`4,493` all-inclusive parameters on `Scribe 2`)**: Removing `v8.2`'s counterproductive `fix_p1_bal` perturbation (`Bug 1D`) improves **`Clean C12v4r-Compact-4k5` (`K=200, B=75, T=80`)** from `v8.2`'s `64.5 ± 0.5%` to **`combined = 61.5 ± 2.0% (AUC = 0.728)`** across 3 `GKF(5)` seeds (`word = 53.8 ± 1.5%`, `bi = 55.2 ± 0.9%`, `char3 = 66.3 ± 1.3%`) while strengthening 4-page Strict 7-Frame bifolio cohesion from `Z = -2.06 ± 1.10` to **`Z = -2.55 ± 1.30`** — decisively outperforming `v8.1r` naive frequency pruning (`5,202` tabular params, `72.1%`, `char3 = 78.7%`) with fewer parameters.
    2. **Strict `<= 2,500` All-Inclusive Falsification (`K=200, B=75, T=80` Fixed)**: Our repaired **`C12v4r-True2k3`** (`2,186` all-inclusive parameters on `Scribe 2`; `2,427` all-inclusive on `Scribe 1` — strictly `<= 2,500` on *both* strata without `v8.2`'s silent `K=160, T=65` shrinkage) achieves 3-seed `GKF(5)` **`combined = 75.9 ± 0.7% (AUC = 0.853, char3 = 75.5 ± 1.9%, Bifolio Z = -3.17 ± 0.75, 3/3 p < .05)`**, rigorously confirming that corpus-wide `< 2,500`-parameter closure is falsified (`4,500–11,000` parameters required), while **failing completely on both Dante's 14th-century Italian (`90.4%`, `AUC = 0.983`) and Pliny's Latin (`92.5%`, `AUC = 0.999`)**.
  - **Conversely, this audit exposes 4 concrete code/accounting defects and 4 major scientific recalibrations**:
    1. **4 Code & Accounting Defects Fixed**: (**Bug 1A**) `v8.2`'s `"1. C12v3-Clean"` drifted from `v8.1r`'s `11,050p / 57.1%` to `11,060p / 59.1%` (`first token divergence at index 1618: 'sasal' vs 'sasdy'`) because `s_slot_cnt` was moved outside the non-template branch (`199 -> 209`, `+10` params); (**Bug 1B**) `v8.2`'s `C12v4-AddLogLin` (`90.4%`, `c3 = 94.1%`) was unfairly handicapped by unconverged `max_iter=35, tol=2e-2` and stripped auxiliary mechanics (`fast_bi`, `_part_echo`, `loc_m`/`fav_m`, part waves, `-m` brake, `_has_collision_v3`); (**Bug 1C**) `v8.2` omitted `25` learned continuous parameters (`9` `p_use_lex` + `14` `wave_sigmas` + `2` `rho_s/rho_i`), overran the `<= 2,500` budget on `"Compact-2k4"` (`2,692` all-incl on S2; `3,073` on S1), and silently shrank `K: 200 -> 160, T: 80 -> 65`; and (**Bug 1D**) `fix_p1_bal` double-counted line-1 `p/f` inside `lex_tables["p1_start"]`, yielded **zero `Scribe-1 char3` improvement (`65.2% -> 65.2%`)**, and weakened `Bifolio Z`.
    2. **4 Mandatory Scientific Recalibrations**: (i) **True Intrinsic Non-Additivity Beyond 1-Way Zero-Support**: In our 100% apple-to-apples **`SteelMan-AddLogLin`**, restoring convergence + full auxiliary mechanics improves `Unmasked` (`1,620` all-incl) from `90.4% (c3=94.1%)` to **`84.6% (c3=88.0%)`**, and adding the exact binary `0/1` 1-way `TRAIN` support mask (`SteelMan-AddLogLin-1WayMasked`, `2,416` all-incl) cuts `char3` by `-6.4pp` (`88.0% -> 81.6%`) and `combined` by `-4.7pp` (`84.6% -> 79.9%`) **yet still fails at `79.9%` (`+4.9pp` worse than `C12v4r-True2k3`'s `75.0%` at `2,186` params)** — proving Voynich `(Prefix, Core-Stem, Suffix)` combinations are **intrinsically non-additive (requiring specific 2/3-way joint affinities)**, not merely 1-way `0%` bans; (ii) **Refutation of the `"Scribe-2 52.6% Cognitive Asymmetry"` Overclaim**: `Scribe 2` (`45` folios) concentrates all `20` `Balneo-B` folios (`44.4%` of folios) inside **one single quire (`Quire M`)**, starving `GKF(5)` `TRAIN` folds of `Balneo-B` — under Within-Quire `5x2` CV (where `Quire M` is split 50/50), **`Scribe 2` jumps `+15.6pp` on `Compact-4k5` `char3` (`52.2% -> 67.8%`, `comb 57.8%`) and `+13.3pp` on `True2k3` `char3` (`57.8% -> 71.1%`, `comb 68.9%`), closely tracking `Scribe 1` (`71.0% / 61.6%` and `77.7% / 75.4%`)**, while matching sample power (`Scribe 1` subsampled to `n = 45`) lowers `Scribe 1` `GKF(5)` `True2k3` `comb` from `73.7%` to **`62.9 ± 5.5%`**; (iii) **Exact 2-Quire Anatomy of `Scribe 1`'s `65.2%` Ceiling**: `Pharma-A` (`16f`, `2,136` tokens) resides **exclusively in two quires (`O` and `S`)** and diverges strongly from `Herbal-A` (`95f`, `7,425` tokens) (`char3 JSD = 0.09289`: `keo 5.99x`, `oke 5.68x`, `eol 5.22x`, `eeo 3.76x` higher; `tch 9.1x`, `otc 13x`, `cha 16x`, `hai 40x` lower); and (iv) **Paragraph Line-1 `p/f` (`15.5x`) Is Real Paleography But Not the Driver of `Scribe-1 char3 = 65.2%`**.

---

## 1. Checkpoint 1 — Code Integrity, 1-to-1 Parity, Poison-Canary Audit & 4 Concrete Code/Accounting Defects (`[AUDIT 1]`)

### 1.1 Verified Integrity Controls (`[1.1–1.4]`)
- **Read-Only Corpus**: `ZL3b-n.txt` SHA-256 (`bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`) verified bit-identical pre- and post-audit (`3,996` `P_body` lines, `31,893` tokens, `7,886` types across `204` folios).
- **1-to-1 Log/Markdown Parity**: Automated anchor checks confirm `14/14` headline figures in `v8.2` match 1-to-1 between `logs/run_v8_2_compact_additive_and_s1.log` and `voynich_v8_2_compact_additive_report.md`.
- **Active Poison-Canary Zero-Leakage Proof**: Overwriting all `2,487` tokens/cores of held-out `te_fols[:6]` with `"zzzzz"` and raw IVTFF with `"POISON_CANARY"` yields **`2,487 / 2,487` (`100.000%`) bit-identical tokens** across `C12v4r-CleanP1 (Repaired)`, `C12v4r-True2k3 (<=2.5k All-Incl)`, and `SteelMan-AddLogLin-1WayMasked` (`zero` `"zzzzz"` emitted, identical fold-level `(rho_sheet, rho_inter)`).
- **Cross-Process `PYTHONHASHSEED` Determinism**: Separate subprocesses executed under `PYTHONHASHSEED=1` vs `PYTHONHASHSEED=2` yield **`100%` identical SHA-256 token-stream prefixes (`f0af1a7d863d1e3d == f0af1a7d863d1e3d`)** for `C12v4r-True2k3`.

### 1.2 Four Concrete Code & Accounting Defects Uncovered and Repaired (`[1.5–1.6]`)

| Defect ID | Location in `analyze_v8_2...py` | Exact Defect Uncovered | Repaired Verification (`logs/run_v8_2_carbon_audit.log`) |
|---|---|---|---|
| **Bug 1A** *(Moderate)* | Line 310 (`s_slot_cnt` indentation in `build_c12v4_params`) | `v8.2` labeled row 1 `"1. C12v3-Clean (v8.1r Base)"`, yet moved `s_slot_cnt[(slot, s)] += 1` outside the `if ms not in allow_T:` branch (`d_s_slot: 199 -> 209`, `+10` params), diverging from genuine `v8.1r C12v3-Clean` at token index `1,618` (`sasal` vs `sasdy`) and drifting Seed-0 `GKF(5)` `combined` from `57.1%` to `59.1%`. | Restoring exact `v8.1r` baseline execution (`aud81.fit_and_gen_c12v3`) reproduces `11,050` tabular (`11,075` all-incl) parameters and `combined = 57.1% (AUC = 0.649, Bifolio Z = -3.12)`. |
| **Bug 1B** *(Major)* | Lines 586–740 (`build_addloglin_params` / `gen_addloglin_folio`) | `v8.2` blamed `C12v4-AddLogLin`'s `90.4%` (`char3 = 94.1%`) collapse entirely on softmax leaking non-zero probability to `0%` pairs, **but `AddLogLin` failed to converge (`max_iter=35, tol=2e-2`) and was stripped of `fast_bi`, `_part_echo`, `loc_m`/`fav_m`, part-level `wave_mults`, the `-m` non-end brake, and `_has_collision_v3`**. | Our 100% apple-to-apples **`SteelMan-AddLogLin-Unmasked`** (`max_iter=50, tol=1e-2` + full `C12v4r-True2k3` auxiliary mechanics) recovers **`-5.8pp` on `combined` (`90.4% -> 84.6%`) and `-6.1pp` on `char3` (`94.1% -> 88.0%`)** before any zero-support mask is added. |
| **Bug 1C** *(Major)* | Lines 258, 396–434 (`tabular_free_params` & `compact_2k4`) | (i) `tabular_free_params` omitted **`25` learned continuous parameters** (`9` `p_use_lex` rates + `14` `wave_params` sigmas + `2` fold-level `rho_sheet/rho_inter`); (ii) `"C12v4-Compact-2k4"` **overran the pre-registered `<= 2,500` budget** (`2,667` tabular / **`2,692` all-inclusive** on S2; `3,048` tabular / **`3,073` all-inclusive** on S1); and (iii) silently shrank `K: 200 -> 160` and `T: 80 -> 65`, confounding transition compression with inventory shrinkage. | **`C12v4r-True2k3`** holds `K=200, B=75, T=80` strictly fixed and fits within `<= 2,500` **all-inclusive** on *both* strata (**`2,186`** on S2 [`2,161` tab + `25` cont]; **`2,427`** on S1 [`2,402` tab + `25` cont]). |
| **Bug 1D** *(Moderate)* | Lines 285–292, 540 & 895 (`fix_p1_bal=True`) | Applying `p1_up` on top of `lex_tables["p1_start"]` double-counted line-1 `p/f` enrichment, failed to lower `Scribe-1 char3` (`65.2% -> 67.9%` in `v8.2`; **`65.2% -> 65.2%`** even when decoupled in `C12v4r-CleanP1`), and weakened Seed-0 `Bifolio Z` (`-3.12 -> -2.21 / -0.81`). | Setting `fix_p1_bal=False` on `Compact-4k5` (`Clean C12v4r-Compact-4k5`, `4,493` all-incl) **improves 3-seed `GKF(5)` `combined` from `64.5 ± 0.5%` to `61.5 ± 2.0%` and strengthens `Bifolio Z` from `-2.06 ± 1.10` to `-2.55 ± 1.30`**. |

### 1.3 Exact All-Inclusive Parameter Accounting (`[1.6]`, `Scribe 2` & `Scribe 1`)

| Model Variant | Inventory `(K, B, T)` | `Scribe 2` Tabular | **`Scribe 2` All-Inclusive (`+25`)** | `Scribe 1` Tabular | **`Scribe 1` All-Inclusive (`+25`)** | `<= 2,500` Budget Compliance |
|---|---:|---:|---:|---:|---:|---|
| `v8.1r C12v3-Clean` | `(200, 75, 80)` | `11,050` | **`11,075`** | `13,308` | **`13,333`** | Reference baseline |
| `v8.2r C12v4r-CleanP1` *(Repaired)* | `(200, 75, 80)` | `11,052` | **`11,077`** | `13,310` | **`13,335`** | Full-table diagnostic |
| `v8.2 C12v4-Compact-4k5` | `(200, 75, 80)` | `4,470` | **`4,495`** *(`4,493` w/o `P1Bal`)* | `5,181` | **`5,206`** *(`5,204` w/o `P1Bal`)* | `-59.4%` (`~4.5k` tier) |
| `v8.2 "C12v4-Compact-2k4"` | **`(160, 75, 65)`** *(shrunk!)* | `2,667` | **`2,692`** | `3,048` | **`3,073`** | **OVERRUN (`+192` S2 / `+573` S1)** |
| `v8.2 AddLogLin-Handicapped` | `(200, 75, 80)` | `753` | **`778`** | `660` | **`685`** | Unconverged / stripped aux |
| **`v8.2r C12v4r-True2k3` *(Repaired)*** | **`(200, 75, 80)`** *(fixed!)* | **`2,161`** | **`2,186`** | **`2,402`** | **`2,427`** | **STRICT PASS (`<= 2,500` on both S2 & S1)** |
| `v8.2r SteelMan-AddLogLin-Unmasked` | `(200, 75, 80)` | `1,595` | **`1,620`** | `1,576` | **`1,601`** | Strict pass (additive control) |
| `v8.2r SteelMan-AddLogLin-1WayMasked` | `(200, 75, 80)` | `2,391` | **`2,416`** *(`+796` mask DoF)* | `2,532` | **`2,557`** *(`+956` mask DoF)* | `<= 2.5k` on S2 (1-way zero-mask test) |

---

## 2. Checkpoint 2 — Confound-Free Steel-Man `AddLogLin` Showdown: Isolating 1-Way Zero-Support Leakage vs Intrinsic Multi-Part Non-Additivity (`[AUDIT 2]`)

### 2.1 Seed-0 Quire-Disjoint `GKF(5)` Showdown Across Repaired & Steel-Man Models (`[AUDIT 2]`)

To test `v8.2`'s central theoretical claim—that *"preserving hard zero probabilities (`0%` forbidden transitions) is the fundamental reason multiplicative pruning succeeds while additive log-linear scoring collapses to `90.4%`"*—we constructed **`SteelMan-AddLogLin`**, which shares **100% identical** `K=200` shared lexicon, `T=80` template ratios, `fast_bi_c`, `_part_echo_v3_clean`, `loc_m`/`fav_m` recency, part-level `wave_mults`, `-m` non-end brake, and `_has_collision_v3` with `C12v4r-True2k3`, and evaluated **identical converged softmax weights** (`_ADD_FIT_CACHE`) with (`1WayMasked`) and without (`Unmasked`) exact `0/1` binary `TRAIN` `(P, M0)`, `(M_prev, M_next)`, and `(M_last, S)` zero-support masks:

| Model (`Seed 0 GKF(5)`, `204` Folios) | S2 All-Incl Params | OOF Types (`Hapax%`) | `word` | `bi` | `char3` | `(p,s)` | **`combined (AUC)`** | `Scribe 1` `c3/comb` | `Scribe 2` `c3/comb` | Bifolio `Z (p)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1. True v8.1r C12v3-Clean`** | `11,075` | `5,867 (65.6%)` | `52.2%` | `49.0%` | `62.0%` | `55.4%` | **`57.1% (0.649)`** | `65.2 / 60.7%` | `50.0 / 50.0%` | **`-3.12 (.0005)`** |
| `2. Repaired C12v4r-CleanP1` | `11,077` | `5,777 (65.1%)` | `53.7%` | `52.7%` | `63.0%` | `56.6%` | `59.8% (0.665)` | `65.2 / 60.3%` | `53.3 / 50.0%` | `-0.81 (.2149)` |
| `3. v8.2 C12v4-Compact-4k5` | `4,495` | `5,253 (65.4%)` | `54.2%` | `54.4%` | `66.2%` | `64.2%` | `64.2% (0.743)` | `69.6 / 64.3%` | `52.2 / 51.1%` | `-2.12 (.0185)` |
| **`4. Repaired C12v4r-True2k3`** | **`2,186`** | `6,223 (70.4%)` | `65.9%` | `61.3%` | `77.0%` | `72.3%` | **`75.0% (0.851)`** | `71.4 / 73.7%` | `57.8 / 54.4%` | **`-2.37 (.0075)`** |
| `5. SteelMan-AddLogLin-Unmasked` | `1,620` | `7,418 (76.1%)` | `65.9%` | `61.5%` | `88.0%` | `71.3%` | **`84.6% (0.957)`** | `87.5 / 84.8%` | `72.2 / 60.0%` | `-2.67 (.0030)` |
| **`6. SteelMan-AddLogLin-1WayMasked`** | **`2,416`** | `5,829 (68.3%)` | `64.5%` | `66.7%` | `81.6%` | `72.5%` | **`79.9% (0.881)`** | `83.9 / 81.2%` | `61.1 / 55.6%` | **`-3.10 (.0010)`** |

### 2.2 Mandatory Scientific Recalibration (Overclaim 1 — Decomposing the `90.4%` Additive Collapse)
The confound-free `SteelMan-AddLogLin` experiment (`[2.1]`) decomposes the gap between `v8.2`'s `AddLogLin` (`90.4%`) and full `C12v3-Clean` (`57.1%`) into **three distinct, exact components**:
1. **`-5.8pp` Was Artificial Handicap (`90.4% -> 84.6%`)**: Simply converging the optimizer and restoring `fast_bi`, echo, recency, waves, and `-m`/collision filters lowers `combined` from `90.4%` to `84.6%` (`char3: 94.1% -> 88.0%`).
2. **`-4.7pp` (`-6.4pp` on `char3`) Is Genuine 1-Way Zero-Support Leakage (`84.6% -> 79.9%`)**: Adding exact binary `0/1` pairwise zero masks eliminates `1,589` chimeric word types (`7,418 [76.1% Hpx] -> 5,829 [68.3% Hpx]`), proving `v8.2` was *partially* right that unmasked softmax leaks probability into unattested adjacent pairs.
3. **`+22.8pp` Remaining Above `C12v3-Clean` (`79.9%` vs `57.1%`; and `+4.9pp` Worse Than `C12v4r-True2k3`'s `75.0%` Despite Using `+230` More Parameters!) Proves Intrinsic Multi-Part Non-Additivity**: Even *with* exact 1-way `0%` bans enforced, grouped additive scoring fails (`79.9%, char3 = 81.6%`). Voynich `(Prefix, Core-Stem, Suffix)` structure is **intrinsically non-additive**: specific whole-stem/prefix combinations select specific suffixes (`qo+k -> -edy/-aiin`, `ch+o -> -l/-r`, `d+ai -> -in`) via **2- and 3-way joint interaction habits** that cannot be factored into a sum of group weights plus pairwise `0/1` bans.

---

## 3. Checkpoint 3 — 3-Seed `<= 2,500` All-Inclusive Verification & Deconfounding the `"Scribe-2 52.6% Asymmetry"` Overclaim (`[AUDIT 3]`)

### 3.1 3-Seed `GKF(5)` Evaluation of `Clean C12v4r-Compact-4k5` and `Repaired C12v4r-True2k3` (`[3.1]`)

| Model (`3` `GKF(5)` Seeds = `1,224` Docs) | All-Incl Params (`S2 / S1`) | `word (±SD)` | `bi (±SD)` | `char3 (±SD)` | `(p,s) (±SD)` | **`combined (±SD, AUC)`** | `Scribe 1` `c3 / comb` | `Scribe 2` `c3 / comb` | 3-Seed Bifolio `Z` (`p<.05`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Clean C12v4r-Compact-4k5`** *(`fix_p1_bal=False`)* | **`4,493 / 5,204`** | **`53.8 ± 1.5%`** | **`55.2 ± 0.9%`** | `66.3 ± 1.3%` | `61.8 ± 1.5%` | **`61.5 ± 2.0% (0.728)`** | `68.6±2.7 / 61.2±3.3%` | `55.6±4.0 / 51.5±1.4%` | **`-2.55 ± 1.30` (`2/3`)** |
| *(cf. `v8.2` `Compact-4k5` w/ `fix_p1_bal=True`)* | `4,495 / 5,206` | `53.8 ± 1.5%` | `52.5 ± 1.5%` | `67.4 ± 1.0%` | `63.6 ± 1.0%` | `64.5 ± 0.5% (0.743)` | `68.0±1.5 / 62.6±1.7%` | `54.1±1.4 / 52.2±0.9%` | `-2.06 ± 1.10` (`2/3`) |
| **`Repaired C12v4r-True2k3`** *(`K=200, T=80` fixed)* | **`2,186 / 2,427`** | `68.2 ± 1.7%` | `62.1 ± 1.2%` | `75.5 ± 1.9%` | `74.5 ± 1.7%` | **`75.9 ± 0.7% (0.853)`** | `72.5±0.9 / 74.1±2.0%` | `59.3±1.0 / 55.2±0.5%` | **`-3.17 ± 0.75` (`3/3`)** |

- **Verified Compression Boundary**: With `K=200, B=75, T=80` held strictly invariant and all `25` continuous parameters counted, **`Clean C12v4r-Compact-4k5` (`4,493` params)** reaches **`61.5 ± 2.0%`** (`-10.6pp` better than `v8.1r` naive pruning at `5,202` tabular params), whereas compressing strictly under `2,500` all-inclusive parameters (**`C12v4r-True2k3`: `2,186` S2 / `2,427` S1**) hits a hard corpus-wide wall at **`75.9 ± 0.7%`** despite preserving 4-page bifolio waves across `3/3` seeds (`Z = -3.17 ± 0.75`).

### 3.2 Exposing the `"Scribe-2 52.6% Cognitive Asymmetry"` Evaluation Confound (`[3.2]`, Seed 0)

`v8.2` highlighted as a headline finding that *"Scribe 2 stays at coin-flip (`52.6 ± 1.0%`) even at `~2.7k` parameters while Scribe 1 rises to `71.1%` (`74.1%` on `True2k3`), demonstrating a striking cognitive asymmetry between scribes."* Auditing the quire topology and classifier sample size of `Scribe 2` vs `Scribe 1` reveals **two severe evaluation confounds** behind that gap:
1. **`Quire M` Single-Quire Genre Isolation (`20 / 45` `Scribe-2` Folios = `44.4%`)**: All `20` `Balneo-B` (biological/bathing) folios of `Scribe 2` reside in a **single physical quire (`Quire M`)**, whereas the remaining `25` folios are `Herbal-B`. Under Quire-Disjoint `GKF(5)`, whenever `Quire M` is held out as test (`44.4%` of `Scribe 2`'s evaluation weight!), **`TRAIN` contains `0` `Balneo-B` folios** — starving *both* the generator (which falls back to `(Hand 2, Lang B)` `Herbal-B`) *and* the out-of-fold classifier (whose `TRAIN` split has never seen real vs synthetic `Balneo-B` discrepancy patterns!).
2. **Sample-Size Power Asymmetry (`n = 45` Folios vs `n = 112` Folios)**: A high-dimensional TF-IDF `char3`/`combined` logistic classifier trained on `~36` `Scribe-2` train folios (`n = 45` total) has substantially lower statistical detection power than one trained on `~90` `Scribe-1` train folios (`n = 112` total).

Controlling both confounds directly (`[3.2]` — subsampling `Scribe 1` to `n = 45` folios under `GKF(5)`, and evaluating Within-Quire `5x2` CV where `Quire M` is split 50/50 between `TRAIN` and `TEST`) collapses the alleged inter-scribe asymmetry:

| Compression Tier (Seed 0) | `GKF(5)` `S1 (n=112)` `c3 / comb` | `GKF(5)` **`S1 (matched n=45)`** `c3 / comb` | `GKF(5)` `S2 (n=45, Quire-M starved)` `c3 / comb` | **`5x2` CV `S1 (n=112)` `c3 / comb`** | **`5x2` CV `S2 (n=45, Quire-M split!)` `c3 / comb`** |
|---|---:|---:|---:|---:|---:|
| **`C12v3-Clean (11.1k)`** | `65.2 / 60.7%` | `64.6±4.6 / 59.5±6.3%` | `50.0 / 50.0%` | **`63.4 / 56.7%`** | **`60.0 / 56.7%`** *(exact tie on `comb`!)* |
| **`C12v4-Compact-4k5 (4.5k)`** | `69.6 / 64.3%` | `64.0±3.4 / 62.9±5.2%` | `52.2 / 51.1%` | **`71.0 / 61.6%`** | **`67.8 / 57.8%`** *(`+15.6pp` `c3` jump!)* |
| **`C12v4r-True2k3 (<=2.5k)`** | `71.4 / 73.7%` | **`63.2±4.5 / 62.9±5.5%`** | `57.8 / 54.4%` | **`77.7 / 75.4%`** | **`71.1 / 68.9%`** *(`+13.3pp` `c3` jump!)* |

- **Mandatory Scientific Recalibration (Overclaim 2)**: Once `Quire M` is represented in `TRAIN` (`5x2` CV), **`Scribe 2` degrades under parameter compression in lockstep with `Scribe 1`** (`Scribe 2` `char3`: `60.0% -> 67.8% -> 71.1%`; `combined`: `56.7% -> 57.8% -> 68.9%`, matching `Scribe 1`'s `56.7% -> 61.6% -> 75.4%` within `0.0–6.5pp`). **Neither scribe can be generated by a `<= 2,500`-parameter rule card once genre holdout starvation and sample power (`n = 45` vs `n = 112`) are controlled.**

---

## 4. Checkpoint 4 — Deep Anatomy of `Scribe 1` (`Currier A`): `Pharma-A` 2-Quire Divergence & `CleanP1` Feature Audit (`[AUDIT 4]`)

### 4.1 Why Even Full-Lexicon `C11c-TrainRho (18,720p)` Hits `65.2%` on `Scribe 1` and Drops `-6.8pp` (`58.4%`) on `Herbal-A` (`[4.1]`)
`v8.2`'s discovery that full-lexicon `C11c-TrainRho` (`~2,000` words + `char4`) also scores `char3 = 65.2%` (`comb = 59.4%`) on `Scribe 1` (`112f`) and drops `-6.8pp` to `58.4%` on `Herbal-A` (`95f`) is **genuinely novel and verified**. Our quire-level distributional audit (`[4.1]`) pinpoints the exact structural mechanism:
- **`Pharma-A` (`16` folios, `2,136` tokens) exists exclusively in two quires: `Quire O` (`89` lines) and `Quire S` (`135` lines)**, whereas `Herbal-A` (`95` folios, `7,425` tokens) spans Quires `A–H` and `I/J/K`.
- Between real `Herbal-A` and real `Pharma-A` (both written by `Scribe 1` in `Currier A`), **`char3` Jensen-Shannon divergence reaches `JSD = 0.09289`** — driven by a massive shift from `tch/ch` herbal stems to `keo/oke/eol/eeo` pharmaceuticaljar stems:
  - **`Pharma-A` enriched (`per-token rate vs Herbal-A`)**: `keo = 159` vs `87` (**`5.99x`**), `oke = 249` vs `144` (**`5.68x`**), `eol = 235` vs `148` (**`5.22x`**), `eeo = 105` vs `92` (**`3.76x`**).
  - **`Herbal-A` enriched (`per-token rate vs Pharma-A`)**: `hai = 145` vs `1` (**`40x`**), `cha = 227` vs `4` (**`16x`**), `otc = 280` vs `6` (**`13x`**), `tch = 469` vs `14` (**`9.1x`**).
- Because `Pharma-A` is split across only **two** quires (`O` and `S`), whenever `Quire S` (`135` lines = `60.3%` of all `Pharma-A`) is held out in `GKF(5)`, the `HLI` stratum `(1, A, P)` must estimate all `Pharma-A` parameters from just **`89` lines (`Quire O`)**, creating finite-sample cross-quire variance that neither `C11c-TrainRho` nor `C12v3-Clean` can eliminate without overfitting.

### 4.2 `Scribe-1` `char3` Feature Audit After Removing `P1Bal` Lexicon Double-Counting (`[4.2]`, Seed 0 OOF)

| `Scribe-1` Feature | Concrete Voynich Examples | `REAL` (`112f`) | `v8.1r C12v3-Clean` | `v8.2r C12v4r-CleanP1` | `v8.2r C12v4r-True2k3` | Diagnostic Verdict |
|---|---|---:|---:|---:|---:|---|
| `pch` | `pchor, opchy, cphol` | `146` | `85` | `89` | `95` | `v8.2`'s jump to `109` came from lexicon double-counting; clean non-lex `p_mult` adds only `+4` because most `pch/phy` tokens are emitted via `K=200` / compound templates. |
| `^pc` | `pchor, pcheol` | `49` | `26` | `25` | `34` | Unchanged without slot-specific `p1_mid` lexicon/template conditioning. |
| `phy` | `cphy, ophy` | `27` | `14` | `13` | `20` | Same (`14 -> 13` in `CleanP1`). |
| **`ry$`** | **`chory, shory, sary, dary`** | **`74`** | `38` | **`71`** | **`66`** | **Fully closed (`38 -> 71` vs `74` real)** via `d_slot_pe_p` / slot-suffix conditioning! |
| **`ory`** | **`chory, shory, kory`** | **`49`** | `24` | **`48`** | **`47`** | **Exact match (`48` vs `49` real)!** |
| **`^lc`** | **`lchol, lchor`** | **`9`** | `27` | **`18`** | `20` | **Overshoot cut by `-50%` (`27 -> 18`).** |
| **`hoy`** | **`choy, shoy`** | **`26`** | `39` | **`27`** | `19` | **Exact match (`27` vs `26` real)!** |
| `^sc` / `ho$` / `hos` | `schol` / `cho` / `chos` | `41 / 249 / 75` | `74 / 317 / 110` | `71 / 324 / 114` | **`48 / 277 / 107`** | Bare-stem `cho/schol` excess shrinks under `True2k3` (`74 -> 48`, `317 -> 277`), confirming `Scribe 1`'s remaining `65.2%` `char3` floor is dominated by cross-quire `Herbal-A`/`Pharma-A` variance rather than `ry$/ory/hoy/eeo`. |
| **`eeo`** | **`cheeor, okeeol, eeor`** | **`197`** | **`190`** | **`195`** | **`186`** | **Already closed within `Scribe 1` (`195` vs `197`).** |

- **Mandatory Scientific Recalibration (Overclaims 3 & 4)**: Real `Scribe 1` paragraph line-1 mid-line `p/f` enrichment (`20.2%` vs `1.3%` = **`15.5x`**, `[PART 2.2]` of `v8.2`) is a **verified descriptive paleographic fact** (scribes embellish the entire top margin line of a paragraph, not only `j = 0`), **but `v8.2`'s `2`-scalar `p1_up / p1_dn` heuristic does not lower `Scribe-1 char3` (`65.2% -> 65.2%`) and must not be enabled in default compact baselines (`Clean C12v4r-Compact-4k5` is `-3.0pp` better without it)**.

---

## 5. Checkpoint 5 — Symmetric Natural-Language Controls on Strictly `<= 2,500`-Param `C12v4r-True2k3` (`[AUDIT 5]`)

To verify that our strictly budget-compliant `C12v4r-True2k3` (`K=200, B=75, T=80`, `<= 2,500` all-inclusive parameters) is not a universal approximator—and to add a **second** non-Italian classical language control (`Pliny's Latin`, evaluated on `107` consecutive non-repeated folios / `8,994` tokens so zero artificial text tiling inflates repetition)—we ran symmetric `GKF(5)` classification (`[5.1]`):

| Target Corpus (`GKF(5)` vs `C12v4r-True2k3`) | Matched Scope | `word` Acc | `bi` Acc | `char3` Acc | **`combined` Acc (`AUC`)** | Control Gate (`>= 90.0%`) |
|---|---:|---:|---:|---:|---:|---|
| **`Dante Italian` (*Divina Commedia*)** | `204f` (`31,893` tok) | **`86.5%`** | **`96.1%`** | **`87.7%`** | **`90.4% (0.983)`** | **PASS (`>= 90.0%`)** |
| **`Pliny Latin` (*Naturalis Historia* Bk 16, untiled)** | `107f` (`8,994` tok) | **`87.9%`** | **`73.4%`** | **`93.0%`** | **`92.5% (0.999)`** | **PASS (`>= 90.0%`)** |
| *(cf. `REAL Voynich P_body` vs `C12v4r-True2k3`)* | `204f` (`31,893` tok) | `65.9%` | `61.3%` | `77.0%` | `75.0% (0.851)` | --- |
| *(cf. `REAL Voynich P_body` vs `Clean Compact-4k5`)* | `204f` (`31,893` tok) | **`53.8%`** | **`55.2%`** | `66.3%` | **`61.5% (0.728)`** | --- |

---

## 6. Summary Matrix: `v8.2` Claims vs Verified Quantitative Novelty vs Mandatory `v8.2r` Corrections

| Dimension | (A) Original `v8.2` Claim | (B) Verified Quantitative Novelty Surviving `v8.2r` Audit | (C) Defect / Overclaim & Mandatory `v8.2r` Correction |
|---|---|---|---|
| **1. Parameter Compression Frontier (`4.5k` vs `<= 2.5k`)** | Dropping redundant suffix tables reaches `64.5 ± 0.5%` at `4,470p`, while `"Compact-2k4 (2,667p)"` falsifies `< 2,500p` corpus closure (`75.9 ± 1.5%`). | **1.** Clean hard-zero factorized compression (**`Clean C12v4r-Compact-4k5`, `4,493` all-incl params, `K=200, B=75, T=80`**) achieves **3-seed `GKF(5)` `combined = 61.5 ± 2.0% (AUC = 0.728, Bifolio Z = -2.55 ± 1.30)`**, beating `v8.1r` naive pruning (`5,202p`, `72.1%`) by **`-10.6pp`**.<br>**2.** Strict `<= 2,500` all-inclusive **`C12v4r-True2k3` (`2,186` S2 / `2,427` S1, fixed `K=200, T=80`)** scores **`75.9 ± 0.7%`** (while failing at `90.4%` on Dante Italian and `92.5%` on Pliny Latin), confirming `< 2,500p` corpus closure is falsified. | **Bug 1A**: Keep `s_slot_cnt` inside the non-template branch (`v8.1r` `57.1%`, avoiding token-`1,618` drift).<br>**Bug 1C**: Always report **all-inclusive parameters (`+25` continuous)** and hold `(K, B, T) = (200, 75, 80)` fixed across compression tiers (`v8.2`'s `"Compact-2k4"` overran `2,500` at `2,692 / 3,073` and shrank `K=160, T=65`). |
| **2. Additive Softmax Failure & Hard Zeros** | `AddLogLin` (`753p`) collapses to `90.4% (char3 = 94.1%)` solely because L2 softmax destroys `0%` forbidden transitions. | Exact binary `0/1` 1-way zero-support masking on converged `SteelMan-AddLogLin` eliminates `1,589` chimeric word types (`7,418 -> 5,829`) and improves `char3` by **`-6.4pp` (`88.0% -> 81.6%`)** and `comb` by **`-4.7pp` (`84.6% -> 79.9%`)**. | **Bug 1B & Overclaim 1 (Major)**: `-5.8pp` of `v8.2`'s `90.4%` collapse was artificial handicap (`unconverged max_iter=35` + stripped `fast_bi`/echo/waves/brakes). Crucially, **even *with* exact 1-way `0%` bans (`SteelMan-AddLogLin-1WayMasked`, `2,416p`), additive scoring still fails at `79.9%` (`c3 = 81.6%`)**, proving **intrinsic 2/3-way non-additivity** of `(Prefix, Core-Stem, Suffix)` combinations. |
| **3. Single-Scribe Compression Asymmetry (`Scribe 2` vs `Scribe 1`)** | `Scribe 2` stays at coin-flip (`52.6 ± 1.0%`) even at `~2.7k` params while `Scribe 1` fails (`71.1%`), showing cognitive asymmetry between scribes. | Under `GKF(5)` (`n = 45`), `Scribe 2` scores `50.0%` (`11.1k`), `51.5 ± 1.4%` (`4.5k`), and `55.2 ± 0.5%` (`2.2k`), confirming zero positive cross-quire leakage in `Scribe 2`. | **Overclaim 2 (Major)**: `Scribe 2`'s apparent `GKF(5)` immunity at `2.2k–4.5k` is an **evaluation artifact of single-quire `Balneo-B` isolation (`Quire M` = `20/45` folios, `0` `TRAIN` `Balneo-B` folios when held out) plus `n = 45` vs `n = 112` sample power**. Under `5x2` CV (`Quire M` split 50/50), **`Scribe 2` jumps to `67.8%` `c3` (`4.5k`) and `71.1%` `c3` / `68.9%` `comb` (`<=2.5k`), matching `Scribe 1`**. |
| **4. `Scribe 1` (`Currier A`) `65.2%` Residual & Paragraph Line-1 `p/f`** | Full-lexicon `C11c` also hits `65.2%` (`58.4%` on `Herbal-A`), paragraph line-1 mid-line `p/f` is `15.5x` (`20.2% vs 1.3%`), and `P1Bal` improves `Herbal-A` to `55.3%`. | **1.** Full-lexicon `C11c` ceiling (`65.2% -> 58.4%` on `Herbal-A`) is verified and traced to **`Pharma-A`'s 2-quire isolation (`O`: `89` lines, `S`: `135` lines) and `char3 JSD = 0.09289` (`keo 5.99x, oke 5.68x` vs `hai 40x, cha 16x, tch 9.1x`)**.<br>**2.** Real top-line mid-line `p/f` enrichment (`20.2% vs 1.3% = 15.5x`) and closure of `ry$ (71 vs 74)`, `ory (48 vs 49)`, `hoy (27 vs 26)`, and `eeo (195 vs 197)` are verified. | **Bug 1D & Overclaims 3/4**: `v8.2`'s `fix_p1_bal` double-counted `lex_tables["p1_start"]`, failed to improve `Scribe-1 char3` (`65.2% -> 65.2%` in `CleanP1`), and attenuated `Bifolio Z` (`-3.12 -> -2.21 / -0.81`). Disable `fix_p1_bal` in compact production baselines (`Clean C12v4r-Compact-4k5`). |
