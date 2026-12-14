# Voynich Manuscript (`ZL3b-n.txt`) Phase v6.2 Decision Gate Report: Label-vs-Body Referential Link & Part-of-Speech Differentiation (Tests A, B, and C vs `C8-H` OOF)

- **Branch**: `feat/v6-2-label-body-link-gate` (branched from `feat/v6-1-orthographic-variants-and-normalization` at `f2afd32`)
- **Corpus**: `ZL3b-n.txt` (strictly read-only; verified untouched via `git diff`)
- **Parser**: [`voynich_parser_v6.py`](voynich_parser_v6.py) (`v6.0r` Post-Carbon-Review edition: `subtype`, `is_clean_object_label`, `words_lenient`, plus full single-word lenient locus recovery)
- **Single Reproducible Analysis Script**: [`analyze_v6_2_label_body_link_gate.py`](analyze_v6_2_label_body_link_gate.py)
- **Exact 1-to-1 Execution Log**: [`logs/run_v6_2_label_body_link_gate.log`](logs/run_v6_2_label_body_link_gate.log) (`241.3s`)
- **Environment & Seed**: `Python 3.12.16 (Linux x86_64)`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `SEED = 42`, `N_PERM = 10,000`, `C8_H_OOF_REPS = 5` (5 independent leak-free 5-fold out-of-fold `C8-H` synthetic corpora using fixed `v5.6`/`v6.0` hyperparameters)
- **Roadmap Reference**: Stage 3 (`v6.2` Decision Gate) of [`roadmap_v6_content_identification.md`](roadmap_v6_content_identification.md), following all protocols finalized in [`peer_review_v6_0_carbon.md`](peer_review_v6_0_carbon.md) and [`voynich_v6_1_orthographic_variants_report.md`](voynich_v6_1_orthographic_variants_report.md).

---

## Executive Summary & Pre-Registered Gate Decision Matrix

Phase `v6.2` evaluates the central branching question of Phase v6 across **three orthogonal tests** (`Test A`, `Test B`, `Test C`), using the three `v6.1`-approved representations (`Raw`, `Tier1A: ii+ -> i`, `Tier1B: ii+ -> i & ee+ -> e`), lenient recovery sensitivity checks (`ParserLenient` & `FullRescuedLen`), and five leak-free `C8-H` OOF negative controls:

| Gate Component | Primary Empirical Result (`log`) | Negative Controls / Sensitivity | Gate Verdict |
|---|---|---|---|
| **Test A: PoS / Functional Differentiation** (`log Part 1`) | Within the **exact same scribe, section, and line-position** (`P2+_init` / `P2+_fin` / `P1_first`), clean labels collapse `qo-` (`0.0–3.2%` vs `6.1–28.1%`) and `Func10` (`0.0–2.2%` vs `2.3–19.4%`) while surging `ok-/ot-/o-` (`51.2–71.2%` vs `8.6–28.5%`). Labels also differ sharply from `P1_first` (`WordJSD = 0.9806`). Within-hand type-disjoint `GroupKFold` (unseen words): **`AUC = 0.7831–0.8668`** (`POOLED` `79.4% / 0.8757`; note `POOLED` base-rate audit in [`peer_review_v6_2_carbon.md`](peer_review_v6_2_carbon.md)). `@Lc` jars (`91.4%` Body-OOV, len `7.00`) differ from `@Lf` plant/roots (`49.5%` OOV, len `5.87`, `p = 1.55e-06`). | Holds inside `H=1 I=P`, `H=2 I=B`, and `H=4 Diag` individually (`GroupKFold AUC = 0.783–0.867`), invariant to lenient recovery, and inside `P_body` label-vocab words favor `LineFin` (`12.42%` vs `8.29%` TF-matched). | **POSITIVE** (Genuine sub-register / morphological slot class) |
| **Test B: Same-Folio Referential Link** (`log Part 2`) | **Zero significant folio-specific vocabulary link** in any individual stratum (`Raw IDF`: `B1_Pharma` `p = 0.2129`, `B2_Balneo` `p = 0.1859`, `B3_Zodiac` `p = 0.1614`, `B4_Astro` `p = 0.3432`, `B5_Cosmo` `p = 0.8339`; all BH-FDR `q >= 0.3548`). `COMBINED_PBODY` (31f): `TypHit = 7.76% vs 7.06% (p = 0.2103)`, `IDF p = 0.1113`. `COMBINED_ALL_PROSE` (46f): `TypHit p = 0.0732`, `IDF p = 0.0644`; once quire-locked (`45f`): `TypHit p = 0.1914`, `IDF p = 0.1782`. | Secondary `Core`, `NonExact Lev==1`, and `o<->qo` checks all `p = 0.08–0.92`. `C8-H` OOF matches Real (`COMBINED_PBODY`: `Z = +0.65` vs `+1.23`). **Power Curve**: `COMBINED_ALL` detects a planted `2%` signal with **`100%` power** (`MDLR80 <= 2%`). | **NULL** (High-powered rejection of >=2–5% folio link) |
| **Test C: Cross-Section Link (`@Lf`/`@Lc` <-> Herbal/Recipes)** (`log Part 3`) | `@Lf` (186 types) hits `H=1` Herbal (`28.49%`) at the exact rate of `C8-H` (`28.17%`, `+0.32pp` Raw; `-0.22pp` Tier1B) and **below** matched `I=P` body controls `C1a` (`43.90%`, `p = 1.000`) & `C1b` (`33.71%`, `p = 0.978`). `@Lf` hits **`0.00% (0/186)`** of Herbal `P1 pos0` and **`0.00% (0/186)`** of Recipe `S_Open pos0`. Reverse Herbal `P1 -> @Lf` is **`0.00% (0/217)`** (`p = 1.000`). `@Lf` -> `S_ALL_Vocab` (`38.17%`) exceeds `C8-H` (`32.58%`) and `C1b` (`32.97%`), **only** because `C8-H` ($H=3$) washes out `L=A` (`f58r/f58v`) and `@Lf` avoids `I=P` high-freq function words; `@Lf` hits `S_Open_pos0..2` at `8.06%` vs `C8-H` `8.92%` (`-0.86pp`) and `C1a` `14.02%` (`p = 1.000`). | Control `C2` shows `@Lf` words hitting Herbal are depleted in `DF_H1 <= 2` (`45.3%` vs `74.8%`, `p = 1.000`) and `@Lf` words hitting Recipes are depleted in `pos 0..2` (`21.1%` vs `29.1%`, `p = 0.9678`). Co-concentration on Herbal `DF_H1 <= 10` is null (`7.69%` vs `8.94%`, `p = 0.5426`). `@Lc` jars hit `H=1` Herbal at `2.86%` (`1/35`) and Recipes at `5.71%` (`2/35`). | **NULL** (No cross-section referential link above `$L/$H` baselines) |

- **Gate Routing Verdict**: **`Test A` Positive + `Tests B & C` Null -> Route B (Non-Referential Procedural / Generative Model Completion for Stage 4 `v6.3`)**, with an explicit structural requirement to incorporate **label-register (`ok-/ot-/o-`, zero-`qo`) morphological rules** alongside the `v6.0` `char3` lexical-constraint wall (`~90%` discriminator).

---

## 0. Part 0: Complete Data Inventory & Stratum Eligibility (`log Part 0`)

### 0.1 Subtype Inventory: Canonical vs `ParserLenient` vs `FullRescuedLen` (`log [0.1]`)
Inspecting `voynich_parser_v6.py` (`v6.0r`) revealed that `parse_zl3b_complete` skips loci whose canonical `clean_voynich_v4` word list is empty (`35` skipped loci total, `26` non-empty under `clean_voynich_lenient`, of which **`24`** belong to clean object labels). Thus, in addition to `ParserLenient` (`1,036` tokens), `analyze_v6_2_label_body_link_gate.py` includes `FullRescuedLen` (`1,060` tokens, rescuing e.g. `@Lc` `otoldy`, `okorolda`, `osheal`, `sodch`, `dindy`; `@Lf` `dararda`, `sada`, `aorar`, `tod`; `@Lz` `otar`, `cyofaiin`, `okaiiny`, `ocfhhy`, `odchdy`, `okchody`, `oia`; `@Ln` `oeoedu`; `@La` `oko`; `fRos @L0` `saeeasa`, `ychais`, `odeedy`, `opaihefchdy`, `sheta`, `cheoky`):

| Subtype | Clean Object Label | Folios | Canonical Tokens (Types) | `ParserLenient` Tokens | `FullRescuedLen` Tokens (Rescued) |
|---|---:|---:|---:|---:|---:|
| `Lf_pharma_plant` | **YES** | 15 | 198 (186) | 198 | 202 (+4) |
| `Lc_pharma_jar` | **YES** | 12 | 35 (35) | 35 | 40 (+5) |
| `Lz_zodiac` | **YES** | 12 | 328 (273) | 328 | 335 (+7) |
| `Ln_balneo_nymph` | **YES** | 8 | 63 (60) | 63 | 64 (+1) |
| `Lt_balneo_tube` | **YES** | 10 | 52 (50) | 53 | 53 (+0) |
| `Lsa_astro_star` | **YES** | 5 | 90 (89) | 90 | 91 (+1) |
| `Lp_herbal_plant` | **YES** | 3 | 4 (4) | 4 | 4 (+0) |
| `L0_diagram_or_margin` | **YES** | 8 | 264 (236) | 265 | 271 (+6) |
| **TOTAL CLEAN LABELS** | **YES** | — | **1,034** | **1,036** | **1,060 (+24)** |
| `P_body` | no | 204 | 31,893 (7,886) | 32,053 | 32,053 (+0) |
| `Cc_circular_prose` | no | 27 | 2,047 (1,160) | 2,075 | 2,075 (+0) |
| `Pb_diagram_block` | no | 11 | 528 (359) | 537 | 538 (+1) |
| `R_radial` | no | 11 | 328 (274) | 331 | 332 (+1) |
| Excluded noise (`1-char` keys, `Lx`, `f2r.15`) | no | — | 166 | 166 | 166 (+0) |

### 0.2 Stratum Eligibility for Test B (`log [0.2]`)
Only multi-folio `($I, $H, $L)` strata with `>= 2` folios containing both clean labels and target prose are eligible for stratified folio permutation:
- **Included**: `B1_Pharma_Pbody` (`I=P, H=1, L=A`, `15` fol, `233` lbl tok, `Q=O,S`), `B2_Balneo_Pbody` (`I=B, H=2, L=B`, `11` fol, `115` lbl tok, `Q=M`), `B3_Zodiac_Cc` (`I=Z, H=4, L=None`, `12` fol, `328` lbl tok vs `Cc_circular_prose`, `Q=J,K,L`), `B4_Astro` (`I=A, H=4, L=None`, `5` fol, `143` lbl tok: `3` w/ `P_body`, `5` w/ AllProse, `Q=I`), `B5_Cosmo` (`I=C, H=4, L=None`, `3` fol, `45` lbl tok: `2` w/ `P_body`, `3` w/ AllProse, `Q=I,J`).
- **Explicitly Excluded (1-Folio Strata)**: `fRos` (`I=C, H=4, L=B, Q=N`, `142` tok), `f66r` (`I=T, H=5, L=B`, `18` tok), `f57v` (`I=C, H=1, L=None`, `5` tok), `f65r` (`I=H, H=3, L=None`, `2` tok), `f41v` (`I=H, H=5, L=B`, `1` tok).
- **Tiny Note (`I=H, H=1, L=A`)**: `f2r` (`ytoail`, `in_body=False`) and `f11v` (`dd`, `in_body=False`) have `1` label token each; neither matches its own folio's `P_body` (`0/2`, `log p.350`).

---

## 1. Part 1 — Test A: Part-of-Speech & Functional Differentiation (`log Part 1`)

### 1.1 Within-Scribe & Within-Section Position-Controlled Comparison (`log [A.1]`)
To eliminate scribe (`$H`), topic (`$I`), language (`$L`), and line-boundary confounds, every clean label subtype is compared directly against `P1_first`, `P2+_init`, `P2+_int`, `P2+_fin`, and `short_<=4` (`<=4` words) body tokens from the **exact same `($H, $I, $L)` domain**:

| Domain & Stratum | Tok (Typ) | MeanLen | TTR30 | `qo-` | `ok-` | `ot-` | `othO` | `allO` | `-dy` | `-aiin` | `F10%` | `Top20%` | `OOV%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H=1, I=P, L=A`: `@Lf_plant_root`** | 198 (186) | **5.87** | 0.989 | **0.0%** | **14.1%** | **17.2%** | 20.2% | **51.5%** | 11.1% | **2.5%** | **0.0%** | **3.0%** | **49.5%** |
| **`H=1, I=P, L=A`: `@Lc_jar`** | 35 (35) | **7.00** | 1.000 | **0.0%** | **25.7%** | **11.4%** | 14.3% | **51.4%** | 14.3% | **0.0%** | **0.0%** | **0.0%** | **91.4%** |
| `H=1, I=P, L=A`: `P1_first` | 44 (43) | 6.50 | 0.985 | 6.8% | 0.0% | 2.3% | 2.3% | 4.5% | 13.6% | 13.6% | 4.5% | 4.5% | 0.0% |
| `H=1, I=P, L=A`: `P2+_init` | 180 (136) | 5.57 | 0.920 | **11.7%** | 3.3% | 0.6% | 9.4% | **13.3%** | 6.1% | **16.7%** | **9.4%** | **18.9%** | 0.0% |
| `H=1, I=P, L=A`: `P2+_fin` | 179 (151) | 5.64 | 0.961 | **6.1%** | 9.5% | 3.4% | 11.2% | **24.0%** | 12.8% | **10.1%** | **3.4%** | **10.6%** | 0.0% |
| `H=1, I=P, L=A`: `short_<=4` | 34 (32) | 6.09 | 0.949 | 5.9% | 2.9% | 0.0% | 17.6% | 20.6% | 11.8% | 23.5% | 5.9% | 17.6% | 0.0% |
| **`H=2, I=B, L=B`: `@Ln_nymph`** | 63 (60) | **5.17** | 0.978 | **3.2%** | **27.0%** | **12.7%** | 15.9% | **55.6%** | 27.0% | 1.6% | **1.6%** | **6.3%** | **22.2%** |
| **`H=2, I=B, L=B`: `@Lt_tube`** | 52 (50) | **5.90** | 0.978 | **1.9%** | **21.2%** | **26.9%** | 23.1% | **71.2%** | 17.3% | 3.8% | **1.9%** | **7.7%** | **40.4%** |
| `H=2, I=B, L=B`: `P1_first` | 82 (74) | 6.44 | 0.958 | 8.5% | 0.0% | 2.4% | 1.2% | 3.7% | 34.1% | 2.4% | 1.2% | 3.7% | 0.0% |
| `H=2, I=B, L=B`: `P2+_init` | 636 (312) | 5.68 | 0.903 | **28.1%** | 1.7% | 0.9% | 6.0% | **8.6%** | 29.9% | 8.6% | **9.7%** | **22.5%** | 0.0% |
| `H=2, I=B, L=B`: `P2+_fin` | 636 (372) | 5.05 | 0.943 | **16.8%** | 4.2% | 4.1% | 20.1% | **28.5%** | 24.5% | 4.4% | **9.0%** | **17.9%** | 0.0% |
| **`H=4 Diag`: `@Lz_zodiac`** | 328 (273) | 5.89 | 0.979 | **0.3%** | **23.2%** | **25.6%** | 21.3% | **70.1%** | 15.9% | 6.1% | **0.9%** | **3.0%** | 45.1% |
| **`H=4 Diag`: `@Lsa_astro_star`** | 90 (89) | 6.09 | 0.996 | **1.1%** | **17.8%** | **22.2%** | 22.2% | **62.2%** | 15.6% | 4.4% | **2.2%** | **2.2%** | 47.8% |
| **`H=4 Diag`: `L0_diag_H4`** | 240 (216) | 5.61 | 0.987 | **0.4%** | 11.7% | 13.8% | 25.8% | **51.2%** | 20.8% | 2.9% | **1.2%** | **4.2%** | 46.7% |
| `H=4 Diag`: `H4_Cc_circ` | 1791 (1047) | 5.49 | 0.969 | 1.7% | 13.6% | 20.2% | 11.3% | 45.0% | 13.2% | 9.1% | 6.6% | 8.8% | 31.0% |
| `H=4 Diag`: `H4_P_init` / `P_fin` | 43 / 43 | 5.86/4.84 | .924/.946 | 7.0/2.3% | 4.7/9.3% | 2.3/9.3% | 0.0/9.3% | **7.0/27.9%** | 4.7/11.6% | 23.3/2.3% | 9.3/2.3% | 18.6/18.6% | 0.0% |

- **BH-FDR Statistical Tests vs BOTH `P2+_init` and `P2+_fin` (`log [A.1]`)**:
  - `@Lf` vs `P2+_init`: `all_o` `q = 3.66e-14`, `ot-` `q = 3.76e-08`, `qo-` `q = 8.06e-07`, `Top20` `q = 2.84e-06`, `-aiin` `q = 7.45e-06`, `Func10` `q = 9.90e-06`, `ok-` `q = 0.000602`.
  - `@Lf` vs `P2+_fin`: `ot-` `q = 2.86e-05`, `all_o` `q = 6.11e-07`, `qo-` `q = 0.000602`, `-aiin` `q = 0.00505`, `Top20` `q = 0.00653`, `Func10` `q = 0.0188`.
  - `@Ln` & `@Lt` vs `P2+_init`: `all_o` `q = 7.95e-17` / `1.18e-22`, `ok-` `q = 1.80e-11` / `3.08e-07`, `ot-` `q = 1.80e-05` / `1.11e-11`, `qo-` `q = 5.14e-06` / `7.16e-06`. Both remain highly significant vs `P2+_fin` (`all_o q = 6.97e-05` / `1.65e-08`, `qo- q = 0.00616` / `0.0051`).
  - `@Lz` vs `H4_P_init` & `H4_P_fin`: `all_o` `q = 2.61e-14` & `2.60e-06`, `Top20` `q = 0.00187` & `0.00187`.
- **Direct Subtype-vs-Subtype Contrasts (`log [A.1]`)**:
  - `@Lf_plant_root` vs `@Lc_jar` (`I=P`): Mean length `5.87` vs `7.00` (MWU `p = 6.49e-05`), **`BodyOOV` `49.5%` vs `91.4%` (`p = 1.548e-06`)**.
  - `@Ln_nymph` vs `@Lt_tube` (`I=B`): Mean length `5.17` vs `5.90` (MWU `p = 0.01475`), `BodyOOV` `22.2%` vs `40.4%` (`p = 0.04283`), `-ol/al` `17.5%` vs `36.5%`.

### 1.2 Labels vs `P1` Paragraph-Opening (`pos 0`), Internal Body Syntax & Classifier (`log [A.2–A.4]`)
- **Labels != `P1_first` (`log [A.2]`)**: Corpus-wide `P1_first` (`707` tok) is **`85.0%` `p/f/t/k`-initial** (`51.3%` `p/f-`) and only **`3.0%` `all_o-`**, whereas `Clean_Labels_ALL` (`1,034` tok) is **`2.0%` `p/f/t/k`-initial** (`0.2%` `p/f-`) and **`58.6%` `all_o-`**, yielding near-maximal divergence **`WordJSD = 0.9806`** (`Pref2JSD = 0.7347`).
- **Behavior of Label-Vocabulary Words Inside `P_body` (`log [A.3]`)**: `356 / 821` (`43.4%`) label types appear in `P_body` (`9,282 / 31,893` tokens = `29.1%`). Inside `P_body`, they shift toward **`LineFin` (`12.42%` vs TF-matched non-label `8.29%`)** and avoid `P1_pos0` (`0.18%` vs `0.77%`) and `LineInit` (`8.02%` vs `10.09%`).
  - Top Label-Enriched (`q < 0.05`): `otaly` (`8` vs `9`, `log2OR = +4.79, q = 4.04e-06`), `okary` (`6` vs `7`, `+4.74, q = 0.000208`), `ary` (`5` vs `10`, `+4.01, q = 0.0054`), `otchdy` (`6` vs `23`, `+3.09, q = 0.0102`), `okaly` (`5` vs `16`, `+3.36, q = 0.0125`).
  - Top Label-Avoided (Body-Exclusive, `q < 0.05`): `daiin` (`1` vs `752`, `q = 5.38e-07`), `chedy` (`0` vs `432`, `q = 0.000238`), `ol` (`0` vs `355`, `q = 0.0019`), `qokeedy` (`0` vs `302`, `q = 0.00915`), `qokeey` (`0` vs `296`), `chey` (`0` vs `282`), `qokain` (`0` vs `277`), `aiin` (`0` vs `277`), `qokedy` (`0` vs `268`), `qokaiin` (`0` vs `260`), `shey` (`0` vs `230`).
- **Out-of-Sample Balanced Char 1–3 Gram Classifiers (`log [A.4]`)**:

| Stratum (`Labels` vs Same-Stratum `P2+` Init/Fin) | `N_lbl / N_body` | Token-CV `BalAcc / AUC` | Type-Disjoint `GroupKFold` `BalAcc / AUC` |
|---|---:|---:|---:|
| `H=1, I=P` (`@Lf+@Lc` vs `P2+` Init/Fin) | `233 / 359` | `74.1% / 0.7882` | **`71.7% / 0.7889`** |
| `H=2, I=B` (`@Ln+@Lt` vs `P2+` Init/Fin) | `115 / 1,272` | `76.7% / 0.8623` | **`76.6% / 0.8668`** |
| `H=4` Diagrams (`Clean Lbl` vs `H4 P_body` Init/Fin) | `658 / 86` | `70.6% / 0.7878` | **`70.8% / 0.7831`** |
| **POOLED (`H=1 P + H=2 B + H=4 Diag`)** | **`1,006 / 1,717`** | **`80.0% / 0.8792`** | **`79.4% / 0.8757`** |
| **POOLED (`Full Rescued Lenient`)** | `1,032 / 1,701` | `80.7% / 0.8841` | **`78.8% / 0.8729`** |

### 1.3 Empirical Facts vs Interpretation (Part 1)
- **Empirical Facts**:
  1. Even after locking scribe (`$H`), section (`$I`), language (`$L`), and line-boundary position (`P2+_init`, `P2+_fin`), clean object labels are strongly differentiated from body words on character 1–3 grams (`GroupKFold` `BalAcc = 79.4%, AUC = 0.8757` on unseen word types) by avoiding `qo-`, `p/f-`, and `Func10` while elevating `ok-`, `ot-`, and other `o-` forms (`51–71%`).
  2. Within `I=P` (`H=1`), `@Lc` jar labels differ significantly from `@Lf` plant/root labels in word length (`7.00` vs `5.87`) and Body-OOV rate (`91.4%` vs `49.5%`).
- **Interpretation**:
  - Label morphology is **not** an artifact of scribe identity, topic drift, line-initial/final layout, or paragraph opening (`P1_first`). Whether semantic (noun/object-label PoS class) or procedural (dedicated `o-/ok-/ot-` label-generation slot rules, with a stricter non-body table for `@Lc`), the distinction is structurally real.

---

## 2. Part 2 — Test B: Same-Folio Referential Link Test (`log Part 2`)

### 2.1 Primary Exact-Match Stratified Permutation Tests (`10,000` Permutations, `log [B.1]`)
Every multi-folio stratum permutes folio prose sets strictly within `($I, $H, $L)` (and additionally within `$Q` in `_QuireLocked` / `_QLOCK`). Note that `B5_Cosmo_AllProse` strictly isolates the `3` `L=None` folios (`f67v2, f68v3, f69r`), keeping `fRos` (`L=B`) excluded:

| Stratum (`Rep = Raw`) | Fol | Typ | `TokHit Obs / Null (Z, p)` | `TypHit Obs / Null (Z, p)` | `IDF Obs / Null (Z, p)` | `Tier1A IDF (p)` | `Tier1B IDF (p)` |
|---|---:|---:|---|---|---|---:|---:|
| `B1_Pharma_Pbody` (`I=P`) | 15 | 230 | `6.01% / 5.57% (+0.39, 0.4217)` | `5.65% / 5.38% (+0.26, 0.4809)` | `0.055 / 0.045 (+0.78, 0.2129)` | `0.056 (0.2442)` | `0.062 (0.1469)` |
| `B1_Pharma_QuireLocked` | 15 | 230 | `6.01% / 5.85% (+0.13, 0.5185)` | `5.65% / 5.59% (+0.05, 0.5618)` | `0.037 / 0.036 (+0.13, 0.4469)` | `0.040 (0.4383)` | `0.046 (0.2445)` |
| `B1a_Pharma_Lf` | 15 | 195 | `7.07% / 6.55% (+0.39, 0.4217)` | `6.67% / 6.35% (+0.26, 0.4809)` | `0.065 / 0.053 (+0.78, 0.2129)` | `0.067 (0.2108)` | `0.073 (0.1221)` |
| `B1b_Pharma_Lc` | 12 | 35 | `0.00% / 0.00% (1.0000)` | `0.00% / 0.00% (1.0000)` | `0.000 / 0.000 (1.0000)` | `0.000 (1.0000)` | `0.000 (1.0000)` |
| `B2_Balneo_Pbody` (`Q=M`) | 11 | 114 | `20.00% / 17.70% (+1.12, 0.1816)` | `20.18% / 17.69% (+1.23, 0.1531)` | `0.114 / 0.093 (+0.90, 0.1859)` | `0.106 (0.2124)` | `0.098 (0.2282)` |
| `B2a_Balneo_Ln` / `B2b_Lt` | 8/10 | 62/52 | `19.05% (0.368)` / `21.15% (0.132)` | `19.35% (0.343)` / `21.15% (0.132)` | `0.111 (0.319)` / `0.120 (0.095)` | `0.105 / 0.108` | `0.105 / 0.085` |
| `B3_Zodiac_Cc` (`I=Z`) | 12 | 318 | `7.93% / 6.03% (+1.58, 0.0783)` | `6.92% / 5.57% (+1.26, 0.1332)` | `0.071 / 0.057 (+1.00, 0.1614)` | `0.071 (0.1614)` | `0.075 (0.1713)` |
| `B3_Zodiac_QuireLocked` | 12 | 318 | `7.93% / 6.82% (+1.20, 0.1494)` | `6.92% / 6.33% (+0.65, 0.3178)` | `0.036 / 0.032 (+0.40, 0.3212)` | `0.036 (0.3212)` | `0.038 (0.3182)` |
| `B4_Astro_AllProse` (`Q=I`) | 5 | 139 | `5.59% / 4.63% (+0.44, 0.3898)` | `4.32% / 3.90% (+0.26, 0.5144)` | `0.040 / 0.032 (+0.57, 0.3432)` | `0.040 (0.4056)` | `0.045 (0.4505)` |
| `B5_Cosmo_AllProse` (`L=None`) | 3 | 44 | `11.11% / 11.12% (-0.00, 0.6677)` | `9.09% / 9.10% (-0.00, 0.6677)` | `0.013 / 0.019 (-0.57, 0.8339)` | `0.020 (0.6677)` | `0.020 (0.6677)` |
| `COMBINED_PBODY` | 31 | 490 | `7.82% / 7.09% (+0.96, 0.2046)` | `7.76% / 7.06% (+0.95, 0.2103)` | `0.055 / 0.045 (+1.23, 0.1113)` | `0.054 (0.1796)` | `0.055 (0.1286)` |
| `COMBINED_PBODY_QLOCK` | 29 | 453 | `8.46% / 7.60% (+1.08, 0.1744)` | `8.39% / 7.52% (+1.14, 0.1626)` | `0.051 / 0.043 (+0.92, 0.1830)` | `0.050 (0.2293)` | `0.052 (0.1565)` |
| `COMBINED_ALL_PROSE` | 46 | 845 | `8.80% / 7.51% (+1.77, 0.0466)` | `8.05% / 7.07% (+1.52, 0.0732)` | `0.064 / 0.053 (+1.54, 0.0644)` | `0.064 (0.0839)` | `0.067 (0.0680)` |
| **`COMBINED_ALL_PROSE_QLOCK`** | **45** | **810** | `8.57% / 7.68% (+1.31, 0.1100)` | **`7.90% / 7.30% (+0.98, 0.1914)`** | **`0.047 / 0.042 (+0.93, 0.1782)`** | `0.047 (0.2064)` | `0.050 (0.1523)` |

- **BH-FDR across the 5 independent strata (`IDF_Score`)**: `Raw q = 0.3548..0.8339`, `Tier1A q = 0.4070..0.6677`, `Tier1B q = 0.3803..0.6677` (zero strata significant).
- **Lenient Sensitivity Check (`log [B.1]`)**: `FullRescuedLen` confirms total invariance (`COMBINED_PBODY`: `Raw IDF p = 0.1113`, `Tier1B IDF p = 0.1286`; `COMBINED_ALL_PROSE`: `Raw TypHit p = 0.0974`, `IDF p = 0.0930`; `Tier1B TypHit p = 0.1056`, `IDF p = 0.0925`).

### 2.2 Secondary Morphological Link Checks, `C8-H` Negative Control & Distance Decay (`log [B.2–B.4]`)
- **Secondary Morphological Checks (`log [B.2]`)**: Testing PCS `core` matching, strictly non-exact `Lev == 1` neighbors, and `o- <-> qo-` prefix swaps yields **zero significant results** across all strata (`COMBINED_PBODY`: `core Raw p = 0.1833`, `core Tier1B p = 0.1017`, `lev1_nonexact Raw p = 0.0897`, `prefix_swap_oqo p = 0.1018`; `COMBINED_ALL_PROSE`: `core Raw p = 0.3751`, `lev1_nonexact Raw p = 0.2081`, `prefix_swap_oqo p = 0.0842`).
- **`C8-H` OOF Negative Control (`5` seeds, `log [B.3]`)**:
  - `B1_Pharma_Pbody (Raw IDF)`: Real `0.055 / 0.045 (Z = +0.78)` vs `C8-H` `0.044±0.009 / 0.041 (Z = +0.22)`.
  - `B2_Balneo_Pbody (Raw IDF)`: Real `0.114 / 0.093 (Z = +0.90)` vs `C8-H` `0.111±0.040 / 0.093 (Z = +0.69)`.
  - `COMBINED_PBODY (Raw IDF)`: Real `0.055 / 0.045 (Z = +1.23)` vs `C8-H` `0.049±0.009 / 0.044 (Z = +0.65)`.
  - Notice that folio label counts correlate positively with folio prose vocabulary size (`Pearson r = +0.436` in `B1`, `+0.125` in `B2`, `+0.593` in `B3`), and quire drift (`Q=O/S`, `Q=J/K/L`) accounts for the small un-locked `Z ~ +1.0..+1.5` drift.
- **Physical Distance Decay (`log [B.4]`)**: In `B1_Pharma_Pbody`, adjacent `d=1` folios actually show higher raw `TypHit` than `d=0` same-folio (`6.64%` vs `5.65%` Raw; `7.32%` vs `6.52%` Tier1B), consistent with quire clustering rather than same-page binding.

### 2.3 Statistical Power Curve (`MDLR@80%`) & Concrete Spotlight (`log [B.5–B.6]`)
To rule out a Type II false negative due to small sample sizes, non-matching label words were planted into each folio's prose vocabulary at rates $\rho \in \{2\%, 5\%, 10\%, 15\%, 20\%\}$ while swapping out equal numbers of `df==1` prose words (`200` Monte Carlo trials × `1,000` permutations each):

| Stratum (Rep) | `MDLR@80%` (`Typ / IDF`) | Power at `rho = 2%` (`Typ` / `IDF a=.05/.01`) | Power at `rho = 5%` (`Typ` / `IDF a=.05/.01`) | Power at `rho = 10%` |
|---|---|---|---|---|
| `B1_Pharma_Pbody` (`Raw` / `Tier1B`) | **`<=5% / <=2%`** | `51% (64%)` / **`97% (98%)`** (`81%/87%`) | **`100% / 100%`** (`100%`) | `100%` |
| `B2_Balneo_Pbody` (`Raw` / `Tier1B`) | **`<=5% / <=5%`** (`<=2%` T1B) | `74% (82%)` / `76% (76%)` | **`100% / 100%`** (`94%/93%`) | `100%` |
| `B3_Zodiac_Cc` (`Raw` / `Tier1B`) | **`<=2% / <=2%`** | **`98% (94%)`** / **`98% (96%)`** | **`100% / 100%`** | `100%` |
| **`COMBINED_ALL_PROSE`** (`Raw` / `Tier1B`) | **`<=2% / <=2%`** | **`100% / 100%` (`a=.01: 100%`)** | **`100% / 100%`** | `100%` |

- **Concrete Same-Folio Spotlight (`log [B.6]`)**: Even though aggregate enrichment is null, a handful of high-IDF same-folio overlaps occur individually (as expected by random sampling of ~845 label types against prose): e.g., `B1` `f89r2` `opcheor` (`globBodyDF=1`), `f99r` `okeoly` (`globBodyDF=3`), `f99v` `doldam` (`globBodyDF=1`); `B2` `f82v` `olkol` (`globBodyDF=1`); `B3` `f70v2` `arar`, `f71r` `oteeol`.

### 2.4 Empirical Facts vs Interpretation (Part 2)
- **Empirical Facts**:
  1. Across `46` multi-folio label pages (`845` canonical types, `864` full lenient types), observed same-folio exact-match rates do not significantly exceed within-stratum permutations once quire `$Q` is locked (`COMBINED_ALL_PROSE_QLOCK`: `TypHit p = 0.1914`, `IDF p = 0.1782`), and zero individual strata pass BH-FDR (`q >= 0.3548`).
  2. Secondary morphological checks (`Core`, `Lev==1`, `o<->qo`) are uniformly null (`p >= 0.0828`).
  3. Statistical power simulations confirm **`100%` power at `rho = 2%`** (`COMBINED_ALL_PROSE`) and **`100%` power at `rho = 5%`** inside each individual domain (`B1`, `B2`, `B3`).
- **Interpretation**:
  - Any folio-specific referential link where >= `2%–5%` of object labels directly reappear in (or morphologically derive from) the same folio's prose is **decisively refuted**.

---

## 3. Part 3 — Test C: Cross-Section Referential Link (`@Lf` / `@Lc` <-> Herbal `$I=H` & Star-Recipes `$I=S`, `log Part 3`)

### 3.1 Label-Subtype × Target-Section Affinity Matrix (`log [C.1]`)
Computing `Raw TypeHit% (Real - C8-H OOF)` across all 7 clean subtypes and 7 target sections immediately exposes a structural artifact in `C8-H` on `I=S[L=A]`:

| Subtype (`Raw Typ`) | `I=P[H1,A]` | `I=H[H1,A]` | `I=H[B]` | `I=B[H2,B]` | `I=S[L=A]` | `I=S[L=B]` | `I=Z[Cc]` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `@Lf_pharma (186)` | `21.0% (+1.9)` | **`28.5% (+0.3)`** | `29.0% (+5.3)` | `21.0% (-4.5)` | `16.7% (+7.5)` | `33.9% (+1.6)` | `14.5%` |
| `@Lc_jar (35)` | `0.0% (-2.3)` | **`2.9% (-1.7)`** | `5.7% (-1.1)` | `8.6% (+1.7)` | `5.7% (+2.9)` | `2.9% (-6.3)` | `0.0%` |
| `@Lz_zodiac (273)` | `20.1% (+3.8)` | `27.1% (+0.6)` | `27.5% (+4.0)` | `20.1% (-4.3)` | `16.1% (+3.7)` | `35.9% (+1.1)` | `22.0%` |
| `@Ln_nymph (60)` | `25.0% (-3.0)` | `40.0% (-0.7)` | `48.3% (-2.0)` | `55.0% (+0.3)` | `23.3% (+0.3)` | `61.7% (+6.7)` | `15.0%` |
| `@Lt_tube (50)` | `16.0% (-2.0)` | `24.0% (-3.6)` | `42.0% (+1.6)` | `44.0% (-2.0)` | `20.0% (-4.8)` | `42.0% (-3.2)` | `18.0%` |
| **`@Lsa_star (89)`** | `20.2% (-2.9)` | `36.0% (+0.2)` | `27.0% (+4.7)` | `19.1% (-6.5)` | **`19.1% (+11.5)`** | `36.0% (+4.3)` | `11.2%` |
| `L0_diag_all (236)` | `16.9% (-0.1)` | `28.0% (+1.4)` | `30.9% (+6.4)` | `25.0% (-1.2)` | `12.7% (+2.1)` | `33.5% (+0.4)` | `15.7%` |

- Notice that **unrelated diagram labels** (`@Lsa_star` `+11.5pp`, `@Lz_zodiac` `+3.7pp`) also exceed `C8-H` on `I=S[L=A]` (`f58r/f58v`), because `$H=3` has `22` `L=B` folios vs only `2` `L=A` folios, so `C8-H` washes out `$L=A` features on `f58r/f58v`! Similarly, `@Lsa_star`, `L0`, `@Lz`, and `@Lf` all show `+4..+6pp` over `C8-H` on `I=H[B]`.

### 3.2 Pharma `@Lf` (`186` types) & `@Lc` (`35` types) -> Herbal (`$I=H`) & Star-Recipes (`$I=S`) vs Controls `C1a`, `C1b`, `C2`, `C3` (`log [C.2–C.4]`)

| Source -> Target Slot (`Raw`) | Target Typ | Real% (Hits) | `C1a` LenCtrl (`p`) | `C1b` Len+TF (`p`) | `C3 C8-H 5x` (Gap) | `Tier1B` Real / `C8-H` |
|---|---:|---:|---|---|---|---:|
| **`@Lf` -> `H_H1_LA_Vocab` (95f)** | 2,661 | **28.49% (53)** | `43.90±2.94% (1.000)` | `33.71±2.70% (0.978)` | `28.17±1.89% (+0.32pp)` | `29.19% / 29.41% (-0.22pp)` |
| `@Lf` -> `H_ALL_Vocab` (128f) | 3,617 | 35.48% (66) | `50.40±2.82% (1.000)` | `41.10±2.75% (0.984)` | `34.19±1.35% (+1.29pp)` | `36.22% / 34.81% (+1.41pp)` |
| `@Lf` -> `H_H1_DF<=2` | 2,264 | 12.90% (24) | `19.83±2.67% (0.998)` | `20.19±2.40% (0.998)` | `10.65±0.80% (+2.26pp)` | `15.14% / 13.73% (+1.41pp)` |
| `@Lf` -> `H_ALL_DF==1` | 2,603 | **6.45% (12)** | `13.01±2.11% (1.000)` | `14.94±2.21% (1.000)` | `8.28±1.89% (-1.83pp)` | `7.57% / 10.49% (-2.92pp)` |
| **`@Lf` -> `H_ALL_P1_pos0`** | 217 | **0.00% (0)** | `1.90±0.88% (1.000)` | `1.73±0.83% (1.000)` | `0.00±0.00% (+0.00pp)` | `0.00% / 0.00%` |
| `@Lc` -> `H_H1_LA_Vocab` | 2,661 | **2.86% (1)** | `29.61±7.21% (1.000)` | `21.15±6.55% (1.000)` | `4.57±1.56% (-1.71pp)` | `2.86% / 5.71% (-2.86pp)` |
| `@Lf` -> `S_ALL_Vocab` (25f) | 3,586 | 38.17% (71) | `43.21±2.88% (0.971)` | `32.97±2.65% (0.025)` | `32.58±0.82% (+5.59pp)` | `39.46% / 33.84% (+5.62pp)` |
| `@Lf` -> `S_LA_Vocab` (2f) | 466 | 16.67% (31) | `16.28±2.37% (0.486)` | `9.09±1.76% (0.001)` | `9.14±1.26% (+7.53pp)` | `17.30% / 9.84% (+7.46pp)` |
| **`@Lf` -> `S_Open_pos0`** | 252 | **0.00% (0)** | `1.92±0.93% (1.000)` | `1.74±0.86% (1.000)` | `0.00±0.00% (+0.00pp)` | `0.00% / 0.00%` |
| **`@Lf` -> `S_Open_pos0..2`** | 662 | **8.06% (15)** | `14.02±2.22% (1.000)` | `8.14±1.66% (0.586)` | `8.92±1.92% (-0.86pp)` | `9.19% / 9.95% (-0.76pp)` |
| `@Lf` -> `S_Rare_DF<=3` | 3,199 | 22.04% (41) | `23.48±2.63% (0.737)` | `23.00±2.53% (0.693)` | `17.53±0.82% (+4.52pp)` | `25.95% / 21.51% (+4.43pp)` |
| `@Lc` -> `S_ALL_Vocab` | 3,586 | **5.71% (2)** | `29.77±7.02% (0.999)` | `21.15±6.43% (0.995)` | `9.14±2.39% (-3.43pp)` | `5.71% / 9.71% (-4.00pp)` |

- **Control `C2` Internal Slot Enrichment (`log [C.2b, C.3b]`)**:
  - Inside `H=1` Herbal (`N=53` `@Lf` hit types): `DF_H1 <= 2` rate is **`45.3%`** vs `74.8±5.8%` for length-matched Herbal words (`p = 1.0000`), and `P1_pos0` is **`0.0%`** vs `4.8%` (`p = 1.0000`) / `6.4%` (`p = 1.0000`).
  - Inside `$I=S` Recipes (`N=71` `@Lf` hit types): `pos 0..2` opening rate is **`21.1%`** vs `29.1±4.9%` for TF-matched Recipe words (`p = 0.9678`), and `pos 0` is **`0.0%`** vs `6.2±2.9%` (`p = 1.0000`).
- **Co-Concentration & Reverse Checks (`log [C.2c, C.4]`)**:
  - `@Lf` pairs from the **same Pharma folio** co-hit the same `H=1` Herbal folio **`44.85% (74/165)` vs `38.93±4.11%` shuffled (`p = 0.0776`)** across all hits, and **`7.69% (4/52)` vs `8.94±3.66%` (`p = 0.5426`)** for Herbal-specific (`DF_H1 <= 10`) hits.
  - Reverse check (`log [C.4]`): **`0 / 217` (`0.00%`)** of all Herbal `P1 pos 0` opening words (and `0 / 156` in `H=1`) appear anywhere in `@Lf` labels vs `2.20±0.97%` (`2.48±1.21%`) for length-matched Herbal interior words (`p = 1.0000`).

### 3.3 Empirical Facts vs Interpretation (Part 3)
- **Empirical Facts**:
  1. `@Lf` and `@Lc` match Herbal (`$I=H`) at or below `C8-H` and matched `I=P` body baselines (`C1a/C1b`), hit **`0/217` Herbal `P1` opening words**, hit **`0/252` Recipe `pos 0` words**, and do not co-concentrate rare Herbal pages (`p = 0.5426`).
  2. Although `@Lf -> S_ALL_Vocab` (`38.17%`) and `S_LA_Vocab` (`16.67%`) exceed `C8-H` (`32.58%` / `9.14%`) and `C1b` (`32.97%` / `9.09%`), they do **not** exceed `C1a` length-matched `I=P` body words (`43.21%`, `p = 0.971`; `16.28%`, `p = 0.486`), `@Lsa_star` shows an even larger `+11.5pp` gap over `C8-H` on `I=S[L=A]`, and `@Lf` is **depleted** in Recipe opening slots `pos 0..2` (`8.06%` vs `C8-H 8.92%`, `C1a 14.02%`; internal `C2 p = 0.9678`).
- **Interpretation**:
  - There is **no detectable cross-section ingredient/plant link** between pharmaceutical labels (`@Lf`/`@Lc`) and Herbal descriptions (`$I=H`) or Recipe openings (`$I=S`). The apparent `C8-H` gap on `I=S[L=A]` is an artifact of `$H=3` (`9,624` `L=B` tokens vs `688` `L=A` tokens) diluting `$L=A` inside `C8-H`, combined with `@Lf`'s lack of `I=P`-specific `qo-` body words that lower `C1b`'s baseline when `qo-`-free labels are compared to `I=P` hapax.

---

## 4. Limitations & Methodological Notes for Carbon Third-Party Peer Review

1. **Test A vs Tests B & C Structural Divergence**: `v6.2` delivers a striking split result: **Test A is strongly positive** (`79.4%` type-disjoint `GroupKFold` BalAcc, `AUC = 0.8757`; `ok-/ot-/o-` vs `qo-`, `@Lc` vs `@Lf` `91.4%` vs `49.5%` OOV), whereas **Tests B and C are decisively null**. In `v6.3` (Route B), any complete generative model must explain *why* isolated labels follow an `o-/ok-/ot-`, zero-`qo` sub-grammar while maintaining zero page-level vocabulary binding.
2. **Body-OOV Ceiling on `@Lc` and Exact-String Matching**: Because `91.4%` of `@Lc` jar tokens (`32/35`) and `49.5%` of `@Lf` plant tokens (`98/198`) do not appear anywhere in `P_body` (even after `Tier 1B`), Test B/C cannot rule out a hypothetical cross-domain encoding where labels undergo a *different* cipher/root mapping than body prose (`0%` exact overlap by construction on those OOV items). However, even on the `50.5%` of `@Lf` and `77.8%` of `@Ln` tokens that *do* appear in `P_body`, and under `Core`, `Lev==1`, and `o<->qo` relaxations, no folio-specific linkage exceeds chance (`MDLR80 <= 2%–5%`).
3. **`B5_Cosmo_AllProse` Isolation (`fRos` Fix)**: An initial run inadvertently merged `fRos` (`I=C, H=4, L=B`, `142` labels) into `B5_Cosmo_AllProse` (`L=None`), falsely pulling `COMBINED_ALL_PROSE` to `p = 0.0120`. Fixing `lang_code='__NONE__'` isolated `fRos` cleanly (`COMBINED_ALL_PROSE`: `TypHit p = 0.0732`, `IDF p = 0.0644`; `QLOCK`: `p = 0.1914` / `0.1782`).
4. **C8-H `$H=3` `L=A/B` Dilution on `I=S[L=A]`**: Conditioned solely on `$H`, `C8-H` averages `$H=3`'s `L=A` (`f58r/f58v`, `688` tok) into its `22` `L=B` folios (`9,624` tok), creating a spurious `+7.5pp..+11.5pp` `Real - C8-H` gap across unrelated label subtypes (`@Lf`, `@Lsa_star`). Controls `C1a`, `C2`, and slot-specific tests (`S_Open_pos0..2`) cleanly prevented a false-positive attribution.
