# Voynich Manuscript (`ZL3b-n.txt`) Phase `v8.2` Research Report: True Free-Parameter Compression Frontier (`C12v4-Compact` vs `AddLogLin`) & Scribe-1 (`Currier A`) `char3` Residual Anatomy

- **Branch**: `feat/v8-2-compact-additive-and-s1` (branched from `feat/v8-0-compact-part-assembly`, `2a8911e` / `9b3ed53`)
- **Single Reproducible Script**: [`analyze_v8_2_compact_additive_and_s1.py`](analyze_v8_2_compact_additive_and_s1.py)
- **Exact 1-to-1 Execution Log**: [`logs/run_v8_2_compact_additive_and_s1.log`](logs/run_v8_2_compact_additive_and_s1.log) (`581.6s`, `exit=0`, `PYTHONHASHSEED=42`)
- **Environment & Determinism**: `Python 3.12.16` (`Linux-6.18.65-x86_64-with-glibc2.39`), `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `SEED = 42`, `GKF(5)` 3-seed schedule `[(1442, 5042, 520), (1942, 5242, 820), (2442, 5442, 520)]`, `5x2` CV schedule `[(942, 4042, 420), (1442, 4242, 420), (1942, 4442, 420)]`
- **Read-Only Corpus Integrity (`ZL3b-n.txt`)**: SHA-256 verified bit-identical before and after execution (`bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`). Canonical `P_body`: `3,996` lines, `31,893` tokens, `7,886` types across `204` folios.

---

## Executive Summary & Pre-Registered Verdict

Phase `v8.2` directly tests the two open questions surfaced by the independent `Carbon` peer review ([`peer_review_v8_1_carbon.md`](peer_review_v8_1_carbon.md), [`audit_v8_1_carbon_review.py`](audit_v8_1_carbon_review.py)):

1. **Challenge 1 — True Free-Parameter Compression (`11,060` → `1,000–2,500` parameters)**: Can removing redundant multi-way backoff tables via support-preserving multiplicative factoring or grouped additive log-linear rules compress `C12v3-Clean`'s `11,060` free parameters (`Scribe 2`) into the `1,000–2,500` regime while preserving `~60%` overall detectability and significant 4-page bifolio cohesion (`Z <= -2.0`)?
2. **Challenge 2 — Scribe-1 (`Currier A`, `112` folios: `95` Herbal-A + `16` Pharma-A + `1` Text) `char3` Residual**: Why does `Scribe 2` reach exact coin-flip (`50.0–51.1%`) while `Scribe 1` retains `char3 ≈ 65–67%`?

### Pre-Registered Gate & Verdict Summary (1-to-1 with `logs/run_v8_2_compact_additive_and_s1.log`)

- **Mandatory Integrity Gates — ALL PASSED**:
  - `ZL3b-n.txt` SHA-256 bit-identical pre/post; Active Poison-Canary `2,487 / 2,487` (`100.000%`) bit-identical across `C12v4-P1Bal`, `C12v4-Compact-2k4`, and `C12v4-AddLogLin` (`valid_c3 = 0`, `char4 = 0`); `PYTHONHASHSEED=1` vs `2` hash `3500330beb55c936 == 3500330beb55c936` (`100%` deterministic); Dante Italian control `combined = 95.6% (AUC = 0.999)` (`>= 90%` gate passed).
- **Challenge 1 Verdict — ASYMMETRIC PARTIAL / HONEST FALSIFICATION OF `< 2,500` CORPUS-WIDE CLOSURE**:
  - **What succeeded (`-60%` compression beating naive pruning by `-12.5pp` on `char3`, and Scribe-2 coin-flip at `2,667` params)**: Removing all 6 redundant slot-product suffix tables (`d_s_spml, d_s_spm, d_s_sm, d_s_sp, d_s_tmpl_sp, d_s_slot`), `d_tmpl_sp`, `d_m3_slot`, and `d_slot_pe_p` via support-preserving factoring (`C12v4-Compact-4k5`, **`4,470` params**, `-60%` vs `C12v3-Clean`) achieves 3-seed `GKF(5)` **`combined = 64.5 ± 0.5%` (`word = 53.8 ± 0.3%`, `bi = 52.5 ± 1.6%`, `char3 = 67.4 ± 1.0%`)** with **`Bifolio Z = -2.06 ± 1.10` (`2/3` `p < 0.05`)**—decisively outperforming `v8.1r`'s naive pruning (`5,202` params: `comb = 72.1%`, `char3 = 78.7%`) with fewer parameters. Crucially, **in `Scribe 2` alone**, even **`C12v4-Compact-2k4` (`2,667` params, `-76%`)** maintains 3-seed coin-flip **`combined = 52.6 ± 1.0%` (`char3 = 57.4 ± 0.5%`)** alongside **`3/3` significant 4-page bifolio waves (`Z = -3.02 ± 0.75`)**.
  - **What was falsified (Corpus-wide `<= 2,500` closure & Pure Additive Softmax)**: Across all `204` folios (driven by `Scribe 1`), compressing below `~4,500` parameters triggers a sharp wall (`2,667p`: 3-seed `comb = 75.9 ± 1.5%`, `char3 = 74.8 ± 2.1%`; `1,905p`: `comb = 82.6%`, `char3 = 82.4%`). Furthermore, replacing support-preserving tables with a grouped L2-regularized additive softmax (`C12v4-AddLogLin`, `753` params) degrades catastrophically to **`comb = 90.4% (char3 = 94.1%)`** because L2 softmax leaks probability mass onto unattested (zero-support) morphotactic junctions, inflating unique types to `7,866 (Hapax 78.6%)`. Per our pre-registered falsification criterion (`comb > 65.0%` at `<= 2,500` params), **low-dimensional additive rules (`1,000–2,500` params) are insufficient for corpus-wide closure; `~4,500–11,000` specific 2–4-way co-occurrence habits are structurally required for Currier-A `Scribe 1`**.
- **Challenge 2 Verdict — ROOT CAUSE IDENTIFIED (CEILING + SECTION SPLIT + PARAGRAPH-TOP GALLOWS)**:
  - **Headline Discovery**: Even full-lexicon **`C11c-TrainRho` (`18,720` params, `~2,000` memorized words + `char4`)** exhibits **`Scribe 1 char3 = 65.2%` (`combined = 59.4%`)** on unpooled 112-folio `GKF(5)`—virtually identical to `C12v3-Clean` (`S1 char3 = 67.0%, comb = 59.8%`, only `+0.4pp` gap on `combined`). Thus, the bulk of `Scribe 1`'s `char3` detectability is **not a defect of part-assembly**, but an intrinsic quire-disjoint wall inside `Scribe 1`.
  - **Two-Layer Anatomy of `Scribe 1`'s Residual**:
    1. **Cross-Section Split (`Herbal-A 95f` vs `Pharma-A 16f`)**: Restricting evaluation to `Herbal-A` (`95` folios) drops `C11c-TrainRho` `char3` by **`-6.8pp` (`65.2% -> 58.4%`)** and lowers `C12v4-P1Bal` `combined` to **`55.3%`** (`C12v3-Clean`: `57.9%`).
    2. **Paragraph Line-1 (`j >= 1`) `p/f` Gallows Excess (`15.5x–16.1x`)**: Real Voynich exhibits `20.2%` `p/f` words on paragraph line-1 mid/end tokens (`j >= 1`) vs `1.3%` on lines 2+ (`15.5x` in `Scribe 1`, `16.1x` in `Scribe 2`, `15.9x` in `Scribe 3`). Adding a balanced `2`-parameter line-1 multiplier (`C12v4-P1Bal`, `+2` params) closes `Scribe 1` feature deficits (`pch: 85->109 [REAL 146]`, `^pc: 27->38 [49]`, `phy: 13->23 [27]`, `ry$: 42->64 [74]`, `ory: 26->43 [49]`, `^sc: 74->51 [41]`, `ho$: 315->287 [249]`) and trims Seed-0 all-folio `combined` from `59.1%` to `58.3%`, while confirming that the remaining `+6.3pp` `Herbal-A` `char3` gap (`64.7%` vs `C11c` `58.4%`) stems from `Scribe 1`'s wider mid-frequency vocabulary (`K=200` covers only `53.9%` of `Scribe 1` tokens vs `62.8%` in `Scribe 2`).

---

## 1. `[PART 0]` Integrity, Zero-Leakage Proof & Exact Parameter Decomposition

### 1.1 Verification Controls (`[0.1]`, `[0.3]`, `[0.4]`)
- **Corpus Read-Only Invariance**: `ZL3b-n.txt` SHA-256 (`bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`) verified pre- and post-execution (`3,996` `P_body` lines, `31,893` tokens, `7,886` types, `204` folios).
- **Active Poison-Canary Zero-Leakage (`te_fols[:6]`, `2,487` tokens overwritten with `"zzzzz"`)**:
  - `C12v4-P1Bal (Full+2p)`: **`2,487 / 2,487` (`100.000%`)** bit-identical (`valid_c3 = 0`, `char4 = 0`).
  - `C12v4-Compact-2k4`: **`2,487 / 2,487` (`100.000%`)** bit-identical (`valid_c3 = 0`, `char4 = 0`).
  - `C12v4-AddLogLin-2k2`: **`2,487 / 2,487` (`100.000%`)** bit-identical (`valid_c3 = 0`, `char4 = 0`).
- **Cross-Process `PYTHONHASHSEED` Determinism**: `PYTHONHASHSEED=1` vs `PYTHONHASHSEED=2` on `C12v4-Compact-2k4` produces identical SHA-256 token-stream prefix **`3500330beb55c936 == 3500330beb55c936`**.

### 1.2 Exact Per-Block Free-Parameter Decomposition of `C12v3-Clean` (`[0.2]`)

| Parameter Block | `Scribe 2 (Currier B)` Free Params (`%`) | `Scribe 1 (Currier A)` Free Params (`%`) | Primary Source of Parameter Mass |
|---|---:|---:|---|
| **1. Suffix `S` tables** (`9` backoff tables + `g_s`) | **`4,579` (`41.4%`)** | **`5,815` (`43.7%`)** | Redundant `(slot, P, last2, last1)` and `(slot, P, tmpl)` product tables |
| **2. Core chain `M*` tables** (`d_m3, d_m2, d_m1, d_m3_slot, g_m`) | **`3,070` (`27.8%`)** | **`3,955` (`29.7%`)** | 3-way `(P, prev2, prev1)` and `(slot, P)` core-step tables |
| **3. Inter-word transitions** (`m1_trans`, `pe_*`, `d_slot_pe_p`) | `1,351` (`12.2%`) | `1,457` (`10.9%`) | 16-category `prev_end` × full part matrices |
| **4. Memorized lex & bigrams** (`lex_tables`, `fast_bi_w`) | `1,222` (`11.0%`) | `1,139` (`8.6%`) | `200`-word lexicon duplicated across `9` positional slots |
| **5. Compound templates** (`d_tmpl_sp`, `d_tmpl_p`) | `781` (`7.1%`) | `894` (`6.7%`) | `(slot, P)` product over `80` compound core templates |
| **6. Prefix `P` tables** (`d_slot_p`, `g_p`) | `57` (`0.5%`) | `59` (`0.4%`) | Already minimal |
| **Total Free Parameters** | **`11,060` (`100%`)** | **`13,319` (`100%`)** | `valid_c3 = 0`, `char4 = 0` |

---

## 2. `[PART 1]` Scribe-1 (`Currier A`) `char3` Residual Anatomy

### 2.1 Empirical Paragraph Line-1 `p/f` Gallows Excess (`[1.1]`)

Real `ZL3b-n.txt` exhibits a `15.5x–16.1x` concentration of `p/f` gallows words not only at paragraph-initial `j = 0`, but across **all non-initial words on paragraph line 1 (`j >= 1`)**:

| Scribe Stratum | Paragraph Line 1 `j = 0` (`n`) | Paragraph Line 1 `j >= 1` (`n`) | Lines 2+ `j >= 1` (`n`) | `p1_j>=1 / p2+_j>=1` Ratio |
|---|---:|---:|---:|---:|
| **Scribe 1 (Currier A)** | `44.5%` (`227`) | **`20.2%`** (`1,487`) | `1.3%` (`6,794`) | **`15.5x`** |
| **Scribe 2 (Currier B)** | `61.1%` (`149`) | **`22.9%`** (`1,153`) | `1.4%` (`7,403`) | **`16.1x`** |
| **Scribe 3 (Currier B)** | `60.4%` (`285`) | **`17.2%`** (`2,500`) | `1.1%` (`6,504`) | **`15.9x`** |

### 2.2 `C11c-TrainRho` Ceiling & Section Breakdown (`Herbal-A 95f` vs `All Scribe 1 112f`, `[1.3]`)

| Model (Seed 0 `GKF(5)`) | `S2` Params | All Scribe 1 (`112f`): `char3` / `comb` | `Herbal-A` Only (`95f`): `char3` / `comb` (`AUC`) | Diagnostic Implication |
|---|---:|---:|---:|---|
| **`0. C11c-TrainRho (Full ~2k+char4)`** | `18,720` | **`65.2%` / `59.4%`** | **`58.4%` / `57.9%` (`0.670`)** | Full-lexicon ceiling still shows `65.2%` on `112f`, dropping `-6.8pp` once `Pharma-A` (`16f`) is separated. |
| `1. C12v3-Clean (v8.1r Base)` | `11,060` | `67.0%` / `59.8%` | `64.7%` / `57.9%` (`0.739`) | Within `+0.4pp` of `C11c` on `S1 combined` (`59.8%` vs `59.4%`). |
| `2. C12v4-P1Bal (Full + bal p1_mid)` | `11,062` | `67.9%` / `60.7%` | `64.7%` / **`55.3%`** (`0.761`) | `+2` params lowers `Herbal-A combined` to `55.3%` and closes `pch/phy/ry$` counts (`[1.2]`). |

### 2.3 Feature-Level Before/After Closure on Scribe 1 (`112` Folios, Seed 0 OOF, `[1.2]`)

| Residual Feature | `REAL S1` | `C11c` (`18.7k`) | `C12v3-Clean` (`11.1k`) | `C12v4-P1Bal` (`+2p`) | `C12v4-Compact-2k4` (`2.7k`) | Observation |
|---|---:|---:|---:|---:|---:|---|
| `pch` *(p-gallows)* | `146` | `156` | `85` | **`109`** | **`113`** | `+28%` recovery via balanced `p1_mid` |
| `^pc` *(p-gallows)* | `49` | `45` | `27` | **`38`** | **`41`** | Closed ~50–64% of deficit |
| `phy` *(p-gallows)* | `27` | `22` | `13` | **`23`** | `30` | Closed (`13 -> 23`, real `27`) |
| `ry$` / `ory` | `74` / `49` | `71` / `46` | `42` / `26` | **`64` / `43`** | `88` / `54` | Closed (`42 -> 64`, `26 -> 43`) |
| `^lc` / `^sc` *(pref+ch)* | `9` / `41` | `9` / `47` | `27` / `74` | `23` / **`51`** | **`11`** / `55` | `^sc` reduced `74 -> 51` |
| `ho$` / `hos` / `hoy` | `249` / `75` / `26` | `260` / `94` / `22` | `315` / `111` / `41` | `287` / `100` / `44` | `310` / `91` / `18` | `ho$` trimmed `315 -> 287` |
| `eeo` | `197` | `226` | `185` | `187` | `196` | Already matched inside `Scribe 1` |

---

## 3. `[PART 2]` Seed-0 `GKF(5)` Free-Parameter Compression Pareto Frontier

| Model Tier | `S2` Free Params (`S1`) | OOF Types (`Hpx%`) | `word` | `bi` | `char3` | `(p,s)` | **`combined (AUC)`** | `S1 c3 / comb` | `S2 c3 / comb` | Strict 7-Frame `Bifolio Z (p)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0. C11c-TrainRho (Full ~2k+char4)` | `18,720` (`18,720`) | `6,811 (61.0%)` | `53.9%` | `48.0%` | `54.7%` | `58.3%` | **`56.9% (0.599)`** | `65.2% / 59.4%` | `51.1% / 50.0%` | `-2.03 (0.0250)` |
| `1. C12v3-Clean (v8.1r Base)` | `11,060` (`13,319`) | `5,916 (65.5%)` | `52.5%` | `51.5%` | `61.5%` | `56.6%` | **`59.1% (0.659)`** | `67.0% / 59.8%` | `52.2% / 51.1%` | `-3.16 (0.0010)` |
| `2. C12v4-P1Bal (Full + bal p1_mid)` | `11,062` (`13,321`) | `5,855 (65.0%)` | `55.1%` | `52.7%` | `63.0%` | `58.6%` | **`58.3% (0.709)`** | `67.9% / 60.7%` | `52.2% / 50.0%` | `-2.21 (0.0165)` |
| **`3. C12v4-Compact-4k5 (No Slot-S)`** | **`4,470`** (`5,181`) | `5,253 (65.4%)` | **`54.2%`** | **`54.4%`** | `66.2%` | `64.2%` | **`64.2% (0.743)`** | `69.6% / 64.3%` | **`52.2% / 51.1%`** | **`-2.12 (0.0185)`** |
| `4. C12v4-Compact-2k4 (Factored)` | `2,667` (`3,048`) | `5,169 (68.4%)` | `66.7%` | `65.0%` | `73.3%` | `71.3%` | `73.8% (0.877)` | `73.2% / 67.4%` | **`56.7% / 53.3%`** | **`-2.41 (0.0120)`** |
| `5. C12v4-Ultra-1k8 (Ultra <2k)` | `1,905` (`2,132`) | `4,813 (69.0%)` | `79.2%` | `69.9%` | `82.4%` | `71.6%` | `82.6% (0.959)` | `77.2% / 78.1%` | `64.4% / 62.2%` | `-1.84 (0.0420)` |
| `6. C12v4-AddLogLin (Softmax Ctrl)` | `753` (`660`) | `7,866 (78.6%)` | `71.6%` | `65.9%` | `94.1%` | `86.3%` | `90.4% (0.988)` | `96.9% / 95.1%` | `88.9% / 80.0%` | `-3.84 (0.0005)` |

*(Comparison reference from `v8.1r`: naive pruning `C12v3-Pruned` used **`5,202`** params yet degraded to `char3 = 78.7%`, `combined = 72.1% (AUC 0.891)`. Support-preserving `C12v4-Compact-4k5` uses **`732` fewer parameters (`4,470`)** while beating naive pruning by **`-12.5pp` on `char3`** and **`-7.9pp` on `combined`**.)*

---

## 4. `[PART 3]` & `[PART 4]` 3-Seed Evaluation, Physical Fidelity & Dante Italian Control

### 4.1 3-Seed `GKF(5)` & Within-Quire `5x2` CV (`[3.1]`)

| Model & Evaluation Regime (`3` Seeds = `1,224` Docs) | `S2` Params | `word` | `bi` | `char3` | `(p,s)` | **`combined (AUC)`** | `S1 c3 / comb` | `S2 c3 / comb` | 3-Seed `Bifolio Z (p<.05)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C12v4-Compact-4k5` — `GKF(5)`** | **`4,470`** | **`53.8 ± 0.3%`** | **`52.5 ± 1.6%`** | `67.4 ± 1.0%` | `63.5 ± 2.2%` | **`64.5 ± 0.5% (0.739)`** | `68.0 ± 2.3% / 62.6 ± 1.7%` | **`54.8 ± 2.3% / 52.2 ± 0.9%`** | **`-2.06 ± 1.10` (`2/3`)** |
| `C12v4-Compact-4k5` — `5x2 CV` | `4,470` | `60.0 ± 1.0%` | `57.3 ± 3.0%` | `74.8 ± 1.2%` | `70.3 ± 2.6%` | `70.9 ± 1.2% (0.842)` | --- | --- | --- |
| **`C12v4-Compact-2k4` — `GKF(5)`** | **`2,667`** | `69.3 ± 3.2%` | `63.0 ± 1.4%` | `74.8 ± 2.1%` | `70.8 ± 2.2%` | `75.9 ± 1.5% (0.893)` | `74.1 ± 1.0% / 71.1 ± 2.7%` | **`57.4 ± 0.5% / 52.6 ± 1.0%`** | **`-3.02 ± 0.75` (`3/3`)** |

### 4.2 Simultaneous Physical & Codicological Fidelity (Seed 0 OOF, `[3.2]`)

| Model | Types | Hapax `%` | Heaps `beta` | `k=1 Lev==1` Same (Cross-`<%>`) | `After-<->` Bare `t/k/p/f` (`o+G`) | `Before-<->` `<=3ch` | Strict 7-Frame `Bifolio Z (p)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`REAL Voynich (P_body 204f)`** | **`7,886`** | **`71.5%`** | **`0.747`** | **`3.29% (2.46%)`** | **`0.27%` (`17.74%`)** | **`32.6%`** | **`-4.61 (0.0005)`** |
| `C12v4-P1Bal (11,062p)` | `5,855` | `65.0%` | `0.781` | `2.79% (2.01%)` | `0.00%` (`16.80%`) | `24.0%` | `-2.21 (0.0165)` |
| `C12v4-Compact-4k5 (4,470p)` | `5,253` | `65.4%` | `0.770` | `2.90% (2.92%)` | `0.00%` (`18.28%`) | `28.0%` | `-2.12 (0.0185)` |
| `C12v4-Compact-2k4 (2,667p)` | `5,169` | `68.4%` | `0.844` | `3.53% (3.09%)` | `0.00%` (`19.35%`) | `33.8%` | `-2.41 (0.0120)` |

### 4.3 Symmetric Natural-Language Control (`Dante Italian`, `[4.1]`)
- Fitting the identical `C12v4-Compact-2k4` architecture with Italian-native affixes/digraphs (`S2_P = 3,118`) to `31,893` consecutive tokens (`204` matched folios) of Dante's *Divina Commedia* yields **`word = 96.6%`, `bi = 96.6%`, `char3 = 92.4%`, `(p,s) = 65.9%`, `combined = 95.6% (AUC = 0.999)`**, passing the `>= 90%` natural-language control gate.

---

## 5. Strict Separation of Measured Facts vs Bounded Interpretation (`AGENTS.md` Rule 1)

### 5.1 Measured Facts Established in Phase `v8.2`
1. **Where `C12v3-Clean`'s `11,060` parameters actually reside**: `41.4%` (`4,579`) lie in `9` redundant suffix backoff tables and `27.8%` (`3,070`) in `5` core-chain tables.
2. **Support-preserving factoring beats naive pruning by `-12.5pp` on `char3`**, achieving `64.5 ± 0.5%` (3-seed `GKF(5)`) and `Bifolio Z = -2.06 ± 1.10` at **`4,470` parameters (`-60%`)**—with `word = 53.8%` and `bi = 52.5%` remaining near coin-flip—while **L2-regularized additive softmax (`753` params) collapses to `90.4% (char3 = 94.1%)`** by leaking probability mass onto forbidden zero-support junctions.
3. **Sharp Scribe-1 vs Scribe-2 compression asymmetry**: `Scribe 2 (Currier B)` remains at 3-seed coin-flip **`52.2%` (`4,470p`)** and **`52.6%` (`2,667p`)** with **`3/3` significant bifolio waves (`Z = -3.02`)**, whereas corpus-wide / `Scribe 1` closure fails our pre-registered `<= 65.0%` gate below `~4,500` parameters (`2,667p`: `comb = 75.9%`, `S1 = 71.1%`).
4. **Scribe-1 `char3` residual is ceiling-bound and section-split**: Even full-lexicon `C11c-TrainRho (18,720p)` scores **`65.2%` `char3`** on all `112` `Scribe 1` folios, dropping **`-6.8pp` to `58.4%`** on `Herbal-A` (`95f`) alone; adding balanced `2`-parameter paragraph line-1 `p/f` modulation (`C12v4-P1Bal`) closes `pch/phy/ry$` feature deficits and brings `Herbal-A` `combined` to `55.3%`.

### 5.2 Bounded Cognitive & Historical Interpretation
- **Why Zero-Support Preservation Matters**: Voynich word formation is governed by strict *forbidding* constraints (morphotactic zeros: certain prefix-core-suffix junctions never occur), not soft additive preferences. Any generative mechanism that smooths probability mass across forbidden junctions immediately fails (`90.4%`).
- **Two Distinct Scribal Regimes**: `Scribe 2 (Balneo/Herbal-B)` operates inside a tight, highly regular habit space reproducible to near coin-flip with `~2,700–4,500` conditional weights, whereas `Scribe 1 (Herbal-A + Pharma-A)` combines a cross-section stylistic boundary (`Herbal-A` vs `Pharma-A`) with a wider inventory of practiced mid-frequency stem-suffix chunks (`~5,000–13,000` weights).
