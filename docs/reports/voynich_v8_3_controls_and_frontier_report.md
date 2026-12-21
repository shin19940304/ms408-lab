# Phase v8.3 Report: Natural-Language Controls, Single-Family All-Inclusive Compression Frontier (`2,186–4,493`), and `AddLogLin` + Top-$N$ 2/3-Way Interaction Tests

- **Repository / Branch**: `shin19940304/ms408-lab` / `feat/v8-3-controls-and-frontier` (branched from `main` at `a2b81fe`)
- **Pre-Registered Plan**: `v8_3_experiment_plan.md` (Blocks A, B, C) & Adversarial Calibration Audit `peer_review_v8_3a_carbon.md`
- **Primary Corpus**: `ZL3b-n.txt` (read-only; pre/post SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`; `P_body`: `3,996` lines, `31,893` tokens, `7,886` types across `204` folios)
- **Execution Environment & Determinism**: Python `3.12.16` (`Linux-6.18.65-x86_64-with-glibc2.39`), `numpy=2.5.5`, `scipy=1.18.1`, `scikit-learn=1.9.1`, `SEED = 42`, `PYTHONHASHSEED = 42`, single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), `ProcessPoolExecutor(max_workers=2)` on 2 CPUs (`< 600s` per script), 3-seed Quire-Disjoint `GroupKFold(5)` (`[(1442, 5042, 520), (1942, 5242, 820), (2442, 5442, 520)]`).
- **Reproducible Scripts & 1-to-1 Execution Logs**:
  1. Block A initial run: `analyze_v8_3a_nl_controls.py` $\leftrightarrow$ `logs/run_v8_3a_nl_controls.log` (`315.1s`, exit `0`)
  2. Block A adversarial audit & deconfounding: `audit_v8_3a_carbon_review.py` $\leftrightarrow$ `logs/run_v8_3a_carbon_audit.log` (`461.9s`, exit `0`)
  3. Block B compression frontier sweep: `analyze_v8_3b_frontier.py` $\leftrightarrow$ `logs/run_v8_3b_frontier.log` (`428.3s`, exit `0`)
  4. Block C Seed-0 interaction scan & controls: `analyze_v8_3c_interactions.py` $\leftrightarrow$ `logs/run_v8_3c_interactions.log` (`503.5s`, exit `0`)
  5. Block C 3-seed confirmation & structural gap decomposition: `analyze_v8_3c2_interactions_3seed.py` $\leftrightarrow$ `logs/run_v8_3c2_interactions_3seed.log` (`556.6s`, exit `0`)
  6. Blocks B & C adversarial audit (Carbon Audit v8.3-r): `audit_v8_3_carbon_review.py` $\leftrightarrow$ `logs/run_v8_3_carbon_audit.log` (`256.2s`, exit `0`; review: `peer_review_v8_3_carbon.md`)

---

## Executive Summary of Pre-Registered Verdicts (Measured Facts)

| Block & Pre-Registered Question | Baseline / Gate | Measured 3-Seed `GKF(5)` Result | Pre-Registered Verdict |
|---|---|---|---|
| **Block A**: Natural-language controls (`Dante` 204f, `Pliny` 107f) on `Clean Compact-4k5` (`<= 4,493` all-incl) | Gate: NL `>= 90.0%` vs Voynich `61.5 ± 2.0%` | Clean 1-Author **Dante (`4,491p`)**: **`97.0 ± 0.3%`** (`paired 99.8%`, `AUC 0.999`); Clean 1-Author **Pliny (`4,490p`, Latin-native)**: **`paired 98.1 ± 0.8%` (`AUC 0.988`)**, `inner_K=5` **`91.1%`** (vs matched-107f Voynich `69.2%` / `K=2` `53.3%`) | **PASS** (after fixing `Bug 3A-1..3A-3`: fake 8-stratum `14,739p` HLI split & `8,994`-tok `K=2` `0.5`-shift) |
| **Block B (`H2-identity`)**: `Compact-lambda` ceiling parity with unpruned `Clean Compact-4k5` | `0.0pp` drift / token identity | `@ <= 9,008` (covering `Hand-4 ('all',)` fallback): **`31,893 / 31,893` (`100.000%`) bit-identical OOF tokens** (`Seed-0 comb = 59.3%`); strict `@ <= 4,493` on all strata: **`61.1 ± 2.8%`** | **PASS** (`Bug 3A-5` uncapped `Hand-4` fallback closed) |
| **Block B (`H2-family` & `H2-B*`)**: Single-family `Compact-lambda` frontier (`4,493 -> 2,186`, `(K,B,T)=(200,75,80)` fixed) | `True2k3`: `75.9 ± 0.7%`; target band `<= 65.5%` | `@ 4,493`: **`61.1 ± 2.8%`** $\to$ `@ 4,000`: **`61.0 ± 1.7%`** $\to$ `@ 3,500`: **`62.5 ± 2.8%`** $\to$ `@ 3,000`: **`63.1 ± 1.8%`** $\to$ `@ 2,186`: **`62.7 ± 1.9%`** (Dante `@ 3,000`: **`98.0%`**, `@ 2,186`: **`100.0%`**); deep lower-bound audit (`Seed-0`): `2,186` **`60.0%`** $\to$ `1,500` **`68.9%`** $\to$ `1,000` **`79.4%`** $\to$ `500` **`90.0%`** | **`H2-family` REFUTED** (`|Delta| = 13.2pp > 4.0pp`: family-specific); **`B* = 2,186`** under non-zero simplex DoF (true cliff at `2,186 -> 1,500`; **`4,484` S2 / `4,527` S1** full all-table mask-inclusive DoF) |
| **Block C (`H3`)**: `SteelMan-AddLogLin-1WayMasked` (`2,416` S2) + Top-$N$ 2/3-way scalar interactions (`N = 0..2,077`) | `N=0`: `79.7 ± 0.4%`; `"60s"` gate `<= 69.9%` (`<= 65.5%` strict) | `Top-0`: **`79.7 ± 0.4%`** $\to$ `Top-300`: **`74.5 ± 1.8%`** (`< True2k3` `75.9%`!) $\to$ `Top-500`: **`74.0 ± 2.8%`** (Seed-0 `73.5%` beats `Freq-500` `78.4%` by `-4.9pp` & `Random-500` `79.2%` by `-5.6pp`) $\to$ `Top-2077` (`4,493` S2): **`71.2 ± 0.7%`** (Dante `99.3%`); Carbon Audit `C-S2` (exact row-renorm + hard-zero, Seed-0): **`69.1%`** (`AUC 0.791`) | **`H3` REFUTED under pre-registered softmax patch** (`71.2 ± 0.7% > 69.9%`; `N* = None`), with **boundary qualification**: exact row-renorm + hard-zero (`C-S2`) touches `69.1%` on Seed 0 (`-2.2pp`), while leaving a **`~9–10pp` structural gap** vs `Compact-lambda` (`60.0%` Seed 0 / `<= 65.5%` strict band) |

---

## 1. Integrity, Zero-Leakage Proofs, and Baseline Anchor Reproduction (Measured Facts)

1. **Read-Only Source Integrity**: Across all six execution logs, `ZL3b-n.txt` verified pre-run and post-run SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`.
2. **Active Held-Out Poison-Canary Proofs (`100.000%` Bit-Identical)**:
   - `Clean Compact-4k5 (Latin-native)` and `Compact-4k5-Capped (<= 4,493)`: `366 / 366` held-out tokens `100.000%` bit-identical under test-folio poisoning (`logs/run_v8_3a_carbon_audit.log`, `[1.3]`).
   - `Compact-lambda @ <= 2,186`: `12,550 / 12,550` Fold-0 held-out tokens `100.000%` bit-identical under `qokedy/daiin` test-folio poisoning (`logs/run_v8_3_carbon_audit.log`, `[AUDIT 0.1]`).
   - `SteelMan-AddLogLin-1WayMasked + Top-500`: `12,550 / 12,550` Fold-0 held-out tokens `100.000%` bit-identical when test words are overwritten with `qokedy/daiin` (`logs/run_v8_3c_interactions.log`, `[C.0a]`).
3. **Exact Reproduction of All `v8.2r` Anchors**:
   - Voynich `Clean Compact-4k5` 3-seed `GKF(5)`: **`combined = 61.5 ± 2.0%`**, `AUC = 0.728 ± 0.009`, `BifZ = -2.55 ± 1.30` (`0.0pp` drift; `logs/run_v8_3a_nl_controls.log`).
   - Legacy `C12v4r-True2k3` Seed-0 controls: Voynich **`75.0%`** (`AUC = 0.851`, `BifZ = -2.37`), Dante **`90.4%`**, Pliny **`92.5%`** (`0.0pp` drift; `logs/run_v8_3a_nl_controls.log` & `logs/run_v8_3b_frontier.log`).
   - `SteelMan-AddLogLin-1WayMasked` (`N = 0`): **`31,893 / 31,893` (`100.000%`) OOF tokens bit-identical** to `v8.2r`, reproducing Seed-0 **`combined = 79.9%`** (`AUC = 0.881`, `char3 = 81.6%`, `BifZ = -3.10`; `logs/run_v8_3c_interactions.log`).

---

## 2. Block A: Natural-Language Controls on `Clean Compact-4k5` (Measured Facts vs. Interpretation)

### 2.1 Measured Facts (`logs/run_v8_3a_nl_controls.log` & `logs/run_v8_3a_carbon_audit.log`)

1. **Confounded Initial Run (`v8.3a`) vs. Deconfounded Audit (`v8.3a-r`)**:
   - In `analyze_v8_3a_nl_controls.py`, pouring single-author Dante (`204f, 31,893 tok`) and Pliny (`107f, 8,994 tok`) into Voynich line containers without clearing Voynich's 5-scribe `HLI` tags and plant-drawing wraps (`Bug 3A-1`) split Dante into **8 separate stratum sub-models totaling `14,739` all-inclusive parameters** (`3.28x` the `4,493` budget) and Pliny into **2 strata totaling `7,234` parameters** (`Bug 3A-2`).
   - On Seed-0 Dante (`Dirty-HLI`), Folds 1–4 scored `[96.2%, 97.6%, 95.2%, 91.2%]`, whereas Fold 0 collapsed to `61.3%` (`meanP(syn) = 0.538`, pulling pooled `acc@0.5` down to `88.5%`, 3-seed `88.4 ± 1.3%`) despite `Paired Folio Accuracy = 99.5%` (`AUC = 0.964`).
   - Restoring single-author metadata (`hand='1', lang=code, illus='T'`, empty figure-wrap indices, `1` stratum) and enforcing strict budget parity (`<= 4,493` all-inclusive parameters via `Compact-4k5-Capped`) produced the following deconfounded results:

| Corpus & Decomposition | All-Incl Params (`1` Stratum) | Protocol | `word` | `bi` | `char3` | `combined` (`acc@0.5`) | `Paired Acc` | `AUC` | Gate (`>= 90%`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **REAL Voynich** (`204f, 31,893 tok`) | `4,493` (S2) / `4,493` (capped) | 3-seed `GKF(5)` `K=2` | `53.8 ± 1.6%` | `55.6 ± 0.9%` | `65.2 ± 1.6%` | **`61.1 ± 2.8%`** (`61.5%` unpruned) | `79.4%` (s0) | `0.726` | Target corpus |
| **Clean Dante Italian** (`204f, 31,893 tok`, It-native) | `6,606` (uncapped) | 3-seed `GKF(5)` `K=2` | `93.5%` | `93.8%` | `89.9%` | **`96.7 ± 0.6%`** | `99.7%` | `0.999` | **PASS** |
| **Clean Dante Italian** (`204f, 31,893 tok`, It-native) | **`4,491`** (`<= 4,493` capped) | 3-seed `GKF(5)` `K=2` | `94.0%` | `98.3%` | `85.0%` | **`97.0 ± 0.3%`** | **`99.8%`** | **`0.999`** | **PASS (`+35.9pp`)** |
| **Clean Pliny Latin** (`107f, 8,994 tok`, It-mismatch) | `5,300+` (uncapped s0) | Seed-0 `GKF(5)` `K=2` | `97.7%` | — | `93.0%` | **`95.8%`** | `99.1%` | `0.999` | **PASS** |
| **Clean Pliny Latin** (`107f, 8,994 tok`, Lat-native) | `5,397` (uncapped) | 3-seed `GKF(5)` `K=2` | `83.2%` (s0) | — | `79.4%` (s0) | `81.5 ± 1.5%` (`K=2` shift) | **`99.1 ± 0.0%`** | **`0.989`** | See `[3.2–3.3]` |
| **Clean Pliny Latin** (`107f, 8,994 tok`, Lat-native) | **`4,490`** (`<= 4,493` capped) | 3-seed `K=2` / Seed-0 `K=5` | — | — | — | `78.7 ± 1.3%` (`K=2`) / **`91.1%` (`K=5`)** | **`98.1 ± 0.8%`** | **`0.988` / `0.996`** | **PASS (`+22.0pp` vs Voynich 107f)** |
| **Matched-107f Clean Dante** (`107f, 8,994 tok`, It-native) | `1` stratum (truncation proof) | Seed-0 `GKF(5)` `K=2` | `76.2%` | — | `73.4%` | `79.4%` (down from `97.3%`!) | **`99.1%`** | **`0.981`** | Proves `8,994`-tok `K=2` shift |
| **Matched-107f REAL Voynich** (`107f, 8,994 tok`) | `Compact-4k5` | Seed-0 `K=2` / `K=5` | `50.9%` (`K=2`) | — | `62.6%` (`K=2`) | **`53.3%` (`K=2`) / `69.2%` (`K=5`)** | `76.6%` (`K=2`) | `0.706` / `0.873` | Symmetric 107f anchor |

2. **Morphological Root-Length Audit (`[4.1]`)**:
   - Under `B = 75` core atoms and `T = 80` residual templates, real Voynich (`31,893` tok, `71.5%` hapax) achieves `99.94%` atom coverage with mean residual core length `mean|M*| = 1.90` atoms (`76.2%` `<= 2` atoms; **`79.2%` covered by `<= 1` atom + Top-80 templates**).
   - Dante Italian (`31,893` tok, `62.6%` hapax) has `mean|M*| = 2.39` (`64.3%` covered by `<= 1` atom + Top-80 templates).
   - Pliny Latin (`8,994` tok, `72.7%` hapax) under `decomp_latin_native` (`-orum, -arum, -ibus, -us, -um, ...`) still has `mean|M*| = 4.05` (`40.0%` covered by `<= 1` atom + Top-80 templates vs `32.5%` under Italian suffixes).

### 2.2 Interpretation (Separated from Measured Facts)

- `Clean Compact-4k5` (`<= 4,493` all-inclusive parameters) is **not** an over-flexible universal text mimic. At equal corpus length (`31,893` tokens) and strictly capped budget (`4,491p`), Italian prose/verse is detected at **`97.0 ± 0.3%` (`AUC = 0.999`)** vs Voynich **`61.1 ± 2.8%`**. At short `107`-folio length (`8,994` tokens), `inner_K=2` induces a deterministic `0.5`-threshold calibration shift on both truncated Dante (`97.3% -> 79.4%`) and Latin-native Pliny (`81.8%`), while threshold-free separation remains near-total (`Paired = 98.1–99.1%`, `AUC = 0.988–0.996`) and `inner_K=5` restores **`91.1%`** vs matched-107f Voynich **`69.2%`**.

---

## 3. Block B: Single-Family All-Inclusive Compression Frontier (`2,186–4,493`) (Measured Facts vs. Interpretation)

### 3.1 Measured Facts (`logs/run_v8_3b_frontier.log`)

1. **Protocol & Closure of `Bug 3A-5`**:
   - Inventory `(K, B, T) = (200, 75, 80)` and `fix_p1_bal = False` were held fixed across all budgets.
   - Within every active training stratum (`pri`, `hl`, `l`, **and** the `Hand-4 lang=None` `('all',)` fallback), prunable rows/entries of `d_m3, d_m2, d_s_pml, d_s_pm, d_s_tmpl_p, d_s_tmpl, d_tmpl_p, fast_bi_w` and ratio tables `r_m0_slot, r_s_slot, m1_trans_ratio, pe_p_ratio, pe_s_ratio, pe_m0_ratio` were ranked on TRAIN only by LLR per degree of freedom and pruned from lowest to highest until `ALL_INCLUSIVE <= B` in every stratum (`maxF <= B` asserted on every fold and inner split). Base 1-way tables (`d_m0_p, d_m1, d_s_m1`) and the 6 slot-grouped `K = 200` lexicons (`lex_tables`) were retained intact.
   - **`H2-identity`**: At `B = 9,008` (above the unpruned `('all',)` stratum ceiling), `Compact-lambda` emitted **`31,893 / 31,893` (`100.000%`) bit-identical OOF tokens** to unpruned `Clean Compact-4k5` (`Seed-0 combined = 59.3%`).

2. **3-Seed `GKF(5)` Compression Frontier & Clean Dante Controls**:

| Model / Budget Tier | `S2 / S1 / maxF` (Non-Zero Simplex All-Incl) | S2 Mask-Incl DoF (if Zero Indicators Charged) | `word` | `bi` | `char3` | `pos_ent (ps)` | `combined` (3-Seed `GKF(5)`) | `AUC` | `BifZ` (`p < 0.05`) | Clean Dante Seed-0 Control |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpruned `Clean Compact-4k5` | `4,493 / 5,204 / 9,008` | `~5,926` | `53.7 ± 1.7%` | `54.4 ± 1.8%` | `65.2 ± 1.6%` | `61.4%` (s0) | **`61.5 ± 2.0%`** (s0 `59.3%`) | `0.728` | `-2.55 ± 1.30` (2/3) | `96.7 ± 0.6%` (`6,606p`) |
| `Compact-lambda @ <= 4,493` | `4,493 / 4,493 / 4,493` | `~5,926` | `53.8 ± 1.6%` | `55.6 ± 0.9%` | `65.2 ± 1.6%` | `61.5 ± 2.4%` | **`61.1 ± 2.8%`** | `0.726` | `-2.51 ± 1.32` (2/3) | **`97.0 ± 0.3%`** (`4,491p`) |
| `Compact-lambda @ <= 4,000` | `4,000 / 4,000 / 4,000` | `~5,433` | `54.1 ± 1.7%` | `57.4 ± 0.4%` | `64.5 ± 1.2%` | `62.2 ± 3.8%` | **`61.0 ± 1.7%`** | `0.722` | `-2.47 ± 1.31` (2/3) | — |
| `Compact-lambda @ <= 3,500` | `3,500 / 3,500 / 3,500` | `~4,933` | `53.3 ± 1.1%` | `59.2 ± 0.8%` | `66.3 ± 1.0%` | `63.0 ± 3.4%` | **`62.5 ± 2.8%`** | `0.737` | `-3.26 ± 0.74` (3/3) | — |
| `Compact-lambda @ <= 3,000` | `2,999 / 3,000 / 3,000` | `~4,432` | `53.8 ± 0.9%` | `60.7 ± 0.8%` | `66.7 ± 1.8%` | `64.7 ± 3.9%` | **`63.1 ± 1.8%`** | `0.741` | `-2.59 ± 0.74` (3/3) | **`98.0%`** (`paired 100.0%`, `AUC 0.999`) |
| `Compact-lambda @ <= 2,186` | `2,184 / 2,186 / 2,186` | `4,484` (full all-table) | `56.5 ± 0.6%` | **`64.3 ± 0.6%`** | `64.1 ± 0.6%` | `65.4 ± 0.4%` | **`62.7 ± 1.9%`** | `0.738` | `-3.32 ± 0.63` (3/3) | **`100.0%`** (`paired 100.0%`, `AUC 1.000`) |
| Legacy `C12v4r-True2k3` | `2,186 / 2,427 / 2,850+` | `~2,982` | **`68.2%`** (ref) | `62.6%` (ref) | `74.4%` (ref) | `68.6%` (ref) | **`75.9 ± 0.7%`** (s0 `75.0%`) | `0.855` | `-3.17 ± 0.75` (3/3) | `90.4%` (s0) |

3. **Pre-Registered Hypothesis Outcomes & Carbon Audit Lower-Bound Cliff (`logs/run_v8_3_carbon_audit.log`, `[AUDIT 2]`)**:
   - **`H2-family`**: `|62.7% - 75.9%| = 13.2pp > 4.0pp` $\to$ **REFUTED** (compression behavior at `2,186` non-zero simplex parameters is strongly architecture-specific between `Compact-lambda` and `True2k3`).
   - **`H2-smooth` vs `H2-cliff`**: Total `combined` rise from `4,493` to `2,186` is only `+1.6pp` (`61.1% -> 62.7%`, smaller than the `4.0pp` noise band); formally `4,000 -> 3,500` (`+1.5pp`) carries `90.0% >= 60%` of that `+1.6pp` shift, while `word_bigram (bi)` degrades smoothly and monotonically by **`+8.7pp`** (`55.6% -> 57.4% -> 59.2% -> 60.7% -> 64.3%`) and `ps` degrades by **`+3.9pp`** (`61.5% -> 65.4%`) as `fast_bi_w` and cross-word/slot ratios are pruned first.
   - **`H2-B*` & True Lower-Bound Cliff**: Under standard `v8.2r` non-zero simplex accounting (`count_all_inclusive_params`), every tested budget down to **`B* = 2,186`** (`62.7 ± 1.9%`) remains within `<= 65.5%` (`61.5% + 2 * SD`), while still rejecting Dante at **`98.0–100.0%`**. Extending the pruner below `2,186` into the fixed base (`Compact-lambda-Deep`, Seed-0 `GKF(5)`) confirms an immediate generative cliff right below `2,186`: **`2,186`: `60.0%` (`AUC 0.739`, `BifZ -2.80, p=0.002`)** $\to$ **`1,500`: `68.9%` (`+8.9pp`, `AUC 0.780`, `BifZ -1.09, p=0.139` n.s.)** $\to$ **`1,000`: `79.4%` (`AUC 0.840`)** $\to$ **`500`: `90.0%` (`AUC 0.921`, `BifZ +0.17`)**.

### 3.2 Mandatory Dual Parameter-Accounting Disclosure & Interpretation

- **Why `Compact-lambda @ 2,186` (`62.7%`) Outperforms `True2k3` (`75.9%`) by `13.2pp`**:
  - `True2k3` manually collapsed the 6 slot-grouped `K = 200` lexicons into a single global vector (`lex_shared`, `199p` + `42p` coarse ratios = `241p`), causing `word` accuracy to jump from `56.5%` to `68.2%`, and manually deleted `d_tmpl_p`, `d_m3`, `d_s_pml`, and `d_s_tmpl_p`, causing `char3` to jump from `64.1%` to `74.4%`, while retaining `552p` of low-LLR cross-word ratios.
  - Conversely, `Compact-lambda @ 2,186` pruned low-LLR `fast_bi_w` (`0p`, letting `bi` rise `55.6% -> 64.3%`) and noisy cross-word ratios (`90p`), while preserving the 6 slot-grouped lexicons (`557p` non-zero simplex DoF on S2) and the highest-LLR rows of `d_tmpl_p` (`160p`), `d_s_pm` (`127p`), `d_m2` (`104p`), `d_m3` (`95p`), `d_s_pml` (`64p`), and `d_s_tmpl_p` (`39p`).
- **Non-Zero Simplex DoF vs. Full All-Table Binary Support-Mask DoF (Audited in `peer_review_v8_3_carbon.md`)**:
  - Under the `v8.2r` empirical-table convention (`count_all_inclusive_params`, charging `max(0, |support| - 1)` continuous simplex parameters per observed row), `Compact-lambda @ 2,186` uses `2,184` (`S2`) / `2,186` (`S1`) parameters.
  - However, applying the `v8.2r` Audit 2 support-mask convention (charging 1 binary indicator per non-zero support entry) across **all** sparse tables of `Compact-lambda @ 2,186` adds (`logs/run_v8_3_carbon_audit.log`, `[AUDIT 1]`): `+563` non-zero 6-slot lexicon indicators (`637` zeros vs `6 x 200`), `+824` 1-way support indicators (`d_m0_p: 113`, `d_m1: 387`, `d_s_m1: 324`), **`+853` surviving 2/3-way table support indicators** (`d_tmpl_p: 167`, `d_s_pm: 177`, `d_m2: 149`, `d_m3: 128`, `d_s_pml: 85`, `d_s_tmpl: 78`, `d_s_tmpl_p: 69`), and `+60` `d_slot_p` indicators — totaling **`4,484` full all-table mask-inclusive DoF on S2** (**`4,527` on S1**).
  - Therefore, **no claim of `<= 2,500` total information-theoretic closure is made**: `Compact-lambda` demonstrates `2,186` *continuous non-zero simplex* parameters suffice for `62.7 ± 1.9%` (`char3 = 64.1%`, `word = 56.5%`, `bi = 64.3%`), supported by `2,300` (`S2`) structural support-mask indicators (`4,484` mask-inclusive DoF).

---

## 4. Block C: `SteelMan-AddLogLin-1WayMasked` + Top-$N$ 2/3-Way Interactions (Measured Facts vs. Interpretation)

### 4.1 Measured Facts (`logs/run_v8_3c_interactions.log` & `logs/run_v8_3c2_interactions_3seed.log`)

1. **Optimizer Convergence Check (`Caveat C3`)**:
   - Under `v8.2r` settings (`max_iter=50, tol=1e-2`), L-BFGS terminates early at `tol = 1e-2` in `(14, 9, 5)` iterations on S2 and `(8, 9, 12)` on S1 (`2,416` all-incl on S2, `2,557` on S1; Seed-0 `combined = 79.9%`, `AUC = 0.881`).
   - Under strict convergence (`max_iter=300, tol=1e-4`), L-BFGS converges in `(98, 84, 111)` iterations on S2 and `(103, 84, 100)` on S1 (`fold max = (114, 124, 125)`, `3,031` all-incl on S2 due to larger weights surviving `|W| >= 0.28`), yielding Seed-0 **`combined = 78.9%` (`AUC = 0.881`, `char3 = 82.8%`, `Delta = -0.98pp`)**. Thus the `79.9%` additive ceiling is **not** an optimizer convergence artifact.

2. **Candidate Pool Composition & Top Concrete Voynich 2/3-Way Interactions**:
   - Total attested (`obs >= 1`) 2/3-way candidate cells across the 4 heads (`S, T, M0, MC`): **`7,178` cells on S2** and **`8,620` cells on S1**.
   - At `Top-500`: S1 selects `281` 2-way and `219` 3-way cells; S2 selects `294` 2-way and `206` 3-way cells. At `Top-2077`: S1 selects `735` 2-way and `1,342` 3-way cells; S2 selects `710` 2-way and `1,367` 3-way cells.
   - Highest-LLR 2-way interactions (`[C.0d]`):
     - `#01` `MC_2(M1=e -> l)`: `obs = 2`, `G^2 = 359.1`, `gamma = -4.000` (`x0.02` — strong prohibition of `el` continuation inside cores, contrasting with `#05` `M1=o -> l`: `obs = 804`, `G^2 = 234.0`, `x1.81`)
     - `#02` `S_2(M_last=d -> -y)`: `obs = 41`, `G^2 = 322.3`, `gamma = -1.915` (`x0.15` — core-final `d` strongly disfavors bare `-y` while `#09` `M_last=d -> -aiin` has `obs = 378`, `G^2 = 218.1`, `x2.38`, e.g. `daiin / chedaiin`)
     - `#03` `MC_2(M1=ee -> o)`: `obs = 216`, `G^2 = 311.3`, `gamma = +1.489` (`x4.43`)
     - `#04` `MC_2(M1=ai -> i)`: `obs = 158`, `G^2 = 262.9`, `gamma = +1.624` (`x5.08`)
     - `#06` `MC_2(M1=ch -> ch)`: `obs = 15`, `G^2 = 229.0`, `gamma = -2.371` (`x0.09`), `#08` `MC_2(M1=o -> o)`: `obs = 9`, `G^2 = 219.4`, `gamma = -2.719` (`x0.07`)
   - Highest-LLR pure 3-way incremental interactions beyond 2-way (`[C.0e]`):
     - `#01` `M0_3(sl=start, P=0 -> ch)`: `obs = 49`, `G^2_resid = 136.9`, `gamma = -1.277` (`x0.28`) vs `#02` `M0_3(sl=start, P=0 -> t)`: `obs = 224`, `G^2_resid = 118.2`, `gamma = +0.877` (`x2.40` — line-initial gallows boost on bare prefix)
     - `#04` `MC_3(M2=q, M1=o -> k)`: `obs = 46`, `G^2_resid = 101.7`, `gamma = +1.705` (`x5.50` — internal `qok-` sequence)
     - `#06` `S_3(M2=a, M1=l -> -0)`: `obs = 11`, `G^2_resid = 83.5`, `gamma = -2.658` (`x0.07`) vs `#09` `S_3(M2=d, M1=l -> -0)`: `obs = 40`, `G^2_resid = 70.0`, `gamma = +0.989` (`x2.69`)
     - `#10` `MC_3(M2=e, M1=d -> y)`: `obs = 73`, `G^2_resid = 67.6`, `gamma = +1.972` (`x7.19`)

3. **Seed-0 Grid + Controls (`v8.3c`) and 3-Seed `GKF(5)` Confirmation (`v8.3c2`)**:

| Configuration | `S2 / S1 / maxF` All-Incl | Seed-0 `combined (AUC)` | Seed-0 `char3` / `word` / `bi` / `ps` | 3-Seed `GKF(5)` `combined` (`[s0/s1/s2]`) | 3-Seed `char3` / `word` / `bi` | 3-Seed `AUC` | 3-Seed `BifZ` (`p < 0.05`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Top-0` (`AddLogLin-1WayMasked`) | `2,416 / 2,557 / 2,917` | `79.9% (0.881)` | `81.6 / 64.5 / 66.7 / 72.5%` | **`79.7 ± 0.4%`** (`[79.9/80.1/79.2]`) | `80.1 / 65.5 / 64.3%` | `0.876` | `-3.22 ± 0.63` (3/3) |
| `Top-0` (Strict `C3`: `max_iter=300`) | `3,031 / 3,253 / 3,637` | `78.9% (0.881)` | `82.8 / 65.4 / 66.2 / 74.3%` | — | — | — | — |
| `Top-100` (LLR 2/3-Way) | `2,516 / 2,657 / 3,017` | `77.9% (0.879)` | `77.7 / 63.7 / 65.2 / 70.1%` | — | — | — | — |
| **`Top-300` (LLR 2/3-Way)** | `2,716 / 2,857 / 3,217` | **`72.5% (0.844)`** | `74.3 / 59.8 / 64.5 / 74.8%` | **`74.5 ± 1.8%`** (`[72.5/77.0/74.0]`) | `74.3 / 62.0 / 63.4%` | `0.838` | `-3.00 ± 1.51` (3/3) |
| **`Top-500` (LLR 2/3-Way)** | `2,916 / 3,057 / 3,417` | **`73.5% (0.832)`** | `72.8 / 59.8 / 64.5 / 70.6%` | **`74.0 ± 2.8%`** (`[73.5/77.7/70.8]`) | `72.9 / 61.8 / 64.3%` | `0.827` | `-2.75 ± 1.14` (3/3) |
| `Freq-500` (Raw-Count Control) | `2,916 / 3,057 / 3,417` | `78.4% (0.858)` | `79.2 / 64.0 / 63.0 / 70.1%` | — (`+4.9pp` worse than `Top-500`) | — | — | — |
| `Random-500` (Uniform Control) | `2,916 / 3,057 / 3,417` | `79.2% (0.872)` | `80.4 / 61.5 / 64.7 / 72.8%` | — (`+5.6pp` worse than `Top-500`) | — | — | — |
| `Top-1000` (LLR 2/3-Way) | `3,416 / 3,557 / 3,917` | `72.5% (0.808)` | `72.3 / 58.6 / 60.5 / 69.1%` | — | — | — | — |
| **`Top-2077` (Param-Matched S2)** | **`4,493 / 4,634 / 4,994`** | **`71.3% (0.818)`** | `73.3 / 60.5 / 60.5 / 71.1%` | **`71.2 ± 0.7%`** (`[71.3/70.3/72.1]`) | `71.6 / 60.4 / 62.5%` | `0.807` | `-2.10 ± 1.03` (2/3) |
| `Freq-2077` (Raw-Count Control) | `4,493 / 4,634 / 4,994` | `71.6% (0.822)` | `72.3 / 60.3 / 64.2 / 73.0%` | — (`+0.2pp` vs `Top-2077`) | — | — | — |
| `Random-2077` (Uniform Control) | `4,493 / 4,634 / 4,994` | `76.0% (0.837)` | `77.7 / 62.0 / 61.0 / 70.1%` | — (`+4.7pp` worse than `Top-2077`) | — | — | — |
| Clean Dante vs `AddLogLin + Top-2077` | `maxF = 4,490` | **`99.3% (1.000)`** | `95.8 / 97.1 / 96.8 / 59.8%` | Seed-0 `paired = 100.0%` (**PASS**) | — | — | — |

4. **Post-`H3` Diagnostic Gap Decomposition (`[C.3]` & `[C2.3]`, Seed 0)**:
   - Adding `+6-Slot Lexicon` alone to `AddLogLin` lowers `ps` (`72.5% -> 66.4%` at `N=0`; `70.6% -> 64.2%` at `Top-500`), leaving `combined = 80.1%` (`N=0`) and `74.3%` (`Top-500`).
   - Including unattested `obs = 0` forbidden 2/3-way cells within 1-way support (`D1`: `+322` cells on S2, `86/500` and `322/2077` selected) lowers `AUC` from `0.832 -> 0.800` (`N=500`) and `0.818 -> 0.793` (`N=2077`, `char3 = 71.6%`), while `combined` remains `74.8%` (`N=500`) and `73.3%` (`N=2077`).
   - Transplanting `Compact-4k5`'s full cross-word/slot auxiliary tables (`6-slot lex_tables + fast_bi_w + d_slot_pe_p`) onto `AddLogLin` heads (`D2`) yields `combined = 81.9%` (`N=0`) and `75.5%` (`Top-500 obs>=0`, `char3 = 74.3%`).

### 4.2 Interpretation (Separated from Measured Facts)

1. **Pre-Registered Hypothesis `H3` is Refuted under the Pre-Registered Softmax Patch (`71.2 ± 0.7% > 69.9%`), with Carbon Audit Boundary Qualification**:
   - Under identical `True2k3` auxiliary mechanics, adding the top `300` high-LLR 2/3-way scalar offsets to `SteelMan-AddLogLin-1WayMasked` drops `combined` by `-5.2pp` (`79.7% -> 74.5%`), **surpassing `C12v4r-True2k3` (`75.9 ± 0.7%`)** and beating `Freq-500` (`-4.9pp`) and `Random-500` (`-5.6pp`). This confirms a concentrated core of `~300–500` strong 2/3-way intra-word rules.
   - However, under the pre-registered clipped softmax patch (`±4.0`), scaling up to `N = 2,077` (`4,493` parameters on S2, matching `Compact-4k5`) plateaus at **`71.2 ± 0.7%`** (`char3 = 71.6%`), failing to re-enter the `<= 69.9%` (`60s`) band.
   - **Carbon Audit Qualification (`logs/run_v8_3_carbon_audit.log`, `[AUDIT 3]`)**: Unclipping `gamma` (`±12`) + hard zeros + additive 2-way (`C-S1`: `72.3%`, `AUC 0.795`) still fails `<= 69.9%`, but replacing softmax logit shifting with **exact row-preserving probability renormalization + hard zeros (`C-S2`)** recovers `-2.2pp` on Seed 0 (`71.3% -> 69.1%`, `AUC 0.791`, `char3 = 71.1%`), touching the `<= 69.9%` boundary. Equipping `C-S2` with full `Compact-4k5` auxiliary tables (`C-S3`) yields `71.1%` (`char3 = 69.9%`). Thus, the binary `69.9%` threshold was sensitive to softmax-denominator drift, whereas the **`~9–10pp` structural gap vs `Compact-lambda`** (`60.0%` Seed 0; `<= 65.5%` strict band) remains unclosed.
2. **Why `Compact-lambda` (`61.0–62.7%`) Beats `AddLogLin + Top-2077` (`69.1–71.2%`) by `~9–10pp`**:
   - Diagnostic `D2` (`75.5%`) and `C-S3` (`71.1%`) prove the remaining `~9–10pp` gap is **not** explained by auxiliary mechanics (`6-slot lex_tables`, `fast_bi_w`, `d_slot_pe_p`); it resides inside the **intra-word morphological core/suffix probability representation itself** (`char3`: `63.2–65.2%` in `Compact-lambda` vs `69.9–74.3%` in `AddLogLin + Top-N`, with `+1,037` to `+1,229` excess generated word types).
   - Structurally, `AddLogLin + Top-N` starts from a dense, regularized (`C = 1.5`), pruned (`|W| < 0.28`) 8-cluster additive softmax that spreads probability mass across all 1-way-valid atoms in each cluster, and patches individual cells post-hoc. By contrast, `Compact-lambda` allocates its budget to **complete, jointly normalized multi-way conditional rows** (`d_tmpl_p`, `d_s_pm`, `d_m2`, `d_m3`, `d_s_pml`, `d_s_tmpl_p`) with exact hard zeros (`P = 0`) on every unattested cell in each retained row and exact hierarchical backoff when a full row is pruned.
   - Consequently, Voynich word construction is **not** well-modeled as an additive feature field plus sparse cell exceptions; its `~60–63%` generative closure specifically requires **row-complete, support-exact multi-way conditional tables**.

---

## 5. Summary Ledger of Open Constraints & Next Falsification Targets

1. **Natural-Language Gate (`Closed — PASS`)**: At strictly matched `<= 4,493` (and `<= 3,000` / `<= 2,186`) parameter budgets, `Compact-lambda` fails completely on Dante Italian (`97.0–100.0%`, `AUC = 0.999–1.000`) and Pliny Latin (`Paired = 98.1%`, `inner_K=5 = 91.1%`, `AUC = 0.988–0.996`), ruling out generic text-mimicking over-capacity.
2. **Parameter Frontier Accounting (`Resolved with Full All-Table Dual Ledger & Cliff`)**: Within `Compact-lambda`, pruning from `4,493` down to `2,186` non-zero simplex parameters degrades `combined` by only `+1.6pp` (`61.1% -> 62.7%`), concentrated in cross-word `bi` (`55.6% -> 64.3%`), followed by an immediate cliff at `2,186 -> 1,500` (`60.0% -> 68.9%` Seed 0, collapsing to `90.0%` at `500`). Under full all-table binary support-mask accounting (`peer_review_v8_3_carbon.md`), `Compact-lambda @ 2,186` carries `4,484` mask-inclusive DoF on S2 (`4,527` on S1). Any future MDL / bit-level compression test should measure explicit bitstream codelength (bits per token / model description bits) rather than raw parameter counts alone.
3. **Residual `~11–13pp` Above `50%` (`61.1–62.7%`, `char3 ~ 64–65%`)**: Neither `Compact-4k5` nor `AddLogLin + Top-2077` closes `char3` below `64.1%` under Quire-Disjoint `GKF(5)`, making the remaining `char3` / `pos_ent` residual across quire boundaries the primary open empirical target.
