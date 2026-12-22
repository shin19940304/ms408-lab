# Phase v8.6 Technical Report: Constructive Steganography Capacity Frontier & 15th-Century Historical Feasibility (`C12v4-Stego` & `v8.5-Unified-Stego`)

- **Issue**: GitHub Issue #15 (`C12v4-Stego` 構成的ステガノグラフィー検証：Phase v8.6)
- **Branch**: `feat/v8-6-stego-capacity-and-historical-feasibility`
- **Single Reproducible Script**: [`scripts/analysis/analyze_v8_6_stego_frontier.py`](../../scripts/analysis/analyze_v8_6_stego_frontier.py)
- **1-to-1 Execution Log**: [`logs/run_v8_6_stego_frontier.log`](../../logs/run_v8_6_stego_frontier.log)
- **Pre-Registered Plan**: [`docs/planning/v8_6_stego_experiment_plan.md`](../planning/v8_6_stego_experiment_plan.md)
- **Environment & Determinism**: `Python 3.12.16 | NumPy 2.5.5 | SciPy 1.18.1 | scikit-learn 1.9.1`, `SEED = 42`, `PYTHONHASHSEED = 42`, `OMP/OPENBLAS/MKL_NUM_THREADS = 1`, `max_workers = 2`, `C_ACCEL = True`, total runtime **`544.6s`** (`< 600s` budget).
- **Source Corpus Integrity**: `ZL3b-n.txt` strictly read-only, pre- and post-run SHA-256 verified identical:
  `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`.

> **Editorial Standard**: In accordance with project governance (`AGENTS.md`), **Measured Facts** (every number matching `logs/run_v8_6_stego_frontier.log` 1-to-1) and **Interpretations / Scientific Boundaries** are strictly separated throughout this report.

---

## Executive Summary

Phase v8.6 evaluates constructive steganography over two Voynich MS408 procedural generators—**Reference A** (`Clean Compact-4k5`, `4,470` Scribe-2 free parameters, 7-frame quire/bifolio AR(1) waves) and **Reference B** (`v8.5` unified `sample == score` core `K6+w200+l02/l05` at `<= 2,186` parameters)—under 3-seed Quire-Disjoint `GKF(5)` evaluation, Active Poison-Canary zero-leakage auditing, exhaustive `100.000%` bit-exact decoding verification, and 15th-century manual paper-table & scribal-error propagation experiments.

1. **Statistical Identifiability Limit (Modern Stateful Exact-Range Stego)**:
   - Replacing truncated Canonical Huffman (`R=16`) with **Exact 32-bit Integer Arithmetic / Range Steganography (`Range_Exact`)** simultaneously **increases capacity** (`5.525 -> 7.047 bits/word` on Ref-A; `5.276 -> 7.037 bits/word` on Ref-B) and **eliminates statistical degradation relative to the unencoded generator**:
     - On Reference A (`3-seed GKF(5)`): `A_Range_Exact` matches `A_Plain` at **`ALL_cb = 64.5 ± 1.4%`** vs. **`64.5 ± 0.5%`** (`dALL_cb = -0.00pp`), **`S2_cb = 52.2%`** vs. **`52.2%`**, `Hapax = 65.5%` vs. `65.8%`, and preserves **`Strict 7-Frame Bifolio Z = -2.83 ± 1.30`** (vs. `A_Plain = -1.99 ± 1.08`, Seed-0 `-3.33, p = 0.0010`), with **`612/612` (`100.000%`)** bit-exact decoding.
     - On Reference B (`3-seed GKF(5)`): `B_Range_Exact_l02` embeds **`7.037 bits/word`** (`StepH = 7.044`, `44.5%` of held-out MDL `15.8189 bits/tok`) at **`ALL_cb = 62.5 ± 0.5%`** vs. `B_Plain_l02 = 61.4 ± 0.3%` (`AUC = 0.767` vs. `0.763`; `S2_cb = 53.0%` vs. `52.6%`), with **`612/612` (`100.000%`)** bit-exact decoding.
2. **Diagnosis of Prototype Degradation (`R=16` Truncation & Dyadic Rounding)**:
   - Sweeping `R ∈ {2, 4, 8, 16, 32, Full, Exact-Range}` and scope (`lex_only`, `atom_only`, `all`) proves that `R=16` Huffman's sharp detectability jump (`+16.09pp` on Ref-A, `+23.3pp` on Ref-B) is caused primarily by truncating the 200-word lexicon (`A_Huff_R16_lex`: `ALL_cb = 77.7%` vs. `A_Huff_R16_atom`: `64.7%`), while dyadic rounding in `A_Huff_Full` still weakens Seed-0 `Bifolio Z` (`-0.90, p = 0.1908`) compared to `A_Range_Exact` (`-3.33, p = 0.0010`).
3. **15th-Century Historical & Operational Feasibility (Stealth vs. Error-Tolerance Trade-off)**:
   - Modern stateful schemes (`A_Huff_R16`, `A_Huff_Full`, `A_Range_Exact`, `B_Range_l02`) suffer **catastrophic error propagation** under a single midpoint scribal error across all `N_f = 204` OOF folios: post-error bit accuracy collapses to random chance (**`50.84%–50.94%`** for `Range_Exact` substitution; **`47.17%–50.78%`** for omission), corrupting **`272.0–278.5` bits/folio** with **`0.0%–0.5%`** self-synchronization.
   - Historically operable static paper-table schemes (`6–96` entries, `0.723–1.788 bits/word`) face an explicit **Stealth vs. Robustness Trade-off**:
     - Fixed-width static rules (`H1_Manual_2Choice`, `H2a_Manual_4Way_Fixed2b`, `H3_Manual_Static_Parts`) recover **`98.04%–99.21%`** of post-error bits (**`100.0%` self-sync**, `< 1` bit lost) under single-word substitution, **but** are detected at **`78.9%–100.0%`** (`H2a`: `78.9%`, `H1`: `94.2%`, `H3`: `100.0%`) and still lose bit alignment on single-word omission (`0.5%–15.2%` sync).
     - Static variable-length coding (`H2b_Manual_4Way_VarLen`) lowers detection modestly (`78.9% -> 74.3%`) at the cost of destroying substitution self-sync (`100.0% -> 12.7%`, `55.75%` post-error accuracy).

---

## 1. Measured Facts: Part 0 — Integrity, Kraft/Identity & Active Poison-Canary Audit

All baseline checks passed with zero discrepancies (`logs/run_v8_6_stego_frontier.log`, lines 11–16, 28–29, 104–105):

| Check | Scope | Measured Result | Status |
| :--- | :--- | :--- | :---: |
| `ZL3b-n.txt` SHA-256 (Pre = Post) | Full source corpus | `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc` | PASS |
| Real `P_body` Reference Metrics | 204 folios, 31,893 tokens | `Hapax = 71.49%`, `Strict 7-Frame Bifolio Z = -4.61 (p = 0.0005)` | BASELINE |
| Ref-A (`Clean Compact-4k5`) Param Count | Scribe 2 | `4,470` free parameters | VERIFIED |
| Ref-B (`K6+w200+l02 @ <=2186`) Kraft & MC | `t=2`, `n_draws=6000` | `Kraft sum = 0.6287 (ok: True)`, `MC max\|err\| top-15 = 0.0025 (ok: True)` | PASS |
| Active Poison-Canary (Fold-0, Ref-A `Range_Exact`) | 40 test folios (12,550 tok) | `12550/12550 (100.000% bit-identical)` | ZERO LEAK |
| Active Poison-Canary (Fold-0, Ref-B `Range_l02`) | 40 test folios (12,550 tok) | `12550/12550 (100.000% bit-identical)` | ZERO LEAK |
| Active Poison-Canary (Fold-0, Manual `H2a_4Way`) | 40 test folios (12,550 tok) | `12550/12550 (100.000% bit-identical)` | ZERO LEAK |
| Full Pipeline Runtime | 10 balanced fold blocks + 42 OOF evals | `484.8s` gen/decode/MDL/err + `44.9s` eval = **`544.6s`** total | `< 600s` |

---

## 2. Measured Facts: Part 1 — Reference A (`Clean Compact-4k5`) & Capacity–Detectability Frontier

### 2.1 Part 1A: 3-Seed Quire-Disjoint `GKF(5)` Comparison (`logs/run_v8_6_stego_frontier.log`, lines 36–42)

| Model | Bits/w | DecOK | `ALL_cb` (3s) | `ALL_AUC` (3s) | `ALL_c3` (3s) | `word` | `wbi` | `CB_cb` | `S1_cb` | `S2_cb` | `S3_cb` | `Hapax` | `BifZ` (3s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Plain` | `0.000` | `612/612` | `64.5±0.5%` | `0.739±0.012` | `67.4±1.0%` | `53.8%` | `52.5%` | `54.1%` | `62.6%` | `52.2%` | `41.4%` | `65.8%` | `-1.99±1.08` |
| `A_Huff_R16` | `5.525` | `612/612` | `80.6±2.6%` | `0.901±0.013` | `74.8±1.2%` | `80.9%` | `74.2%` | `72.4%` | `82.4%` | `67.0%` | `60.8%` | `69.7%` | `-1.73±0.93` |
| `A_Range_Exact` | `7.047` | `612/612` | `64.5±1.4%` | `0.760±0.013` | `68.6±2.1%` | `57.5%` | `54.5%` | `56.0%` | `64.7%` | `52.2%` | `40.9%` | `65.5%` | `-2.83±1.30` |

**Paired Delta vs. `A_Plain` (3-seed mean)**:
- `A_Huff_R16 - A_Plain`: `dALL_cb = +16.09pp`, `dAUC = +0.1614`, `dchar3 = +7.43pp`, `dHapax = +3.89pp`, `dBifZ = +0.26`
- `A_Range_Exact - A_Plain`: `dALL_cb = -0.00pp`, `dAUC = +0.0204`, `dchar3 = +1.23pp`, `dHapax = -0.32pp`, `dBifZ = -0.84`

### 2.2 Part 1B: Seed-0 Capacity vs. Detectability Frontier (`R` Truncation & Target Scope Sweep, lines 49–60)

| Config | Bits/w | StepH | DecOK | `ALL_cb` | `AUC` | `ALL_c3` | `word` | `wbi` | `CB_cb` | `S1_cb` | `S2_cb` | `Hapax` | `BifZ` | `Bif_p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Plain` | `0.000` | `0.000` | `204/204` | `64.2%` | `0.743` | `66.2%` | `54.2%` | `54.4%` | `52.5%` | `64.3%` | `51.1%` | `65.4%` | `-2.06` | `0.0200` |
| `A_Huff_R2` | `2.103` | `1.942` | `204/204` | `94.4%` | `0.998` | `90.2%` | `89.2%` | `81.4%` | `90.1%` | `97.3%` | `73.3%` | `44.1%` | `-2.36` | `0.0110` |
| `A_Huff_R4` | `3.680` | `3.568` | `204/204` | `90.2%` | `0.968` | `86.8%` | `86.5%` | `81.1%` | `77.2%` | `93.8%` | `66.7%` | `63.0%` | `-1.79` | `0.0400` |
| `A_Huff_R8` | `4.830` | `4.740` | `204/204` | `84.8%` | `0.932` | `80.1%` | `84.1%` | `77.7%` | `75.9%` | `91.5%` | `70.0%` | `69.7%` | `-2.50` | `0.0090` |
| `A_Huff_R16` | `5.564` | `5.487` | `204/204` | `78.9%` | `0.895` | `73.3%` | `78.7%` | `73.3%` | `69.8%` | `80.8%` | `63.3%` | `70.0%` | `-2.33` | `0.0090` |
| `A_Huff_R32` | `6.153` | `6.076` | `204/204` | `71.8%` | `0.828` | `74.5%` | `68.4%` | `66.9%` | `59.9%` | `71.4%` | `54.4%` | `69.9%` | `-1.36` | `0.0889` |
| `A_Huff_Full` | `7.185` | `7.093` | `204/204` | `61.8%` | `0.745` | `65.7%` | `56.6%` | `56.9%` | `53.7%` | `58.5%` | `50.0%` | `67.0%` | `-0.90` | `0.1908` |
| `A_Range_Exact` | `7.054` | `7.072` | `204/204` | `65.7%` | `0.762` | `70.6%` | `59.3%` | `53.7%` | `54.9%` | `65.6%` | `51.1%` | `65.9%` | `-3.33` | `0.0010` |
| `A_Huff_R16_lex` | `2.306` | `2.325` | `204/204` | `77.7%` | `0.895` | `72.5%` | `78.2%` | `72.8%` | `66.0%` | `79.9%` | `63.3%` | `68.0%` | `-1.95` | `0.0340` |
| `A_Huff_R16_atom` | `3.282` | `3.191` | `204/204` | `64.7%` | `0.784` | `71.6%` | `56.9%` | `55.9%` | `55.6%` | `63.4%` | `50.0%` | `67.5%` | `-1.60` | `0.0609` |
| `A_Range_lex` | `3.843` | `3.853` | `204/204` | `--` | `--` | `--` | `--` | `--` | `--` | `--` | `--` | `65.6%` | `-2.31` | `0.0120` |
| `A_Range_atom` | `3.179` | `3.187` | `204/204` | `--` | `--` | `--` | `--` | `--` | `--` | `--` | `--` | `64.6%` | `-1.21` | `0.1159` |

**Measured Frontier Observations**:
1. Relaxing `R` monotonically **increases capacity** (`2.103 -> 3.680 -> 4.830 -> 5.564 -> 6.153 -> 7.185 bits/w`) while monotonically **decreasing detectability** (`ALL_cb`: `94.4% -> 90.2% -> 84.8% -> 78.9% -> 71.8% -> 61.8%`; `AUC`: `0.998 -> 0.968 -> 0.932 -> 0.895 -> 0.828 -> 0.745`).
2. Scope decomposition at `R=16` isolates the distortion source: `A_Huff_R16_lex` (`2.306 bits/w`) produces **`ALL_cb = 77.7%`**, `AUC = 0.895`, `word = 78.2%`—matching `A_Huff_R16` (`78.9%`, `0.895`, `78.7%`)—whereas `A_Huff_R16_atom` (`3.282 bits/w`) stays at **`ALL_cb = 64.7%`**, `word = 56.9%`, `S2_cb = 50.0%` (with only `char3` rising from `66.2%` to `71.6%`).
3. Removing truncation in `A_Huff_Full` removes the `ALL_cb` penalty (`61.8%`), yet Seed-0 `Bifolio Z` weakens to `-0.90 (p = 0.1908)`. Switching to exact non-dyadic `A_Range_Exact` restores `Bifolio Z = -3.33 (p = 0.0010)` on Seed-0 (`-2.83 ± 1.30` across 3 seeds) while embedding `7.054 bits/w` (`99.7%` of `StepH = 7.072`).
4. On `A_Range_Exact`, the total capacity (`7.054 bits/w`) decomposes cleanly into lexicon choices (`A_Range_lex`: `3.843 bits/w`) plus atom/template assembly choices (`A_Range_atom`: `3.179 bits/w`; sum `7.022 bits/w`, matching `7.054` within small state-path variation).

---

## 3. Measured Facts: Part 2 — Reference B (`v8.5` Unified Core @ `<= 2,186`) & MDL–Capacity Link

### 3.1 Part 2A: 3-Seed Quire-Disjoint `GKF(5)` Comparison (`K6+w200+l02`, lines 67–69)

| Model | Bits/w | StepH | DecOK | `ALL_cb` (3s) | `ALL_AUC` (3s) | `ALL_c3` (3s) | `CB_cb` | `S1_c3` | `S2_cb` | `S3_cb` | `Hapax` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B_Plain_l02` | `0.000` | `0.000` | `612/612` | `61.4±0.3%` | `0.763±0.011` | `61.5±0.8%` | `56.8%` | `61.2%` | `52.6%` | `44.6%` | `51.8%` |
| `B_Huff_R16_l02` | `5.276` | `5.223` | `612/612` | `84.7±2.0%` | `0.955±0.004` | `75.7±0.2%` | `73.5%` | `81.0%` | `70.4%` | `56.5%` | `66.8%` |
| `B_Range_Exact_l02` | `7.037` | `7.044` | `612/612` | `62.5±0.5%` | `0.767±0.006` | `63.7±1.7%` | `58.8%` | `64.4%` | `53.0%` | `48.4%` | `51.4%` |

### 3.2 Part 2B: Supplementary `l02/l05` Capacity Audit & Held-Out MDL Correspondence (lines 72–78)

| Variant (`<= 2,186` params) | Held-Out MDL (`bits/tok`) | Zero-Prob Fallback Tokens | Exact-Range Cap (`bits/w`) | Exact-Range `StepH` | Cap / MDL Ratio | `Huff-R16` Cap (`bits/w`) | `Huff-Full` Cap (`bits/w`) | DecOK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `K6+w200+l02` | `15.8189` | `1,519 / 31,893` | `7.037` | `7.038` | `44.5%` | `5.255` (s0) / `5.276` (3s) | `7.169` (`Hapax 51.3%`) | `204/204` (`100%`) |
| `K6+w200+l05` | `15.2977` | `1,229 / 31,893` | `7.076` | `7.092` | `46.3%` | `5.304` (`Hapax 68.8%`) | `--` | `204/204` (`100%`) |

**Measured Correspondence**:
- Even under the strict `<= 2,186`-parameter unified core where `sample == score`, `B_Range_Exact_l02` achieves **`7.037 bits/word`** (`99.9%` of generative `StepH = 7.044`) while shifting `ALL_cb` by only `+1.1pp` (`61.4% -> 62.5%`), `AUC` by `+0.004` (`0.763 -> 0.767`), `S2_cb` by `+0.4pp` (`52.6% -> 53.0%`), and `Hapax` by `-0.4pp` (`51.8% -> 51.4%`).
- By contrast, `B_Huff_R16_l02` loses `1.761 bits/word` of capacity (`5.276` vs. `7.037`) while inflating detectability by `+23.3pp` (`ALL_cb = 84.7%`, `AUC = 0.955`) and distorting `Hapax` by `+15.0pp` (`51.8% -> 66.8%`).
- Increasing smoothing from `lam=0.02` to `lam=0.05` lowers held-out MDL by `0.5212 bits/tok` (`15.8189 -> 15.2977`, reducing zero-prob escapes from `1,519` to `1,229`) and slightly raises Exact-Range capacity (`7.037 -> 7.076 bits/w`, `46.3%` of MDL).

---

## 4. Measured Facts: Part 3 — 15th-Century Manual Paper Tables & 1-Word Scribal Error Propagation

### 4.1 Part 3A: Detectability of 15th-Century Static Paper-Table Schemes (3-Seed `GKF(5)`, lines 85–88)

| Manual Scheme | Table Size | Rule Summary | Bits/w | DecOK | `ALL_cb` (3s) | `ALL_AUC` (3s) | `ALL_c3` (3s) | `CB_cb` | `S1_cb` | `S2_cb` | `S3_cb` | `Hapax` | `BifZ` (3s) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1_Manual_2Choice` | `6` | 3 binary switches (`ch↔sh`, `-dy↔-ey`, `o-↔qo-`) | `0.732` | `612/612` | `94.2±1.1%` | `0.988±0.003` | `92.5±0.6%` | `82.1%` | `94.2%` | `71.5%` | `51.6%` | `65.0%` | `-2.09±1.69` |
| `H2a_Manual_4Way_Fixed2b` | `96` | 24 freq-matched 4-word quartets (fixed 2b) | `0.826` | `612/612` | `78.9±1.4%` | `0.904±0.009` | `77.9±0.2%` | `62.6%` | `94.6%` | `53.3%` | `50.5%` | `65.8%` | `-1.75±0.67` |
| `H2b_Manual_4Way_VarLen` | `96` | 24 skewed 4-word quartets (static 1–3b) | `0.723` | `612/612` | `74.3±1.1%` | `0.880±0.009` | `76.8±1.2%` | `63.2%` | `88.5%` | `53.0%` | `48.4%` | `65.8%` | `-2.05±0.59` |
| `H3_Manual_Static_Parts` | `8` | Top-4 prefix (2b) + Top-4 suffix (2b) | `1.788` | `612/612` | `100.0±0.0%` | `1.000±0.000` | `100.0±0.0%` | `100.0%` | `100.0%` | `99.6%` | `100.0%` | `63.3%` | `-1.74±0.86` |

*(Reference baseline on the identical underlying plain folios: `A_Plain` = `ALL_cb 64.5±0.5%`, `AUC 0.739±0.012`, `S1_cb 62.6%`, `S2_cb 52.2%`.)*

### 4.2 Part 3B: Exhaustive Single-Word Scribal Error Propagation Audit (`N_f = 204` OOF Folios, lines 95–102)

A single error is injected at the midpoint payload-bearing token of each folio (`N_f = 204` for every scheme): (1) **Substitution** (replacing 1 token with an in-class / plausible alternative token) and (2) **Omission** (dropping 1 token).

| Scheme | `N_f` | Sub PostAcc | Sub BadBits | Sub Sync% | Omit PostAcc | Omit BadBits | Omit Sync% | Operational Requirement |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `A_Huff_R16` | `204` | `58.17%` | `179.0` | `11.8%` | `47.17%` | `223.8` | `0.0%` | `~4,470p` + dynamic Huffman tree/word |
| `A_Huff_Full` | `204` | `58.89%` | `232.2` | `5.4%` | `50.78%` | `275.9` | `0.0%` | `~4,470p` + full dynamic Huffman/word |
| `A_Range_Exact` | `204` | `50.84%` | `272.7` | `0.5%` | `49.20%` | `278.5` | `0.0%` | `~4,470p` + 32-bit range state/word |
| `B_Range_l02` | `204` | `50.94%` | `272.0` | `0.0%` | `49.69%` | `276.5` | `0.0%` | `<=2,186p` + Polya + 32-bit range/word |
| `H1_Manual_2Ch` | `204` | `98.04%` | `0.6` | `100.0%` | `49.40%` | `29.2` | `1.0%` | `6` entries (memorizable, 0 dynamic state) |
| `H2a_Manual_4F2` | `204` | `98.15%` | `0.7` | `100.0%` | `49.18%` | `31.9` | `0.5%` | `96` entries (1 parchment spread, 0 state) |
| `H2b_Manual_4VL` | `204` | `55.75%` | `23.8` | `12.7%` | `49.50%` | `27.9` | `0.5%` | `96` entries (1 spread, var-len bits, 0 state) |
| `H3_Manual_Parts` | `204` | `99.21%` | `0.7` | `100.0%` | `57.10%` | `61.2` | `15.2%` | `8` entries (memorizable, 0 dynamic state) |

---

## 5. Interpretations, Mechanistic Analysis & Scientific Boundaries

> The following statements are analytical interpretations grounded in the measured facts above, clearly separated from raw measurements.

### 5.1 Resolving the Issue #15 Prototype Diagnostics (Hypothesis H1 Confirmed)
- **Why `R=16` Huffman degraded detectability (`+16.09pp` on Ref-A, `+23.3pp` on Ref-B)**:
  - The Issue #15 prototype (`C12v4-Stego`, single-seed `R=16` Huffman, `3.84 bits/w`, `ALL_cb = 61.03%`, `char3 = 67.89%`, `Bifolio Z = -0.95`) truncated candidates to top-16 and assigned dyadic code lengths $2^{-\ell_i}$.
  - In our full-scope implementation (`A_Huff_R16`, `5.525 bits/w`), truncating the 200-word lexicon (`lex`) to top-16 eliminates ranks 17–200 (where topic-, scribe-, and frame-specific vocabulary resides). Part 1B's scope ablation (`A_Huff_R16_lex = 77.7%` vs. `A_Huff_R16_atom = 64.7%`) directly confirms that lexicon truncation accounts for virtually the entire `ALL_cb` and `word` detectability jump.
  - Furthermore, even with zero truncation (`A_Huff_Full`, `7.185 bits/w`, `ALL_cb = 61.8%`), dyadic probability rounding perturbs fine-grained 7-frame bifolio drift ratios (Seed-0 `Bifolio Z = -0.90, p = 0.1908`).
  - **Exact 32-bit Integer Arithmetic / Range Steganography (`Range_Exact`)** solves both failure modes simultaneously: it preserves exact conditional weights across the full support, yielding **`7.047 bits/word`** (`~1.84x` the prototype's `3.84 bits/w`) with **`dALL_cb = -0.00pp`** vs. `A_Plain` and strong **`Strict 7-Frame Bifolio Z = -2.83 ± 1.30`** (Seed-0 `-3.33, p = 0.0010`).

### 5.2 Explaining the Unified MDL vs. Stego Capacity Gap (Hypothesis H2 Confirmed)
- On Reference B (`K6+w200+l02/l05 @ <= 2,186`), realized Exact-Range capacity (`7.037–7.076 bits/w`) tracks step entropy `StepH` (`7.038–7.092 bits/w`) to within `~0.2%`, yet equals `44.5%–46.3%` of Quire-Disjoint held-out MDL (`15.2977–15.8189 bits/tok`).
- This gap is mathematically expected from two non-pathological terms:
  1. **Cross-Entropy vs. Self-Entropy**: Held-out MDL measures $H(P_{\text{real}}, Q) = H(Q) + D_{\mathrm{KL}}(P_{\text{real}} \| Q)$ plus escape penalties on `1,229–1,519` unseen/zero-probability tokens (`CharUnigramCode`), whereas generative stego capacity is bounded by the model's own entropy $H(Q)$.
  2. **Unencoded Synchronized Routing Gates**: To guarantee 1-pass `100.000%` reversibility without latent-path ambiguity, binary structural switches (Polya reuse vs. inner draw, bigram/echo gates, lex vs. assemble, template vs. free-chain, and topic assignment) are driven by the synchronized PRNG rather than payload bits (~1.5–2.5 bits/word reserved for structural framing).

### 5.3 The Stealth vs. Error-Tolerance Boundary for 15th-Century Operation (Hypotheses H3 & H4 Confirmed)
- **What statistical testing CANNOT exclude (Statistical Identifiability Limit)**:
  - Because `A_Range_Exact` (`7.047 bits/w`) and `B_Range_Exact_l02` (`7.037 bits/w`) are statistically indistinguishable from their plain zero-meaning generators under our strongest Quire-Disjoint `GKF(5)` classifiers, **corpus statistics alone cannot mathematically prove the absence of an embedded payload**. Across `31,893` `P_body` tokens, `~7.04 bits/word` represents an information-theoretic covert capacity of **`~224.5 kbits` (`~28.1 KB`)**—enough to hold an entire compressed medieval treatise.
- **What historical/operational constraints DO exclude (15th-Century Feasibility Limit)**:
  - Achieving that statistical invisibility requires computing dynamic context-dependent probability tables over `2,186–4,470` parameters with Polya-urn frequency updates and 32-bit interval renormalization on every single word—computational operations that were not invented until the 20th century (Shannon/Huffman 1952; Rissanen/Pasco arithmetic coding 1976).
  - Even setting aside computational inventiveness, Part 3B demonstrates an **insurmountable operational failure mode**: under a **single-word scribal slip** (1 misread word or 1 skipped word halfway through a folio), `A_Range_Exact` and `B_Range_l02` lose **all subsequent payload bits** (`50.84%–50.94%` accuracy = coin flip, `272.0–278.5` corrupted bits, `0.0%–0.5%` self-synchronization). Copying a 204-folio manuscript by hand with quill and ink without single-word errors per folio is historically unrealistic.
  - Conversely, when restricted to **15th-century static paper tables** (`0` dynamic state, `6–96` entries):
    - Fixed-width static rules (`H1`, `H2a`, `H3`) handle a single-word substitution gracefully (**`98.04%–99.21%` post-error accuracy, `100.0%` self-sync, `0.6–0.7` bad bits**), **but** leave clear statistical signatures (**`ALL_cb = 78.9%–100.0%`**, `AUC = 0.904–1.000`, `S1_cb = 94.2%–100.0%`). Even the best manual scheme (`H2a_Manual_4Way_Fixed2b`, 96-entry parchment spread), which hides well on Scribe 2 (`53.3%`), is exposed on Scribe 1 (`94.6%`) and overall (`78.9%`)—and STILL collapses on a single skipped word (`49.18%` accuracy, `0.5%` self-sync) unless explicit word/line synchronization markers are added.
    - Attempting to improve manual stealth via static variable-length codes (`H2b_Manual_4Way_VarLen`, `ALL_cb = 74.3%`) sacrifices substitution self-synchronization (`100.0% -> 12.7%`, `55.75%` post-error accuracy).

### 5.4 Methodological Caveats & Open Questions
1. **Unmodeled Manual Constructions**: Part 3 tests four canonical static paper-table families (`6–96` entries, post-applied to plain folios). A hypothetical 15th-century scribe using scribe-specific homophone tables *paired* with explicit per-line reset markers could reduce omission damage (limiting loss to 1 line rather than 1 folio) and narrow the Scribe-1 gap (`94.6%`), though at the cost of maintaining multiple large scribe-specific parchment tables and still remaining well above plain-model stealth.
2. **Baseline Classifier Strictness**: Both `A_Plain` (`64.5 ± 0.5%`) and `B_Plain_l02` (`61.4 ± 0.3%`) are evaluated under the Phase v8.5a 5-fold Quire-Disjoint inner-CV harness; all stego conclusions rely on **paired same-fold, same-seed deltas** (`dALL_cb`, `dAUC`, `dBifZ`) against these matched plain baselines.
3. **Consistency with Project Governance**: No retracted hypotheses from prior phases were reused; `ZL3b-n.txt` remained untouched; every metric in Sections 1–4 matches `logs/run_v8_6_stego_frontier.log` 1-to-1.

---

## 6. Reproducibility Command

```bash
# Fast smoke verification (Fold-0, Seed-0, all 11 schemes + Poison-Canary, ~10s)
PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 scripts/analysis/analyze_v8_6_stego_frontier.py --smoke

# Full Phase v8.6 benchmark (3-seed GKF(5), frontier sweep, MDL, 204-folio error audit, 544.6s)
set -o pipefail && mkdir -p logs && \
  PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -u scripts/analysis/analyze_v8_6_stego_frontier.py | tee logs/run_v8_6_stego_frontier.log
```
