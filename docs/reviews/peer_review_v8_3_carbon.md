# Carbon Adversarial Peer-Review Audit: Phase v8.3 (Blocks B & C, Commit `b15c0a3`)

- **Audit Target**: `shin19940304/ms408-lab`, branch `feat/v8-3-controls-and-frontier`, commit `b15c0a3`
- **Audited Artifacts**:
  - Report: `voynich_v8_3_controls_and_frontier_report.md`
  - Block B: `analyze_v8_3b_frontier.py` $\leftrightarrow$ `logs/run_v8_3b_frontier.log`
  - Block C: `analyze_v8_3c_interactions.py` $\leftrightarrow$ `logs/run_v8_3c_interactions.log`
  - Block C2: `analyze_v8_3c2_interactions_3seed.py` $\leftrightarrow$ `logs/run_v8_3c2_interactions_3seed.log`
- **Independent Audit Script & Log**: `audit_v8_3_carbon_review.py` $\leftrightarrow$ `logs/run_v8_3_carbon_audit.log` (`256.2s`, exit `0`, 2 CPUs, single-thread BLAS, `SEED = 42`, `PYTHONHASHSEED = 42`)
- **Primary Corpus Integrity**: `ZL3b-n.txt` read-only pre/post SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc` (verified unchanged)
- **Overall Audit Verdict**: **PASS WITH MANDATORY REVISIONS (2 accounting/reporting errata + 1 boundary qualification on `H3` `<= 69.9%`; core empirical findings on Block B cliff and Block C `~9–10pp` structural gap are ROBUST)**.

---

## Executive Summary of Audit Findings (Measured Facts)

| Audit Target | Question Tested | Measured Result (`logs/run_v8_3_carbon_audit.log`) | Verdict |
|---|---|---|---|
| **Audit 0.1**: Block B Zero-Leakage | Does `Compact-lambda @ <=2,186` leak held-out test tokens? | Active Poison-Canary (Fold 0 overwritten with `qokedy/daiin`): **`12,550 / 12,550` (`100.000%`) bit-identical** (`maxF = 2,186`) | **PASS (Zero Leakage)** |
| **Audit 0.2**: Report-vs-Log 1-to-1 Parity | Do all report claims & numbers match execution logs? | All Block B/C metric tables match 1-to-1, **EXCEPT Report L114** misstates `v8.2r` L-BFGS `n_iter_` as `(50, 50, 50)` whereas actual log & rerun give **S2 `(14, 9, 5)` / S1 `(8, 9, 12)`**. Also `analyze_v8_3b_frontier.py` docstrings list `2500` though `BUDGET_GRID` omits it. | **MINOR ERRATA (Must Fix)** |
| **Audit 1**: Block B Accounting, Hidden Tables & Mask Ledger | Is there any hidden pruner leak, `d_slot_pe_p` omission, `valid_pm0/ms` bug, or mask undercount? | `d_slot_pe_p = 0p` (clean); `valid_pm0` drift `= 0` (`62->62` S2, `69->69` S1) and `valid_ms` drift `= -3` (S2) / `-15` (S1) (clean). **HOWEVER**, report L104's dual ledger (`~3,617` on S2) **undercounts by `867` indicators**: (a) 1-way support entries are `824` (not `796`), and (b) surviving 2/3-way support masks (`+853` S2 / `+652` S1) + `d_slot_p` (`+60` S2 / `+62` S1) were omitted. Full all-table mask-inclusive DoF @ `<=2,186` is **`4,484` (S2) / `4,527` (S1)**. | **ACCOUNTING UNDERCOUNT (Must Revise Ledger)** |
| **Audit 2**: Block B True Lower-Bound Cliff (`2,186 -> 500`) | Where does `Compact-lambda` actually collapse below `2,186`? | Original pruner hits unprunable floor at `1,454` (S2) / `1,697` (S1). Extended `Compact-lambda-Deep` (Seed-0 `GKF(5)`): **`2,186`: `60.0%` (`AUC 0.739`, `BifZ -2.80`)** $\to$ **`1,500`: `68.9%` (`+8.9pp`, `AUC 0.780`, `BifZ -1.09` n.s.)** $\to$ **`1,000`: `79.4%` (`AUC 0.840`)** $\to$ **`500`: `90.0%` (`AUC 0.921`, `BifZ +0.17`)**. | **CONFIRMED**: True generative cliff begins immediately below `2,186` (`2,186 -> 1,500`). |
| **Audit 3**: Steel-Man Block C (`AddLogLin + Top-2077`) | Was `H3` (`71.2% > 69.9%`) caused by `±4.0` clip, override bug, or softmax denominator drift? | Seed-0 `GKF(5)` @ `N = 2,077`: Ref `71.3%` (`AUC 0.818`) $\to$ `C-S1` (`±12` unclip + hard-zero + add-2way): `72.3%` (`AUC 0.795`) $\to$ **`C-S2` (Exact Row-Renorm + Hard-Zero, Shared-Lex): `69.1%` (`-2.2pp`, `AUC 0.791`, `c3 71.1%`)** $\to$ `C-S3` (`D2` Full `Compact-4k5` Aux + Row-Renorm + Hard-Zero): `71.1%` (`AUC 0.812`, `c3 69.9%`). | **PARTIAL FALSIFICATION OF `69.9%` BOUNDARY / CORE GAP CONFIRMED**: Patch handicap cost `~2.2pp` (allowing `C-S2` to touch `69.1%` on Seed 0), **yet a `~9–10pp` gap vs `Compact-lambda` (`59.3–60.0%` Seed 0) remains structurally unclosed**. |

---

## 1. Audit 0: Integrity, Active Zero-Leakage, and Report-vs-Log Discrepancies

### 1.1 Measured Facts
1. **Read-Only Source**: `ZL3b-n.txt` pre-run and post-run SHA-256 verified identical (`bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`).
2. **Block B Active Poison-Canary (Missing from `analyze_v8_3b_frontier.py`)**:
   - `analyze_v8_3b_frontier.py` did not include a held-out poison-canary test. In `audit_v8_3_carbon_review.py` `[AUDIT 0.1]`, overwriting every Fold-0 held-out test line with alternating `qokedy/daiin` produced **`12,550 / 12,550` (`100.000%`) bit-identical tokens** under `Compact-lambda @ <= 2,186` (`maxF = 2,186`). Zero test leakage is confirmed.
3. **Report-vs-Log Discrepancy #1 (Mandatory Correction — Report Line 114)**:
   - `voynich_v8_3_controls_and_frontier_report.md` L114 states: *"Under `v8.2r` settings (`max_iter=50, tol=1e-2`), L-BFGS hits the iteration cap `(50, 50, 50)`"*.
   - Actual `logs/run_v8_3c_interactions.log` L17 and independent rerun `[AUDIT 0.2]` measure:
     - **Scribe 2**: `n_iter_ = (14, 9, 5)`
     - **Scribe 1**: `n_iter_ = (8, 9, 12)`
   - L-BFGS stopped early due to loose tolerance `tol = 1e-2`, **not** at the `50`-iteration cap. While this does not invalidate the convergence conclusion (`max_iter=300, tol=1e-4` still only shifts Seed-0 `combined` from `79.9%` to `78.9%`), line 114 violates 1-to-1 log fidelity and must be corrected.
4. **Code Documentation Discrepancy #2 (Minor)**:
   - `analyze_v8_3b_frontier.py` docstrings/comments (L10, L371, L410) state `6` budgets `(4493, 4000, 3500, 3000, 2500, 2186)`, whereas `BUDGET_GRID` (L55) executes `5` budgets `(4493, 4000, 3500, 3000, 2186)`. The report accurately reflects the `5` executed budgets.
5. **All Other Reported Metrics**: Every 3-seed and Seed-0 table entry across Blocks B, C, and C2 in `voynich_v8_3_controls_and_frontier_report.md` matches `logs/run_v8_3b_frontier.log`, `logs/run_v8_3c_interactions.log`, and `logs/run_v8_3c2_interactions_3seed.log` to the displayed decimal place.

---

## 2. Audit 1: Block B (`Compact-lambda @ <= 2,186`) Anatomy & Zero-Mask Undercount

### 2.1 Measured Facts (`logs/run_v8_3_carbon_audit.log`, `[AUDIT 1]`)

1. **Unprunable Fixed Floor & `d_slot_pe_p` Check**:
   - In `analyze_v8_3b_frontier.py`, `d_slot_pe_p` is omitted from the prunable candidate list. Direct inspection confirms `d_slot_pe_p` has **`0` parameters** in `compact_4k5` mode on both S2 and S1 (no hidden 2-way leak).
   - The unprunable fixed floor (`lex_tables` + `d_m0_p` + `d_m1` + `d_s_m1` + `d_slot_p` + `g_p/g_m/g_s` + `p_use_lex (9)` + `wave_sigmas (14)` + `rhos (2)`) totals:
     - **Scribe 2 (Lang B)**: **`1,454` `ALL_INCLUSIVE`** (`1,429` tabular: `lex_tables = 557`, `d_m0_p = 106`, `d_m1 = 354`, `d_s_m1 = 292`, `d_slot_p = 51`, `g_p/m/s = 6/31/32`).
     - **Scribe 1 (Lang A)**: **`1,697` `ALL_INCLUSIVE`** (`1,672` tabular: `lex_tables = 636`, `d_m0_p = 119`, `d_m1 = 420`, `d_s_m1 = 374`, `d_slot_p = 53`, `g_p/m/s = 6/31/33`).
   - At `B = 2,186`, surviving prunable 2/3-way & ratio tables total **`730p` on S2** (`ALL_INCL = 2,184`) and **`489p` on S1** (`ALL_INCL = 2,186`), with `fast_bi_w = 0p` on both strata.
2. **`valid_pm0` / `valid_ms` Recomputation Audit (`4,493 -> 2,186`)**:
   - Because `d_m0_p` and `d_s_m1` are never pruned, recomputing `valid_pm0` and `valid_ms` (`analyze_v8_3b_frontier.py` L257–275) produces zero drift on `valid_pm0` (**S2: `62 -> 62`**, **S1: `69 -> 69`**) and negligible shrinkage on `valid_ms` (**S2: `268 -> 265` (`-3`)**, **S1: `334 -> 319` (`-15`)**). No anomaly or unintended coupling exists.
3. **Full Zero-Mask Binary Indicator Accounting (Exposing Report L104 Undercount)**:

| Parameter Component (`Compact-lambda @ <= 2,186`) | Scribe 2 (Lang B) | Scribe 1 (Lang A) | Report L104 Claim (S2) | Audit Finding |
|---|---:|---:|---:|---|
| Non-Zero Continuous Simplex (`ALL_INCLUSIVE`) | `2,184` | `2,186` | `2,184` | Exact match |
| 6-Slot `lex_tables` Support Indicators (`non-zero` / `zero vs 6x200`) | `563` (zero: `637`) | `642` (zero: `558`) | `+637` | `637` = zero count vs `6x200`; `563` = non-zero count |
| 1-Way Support Masks (`d_m0_p + d_m1 + d_s_m1`) | **`824`** (`113+387+324`) | **`985`** (`126+453+406`) | `+796` | **Undercounted by `28`** (`796` was copied from `AddLogLin`) |
| **Surviving 2/3-Way Table Support Masks** (`d_tmpl_p, d_m3, d_m2, d_s_pml, d_s_pm, d_s_tmpl_p, d_s_tmpl`) | **`+853`** (`167+128+149+85+177+69+78`) | **`+652`** (`181+94+90+79+92+77+39`) | **OMITTED (`0`)** | **Major Omission (`+853` on S2)** |
| `d_slot_p` Support Masks | `+60` | `+62` | **OMITTED (`0`)** | Minor omission |
| **Full All-Table Mask-Inclusive DoF** (Simplex + Non-Zero Support Masks) | **`4,484`** | **`4,527`** | `~3,617` | **Report undercounts by `867` on S2** |

### 2.2 Interpretation
- The report's dual ledger (`~3,617` on S2) was computed offline by adding `+637` and `AddLogLin`'s `+796` to `2,184`, omitting the **`+853` support indicators inside the surviving 2/3-way conditional tables** (`d_tmpl_p`, `d_s_pm`, `d_m2`, `d_m3`, `d_s_pml`, `d_s_tmpl_p`, `d_s_tmpl`).
- Under strict support-mask accounting (charging 1 binary indicator per non-zero entry across *all* sparse tables, identical to `v8.2r` Audit 2), `Compact-lambda @ <= 2,186` actually carries **`4,484` mask-inclusive DoF on S2 (`4,527` on S1)** — effectively `~4.5k` total continuous + structural-mask parameters. This explains both why `Compact-lambda @ <= 2,186` still achieves `62.7 ± 1.9%` AND reinforces the report's own caveat that true MDL / bitstream codelength is required before making information-theoretic claims.

---

## 3. Audit 2: Block B True Lower-Bound Cliff Test (`2,186 -> 1,500 -> 1,000 -> 500`)

### 3.1 Measured Facts (`logs/run_v8_3_carbon_audit.log`, `[AUDIT 2]`, Seed-0 `GKF(5)`)

Using `Compact-lambda-Deep` (extending `analyze_v8_3b_frontier.py` to prune lowest-probability 6-slot lexicon entries and lowest-KL 1-way rows once all 2/3-way and ratio candidates are exhausted, enforcing strict `ALL_INCLUSIVE <= B` across all strata and folds):

| Budget Tier (`Compact-lambda-Deep`) | `S2 / S1 / maxF` All-Incl | Types (Hapax%) | `word` | `bi` | `char3` | `ps` | `combined` (Seed-0) | `AUC` | `BifZ (p)` | Step $\Delta_{\text{comb}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`<= 2,186`** (Anchor) | `2,184 / 2,186 / 2,186` | `5,438 (66.9%)` | `55.6%` | `64.5%` | `63.2%` | `65.9%` | **`60.0%`** | `0.739` | `-2.80 (0.0020)` | — |
| **`<= 1,500`** (2/3-way exhausted) | `1,455 / 1,500 / 1,500` | `5,780 (72.0%)` | `60.8%` | `63.5%` | `65.0%` | `66.2%` | **`68.9%`** | `0.780` | `-1.09 (0.1389)` | **`+8.9pp` (CLIFF)** |
| **`<= 1,000`** (Lex + 1-way cut) | `1,000 / 977 / 1,000` | `6,276 (74.4%)` | `76.0%` | `77.5%` | `74.3%` | `74.8%` | **`79.4%`** | `0.840` | `-1.24 (0.1089)` | **`+10.5pp`** |
| **`<= 500`** (Severe 1-way cut) | `488 / 480 / 500` | `6,511 (74.5%)` | `90.2%` | `87.0%` | `89.0%` | `86.8%` | **`90.0%`** | `0.921` | `+0.17 (0.5612)` | **`+10.6pp`** |

### 3.2 Interpretation
- The apparent "flatness" of `Compact-lambda` from `4,493` down to `2,186` (`61.1% -> 62.7%` 3-seed; `59.3% -> 60.0%` Seed-0) ends **immediately below `2,186`**.
- Stripping the final `~730` high-LLR 2/3-way parameters (`2,186 -> 1,500`) triggers an immediate **`+8.9pp` cliff** (`60.0% -> 68.9%`), breaches the `<= 65.5%` band, spikes hapax rate (`66.9% -> 72.0%`), and destroys bifolio-correlation significance (`BifZ = -2.80, p = 0.002 -> -1.09, p = 0.139`).
- Cutting into the 6-slot lexicons and 1-way base (`1,500 -> 1,000 -> 500`) causes monotonic collapse (`79.4% -> 90.0%`, `AUC = 0.921`). Thus **`~2,186` non-zero simplex parameters is genuinely the empirical knee/cliff edge** of the `Compact-lambda` family.

---

## 4. Audit 3: Steel-Man Block C Falsification (`AddLogLin + Top-2077`)

### 4.1 Identified Design Handicaps in `analyze_v8_3c_interactions.py`
Static code audit of `analyze_v8_3c_interactions.py` (L1005–1090) and `analyze_v8_3c2_interactions_3seed.py` (L545–626) identified four potential handicaps against `AddLogLin + Top-2077`:
1. **`gamma` clipped to `±4.0`**: Even forbidden (`obs = 0`) cells retain `exp(-4) = 0.0183 > 0` probability mass.
2. **Destructive 2-way overwrite**: Applying `z_s[si] = z0_s[si] + gm` sequentially across `(S2_sl9, S2_m1, S2_tm, ...)` overwrites orthogonal 2-way slot effects (`S2_sl9`) whenever a core-final effect (`S2_m1`) hits the same suffix.
3. **Softmax denominator distortion**: Shifting individual logits `z0[i] + gamma` without jointly renormalizing the unpatched cells distorts the relative mass of all unpatched outcomes in that row.
4. **Untested `D2 + Top-2077` combination**: `analyze_v8_3c2_interactions_3seed.py` tested `D2` (`Compact-4k5` Aux + `AddLogLin` Heads) only at `N = 0` and `N = 500`, omitting `N = 2,077`.

### 4.2 Measured Facts (`logs/run_v8_3_carbon_audit.log`, `[AUDIT 3]`, Seed-0 `GKF(5)`)

| Configuration (`AddLogLin + Top-2077`, Seed-0 `GKF(5)`) | `maxF` All-Incl | Types (Hapax%) | `word` | `bi` | `char3` | `ps` | `combined` | `AUC` | `BifZ (p)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ref (`v8.3c`): `obs>=1`, `±4.0` clip, override, Shared-Lex | `4,994` | `6,399 (69.7%)` | `60.5%` | `60.5%` | `73.3%` | `71.1%` | `71.3%` | `0.818` | `-2.19 (0.0125)` |
| Ref (`v8.3c2` D1): `obs>=0`, `±4.0` clip, override, Shared-Lex | `4,994` | `6,323 (69.9%)` | `58.8%` | `64.0%` | `71.6%` | `71.8%` | `73.3%` | `0.793` | `-2.11 (0.0160)` |
| **`C-S1`**: Unclip `±12` + Hard-Zero (`P=0`) + Add-2Way, Shared-Lex | `4,994` | `6,399 (69.8%)` | `61.3%` | `67.4%` | `71.6%` | `70.8%` | `72.3%` | `0.795` | `-2.63 (0.0065)` |
| **`C-S2`**: **Exact Row-Renorm + Hard-Zero, Shared-Lex** | `4,994` | `6,475 (70.5%)` | **`58.8%`** | `65.0%` | `71.1%` | `71.1%` | **`69.1%`** | **`0.791`** | `-2.24 (0.0105)` |
| **`C-S3`**: Full `Compact-4k5` Aux (`D2`) + Row-Renorm + Hard-Zero | `5,815` | `6,667 (70.1%)` | `60.0%` | `68.6%` | **`69.9%`** | **`67.6%`** | `71.1%` | `0.812` | `-2.25 (0.0155)` |
| **Target Anchor**: `Compact-lambda @ <= 2,186` (Seed-0) | `2,186` | `5,438 (66.9%)` | `55.6%` | `64.5%` | **`63.2%`** | **`65.9%`** | **`60.0%`** | **`0.739`** | `-2.80 (0.0020)` |

### 4.3 Interpretation (Nuanced Verdict on `H3`)
1. **The `<= 69.9%` Binary Gate Was Sensitive to Patch-Implementation Handicap**:
   - Unclipping `gamma` + hard zeros alone (`C-S1`: `72.3%`) does **not** reach the 60s.
   - However, fixing softmax denominator distortion via **Exact Row-Preserving Renormalization + Hard Zeros (`C-S2`)** drops Seed-0 `combined` by **`-2.2pp`** (`71.3% -> 69.1%`, `AUC 0.818 -> 0.791`) under the exact same `Top-2077` budget and shared lexicon.
   - Therefore, the report's strict claim that `AddLogLin + Top-2077` cannot touch `<= 69.9%` must be **qualified**: the original softmax-patch implementation imposed a `~2.2pp` handicap that kept it just above `69.9%`.
2. **The `~9–10pp` Structural Gap vs. `Compact-lambda` Is 100% Real**:
   - Even under the strongest Steel-Man upgrades (`C-S2`: `69.1%`, `AUC 0.791`, `char3 71.1%`; `C-S3` with full `Compact-4k5` aux: `71.1%`, `AUC 0.812`, `char3 69.9%`), `AddLogLin + Top-2077` still trails `Compact-lambda @ <= 2,186` (`60.0%` Seed-0, `AUC 0.739`, `char3 63.2%`) by **`+9.1pp` to `+11.1pp`** (and trails the `<= 65.5%` target band by `+3.6pp` to `+5.6pp`), while generating `+1,037` to `+1,229` excess word types (`6,475–6,667` vs `5,438`).
   - Thus, the **core structural conclusion of Block C stands**: an 8-cluster additive backbone plus sparse cell patches cannot reproduce Voynich's `~60–63%` generative closure; row-complete, support-exact multi-way conditional tables remain structurally necessary.

---

## 5. Required Revisions Before Merging `feat/v8-3-controls-and-frontier`

1. **Fix Report L114 (`n_iter_` erratum)**: Replace *"L-BFGS hits the iteration cap `(50, 50, 50)`"* with *"L-BFGS terminates early at `tol = 1e-2` in `(14, 9, 5)` iterations on S2 and `(8, 9, 12)` on S1"*.
2. **Update Block B Dual Parameter Ledger (Report L89, L104–105)**: Replace `~3,617` on S2 with the audited full-table mask-inclusive count (**`4,484` on S2 / `4,527` on S1**), explicitly listing `2,184` continuous simplex + `563` 6-slot lexicon support + `824` 1-way support + `853` surviving 2/3-way support + `60` `d_slot_p` support indicators.
3. **Add Audit 2 Cliff Result & Audit 3 `H3` Qualification**:
   - Note that extending `Compact-lambda` below `2,186` triggers an immediate cliff at `2,186 -> 1,500` (`60.0% -> 68.9%`, `BifZ` loses significance) and full collapse by `500` (`90.0%`).
   - Qualify the `H3` (`<= 69.9%`) verdict by noting that exact row-preserving renormalization + hard zeros (`C-S2`) recovers `-2.2pp` to `69.1%` on Seed 0, while leaving the `~9–10pp` structural gap vs `Compact-lambda` (`60.0%`, `<= 65.5%` band) fully intact.
4. **Sync `analyze_v8_3b_frontier.py` docstrings**: Remove stale mentions of `2500` from L10, L371, and L410 to match `BUDGET_GRID`.
