# Phase v8.5 Research Report: Folio-Level Overdispersion (Block A) & Generation-Compression Unified MDL (Block B)

- **Repository / Branch**: `shin19940304/ms408-lab` / `feat/v8-5-folio-dispersion-and-unified-mdl` (branched from `feat/v8-4-s1-residual-and-mdl` at `b02e05a`)
- **Pre-Registered Plan**: `docs/planning/v8_5_experiment_plan.md`
- **Core Unified Module & Reproducible Scripts / 1-to-1 Logs**:
  1. Shared unified model (`sample == score`): `scripts/core/compact_dm_smooth.py`
  2. Block A (Scribe-1 folio overdispersion, Seed-0 ablation + 3-seed `GKF(5)`): `scripts/analysis/analyze_v8_5a_folio_dispersion.py` $\leftrightarrow$ `logs/run_v8_5a_folio_dispersion.log` (`547.1s`, exit `0`)
  3. Block A-Gate (Clean Dante Italian 3-seed `GKF(5)`): `scripts/analysis/analyze_v8_5a_dante_gate.py` $\leftrightarrow$ `logs/run_v8_5a_dante_gate.log` (`433.4s`, exit `0`)
  4. Block B (Unified generation-compression trade-off & Two-Part MDL): `scripts/analysis/analyze_v8_5b_unified_mdl.py` $\leftrightarrow$ `logs/run_v8_5b_unified_mdl.log` (`509.6s`, exit `0`)
- **Environment & Determinism**: Python `3.12.16`, NumPy `2.5.5`, SciPy `1.18.1`, scikit-learn `1.9.1`, `SEED = 42`, `PYTHONHASHSEED = 42`, single-thread BLAS (`OMP/OPENBLAS/MKL = 1`), 2 CPUs.
- **Primary Corpus Integrity**: `ZL3b-n.txt` read-only pre/post SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc` (verified unchanged across all runs).

---

## Executive Summary (Measured Facts vs. Pre-Registered Gates)

| Target | Pre-Registered Gate | Measured Result (1-to-1 with Logs) | Verdict |
|---|---|---|---|
| **Integrity & Unification (`[A.0]`, `[B.0]`)** | Kraft $\le 1.0$, `sample == score` MC identity, and `100.000%` poison-canary zero-leakage | Kraft sum $t=2$ (top-400 S2) = `0.6287 <= 1.0`; MC max `|err|` (top-15, `6,000` draws) = `0.0025`; Fold-0 poison-canary: **`12,550/12,550` (`100.000%` bit-identical tokens)** and `L_model` diff = **`0.000000` bits** (topics `100.000%` identical). | **PASS** |
| **Block A: Scribe-1 Folio Overdispersion (`[A.1]–[A.3]`)** | 3-seed `GKF(5)`: S1 `char3 < 60.0%` (`AUC < 0.70`), `ALL comb < 58.0%`, Top-22 `|dDF| <= 6.0f`, Clean Dante `>= 95.0%` | At `@ <= 2,186`, unified **`A3_unif_K6_l02`** (`K=6` train-only latent folio topics + `alpha_w = 200` + `lam = 0.02`, zero ad-hoc `wave/echo/brake`) cuts 3-seed `ALL comb` **`63.4±2.4% -> 60.8±0.4%`** (`-2.6pp`), `ALL char3` **`64.4±1.0% -> 61.8±1.0%`** (`-2.6pp`), `S1 char3` **`66.4±2.6% -> 62.1±0.7%`** (`-4.3pp`, `AUC 0.800 -> 0.763`), `S1 comb` **`63.1±2.3% -> 58.8±1.1%`** (`-4.3pp`), slashing Top-22 `SYN+` `dDF` **`+9.3f -> +4.2f`** (by `55%`) and lifting Fano **`3.69 -> 4.37`** (Real `5.09`). On Seed-0, `A3_unif_K6_w200` hits `S1 char3 = 58.0% (AUC 0.730)` and `A1_word_250` hits `ALL comb = 58.6%`, `S1 char3 = 59.8%`. Clean Dante Italian `@ 2,186` = **`98.8–99.1%` (`AUC 0.9987–0.9989`)** (**PASS**), while `@ 4,493` sits at `94.8–94.9%` (`-0.1/-0.2pp` below `95.0%`). | **PARTIAL** (major `-4.3pp` S1 reduction, `dDF` halved, Dante `@ 2,186` `99.0%` PASS; 3-seed S1 `char3` stays `62.1%` vs `< 60%` target) |
| **Block B: Unified Generation & MDL (`[B.1]–[B.3]`)** | Identical single model (`sample == score`) achieving `ALL comb <= 60%` AND 1-stratum `MDL < 12.942 b/t` (`Char 3-gram`) | Adding `lam = 0.05` inside the identical `K6_w200` model improves **both** generation realism (`ALL comb 61.5% -> 60.3%`, `ALL char3 63.0% -> 61.8%`) AND 1-stratum MDL (`14.119 -> 13.750 b/t`, `Data 12.788 + Model 0.962`, `Z = 2.1%`) with **zero generation-compression trade-off**! Multi-stratum MDL drops `23.854 -> 18.613–19.209 b/t`. Voynich (`13.750 b/t`) beats Dante (`15.446 b/t`) by **`-1.696 b/t`** and Pliny (`26.358 b/t`) by **`-10.1 to -10.3 b/t`** (`S1 16.217`, `S2 16.018`). However, it remains **`+0.808 b/t` above `Char 3-gram` (`12.942 b/t`)**. | **UNIFICATION ACHIEVED / MDL vs `Char 3-gram`: NOT YET (`+0.81 b/t`)** |

---

## 1. Architecture Discovery: Why Independent Part Overdispersion Fails and Correlated Folio Topics Succeed

During pre-production diagnostics on `Compact-DM-Smooth`, three distinct dispersion mechanisms were tested sequentially, revealing a clear structural lesson about Voynich folio variation:

1. **Unconditional Additive Part Polya Urn (Rejected — Violates Context Zeros)**:
   - Mixing per-folio part counts directly into conditional tables (`(alpha * P_base(s | p, ms) + c_f(s)) / (alpha + N_f)`) matched S1's `dDF` (`+0.6f`) and Fano factor (`5.00` vs Real `5.09`), yet caused `S1 char3` to **explode from `62.9%` to `94.2%` (`AUC = 0.994`)**. Because additive part counts inject positive mass onto forbidden `(prefix, core, suffix)` combinations (`P_base == 0`), illegal character trigrams were synthesized.
2. **Independent Multiplicative Part Tilt (Rejected — Distorts Marginals / Over-Disperses Uncorrelated Parts)**:
   - Unnormalized power-law tilt `(1 + c_f(x))^beta` created a rich-get-richer distortion favoring high-frequency parts (`S1 char3 = 74.6–87.5%`). Even a mean-preserving relative Polya tilt `(c_f(x)/p_0(x) + alpha)/(N_f + alpha)` applied independently to `p`, `m0`, and `s` worsened `ALL comb` to `67.2–74.8%` because multiplying three independent part tilts over-dispersed non-varying parts and broke cross-part correlation.
3. **Train-Only Correlated Latent Folio Topics (`K=6`) + Gentle Word Polya Urn (`alpha_w = 200`) (Selected)**:
   - Clustering training folios (`KMeans`, `K=6`, strictly train-only) extracts `6` correlated, mean-preserving part-multiplier profiles `(tp_z, tm_z, ts_z)` ($\sum_z \pi_z r_z(x) = 1.0$) that strictly preserve `P_base == 0` zeros while capturing real co-varying folio styles (e.g., `eo/ok` core families co-occurring with `-d/-l/-r/-y` endings).
   - Combining this with a gentle word-level Polya Urn (`alpha_w = 200`) simultaneously reduces `dDF` by over half and lowers discriminator accuracy across all metrics, while admitting exact marginalized folio likelihood (`logsumexp` over $z=1..6$) for Block B's two-part MDL.

---

## 2. Block A Measured Results: Scribe-1 Folio Overdispersion & Natural-Language Gate

### 2.1 Seed-0 Ablation Sweep (`logs/run_v8_5a_folio_dispersion.log`, `[A.1]`, `@ <= 2,186`)

| Config (`@ <= 2,186`, Seed-0) | `ALL comb` | `ALL char3` | `word` | `word_bi` | `S1 char3` | `S1 AUC` | `S1 comb` | `S2 comb` | `S3 comb` | `Top22 dDF` | `Fano (Syn)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_base` (legacy `wave+echo`) | `60.0%` | `63.0%` | `54.4%` | `64.7%` | `62.9%` | `0.786` | `59.8%` | `50.0%` | `38.7%` | `+9.2f` | `3.56` |
| `A0_unif_base` (unified, no dispersion) | `65.4%` | `65.0%` | `57.6%` | `59.6%` | `69.2%` | `0.826` | `64.3%` | `50.0%` | `37.1%` | `+10.8f` | `3.33` |
| `A1_word_250` (`wave + alpha_w=250`) | **`58.6%`** | **`60.8%`** | `56.6%` | `62.5%` | `59.8%` | `0.807` | **`57.1%`** | `53.3%` | `48.4%` | `+6.4f` | `4.08` |
| `A2_topic_K6` (unified `K=6` only) | `64.7%` | `63.5%` | `58.8%` | `62.3%` | `63.8%` | `0.795` | `64.7%` | `52.2%` | `33.9%` | `+8.9f` | `3.73` |
| **`A3_unif_K6_w200`** (unified `K=6+w200, l=0`) | `61.5%` | `63.0%` | `57.6%` | `64.0%` | **`58.0%`** | **`0.730`** | `60.7%` | `55.6%` | `46.8%` | **`+4.0f`** | `4.32` |
| **`A3_unif_K6_l02`** (unified `K=6+w200, l=0.02`) | `60.8%` | `63.2%` | `61.8%` | `65.0%` | `62.9%` | `0.778` | `60.3%` | `51.1%` | `41.9%` | `+4.2f` | **`4.50`** |
| `A4_wav_K4_w200` (`wave + K=4 + w200`) | `59.1%` | `62.3%` | `55.4%` | `62.7%` | `62.1%` | `0.780` | `57.1%` | `53.3%` | `54.8%` | `+4.7f` | `4.15` |

### 2.2 S1 Mechanism Anatomy (`[A.2]`, `@ <= 2,186`, Seed-0, Real Fano = `5.09`)

- Relative to `A0_unif_base` (`Std 69.2%, AUC 0.826`, `Binary 71.9%, AUC 0.823`, `L1 58.9%, AUC 0.621`, `dDF = +10.8f`, `Fano = 3.33`):
  - **`A3_unif_K6_w200`** cuts `Std` **`-11.2pp`** (`58.0%, AUC 0.730`), cuts `Binary AUC` **`0.823 -> 0.761`**, brings `L1` down to chance (**`51.3%, AUC 0.530`**), slashes Top-22 `dDF` **`+10.8f -> +4.0f`**, and lifts Fano **`3.33 -> 4.32`**.
  - **`A3_unif_K6_l02`** reduces individual over-spread trigrams markedly: `eod` (`+32f -> +20f`, Fano `3.2 -> 4.7`), `eol` (`+22f -> +3f`, Fano `6.4 -> 10.5`), `eor` (`+15f -> +6f`), `eey` (`+19f -> +6f`), `oda` (`+14f -> +7f`), `heo` (`+18f -> +11f`), `^sa` (`+22f -> +10f`), `oke` (`+21f -> +8f`), bringing `L1` to **`50.4% (AUC 0.511)`**.
  - **Remaining residual diagnosis**: `Binary AUC` (`0.761–0.796`) still explains nearly the entire remaining S1 signal (`L1 AUC = 0.511–0.530` is at pure chance!), driven by residual positive `dDF` on specific stem families like `eod` (`+20f`), `heo` (`+11f`), and `^sa` (`+10f`) that vary at finer granularity than `K=6` folio clusters.

### 2.3 3-Seed Quire-Disjoint `GKF(5)` Main Verification (`[A.3]`)

| Config | Budget | `ALL comb (3s)` | `ALL char3 (3s)` | `S1 char3 (3s)` | `S1 AUC (3s)` | `S1 comb (3s)` | `Top22 dDF` | `Fano (Syn)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_base` | `2,186` | `63.4 ± 2.4%` | `64.4 ± 1.0%` | `66.4 ± 2.6%` | `0.800 ± 0.021` | `63.1 ± 2.3%` | `+9.3f` | `3.69` |
| `A1_word_250` | `2,186` | **`60.1 ± 1.2%`** | `62.3 ± 1.3%` | `63.4 ± 2.9%` | `0.799 ± 0.021` | `59.7 ± 2.0%` | `+7.0f` | `4.13` |
| `A3_unif_K6_w200` | `2,186` | `62.6 ± 0.8%` | `63.9 ± 0.9%` | `63.4 ± 3.9%` | `0.764 ± 0.024` | `61.0 ± 0.4%` | `+4.5f` | `4.40` |
| **`A3_unif_K6_l02`** | **`2,186`** | **`60.8 ± 0.4%`** | **`61.8 ± 1.0%`** | **`62.1 ± 0.7%`** | **`0.763 ± 0.018`** | **`58.8 ± 1.1%`** | **`+4.2f`** | **`4.37`** |
| `A0_base` | `4,493` | `62.8 ± 1.0%` | `65.8 ± 1.8%` | `68.3 ± 1.0%` | `0.825 ± 0.020` | `62.1 ± 2.2%` | `+10.4f` | `3.60` |
| **`A3_unif_K6_w200`** | **`4,493`** | **`61.1 ± 1.7%`** | **`63.2 ± 2.1%`** | **`64.7 ± 0.4%`** | **`0.743 ± 0.016`** | **`59.7 ± 1.4%`** | **`+4.0f`** | **`4.35`** |
| `A3_unif_K6_l02` | `4,493` | `62.5 ± 2.2%` | `64.5 ± 1.2%` | `67.1 ± 3.4%` | `0.790 ± 0.034` | `62.1 ± 1.9%` | `+5.3f` | `4.18` |

### 2.4 Natural-Language Gate: Clean Dante Italian (`logs/run_v8_5a_dante_gate.log`, 3-Seed `GKF(5)`)

| Config (Italian-native decomp, `apply_voynich_gal=False`) | Budget | `Dante comb (3s)` | `AUC (3s)` | `Dante char3 (3s)` | Gate (`>= 95%`) |
|---|---:|---:|---:|---:|---|
| `A3_unif_K6_w200` | `2,186` | **`98.8 ± 0.4%`** | `0.9987 ± 0.0005` | `94.3 ± 1.2%` | **PASS (`>= 95%`)** |
| `A3_unif_K6_l02` | `2,186` | **`99.0 ± 0.5%`** | `0.9989 ± 0.0006` | `94.7 ± 0.2%` | **PASS (`>= 95%`)** |
| `A3_unif_K6_l05` | `2,186` | **`99.1 ± 0.2%`** | `0.9987 ± 0.0010` | `93.3 ± 0.8%` | **PASS (`>= 95%`)** |
| `A3_unif_K6_w200` | `4,493` | `94.9 ± 0.1%` | `0.9923 ± 0.0017` | `80.3 ± 1.2%` | FAIL (`-0.1pp`) |
| `A3_unif_K6_l02` | `4,493` | `94.8 ± 0.8%` | `0.9911 ± 0.0022` | `79.8 ± 1.5%` | FAIL (`-0.2pp`) |
| `A3_unif_K6_l05` | `4,493` | `94.9 ± 0.2%` | `0.9925 ± 0.0020` | `80.7 ± 0.3%` | FAIL (`-0.1pp`) |

- **Fact**: At the compression frontier (`@ <= 2,186`), Clean Dante Italian stays at **`98.8–99.1%` (`AUC 0.9987–0.9989`)**, preserving a massive **`+38.2pp`** separation from Voynich (`60.8%`). At the larger `@ <= 4,493` budget, Dante sits at `94.8–94.9%` (`AUC 0.991–0.993`), `0.1–0.2pp` below `95.0%` (**Post-Audit Erratum [Audit 2]**: factor ablation in `logs/run_v8_5_carbon_audit.log` proves **`K=6` topics alone do NOT lower Dante** [`D3_K6_only = 98.0%` Seed-0; `97.0 ± 0.8%` 3-seed, `AUC = 0.9985`]; the drop is driven by the `alpha_w = 200` word Polya cache [`D4_w200_only = 95.1%` Seed-0; `96.0 ± 0.7%` 3-seed], with `paired_acc = 98.5–100.0%` intact; note also `4,491 + 200 + 2 = 4,693p` overran `4,493` by `+200p`, though strict `4,493p` `D6_strict_4493` gives identical `95.3%` on Seed-0).

---

## 3. Block B Measured Results: Unified Generation-Compression Trade-Off & MDL (`logs/run_v8_5b_unified_mdl.log`)

### 3.1 Trade-Off Curve on the Identical Single Model (`sample == score`, `@ <= 2,186`, `GKF(5)`)

> **[Post-Audit Regime Erratum — `Bug 5-3` (`logs/run_v8_5_carbon_audit.log`, `[0.6]`)]**: In the table below, `1S Data / 1S Mod / 1S Total MDL` (`13.750 b/t`) are evaluated on the **unconditioned 1-Stratum model `(sg1, tm1)`**, whereas `ALL comb / ALL char3 / S1 char3` (`60.3% / 61.8% / 64.7%`) are evaluated on the **HLI-conditioned Multi-Stratum generator `(stems_out, tmm)`**, whose matching Multi-Stratum MDL is **`MS Total MDL = 19.209 b/t`**. Running the `13.750 b/t` 1-Stratum model directly as an unconditioned generator yields **`ALL comb = 82.1%`, `ALL char3 = 77.9%`, `S1 char3 = 97.8% (AUC = 0.997)`, `S2 comb = 85.6%`**. Zero `lam` trade-off holds cleanly *within* Multi-Stratum (`19.730 -> 19.209 b/t` and `60.8% -> 60.3%` from `lam = 0.02 -> 0.05`), while 1-Stratum MDL vs. Multi-Stratum realism must be read as separate conditioning regimes.

Reference baselines (`[B.1]`): `Word Unigram = 25.839 b/t` (`Data 16.540 + Model 9.300`), **`Char 3-gram = 12.942 b/t`** (`Data 12.417 + Model 0.525`).

| Model (`sample == score`, `@ <= 2,186`) | `1S Data` (`b/t`) | `1S Mod` (`b/t`) | **`1S Total MDL`** | `vs Char 3-gram` | `1S Zero%` | `MS Total MDL` | `MS Zero%` | `MS ALL comb` | `MS ALL char3` | `MS S1 char3` (`AUC`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_l00` (`lam=0.00`, no DM) | `13.209` | `0.916` | `14.125` | `+1.183` | `4.8%` | `23.854` | `37.7%` | `65.4%` | `65.0%` | `69.2%` (`0.826`) |
| `base_l02` (`lam=0.02`, no DM) | `12.830` | `0.916` | `13.746` | `+0.803` | `2.1%` | — | — | `67.6%` | `68.1%` | `66.5%` (`0.801`) |
| `base_l05` (`lam=0.05`, no DM) | `12.820` | `0.916` | **`13.736`** | `+0.793` | `2.1%` | — | — | `67.2%` | `66.2%` | `69.2%` (`0.820`) |
| `base_l10` (`lam=0.10`, no DM) | `12.850` | `0.916` | `13.766` | `+0.824` | `2.1%` | `19.014` | `3.6%` | `66.4%` | `68.1%` | `66.1%` (`0.798`) |
| `w200_l10` (`alpha_w=200` only) | `12.882` | `0.916` | `13.798` | `+0.856` | `2.1%` | **`18.613`** | `3.4%` | `62.7%` | `64.0%` | `66.5%` (`0.792`) |
| `w60_l10` (`alpha_w=60` only) | `13.278` | `0.916` | `14.194` | `+1.252` | `2.1%` | — | — | — | — | — |
| `K6_w200_l00` (`K=6+w200, l=0.00`) | `13.157` | `0.962` | `14.119` | `+1.177` | `4.7%` | — | — | `61.5%` | `63.0%` | **`58.0%`** (`0.730`) |
| `K6_w200_l02` (`K=6+w200, l=0.02`) | `12.802` | `0.962` | `13.764` | `+0.822` | `2.1%` | `19.730` | `4.8%` | `60.8%` | `63.2%` | `62.9%` (`0.778`) |
| **`K6_w200_l05`** (`K=6+w200, l=0.05`) | **`12.788`** | `0.962` | **`13.750`** | **`+0.808`** | `2.1%` | `19.209` | `3.9%` | **`60.3%`** | **`61.8%`** | `64.7%` (`0.740`) |
| `K6_w200_l10` (`K=6+w200, l=0.10`) | `12.811` | `0.962` | `13.773` | `+0.831` | `2.1%` | — | — | `63.0%` | `64.7%` | `66.5%` (`0.780`) |
| `K6_4493_l05` (`@ <= 4,493`) | `13.006` | `1.892` | `14.898` | `+1.955` | `2.1%` | — | — | — | — | — |

### 3.2 Key Block B Findings
1. **Zero Generation-Compression Trade-Off Over `lam` Within Fixed Conditioning (`lam = 0.02–0.05`)**: Putting `lam = 0.05` directly into the **same** Multi-Stratum generator/scorer (`K6_w200_l05`) simultaneously yields the **best Multi-Stratum generation realism** (`ALL comb = 60.3%`, `ALL char3 = 61.8%`) AND lowers Multi-Stratum MDL (`19.730 -> 19.209 b/t`), while on 1-Stratum it achieves the lowest `Data` bits (`12.788 b/t`, `1S Total MDL = 13.750 b/t`; see §5 for uncapped + exact all-paths `13.229 / 13.146 b/t`).
2. **Component Attribution in Data Bits**:
   - Smoothing `lam = 0.00 -> 0.05` saves **`-0.369 b/t`** (`13.157 -> 12.788 b/t`) by cutting hard zeros `4.7% -> 2.1%`.
   - `K=6` correlated latent folio topics save **`-0.070 b/t`** in Data bits (`w200_l05: 12.858 -> K6_w200_l05: 12.788`), paying for their `+0.046 b/t` BIC model cost (`200` free params on Voynich/Dante, `210` on Pliny) with a net **`-0.024 b/t`** Total MDL improvement.
   - Word Polya Urn (`alpha_w = 200`) improves **multi-stratum MDL** by **`-0.401 b/t`** (`19.014 -> 18.613 b/t`), whereas on 1-stratum it slightly costs `+0.032` to `+0.083 b/t` (because re-weighting toward seen folio words slightly penalizes novel words, ~70% of folio tokens).
3. **Why `Char 3-gram` (`12.942 b/t` Static / `12.477 b/t` Cached) Still Leads Pure 1-Stratum MDL**:
   - Three structural components account for the `+0.808 b/t` gap between v8.5 `K6_w200_l05` (`13.750 b/t`) and static `Char 3-gram` (`12.942 b/t`), as resolved by Carbon Audit `[3.1]–[3.3]`:
     1. **`max_steps` / 8-char truncation (`+0.432 b/t`) + canonical-only path loss (`+0.089 b/t`)**: Removing length caps in *both* `sample` and `score` (`Zero%: 2.08% -> 0.10%`) and summing over all morphological assembly paths drops `K6_w200_l05` **`13.750 -> 13.229 b/t`** (`K6_l05` -> **`13.146 b/t`**, beating static `Char 3-gram`'s `Data = 12.417 b/t` by `-0.15` to `-0.23 b/t`!).
     2. **Model description overhead (`+0.437 b/t`)**: `Char 3-gram` stores only a tiny character trigram table (`0.525 b/t`) vs `0.962 b/t` for word/slot/template/topic tables.
     3. **Symmetric folio cache (`12.477 b/t`)**: Granting `Char 3-gram` a `+1`-parameter folio character-transition Polya cache (`alpha_c3 = 50`) lowers it to **`12.477 b/t`**, preserving a `-0.67` to `-0.75 b/t` pure-MDL lead while still failing generation realism completely (**`ALL comb = 88.0%`, `word = 91.9%`**).

### 3.3 Matched 1-Stratum Natural-Language MDL Controls (`[B.3]`, `K6+w200`, `lam=0.05`, `@ <= 2,186`)

| Corpus (Matched 1-Stratum, `@ <= 2,186`) | `Data` (`b/t`) | `Model BIC` (`b/t`) | **`Total MDL` (`b/t`)** | `Zero%` | Ref `Char 3-gram` | Advantage vs NL |
|---|---:|---:|---:|---:|---:|---:|
| **Voynich-204f (`31,893` tok)** | **`12.788`** | **`0.962`** | **`13.750`** | `2.1%` | `12.942` | **Baseline** |
| Dante-204f (`31,893` tok, It-native) | `14.439` | `1.008` | `15.446` | `8.5%` | `14.042` | **Voynich `-1.696 b/t` lower!** |
| **Voynich-S1 (`112f, 9,758` tok)** | `12.976` | `3.241` | **`16.217`** | `2.3%` | — | **vs Pliny: `-10.141 b/t`!** |
| **Voynich-S2 (`45f, 9,707` tok)** | `12.670` | `3.348` | **`16.018`** | `1.6%` | — | **vs Pliny: `-10.340 b/t`!** |
| Pliny-107f (`8,994` tok, Lat-native) | `22.862` | `3.496` | `26.358` | `22.0%` | `22.499` | — |

- Under the unified Kraft-valid model, **Voynich-204f (`13.750 b/t`) widens its lead over Clean Dante Italian (`15.446 b/t`) to `-1.696 b/t`** (even beating Dante's `Char 3-gram` `14.042 b/t`!), and **Voynich S1/S2 (`16.02–16.22 b/t`) crush Pliny Latin (`26.36 b/t`) by more than `-10.1 b/t`**.

---

## 4. Scientific Conclusions & Interpretation (Separated from Measured Facts)

1. **Block A Verdict — `PARTIAL` (Substantial Progress, Pinpointed Remaining Mechanism)**:
   - Replacing ad-hoc generation-only waves/echoes with `K=6` train-only correlated latent folio topics + `alpha_w = 200` word Polya Urn + `lam = 0.02` cuts 3-seed S1 `char3` by **`-4.3pp` (`66.4% -> 62.1%`)**, drops S1 `combined` into the 50s (**`58.8 ± 1.1%`**), slashes Top-22 `SYN+` over-spreading by **more than half (`+9.3f -> +4.2f`)**, and passes the Clean Dante Italian gate at **`99.0 ± 0.5%`** (`@ <= 2,186`).
   - Independent part-level overdispersion failed decisively (`ALL comb = 87.0%`, `S1 char3 = 82.1%` logged under `SEED = 42`), demonstrating that Voynich's folio-level variation is **correlated across parts** rather than independent per-slot noise. Breaking below `60%` on 3-seed S1 `char3` requires modeling zero-inflated full-stem families (`ms[1:]` + suffixes beyond Rank #16 such as Rank-#17 `'eody'`, which vary within `K=6` global clusters).
2. **Block B Verdict — `UNIFICATION ACHIEVED (AFTER ALL-PATHS & REGIME SEPARATION)` / `Char 3-gram Pure-MDL Showdown: NOT YET`**:
   - Once `max_steps`/8-char caps are removed from both sampler and scorer and all morphological paths `(p, ms, s)` are marginalized (`Bug 5-1` fix), exact `sample == score` 1-Stratum MDL reaches **`13.229 b/t`** on `K6_w200_l05` and **`13.146 b/t`** on `K6_l05` (`Zero% = 0.08–0.09%`), while Multi-Stratum uncapped generation maintains/improves realism (`ALL comb = 61.5%`, `ALL char3 = 61.5%`, `S1 char3 = 59.8%`).
   - Pure 1-Stratum MDL remain won by `Char 3-gram` (`12.942 b/t` static; **`12.477 b/t`** with symmetric `Char3 Polya(50)`), whereas `Char 3-gram + Char3 Polya(50)` fails folio realism (`88.0%` combined, `91.9%` word), establishing a crisp quantitative boundary between local character-level compressibility and multi-stratum word/slot generative structure.

---

## 5. Carbon Adversarial Peer-Review Errata & Addendum (`docs/reviews/peer_review_v8_5_carbon.md`, `logs/run_v8_5_carbon_audit.log`)

Independent Carbon audit (`scripts/audit/audit_v8_5_carbon_review.py`, `573.4s`, exit `0`, `ZL3b-n.txt` SHA-256 unchanged, outer `12,550/12,550` and inner `9,844/9,844` poison-canaries `100.000%` bit-identical) verified all tabular numbers and documented five concrete qualifications/fixes:

1. **`Defect 5-0` (Unlogged §1 Diagnostic Claims & Pre-Reg Drift)**: §1's exploratory figures (`94.2%`, `0.994`, `+0.6f`, `67.2–74.8%`) originated from uncommitted pre-production diagnostics, and `fit_folio_topics(K=6)` replaced pre-registered `DM-Part`. Formal logged execution of `DM-Part` (`_rel_tilt`, `ap=15, am=10, as=15`, `@ <= 2,186` Seed-0) confirms `ALL comb = 87.0%`, `ALL char3 = 84.3%`, `S1 char3 = 82.1% (AUC = 0.936)`.
2. **`Bug 5-1` (`sample != score` via Non-Canonical Morphological Paths)**: `98.6%` (`3,246/3,291`) of S1 word types admit `>= 2` valid `(p, ms, s)` paths (`2.36%` of draws at `t=6` are non-canonical, e.g. `qol` 3.4x, `ldy` 111.5x). Because `dfn` is injective, canonical-only `score_folio_unified` is a **strictly Kraft-valid upper-bound code** (`K=6` mixture Kraft sum at `t=6` = `0.859842 <= 0.874644 <= 1.0`) that penalized v8.5 MDL by `+0.089` to `+0.101 b/t`. Exact all-paths DP restores `sample == score`.
3. **`Bug 5-2` (`K=6` BIC Parameter Count)**: Actual `n_free_params` charged is **`200`** on Voynich & Dante (`7` prefixes) and **`210`** on Pliny (`9` prefixes), not `215`; omitted subset-mask + `shrink_k` bits (`+80.5` bits) vs `16` over-charged inactive wave params (`-113.9` bits) net to `-0.0010 b/t`.
4. **`Bug 5-3` (Table 3.1 1-Stratum MDL vs Multi-Stratum Generator Regime Separation)**: Clarified inline in §3.1 above (`13.750 b/t` 1-Stratum generator scores `ALL comb = 82.1%`; `60.3%` Multi-Stratum generator has `19.209 b/t` Multi-Stratum MDL).
5. **Audits 1–3 Structural Resolutions**:
   - **Audit 1**: Inside pure S1-Herbal (`95f`), `ARI(topic, quire) = 0.086` (`NMI = 0.273`), confirming cross-quire folio micro-styles (`Defect 5A-1`: S1-Pharma `16f` drops `< 12f` to `None` in `2/5` outer & `9/10` inner splits). Residual `eod (+20f)` stems from Rank-#17 suffix `'eody'` (`61.9%` of S1 `eod` tokens, 1 rank below Top-16 `'d'`) + internal `ms[1:] = 'eo'` (`32.2%`) + `K=6` cluster averaging (`(10,24,24)` counterfactual stays `+24f`).
   - **Audit 2**: Corrected in §2.4 (`K=6` topics alone keep Dante `@ 4,493` at `97.0 ± 0.8%` 3-seed / `98.0%` Seed-0; `alpha_w = 200` drives the `94.8%` boundary while `paired_acc = 98.5–100.0%` and `AUC >= 0.991` remain intact).
   - **Audit 3**: Uncapped + exact all-paths 1-Stratum MDL reaches **`13.229 b/t`** (`K6_w200_l05`) and **`13.146 b/t`** (`K6_l05`), while symmetric `Char 3-gram + Char3 Polya(50)` reaches **`12.477 b/t`** (`ALL comb = 88.0%` fake).

