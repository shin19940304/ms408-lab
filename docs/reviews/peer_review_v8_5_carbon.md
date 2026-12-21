# Carbon Adversarial Peer-Review Audit: Phase v8.5 (Blocks A & B, Commit `47d9aa3`)

- **Audit Target**: `shin19940304/ms408-lab`, branch `feat/v8-5-folio-dispersion-and-unified-mdl`, commit `47d9aa3`
- **Audited Artifacts**:
  - Pre-registered plan: `docs/planning/v8_5_experiment_plan.md`
  - Academic report: `docs/reports/voynich_v8_5_folio_dispersion_and_unified_mdl_report.md`
  - Unified core module: `scripts/core/compact_dm_smooth.py`
  - Block A: `scripts/analysis/analyze_v8_5a_folio_dispersion.py` $\leftrightarrow$ `logs/run_v8_5a_folio_dispersion.log` (`547.1s`, exit `0`)
  - Block A-Gate: `scripts/analysis/analyze_v8_5a_dante_gate.py` $\leftrightarrow$ `logs/run_v8_5a_dante_gate.log` (`433.4s`, exit `0`)
  - Block B: `scripts/analysis/analyze_v8_5b_unified_mdl.py` $\leftrightarrow$ `logs/run_v8_5b_unified_mdl.log` (`509.6s`, exit `0`)
  - Newspaper Issue #26: `scripts/newspaper/newspaper_v8_5.py` / `reports/voynich_news_v8_5.html`
- **Independent Audit Script & 1-to-1 Log**:
  - `scripts/audit/audit_v8_5_carbon_review.py` $\leftrightarrow$ `logs/run_v8_5_carbon_audit.log` (`573.4s`, exit `0`, Python `3.12.16`, NumPy `2.5.5`, SciPy `1.18.1`, scikit-learn `1.9.1`, `SEED = 42`, `PYTHONHASHSEED = 42`, single-thread BLAS, `workers = 2`)
- **Primary Corpus Integrity**: `ZL3b-n.txt` read-only pre/post SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc` (verified 100% unchanged)
- **Overall Audit Verdict**: **SUBSTANTIVE BLOCK A (`PARTIAL`) & NATURAL-LANGUAGE MDL ADVANTAGES CONFIRMED ZERO-LEAKAGE AND KRAFT-VALID, BUT `5` CONCRETE CODE / METHODOLOGICAL DEFECTS (`Defect 5-0`, `Bug 5-1`, `Bug 5-2`, `Bug 5-3`, `Defect 5A-1`) EXPOSED AND REPAIRED (`sample != score` non-canonical path loss of `2.36%` draws at `t=6`; Block B Table 3.1 mixing 1-Stratum `13.750 b/t` MDL with Multi-Stratum `60.3%` generation whose true 1-Stratum generation is `82.1%`; uncapped + exact all-paths unified 1-Stratum MDL drops `13.750 -> 13.229 b/t` [`13.146 b/t` on `K6_l05`], while symmetric `Char 3-gram + Char3 Polya(50)` reaches `12.477 b/t` at `88.0%` fake detection)**.

---

## Executive Summary of Audit Findings (Measured Facts)

| Audit Target | Vulnerability / Adversarial Question Tested | Measured Audit Result (`logs/run_v8_5_carbon_audit.log`) | Verdict |
|---|---|---|---|
| **Audit 0.1–0.2 & 0.5**: Integrity, Zero-Leakage & `Defect 5-0` | Did v8.5 alter `ZL3b-n.txt`, leak test/inner-CV folios (incl. `fit_folio_topics`), or cite unlogged prose numbers? | `ZL3b-n.txt` SHA-256 unchanged; all `7/7` tabular report anchors match logs 1-to-1; **Outer (`12,550/12,550`) & Inner `KFold(2)` (`9,844/9,844` + `fit_folio_topics`) poison-canaries pass at `100.000%` bit-identity**. **`Defect 5-0`**: §1 & Issue #26 cited `94.2%`, `0.994`, `+0.6f`, `67.2–74.8%` from uncommitted scratch runs and swapped pre-registered `DM-Part` for `K=6` topics without a plan amendment; formal logged `DM-Part` (`_rel_tilt`) confirms severe degradation (`ALL comb = 87.0%`, `S1 c3 = 82.1%`, `AUC = 0.936`). | **ZERO-LEAKAGE PASS / `Defect 5-0` LOGGED & QUALIFIED** |
| **Audit 0.3 (`Bug 5-1`)**: Deep `t = 6` `sample == score` & `K=6` Kraft Sum | Does `score_folio_unified` exactly equal `sample_folio_unified` at `t >= 5` (`cnt_w > 0, loc_m > 0, topic_mults`), and is the `K=6` mixture Kraft-valid? | **`Bug 5-1` EXPOSED**: **`98.6%` (`3,246/3,291`)** of S1 word types admit `>= 2` valid `(p, ms, s)` generation paths (plus `"" -> "ol"` redirect at `L676–677`), while `score_folio_unified` scores **only** greedy canonical `dfn(w)`. At `t = 6` (`N = 40,000`), **`2.36%` (`943/40,000`)** of draws take non-canonical paths (`qol` **3.4x** under-scored `0.00100 vs 0.00030`; `ldy` **111.5x**; `qokol` `0.01120 vs 0.00886`; `TVD >= 0.00790`). Exact all-paths DP collapses discrepancy (`qol -> 0.00086`, `ol -> 0.00808`, `ldy -> 0.00029`). Because `dfn` is injective, `P_v85 <= P_sample`, so **Kraft inequality strictly holds** (`0.8619` topic-0; `0.8598` `K=6` mixture `<= 1.0`, penalizing v8.5 MDL by `+0.09 b/t`). | **KRAFT-VALID UPPER BOUND / `Bug 5-1` ALL-PATHS FIX VERIFIED** |
| **Audit 0.4 (`Bug 5-2`)**: `K=6` BIC Parameter Count | Did `(K-1)*(1+10+16+16) = 215` miss any topic bits? | **`Bug 5-2` EXPOSED**: Voynich & Dante only have `7` prefixes (`Pliny` `9`), so `n_free_params` actually charged **`200` on Voynich/Dante and `210` on Pliny** (never `215`). Omitted subset-mask + `shrink_k` bits (`+80.5` bits = `+0.0025 b/t`) are offset by `16` over-charged inactive `use_waves=False` params (`-113.9` bits = `-0.0036 b/t`; net **`-0.0010 b/t`**, negligible). | **MINOR ACCOUNTING ERRATUM (`-0.001 b/t` NET)** |
| **Audit 0.6 (`Bug 5-3`)**: Block B Table 3.1 Regime Mismatch | Does the **`13.750 b/t`** 1-Stratum model actually generate at **`ALL comb = 60.3%`**? | **MAJOR REGIME CONFOUND EXPOSED**: Table 3.1 paired **1-Stratum MDL (`13.750 b/t`, unconditioned `sg1`)** with **Multi-Stratum Generation (`60.3%`, HLI-conditioned `19.209 b/t`)**. Running the true `13.750 b/t` 1-Stratum model as a generator yields **`ALL comb = 82.1% (+21.8pp!)`, `S1 char3 = 97.8% (AUC 0.997)`, `S2 comb = 85.6%`**! Within Multi-Stratum (`19.730 -> 19.209 b/t` & `60.8% -> 60.3%`), zero `lam` trade-off still holds, but 1-Stratum vs Multi-Stratum must be separated. | **MAJOR TABLE 3.1 ERRATUM REQUIRED** |
| **Audit 1 (`Defect 5A-1`)**: S1 `K=6` Topic Identity, `eod (+20f)` & `@ 2,186 vs @ 4,493` | Do S1 topics merely copy `H/P` or quires? Why does `eod (+20f)` survive and `@ 2,186` beat `@ 4,493`? | Inside pure S1-Herbal (`95f`), `ARI(topic, quire) = 0.086` (`NMI = 0.273`), confirming genuine cross-quire folio micro-styles (**`Defect 5A-1`**: S1-Pharma `16f` drops `< 12f` to `None` in `2/5` outer & `9/10` inner splits). **`eod (+20f)` root cause**: suffix **`'eody'` (`138` tok, `61.9%` of S1 `eod`) sits at Rank #17** — 1 rank below `max_parts=(10,16,16)`'s Rank-#16 `'d'` (`156` tok), getting flat `1.000`, while `32.2%` sit in internal core `ms[1:]='eo'`; widening to `(10,24,24)` still leaves `eod = +24f` due to `K=6` cluster averaging + `ms[1:]` blindness. `@ 4,493` retains `351` vs `178` 2/3-way rows, overfitting quires and smearing `dDF` (`+4.0 -> +5.3f`) under `lam = 0.02`. | **MECHANISM PINPOINTED** |
| **Audit 2**: Clean Dante `@ 4,493` (`97.0% -> 94.8%`) Ablation | Did `K=6` topics, `alpha_w = 200`, `use_waves=False`, or `+200p` budget overrun cause the `-0.2pp` FAIL boundary? | **CLEANLY ISOLATED**: Neither removing waves/echo (`D1 = 97.8%`), nor **`K=6` topics alone (`D3_K6_only = 98.0%` Seed-0; `97.0 ± 0.8%` 3-seed, `AUC = 0.9985` — zero drop!)**, nor the `+200p` overrun (`D6_strict_4493 = 95.3%` vs `D5 = 95.3%`) caused the drop. **`alpha_w = 200` word Polya cache (`D4_w200_only = 95.1%` Seed-0; `96.0 ± 0.7%` 3-seed)** drives the drop (with `w200 x K=6` reaching `94.8%`), while `paired_acc = 98.5–100.0%` and `AUC = 0.991–0.995` remain near-ceiling (`@ 2,186` = `99.0%`). | **GATE SUBSTANTIVELY SOUND (`K=6` TOPICS EXONERATED; REPORT §2.4 CORRECTED)** |
| **Audit 3**: Uncapped + Exact All-Paths Unified MDL vs Symmetric `Char 3-gram` | Does removing length/step caps in **both** generator & scorer recover `< 13.49 b/t`, and what if `Char 3-gram` gets a folio cache too? | **CONFIRMED**: Uncapping (`Zero%: 2.08% -> 0.10%`, `-0.432 b/t`) + exact all-paths marginalization (`-0.089 b/t`) lowers unified 1-Stratum `K6_w200_l05` **`13.750 -> 13.229 b/t`** (`Data 12.267 < C3 Data 12.417`!) while **improving** S1 generation (`S1 c3: 64.7% -> 59.8%`, `dDF: +3.7f`), and `K6_l05` hits **`13.146 b/t`** (`+0.204` vs static C3). However, symmetric **`Char 3-gram + Char3 Polya(50)` drops to `12.477 b/t`** (`-0.67 to -0.75 b/t` ahead in pure MDL) while failing realism completely (**`ALL comb = 88.0%, word = 91.9%`**). | **`13.15–13.23 b/t` UNIFIED FRONTIER REACHED; PURE MDL LEAD OF CACHED `CHAR 3-GRAM` (`12.48 b/t`) CONFIRMED** |

---

## 1. Audit 0: Integrity, Poison-Canary Zero-Leakage, Deep `t = 6` `sample == score` (`Bug 5-1`), `K=6` BIC (`Bug 5-2`) & Regime Mismatch (`Bug 5-3`)

### 1.1 Measured Facts (`logs/run_v8_5_carbon_audit.log`, `[AUDIT 0]`)
1. **Primary Data & Tabular Log Parity (`[0.1]`)**:
   - `ZL3b-n.txt` SHA-256 equals `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc` before and after execution. All `7/7` tabular numeric anchors in `voynich_v8_5_folio_dispersion_and_unified_mdl_report.md` match `logs/run_v8_5a_folio_dispersion.log`, `logs/run_v8_5a_dante_gate.log`, and `logs/run_v8_5b_unified_mdl.log` 1-to-1.
2. **`Defect 5-0` — Unlogged Exploratory Prose Numbers & Silent Pre-Registration Drift (`[0.1]`, `[0.5]`)**:
   - Report §1 (L29–32) and Newspaper Issue #26 interactive cards #1–2 cite `94.2%`, `AUC = 0.994`, `dDF = +0.6f`, `Fano = 5.00`, `74.6–87.5%`, and `67.2–74.8%` from uncommitted diagnostic runs absent from all 3 committed logs. In addition, `v8_5_experiment_plan.md` §3.1 pre-registered independent per-folio `DM-Part` (`alpha_p, alpha_m, alpha_s`) rather than `K=6` KMeans latent topics (`fit_folio_topics`).
   - Executing the pre-registered `DM-Part` relative Polya tilt (`_rel_tilt`, `alpha_p=15, alpha_m=10, alpha_s=15`, `@ <= 2,186`, Seed-0 `GKF(5)`) under `SEED = 42` in `[0.5]` formally logs **`ALL comb = 87.0%`, `ALL char3 = 84.3%`, `S1 char3 = 82.1% (AUC = 0.936)`, `Top-22 dDF = -4.8f`**, confirming substantively that independent 3-part tilting destroys cross-part constraints.
3. **Outer and Inner `KFold(2)` Poison-Canary Zero-Leakage (`[0.2]`)**:
   - Overwriting all Fold-0 held-out test words with `"qokedy"/"daiin"` yields **`12,550 / 12,550` (`100.000%` bit-identical)** outer test synthetic tokens.
   - Overwriting all Fold-0 inner-split-0 validation words with `"shedy"/"ol"` yields **`9,844 / 9,844` (`100.000%` bit-identical)** inner synthetic tokens and **`100.000%` identical** `fit_folio_topics` `pis` and `topics` multipliers. Zero data leakage is confirmed across both outer and inner loops.
4. **`Bug 5-1` — Non-Canonical Morphological Ambiguity Breaks Strict `sample == score` (`[0.3]`)**:
   - Static inspection of `scripts/core/compact_dm_smooth.py` reveals an asymmetry between `sample_folio_unified` (L623–677) and `score_folio_unified` (`assemble_prob`, L356–417): `sample_folio_unified` concatenates `p + "".join(ms) + s` (redirecting `"" -> "ol"` at L676–677), where many distinct triples `(p, ms, s)` yield the **same** surface string `w`, whereas `assemble_prob` evaluates **only** the single greedy canonical triple `dfn(w)`.
   - Across `3,291` real Scribe-1 word types, **`3,246` (`98.6%`)** have `>= 2` valid `(p, ms, s)` assembly paths (e.g., `ol` = canonical `('o', ('l',), '')` + non-canonical `('o', (), 'l')` + `('', (), 'ol')`; `qol` = canonical `('', ('q','o','l'), '')` + non-canonical `('qo', (), 'l')` + `('qo', ('l',), '')`; `ldy` = canonical `('l', ('d',), 'y')` [where `'d'` is pruned out of `m0`!] vs dominant non-canonical `('l', (), 'dy')`). v8.5's self-test missed this because it only tested `t = 1` on top-15 lexicon-heavy words with a `0.015` tolerance.
   - At **`t = 6`** (`hist = ['daiin', 'chedy', 'qokedy', 'daiin', 'shedy']`, `slot = 'mid_y'`, `cnt_w['daiin'] = 2`, `loc_m > 0`, `topic = 0`, `N = 40,000` MC draws): **`943 / 40,000` (`2.36%`)** of token draws occur via non-canonical `(p, ms, s)` paths (`0 / 40,000` empty `"" -> "ol"` redirects):
     - `qol`: `p_emp = 0.00100` vs `p_v85 = 0.00030` (**`3.4x` under-scored**) $\to$ `p_allpaths = 0.00086` (`err = +0.00014`)
     - `ldy`: `p_emp = 0.00020` vs `p_v85 = 0.0000018` (**`111.5x` under-scored**) $\to$ `p_allpaths = 0.00029` (`err = -0.00009`)
     - `qokol`: `p_emp = 0.01120` vs `p_v85 = 0.00886` (`1.3x`) $\to$ `p_allpaths = 0.01045`
     - `ol`: `p_emp = 0.00810` vs `p_v85 = 0.00728` (`1.1x`) $\to$ `p_allpaths = 0.00808` (`err = +0.00002`)
     - `Max |p_emp - p_score|` drops `0.00234 -> 0.00158` (`TVD / lost mass >= 0.00790` over `8,863` types).
   - **Kraft Inequality Verification**: Because `dfn(w)` selects at most one triple `(p, ms, s)` per non-empty string `w`, $P_{\text{v8.5}}(w) \le P_{\text{all-paths}}(w) \le P_{\text{sample}}(w)$ holds pointwise for every word (`Topic-0` Kraft sum over `8,863` types: `0.861935 <= 0.877728 <= 1.0`; **`K=6` mixture Kraft sum: `0.859842 <= 0.874644 <= 1.0`**). Thus `score_folio_unified` is a **strictly Kraft-valid sub-normalized upper-bound code** that *penalized* v8.5's own MDL by `+0.089` to `+0.101 b/t` (never an invalid lower-bound cheat).
5. **`Bug 5-2` — `K=6` BIC Parameter Count (`200 / 210` vs `215`) & Omitted Mask Bits (`[0.4]`)**:
   - Because Voynich `PREFIXES` and Italian `IT_PREFS` contain only **`7` prefixes** (`['qo','o','y','d','s','l','']`) and Latin `LA_PREFS` contains `9`, `fit_folio_topics` (`max_parts=(10,16,16)`) actually charged `n_free_params = 5 * (1 + 7 + 16 + 16) = 200` on Voynich & Dante and `210` on Pliny (not `215`).
   - Encoding which `(7, 16, 16)` subset of `(allow_P, allow_M, allow_S)` receives topic multipliers plus `+1` scalar for `shrink_k = 15.0` adds `+73.4 + 7.1 = +80.5` bits (`+0.0025 b/t`), which is more than offset by `b84.compute_compact_model_bits` charging `16` inactive `use_waves=False` parameters (`-113.9` bits = `-0.0036 b/t`), yielding a negligible net 1-Stratum Model adjustment of **`-0.0010 b/t`**.
6. **`Bug 5-3` (MAJOR) — Block B Table 3.1 Mixes 1-Stratum MDL (`13.750 b/t`) with Multi-Stratum Generation (`60.3%`) (`[0.6]`)**:
   - Static inspection of `scripts/analysis/analyze_v8_5b_unified_mdl.py` (L179 vs L207) shows that Table 3.1 computed `1S Total MDL = 13.750 b/t` from **unconditioned 1-stratum `(sg1, tm1)`**, while computing `ALL comb = 60.3%` on the **same row** from **HLI-conditioned Multi-Stratum `(stems_out, tmm)`** (whose actual MDL is **`19.209 b/t`**)!
   - Executing the **true `13.750 b/t` 1-Stratum model `(sg1, tm1)` as a generator** (`1s_K6_w200_l05`, Seed-0 `GKF(5)`) yields **`ALL comb = 82.1%` (`+21.8pp` worse than `60.3%`!), `ALL char3 = 77.9%`, `S1 char3 = 97.8% (AUC = 0.997)`, `S2 comb = 85.6%`**, because unconditioned folio topic draws assign Language-A Herbal topics onto Language-B Bio/Stars folios and vice versa.

---

## 2. Audit 1: Scribe-1 `K=6` Topic Anatomy, `eod (+20f)` Root Cause & `@ <= 2,186` vs `@ <= 4,493`

### 2.1 Measured Facts (`logs/run_v8_5_carbon_audit.log`, `[AUDIT 1]`)
1. **Do `K=6` Topics Capture Genuine Folio Micro-Styles or Just `H/P` Sections & Quires? (`[1.1]`)**:
   - On pooled Scribe 1 (`112f`: `95 H, 16 P, 1 A`), `NMI(topic, section) = 0.263` (`ARI = 0.096`) and `NMI(topic, quire) = 0.383` (`ARI = 0.179`), with Topic 0 concentrating `14 / 16` Pharma folios.
   - Critically, `_gen_corpus_from_stems` fits `K=6` topics **separately inside each HLI stratum**. Inside pure S1-Herbal `('1','A','H')` (`95f`, `100%` `H`), **`NMI(topic, quire) = 0.273` and `ARI(topic, quire) = 0.086`**, with every one of the 6 topics (`12–23` folios each) spanning **4 or more distinct quires**. Thus `K=6` topics genuinely capture cross-quire folio-level stem/affix micro-styles rather than section or single-quire labels.
   - **`Defect 5A-1` (S1-Pharma `< 12f` Silent Fallback)**: Because `fit_folio_topics` (L830) returns `None` whenever `len(f_list) < max(8, 2 * K) = 12`, S1-Pharma `('1','A','P')` (`16f` total) silently drops `K=6` topics in **`2 / 5` outer folds** (`Fold 0: 10f`, `Fold 2: 6f`) and **`9 / 10` inner `KFold(2)` calibration splits** (`2–10f`), receiving only `alpha_w = 200` word caching on those splits.
2. **Exact Three-Part Root Cause of Residual `eod (+20f)` (`[1.2]`)**:
   - Why did `eol (+22 -> +3f)`, `eey (+19 -> +6f)`, and `eor (+15 -> +6f)` collapse while `eod (+32 -> +20f)` remained high?
   - Ranking all S1 suffixes reveals: Rank #8 `'eey'` (`333`), Rank #9 `'eol'` (`328`), Rank #12 `'ody'` (`214`), Rank #13 `'eor'` (`208`), Rank #16 `'d'` (`156`) — **and Rank #17 `'eody'` (`138` tok)**! Because `max_parts = (10, 16, 16)` truncates suffixes at Rank #16, **`'eody'` misses the cutoff by 1 rank** and receives a flat multiplier of **`1.000`** across all 6 topics!
   - Across all `270` S1 `eod`-bearing tokens, **`167` (`61.9%`)** come from suffix `'eody'/'eeody'` (`Rank >= 17`, untouched by `topic_s`), and **`87` (`32.2%`)** come from internal core `ms[1:] = 'eo'` (e.g., `cheodaiin`, untouched by `m0`-only `topic_m`) — meaning **over `94%` of S1 `eod` tokens completely bypass `(topic_m[m0], topic_s[:16])`**!
   - **Counterfactual Test (`max_parts = (10, 24, 24), shrink_k = 6, min_mult = 0.04`)**: Simply widening `max_parts` to `(10, 24, 24)` does **not** fix `eod` (`dDF = +24f`, `Top-22 dDF: +4.2f -> +5.0f`, `S1 char3: 62.9% -> 63.8%`), proving that `eod`'s `59/112`-folio presence/absence varies orthogonally within `K=6` coarse global clusters (averaging out across `12–23` folios per cluster) and across `ms[1:]`, requiring zero-inflated stem-family switches rather than wider marginal `K=6` lists.
3. **Why `@ <= 2,186` (`62.1%`) Outperforms `@ <= 4,493` (`64.7%` at `l=0`, `67.1%` at `l=0.02`) (`[1.3]`)**:
   - On Fold-0 S1-Herbal, `@ <= 4,493` retains **`351`** 2/3-way conditional rows (`d_m3..d_s_tmpl_p`) vs **`178`** at `@ <= 2,186`. Unpruned 3-way rows overfit training quires (`A0_base` itself worsens `66.4% -> 68.3%`), and adding `lam = 0.02` across 4–5 active backoff levels smears `dDF` (`+4.0f -> +5.3f`, `S1 char3: 64.7% -> 67.1%`), whereas at pruned 2-level `@ <= 2,186`, `lam = 0.02` stabilizes seed SD (`3.9% -> 0.7%`) and lowers 3-seed `S1 char3` (`63.4% -> 62.1%`).

---

## 3. Audit 2: Factor Decomposition of Clean Dante `@ <= 4,493` (`97.0% -> 94.8%` FAIL Boundary)

### 3.1 Measured Facts (`logs/run_v8_5_carbon_audit.log`, `[AUDIT 2]`)
1. **Budget Overrun Audit (`[2.1]`)**: Slicing Dante's stem at `4,493` (`4,491` active params) and then adding `K=6` topics (`+200p`) + `2` scalars (`lam, alpha_w`) brings total parameters to **`4,693`** (`+200p` above `4,493`; strict `<= 4,493` requires `stem_bud = 4,291`).
2. **7-Cell Seed-0 + 3-Seed `GKF(5)` Factor Attribution (`[2.2]–[2.3]`)**:

| Cell (`Clean Dante 204f`, It-native) | `TotP` | `Seed-0 comb` | `TPR / TNR` | `Seed-0 paired` | `Seed-0 AUC` | `Seed-0 char3` | `3-Seed GKF(5) comb` (`AUC`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `D0_v83a_echo` (v8.3a baseline) | `4,491` | `97.1%` | `99.5% / 94.6%` | `100.0%` | `0.9993` | `84.8%` | `97.0 ± 0.3%` (`0.999`) |
| `D2_waves_echo` (`+use_waves=True`) | `4,491` | `97.3%` | `99.5% / 95.1%` | `100.0%` | `0.9988` | `85.8%` | — |
| `D1_unif_base` (no wave/echo/DM) | `4,491` | `97.8%` | `99.5% / 96.1%` | `99.5%` | `0.9989` | `86.3%` | — |
| **`D3_K6_only`** (`K=6` topics ONLY) | `4,691` | **`98.0%`** | `100.0% / 96.1%` | `100.0%` | **`0.9989`** | `86.8%` | **`97.0 ± 0.8%` (`0.9985`)** |
| **`D4_w200_only`** (`alpha_w=200` ONLY) | `4,492` | **`95.1%`** | `97.5% / 92.6%` | `100.0%` | `0.9940` | `81.1%` | **`96.0 ± 0.7%` (`0.9950`)** |
| `D5_K6_w200_l02` (v8.5 `@ 4493`) | `4,693` | `95.3%` | `96.1% / 94.6%` | `99.5%` | `0.9940` | `81.9%` | `94.8 ± 0.8%` (`0.9911`) |
| `D6_strict_4493` (`stem_bud=4,291`) | `4,493` | `95.3%` | `97.1% / 93.6%` | `98.5%` | `0.9921` | `79.9%` | — |

### 3.2 Audit Verdict on Natural-Language Gate Soundness
- **`K=6` folio topics are 100% exonerated**: Adding `K=6` topics alone (`D3_K6_only`) yields **`98.0%`** on Seed-0 (`+0.9pp` *above* v8.3a) and **`97.0 ± 0.8%` (`AUC = 0.9985`)** across 3 seeds (`0.0pp` drop vs v8.3a's `97.0 ± 0.3%`!). Report §2.4's statement attributing the drop to "`K=6` folio topics + word cache" must be corrected: **`alpha_w = 200` word Polya caching is the primary driver** (`-2.7pp` on Seed-0 `97.8% -> 95.1%`, `-1.0pp` 3-seed alone and `-2.2pp` when combined with `K=6` at oversized `@ 4,493`), because within-folio word repetition partially mimics topical noun recurrence inside Dante cantos when `@ 4,493` tables already memorize top Italian bigrams/lexicon.
- Even at `@ 4,493`, `TPR` (`96.1%`) and `TNR` (`94.6%`) remain balanced (no calibration collapse), **`paired_acc = 98.5–100.0%`, and `AUC = 0.991–0.995`**, while at the actual MDL-optimal `@ <= 2,186` budget Dante sits at **`98.8–99.1%` (`AUC = 0.9989`)**. The Natural-Language Gate remains substantively sound.

---

## 4. Audit 3: Uncapped + Exact All-Paths Unified MDL vs. Symmetric Folio-Cached `Char 3-gram`

### 4.1 Measured Facts (`logs/run_v8_5_carbon_audit.log`, `[AUDIT 3]`)
1. **2×2 Factorial (`remove_cap` × `sum_all_paths`) on 1-Stratum Voynich-204f `@ <= 2,186` (`GKF(5)`)**:

| Unified 1-Stratum Model (`@ <= 2,186`) | `Uncapped` | `AllPaths` | `Data` (`b/t`) | `Model BIC` (`b/t`) | **`Total MDL`** (`b/t`) | `vs Static C3` (`12.942`) | `Zero%` |
|---|---|---|---:|---:|---:|---:|---:|
| `base_l10` (`lam=0.10`, no DM) | `False` | `False` | `12.850` | `0.916` | `13.766` | `+0.824` | `2.08%` |
| `base_l10` (`lam=0.10`, no DM) | `True` | `True` | `12.310` | `0.916` | **`13.226`** | `+0.284` | `0.08%` |
| `K6_l05` (`K=6, alpha_w=0, l=0.05`) | `False` | `False` | `12.729` | `0.962` | `13.691` | `+0.749` | `2.09%` |
| **`K6_l05` (`K=6, alpha_w=0, l=0.05`)** | **`True`** | **`True`** | **`12.184`** | **`0.962`** | **`13.146`** | **`+0.204`** | **`0.08%`** |
| `K6_w200_l05` (v8.5 headline) | `False` | `False` | `12.788` | `0.962` | `13.750` | `+0.808` | `2.08%` |
| `K6_w200_l05` (`Bug 5-1` fixed only) | `False` | `True` | `12.698` | `0.962` | `13.661` | `+0.718` | `2.08%` |
| `K6_w200_l05` (Uncapped only) | `True` | `False` | `12.355` | `0.962` | `13.318` | `+0.375` | `0.10%` |
| **`K6_w200_l05` (Uncapped + AllPaths)** | **`True`** | **`True`** | **`12.267`** | **`0.962`** | **`13.229`** | **`+0.287`** | **`0.09%`** |

2. **Uncapped Unified Generator Realism (`[3.2]`, `remove_cap=True` in BOTH `sample` and `score`, Seed-0 `GKF(5)`)**:
   - Removing `max_steps` and the 8-character free-stem truncation in the Multi-Stratum generator (`ms_K6_w200_l05_uncap`) yields **`ALL comb = 61.5%`, `ALL char3 = 61.5%` (`-0.3pp` better than capped `61.8%`!), `S1 char3 = 59.8%` (`-4.9pp` better than capped `64.7%`!), `S1 comb = 60.7%`, and `Top-22 dDF = +3.7f`** (vs `+4.2f`). Thus `max_steps` / length-8 truncation was pure technical debt costing `+0.432 b/t` (`Zero%: 2.08% -> 0.10%`), and repairing `Bug 5-1` recovers an additional `-0.089` to `-0.101 b/t` (`-0.521 b/t` total on `K6_w200_l05`, beating v8.4-r's `13.492 b/t` by **`-0.263 b/t`**!).
3. **Symmetric Folio-Cached `Char 3-gram` Showdown (`[3.3]`)**:
   - Static `Char 3-gram (Laplace 0.5)`: `Data 12.417 + Mod 0.525 = 12.942 b/t`
   - `Char 3-gram + Word Polya (alpha_w = 200 / 800)`: `12.920` / `12.805 b/t` (`-0.137 b/t`)
   - `Char 3-gram + Char3 Transition Polya (alpha_c3 = 150 / 50)`: `12.632` / **`12.477 b/t` (`Data 11.952 + Mod 0.525`, `-0.466 b/t` vs static C3)**
   - **Generator Realism of `Char 3-gram + Char3 Polya(50)` (`sample == score`, Seed-0 `GKF(5)`)**: **`ALL comb = 88.0% (AUC = 0.9536)`, `ALL char3 = 75.0%`, `word = 91.9%`** — decisively rejected as fake!

### 4.2 Interpretation
- Even when uncapped and summed over all morphological paths (`13.146–13.229 b/t`), `Compact-DM-Smooth` beats **static** `Char 3-gram` on **Data cross-entropy** (`12.184–12.267` vs `12.417 b/t`), yet once `Char 3-gram` is symmetrically granted a `+1`-parameter folio character-transition Polya cache (`12.477 b/t`), `Char 3-gram + Char3 Polya(50)` maintains a **`-0.67` to `-0.75 b/t` pure-MDL lead** (`-0.44 b/t` lower model overhead + `-0.23 to -0.31 b/t` lower data bits).
- Conversely, `Char 3-gram + Char3 Polya(50)` fails generation realism catastrophically (`88.0%` combined, `91.9%` word), whereas Multi-Stratum `Compact-DM-Smooth` achieves `60.3–61.5%` realism by paying for word/slot/stratum structure. Therefore, **pure 1-stratum MDL and multi-stratum folio realism represent two distinct scientific axes** that must never be conflated on a single table row (`Bug 5-3`).

---

## 5. Mandatory Errata Applied to `voynich_v8_5_folio_dispersion_and_unified_mdl_report.md`

1. **`Defect 5-0`**: Qualify §1's exploratory numbers and append the formally logged `DM-Part` (`_rel_tilt`: `ALL comb = 87.0%`, `S1 char3 = 82.1%`) verification.
2. **`Bug 5-1` & `Bug 5-2`**: Document `score_folio_unified`'s canonical-only sub-normalization (`2.36%` non-canonical draws at `t=6`, Kraft sum `0.8598 <= 1.0`, `-0.09 b/t` exact all-paths recovery) and the exact `200 / 210` `K=6` topic parameter count (`-0.0010 b/t` net BIC impact).
3. **`Bug 5-3`**: Explicitly separate Table 3.1's **1-Stratum MDL (`13.750 b/t`, true 1-Stratum Generator `ALL comb = 82.1%`)** from **Multi-Stratum Generation (`ALL comb = 60.3%`, Multi-Stratum MDL `19.209 b/t`)**.
4. **Audits 1–3 Addenda**: Record Rank-#17 `'eody'` + `ms[1:]` + `K=6` cluster averaging for `eod (+20f)` (plus S1-Pharma `< 12f` inner-CV topic drop `Defect 5A-1`), correct §2.4's Dante `@ 4,493` attribution from "`K=6` topics + word cache" to "`alpha_w = 200` word cache (`D3_K6_only = 97.0 ± 0.8%`)", and append the uncapped + all-paths unified MDL frontier (`13.229` / `13.146 b/t`) alongside symmetric `Char 3-gram + Char3 Polya(50)` (`12.477 b/t`, `88.0%` fake detection).
