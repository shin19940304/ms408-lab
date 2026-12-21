# Voynich Manuscript (`ZL3b-n.txt`) Phase v6.1 Report: Orthographic Variants (`X aiin` Space-Splits & Same-Folio `Lev <= 1` Hapax Pairs) and Normalization Audit for `v6.2`

- **Corpus**: `ZL3b-n.txt` (strictly read-only).
- **Parser**: [`voynich_parser_v6.py`](voynich_parser_v6.py) (`v6.0r` Post-Carbon-Review edition: `subtype`, `is_clean_object_label`, `words_lenient`).
- **Single Reproducible Analysis Script**: [`analyze_v6_1_orthographic_variants.py`](analyze_v6_1_orthographic_variants.py)
- **Exact 1-to-1 Execution Log**: [`logs/run_v6_1_orthographic_variants.log`](logs/run_v6_1_orthographic_variants.log) (`135.2s`)
- **Environment & Seed**: `Python 3.12.16 (Linux x86_64)`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `SEED = 42`, `C8_H_OOF_REPS = 5` (5 independent leak-free 5-fold out-of-fold `C8-H` synthetic corpora using fixed `v5.6`/`v6.0` hyperparameters).
- **Roadmap Reference**: Stage 2 (`v6.1`) of [`roadmap_v6_content_identification.md`](roadmap_v6_content_identification.md) and mandatory rules in [`peer_review_v6_0_carbon.md`](peer_review_v6_0_carbon.md).

---

## 1. Part 1: `X aiin` Space-Split Diagnostic (`log Part 1`)

### 1.1 Empirical Measurements: Split Rates, IVTFF Soft-Spaces (`,`), and `C8-H` Null (`log [1.1]`)
Across `P_body` (`3,996` lines; `31,893` canonical tokens / `32,053` lenient tokens), `X aiin` space-splits show **zero `<->` figure-break interruptions** (`0` across all tested prefixes) and an almost 1:1 presence of IVTFF uncertain/narrow soft-spaces (`,`) alongside explicit spaces (`.`):

| Prefix `X` | `X aiin` (Split) | `Xaiin` (Joined) | Split% (Canonical) | Split% (`words_lenient`) | `C8-H` OOF% (5x) | Raw `.` / `,` / `<->` | Total `X` | `P(aiin \| X)` (Lift) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ar` | 10 | 16 | **38.5%** | 38.5% | `21.0 ± 12.6%` | `14 / 10 / 0` | 226 | 4.4% (`5.1x`) |
| `or` | 26 | 54 | **32.5%** | 32.5% | `11.9 ± 6.1%` | `27 / 23 / 0` | 247 | 10.5% (`12.1x`) |
| `s` | 25 | 141 | **15.1%** | 15.0% | `14.3 ± 4.4%` | `27 / 27 / 0` | 174 | 14.4% (`16.5x`) |
| `r` | 9 | 60 | **13.0%** | 13.0% | `12.3 ± 7.6%` | `11 / 11 / 0` | 67 | 13.4% (`15.5x`) |
| `ol` | 5 | 47 | 9.6% | 9.6% | `0.6 ± 0.8%` | `5 / 7 / 0` | 355 | 1.4% (`1.6x`) |
| `o` | 3 | 28 | 9.7% | 9.7% | `0.0 ± 0.0%` | `3 / 3 / 0` | 40 | 7.5% (`8.6x`) |
| `d` | 1 | 752 | **0.1%** | 0.1% | `0.0 ± 0.0%` | `3 / 4 / 0` | 17 | 5.9% (`6.8x`) |

- **Non-body check (`log [1.5]`)**: In `Clean Object Labels` (`1,034` tokens), `X aiin` splits occur **`0` times** (joined `2` times). In `Cc_circular_prose` (`2,047` tokens), splits occur `5` times vs `32` joined.

### 1.2 Scribe (`$H`) and Controlled Illustration (`$I`) Stratification (`log [1.2–1.3]`)
- **By Scribe (`$H`)**:
  - `or aiin`: `H=1` **`47%` (`8/17`)**, `H=2` **`40%` (`14/35`)**, `H=3` **`14%` (`4/28`)** — statistically significant across scribes (`Chi2 p = 0.0338`).
  - `ar aiin`: `H=2` `45%` (`5/11`), `H=3` `29%` (`4/14`) (`p = 0.6504`).
  - `s aiin`: `H=1` `20%` (`10/49`), `H=2` `14%` (`9/65`), `H=3` `12%` (`6/48`) (`p = 0.5038`).
  - `r aiin`: `H=1` `29%` (`2/7`), `H=2` `24%` (`4/17`), `H=3` `8%` (`3/39`) (`p = 0.1543`).
- **Controlled `$I` vs `$H` Contrasts (Pooled `{ar, or, s, r} aiin`)**:
  - **Pure `$I` #1 (`H=2, L=B`: Herbal vs Balneo)**: **`36.4%` (`16/44`) vs `12.0%` (`6/50`)** (**Fisher `p = 0.0071`**) — even holding Scribe 2 constant, split rate drops `3x` in Balneological folios.
  - Pure `$I` #2 (`H=1, L=A`: Herbal vs Pharma): `20.5%` (`8/39`) vs `35.3%` (`12/34`) (`p = 0.1936`).
  - Pure `$I` #3 (`H=3, L=B`: Stars vs Herbal): `12.0%` (`14/117`) vs `28.6%` (`2/7`) (`p = 0.2229`).
  - Pure `$H` #1 (`I=H, L=B`: Hand 2 vs Hand 3): `36.4%` (`16/44`) vs `28.6%` (`2/7`) (`p = 1.0`).

### 1.3 Line-Position & Context Predictability Test (`X aiin` vs `Xaiin`, `log [1.4]`)
Classifiers predict `is_split` using **only** surrounding context (`prev_w`, `next_w`, `line_pos_cat`, `fig_adj`) without folio/scribe labels, evaluated via 5-fold Stratified CV with **Balanced Accuracy + ROC AUC**:

| Prefix `X` | Split Init/Int/Fin% | Joined Init/Int/Fin% | Pos `Chi2 p` | `<->` Adj Sp/Jn% | `Prev JSD` / `Next JSD` | Context-Only `BalAcc / AUC` |
|---|---:|---:|---:|---:|---:|---:|
| `ar` | `0.0 / 100.0 / 0.0%` | `0.0 / 93.8 / 6.2%` | `1.000` | `0.0% / 6.2%` | `1.000 / 1.000` | **50.0% / 0.4750** |
| `or` | `11.5 / 88.5 / 0.0%` | `7.4 / 77.8 / 14.8%` | `0.1086` | `0.0% / 3.7%` | `0.767 / 0.910` | **51.0% / 0.5349** |
| **`s`** | **`0.0 / 92.0 / 8.0%`** | **`40.4 / 49.6 / 9.9%`** | **`0.000205`** | `12.0% / 5.7%` | `0.915 / 0.802` | **73.3% / 0.7475** |
| `r` | `0.0 / 88.9 / 11.1%` | `0.0 / 90.0 / 10.0%` | `1.000` | `0.0% / 0.0%` | `0.929 / 0.751` | `n/a (<10)` |
| `ol` | `20.0 / 60.0 / 20.0%` | `8.5 / 87.2 / 4.3%` | `0.2278` | `0.0% / 2.1%` | `0.875 / 0.818` | `n/a (<10)` |
| **Pooled `{ar,or,s,r}`** | — | — | — | — | — | **58.4% / 0.5872** |

### 1.4 Empirical Facts vs Interpretation (Part 1)
- **Empirical Facts**:
  1. `X aiin` splits are **never** caused by `<->` figure breaks (`0` occurrences) and are invariant to `words_lenient`.
  2. In raw IVTFF, uncertain narrow spaces (`,`) appear almost as frequently as explicit spaces (`.`) before `aiin` (`or`: `23` vs `27`; `s`: `27` vs `27`; `r`: `11` vs `11`).
  3. **`ar aiin` and `or aiin` are contextually indistinguishable from `araiin` and `oraiin`** (`BalAcc = 50.0% / 51.0%`, `AUC = 0.475 / 0.535`), while their split rate varies significantly across scribes (`or`: `H=1 47%` vs `H=3 14%`, `p = 0.034`) and sections (`H=2` Herbal `36.4%` vs Balneo `12.0%`, `p = 0.0071`).
  4. **In sharp contrast, `s aiin` vs `saiin` obeys a strong positional constraint**: `saiin` is `40.4%` line-initial whereas `s aiin` is **`0.0%` line-initial** (`p = 0.000205`), allowing context-only prediction at **`BalAcc = 73.3%, AUC = 0.7475`**.
- **Interpretation**:
  - `X aiin` is **heterogeneous**: `or aiin` / `ar aiin` behave like scribe/section-dependent spacing fluctuations (or free juxtaposition of standalone `or`/`ar` + `aiin`), whereas `s aiin` vs `saiin` reflects a genuine line-position constraint (specifically, `saiin` is strongly preferred at line-initial position where `s` never detaches). Therefore, **blindly merging all `X aiin -> Xaiin` is NOT justified**.

---

## 2. Part 2: Same-Folio `Lev <= 1` Hapax Pairs vs Leak-Free `C8-H` OOF Null (`log Part 2`)

### 2.1 Macro Comparison & Within-Scribe Cross-Folio Local Enrichment (`log [2.1–2.2]`)
For every corpus-wide hapax (`TF == 1`), we count all `TF >= 2` words on the **same folio** at exact Levenshtein distance `1`, benchmarked against (a) 5 independent leak-free 5-fold OOF `C8-H` synthetic corpora and (b) 5 within-scribe (`$H`-fixed) cross-folio derangements:

| Dataset / Control | Hapax Types | Hapax w/ Same-Folio `Lev==1` | Share% | Total Pairs | Ratio vs Baseline |
|---|---:|---:|---:|---:|---:|
| **REAL (`P_body` canonical)** | **5,638** | **1,035** | **18.36%** | **1,443** | — |
| **REAL (`P_body` `words_lenient`)** | **5,708** | **1,054** | **18.47%** | **1,473** | `+0.11pp` (invariant) |
| REAL Cross-Folio (same `$H`, 5x) | 5,638 | — | `11.38 ± 0.33%` | `866.0 ± 38.6` | **Local Enr = `1.67x`** |
| **`C8-H` OOF Null (5 seeds)** | — | — | **`11.96 ± 0.57%`** | **`913.0 ± 49.6`** | **Real/`C8-H` = `1.58x`** |
| `C8-H` Cross-Folio (same `$H`, 5x) | — | — | `9.92 ± 0.22%` | — | `C8-H` Local Enr = `1.21x` |

- **Operation / Position / Slot Breakdown (`log [2.2]`)**:
  - Real exceeds `C8-H` across all three edit types: `SUB` (`674` vs `453.2 ± 30.6`, `1.49x`), `GEM` (`63` vs `37.6 ± 7.3`, `1.68x`, highest local enrichment **`2.11x`**), and `INDEL` (`706` vs `422.2 ± 16.8`, `1.67x`).
  - By word position, the excess over `C8-H` is strongest at word boundaries (`initial`: `1.76x`; `final`: `1.79x`) vs `interior` (`1.41x`).
  - By PCS slot, `Prefix_only` (`1.78x`, local enrichment `2.06x`), `Suffix_only` (`1.63x`, local enrichment `1.84x`), and `Core_only` (`1.50x`, local enrichment `1.70x`) are all elevated.

### 2.2 Specific Character Alternations vs `C8-H` OOF (BH-FDR) & Local Enrichment (`log [2.3–2.4]`)
Below are the key specific alternations tested against `C8-H` OOF (conservative combined SD $\sqrt{\mu_{C8} + \sigma_{C8}^2}$, Benjamini-Hochberg FDR $q$) and within-scribe cross-folio derangement (`LocEnr`, `Z_loc`):

| Alternation Pattern | Real (`Len`) | `C8-H` (5x) | `Real/C8-H` (`ShareR`) | `Z_c8` (`q_FDR`) | Cross-Fol `LocEnr` (`Z_loc`) | Examples (Real) |
|---|---:|---:|---:|---:|---:|---|
| **`SUB: s <-> y`** | **26** (26) | `8.0 ± 1.6` | **`3.25x`** (`2.06x`) | **`+5.55` (`8.3e-7`*)** | **`2.41x` (`+3.24`)** | — |
| **`GEM: i <-> ii`** | **16** (16) | `4.6 ± 2.6` | **`3.48x`** (`2.25x`) | **`+3.38` (`0.0044`*)** | **`3.08x` (`+4.45`)** | `aiil<->ail`, `aiiral<->airal` |
| **`INDEL: +/-y @final`** | **42** (43) | `21.2 ± 2.3` | **`1.98x`** (`1.10x`*) | **`+4.05`** (`0.0015`* all `y`) | **`1.58x` (`+2.77`)** | `ainy<->ain`, `che<->chey` |
| **`INDEL: +/-s @final`** | **21** (21) | `7.6 ± 3.1` | **`2.76x`** (`1.33x`*) | **`+3.21`** (`0.0015`* all `s`) | **`2.76x` (`+3.47`)** | `cheodys<->cheody`, `ckho<->ckhos` |
| **`INDEL: +/-o @initial`** | **37** (37) | `17.2 ± 4.6` | **`2.15x`** (`1.00x`*) | **`+3.20`** (`0.0149`* all `o`) | **`1.95x` (`+3.26`)** | `ithy<->oithy`, `kedal<->okedal` |
| **`SUB: a <-> o`** | **30** (29) | `15.4 ± 3.1` | **`1.95x`** (`1.23x`) | **`+2.91` (`0.0149`*)** | **`1.90x` (`+2.66`)** | `acthy<->octhy`, `akaiin<->okaiin` |
| `GEM: e <-> ee` | 23 (22) | `13.8 ± 2.0` | `1.67x` (`1.05x`) | `+2.17` (`0.0717`) | `1.85x` (`+2.05`) | `alkedy<->alkeedy`, `cheees<->chees` |
| `ch <-> sh` (`c<->s` bef `h`) | 18 (18) | `8.8 ± 4.6` | `2.05x` (`1.42x`*) | `+1.68` (`0.0778`*) | **`2.73x` (`+4.19`)** | `chotshy<->chotchy`, `kshaiin<->kchaiin` |
| `SUB: k <-> t` | 14 (14) | `10.2 ± 4.8` | `1.37x` (`0.88x`) | `+0.66` (`0.5439`) | **`3.33x` (`+3.60`)** | `cheoltain<->cheolkain`, `ckheor<->ctheor` |
| `SUB: e <-> o` | 21 (21) | `18.4 ± 5.2` | `1.14x` (`0.73x`) | `+0.39` (`0.7231`) | `1.38x` (`+1.17`) | `ekedy<->okedy`, `etar<->otar` |
| `INDEL: +/-q @initial` | 14 (14) | `12.6 ± 3.9` | `1.11x` (`0.68x`*) | `+0.27` (`0.8563`*) | `1.75x` (`+1.36`) | `okchod<->qokchod`, `qchar<->char` |

*(Note: `*` in `ShareR` / `q_FDR` columns refers to the position-pooled key row in `log [2.3]`.)*

- **Scribe Consistency (`log [2.5]`)**: Same-folio `Lev==1` hapax rates occur across all 5 scribes (`H=1: 14.5%`, `H=2: 19.8%`, `H=3: 21.6%`, `H=4: 14.7%`, `H=5: 13.5%`), confirming this is a corpus-wide phenomenon rather than an idiosyncrasy of a single hand.

### 2.3 Empirical Facts vs Interpretation (Part 2)
- **Empirical Facts**:
  1. Real Voynich exhibits **`1.58x` more same-folio `Lev==1` hapax pairs than leak-free `C8-H`** (`18.36%` vs `11.96%`) and **`1.67x` within-folio local enrichment** over same-scribe cross-folio derangements (`11.38%`), unchanged under `words_lenient` (`18.47%`).
  2. Only two character-level alternations show both >2x relative share enrichment (`ShareR > 2.0`) and strong FDR significance (`q < 0.005`) over `C8-H`: **`GEM: i <-> ii` (`3.48x`, `q=0.0044`, `LocEnr=3.08x`)** and **`SUB: s <-> y` (`3.25x`, `q=8.3e-7`, `LocEnr=2.41x`)**.
  3. Several hypothesized orthographic pairs (`q-` initial `1.11x`, `e<->o` `1.14x`, `k<->t` `1.37x`) do **not** significantly exceed `C8-H` counts once scribe-level slot statistics are controlled.
- **Interpretation**:
  - Same-folio `Lev==1` hapax pairs are **real local phenomena** beyond `C8-H`'s folio slot drift, combining (i) pure orthographic elongation (`i <-> ii`, and borderline `e <-> ee`), (ii) boundary affixation/inflectional-like alternations (`+/-y @final`, `+/-s @final`, `+/-o @initial`, `s <-> y`), and (iii) local stem/slot clustering.

---

## 3. Part 3: Normalization Rule Audit, Over-Normalization (Collision) Test & `v6.2` Specification (`log Part 3`)

### 3.1 High-Frequency Merge Collision Audit (`TF >= 10`, `log [3.1–3.2, 3.4]`)
To prevent over-normalization (merging distinct words), every candidate rule was audited on all merged `TF >= 10` word pairs against a **Random Distinct-Word Baseline** (`500` pairs: `CtxCos = 0.192`, `IllusJSD = 0.275`, `PosJSD = 0.155`), and tested for **Clean Object Label (`1,034` tok) -> `P_body` vocabulary match rate** vs `C8-H` false-match inflation (`log [3.3]`):

| Candidate Rule | `P_body` Types (`Comp%`) | Merged `TF>=10` Pairs | Mean `CtxCos` (↑ better) | Mean `IllusJSD` (↓ better) | Mean `PosJSD` (↓ better) | `Lbl -> Real%` (`Len%`) | `Lbl -> C8-H%` | `Real - C8H` Gap | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Raw (No Norm)** | 7,886 (0.0%) | — | — | — | — | `53.38%` (`53.28%`) | `52.09%` | **`+1.30pp`** | **Primary (`v6.2`)** |
| **`ii+ -> i` (`Tier 1A`)** | 7,635 (**3.2%**) | 27 | **0.410** | 0.097 | **0.036** | `54.45%` (`54.34%`) | `52.88%` | **`+1.57pp`** | **Tier 1A (Safest)** |
| **`ee+ -> e`** | 7,353 (6.8%) | 41 | 0.289 | 0.101 | 0.045 | `54.64%` (`54.54%`) | `53.73%` | `+0.91pp` | **Tier 1B (w/ `ii`)** |
| **`ii+->i, ee+->e` (`Tier 1B`)** | 7,097 (**10.0%**) | 68 | 0.337 | 0.099 | 0.041 | `55.71%` (`55.60%`) | `54.49%` | **`+1.22pp`** | **Tier 1B (Standard)** |
| `sh -> ch` | 7,260 (7.9%) | 43 | 0.343 | 0.090 | 0.040 | `54.16%` (`54.05%`) | `53.33%` | `+0.83pp` | Tier 2 (Sens. only) |
| `k -> t` | 7,209 (8.6%) | 78 | 0.339 | 0.080 | 0.042 | `55.42%` (`55.31%`) | `55.44%` | **`-0.02pp`** | **REJECT (Collision)** |
| `a -> o` | 7,210 (8.6%) | 44 | 0.374 | **0.190** | 0.060 | `59.57%` (`59.46%`) | `57.66%` | `+1.91pp` | **REJECT (Genre mix)** |
| `qo- -> o-` | 7,485 (5.1%) | 58 | 0.327 | 0.094 | 0.038 | `54.45%` (`54.34%`) | `53.95%` | **`+0.50pp`** | **REJECT (Kills PoS)** |
| `-y -> ""` | 7,415 (6.0%) | 12 | 0.328 | 0.101 | **0.096** | `58.03%` (`57.92%`) | `56.79%` | `+1.24pp` | **REJECT (Kills morph)** |

### 3.2 Spotlight Evidence on Individual High-Frequency Pairs (`log [3.4]`)
- **Why `Tier 1` (`ii+ -> i` and `ee+ -> e`) is empirically safe**:
  - `daiin (752) / dain (190)`: **`CtxCos = 0.927`**, `IllusJSD = 0.042`, `PosJSD = 0.003`.
  - `qokeedy (302) / qokedy (268)`: **`CtxCos = 0.814`**, `IllusJSD = 0.057`, `PosJSD = 0.003`.
  - `qokaiin (260) / qokain (277)`: **`CtxCos = 0.793`**, `IllusJSD = 0.070`, `PosJSD = 0.001`.
  - `cheedy / chedy` (`0.589`), `sheedy / shedy` (`0.588`), `okaiin / okain` (`0.592`) all share near-identical genre and line-position profiles (`PosJSD <= 0.025`).
- **Why `Tier 3` rules cause false merges (over-normalization)**:
  - **`a -> o`**: merges `chol (321) / chal (40)` whose context similarity is **`0.231`** (near random distinct-word `0.192`) and genre divergence is **`IllusJSD = 0.321`** (worse than random `0.275`!), plus `ol / al` (`IllusJSD = 0.190`) and `or / ar` (`IllusJSD = 0.157`).
  - **`-y -> ""`**: merges `chedy (432) / ched (11)` (`CtxCos = 0.21`) and `shedy (364) / shed (14)` (`CtxCos = 0.22`), destroying boundary morphology (`PosJSD = 0.096`).
  - **`k -> t`**: inflates `C8-H` false label matches to `55.44%`, erasing the entire `Real - C8-H` advantage (`+1.30pp -> -0.02pp`).
  - **`qo- -> o-`**: erases the primary label-vs-body grammatical contrast established in `v6.0` (`qo- = 0.0%` in pharma labels vs `15.3%` in body) and cuts `Real - C8-H` gap from `+1.30pp` to `+0.50pp`.
  - **`sh -> ch`**: although `chedy/shedy` has high `CtxCos = 0.780`, `v6.0` proved `ch/(ch+sh)` shifts by `15.8pp` across genres within Scribe 2 (`72.7%` Herbal vs `56.9%` Balneo), so merging `sh -> ch` is restricted to **Tier 2 sensitivity checks only**.

---

## 4. Finalized Normalization Protocol Passed to Stage 3 (`v6.2` Gate)

For `v6.2` (Label vs Body Referential Link & Part-of-Speech Differentiation Gate), every matching test (`Test B` same-folio link & `Test C` cross-section pharma-herbal-recipe link) will run on **3 strictly nested, leak-free representations** (each cross-checked with `words_lenient` and `C8-H` negative controls):

1. **`Raw` (Primary Exact Match)**: Zero string transformation (`7,886` body types; `821` clean label types).
2. **`Tier 1A` (Highest-Purity Orthographic Normalization)**: `re.sub(r'i{2,}', 'i', w)` only (`3.2%` type compression; `C8-H` `3.48x` FDR-significant; maximizes `Real - C8-H` label match gap to `+1.57pp`).
3. **`Tier 1B` (Standard Orthographic Elongation Normalization)**: `re.sub(r'i{2,}', 'i', w)` + `re.sub(r'e{2,}', 'e', w)` (`10.0%` type compression; merges `daiin/dain`, `qokeedy/qokedy`, `qokaiin/qokain` while preserving `a/o`, `k/t`, `ch/sh`, `qo-`, `-y`, and `X aiin` distinctions).

- **Explicitly Prohibited in `v6.2` Primary Tests**: `a -> o`, `k -> t`, `qo- -> o-`, `-y -> ""`, and blind `X aiin -> Xaiin` merging.
