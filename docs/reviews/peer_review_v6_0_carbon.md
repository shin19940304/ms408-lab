# Independent Third-Party Peer Review & Adversarial Verification Report: Phase `v6.0` (`Carbon` Audit)

- **Reviewed Target**:
  - Parser: [`voynich_parser_v6.py`](voynich_parser_v6.py) (upgraded in-place to `v6.0r` post-audit)
  - Analysis Script & Log: [`analyze_v6_0_hand_vs_section.py`](analyze_v6_0_hand_vs_section.py) / [`logs/run_v6_0_hand_vs_section.log`](logs/run_v6_0_hand_vs_section.log)
  - Report: [`voynich_v6_0_hand_vs_section_report.md`](voynich_v6_0_hand_vs_section_report.md)
- **Independent Verification Script & Log**:
  - [`audit_v6_0_carbon_review.py`](audit_v6_0_carbon_review.py) / [`logs/run_v6_0_carbon_audit.log`](logs/run_v6_0_carbon_audit.log) (`21.3s`, `SEED = 42`, `Python 3.12.16`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`)
- **Overall Verdict**: **CONDITIONAL PASS (All 3 Empirical Claims Confirmed Under Adversarial Stress-Tests; 4 IVTFF Non-Body Taxonomy Bugs Fixed in `voynich_parser_v6.py` `v6.0r` Prior to `v6.1`/`v6.2`)**

---

## 1. Reproducibility & 1-to-1 Numerical Audit

1. **Exact Log-to-Report Identity**: Every table entry, Z-score, AUC, percentage, and top-feature weight in [`voynich_v6_0_hand_vs_section_report.md`](voynich_v6_0_hand_vs_section_report.md) matches [`logs/run_v6_0_hand_vs_section.log`](logs/run_v6_0_hand_vs_section.log) 1-to-1.
2. **`P_body` Backward Compatibility**: `category == 'P_body'` reproduces `v4.3–v5.6` canonical `parse_corpus('ZL3b-n.txt')` with **100% line-for-line and token-for-token identity** (`204` folios, `3,996` lines, `31,893` tokens, `7,886` types), while fixing `$H=@` on `f115r`.
3. **Zero Train/Test Leakage in `Part 3`**: Code inspection of `build_and_gen_c8_conditioned` and `eval_c8_cond_leakfree_5fold` confirms that `tr_lines` and `te_lines` are partitioned strictly at the folio level inside each of the 5 CV folds before fitting `valid_char3`, `lex_bigrams`, slot distributions, or TF-IDF vectorizers. `te_fols` has zero contact prior to final scoring.

---

## 2. Issues Identified & Remediated (`voynich_parser_v6.py` -> `v6.0r`)

### Issue 1 (CRITICAL for `v6.2`, Fixed in `v6.0r`): 4 IVTFF 2.0 Taxonomy Contaminations in Non-Body Loci
While `P_body` was exact, the coarse 7-bucket classifier in `v6.0` introduced four structural contaminations across the newly parsed `4,103` non-body tokens (`logs/run_v6_0_carbon_audit.log [AUDIT 1]`):

| Subtype (`v6.0r`) | Lines | Tokens | `1-Char%` | Defect in `v6.0` Coarse Bucketing | Fix in `v6.0r` |
|---|---:|---:|---:|---|---|
| `Lc_pharma_jar` (`@Lc`, `+Lc`) | 35 | 35 | 0.0% | Dumped into `L_other_label`; `Lf` was mislabeled "jar/root" | Separated as true **Pharmaceutical apothecary jar/container labels** (mean len `7.00`), distinct from `@Lf` plant/root labels (`198` tok, mean len `5.87`) |
| `L0_1char_key_seq` (`@L0/*L0/=L0`) | 68 | 68 | **100.0%** | Mixed into `L_other_label`, causing `o(12), s(12), y(10), d(7)` to appear as "top label words" | Isolated vertical marginal key columns (`f49v`, `f66r`, `f75v`); excluded from `is_clean_object_label` |
| `L0_non_voynich_note` & `Lx_extraneous` | 4 | 10 | 0.0% | Included `f2r.15` (`ios.an.on`) and `f17r/f66r` extraneous marginalia in `L_other_label` | Isolated and excluded from `is_clean_object_label` (`1,112 -> 1,034` clean object-label tokens) |
| `Cc_1char_key_ring` (`f57v.3`, `f57v.5`) | 2 | 88 | **92.0%** | Mixed `f57v`'s 4-fold single-letter key rings (`o l d r v x k m...`) into `C_circular` | Isolated from `Cc_circular_prose` (`2,047` tok) |
| `Ln_balneo_nymph` / `Lt_balneo_tube` / `Lsa_astro_star` / `Lp_herbal_plant` | 194 | 209 | 1.0% | Merged together inside `L_other_label` | Explicitly separated by IVTFF 2.0 domain tag |
| `Pb_diagram_block` (`@Pb/+Pb/*Pb`) | 133 | 528 | 0.8% | Misnamed `Pb_bottom` ("Bottom/marginal lines") | Documented per IVTFF 2.0 (`f67r2`, `fRos`) as **blocked short diagram paragraphs** |

### Issue 2 (MODERATE, Documented & Added to `v6.0r`): Asymmetric Silent Token Drop in `clean_voynich_v4`
- `clean_voynich_v4` rejects any token containing EVA plume `'` (e.g., `{c'y}`, `qo'ky`) or single-character uncertainty (`<!10:30>otar?`, `dararda[?:]`).
- Empirical audit (`[AUDIT 1.2]`) shows the silent drop rate is **`0.50%` (`160 / 32,053`)** in `P_body`, **`1.38%` (`42 / 3,033`)** in `Circ/Rad/Pb`, and **`2.28%` (`26 / 1,138`, `4.5x` higher)** in `Labels`.
- **Remediation**: `voynich_parser_v6.py` (`v6.0r`) retains `words` (`clean_voynich_v4`) as primary for strict comparability and exposes `words_lenient` (`clean_voynich_lenient`) for mandatory sensitivity checks in `v6.1` and `v6.2`.

### Issue 3 (MODERATE, Methodological Correction for `Part 2`): Raw Accuracy Inflation & Pooled-Pair Rank Bias Under Severe Class Imbalance
1. **Imbalanced Raw Accuracy vs Balanced Accuracy (`[AUDIT 2.3]`)**:
   - On `20v6` folio splits (`76.9%` majority baseline), `v6.0` reported `RawAcc = 80.8%` even when `AUC = 0.6250` (`PURE $H #2: Hand 2 vs Hand 5`). Under **Balanced Accuracy**, `Hand 2 vs Hand 5` is **`58.3%`** (`Hand 2 vs Hand 3`: `BalAcc = 58.3%` at threshold `0.5` vs `AUC = 0.9917`; `H=3 Stars(22) vs Herbal(6)`: `BalAcc = 66.7%` vs `AUC = 1.0000`). Future imbalanced folio classifiers must report **AUC and Balanced Accuracy**.
2. **Pooled-Pair Frequency Filter in `Top-30` & `Mid 5–30` (`[AUDIT 2.3]`)**:
   - `v6.0` defined `Top-30` and `Mid 5–30` on `(fa + fb)` pooled, allowing `H3_Stars` (`9,604` tok) to dominate `H3_Herbal` (`500` tok) `19.2 : 1`.
   - Re-evaluating with **corpus-wide fixed frequency strata (`GlobalTop30` vs `GlobalMid 15..80`)** sharpens the scientific conclusion:
     - **Pure `$I` (`H=3` Stars vs Herbal)** shifts **both** `GlobalTop30` (`Z = +9.4`) and `GlobalMid` (`Z = +12.4`).
     - **Pure `$H` (`I=H, L=B`)** becomes **non-significant on `GlobalTop30`** (`H2 vs H3: Z = +1.4`; `H3 vs H5: Z = +0.6`; `H2 vs H5: Z = +2.0`) while remaining significant on `GlobalMid` (`Z = +3.5, +3.4`).

### Issue 4 (MINOR / Paleographic Context): Davis `$H=1` vs Currier `$C=4` on Pharmaceutical (`$I=P`)
- Header audit (`[AUDIT 5]`) and `ZL3b-n.txt` comments confirm that while Lisa Fagin Davis (2020) assigns all 16 `$I=P` folios to Scribe 1 (`$H=1`), Currier (1976) recorded `$C=4` on `f88r/f88v` (vs `$C=1` on early Herbal-A).
- Conversely, Scribe 2 (`$H=2`) across Herbal-B (`20` folios) and Balneological (`19` folios) is paleographically undisputed across both Currier and Davis, and aligns with Bowern & Lindemann (2021) on within-language topic/genre differentiation. Reports should note the Davis-vs-Currier distinction on `$I=P`.

---

## 3. Adversarial Stress-Tests of `v6.0`'s Core Scientific Claims

### 3.1 Stress-Test A (`Part 2`): Do `$I` Genre Shifts Survive `P2+` Line-Interior Restriction and Equalized Folio-Length Subsampling?
To rule out line-length, paragraph-start (`P1`), line-initial/final boundary, `<->` figure-interrupt, and token-count (`110` vs `303` tok/folio) confounds (`[AUDIT 2.1–2.2]`):
- **Strictly `P2+` Line-Interior, Non-`<->`-Adjacent Tokens Only**:
  - `H=2, L=B` Herbal (`1,250` tok) vs Balneo (`3,700` tok): **`Word JSD = 0.4679 (Z = +24.0, p = 0.0010)`**, **`BalAcc = 100.0%, AUC = 1.0000`**; interior `qo-` **`10.6% vs 27.5%`**, `-edy` **`15.5% vs 29.9%`**, `-aiin` **`12.5% vs 6.6%`**, `-ol/al` **`8.1% vs 15.6%`**, `ch/(ch+sh)` **`76.4% vs 56.3%`**.
  - `H=1, L=A` Herbal (`3,416` tok) vs Pharma (`1,324` tok): **`Word JSD = 0.4756 (Z = +5.2, p = 0.0010)`**, **`BalAcc = 88.0%, AUC = 0.9829`**.
- **Equalized `k = 80` Tokens/Folio Subsampling**:
  - `H=2` Herbal vs Balneo (`19v19` folios): **`Z = +17.1 (p = 0.0010), BalAcc = 97.4%, AUC = 1.0000`**.
  - `H=1` Herbal vs Pharma (`44v15` folios): **`Z = +8.8 (p = 0.0010), BalAcc = 77.7%, AUC = 0.9212`**.
- **Verdict**: **`Part 2` CONFIRMED 100%**. The within-scribe genre shift is completely invariant to line-boundary and folio-length controls.

### 3.2 Stress-Test B (`Part 3`): Single-Stratum Homogeneous Discriminator (`H=1, I=H, L=A` Only, 95 Folios)
To test whether `v6.0 Part 3`'s `~92%` wall was an artifact of fitting one global linear classifier across heterogeneous strata, Carbon ran a strictly leak-free 5-fold CV inside **`H=1, I=H, L=A` alone (`95` folios — zero `$H`, `$I`, or `$L` variance)** (`[AUDIT 3.1]`):
- **`word_bigram` drops to `58.9%` (`AUC = 0.6000`)** — demonstrating that within a homogeneous scribe-and-genre stratum, `C8` nearly solves word-pair sequence transitions!
- **`char3` (`86.3% / AUC = 0.9698`) and `combined` (`84.7% / AUC = 0.9733`) remain highly separable**, driven by the exact same word-internal residuals (`REAL+`: `dy, sho, c3:^sh`; `SYN+`: `dchy, c3:^dc, c3:dch, oaiin`).
- Also confirmed why `C8-HI` overshot `TF2_Z` (`+12.74` vs Real `+4.95`): keeping `fol_slot_alpha = 0.85` and `p_lex_reuse = 0.015` on 7 narrow strata double-counts lexical restriction against Real Voynich's `2.59%` 1-folio `TF=2` rate (`[AUDIT 3.2]`). **`C8-H` is validated as the primary baseline for `v6.1–v6.2`**.

### 3.3 Stress-Test C (`Part 4`): Pre-`v6.2` Check of Line-Position & Scribe Confounds on Labels (`[AUDIT 4]`)
`v6.0 Section 4.2` cautioned that label morphology (`qo- = 0.0%`, `o- = 51–70%`, `Func10 = 0.0%`) might merely reflect line-initial/line-final position or scribe habits. Testing labels directly against **same-scribe, same-section `P2+` Line-Initial and Line-Final body words** proves that **position and scribe do NOT explain the label shift**:

| Scribe & Domain | Stratum | Tokens | Mean Len | `qo-` % | `o-` % | `-aiin` % | `Func10%` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`H=1` Pharma (`I=P`)** | **Jar Labels (`@Lc`)** | **35** | **7.00** | **0.0%** | **51.4%** | **0.0%** | **0.0%** |
| **`H=1` Pharma (`I=P`)** | **Plant/Root Labels (`@Lf`)** | **198** | **5.87** | **0.0%** | **51.0%** | **2.5%** | **0.0%** |
| `H=1` Pharma (`I=P`) | Body `P2+` Line-Initial | 180 | 5.57 | 11.7% | 11.1% | 16.7% | 9.4% |
| `H=1` Pharma (`I=P`) | Body `P2+` Line-Final | 180 | 5.69 | 6.1% | 23.9% | 10.0% | 3.3% |
| **`H=2` Balneo (`I=B`)** | **Nymph Labels (`@Ln`)** | **63** | **5.17** | **3.2%** | **54.0%** | **1.6%** | **1.6%** |
| **`H=2` Balneo (`I=B`)** | **Tube Labels (`@Lt`)** | **52** | **5.90** | **1.9%** | **71.2%** | **3.8%** | **1.9%** |
| `H=2` Balneo (`I=B`) | Body `P2+` Line-Initial | 636 | 5.68 | **25.9%** | 8.0% | 8.6% | 9.7% |
| `H=2` Balneo (`I=B`) | Body `P2+` Line-Final | 636 | 5.05 | **15.9%** | 25.3% | 4.4% | 9.0% |
| **`H=4` Diagrams** | **Zodiac Labels (`@Lz`)** | **328** | **5.89** | **0.3%** | **69.8%** | **6.1%** | **0.9%** |
| **`H=4` Diagrams** | **Astro/Star Labels (`@Ls/@La`)** | **90** | **6.09** | **1.1%** | **61.1%** | **4.4%** | **2.2%** |
| `H=4` Diagrams | Body Paragraphs (`P_body`) | 351 | 5.16 | 7.7% | 15.1% | 8.5% | 6.0% |

- **Empirical Fact**: Across **all three scribes (`H=1`, `H=2`, `H=4`)**, including Balneological `H=2` where body line-initial `qo-` is `25.9%` (`o-` is `8.0%`), switching from body lines to figure labels on the **exact same pages by the exact same scribe** collapses `qo-` (`25.9% -> 1.9%–3.2%`), collapses `Func10` (`9.7% -> 1.6%–1.9%`), and surges `o-` (`8.0%–25.3% -> 54.0%–71.2%`).

---

## 4. Gate Decision & Mandatory Protocol for `v6.1` and `v6.2`

- **`v6.0` Gate Status**: **APPROVED TO PROCEED TO `v6.1`**.
- **Mandatory Rules Moving Forward**:
  1. Use `voynich_parser_v6.py` (`v6.0r`) `subtype` and `is_clean_object_label == True` (`1,034` tokens), keeping `@Lc` (jars, `35` tok) and `@Lf` (roots/leaves, `198` tok) separate and excluding 1-char marginal key sequences (`68` tok), `f57v` key rings (`88` tok), `Lx`, and `f2r.15`.
  2. Run a secondary sensitivity check with `words_lenient` whenever matching labels to body text so plume/uncertainty tokens (`2.28%` of labels) are not missed.
  3. Report **Balanced Accuracy + AUC** on imbalanced folio splits and use **`C8-H`** as the primary negative control generator for `v6.1` (`X aiin` space-splits & `Lev <= 1` same-folio hapax pairs).
