# Independent Third-Party Peer Review & Adversarial Verification Report: Phase `v6.2` (`Carbon` Audit)

- **Reviewed Target**:
  - Parser: [`voynich_parser_v6.py`](voynich_parser_v6.py) (patched in `v6.2r` so `has_star_marker` captures all `292 / 292` starred recipe paragraphs in `$I=S` including mid-page `+P0 <%>`)
  - Analysis Script & Log: [`analyze_v6_2_label_body_link_gate.py`](analyze_v6_2_label_body_link_gate.py) / [`logs/run_v6_2_label_body_link_gate.log`](logs/run_v6_2_label_body_link_gate.log)
  - Academic & Broadsheet Reports: [`voynich_v6_2_label_body_link_gate_report.md`](voynich_v6_2_label_body_link_gate_report.md) / [`reports/voynich_news_v6_2.html`](reports/voynich_news_v6_2.html)
- **Independent Adversarial Verification Script & Log**:
  - [`audit_v6_2_carbon_review.py`](audit_v6_2_carbon_review.py) / [`logs/run_v6_2_carbon_audit.log`](logs/run_v6_2_carbon_audit.log) (`577.1s`, `SEED = 42`, `Python 3.12.16`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, read-only on `ZL3b-n.txt`)
- **Overall Gate Verdict**: **CONDITIONAL PASS -> GATE APPROVED FOR `v6.3` ROUTE B (All 3 Core Conclusions Survive 6 Adversarial Stress-Tests; 3 Methodological Bugs & 1-to-1 Reporting Discrepancies Remediated and Recalibrated)**

---

## 1. Reproducibility & 1-to-1 Numerical Audit (`[AUDIT 0]`)

1. **Exact Log-to-Report Cross-Check & Remediations**:
   - **Fixed Stale `TF-Matched Non-Label` Baseline in `voynich_v6_2_label_body_link_gate_report.md`**: Lines 19 and 92 originally cited `LineFin = 8.42%, P1_pos0 = 0.75%, LineInit = 9.96%` whereas `logs/run_v6_2_label_body_link_gate.log:212` outputs **`LineFin = 8.29%, P1_pos0 = 0.77%, LineInit = 10.09%, LineInt = 81.62%` (`Tok = 8,257`)**. Updated to exact 1-to-1 log parity.
   - **Fixed Precision & Stratum Labels in `reports/voynich_news_v6_2.html`**: Clarified `45f` quire-locked (`p = 0.1914`) vs `46f` unlocked (`p = 0.0732`), explicit stratum tags on secondary p-values, `156` (`H=1`, 95f) vs `217` (all `128f`) Herbal `P1_pos0` types, `Raw`-only labeling on row `COMB_ALL (845 typ)`, and exact 2-decimal precision for `@Lsa -> I=S[L=A]` (`17/89 = 19.10%` vs `C8-H` 5-seed `[8, 5, 8, 7, 6]`, mean `6.80/89 = 7.64%`, gap **`+11.46pp`**; `[AUDIT 0.C]`).
2. **Full Single-Log Provenance Recorded (`[AUDIT 0.A–0.B]`)**:
   - Logged all **`36`** canonically empty loci (`34` in `L_*` label categories) -> **`26`** non-empty under `clean_voynich_lenient` -> **`24`** clean object-label loci (`+24` rescued tokens, listed verbatim in `logs/run_v6_2_carbon_audit.log:15–38`).
   - Logged Scribe 3 (`$H=3`) `P_body` language split verbatim: `$L=A` (`2` folios: `f58r, f58v`, **`687` tokens**), `$L=B` (`28` folios, **`10,104` tokens**), `$L=None` (`1` folio: `f65v`, **`42` tokens**).
3. **Latent Parser Fix (`voynich_parser_v6.py`)**:
   - In `ZL3b-n.txt`, mid-page starred recipe paragraphs use `+P0` with `<%>` (`264` lines) rather than `@P0` (`25` lines) or `*P0` (`3` lines). While `v6.2` correctly used `is_para_start` (`292` paragraphs), `has_star_marker` previously matched only `28 / 292`. Updated `has_star_marker` in `voynich_parser_v6.py` (`292 / 292` verified, `100%` backward-compatible with `v4.3–v6.1`) and added `is_top_locus`.

---

## 2. Three Methodological Flaws Identified in `v6.2` & Their Adversarial Resolution

### Issue 1 (CRITICAL — Test A): Scribe Base-Rate Confound in Headline `POOLED` Classifier & Post-Drawing (`after-<->`) Equivalence Check (`[AUDIT 1]`)

- **Defect Identified**:
  1. `v6.2 [A.4]` pooled three strata with strongly inverted label-to-body ratios: `H=4 Diagrams` (`658` labels / `70` `P2+` body = **`90.4%` label**; `86` body before fixing an omitted `not is_para_start` filter on `H=4`), `H=1, I=P` (`233 / 359` = **`39.4%` label**), and `H=2, I=B` (`115 / 1,272` = **`8.3%` label**). Evaluating a **0-character Hand-ID-Only Dummy** (`P(y=1 \mid \$H)`) under the exact same 5-fold `GroupKFold` yields **`BalAcc = 81.3%, AUC = 0.8673`** (`80.7% / 0.8726` `P2+`-consistent) — matching `v6.2`'s headline `POOLED` classifier (`79.4% / 0.8757`) without reading a single character!
  2. `GroupKFold(groups=word)` evaluated un-deduplicated token lists containing shared surface types (`16`, `38`, and `11` shared types across label and body) and allowed stem cousins (`otaly` vs `otaldy`) across folds.
  3. `v6.2` did not compare object labels against **post-illustration (`after-<->`) `P_body` words**, even though `v4.5` showed `ok-/ot-` surges immediately after inline figure breaks.

- **Adversarial Resolution (`[AUDIT 1.2–1.3]`)**:
  1. **De-Confounded Mutually-Exclusive Type & Core-Disjoint `GroupKFold` (`groups = get_core(w)`)**:

| Stratum (`P2+` Init/Fin Body) | Exclusive Types (`Lbl / Body`, Shared Removed) | Core-Disjoint Full (`BalAcc / AUC`) | Length-Matched Core-Disjoint (`BalAcc / AUC`) | Prefix-Stripped Stem (`BalAcc / AUC`) |
|---|---:|---:|---:|---:|
| `H=1, I=P` (Pharma) | `202 / 259` (`shr=16`) | **`69.6% / 0.7648`** | `69.7% / 0.7645` | `62.1% / 0.6565` |
| `H=2, I=B` (Balneo) | `68 / 576` (`shr=38`) | **`72.3% / 0.8847`** | `78.3% / 0.8681` | `62.8% / 0.7411` |
| `H=4` (Diagrams) | `534 / 52` (`shr=11`) | **`70.1% / 0.7452`** | `65.5% / 0.7063` | `55.9% / 0.5698` |
| **3-Hand Macro-Mean** | *(zero `$H` confound)* | **`70.7% / 0.7982`** | — | — |
| **1:1 Stratum-Balanced Pool** | `310 / 308` (`Dummy AUC = 0.5000`) | **`71.2% / 0.7643`** | — | — |

  2. **Post-Drawing (`after-<->`) & Non-Margin Calligraphic Hierarchy (`[AUDIT 1.3]`)**:
     - Across all `744` `P_body` tokens immediately right of `<->`, `qo-` drops (`10.5%` before `<->` -> **`3.1%`** after `<->`) and `all_o-` rises (`16.2% -> 24.5%`; `R_radial = 36.3%`; `Cc_circular = 44.1%`); in the tiny `H=1, I=P` subset (`N = 25` `after-<->` tokens), `all_o-` reaches `52.0%` (`ok- = 28.0%, qo- = 4.0%`).
     - **However, object labels are significantly more specialized than `after-<->` body words**: against all Scribe 1 `after-<->` body tokens (`N = 520`, `all_o- = 21.2%, y- = 12.5%, Func10 = 7.7%, Len = 5.08, OOV_Int = 31.3%`), `@Lf` (`N = 198`) has **`51.5% all_o-` (`p = 9.33e-15`)**, **`4.5% y-` (`p = 0.0014`)**, **`0.0% Func10` (`p = 2.01e-06`)**, and **`59.1% OOV_Int`**; `@Lc` jars (`N = 35`) have **`Len = 7.00` (`p = 1.17e-09`)** and **`94.3% OOV_Int` (`p = 5.3e-14`)**. In Scribe 2 (`H=2, I=B`), `@Ln/@Lt` (`55.6% / 71.2% all_o-`, `1.6% / 1.9% Func10`) likewise sharply exceed `H=2, I=B` `after-<->` (`27.1% all_o-, 10.2% qo-, 15.3% Func10`).
     - **Refined Test A Conclusion**: Test A remains **solidly POSITIVE (`Macro-AUC = 0.7982`, Core-Disjoint)**, and reveals a unified structural continuum from running paragraph text -> post-illustration (`after-<->`) / circular / radial restarts -> dedicated `o-/ok-/ot-` object labels -> `94%`-OOV container labels (`@Lc`).

---

### Issue 2 (CRITICAL — Test B): Power Curve Inflation Bugs & Folio-Size Covariance Bias (`[AUDIT 2–3]`)

- **Defects Identified**:
  1. `v6.2 [B.5]` planted synthetic hits onto the **unshuffled real folio alignment** (already at `Z = +1.52 / +1.54` on `COMBINED_ALL_PROSE`) rather than permuting `prose_sets` under $H_0$ on each trial, and **`83.0%` (`645 / 777`)** of candidate planted label strings had `strDF == 0` (Body-OOV), turning planted items into noiseless `strDF = 1` maximum-IDF spikes.
  2. Because larger foldouts carry both more labels and larger prose vocabularies (`Pearson r = +0.436` in `B1`, `+0.593` in `B3`), the pure size product $|U_L(f)| \cdot |U_B(f)|$ alone produces **`Z = +1.63` (`B1`) and `Z = +1.94` (`B3`)** under naive folio permutation (`[AUDIT 3.1]`), while unweighted per-folio hit rate gave nominal `p = 0.0443` in `B2_Balneo` (`BH-FDR q = 0.1772`).

- **Adversarial Resolution (`[AUDIT 2 & 3]`)**:
  1. **Recalibrated $H_0$-Permuted & Attested-Vocabulary Power Curve (`200` trials × `1,000` perms, `rho = 0%` Type-I verified at `2%–9%`)**:

| Stratum | `MDLR@80%` Regime A (Any Attested `strDF`, `Typ / IDF`) | Power at `rho = 2%` (`Typ / IDF`) | Power at `rho = 5%` (`Typ / IDF`) | `MDLR@80%` Regime B (`strDF <= 3` Content Words, `Typ / IDF`) |
|---|---|---|---|---|
| `B1_Pharma` (`15f`) | **`<= 5% / <= 5%`** | `38% / 62%` | **`94% / 98%`** | **`<= 5% / <= 5%`** (`2%: 45%/75%`, `5%: 100%/100%`) |
| `B2_Balneo` (`11f`) | **`<= 10% / <= 8%`** | `12% / 20%` | `37% / 55%` (`8%: 76%/90%`) | **`<= 8% / <= 5%`** (`5%: 64%/85%`, `8%: 94%/100%`) |
| `B3_Zodiac` (`12f`) | **`<= 5% / <= 5%`** | `39% / 56%` | **`100% / 100%`** | **`<= 5% / <= 5%`** (`2%: 48%/65%`, `5%: 100%/100%`) |
| `COMBINED_PBODY` (`31f`) | **`<= 5% / <= 5%`** | `55% / 66%` | **`100% / 100%`** | **`<= 5% / <= 2%`** (`2%: 76%/92%`, `5%: 100%/100%`) |
| `COMBINED_ALL` (`46f`) | **`<= 5% / <= 2%`** | `68% / 84%` | **`100% / 100%`** | **`<= 2% / <= 2%`** (`2%: 84%/96%`, `5%: 100%/100%`) |
| **`COMBINED_QLOCK` (`45f`)** | **`<= 5% / <= 2%`** | `68% / 85%` | **`100% / 100%`** | **`<= 5% / <= 2%`** (`2%: 74%/91%`, `5%: 100%/100%`) |

  2. **Exact Fixed-Marginals Bipartite Curveball Null (`10,000` samples; preserves every folio's exact `|U_B(f)|` AND every word's exact `strDF(w)`)**:
     - Once folio-size covariance is eliminated via Curveball, **every single stratum and combined pool moves even closer to chance**:
       - `B1_Pharma (15f)`: `TypHit 5.65% vs 5.79% (Z = -0.12, p = 0.6201)`, `IDF p = 0.3042`
       - `B2_Balneo (11f)`: `TypHit 20.18% vs 17.90% (Z = +0.96, p = 0.2190)`, `IDF p = 0.2357` (unweighted `p = 0.0492`, `BH-FDR q = 0.2460`)
       - `B3_Zodiac (12f)`: `TypHit 6.92% vs 5.61% (Z = +1.30, p = 0.1265)`, `IDF p = 0.1528`
       - `COMBINED_ALL (46f)`: `TypHit 8.05% vs 7.33% (Z = +1.13, p = 0.1514)`, `IDF p = 0.1108` (confirming `v6.2`'s borderline `p = 0.0644` was size-covariance inflation!)
       - **`COMBINED_QLOCK (45f)`**: **`TypHit 7.90% vs 7.58% (Z = +0.53, p = 0.3315)`, `IDF 0.047 vs 0.044 (Z = +0.55, p = 0.2854)`**.

---

### Issue 3 (MAJOR — Tests B & C): Codicological Units (Facing Openings, Bifolios, Unlabeled Prose Folios, 10-Sign Merged Zodiac) & Slot-Prefix-Stripped Stem Matching (`[AUDIT 4–6]`)

- **Adversarial Challenges Tested**:
  1. Did `v6.2 [B.4]` miss physical links across **facing openings (`verso[t] <-> recto[t+1]`)**, **unfolded foldout sides (`f89`, `f101`, `f102`)**, **conjoint bifolios (`$Q, $B`)**, **unlabeled target prose folios (`f101r` in `I=P`; 8 unlabeled `I=B` folios + `f76r` in `Quire M`)**, or **2-page split Zodiac signs (Aries `f70v1+f71r`, Taurus `f71v+f72r1`)**?
  2. Did obligatory slot prefixes (`58.6% o-/ok-/ot-` on labels vs `85.0% p/f/t/k-` on `P1_pos0` and `qo-/ch-/sh-` in body) mechanically mask a real **lexical stem link** in Test B or Test C?

- **Empirical Results (`[AUDIT 4, 5, 6]`)**:
  1. **True Codicological Units (`[AUDIT 4.1]`, `10,000` perms including all unlabeled prose folios)**:
     - **True Facing Openings (`v[t] <-> r[t+1]`)**: Null in every section (`Pharma: 2.78% vs 4.08%, p = 0.8638`; `Balneo: 20.18% vs 19.42%, p = 0.4454`; `Zodiac: 4.41% vs 6.94%, p = 0.9340`).
     - **Unfolded Foldout Sides & Conjoint Bifolios `($Q, $B)`**: Null in every section (`p = 0.2332–0.8955`).
     - **Same-Leaf `r <-> v`**: Null in Balneo (`18.42% vs 19.46%, p = 0.7380`) and Zodiac (`7.63% vs 8.67%, p = 0.8400`); Pharma shows `9.13% vs 7.06%` (`p = 0.0389` quire-locked, driven by repeated common `o-` types like `okol` across multi-panel foldouts), which is **non-significant after multiple-testing correction across the 15 codicological tests (`minimum BH-FDR q = 0.3495` unlocked, `q = 0.5834` quire-locked)**.
  2. **10-Sign Merged Zodiac & `@Lz` vs `&Lz` (`[AUDIT 4.2]`)**:
     - Merging split Aries (`f70v1+f71r`) and Taurus (`f71v+f72r1`) into 10 astrological sign units yields **`TypHit = 6.96% vs 6.17% (Z = +0.75, p = 0.2745; Curveball p = 0.2977)`, `IDF p = 0.3057`** (`Tier1B p = 0.3629`).
     - Split Aries (`f70v1` vs `f71r`) shares **`0` labels** (`0/30`); split Taurus (`f71v` vs `f72r1`) shares `2` common labels (`otaiin, char`), indistinguishable from unrelated Zodiac page pairs (`exact pair-rank p = 0.2984`). Central medallion `@Lz` (`34` tok, `p = 0.3832`) and outer `&Lz` (`294` tok, `p = 0.1740`) are both null.
  3. **Slot-Prefix-Stripped Stem Matching & Joint `C8-HL` Control (`[AUDIT 5–6]`)**:
     - **Test B Same-Folio Stems (`[5.1]`)**: Stripping `qo/ok/ot/o/p/f/t/k` (`NarrowStem`, keeping `len >= 3`) yields `COMBINED_QLOCK (45f)` `12.02% vs 11.03% (p = 0.1008, IDF p = 0.1396)`; `BroadStem` (also stripping `ch/sh/d/y`) yields `14.71% vs 14.54% (p = 0.4525, IDF p = 0.4869)`.
     - **Test C Cross-Section Stems (`[5.2]`)**: While stripping obligatory prefixes raises `@Lf -> Herbal P1_pos0` from `0.00%` to **`7.26%` (`13/179` NarrowStem)** and `@Lf -> Recipe Open pos0` to **`7.82%` (`14/179`)**, **matched `I=P` body controls `C1b` (`6.47%, p = 0.287` and `8.32%, p = 0.616`) and leak-free joint `($H, $L)` synthetic corpora `C8-HL` (`6.48%` and `5.47%`) produce the exact same stem overlap by pure slot combinatorics!**
     - Recipe **`pos 1` (post-opener slot)** (`Exact 6.52% vs C1b 4.56%, p = 0.095`; `NarrowStem 9.50% vs C1b 9.63%, p = 0.518`; `BroadStem 11.45% vs C1b 14.45%, p = 0.937`), page-top `@P0` (`25` lines) vs mid-page `+P0 <%>` (`267` lines), `@Lc` jar stems (`0/35 = 0.00%` on Herbal `P1_pos0`), Currier `$C=4` vs `$C=1` sub-dialects (`13.64%` vs `12.57%`), and `@Lp` Herbal plant labels (`3/4` tokens absent from the entire manuscript) are all **uniformly null**.

---

## 3. Final Carbon Gate Verdict & Protocol for Stage 4 (`v6.3` Route B)

- **`v6.2` Gate Status**: **APPROVED TO PROCEED TO STAGE 4 `v6.3` (ROUTE B — PROCEDURAL / NON-REFERENTIAL GENERATIVE COMPLETION)**.
- **Mandatory Design Constraints for `v6.3` (Route B v2, Avoiding Retracted v1 Circularity)**:
  1. **No Circular Per-Page Vocabulary Memorization**: Per `AGENTS.md` Rule 5, `v6.3` must maintain strict folio-level out-of-fold evaluation with matched type-count / vocabulary growth (`Heaps` & `Hapax%`) and zero test-folio contact.
  2. **Unified Visual-Initiation & Label Register Architecture**: Incorporate the continuous non-margin slot shift discovered in `[AUDIT 1.3]` (`P_body` interior -> `after-<->` / `Cc_circular` / `R_radial` -> `o-/ok-/ot-` object labels `@Lf/@Ln/@Lt/@Lz` -> long high-OOV `@Lc` jar labels) using joint `($H, $L)` conditioning (`C8-HL`) as the prose backbone.
  3. **Honest Detection Thresholds**: Any scientific summary of `v6.2` must state the recalibrated $H_0$-permuted detection limits: **pooled 45–46f excludes same-folio referential linking above `>= 2%–5%` (`MDLR@80% <= 2%` IDF / `<= 5%` TypHit)**, while individual sections exclude links above **`>= 5%` (`Pharma`, `Zodiac`) and `>= 8%–10%` (`Balneo`)**.
