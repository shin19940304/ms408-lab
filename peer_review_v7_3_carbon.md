# Independent Third-Party Peer Review & Adversarial Stress-Test Report: Phases `v7.1`–`v7.3` (`Carbon` Audit of Resplitting Cipher Showdown, Scribal Frame Waves, Drawing-First Collision Mechanics & Pre-Nesting Bifolio Production)

- **Reviewed Targets (`feat/v7-3-codicology-drawing-first-and-quire-order`, HEAD `c284b5c`, base `3fd56c2`)**:
  1. **Phase `v7.1`**: [`analyze_v7_1_resplitting_cipher_showdown.py`](analyze_v7_1_resplitting_cipher_showdown.py) / [`logs/run_v7_1_resplitting_cipher_showdown.log`](logs/run_v7_1_resplitting_cipher_showdown.log) (`412.5s`, `SEED = 42`) / [`voynich_v7_1_resplitting_cipher_showdown_report.md`](voynich_v7_1_resplitting_cipher_showdown_report.md) / [`reports/voynich_news_v7_1.html`](reports/voynich_news_v7_1.html)
  2. **Phase `v7.2`**: [`analyze_v7_2_folio_frame_drift_and_closure.py`](analyze_v7_2_folio_frame_drift_and_closure.py) / [`logs/run_v7_2_folio_frame_drift_and_closure.log`](logs/run_v7_2_folio_frame_drift_and_closure.log) (`490.9s`, `SEED = 42`) / [`voynich_v7_2_folio_frame_drift_report.md`](voynich_v7_2_folio_frame_drift_report.md) / [`reports/voynich_news_v7_2.html`](reports/voynich_news_v7_2.html)
  3. **Phase `v7.3`**: [`analyze_v7_3_codicology_and_production_order.py`](analyze_v7_3_codicology_and_production_order.py) / [`logs/run_v7_3_codicology_and_production_order.log`](logs/run_v7_3_codicology_and_production_order.log) (`140.3s`, `SEED = 42`) / [`voynich_v7_3_codicology_and_production_order_report.md`](voynich_v7_3_codicology_and_production_order_report.md) / [`reports/voynich_news_v7_3.html`](reports/voynich_news_v7_3.html)
- **Independent Adversarial Verification Script & Log**:
  - [`audit_v7_3_carbon_review.py`](audit_v7_3_carbon_review.py) / [`logs/run_v7_3_carbon_audit.log`](logs/run_v7_3_carbon_audit.log) (`577.8s`, `exit=0`, `SEED = 42`, `Python 3.12.16`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `ZL3b-n.txt` read-only invariance verified before and after execution via SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`)
- **Overall Final Verdict**: **PASS ON CORE EMPIRICAL DISCOVERIES, SUBJECT TO 4 CODE/DOCUMENTATION BUG FIXES & 6 MANDATORY SCIENTIFIC RECALIBRATIONS**
  - Zero test-quire lexical/morphological leakage is confirmed via active poison-canary injection (`100.000%` bit-identical token generation across `C11a-CleanPos`, `C11b-Wave`, and `C11c-Bifolio`). All retracted hypotheses remain absent.
  - Core structural findings—(i) falsification of boundary-resplitting homophonic ciphers including Voynich-empirical 8-slot infinite-table ciphers, (ii) cross-plant `r <-> v` morphological wave continuity within individual scribes, (iii) drawing-first text wrapping and right-of-`<->` bare-gallows cushioning across ultra-clean lines and unique word types, and (iv) **single-scribe pre-nesting bifolio-unit production (`Z = -4.69, p = 0.0001`), which quantitatively falsifies post-writing bifolio rebinding of a reading-order text**—all survive adversarial stress-testing.
  - Conversely, this review exposes **4 concrete code/documentation defects** (`Pliny` 70%/30% reference overlap in `v7.1`, `vec6_frames` merging `-ey/-eey` into `pure -y` in `v7.3`, an unlogged HTML estimate `"5,747前後"` in `voynich_news_v7_1.html`, and a 3-token plume discrepancy `741 vs 744` in `v7.3`) and **6 scientific overclaims** (a ~40pp CSV straw-man component in `v7.1`, cross-scribe pooling inflation & single-seed `53.2%` favorable draw + full-lexicon memory reliance in `v7.2`, and `v7.3`'s conflation of *"4-page bifolio-unit writing prior to quire nesting"* with *"unfolded flat-sheet writing"*, hardcoded `rho_sheet = 0.85`, and genre-confounded Scribe-1 "chronological growth"). All 10 items are quantified and resolved below.

---

## 1. Checkpoint 1 — Code Integrity, Active Poison-Canary Leakage Audit, 1-to-1 Parity & 4 Concrete Code/Doc Defects (`[AUDIT 1]`)

### 1.1 Measured Verification Facts

1. **Read-Only Corpus & Parser Invariance (`[1.1]`)**:
   - `ZL3b-n.txt` SHA-256 (`bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`) is bit-identical before and after execution (`git diff be48dd8..HEAD -- ZL3b-n.txt` empty).
   - `voynich_parser_v6.py` backward-compatibility check reproduces canonical `P_body` (`3,996` lines, `31,893` tokens, `7,886` types across `204` folios) and full non-key manuscript loci (`5,275` lines, `35,830` tokens across `226` folios).
2. **1-to-1 Log / Markdown / Newspaper HTML Parity (`[1.2]`)**:
   - All `31` headline statistical anchors (`9/9` in `v7.1`, `10/10` in `v7.2`, `12/12` in `v7.3`) match 1-to-1 across `logs/run_v7_*.log`, `voynich_v7_*_report.md`, and `reports/voynich_news_v7_*.html` (subject to the single unlogged HTML cell noted in Defect 1C below).
3. **Active Poison-Canary Zero-Leakage Proof (`[1.3]`)**:
   - Overwriting every held-out test folio (`te_fols`) token with `"zzzzz"`, every core with `"zzzzz"`, and raw IVTFF text with `"POISON_CANARY"` before invoking `v72.fit_and_gen_v72` (`C11a`, `C11b`) and `v73.fit_and_gen_c11c_bifolio` (`C11c`) produces **`2,487 / 2,487` (`100.000%`) bit-identical generated tokens** with zero `"zzzzz"` emissions.
   - Code audit confirms that `te_lines` contributes **only observable page/line layout geometry** (`folio`, `quire`, `bifolio`, `hand`, `lang`, `illus`, `para_id`, line word count `len(words)`, and figure-split coordinates `before_fig_idx` / `after_fig_idx`). All vocabulary tables, `(pref, core, suf)` distributions, `char4` backoff LMs, and wave dispersion/autocorrelation parameters are fitted strictly on `tr_lines`, and inner classifier training folds use symmetric 2-fold cross-fitting (`ikf`) within `tr_fols` only.

### 1.2 Four Code & Documentation Defects Caught and Re-Tested (`[1.4]`)

| Defect ID | Location | Exact Defect Uncovered | Re-Verification Result (`logs/run_v7_3_carbon_audit.log`) |
|---|---|---|---|
| **Defect 1A** *(Moderate)* | `analyze_v7_1...py` lines 166–180 (`[PART 1.2]`) | `load_plaintext_streams()` split `pliny_words` at `70% / 30%` (`37,008` / `15,632` chars) for `Ref-30%`, but returned `full_pliny_stream` (`52,640` chars) for encryption. Because `Naibbe-v2` consumed `50,414` chars, `13,406 / 15,632` chars (**`85.8%`**) of `Ref-30%` overlapped the encrypted plaintext, contradicting `v7.1` report line 41 (*"zero overlap"*). | Re-running `Naibbe-v2` strictly on `Pliny-70%` (`37,008` chars, **0% overlap** with `Ref-30%`) yields `P(u\|q) = 99.14% [n=584]`, `CondKL = 0.040` bits, `LatW5/1k = 24.64 (190.0x)`. `REAL Voynich` (`P(u\|q) = 4.62%`, `CondKL = 0.817` bits, `1.97x`) still fails decisively; `v7.1` prose/code must be corrected. |
| **Defect 1B** *(Major)* | `analyze_v7_3...py` line 69 (`vec6_frames`) | `v7.2` defined `pure -y` as `w.endswith("y") and not w.endswith(("dy", "ey"))` (`Scribe-3` mean `8.3%`), whereas `v7.3` wrote `not w.endswith("dy")`, inadvertently **merging `-ey/-eey` (`qokeey, okeey, shey`) into `"pure -y"`** (`f103r = 37.0%`, reported as `"pure -y"` in `v7.3` MD/HTML). | Decomposing `Quire T` proves **both** sub-endings independently track bifolio sheets (`B1 f103r/f116r`: `-ey` `22.7%/18.3%` + strict `pure -y` `14.3%/13.6%`; `B2 f104r/f115r`: `7.2%/9.3%` + `7.5%/7.7%`; `B3 f105v/f114r`: `7.0%/5.1%` + `4.0%/5.8%`). Separating them into a **Strict 7-Frame vector** strengthens non-center bifolio `Z` from `-4.06` to **`-4.69` (`p = 0.0001`)**. |
| **Defect 1C** *(Minor)* | `reports/voynich_news_v7_1.html` `<details>` & `v7.1` log line 95 | (i) `v7.1` `[PART 3]` omitted `Naibbe-Layout+` from its vocabulary table, and `voynich_news_v7_1.html` inserted an unlogged manual estimate `"5,747前後"`. (ii) `v7.1` log line 95 printed `"103 <-> Folios"` while filtering `111` `<->` folios (`v7.2/v7.3` fixed the label to `111f`). | Exact `SEED + 41` execution of `Naibbe-Layout+` yields **`6,524` types (`49.80%` hapax)**, not `~5,747`. All HTML tables must cite logged values only (`AGENTS.md` Rule 2). |
| **Defect 1D** *(Minor)* | `analyze_v7_3...py` `[1.1]` vs `[4.1]` | `[1.1]` reported `2/741` bare gallows after `<->` across all `P_body` gap lines, whereas `[4.1]` reported `9/744` (`C11b`) and `0/744` (`C11c`). | Traced to 3 lines (`f2r.4`, `f17r.7`, `f36r.4`) where plume tokens (`{c'o}aiidy`, `d{c'a}`, `{c'y}`) immediately before `<->` are dropped by `clean_voynich_v4` when `[1.1]` checks `len(segs[si - 1]) > 0`, whereas `voynich_parser_v6` checks raw segment text before cleaning. Zero effect on `0.19%` / `0/323` (`0.00%`). |

---

## 2. Checkpoint 2 — `v7.1` Cipher Fairness Audit: Uncut Plaintext & Voynich-Empirical Infinite-Table Slot-Matched Ciphers (`[AUDIT 2]`)

### 2.1 Straw-Man Assessment & Steel-Man Experimental Design

A legitimate adversarial critique of `v7.1` is that `Naibbe-Pub`, `Naibbe-Layout+`, and `Naibbe-Ultimate` were restricted to **Greshko's fixed 6-table `naibbe_tables.csv`** (calibrated by Greshko primarily on simplified Currier-B frequencies) and a **`52,640`-character Pliny excerpt**. Consequently, a logistics-regression "AI Detective" (`eval_logreg_from_splits`) could trivially achieve `98.5%–100.0%` accuracy merely by detecting static unigram/3-gram discrepancies between `naibbe_tables.csv` and specific Voynich quires—without testing whether a **Voynich-calibrated boundary-resplitting homophonic cipher** could evade detection.

To eliminate every trace of straw-man bias, `[AUDIT 2]` constructed three progressively stronger **invertibly decipherable** boundary-resplitting ciphers under strict Quire-Disjoint `GKF(5)`:
1. **`Naibbe-v2 Uncut Dante (808k)`**: Official 6-table Naibbe applied to an uncut `250,000`-character continuous slice of Dante's *Divina Commedia* (`808,976` clean characters available, zero corpus wrap-around).
2. **`Cipher-Opt1 (Voynich 8-Slot, H = Inf)`**: An **oracle Voynich-empirical resplitting cipher** trained directly on each fold's real Voynich `TRAIN` folios (`HLI`-stratified across `(hand, lang, illus)` and all `8` layout/positional slots `para_init`, `line_init`, `before_fig`, `after_fig`, `mid_after_y`, `mid_other`, `end_after_y`, `end_other`). Within every `(stratum, slot)`, **all** observed `TRAIN` word types are partitioned by exact token frequency into `452` **strictly disjoint** homophonic buckets mapped 1-to-1 to the `452` Italian/Latin plaintext 1- and 2-letter units (`a..z` + bigrams, sorted by plaintext unit frequency). Because the `452` buckets are pairwise disjoint within every `(stratum, slot)` (`H = unlimited` homophones weighted by real Voynich token counts), **every ciphertext token decodes uniquely back to its exact plaintext 1–2 letter unit (`100%` decipherable)** while matching Voynich's exact slot-specific unigram and `(pref, suf)` marginals—including `after-<->` `qo-` suppression and `para_init` gallows enrichment.
3. **`Cipher-Opt2 (+Lev1-Sticky 0.80)`**: Identical to `Cipher-Opt1`, plus a stateful `p = 0.80` preference inside each target plaintext unit's homophone bucket for cipher words at Levenshtein edit distance `1` from the preceding emitted word within the same `<%>` paragraph.

### 2.2 Measured Stress-Test Results (`[AUDIT 2]`)

| Model / Steel-Man Resplitting Cipher | Types | Hapax `%` | `k=1` `Lev==1` (Cross-Para) | `WF_d3` | `CoreMI` | `After-<-> qo-` | `204f` `word / bi / (p,s) / comb` | `Currier B (81f)` `comb` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`REAL Voynich (P_body 204f)`** | **`7,886`** | **`71.49%`** | **`3.29%` (`2.46%`)** | **`+0.0080`** | **`+0.0305`** | **`3.10%`** | *(Reference Corpus)* | --- |
| `Naibbe-v2 Uncut Dante (808k)` | `6,192` | `45.80%` | `1.28%` (`1.89%`) | `-0.0002` | `+0.0053` | `14.13%` | `96.3 / 89.5 / 95.3 / 99.3%` | `100.0%` |
| **`Cipher-Opt1 (Voynich 8-Slot, H=Inf)`** | **`5,856`** | **`38.61%`** | **`1.80%` (`1.81%`)** | **`-0.0002`** | **`+0.0028`** | **`4.98%`** | **`54.9 / 66.7 / 72.8 / 58.3%`** | **`57.4%`** |
| `Cipher-Opt2 (+Lev1-Sticky 0.80)` | `6,036` | `31.86%` | `1.14%` (`0.79%`) | `+0.0003` | `+0.0058` | `4.31%` | `83.1 / 81.4 / 89.5 / 87.0%` | `87.0%` |
| **`C11b-Wave (Zero-Meaning OOF)`** | **`6,805`** | **`60.85%`** | **`2.10%` (`2.20%`)** | **`+0.0019`** | **`+0.0096`** | **`1.75%`** | **`52.9 / 48.3 / 60.3 / 53.2%`** | **`48.8%`** |

### 2.3 Objective Findings & Required `v7.1` Recalibration

1. **Plaintext Length Was Not a Bottleneck**: Feeding `Naibbe-v2` an uncut `250k`-char Dante stream yields `6,192` types (`45.80%` hapax vs Pliny's `6,554 / 50.60%`) and remains `99.3%` (`204f`) and `100.0%` (`Currier B`) detectable.
2. **Partial Straw-Man Confirmed on `v7.1`'s `98.5%–100.0%` Classifier Score**: Once the fixed 6-table CSV is replaced by Voynich's own `TRAIN` slot-conditioned homophone pools (`Cipher-Opt1`), `204f` `combined` detectability drops by **`41.0` percentage points** (`99.3% -> 58.3%`, `word = 54.9%`, `Currier B = 57.4%`), and `after-<-> qo-` drops naturally to `4.98%` without `Naibbe-Layout+`'s artificial `80.9%` `o-` overshoot. Thus `v7.1` overstated what the *classifier accuracy alone* proved against general resplitting ciphers: ~41pp of Naibbe's `99%` detectability came from Greshko's 6-table CSV mismatch.
3. **Why Even the Oracle Slot-Matched Resplitting Cipher (`Cipher-Opt1 / Opt2`) Still Fails**:
   - **Disjoint-Bucket Hapax Ceiling (`38.61%` vs Real `71.49%`)**: For a homophonic cipher to remain **uniquely decipherable**, distinct plaintext bigrams cannot share cipher words. Partitioning `TRAIN` types across `452` plaintext units forces repeated plaintext bigrams (`in, er, re, on, an, le...`) to repeatedly draw from finite assigned buckets, collapsing `Hapax%` to **`38.61%`** (`5,856` OOF types vs Real `7,886 / 71.49%` and zero-meaning `C11b-Wave` `6,805 / 60.85%`).
   - **Zero Within-Paragraph `Lev==1` Echo & `11x` Deficit in Core-to-Core Transition (`CoreMI`)**: Because consecutive tokens encode independent consecutive 1–2 letter slices of Italian/Latin words, `Cipher-Opt1` produces **zero within-paragraph `Lev==1` elevation** (`1.80%` same-paragraph vs `1.81%` cross-paragraph; `WF_d3 = -0.0002` vs Real `+0.0080`), **weak `CoreMI = +0.0028`** (`10.9x` below Real `+0.0305`), **`66.7%` `word_bigram` detectability** (vs `C11b-Wave` `48.3%` coin-flip), and **`72.8%` `(pref, suf)` detectability** (because stationary plaintext letter frequencies cannot generate multi-page morphological waves!).
   - **Fatal Decipherability Trade-Off Under `Lev==1` Stickiness (`Cipher-Opt2`)**: Forcing the encoder to pick `Lev==1`-adjacent homophones inside the next plaintext unit's disjoint bucket (`Cipher-Opt2`) concentrates draws onto the tiny subset of bucket members that happen to have a 1-edit neighbor in the previous bucket, crashing `Hapax%` even further to **`31.86%`** (`k=1 Lev1 = 1.14%`) and spiking detectability back to **`87.0%`**.

---

## 3. Checkpoint 3 — `v7.2` Frame-Wave Robustness, Multi-Seed `GKF(5)` vs `5x2` Variance Decomposition & Human Lexical Memory Budget (`[AUDIT 3]`)

### 3.1 Same-Leaf Front/Back (`r <-> v`) Outlier, Length & Cross-Scribe Pooling Audit (`[3.1]`)

We tested `v7.2`'s same-leaf front/back (`fXr <-> fXv`) correlations against four adversarial controls: (i) non-parametric **Spearman rank `rho`**, (ii) **Partial Pearson `r` controlling for `(ln N_r, ln N_v)`** (ruling out page-length heteroskedasticity), (iii) **Drop-Top-2 Extreme Leaves** (removing the 2 highest-leverage leaves per frame), and (iv) **Equal-`25`-Token Subsampling** per page (`Eq25Sub`), separately inside single scribes vs pooled `Currier B`:

| Stratum (Paired Leaves `>= 20` tok/side) | Frame | Pearson `r` (`p`) | Spearman `rho` (`p`) | Partial `r \| ln N` (`p`) | Drop-Top-2 `r` (`p`) | `Eq25Sub` `r` |
|---|---|---:|---:|---:|---:|---:|
| **`Scribe-1 Herbal-A` (`46` leaves)** | `-aiin/-in` | `+0.469 (0.0010)` | **`+0.435 (0.0025)`** | **`+0.420 (0.0036)`** | **`+0.393 (0.0083)`** | `+0.260` |
| **`Scribe-1 Herbal-A` (`46` leaves)** | `o-` prefix | `+0.400 (0.0059)` | **`+0.436 (0.0025)`** | **`+0.423 (0.0034)`** | **`+0.374 (0.0123)`** | `+0.197` |
| **`Scribe-1 Herbal-A` (`46` leaves)** | `pure -y` | `+0.352 (0.0165)` | **`+0.351 (0.0169)`** | **`+0.378 (0.0095)`** | `+0.269 (0.0773)` | `+0.375` |
| `Currier B POOLED` (`36` leaves) | `qo-` prefix | `+0.805 (0.0000)` | `+0.788 (0.0000)` | `+0.729 (0.0000)` | `+0.754 (0.0000)` | `+0.382` |
| `Currier B POOLED` (`36` leaves) | `-dy/-edy` | `+0.650 (0.0000)` | `+0.671 (0.0000)` | `+0.635 (0.0000)` | `+0.585 (0.0003)` | `+0.339` |
| **`Scribe-2 Balneo-B ONLY` (`9` leaves)** | `-dy/-edy` | `+0.782 (0.0128)` | **`+0.783 (0.0125)`** | **`+0.910 (0.0007)`** | `+0.537 (0.2136)` | `-0.169` |
| **`Scribe-2 Balneo-B ONLY` (`9` leaves)** | `qo-` prefix | `+0.732 (0.0248)` | **`+0.717 (0.0298)`** | **`+0.819 (0.0070)`** | `+0.705 (0.0770)` | `+0.645` |
| **`Scribe-2 Balneo-B ONLY` (`9` leaves)** | `o-` prefix | `+0.747 (0.0207)` | **`+0.700 (0.0358)`** | **`+0.807 (0.0085)`** | `+0.591 (0.1622)` | `+0.791` |
| **`Scribe-2 Balneo-B ONLY` (`9` leaves)** | `ch/(ch+sh)` | `+0.678 (0.0447)` | **`+0.817 (0.0072)`** | `+0.558 (0.1185)` | `+0.478 (0.2781)` | `+0.397` |
| **`Scribe-3 Recipe-B ONLY` (`10` leaves)** | `pure -y` | **`+0.765 (0.0100)`** | `+0.588 (0.0739)` | **`+0.749 (0.0127)`** | `+0.426 (0.2923)` | `+0.386` |
| **`Scribe-3 Recipe-B ONLY` (`10` leaves)** | `ch/(ch+sh)` | **`+0.722 (0.0183)`** | `+0.455 (0.1869)` | **`+0.696 (0.0255)`** | `+0.276 (0.5077)` | `+0.805` |
| `Scribe-3 Recipe-B ONLY` (`10` leaves) | `o-` prefix | **`-0.144 (0.6923)`** | `-0.139 (0.7009)` | `-0.182 (0.6158)` | `-0.004 (0.9929)` | `+0.003` |

- **Verified Core Fact**: Inside homogeneous **`Scribe-1 Herbal-A` (`46` paired leaves = `92` pages depicting distinct plants on recto vs verso)**, `-aiin/-in`, `o-`, and `pure -y` waves are robust to rank transformation (`p = 0.0025–0.0169`), page word-count partial regression (`p = 0.0034–0.0095`), and outlier trimming (`-aiin/-in` `p = 0.0083`, `o-` `p = 0.0123`). Within-scribe waves are likewise confirmed inside **`Scribe-2 Balneo-B` (`9` leaves)** (`-dy`, `qo-`, `o-`, `ch/(ch+sh)` all `Spearman rho = +0.700..+0.817, p <= 0.0358`) and **`Scribe-3 Recipe-B` (`10` leaves)** (`pure -y` `r = +0.765, partial +0.749, p = 0.0127`; `ch/(ch+sh)` `r = +0.722, p = 0.0183`).
- **Pooling Nuance Exposed**: `v7.2` `[PART 1]`'s headline **`Currier B All (81f)`** correlations (`qo- r = +0.805/+0.811`, `o- r = +0.392`) pooled `Scribe-2 Balneo-B`, `Scribe-3 Recipe-B`, and `Herbal-B` leaves with different sub-register baselines—masking the fact that **`o-` has strong `r <-> v` wave continuity in `Scribe-2 Balneo-B` (`+0.747`) but ZERO `r <-> v` wave in `Scribe-3 Recipe-B` (`-0.144`)**. Future reporting must cite single-scribe strata (`Scribe-1 Herbal-A`, `Scribe-2 Balneo-B`, `Scribe-3 Recipe-B`) rather than pooled `Currier B`.

### 3.2 Multi-Seed Decomposition of the `GKF(5)` (`53.2%`) vs `5x2` (`58.1%`) Gap (`[3.2]`)

Evaluating `C11b-Wave` across `3` independent random seeds (`1,224` folio documents per evaluation regime, including canonical `v7.2` Seed 0 and canonical `v7.0r` Seed 1) cleanly resolves both single-seed variance and the structural `GKF(5) <-> 5x2` gap:

| Evaluation Regime (`3` Seeds = `1,224` Docs) | `word` Acc (`± SD` `[min..max]`) | `bi` Acc | `char3` Acc | `(pref, suf)` Acc | `combined` Acc (`± SD` `[min..max]`, `AUC`, `Binom p > .05`) |
|---|---:|---:|---:|---:|---:|
| **Quire-Disjoint `GKF(5)`** *(unseen booklets)* | **`52.70% ± 0.35%` `[52.2..52.9%]`** | **`49.75%`** | `56.13%` | `58.58%` | **`54.58% ± 2.32%` `[52.7..57.8%]` (`AUC = 0.6120`, `2/3` seeds `p > .05`)** |
| **Within-Quire `5x2` CV** *(random page split)* | **`55.15% ± 1.78%` `[53.4..57.6%]`** | **`52.12%`** | `63.15%` | `64.54%` | **`62.17% ± 3.06%` `[58.1..65.4%]` (`AUC = 0.7098`, `0/3` seeds `p > .05`)** |
| **Structural Gap (`5x2 - GKF(5)`)** | **`+2.45pp`** | **`+2.37pp`** | **`+7.02pp`** | **`+5.96pp`** | **`+7.59pp` (`Delta AUC = +0.0978`)** |

1. **Surface Words (`52.70% ± 0.35%`) & Word Bigrams (`49.75%`) Are True Seed-Invariant Coin-Flips**: Across every seed tested, Quire-Disjoint `word` accuracy sits inside `52.2%–52.9%` (`Binom p >= 0.25`).
2. **Recalibration of `combined` (`53.2%` Single-Seed vs `54.58%` 3-Seed Mean, Range `52.7%–57.8%`)**: Because `C11b-Wave` simulates unconditioned stochastic AR(1) waves on held-out quires, random phase realizations on `204` pages induce a `±2.3pp` standard deviation on `combined` accuracy (`52.7%` and `53.2%` pass `p > 0.05`, whereas Seed 1 hits `57.8%, AUC = 0.6494, p < 0.05`). Thus `combined` under `GKF(5)` should be reported honestly as **`~53%–58%` (near-chance, `AUC ~ 0.61`, with minor residual `char3` `56.1%` and `(pref,suf)` `58.6%` signal)** rather than claiming universal `"exact 50% closure"` on `combined`.
3. **Origin of the `+7.59pp` Within-Quire `5x2` Gap (`54.58% -> 62.17%`)**: Under random `5x2` page splits, **other pages from the exact same physical quire and exact same bifolio sheet sit in `TRAIN`**. The classifier exploits: (i) **quire-specific micro-orthography (`char3`: `56.13% -> 63.15%, +7.02pp`)**, (ii) **realized within-quire / same-bifolio wave phase (`(pref, suf)`: `58.58% -> 64.54%, +5.96pp`)**, which unconditioned synthetic test pages do not synchronize with `TRAIN` neighbors, and (iii) **quire-localized vocabulary (`word`: `+2.45pp`)**.

### 3.3 Human Scribal Vocabulary Memory Budget Sweep (`Top-K` Lexicon + `char4` Novel Fallback, `[3.3]`)

`v7.2`'s `C11b-Wave` sampled from `95%` of the full observed `TRAIN` stratum lexicon (`~2,000–3,200` memorized word types per stratum) plus a `5%` `char4` novel budget. Restricting each stratum's memorized lexicon to only its **`Top-K` most frequent words** and routing the remaining probability mass `1 - M_K` (`~60%` at `K=100`, `~38%` at `K=300`, `~18%` at `K=800`) to slot-conditioned `char4` novel word generation reveals an important cognitive boundary:

| Memorized Lexicon Budget (`C11b-Wave`, `GKF(5)`) | OOF Types | `word` Acc / AUC | `bi` Acc / AUC | `char3` Acc / AUC | `combined` Acc / AUC (`Binom p`) |
|---|---:|---:|---:|---:|---:|
| `Top-100` Words / Stratum + `char4` Fallback | `7,195` | `81.4% / 0.9007` | `61.0% / 0.6460` | `69.9% / 0.8407` | `80.6% / 0.9312 (p = 0.0000)` |
| `Top-300` Words / Stratum + `char4` Fallback | `7,211` | `77.2% / 0.8007` | `56.4% / 0.5646` | `67.9% / 0.7729` | `76.0% / 0.8463 (p = 0.0000)` |
| **`Top-800` Words / Stratum + `char4` Fallback** | **`7,169`** | **`54.2% / 0.5849`** | **`47.1% / 0.4694`** | `60.0% / 0.6840` | `64.0% / 0.6916 (p = 0.0000)` |
| **Full `TRAIN` Stratum Lexicon (`v7.2` canonical)** | **`6,805`** | **`52.9% / 0.5236`** | **`48.3% / 0.4640`** | **`52.9% / 0.6147`** | **`53.2% / 0.5814 (p = 0.2158)`** |

- **Interpretation Boundary**: `Top-800` already drives `word` (`54.2%`) and `word_bigram` (`47.1%`) close to coin-flip, proving that rare tail words (`Rank > 800`) carry virtually zero quire-transcending lexical signal. However, a **tiny `100–300`-word memorized table paired with flat `char4` backoff cannot reproduce Voynich's mid-frequency Zipf profile or `char3` phonotactics** (`80.6%` / `76.0%` detected). Therefore, `C11b/C11c` should NOT be popularized as *"a scribe memorizing only a handful of words"*; mathematically, it relies either on a **fluent multi-hundred-to-thousand syllable/word habit repertoire** (comparable to glossolalia or practiced pseudo-lexical improvisation) or on **richer sub-word paradigm rules** (`prefix + bench-core + suffix` combinatorics) not yet reduced to `<= 100` primitives.

---

## 4. Checkpoint 4 — `v7.3` "Drawing-First" Confounder & IVTFF Transcription Audit (`[AUDIT 4]`)

### 4.1 Zero Retracted-Hypothesis Audit & 6-Tier Preprocessing / Unique-Type Controls

1. **Zero Use of Retracted `-d = -y` Deletion Hypothesis**: Code inspection of `analyze_v7_3_codicology_and_production_order.py` confirms that `-d` before `<->` is explicitly excluded (`line 11`, `AGENTS.md` Rule 5). `[PART 1]` relies strictly on character length, `<= 3`-char word share, line-final `-m` share, bare 1st-character gallows `t/k/p/f`, `o + t/k/p/f` cushion rate, and consecutive-line left/right margin tracking (`r = +0.861 / +0.824`).
2. **Invariance Across Raw IVTFF, Zero-Markup Ultra-Clean Lines, Staple Exclusion & Unique Word Types (`[AUDIT 4]`)**:

| Preprocessing / Lexical Control Tier (`111` `<->` Folios) | `Mid -> Bef` Mean Len | `Mid -> Bef` `<= 3` Chars `%` | `Mid -> Aft` Bare 1st `t/k/p/f` `%` | `Mid -> Aft` `o + t/k/p/f` Cushion `%` |
|---|---:|---:|---:|---:|
| Canonical `clean_voynich_v4` *(All Tokens)* | `5.16 -> 4.56` | `14.52% -> 32.97%` | `6.12% -> 0.19% (1/539)` | `11.29% -> 19.11%` |
| Lenient Cleaner *(Retains Plumes `'` & `?` Words)* | `5.16 -> 4.56` | `14.49% -> 33.15%` | `6.11% -> 0.19% (1/540)` | `11.30% -> 19.07%` |
| Raw Uncleaned IVTFF *(Split on `.` AND Uncertain `,`)* | `4.85 -> 4.30` | `19.64% -> 37.86%` | `7.49% -> 0.18% (1/566)` | `10.33% -> 18.73%` |
| **Ultra-Clean Lines Only *(Zero `? [ ] { } , ' @ ;` Markup)*** | **`5.11 -> 4.35`** | **`13.91% -> 36.95%`** | **`6.54% -> 0.00% (0/205)`** | **`10.83% -> 19.51%`** |
| **Excl. 18 Short Staples (`y,s,r,l,d,o,or,ol,ar,al...`) & Top-15 `ok/ot`** | **`5.48 -> 5.05`** | **`6.80% -> 20.81%`** | **`7.10% -> 0.20% (1/507)`** | **`7.41% -> 14.00%`** |
| **Unique Word TYPES Only *(1 Vote per Distinct Spelling)*** | **`6.18 -> 5.32`** | **`6.01% -> 18.16%`** | **`9.49% -> 0.31% (1/325)`** | **`11.10% -> 20.62%`** |

- **Findings**:
  1. Neither IVTFF uncertain-space commas (`,`), ligature brackets (`{}`), damaged readings (`?`, `[]`), nor `clean_voynich_v4` stripping play any role in the effect: restricting solely to **100% pristine, zero-markup IVTFF lines** makes `before-<->` shortening even sharper (`13.91% -> 36.95%`) and `after-<->` bare 1st-character gallows **`0 / 205` (`0.00%`)** (`o+tkpf` `10.83% -> 19.51%`).
  2. Giving every distinct word spelling **at most 1 vote (`Unique Word TYPES Only`)**—completely eliminating high-frequency staples (`ol, ar, al, y, s, oky, otaiin, okaiin`)—preserves a **`3.0x` jump in `<= 3`-char word types before `<->` (`6.01% -> 18.16%`)**, a **`31x` collapse in bare gallows-initial word types after `<->` (`9.49% -> 0.31% [1/325]`)**, and a **near-doubling of `o+tkpf`-initial word types (`11.10% -> 20.62%`)**.
  3. **Measured Fact vs Paleographic Interpretation Separation**: While these text-boundary shifts + contour tracking (`r = +0.861 / +0.824`) decisively refute *text-written-first across blank sheets with drawings squeezed into arbitrary leftover gaps later*, ASCII transliteration alone cannot distinguish *physical pen-collision avoidance against wet/dry paint* from a *scribal graphic convention of buffering post-gap restarts around pre-planned/underdrawn figures* (direct stroke-over-paint microscopy is cited from prior codicology; see Section 6).

---

## 5. Checkpoint 5 — `v7.3` Pre-Nesting Bifolio Proof Robustness, Davis Rebinding Falsification, Flat-vs-Folded Overclaim Correction & Zero-Magic-Number `C11c-TrainRho` (`[AUDIT 5]`)

### 5.1 Metric, Within-Quire Z-Normalization & Quire-Exclusion Robustness (`[5.1]`)

| Distance / Normalization / Quire Subset (`10,000` Within-Quire Perms) | Conjoint Pairs `n` | Same-Sheet (Non-Center) | Reading-Adj (Diff-Sheet) | Same-Quire Other | Within-Quire `Z` | Exact Perm `p` |
|---|---:|---:|---:|---:|---:|---:|
| `v7.3` Baseline `L2` *(6-Frame, Global SD)* | `27` | `1.811` | `2.448` | `2.506` | `-4.06` | `0.0001` |
| `L1` Manhattan Distance *(6-Frame)* | `27` | `3.619` | `4.874` | `5.045` | **`-4.04`** | **`0.0001`** |
| Centered Cosine Distance *(6-Frame)* | `27` | `0.290` | `0.571` | `0.589` | **`-4.51`** | **`0.0001`** |
| **Within-Quire Z-Scored `L2` *(Zero Cross-Quire SD Info)*** | `27` | `2.924` | `3.801` | `3.675` | **`-4.45`** | **`0.0001`** |
| **Strict 7-Frame `L2` *(`-ey` & `pure -y` Separated, Bug 1B Fixed)*** | `27` | `1.876` | `2.606` | `2.603` | **`-4.69`** | **`0.0001`** |
| Strict 7-Frame `L1` Manhattan | `27` | `3.987` | `5.476` | `5.560` | **`-4.61`** | **`0.0001`** |
| **Drop `Quire T` *(Exclude All 24p Starred Recipes)*** | `23` | `1.908` | `2.707` | `2.717` | **`-4.24`** | **`0.0002`** |
| **Drop `Quire M` *(Exclude All 20p Balneological)*** | `23` | `2.076` | `2.708` | `2.731` | **`-3.68`** | **`0.0003`** |
| **Drop BOTH `Quire T` & `Quire M` *(Herbal / Pharma ONLY)*** | `19` | `2.256` | `2.949` | `3.019` | **`-3.00`** | **`0.0019`** |

- **11-Quire Leave-One-Out Jackknife (`Strict 7-Frame`, `5,000` perms each)**: Every single Leave-One-Quire-Out subset remains highly significant at `p <= 0.0004`: `-QA: Z=-4.26`, `-QB: -4.43`, `-QC: -4.53`, `-QD: -4.59`, `-QE: -4.78`, `-QF: -4.38`, `-QG: -4.63`, `-QM: -3.67`, `-QO: -4.58`, `-QS: -4.50`, `-QT: -4.22`.

### 5.2 Overclaim Correction ("Unfolded Flat Sheet" vs "4-Page Bifolio Unit") & Quantitative Falsification of Davis's Rebound-Reading-Order Hypothesis (`[5.2]`)

1. **Overclaim Caught & Corrected — Text Proves *Bifolio-Unit Writing Before Quire Nesting*, NOT *Flat-Unfolded Sheet Writing***:
   - In `v7.3` (title, report Section 2.3, and Newspaper #18), the authors repeatedly described the production unit as **"折る前の大判1枚シート展開執筆" (writing on an unfolded flat parchment sheet prior to folding)**.
   - However, if a scribe wrote across the **flat Outer face (`Ar <-> Zv`)** first, then flipped the large flat sheet over to write the **flat Inner face (`Av <-> Zr`)**, then `Outer` (`Ar-Zv`) and `Inner` (`Av-Zr`) pairs would be temporally closer than `Same-Leaf` (`Ar-Av`, `Zr-Zv`) or `Diagonal` (`Ar-Zr`, `Av-Zv`) pairs.
   - Across all `N = 29` complete single-scribe non-center 4-page bifolia (`Strict 7-Frame`, `[5.2]`):
     - `Same-Leaf (Ar<->Av, Zr<->Zv)` = **`2.278`** (`2.081` on 6-frame)
     - `Outer Face (Ar<->Zv)` = **`2.245`** (`2.125` on 6-frame)
     - `Inner Face (Av<->Zr)` = **`2.328`** (`2.182` on 6-frame)
     - `Diagonal (Ar<->Zr, Av<->Zv)` = **`2.313`** (`2.150` on 6-frame)
     - Paired Wilcoxon tests are **completely null across all internal geometries**: `Outer vs Inner p = 0.9321`, `Flat (Outer+Inner)/2 vs Diagonal p = 0.9152`, `Same-Leaf vs Flat p = 0.8314`.
   - Why? Because folding a **single separate bifolio once** into a 4-page booklet (*singulion* `Ar -> Av -> Zr -> Zv`) and writing all 4 pages before picking up the next separate bifolio produces **the exact same 4-page cohesion** (`Ar, Av, Zr, Zv` all written in one sitting prior to nesting sheets into an 8- to 24-page quire)! Therefore, claims of *"unfolded flat-sheet writing"* must be recalibrated to **"pre-nesting 4-page bifolio-unit writing (either folded individually as a 4-page bifolio or laid flat, prior to assembling multi-sheet quires)"**.
2. **Quantitative Falsification of Lisa Fagin Davis's Rebound-Reading-Order Hypothesis (`Davis H2`, `500`-Trial Monte Carlo)**:
   - Codicologist Lisa Fagin Davis (2020, 2025) noted mixed-scribe quires (`Quires 4, 7`) and hypothesized that bifolia might originally have been written in another order and later **disbound, shuffled, and rebound**. Could a scribe have written a pre-nested quire in normal reading order (`p = 0, 1, 2, ..., 2n-1`) and a later binder merely shuffled the bifolio nesting order?
   - `[5.2]`'s `500`-trial Monte Carlo decisively refutes `Davis H2`:
     - `Unshuffled Reading-Order Quire`: `SameSheet = 3.055 vs ReadAdj = 1.807` (`0.0%` reach real `Delta <= -0.60`)
     - **`Reading-Order Quire + Random Bifolio Rebinding (Davis H2)`**: **`SameSheet = 2.725 vs ReadAdj = 2.549`** (**`0.0%` of `500` trials reach `Delta <= -0.60`!**) — because in any pre-nested multi-sheet quire written in page-turning reading order, the two halves of every non-center bifolio (`k` and `2n - 1 - k`) were still written `6–26` pages apart in time; shuffling the sheets later breaks `ReadAdj` continuity (`1.807 -> 2.549`) **without ever making `SameSheet` halves similar (`2.725`)**!
     - **`Pre-Nesting Bifolio-Unit Production (H1)`**: **`SameSheet = 2.165 vs ReadAdj = 3.440`** (**`100.0%` reach `Delta <= -0.60`**), matching real Voynich (`1.876 vs 2.606`).

### 5.3 Eliminating Hardcoded Magic Constants (`0.85, 0.20`): `C11c-TrainRho` Validation (`[5.3]`)

`v7.3` `[PART 4]` hardcoded `rho_sheet = 0.85` and `rho_inter = 0.20` inside `fit_and_gen_c11c_bifolio` without estimating them from `tr_lines`. In `[5.3]`, we implemented `estimate_disattenuated_bifolio_rhos_from_train(tr_lines, folios_meta)` (binomial-noise-disattenuated lag-1 covariance strictly on `TRAIN` quires, zero free constants) and evaluated **`C11c-TrainRho`** across `3` seeds (`1,224` docs) under Quire-Disjoint `GKF(5)`:

- **Fold-by-Fold `TRAIN` Disattenuated Estimates**:
  `F0: (rho_s = 0.535, rho_i = 0.225)`, `F1: (0.426, 0.078)`, `F2: (0.516, 0.233)`, `F3: (0.533, 0.218)`, `F4: (0.515, 0.315)` (**mean `rho_sheet = 0.505`, `rho_inter = 0.214`**).
  - This confirms `rho_sheet > rho_inter` out-of-fold in **`5 / 5` folds** (ratio `2.4x`), while showing that `v7.3`'s hardcoded `rho_sheet = 0.85` slightly over-tightened synthetic sheet coupling (`v7.3` `Z = -4.83` vs real `Z = -4.06`).
- **Zero-Magic-Number `C11c-TrainRho` Quire-Disjoint `GKF(5)` Performance**:
  - **Canonical Seed 0**: `word = 53.9% / AUC 0.5187` | `bi = 48.0% / 0.4990` | `char3 = 54.7% / 0.6328` | `(pref, suf) = 58.3% / 0.6540` | `combined = 56.9% / 0.5994` (`OOF Types = 6,811`, `After-<-> 1st-tkpf = 0/744 = 0.00%`, **`SameSheet = 1.911 vs ReadAdj = 2.119 vs Other = 2.200`, `Within-Quire Z = -2.81, p = 0.0038`**).
  - **3-Seed Summary (`1,224` Docs)**: **`word = 52.29% ± 1.30% [50.7..53.9%]`** (coin-flip across all 3 seeds), **`combined = 56.37% ± 1.44% [54.4..57.8%, AUC = 0.6160]`**, and **non-center bifolio `Z = -2.67 ± 0.26` (`all 3 seeds Z <= -2.31, p < 0.01`)**.

---

## 6. Checkpoint 6 — Strict Separation of Prior Literature, Genuine Quantitative Novelty & Required Overclaim Corrections

| Scientific Dimension | (A) Prior Research Confirmed / Aligned With | (B) Genuine First-Time Quantitative Discovery in `v7.1–v7.3` (+ `v7.3r`) | (C) Overclaim / Defect Identified & Mandatory Correction |
|---|---|---|---|
| **1. Resplitting Homophonic Cipher (`v7.1`)** | **Greshko (2025, *Cryptologia*, Naibbe cipher)** demonstrated that 1–2 letter Latin/Italian resplitting across 6 homophonic affix tables reproduces Voynich word-length, Zipf, conditional character entropy, and bigram similarity. **Timm & Schinner (2020)** identified local `Lev==1` self-citation affinity. | **1.** Exact DP lattice inversion of official `naibbe_tables.csv` on `REAL Voynich` (`66.17%` OOV word types; `P(u\|q) = 4.62%–6.92%` vs zero-meaning `C10c` `6.26%`, zero-overlap Pliny `99.14%`).<br>**2.** Proof (`[AUDIT 2]`) that even an **oracle Voynich-empirical 8-slot `H=Inf` resplitting cipher (`Cipher-Opt1/2`)** fails simultaneously on decipherable hapax ceiling (`38.61%` vs `71.49%`), paragraph `Lev==1` echo (`1.80% vs 1.81%`), `CoreMI` (`11x` deficit), and multi-page `(pref,suf)` waves (`72.8%`). | **Overclaim 1**: `v7.1`'s `98.5%–100.0%` classifier rejection of Naibbe owed ~41pp to Greshko's fixed 6-table CSV (`Cipher-Opt1` drops to `58.3%`); cite structural invariants (`Hapax 38.6%`, `Lev1`, `CoreMI`, `(p,s)` waves) rather than raw CSV accuracy.<br>**Bug 1A/1C**: Fix Pliny 70%/30% slice bug and unlogged `"5,747前後"` (`6,524`). |
| **2. Scribal Hands, Dialect & Multi-Page Waves (`v7.2`)** | **Currier (1976)** established Languages A/B and hand-linked orthographic differences; **Lisa Fagin Davis (2020)** established the 5-scribe paleographic attribution (`Hands 1–5`); **Zandbergen / Bowern & Lindemann (2021)** documented topic-like local clustering across folios. | **1.** Discovery & exact permutation proof (`D = 2.11x–14.71x`) that **inside a single scribe (`Scribe-1 Herbal-A` `46` paired leaves)**, prefix/suffix frame ratios (`-aiin`, `o-`, `pure -y`, `-dy`) correlate significantly across **front (`r`) and back (`v`) of the same physical leaf depicting two different plants** (`Spearman rho = +0.351..+0.436, partial p <= 0.0095`).<br>**2.** Driving unseen-quire surface-word (`52.70% ± 0.35%`) and word-bigram (`49.75%`) discriminability to seed-invariant coin-flip across all `204` body pages (`35,830`-token full MS `52.4%`). | **Overclaim 2**: `v7.2` pooled `Currier B (81f)` (`r = +0.811`), inflating single-scribe `r<->v` correlations (`o-` is `-0.144` in `Scribe-3` vs `+0.747` in `Scribe-2`); report single-scribe values.<br>**Overclaim 3**: `GKF(5)` `combined = 53.2%` was a favorable single seed (3-seed mean `54.58% ± 2.32% [52.7..57.8%]`, `AUC = 0.6120`), and requires a multi-hundred/thousand memorized word repertoire (`Top-100/300` = `80.6%/76.0%`), not a tiny mental table. |
| **3. Drawing-First Collision & Line/Label Mechanics (`v7.3 [PART 1]`)** | Physical codicologists (**Barabe 2014 McCrone microscopy; Clemens & Harkness 2016; Zandbergen**) noted ink/paint contact and text wrapping around plants; **Currier / Stolfi / Bunn / Reddy & Knight** noted line-initial gallows, paragraph-initial `p/f` (`16.2x`), and line-final `-m` (`8.7x`). | **1.** Quantitative discovery of **horizontal bare-gallows elimination & `o-` cushioning right of mid-line `<->` figure splits** (`1st_tkpf`: `6.12% -> 0.19%`, **`0/323 = 0.00%` in Scribe-1 Herbal-A**; `o+tkpf`: `11.29% -> 19.11%`, **`0/205 = 0.00%` on zero-markup lines**, **`9.49% -> 0.31%` across unique word types**), unified with post-illustration object labels (`qo- 0.0%–1.3%`, `o- 52.4%–66.6%`).<br>**2.** Simultaneous `before-<->` word shortening (`<=3ch 14.5% -> 33.0%`) **without** line-final `-m` (`2.33% vs 11.63%`). | **Overclaim 4**: Keep ASCII statistical boundary mechanics strictly separated from microscopic paint-layer overlap claims; acknowledge prior codicological consensus on drawing-first layout and prior positional findings on line-initial/final markers (`p/f`, `-m`). |
| **4. Pre-Nesting Bifolio Production Order (`v7.3 [PART 2–4]`)** | **Currier (1976)** & **Lisa Fagin Davis (2020, 2025)** showed that mixed-scribe/dialect transitions (`Quires 4, 7`) align 100% with physical bifolia (`52/52` dialect-pure); **Davis (2025)** hypothesized disbinding and **bifolio shuffling/rebinding**. | **1.** First quantitative proof that **inside single-scribe, single-dialect quires** (including illustration-free `Quire T`, Balneological `Quire M`, AND Herbal/Pharma alone `Z = -3.00, p = 0.0019`), non-center conjoint bifolio halves (`6–26` pages apart) share significantly closer morphological frame states than reading-adjacent pages on different sheets (**`Strict 7-Frame Z = -4.69, p = 0.0001`**).<br>**2.** **Monte Carlo falsification (`0.0%` in `500` trials) of Davis's rebound-reading-order hypothesis (`H2`)**, proving **pre-nesting bifolio-unit writing (`H1`)**.<br>**3.** Out-of-quire generative reproduction via zero-magic-number `C11c-TrainRho` (`word = 52.3%`, `Z = -2.81, p = 0.0038`). | **Overclaim 5 (Major)**: `N = 29` 4-page distances (`Same-Leaf 2.278`, `Outer 2.245`, `Inner 2.328`, `Diagonal 2.313`, `p >= 0.83`) prove **4-page bifolio-unit writing prior to quire nesting**, **NOT** *"unfolded flat-sheet writing"* vs *"pre-folded single-bifolio writing"*.<br>**Overclaim 6 & Bug 1B**: Replace hardcoded `rho_sheet = 0.85` with `TRAIN`-estimated `~0.51`, fix `vec6_frames` `-ey`/`pure -y` merge, and note genre confounding in Scribe-1's 10-quire word-length trend (`Herbal -> Pharma`). |

---

## 7. Summary of Measured Facts vs Interpretation (`AGENTS.md` Rule 1 Compliance)

1. **Measured Facts Established Beyond Reasonable Doubt**:
   - No test-quire leakage exists in `v7.1–v7.3` (`100.000%` poison-canary invariance), and `ZL3b-n.txt` is unmodified.
   - Official 6-table Naibbe and Voynich-empirical 8-slot infinite-table decipherable resplitting ciphers (`Cipher-Opt1/2`) both fail simultaneously to match Voynich's hapax fraction (`38.6%` vs `71.5%`), paragraph `Lev==1` echo (`1.80%` vs `3.29%`), `CoreMI` (`+0.0028` vs `+0.0305`), and multi-page `(pref, suf)` waves.
   - Morphological frame ratios drift continuously across front/back of single parchment leaves (`Scribe-1` `46` leaves `p <= 0.0095`) and cohere across non-center conjoint bifolio leaves inside single-scribe quires (`Strict 7-Frame Z = -4.69, p = 0.0001`; Herbal/Pharma-only `Z = -3.00, p = 0.0019`), while `<->` figure interruptions suppress bare 1st-character gallows (`0.31%` across unique word types; `0/205` on zero-markup lines) in favor of `o+tkpf` cushions (`20.62%`).
   - Zero-meaning slot+echo+bifolio-wave generation with `TRAIN`-estimated persistence (`C11c-TrainRho`) achieves unseen-quire surface-word coin-flip (`52.29% ± 1.30%`), word-bigram coin-flip (`48.0%`), `0.00%` post-`<->` bare gallows, and significant non-center bifolio cohesion (`Z = -2.81, p = 0.0038`).
2. **Bounded Scientific Interpretation**:
   - The Voynich Manuscript was produced **after page illustrations were laid out**, written **one 4-page physical bifolio unit at a time prior to nesting bifolia into multi-sheet quires** (rather than written sequentially across pre-bound quires and later shuffled), using a **zero-reference or ultra-low-reference slot-and-echo scribal production process modulated by multi-page morphological preferences** spanning a practiced multi-hundred-to-thousand word/stem habit inventory.
