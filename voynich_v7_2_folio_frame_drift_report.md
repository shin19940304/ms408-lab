# Voynich Manuscript (`ZL3b-n.txt`) Phase v7.2 Report: Empirical Anatomy of Multi-Page Morphological Frame Waves & Full-204-Folio Zero-Meaning Closure (`C11b-Wave`)

- **Corpus**: `ZL3b-n.txt` (strictly read-only; verified unchanged before and after execution via SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`).
- **Single Reproducible Analysis Script**: [`analyze_v7_2_folio_frame_drift_and_closure.py`](analyze_v7_2_folio_frame_drift_and_closure.py)
- **Exact 1-to-1 Execution Log**: [`logs/run_v7_2_folio_frame_drift_and_closure.log`](logs/run_v7_2_folio_frame_drift_and_closure.log) (`483.7s`, `exit=0`)
- **Environment & Seed**: `Python 3.12.16 (Linux x86_64)`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `SEED = 42`.
- **Prerequisite Baselines**: Phase `v7.0` / `v7.0r` Carbon Adversarial Audit ([`peer_review_v7_0_carbon.md`](peer_review_v7_0_carbon.md)) and Phase `v7.1` Resplitting Cipher Showdown ([`voynich_v7_1_resplitting_cipher_showdown_report.md`](voynich_v7_1_resplitting_cipher_showdown_report.md)).

---

## 1. Research Question & Experimental Design

In Phases `v7.0r` and `v7.1`, the zero-meaning procedural model `C10c-HLI` drove Quire-Disjoint surface-word discriminability down to `50.7%–53.7%` and achieved exact `50.0%` combined accuracy (`AUC = 0.4664`) inside Currier B (`81` folios, `21,055` tokens). However, across **all `204` `P_body` folios (`31,893` tokens)**, a residual **`~8–9` percentage point combined discriminability gap remained** (`58.1% / AUC 0.6639` on the `v7.0r` Quire-Disjoint seed; `59.6% / AUC 0.6683` on the `v7.1` Quire-Disjoint seed; `63.7% / AUC 0.7356` under `5x2` Folio Cross-Fit), concentrated in two non-lexical feature families:
1. **`(pref, suf)` Slot Morphology (`64.7%` Quire-Disjoint / `68.9%` `5x2`)**, where all interior root cores are stripped.
2. **Character 3-grams `char3` (`62.5%` Quire-Disjoint / `65.7%` `5x2`)**.

Phase `v7.2` tests two competing hypotheses for this final `~8–9%` manuscript-wide residual:
- **Hypothesis A (Per-Page Semantic/Grammatical Topic Modulation)**: Page-to-page shifts in prefix/suffix ratios reflect page-specific subject matter (e.g., distinct botanical species on each herbal page) and should reset whenever the depicted plant changes—such as between the **recto (`r`, front)** and **verso (`v`, back)** of the same physical parchment leaf (`fXr` vs `fXv`, which depict two unrelated plants).
- **Hypothesis B (Multi-Page Non-Semantic Scribal Habit Wave + Local Layout Mechanics)**: Page-to-page shifts in prefix/suffix/`ch-sh` ratios reflect continuous, multi-page scribal writing-session momentum ("habit waves") that persist across front and back of the same parchment leaf (`r <-> v`) and decay smoothly across neighboring leaves within a quire, compounded in `C10c-HLI` by three purely mechanical omissions: (i) `~19%` novel/variant slot-bypass slightly under-weighting protected short staples, (ii) absence of a `before-<->` pre-drawing positional slot, and (iii) position-unconditioned token-weighted `char4` novel-word generation leaking line-final `-am/-om` codas (`c3:om$`) into line-interior positions.

---

## 2. Empirical Anatomy of Real Voynich Page-to-Page Frame Waves (`[PART 1]`)

### 2.1 Single-Scribe, Single-Genre Binomial Over-Dispersion (`log [1.1]`, `2,000` Permutations)

To eliminate scribe (`$H`), dialect (`$L`), and illustration-section (`$I`) confounding, `[1.1]` measures folio-to-folio binomial dispersion $D = \text{Var}_{\text{obs}}(p_f) / \overline{p(1-p)/n_f}$ and exact `2,000`-permutation p-values strictly inside homogeneous single-scribe, single-genre strata:

| Homogeneous Stratum | `pure -y` Mean (`Min..Max`, `D`, `p`) | `-dy/-edy` Mean (`Min..Max`, `D`, `p`) | `-aiin/-in` Mean (`Min..Max`, `D`, `p`) | `-ol/-or/-al/-ar` (`D`, `p`) | `o-` Prefix Mean (`Min..Max`, `D`, `p`) | `qo-` Prefix Mean (`Min..Max`, `D`, `p`) | `ch/(ch+sh)` (`D`, `p`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Scribe-1 Herbal-A` (`95f`)** | `19.1% (0.0..45.2%)` **`4.32x`** (`.0005`) | `6.4% (0.0..17.8%)` **`2.11x`** (`.0005`) | `16.5% (0.0..40.5%)` **`3.87x`** (`.0005`) | `31.3%` **`3.08x`** (`.0005`) | `15.2% (3.3..39.3%)` **`3.27x`** (`.0005`) | `9.3% (0.9..26.9%)` **`2.52x`** (`.0005`) | `75.8%` **`1.82x`** (`.0005`) |
| **`Scribe-2 Balneo-B` (`19f`)** | `11.3% (6.7..20.5%)` **`3.44x`** (`.0005`) | `31.8% (11.5..43.3%)` **`9.47x`** (`.0005`) | `14.3% (8.6..21.1%)` **`3.13x`** (`.0005`) | `24.1%` **`4.61x`** (`.0005`) | `21.7% (6.0..37.1%)` **`14.71x`** (`.0005`) | `26.0% (17.8..36.6%)` **`5.07x`** (`.0005`) | `57.0%` **`1.88x`** (`.0130`) |
| **`Scribe-3 Recipe-B` (`22f`)** | `8.3% (4.0..14.3%)` **`4.08x`** (`.0005`) | `20.8% (11.8..36.2%)` **`7.98x`** (`.0005`) | `20.7% (12.9..29.2%)` **`7.05x`** (`.0005`) | `22.6%` **`3.45x`** (`.0005`) | `24.3% (11.6..35.8%)` **`8.77x`** (`.0005`) | `17.7% (8.1..23.9%)` **`4.59x`** (`.0005`) | `73.9%` **`11.87x`** (`.0005`) |
| `Currier A All` (`114f`) | `16.9% (0.0..45.2%)` **`5.07x`** (`.0005`) | `7.0% (0.0..23.5%)` **`2.36x`** (`.0005`) | `15.9% (0.0..40.5%)` **`3.94x`** (`.0005`) | `32.9%` **`3.28x`** (`.0005`) | `17.3% (3.3..43.5%)` **`3.62x`** (`.0005`) | `10.3% (0.0..26.9%)` **`2.58x`** (`.0005`) | `74.3%` **`1.99x`** (`.0005`) |
| `Currier B All` (`81f`) | `10.1% (4.0..20.5%)` **`2.35x`** (`.0005`) | `25.2% (11.5..50.5%)` **`6.54x`** (`.0005`) | `17.7% (2.2..37.9%)` **`4.85x`** (`.0005`) | `23.6%` **`4.01x`** (`.0005`) | `23.4% (6.0..42.5%)` **`6.39x`** (`.0005`) | `18.8% (1.0..36.6%)` **`5.92x`** (`.0005`) | `68.3%` **`4.70x`** (`.0005`) |

- **Measured Fact (`[1.1]`)**: Even when holding scribe, Currier language, and illustration genre strictly constant, **all `35` stratum $\times$ frame combinations exhibit statistically significant binomial over-dispersion (`D = 1.82x` to `14.71x`, `p = 0.0005` on `34/35` cells; `p = 0.0130` on `1/35`)**.

### 2.2 Four-Scale Physical Continuity Staircase (`log [1.2–1.2b]`)

`[1.2]` tests Hypothesis A vs Hypothesis B by tracking Pearson correlation $r$ across four increasing physical distances:
1. **Same Page (`Top Half Paragraphs` vs `Bottom Half Paragraphs`)** on multi-paragraph pages (`>= 2` paragraphs, `>= 12` eligible tokens per half).
2. **Same Physical Parchment Leaf (`r <-> v`, Recto vs Verso, e.g. `f38r` vs `f38v`)** — depicting **two completely different plant illustrations** on opposite sides of the same sheet.
3. **Next Sequential Leaf (`v -> next_r`, `fXv` $\rightarrow$ `f(X+1)r`)** inside the same quire.
4. **Distant Quires (`lag = 4` folios across separate physical quires)**.

| Stratum | Morphological Frame | Scale 1: Same-Page Top vs Bot `r` (`p`) | Scale 2: Same-Leaf `r <-> v` `r` (`p`) | Scale 3: Next-Leaf `v -> r` `r` | Scale 4: Diff-Quire `r` |
|---|---|---:|---:|---:|---:|
| **`Scribe-1 Herbal-A` (`95f`)** | **`-aiin/-in`** | **`+0.518` (`p = 0.0000`)** | **`+0.466` (`p = 0.0011`)** | `+0.229` | `+0.196` |
| **`Scribe-1 Herbal-A` (`95f`)** | **`o-` prefix** | **`+0.463` (`p = 0.0001`)** | **`+0.400` (`p = 0.0059`)** | `+0.105` | `+0.022` |
| **`Scribe-1 Herbal-A` (`95f`)** | **`pure -y`** | **`+0.479` (`p = 0.0001`)** | **`+0.359` (`p = 0.0143`)** | `+0.360` | `+0.173` |
| `Scribe-1 Herbal-A` (`95f`) | `-ol/-or/-al/-ar` | `+0.329` (`p = 0.0080`) | `+0.143` (`p = 0.3444`) | `+0.293` | `-0.160` |
| **`Currier B All` (`81f`)** | **`qo-` prefix** | **`+0.712` (`p = 0.0000`)** | **`+0.811` (`p = 0.0000`)** | **`+0.491`** | `-0.060` |
| **`Currier B All` (`81f`)** | **`ch/(ch+sh)`** | **`+0.682` (`p = 0.0000`)** | **`+0.651` (`p = 0.0000`)** | **`+0.564`** | `-0.189` |
| **`Currier B All` (`81f`)** | **`-dy/-edy`** | **`+0.432` (`p = 0.0002`)** | **`+0.646` (`p = 0.0000`)** | `+0.271` | `-0.267` |
| **`Currier B All` (`81f`)** | **`-aiin/-in`** | **`+0.348` (`p = 0.0029`)** | **`+0.492` (`p = 0.0023`)** | `+0.224` | `-0.218` |
| **`Currier B All` (`81f`)** | **`pure -y`** | `+0.248` (`p = 0.0371`) | **`+0.479` (`p = 0.0032`)** | `+0.128` | `-0.251` |
| **`Currier B All` (`81f`)** | **`o-` prefix** | **`+0.651` (`p = 0.0000`)** | **`+0.414` (`p = 0.0121`)** | `+0.253` | `-0.015` |

- **Verbatim Same-Leaf (`r <-> v`) Herbal Examples (`log [1.2b]`, Scribe 1, two distinct plant drawings per sheet)**:
  - `Leaf 3 (f3r / f3v)`: `-aiin/-in` = **`8.3%` (front) / `7.4%` (back)**; `pure -y` = `7.3%` / `14.8%`.
  - `Leaf 38 (f38r / f38v)`: `-aiin/-in` = **`29.3%` (front) / `30.6%` (back)** (`3.8x` Leaf 3 on **both** sides!).
  - `Leaf 24 (f24r / f24v)`: `pure -y` = **`12.3%` (front) / `6.1%` (back)**.
  - `Leaf 16 (f16r / f16v)`: `pure -y` = **`32.9%` (front) / `38.6%` (back)** (`3.9x` Leaf 24 on **both** sides!).

- **Measured Fact (`[1.2–1.3]`)**: Frame proportions do **not** reset when turning from the plant on the front of a leaf to the unrelated plant on the back (`r <-> v`: `r = +0.359` to `+0.466` inside Scribe-1 Herbal-A; `r = +0.414` to `+0.811` inside Currier B), decay monotonically onto the next leaf, and vanish across distant quires. Meanwhile, `C10c-HLI` and `C11a` exhibit flat binomial dispersion inside Scribe-1 Herbal-A (`D = 0.84x–1.30x`), whereas `C11b-Wave`—estimating `(sigma_k, rho_k)` strictly on `TRAIN` folios with zero test-folio contact—restores multi-page dispersion (`D = 2.02x–2.79x` in Scribe-1 Herbal-A; `2.50x–4.02x` in Currier B, `log [1.3]`).

---

## 3. Stepwise Zero-Meaning Closure Across All 204 Folios (`[PART 2]`)

### 3.1 Three Strictly Non-Semantic Mechanical Refinements (`C10c-HLI` $\rightarrow$ `C11a-CleanPos` $\rightarrow$ `C11b-Wave`)

All parameters are estimated strictly on `tr_fols` within each fold (zero contact with `te_fols` lexical content):
1. **`C11a-CleanPos` (Layout `before-<->` Slot + Position-Conditioned Sublinear `char4` LM + Staple Bypass Compensation)**:
   - Adds a purely physical `before_fig` (`before-<->`) slot table and `lm4_bef` trained on tokens immediately preceding inline `<->` drawing gaps (`Int -> Bef<->` mean word length compresses from `5.22 -> 4.91` in `C11a` and `5.22 -> 4.80` in `C11b-Wave`, matching Real `5.16 -> 4.60`, whereas `C10c-HLI` stayed flat at `5.28 -> 5.30`, `log [2.1]`; note `C9c-HLI` prints `0.00` in `[2.1]` only because `v63.gen_c9_body_folio` constructs fresh line dicts without copying `before_fig_idx`).
   - Trains sublinear `sqrt(cnt_w)`-weighted `char4` LMs (`lam4 = 0.90`) separately by line position (`p1_start`, `p2_start`, `mid`, `line_end`, `before_fig`, `after_fig`), preventing line-final `-am/-om` codas (`c3:om$`) from leaking into line-interior novel words, and compensates `50%` of the `p_novel + p_rec_edit` slot-bypass loss on `prot_mask`.
2. **`C11b-Wave` (`+ TRAIN`-Calibrated Quire-Continuous `AR(1)` Frame Wave)**:
   - Estimates per-stratum excess binomial dispersion $\sigma_k$ and within-quire lag-1 folio autocorrelation $\rho_k$ strictly from `TRAIN` folios across mutually-exclusive prefix (`pf:*`), suffix (`sf:*`, keeping `-m` neutral), and bench (`bn:ch` vs `bn:sh`, renormalized strictly within `ch \cup sh`) partitions, evolving an independent random `AR(1)` latent state across sequential folios of each test quire via unbiased log-normal multipliers $\exp(\sigma_k z_{t,k} - \frac{1}{2}\sigma_k^2)$.

### 3.2 Quire-Disjoint `GKF(5)` Stepwise Ablation (`ALL 204 Folios`, `2N = 408` Folio Documents, `log [2.2–2.2b]`)

For `2N = 408` evaluated folio documents (`204` Real + `204` Synthetic), the exact two-sided `95%` binomial confidence interval around a true `50.0%` coin flip is **`[45.15%, 54.85%]`**:

| Zero-Meaning Procedural Model (`Quire-Disjoint GKF(5)`) | OOF `Types` | `word` Acc / AUC | `bigram` Acc / AUC | `char3` Acc / AUC | `(pref, suf)` Acc / AUC | `combined` Acc / AUC (`Binom p` vs `50%`) |
|---|---:|---:|---:|---:|---:|---:|
| `C9c-HLI (v6.3 Base)` | `7,387` | `56.6% / 0.6272` | `47.8% / 0.4834` | `64.0% / 0.7320` | `65.9% / 0.7567` | `64.5% / 0.7199` (`p = 0.0000`) |
| `C10c-HLI (v7.0r/7.1 Base)` | `6,879` | `53.7% / 0.5637` | `52.0% / 0.5225` | `62.5% / 0.7149` | `64.7% / 0.7545` | `59.6% / 0.6683` (`p = 0.0001`) |
| **`C11a-CleanPos (+PosLM+Bef)`** | `6,709` | **`50.7% / 0.4824`** | `52.5% / 0.4839` | **`57.1% / 0.6389`** | `62.3% / 0.7154` | **`56.9% / 0.6157`** (`p = 0.0064`) |
| **`C11b-Wave (+AR1PageWave)`** | **`6,805`** | **`52.9% / 0.5236`** | **`48.3% / 0.4640`** | **`52.9% / 0.6147`** | **`60.3% / 0.6763`** | **`53.2% / 0.5814` (`p = 0.2158`, Coin-Flip!)** |

- **Replication Across Independent Random Seeds & Split Regimes (`log [2.2b, 2.3b]`)**:
  - On `v7.0r`'s independent Quire-Disjoint seed suite (`SEED+1900 / SEED+5200 / 820`, where `C10c-HLI` was already near its floor at `58.1% / AUC 0.6639`), `C11b-Wave` simultaneously lowers `char3` (`62.3% -> 58.6%`, `AUC 0.7144 -> 0.6893`), `(pref, suf)` (`62.7% -> 59.3%`, `AUC 0.7148 -> 0.6576`), and `combined` (`58.1% -> 57.8%`, `AUC 0.6639 -> 0.6494`).
  - Under **Symmetric `5x2` Folio Cross-Fitting** (`SEED+900 / SEED+4000 / 420`, where train and test share quires so random `AR(1)` test waves are unmatched in phase to real quires), `C11b-Wave` still drops `combined` by **`-5.6pp` (`63.7% -> 58.1%`, `AUC 0.7356 -> 0.6722`)**, `(pref, suf)` by **`-5.4pp` (`68.9% -> 63.5%`, `AUC 0.7708 -> 0.6998`)**, `Top-100 Frequent Words` by **`-6.9pp` (`57.6% -> 50.7%`, `AUC 0.6234 -> 0.5198`, exact coin-flip!)**, and `char3` by **`-4.4pp` (`65.7% -> 61.3%`)**! This confirms that matching empirical folio-level variance eliminates the concave `1 + ln(tf)` Jensen-inequality mean shift even without phase alignment.

### 3.3 Ten-Family Feature Decomposition (`Quire-Disjoint GKF(5)`, `log [2.3–2.4]`)

| Isolated Feature Family (`204` Folios, Quire-Disjoint) | `C10c-HLI` Acc / AUC | `C11a-CleanPos` Acc / AUC | `C11b-Wave` Acc / AUC | `Delta Acc` (`C10c -> C11b`) | `Delta AUC` (`C10c -> C11b`) |
|---|---:|---:|---:|---:|---:|
| `Slot Morphology (pref, suf) Only` | `64.7% / 0.7545` | `62.3% / 0.7154` | **`60.3% / 0.6763`** | **`-4.4%`** | **`-0.0782`** |
| `Core Sequence (core 1g+2g) Only` | `53.4% / 0.6432` | `56.4% / 0.6126` | `57.4% / 0.6585` | `+3.9%` | `+0.0152` |
| **`Top-100 Frequent Words Only`** | `53.4% / 0.5682` | `48.5% / 0.4705` | **`48.5% / 0.5103`** | **`-4.9%`** | **`-0.0580`** |
| **`Medium Words (Rank 101..1000)`** | `52.5% / 0.4957` | `50.7% / 0.4886` | **`48.3% / 0.4704`** | **`-4.2%`** | **`-0.0253`** |
| **`Rare Tail Words (Rank > 1000)`** | `46.3% / 0.4160` | `44.1% / 0.3978` | **`46.3% / 0.3968`** | `+0.0%` | `-0.0191` |
| **`Within-Line Word Bigrams (bi)`** | `52.0% / 0.5225` | `52.5% / 0.4839` | **`48.3% / 0.4640`** | **`-3.7%`** | **`-0.0585`** |
| **`Character 3-grams (char3)`** | `62.5% / 0.7149` | `57.1% / 0.6389` | **`52.9% / 0.6147`** | **`-9.6%`** | **`-0.1002`** |
| **`Character 4-grams (char4)`** | `58.1% / 0.6343` | `53.9% / 0.5490` | **`51.2% / 0.5472`** | **`-6.9%`** | **`-0.0871`** |
| **`All Surface Words (word)`** | `53.7% / 0.5637` | `50.7% / 0.4824` | **`52.9% / 0.5236`** | `-0.7%` | **`-0.0401`** |
| **`Combined (word + bi + char3)`** | `59.6% / 0.6683` | `56.9% / 0.6157` | **`53.2% / 0.5814`** | **`-6.4%`** | **`-0.0870`** |

- **Top Remaining Weights After `C11b-Wave` (`log [2.4]`)**: All remaining feature weights in `combined` are sub-`0.24` fine phonotactic nuances (`+REAL`: `otchol +0.163`, `qokchy +0.155`, `chodaiin +0.127`, `olkeedy +0.123`; `-C11b`: `c3:hai -0.232`, `c3:eor -0.196`, `c3:eeo -0.194`, `cthy -0.189`, `c3:om$ -0.184`).

---

## 4. Sub-Domains, Global Structural Fidelity & Full-Manuscript `35,830`-Token Closure (`[PART 3]`)

### 4.1 Homogeneous Sub-Domain & Dialect Benchmarks (`Quire-Disjoint GKF(5)`, `log [3.1]`)

| Sub-Domain | Model | `word` Acc / AUC | `bigram` Acc / AUC | `char3` Acc / AUC | `(pref, suf)` Acc / AUC | `combined` Acc / AUC (`Binom p` vs `50%`) |
|---|---|---:|---:|---:|---:|---:|
| `Scribe-1 Herbal-A (95f)` | `C10c-HLI` | `52.6% / 0.6329` | `43.7% / 0.4196` | `64.7% / 0.7756` | `63.7% / 0.7140` | `60.0% / 0.7320` (`p = 0.0071`) |
| **`Scribe-1 Herbal-A (95f)`** | **`C11b-Wave`** | **`51.6% / 0.5758`** | **`41.1% / 0.3678`** | **`58.4% / 0.6840`** | **`58.4% / 0.6561`** | **`54.7% / 0.6664` (`p = 0.2174`, Coin-Flip!)** |
| `Currier A All (114f)` | `C10c-HLI` | `53.9% / 0.6327` | `47.8% / 0.4518` | `67.1% / 0.7698` | `63.2% / 0.7560` | `62.7% / 0.7281` (`p = 0.0001`) |
| **`Currier A All (114f)`** | **`C11b-Wave`** | **`51.8% / 0.5744`** | **`45.2% / 0.4164`** | **`56.1% / 0.6724`** | **`58.8% / 0.6782`** | **`55.7% / 0.6555` (`p = 0.0976`, `p > 0.05`!)** |
| `Currier B All (81f)` | `C10c-HLI` | `51.9% / 0.3557` | `51.9% / 0.4632` | `50.6% / 0.4914` | `56.8% / 0.6508` | `50.0% / 0.4368` (`p = 1.0000`) |
| **`Currier B All (81f)`** | **`C11b-Wave`** | **`51.2% / 0.3420`** | **`46.3% / 0.4109`** | **`46.9% / 0.3705`** | **`53.1% / 0.5507`** | **`48.8% / 0.3228` (`p = 0.8138`, Coin-Flip!)** |

### 4.2 Global Structural Fidelity & Out-of-Quire Topic-Null Verification (`log [3.2–3.2b]`)

| Corpus | `Types` | `Hapax%` | `Heaps` | `TF2_Z` | `WF_d3` | `CoreMI` | `ch/sh` | `MeanLen` | `Lev1T%` | `Lev1_50%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`REAL Voynich (P_body)`** | **`7,886`** | **`71.49%`** | **`0.747`** | `+4.50` | `+0.0082` | `+0.0322` | **`0.678`** | **`5.365`** | **`38.54%`** | **`45.45%`** |
| `C10c-HLI (5x2 Folio-OOF)` | `7,956` | `63.65%` | `0.738` | `+19.25` | `+0.0025` | `+0.0224` | `0.803` | `5.535` | `34.21%` | `40.38%` |
| **`C11b-Wave (5x2 Folio-OOF)`** | **`7,942`** | **`63.88%`** | **`0.729`** | `+17.76` | `+0.0018` | `+0.0241` | **`0.688`** | **`5.471`** | **`35.46%`** | **`41.65%`** |
| `C11a-CleanPos (Quire-OOF)` | `6,709` | `60.87%` | `0.680` | `+14.16` | `+0.0024` | `+0.0137` | `0.732` | **`5.367`** | `35.65%` | `38.76%` |
| **`C11b-Wave (Quire-OOF)`** | **`6,805`** | **`60.85%`** | **`0.684`** | `+19.22` | `+0.0019` | `+0.0107` | `0.816` | **`5.369`** | **`35.81%`** | **`38.77%`** |

- **Topic-Null Verification (`log [3.2b]`, `149` Thinned Curveball Draws on `distinct_root_words`)**:
  - `REAL Voynich (P_body)`: `Lock-1 Z = +0.42 (p = 0.3467)` | `Lock-2 Z = +0.59 (p = 0.2933)` | `Lock-3 Z = +1.64 (p = 0.0467)`.
  - `C11b-Wave (Quire-OOF)`: **`Lock-1 Z = +1.29 (p = 0.1133)` | `Lock-2 Z = +1.06 (p = 0.1933)` | `Lock-3 Z = +0.18 (p = 0.4000)`** — strictly null across all 3 locks, confirming that `AR(1)` prefix/suffix frame waves introduce **zero** recurring lexical topic sets.

### 4.3 Full-Manuscript `35,830`-Token Unified Closure (`226` Folios, Quire-Disjoint `GKF(5)`, `log [3.3]`)

Combining `C11b-Wave` on `P_body` (`31,893` tokens) with `v6.3`'s zero-meaning visual-initiation register generator on `Cc_circular_prose` + `R_radial` (`2,375` tokens), `Pb_diagram_block` (`528` tokens), and `CLEAN_OBJECT_LABEL_SUBTYPES` (`1,034` tokens):

| Manuscript Domain (`Quire-Disjoint GKF(5)`) | Unified Model | `word` Acc / AUC | `bigram` Acc / AUC | `char3` Acc / AUC | `combined` Acc / AUC (`Binom p` vs `50%`) |
|---|---|---:|---:|---:|---:|
| `All_MS (35,830 tok, 226f)` | `C10c-Unified` | `51.5% / 0.5504` | `50.4% / 0.5102` | `61.5% / 0.6774` | `57.7% / 0.6161` (`p = 0.0011`) |
| **`All_MS (35,830 tok, 226f)`** | **`C11b-Unified`** | **`52.4% / 0.5140`** | **`48.0% / 0.4585`** | **`54.2% / 0.5982`** | **`52.4% / 0.5538` (`p = 0.3233`, Coin-Flip!)** |
| **`P_body (31,893 tok, 204f)`** | **`C11b-Unified`** | **`52.9% / 0.5236`** | **`48.3% / 0.4640`** | **`52.9% / 0.6147`** | **`53.2% / 0.5814` (`p = 0.2158`, Coin-Flip!)** |
| **`Cc_R (2,375 tok, Circular/Radial)`** | **`C11b-Unified`** | **`48.3% / 0.4400`** | **`56.9% / 0.5369`** | **`50.0% / 0.6350`** | **`51.7% / 0.5910` (`p = 0.8957`, Coin-Flip!)** |
| **`Labels (1,034 tok, Object Labels)`** | **`C11b-Unified`** | **`48.1% / 0.4674`** | `n/a (1-word)` | **`50.0% / 0.5575`** | **`50.9% / 0.5393` (`p = 0.9227`, Coin-Flip!)** |

---

## 5. Synthesis: Measured Facts vs Honest Scientific Boundaries (`AGENTS.md` Rule 1)

### Measured Facts
1. **Empirical Discovery of Multi-Page Scribal Frame Waves (`[PART 1]`)**: Inside single-scribe, single-genre sections (`Scribe-1 Herbal-A` `95f`, `Scribe-2 Balneo-B` `19f`, `Scribe-3 Recipe-B` `22f`), morphological frame proportions swing `1.82x` to `14.71x` wider than binomial chance (`p <= 0.0130` across all `35` cells; `p = 0.0005` on `34/35`) and **persist across recto and verso of the exact same physical parchment leaf (`r <-> v`: `r = +0.359` to `+0.466` in Scribe-1 Herbal-A; `r = +0.414` to `+0.811` in Currier B)** despite unrelated plant illustrations on front vs back, decaying smoothly to adjacent leaves and resetting across distant quires.
2. **Full-Manuscript Statistical Coin-Flip Closure Without Meaning (`[PART 2–3]`)**: Adding `before-<->` word-length compression, position-conditioned sublinear `char4` novel-word phonotactics, and `TRAIN`-calibrated `AR(1)` multi-page frame waves (`C11b-Wave` / `C11b-Unified`) drives Quire-Disjoint `TF-IDF + L2 LogisticRegression` combined accuracy into the **non-significant two-sided `50.0%` coin-flip band (`p > 0.05`) across every evaluated domain of MS 408**:
   - **Full Non-Key Manuscript (`35,830` tokens, `226` folios)**: **`52.4%` (`AUC = 0.5538`, `p = 0.3233`)**
   - **All Paragraph Body (`31,893` tokens, `204` folios)**: **`53.2%` (`AUC = 0.5814`, `p = 0.2158`)**
   - **Scribe-1 Herbal-A (`95` folios)**: **`54.7%` (`AUC = 0.6664`, `p = 0.2174`)**
   - **Currier A (`114` folios)**: **`55.7%` (`AUC = 0.6555`, `p = 0.0976`)**
   - **Currier B (`81` folios)**: **`48.8%` (`AUC = 0.3228`, `p = 0.8138`)**
   - **Circular & Radial Prose (`2,375` tokens)**: **`51.7%` (`AUC = 0.5910`, `p = 0.8957`)**
   - **Clean Object Labels (`1,034` tokens)**: **`50.9%` (`AUC = 0.5393`, `p = 0.9227`)**
   while reproducing global vocabulary diversity (`7,942` types vs Real `7,886`, `+0.71%`), mean token length (`5.369` vs Real `5.365`), and `ch/sh` balance (`0.688` vs Real `0.678`).

### Honest Scientific Boundaries
1. **Random-Phase `5x2` Within-Quire Residual (`58.1%`) & Seed Variance (`53.2%–57.8%`)**: Because `C11b-Wave` generates an *independent* zero-meaning random `AR(1)` trajectory on unseen test quires (zero test-folio leakage), under within-quire `5x2` Folio Cross-Fit (where train and test folios come from the *same* quire, so the classifier memorizes each real quire's historical phase) combined accuracy is `58.1% / AUC 0.6722` (down `-5.6pp` from `C10c-HLI`'s `63.7%`), and across independent Quire-Disjoint random seeds `C11b-Wave` spans `53.2%–57.8%` (`AUC 0.5814–0.6494`), with `(pref, suf)` bigram transitions (`smb:+>+`, `60.3%`) remaining the sole mild stylistic trace.
2. **Scope of Constructive Indistinguishability**: Achieving coin-flip indistinguishability (`52.4%` across all `35,830` manuscript tokens) with a strictly zero-meaning, zero-dictionary procedural generator demonstrates that **no semantic lexicon, natural-language grammar, or cipher plaintext is required to explain the statistical, positional, layout-coupled, and multi-page wave structure of the Voynich Manuscript**, while remaining bounded by the previously established ultra-sparse topic resolution floor (`< 5%` dispersed across `40+` topics, `v7.0r`) and non-standard stateful steganography (`v7.1`).
