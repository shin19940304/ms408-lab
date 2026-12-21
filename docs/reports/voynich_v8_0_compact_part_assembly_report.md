# Voynich Manuscript (`ZL3b-n.txt`) Phase `v8.0` Research Report: Human Cognitive Memory Limit & Compact Part-Assembly Model (`C12-ChainParts`)

- **Branch**: `feat/v8-0-compact-part-assembly` (branched from `feat/v7-3-codicology-drawing-first-and-quire-order`, commit `50d35c8`)
- **Single Reproducible Script**: [`analyze_v8_0_compact_part_assembly.py`](analyze_v8_0_compact_part_assembly.py)
- **Exact 1-to-1 Execution Log**: [`logs/run_v8_0_compact_part_assembly.log`](logs/run_v8_0_compact_part_assembly.log) (`447.9s`, `exit=0`)
- **Environment & Determinism**: `Python 3.12.16` (`Linux-6.18.65-x86_64-with-glibc2.39`), `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `SEED = 42`, 3-seed Quire-Disjoint `GroupKFold(5)` schedule `[(1442, 5042, 520), (1942, 5242, 820), (2442, 5442, 520)]`
- **Read-Only Corpus Integrity (`ZL3b-n.txt`)**: SHA-256 verified bit-identical before and after execution (`bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`). Canonical `P_body`: `3,996` lines, `31,893` tokens, `7,886` types across `204` folios.

---

## Executive Summary

Phase `v7.3r` Carbon Peer Review (`[AUDIT 3.3]`) exposed a critical cognitive boundary in prior zero-meaning scribal models (`C11b-Wave` / `C11c-TrainRho`): although full-lexicon sampling (`~2,000` memorized word types per stratum) reaches unseen-quire surface-word coin-flip (`52.3%`), restricting memorized words to `Top-100` or `Top-300` words per stratum with a flat `char4` backoff degrades combined detectability to `80.6%–84.8%` / `75.7%–76.0%`.

Phase `v8.0` directly tests whether a 15th-century scribe needed to memorize `800–2,000` whole pseudo-words, or whether a compact inventory of dozens of reusable morphological parts (`Prefix + Core-Atom Chain + Suffix`) combined with paragraph-local 1-edit part echo, drawing-first collision buffering, and strictly `TRAIN`-estimated 4-page bifolio waves (`C12-ChainParts`, **zero `char4` character-ngram fallback**) can reproduce the manuscript's statistical and codicological structure.

### Headline Measured Findings (1-to-1 with `logs/run_v8_0_compact_part_assembly.log`)

1. **Zero Test-Quire Leakage Verified (`[PART 0]`)**: Overwriting every held-out test word and core with `"zzzzz"` and raw IVTFF with `"POISON_CANARY"` yields **`2,487 / 2,487` (`100.000%`) bit-identical generated tokens** for both `C12-Chain(K=0, B=65)` and `C12-Chain(K=50, B=65)`, with identical `TRAIN`-estimated wave persistence (`rho_s = 0.535, rho_i = 0.225`).
2. **65-Part Morphological Closure Across Unseen Quires (`[PART 1]`)**: While fixed 3-slot decomposition (`Prefix + Core + Suffix`) covers only `75.46%` of out-of-quire tokens (`42.29%` of types) even at `120` slot entries, **minimal syllable-chain decomposition (`Prefix + Core-Atom Chain + Suffix`) covers `91.77%` of unseen-quire tokens (`82.57%` of types) with `50` slot entries (`40.0` unique strings), `98.85%` (`96.95%` of types) with `65` slot entries (`55.0` unique strings), and `99.78%` (`99.42%` of types) with `70` slot entries (`59.0` unique strings)**. This holds uniformly across individual scribes (`Scribe 1: 97.9%`, `Scribe 2: 98.9%`, `Scribe 3: 98.8%` at `B=65`).
3. **Cognitive-Budget Pareto Frontier (`[PART 2]`, 3-Seed `GKF(5)`)**:
   - **Zero whole-word memorization (`C12-Chain(K=0, B=65)`, `65` parts only, zero `char4`)** achieves `word = 61.2% ± 1.6%` and `combined = 71.8% ± 0.9%` (`AUC = 0.842`), outperforming `Memo-Top100 (+char4)` (`word = 82.8% ± 1.9%`, `combined = 84.8% ± 3.5%`, `AUC = 0.944`) by **`-21.6pp` on `word`** and **`-13.0pp` on `combined`** with zero memorized words.
   - **Hybrid compact memory (`C12-Chain(K=50, B=65)`, `115` primitives)** reaches `word = 58.9% ± 2.7%`, `bi = 59.0% ± 2.2%`, `combined = 66.4% ± 1.9%` (`-18.4pp` below `Memo-Top100` at comparable memory cost).
   - **Matching `Memo-Top800` at 1/3 the memory (`C12-Chain(K=200, B=65)`, `265` primitives)** achieves `word = 56.0% ± 1.5%`, `bi = 56.3% ± 0.6%`, **`combined = 64.1% ± 0.7%`**, edging out `Memo-Top800 (+char4)` (`64.2% ± 0.3%`) with roughly one-third the memorized primitives.
   - **Honest Residual Wall Identified**: Even at `K=200, B=65`, `C12-Chain` does **not** reach full-lexicon `C11c-TrainRho` (`word = 52.3%`, `bi = 47.3%`, `char3 = 57.4%`, `combined = 56.4%`), leaving an **`~8–11pp` residual in `char3` (`68.4%` vs `57.4%`) and `word_bigram` (`56.3%` vs `47.3%`)**. Thus, compact part assembly reduces required lexical memory by `3x–7x`, while full coin-flip closure still reflects additional practiced multi-part/word-level scribal habits beyond a 2nd-order atom chain.
4. **Superior Simultaneous Structural & Physical Fidelity (`[PART 3]`)**: `C12-Chain(K=50, B=65)` and `(K=200, B=65)` simultaneously match **all four** physical/structural benchmarks—and actually **outperform full-lexicon `C11c-TrainRho`** on open-vocabulary productivity (`Hapax 67.6%–68.1%`, `Heaps beta 0.712–0.714` vs `REAL 71.5% / 0.747` and `C11c 61.0% / 0.679`), paragraph-local `Lev==1` echo with `<%>` reset (`2.77%–3.00%` same-para vs `2.01%–2.37%` cross-para vs `REAL 3.29% vs 2.46%`), `<->` drawing-edge bare-gallows elimination (`0.00%`, `o+tkpf = 17.88%–20.16%`, `Bef<=3ch = 27.1%–28.0%`), and **Strict 7-Frame non-center 4-page bifolio cohesion (`Z = -3.30, p = 0.0020` at `K=50`; `Z = -2.71, p = 0.0030` at `K=200`, whereas `Memo-Top100` collapses to `Z = -0.20, p = 0.4203`)**.
5. **Single Shared Core Table Across All 5 Scribes (`[PART 4]`)**: One single global `65`-part core inventory covers **`98.20%–99.42%` of tokens (`95.50%–98.52%` of types)** across **all 5 scribes (`Hands 1–5`)** (`Top-40` part Jaccard `0.739–0.905`, cosine similarity `0.9081–0.9816`). Scribes share essentially the same compact part inventory while differing strongly in **recipe proportions** (e.g., `Scribe 1`: `S:or 2.03x, M:cth 2.02x, S:ol 1.92x`; `Scribe 2`: `S:edy 1.96x, M:q 1.61x`; `Scribe 3`: `P:l 1.65x, M:ai 1.48x, S:ain 1.47x`; `Scribe 4`: `S:m 3.50x`; `Scribe 5`: `S:eody 4.03x`).

---

## 1. `[PART 0]` Provenance, Methodological Controls & Poison-Canary Audit

### 1.1 Standard Controls Inherited from `v7.3r` Peer Review
- **Zero Hardcoded Wave Persistence**: `(rho_sheet, rho_inter)` is estimated strictly from `TRAIN` quires inside every CV fold via binomial-noise disattenuation (`aud73.estimate_disattenuated_bifolio_rhos_from_train`). On Fold 0, this yields `rho_sheet = 0.535, rho_inter = 0.225`.
- **Strict 7-Frame Morphological Vector (`vec7_strict_frames`)**: Separates `-ey/-eey` from strict `pure -y` (`not endswith(('dy', 'ey'))`), fixing `v7.3` Defect 1B.
- **Zero `char4` Fallback in `C12-ChainParts`**: Unlike `Memo-TopK` (which routes dropped tail mass to a `TRAIN`-fitted `char4` LM), `C12-ChainParts` generates every non-staple word strictly by assembling parts from its budgeted `(P, M, S)` inventory plus pure part-level 1-edit paragraph echo.
- **Zero Reliance on Retracted Hypotheses**: All retracted claims listed in `AGENTS.md` Rule 5 are excluded.

### 1.2 Measured Active Poison-Canary Results
Overwriting all held-out test words (`te_fols[:6]`, `2,487` tokens) with `"zzzzz"` before calling `fit_and_gen_c12_chain`:
- `C12-Chain(K=0, B=65)`: **`2,487 / 2,487` (`100.000%`) bit-identical tokens**, zero `"zzzzz"` emitted, `rho_s = 0.535, rho_i = 0.225`.
- `C12-Chain(K=50, B=65)`: **`2,487 / 2,487` (`100.000%`) bit-identical tokens**, zero `"zzzzz"` emitted, `rho_s = 0.535, rho_i = 0.225`.

---

## 2. `[PART 1]` Minimal Morphological Part Decomposition & Out-of-Quire Coverage Curve

### 2.1 Measured Facts: Fixed 3-Slot (`P + C + S`) vs Atom-Chain (`P + M* + S`)
In every fold of Quire-Disjoint `GKF(5)`, the top-`B` parts (`SlotBudget = nP + nCore + nS`) were selected **strictly from `TRAIN` quires** and evaluated on unseen `TEST` quires (`31,893` OOF tokens):

| Decomposition Scheme | Slot Budget (`P+Core+S`) | Unique Strings | OOF Token Coverage | OOF Type Coverage | `+Top30` Tok% | `+Top50` Tok% |
|---|---:|---:|---:|---:|---:|---:|
| `3-Slot Fixed (7+13+10)` | `30` | `23.6` | `37.42%` | `10.43%` | `41.34%` | `43.59%` |
| `3-Slot Fixed (7+23+20)` | `50` | `37.4` | `58.44%` | `22.23%` | `58.72%` | `58.80%` |
| `3-Slot Fixed (7+45+28)` | `80` | `66.6` | `68.84%` | `33.40%` | `68.84%` | `68.84%` |
| `3-Slot Fixed (7+80+33)` | `120` | `105.4` | `75.46%` | `42.29%` | `75.46%` | `75.46%` |
| `Atom-Chain (7+13+10)` | `30` | `23.8` | `54.36%` | `37.31%` | `58.24%` | `60.53%` |
| **`Atom-Chain (7+18+25)`** | **`50`** | **`40.0`** | **`91.77%`** | **`82.57%`** | **`91.77%`** | **`91.85%`** |
| **`Atom-Chain (7+25+33)`** | **`65`** | **`55.0`** | **`98.85%`** | **`96.95%`** | **`98.85%`** | **`98.85%`** |
| **`Atom-Chain (7+30+33)`** | **`70`** | **`59.0`** | **`99.78%`** | **`99.42%`** | **`99.78%`** | **`99.78%`** |

### 2.2 Measured Facts: By-Scribe Out-of-Quire Atom-Chain Coverage
Training strictly on `TRAIN` quires of the **same scribe** and evaluating on unseen `TEST` quires of that scribe:

| Scribe Stratum | Tokens | `B=30` Tok (Typ) | `B=50` Tok (Typ) | **`B=65` Tok (Typ)** | `B=70` Tok (Typ) |
|---|---:|---:|---:|---:|---:|
| `Scribe 1 (Herbal/Ph-A)` | `9,758` | `61.3% (44.6%)` | `91.0% (83.6%)` | **`97.9% (96.0%)`** | `99.6% (99.3%)` |
| `Scribe 2 (Balneo/H-B)` | `9,707` | `59.2% (47.6%)` | `93.4% (86.1%)` | **`98.9% (97.5%)`** | `99.8% (99.7%)` |
| `Scribe 3 (Recipes-B)` | `10,833` | `53.6% (42.3%)` | `91.0% (84.5%)` | **`98.8% (96.8%)`** | `99.4% (98.4%)` |

**Key Structural Observation**: Fixed 3-slot decomposition stalls because compound Voynich cores (`kch, tch, cth, chckh, lch, eeo, ...`) fragment into `3,287` distinct core strings. Segmenting the core into short reusable Voynich atoms (`ch, sh, k, t, p, f, ckh, cth, e, ee, o, a, d, l, r, s, ...`) collapses the entire `7,886`-type manuscript vocabulary onto **`55–59` unique morphological primitives (`65–70` slot entries)** with `98.85%–99.78%` unseen-quire token coverage.

---

## 3. `[PART 2]` Cognitive-Budget Pareto Frontier (3-Seed Quire-Disjoint `GKF(5)`)

### 3.1 Measured Facts (3-Seed Mean ± SD Across `1,224` Folio Documents per Model)

| Model | Memorized Primitives | OOF Types | Hapax `%` | `word` (`±SD`) | `bi` (`±SD`) | `char3` (`±SD`) | `(pref,suf)` (`±SD`) | `combined` (`±SD`, `AUC`, `p>.05`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Memo-Top100 (+char4)` | `100w + char4` | `7,130` | `65.3%` | `82.8 ± 1.9%` | `60.7 ± 0.5%` | `72.9 ± 3.1%` | `76.1 ± 2.7%` | `84.8 ± 3.5% (0.944, 0/3)` |
| `Memo-Top800 (+char4)` | `800w + char4` | `7,134` | `63.2%` | `54.8 ± 0.6%` | `51.5 ± 3.1%` | `59.4 ± 0.5%` | `63.9 ± 1.9%` | `64.2 ± 0.3% (0.708, 0/3)` |
| `C11c-TrainRho (Full ~2k)` | `~2,000w` | `6,717` | `60.7%` | **`52.3 ± 1.3%`** | **`47.3 ± 1.0%`** | **`57.4 ± 2.1%`** | **`57.5 ± 0.6%`** | **`56.4 ± 1.4% (0.616, 1/3)`** |
| **`C12-Chain (K=0, B=65)`** | **`65 (0w + 65p)`** | `6,555` | `66.2%` | **`61.2 ± 1.6%`** | `65.1 ± 1.8%` | `70.5 ± 1.8%` | `68.5 ± 1.7%` | **`71.8 ± 0.9% (0.842, 0/3)`** |
| **`C12-Chain (K=50, B=65)`** | **`115 (50w + 65p)`** | `6,951` | **`67.9%`** | **`58.9 ± 2.7%`** | **`59.0 ± 2.2%`** | `68.1 ± 0.5%` | `65.0 ± 2.4%` | **`66.4 ± 1.9% (0.787, 0/3)`** |
| **`C12-Chain (K=200, B=65)`** | **`265 (200w + 65p)`** | `6,623` | **`68.5%`** | **`56.0 ± 1.5%`** | **`56.3 ± 0.6%`** | `68.4 ± 0.3%` | `63.9 ± 2.6%` | **`64.1 ± 0.7% (0.761, 0/3)`** |

### 3.2 Objective Quantitative Takeaways from the Pareto Curve
1. **Massive Cognitive-Cost Compression Over Word Memorization**:
   - At `~65–115` total primitives, `C12-Chain` (`71.8%` at `K=0`, `66.4%` at `K=50`) beats `Memo-Top100 (+char4)` (`84.8%`) by **`13.0–18.4` percentage points** on `combined` and **`21.6–23.9` percentage points** on `word`—without any `char4` character-ngram backoff.
   - At `265` primitives (`200` staples + `65` parts), `C12-Chain` (`64.1% ± 0.7%`) matches and slightly beats `Memo-Top800 (+char4)` (`64.2% ± 0.3%`) at **one-third the primitive budget**.
2. **Exact Location of the Remaining Residual Gap (`~8–11pp`)**:
   - Even at `K=200, B=65`, `C12-Chain` (`word = 56.0%`, `bi = 56.3%`, `char3 = 68.4%`, `combined = 64.1%`) remains **`+7.7pp` above full-lexicon `C11c-TrainRho` (`56.4%`)** on `combined`, driven primarily by `char3` (`68.4%` vs `57.4%`, `+11.0pp`) and `word_bigram` (`56.3%` vs `47.3%`, `+9.0pp`).
   - This proves that **a pure 2nd-order 65-part assembly chain does NOT by itself close `char3` to coin-flip**: real Voynich scribes exhibit additional mid-frequency multi-part/word-level phonotactic and lexical-collocation habits beyond pairwise part transitions.

---

## 4. `[PART 3]` Simultaneous Structural & Physical Fidelity Audit (Canonical Seed 0 OOF)

All models were evaluated on the exact same canonical Seed 0 Quire-Disjoint OOF corpus (`31,893` tokens) across vocabulary productivity, paragraph-local 1-edit echo (`<%>` boundary reset), `<->` drawing-edge collision mechanics, and **Strict 7-Frame non-center 4-page bifolio cohesion** (`2,000` within-quire permutations):

| Model | OOF Types | Hapax `%` | Heaps `beta` | `k=1 Lev==1` Same (Cross-`<%>`) | `After-<->` Bare `t/k/p/f` | `After-<->` `o+t/k/p/f` | `Before-<->` `<=3ch` | Strict 7-Frame `Same / Adj / Oth` (`Within-Quire Z`, `p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`REAL Voynich (P_body 204f)`** | **`7,886`** | **`71.5%`** | **`0.747`** | **`3.29% (2.46%)`** | **`0.27%`** | **`17.74%`** | **`32.6%`** | **`1.876 / 2.606 / 2.603 (Z = -4.61, p = 0.0005)`** |
| `C11c-TrainRho (Full ~2k)` | `6,811` | `61.0%` | `0.679` | `2.08% (2.62%)` | `0.00%` | `17.74%` | `25.4%` | `2.267 / 2.436 / 2.381 (Z = -2.03, p = 0.0250)` |
| `Memo-Top100 (+char4)` | `7,195` | `65.3%` | `0.697` | `2.13% (1.65%)` | `2.15%` | `16.67%` | `25.8%` | `2.455 / 2.350 / 2.276 (Z = -0.20, p = 0.4203)` |
| `C12-Chain (K=0, B=65)` | `6,630` | `66.0%` | `0.695` | `2.60% (2.38%)` | `0.00%` | `18.68%` | `26.5%` | `2.325 / 2.450 / 2.365 (Z = -1.62, p = 0.0605)` |
| **`C12-Chain (K=50, B=65)`** | **`6,947`** | **`67.6%`** | **`0.714`** | **`2.77% (2.37%)`** | **`0.00%`** | **`17.88%`** | **`28.0%`** | **`2.207 / 2.610 / 2.540 (Z = -3.30, p = 0.0020)`** |
| **`C12-Chain (K=200, B=65)`** | **`6,576`** | **`68.1%`** | **`0.712`** | **`3.00% (2.01%)`** | **`0.00%`** | **`20.16%`** | **`27.1%`** | **`2.199 / 2.538 / 2.371 (Z = -2.71, p = 0.0030)`** |

### Key Measured Structural Contrasts
1. **Why `Memo-Top100` Fails Physically**: Routing `~60%` of tokens to a flat `char4` generator destroys both `<->` bare-gallows avoidance (`2.15%` bare gallows vs `0.27%` real) and 4-page bifolio wave cohesion (`Z = -0.20, p = 0.4203`, complete null).
2. **Why `C12-Chain (K=50..200, B=65)` Succeeds Simultaneously**: Because wave multipliers act directly on the `Prefix`, `ch/sh` core atom, and `Suffix` choices during part assembly, **`C12-Chain(K=50, B=65)`** reproduces all four physical/structural domains simultaneously:
   - Higher `Hapax%` (`67.6%`) and `Heaps beta` (`0.714`) than full-lexicon `C11c-TrainRho` (`61.0% / 0.679`);
   - Authentic within-paragraph `Lev==1` elevation with `<%>` boundary reset (`2.77% -> 2.37%` at `K=50`; `3.00% -> 2.01%` at `K=200`);
   - Exact `<->` right-of-gap bare-gallows elimination (`0.00%`), `o+tkpf` cushion matching (`17.88%` vs real `17.74%`), and left-of-gap shortening (`28.0%`);
   - Significant Strict 7-Frame non-center 4-page bifolio cohesion (`Z = -3.30, p = 0.0020` at `K=50`; `Z = -2.71, p = 0.0030` at `K=200`), using strictly `TRAIN`-estimated `(rho_sheet, rho_inter)`.

---

## 5. `[PART 4]` Scribe 1–5 Part-Inventory vs Recipe-Proportion Diagnostic

Testing a **single global 65-part core table** (`7` Prefixes + `25` Core Atoms + `33` Suffixes) across all 5 paleographic scribes (`Hands 1–5`):

### 5.1 Single-Table Coverage & Signature Lifted Parts per Scribe

| Scribe (`$H`) | Tokens | Types | Shared-65 Token Cov | Shared-65 Type Cov | Top-5 Signature Parts (Lift vs MS Mean) |
|---|---:|---:|---:|---:|---|
| `Scribe 1` | `9,758` | `3,291` | **`98.20%`** | **`95.50%`** | `S:or (2.03x)`, `M:cth (2.02x)`, `S:eor (1.92x)`, `S:ol (1.92x)`, `M:s (1.75x)` |
| `Scribe 2` | `9,707` | `2,613` | **`99.42%`** | **`97.90%`** | `S:edy (1.96x)`, `M:q (1.61x)`, `S:eedy (1.57x)`, `S:dy (1.49x)`, `P:s (1.32x)` |
| `Scribe 3` | `10,833` | `3,614` | **`99.05%`** | **`97.18%`** | `P:l (1.65x)`, `M:ai (1.48x)`, `S:ain (1.47x)`, `S:eedy (1.39x)`, `S:eey (1.39x)` |
| `Scribe 4` | `351` | `271` | **`98.86%`** | **`98.52%`** | `S:m (3.50x)`, `S:eody (2.36x)`, `M:eo (2.08x)`, `S:ey (1.91x)`, `S:al (1.90x)` |
| `Scribe 5` | `813` | `538` | **`98.77%`** | **`98.14%`** | `S:eody (4.03x)`, `M:f (2.29x)`, `S:d (2.07x)`, `M:eo (2.05x)`, `S:dy (1.90x)` |

### 5.2 Pairwise Inventory Overlap (`Top-40` Jaccard) vs Recipe Distance (`Cosine`, `JSD`)

| Scribe Pair | `Top-40` Jaccard | Cosine Similarity | Jensen-Shannon Divergence (`bits`) |
|---|---:|---:|---:|
| `Scribe 2 vs 3` *(both Currier B)* | **`0.905`** | **`0.9816`** | **`0.0153`** |
| `Scribe 1 vs 4` | `0.860` | `0.9727` | `0.0322` |
| `Scribe 3 vs 4` | `0.818` | `0.9439` | `0.0595` |
| `Scribe 2 vs 5` | `0.778` | `0.9740` | `0.0297` |
| `Scribe 3 vs 5` | `0.778` | `0.9730` | `0.0314` |
| `Scribe 4 vs 5` | `0.739` | `0.9571` | `0.0473` |
| `Scribe 1 vs 5` | `0.778` | `0.9353` | `0.0675` |
| `Scribe 2 vs 4` | `0.778` | `0.9272` | `0.0683` |
| `Scribe 1 vs 3` *(Currier A vs B)* | `0.778` | `0.9239` | `0.0709` |
| `Scribe 1 vs 2` *(Currier A vs B)* | `0.778` | `0.9081` | `0.0736` |

**Measured Conclusion**: All 5 scribes draw from **essentially the same single 65-part core inventory** (`98.20%–99.42%` token coverage; `Top-40` Jaccard `0.739–0.905`), while varying their **recipe weights** (most sharply between Currier-A `Scribe 1` and Currier-B `Scribes 2/3`, `JSD = 0.0709–0.0736 bits`, vs `0.0153 bits` between `Scribe 2` and `Scribe 3`).

---

## 6. Strict Separation of Measured Facts vs Bounded Interpretation (`AGENTS.md` Rule 1)

### 6.1 Measured Facts Established in Phase `v8.0`
1. `55` unique morphological strings (`65` slot entries: `7P + 25M + 33S`) cover `98.85%` of unseen-quire body tokens (`96.95%` of types) and `98.20%–99.42%` across all five scribes individually.
2. Zero-lexicon compact part assembly (`C12-Chain(K=0, B=65)`, zero `char4`) achieves `word = 61.2% ± 1.6%` / `combined = 71.8% ± 0.9%` on unseen quires, beating `Memo-Top100 (+char4)` (`82.8% / 84.8%`) by `13–22pp`.
3. Adding `50–200` high-frequency staple words (`115–265` total primitives) drives unseen-quire `word` to `56.0%–58.9%` and `combined` to `64.1%–66.4%` (matching `Memo-Top800`'s `64.2%` at `1/3` the primitive budget) while simultaneously reproducing `Hapax%` (`67.6%–68.1%`), `Heaps beta` (`0.712–0.714`), paragraph `Lev==1` echo with `<%>` reset (`2.77%–3.00%` vs `2.01%–2.37%`), `<->` bare-gallows avoidance (`0.00%`), and Strict 7-Frame non-center 4-page bifolio cohesion (`Z = -3.30, p = 0.0020`).
4. An `~8–11pp` residual gap remains in `char3` (`68.4%` vs `57.4%`) and `word_bigram` (`56.3%` vs `47.3%`) between `C12-Chain(K=200, B=65)` and full-lexicon `C11c-TrainRho` (`56.4%`).

### 6.2 Bounded Cognitive & Historical Interpretation
- **No `2,000`-Word Rote Dictionary Required**: A 15th-century workshop scribe did **not** need to memorize `800–2,000` isolated pseudo-words. A **single shared workshop set of ~55–65 morphological parts** plus **`~50–200` habitual staple words** (comparable to the motor repertoire of a practiced calligrapher or glossolalic writer) already accounts for nearly all surface-word diversity, open-vocabulary hapax growth, paragraph-local 1-edit echo, drawing-collision avoidance, and 4-page bifolio drift waves.
- **What the Remaining `8–11pp` `char3` / `bi` Residual Implies**: The residual gap between `C12-Chain` (`64.1%`) and full-lexicon `C11c-TrainRho` (`56.4%`) indicates that real scribes did not assemble every non-staple word via a memoryless 2nd-order part chain alone; they also retained practiced multi-part templates/collocations (higher-order syllable-to-suffix constraints and habitual mid-frequency word-pair routines) that further tighten `char3` phonotactics and 2-word transitions. Testing whether a compact set of **multi-part templates / compound stems** closes this final `8pp` `char3` gap without expanding the memorized word list is the natural target for Phase `v8.1`.
