# Independent Third-Party Peer Review & Adversarial Stress-Test Report: Phases `v8.0`–`v8.1` (`Carbon` Audit of Compact Part Assembly, Hidden Parameter Complexity, Template Residuals & Natural-Language Controls)

- **Reviewed Targets (`feat/v8-1-residual-templates`, HEAD `250b462`, base `50d35c8`)**:
  1. **Phase `v8.0` (`aaca632`)**: [`analyze_v8_0_compact_part_assembly.py`](analyze_v8_0_compact_part_assembly.py) / [`logs/run_v8_0_compact_part_assembly.log`](logs/run_v8_0_compact_part_assembly.log) (`447.9s`, `SEED = 42`) / [`voynich_v8_0_compact_part_assembly_report.md`](voynich_v8_0_compact_part_assembly_report.md)
  2. **Phase `v8.1` (`250b462`)**: [`analyze_v8_1_residual_templates.py`](analyze_v8_1_residual_templates.py) / [`logs/run_v8_1_residual_templates.log`](logs/run_v8_1_residual_templates.log) (`537.8s`, `SEED = 42`, `PYTHONHASHSEED = 42`) / [`voynich_v8_1_residual_templates_report.md`](voynich_v8_1_residual_templates_report.md)
- **Independent Adversarial Verification Script & Log**:
  - [`audit_v8_1_carbon_review.py`](audit_v8_1_carbon_review.py) / [`logs/run_v8_1_carbon_audit.log`](logs/run_v8_1_carbon_audit.log) (`384.2s`, `exit=0`, `SEED = 42`, `PYTHONHASHSEED = 42`, `Python 3.12.16`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `ZL3b-n.txt` read-only invariance verified before and after execution via SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`)
- **Overall Final Verdict**: **PASS ON CORE GENERATIVE & STRUCTURAL DISCOVERIES, SUBJECT TO 4 CONCRETE CODE BUG FIXES (`C12v3-Clean`) & 4 MANDATORY SCIENTIFIC RECALIBRATIONS**
  - Zero test-quire leakage (`2,487 / 2,487` `100.000%` bit-identical poison-canary tokens), 1-to-1 log-to-report numerical parity (`10/10` in `v8.0`, `12/12` in `v8.1`), and zero reliance on retracted hypotheses (`AGENTS.md` Rule 5) are verified.
  - **Core empirical results survive—and strengthen—after bug repair**: Our 100% deterministic, zero-`valid_c3` repaired model **`C12v3-Clean(K=200, B=75, T=80)`** achieves **`combined = 57.1% (AUC = 0.649)`** on canonical Seed 0 (`word = 52.2%`, `bi = 49.0%`, `char3 = 62.0%`, `(p,s) = 55.4%`) and **`58.4 ± 1.0% (AUC = 0.654)`** across 3 seeds (`GKF(5)`), while **restoring 4-page Strict 7-Frame bifolio cohesion from `v8.1`'s collapsed `Z = -1.18 (p = 0.1204)` to `Z = -3.12 (p = 0.0005)` (`3-seed mean Z = -2.38 ± 0.57`)**.
  - **Symmetric Natural-Language & Prior-Literature Controls Confirm Non-Triviality**: Fitting the **exact same `C12v3(K=200, B=75, T=80)` architecture** (`~11,000` parameters, Italian-native affixes/digraphs/templates) to `31,893` tokens (`204` matched pages) of **Dante's 14th-century Italian (*Divina Commedia*)** fails completely (**`96.3%` detected, `AUC = 0.996`; `word = 94.4%`, `bi = 89.2%`, `char3 = 91.4%`**), and both **Rugg (2004)-style Fixed 3-Slot Cardan tables (`65` parts)** and **Timm & Schinner (2020) official self-citation output** are **`100.0%` detected (`AUC = 1.000`)**.
  - **Conversely, this review exposes 4 concrete code bugs and 4 major scientific overclaims**:
    1. **4 Code Bugs Fixed in `C12v3-Clean`**: (1A) `PYTHONHASHSEED` set-iteration nondeterminism in `v8.0`; (1B) an uncounted **`1,085`-trigram full-lexicon `valid_c3` leak** inside `v8.1` `_part_echo_v2`; (1C) an overly broad `i+i` collision rule that suppressed genuine Voynich `iii` (`aiiin, daiiin`: `170 -> 86`); and (1D) unmodulated `fast_bi` / `tk[0]`-only wave coupling that caused `v8.1`'s `K=200` bifolio wave collapse (`Z = -1.18`).
    2. **4 Mandatory Scientific Recalibrations**: (i) **"Symbol Count (`65–355`) vs Transition-Weight Complexity (`9,760–11,050` free parameters)"**: `C12` does *not* operate on 65–355 numbers alone—stripping its `4,685` 3/4-way stem-suffix conditional weights down to a memoryless 1st-order part table degrades detectability to **`95.8% (K=0)` / `78.4% (K=200)`**; (ii) **`v8.0 [PART 1]`'s `98.85%` `B=65` token coverage is trivially exceeded by Pliny's Latin (`99.61%`) and Dante's Italian (`99.91%`)** because `CORE_ATOMS` includes single ASCII letters (only *short core-chain concentration* `|M*| <= 2: 74.9% vs 18.4%–45.2%` and *generative closure* `57.1% vs 96.3%` are non-trivial); (iii) **Within-Quire `5x2` CV remains at `65.8 ± 1.2%` (`+7.4pp` above `GKF(5)`)**; and (iv) **unpooled single-scribe evaluation reveals exact coin-flip in `Scribe 2` (`50.0%, AUC = 0.499`) while pinpointing the remaining `char3` residual inside Currier-A `Scribe 1` (`char3 = 65.2%, comb = 60.7%`)**.

---

## 1. Checkpoint 1 — Code Integrity, 1-to-1 Parity, Poison-Canary Audit & 4 Concrete Code Bugs (`[AUDIT 1]`)

### 1.1 Verified Integrity Controls (`[1.1–1.3]`)
- **Read-Only Corpus**: `ZL3b-n.txt` SHA-256 (`bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`) verified bit-identical pre- and post-audit (`3,996` `P_body` lines, `31,893` tokens, `7,886` types, `204` folios).
- **1-to-1 Log/Markdown Parity**: Automated anchor checks confirm `10/10` headline figures in `v8.0` and `12/12` headline figures in `v8.1` match 1-to-1 between `.log` and `.md`.
- **Active Poison-Canary Zero-Leakage Proof**: Overwriting all `2,487` tokens/cores of held-out `te_fols[:6]` with `"zzzzz"` and raw IVTFF with `"POISON_CANARY"` yields **`2,487 / 2,487` (`100.000%`) bit-identical tokens** for `C12v3-Clean(K=200, B=75, T=80)` (`zero` `"zzzzz"` emitted).

### 1.2 Four Concrete Code & Design Bugs Uncovered and Repaired (`[1.4–1.5]`)

| Bug ID | Location | Exact Defect Uncovered | Repaired Verification (`C12v3-Clean`, `logs/run_v8_1_carbon_audit.log`) |
|---|---|---|---|
| **Bug 1A** *(Moderate)* | `analyze_v8_0...py` line 452 (`_part_echo_chain`) | Iterated directly over unsorted Python `set` `sg["allow_S"]` before indexing `cands[rng.integers(...)]`. Under `PYTHONHASHSEED=1` vs `PYTHONHASHSEED=2`, identical `SEED=42` calls emit different token-stream hashes (`174d1756508c29e3` vs `a1739145cfb1e52c`), explaining the `0.1–0.8pp` drift between `v8.0` and `v8.1` baseline runs. | Sorting all tie-breaks and part sets (`_det_norm_counter`, `allow_S_sorted`) in `C12v3-Clean` produces **`100%` identical hashes (`c933be32394808ab` == `c933be32394808ab`)** across arbitrary `PYTHONHASHSEED` values. |
| **Bug 1B** *(Major)* | `analyze_v8_1...py` lines 166–170 & 334 (`valid_c3`) | Under `junc_mode="soft_boundary"`, `_part_echo_v2` filtered candidates against `sg["valid_c3"]`, which harvested **`1,085` distinct character 3-grams from ALL `TRAIN` words (`wc_all`)**, smuggling unbudgeted full-lexicon phonotactics into a model advertised as *"355 primitives"*. | Deleting `valid_c3` completely (`0` external trigrams) and validating echo swaps strictly via budget-internal `(P, M0)` and `(M_last, S)` links (`p >= 0.01–0.015`) holds `aai = 0` (`REAL = 0`) and `^st = 8` (vs `v8.0`'s `22`) while **improving Seed-0 `combined` from `58.3%` to `57.1%` (`AUC 0.649`)**. |
| **Bug 1C** *(Minor)* | `analyze_v8_1...py` line 117 (`_has_glaring_collision`) | Penalizing `stem.endswith("i") and s.startswith("i")` inadvertently blocked genuine Voynich `ai + iin -> aiiin / daiiin`, depressing `iii` from `117` (`C12-Base`) to `86` (`REAL = 170`). | Narrowing the collision guard to `stem.endswith("i") and s.startswith("ai")` (blocking unattested `aiain`, `0` in real) restores `iii` from `86` to **`119`** while keeping `aai = 0`. |
| **Bug 1D** *(Major)* | `analyze_v8_1...py` lines 404–429 & 506–521 | (i) `fast_bi` emitted staple bigrams with **zero `wave_mults` modulation**; (ii) compound templates checked `"ch"/"sh"` only on `tk[0]` (missing `k-ch, t-ch, p-ch, l-ch`); and (iii) `tk is None` (single-atom chain) received `m = 1.0` while compound templates received boost multipliers. Together, this collapsed Seed-0 `Strict 7-Frame Bifolio Z` at `K=200` from `-3.01` to **`-1.18 (p = 0.1204)`**. | Wave-modulating `fast_bi_w`, checking `any("ch" in x for x in tk)`, and renormalizing compound template mass relative to `None` restores Seed-0 **`Strict 7-Frame Bifolio Z = -3.12 (p = 0.0005)`** (`3-seed mean Z = -2.38 ± 0.57`, all 3 seeds negative/coherent) alongside **`combined = 57.1%` (`58.4 ± 1.0%` 3-seed)**. |

---

## 2. Checkpoint 2 — Hidden Parameter Accounting & Hierarchical Complexity Audit (`[AUDIT 2]`)

### 2.1 Exact Single-Stratum (`Scribe-2 Currier-B`) Free-Parameter Accounting (`[2.1]`)

Both `v8.0` and `v8.1` plotted cognitive efficiency against **symbol/chunk inventory count** (`65`, `115`, `265`, `355` primitives). An adversarial parameter audit counting every non-zero conditional probability degree of freedom (`sum(len(outcomes) - 1)` across all stored lookup tables) reveals the true model-complexity landscape:

| Model | Claimed Inventory | Lex / Bigram Params | 1–2-Way Part or `LM4` Params | 3–4-Way Stem / Template Params | **Total Free Prob Params** | Hidden `valid_c3` Trigrams |
|---|---:|---:|---:|---:|---:|---:|
| `C11c-TrainRho (Full ~2k)` | `~2,000w` | `4,889` | `13,831` *(`lm4`)* | `0` | **`18,720`** | `1,078` |
| `Memo-Top100 (+char4)` | `100w + char4` | `1,464` | `13,831` *(`lm4`)* | `0` | **`15,295`** | `1,078` |
| `Memo-Top800 (+char4)` | `800w + char4` | `2,874` | `13,831` *(`lm4`)* | `0` | **`16,705`** | `1,078` |
| `v8.0 C12-Chain (K=0, B=65)` | `65 (0w+65p)` | `0` | `4,788` | `5,557` | **`10,345`** | `0` |
| `v8.0 C12-Chain (K=200, B=65)` | `265 (200w+65p)` | `976` | `4,448` | `4,336` | **`9,760`** | `0` |
| `v8.1 C12v2-Tmpl (K=200,B=75,T=80)` | `355 (200+75+80)` | `1,225` | `5,138` | `4,685` | **`11,048`** | **`1,085`** *(leak)* |
| **`v8.1r C12v3-Clean (K=200,B=75,T=80)`** | **`355 (200+75+80)`** | **`1,222`** | **`5,143`** | **`4,685`** | **`11,050`** | **`0`** *(repaired)* |
| `C12v3-Pruned (min_ctx>=20, top-6)` | `355 (200+75+80)` | `1,222` | `2,903` | `1,077` | `5,202` | `0` |
| `C12v3-Pairwise-2Way (K=200, T=0)` | `275 (200w+75p)` | `1,222` | `5,547` | `0` | `6,769` | `0` |
| `C12v3-Strict-1stOrd (K=200, T=0)` | `275 (200w+75p)` | `973` | `2,147` | `0` | `3,120` | `0` |
| `C12v3-Strict-1stOrd (K=0, T=0)` | `75 (0w+75p)` | `0` | `2,329` | `0` | `2,329` | `0` |

### 2.2 Hierarchical Complexity Stress-Test on Unseen Quires (`[2.2]`, Seed 0 `GKF(5)`)

| Complexity Tier | `Scribe-2` Free Params | OOF Types | Hapax `%` | `word` | `bi` | `char3` | `(p,s)` | `combined (AUC)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1. Strict 1st-Order Table (K=0, B=75)` | `2,329` | `8,389` | `74.0%` | `93.9%` | `73.5%` | `91.7%` | `82.8%` | **`95.8% (0.992)`** |
| `2. Strict 1st-Order + 200w (K=200, B=75)` | `3,120` | `6,814` | `76.2%` | `71.8%` | `59.3%` | `77.2%` | `62.5%` | **`78.4% (0.903)`** |
| `3. 2-Way Pairwise + 200w (zero 3/4-way)` | `6,769` | `6,638` | `71.8%` | `62.0%` | `51.7%` | `66.2%` | `62.3%` | **`66.7% (0.748)`** |
| `4. Pruned Habitual (K=200, T=80, ctx>=20, top6)` | `5,202` | `6,029` | `68.1%` | `62.5%` | `51.2%` | `78.7%` | `55.4%` | `72.1% (0.891)` |
| **`5. Full C12v3-Clean (K=200, B=75, T=80)`** | **`11,050`** | **`5,867`** | **`65.6%`** | **`52.2%`** | **`49.0%`** | **`62.0%`** | **`55.4%`** | **`57.1% (0.649)`** |

### 2.3 Mandatory Scientific Recalibration (Overclaim 1)
1. **What Is Genuinely Compressed (`41%` Fewer Free Parameters Than `C11c`, Zero `char4`)**: Compared on an equal parameter-counting footing, `C12v3-Clean` (`11,050` free parameters, `0` `valid_c3`, `0` `char4`) uses **`41%` fewer free parameters than `C11c-TrainRho` (`18,720`)** and **`28%` fewer than `Memo-Top100 (+char4)` (`15,295`, which still hides `13,831` `char4` LM parameters!)** while beating `Memo-Top100` by **`-26.4pp` on `combined` (`58.4%` vs `84.8%`)**.
2. **What Must NOT Be Overclaimed**: `v8.0` and `v8.1` must **not** be summarized as *"a scribe only needed a 65-item or 355-item flat lookup card"*. Tier 1 (`Strict 1st-Order Table, K=0, B=75`: **`95.8%` detected, `AUC = 0.992`**) and Tier 2 (`+200 words`: **`78.4%`**) prove decisively that **independent or 1st-order combinations of 65–75 parts fail**. Reaching `57.1%–58.4%` requires **both** a compact building-block alphabet (`75` parts + `80` compound core templates + `200` staple words) **and rich 2- to 4-way `(Prefix, Core-Stem, Suffix)` co-occurrence habits (`~11,050` conditional weights)**—cognitively analogous to **ingrained motor/phonotactic chunking** (where a practiced writer knows which prefix-stem combinations naturally take `-edy`, `-aiin`, or `-ol`), *not* an unstructured 65-cell grille.

---

## 3. Checkpoint 3 — Multi-Seed `GKF(5)` vs `5x2` CV & Single-Scribe Breakdown (`[AUDIT 3]`)

### 3.1 3-Seed Quire-Disjoint `GKF(5)` vs Within-Quire `5x2` CV (`C12v3-Clean(K=200, B=75, T=80)`)

| Evaluation Regime (`3` Seeds = `1,224` Docs) | `word (±SD)` | `bi (±SD)` | `char3 (±SD)` | `(p,s) (±SD)` | `combined (±SD, AUC)` | 3-Seed `Strict 7-Frame Bifolio Z` |
|---|---:|---:|---:|---:|---:|---:|
| **Quire-Disjoint `GKF(5)`** *(unseen booklets)* | **`54.9 ± 2.0%`** | **`52.0 ± 3.4%`** | `62.4 ± 0.4%` | **`56.5 ± 1.3%`** | **`58.4 ± 1.0% (AUC = 0.654)`** | **`-2.38 ± 0.57` `[-3.12 .. -1.74]`** |
| **Within-Quire `5x2` CV** *(random page split)* | `58.3 ± 1.4%` | `54.4 ± 1.2%` | `68.1 ± 1.7%` | `64.2 ± 1.6%` | `65.8 ± 1.2% (AUC = 0.760)` | --- |
| **Structural Gap (`5x2 - GKF(5)`)** | `+3.4pp` | `+2.4pp` | `+5.7pp` | `+7.7pp` | **`+7.4pp` (`Delta AUC = +0.106`)** | --- |

- **Exact Parallel to `v7.3r` (`+7.4pp` vs `+7.59pp`)**: Just as in full-lexicon `C11b-Wave` (`v7.3r` `[3.2]`: `GKF(5) 54.6% -> 5x2 62.2%, +7.59pp`), Within-Quire `5x2` CV adds `+7.4pp` (`58.4% -> 65.8%`) because real pages inside the same physical quire/bifolio share synchronized wave phases (`(p,s): +7.7pp`) and quire-local micro-orthography (`char3: +5.7pp`) that unconditioned synthetic test pages do not synchronize with `TRAIN` neighbors.

### 3.2 Unpooled Single-Scribe Quire-Disjoint Breakdown (`[3.2]`, Seed 0)

| Scribe Stratum | Folios (Active Test Folds) | `word` | `bi` | `char3` | `combined (AUC)` | Diagnostic Finding |
|---|---:|---:|---:|---:|---:|---|
| **`Scribe 2 (Balneo/H-B)`** | `45` (`5` folds) | **`51.1%`** | **`37.8%`** | **`50.0%`** | **`50.0% (0.499)`** | **Complete single-scribe coin-flip across all families.** |
| **`Scribe 1 (Herbal/Ph-A)`** | `112` (`5` folds) | **`52.2%`** | **`46.0%`** | `65.2%` | `60.7% (0.743)` | Surface words/bigrams at coin-flip; **pinpoints remaining `char3` residual to Currier-A `Scribe 1`**. |
| `Scribe 3 (Recipes-B)` | `31` (`3` folds) | `29.0%` | `45.2%` | `30.6%` | `29.0% (0.059)` | Cross-genre quire-holdout inversion (`Quire T` Starred Recipes vs Astro/Cosmo across only 3 active folds; zero positive `REAL` transfer). |

---

## 4. Checkpoint 4 — Alphabet-Coverage Triviality Proof & Symmetric Natural-Language (`Dante Italian`) Control (`[AUDIT 4]`)

### 4.1 Exposing the `v8.0 [PART 1]` Raw `98.85%` Coverage Overclaim (`[4.1]`)

Because `v8.0`'s `CORE_ATOMS` list (`lines 86–90`) contains `21` single ASCII letters (`k, t, p, f, e, o, a, d, l, r, s, i, n, m, y, q, c, h, ...`) and allows unbounded atom chains `M*`, an `80/20` out-of-block evaluation across real Latin and Italian texts reveals:

| Corpus & Decomposition (`80/20` Out-of-Block) | `B=65` Token Coverage | Mean Core Atoms `|M*|` | Short Chains `|M*| <= 2` | `<= 1` Atom + `Top-80` Templates |
|---|---:|---:|---:|---:|
| **`REAL Voynich` (`31,893` tok, Voynich decomp)** | `99.20%` *(`98.85%` GKF)* | **`1.92`** | **`74.9%`** | **`77.8%`** |
| `Pliny Latin` (`8,999` tok, Voynich single-char `M*`) | **`99.61%`** | `5.21` | `18.4%` | `30.4%` |
| `Dante Italian` (`31,893` tok, Voynich single-char `M*`) | **`99.91%`** | `3.56` | `45.2%` | `54.3%` |
| `Dante Italian` (`31,893` tok, Italian-native affixes/digraphs) | `89.79%` *(`95.3%` at `B=75`)* | `2.39` | `58.5%` | `64.5%` |

- **Mandatory Recalibration (Overclaim 2)**: Raw `98.85%` token coverage by `65` parts under `P + M* + S` is **mathematically trivial for any alphabetic text** (`99.61%` on Latin, `99.91%` on Italian) and must **never** be cited in isolation as evidence of artificiality. What genuinely separates Voynich from Latin and Italian is: (1) **extreme core brevity (`mean |M*| = 1.92`, `74.9%` within `<= 2` atoms)**, and (2) **whether a zero-meaning `K=200, B=75, T=80` part-and-template generator can actually fool a document classifier on unseen sections (`[4.2]`)**.

### 4.2 Blockbuster Symmetric `204`-Folio / `31,893`-Token `GKF(5)` Generative Showdown: `Dante Italian` vs `Voynich` (`[4.2]`)

To test whether `C12v3`'s `11,050` transition parameters are so flexible that they could imitate *any* medieval text ("overfitting / universal approximator critique"), we mapped `31,893` consecutive words of **Dante's 14th-century Italian (*Divina Commedia*)** onto the **exact `204`-folio, `3,996`-line, `5`-quire-fold geometry of Voynich `P_body`** and trained the **identical `C12v3(K=200, B=75, T=80)` architecture** equipped with Italian-native prefixes (`ri-, in-, di-, co-, sp-, sc-`), `36` Italian inflectional suffixes (`-mente, -zione, -ando, -endo, -ere, -ire, -are, -ato, ...`), `32` Italian digraphs/letters (`ch, gh, gn, gl, qu, tr, pr, st, ll, ss, tt, ...`), `80` stem templates, and `200` staple words:

| Target Corpus (`204` Pages, `31,893` Tokens, `GKF(5)`) | `REAL` Types (`Hapax%`) | `C12v3` Types (`Hapax%`) | `word` Acc | `bi` Acc | `char3` Acc | **`combined` Acc (`AUC`)** |
|---|---:|---:|---:|---:|---:|---:|
| **`Dante Italian` (*Divina Commedia* vs `C12v3-IT`)** | `6,218 (62.6%)` | `7,214 (77.0%)` | **`94.4%`** | **`89.2%`** | **`91.4%`** | **`96.3% (0.996)`** |
| **`REAL Voynich` (`P_body` vs `C12v3-Clean`)** | `7,886 (71.5%)` | `5,867 (65.6%)` | **`52.2%`** | **`49.0%`** | **`62.0%`** | **`57.1% (0.649)`** |

- **Decisive Refutation of the "Universal Approximator" Critique**: Despite having the exact same `K=200` staples, `B=75` language-native parts, `T=80` stem templates, and multi-thousand transition parameters, **zero-meaning part+template assembly fails catastrophically on real 14th-century Italian (`96.3%` detected, `AUC = 0.996`; `word = 94.4%`, `bi = 89.2%`, `char3 = 91.4%`)**, because real natural language possesses open-class semantic roots across topics/cantos and multi-word syntactic grammar that `200` staples + `155` morphological parts/templates cannot fake. By contrast, **the exact same architecture drives Voynich `word` (`52.2%`) and `word_bigram` (`49.0%`) to coin-flip and `combined` to `57.1%` (`AUC = 0.649`)**.

---

## 5. Checkpoint 5 — Prior-Literature Low-Memory Generator Benchmark (`Rugg 2004` & `Timm & Schinner 2020`, `[AUDIT 5]`)

Per `AGENTS.md` Rule 4, we benchmarked `C12v3-Clean` directly against the two classic low-memory non-cipher Voynich generation proposals in the published literature:

| Low-Memory Non-Cipher Model | Corpus Scope | Types (`REAL`) | Hapax `%` (`REAL`) | `k=1 Lev==1` Same (Cross-`<%>`) | `After-<->` Bare `t/k/p/f` | Strict 7-Frame Bifolio `Z (p)` | `word / bi / char3 / (p,s) / comb (AUC)` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Rugg (2004)-Style Fixed 3-Slot Cardan (`7P+35C+23S = 65p`)** | `204f GKF(5)` | `3,659 (7,886)` | `32.2% (71.5%)` | `1.48% (1.42%)` | **`19.49%`** *(real `0.27%`)* | `-0.60 (0.2754)` | **`100.0 / 94.4 / 100.0 / 99.8 / 100.0% (1.000)`** |
| **Timm & Schinner (2020) Official Output (`generated_text.txt`)** | `31f Scribe-3` (`10,833` tok) | `2,268 (3,614)` | `54.2% (72.4%)` | `4.32% (4.11%)` *(no reset!)* | *(no `<->` layout)* | --- | **`100.0 / 98.4 / 100.0 / 100.0 / 100.0% (1.000)`** |
| **`C12v3-Clean (K=200, B=75, T=80, 0 valid_c3)`** | **`204f GKF(5)`** | **`5,867 (7,886)`** | **`65.6% (71.5%)`** | **`2.85%+` *(`<%>` reset)*** | **`0.00%`** | **`-3.12 (0.0005)`** | **`52.2 / 49.0 / 62.0 / 55.4 / 57.1% (0.649)`** |

- **Why Both Prior Proposals Fail (`100.0%`, `AUC = 1.000`) and Where `v8.0–v8.1r` Is Genuinely Novel**:
  1. **Rugg (2004) Fixed 3-Column Cardan Grille**: Independent column combination from a fixed 65-part 3-slot table (`7P+35C+23S`) collapses vocabulary diversity (`32.2%` hapax), lacks `<%>` paragraph-reset echo (`1.48% vs 1.42%`), violates `<->` drawing-edge bare-gallows avoidance by `72x` (`19.49%` vs `0.27%`), has zero 4-page bifolio wave (`Z = -0.60`), and is **`100.0%` detected across every feature family**.
  2. **Timm & Schinner (2020) Self-Citation Generator**: While Timm & Schinner's official output (`seeded from f103v.P.9`) successfully generates elevated local `Lev==1` (`4.32%`), it **fails `<%>` paragraph boundary reset (`4.32%` within-para vs `4.11%` cross-para)**, under-produces unique word types (`2,268` vs `3,614` on matched `Scribe-3` tokens), lacks positional/layout mechanics and multi-page frame drift waves, and is **`100.0%` detected (`AUC = 1.000`)** even against its own target `Scribe-3` Recipe-B stratum.

---

## 6. Summary Matrix: Prior Literature vs Genuine `v8.0–v8.1r` Novelty vs Mandatory Corrections

| Dimension | (A) Prior Literature | (B) Verified Quantitative Novelty (`v8.0–v8.1` + `v8.1r`) | (C) Defect / Overclaim & Mandatory Correction |
|---|---|---|---|
| **1. Part Decomposition & Coverage (`v8.0 [PART 1, 4]`)** | **Currier (1976)**, **Stolfi (1997/2000)** Crust-Mantle-Core slot grammar; **Davis (2020)** 5-scribe attribution. | Single shared `65–75`-part inventory + `80` compound core templates spans all `5` scribes (`Top-40 Jaccard 0.739–0.905`), with `74.9%` of tokens having `<= 2` core atoms (vs `18.4%` Latin, `45.2%` Italian), while scribes vary recipe weights (`Currier A vs B JSD = 0.071–0.074` vs `Scribe 2 vs 3 = 0.015`). | **Overclaim 2**: Raw `98.85%` `B=65` coverage is trivially exceeded by Latin (`99.61%`) and Italian (`99.91%`) due to single-char atoms in `CORE_ATOMS`; always pair coverage with core chain length (`|M*| <= 2`) and the Dante generative control (`96.3%` vs `57.1%`). |
| **2. Cognitive Memory & Model Complexity (`v8.0 [PART 2], v8.1 [PART 2–3]`)** | **Rugg (2004)** ~36-syllable Cardan table; **Timm & Schinner (2020)** self-citation morphing. | **1.** Falsification of both Rugg 3-Slot (`100.0%`) and Timm-Schinner (`100.0%`).<br>**2.** Bug-repaired **`C12v3-Clean(K=200, B=75, T=80, 0 valid_c3)`** reaches 3-seed `GKF(5)` **`combined = 58.4 ± 1.0% (AUC = 0.654)`** (`Seed 0: 57.1%`; `word = 54.9%`, `bi = 52.0%`, `(p,s) = 56.5%`), closing **74% of the Seed-0 gap (`68%` 3-seed)** to full-lexicon `C11c-TrainRho` (`56.4%`) with **`41%` fewer free parameters (`11,050` vs `18,720`)** and zero `char4`, while `C12v3-IT` fails completely on Dante Italian (`96.3%, AUC 0.996`). | **Overclaim 1 (Major)**: Do **not** equate `"65–355 symbols"` with `"65–355 stored parameters"`. Memoryless 1st-order `75`-part assembly fails (`95.8%` at `K=0`; `78.4%` at `K=200`); `C12v3-Clean` relies on `11,050` conditional multi-part co-occurrence weights (practiced prefix-stem-suffix motor habits).<br>**Bugs 1A/1B/1C**: Use sorted deterministic sets (`C12v3-Clean`), zero external `valid_c3`, and `i+ai`-specific collision guard. |
| **3. Physical Layout, Bifolio Waves & Scribe Residuals (`v8.1 [PART 4]`)** | `v7.2–v7.3r` 4-page pre-nesting bifolio waves & `<->` bare-gallows cushioning. | Simultaneous reproduction in `C12v3-Clean` of open-vocab hapax (`65.6%`), `<%>` paragraph-reset `Lev==1` echo, `0.00%` `<->` bare gallows, and **3-seed `Strict 7-Frame Bifolio Z = -2.38 ± 0.57` (`Seed 0: Z = -3.12, p = 0.0005`)**, plus exact single-scribe coin-flip in `Scribe 2` (`50.0%, AUC = 0.499`). | **Bug 1D**: Fix `fast_bi` and compound-template wave modulation (resolving `v8.1`'s `Z = -1.18` drop).<br>**Overclaims 3 & 4**: Report Within-Quire `5x2` CV (`65.8 ± 1.2%`) alongside `GKF(5)` (`58.4 ± 1.0%`), and note that remaining `GKF(5)` `char3` detectability (`62.4%`) resides primarily in Currier-A `Scribe 1` (`65.2%`), not Currier-B `Scribe 2` (`50.0%`). |
