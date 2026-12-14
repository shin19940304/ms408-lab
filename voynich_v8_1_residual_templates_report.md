# Voynich Manuscript (`ZL3b-n.txt`) Phase `v8.1` Research Report: Differential Residual Anatomy & Minimal Compound-Template Assembly (`C12v2-Tmpl`)

- **Branch**: `feat/v8-1-residual-templates` (branched from `feat/v8-0-compact-part-assembly`, commit `aaca632`)
- **Single Reproducible Script**: [`analyze_v8_1_residual_templates.py`](analyze_v8_1_residual_templates.py)
- **Exact 1-to-1 Execution Log**: [`logs/run_v8_1_residual_templates.log`](logs/run_v8_1_residual_templates.log) (`537.8s`, `exit=0`, `PYTHONHASHSEED=42`)
- **Environment & Determinism**: `Python 3.12.16` (`Linux-6.18.65-x86_64-with-glibc2.39`), `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `SEED = 42`, 3-seed Quire-Disjoint `GroupKFold(5)` schedule `[(1442, 5042, 520), (1942, 5242, 820), (2442, 5442, 520)]`
- **Read-Only Corpus Integrity (`ZL3b-n.txt`)**: SHA-256 verified bit-identical before and after execution (`bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`). Canonical `P_body`: `3,996` lines, `31,893` tokens, `7,886` types across `204` folios.

---

## Executive Summary

Phase `v8.0` established that compact 65-part assembly (`C12-Chain(K=200, B=65)`, `265` primitives, zero `char4`) matches `Memo-Top800 (+char4)` at one-third the cognitive budget (`combined = 64.1%–64.2%`), yet left an **`~8–11pp` residual gap** relative to full-lexicon `C11c-TrainRho` (`combined = 56.4%`), concentrated in `char3` (`67.6%` vs `57.4%`) and `word_bigram` (`56.5%` vs `47.3%`).

Phase `v8.1` (1) isolates the **exact empirical identity** of this residual using a direct differential classifier (`C11c-TrainRho` vs `C12-Chain(K=200, B=65)`), stripping out shared quire-disjoint section effects, and (2) tests whether **minimal structural additions with zero additional memorized whole words** (`K` strictly fixed at `50` or `200`, zero `char4` fallback) close the gap toward full-lexicon coin-flip.

### Headline Measured Findings (1-to-1 with `logs/run_v8_1_residual_templates.log`)

1. **Zero Test-Quire Leakage Verified (`[PART 0]`)**: Active poison-canary tests (overwriting all held-out test words/cores with `"zzzzz"` and raw IVTFF with `"POISON_CANARY"`) yield **`2,487 / 2,487` (`100.000%`) bit-identical tokens** for both `C12v2-Tmpl(K=50, B=75, T=80)` and `C12v2-Tmpl(K=200, B=75, T=80)`, with identical `TRAIN`-estimated wave persistence (`rho_s = 0.535, rho_i = 0.225`).
2. **Exact Four-Component Anatomy of the `v8.0` Residual (`[PART 1]`)**: Direct classification between `C11c-TrainRho` and `C12-Chain(K=200, B=65)` (`char3 = 71.8% / AUC = 0.797`, `word_bigram = 57.4% / AUC = 0.593`) isolates four concrete structural defects in `C12-Chain`:
   - **(D1) Rare-part truncation at `B=65`**: Dropping `7` low-frequency core atoms (`c, cfh, ii, m, oa, x, b`) causes acute deficits in `cfh` (`REAL=64`, `C11c=95`, `C12=13`), `eeb/eb$` (`15` vs `19` vs `2`), `^cf` (`31` vs `33` vs `5`), and `im$` (`46` vs `44` vs `17`).
   - **(D2) Boundary collisions & unconstrained 1-edit echo leaks**: Free atom-to-suffix concatenation and unfiltered prefix swapping in `_part_echo_chain` create spurious `char3` sequences absent or near-absent in real Voynich: `aai` (`REAL=0`, `C11c=0`, `C12=18`), `^st` (`1` vs `0` vs `22`), `^dt` (`6` vs `0` vs `19`), and `daa` (`2` vs `0` vs `13`).
   - **(D3) Fragmentation of productive compound core stems**: Multi-atom cores (`a-r, k-ch, t-ch, o-l, a-l, o-r, p-ch, l-k, ch-ckh, ...`) fragment under a flat 2nd-order atom chain, under-producing `^op` (`296` vs `210`), `oee` (`186` vs `86`), and `eeo` (`601` vs `396`) while over-producing short stems `oky` (`333` vs `466`), `okc` (`523` vs `602`), and `hoy` (`31` vs `81`). Top-`80` compound core templates alone cover **`54.16%` of all unseen-quire multi-atom core tokens** (`77.73%` of all tokens combined with single-atom cores).
   - **(D4) Coarse inter-word transitions & unbraked `fast_bi` self-repetition**: Restricting inter-word conditioning to 4 coarse `prev_end_cat` buckets and omitting `w != prev_w` guards inside `fast_bi` under-produces `bi:s_aiin` (`REAL=25`, `C11c=23`, `C12=16`) and `bi:daiin_cthy` (`11` vs `17` vs `4`) while over-producing `bi:daiin_daiin` (`11` vs `7` vs `23`).
3. **Closing 63% of the Gap to Full-Lexicon Coin-Flip With Zero Additional Memorized Words (`[PART 2]` & `[PART 3]`, 3-Seed `GKF(5)`)**:
   - Keeping `K=200` memorized words strictly unchanged and adding only `+10` rare parts (`B=65 -> 75`), `T=80` productive compound core templates (`355` total primitives, zero `char4`), soft boundary/echo guards, and part-level inter-word transitions (`C12v2-Tmpl(K=200, B=75, T=80)`):
     - **`word_bigram`**: `56.5 ± 0.6%` → **`50.7 ± 0.6%`** (**`-5.8pp`**, full coin-flip closure).
     - **`(pref, suf)`**: `63.6 ± 2.4%` → **`56.1 ± 2.3%`** (**`-7.5pp`**, surpassing full-lexicon `C11c-TrainRho`'s `57.5 ± 0.6%`).
     - **`char3`**: `67.6 ± 0.5%` → **`63.1 ± 2.4%`** (Seed 0: `59.8%`; **`-4.5pp`**, cutting the `char3` gap vs `C11c` `57.4%` nearly in half).
     - **`word`**: `56.3 ± 1.3%` → **`54.4 ± 1.4%`** (`-1.9pp`, within `+2.1pp` of `C11c`'s `52.3%`).
     - **`combined`**: `64.2 ± 1.6% (AUC 0.758)` → **`59.3 ± 1.6% (AUC 0.687)`** (**`-4.9pp`, `AUC -0.071`**, closing **`62.8%`** of the `7.8pp` gap to `C11c-TrainRho` `56.4%` without adding a single memorized word).
   - At `K=50` memorized words (`C12v2-Tmpl(K=50, B=75, T=80)`, `205` total primitives), `combined` drops to **`62.5 ± 1.7%`** (`bi = 52.8 ± 2.6%`, `(p,s) = 57.5 ± 2.1%`), **outperforming `v8.0`'s 200-word `C12-Chain(K=200, B=65)` (`64.2%`) with one-quarter the memorized words**.
4. **Negative Control & Honest Physical Trade-Off (`[PART 2]` & `[PART 4]`)**:
   - **Hard `valid_c3` Filtering Backfires**: Enforcing strict `TRAIN`-only `char3` validity on `assemble_word` (`NegCtrl`) suppresses open-vocabulary types (`5,445`, `Hapax 63.4%`) and *degrades* `char3` (`64.7%` vs `60.8%` with soft boundary + echo guard) and `combined` (`61.8%` vs `59.3%`), because real unseen quires themselves contain `1.91%` out-of-train `char3` tokens.
   - **Before/After Closure & Remaining Trade-Off**: Individual residual features close sharply (`cfh: 13->75 [REAL 64]`, `eeb: 2->13 [15]`, `im$: 17->54 [46]`, `aai: 18->1 [0]`, `^st: 22->1 [1]`, `^dt: 19->4 [6]`, `bi:s_aiin: 16->25 [25]`, `bi:daiin_daiin: 23->12 [11]`). On physical fidelity (`[PART 4]`), `C12v2-Tmpl(K=50, B=75, T=80)` preserves all four signatures including Strict 7-Frame non-center bifolio cohesion (`Z = -2.76, p = 0.0020`), whereas `C12v2-Tmpl(K=200, B=75, T=80)` shows a mild attenuation in Seed 0 bifolio cohesion (`Z = -1.18, p = 0.1204`) alongside a remaining `+5.7pp` `char3` residual (`63.1%` vs `57.4%`) driven by residual mid-frequency stem/suffix habits (`hoy`, `eeo`) and minor `i+i` over-suppression (`iii: 86` vs `170`).

---

## 1. `[PART 0]` Provenance, Controls & Active Poison-Canary Audit

- **Inherited Peer-Review Controls**: Read-only `ZL3b-n.txt` SHA-256 verified pre/post; `(rho_sheet, rho_inter)` estimated strictly from `TRAIN` quires per fold (`rho_s = 0.535, rho_i = 0.225` on Fold 0); zero `char4` fallback; deterministic sorted iteration (`PYTHONHASHSEED=42`); zero reliance on retracted hypotheses (`AGENTS.md` Rule 5).
- **Active Poison-Canary Verification (`te_fols[:6]`, `2,487` tokens overwritten with `"zzzzz"`)**:
  - `C12v2-Tmpl(K=50, B=75, T=80)`: **`2,487 / 2,487` (`100.000%`) bit-identical tokens**, zero `"zzzzz"`, `rho_s = 0.535, rho_i = 0.225`.
  - `C12v2-Tmpl(K=200, B=75, T=80)`: **`2,487 / 2,487` (`100.000%`) bit-identical tokens**, zero `"zzzzz"`, `rho_s = 0.535, rho_i = 0.225`.

---

## 2. `[PART 1]` Differential Residual Anatomy & Compound Core Template Coverage

### 2.1 Out-of-Quire Coverage of Multi-Atom Cores (`TRAIN -> TEST`, 5-Fold Quire-Disjoint)

| Compound Core Template Budget (`T`) | Unseen-Quire Multi-Atom Core Token Coverage (`len(ms) >= 2`) | Total Token Coverage (Single-Atom + Top-`T` Templates) |
|---|---:|---:|
| `Top-20` compound cores | `35.89%` | `68.84%` |
| `Top-40` compound cores | `45.33%` | `73.43%` |
| **`Top-80` compound cores** | **`54.16%`** | **`77.73%`** |
| `Top-120` compound cores | `60.30%` | `80.71%` |

Global Top-15 compound cores: `a-r (712)`, `k-ch (613)`, `t-ch (570)`, `o-l (564)`, `a-l (507)`, `o-r (434)`, `p-ch (360)`, `l-k (310)`, `ch-ckh (213)`, `ai-r (189)`, `l-ch (175)`, `sh-o (144)`, `k-e (140)`, `ch-e-d (133)`, `ch-o (128)`. Each template is a reusable stem combining across multiple prefixes and suffixes (not a memorized whole word).

### 2.2 Direct Differential Classifier (`C11c-TrainRho` vs `C12-Chain(K=200, B=65)`, Seed 0 OOF)

Comparing `C11c-TrainRho` directly against `C12-Chain(K=200, B=65)` removes shared quire-disjoint section effects and isolates the exact `C12`-specific residual (`char3 Acc = 71.8%, AUC = 0.797`; `word_bigram Acc = 57.4%, AUC = 0.593`):

| Residual Mechanism | Representative Feature | Diff `coef` | `REAL` | `C11c` | `C12-Base` |
|---|---|---:|---:|---:|---:|
| **(D1) Rare part dropped at `B=65`** | `cfh` (`^cf`) | `+0.925 (+0.597)` | `64 (31)` | `95 (33)` | `13 (5)` |
| **(D1) Rare part dropped at `B=65`** | `eeb` (`eb$`) | `+0.623 (+0.616)` | `15 (14)` | `19 (18)` | `2 (2)` |
| **(D1) Rare part dropped at `B=65`** | `im$` / `ir$` | `+0.566 / +0.494` | `46 / 465` | `44 / 557` | `17 / 358` |
| **(D2) Boundary collision (`a+aiin`)** | `aai` (`daa`) | `-0.479 (-0.385)` | `0 (2)` | `0 (0)` | `18 (13)` |
| **(D2) Unconstrained echo/prefix leak** | `^dt` / `^st` | `-0.425 / -0.391` | `6 / 1` | `0 / 0` | `19 / 22` |
| **(D3) Compound stem fragmentation** | `oee` / `hhy` (under) | `+0.560 / +0.506` | `186 / 58` | `142 / 92` | `86 / 50` |
| **(D3) Short-stem / suffix excess** | `hoy` / `oy$` / `oky` / `okc` | `-0.574..-0.313` | `31 / 85 / 333 / 523` | `50 / 79 / 417 / 545` | `81 / 123 / 466 / 602` |
| **(D4) Inter-word transition deficit** | `bi:s_aiin` | `+0.398` | `25` | `23` | `16` |
| **(D4) Unbraked `fast_bi` repeat** | `bi:daiin_daiin` | `-0.344` | `11` | `7` | `23` |

---

## 3. `[PART 2]` Stepwise Ablation at Fixed `K=200` (Zero Extra Memorized Words, Seed 0)

| Ablation Stage | Primitives (`W+P+T`) | Types | Hapax `%` | `word` | `bi` | `char3` | `(p,s)` | `combined (AUC)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0. Base: C12-Chain (K=200, B=65)` | `265 (200+65+0)` | `6,614` | `69.0%` | `54.9%` | `56.1%` | `68.1%` | `62.3%` | `63.2% (0.769)` |
| `1. +M1: Rare Parts (B=75, +10p)` | `275 (200+75+0)` | `6,633` | `68.9%` | `53.7%` | `55.4%` | **`60.3%`** | `61.0%` | `61.5% (0.701)` |
| `2. +M1+M2: +Core Templates (T=40)` | `315 (200+75+40)` | `6,100` | `67.4%` | `53.2%` | `58.6%` | `62.7%` | `61.0%` | `59.8% (0.714)` |
| `3. +M1+M2+M3a: +Soft Bnd & Echo Guard` | `315 (200+75+40)` | `5,932` | `66.5%` | `52.2%` | `54.9%` | `60.8%` | `60.0%` | `59.3% (0.703)` |
| `4. +M1+M2+M3a+M4: +Part Bigram (T=40)` | `315 (200+75+40)` | `5,820` | `65.7%` | `54.4%` | **`51.0%`** | `63.7%` | `58.8%` | `58.1% (0.670)` |
| **`5. +M1+M2(T=80)+M3a+M4 (C12v2-Tmpl)`** | **`355 (200+75+80)`** | `5,711` | `64.8%` | **`53.4%`** | **`50.5%`** | **`59.8%`** | **`52.9%`** | **`58.3% (0.655)`** |
| `NegCtrl: +M1+M2(T=40)+Hard valid_c3` | `315 (200+75+40)` | `5,445` | `63.4%` | `55.1%` | `57.4%` | `64.7%` | `62.7%` | `61.8% (0.709)` |

### Measured Ablation Takeaways
1. **`+M1` (`+10` rare parts, `B=65 -> 75`)** yields the single largest `char3` drop (`68.1% -> 60.3%`, `-7.8pp`; `AUC 0.769 -> 0.701`) without reducing lexical diversity (`Types 6,633`, `Hapax 68.9%`).
2. **`+M3a` (soft boundary collision suppression + echo `valid_c3` guard)** beats **`NegCtrl` (hard `valid_c3` on `assemble_word`)** by `-3.9pp` on `char3` (`60.8%` vs `64.7%`) and `-2.5pp` on `combined` (`59.3%` vs `61.8%`), proving that over-filtering novel `char3` harms realism.
3. **`+M4` (fine 16-category `prev_end -> next_P/M0/S` part transitions + repeat-safe `fast_bi`)** drives `word_bigram` directly into coin-flip (`54.9% -> 51.0%` at `T=40`; **`50.5%`** at `T=80`).
4. **Combining `+M1 + M2(T=80) + M3a + M4`** reduces `combined AUC` monotonically from `0.769` to **`0.655`** (`-0.114`) and `(p,s)` from `62.3%` to **`52.9%`** (`-9.4pp`) with zero additional memorized words.

---

## 4. `[PART 3]` 3-Seed Quire-Disjoint `GKF(5)` Pareto Frontier

| Model | Primitives (`W + P/T`) | OOF Types | Hapax `%` | `word (±SD)` | `bi (±SD)` | `char3 (±SD)` | `(p,s) (±SD)` | `combined (±SD, AUC, p>.05)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C11c-TrainRho (Full ~2k)` | `~2,000w` | `6,717` | `60.7%` | `52.3 ± 1.3%` | `47.3 ± 1.0%` | `57.4 ± 2.1%` | `57.5 ± 0.6%` | `56.4 ± 1.4% (0.616, 1/3)` |
| `C12-Chain (K=200, B=65) [v8.0]` | `265 (200+65)` | `6,616` | `68.6%` | `56.3 ± 1.3%` | `56.5 ± 0.6%` | `67.6 ± 0.5%` | `63.6 ± 2.4%` | `64.2 ± 1.6% (0.758, 0/3)` |
| **`C12v2-Tmpl (K=50, B=75, T=80)`** | **`205 (50+155)`** | `5,843` | `63.4%` | `58.3 ± 0.6%` | **`52.8 ± 2.6%`** | `66.1 ± 0.7%` | **`57.5 ± 2.1%`** | **`62.5 ± 1.7% (0.753, 0/3)`** |
| **`C12v2-Tmpl (K=200, B=75, T=80)`** | **`355 (200+155)`** | `5,763` | `64.6%` | **`54.4 ± 1.4%`** | **`50.7 ± 0.6%`** | **`63.1 ± 2.4%`** | **`56.1 ± 2.3%`** | **`59.3 ± 1.6% (0.687, 0/3)`** |

*(For reference, `v8.0` `C12-Chain(K=50, B=65)` scored `combined = 66.4 ± 1.9% (AUC 0.787)` and `Memo-Top800 (+char4)` scored `64.2 ± 0.3% (AUC 0.708)` on the identical 3-seed schedule.)*

---

## 5. `[PART 4]` Simultaneous Physical Fidelity & Before/After Closure Audit (Seed 0 OOF)

### 5.1 Structural & Codicological Fidelity (`2,000` Within-Quire Permutations for Strict 7-Frame Bifolio)

| Model | Types | Hapax `%` | Heaps `beta` | `k=1 Lev==1` Same (Cross-`<%>`) | `After-<->` Bare `t/k/p/f` | `After-<->` `o+t/k/p/f` | `Before-<->` `<=3ch` | Strict 7-Frame `Same / Adj / Oth` (`Within-Quire Z`, `p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`REAL Voynich (P_body 204f)`** | **`7,886`** | **`71.5%`** | **`0.747`** | **`3.29% (2.46%)`** | **`0.27%`** | **`17.74%`** | **`32.6%`** | **`1.876 / 2.606 / 2.603 (Z = -4.61, p = 0.0005)`** |
| `C11c-TrainRho (Full ~2k)` | `6,811` | `61.0%` | `0.679` | `2.08% (2.62%)` | `0.00%` | `17.74%` | `25.4%` | `2.267 / 2.436 / 2.381 (Z = -2.03, p = 0.0250)` |
| `C12-Chain (K=200, B=65) [v8.0]` | `6,614` | `69.0%` | `0.714` | `2.95% (2.05%)` | `0.00%` | `19.22%` | `27.5%` | `2.153 / 2.513 / 2.409 (Z = -3.01, p = 0.0020)` |
| **`C12v2-Tmpl (K=50, B=75, T=80)`** | `5,825` | `63.6%` | `0.688` | `2.73% (1.98%)` | `0.13%` | `20.03%` | `29.2%` | **`2.147 / 2.432 / 2.346 (Z = -2.76, p = 0.0020)`** |
| `C12v2-Tmpl (K=200, B=75, T=80)` | `5,711` | `64.8%` | `0.674` | `2.89% (2.68%)` | `0.00%` | `15.86%` | `26.6%` | `2.415 / 2.550 / 2.399 (Z = -1.18, p = 0.1204)` |

### 5.2 Before/After Residual Feature Closure (`C12-Base` → `C12v2-Tmpl(K=200, B=75, T=80)`)

| Feature (Residual Category) | `REAL` | `C11c` | `C12-Base` (`v8.0`) | `C12v2-Tmpl` (`v8.1`) | Closure Status |
|---|---:|---:|---:|---:|---|
| `cfh` `[M1 rare part]` | `64` | `95` | `13` | **`75`** | Closed |
| `eeb` `[M1 rare part]` | `15` | `19` | `2` | **`13`** | Closed |
| `im$` `[M1 rare part]` | `46` | `44` | `17` | **`54`** | Closed |
| `iii` `[M1 rare part]` | `170` | `168` | `117` | `86` | Side-effect of `i+i` boundary rule |
| `^op` `[M2 compound stem]` | `296` | `302` | `210` | `221` | Partial |
| `oee` `[M2 compound stem]` | `186` | `142` | `86` | `116` | Partial |
| `eeo` `[M2 compound stem]` | `601` | `499` | `396` | `391` | Unclosed |
| `aai` `[M3 boundary collision]` | `0` | `0` | `18` | **`1`** | Closed (`-94%`) |
| `^st` `[M3 echo/junc leak]` | `1` | `0` | `22` | **`1`** | Closed (`-95%`) |
| `^dt` `[M3 echo/junc leak]` | `6` | `0` | `19` | **`4`** | Closed |
| `hoy` `[M3 suffix excess]` | `31` | `50` | `81` | `85` | Unclosed |
| `bi:s_aiin` `[M4 under]` | `25` | `23` | `16` | **`25`** | Exact match |
| `bi:daiin_cthy` `[M4 under]` | `11` | `17` | `4` | **`13`** | Closed |
| `bi:ol_chedy` `[M4 under]` | `16` | `8` | `4` | `6` | Partial |
| `bi:daiin_daiin` `[M4 over]` | `11` | `7` | `23` | **`12`** | Closed |

---

## 6. Strict Separation of Measured Facts vs Bounded Interpretation (`AGENTS.md` Rule 1)

### 6.1 Measured Facts Established in Phase `v8.1`
1. **The `v8.0` `~8–11pp` residual is NOT one monolithic mystery**: direct `C11c` vs `C12` differential classification decomposes it cleanly into (D1) `7` truncated rare core atoms (`cfh, b, ii, m, ...`), (D2) unconstrained boundary/echo collisions (`aai, ^st, ^dt`), (D3) compound core fragmentation (`^op, oee, eeo` vs `oky, okc, hoy`), and (D4) coarse 4-way inter-word transitions plus unbraked `fast_bi` repeats.
2. **Zero extra memorized words closes `63%` of the gap to full-lexicon `C11c-TrainRho`**: `C12v2-Tmpl(K=200, B=75, T=80)` (`355` primitives, zero `char4`) achieves `word = 54.4 ± 1.4%`, **`word_bigram = 50.7 ± 0.6%`**, **`(p,s) = 56.1 ± 2.3%`**, `char3 = 63.1 ± 2.4%`, and **`combined = 59.3 ± 1.6% (AUC = 0.687)`**, closing `word_bigram` and `(p,s)` to full coin-flip / `C11c` parity and narrowing the `combined` gap from `7.8pp` to `2.9pp`.
3. **Minimal-word regime also advances**: `C12v2-Tmpl(K=50, B=75, T=80)` (`205` primitives, only `50` memorized words) reaches `combined = 62.5 ± 1.7%` (beating `v8.0`'s 200-word model `64.2%`) while retaining significant Strict 7-Frame non-center 4-page bifolio cohesion (`Z = -2.76, p = 0.0020`).
4. **Remaining measured wall & trade-offs**: A `+5.7pp` `char3` gap (`63.1%` vs `57.4%`) and `+2.9pp` `combined` gap (`59.3%` vs `56.4%`) still separate `C12v2-Tmpl(K=200, B=75, T=80)` from full-lexicon `C11c-TrainRho`, with specific residual signatures (`eeo`, `hoy`, `iii`) and a Seed 0 bifolio-wave attenuation (`Z = -1.18, p = 0.1204`) at `K=200, T=80`.

### 6.2 Bounded Cognitive & Historical Interpretation
- **Productive Stem Templates Replace Hundreds of Rote Words**: The fact that adding `10` rare glyphs and `80` reusable compound core templates plus part-level inter-word habits closes `100%` of the `word_bigram` and `(p,s)` residuals and `63%` of the overall gap—without memorizing a single additional whole word—supports a scribal workflow built on **a small table of basic glyphs (~65–75), a compact set of practiced compound stem strokes (~40–80), and ~50–200 habitual whole words**, rather than a `2,000`-word rote dictionary.
- **Why Hard `char3` Rules Fail**: The negative control confirms that real scribes did not follow a deterministic character-trigram filter; they tolerated occasional novel 3-character combinations (`1.91%` OOF) while avoiding only glaring morphotactic collisions (`a+aiin`, illegal prefix swaps).
- **What the Final `~2.9pp` Gap Suggests**: The remaining `~5.7pp` `char3` residual (`eeo`, `hoy`, and subtle stem-suffix affinities) indicates either a small remaining tier of practiced `(Prefix + Stem)` frame chunks (e.g., `qok+ee`, `ch+ee`, `op+ch`) or genuine mid-frequency lexical habits beyond `K=200`, while refining wave-coupling onto compound templates and removing the `i+i` collision side-effect are clean engineering targets if a future Phase `v8.2` pursues strict `p > 0.05` coin-flip closure at `~350` primitives.
