# Voynich Manuscript (`ZL3b-n.txt`) Phase v7.1 Report: Direct Empirical Showdown Against Word-Resplitting Homophonic Ciphers

- **Corpus**: `ZL3b-n.txt` (strictly read-only; verified unchanged before and after execution via SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`).
- **Single Reproducible Analysis Script**: [`analyze_v7_1_resplitting_cipher_showdown.py`](analyze_v7_1_resplitting_cipher_showdown.py)
- **Exact 1-to-1 Execution Log**: [`logs/run_v7_1_resplitting_cipher_showdown.log`](logs/run_v7_1_resplitting_cipher_showdown.log) (`412.5s`, `exit=0`)
- **Environment & Seed**: `Python 3.12.16 (Linux x86_64)`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `SEED = 42`.
- **Prerequisite Baseline**: Phase `v7.0` / `v7.0r` Carbon Adversarial Audit ([`voynich_v7_0_residual_and_topic_gate_report.md`](voynich_v7_0_residual_and_topic_gate_report.md), [`peer_review_v7_0_carbon.md`](peer_review_v7_0_carbon.md)).

---

## 1. Research Question & Experimental Design

In Phase `v7.0` and its independent adversarial audit (`v7.0r`), out-of-quire `<%>` paragraph co-occurrence falsified recurring 1-to-1 and inflection-preserving stem-level topical word sets (`>= 5%` for 12 uniform topics; `>= 7%–8%` for dialect-separated Zipf-skewed `24–40`-topic inventories), while the zero-meaning procedural baseline `C10c-HLI` drove Quire-Disjoint surface-word discriminability down to coin-flip levels (`50.7%` on `P_body`; `50.0%` on Scribe-1 Herbal-A).

However, **one major cryptographic hypothesis explicitly survived `v7.0 [PART 2]`**: **word-resplitting many-to-many homophonic substitution ciphers**, exemplified by Greshko's (2025, *Cryptologia*) **Naibbe cipher** (`data/external/naibbe/naibbe_v2.py`). Because `Naibbe` strips plaintext word spaces, randomly slices the continuous Latin/Italian character stream into `1`-letter (`unigram`) and `2`-letter (`bigram`) chunks (`RESPACING = 17/36`), encrypts each chunk across `6` weighted substitution tables (`alpha, beta1, beta2, beta3, gamma1, gamma2`) drawn from a `78`-card deck, and randomly merges `3%` of output spaces (`SPACE_REMOVAL_RATE = 0.03`), a single 4-letter plaintext stem disperses into `> 1,000` surface realizations, yielding null whole-word co-occurrence (`Z = -1.11` in `v7.0`; `Z = +0.81` on EVA-normalized cores in `v7.0r`).

Phase `v7.1` conducts a **4-part direct empirical showdown** testing both Greshko's official `Naibbe` cipher (`Pliny Naturalis Historia Book 16` and `Dante Divina Commedia`) and **three progressively steel-manned cipher modifications** (`H = 1..6` table fan-out ladder, paragraph-sticky card retention `p_stay = 0.65..0.94`, and layout-retrofitted `Naibbe-Layout+` / `Naibbe-Ultimate` enforcing `<%>` gallows, `before-<->` shortening, and `after-<->` `qo-` suppression) against **Real Voynich (`P_body`: `3,996` lines, `31,893` tokens, `7,886` types across `204` folios; Currier B subset: `81` folios, `21,055` tokens)** and **Zero-Meaning `C10c-HLI`** under strict Quire-Disjoint `GroupKFold(5)` cross-fitting.

---

## 2. Showdown 1 (`[PART 1]`): Official `naibbe_tables.csv` Reverse-Decryption & Unambiguous Splitability Audit

### 2.1 Token & Word-Type Parseability (`log [1.1]`)

Under `naibbe_v2.py` (`UNAMBIGUOUS = True`), every valid single cipher token is either an attested `unigram` glyph or an unambiguous `prefix + suffix` concatenation (`len(bigram_catalog[w]) == 1` and `w not in unigram_glyphs`), with `~3%` of tokens optionally concatenated into `2`-token merges (`MERGED_2TOK`).

| Corpus | Tokens | Types | `SingleValid` (`Tok% / Typ%`) | `2TokMerge%` (`Tok`) | `ForbidColl%` (`Tok`) | `StrictOOV` (`Tok% / Typ%`) |
|---|---:|---:|---:|---:|---:|---:|
| `Naibbe-v2 Pliny (0% drop)` | `31,893` | `5,692` | **`100.00% / 100.00%`** | `0.00%` | `0.00%` | **`0.00% / 0.00%`** |
| `Naibbe-v2 Pliny (3% drop)` | `31,893` | `6,554` | **`97.12% / 86.04%`** | `2.88%` | `0.00%` | **`0.00% / 0.00%`** |
| `Naibbe-Pub Pliny (Greshko)` | `31,893` | `5,399` | **`99.30% / 99.04%`** | `0.00%` | `0.70%` | **`0.00% / 0.00%`** |
| **`REAL Voynich (ALL P_body)`** | **`31,893`** | **`7,886`** | **`74.45% / 33.83%`** | `16.46%` | `2.01%` | **`7.08% / 19.19%`** |
| **`REAL Voynich (Currier B)`** | **`21,055`** | **`5,333`** | **`77.33% / 38.35%`** | `15.50%` | `1.55%` | **`5.62% / 15.60%`** |
| `REAL Voynich (Labels 1034)` | `1,034` | `821` | `47.68% / 38.98%` | `35.01%` | `2.42%` | `14.89% / 18.15%` |
| **`C10c-HLI (Zero-Meaning)`** | **`31,893`** | **`6,879`** | **`71.55% / 33.30%`** | `19.21%` | `2.03%` | **`7.21% / 16.72%`** |

- Top `StrictOOV` Voynich words (unparseable even as 2-token concatenations): `('s', 174)`, `('r', 67)`, `('o', 40)`, `('l', 39)`, `('aiiin', 33)`, `('d', 17)`, `('chkaiin', 17)`.

### 2.2 Decoded Character-Stream Latin Phonotactics & Real-Word Hit Test (`log [1.2–1.3]`)

To test whether the parseable portion of Voynich (`74.45%` single-token + `16.46%` 2-token merge) conceals Latin sequential structure, `[1.2]` compares each decoded letter stream against an independent held-out `30%` reference slice of Pliny Book 16 (`15,632` chars; `193` distinct `5..7`-letter Latin words with `df >= 2`, zero overlap with the `70%` slice encrypted into `Naibbe-v2 Pliny`):

| Decoded Stream Source | Decoded Chars | Mandatory Latin `P(u \| q)` (`[n_q]`) | `KL_1g` (bits) | `KL_2g` (bits) | `CondKL` (`KL_2g - KL_1g`) | `LatW5/1k` (`Shuf`, `Lift`) |
|---|---:|---:|---:|---:|---:|---:|
| `Authentic Latin (Pliny 70%)` | `45,000` | **`100.00%` (`[730]`)** | `0.002` | `0.029` | **`0.027`** | **`28.69` (`0.13`, `222.59x`)** |
| `Naibbe-v2 Pliny (0% drop)` | `48,758` | **`100.00%` (`[784]`)** | `0.002` | `0.025` | **`0.023`** | **`29.76` (`0.15`, `201.53x`)** |
| `Naibbe-v2 Pliny (3% drop)` | `50,414` | **`99.38%` (`[813]`)** | `0.001` | `0.025` | **`0.024`** | **`29.32` (`0.12`, `250.51x`)** |
| `Naibbe-Pub Pliny (Greshko)` | `48,332` | **`100.00%` (`[776]`)** | `0.002` | `0.026` | **`0.024`** | **`29.13` (`0.13`, `223.49x`)** |
| **`REAL Voynich (ALL P_body)`** | **`55,198`** | **`4.62%` (`[520]`)** | `0.053` | `0.870` | **`0.817`** | **`0.25` (`0.13`, `1.97x`)** |
| **`REAL Voynich (Currier B)`** | **`35,582`** | **`6.92%` (`[260]`)** | `0.058` | `0.841` | **`0.783`** | **`0.34` (`0.11`, `3.16x`)** |
| **`C10c-HLI (Zero-Meaning)`** | **`58,384`** | **`6.26%` (`[639]`)** | `0.065` | `0.884` | **`0.819`** | **`0.09` (`0.12`, `0.74x`)** |

- **Verbatim Line-1 Decryption Trace (`log [1.3]`)**:
  - `Naibbe-Pub Pliny`: `shedy qolkdair deor qokchey ols ol chaiin sheol` $\rightarrow$ **`ipomiferaearbor`** (*I. Pomiferae arbores...*)
  - `REAL f1r.1 (Lang A)`: `fachys ykal ar ataiin shol shory cthres y` $\rightarrow$ **`[?]ine[?]sab[?]oioaimi`**
  - `REAL f75r.1 (Lang B)`: `kchedykary okeey qokar shykchedy qotar shedy` $\rightarrow$ **`npvtsmhnemi`** (8 consecutive consonants)
  - `C10c-HLI (Zero-Meaning)`: `kshor kchodan olcheol ol qokey ykary dydydy chypchy` $\rightarrow$ **`soixtsaaavit[?]etttartmo`**
- **Measured Fact (`Part 1`)**: Because Greshko assigned common Voynich strings (`daiin`=`n`, `chedy`=`e`, `shedy`=`i`, `ol`=`a`, `qokeedy`=`r`) to frequent Latin letters, *both* Real Voynich and Zero-Meaning `C10c-HLI` match Latin 1-gram letter frequencies (`KL_1g = 0.053–0.065` bits) while failing sequential Latin 2-gram structure identically (`CondKL = 0.817` vs `0.819` bits; `P(u | q) = 4.62%–6.92%` vs `C10c-HLI` `6.26%`, compared to `99.38%–100.00%` in genuine `Naibbe` ciphertext).

---

## 3. Showdown 2 (`[PART 2]`): The Homophony vs Vocabulary-Richness Scissors (`H = 1, 2, 3, 6` Tables)

To test general resplitting ciphers beyond Greshko's specific 6-table deck, `[PART 2]` varies the number of active substitution tables `H in {1, 2, 3, 6}` while preserving 1-or-2-letter random respacing (`RESPACING = 17/36`, `SPACE_REMOVAL_RATE = 0.03`):

| Corpus / Active Table Count | `Types` | `Hapax%` | `Heaps` | Word `Lock-2 Quire` `Z` (`p`) | Word `Lock-3 Folio` `Z` (`p`) | Subword `Lock-3 Folio` `Z` (`p`) |
|---|---:|---:|---:|---:|---:|---:|
| `Pliny Resplit H=1 (1 Table)` | **`1,138`** | `60.98%` | `0.487` | `-2.84` (`1.0000`) | `-1.24` (`0.8533`) | `-1.33` (`0.9000`) |
| `Pliny Resplit H=2 (2 Tables)` | **`2,093`** | `50.41%` | `0.479` | `-1.02` (`0.8400`) | `-0.96` (`0.8533`) | `+1.04` (`0.1533`) |
| `Pliny Resplit H=3 (3 Tables)` | **`3,100`** | `44.81%` | `0.490` | `+0.44` (`0.3333`) | `+0.10` (`0.4733`) | `+0.56` (`0.2600`) |
| `Pliny Resplit H=6 (Naibbe-v2)` | **`6,554`** | `50.60%` | `0.652` | `+0.69` (`0.2333`) | `+0.58` (`0.3000`) | `+1.59` (`0.0933`) |
| `Dante Resplit H=6 (Naibbe-v2)` | **`6,156`** | `45.09%` | `0.634` | `+2.30` (`0.0333`) | `+1.86` (`0.0333`) | `+1.08` (`0.1333`) |
| `Dante 1-to-1 Cipher (H=1 Word)` | `6,632` | `63.18%` | `0.730` | **`+5.55` (`0.0067`)** | **`+3.19` (`0.0067`)** | `+0.93` (`0.1867`) |
| `C10c-HLI (Zero-Meaning OOF)` | `6,879` | `61.58%` | `0.687` | `+1.88` (`0.0467`) | `+1.29` (`0.1267`) | `+1.62` (`0.0867`) |
| **`REAL Voynich (ALL P_body)`** | **`7,886`** | **`71.49%`** | **`0.747`** | **`+0.46` (`0.3133`)** | `+1.72` (`0.0267`) | `+2.63` (`0.0067`) |

*(Note: `C10c-HLI` above reflects the 5-fold Quire-Disjoint OOF concatenation across unseen physical booklets, `6,879` types; under `5x2` folio CV in `v7.0r`, `C10c-HLI` produces `7,956` types. Real Voynich's `Subword Lock-3 Z = +2.63` reflects within-folio `<->` drawing-split vs full-line prefix/suffix frame clustering `L:qok / R:edy`, rather than cross-quire root co-occurrence `Word Lock-2 Z = +0.46, p = 0.3133`.)*

- **Measured Fact (`Part 2`)**: Random 1-or-2-letter plaintext slicing (`RESPACING = 17/36`) already masks cross-quire whole-word pair co-occurrence even at `H = 1` (`Z = -2.84`). However, because a 23-letter alphabet contains at most `23 + 529 = 552` 1- and 2-letter plaintext units, `H = 1..3` severely starves vocabulary size (`1,138` to `3,100` types, `Heaps = 0.479–0.490` vs Real `7,886` types, `Heaps = 0.747`). Approaching Voynich-scale type counts **forces** the resplitting cipher to use `H >= 6` shuffled tables (`6,156–6,554` types, though `Hapax%` remains `45.09%–50.60%` vs Real `71.49%`).

---

## 4. Showdown 3 (`[PART 3]`): Short-Range (`1–2` Line) `Lev == 1` Variant Echo vs the Sticky-Deck Tradeoff

Because `H = 6` random table draws map repeated plaintext letters onto distinct table prefixes (`qok-`, `ok-`, `ot-`, `sh-`, `qot-`, `olk-` — differing by `2–4` characters), standard `Naibbe` fails to produce Voynich's short-range `Lev == 1` variant echo. `[PART 3]` tests whether **holding the active card table sticky across consecutive chunks inside each `<%>` paragraph (`p_stay in {0.00, 0.65, 0.85, 0.94}`, resetting at `<%>`)** can rescue local `Lev == 1` cohesion:

| Model / Cipher Variant | `Types` | `Hapax%` | `k=1 SAME vs CROSS BG` (Wilcoxon `p`) | `k=1 SAME_Lev1%` (`CROSS`) | `WF_d3` | `Lev1T%` | `Lev1_50%` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`REAL Voynich (P_body)`** | **`7,886`** | **`71.49%`** | **`0.1186 vs 0.1099` (`p = 0.0010`)** | **`3.29%` (`2.46%`)** | **`+0.0080`** | `38.54%` | **`45.45%`** |
| `C10c-HLI (Zero-Meaning OOF)` | `6,879` | `61.58%` | `0.1001 vs 0.0994` (`p = 0.4579`) | `2.05%` (`2.06%`) | `+0.0022` | `34.82%` | `36.46%` |
| `Naibbe-Pub Pliny (Official)` | `5,399` | `41.84%` | `0.0828 vs 0.0808` (`p = 0.3342`) | `1.47%` (`1.14%`) | `-0.0013` | `46.43%` | `35.67%` |
| `Naibbe-v2 Std (p_stay=0.00)` | `6,554` | `50.60%` | `0.0817 vs 0.0828` (`p = 0.6115`) | **`1.29%` (`1.38%`)** | `-0.0003` | `40.02%` | `32.01%` |
| `Naibbe-Sticky (p_stay=0.65)` | `5,343` | `54.69%` | `0.0806 vs 0.0784` (`p = 0.1859`) | **`1.21%` (`1.11%`)** | `+0.0016` | `36.35%` | `32.79%` |
| `Naibbe-Sticky (p_stay=0.85)` | `4,249` | `55.38%` | `0.0808 vs 0.0763` (`p = 0.0419`) | **`1.27%` (`0.92%`)** | `+0.0070` | `36.36%` | `31.45%` |
| **`Naibbe-Sticky (p_stay=0.94)`** | **`3,540`** | `52.91%` | `0.0847 vs 0.0748` (`p = 0.0000`) | **`1.48%` (`0.66%`)** | `+0.0102` | `35.54%` | **`30.63%`** |
| `Naibbe-Ultimate (Lay+St0.85)` | `4,393` | `55.29%` | `0.0843 vs 0.0787` (`p = 0.0006`) | **`1.36%` (`1.03%`)** | `+0.0050` | `36.31%` | `31.69%` |

- **Stub-Free (`L >= 7`) & Drawing-Free (`no <->`) `<%>` Control (`log [3.2]`, `54` paired folios at `k = 1`)**:
  - **`REAL Voynich`**: `k = 1` `BG 0.1210 vs 0.1144` (`+0.0066, p = 0.0083`), **`Lev1% 3.26% vs 2.00%` (`p < 0.0001`)**.
  - **`Naibbe-v2 Std`**: `k = 1` `BG 0.0824 vs 0.0793` (`+0.0032, p = 0.0635`), **`Lev1% 1.23% vs 1.27%` (`p = 0.7338`, null)**.
  - **`Naibbe-Ultimate`**: `k = 1` `BG 0.0817 vs 0.0808` (`+0.0009, p = 0.3414`), **`Lev1% 1.20% vs 1.22%` (`p = 0.3637`, null)**.
- **Measured Fact (`Part 3`)**: Increasing card stickiness all the way to `p_stay = 0.94` (`~17` consecutive table draws per card) **fails to lift `SAME_Lev1%` (`1.29% -> 1.48%` vs Real `3.29%`) or `Lev1_50%` (`32.01% -> 30.63%` vs Real `45.45%`)**, while **collapsing vocabulary diversity by `-46%` (`6,554 -> 3,540` types)**. Within a single substitution table, distinct plaintext letters still map to multi-edit words (`ol`, `chedy`, `daiin`, `qokeedy`), producing exact token repeats rather than Voynich's 1-edit orthographic echoes (`qotedy -> qoted`, `lchedy -> lkchedy`).

---

## 5. Showdown 4 (`[PART 4]`): Physical Layout Coupling (`<%>`, `<->`) & Leak-Free Quire-Disjoint AI Detective Showdown

### 5.1 Physical Layout & Drawing-Boundary (`<->`) Profile (`log [4.1]`, All `111` `<->` `P_body` Folios)

*(Note: `v6.3r` reported `16.24% -> 3.38%` across the `103` `<->` folios possessing both non-`<->` interior lines and `<->` lines; `[4.1]` evaluates all `111` `P_body` folios containing at least one `after_fig_idx` break, yielding the same `-15.01pp` `qo-` drop `18.11% -> 3.10%`.)*

| Corpus / Model | `<%>` Start Gallows `%` | Line-Mid Gallows `%` | Interior `qo-%` $\rightarrow$ `after-<-> qo-%` (`Delta`) | Interior `o-%` $\rightarrow$ `after-<-> o-%` | Interior `Len` $\rightarrow$ `before-<-> Len` |
|---|---:|---:|---:|---:|---:|
| **`REAL Voynich (P_body)`** | **`85.01%`** | **`5.18%`** | **`18.11%` $\rightarrow$ `3.10%` (`-15.01pp`)** | **`18.65%` $\rightarrow$ `24.50%`** | **`5.25` $\rightarrow$ `4.60`** |
| `C10c-HLI (Zero-Meaning OOF)` | `80.06%` | `7.25%` | `13.17%` $\rightarrow$ `2.42%` (`-10.74pp`) | `20.98%` $\rightarrow$ `23.01%` | `5.27` $\rightarrow$ `5.30` |
| `Naibbe-Pub Pliny (Official)` | **`6.51%`** | `7.83%` | **`18.08%` $\rightarrow$ `18.84%` (`+0.76pp`)** | `24.95%` $\rightarrow$ `23.69%` | `5.23` $\rightarrow$ `5.22` |
| `Naibbe-v2 Pliny (Standard)` | **`6.93%`** | `8.01%` | **`17.18%` $\rightarrow$ `19.11%` (`+1.93pp`)** | `27.02%` $\rightarrow$ `25.17%` | `5.44` $\rightarrow$ `5.44` |
| `Naibbe-v2 Dante (Standard)` | **`6.65%`** | `6.41%` | **`15.59%` $\rightarrow$ `15.61%` (`+0.02pp`)** | `24.22%` $\rightarrow$ `22.21%` | `5.38` $\rightarrow$ `5.44` |
| `Naibbe-Sticky (p_stay=0.85)` | `8.63%` | `7.43%` | `15.85%` $\rightarrow$ `14.40%` (`-1.45pp`) | `28.04%` $\rightarrow$ `28.94%` | `5.45` $\rightarrow$ `5.42` |
| `Naibbe-Layout+ (Steel-Man)` | `54.17%` | `7.62%` | `17.63%` $\rightarrow$ `0.81%` (`-16.83pp`) | `25.50%` $\rightarrow$ `80.89%` | `5.42` $\rightarrow$ `4.70` |
| `Naibbe-Ultimate (Lay+St0.85)` | `55.02%` | `7.24%` | `16.42%` $\rightarrow$ `0.54%` (`-15.88pp`) | `27.95%` $\rightarrow$ `81.83%` | `5.49` $\rightarrow$ `4.77` |

- Notice what happens even when `Naibbe-Layout+` is explicitly retrofitted with `<%>` gallows selection and `after-<->` `qo-` table bans:
  1. Because only a subset of plaintext letters possess a gallows-initial prefix in `naibbe_tables.csv`, `<%>` gallows-initial peaks at `54.17%–55.02%` (vs Real `85.01%`).
  2. Because `Naibbe`'s non-`qo-` unigram tables (`beta1`, `beta2`) consist overwhelmingly of `ok-` and `ot-` tokens, banning `qo-` at `after-<->` overshoots `o-`-initial tokens to **`80.89%–81.83%`** (vs Real `24.50%`, where `ch-/sh-` and other prefixes also share the non-`qo-` mass).

### 5.2 Leak-Free Quire-Disjoint `GKF(5)` AI Detective Showdown (`ALL 204 Folios` & `Currier B 81 Folios`, `log [4.2–4.3]`)

#### A. Full `P_body` (`204` Folios, `31,893` Tokens, Quire-Disjoint `GroupKFold(5)`)

| Candidate vs `REAL` (`204f`) | `word` Acc / AUC | `bigram` Acc / AUC | `char3` Acc / AUC | `(pref, suf)` Acc / AUC | `combined` Acc / AUC |
|---|---:|---:|---:|---:|---:|
| `Naibbe-Pub Pliny (Official)` | `95.1% / 0.9970` | `89.5% / 0.9654` | `99.5% / 1.0000` | `88.5% / 0.9604` | **`98.5% / 1.0000`** |
| `Naibbe-v2 Pliny (Standard)` | `95.1% / 0.9968` | `88.7% / 0.9723` | `99.0% / 1.0000` | `88.7% / 0.9616` | **`98.3% / 1.0000`** |
| `Naibbe-v2 Dante (Standard)` | `96.1% / 0.9988` | `88.5% / 0.9729` | `99.8% / 1.0000` | `89.5% / 0.9730` | **`99.0% / 1.0000`** |
| `Naibbe-Sticky (p_stay=0.85)` | `98.8% / 1.0000` | `99.0% / 0.9987` | `99.8% / 1.0000` | `93.1% / 0.9870` | **`99.8% / 1.0000`** |
| `Naibbe-Layout+ (Steel-Man)` | `95.1% / 0.9987` | `87.0% / 0.9618` | `99.3% / 1.0000` | `89.2% / 0.9624` | **`98.5% / 1.0000`** |
| `Naibbe-Ultimate (Lay+St0.85)` | `98.3% / 1.0000` | `99.0% / 0.9997` | `99.8% / 1.0000` | `92.9% / 0.9905` | **`99.8% / 1.0000`** |
| **`C10c-HLI (Zero-Meaning OOF)`** | **`53.7% / 0.5637`** | **`52.0% / 0.5225`** | **`62.5% / 0.7149`** | **`56.6% / 0.6171`** | **`59.6% / 0.6683`** |

*(Note: In `[4.2]`, `C10c-HLI` uses fully symmetric inner-2-fold cross-fitted `syn_tr_cf` on Quire-Disjoint outer folds, yielding `53.7%` `word` and `59.6%` `combined`, closely matching `v7.0r`'s `50.7%` `word` and `58.1%` `combined`.)*

#### B. Dialect-Controlled Currier B Subset (`$L=B`, `81` Folios, `21,055` Tokens — `Naibbe`'s Exact Target Dialect!)

Because Greshko (2025) designed `naibbe_tables.csv` specifically around Currier B's `qo- / -edy` frequency profile, `[4.3]` restricts both training and testing strictly to **Currier B (`81` folios)** so Currier A dialect pages cannot penalize `Naibbe`:

| Candidate vs `REAL` (`Currier B`, `81f`) | `word` Acc / AUC | `bigram` Acc / AUC | `char3` Acc / AUC | `(pref, suf)` Acc / AUC | `combined` Acc / AUC |
|---|---:|---:|---:|---:|---:|
| `Naibbe-Pub Pliny (Official)` | `98.1% / 1.0000` | `91.4% / 0.9802` | `100.0% / 1.0000` | `84.0% / 0.9413` | **`100.0% / 1.0000`** |
| `Naibbe-v2 Pliny (Standard)` | `98.8% / 1.0000` | `92.6% / 0.9845` | `100.0% / 1.0000` | `87.0% / 0.9582` | **`100.0% / 1.0000`** |
| `Naibbe-v2 Dante (Standard)` | `99.4% / 1.0000` | `92.0% / 0.9756` | `100.0% / 1.0000` | `90.1% / 0.9832` | **`100.0% / 1.0000`** |
| `Naibbe-Layout+ (Steel-Man)` | `98.8% / 1.0000` | `92.0% / 0.9752` | `100.0% / 1.0000` | `83.3% / 0.9416` | **`100.0% / 1.0000`** |
| `Naibbe-Ultimate (Lay+St0.85)` | `100.0% / 1.0000` | `98.1% / 0.9989` | `100.0% / 1.0000` | `93.2% / 0.9901` | **`100.0% / 1.0000`** |
| **`C10c-HLI (Zero-Meaning OOF)`** | **`51.2% / 0.4306`** | **`48.8% / 0.5062`** | **`53.1% / 0.5071`** | **`52.5% / 0.5940`** | **`50.0% / 0.4664`** |

---

## 6. Synthesis: Measured Facts vs Honest Scientific Boundaries (`AGENTS.md` Rule 1)

### Measured Facts
1. **Direct Reverse-Decryption Failure (`[PART 1]`)**: Under `naibbe_tables.csv`, `66.17%` of Voynich word types (`25.55%` of tokens) fail single-token decoding (`19.19%` of types / `7.08%` of tokens remain strictly OOV even after 2-token merge recovery). On the decodable stream, Latin's mandatory `P(u | q)` law collapses from `99.38%–100.00%` (`Naibbe-Pliny`) to **`4.62%` (`ALL P_body`) / `6.92%` (`Currier B`)**, statistically indistinguishable from **Zero-Meaning `C10c-HLI` (`6.26%`)**, with sequential conditional KL divergence `0.783–0.817` bits (`C10c-HLI`: `0.819` bits; authentic Latin: `0.023–0.027` bits).
2. **Irreconcilable Structural Tradeoff Between Vocabulary Size and Local `Lev == 1` Echo (`[PART 2–3]`)**:
   - Slicing a 23-letter plaintext into 1-or-2-letter chunks with `H = 1..3` tables yields only `1,138–3,100` types (`Heaps = 0.479–0.490` vs Real `7,886` types, `Heaps = 0.747`).
   - Expanding to `H = 6` random card tables (`6,554` types, `50.60%` hapax) destroys `1–2` line `Lev == 1` variant cohesion (`1.29%–1.47%` vs Real `3.29%`; stub/drawing-free `1.23%` vs Real `3.26%`).
   - Making card selection sticky within `<%>` paragraphs (`p_stay = 0.65..0.94`) fails to raise `Lev == 1` echo (`1.21%–1.48%`, `Lev1_50% = 30.63%–32.79%` vs Real `45.45%`) while halving vocabulary types back down to `3,540`.
3. **Complete Separation on `Naibbe`'s Target Dialect (`Currier B`, `81` Folios) vs Exact `50.0%` Closure by Zero-Meaning `C10c-HLI` (`[PART 4]`)**:
   - Standard `Naibbe` lacks `<%>` gallows initiation (`6.51%–6.93%` vs Real `85.01%`), `before-<->` compression (`5.44 -> 5.44` vs Real `5.25 -> 4.60`), and `after-<->` `qo-` suppression (`+0.02pp..+1.93pp` vs Real `-15.01pp`).
   - Even after retrofitting layout rules (`Naibbe-Layout+`, `Naibbe-Ultimate`), every `Naibbe` variant is separated from Real Voynich at **`98.3%–99.8%` (`AUC = 1.0000`) across all `204` folios** and **`100.0%` (`AUC = 1.0000`) inside Currier B (`81` folios)**, whereas **Zero-Meaning `C10c-HLI` reaches `50.0%` combined accuracy (`word = 51.2%`, `bigram = 48.8%`, `char3 = 53.1%`, `(pref, suf) = 52.5%`)** on the exact same `81` Currier B folios across unseen physical quires.

### Honest Scientific Boundaries
1. **What Is Falsified**: Stationary and sticky card-deck word-resplitting homophonic ciphers of the `Naibbe` family—including layout-retrofitted table-switching variants—are decisively falsified as generative explanations of MS 408.
2. **What Cannot Be Excluded Purely by Cipher Falsification**: Because `RESPACING` + multi-table homophony can erase cross-quire pairwise topic correlations (`Z = +0.69`), one cannot prove the mathematical impossibility of an **arbitrarily complex stateful steganographic scheme** specifically engineered to copy preceding tokens with `1`-character edits (`p_rec_edit`), enforce `<%>` / `<->` positional morphology, and drift `(pref, suf)` ratios by quire while encoding ultra-low-rate information inside the residual entropy (`~1–2` bits/word). However, by Occam's razor and direct constructive parity (`50.0%` across all feature families on Currier B without a single bit of plaintext), **no underlying plaintext or cipher table is required to account for the observed structure**.
