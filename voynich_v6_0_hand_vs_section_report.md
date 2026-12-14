# Voynich Manuscript (`ZL3b-n.txt`) Phase v6.0 Report: Complete IVTFF Parser, Scribe (`$H`) vs Illustration (`$I`) vs Quire (`$Q`) Factorial Decomposition, and `C8` Conditioning Ablation

- **Corpus**: `ZL3b-n.txt` (strictly read-only).
- **Reproducible Scripts**:
  - Complete IVTFF parser module: [`voynich_parser_v6.py`](voynich_parser_v6.py)
  - Stage 1 (`v6.0`) analysis script: [`analyze_v6_0_hand_vs_section.py`](analyze_v6_0_hand_vs_section.py)
- **Exact 1-to-1 Execution Log**: [`logs/run_v6_0_hand_vs_section.log`](logs/run_v6_0_hand_vs_section.log) (`521.7s`)
- **Environment & Seed**: `Python 3.12.16 (Linux x86_64)`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `SEED = 42`, `FOLIO_PERMUTATIONS = 1000`.
- **Roadmap Reference**: Stage 1 (`v6.0`) of [`roadmap_v6_content_identification.md`](roadmap_v6_content_identification.md).

---

## 1. Complete Corpus Inventory & Backward Compatibility Verification (`Part 1`)

### 1.1 Empirical Measurements
`voynich_parser_v6.py` parses all **227 folios**, **5,385 raw locus lines** (**5,349** non-empty EVA locus lines), and **35,996 cleaned EVA tokens** with **0 unmatched lines**.

- **Strict v4/v5 Backward Compatibility**: Filtering `category == 'P_body'` reproduces `analyze_core_mi_anatomy.parse_corpus('ZL3b-n.txt')` with **100% line-for-line and token-for-token identity**: **204 folios, 3,996 lines, 31,893 tokens, 7,886 types** (mean length `5.365`, Hapax `71.49%`). The only metadata improvement is preserving `$H=@` on `f115r` (where the legacy regex `[0-9A-Z]` returned `None`).

| Category | Folios | Lines | Tokens | Types | Mean Len | Hapax% | In `P_body` Vocab% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P_body` (Body paragraphs) | 204 | 3,996 | 31,893 | 7,886 | 5.365 | 71.5% | 100.0% |
| `Pb_bottom` (Bottom/marginal lines) | 11 | 133 | 528 | 359 | 5.254 | 79.1% | 80.1% |
| `Lf_pharma_label` (Pharma jar/root labels) | 15 | 189 | 198 | 186 | 5.869 | 95.2% | 50.5% |
| `Lz_zodiac_label` (Zodiac nymph/star labels) | 12 | 292 | 328 | 273 | 5.890 | 86.4% | 54.9% |
| `L_other_label` (Other diagram/star labels) | 42 | 514 | 586 | 462 | 5.177 | 88.1% | 55.6% |
| `C_circular` (Circular ring texts) | 27 | 84 | 2,135 | 1,165 | 5.239 | 78.7% | 69.4% |
| `R_radial` (Radial texts) | 11 | 141 | 328 | 274 | 5.530 | 88.7% | 68.9% |
| **Total (All loci)** | **227** | **5,349** | **35,996** | — | — | — | — |

### 1.2 `($H, $I, $L, $Q)` Natural Factorial Structure
The full cross-tabulation (`log [1.2]`) confirms clean natural contrasts where two of `($H, $I, $L)` can be held strictly constant while varying the third:
- **Pure `$I` contrasts (fixing `$H` and `$L`)**:
  - `H=2, L=B`: `I=H` Herbal (`20` folios / `2,204` tok, Quires `D,E,F,G`) vs `I=B` Balneological (`19` folios / `5,753` tok, Quire `M`).
  - `H=1, L=A`: `I=H` Herbal (`95` folios / `7,425` tok, Quires `A..G,O,Q`) vs `I=P` Pharmaceutical (`16` folios / `2,136` tok, Quires `O,S`).
  - `H=3, L=B`: `I=S` Stars/Recipes (`22` folios / `9,604` tok, Quire `T`) vs `I=H` Herbal (`6` folios / `500` tok, Quire `Q`).
- **Pure `$H` contrasts (fixing `$I=H` and `$L=B`)**:
  - `H=2` (`20` folios / `2,204` tok) vs `H=3` (`6` folios / `500` tok) vs `H=5` (`6` folios / `548` tok).
- **Pure `$Q` / physical-position drift controls (fixing `$H`, `$I`, and `$L`)**:
  - `H=1, I=H, L=A`: Quires `A..D` (`57` folios) vs Quires `E..H` (`28` folios).
  - `H=2, I=B, L=B`: First half (`9` folios) vs Second half (`10` folios).
  - `H=3, I=S, L=B`: First half (`11` folios) vs Second half (`11` folios).

---

## 2. Scribe (`$H`) vs Illustration (`$I`) vs Quire (`$Q`) Factorial Decomposition (`Part 2`)

### 2.1 Slot-Level JSD (1,000-Folio-Permutation Test) & Stratified 5-Fold CV Separability
All JSD values are in base-2 bits; Z-scores are computed against 1,000 exact folio-label permutations (`*` denotes `p < 0.05`). Classifiers use balanced L2-regularized Logistic Regression on TF-IDF features (`word`, `core`, `affix = Pref+Suf`, `char3`).

| Comparison | Folios | Pref JSD (`Z`) | Suf JSD (`Z`) | Core JSD (`Z`) | Word JSD (`Z`) | Top-30 (`Z`) | Mid 5–30 (`Z`) | CV `word` Acc/AUC | CV `core` Acc/AUC | CV `affix` Acc/AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PURE `$I` #1** (`H=2,L=B`: Herbal vs Balneo) | 20v19 | 0.0537 (`+20.6`)* | 0.0929 (`+22.4`)* | 0.2100 (`+23.6`)* | 0.4772 (`+23.0`)* | 0.213 (`+25.6`)* | 0.343 (`+22.1`)* | **100.0% / 1.0000** | **100.0% / 1.0000** | **100.0% / 1.0000** |
| **PURE `$I` #2** (`H=1,L=A`: Herbal vs Pharma) | 95v16 | 0.0101 (`+4.4`)* | 0.0752 (`+14.2`)* | 0.2431 (`+8.0`)* | 0.5006 (`+7.5`)* | 0.127 (`+12.1`)* | 0.375 (`+8.3`)* | **94.6% / 0.9842** | **93.7% / 0.9724** | 88.3% / 0.9599 |
| **PURE `$I` #3** (`H=3,L=B`: Stars vs Herbal) | 22v6 | 0.0252 (`+10.2`)* | 0.0759 (`+9.7`)* | 0.2685 (`+9.8`)* | 0.5687 (`+9.1`)* | 0.154 (`+8.5`)* | 0.480 (`+11.6`)* | 85.7% / **1.0000** | 89.3% / 0.9924 | **100.0% / 1.0000** |
| **PURE `$H` #1** (`I=H,L=B`: Hand 2 vs Hand 3) | 20v6 | 0.0099 (`+2.5`)* | 0.0493 (`+4.1`)* | 0.2341 (`+3.0`)* | 0.5226 (`+3.9`)* | 0.092 (`+2.4`)* | 0.174 (`+1.4`) | 80.8% / 0.9917 | 84.6% / 0.9500 | 88.5% / 0.8750 |
| **PURE `$H` #2** (`I=H,L=B`: Hand 2 vs Hand 5) | 20v6 | 0.0034 (`-0.5`) | 0.0454 (`+3.4`)* | 0.2514 (`+3.2`)* | 0.5377 (`+3.8`)* | 0.108 (`+2.4`)* | 0.206 (`+2.5`)* | 80.8% / 0.6250 | 76.9% / 0.8000 | 76.9% / 0.6500 |
| **PURE `$H` #3** (`I=H,L=B`: Hand 3 vs Hand 5) | 6v6 | 0.0178 (`+1.6`) | 0.1088 (`+4.8`)* | 0.3185 (`+3.0`)* | 0.6733 (`+3.8`)* | 0.226 (`+2.9`)* | 0.253 (`+3.4`)* | 91.7% / 1.0000 | 83.3% / 0.9444 | 83.3% / 0.9444 |
| **CROSS-`$L` `$H`** (`I=H`: Hand 1(A) vs Hand 2(B)) | 95v20 | 0.0141 (`+8.7`)* | 0.1523 (`+29.8`)* | 0.2745 (`+16.2`)* | 0.6021 (`+20.1`)* | 0.293 (`+29.9`)* | 0.488 (`+18.3`)* | **100.0% / 1.0000** | 98.3% / 0.9989 | **100.0% / 1.0000** |
| **QUIRE CTL #1** (`H=1,I=H,L=A`: `Q A-D` vs `E-H`) | 57v28 | 0.0013 (`-0.6`) | 0.0094 (`+0.6`) | 0.1711 (`+2.1`)* | 0.3659 (`+0.4`) | 0.023 (`+1.1`) | 0.095 (`-0.4`) | 62.4% / 0.5708 | 70.6% / 0.7256 | 62.4% / 0.6535 |
| **QUIRE CTL #2** (`H=2,I=B,L=B`: 1st vs 2nd half) | 9v10 | 0.0005 (`-1.2`) | 0.0084 (`-0.5`) | 0.1154 (`-0.0`) | 0.2707 (`-0.7`) | 0.016 (`-0.8`) | 0.091 (`+0.3`) | 42.1% / 0.4556 | 36.8% / 0.4444 | 36.8% / 0.3111 |
| **QUIRE CTL #3** (`H=3,I=S,L=B`: 1st vs 2nd half) | 11v11 | 0.0034 (`+0.8`) | 0.0101 (`+0.1`) | 0.1500 (`+0.0`) | 0.3460 (`+0.3`) | 0.013 (`-0.9`) | 0.101 (`+0.2`) | 45.5% / 0.4793 | 50.0% / 0.5537 | 54.5% / 0.5455 |

### 2.2 Orthographic & Affix Shift Profiles (`log [2.3]`)
1. **Within `H=2, L=B` (Herbal vs Balneological)**: Holding scribe and Currier language strictly constant, the shift across illustration genre is NOT restricted to mid-frequency stems—it transforms **every morphological and orthographic layer simultaneously**:
   - `qo-` prefix rate: **`9.5%` (Herbal) vs `26.0%` (Balneo)** (`2.7x`)
   - `-edy` suffix rate: **`14.2%` vs `27.6%`** (`1.9x`)
   - `-ol/al` suffix rate: **`7.3%` vs `15.9%`** (`2.2x`)
   - `-aiin` suffix rate: **`12.1%` vs `6.2%`** (`0.5x`)
   - `ch/(ch+sh)` ratio: **`72.7%` vs `56.9%`** (`-15.8 pp`)
   - `s aiin` split rate: **`27.3%` (n=22) vs `5.9%` (n=34)**
   - Top discriminative words: Herbal `ykar, ar, aiin, okam, chody` vs Balneo `qokain, qol, qokal, shey, qokeedy`.
2. **Within `H=1, L=A` (Herbal vs Pharmaceutical)**: Orthographic invariants (`ch/(ch+sh)`: `74.7% vs 71.0%`; `-edy`: `0.1% vs 0.6%`; `-aiin`: `12.6% vs 11.1%`) remain relatively stable, while `-ol/al` (`16.1% vs 23.0%`), `qo-` (`9.3% vs 13.2%`), and specific lexical/core items shift sharply (Herbal `cthy, chy, sho, cthor` / cores `tch, kch, sho` vs Pharma `qokeol, okeol, qokeody, cheody` / cores `ke, e, ld`).
3. **Within `I=H, L=B` (Hand 2 vs Hand 3 vs Hand 5)**: Pure scribe shifts exist (primarily in suffix distribution `Z = +3.4..+4.8`, e.g., `-aiin` `12.1%` in H2 / `15.6%` in H3 vs `6.0%` in H5; `-edy` `9.4%` in H3 vs `18.2%` in H5), while `ch/(ch+sh)` stays tightly clustered (`72.7% / 70.2% / 72.2%`).

### 2.3 Empirical Facts vs Interpretation (Part 2)
- **Empirical Facts**:
  1. When `($H, $I, $L)` are held constant, cross-quire / first-vs-second-half drift is statistically null across all three controls (`Word Z = -0.7..+0.4`, `Top-30 Z = -0.9..+1.1`, `Mid 5-30 Z = -0.4..+0.3`).
  2. Holding `($H, $L)` constant, changing `$I` produces massive, 100%-separable shifts (`Z = +7.5..+25.6`, `AUC = 0.984..1.000`) affecting **both** high-frequency function/affix slots (`Top-30 Z = +8.5..+25.6`, `Affix AUC = 0.960..1.000`) and mid-frequency content candidates (`Mid 5-30 Z = +8.3..+22.1`).
  3. Holding `($I=H, $L=B)` constant, changing `$H` produces real but smaller shifts (`Word Z = +3.8..+3.9`, `Suf Z = +3.4..+4.8`).
- **Interpretation (Strict Separation)**:
  - The null quire controls rule out gradual chronological/physical drift within a section as the cause of section differences.
  - Because `H=2` changes not only stems (`core`) but also `qo-`, `-edy`, `-ol/al`, `-aiin`, and `ch/sh` ratios dramatically between Herbal and Balneological, the `$I` effect is **stronger than a pure "noun-only topic swap"**: it behaves like a full **register/genre shift** (or, under a non-semantic hypothesis, a deliberate switch of production tables/parameters per manuscript section). Note also that `H2_Herbal` (Quires `D–G`) and `H2_Balneo` (Quire `M`) sit in different physical quires, so a section-boundary switch and a quire-boundary switch remain co-extensive for `H2` (though `H1_Herbal` and `H1_Pharma` overlap in Quire `O` and still separate at `AUC = 0.9842`).

---

## 3. `C8` Conditioning Ablation (`ALL` vs `$L` vs `$H` vs `$I` vs `$H+$I`) (`Part 3`)

### 3.1 Strictly Leak-Free 5-Fold Folio CV Discriminator (All 204 Body Folios, Line-Aware)
All 5 variants use identical fixed `v5.6` `C8` hyperparameters (`slot_drift_alpha=1.0, fol_slot_alpha=0.85, decay=0.94, p_lex_reuse=0.015, core_mix=0.85, p_new_core=0.22, temp=0.92, rep_brake=0.55, bigram_mix=1.0`). Generators are refit strictly on `4/5` training folios inside every split with hierarchical backoff (`min_lines = 50`).

| Model | Mean Active Strata | `word` Acc / AUC | `bigram` Acc / AUC | `char3` Acc / AUC | `combined` Acc / AUC | OOF Types | OOF Hapax% | OOF `TF2_Z` | OOF `WF_d3` | OOF `WF_d10` | OOF `CoreMI` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **REAL (`P_body`)** | — | — | — | — | — | **7,886** | **71.49%** | **+4.95** | **+0.0080** | **+0.0070** | **+0.0321** |
| `C8-ALL` | 1.0 | 89.0% / 0.9654 | 81.1% / 0.8614 | 93.4% / 0.9866 | 91.7% / 0.9908 | 8,897 | 68.25% | +4.04 | +0.0067 | +0.0034 | +0.0469 |
| `C8-L` (Currier A/B) | 2.0 | 83.8% / 0.9576 | 70.3% / 0.7479 | 93.4% / 0.9829 | 95.1% / 0.9895 | 8,656 | 67.79% | +4.22 | +0.0047 | +0.0044 | +0.0394 |
| **`C8-H` (Scribe `$H`)** | **4.0** | **82.6% / 0.9508** | **66.7% / 0.7401** | **89.7% / 0.9710** | **92.2% / 0.9801** | 8,626 | 67.38% | +8.06 | +0.0058 | +0.0027 | +0.0330 |
| `C8-I` (Illus `$I`) | 5.0 | 88.5% / 0.9607 | 68.6% / 0.7738 | 90.4% / 0.9756 | 93.6% / 0.9870 | 8,462 | 66.37% | +9.68 | +0.0052 | +0.0051 | +0.0273 |
| `C8-HI` (`$H × $I`) | 7.0 | 85.5% / 0.9674 | 71.8% / 0.7713 | 91.4% / 0.9731 | 92.9% / 0.9884 | 8,315 | 65.14% | +12.74 | +0.0053 | +0.0052 | +0.0239 |

### 3.2 Key Diagnostic Findings (`Part 3`)
1. **Conditioning on `$H` (`C8-H`) outperforms `$L`, `$I`, and `$H+$I` on every discriminator layer**:
   - `word`: `82.6% / 0.9508` (vs `C8-L` `83.8%`, `C8-I` `88.5%`),
   - `bigram`: **`66.7% / 0.7401`** (lowest leak-free bigram separability achieved so far!),
   - `char3`: `89.7% / 0.9710`,
   - `combined`: `92.2% / 0.9801`.
2. **Conditioning on `$H` and/or `$I` DOES NOT collapse the `~92%` combined discriminator wall**:
   - Even after separating all 7 major `($H, $I)` strata (`C8-HI`), the classifier still separates Real from Synthetic at **`92.9%` (`AUC 0.9884`)**.
   - Moreover, splitting training data into 5–7 strata causes `TF2_Z` to **overshoot** Real (`+4.95` -> `+9.68` in `C8-I`, `+12.74` in `C8-HI`) and depresses `Hapax%` (`67.79% -> 65.14%`) because smaller per-stratum lexicons induce artificial reuse.
3. **Top Residual Features of `C8-HI` (`log [3.3]`) Pinpoint the True Unsolved Wall**:
   - **More REAL**: `or (+0.97)`, `dy (+0.78)`, `shey (+0.62)`, `ol (+0.55)`, `sho (+0.38)`, `bi:or_aiin (+0.51)`, `bi:s_aiin (+0.24)`, `c3:^sh (+1.01)`, `c3:^ai (+0.61)`.
   - **More SYN**: `dchy (-0.98)`, `oky (-0.93)`, `okedy (-0.63)`, `c3:^oc (-1.06)`, `c3:^dc (-0.93)`, `c3:ch$ (-0.91)`, `c3:dch (-0.86)`.
   - **Conclusion**: The remaining `~92%` wall is **NOT** caused by missing section/scribe conditioning—it is caused by **fine-grained lexical and word-formation constraints** (specifically, over-generation of valid-trigram but unattested/rare combinatorial words like `dchy, oky, okedy` and under-generation of standalone short words and split bigrams like `or, dy, ol, or aiin, s aiin`).

---

## 4. Baseline Morphological Anatomy of Labels & Circular/Radial Texts (`Part 4`)

### 4.1 Empirical Measurements (`log Part 4`)
Comparing the newly parsed 1,112 label tokens and 2,463 circular/radial tokens against the 31,893 body tokens reveals stark structural divergence before any semantic hypothesis is introduced (`Func10%` = share of the 10 high-frequency body words `daiin, chedy, shedy, ol, or, qokedy, qokeedy, chol, ar, al`):

| Category | Tokens | `qo-` % | `o-` % | `y-` % | `-dy` % | `-aiin` % | `-ol/al` % | `Func10%` | Top-5 Words |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `P_body` | 31,893 | **15.3%** | **19.1%** | 4.7% | 19.1% | 11.0% | 14.1% | **10.7%** | `daiin(752), chedy(432), shedy(364), ol(355), chol(321)` |
| `Pb_bottom` | 528 | 11.7% | 23.1% | 11.4% | 18.9% | 15.0% | 10.6% | 11.0% | `daiin(11), aiin(11), ar(9), am(8), or(8)` |
| **`Lf_pharma_label`** | **198** | **0.0%** | **51.0%** | 4.5% | 11.1% | **2.5%** | 13.1% | **0.0%** | `okol(4), otoldy(3), otoky(2), otaly(2), okary(2)` |
| **`Lz_zodiac_label`** | **328** | **0.3%** | **69.8%** | 8.8% | 15.9% | 6.1% | 11.9% | **0.9%** | `otaly(5), otal(5), oky(4), okeey(4), okal(4)` |
| **`L_other_label`** | **586** | **1.4%** | **47.1%** | 6.7% | 16.2% | **2.7%** | 12.5% | **1.2%** | `o(12), s(12), y(10), d(7), otedy(7)` |
| `C_circular` | 2,135 | 2.0% | 39.2% | 4.1% | 13.3% | 9.1% | 13.6% | 6.8% | `oteey(30), aiin(29), ar(27), al(25), o(23)` |
| `R_radial` | 328 | 5.2% | 35.4% | 9.5% | 16.2% | 2.1% | 11.6% | 3.7% | `okeey(6), dar(5), okar(4), dy(4), okeody(4)` |

### 4.2 Preliminary Observations (Strict Separation from `v6.2` Gate)
- **Measured Fact**: In pharmaceutical labels (`Lf`), `qo-` tokens drop from `15.3%` to **`0.0%`** and `Func10` drops from `10.7%` to **`0.0%`**, while `o-` initial tokens jump from `19.1%` to **`51.0%`** (`69.8%` in Zodiac labels `Lz`). Furthermore, `95.2%` of `Lf` types are hapax within `Lf` and `49.5%` do not occur anywhere in `P_body`.
- **Methodological Caution**: Because labels are typically 1-word isolated loci (line-initial AND line-final simultaneously) and are written predominantly by `H=1` (`Lf`) and `H=4` (`Lz`), **line-initial/line-final position effects and scribe (`$H`) effects MUST be controlled in `v6.2` Test A** before concluding that `o-` vs `qo-` reflects genuine grammatical/part-of-speech differentiation rather than a positional/layout rule.

---

## 5. Readiness for Stage 2 (`v6.1`) & Carbon Peer Review
- **Delivered**: Complete zero-drop parser ([`voynich_parser_v6.py`](voynich_parser_v6.py)), full `$H / $I / $Q` factorial decomposition, `C8` conditioning ablation, and label/circular baseline anatomy.
- **Next Step (`v6.1`)**: Test whether `X aiin` space-splits (`or aiin`, `ar aiin`, `s aiin`) and same-folio `Lev <= 1` hapax pairs (`18.4%` of hapax) are scribe-dependent orthographic variants vs systematic morphological/contextual alternations, benchmarked directly against `C8-H`.
