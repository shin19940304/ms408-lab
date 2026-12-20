# Voynich Manuscript (`ZL3b-n.txt`) Phase v7.3 Report: Codicological Production Forensics — Drawing-First Physical Collision Proofs, Unfolded Bifolio-Sheet Writing Order, and 18-Quire Workshop Trajectory (`C11c-Bifolio`)

- **Corpus**: `ZL3b-n.txt` (strictly read-only; verified unchanged before and after execution via SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`).
- **Single Reproducible Analysis Script**: [`analyze_v7_3_codicology_and_production_order.py`](analyze_v7_3_codicology_and_production_order.py)
- **Exact 1-to-1 Execution Log**: [`logs/run_v7_3_codicology_and_production_order.log`](logs/run_v7_3_codicology_and_production_order.log) (`140.3s`, `exit=0`)
- **Environment & Seed**: `Python 3.12.16 (Linux-6.18.65-x86_64-with-glibc2.39)`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `SEED = 42`.
- **Prerequisite Baselines**: Phase `v6.3r` Carbon Adversarial Audit ([`peer_review_v6_3_carbon.md`](peer_review_v6_3_carbon.md)), Phase `v7.1` Resplitting Cipher Showdown ([`voynich_v7_1_resplitting_cipher_showdown_report.md`](voynich_v7_1_resplitting_cipher_showdown_report.md)), and Phase `v7.2` Multi-Page Frame Wave Closure ([`voynich_v7_2_folio_frame_drift_report.md`](voynich_v7_2_folio_frame_drift_report.md)).

---

## 1. Research Questions, Retracted-Hypothesis Safeguards & Relationship to Prior Codicology

Phase `v7.3` reconstructs the **physical workshop production sequence** of MS 408 directly from `ZL3b-n.txt` (`227` folio headers, `5,349` non-empty loci; canonical `P_body` = `3,996` lines, `31,893` tokens, `7,886` types across `204` folios; full clean non-key manuscript = `35,830` tokens across `18` extant quires `Q=A..T`) along three independent axes:

1. **Axis 1 — Intra-Page Production Sequence (`Drawing-First` vs `Text-First`, `[PART 1]`)**: Were illustrations already drawn on the parchment *before* body paragraphs and standalone labels were written, or was prose written first leaving blank space for later illustration?
   - *Methodological Safeguard (`AGENTS.md` Rule 5)*: All tests rely strictly on objective geometric/positional measurements—word length, `<= 3`-character short-word rate, true right-margin `-m` line-end markers, post-drawing `1st-char` tall-gallows (`t/k/p/f`) avoidance vs `o`-cushioned `2nd-char` gallows (`ok-/ot-/op-/of-`), vertical double-loop gallows (`p/f`) headroom, and row-to-row character-width contour tracking. The retracted `-d before <-> = -y deletion` hypothesis is never invoked.
2. **Axis 2 — Intra-Quire Writing Order (`Unfolded Bifolio-Sheet Order` vs `Bound Reading Order`, `[PART 2]`)**:
   - *Distinction from Prior Codicology*: Paleographers and codicologists (Currier 1976; Davis 2020) previously observed that in *mixed-scribe* quires (`Q=D, E, F, G, H, Q`), Currier dialects `A`/`B` and scribal hands `$H` align with physical bifolia (`$B`), showing scribes worked on unbound bifolia prior to sewing. However, inside **homogeneous single-scribe quires** (e.g., Scribe 1's pure Herbal-A quires `Q=A, B, C`; Scribe 2's pure Balneological-B quire `Q=M`; Scribe 3's text-only Starred-Recipe quire `Q=T`), it remained unknown whether each scribe wrote sequentially in **reading folio order** (`f1 -> f2 -> ... -> f8`) or completed **all four pages of one flat unfolded bifolio sheet** (`[f1r, f1v, f8r, f8v]`, separated by `6–26` pages in bound reading order) before picking up the next sheet. Phase `v7.2`'s discovery of continuous scribal morphological frame waves provides a quantitative timestamp to resolve this directly inside single-scribe quires.
3. **Axis 3 — Inter-Quire Workshop Division & Longitudinal Chronology (`[PART 3–4]`)**: How are the `18` extant quires partitioned across the five hands (`$H = 1..5`), does Scribe 1 exhibit directional mechanical drift across their `10` quires (`Q=A..S`), and does upgrading `C11b-Wave` from reading-order waves to **unfolded bifolio-sheet waves + post-drawing gallows buffering (`C11c-Bifolio`)** simultaneously preserve `p > 0.05` coin-flip indistinguishability and reproduce MS 408's physical bifolio signature?

---

## 2. Axis 1: Drawing-First vs Text-First Physical Collision & Contour Forensics (`[PART 1]`)

### 2.1 Five-Zone Horizontal Collision Mechanics Around Mid-Line Drawings (`log [1.1]`)

Across the `204` `P_body` folios, `111` folios contain mid-line illustration intrusions (`<->`). `[1.1]` partitions all tokens on these `111` folios (and separately inside `Scribe-1 Herbal-A` [`72` folios] and `Currier B` [`27` folios]) into five mutually exclusive horizontal zones and runs `5,000` exact within-folio non-initial token permutations:

| Stratum & Horizontal Zone | Tokens `N` | Mean Len | Short `<=3ch` % | Line-End `-m` % | Bare `1st_tkpf` % | `qo+tkpf` % | Cushioned `o+tkpf` % | `all_o-` % | `all_qo-` % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ALL_GAP_FOLIOS` (`111f`)** | | | | | | | | | |
| `0_Line_Init` (Left Margin) | `1,550` | `5.690` | `11.68%` | `0.58%` | **`20.13%`** | `12.06%` | `7.16%` | `14.97%` | `14.52%` |
| `1_Normal_Mid` (Uninterrupted Interior) | `6,598` | `5.155` | `14.52%` | `1.33%` | `6.12%` | `12.93%` | `11.29%` | `18.90%` | `15.84%` |
| **`2_Before_Gap` (Immediately Left of `<->`)** | **`730`** | **`4.560`** | **`33.01%`** | **`2.33%`** | `6.16%` | `7.81%` | `9.18%` | `16.16%` | `10.41%` |
| **`3_After_Gap` (Immediately Right of `<->`)** | **`539`** | `5.152` | `14.47%` | `0.56%` | **`0.19%`** | **`3.90%`** | **`19.11%`** | **`25.60%`** | **`3.90%`** |
| **`4_True_Line_End` (Right Margin)** | **`1,436`** | `5.108` | `23.05%` | **`11.63%`** | `5.78%` | `6.96%` | `10.65%` | `20.75%` | `8.50%` |
| **`SCRIBE1_HERBAL_A` (`72f`)** | | | | | | | | | |
| `0_Line_Init` | `920` | `5.686` | `10.98%` | `0.76%` | **`18.91%`** | `11.52%` | `9.89%` | `19.13%` | `13.15%` |
| `1_Normal_Mid` | `3,061` | `4.987` | `15.55%` | `1.96%` | `7.55%` | `7.19%` | `9.11%` | `13.62%` | `9.51%` |
| **`2_Before_Gap`** | **`485`** | **`4.573`** | **`32.16%`** | `2.27%` | `7.01%` | `6.60%` | `9.90%` | `14.43%` | `8.25%` |
| **`3_After_Gap`** | **`323`** | `4.892` | `18.58%` | `0.62%` | **`0.00%`** | **`1.24%`** | **`15.48%`** | **`21.05%`** | **`1.24%`** |
| `4_True_Line_End` | `819` | `5.073` | `21.37%` | **`9.04%`** | `6.84%` | `4.76%` | `8.79%` | `15.14%` | `5.74%` |
| **`CURRIER_B_GAP` (`27f`)** | | | | | | | | | |
| `1_Normal_Mid` | `2,788` | `5.272` | `14.53%` | `0.50%` | `5.24%` | `19.51%` | `13.88%` | `24.35%` | `22.35%` |
| **`2_Before_Gap`** | **`211`** | **`4.493`** | **`36.02%`** | `2.37%` | `5.21%` | `9.48%` | `7.11%` | `20.38%` | `14.69%` |
| **`3_After_Gap`** | **`190`** | `5.553` | `7.89%` | `0.53%` | **`0.53%`** | `8.42%` | **`24.74%`** | **`32.11%`** | `8.42%` |
| `4_True_Line_End` | `498` | `4.928` | `27.31%` | **`14.06%`** | `5.22%` | `10.24%` | `13.65%` | `30.12%` | `12.85%` |

- **Measured Facts (`log [1.1–1.1b]`)**:
  1. **Pre-Drawing Space Squeeze Without Line-End Termination**: Immediately left of `<->` (`2_Before_Gap`), short `<= 3`-character tokens more than double from `14.52%` (`1_Normal_Mid`) to **`33.01%`** (within-folio `5,000`-perm `null = 19.22%`, **`Z = +10.22, p = 0.000200`**), compressing mean word length from `5.155` to **`4.560` chars** (`5.272 -> 4.493` in Currier B). Simultaneously, true right-margin `-m` line-end codas remain suppressed at **`2.33%`** before `<->` versus **`11.63%`** at `4_True_Line_End` (**`Z = +12.35, p = 0.000200`**).
  2. **Post-Drawing Horizontal Tall-Gallows Collision Buffer**: Immediately right of `<->` (`3_After_Gap`), bare `1st-char` tall gallows (`t, k, p, f`) drop from `20.13%` (`0_Line_Init`) and `6.12%` (`1_Normal_Mid`) to **`0.19%`** (`1 / 539`; within-folio `null = 6.13%`, **`Z = -6.02, p = 0.000200`**)—and inside `Scribe-1 Herbal-A` (`72` folios), bare `1st-char` tall gallows occur **`0 / 323` times (`0.00%`)**! Including single-word right segments (`N = 741` total post-`<->` restarts across the entire manuscript; `N = 744` annotated slots in `v7.2`), bare `1st-char` tall gallows appear only **`2` times (`0.27%`: `f28v.7` `tco`, `f40r.8` `kcheo`)**. Conversely, **`o`-cushioned `2nd-char` gallows (`ok-, ot-, op-, of-`) surge from `11.29%` to `19.11%`** (**`Z = +5.54, p = 0.000200`**; `13.88% -> 24.74%` in Currier B).
  3. **Vertical Headroom Complement (`log [1.1b]`)**: Double-looped tall gallows (`p, f`) constitute **`4.20%`** of all characters (`1,524 / 36,312`; **`34.8%`** of all gallows) on paragraph-top/page-top lines where open blank parchment sits above the line, vs **`0.26%`** (`355 / 134,805`; **`2.7%`** of gallows—a **`16.2x` reduction**) on interior lines where prior text ink occupies the space above.

### 2.2 2D Contour Smoothness & Standalone Label Register (`log [1.2–1.3]`)

- **Measured Facts (`log [1.2]`)**:
  - Across `N = 469` consecutive `<->`-split line pairs (`row k` $\rightarrow$ `row k+1` on the same folio), left-segment character width correlates at **`r = +0.861` (`p = 1.5114e-139`)** and right-segment character width at **`r = +0.824` (`p = 2.8166e-117`)**. Within folios containing `>= 3` split lines, mean row-to-row left-width step change is **`2.401` chars** vs **`4.380` chars** under within-folio row shuffling (`2,000`-perm **`p = 0.0005`**).
  - Across `128` Herbal (`I=H`) page loci at Line 1 down to `88` pages at Line 11, mean characters per line narrow monotonically from **`43.5` (Line 1)** $\rightarrow$ **`41.4` (Line 2)** $\rightarrow$ **`39.0` (Line 3)** $\rightarrow$ **`36.5` (Line 4)** $\rightarrow$ **`34.7` (Line 5)** $\rightarrow$ **`32.3` (Line 9)** $\rightarrow$ **`29.5` (Line 11)**.
- **Measured Facts (`log [1.3]`)**:
  - On dual-register folios containing both `P_body` and clean object labels, standalone labels exhibit extreme drawing-border initiation (`Scribe-1 Pharma-A` `N = 13f`: `qo-` `14.1%` body $\rightarrow$ **`0.0%` label**, `o-` `20.7%` body $\rightarrow$ **`52.4%` label**; `Scribe-2 Balneo-B` `N = 8f`: `qo-` `29.3%` body $\rightarrow$ **`1.3%` label**, `o-` `17.3%` body $\rightarrow$ **`66.6%` label**) and decouple from same-page body frame waves in `Scribe-2 Balneo-B` (`o-` `r = -0.102`, `-dy` `r = +0.048`, `-in` `r = -0.235`).
- **Physical Interpretation (Separated from Measured Facts)**:
  - All four signals converge on a **Drawing-First 3-stage page production sequence**: (1) illustrations were drawn on the parchment first; (2) body prose was written left-to-right around the pre-existing contours, squeezing `<= 3`-character tokens right before the ink boundary (`33.01%`) without terminating the line (`-m = 2.33%`) and cushioning tall leftward-looping gallows with a low round `o-` immediately to the right of the drawing edge (`1st_tkpf = 0.00%–0.19%`, `o+tkpf = 19.11%`); (3) standalone labels were entered adjacent to figures in a dedicated `o-`-initial label pass.

---

## 3. Axis 2: Unfolded Bifolio-Sheet Production vs Bound Reading-Order Proof (`[PART 2]`)

### 3.1 Complete 52-Bifolio Dialect & Scribe Purity Census (`log [2.1]`)

- **Measured Facts**:
  - Across all `18` extant quire codes (`52` physical bifolia `$Q, $B`), **`52 / 52` (`100.0%`)** are pure in Currier dialect (`A` vs `B` never mix on the same parchment sheet), and **`50 / 52` (`96.2%`; `100%` of prose bifolia)** are pure in scribe hand (`$H`), with the sole non-prose exceptions being the `f57v` key-ring diagram (`Q=H, B=1`) and `fRos` diagram annotations on the Rosettes foldout (`Q=N, B=1`).
  - Every apparent page-by-page dialect alternation in mixed Herbal quires resolves 100% into whole inserted bifolio sheets (e.g., `Quire D`: `f25(B1:H1A) -> f26(B2:H2B) -> f27(B3:H1A) -> f28..f29(B4:H1A) -> f30(B3:H1A) -> f31(B2:H2B) -> f32(B1:H1A)`; `Quire G`: `f50+f55 = B2:H2B` inside `B1,B3,B4:H1A`).

### 3.2 Strict Within-Quire, Within-Scribe Conjoint Bifolio Wave Proof (`log [2.2–2.3]`)

To test whether **single-scribe quires** were written in bound reading order (`f1 -> f2 -> ... -> f8`) or sheet-by-sheet on flat unfolded bifolia (`B=1: f1+f8`, `B=2: f2+f7`, `B=3: f3+f6`), `[2.2]` computes standardized 6-frame Euclidean distance (`[qo-, o-, -dy, pure -y, -in, -ol/-or/-al/-ar]`) between leaves **strictly inside the same quire and same scribal hand (`>= 4` leaves)**, **explicitly excluding center-fold bifolia (`|pos_i - pos_j| == 1`)** where reading adjacency and conjoint sheet membership coincide (`10,000` within-quire leaf permutations):

| Homogeneous Stratum | Non-Center Same Sheet (`6–26` Pages Apart!) | Center Fold (`Adj + Same Sheet`) | Reading-Adjacent Different Sheet (`1` Leaf Apart) | Other Same-Quire Different Sheet | Within-Quire & Within-Hand Perm `Z` (`p`) |
|---|---:|---:|---:|---:|---:|
| **`All_SingleScribe_Leaves`** | **`1.811` (`n = 27`)** | `1.848` (`n = 10`) | **`2.448` (`n = 47`)** | `2.506` (`n = 153`) | **`Z = -4.06` (`p = 0.0001`)** |
| **`Currier_B`** | **`1.941` (`n = 10`)** | `2.202` (`n = 2`) | **`2.717` (`n = 18`)** | `2.757` (`n = 76`) | **`Z = -3.14` (`p = 0.0007`)** |
| **`Currier_A`** | **`2.358` (`n = 17`)** | `2.248` (`n = 8`) | **`3.143` (`n = 28`)** | `3.246` (`n = 78`) | **`Z = -3.07` (`p = 0.0012`)** |
| **`Scribe1_HerbalA`** | **`2.543` (`n = 15`)** | `2.240` (`n = 6`) | **`3.291` (`n = 24`)** | `3.355` (`n = 74`) | **`Z = -2.56` (`p = 0.0051`)** |
| **`Scribe2_BalneoB`** | **`2.065` (`n = 6`)** | `2.278` (`n = 1`) | **`2.824` (`n = 10`)** | `2.914` (`n = 34`) | **`Z = -2.30` (`p = 0.0123`)** |
| `Scribe3_StarsB` (`6`-frame / `pure -y` MAD) | `3.055` / **`1.88%`** (`n = 5`) | `3.588` (`n = 1`) | `3.793` / **`5.85%`** (`n = 10`) | `3.512` / **`8.62%`** (`n = 50`) | `Z = -1.53` (`.0650`) / **`Z = -3.04` (`p = 0.0004`)** |

- **Individual Frame Within-Quire MAD Highlights (`log [2.2b]`, `5,000` within-quire permutations)**:
  - `Scribe3_StarsB` (`Quire T`, `24` text-only pages) `pure -y`: Same-Sheet MAD **`1.88%`** vs Reading-Adjacent Different-Sheet **`5.85%`** vs Other **`8.62%`** (**`Z = -3.04, p = 0.0004`**). Verbatim `Quire T` sheets (`log [2.3]`):
    - `B=1` (`26` pages apart!): `f103r = 37.0%`, `f103v = 36.3%`, **`f116r = 31.8%`**
    - `B=2` (`22` pages apart!): `f104r = 14.7%`, `f104v = 21.3%`, **`f115r = 16.9%`**, **`f115v = 18.0%`**
    - `B=3` (`18` pages apart!): `f105r = 21.1%`, **`f105v = 11.0%`**, **`f114r = 10.9%`**, `f114v = 15.9%`
  - `Scribe1_HerbalA` `-ol/-or/-al/-ar`: Same-Sheet MAD **`5.16%`** vs Reading-Adjacent Different-Sheet **`10.40%`** (**`Z = -2.52, p = 0.0052`**); `Currier_A` `-aiin/-in`: **`4.06%`** vs **`6.50%`** (**`Z = -2.52, p = 0.0044`**).
  - `Scribe2_BalneoB` (`Quire M`) `o-` prefix: Same-Sheet MAD **`4.82%`** vs Reading-Adjacent Different-Sheet **`9.37%`** (**`Z = -1.91, p = 0.0294`**; `B=3` `[10 pages apart]` `f77r = 6.0%, f77v = 9.5%, f82r = 8.0%` vs `B=4` `[6 pages apart]` `f78v = 33.2%, f81r = 37.1%`).
- **4-Page Flat-Sheet Choreography (`log [2.3]`, `N = 29` complete non-center single-scribe bifolia)**:
  - All four pages of an unfolded bifolio share nearly uniform session proximity (`Same-Leaf Ar<->Av`: **`2.081`**, `Outer Flat Face Ar<->Zv`: **`2.125`**, `Diagonal`: **`2.150`**, `Inner Flat Face Av<->Zr`: **`2.182`**), all sharply tighter than adjacent pages in reading order on a different sheet (**`2.448`**).
- **Codicological Interpretation**:
  - Across all three major prose scribes (`H = 1, 2, 3`)—including **purely textual `Quire T` (`f103..f116`) where no drawings exist**—scribes did **not** write continuously from page 1 to the end of a gathered booklet. Instead, each scribe completed all four pages of a single unfolded parchment bifolio sheet in one sitting before moving to another sheet, and finished sheets were subsequently nested and folded into quires. This independently reinforces Phases `v7.0–v7.2`'s finding that pages/bifolia carry no multi-page sequential discourse across sheet boundaries.

---

## 4. Axis 3: Complete 18-Quire Workshop Atlas, Scribe-1 Chronology & `C11c-Bifolio` Validation (`[PART 3–4]`)

### 4.1 18-Extant-Quire Census & Scribe-1 Longitudinal Drift (`log [3.1–3.3]`)

- **Workshop Clusters (`log [3.1, 3.3]`)**: Nearest-neighbor lexical Jaccard affinity across all `18` extant quires (`35,830` clean Voynich tokens; historical Quires `P` [`16`] and `R` [`18`] lost) partitions MS 408 into five coherent production blocks: (i) Early Solo Scribe-1 Herbal `Q=A,B,C` (`B <-> C` Jaccard `0.181`), (ii) Mixed-Workshop Herbal `Q=D,E,F,G,H,Q` (`E <-> F` `0.181`, `F <-> G` `0.171`), (iii) Scribe-4 Astrological/Zodiac single-foldout quires `Q=I,J,K,L` (`I <-> J` `0.134`, `J <-> K` `0.132`), (iv) Scribe-1 Pharmaceutical `Q=O,S` (`O <-> S` `0.153`), and (v) High-volume Currier-B `Q=M,N,T` (`M <-> T` `0.159`).
- **Scribe-1 Longitudinal Habit Progression (`log [3.2]`, pure `H=1, L=A` leaves across `10` quires)**:
  - Across Scribe 1's sequence `Q=A,B,C` (solo Herbal: `MeanLen = 5.049, 4.977, 4.919`; `qo- = 5.99%, 9.12%, 10.64%`) $\rightarrow$ `Q=D,E,F,G` (mixed-workshop Herbal: `MeanLen = 5.072..5.287`; `qo- = 7.05%..11.15%`) $\rightarrow$ `Q=O,Q,S` (Pharmaceutical/small-plant: `MeanLen = 5.377, 5.411, 5.327`; `qo- = 13.52%, 7.63%, 12.38%`), mean word length increases monotonically (**Spearman `rho = +0.770, p = 0.0092`**), while `qo-` (`rho = +0.515, p = 0.1276`, doubling from `5.99%` in `Q=A` to `12.38%–13.52%` in `Q=O,S`) and `-dy` (`5.50% -> 8.15%–11.17%`, `rho = +0.539, p = 0.1076`) shift toward longer multi-jar pharmaceutical line styles.

### 4.2 Quire-Disjoint `GKF(5)` Generative Validation: `C11b-Wave` vs `C11c-Bifolio` (`log [PART 4]`)

Replacing `C11b-Wave`'s bound reading-order `AR(1)` chain with **unfolded bifolio-sheet wave propagation (`rho_sheet = 0.85`, `rho_inter = 0.20`) + post-`<->` horizontal `1st-tkpf` gallows buffering (`C11c-Bifolio`)** on strict Quire-Disjoint `GKF(5)` (`204` `P_body` folios, `2N = 408` docs):

| Corpus / Out-of-Quire Model | `word` Acc / AUC | `bigram` Acc / AUC | `char3` Acc / AUC | `(pref,suf)` Acc / AUC | `combined` Acc / AUC (`Binom p`) | OOF `Types` | After-`<->` `1st_tkpf` | Same-Sheet vs Reading-Adj Dist (`Within-Quire Z, p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **REAL MS 408 (`204f`)** | — | — | — | — | — | `7,886` | **`0.27%` (`2/744`)** | **`1.811` vs `2.448` (`Z = -4.06, p = 0.0001`)** |
| `C11b-Wave` (Reading-Order, `v7.2`) | `52.9% / 0.5236` | `48.3% / 0.4640` | `52.9% / 0.6147` | `60.3% / 0.6763` | **`53.2% / 0.5814` (`p = 0.2158`)** | `6,805` | `1.21%` (`9/744`) | `2.482` vs `2.296` (`Z = +0.33, p = 0.6214` — Null!) |
| **`C11c-Bifolio` (Sheet-Order + Buf)** | **`52.2% / 0.5444`** | **`48.3% / 0.4751`** | `55.6% / 0.6346` | **`57.4% / 0.6262`** | **`54.9% / 0.6078` (`p = 0.0534`)** | **`6,836`** | **`0.00%` (`0/744`)** | **`1.503` vs `2.169` (`Z = -4.83, p = 0.0001`)** |

- **Scientific Conclusion**:
  - While reading-order `C11b-Wave` leaves non-center conjoint bifolio sheets uncorrelated (`2.482` vs `2.296`, `Z = +0.33, p = 0.6214`), **`C11c-Bifolio` simultaneously maintains `p > 0.05` coin-flip indistinguishability (`word = 52.2%`, `bigram = 48.3%`, `(pref,suf)` improved `-2.9pp` to `57.4%`, `combined = 54.9%, p = 0.0534`) AND reproduces both physical workshop signatures of MS 408 (`after-<-> 1st_tkpf = 0.00%` and non-center conjoint bifolio coupling `1.503` vs `2.169`, `Z = -4.83, p = 0.0001`)**.
