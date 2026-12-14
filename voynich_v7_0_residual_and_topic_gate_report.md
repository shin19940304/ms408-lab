# Voynich Manuscript (`ZL3b-n.txt`) Phase v7.0 Report: Residual Local-Cluster Anatomy vs Non-Local Topical Co-Occurrence Gate

- **Corpus**: `ZL3b-n.txt` (strictly read-only; verified unchanged before and after execution via SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`).
- **Single Reproducible Analysis Script**: [`analyze_v7_0_residual_cluster_and_topic_gate.py`](analyze_v7_0_residual_cluster_and_topic_gate.py)
- **Exact 1-to-1 Execution Log**: [`logs/run_v7_0_residual_and_topic_gate.log`](logs/run_v7_0_residual_and_topic_gate.log) (`585.2s`, `exit=0`)
- **Environment & Seed**: `Python 3.12.16 (Linux x86_64)`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `SEED = 42`.
- **Prerequisite Baseline**: Phase `v6.3` / `v6.3r` Carbon Independent Peer Review ([`voynich_v6_3_route_b_report.md`](voynich_v6_3_route_b_report.md), [`peer_review_v6_3_carbon.md`](peer_review_v6_3_carbon.md)).

---

## 1. Research Question & Falsification Design

Following Phase `v6.3` and its adversarial Carbon audit (`v6.3r`), non-semantic procedural generation (`C9-Unified`) reached statistical indistinguishability on object labels (`46.2%–50.0%`) and circular/radial text (`51.7%`), and collapsed `P_body` (`31,893` tokens, `204` folios) separability from `93.4%` (`C8-HL`) to `67.6%–69.4%` under symmetric `5×3` nested cross-fitting (`66.2%` under Quire-Disjoint `GroupKFold(5)` with in-sample `Syn_tr`). However, two primary empirical residuals remained open on `P_body`:

1. **Short-Range Multi-Word Clustering Gap**: Real `P_body` exhibits higher non-identical character-bigram similarity at token distances `d = 3` (`WF_d3 = +0.0080`) and `d = 10` (`WF_d10 = +0.0070..+0.0073`) and higher `Lev == 1` predecessor density (`45.45%` within `50` tokens) than `C9c-HLI` (`WF_d3 = +0.0009..+0.0023`, `WF_d10 = +0.0005..+0.0016`, `Lev1_50% = 40.86%`).
2. **Residual `~13–19pp` `P_body` Folio Separability**: Even under leak-free cross-fitting, linear `TF-IDF + L2 LogisticRegression` separates Real `P_body` from `C9c-HLI` above the `50.0%` chance baseline.

Phase `v7.0` pits two competing hypotheses against each other under strict zero-leakage controls, accompanied by **two external natural-language / cipher positive controls** (`Dante Divina Commedia` 1-to-1 frequency-band codebook cipher and `Pliny Naturalis Historia Book 16` encrypted with Greshko's 2025 `Naibbe v2` many-to-many homophonic cipher, both mapped onto the exact `31,893`-token Voynich `<%>` paragraph template) and a **calibrated Synthetic Topic-Pack Injection Power Curve**:

- **Hypothesis A (Non-Local Topical / Semantic Paragraph Sets)**: `<%>` paragraphs represent distinct topical entries or recipes whose content words co-occur in recurring cross-page/cross-quire combinations (`{u, v}`) beyond morphological/orthographic variants of a single stem, driving both `<%>` boundary resets and residual `P_body` discriminability.
- **Hypothesis B (Purely Local Scribal Stem/Variant Echo + Fine Morphological Slot Ratio Residuals)**: `<%>` paragraph cohesion reflects a short-range (`1–2` line / `~10–15` word) mechanical spelling/variant echo with zero recurring cross-quire distinct-root word sets, while the remaining folio-level classifier gap resides in prefix/suffix morphological slot ratios and ultra-short function-word frequencies rather than content-word semantics.

---

## 2. Corpus `<%>` Paragraph Inventory (`log [PART 0]`)

| Section (`$I`) | Folios | Multi-Para Folios (`>=2p`) | `<%>` Paragraphs | Lines | Tokens | Mean Tokens / Para |
|---|---:|---:|---:|---:|---:|---:|
| `H` (Herbal) | `128` | `88` | `247` | `1,608` | `10,719` | `43.4` |
| `S` (Stars / Recipes) | `25` | `25` | `292` | `1,164` | `10,722` | `36.7` |
| `B` (Balneological) | `19` | `19` | `82` | `718` | `5,753` | `70.2` |
| `P` (Pharmaceutical) | `16` | `15` | `44` | `224` | `2,136` | `48.5` |
| `C` (Cosmological) | `5` | `1` | `6` | `35` | `266` | `44.3` |
| `T` (Text-only) | `6` | `6` | `31` | `226` | `2,117` | `68.3` |
| `A` (Astronomical) | `5` | `0` | `5` | `21` | `180` | `36.0` |
| **TOTAL `P_body`** | **`204`** | **`154`** | **`707`** | **`3,996`** | **`31,893`** | **`45.1`** |

---

## 3. Part 1: Deconfounded `<%>` Paragraph-Boundary Reset Test (`log [PART 1]`)

In Phase `v4.7`, adjacent-line (`k = 1`) cross-paragraph comparisons included line-initial `pos0` tokens (where `<%>` paragraph-opening gallows `p/t/k/f` concentrate) and line-final tokens. To isolate pure interior lexical/orthographic cohesion, `[PART 1]` restricts every line to **strictly line-interior tokens (`1 <= j <= L - 2`)** and evaluates **folio-paired Wilcoxon signed-rank tests** (`unit = folio`, immune to token-pair pseudo-replication and Simpson's paradox) at exact line lags `k = 1, 2, 3`:

| Corpus / Subset | Lag `k` | Paired Folios | `SAME_BG` vs `CROSS_BG` (`Diff`, `%F+`, Wilcoxon `p`) | `SAME_Lev1%` vs `CROSS_Lev1%` (Wilcoxon `p`) | Content-Word Exact `Diff` (`p`) |
|---|---:|---:|---:|---:|---:|
| **`REAL P_body (ALL)`** | `k=1` | `113` | **`0.1186 vs 0.1099` (`+0.0087`, `66.4%`, `p = 0.0010`)** | **`3.29% vs 2.46%` (`p < 0.0001`)** | **`+0.349%` (`p < 0.0001`)** |
| **`REAL P_body (ALL)`** | `k=2` | `146` | **`0.1162 vs 0.1123` (`+0.0040`, `59.6%`, `p = 0.0090`)** | **`3.12% vs 2.68%` (`p < 0.0001`)** | **`+0.202%` (`p = 0.0008`)** |
| **`REAL P_body (ALL)`** | `k=3` | `151` | `0.1154 vs 0.1125` (`+0.0029`, `55.0%`, `p = 0.2533`) | `2.99% vs 2.76%` (`p = 0.2145`) | `+0.137%` (`p = 0.0206`) |
| **`REAL $I=S (Star Recipes)`** | `k=1` | `25` | **`0.1209 vs 0.1145` (`+0.0064`, `80.0%`, `p = 0.0028`)** | **`2.83% vs 2.20%` (`p = 0.0034`)** | **`+0.348%` (`p = 0.0007`)** |
| **`REAL $I=S (Star Recipes)`** | `k=2` | `25` | `0.1190 vs 0.1169` (`+0.0022`, `48.0%`, `p = 0.2752`) | **`2.64% vs 2.25%` (`p = 0.0096`)** | `+0.104%` (`p = 0.2521`) |
| **`REAL $I=S (Star Recipes)`** | `k=3` | `25` | `0.1153 vs 0.1174` (`-0.0021`, `44.0%`, `p = 0.4742`) | `2.49% vs 2.40%` (`p = 0.3666`) | `-0.048%` (`p = 0.9368`) |
| `REAL $I=H (Herbal)` | `k=1` | `51` | `0.1102 vs 0.1012` (`+0.0091`, `54.9%`, `p = 0.1570`) | `3.20% vs 2.70%` (`p = 0.1591`) | `+0.196%` (`p = 0.0050`) |
| `REAL $I=B+P (Baln+Pharm)` | `k=1` | `31` | `0.1321 vs 0.1240` (`+0.0081`, `67.7%`, `p = 0.0982`) | **`3.97% vs 2.39%` (`p < 0.0001`)** | **`+0.628%` (`p = 0.0001`)** |
| `C9c-HLI (OOF)` | `k=1` | `114` | `0.1073 vs 0.1030` (`+0.0042`, `61.4%`, `p = 0.0105`) | `2.46% vs 2.00%` (`p = 0.0025`) | `+0.270%` (`p < 0.0001`) |
| `C10b-HLI (OOF, +W=12)` | `k=1` | `115` | `0.1094 vs 0.1068` (`+0.0026`, `51.3%`, `p = 0.4313`) | `2.69% vs 2.33%` (`p = 0.0198`) | `+0.293%` (`p < 0.0001`) |
| `Dante 1-to-1 (Ctrl+)` | `k=1` | `108` | `0.0891 vs 0.0860` (`+0.0031`, `56.5%`, `p = 0.1506`) | `1.81% vs 1.92%` (`p = 0.9146`) | `+0.147%` (`p < 0.0001`) |
| `Pliny+Naibbe v2 (Ctrl+)` | `k=1` | `115` | `0.0828 vs 0.0808` (`+0.0020`, `54.8%`, `p = 0.3342`) | `1.47% vs 1.14%` (`p = 0.0014`) | `-0.095%` (`p = 0.0020`) |

### Measured Facts (`Part 1`)
1. **Genuine Short-Range `<%>` Boundary Reset (`k = 1..2` Only)**: Even with `pos0` and line-final tokens completely removed, Real Voynich exhibits a statistically significant `<%>` boundary drop at `k = 1` (`+0.0087`, `p = 0.0010`; `80.0%` of `$I=S` Recipe folios, `p = 0.0028`) and `k = 2` (`+0.0040`, `p = 0.0090`), driven heavily by `Lev == 1` near-duplicate variants (`3.29% vs 2.46%`).
2. **Rapid Decay Within `3` Lines**: By `k = 3` lines (`~20–24` words), the `<%>` boundary difference vanishes (`ALL P_body`: `NonId_BG p = 0.2533`, `Lev1% p = 0.2145`; `$I=S` Starred Recipes: `Diff = -0.0021`, `p = 0.4742`, `ContentExact = -0.048%`, `p = 0.9368`). Neither `Dante 1-to-1` (`0.0891`, `Lev1% = 1.81%`) nor `Pliny + Naibbe v2` (`0.0828`, `Lev1% = 1.47%`) produces Voynich's high baseline interior character similarity (`0.1186`) or `Lev == 1` variant density (`3.29%`).

---

## 4. Part 2: 3-Level Curveball Lock Out-of-Quire Topical Co-Occurrence Set Gate (`log [PART 2]`)

To test whether `<%>` paragraphs carry recurring cross-page semantic/topical word sets, `[PART 2]` holds out entire physical quires (`GroupKFold(5)` on `$Q`), selects the `Top-250` positively associated non-adjacent (`|pos_u - pos_v| >= 2`) content pairs `{u, v}` on the `4/5` training quires via **Stratum-Adjusted PMI** (controlling `(hand, lang, illus)` marginals), and evaluates within-paragraph co-occurrence on unseen `1/5` test quires against **Fixed-Marginals Bipartite Curveball (`200` draws/fold)** across three progressively stricter lock levels:
- **`Lock-1 (Stratum H, L, I)`**: Permutes items across paragraphs within `(H, L, I)` across held-out test quires.
- **`Lock-2 (Quire Q, H, L, I)`**: Permutes items strictly inside each **single physical test quire**.
- **`Lock-3 (Folio)`**: Permutes items strictly inside each **single multi-paragraph folio** (`>= 2` paragraphs).

### 4.1 Full `P_body` Results Separating Orthographic Variants from Distinct Roots (`log [2.1, 2.1b]`)

| Corpus | Pair Mode | `Lock-1 Stratum` `Z` (`p`, Lift) | `Lock-2 Quire` `Z` (`p`, Lift) | `Lock-3 Folio` `Z` (`p`, Lift) |
|---|---|---:|---:|---:|
| **`REAL Voynich (ALL P_body)`** | `all_words` | `+3.42` (`p=0.0050`, `1.09x`) | `+4.16` (`p=0.0050`, `1.09x`) | `+2.63` (`p=0.0050`, `1.05x`) |
| **`REAL Voynich (ALL P_body)`** | **`distinct_root_words`** | **`+0.64` (`p=0.2836`, `1.02x`)** | **`+0.67` (`p=0.2836`, `1.01x`)** | **`+1.71` (`p=0.0547`, `1.04x`)** |
| **`REAL Voynich (ALL P_body)`** | `distinct_cores` | `+3.98` (`p=0.0050`, `1.12x`) | `+3.59` (`p=0.0050`, `1.10x`) | `+2.35` (`p=0.0100`, `1.07x`) |
| `C9c-HLI (Quire-OOF)` | `all_words` | `+1.91` (`p=0.0348`, `1.08x`) | `+1.97` (`p=0.0299`, `1.08x`) | `+1.17` (`p=0.1493`, `1.05x`) |
| `C9c-HLI (Quire-OOF)` | `distinct_root_words` | `+1.46` (`p=0.0846`, `1.07x`) | `+1.71` (`p=0.0448`, `1.07x`) | `+1.34` (`p=0.0995`, `1.05x`) |
| `C9c-HLI (Quire-OOF)` | `distinct_cores` | `+0.01` (`p=0.5323`, `1.00x`) | `+0.43` (`p=0.3333`, `1.02x`) | `+0.14` (`p=0.4527`, `1.00x`) |
| `C10b-HLI (Quire-OOF)` | `all_words` | `+0.40` (`p=0.3831`, `1.02x`) | `+0.36` (`p=0.3682`, `1.01x`) | `+0.18` (`p=0.4677`, `1.01x`) |
| `C10b-HLI (Quire-OOF)` | **`distinct_root_words`** | **`-0.62` (`p=0.7512`, `0.97x`)** | **`-0.64` (`p=0.7662`, `0.97x`)** | **`-1.20` (`p=0.8905`, `0.96x`)** |
| `C10b-HLI (Quire-OOF)` | `distinct_cores` | `+0.12` (`p=0.5075`, `1.00x`) | `+0.35` (`p=0.3930`, `1.01x`) | `+1.07` (`p=0.1692`, `1.03x`) |
| **`Dante 1-to-1 Cipher (Ctrl+)`** | `all_words` | **`+4.98` (`p=0.0050`, `1.16x`)** | **`+4.92` (`p=0.0050`, `1.16x`)** | **`+3.97` (`p=0.0050`, `1.09x`)** |
| **`Dante 1-to-1 Cipher (Ctrl+)`** | **`distinct_root_words`** | **`+5.26` (`p=0.0050`, `1.18x`)** | **`+5.32` (`p=0.0050`, `1.17x`)** | **`+4.07` (`p=0.0050`, `1.10x`)** |
| `Pliny+Naibbe v2 Homoph. (Ctrl+)` | `all_words` | `-0.96` (`p=0.8159`, `0.97x`) | `-0.56` (`p=0.6915`, `0.98x`) | `+0.01` (`p=0.4925`, `1.00x`) |
| `Pliny+Naibbe v2 Homoph. (Ctrl+)` | **`distinct_root_words`** | **`-1.11` (`p=0.8806`, `0.96x`)** | **`-0.83` (`p=0.8060`, `0.98x`)** | **`-0.24` (`p=0.5970`, `0.99x`)** |

- **Why `all_words` and `distinct_cores` were positive on Real Voynich (`[2.1b]`)**: Inspection of Fold 0's top train-selected pairs reveals that `all_words` selects `Lev == 1` surface neighbors such as `(okol, olol)` (`PMI = 2.18`), and `distinct_cores` selects **internal-edit core variants** that `get_core` does not merge because the edit sits inside the core: **`(cho, kcho)` (`n = 17`), `(sheo, shod)` (`n = 7`), `(kcho, ko)` (`n = 7`), `(cheod, shod)` (`n = 5`)**.
- **Complete Collapse Under `distinct_root_words` (`Core(u) != Core(v)`, `NarrowStem(u) != NarrowStem(v)`, `Lev(u, v) >= 2`)**: Once 1-edit orthographic variants are excluded, Real Voynich drops to **`854` observed hits vs `838.5` Curveball null (`Z = +0.64, p = 0.2836`) on `Lock-1`**, **`853 vs 840.7` (`Z = +0.67, p = 0.2836`) on `Lock-2`**, and **`831 vs 797.8` (`Z = +1.71, p = 0.0547`) on `Lock-3`**—statistically non-significant across all three lock levels and below even non-semantic `C9c-HLI` on `Lock-1/Lock-2` (`Z = +1.46 / +1.71`). By contrast, `Dante 1-to-1` maintains **`Z = +5.26 / +5.32 / +4.07` (`p = 0.0050`)** across all three lock levels.

### 4.2 Homogeneous Sub-Domain Checks (`log [2.2]`)

| Sub-Domain Corpus | `Lock-1 Stratum` `Z` (`p`, Lift) | `Lock-2 Quire` `Z` (`p`, Lift) | `Lock-3 Folio` `Z` (`p`, Lift) |
|---|---:|---:|---:|
| **`REAL $I=S Starred Recipes` (`292p`)** | `-1.66` (`p=0.9801`, `0.62x`) | `-1.57` (`p=0.9751`, `0.66x`) | `-1.83` (`p=0.9851`, `0.63x`) |
| `C10b $I=S Starred Recipes` | `+0.74` (`p=0.3831`, `1.24x`) | `+0.59` (`p=0.4677`, `1.18x`) | `+0.26` (`p=0.5522`, `1.07x`) |
| **`REAL H=1, I=H, L=A` (`95f` Herbal, `7` quires)** | **`+0.81` (`p=0.1990`, `1.04x`)** | **`+1.12` (`p=0.1294`, `1.07x`)** | **`+1.45` (`p=0.0746`, `1.07x`)** |
| `C10b H=1, I=H, L=A` (`95f` Herbal) | `-0.41` (`p=0.6517`, `0.98x`) | `-0.86` (`p=0.8159`, `0.96x`) | `-0.76` (`p=0.8060`, `0.96x`) |
| **`Dante H=1, I=H, L=A (Ctrl+)`** | **`+6.07` (`p=0.0050`, `1.32x`)** | **`+5.01` (`p=0.0050`, `1.23x`)** | **`+1.72` (`p=0.0348`, `1.07x`)** |

*(Note: `$I=S` resides almost entirely in Quire 20 plus `f58r/v`, so Quire-Disjoint holdout leaves minimal cross-quire overlap for both Real and Dante on `$I=S` alone; on `H=1, I=H, L=A` spanning `95` folios across `7` physical quires, `Dante` reaches `Z = +6.07` while `Real Voynich` is `Z = +0.81, p = 0.1990`.)*

### 4.3 Synthetic Distinct-Root Topic-Pack Injection Power Curve (`log [2.3]`)

Injecting `12` distinct-root latent recipe word-packs (`8` medium-frequency words/pack) into `C9c-HLI` paragraphs at token replacement rate `alpha` (`8` Monte Carlo trials/rate):

| Injected Topic Token `%` (`alpha`) | `Lock-1 Stratum` Mean `Z` (Power `p<=.05 / .01`) | `Lock-2 Quire` Mean `Z` (Power `p<=.05 / .01`) | `Lock-3 Folio` Mean `Z` (Power `p<=.05 / .01`) |
|---|---:|---:|---:|
| `0.0%` (`C9c-HLI` baseline) | `Z = +1.69` (`38% / 0%`) | `Z = +1.74` (`50% / 12%`) | `Z = +1.14` (`0% / 0%`) |
| `3.0%` (`~1.3` tok / 45-tok para) | `Z = +2.41` (`62% / 62%`) | `Z = +2.42` (`62% / 38%`) | `Z = +1.70` (`50% / 25%`) |
| **`5.0%` (`~2.2` tok / 45-tok para)** | **`Z = +7.97` (`100% / 100%`)** | **`Z = +8.17` (`100% / 100%`)** | **`Z = +6.16` (`100% / 100%`)** |
| `8.0%` | `Z = +34.71` (`100% / 100%`) | `Z = +31.73` (`100% / 100%`) | `Z = +22.63` (`100% / 100%`) |
| `12.0%` | `Z = +76.82` (`100% / 100%`) | `Z = +71.48` (`100% / 100%`) | `Z = +47.74` (`100% / 100%`) |
| `20.0%` | `Z = +127.78` (`100% / 100%`) | `Z = +121.74` (`100% / 100%`) | `Z = +82.52` (`100% / 100%`) |

- **Empirical Detection Limit**: Recurring distinct-root 1-to-1 topic/recipe word sets occupying **`>= 5.0%` of paragraph tokens (`~2.2` words per paragraph)** are detected with **`100%` power at `p <= 0.01` across all three Curveball lock levels (`Z = +6.16..+8.17`)**—and are **decisively absent in Real Voynich (`Z = +0.64 / +0.67 / +1.71`)**.
- **Important Cipher Boundary (`Pliny + Naibbe v2`)**: Because `Naibbe v2` (Greshko 2025) resplits plaintext across word boundaries into many-to-many homophonic cipher bigrams, it scores `Z = -1.11.. -0.24` on `[PART 2]`. Thus `[PART 2]` falsifies **1-to-1 / stem-preserving lexical topic sets (`>= 5%`)**, whereas many-to-many resplitting ciphers like `Naibbe v2` are instead constrained by their failure to reproduce Voynich's interior `<%>` `Lev == 1` variant structure (`[PART 1]`: `1.47%` vs Real `3.29%`, `NonId_BG 0.0828` vs Real `0.1186`) and line-level positional grammar (`v4.7`).

---

## 5. Part 3 & Part 4: Procedural Upgrade (`C9c -> C10a -> C10b -> C10-Unified`) & Exact Feature-Family Decomposition of the Remaining Residual

### 5.1 Leak-Free Cross-Fitted Discriminator Ladder (`log [STAGE A, 3.2, 3.3]`)

| Evaluation Protocol & Model | `word` Acc / AUC | `bigram` Acc / AUC | `char3` Acc / AUC | `combined` Acc / AUC |
|---|---:|---:|---:|---:|
| **`P_body` `5×3` Cross-Fit**: `C9c-HLI` (`v6.3` Base) | **`59.6% / 0.6993`** | **`53.4% / 0.5619`** | `67.9% / 0.7524` | **`69.4% / 0.7694`** |
| **`P_body` `5×3` Cross-Fit**: `C10a-HLI` (`+char4` Interp LM) | `61.0% / 0.7530` | `53.7% / 0.5612` | **`67.4% / 0.7642`** | `71.8% / 0.8074` |
| **`P_body` `5×3` Cross-Fit**: `C10b-HLI` (`+W=12` ParaRec) | `63.5% / 0.7539` | `56.4% / 0.5853` | `70.3% / 0.7828` | `72.1% / 0.8270` |
| **`P_body` Quire-Disjoint `GKF(5)`**: `C9c-HLI` | **`57.8% / 0.6090`** | **`47.5% / 0.4906`** | `64.2% / 0.7192` | **`62.7% / 0.7202`** |
| **`P_body` Quire-Disjoint `GKF(5)`**: `C10b-HLI` | `58.1% / 0.6172` | **`49.8% / 0.5028`** | **`63.2% / 0.7045`** | `67.6% / **0.7115**` |
| **Homogeneous `H=1,I=H,L=A` (`95f`)**: `C9b-HL` | `54.7% / 0.6066` | `48.9% / 0.4472` | `61.6% / 0.7125` | `58.4% / 0.6978` |
| **Homogeneous `H=1,I=H,L=A` (`95f`)**: **`C10a-HL`** | **`52.6% / 0.5927`** | **`45.3% / 0.4213`** | **`60.5% / 0.7306`** | **`57.4% / 0.6964`** |
| **Homogeneous `H=1,I=H,L=A` (`95f`)**: `C10b-HL` | `55.3% / 0.6332` | `46.3% / 0.4352` | `61.1% / 0.7571` | `60.0% / 0.7326` |
| **Full-MS `C10-Unified` (`35,830` tok)**: **`All_MS`** | **`57.7% / 0.7005`** | **`54.4% / 0.5853`** | **`61.1% / 0.6826`** | **`65.5% / 0.7258`** |
| Full-MS `C10-Unified`: `P_body` (`31,893` tok) | `60.3% / 0.7120` | `54.9% / 0.5797` | `65.9% / 0.7299` | `69.1% / 0.7658` |
| Full-MS `C10-Unified`: **`Cc_R` (`2,375` tok)** | **`48.3% / 0.5161`** | `58.6% / 0.4197` | `53.4% / 0.5957` | **`55.2% / 0.5279`** |
| Full-MS `C10-Unified`: **`Labels` (`1,034` tok)** | **`45.3% / 0.3763`** | `n/a (1-word)` | **`48.1% / 0.5048`** | **`48.1% / 0.4909`** |

### 5.2 OOF Structural, Short-Range Similarity & Self-Citation Profile (`log [3.1]`)

| Corpus / Model | Types | `Hapax%` | `Heaps` | `TF2_Z` | `WF_d1` | `WF_d3` | `WF_d10` | `CoreMI` | `ch/sh` | `d1%` | `Len` | `Lev1T%` | `Lev1_50%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`REAL (P_body)`** | **7,886** | **71.49** | **0.747** | **+4.95** | **+0.0088** | **+0.0080** | **+0.0070** | **+0.0321** | **0.659** | **0.90** | **5.365** | **38.54** | **45.45%** |
| `C9c-HLI` (`v6.3` Base) | 8,276 | 65.79 | 0.724 | +19.59 | +0.0052 | +0.0009 | +0.0005 | **+0.0315** | 0.782 | 0.49 | 5.540 | 35.58 | 40.86% |
| `C10a-HLI` (`+char4` LM) | **8,173** | 66.49 | 0.723 | **+11.77** | **+0.0063** | +0.0016 | +0.0000 | +0.0294 | 0.582 | 0.54 | **5.529** | 34.04 | 41.38% |
| **`C10b-HLI` (`+W=12` ParaRec)** | 8,339 | **67.59** | **0.735** | +18.33 | +0.0050 | **+0.0036** | **+0.0017** | +0.0309 | **0.697** | **0.56** | 5.552 | **37.10** | **42.33%** |

### 5.3 Exact Feature-Family Decomposition of Post-`C9/C10` `P_body` Separability (`log [PART 4]`)

To pinpoint where every remaining point of `P_body` discriminability originates, `[PART 4]` ran `5×3` cross-fitted `TF-IDF + L2 LogisticRegression` on 10 isolated feature families:

| Isolated Feature Family | `C9c-HLI` Acc / AUC | `C10a-HLI` Acc / AUC | `C10b-HLI` Acc / AUC | `Delta AUC (C9->C10b)` |
|---|---:|---:|---:|---:|
| **Rare Tail Words (`Rank > 1,000`)** | `52.5% / 0.5421` | `50.7% / 0.5122` | **`51.0% / 0.4913`** | **`-0.0508` (Solved = Coin-Flip!)** |
| **Within-Line Word Bigrams (`bi`)** | **`53.4% / 0.5619`** | `53.7% / 0.5612` | `56.4% / 0.5853` | `+0.0234` (Solved = Near-Chance) |
| **Medium Content Words (`Rank 101..1,000`)** | **`55.1% / 0.5712`** | **`54.2% / 0.6145`** | `57.6% / 0.6157` | `+0.0445` (Near-Chance `~54–55%`) |
| `Top-100` Frequent Words Only | `60.3% / 0.6363` | `64.7% / 0.7151` | `67.2% / 0.7247` | `+0.0884` |
| Core Sequence (`core` `1g + 2g`) Only | `63.2% / 0.7340` | `62.5% / 0.7154` | `64.2% / 0.7648` | `+0.0308` |
| Character 4-grams (`char4`) | `67.6% / 0.7716` | **`64.5% / 0.7562`** | `65.2% / 0.7816` | `+0.0100` |
| Character 3-grams (`char3`) | `67.9% / 0.7524` | **`67.4% / 0.7642`** | `70.3% / 0.7828` | `+0.0304` |
| **Slot Morphology `(pref, suf)` Only (Cores Erased!)** | **`68.6% / 0.7567`** | `69.1% / 0.7778` | `73.5% / 0.8184` | `+0.0618` |
| All Surface Words (`word`) | `59.6% / 0.6993` | `61.0% / 0.7530` | `63.5% / 0.7539` | `+0.0546` |
| **Combined (`word + bi + char3`)** | **`69.4% / 0.7694`** | `71.8% / 0.8074` | `72.1% / 0.8270` | `+0.0576` |

---

## 6. Synthesis: Measured Facts vs Interpretation (`AGENTS.md` Rule 1)

### Measured Facts
1. **Zero Recurring Cross-Quire 1-to-1 Topical Word Sets Above `< 5%` Detection Limit**: Once 1-edit spelling variants (`okol/olol`, `cho/kcho`, `sheo/shod`) are separated from distinct roots (`distinct_root_words`), out-of-quire `<%>` paragraph co-occurrence is statistically null across all three Curveball locks (`Z = +0.64, p = 0.2836` Stratum-Lock; `Z = +0.67, p = 0.2836` Quire-Lock; `Z = +1.71, p = 0.0547` Folio-Lock; `H=1` Herbal-A `Z = +0.81, p = 0.1990`), whereas `Dante 1-to-1` scores `Z = +5.26 / +5.32 / +4.07` (`p = 0.0050`) and synthetic distinct-root recipe packs reach `100%` power at `alpha = 5.0%` (`Z = +7.97 / +8.17 / +6.16`).
2. **Short-Range (`1–2` Line) `<%>` Spelling/Variant Echo**: Deconfounded interior tokens (`1 <= j <= L - 2`) show a real `k = 1..2` similarity and `Lev == 1` boost inside `<%>` paragraphs (`+0.0087, p = 0.0010` at `k = 1`; `Lev1% 3.29% vs 2.46%`) that decays to non-significance by `k = 3` (`p = 0.2533`; `$I=S` Recipes `-0.0021, p = 0.4742`).
3. **Exact Anatomy of the Remaining `~15–19pp` `P_body` Gap**:
   - Under Quire-Disjoint `GKF(5)` with cross-fitted `Syn_tr`, `C9c-HLI` already reaches **`62.7%` combined (`word = 57.8%`, `word_bigram = 47.5%` coin-flip)**, `C10a-HL` reaches **`57.4%` combined (`word = 52.6%`, `bi = 45.3%`)** inside `95` homogeneous Scribe-1 Herbal-A folios, and `C10-Unified` reaches **`65.5% / AUC 0.7258`** across all `35,830` manuscript tokens (`Labels = 48.1% / AUC 0.4909`, `Cc_R = 55.2% / AUC 0.5279`).
   - Feature-family isolation (`[PART 4]`) proves that **word order (`bi = 53.4%`), rare tail words (`Rank > 1000 = 51.0% / AUC 0.4913`), and medium content words (`Rank 101..1000 = 54.2%–55.1%`) are already near the `50%` chance floor**.
   - Conversely, **`(pref, suf)` slot morphology alone—with all core roots erased—accounts for `68.6% / AUC 0.7567`** (nearly the entire `69.4% / 0.7694` combined score!). Specifically, core-centric boosting (`fav_c` / `para_fav_c` in `C9c/C10b`) slightly over-produces 3-part core-bearing words (`qokain, qokeedy, chol`) relative to coreless/ultra-short standalone words (`sho, y, s, dal, ol`), and `+y` variant suffixation on `-in` stems produces tiny synthetic trigram giveaways (`c3:iny, c3:ny$, c3:^oc`).

### Scientific Interpretation & Remaining Open Boundaries
1. **Why the `~18pp` Residual Was Not Hidden Topic Vocabulary**: Both hypothesis tests converge on the same conclusion. The residual gap between `C9/C10` and `50%` chance is **not** driven by recurring topical content words (`Rank 101..1000` is `54.2%–55.1%`; `Rank > 1000` is `51.0%`; cross-quire distinct-root topic sets are null below `< 5%`), nor by multi-word syntax (`bigram` is `45.3%–53.4%`). It is driven by **prefix/suffix slot balance (`(pref, suf)` = `68.6%`) and `1–3` character standalone function-word protection** during local stem drift.
2. **Boundary on Non-1-to-1 Ciphers**: While direct 1-to-1 and stem-preserving topical prose (`>= 5%` topic coupling) is falsified, many-to-many boundary-resplitting homophonic ciphers (`Pliny + Naibbe v2`) evade `[PART 2]` (`Z = -1.11`)—meaning `[PART 2]` alone cannot rule out resplitting ciphers. However, `Naibbe v2` fails `[PART 1]` (`Lev1% = 1.47%` vs Real `3.29%`, `NonId_BG = 0.0828` vs Real `0.1186`), requiring any viable cipher hypothesis to simultaneously explain Voynich's `1–2` line `Lev == 1` variant echo and non-margin visual-initiation shift (`after-<-> qo- 16.24% -> 3.38%`).

---

## 7. Post-Review Addendum (`Phase v7.0r` Carbon Adversarial Audit)

Following independent adversarial peer review ([`peer_review_v7_0_carbon.md`](peer_review_v7_0_carbon.md); reproducible script [`audit_v7_0_carbon_review.py`](audit_v7_0_carbon_review.py) -> [`logs/run_v7_0_carbon_audit.log`](logs/run_v7_0_carbon_audit.log), `524.0s`, `SEED = 42`, `exit=0`), four methodological recalibrations and one constructive generative proof (`C10c-HLI`) are recorded:

1. **Inflection-Tolerant & EVA-Glyph-Normalized Stem Co-Occurrence (`[AUDIT 1A–1B]`)**: Under an inflection-preserving Dante morphological cipher (`ital_stem -> Voynich core`, `ital_ending -> (prefix, suffix)`), `eva_glyph_distinct_cores` (collapsing multi-letter EVA single-glyph ligatures `ch/sh`, `cth/ckh/cph/cfh`, `qo`, `ii/ee` to `1` glyph) detects stem co-occurrence across all 3 locks (`Z = +3.92 / +3.95 / +1.96, p <= 0.0333`), whereas **Real Voynich collapses to complete null across all 3 locks (`Z = +0.66, p = 0.2400` Stratum; `Z = +0.54, p = 0.3067` Quire; `Z = +0.71, p = 0.2400` Folio)** and up to `Top-1000` (`Z = +1.33 / +1.59 / +0.87, p = 0.0733–0.1733`).
2. **Quire-20 `$I=S` Starred-Recipe Bifolio-Disjoint Fix & Realistic `24–40` Topic Power Recalibration (`[AUDIT 1C–1D]`)**:
   - Replacing `v7.0 [2.2]`'s low-power Quire-20 holdout with **Physical Bifolio-Disjoint `GKF(5)` (`$B` inside Quire 20, `23` folios, `273` recipe paragraphs)** restores full positive-control power (`Dante 1-to-1`: `Z = +2.78 / +2.56, p <= 0.0100`; `Dante Morph.`: `Z = +2.99 / +2.27, p <= 0.0100`) while **Real Quire-20 Starred Recipes remain null** (`distinct_root_words`: `Z = +0.46, p = 0.3350`; `eva_glyph_distinct_cores`: `Z = +1.13, p = 0.1500`).
   - Under dialect-separated (`Lang A` vs `Lang B`) Zipf-skewed **`24`-topic and `40`-topic inventories**, `100%` detection power (`p <= 0.01` across all 3 locks) recalibrates from `5.0%` (`12` uniform topics) to **`7%–8%` (`alpha = 8.0%`: `Z = +14.29 / +13.28 / +10.00` for `24` topics; `Z = +11.50 / +12.23 / +8.96` for `40` topics)**.
3. **Curveball MCMC `5x` Deep-Thinning (`[AUDIT 2]`)**: `burn=60, thin=5` (`805` sweeps/group) eliminates `thin=1` lag-1 autocorrelation (`rho_1: +0.485 -> +0.069` on `distinct_root_words`; `+0.551 -> +0.129` on `eva_glyph_distinct_cores`), confirming null `Z = +0.43 / +0.59` (`distinct_root_words`) and `Z = +0.61 / +0.50 / +0.78` (`eva_glyph_distinct_cores`).
4. **Constructive Morphological Proof (`C10c-HLI`, `[AUDIT 3]`) & Stub/Drawing-Free `<%>` Control (`[AUDIT 4]`)**: Locking short/coreless word mass (`y, s, ol, sho, dal`) and attested `char4 >= 3` codas in `C10c-HLI` drives **Quire-Disjoint `word` accuracy to `50.7% / AUC 0.5283` (`bi = 47.5%`, `comb = 58.1% / 0.6639`)**, **`H=1` 95-folio `word` accuracy to `50.0%`**, and `5x2` **`Medium Words (Rank 101..1000)` to `49.8%` / `Rare Words (Rank > 1000)` to `48.0%` (`All_MS = 63.9%`, `Types = 7,956` vs Real `7,886`)**, proving empirically that only folio-level `(pref, suf)` frame drift (`68.9%`) and `char3` phonotactics (`62.3%–65.7%`) remain. Removing `<$>` stub lines (`L >= 7`) and `<->` drawing lines (`[AUDIT 4]`) confirms `<%>` reset at `k = 1` (`p = 0.0083`) and non-significance of `NonId_BG` by `k = 2` (`p = 0.1778`) and `k = 3` (`p = 0.0613`).
