# Voynich Manuscript (`ZL3b-n.txt`) Quantitative Synthesis (`v4.7 -> v5.6`, Post-Carbon-Review Final Edition)

- **Corpus**: `ZL3b-n.txt` (strictly read-only; `3,996` lines, `31,893` tokens, `7,886` types, `SEED = 42`).
- **Component Reports & 1-to-1 Reproducible Logs**:
  - `v4.7–v5.0`: [`voynich_audit_and_mechanism_report_v4_7.md`](voynich_audit_and_mechanism_report_v4_7.md), [`voynich_slot_drift_and_k1_wall_report_v4_8.md`](voynich_slot_drift_and_k1_wall_report_v4_8.md), [`voynich_open_vocab_slot_model_report_v4_9.md`](voynich_open_vocab_slot_model_report_v4_9.md), [`voynich_lang_conditioned_and_discriminator_report_v5_0.md`](voynich_lang_conditioned_and_discriminator_report_v5_0.md)
  - `v5.1–v5.4`: [`voynich_coupled_grammar_c5_report_v5_1.md`](voynich_coupled_grammar_c5_report_v5_1.md), [`voynich_calibrated_c6_report_v5_2.md`](voynich_calibrated_c6_report_v5_2.md), [`voynich_final_residuals_diagnosis_v5_3.md`](voynich_final_residuals_diagnosis_v5_3.md), [`voynich_c7_unified_model_report_v5_4.md`](voynich_c7_unified_model_report_v5_4.md)
  - **`v5.6` (Final Post-Review Revision)**: [`voynich_v5_6_leakfree_c8_report.md`](voynich_v5_6_leakfree_c8_report.md) / [`logs/run_v5_6_bench_c8.log`](logs/run_v5_6_bench_c8.log) (`519.5s`) / [`logs/run_v5_6_audit_leakfree.log`](logs/run_v5_6_audit_leakfree.log) (`448.5s`)

---

## 1. Formally Retracted Hypotheses & Methodological Artifacts

1. **Vertical Same-Column Drift (Retracted, `v4.7`)**: 1,000-shuffle SC-vs-DC interaction is null (`Z = +0.36, p = 0.362`); real effect is column-agnostic adjacent-line drift (`DC Z = +6.38`).
2. **Paragraph-Boundary "Lexical Wall" (Retracted, `v4.7–v4.8`)**: Pooled `k = 2..12` gap was Simpson's paradox; `k = 1` vanishes under `P1` matching (`0.519% vs 0.505%`).
3. **2-Fold Cross-Block Discriminator Near-Chance Scores (Retracted, `v5.4b`)**: `(Fold0 - Fold1)` polarity sign-flip artificially depressed `AUC` toward/below `0.50`.
4. **`v5.5 [2]` In-Sample Same-Fold Generator Scores (Retracted, `v5.6` per Carbon Peer Review)**: Fitting `lex_bigrams` on the full fold prior to 5-fold CV caused `te_fols` leakage (`C7 bigram 58.4%` was an in-sample artifact). Replaced below by strictly leak-free within-fold 5-fold CV (`v5.6 [3.3]`).

---

## 2. Confirmed Empirical Structural Laws of `ZL3b-n.txt`

1. **Local Slot-Preference Drift Drives Mid-Range Spelling Similarity (`v5.1`)**: `FolioWhole` null recombination gives `WF_Exc = +0.0001 (1.00x)` (zero spillover); `Win15` local slot-preference recombination alone explains **58.2% (`d=3`), 77.4% (`d=5`), 56.2% (`d=10`), and 91.8% (`d=20`)** of Real Voynich's non-identical spelling plateau, decisively separating Real (`1.34 -> 1.23 -> 1.20 -> 1.21 -> 1.18`) from Timm & Schinner Official (`0.99 / 1.02` dip at `d=2,3`, `1.25` spike at `d=10`, `TF2_Z = +55.03`).
2. **Hard Word-Internal `prefix -> core` Coupling + 1-Char Class (`v5.0–v5.1`)**: `qokedy (268), chedy (432)` vs `qochedy (2), qoshedy (1)`; standalone 1-char class (`421` tokens, `1.32%`: `s, r, y, o, l`); `Pend_Last -m%` (`9.05%` vs regular line-end `16.69%`).
3. **Selective `X aiin` Space-Splits & Currier A/B Collocations (`v5.3`)**: Partial space-splits occur selectively after standalone short words (`ar aiin 38.5%`, `or aiin 32.5%`, `s aiin 15.1%`, `r aiin 13.0%` vs `d aiin 0.1%`, `qok/ok/ot aiin 0.0%`), alongside Lang A/B collocations (`chol daiin`, `chedy qokeey`, `ol chedy`) and lexical reduplications (`chol chol`, `qokeedy qokeedy`).
4. **Absence of Private Folio-Topic Coinages (`v5.3`)**: Real `TF=2` words are 1-folio-only just `2.6%` of the time (`TF=3..5`: `0.0%`), while `71.49%` of types (`5,638` words, mean length `7.187`) are `TF=1` hapax legomena.

---

## 3. Unified 11-Model Benchmark (`v5.6`, `models-only ddof=1`, `± 95% CI`) & Leak-Free Discriminator

| Model | `VOY` CrossFld `D_SD` (Floor `1.331`) | `VOY` CrossFld `MAD` (Floor `2.583`) | `VOY` Cross `NoTimm` (Floor `2.110`) | `VOY` `MeanRk` | `Hapax%` (Real `71.49%`) | Leak-Free `bigram` Acc/AUC (`v5.6 [3.3]`) | Leak-Free `combined` Acc/AUC (`v5.6 [3.3]`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `6. Naibbe v2 Official` | 2.397 ± 0.172 | 5.780 | 3.105 | 8.91 | — | — | — |
| `7. Timm-Schinner Official` | 2.547 ± 0.401 | 6.466 | 4.516 | 8.09 | — | — | — |
| `2c. Verse-1to1 Codebook` | 2.042 ± 0.246 | 4.692 | 2.501 | 7.55 | — | — | — |
| `3. Line-Reset Markov` | 1.845 ± 0.309 | 3.006 | 2.647 | 6.27 | — | — | — |
| `5. B2 Word-Markov+Drift` | 1.793 ± 0.272 | 3.306 | 2.671 | 7.00 | — | — | — |
| `11. C3b Pooled OpenVocab` | 1.268 ± 0.239 (#2) | 2.092 (#2) | **1.762 (#1)** | 5.00 | — | — | — |
| `12. C4 Lang-A/B OpenVocab` | 1.686 ± 0.292 | 2.951 | 2.454 | 4.64 | 70.95% | 82.3% / 0.8982 | 99.8% / 1.0000 |
| `13. C5 Coupled + 1-Char` | 1.791 ± 0.329 | 3.396 | 2.895 | 6.09 | 59.50% | 75.6% / 0.8092 | 88.8% / 0.9682 |
| `14. C6 Tempered + RepBrake` | 1.400 ± 0.332 | 2.502 | 2.189 | 4.82 | 59.35% | 74.4% / 0.8236 | 93.7% / 0.9906 |
| **`15. C7 Partial-Junc + SparseBi`** | **1.211 ± 0.225 (#1)** | **2.089 (#1)** | 1.769 (#2) | 4.55 | 59.28% | 72.0% / 0.7925 | **86.9% / 0.9714** |
| **`16. C8 Full-Junc + RedupBi`** | 1.382 ± 0.388 (#3) | 2.404 (#3) | 1.988 (#3) | **3.09 (#1)** | **67.26%** | **70.4% / 0.7622** | 93.1% / 0.9866 |

- **Real-vs-Real Fold Controls (`v5.6 [3.1]`)**: Random 5-Fold CV = `53.9% (AUC 0.6008)`; 6-Leaf Block `GroupKFold(5)` = `46.1% (AUC 0.4090)`.
- **Out-of-Block Cross-Fold Separability (`v5.6 [3.2]`, line-aware)**: `C7` = `word 93.5%`, `bigram 74.4%`, `char3 92.6%`, `combined 95.0% (0.9830)`; `C8` = `word 93.5%`, **`bigram 69.8% (0.7873)`**, `char3 95.1%`, `combined 97.0%`.
- *(Side-info disclosure)*: `C4–C8` use held-out Currier `A/B` labels; `C3b`, `B2`, and external baselines do not.

---

## 4. Observational Equivalence & Scientific Bottom Line

1. **What Is Resolved**: Published external baselines (`Naibbe v2`, `Timm-Schinner`, `Verse-1to1`, `Line-Reset Markov`, `B2`) are decisively outperformed across every unified cross-fold scale (`D_SD`, `D_MAD`, `D_NoTimm`, `MeanRank`). Together, `C7` (`#1 VOY CrossFld D_SD=1.211 / MAD=2.089`, lowest leak-free `combined 86.9%`) and `C8` (`#1 VOY MeanRank=3.09`, `#1 UNIV MeanRank=3.29`, `Hapax 67.26%`, `CoreMI +0.0319`, `d=1 repeat 0.867%`, best leak-free `bigram 70.4%`) demonstrate that coupled slot-drift + sparse empirical bigrams quantitatively account for most of the Voynich Manuscript's signature summary statistics.
2. **What Genuinely Remains Unsolved**: Even with zero train/test leakage and zero cross-fold section shift, a folio-level L2-LogReg classifier still separates `C7`/`C8` from Real Voynich at **`86.9%–93.1%` within-fold (`95.0%–97.0%` out-of-block)**, driven by: (a) remaining fine-grained lexical/orthographic biases (`or, dy, ol, chor` vs `dchy, okeey, qokain`), (b) residual `4.2 pp` hapax gap (`67.26%` vs `71.49%` in `C8`), and (c) section/folio-level lexical variance beyond binary Currier A/B (`TF2_Z +2.84 vs +6.29`, `WF_d10 +0.0032 vs +0.0073`).
3. **Observational Non-Identifiability**: Matching aggregate statistics with a slot-drift model proves **statistical sufficiency** for those summary metrics, **not historical or linguistic necessity**. The evidence remains observationally compatible with both a refined combinatorial/slot-drift production process and a natural, abbreviated, or encoded language with rigid morphological templates and topic-driven local persistence.
