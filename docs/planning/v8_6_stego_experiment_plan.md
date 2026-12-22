# Phase v8.6 Pre-Registered Experiment Plan: Constructive Steganography Capacity Frontier & 15th-Century Historical Feasibility (`C12v4-Stego` & `v8.5-Unified-Stego`)

- **Issue**: GitHub Issue #15 (`C12v4-Stego` 構成的ステガノグラフィー検証：Phase v8.6)
- **Branch**: `feat/v8-6-stego-capacity-and-historical-feasibility` (branched from `dev` post Phase v8.5-r merge `031408f`)
- **Primary Script**: `scripts/analysis/analyze_v8_6_stego_frontier.py`
- **Primary Log**: `logs/run_v8_6_stego_frontier.log` (1-to-1 correspondence with report)
- **Primary Report**: `docs/reports/voynich_v8_6_stego_capacity_and_feasibility_report.md`
- **Determinism & Integrity**: `SEED = 42`, `PYTHONHASHSEED = 42`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `max_workers=2`, runtime budget `< 600s`, `ZL3b-n.txt` strictly read-only (pre/post SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`).

---

## 1. Scientific Questions & Falsifiable Hypotheses

Prior phases established two complementary facts:
1. Known classical substitution/homophonic ciphers (`Naibbe-Pub`, `Naibbe-v2`, `Naibbe-Ultimate`, Phase v7.1) are detected by Quire-Disjoint `GKF(5)` classifiers at **98.3%–100.0%**.
2. Zero-meaning procedural models (`C12v4-Compact-4k5` in v8.2/v8.3 and unified `Compact-DM-Smooth` `K6+w200+l02` at `<= 2,186` params in v8.5) reduce Quire-Disjoint discrimination to near-chance on Scribe 2 / Currier B (`~50%–56%`) and `~55%–58%` across all 204 `P_body` folios.

Issue #15 reported a single-seed prototype (`C12v4-Stego`, top-`R=16` Canonical Huffman) achieving `100.000%` bit-exact decoding at `3.84 bits/word`, with `ALL comb = 61.03%`, `char3 = 67.89%`, `Scribe 2 = 50.00%`, and weakened `Strict 7-Frame Bifolio Z = -0.95`.

Phase v8.6 tests four pre-registered hypotheses under the full 3-seed Quire-Disjoint `GKF(5)` + Active Poison-Canary harness:

- **H1 (Truncation & Dyadic Distortion Diagnosis)**: The prototype's degradation relative to plain `C12v4-Compact-4k5` (higher `char3`, lower `Hapax`, weakened `Bifolio Z`) is caused by (a) `R=16` top-candidate truncation cutting off tail vocabulary/atoms/frame-bearing words and (b) Huffman dyadic probability rounding ($2^{-\ell_i}$). Replacing `R=16` Huffman with **Exact Integer Range/Arithmetic Steganography** (no truncation, exact distribution preservation) will simultaneously **increase capacity (`bits/word`)** and **eliminate all statistical degradation**, making stego output statistically indistinguishable from the plain model (`Delta ALL comb ≈ 0%`, `Bifolio Z` and `Hapax` restored).
- **H2 (Unified MDL–Capacity Correspondence)**: On the v8.5 unified `sample == score` core (`K6+w200+l02` / `l05` @ `<= 2,186`), exact range steganography capacity (`bits/word`) will closely track the model's conditional generative entropy over payload-bearing choices, while remaining strictly bounded below held-out corpus MDL (`bits/token`) by the unencoded gate-branch entropy and model–data KL gap.
- **H3 (15th-Century Manual Feasibility Trade-off)**: Low-complexity paper-table steganographic rules feasible for a 15th-century scribe (`0.5–1.5 bits/word`, 6–96 table entries, no dynamic state tracking) exhibit a sharp **Stealth vs. Error-Tolerance dilemma**:
  - Static 2-choice frame switches (`ch/sh`, `-y/-dy`, `o-/qo-`) and static part tables are self-synchronizing under single-word scribal errors, but distort empirical ratios / page-waves and are readily detected by the AI classifier.
  - Frequency-matched 4-way homophone card tables reduce detectability somewhat, yet variable-length static codes lose bit-boundary synchronization under single-word scribal errors.
- **H4 (Catastrophic Error Propagation of Stateful Modern Stego)**: Dynamic stateful steganography (`C12v4-Stego` Huffman / Range, `v8.5-Stego`) suffers catastrophic error propagation under a **single-word scribal error** (1 substitution or 1 omission at folio midpoint): post-error bit accuracy collapses to random chance (`~50%`) with `0%` self-synchronization, demonstrating that while statistical testing cannot mathematically exclude modern stateful steganography, a 15th-century human executing such a scheme by hand is historically and operationally infeasible.

---

## 2. Two Reference Models & Exact Reversibility Architecture

### 2.1 Reference Model A (Prototype Reproduction): `Clean Compact-4k5`
- Builder: `analyze_v8_2_compact_additive_and_s1.build_c12v4_params(mode="compact_4k5", fix_p1_bal=True)` (`k_lex=200, b_parts=75, n_templates=80`, `4,470` free params on Scribe 2), with 7-frame quire/bifolio AR(1) waves (`use_waves=True`) and `Strict 7-Frame Bifolio Z` (`v80.eval_strict7_bifolio_z`, `n_perms=2000` on real corpus, `n_perms=1000` on synthetic runs).
- Plain baseline (`A_Plain`) vs. Stego variants share the exact same fold splits (`GroupKFold(5)` by quire) and 3 seeds (`THREE_SEEDS_GKF = [(1442, 5042, 520), (1942, 5242, 820), (2442, 5442, 520)]`).

### 2.2 Reference Model B (v8.5 Unified Core): `Compact-DM-Smooth`
- Core: `scripts/core/compact_dm_smooth.py` (`K6+w200+l02` and `K6+w200+l05` at `budget <= 2,186`, `use_waves=False`, `use_echo_brake=False`, `sample == score`).
- Held-out MDL (`bits/token`) computed via `cdm.score_folio_mixture_bits` with `b84.CharUnigramCode` (`eps=1e-3`) on the exact same 5-fold Quire-Disjoint splits.

### 2.3 Guaranteed 100.000% Bit-Exact Reversible Encoding/Decoding
- **Shared-Key Synchronized Routing**: Encoder and decoder share model parameters `sg`, public folio layout (`L`, `is_para_start`, `after_fig_idx`, `before_fig_idx`), and synchronized PRNG `rng(seed)`. Binary routing gates (Polya reuse vs. inner draw, bigram gate, echo gate, lex vs. assemble gate, template vs. free-chain gate) consume identical draws from `rng` in both encoder and decoder, eliminating latent-path ambiguity with zero distributional distortion.
- **Canonical Round-Trip Guard for Assembled Words**: In the `P + M* + S` assembly path, candidate steps are filtered identically in encoder and decoder so that `decompose_chain(w_final) == (p, ms, s)` is strictly guaranteed (and `after_fig` collisions are merged/guarded), ensuring unique recoverability of `(p, ms, s)` from the surface token `w` alone.
- **No Unobservable Rejection Resampling**: In stego-enabled paths, repeat-braking (`w == prev_w`) is applied as an explicit prior weight multiplier (`rep_brake = 0.35`) on `prev_w` in the candidate distribution rather than unobservable rejection resampling, preserving both the repeat-suppression behavior and 1-pass exact reversibility.
- **Two Payload Coders** (implemented with an optional self-contained on-the-fly ANSI C shared-library accelerator via `gcc -O3 -shared -fPIC` and automatic pure-Python fallback):
  1. **Canonical Huffman (`R ∈ {2, 4, 8, 16, 32, Full}`)**: Deterministic tie-breaking for top-`R` truncation and canonical code assignment.
  2. **Exact 32-bit Integer Arithmetic / Range Stego (`Range_Exact`)**: Quantizes full candidate distribution onto `SCALE = 1 << 24` with positive floor `1`, consumes uniform payload bits via arithmetic decoding (`[low, high]` E1/E2/E3 renormalization), and recovers 100.000% bit-exact committed bits via the dual arithmetic encoder.

---

## 3. Experimental Matrix

### Part 0: Integrity, Reversibility & Zero-Leakage Audits
1. Pre-run `ZL3b-n.txt` SHA-256 verification.
2. Kraft normalization & `sample == score` identity check on Reference B (`cdm.verify_kraft_and_identity`).
3. Active Poison-Canary zero-leakage test on Fold 0 (replacing all test-folio tokens with alternating `qokedy`/`daiin` must produce `100.000%` token-identical stego outputs on Reference A `Range_Exact`, Reference B `Range_l02`, and Manual `H2a_4Way`).
4. Full-corpus `100.000%` Bit-Exact decode verification asserted on every stego folio generated across all methods.

### Part 1: Reference A (`Clean Compact-4k5`) — 3-Seed Verification & Capacity–Detectability Frontier
- **3-Seed `GKF(5)` Core Table** (3 configs × 3 seeds):
  - `A_Plain`, `A_Huff_R16`, `A_Range_Exact`
  - Metrics: `bits/word`, `decode_ok%`, `ALL comb (Acc/AUC)`, `ALL char3`, `ALL word`, `ALL wbi`, `Currier B comb`, `Scribe 1 comb`, `Scribe 2 comb`, `Scribe 3 comb`, `Hapax%`, `Strict 7-Frame Bifolio Z` + paired differences vs. `A_Plain`.
- **Seed-0 Frontier Sweep** (additional 9 configs):
  - Truncation sweep (`scope="all"`, full OOF classifier + `Bifolio Z`): `A_Huff_R2`, `A_Huff_R4`, `A_Huff_R8`, `A_Huff_R32`, `A_Huff_Full` (alongside `A_Plain`, `A_Huff_R16`, `A_Range_Exact`).
  - Target scope sweep: `A_Huff_R16_lex`, `A_Huff_R16_atom` (full OOF classifier + `Bifolio Z`), plus `A_Range_lex`, `A_Range_atom` (OOF capacity, `Hapax%`, and `Bifolio Z` decomposition).

### Part 2: Reference B (`v8.5` Unified Core @ `<= 2,186`) — 3-Seed Verification & MDL–Capacity Correspondence
- **3-Seed `GKF(5)` Core Table** (`K6+w200+l02`):
  - `B_Plain_l02`, `B_Huff_R16_l02`, `B_Range_Exact_l02`
- **Seed-0 Supplementary OOF Capacity & `l05` Sensitivity Audit** (all 204 OOF folios):
  - `B_Huff_Full_l02`, `B_Huff_R16_l05`, `B_Range_Exact_l05`
- **MDL vs. Capacity Accounting**: Compare Quire-Disjoint held-out MDL (`bits/token`) on real `P_body` against generative step entropy and realized stego capacities (`Huff-R16`, `Exact-Range`) for both `l02` and `l05`.

### Part 3: 15th-Century Historical Feasibility & 1-Word Scribal Error Propagation
- **3-Seed `GKF(5)` Evaluation of Manual Paper-Table Schemes** (post-applied onto Reference A plain folios without dynamic stego coding; 100% bit-exact context-free decoding from surface words alone):
  1. `H1_Manual_2Choice`: 3 binary switches (`ch↔sh`, `-dy↔-ey`, `o-↔qo-`), **6 table entries**, fixed `1 bit/eligible word`.
  2. `H2a_Manual_4Way_Fixed2b`: 24 frequency-matched homophone quartets (**96 table entries**, fits on 1 parchment spread), fixed `2 bits/eligible word`.
  3. `H2b_Manual_4Way_VarLen`: Same 96-entry quartets using static frequency-adapted variable-length codes (`1–3 bits`), testing stealth gain vs. loss of bit-boundary self-synchronization.
  4. `H3_Manual_Static_Parts`: Static top-4 prefix (`2 bits`) + top-4 suffix (`2 bits`) table (**8 table entries**).
- **1-Word Scribal Error Propagation Audit** (exhaustive across all `N_f = 204` OOF folios, error injected at midpoint payload-bearing word):
  - Error Type 1: Single-word substitution (in-class alternative token for manual schemes; plausible alternative token for stateful schemes).
  - Error Type 2: Single-word omission (1 token dropped).
  - Measured across `A_Huff_R16`, `A_Huff_Full`, `A_Range_Exact`, `B_Range_l02`, `H1_Manual_2Ch`, `H2a_Manual_4F2`, `H2b_Manual_4VL`, `H3_Manual_Parts`.
  - Metrics: Post-error bit accuracy (%), mean corrupted bits per single-word typo, self-synchronization rate (%), paper table size (entries), operational complexity per word.

---

## 4. Smoke-Test Specification (`--smoke`)

Running `PYTHONHASHSEED=42 python3 scripts/analysis/analyze_v8_6_stego_frontier.py --smoke` executes:
- SHA-256 pre/post check
- Fold-0 Active Poison-Canary test (Reference A + Reference B)
- Fold-0 Seed-0 generation & 100.000% Bit-Exact decode verification for every coder (`Huff_R16`, `Huff_Full`, `Range_Exact`, `lex_only`, `atom_only`, `B_Range_Exact_l02`, `H1`, `H2a`, `H2b`, `H3`)
- Fold-0 1-word typo propagation check
- Target runtime: `<= 15s`.
