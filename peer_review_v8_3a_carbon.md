# Independent Third-Party Peer Review & Adversarial Stress-Test Report: Phase `v8.3a` (`Carbon` Audit of Natural-Language Controls on `Clean Compact-4k5`, `HLI` Metadata Contamination, Small-Corpus Threshold Shift & `Compact-lambda` Pre-Flight)

- **Reviewed Target (`feat/v8-3-controls-and-frontier`, HEAD `a9d35b1`, base `main` `a2b81fe`)**:
  - **Phase `v8.3a` (`a9d35b1`)**: [`analyze_v8_3a_nl_controls.py`](analyze_v8_3a_nl_controls.py) / [`logs/run_v8_3a_nl_controls.log`](logs/run_v8_3a_nl_controls.log) (`315.1s`, `SEED = 42`, `PYTHONHASHSEED = 42`)
- **Independent Adversarial Verification Script & Log**:
  - [`audit_v8_3a_carbon_review.py`](audit_v8_3a_carbon_review.py) / [`logs/run_v8_3a_carbon_audit.log`](logs/run_v8_3a_carbon_audit.log) (`461.9s`, `exit=0`, `SEED = 42`, `PYTHONHASHSEED = 42`, `Python 3.12.16`, `numpy=2.5.5`, `scipy=1.18.1`, `sklearn=1.9.1`, `ZL3b-n.txt` read-only invariance verified before and after execution via SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`)
- **Overall Final Verdict**: **OVERTURN `v8.3a`'s FALSE `"GRAY (88.4%)"` & `"PLINY 73.8% MIMICRY"` CONCLUSIONS DUE TO 5 CONCRETE METHODOLOGICAL/ACCOUNTING DEFECTS; NATURAL-LANGUAGE CONTROL GATE DECISIVELY PASSES (`Dante = 97.0 ± 0.3%, AUC = 0.999`; `Pliny Latin-Native Paired = 98.1 ± 0.8%, AUC = 0.988, Calibrated Acc = 91.1%`) — CLEARING PHASE `v8.3` BLOCKS B & C TO PROCEED**
  - Zero test-quire leakage (`366 / 366` `100.000%` bit-identical poison-canary tokens across both `Clean Compact-4k5` and `Compact-4k5-Capped <= 4,493`), `12/12` anchor integrity on `logs/run_v8_3a_nl_controls.log`, cross-process `PYTHONHASHSEED=1 vs 2` bit-determinism (`771b17ca9721aca6 == 771b17ca9721aca6`), and zero reliance on retracted hypotheses (`AGENTS.md` Rule 5) are verified.
  - **What `v8.3a` Got Right (Verified Contributions)**:
    1. Exact reproduction of `v8.2r` anchors (`Voynich vs Clean Compact-4k5`: `61.5 ± 2.0%`, `BifZ = -2.55 ± 1.30`; `True2k3` `Dante = 90.4%`, `Pliny = 92.5%`).
    2. Identifying that `v8.2r` `[AUDIT 5]` decomposed Pliny's Latin with `decomp_italian_native` (`mean |M*| = 4.75`, `<=1atom+Top80Tmpl = 32.5%`), whereas a genuine `decomp_latin_native` (`-orum, -arum, -ibus, -ntur, -us, -um, ...`) shortens Latin core stems to `mean |M*| = 4.05` (`<=1atom+Top80Tmpl = 40.0%`).
  - **What `v8.3a` Got Critically Wrong (5 Concrete Code/Accounting Defects Uncovered & Repaired)**:
    1. **`Bug 3A-1` *(Critical)* — Ghost Voynich Multi-Scribe `HLI` Contamination on Single-Author Natural Language**: `v8.3a`'s `build_nl_corpus` copied `v8.2r` L1792 (`d = dict(ln)`) and left Voynich's 5-scribe / 2-language / 6-illustration (`HLI`) labels and plant-drawing wraps attached to single-author Dante and Pliny (regressing from `v8.1r` L1398–1402). On Dante (`204f`), this split *Divina Commedia* across **`8` fake `HLI` strata totaling `14,739` parameters (`3.28x` the `4,493` budget!)** and caused a **single-fold (`Fold 0`) fake-stratum holdout collapse to `61.3%` while Folds 1–4 were `96.2%, 97.6%, 95.2%, 91.2%`**, artificially dragging the 3-seed mean down to `88.4 ± 1.3%` (`"GRAY"`). Restoring clean single-author metadata (`hand="1", lang="I", illus="T"`) immediately jumps 3-seed Dante to **`96.7 ± 0.6%` (`97.0 ± 0.3%` when strictly capped to `<= 4,493` parameters; `paired = 99.8%`, `AUC = 0.999`) — a decisive `+7.0pp` `PASS` above the `90.0%` gate**.
    2. **`Bug 3A-2` *(Major)* — Unbudgeted Single-Stratum Parameter Overrun on Inflectional Natural Languages**: Even on a single clean stratum, `Compact-4k5`'s fixed `min_c` cutoffs expand to **`6,606` all-inclusive parameters on Dante (`+47.0%` overrun vs `4,493`)** and **`5,397` parameters on `8,994`-token Pliny (`+20.1%` overrun)** because Italian/Latin core chains (`mean |M*| = 2.39 / 4.05`) are longer than Voynich (`1.90`). Enforcing strict `<= 4,493` budget parity (`Compact-4k5-Capped`: `4,491p` on Dante, `4,490p` on Pliny) raises 3-seed Dante detectability to **`97.0 ± 0.3%` (`bi = 98.3%`, `AUC = 0.999`)**.
    3. **`Bug 3A-3` *(Critical)* — Misinterpreting Small-Corpus (`8,994`-Token) Inner-`KFold(2)` Threshold Shift as Generator Mimicry (`acc@0.5 = 73.8%` Despite `AUC = 0.977`!)**: On `107`-folio (`8,994`-token, `72.7%`-hapax) Pliny with `decomp_latin_native`, `v8.3a` reported `acc@0.5 = 73.8%` (`81.8%` clean) while overlooking **`ROC-AUC = 0.977` (`0.989` clean) and `TPR = 99.1%–100.0%` vs `TNR = 48.6%–63.6%` (`meanP real/syn = 0.595 / 0.494`)**. Truncating **Clean Dante Italian** from `204f` (`31,893` tok) to the **exact same `107f` (`8,994` tok)** reproduces the **identical `-17.9pp` `acc@0.5` drop (`97.3% -> 79.4%`)** while **`Paired Folio Accuracy` stays `99.1%` (`AUC = 0.981`)** — proving the `acc@0.5` drop is a finite-sample `KFold(2)` (`3,600`-tok inner vs `7,200`-tok outer) intercept shift, **not** Latin mimicry (`Clean Pliny Lat <=4,493p`: **3-seed `Paired = 98.1 ± 0.8%`, `AUC = 0.988`, `inner_K=5 acc@0.5 = 91.1%` [`+22.0pp` above matched `Voynich 107f` `69.2%`]**).
    4. **`Bug 3A-4` *(Minor)* — Inactive Continuous Wave Parameters Counted Without Reporting `ACTIVE` DoF**: Under `use_waves=False` on NL controls, `wave_sigmas` (`14`) and `wave_rhos` (`2`) are inactive (`wm = 1.0`); reporting both `ALL_INCLUSIVE` (`+25` upper bound) and `ACTIVE` (`tabular + p_use_lex`) eliminates ambiguity.
    5. **`Bug 3A-5` *(Major Pre-Flight Catch for Block B)* — Uncapped `9,008`-Parameter `('all',)` Fallback Leak in Voynich `Hand 4 (lang=None)`**: Across Voynich `GKF(5)`, `Hand 4` (`lang=None`, `< 40` lines) falls back to `cache[('all',)]` (all `~25k` `tr_lines`), fitting **`9,008` parameters** in unpruned `Compact-4k5`. Our pre-validated **`Compact-lambda` LLR pruner** caps **every** active stratum—including `('all',)`—strictly to `<= budget` (`31,893 / 31,893` OOF tokens bit-identical at `budget = 9,008`, and **`comb = 60.5%, BifZ = -2.59 (p = 0.0070)`** at strictly `<= 3,500` all-inclusive parameters across all strata on Seed 0).

---

## 1. Checkpoint 1 — Integrity Verification & Five Concrete Code/Accounting Defects (`[AUDIT 1]`)

### 1.1 Measured Integrity Controls (`[1.1–1.4]`, Objective Facts)
- **Read-Only Corpus**: `ZL3b-n.txt` SHA-256 (`bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc`) verified bit-identical before and after execution (`3,996` `P_body` lines, `31,893` tokens, `7,886` types across `204` folios).
- **Target Log Anchor Parity**: `12 / 12` headline anchors in `logs/run_v8_3a_nl_controls.log` verified automatically.
- **Active Poison-Canary Zero-Leakage Proof**: Overwriting all `366` tokens/cores of held-out `te0_p[:6]` with `"zzzzz"` and raw IVTFF with `"POISON_CANARY"` yields **`366 / 366` (`100.000%`) bit-identical tokens** for both `Clean Compact-4k5 (Latin-native)` and `Compact-4k5-Capped (<= 4,493 Lat)` (`zero` `"zzzzz"` emitted).
- **Cross-Process `PYTHONHASHSEED` Determinism**: Independent subprocesses with `PYTHONHASHSEED=1` vs `PYTHONHASHSEED=2` emit **`100%` identical SHA-256 token-stream prefixes (`771b17ca9721aca6 == 771b17ca9721aca6`)** on `Compact-4k5-Capped (<= 4,493)`.

### 1.2 Exact Fold-0 Parameter Audit Exposing `Bug 3A-1`, `Bug 3A-2` & `Bug 3A-4` (`[1.5]`, Measured Facts)

| Corpus & Configuration (Fold 0 `TRAIN` Fit) | Active `HLI` Strata (`>= 40` lines) | Sum of `ALL_INCLUSIVE` Params (`+25`/stratum) | Sum of `ACTIVE` Params (`waves` state) | Compliance vs `4,493` Reference Budget |
|---|---:|---:|---:|---|
| `Voynich Scribe 2` (`waves=ON`, reference) | `1` | **`4,493`** | **`4,493`** | Reference budget (`1.00x`) |
| `Voynich Scribe 1` (`Currier-A`, `waves=ON`) | `1` | `5,204` | `5,204` | Currier-A unpruned reference |
| **`v8.3a` Dirty-HLI Dante (`204f`, It-decomp)** | **`8`** *(fake!)* | **`14,739`** | **`14,716`** | **CRITICAL OVERRUN (`3.28x` budget!)** |
| `Clean 1-Author Dante` (`204f`, It-decomp uncapped) | `1` | `6,606` | `6,602` | **Single-stratum overrun (`+47.0%`)** |
| **`Clean 1-Author Dante` (`Compact-4k5-Capped`)** | **`1`** | **`4,491`** | **`4,487`** | **STRICT PASS (`<= 4,493`)** |
| **`v8.3a` Dirty-HLI Pliny (`107f`, Lat-decomp)** | **`2`** *(fake!)* | **`7,234`** | **`7,222`** | **OVERRUN (`1.61x` budget on `8,994` tok!)** |
| `Clean 1-Author Pliny` (`107f`, Lat-decomp uncapped) | `1` | `5,397` | `5,391` | **Single-stratum overrun (`+20.1%`)** |
| **`Clean 1-Author Pliny` (`Compact-4k5-Capped`)** | **`1`** | **`4,490`** | **`4,484`** | **STRICT PASS (`<= 4,493`)** |

---

## 2. Checkpoint 2 — Deconfounding `Dante Italian` (`204f`, `31,893` Tokens): Reversing `"GRAY (88.4%)"` to Decisive `PASS (97.0%)` (`[AUDIT 2]`)

### 2.1 Measured Facts (`[2.1–2.2]`)
1. **Fold-by-Fold Anatomy of `v8.3a`'s Seed-0 `88.5%` Artifact (`[2.1]`)**:
   - Under `v8.3a` Dirty-HLI (`8` fake Voynich strata, `14,739p`), the 5 individual fold accuracies (`acc@0.5`) were **`[61.3%, 96.2%, 97.6%, 95.2%, 91.2%]`** (`Fold 0 meanP(syn) = 0.538`; `TPR = 99.5%`, `TNR = 77.5%`, `paired = 99.5%`, `AUC = 0.964`).
   - Removing the fake Voynich `HLI` labels (`Clean 1-Author`, `1` stratum, `6,606p`) raises Fold 0 from `61.3%` to **`97.5%`** (`Fold 0 meanP(syn) = 0.428`), yielding **`[97.5%, 98.8%, 97.6%, 97.6%, 95.0%]`** and Seed-0 **`combined = 97.3%` (`TPR = 100.0%`, `TNR = 94.6%`, `paired = 100.0%`, `AUC = 0.999`)**.
2. **3-Seed `GKF(5)` Results on Clean Single-Author Dante (`[2.2]`)**:

| Dante Configuration (`3` `GKF(5)` Seeds, `204f` / `31,893` tok) | Fold-0 Params | `word` | `bi` | `char3` | **`comb` (`acc@0.5`)** | **`Paired` Acc** | **`ROC-AUC`** | Gate (`>= 90%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| *(cf. `v8.3a` Dirty-HLI Dante vs `Compact-4k5`)* | `14,739` *(8 strata)* | `83.4%` | `92.1%` | `81.2%` | `88.4 ± 1.3%` | `99.5%` *(s0)* | `0.954` | *(Confounded)* |
| **`Clean 1-Author Dante` vs `Compact-4k5` (uncapped)** | `6,606` *(1 stratum)* | **`93.5%`** | **`93.8%`** | **`89.9%`** | **`96.7 ± 0.6%`** | **`99.7%`** | **`0.999`** | **PASS (`+6.7pp`)** |
| **`Clean 1-Author Dante` vs `Compact-4k5-Capped`** | **`4,491` (`<= 4,493`)** | **`94.0%`** | **`98.3%`** | `85.0%` | **`97.0 ± 0.3%`** | **`99.8%`** | **`0.999`** | **PASS (`+7.0pp`)** |
| *(cf. `REAL Voynich` `204f` vs `Clean Compact-4k5`)* | `4,493` *(S2)* | `53.8%` | `55.2%` | `66.3%` | **`61.5 ± 2.0%`** | `79.4%` *(s0)* | `0.728` | --- |

### 2.2 Interpretation (Strictly Separated from Measured Facts)
- `v8.3a`'s `"GRAY (88.4%)"` verdict on Dante was **entirely an artifact of `Bug 3A-1`**: attaching Voynich's multi-scribe `HLI` labels to a single-author poem both inflated the generator's total capacity to `14,739` canto-specialized parameters and induced a Fold-0 cross-stratum probability shift (`meanP(syn) = 0.538`). Under a confound-free single-author, budget-matched (`<= 4,493p`) protocol, `Compact-4k5` fails completely on 14th-century Italian (**`97.0 ± 0.3%`, `AUC = 0.999`, `+35.5pp` above Voynich `61.5%`**), aligning monotonically with `v8.1r`'s larger `11,075`-parameter `C12v3-Clean` (`96.3%`, `AUC = 0.996`).

---

## 3. Checkpoint 3 — Resolving the `Pliny Latin` `acc@0.5 = 73.8%` vs `AUC = 0.977` Paradox (`[AUDIT 3]`)

### 3.1 Measured Facts (`[3.1–3.3]`)
1. **Asymmetric `TPR` / `TNR` Breakdown on Seed-0 Pliny (`107f`, `8,994` tok, `72.7%` hapax, `[3.1]`)**:
   - `v8.3a` Dirty-HLI Pliny (`Latin-native`, `7,234p`): `acc@0.5 = 73.8%`, **`TPR = 99.1%`, `TNR = 48.6%`**, `meanP(real / syn) = 0.589 / 0.500`, **`Paired Folio Acc = 98.1%`, `AUC = 0.977`**.
   - Clean 1-Author Pliny (`Latin-native`, `5,397p`): `acc@0.5 = 81.8%`, **`TPR = 100.0%`, `TNR = 63.6%`**, `meanP(real / syn) = 0.595 / 0.494`, **`Paired Folio Acc = 99.1%` (`106 / 107` folios!), `AUC = 0.989`**.
2. **Controlled Length-Truncation Experiment (`204f / 31,893 tok` -> `107f / 8,994 tok`, Seed 0 `inner_K=2`, `[3.2]`)**:

| Controlled Corpus & Scope (`Seed 0`, `inner_K=2`) | Tokens (`Folios`) | `comb acc@0.5` | **`comb Paired`** | **`comb AUC`** | `word acc / Paired` | `char3 acc / Paired` |
|---|---:|---:|---:|---:|---:|---:|
| `REAL Voynich` (`Clean Compact-4k5`) | `31,893` (`204f`) | `59.3%` | `79.4%` | `0.739` | `53.2% / 60.8%` | `66.2% / 79.9%` |
| **`REAL Voynich` (truncated to Pliny length)** | **`8,994` (`107f`)** | **`53.3%`** | **`76.6%`** | **`0.706`** | **`50.9% / 54.2%`** | `62.6% / 77.6%` |
| `Clean Dante Italian` (`Italian-native`) | `31,893` (`204f`) | **`97.3%`** | **`100.0%`** | **`0.999`** | `93.9% / 100.0%` | `90.7% / 98.5%` |
| **`Clean Dante Italian` (truncated to Pliny length!)** | **`8,994` (`107f`)** | **`79.4%`** *(`-17.9pp`!)* | **`99.1%`** | **`0.981`** | `76.2% / 89.7%` | `73.4% / 95.3%` |
| **`Clean Pliny Latin` (`Latin-native`)** | **`8,994` (`107f`)** | **`81.8%`** | **`99.1%`** | **`0.989`** | **`83.2% / 93.5%`** | **`79.4% / 99.1%`** |
| `Clean Pliny Latin` (`Italian-mismatch`) | `8,994` (`107f`) | `95.8%` | `99.1%` | `0.999` | `97.7% / 99.1%` | `93.0% / 99.1%` |

3. **3-Seed `Pliny Latin (Latin-native)` & Symmetric `inner_K=5` Calibration (`[3.3]`)**:
   - `Clean Pliny (Lat) vs Compact-4k5 (5,397p)` (3 seeds, `inner_K=2`): `acc@0.5 = 81.5 ± 1.5%`, **`Paired = 99.1 ± 0.0%`, `AUC = 0.989`**.
   - **`Clean Pliny (Lat) vs Compact-4k5-Capped (<= 4,493p)`** (3 seeds, `inner_K=2`): `acc@0.5 = 78.7 ± 1.3%`, **`Paired = 98.1 ± 0.8%`, `AUC = 0.988`**; under `inner_K=5` (Seed 0, where inner `syn_tr` trains on `64%` [`~5,750` tok] instead of `40%` [`~3,600` tok]): **`acc@0.5 = 91.1% (AUC = 0.996)`** vs symmetric `Voynich 107f` `inner_K=5`: **`69.2% (AUC = 0.873, Delta_NL = +22.0pp)`**.
   - `Clean Pliny (Lat) vs C12v4r-True2k3 (<= 2,500p)` (Seed 0): `inner_K=2` `acc@0.5 = 84.1%`, **`Paired = 100.0%` (`107 / 107` folios!), `AUC = 0.997`**; `inner_K=5` **`acc@0.5 = 95.8% (AUC = 0.999)`**.

### 3.2 Interpretation (Strictly Separated from Measured Facts)
1. **Why `acc@0.5` Dropped on `107f` Pliny (`73.8% / 81.8%`) While `AUC = 0.977–0.989`**: Truncating `Clean Dante` from `31,893` tokens (`204f`) to `8,994` tokens (`107f`) causes the **exact same `-17.9pp` drop in uncalibrated `acc@0.5` (`97.3% -> 79.4%`, below `Clean Pliny Lat`'s `81.8%`!)** while `Paired Folio Accuracy` remains `99.1%`. On an `8,994`-token high-hapax corpus, inner `KFold(2)` trains `syn_tr` on only `~3,600` tokens (`50%` of `tr_f`), whereas outer `syn_te` trains on `~7,200` tokens (`100%` of `tr_f`, the exact vocabulary domain of `TfidfVectorizer`), shifting `meanP(syn_te)` upward to `~0.494–0.500` without closing the separation between real and synthetic pages (`meanP(real_te) = 0.595`, `Paired = 98.1%–100.0%`, `AUC = 0.988–0.997`).
2. **Valid Role of `decomp_latin_native` (`[AUDIT 4]`)**: Switching Pliny from `decomp_italian_native` to `decomp_latin_native` genuinely improves template+single-atom coverage (`32.5% -> 40.0%`) and shortens core chains (`4.75 -> 4.05`), confirming `v8.3a` Caveat `C1` that `decomp_latin_native` **must** be used for Latin controls. Yet `40.0%` still falls nearly `40pp` short of Voynich (`79.2%`, `mean |M*| = 1.90`), because `200` words + `80` stem templates cannot span Pliny's `4,175` open-class botanical word types (`72.7%` hapax).

---

## 4. Checkpoint 4 — Pre-Flight Validation of `Compact-lambda` Pruner for Phase `v8.3` Block B (`[AUDIT 5]`)

### 4.1 Measured Facts (`[5.1–5.2]`)
- **Unpruned Ceiling Bit-Identity (`[5.1]`)**: Across all `5` outer `GKF(5)` folds on Voynich `204f` (where `Hand 4` `lang=None` triggers `cache[('all',)]` at `9,008` all-inclusive parameters), `Compact-lambda` at `budget = 9,008` emits **`31,893 / 31,893` (`100.000%`) bit-identical OOF tokens** to unpruned `Clean Compact-4k5` (`Seed-0 comb = 59.3%, AUC = 0.739`).
- **Mid-Frontier Strict `<= 3,500` Sanity Check (`[5.2]`)**: Enforcing `budget_all_incl = 3,500` across **every** stratum (including `Scribe 1`, `Scribe 2`, and `Hand-4` `('all',)` fallback; `max fold stratum = 3,500p`) achieves Voynich Seed-0 **`word = 52.7%, bi = 60.3%, char3 = 65.2%, (p,s) = 58.8%, comb = 60.5% (AUC = 0.740), BifZ = -2.59 (p = 0.0070)`**.

---

## 5. Summary Matrix: Mandatory Upgrades Applied to Phase `v8.3` Execution Plan

| Audit Dimension | `v8.3a` Original Result / Claim (`a9d35b1`) | `v8.3a-r` Verified Empirical Reality (`logs/run_v8_3a_carbon_audit.log`) | Mandatory Protocol Rule for `v8.3` Blocks B & C |
|---|---|---|---|
| **1. `Dante Italian` (`204f`, `31,893` tok) Gate** | `88.4 ± 1.3%` (`AUC = 0.954`) -> `"GRAY"` (`< 90%`). | Caused by **`Bug 3A-1` (`8` fake Voynich `HLI` strata = `14,739p` + Fold-0 `61.3%` shift)**. Clean 1-author Dante scores **`96.7 ± 0.6%` (`6,606p`)** and **`97.0 ± 0.3%` (`<= 4,493p` capped; `paired = 99.8%`, `AUC = 0.999`) -> DECISIVE PASS**. | Always strip Voynich `HLI` & drawing wraps (`hand='1', lang=code, illus='T'`) and enforce `<= budget` cap on NL controls. |
| **2. `Pliny Latin` (`107f`, `8,994` tok, `Latin-native`)** | `acc@0.5 = 73.8%` (`True2k3: 86.0%`) -> *"4.5k mimics real language; Latin decomp lowers detection"*. | **`ROC-AUC = 0.988–0.997` & `Paired = 98.1%–100.0%` (`inner_K=5 acc@0.5 = 91.1%` vs `Voynich 107f 69.2%`)**. Truncating Clean Dante to `107f` gives the exact same `acc@0.5` drop (`97.3% -> 79.4%`, `paired = 99.1%`), proving finite-sample `KFold(2)` threshold shift. | Keep `decomp_latin_native` as co-primary for Pliny; always report `Paired Folio Acc` + `ROC-AUC` alongside `acc@0.5` on `< 30k`-token corpora. |
| **3. Block B `Compact-lambda` Budget Cap** | Checked `4,493` on `S2` and `5,204` on `S1` only. | Unpruned `Compact-4k5` fits **`9,008p` on `Hand-4` `('all',)` fallback** (`[5.1]`). Capping **every** stratum (`pri/hl/l/all`) strictly to `<= 3,500p` yields Seed-0 **`60.5%, BifZ = -2.59 (p = .0070)`**. | Enforce `assert max_stratum_ai <= budget` across **all** fallback tiers (`pri`, `hl`, `l`, `all`) in every Block B fold. |
