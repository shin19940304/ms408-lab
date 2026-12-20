#!/usr/bin/env python3
"""
Independent Third-Party Peer Review & Adversarial Stress-Test Suite: Phases v8.0-v8.1
(`Carbon` Audit of Compact Part Assembly, Hidden Parameter Complexity, Template Residuals & Natural-Language Controls)
======================================================================================================================

Reviewed Targets:
  1. Phase v8.0 (`aaca632`): `analyze_v8_0_compact_part_assembly.py` / `logs/run_v8_0_compact_part_assembly.log` /
     `voynich_v8_0_compact_part_assembly_report.md`
  2. Phase v8.1 (`250b462`): `analyze_v8_1_residual_templates.py` / `logs/run_v8_1_residual_templates.log` /
     `voynich_v8_1_residual_templates_report.md`

5-Checkpoint Adversarial Verification Architecture:
  [AUDIT 1] Code Integrity, 1-to-1 Log/Report Parity, Active Poison-Canary Zero-Leakage Proof &
            4 Concrete Code/Design Bugs Uncovered and Repaired (`C12v3-Clean`):
              - Bug 1A: `PYTHONHASHSEED` nondeterminism in `v8.0` (`sg["allow_S"]` unsorted `set` iteration)
              - Bug 1B: Unbudgeted full-lexicon `valid_c3` leak (`1,085` trigrams from `wc_all`) in `v8.1` `_part_echo_v2`
              - Bug 1C: `i+i` boundary rule suppressing genuine Voynich `iii` (`aiiin`/`daiiin`: `170` real -> `86` in `v8.1`)
              - Bug 1D: 4-page bifolio wave bypass in `v8.1` (`fast_bi` zero wave modulation + `tk[0]`-only `ch/sh` check +
                unrenormalized `None` vs template mass, collapsing Seed-0 `Bifolio Z` to `-1.18, p=0.1204`)
  [AUDIT 2] Hidden Parameter Accounting & True Complexity Frontier ("65-355 Symbols" vs "~10,000 Weights" Audit):
              - 2.1: Exact single-stratum free probability parameter count across `C11c`, `Memo-TopK`, `v8.0 C12`,
                `v8.1 C12v2`, and `C12v3-Clean`
              - 2.2: Hierarchical complexity & context-pruning sweep (`1st-Order Table`, `2-Way Pairwise`,
                `Pruned Habitual Multi-Part min_ctx>=20`, `Full C12v3-Clean`) testing whether 65-75 independent parts
                alone suffice without multi-part stem-suffix coupling
  [AUDIT 3] Multi-Seed & Multi-Regime Stress-Test of Repaired `C12v3-Clean (K=200, B=75, T=80)`:
              - 3.1: 3-Seed Quire-Disjoint `GKF(5)` vs 3-Seed Within-Quire `5x2` CV + 3-Seed `Strict 7-Frame Bifolio Z`
              - 3.2: Single-Scribe (`Scribe 1 Currier-A`, `Scribe 2 Balneo-B`, `Scribe 3 Recipe-B`) unpooled audit
  [AUDIT 4] Alphabet-Coverage Triviality Proof & Symmetric Natural-Language (`Pliny Latin` / `Dante Italian`) Control:
              - 4.1: Proof that `B=65` `P + M* + S` trivially covers `99.61%` of Pliny Latin and `99.91%` of Dante Italian
                because `CORE_ATOMS` contains single ASCII letters (exposing `v8.0 [PART 1]` raw coverage overclaim),
                contrasted against short core-chain concentration (`|M*| <= 2`)
              - 4.2: Symmetric `204`-folio / `31,893`-token `GKF(5)` generative test fitting an Italian-native
                `K=200, B=75, T=80` part+template model directly to Dante's *Divina Commedia* vs Voynich
  [AUDIT 5] Prior-Literature Low-Memory Generator Showdown (`Rugg 2004`-style Fixed 3-Slot Cardan Table &
            `Timm & Schinner 2020` Official Self-Citation Output `generated_text.txt`)

Single reproducible audit script -> `logs/run_v8_1_carbon_audit.log`
"""

from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

import numpy as np
import scipy
from scipy.stats import binomtest
import sklearn
from sklearn.model_selection import GroupKFold, KFold

from analyze_core_mi_anatomy import get_core
from analyze_v5_6_leakfree_c8_and_audit import eval_logreg_from_splits, group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_0_residual_cluster_and_topic_gate as v70
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_1_residual_templates as v81
import audit_v7_3_carbon_review as aud73
from benchmark_route_b_v2 import compute_heaps_beta, decompose_pcs
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"

THREE_SEEDS_GKF = v80.THREE_SEEDS
THREE_SEEDS_KF5 = [
    (SEED + 900, SEED + 4000, 420),
    (SEED + 1400, SEED + 4200, 420),
    (SEED + 1900, SEED + 4400, 420),
]

IT_PREFS = ("ri", "in", "di", "co", "sp", "sc", "")
IT_SUFS = (
    "mente", "zione", "ando", "endo", "ere", "ire", "are", "ato", "ito", "uto",
    "ava", "eva", "ono", "ano", "ino", "one", "ore", "ura", "ta", "to", "te", "ti",
    "re", "ri", "ra", "ro", "le", "li", "la", "lo", "ne", "ni", "na", "no", "se", "si",
    "a", "e", "i", "o", "u", "r", "l", "n", "",
)
IT_ATOMS = (
    "ch", "gh", "gn", "gl", "sc", "qu", "tr", "pr", "st", "sp", "cr", "fr", "br", "dr", "gr",
    "ll", "ss", "tt", "nn", "mm", "rr", "pp", "cc", "zz", "ff", "vv",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
)


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# =============================================================================
# EXACT PARAMETER ACCOUNTING UTILITIES (AUDIT 2)
# =============================================================================
def count_c11_exact_params(sg: dict) -> tuple[int, int, int, int]:
    """Returns `(slot_lex_params, bi_core_params, lm4_params, valid_c3_count)`."""
    slot_p = sum(max(0, len(t["words"]) - 1) for t in sg.get("slot_tables", {}).values())
    bi_p = sum(1 + max(0, len(ks) - 1) for bm in sg.get("fast_lex_bigrams", {}).values() for _, (pt, ks, cs) in bm.items())
    core_p = sum(len(rm) for rm in sg.get("core_trans_ratio", {}).values())
    lm4_p = 0
    seen_ids = set()
    for k, v in sg.items():
        if k.startswith("lm4_") and isinstance(v, dict) and id(v) not in seen_ids:
            seen_ids.add(id(v))
            for lk in ("ft4", "ft3", "ft2"):
                d = v.get(lk, {})
                for dist in d.values():
                    if isinstance(dist, tuple) and len(dist) == 2:
                        lm4_p += max(0, len(dist[0]) - 1)
    vc3 = len(sg["lm4_general"]["valid_c3"]) if "lm4_general" in sg else 0
    return slot_p, bi_p + core_p, lm4_p, vc3


def count_c12_exact_params(sg: dict) -> tuple[int, int, int, int]:
    """Returns `(lex_bi_params, pairwise_1to2way_params, higher_3to4way_params, valid_c3_count)`."""
    lex_p = 0
    for tbl in sg.get("lex_tables", {}).values():
        lex_p += max(0, len(tbl["words"]) - 1)
    fb_key = "fast_bi_w" if "fast_bi_w" in sg else "fast_bi"
    for bm in sg.get(fb_key, {}).values():
        for tup in bm.values():
            lex_p += 1 + max(0, len(tup[1]) - 1)

    pw_keys = ("m1_trans_ratio", "pe_p_ratio", "pe_s_ratio", "pe_m0_ratio", "d_slot_pe_p", "d_slot_p", "d_m3_slot", "d_m2", "d_m1", "d_s_pm", "d_s_sm", "d_s_sp", "d_s_slot", "g_p", "g_m", "g_s")
    hi_keys = ("d_m3", "d_s_spml", "d_s_spm", "d_s_pml", "d_tmpl_sp", "d_tmpl_p", "d_s_tmpl_sp", "d_s_tmpl_p")

    def _cnt_key(k):
        v = sg.get(k)
        if v is None:
            return 0
        if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], tuple):
            return max(0, len(v[0]) - 1)
        if isinstance(v, dict):
            acc = 0
            for v2 in v.values():
                if isinstance(v2, tuple) and len(v2) == 2 and isinstance(v2[0], tuple):
                    acc += max(0, len(v2[0]) - 1)
                elif isinstance(v2, dict):
                    acc += len(v2)
            return acc
        return 0

    pw_p = sum(_cnt_key(k) for k in pw_keys)
    hi_p = sum(_cnt_key(k) for k in hi_keys)
    vc3 = len(sg.get("valid_c3", ()))
    return lex_p, pw_p, hi_p, vc3


# =============================================================================
# BUG-REPAIRED, 100% DETERMINISTIC, BUDGET-PURE `C12v3-Clean` (AUDITS 1-3)
# =============================================================================
def _has_collision_v3(stem: str, s: str) -> bool:
    """Fixes Bug 1C: blocks `a+a` (`aaiin`) and `i+ai` (`aiain`), while preserving genuine `ai+iin -> aiiin` (`iii`)."""
    if stem and s:
        if stem.endswith("a") and s.startswith("a"):
            return True
        if stem.endswith("i") and s.startswith("ai"):
            return True
    return False


def _det_norm_counter(cnt: Counter, top_cap: int = 0) -> tuple[tuple, tuple]:
    """Deterministic sorted normalization (eliminating any tie-order or hash-seed dependence)."""
    if not cnt:
        return (), ()
    items = sorted(cnt.items(), key=lambda kv: (-kv[1], str(kv[0])))
    if top_cap > 0:
        items = items[:top_cap]
    tot = float(sum(v for _, v in items))
    return tuple(k for k, _ in items), tuple(v / tot for _, v in items)


def build_c12v3_clean_params(
    train_lines: list[dict],
    k_lex: int = 200,
    b_parts: int = 75,
    n_templates: int = 80,
    complexity_mode: str = "full",  # "strict_1st", "pairwise_2way", "pruned_habit", "full"
    decomp_fn=None,
) -> dict:
    """
    Repaired `C12v3-Clean` parameter builder:
      - Fixes Bug 1A: 100% sorted deterministic tie-breaking and set iteration (`PYTHONHASHSEED`-invariant).
      - Fixes Bug 1B: ZERO full-lexicon `valid_c3` table (`0` trigrams from `wc_all`); echo swaps validated
        strictly via budget-internal `(P, M0)` and `(M_last, S)` links.
      - Fixes Bug 1C: `_has_collision_v3` preserves `iii` (`aiiin`, `daiiin`) while blocking `aai` / `aia`.
      - Fixes Bug 1D: Wave-modulated `fast_bi_w` + full-template `ch/sh` detection + invariant `None` vs template mass.
    """
    dfn = decomp_fn or v80.decompose_chain
    nP, nM, nS = v81.BUDGETS_V81[b_parts]
    all_words = [w for ln in train_lines for w in ln["words"]]
    wc_all = Counter(all_words)

    top_lex_sorted = sorted(wc_all.items(), key=lambda kv: (-kv[1], kv[0]))[:k_lex] if k_lex > 0 else []
    lex_set = {w for w, _ in top_lex_sorted}

    p_cnt, m_cnt, s_cnt, comp_cnt = Counter(), Counter(), Counter(), Counter()
    for w, cnt in sorted(wc_all.items()):
        p, ms, s = dfn(w)
        p_cnt[p] += cnt
        for a in ms:
            m_cnt[a] += cnt
        s_cnt[s] += cnt
        if len(ms) >= 2:
            comp_cnt[ms] += cnt

    allow_P = {k for k, _ in sorted(p_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:nP]} | {""}
    allow_M = {k for k, _ in sorted(m_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:nM]}
    allow_S = {k for k, _ in sorted(s_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:nS]} | {""}
    allow_S_sorted = tuple(sorted(allow_S))

    eff_templates = n_templates if complexity_mode in ("full", "pruned_habit") else 0
    allow_T = set()
    if eff_templates > 0:
        for ms, _ in sorted(comp_cnt.items(), key=lambda kv: (-kv[1], kv[0])):
            if all(a in allow_M for a in ms):
                allow_T.add(ms)
                if len(allow_T) >= eff_templates:
                    break

    use_part_bi = complexity_mode != "strict_1st"

    slot_lex_cnt = defaultdict(Counter)
    slot_tot_cnt = Counter()
    slot_pe_p_cnt = defaultdict(Counter)
    slot_p_cnt = defaultdict(Counter)

    tmpl_slot_p_cnt = defaultdict(Counter)
    tmpl_p_cnt = defaultdict(Counter)
    s_tmpl_sp_cnt = defaultdict(Counter)
    s_tmpl_p_cnt = defaultdict(Counter)

    m3_slot_cnt = defaultdict(Counter)
    m3_cnt = defaultdict(Counter)
    m2_cnt = defaultdict(Counter)
    m1_cnt = defaultdict(Counter)

    s_spml_cnt = defaultdict(Counter)
    s_spm_cnt = defaultdict(Counter)
    s_pml_cnt = defaultdict(Counter)
    s_pm_cnt = defaultdict(Counter)
    s_sm_cnt = defaultdict(Counter)
    s_sp_cnt = defaultdict(Counter)
    s_slot_cnt = defaultdict(Counter)

    m1_trans = defaultdict(Counter)
    m1_marg = Counter()
    pe_next_p = defaultdict(Counter)
    p_marg_bi = Counter()
    pe_next_s = defaultdict(Counter)
    s_marg_bi = Counter()
    pe_next_m0 = defaultdict(Counter)

    bi_cnt = defaultdict(lambda: defaultdict(Counter))
    bi_prev_tot = defaultdict(Counter)

    n_l = len(train_lines)
    is_para_last = [i == n_l - 1 or train_lines[i + 1]["para_id"] != train_lines[i]["para_id"] for i in range(n_l)]

    for idx_l, ln in enumerate(train_lines):
        ws = ln["words"]
        L = len(ws)
        if not L:
            continue
        aft_s = ln.get("after_fig_idx", set())
        bef_s = ln.get("before_fig_idx", set())
        is_p1 = ln.get("is_para_start", False)
        last_line = is_para_last[idx_l]

        prev_m0 = None
        for j, w in enumerate(ws):
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_s:
                slot = "after_fig"
            elif j in bef_s:
                slot = "before_fig"
            elif j == L - 1:
                slot = "pend_last" if last_line else ("reg_end_y" if ws[j - 1].endswith("y") else "reg_end_ny")
            else:
                slot = "mid_y" if ws[j - 1].endswith("y") else "mid_ny"

            prev_w = ws[j - 1] if (j > 0 and j not in aft_s) else None
            pe_cat = v81._fine_prev_end(prev_w) if use_part_bi else v80._prev_end_cat(prev_w)
            slot_tot_cnt[slot] += 1

            if w in lex_set:
                slot_lex_cnt[slot][w] += 1
                if j > 0 and j not in aft_s and ws[j - 1] in lex_set:
                    bpos = "after_start" if j == 1 else ("end" if j == L - 1 else "mid")
                    bi_cnt[bpos][ws[j - 1]][w] += 1
            if j > 0 and j not in aft_s and ws[j - 1] in lex_set:
                bpos = "after_start" if j == 1 else ("end" if j == L - 1 else "mid")
                bi_prev_tot[bpos][ws[j - 1]] += 1

            p, ms, s = dfn(w)
            m0 = ms[0] if ms else ""

            if use_part_bi and prev_w is not None:
                pe_next_p[pe_cat][p] += 1
                p_marg_bi[p] += 1
                pe_next_s[pe_cat][s] += 1
                s_marg_bi[s] += 1
                if m0 in allow_M:
                    pe_next_m0[pe_cat][m0] += 1

            if p in allow_P and s in allow_S and all(a in allow_M for a in ms):
                if k_lex == 0 or w not in lex_set:
                    slot_pe_p_cnt[(slot, pe_cat)][p] += 1
                    slot_p_cnt[slot][p] += 1
                    if eff_templates > 0 and ms in allow_T:
                        tmpl_slot_p_cnt[(slot, p)][ms] += 1
                        tmpl_p_cnt[p][ms] += 1
                        s_tmpl_sp_cnt[(slot, p, ms)][s] += 1
                        s_tmpl_p_cnt[(p, ms)][s] += 1
                    else:
                        if eff_templates > 0:
                            tmpl_slot_p_cnt[(slot, p)][None] += 1
                            tmpl_p_cnt[p][None] += 1
                        seq = list(ms) + ["<E>"]
                        prev2, prev1 = "^0", "^"
                        for idx_a, a in enumerate(seq):
                            if idx_a == 0:
                                m3_slot_cnt[(slot, p)][a] += 1
                            if slot == "before_fig" and idx_a == 1:
                                m3_slot_cnt[("before_fig_2", prev1)][a] += 1
                            m3_cnt[(p, prev2, prev1)][a] += 1
                            m2_cnt[(prev2, prev1)][a] += 1
                            m1_cnt[prev1][a] += 1
                            prev2, prev1 = prev1, a
                        last2 = ms[-2] if len(ms) >= 2 else "^"
                        last1 = ms[-1] if len(ms) >= 1 else "^"
                        s_spml_cnt[(slot, p, last2, last1)][s] += 1
                        s_spm_cnt[(slot, p, last1)][s] += 1
                        s_pml_cnt[(p, last2, last1)][s] += 1
                        s_pm_cnt[(p, last1)][s] += 1
                        s_sm_cnt[(slot, last1)][s] += 1
                        s_sp_cnt[(slot, p)][s] += 1
                        s_slot_cnt[slot][s] += 1

            if m0 in allow_M:
                m1_marg[m0] += 1
                if j > 0 and j not in aft_s and prev_m0 in allow_M:
                    m1_trans[prev_m0][m0] += 1
                prev_m0 = m0
            else:
                prev_m0 = None

    lex_tables = {}
    p_use_lex = {}
    for slot, tot in slot_tot_cnt.items():
        lc = slot_lex_cnt[slot]
        l_tot = sum(lc.values())
        p_use_lex[slot] = l_tot / tot if tot > 0 else 0.0
        if l_tot > 0:
            ws_l = sorted(lc.keys())
            ps_l = np.array([lc[w] / l_tot for w in ws_l], dtype=np.float64)
            decomps = [dfn(w) for w in ws_l]
            lex_tables[slot] = {
                "words": ws_l,
                "probs": ps_l,
                "m0s": [d[1][0] if d[1] else "" for d in decomps],
                "p_parts": [d[0] for d in decomps],
                "s_parts": [d[2] for d in decomps],
                "pf_tags": [v72._pref_tag(w) for w in ws_l],
                "sf_tags": [v72._suf_tag(w) for w in ws_l],
                "bn_tags": [v72._bench_tag(w) for w in ws_l],
            }

    fast_bi_w = {}
    if k_lex > 0:
        for bpos, pmap in bi_cnt.items():
            nb = {}
            for pw, nxt_c in sorted(pmap.items()):
                tot_prev = bi_prev_tot[bpos][pw]
                min_tp = 5 if use_part_bi else 8
                min_c = 2 if use_part_bi else 3
                if tot_prev < min_tp:
                    continue
                kept = sorted(
                    [(w2, c) for w2, c in nxt_c.items() if c >= min_c and (not use_part_bi or w2 != pw)],
                    key=lambda kv: (-kv[1], kv[0]),
                )
                if not kept:
                    continue
                s_c = float(sum(c for _, c in kept))
                pt = min(0.45, 0.65 * (s_c / tot_prev)) if use_part_bi else min(0.38, 0.58 * (s_c / tot_prev))
                ks = tuple(w2 for w2, _ in kept)
                ps = tuple(c / s_c for _, c in kept)
                pfs = tuple(v72._pref_tag(w2) for w2 in ks)
                sfs = tuple(v72._suf_tag(w2) for w2 in ks)
                bns = tuple(v72._bench_tag(w2) for w2 in ks)
                nb[pw] = (pt, ks, ps, pfs, sfs, bns)
            fast_bi_w[bpos] = nb

    def _build_ratio_map(trans_cnt, marg_cnt, n_cats, min_tot=10, cap=3.0):
        mtot = float(sum(marg_cnt.values())) or 1.0
        out_r = {}
        for k1, nxt_c in sorted(trans_cnt.items()):
            tp = float(sum(nxt_c.values()))
            if tp < min_tot:
                continue
            rm = {}
            for k2, cnt in sorted(nxt_c.items()):
                p_cond = (cnt + 0.5) / (tp + 0.5 * n_cats)
                p_base = marg_cnt[k2] / mtot
                if p_base > 0:
                    rm[k2] = min(cap, max(1.0 / cap, p_cond / p_base))
            out_r[k1] = rm
        return out_r

    m1_trans_ratio = _build_ratio_map(m1_trans, m1_marg, max(1, len(allow_M)), min_tot=10, cap=3.5)
    pe_p_ratio = _build_ratio_map(pe_next_p, p_marg_bi, max(1, len(allow_P)), min_tot=12, cap=2.5) if use_part_bi else {}
    pe_s_ratio = _build_ratio_map(pe_next_s, s_marg_bi, max(1, len(allow_S)), min_tot=12, cap=2.5) if use_part_bi else {}
    pe_m0_ratio = _build_ratio_map(pe_next_m0, m1_marg, max(1, len(allow_M)), min_tot=12, cap=2.5) if use_part_bi else {}

    # Complexity-mode table pruning
    is_pruned = complexity_mode == "pruned_habit"
    min_hi = 20 if is_pruned else 3
    top_cap = 6 if is_pruned else 0

    d_m3_slot = {k: _det_norm_counter(v, top_cap) for k, v in m3_slot_cnt.items() if sum(v.values()) >= (15 if is_pruned else 4)}
    d_m1 = {k: _det_norm_counter(v, top_cap) for k, v in m1_cnt.items()}
    d_s_sm = {k: _det_norm_counter(v, top_cap) for k, v in s_sm_cnt.items() if sum(v.values()) >= (12 if is_pruned else 3)}
    d_s_slot = {k: _det_norm_counter(v, top_cap) for k, v in s_slot_cnt.items()}
    d_slot_p = {k: _det_norm_counter(v) for k, v in slot_p_cnt.items()}

    if complexity_mode == "strict_1st":
        d_slot_pe_p, d_m2, d_s_pm, d_s_sp = {}, {}, {}, {}
        d_m3, d_s_spml, d_s_spm, d_s_pml = {}, {}, {}, {}
        d_tmpl_sp, d_tmpl_p, d_s_tmpl_sp, d_s_tmpl_p = {}, {}, {}, {}
    elif complexity_mode == "pairwise_2way":
        d_slot_pe_p = {k: _det_norm_counter(v) for k, v in slot_pe_p_cnt.items() if sum(v.values()) >= 12}
        d_m2 = {k: _det_norm_counter(v) for k, v in m2_cnt.items() if sum(v.values()) >= 2}
        d_s_pm = {k: _det_norm_counter(v) for k, v in s_pm_cnt.items() if sum(v.values()) >= 2}
        d_s_sp = {k: _det_norm_counter(v) for k, v in s_sp_cnt.items() if sum(v.values()) >= 3}
        d_m3, d_s_spml, d_s_spm, d_s_pml = {}, {}, {}, {}
        d_tmpl_sp, d_tmpl_p, d_s_tmpl_sp, d_s_tmpl_p = {}, {}, {}, {}
    else:
        d_slot_pe_p = {k: _det_norm_counter(v) for k, v in slot_pe_p_cnt.items() if sum(v.values()) >= (20 if is_pruned else 12)}
        d_m2 = {k: _det_norm_counter(v, top_cap) for k, v in m2_cnt.items() if sum(v.values()) >= (12 if is_pruned else 2)}
        d_s_pm = {k: _det_norm_counter(v, top_cap) for k, v in s_pm_cnt.items() if sum(v.values()) >= (12 if is_pruned else 2)}
        d_s_sp = {k: _det_norm_counter(v, top_cap) for k, v in s_sp_cnt.items() if sum(v.values()) >= (15 if is_pruned else 3)}
        d_m3 = {k: _det_norm_counter(v, top_cap) for k, v in m3_cnt.items() if sum(v.values()) >= min_hi}
        d_s_spml = {} if is_pruned else {k: _det_norm_counter(v) for k, v in s_spml_cnt.items() if sum(v.values()) >= 4}
        d_s_spm = {k: _det_norm_counter(v, top_cap) for k, v in s_spm_cnt.items() if sum(v.values()) >= (min_hi if is_pruned else 4)}
        d_s_pml = {k: _det_norm_counter(v, top_cap) for k, v in s_pml_cnt.items() if sum(v.values()) >= min_hi}
        d_tmpl_sp = {k: _det_norm_counter(v, top_cap + 4 if is_pruned else 0) for k, v in tmpl_slot_p_cnt.items() if sum(v.values()) >= (min_hi if is_pruned else 4)}
        d_tmpl_p = {k: _det_norm_counter(v, top_cap + 6 if is_pruned else 0) for k, v in tmpl_p_cnt.items() if sum(v.values()) >= (min_hi if is_pruned else 3)}
        d_s_tmpl_sp = {} if is_pruned else {k: _det_norm_counter(v) for k, v in s_tmpl_sp_cnt.items() if sum(v.values()) >= 3}
        d_s_tmpl_p = {k: _det_norm_counter(v, top_cap) for k, v in s_tmpl_p_cnt.items() if sum(v.values()) >= (10 if is_pruned else 2)}

    # Purely budget-internal onset & suffix compatibility (ZERO external `valid_c3` trigrams!)
    valid_pm0 = set()
    for (sl, p), (ks, ps) in d_m3_slot.items():
        if sl != "before_fig_2":
            for a, pr in zip(ks, ps):
                if pr >= 0.015 and a != "<E>":
                    valid_pm0.add((p, a))
    for (p, p2, p1), (ks, ps) in d_m3.items():
        if p2 == "^0" and p1 == "^":
            for a, pr in zip(ks, ps):
                if pr >= 0.015 and a != "<E>":
                    valid_pm0.add((p, a))
    valid_ms = set()
    src_ms = d_s_pm.items() if d_s_pm else d_s_sm.items()
    for (_, l1), (ks, ps) in src_ms:
        for s_k, pr in zip(ks, ps):
            if pr >= 0.01:
                valid_ms.add((l1, s_k))

    return {
        "k_lex": k_lex,
        "b_parts": b_parts,
        "n_templates": eff_templates,
        "complexity_mode": complexity_mode,
        "use_part_bi": use_part_bi,
        "decomp_fn": dfn,
        "valid_c3": set(),
        "allow_P": allow_P,
        "allow_M": allow_M,
        "allow_S": allow_S,
        "allow_S_sorted": allow_S_sorted,
        "allow_T": allow_T,
        "valid_pm0": valid_pm0,
        "valid_ms": valid_ms,
        "lex_tables": lex_tables,
        "p_use_lex": p_use_lex,
        "fast_bi_w": fast_bi_w,
        "m1_trans_ratio": m1_trans_ratio,
        "pe_p_ratio": pe_p_ratio,
        "pe_s_ratio": pe_s_ratio,
        "pe_m0_ratio": pe_m0_ratio,
        "d_tmpl_sp": d_tmpl_sp,
        "d_tmpl_p": d_tmpl_p,
        "d_s_tmpl_sp": d_s_tmpl_sp,
        "d_s_tmpl_p": d_s_tmpl_p,
        "d_slot_pe_p": d_slot_pe_p,
        "d_slot_p": d_slot_p,
        "d_m3_slot": d_m3_slot,
        "d_m3": d_m3,
        "d_m2": d_m2,
        "d_m1": d_m1,
        "d_s_spml": d_s_spml,
        "d_s_spm": d_s_spm,
        "d_s_pml": d_s_pml,
        "d_s_pm": d_s_pm,
        "d_s_sm": d_s_sm,
        "d_s_sp": d_s_sp,
        "d_s_slot": d_s_slot,
        "g_p": _det_norm_counter(Counter({k: v for k, v in p_cnt.items() if k in allow_P})),
        "g_m": _det_norm_counter(Counter({k: v for k, v in m_cnt.items() if k in allow_M})),
        "g_s": _det_norm_counter(Counter({k: v for k, v in s_cnt.items() if k in allow_S})),
        "wave_params": v72._estimate_train_wave_params(train_lines),
        "top_m0s": [k for k, _ in sorted(m1_marg.items(), key=lambda kv: (-kv[1], kv[0]))[:12]],
    }


def _part_echo_v3_clean(bw: str, sg: dict, slot: str, rng) -> str | None:
    dfn = sg["decomp_fn"]
    p, ms, s = dfn(bw)
    cands = []
    m0 = ms[0] if ms else ""
    mlast = ms[-1] if ms else "^"
    if slot != "after_fig":
        for np_ in ("", "o", "d", "y", "l", "s"):
            if np_ != p and np_ in sg["allow_P"] and abs(len(np_) - len(p)) <= 1:
                if not m0 or (np_, m0) in sg["valid_pm0"]:
                    stem = np_ + "".join(ms)
                    if not _has_collision_v3(stem, s):
                        w2 = stem + s
                        if w2 and w2 != bw and v70.is_lev1_cached(bw, w2):
                            cands.append(w2)
    swaps = (
        ("k", "t"), ("t", "k"), ("ch", "sh"), ("sh", "ch"),
        ("l", "r"), ("r", "l"), ("o", "a"), ("a", "o"), ("d", "s"), ("s", "d"),
    )
    if ms:
        for a, b in swaps:
            if ms[0] == a and b in sg["allow_M"]:
                if (p, b) in sg["valid_pm0"]:
                    new_ms = (b,) + ms[1:]
                    stem = p + "".join(new_ms)
                    if (new_ms[-1], s) in sg["valid_ms"] and not _has_collision_v3(stem, s):
                        w2 = stem + s
                        if w2 and w2 != bw and v70.is_lev1_cached(bw, w2):
                            cands.append(w2)
    allow_m_end = slot in ("pend_last", "reg_end_y", "reg_end_ny")
    stem0 = p + "".join(ms)
    for ns_ in sg["allow_S_sorted"]:
        if ns_ != s and abs(len(ns_) - len(s)) <= 1:
            if not allow_m_end and ns_.endswith("m"):
                continue
            if (mlast, ns_) in sg["valid_ms"] and not _has_collision_v3(stem0, ns_):
                w2 = stem0 + ns_
                if w2 and w2 != bw and v70.is_lev1_cached(bw, w2):
                    cands.append(w2)
    if not cands:
        return None
    w_pick = cands[int(rng.integers(0, len(cands)))]
    if slot == "after_fig" and w_pick[0] in "tkpf":
        return None
    return w_pick


def gen_c12v3_clean_folio(sg: dict, folio_lines: list[dict], seed: int, wave_mults: dict, apply_voynich_gal: bool = True) -> list[dict]:
    rng = np.random.default_rng(seed)
    dfn = sg["decomp_fn"]
    loc_m = {}
    para_rec = []
    W_REC = 10
    fol_a = 0.28
    loc_a = 0.48
    decay = 0.90
    core_mix = 0.58
    p_echo = 0.048
    rep_brake = 0.35

    tc = sg["top_m0s"]
    fav_m = set(rng.choice(tc, size=min(4, len(tc)), replace=False).tolist()) if tc else set()

    lex_base_probs = {}
    for sname, tbl in sg["lex_tables"].items():
        bp = tbl["probs"].copy()
        for i in range(len(bp)):
            m = wave_mults.get(tbl["pf_tags"][i], 1.0) * wave_mults.get(tbl["sf_tags"][i], 1.0)
            bt = tbl["bn_tags"][i]
            if bt is not None:
                m *= wave_mults.get(bt, 1.0)
            if tbl["m0s"][i] in fav_m:
                m *= (1.0 + fol_a)
            bp[i] *= m
        sb = float(bp.sum())
        if sb > 1e-12:
            bp /= sb
        lex_base_probs[sname] = bp

    use_tmpl = sg["n_templates"] > 0
    use_part_bi = sg["use_part_bi"]

    def assemble_word(slot: str, prev_m0: str | None, pe_cat: str) -> tuple[str, str]:
        ks_p, ps_p_t = sg["d_slot_pe_p"].get((slot, pe_cat)) or sg["d_slot_p"].get(slot) or sg["g_p"]
        pe_pr = sg["pe_p_ratio"].get(pe_cat) if (use_part_bi and (slot, pe_cat) not in sg["d_slot_pe_p"]) else None
        ps_p = []
        for i, pk in enumerate(ks_p):
            m = wave_mults.get(
                "pf:qo" if pk == "qo" else ("pf:o" if pk == "o" else ("pf:cor" if pk in ("d", "s", "l", "r", "y") else "pf:bare")),
                1.0,
            )
            if pe_pr and pk in pe_pr:
                m *= (0.5 + 0.5 * pe_pr[pk])
            ps_p.append(ps_p_t[i] * m)
        p = v80._sample_arr(ks_p, ps_p, rng)

        rmap = sg["m1_trans_ratio"].get(prev_m0) if prev_m0 else None
        pe_mr = sg["pe_m0_ratio"].get(pe_cat) if use_part_bi else None

        chosen_tmpl = None
        if use_tmpl:
            tdist = sg["d_tmpl_sp"].get((slot, p)) or sg["d_tmpl_p"].get(p)
            if tdist is not None:
                ks_t, ps_t_raw = tdist
                none_idx = None
                ps_t = list(ps_t_raw)
                t_before = 0.0
                t_after = 0.0
                for i, tk in enumerate(ks_t):
                    if tk is None:
                        none_idx = i
                        continue
                    t_before += ps_t_raw[i]
                    ak = tk[0]
                    m = 1.0
                    if ak in fav_m:
                        m *= (1.0 + fol_a)
                    if ak in loc_m:
                        m *= (1.0 + loc_a * loc_m[ak])
                    if rmap and ak in rmap:
                        m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                    if pe_mr and ak in pe_mr:
                        m *= (0.65 + 0.35 * pe_mr[ak])
                    if any("ch" in x for x in tk):
                        m *= wave_mults.get("bn:ch", 1.0)
                    elif any("sh" in x for x in tk):
                        m *= wave_mults.get("bn:sh", 1.0)
                    if p == "o" and ak in ("k", "t"):
                        m *= wave_mults.get("pf:okot", 1.0)
                    elif p == "" and ak in ("ch", "sh"):
                        m *= wave_mults.get("pf:chsh", 1.0)
                    ps_t[i] *= m
                    t_after += ps_t[i]
                if none_idx is not None and t_after > 1e-12 and t_before > 1e-12:
                    sc = t_before / t_after
                    for i, tk in enumerate(ks_t):
                        if tk is not None:
                            ps_t[i] *= sc
                chosen_tmpl = v80._sample_arr(ks_t, ps_t, rng)

        if chosen_tmpl is not None:
            ms = list(chosen_tmpl)
            used_slot_s = True
            dist_s = sg["d_s_tmpl_sp"].get((slot, p, chosen_tmpl))
            if dist_s is None:
                used_slot_s = False
                dist_s = sg["d_s_tmpl_p"].get((p, chosen_tmpl))
        else:
            ms = []
            prev2, prev1 = "^0", "^"
            max_steps = 3 if slot == "before_fig" else 5
            for step in range(max_steps):
                if step == 0:
                    dist = sg["d_m3_slot"].get((slot, p)) or sg["d_m3"].get((p, prev2, prev1)) or sg["d_m2"].get((prev2, prev1)) or sg["g_m"]
                elif step == 1 and slot == "before_fig" and ("before_fig_2", prev1) in sg["d_m3_slot"]:
                    dist = sg["d_m3_slot"][("before_fig_2", prev1)]
                else:
                    dist = sg["d_m3"].get((p, prev2, prev1)) or sg["d_m2"].get((prev2, prev1)) or sg["d_m1"].get(prev1)
                    if dist is None:
                        break
                ks_a, ps_a_t = dist
                if step == 0:
                    ps_a = list(ps_a_t)
                    for i, ak in enumerate(ks_a):
                        if ak == "<E>":
                            continue
                        m = 1.0
                        if ak in fav_m:
                            m *= (1.0 + fol_a)
                        if ak in loc_m:
                            m *= (1.0 + loc_a * loc_m[ak])
                        if rmap and ak in rmap:
                            m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                        if pe_mr and ak in pe_mr:
                            m *= (0.65 + 0.35 * pe_mr[ak])
                        if "ch" in ak:
                            m *= wave_mults.get("bn:ch", 1.0)
                        elif "sh" in ak:
                            m *= wave_mults.get("bn:sh", 1.0)
                        if p == "o" and ak in ("k", "t"):
                            m *= wave_mults.get("pf:okot", 1.0)
                        elif p == "" and ak in ("ch", "sh"):
                            m *= wave_mults.get("pf:chsh", 1.0)
                        ps_a[i] *= m
                    a = v80._sample_arr(ks_a, ps_a, rng)
                else:
                    a = v80._sample_norm(ks_a, ps_a_t, rng)
                if a == "<E>":
                    break
                ms.append(a)
                prev2, prev1 = prev1, a
                if len(p) + sum(len(x) for x in ms) >= 8:
                    break
            dist_s = None
            used_slot_s = True

        if dist_s is None:
            last2 = ms[-2] if len(ms) >= 2 else "^"
            last1 = ms[-1] if len(ms) >= 1 else "^"
            used_slot_s = True
            dist_s = sg["d_s_spml"].get((slot, p, last2, last1)) or sg["d_s_spm"].get((slot, p, last1))
            if dist_s is None:
                used_slot_s = False
                dist_s = (
                    sg["d_s_pml"].get((p, last2, last1))
                    or sg["d_s_pm"].get((p, last1))
                    or sg["d_s_sm"].get((slot, last1))
                    or sg["d_s_sp"].get((slot, p))
                    or sg["d_s_slot"].get(slot)
                    or sg["g_s"]
                )

        ks_s, ps_s_t = dist_s
        ps_s = list(ps_s_t)
        is_end_slot = slot in ("pend_last", "reg_end_y", "reg_end_ny")
        pe_sr = sg["pe_s_ratio"].get(pe_cat) if use_part_bi else None
        stem = p + "".join(ms)
        for i, sk in enumerate(ks_s):
            stag = v72._suf_tag("x" + sk) if sk else "sf:0"
            m_w = wave_mults.get(stag, 1.0)
            if pe_sr and sk in pe_sr:
                m_w *= (0.70 + 0.30 * pe_sr[sk])
            if apply_voynich_gal and not used_slot_s and sk.endswith("m"):
                m_w *= (2.0 if is_end_slot else 0.08)
            if apply_voynich_gal and _has_collision_v3(stem, sk):
                m_w *= 0.01
            ps_s[i] *= m_w
        s = v80._sample_arr(ks_s, ps_s, rng)

        w = stem + s
        if not w:
            w = "ol"
        if apply_voynich_gal and slot == "after_fig" and w[0] in "tkpf":
            w = "o" + w
        return w, (ms[0] if ms else "")

    n_l = len(folio_lines)
    is_para_last = [i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"] for i in range(n_l)]
    out = []
    cur_para = None
    for idx_l, ln in enumerate(folio_lines):
        pid = ln["para_id"]
        L = len(ln["words"])
        aft_set = ln.get("after_fig_idx", set())
        bef_set = ln.get("before_fig_idx", set())
        is_p1 = ln.get("is_para_start", False)
        last_line = is_para_last[idx_l]
        if pid != cur_para:
            cur_para = pid
            loc_m = {k: v * 0.20 for k, v in loc_m.items() if v > 0.08}
            para_rec = []
        ws = []
        m0_prev = None
        for j in range(L):
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_set:
                slot = "after_fig"
            elif j in bef_set:
                slot = "before_fig"
            elif j == L - 1:
                slot = "pend_last" if last_line else ("reg_end_y" if ws[-1].endswith("y") else "reg_end_ny")
            else:
                slot = "mid_y" if ws[-1].endswith("y") else "mid_ny"

            prev_w = ws[-1] if j > 0 else None
            pe_cat = (
                v81._fine_prev_end(prev_w if (j > 0 and j not in aft_set) else None)
                if use_part_bi
                else v80._prev_end_cat(prev_w if (j > 0 and j not in aft_set) else None)
            )

            if sg["k_lex"] > 0 and j > 0 and j not in aft_set:
                bpos = "after_start" if j == 1 else ("end" if j == L - 1 else "mid")
                bm = sg["fast_bi_w"].get(bpos, {})
                if prev_w in bm:
                    pt, bks, bps, bpfs, bsfs, bbns = bm[prev_w]
                    if rng.random() < pt:
                        w_ps = [
                            bps[i] * wave_mults.get(bpfs[i], 1.0) * wave_mults.get(bsfs[i], 1.0)
                            * (wave_mults.get(bbns[i], 1.0) if bbns[i] else 1.0)
                            for i in range(len(bks))
                        ]
                        w = v80._sample_arr(bks, w_ps, rng)
                        ms0 = dfn(w)[1]
                        m0 = ms0[0] if ms0 else ""
                        ws.append(w)
                        loc_m = {k: v * decay for k, v in loc_m.items() if v * decay > 0.04}
                        if m0:
                            loc_m[m0] = min(2.0, loc_m.get(m0, 0.0) + 1.0)
                        if len(w) >= 3:
                            para_rec.append(w)
                        m0_prev = m0
                        continue

            def _draw_one():
                if apply_voynich_gal and j > 0 and j not in aft_set and para_rec and rng.random() < p_echo:
                    elig = [x for x in para_rec[-W_REC:] if x != prev_w and len(x) >= 4]
                    if elig:
                        bw = elig[max(int(rng.integers(0, len(elig))), int(rng.integers(0, len(elig))))]
                        cand = _part_echo_v3_clean(bw, sg, slot, rng)
                        if cand is not None and cand != prev_w:
                            ms0 = dfn(cand)[1]
                            return cand, (ms0[0] if ms0 else "")
                if sg["k_lex"] > 0 and slot in lex_base_probs and rng.random() < sg["p_use_lex"].get(slot, 0.0):
                    tbl = sg["lex_tables"][slot]
                    probs = lex_base_probs[slot].copy()
                    rmap = sg["m1_trans_ratio"].get(m0_prev) if (m0_prev and j > 0 and j not in aft_set) else None
                    pe_pr = sg["pe_p_ratio"].get(pe_cat) if (use_part_bi and j > 0 and j not in aft_set) else None
                    pe_sr = sg["pe_s_ratio"].get(pe_cat) if (use_part_bi and j > 0 and j not in aft_set) else None
                    if loc_m or rmap or pe_pr or pe_sr:
                        for i_w, m0w in enumerate(tbl["m0s"]):
                            m_w = 1.0
                            if m0w in loc_m:
                                m_w *= (1.0 + loc_a * loc_m[m0w])
                            if rmap and m0w in rmap:
                                m_w *= ((1.0 - core_mix) + core_mix * rmap[m0w])
                            if pe_pr:
                                pp = tbl["p_parts"][i_w]
                                if pp in pe_pr:
                                    m_w *= (0.55 + 0.45 * pe_pr[pp])
                            if pe_sr:
                                sp = tbl["s_parts"][i_w]
                                if sp in pe_sr:
                                    m_w *= (0.75 + 0.25 * pe_sr[sp])
                            probs[i_w] *= m_w
                    w = v80._sample_arr(tbl["words"], probs, rng)
                    if apply_voynich_gal and slot == "after_fig" and w[0] in "tkpf":
                        w = "o" + w
                    ms0 = dfn(w)[1]
                    return w, (ms0[0] if ms0 else "")
                return assemble_word(slot, m0_prev if (j > 0 and j not in aft_set) else None, pe_cat)

            w, m0 = _draw_one()
            if j > 0 and w == ws[-1] and rng.random() > rep_brake:
                w, m0 = _draw_one()
            ws.append(w)
            loc_m = {k: v * decay for k, v in loc_m.items() if v * decay > 0.04}
            if m0:
                loc_m[m0] = min(2.0, loc_m.get(m0, 0.0) + 1.0)
            if len(w) >= 3:
                para_rec.append(w)
                if len(para_rec) > W_REC * 2:
                    del para_rec[: len(para_rec) - W_REC]
            m0_prev = m0

        d = dict(ln)
        d["words"] = ws
        d["cores"] = [get_core(x) for x in ws] if apply_voynich_gal else ws
        out.append(d)
    return out


_V3_SG_CACHE: dict = {}


def fit_and_gen_c12v3(
    tr_lines: list[dict],
    te_lines: list[dict],
    folios_meta: dict,
    cfg: dict,
    seed_te: int,
    use_waves: bool = True,
    apply_voynich_gal: bool = True,
    min_lines: int = 40,
) -> tuple[list[dict], float, float]:
    if use_waves:
        rho_sheet, rho_inter = v81._cached_train_rhos(tr_lines, folios_meta)
    else:
        rho_sheet, rho_inter = 0.0, 0.0

    by_l, by_hl, by_pri = defaultdict(list), defaultdict(list), defaultdict(list)
    for ln in tr_lines:
        if ln["lang"]:
            by_l[ln["lang"]].append(ln)
        by_hl[(ln["hand"], ln["lang"])].append(ln)
        by_pri[v63._cond_key(ln, "HLI")].append(ln)

    def _build_cached(ls):
        ck = (
            cfg.get("k_lex", 200),
            cfg.get("b_parts", 75),
            cfg.get("n_templates", 80),
            cfg.get("complexity_mode", "full"),
            cfg.get("lang_tag", "V"),
            len(ls),
            tuple((ln["folio"], ln["locus_id"], ln["words"][0] if ln["words"] else "") for ln in ls),
        )
        hit = _V3_SG_CACHE.get(ck)
        if hit is None:
            b_args = {k: v for k, v in cfg.items() if k != "lang_tag"}
            hit = build_c12v3_clean_params(ls, **b_args)
            _V3_SG_CACHE[ck] = hit
        return hit

    c_all, c_l, c_hl, c_pri = {}, {}, {}, {}

    def _get_sg(ln0):
        pk = v63._cond_key(ln0, "HLI")
        hlk = (ln0["hand"], ln0["lang"])
        if len(by_pri.get(pk, ())) >= min_lines:
            if pk not in c_pri:
                c_pri[pk] = _build_cached(by_pri[pk])
            return c_pri[pk]
        if len(by_hl.get(hlk, ())) >= min_lines:
            if hlk not in c_hl:
                c_hl[hlk] = _build_cached(by_hl[hlk])
            return c_hl[hlk]
        lk = ln0["lang"]
        if lk and len(by_l.get(lk, ())) >= min_lines:
            if lk not in c_l:
                c_l[lk] = _build_cached(by_l[lk])
            return c_l[lk]
        if "ALL" not in c_all:
            c_all["ALL"] = _build_cached(tr_lines)
        return c_all["ALL"]

    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(
        by_f.keys(),
        key=lambda f: (folios_meta[f].get("quire") or "Z", folios_meta[f].get("bifolio") or f, v72._folio_sort_key(f)),
    )
    wave_rng = np.random.default_rng(seed_te * 1009 + 7919)
    z_state = {fk: float(wave_rng.normal()) for fk in v72.ALL_WAVE_KEYS}
    prev_q_st, prev_sheet = None, None
    ones_wave = {fk: 1.0 for fk in v72.ALL_WAVE_KEYS}
    gen_by_f = {}
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        sg = _get_sg(fls[0])
        if use_waves:
            wp = sg["wave_params"]
            q_st = (folios_meta[f].get("quire") or "", v63._cond_key(fls[0], "HLI"))
            sheet_id = (folios_meta[f].get("quire") or "", folios_meta[f].get("bifolio") or f, v63._cond_key(fls[0], "HLI"))
            if q_st != prev_q_st:
                z_state = {fk: float(wave_rng.normal()) for fk in v72.ALL_WAVE_KEYS}
                prev_q_st, prev_sheet = q_st, sheet_id
            elif sheet_id != prev_sheet:
                z_state = {
                    fk: rho_inter * z_state[fk] + math.sqrt(max(0.0, 1.0 - rho_inter ** 2)) * float(wave_rng.normal())
                    for fk in v72.ALL_WAVE_KEYS
                }
                prev_sheet = sheet_id
            else:
                z_state = {
                    fk: rho_sheet * z_state[fk] + math.sqrt(max(0.0, 1.0 - rho_sheet ** 2)) * float(wave_rng.normal())
                    for fk in v72.ALL_WAVE_KEYS
                }
            wave_mults = {
                fk: (math.exp(wp[fk][0] * z_state[fk] - 0.5 * wp[fk][0] ** 2) if wp[fk][0] > 1e-4 else 1.0)
                for fk in v72.ALL_WAVE_KEYS
            }
        else:
            wave_mults = ones_wave
        gen_by_f[f] = gen_c12v3_clean_folio(
            sg, fls, seed=seed_te * 1009 + idx_f, wave_mults=wave_mults, apply_voynich_gal=apply_voynich_gal
        )

    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return out, rho_sheet, rho_inter


def _worker_v3_fold(task):
    sp_i, tr_f, te_f, lines_all, folios, cfg, b_te, b_in, in_rs, use_waves, apply_gal = task
    tr_l = [ln for ln in lines_all if ln["folio"] in set(tr_f)]
    te_l = [ln for ln in lines_all if ln["folio"] in set(te_f)]
    syn_te, rs, ri = fit_and_gen_c12v3(
        tr_l, te_l, folios, cfg, seed_te=b_te + sp_i * 29, use_waves=use_waves, apply_voynich_gal=apply_gal
    )
    ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
    syn_tr = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
        s_in, _, _ = fit_and_gen_c12v3(
            itr_l, ival_l, folios, cfg, seed_te=b_in + sp_i * 97 + isp_i * 13, use_waves=use_waves, apply_voynich_gal=apply_gal
        )
        syn_tr.extend(s_in)
    return tr_f, te_f, syn_tr, syn_te, rs, ri


# =============================================================================
# ITALIAN-NATIVE DECOMPOSITION & RUGG (2004) 3-SLOT CARDAN GENERATOR (AUDITS 4-5)
# =============================================================================
def decomp_italian_native(w: str) -> tuple[str, tuple[str, ...], str]:
    p = ""
    rem = w
    for pf in IT_PREFS[:-1]:
        if len(rem) >= len(pf) + 3 and rem.startswith(pf):
            p = pf
            rem = rem[len(pf):]
            break
    s = ""
    for sf in sorted(IT_SUFS[:-1], key=len, reverse=True):
        if len(rem) >= len(sf) + 1 and rem.endswith(sf):
            s = sf
            rem = rem[:-len(sf)]
            break
    ms = []
    i = 0
    lr = len(rem)
    while i < lr:
        hit = False
        for a in IT_ATOMS:
            if rem.startswith(a, i):
                ms.append(a)
                i += len(a)
                hit = True
                break
        if not hit:
            ms.append(rem[i])
            i += 1
    return p, tuple(ms), s


def gen_rugg_3slot_cardan_fold(tr_lines: list[dict], te_lines: list[dict], seed_te: int, nP: int = 7, nC: int = 35, nS: int = 23) -> list[dict]:
    """
    Rugg (2004)-style Fixed 3-Column Cardan Syllable Table (`65` total entries: `7P + 35C + 23S`,
    independent column draws weighted by TRAIN column marginals, zero open-chain `M*`, zero waves, zero echo).
    """
    pc, cc, sc = Counter(), Counter(), Counter()
    for ln in tr_lines:
        for w in ln["words"]:
            p, c, s = decompose_pcs(w)
            pc[p] += 1
            cc[c] += 1
            sc[s] += 1
    kp, pp = _det_norm_counter(Counter(dict(pc.most_common(nP))))
    kc, p_c = _det_norm_counter(Counter(dict(cc.most_common(nC))))
    ks, ps = _det_norm_counter(Counter(dict(sc.most_common(nS))))
    rng = np.random.default_rng(seed_te)
    out = []
    for ln in te_lines:
        ws = []
        for _ in ln["words"]:
            w = v80._sample_arr(kp, pp, rng) + v80._sample_arr(kc, p_c, rng) + v80._sample_arr(ks, ps, rng)
            ws.append(w or "ol")
        d = dict(ln)
        d["words"] = ws
        d["cores"] = [get_core(x) for x in ws]
        out.append(d)
    return out


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main() -> None:
    t0 = time.time()
    print("=" * 118)
    print("INDEPENDENT THIRD-PARTY PEER REVIEW & ADVERSARIAL STRESS-TEST SUITE: PHASES v8.0-v8.1 (`Carbon` Audit)")
    print("=" * 118)
    print(f"Environment : Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Determinism : SEED = {SEED} | GKF(5) Seeds = {THREE_SEEDS_GKF} | 5x2 Seeds = {THREE_SEEDS_KF5}")
    print()

    # =========================================================================
    # [AUDIT 1] CODE INTEGRITY, 1-TO-1 PARITY, POISON-CANARY & 4 CODE BUGS
    # =========================================================================
    print("=" * 118)
    print("[AUDIT 1] CODE INTEGRITY, 1-TO-1 LOG/REPORT PARITY, POISON-CANARY PROOF & 4 CONCRETE CODE BUGS")
    print("=" * 118)

    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256, f"ZL3b-n.txt pre-hash mismatch: {sha_pre}"
    folios, folio_order, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    r_map_b = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map_b.keys())
    fol_order_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in body_lines))}
    q_groups = [r_map_b[f][0]["quire"] or "UNK" for f in b_fols]

    gkf5 = GroupKFold(n_splits=5)
    kf5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
    quire_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(gkf5.split(b_fols, groups=q_groups))
    ]
    kf5_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(kf5.split(b_fols))
    ]

    print(f"  [1.1] ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")
    print(f"        Canonical P_body         : {len(body_lines)} lines, {sum(len(x['words']) for x in body_lines)} tokens, "
          f"{len({w for x in body_lines for w in x['words']})} types across {len(b_fols)} folios")

    # [1.2] Automated 1-to-1 Log <-> Report Anchor Verification
    v80_log = Path("logs/run_v8_0_compact_part_assembly.log").read_text()
    v80_md = Path("voynich_v8_0_compact_part_assembly_report.md").read_text()
    v81_log = Path("logs/run_v8_1_residual_templates.log").read_text()
    v81_md = Path("voynich_v8_1_residual_templates_report.md").read_text()
    v80_anchors = ["98.85%", "96.95%", "71.8", "66.4", "64.1", "56.4", "-3.30", "0.0020", "0.905", "0.0153"]
    v81_anchors = ["54.16%", "77.73%", "71.8%", "60.3%", "59.8%", "58.3%", "50.7", "63.1", "56.1", "59.3", "-2.76", "-1.18"]
    ok80 = sum(1 for a in v80_anchors if a in v80_log and a in v80_md)
    ok81 = sum(1 for a in v81_anchors if a in v81_log and a in v81_md)
    assert ok80 == len(v80_anchors) and ok81 == len(v81_anchors)
    print(f"  [1.2] 1-to-1 Log <-> Markdown Parity : v8.0 {ok80}/{len(v80_anchors)} anchors OK | v8.1 {ok81}/{len(v81_anchors)} anchors OK")

    # [1.3] Active Poison-Canary Zero-Leakage Verification
    _, tr0, te0 = quire_folds[0]
    te0_sub = set(te0[:6])
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr0)]
    te_l0 = [ln for ln in body_lines if ln["folio"] in te0_sub]
    te_l0_poison = [
        {**ln, "words": ["zzzzz"] * len(ln["words"]), "cores": ["zzzzz"] * len(ln["words"]), "raw": "POISON_CANARY"}
        for ln in te_l0
    ]
    cfg_v3_main = dict(k_lex=200, b_parts=75, n_templates=80, complexity_mode="full")
    g_c, rs_c, ri_c = fit_and_gen_c12v3(tr_l0, te_l0, folios, cfg_v3_main, seed_te=SEED + 1400)
    g_p, rs_p, ri_p = fit_and_gen_c12v3(tr_l0, te_l0_poison, folios, cfg_v3_main, seed_te=SEED + 1400)
    wc_c = [w for ln in g_c for w in ln["words"]]
    wc_p = [w for ln in g_p for w in ln["words"]]
    assert wc_c == wc_p and "zzzzz" not in wc_p and rs_c == rs_p and ri_c == ri_p
    print(f"  [1.3] Active Poison-Canary `C12v3-Clean(K=200,B=75,T=80)`: {len(wc_c)}/{len(wc_c)} tokens 100.000% bit-identical (ZERO leakage)")

    # [1.4] Live Subprocess Demonstration of Defect 1A (PYTHONHASHSEED Nondeterminism in v8.0 vs Fixed C12v3-Clean)
    py_probe = (
        "import hashlib, analyze_v8_0_compact_part_assembly as v80, analyze_v7_2_folio_frame_drift_and_closure as v72;"
        "from voynich_parser_v6 import verify_backward_compatibility;"
        "f,_,al,_=verify_backward_compatibility('ZL3b-n.txt'); v72.annotate_before_and_after_fig(al);"
        "b=[x for x in al if x['subtype']=='P_body'];"
        "g,_,_=v80.fit_and_gen_c12_chain(b[:3200], b[3200:3450], f, 200, 65, 1442);"
        "print(hashlib.sha256(' '.join(w for l in g for w in l['words']).encode()).hexdigest()[:16])"
    )
    py_probe_v3 = (
        "import hashlib, audit_v8_1_carbon_review as aud, analyze_v7_2_folio_frame_drift_and_closure as v72;"
        "from voynich_parser_v6 import verify_backward_compatibility;"
        "f,_,al,_=verify_backward_compatibility('ZL3b-n.txt'); v72.annotate_before_and_after_fig(al);"
        "b=[x for x in al if x['subtype']=='P_body'];"
        "g,_,_=aud.fit_and_gen_c12v3(b[:3200], b[3200:3450], f, dict(k_lex=200,b_parts=75,n_templates=80,complexity_mode='full'), 1442);"
        "print(hashlib.sha256(' '.join(w for l in g for w in l['words']).encode()).hexdigest()[:16])"
    )
    import os
    h80_1 = subprocess.check_output([sys.executable, "-c", py_probe], env={**os.environ, "PYTHONHASHSEED": "1"}).decode().strip()
    h80_2 = subprocess.check_output([sys.executable, "-c", py_probe], env={**os.environ, "PYTHONHASHSEED": "2"}).decode().strip()
    hv3_1 = subprocess.check_output([sys.executable, "-c", py_probe_v3], env={**os.environ, "PYTHONHASHSEED": "1"}).decode().strip()
    hv3_2 = subprocess.check_output([sys.executable, "-c", py_probe_v3], env={**os.environ, "PYTHONHASHSEED": "2"}).decode().strip()
    print(f"  [1.4] Defect 1A (`PYTHONHASHSEED=1 vs 2` Token-Stream Hash Check):")
    print(f"        v8.0 `C12-Chain` (`set` iteration bug) : HASHSEED=1 `{h80_1}` vs HASHSEED=2 `{h80_2}` -> {'DRIFT DETECTED!' if h80_1 != h80_2 else 'SAME'}")
    print(f"        v8.1r `C12v3-Clean` (sorted invariance): HASHSEED=1 `{hv3_1}` vs HASHSEED=2 `{hv3_2}` -> {'100% IDENTICAL' if hv3_1 == hv3_2 else 'DRIFT'}", flush=True)

    def _pack_splits_generic(fold_res, ref_map, order_idx=None):
        sp_all, oof_l = [], []
        for item in fold_res:
            tr_f, te_f, syn_tr, syn_te = item[:4]
            oof_l.extend(syn_te)
            s_tr = group_lines_by_folio(syn_tr)
            s_te = group_lines_by_folio(syn_te)
            sp_all.append((
                [(ref_map[f], 1) for f in tr_f] + [(s_tr[f], 0) for f in tr_f],
                [(ref_map[f], 1) for f in te_f] + [(s_te[f], 0) for f in te_f],
            ))
        if order_idx is not None:
            oof_l.sort(key=lambda x: order_idx[x["folio"]])
        return sp_all, oof_l

    pool = ProcessPoolExecutor(max_workers=2)
    try:
        b_te0, b_in0, in_rs0 = THREE_SEEDS_GKF[0]
        cfg_v2_s0 = dict(k_lex=200, b_parts=75, n_templates=80, junc_mode="soft_boundary", use_part_bi=True)
        res_v2_s0 = list(
            pool.map(
                v81._worker_c12v2_fold,
                [(sp_i, tr_f, te_f, body_lines, folios, cfg_v2_s0, b_te0, b_in0, in_rs0) for sp_i, tr_f, te_f in quire_folds],
            )
        )
        res_v3_s0 = list(
            pool.map(
                _worker_v3_fold,
                [(sp_i, tr_f, te_f, body_lines, folios, cfg_v3_main, b_te0, b_in0, in_rs0, True, True) for sp_i, tr_f, te_f in quire_folds],
            )
        )
        sp_v2_s0, oof_v2_s0 = _pack_splits_generic(res_v2_s0, r_map_b, fol_order_idx)
        sp_v3_s0, oof_v3_s0 = _pack_splits_generic(res_v3_s0, r_map_b, fol_order_idx)
        m_v2_s0 = v80._worker_eval_splits((sp_v2_s0, oof_v2_s0))
        m_v3_s0 = v80._worker_eval_splits((sp_v3_s0, oof_v3_s0))
        _, _, _, z_v2, p_v2, _ = v80.eval_strict7_bifolio_z(oof_v2_s0, folios, folio_order, n_perms=2000, seed=SEED)
        _, _, _, z_v3, p_v3, _ = v80.eval_strict7_bifolio_z(oof_v3_s0, folios, folio_order, n_perms=2000, seed=SEED)
        c3_real = v81._count_c3(body_lines)
        c3_v2 = v81._count_c3(oof_v2_s0)
        c3_v3 = v81._count_c3(oof_v3_s0)

        print("\n  [1.5] Re-Verification After Fixing Bugs 1B (`valid_c3` leak), 1C (`iii` suppression), and 1D (Bifolio wave bypass) [Seed 0]:")
        print(f"        v8.1  `C12v2-Tmpl (1,085 valid_c3)` : w={m_v2_s0['word']:.1f}% bi={m_v2_s0['bi']:.1f}% c3={m_v2_s0['char3']:.1f}% (p,s)={m_v2_s0['ps']:.1f}% comb={m_v2_s0['comb']:.1f}%({m_v2_s0['auc']:.3f}) | BifZ={z_v2:+5.2f}(p={p_v2:.4f}) | iii={c3_v2['iii']:3d}(R:{c3_real['iii']}) aai={c3_v2['aai']} ^st={c3_v2['^st']}")
        print(f"        v8.1r `C12v3-Clean (0 valid_c3)`    : w={m_v3_s0['word']:.1f}% bi={m_v3_s0['bi']:.1f}% c3={m_v3_s0['char3']:.1f}% (p,s)={m_v3_s0['ps']:.1f}% comb={m_v3_s0['comb']:.1f}%({m_v3_s0['auc']:.3f}) | BifZ={z_v3:+5.2f}(p={p_v3:.4f}) | iii={c3_v3['iii']:3d}(R:{c3_real['iii']}) aai={c3_v3['aai']} ^st={c3_v3['^st']}", flush=True)

        # =====================================================================
        # [AUDIT 2] HIDDEN PARAMETER ACCOUNTING & TRUE COMPLEXITY FRONTIER
        # =====================================================================
        print("\n" + "=" * 118)
        print("[AUDIT 2] HIDDEN PARAMETER ACCOUNTING & HIERARCHICAL COMPLEXITY STRESS-TEST ('65-355 SYMBOLS' vs '~10,000 WEIGHTS')")
        print("=" * 118)

        s2_lines = [ln for ln in body_lines if ln["hand"] == "2" and ln["lang"] == "B"]
        sg_c11 = aud73._cached_build_c11_body_params(s2_lines)
        sg_m100 = aud73._truncate_sg_to_topk(sg_c11, 100)
        sg_m800 = aud73._truncate_sg_to_topk(sg_c11, 800)

        print("  [2.1] Exact Single-Stratum (`Scribe-2 Currier-B`) Free-Parameter Accounting:")
        print(f"  {'Model':32s} | {'Claimed Symbols':>15s} | {'Lex/Bi Params':>13s} | {'1-2Way/LM4':>10s} | {'3-4Way Stem':>11s} | {'Total Free Params':>17s} | {'Hidden valid_c3':>15s}")
        print("  " + "-" * 126)
        for lbl, clm, tup in [
            ("C11c-TrainRho (Full ~2k)",     "~2,000w",       count_c11_exact_params(sg_c11)),
            ("Memo-Top100 (+char4)",         "100w + char4",  count_c11_exact_params(sg_m100)),
            ("Memo-Top800 (+char4)",         "800w + char4",  count_c11_exact_params(sg_m800)),
        ]:
            sp_, bp_, l4_, vc_ = tup
            print(f"  {lbl:32s} | {clm:>15s} | {sp_+bp_:13d} | {l4_:10d} | {0:11d} | {sp_+bp_+l4_:17d} | {vc_:15d}")

        for lbl, clm, sg_obj in [
            ("v8.0 C12-Chain (K=0, B=65)",     "65 (0+65)",     v80.build_c12_chain_params(s2_lines, 0, 65)),
            ("v8.0 C12-Chain (K=200, B=65)",   "265 (200+65)",  v80.build_c12_chain_params(s2_lines, 200, 65)),
            ("v8.1 C12v2 (K=200,B=75,T=80)",   "355 (200+155)", v81.build_c12v2_params(s2_lines, 200, 75, 80, "soft_boundary", True)),
            ("v8.1r C12v3-Clean (Full)",       "355 (200+155)", build_c12v3_clean_params(s2_lines, 200, 75, 80, "full")),
            ("C12v3-Pruned (min_ctx>=20,top6)","355 (200+155)", build_c12v3_clean_params(s2_lines, 200, 75, 80, "pruned_habit")),
            ("C12v3-Pairwise-2Way (K=200,T=0)","275 (200+75)",  build_c12v3_clean_params(s2_lines, 200, 75, 0, "pairwise_2way")),
            ("C12v3-Strict-1stOrd (K=200,T=0)","275 (200+75)",  build_c12v3_clean_params(s2_lines, 200, 75, 0, "strict_1st")),
            ("C12v3-Strict-1stOrd (K=0,T=0)",  "75 (0+75)",     build_c12v3_clean_params(s2_lines, 0, 75, 0, "strict_1st")),
        ]:
            lp_, pw_, hi_, vc_ = count_c12_exact_params(sg_obj)
            print(f"  {lbl:32s} | {clm:>15s} | {lp_:13d} | {pw_:10d} | {hi_:11d} | {lp_+pw_+hi_:17d} | {vc_:15d}")

        print("\n  [2.2] Hierarchical Complexity & Context-Pruning Stress-Test on Unseen Quires (Seed 0 `GKF(5)`):")
        print(f"  {'Complexity Tier':36s} | {'S2 Free Params':>14s} | {'Types':>5s} | {'Hpx%':>5s} | {'word':>6s} | {'bi':>6s} | {'char3':>6s} | {'(p,s)':>6s} | {'combined (AUC)':>16s}")
        print("  " + "-" * 116)

        comp_specs = [
            ("1. Strict 1st-Order Table (K=0,B=75)",   dict(k_lex=0,   b_parts=75, n_templates=0,  complexity_mode="strict_1st"),   None),
            ("2. Strict 1st-Order + 200w (K=200,B=75)",dict(k_lex=200, b_parts=75, n_templates=0,  complexity_mode="strict_1st"),   None),
            ("3. 2-Way Pairwise + 200w (zero 3/4-way)",dict(k_lex=200, b_parts=75, n_templates=0,  complexity_mode="pairwise_2way"),None),
            ("4. Pruned Habitual (K=200,T=80,ctx>=20)",dict(k_lex=200, b_parts=75, n_templates=80, complexity_mode="pruned_habit"), None),
            ("5. Full C12v3-Clean (K=200,B=75,T=80)",  cfg_v3_main,                                                                 (sp_v3_s0, oof_v3_s0, m_v3_s0)),
        ]
        for clbl, ccfg, precomp in comp_specs:
            sg_tmp = build_c12v3_clean_params(s2_lines, **ccfg)
            n_fp = sum(count_c12_exact_params(sg_tmp)[:3])
            if precomp is not None:
                _, _, mc = precomp
            else:
                tasks = [(sp_i, tr_f, te_f, body_lines, folios, ccfg, b_te0, b_in0, in_rs0, True, True) for sp_i, tr_f, te_f in quire_folds]
                rc = list(pool.map(_worker_v3_fold, tasks))
                spc, oofc = _pack_splits_generic(rc, r_map_b, fol_order_idx)
                mc = v80._worker_eval_splits((spc, oofc))
            print(
                f"  {clbl:36s} | {n_fp:14d} | {mc['types']:5d} | {mc['hapax']:5.1f} | "
                f"{mc['word']:5.1f}% | {mc['bi']:5.1f}% | {mc['char3']:5.1f}% | {mc['ps']:5.1f}% | "
                f"{mc['comb']:5.1f}% ({mc['auc']:.3f})",
                flush=True,
            )

        # =====================================================================
        # [AUDIT 3] MULTI-SEED GKF(5) vs 5x2 CV & SINGLE-SCRIBE BREAKDOWN
        # =====================================================================
        print("\n" + "=" * 118)
        print("[AUDIT 3] 3-SEED QUIRE-DISJOINT `GKF(5)` vs WITHIN-QUIRE `5x2` CV & SINGLE-SCRIBE BREAKDOWN (`C12v3-Clean`)")
        print("=" * 118)

        gkf_rest_tasks = [
            (sp_i, tr_f, te_f, body_lines, folios, cfg_v3_main, bt, bi, ir, True, True)
            for (bt, bi, ir) in THREE_SEEDS_GKF[1:]
            for (sp_i, tr_f, te_f) in quire_folds
        ]
        kf5_all_tasks = [
            (sp_i, tr_f, te_f, body_lines, folios, cfg_v3_main, bt, bi, ir, True, True)
            for (bt, bi, ir) in THREE_SEEDS_KF5
            for (sp_i, tr_f, te_f) in kf5_folds
        ]
        gkf_3_res = res_v3_s0 + list(pool.map(_worker_v3_fold, gkf_rest_tasks))
        kf5_3_res = list(pool.map(_worker_v3_fold, kf5_all_tasks))

        print("  [3.1] 3-Seed Evaluation Across Regimes (`1,224` Folio Docs / Regime):")
        for reg_lbl, r_all, check_bif in [("Quire-Disjoint GKF(5)", gkf_3_res, True), ("Within-Quire 5x2 CV", kf5_3_res, False)]:
            eval_in = []
            oofs = []
            for s_i in range(3):
                sp_s, oof_s = _pack_splits_generic(r_all[s_i * 5 : (s_i + 1) * 5], r_map_b, fol_order_idx)
                eval_in.append((sp_s, oof_s))
                oofs.append(oof_s)
            ms_list = list(pool.map(v80._worker_eval_splits, eval_in))
            w_a = [x["word"] for x in ms_list]
            b_a = [x["bi"] for x in ms_list]
            c_a = [x["char3"] for x in ms_list]
            p_a = [x["ps"] for x in ms_list]
            m_a = [x["comb"] for x in ms_list]
            u_a = [x["auc"] for x in ms_list]
            n_ok = sum(1 for x in ms_list if x["p_bin"] > 0.05)
            bif_str = ""
            if check_bif:
                zs = [v80.eval_strict7_bifolio_z(oo, folios, folio_order, n_perms=2000, seed=SEED + si)[3] for si, oo in enumerate(oofs)]
                bif_str = f" | 3-Seed Bifolio Z={np.mean(zs):+.2f}±{np.std(zs):.2f} [{min(zs):+.2f}..{max(zs):+.2f}]"
            print(
                f"        {reg_lbl:22s}: word={np.mean(w_a):5.1f}±{np.std(w_a):3.1f}% | bi={np.mean(b_a):5.1f}±{np.std(b_a):3.1f}% | "
                f"char3={np.mean(c_a):5.1f}±{np.std(c_a):3.1f}% | (p,s)={np.mean(p_a):5.1f}±{np.std(p_a):3.1f}% | "
                f"comb={np.mean(m_a):5.1f}±{np.std(m_a):3.1f}% (AUC={np.mean(u_a):.3f}, p>.05:{n_ok}/3){bif_str}",
                flush=True,
            )

        # [3.2] Single-Scribe Unpooled Detectability Breakdown on Seed 0 GKF(5)
        print("\n  [3.2] Unpooled Single-Scribe Quire-Disjoint Detectability (`C12v3-Clean`, Seed 0):")
        for s_lbl, h_id in [("Scribe 1 (Herbal/Ph-A)", "1"), ("Scribe 2 (Balneo/H-B)", "2"), ("Scribe 3 (Recipes-B)", "3")]:
            h_fols = {f for f, fls in r_map_b.items() if fls[0]["hand"] == h_id}
            sp_h = []
            for tr_it, te_it in sp_v3_s0:
                tr_h = [(fls, y) for fls, y in tr_it if fls[0]["folio"] in h_fols]
                te_h = [(fls, y) for fls, y in te_it if fls[0]["folio"] in h_fols]
                if len(te_h) >= 4 and len(tr_h) >= 10:
                    sp_h.append((tr_h, te_h))
            n_f = len(h_fols)
            wh = eval_logreg_from_splits(sp_h, "word", SEED)[0]
            bh = eval_logreg_from_splits(sp_h, "word_bigram", SEED)[0]
            ch = eval_logreg_from_splits(sp_h, "char3", SEED)[0]
            mh, uh, _, _ = eval_logreg_from_splits(sp_h, "combined", SEED)
            print(f"        {s_lbl:24s} ({n_f:2d} folios, {len(sp_h)} active test folds): word={wh:5.1f}% | bi={bh:5.1f}% | char3={ch:5.1f}% | comb={mh:5.1f}% (AUC={uh:.3f})")

        # =====================================================================
        # [AUDIT 4] ALPHABET-COVERAGE TRIVIALITY & NATURAL-LANGUAGE CONTROL
        # =====================================================================
        print("\n" + "=" * 118)
        print("[AUDIT 4] ALPHABET-COVERAGE TRIVIALITY PROOF & SYMMETRIC NATURAL-LANGUAGE (`DANTE ITALIAN`) GENERATIVE CONTROL")
        print("=" * 118)

        pliny_ws = re.findall(r"[a-z]+", Path("data/external/naibbe/nathist_book16.txt").read_text(errors="ignore").lower())
        dante_ws_all = re.findall(r"[a-z]+", Path("data/external/naibbe/divina_commedia.txt").read_text(errors="ignore").lower())
        tot_v_toks = sum(len(ln["words"]) for ln in body_lines)
        dante_ws = dante_ws_all[:tot_v_toks]
        voy_ws = [w for ln in body_lines for w in ln["words"]]

        print("  [4.1] `B=65` Out-of-Block Token Coverage (`80/20` Split) — Voynich vs Pliny Latin vs Dante Italian:")
        for cname, cws, dfn in [
            ("REAL Voynich (Voynich decomp)",       voy_ws,   v80.decompose_chain),
            ("Pliny Latin (Voynich single-char M*)",pliny_ws, v80.decompose_chain),
            ("Dante Italian (Voynich single-char)", dante_ws, v80.decompose_chain),
            ("Dante Italian (Italian-native M*)",   dante_ws, decomp_italian_native),
        ]:
            cut = int(0.8 * len(cws))
            tr_w, te_w = cws[:cut], cws[cut:]
            pc, mc, sc, cc = Counter(), Counter(), Counter(), Counter()
            for w, c in Counter(tr_w).items():
                p, ms, s = dfn(w)
                pc[p] += c
                for a in ms:
                    mc[a] += c
                sc[s] += c
                if len(ms) >= 2:
                    cc[ms] += c
            aP = {k for k, _ in pc.most_common(7)} | {""}
            aM = {k for k, _ in mc.most_common(25)}
            aS = {k for k, _ in sc.most_common(33)} | {""}
            top80 = {k for k, _ in cc.most_common(80)}
            cov = 100.0 * sum(1 for w in te_w for p, ms, s in [dfn(w)] if p in aP and s in aS and all(a in aM for a in ms)) / len(te_w)
            m_len = sum(len(dfn(w)[1]) for w in te_w) / len(te_w)
            le2 = 100.0 * sum(1 for w in te_w if len(dfn(w)[1]) <= 2) / len(te_w)
            t80_c = 100.0 * sum(1 for w in te_w for _, ms, _ in [dfn(w)] if len(ms) <= 1 or ms in top80) / len(te_w)
            print(f"        {cname:38s}: B=65 TokCov={cov:6.2f}% | mean |M*|={m_len:4.2f} | |M*|<=2={le2:5.1f}% | <=1atom+Top80Tmpl={t80_c:5.1f}%")

        # [4.2] Symmetric 204-Folio / 31,893-Token GKF(5) Generative Test on Dante Italian
        idx_d = 0
        dante_lines = []
        for ln in body_lines:
            L = len(ln["words"])
            d = dict(ln)
            d["words"] = dante_ws[idx_d : idx_d + L]
            d["cores"] = d["words"]
            d["hand"] = "1"
            d["lang"] = "I"
            d["illus"] = "T"
            d["after_fig_idx"] = set()
            d["before_fig_idx"] = set()
            idx_d += L
            dante_lines.append(d)
        r_map_d = group_lines_by_folio(dante_lines)
        cfg_dante = dict(k_lex=200, b_parts=75, n_templates=80, complexity_mode="full", decomp_fn=decomp_italian_native, lang_tag="IT")
        res_dante = list(
            pool.map(
                _worker_v3_fold,
                [(sp_i, tr_f, te_f, dante_lines, folios, cfg_dante, b_te0, b_in0, in_rs0, False, False) for sp_i, tr_f, te_f in quire_folds],
            )
        )
        sp_dante, oof_dante = _pack_splits_generic(res_dante, r_map_d, fol_order_idx)
        m_dante = v80._worker_eval_splits((sp_dante, oof_dante))
        d_real_types = len(set(dante_ws))
        d_real_hpx = 100.0 * sum(1 for c in Counter(dante_ws).values() if c == 1) / d_real_types
        print("\n  [4.2] Symmetric `204`-Folio / `31,893`-Token `GKF(5)` Generative Control (`K=200, B=75, T=80` Zero-Meaning Assembly):")
        print(f"        Dante Italian (`REAL`: {d_real_types} types, {d_real_hpx:.1f}% hpx -> `C12v3-IT`: {m_dante['types']} types, {m_dante['hapax']:.1f}% hpx):")
        print(f"          word={m_dante['word']:.1f}% | bi={m_dante['bi']:.1f}% | char3={m_dante['char3']:.1f}% | comb={m_dante['comb']:.1f}% (AUC={m_dante['auc']:.3f})")
        print(f"        Voynich (`REAL`: 7886 types, 71.5% hpx -> `C12v3-Clean`: {m_v3_s0['types']} types, {m_v3_s0['hapax']:.1f}% hpx):")
        print(f"          word={m_v3_s0['word']:.1f}% | bi={m_v3_s0['bi']:.1f}% | char3={m_v3_s0['char3']:.1f}% | comb={m_v3_s0['comb']:.1f}% (AUC={m_v3_s0['auc']:.3f})", flush=True)

        # =====================================================================
        # [AUDIT 5] PRIOR-LITERATURE LOW-MEMORY GENERATOR SHOWDOWN
        # =====================================================================
        print("\n" + "=" * 118)
        print("[AUDIT 5] PRIOR-LITERATURE LOW-MEMORY GENERATOR BENCHMARK (`RUGG 2004` 3-SLOT CARDAN & `TIMM & SCHINNER 2020`)")
        print("=" * 118)

        # 5.1 Rugg (2004)-style Fixed 3-Slot Cardan Table (`65` entries: `7P + 35C + 23S`) on 204f GKF(5)
        rugg_res = []
        for sp_i, tr_f, te_f in quire_folds:
            tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_f)]
            te_l = [ln for ln in body_lines if ln["folio"] in set(te_f)]
            syn_te = gen_rugg_3slot_cardan_fold(tr_l, te_l, seed_te=b_te0 + sp_i * 29)
            ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs0 + sp_i)
            syn_tr = []
            for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
                itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
                ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
                syn_tr.extend(gen_rugg_3slot_cardan_fold(itr_l, ival_l, seed_te=b_in0 + sp_i * 97 + isp_i * 13))
            rugg_res.append((tr_f, te_f, syn_tr, syn_te))
        sp_rugg, oof_rugg = _pack_splits_generic(rugg_res, r_map_b, fol_order_idx)
        m_rugg = v80._worker_eval_splits((sp_rugg, oof_rugg))
        r_pb_rugg = v70.eval_deconfounded_paragraph_boundary(oof_rugg, max_lag=1)[1]
        bg_rugg, og_rugg, _, _ = v80.eval_drawing_edges(oof_rugg)
        _, _, _, z_rugg, p_rugg, _ = v80.eval_strict7_bifolio_z(oof_rugg, folios, folio_order, n_perms=2000, seed=SEED)

        # 5.2 Timm & Schinner (2020) Official Primary-Source Output (`generated_text.txt`, seeded from `f103v.P.9`, Scribe-3 Recipe-B!)
        ts_raw = Path("data/external/timm_schinner/generated_text.txt").read_text(errors="ignore").lower()
        ts_raw_lines = [re.findall(r"[a-z]+", ln) for ln in ts_raw.splitlines() if re.findall(r"[a-z]+", ln)]
        ts_words_flat = [w for ln in ts_raw_lines for w in ln]
        # Match against Scribe-3 Recipe-B folios (since conf.properties line 38 seeds from `f103v.P.9`!) up to 10,956 tokens
        s3_lines = [ln for ln in body_lines if ln["hand"] == "3"]
        ts_matched_real, ts_matched_syn = [], []
        ptr = 0
        for ln in s3_lines:
            L = len(ln["words"])
            if ptr + L > len(ts_words_flat):
                break
            ts_matched_real.append(ln)
            d = dict(ln)
            d["words"] = ts_words_flat[ptr : ptr + L]
            d["cores"] = [get_core(x) for x in d["words"]]
            ts_matched_syn.append(d)
            ptr += L
        rm_s3_r = group_lines_by_folio(ts_matched_real)
        rm_s3_s = group_lines_by_folio(ts_matched_syn)
        s3_fols = sorted(rm_s3_r.keys())
        kf_ts = KFold(n_splits=5, shuffle=True, random_state=SEED)
        sp_ts = [
            (
                [(rm_s3_r[s3_fols[i]], 1) for i in tr_i] + [(rm_s3_s[s3_fols[i]], 0) for i in tr_i],
                [(rm_s3_r[s3_fols[i]], 1) for i in te_i] + [(rm_s3_s[s3_fols[i]], 0) for i in te_i],
            )
            for tr_i, te_i in kf_ts.split(s3_fols)
        ]
        ts_wc = Counter(w for ln in ts_matched_syn for w in ln["words"])
        s3_wc = Counter(w for ln in ts_matched_real for w in ln["words"])
        ts_hpx = 100.0 * sum(1 for c in ts_wc.values() if c == 1) / len(ts_wc)
        s3_hpx = 100.0 * sum(1 for c in s3_wc.values() if c == 1) / len(s3_wc)
        ts_w = eval_logreg_from_splits(sp_ts, "word", SEED)[0]
        ts_b = eval_logreg_from_splits(sp_ts, "word_bigram", SEED)[0]
        ts_c3 = eval_logreg_from_splits(sp_ts, "char3", SEED)[0]
        ts_ps = v70.eval_family_logreg(sp_ts, "slot_morph", SEED)[0]
        ts_cb, ts_auc, _, _ = eval_logreg_from_splits(sp_ts, "combined", SEED)
        ts_pb = v70.eval_deconfounded_paragraph_boundary(ts_matched_syn, max_lag=1)[1]

        print(f"  [5.1] Rugg (2004)-Style Fixed 3-Slot Cardan Table (`7P+35C+23S = 65` parts, 204f `GKF(5)`):")
        print(f"        Types={m_rugg['types']} (REAL 7886) | Hapax={m_rugg['hapax']:.1f}% (REAL 71.5%) | Lev1={r_pb_rugg['nonid_lev1'][0]:.2f}%({r_pb_rugg['nonid_lev1'][1]:.2f}%) | Aft 1stG={bg_rugg:.2f}% (o+G={og_rugg:.2f}%) | BifZ={z_rugg:+.2f}(p={p_rugg:.4f})")
        print(f"        Detectability: word={m_rugg['word']:.1f}% | bi={m_rugg['bi']:.1f}% | char3={m_rugg['char3']:.1f}% | (p,s)={m_rugg['ps']:.1f}% | comb={m_rugg['comb']:.1f}% (AUC={m_rugg['auc']:.3f})")
        print(f"\n  [5.2] Timm & Schinner (2020) Official Self-Citation Output (`generated_text.txt`, `{ptr}` tokens / `{len(s3_fols)}` Scribe-3 Folios):")
        print(f"        Types={len(ts_wc)} (REAL Scribe-3 matched: {len(s3_wc)}) | Hapax={ts_hpx:.1f}% (REAL: {s3_hpx:.1f}%) | Heaps={compute_heaps_beta([w for l in ts_matched_syn for w in l['words']]):.3f} | Lev1={ts_pb['nonid_lev1'][0]:.2f}%({ts_pb['nonid_lev1'][1]:.2f}%)")
        print(f"        Detectability: word={ts_w:.1f}% | bi={ts_b:.1f}% | char3={ts_c3:.1f}% | (p,s)={ts_ps:.1f}% | comb={ts_cb:.1f}% (AUC={ts_auc:.3f})", flush=True)
    finally:
        pool.shutdown()

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256, f"ZL3b-n.txt post-hash mismatch: {sha_post}"
    print("\n" + "=" * 118)
    print(f"ZL3b-n.txt SHA-256 (Post): {sha_post} (100% READ-ONLY VERIFIED)")
    print(f"Total Elapsed Time       : {time.time() - t0:.1f}s")
    print("=" * 118)


if __name__ == "__main__":
    main()
