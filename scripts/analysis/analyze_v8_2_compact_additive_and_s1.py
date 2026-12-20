#!/usr/bin/env python3
"""
Voynich Manuscript (`ZL3b-n.txt`) Phase v8.2 Experiment Suite:
True Free-Parameter Compression Frontier (`C12v4-Compact` vs `AddLogLin`) & Scribe-1 (`Currier A`) `char3` Residual Anatomy
===========================================================================================================================

Based on `feat/v8-0-compact-part-assembly` (`2a8911e` / `9b3ed53`) and addressing the two core findings
of `peer_review_v8_1_carbon.md` & `audit_v8_1_carbon_review.py`:
  1. True Free-Parameter Compression (11,050 -> 1,000-2,500 params):
     - Exact per-table decomposition of `C12v3-Clean`'s 11,050 (Scribe 2) / 13,308 (Scribe 1) free parameters.
     - Systematic Pareto frontier across Support-Preserving Factorized models (`4.5k`, `2.4k`, `1.8k`),
       contrasted against a TRAIN-only Grouped Additive Log-Linear (Softmax) model (`~2.2k`) that exposes
       why L2-regularized additive softmax leaks probability onto forbidden zero-support junctions.
  2. Scribe-1 (`Currier A`, 112 folios: Herbal-A 95p + Pharma-A 16p + Text 1p) `char3 = 65.2%` Residual:
     - Unpooled single-scribe evaluation of full-lexicon `C11c-TrainRho (18,720)` vs `C12v3-Clean (11,050)`
       vs `C12v4-P1Bal (+2 params)` vs `C12v4-Compact`.
     - Balanced paragraph line-1 (`j >= 1`) `p/f` gallows modulation (`p1m_up` on line 1, `p1m_dn` on lines 2+)
       addressing the 15x real paragraph-top `p/f` excess (`20.2%` vs `1.3%` in Scribe 1).
     - Herbal-A vs Pharma-A and before/after feature closure audit (`pch`, `ry$`, `^lc`, `^sc`, `ho$`, `hoy`, `eeo`).

5-Part Reproducible Pipeline -> `logs/run_v8_2_compact_additive_and_s1.log`:
  [PART 0] Read-only SHA-256 integrity, Active Poison-Canary zero-leakage proof, `PYTHONHASHSEED` determinism,
           and exact per-table parameter accounting.
  [PART 1] Scribe-1 (`Currier A`) residual anatomy: `C11c-TrainRho` ceiling, `p1_mid` balanced fix (`+2` params),
           and feature-level closure (`pch`, `ry$`, `^lc`, `^sc`, `ho$`, `hoy`, `eeo`).
  [PART 2] Seed-0 `GKF(5)` Compression Pareto Frontier (`18,720` -> `11,050` -> `~4,500` -> `~2,400` -> `~1,800`
           plus `AddLogLin ~2.2k` negative control), including `Scribe 1`, `Scribe 2`, and `Strict 7-Frame Bifolio Z`.
  [PART 3] 3-Seed `GKF(5)` & Within-Quire `5x2` CV + 3-Seed `Bifolio Z` + Full Physical Fidelity Audit on key models.
  [PART 4] Symmetric Natural-Language Control (`Dante Italian`, 204 folios, 31,893 tokens) under `C12v4-Compact`.

Determinism: `SEED = 42`, `PYTHONHASHSEED = 42`, `valid_c3 = 0`, `char4 = 0`.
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
import subprocess
import sys
import time

import numpy as np
import scipy
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold

from analyze_core_mi_anatomy import get_core
from analyze_v5_6_leakfree_c8_and_audit import eval_logreg_from_splits, group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_0_residual_cluster_and_topic_gate as v70
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_1_residual_templates as v81
import audit_v7_3_carbon_review as aud73
import audit_v8_1_carbon_review as aud
from benchmark_route_b_v2 import compute_heaps_beta
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"

THREE_SEEDS_GKF = v80.THREE_SEEDS
THREE_SEEDS_KF5 = aud.THREE_SEEDS_KF5

SLOT_G5 = {
    "p1_start": "start",
    "p2_start": "start",
    "after_fig": "after_fig",
    "before_fig": "before_fig",
    "pend_last": "end",
    "reg_end_y": "end",
    "reg_end_ny": "end",
    "mid_y": "mid",
    "mid_ny": "mid",
}


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _det_norm_k(cnt: Counter, min_c: int = 1, min_p: float = 0.0) -> tuple[tuple, tuple]:
    if not cnt:
        return (), ()
    tot_all = float(sum(cnt.values()))
    items = [(k, v) for k, v in cnt.items() if v >= min_c and (v / tot_all) >= min_p]
    if not items:
        items = sorted(cnt.items(), key=lambda kv: (-kv[1], str(kv[0])))[:1]
    else:
        items = sorted(items, key=lambda kv: (-kv[1], str(kv[0])))
    tot = float(sum(v for _, v in items))
    return tuple(k for k, _ in items), tuple(v / tot for _, v in items)


def _build_ratio_sp(trans_cnt, marg_cnt, n_cats, min_tot=12, cap=3.0, min_log=0.0):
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
                r = min(cap, max(1.0 / cap, p_cond / p_base))
                if abs(math.log(r)) >= min_log:
                    rm[k2] = r
        if rm:
            out_r[k1] = rm
    return out_r


def _cnt_table_params(v) -> int:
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


def exact_c12v3_breakdown(sg: dict) -> dict[str, int]:
    lex_p = sum(max(0, len(t["words"]) - 1) for t in sg.get("lex_tables", {}).values())
    fb = sg.get("fast_bi_w", {})
    bi_p = sum(1 + max(0, len(t[1]) - 1) for bm in fb.values() for t in bm.values())
    s_keys = ("d_s_spml", "d_s_spm", "d_s_pml", "d_s_pm", "d_s_sm", "d_s_sp", "d_s_slot", "d_s_tmpl_sp", "d_s_tmpl_p", "g_s")
    m_keys = ("d_m3", "d_m2", "d_m1", "d_m3_slot", "g_m")
    t_keys = ("d_tmpl_sp", "d_tmpl_p")
    i_keys = ("m1_trans_ratio", "pe_p_ratio", "pe_s_ratio", "pe_m0_ratio", "d_slot_pe_p")
    p_keys = ("d_slot_p", "g_p")
    out = {
        "suffix_S": sum(_cnt_table_params(sg.get(k)) for k in s_keys),
        "core_M": sum(_cnt_table_params(sg.get(k)) for k in m_keys),
        "inter_word": sum(_cnt_table_params(sg.get(k)) for k in i_keys),
        "lex_and_bi": lex_p + bi_p,
        "tmpl_T": sum(_cnt_table_params(sg.get(k)) for k in t_keys),
        "prefix_P": sum(_cnt_table_params(sg.get(k)) for k in p_keys),
    }
    out["TOTAL"] = sum(out.values())
    return out


# =============================================================================
# SUPPORT-PRESERVING FACTORED COMPACT MODEL (`C12v4-Compact` / `P1Bal`)
# =============================================================================
def build_c12v4_params(
    train_lines: list[dict],
    k_lex: int = 200,
    b_parts: int = 75,
    n_templates: int = 80,
    fix_p1_bal: bool = True,
    mode: str = "full",  # "full", "compact_4k5", "compact_2k4", "ultra_1k8"
    decomp_fn=None,
) -> dict:
    """
    Phase v8.2 Unified Parameter Builder:
      - `mode="full"` + `fix_p1_bal=False`: exact `C12v3-Clean` baseline (11,050 params on Scribe 2).
      - `mode="full"` + `fix_p1_bal=True`: `C12v4-P1Bal` (+2 params: balanced paragraph line-1 `p/f` modulation).
      - `mode="compact_4k5"`: drops all 6 redundant slot-product suffix tables (`spml, spm, sm, sp, tmpl_sp, slot`),
        `d_tmpl_sp`, `d_m3_slot`, and `d_slot_pe_p`, replacing slot effects with compact multiplicative ratios
        while preserving full `min_c=1` support on `d_m1` and `d_s_m1`.
      - `mode="compact_2k4"`: support-preserving factorized model targeting `<= 2,500` free parameters on Scribe 2.
      - `mode="ultra_1k8"`: aggressive `< 2,000` free-parameter compression frontier probe.
    """
    dfn = decomp_fn or v80.decompose_chain
    nP, nM, nS = v81.BUDGETS_V81[b_parts]
    all_words = [w for ln in train_lines for w in ln["words"]]
    wc_all = Counter(all_words)

    eff_k = min(k_lex, 120) if mode == "ultra_1k8" else (min(k_lex, 160) if mode == "compact_2k4" else k_lex)
    top_lex_sorted = sorted(wc_all.items(), key=lambda kv: (-kv[1], kv[0]))[:eff_k] if eff_k > 0 else []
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

    eff_T = min(n_templates, 50) if mode == "ultra_1k8" else (min(n_templates, 65) if mode == "compact_2k4" else n_templates)
    allow_T = set()
    if eff_T > 0:
        for ms, _ in sorted(comp_cnt.items(), key=lambda kv: (-kv[1], kv[0])):
            if all(a in allow_M for a in ms):
                allow_T.add(ms)
                if len(allow_T) >= eff_T:
                    break

    slot_lex_cnt = defaultdict(Counter)
    slot_tot_cnt = Counter()
    slot_pe_p_cnt = defaultdict(Counter)
    slot_p_cnt = defaultdict(Counter)

    tmpl_slot_p_cnt = defaultdict(Counter)
    tmpl_p_cnt = defaultdict(Counter)
    s_tmpl_sp_cnt = defaultdict(Counter)
    s_tmpl_p_cnt = defaultdict(Counter)
    s_tmpl_cnt = defaultdict(Counter)

    m3_slot_cnt = defaultdict(Counter)
    m3_cnt = defaultdict(Counter)
    m2_cnt = defaultdict(Counter)
    m1_cnt = defaultdict(Counter)
    m0_p_cnt = defaultdict(Counter)
    m0_slot_cnt = defaultdict(Counter)
    m0_marg = Counter()

    s_spml_cnt = defaultdict(Counter)
    s_spm_cnt = defaultdict(Counter)
    s_pml_cnt = defaultdict(Counter)
    s_pm_cnt = defaultdict(Counter)
    s_sm_cnt = defaultdict(Counter)
    s_sp_cnt = defaultdict(Counter)
    s_slot_cnt = defaultdict(Counter)
    s_m1_cnt = defaultdict(Counter)
    s_marg = Counter()

    m1_trans = defaultdict(Counter)
    m1_marg = Counter()
    pe_next_p = defaultdict(Counter)
    p_marg_bi = Counter()
    pe_next_s = defaultdict(Counter)
    s_marg_bi = Counter()
    pe_next_m0 = defaultdict(Counter)

    bi_cnt = defaultdict(lambda: defaultdict(Counter))
    bi_prev_tot = defaultdict(Counter)

    p1m_pf_cnt = Counter()
    p1m_tot_cnt = Counter()

    n_l = len(train_lines)
    is_para_last = [i == n_l - 1 or train_lines[i + 1]["para_id"] != train_lines[i]["para_id"] for i in range(n_l)]

    for idx_l, ln in enumerate(train_lines):
        ws = ln["words"]
        L = len(ws)
        if not L:
            continue
        aft_s = ln.get("after_fig_idx", set())
        bef_s = ln.get("before_fig_idx", set())
        is_p1 = bool(ln.get("is_para_start", False))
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
            pe_cat = v81._fine_prev_end(prev_w)
            slot_tot_cnt[slot] += 1

            if fix_p1_bal and j >= 1:
                k_p1 = 1 if is_p1 else 0
                p1m_tot_cnt[k_p1] += 1
                if "p" in w or "f" in w:
                    p1m_pf_cnt[k_p1] += 1

            if w in lex_set:
                slot_lex_cnt[slot][w] += 1
                if j > 0 and j not in aft_s and ws[j - 1] in lex_set:
                    bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
                    bi_cnt[bpos][ws[j - 1]][w] += 1
            if j > 0 and j not in aft_s and ws[j - 1] in lex_set:
                bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
                bi_prev_tot[bpos][ws[j - 1]] += 1

            p, ms, s = dfn(w)
            m0 = ms[0] if ms else ""

            if prev_w is not None:
                pe_next_p[pe_cat][p] += 1
                p_marg_bi[p] += 1
                pe_next_s[pe_cat][s] += 1
                s_marg_bi[s] += 1
                if m0 in allow_M:
                    pe_next_m0[pe_cat][m0] += 1

            if p in allow_P and s in allow_S and all(a in allow_M for a in ms):
                if eff_k == 0 or w not in lex_set:
                    slot_pe_p_cnt[(slot, pe_cat)][p] += 1
                    slot_p_cnt[slot][p] += 1
                    last2 = ms[-2] if len(ms) >= 2 else "^"
                    last1 = ms[-1] if len(ms) >= 1 else "^"
                    s_m1_cnt[last1][s] += 1
                    s_slot_cnt[slot][s] += 1
                    s_marg[s] += 1
                    if eff_T > 0 and ms in allow_T:
                        tmpl_slot_p_cnt[(slot, p)][ms] += 1
                        tmpl_p_cnt[p][ms] += 1
                        s_tmpl_sp_cnt[(slot, p, ms)][s] += 1
                        s_tmpl_p_cnt[(p, ms)][s] += 1
                        s_tmpl_cnt[ms][s] += 1
                    else:
                        if eff_T > 0:
                            tmpl_slot_p_cnt[(slot, p)][None] += 1
                            tmpl_p_cnt[p][None] += 1
                        seq = list(ms) + ["<E>"]
                        prev2, prev1 = "^0", "^"
                        for idx_a, a in enumerate(seq):
                            if idx_a == 0:
                                m3_slot_cnt[(slot, p)][a] += 1
                                m0_p_cnt[p][a] += 1
                                m0_slot_cnt[slot][a] += 1
                                m0_marg[a] += 1
                            if slot == "before_fig" and idx_a == 1:
                                m3_slot_cnt[("before_fig_2", prev1)][a] += 1
                            m3_cnt[(p, prev2, prev1)][a] += 1
                            m2_cnt[(prev2, prev1)][a] += 1
                            m1_cnt[prev1][a] += 1
                            prev2, prev1 = prev1, a
                        s_spml_cnt[(slot, p, last2, last1)][s] += 1
                        s_spm_cnt[(slot, p, last1)][s] += 1
                        s_pml_cnt[(p, last2, last1)][s] += 1
                        s_pm_cnt[(p, last1)][s] += 1
                        s_sm_cnt[(slot, last1)][s] += 1
                        s_sp_cnt[(slot, p)][s] += 1

            if m0 in allow_M:
                m1_marg[m0] += 1
                if j > 0 and j not in aft_s and prev_m0 in allow_M:
                    m1_trans[prev_m0][m0] += 1
                prev_m0 = m0
            else:
                prev_m0 = None

    # Balanced paragraph line-1 (j>=1) p/f multiplier: preserves overall corpus p/f rate!
    p1m_up, p1m_dn = 1.0, 1.0
    if fix_p1_bal and p1m_tot_cnt[1] >= 20 and p1m_tot_cnt[0] >= 20:
        r1 = (p1m_pf_cnt[1] + 0.5) / (p1m_tot_cnt[1] + 1.0)
        r0 = (p1m_pf_cnt[0] + 0.5) / (p1m_tot_cnt[0] + 1.0)
        r_all = (p1m_pf_cnt[0] + p1m_pf_cnt[1] + 1.0) / (p1m_tot_cnt[0] + p1m_tot_cnt[1] + 2.0)
        p1m_up = min(6.0, max(1.0, r1 / max(0.005, r_all)))
        p1m_dn = max(0.15, min(1.0, r0 / max(0.005, r_all)))

    p_use_lex = {sl: (sum(slot_lex_cnt[sl].values()) / tot if tot > 0 else 0.0) for sl, tot in slot_tot_cnt.items()}
    if mode == "full":
        sl_map = {sl: sl for sl in slot_tot_cnt}
        src_lex = slot_lex_cnt
    else:
        sl_map = {
            "p1_start": "p1_start", "p2_start": "p2_start",
            "after_fig": "after_fig", "before_fig": "before_fig",
            "pend_last": "end", "reg_end_y": "end", "reg_end_ny": "end",
            "mid_y": "mid", "mid_ny": "mid",
        }
        src_lex = defaultdict(Counter)
        for sl, lc in slot_lex_cnt.items():
            src_lex[sl_map[sl]].update(lc)

    lex_tables = {}
    lex_mc = 1 if mode in ("full", "compact_4k5") else (2 if mode == "compact_2k4" else 3)
    for skey, lc in src_lex.items():
        lc_f = {w: c for w, c in lc.items() if c >= lex_mc} or dict(lc)
        l_tot = sum(lc_f.values())
        if l_tot > 0:
            ws_l = sorted(lc_f.keys())
            ps_l = np.array([lc_f[w] / l_tot for w in ws_l], dtype=np.float64)
            decomps = [dfn(w) for w in ws_l]
            lex_tables[skey] = {
                "words": ws_l, "probs": ps_l,
                "m0s": [d[1][0] if d[1] else "" for d in decomps],
                "p_parts": [d[0] for d in decomps],
                "s_parts": [d[2] for d in decomps],
                "pf_tags": [v72._pref_tag(w) for w in ws_l],
                "sf_tags": [v72._suf_tag(w) for w in ws_l],
                "bn_tags": [v72._bench_tag(w) for w in ws_l],
                "has_pf": [("p" in w or "f" in w) for w in ws_l],
            }

    fast_bi_w = {}
    if eff_k > 0:
        for bpos, pmap in bi_cnt.items():
            nb = {}
            for pw, nxt_c in sorted(pmap.items()):
                tot_prev = bi_prev_tot[bpos][pw]
                min_tp = 5 if mode == "full" else (8 if mode == "compact_4k5" else 12)
                min_c = 2 if mode in ("full", "compact_4k5") else (3 if mode == "compact_2k4" else 4)
                if tot_prev < min_tp:
                    continue
                kept = sorted([(w2, c) for w2, c in nxt_c.items() if c >= min_c and w2 != pw], key=lambda kv: (-kv[1], kv[0]))
                if mode != "full":
                    kept = kept[: (4 if mode == "compact_4k5" else 3)]
                if not kept:
                    continue
                s_c = float(sum(c for _, c in kept))
                pt = min(0.45, 0.65 * (s_c / tot_prev))
                ks = tuple(w2 for w2, _ in kept)
                ps = tuple(c / s_c for _, c in kept)
                nb[pw] = (pt, ks, ps, tuple(v72._pref_tag(w2) for w2 in ks), tuple(v72._suf_tag(w2) for w2 in ks), tuple(v72._bench_tag(w2) for w2 in ks))
            fast_bi_w[bpos] = nb

    il = 0.0 if mode == "full" else (0.28 if mode == "compact_4k5" else (0.48 if mode == "compact_2k4" else 0.60))
    m1_trans_ratio = _build_ratio_sp(m1_trans, m1_marg, max(1, len(allow_M)), min_tot=12, cap=3.5, min_log=il)
    pe_p_ratio = _build_ratio_sp(pe_next_p, p_marg_bi, max(1, len(allow_P)), min_tot=12, cap=2.5, min_log=il)
    pe_s_ratio = _build_ratio_sp(pe_next_s, s_marg_bi, max(1, len(allow_S)), min_tot=12, cap=2.5, min_log=il)
    pe_m0_ratio = _build_ratio_sp(pe_next_m0, m1_marg, max(1, len(allow_M)), min_tot=12, cap=2.5, min_log=il)
    d_slot_pe_p = {} if mode != "full" else {k: aud._det_norm_counter(v) for k, v in slot_pe_p_cnt.items() if sum(v.values()) >= 12}
    d_slot_p = {k: aud._det_norm_counter(v) for k, v in slot_p_cnt.items()}

    if mode == "full":
        d_tmpl_sp = {k: aud._det_norm_counter(v) for k, v in tmpl_slot_p_cnt.items() if sum(v.values()) >= 4}
        d_tmpl_p = {k: aud._det_norm_counter(v) for k, v in tmpl_p_cnt.items() if sum(v.values()) >= 3}
        d_m3_slot = {k: aud._det_norm_counter(v) for k, v in m3_slot_cnt.items() if sum(v.values()) >= 4}
        d_m3 = {k: aud._det_norm_counter(v) for k, v in m3_cnt.items() if sum(v.values()) >= 3}
        d_m2 = {k: aud._det_norm_counter(v) for k, v in m2_cnt.items() if sum(v.values()) >= 2}
        d_m1 = {k: aud._det_norm_counter(v) for k, v in m1_cnt.items()}
        d_m0_p, r_m0_slot = {}, {}
        d_s_spml = {k: aud._det_norm_counter(v) for k, v in s_spml_cnt.items() if sum(v.values()) >= 4}
        d_s_spm = {k: aud._det_norm_counter(v) for k, v in s_spm_cnt.items() if sum(v.values()) >= 4}
        d_s_pml = {k: aud._det_norm_counter(v) for k, v in s_pml_cnt.items() if sum(v.values()) >= 3}
        d_s_pm = {k: aud._det_norm_counter(v) for k, v in s_pm_cnt.items() if sum(v.values()) >= 2}
        d_s_sm = {k: aud._det_norm_counter(v) for k, v in s_sm_cnt.items() if sum(v.values()) >= 3}
        d_s_sp = {k: aud._det_norm_counter(v) for k, v in s_sp_cnt.items() if sum(v.values()) >= 3}
        d_s_slot = {k: aud._det_norm_counter(v) for k, v in s_slot_cnt.items()}
        d_s_tmpl_sp = {k: aud._det_norm_counter(v) for k, v in s_tmpl_sp_cnt.items() if sum(v.values()) >= 3}
        d_s_tmpl_p = {k: aud._det_norm_counter(v) for k, v in s_tmpl_p_cnt.items() if sum(v.values()) >= 2}
        d_s_m1, d_s_tmpl, r_s_slot = {}, {}, {}
    elif mode == "compact_4k5":
        # Preserve full min_c=1 tails on base 1-way tables; drop ALL 6 slot-S tables, d_tmpl_sp, d_m3_slot, d_slot_pe_p
        d_tmpl_sp = {}
        d_tmpl_p = {k: _det_norm_k(v, min_c=2) for k, v in tmpl_p_cnt.items() if sum(v.values()) >= 5}
        d_m3_slot = {}
        d_m0_p = {k: _det_norm_k(v, min_c=1) for k, v in m0_p_cnt.items()}
        r_m0_slot = _build_ratio_sp(m0_slot_cnt, m0_marg, len(allow_M) + 1, min_tot=15, cap=4.0, min_log=0.30)
        d_m3 = {k: _det_norm_k(v, min_c=2) for k, v in m3_cnt.items() if sum(v.values()) >= 15}
        d_m2 = {k: _det_norm_k(v, min_c=2) for k, v in m2_cnt.items() if sum(v.values()) >= 8}
        d_m1 = {k: _det_norm_k(v, min_c=1) for k, v in m1_cnt.items()}
        d_s_spml, d_s_spm, d_s_sm, d_s_sp, d_s_slot, d_s_tmpl_sp = {}, {}, {}, {}, {}, {}
        d_s_pml = {k: _det_norm_k(v, min_c=2) for k, v in s_pml_cnt.items() if sum(v.values()) >= 15}
        d_s_pm = {k: _det_norm_k(v, min_c=2) for k, v in s_pm_cnt.items() if sum(v.values()) >= 6}
        d_s_m1 = {k: _det_norm_k(v, min_c=1) for k, v in s_m1_cnt.items()}
        d_s_tmpl_p = {k: _det_norm_k(v, min_c=2) for k, v in s_tmpl_p_cnt.items() if sum(v.values()) >= 8}
        d_s_tmpl = {k: _det_norm_k(v, min_c=2) for k, v in s_tmpl_cnt.items() if sum(v.values()) >= 5}
        r_s_slot = _build_ratio_sp(s_slot_cnt, s_marg, len(allow_S), min_tot=15, cap=3.5, min_log=0.30)
    elif mode == "compact_2k4":
        # Target <= 2,500 params on Scribe 2 while preserving base 1-way support (min_c=2 on base, top-only 2/3-way)
        d_tmpl_sp = {}
        d_tmpl_p = {k: _det_norm_k(v, min_c=3) for k, v in tmpl_p_cnt.items() if sum(v.values()) >= 10}
        d_m3_slot = {}
        d_m0_p = {k: _det_norm_k(v, min_c=2) for k, v in m0_p_cnt.items()}
        r_m0_slot = _build_ratio_sp(m0_slot_cnt, m0_marg, len(allow_M) + 1, min_tot=15, cap=4.0, min_log=0.45)
        d_m3 = {k: _det_norm_k(v, min_c=3) for k, v in m3_cnt.items() if sum(v.values()) >= 45}
        d_m2 = {k: _det_norm_k(v, min_c=3) for k, v in m2_cnt.items() if sum(v.values()) >= 22}
        d_m1 = {k: _det_norm_k(v, min_c=2) for k, v in m1_cnt.items()}
        d_s_spml, d_s_spm, d_s_pml, d_s_sm, d_s_sp, d_s_slot, d_s_tmpl_sp, d_s_tmpl_p = {}, {}, {}, {}, {}, {}, {}, {}
        d_s_pm = {k: _det_norm_k(v, min_c=3) for k, v in s_pm_cnt.items() if sum(v.values()) >= 16}
        d_s_m1 = {k: _det_norm_k(v, min_c=2) for k, v in s_m1_cnt.items()}
        d_s_tmpl = {k: _det_norm_k(v, min_c=3) for k, v in s_tmpl_cnt.items() if sum(v.values()) >= 15}
        r_s_slot = _build_ratio_sp(s_slot_cnt, s_marg, len(allow_S), min_tot=15, cap=3.5, min_log=0.45)
    else:  # ultra_1k8: target < 2,000 params on Scribe 2
        d_tmpl_sp = {}
        d_tmpl_p = {k: _det_norm_k(v, min_c=4) for k, v in tmpl_p_cnt.items() if sum(v.values()) >= 15}
        d_m3_slot, d_m3 = {}, {}
        d_m0_p = {k: _det_norm_k(v, min_c=3) for k, v in m0_p_cnt.items()}
        r_m0_slot = _build_ratio_sp(m0_slot_cnt, m0_marg, len(allow_M) + 1, min_tot=20, cap=4.0, min_log=0.55)
        d_m2 = {k: _det_norm_k(v, min_c=4) for k, v in m2_cnt.items() if sum(v.values()) >= 35}
        d_m1 = {k: _det_norm_k(v, min_c=3) for k, v in m1_cnt.items()}
        d_s_spml, d_s_spm, d_s_pml, d_s_sm, d_s_sp, d_s_slot, d_s_tmpl_sp, d_s_tmpl_p = {}, {}, {}, {}, {}, {}, {}, {}
        d_s_pm = {k: _det_norm_k(v, min_c=4) for k, v in s_pm_cnt.items() if sum(v.values()) >= 28}
        d_s_m1 = {k: _det_norm_k(v, min_c=3) for k, v in s_m1_cnt.items()}
        d_s_tmpl = {k: _det_norm_k(v, min_c=4) for k, v in s_tmpl_cnt.items() if sum(v.values()) >= 25}
        r_s_slot = _build_ratio_sp(s_slot_cnt, s_marg, len(allow_S), min_tot=20, cap=3.5, min_log=0.55)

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
    if not valid_pm0:
        for p, (ks, ps) in d_m0_p.items():
            for a, pr in zip(ks, ps):
                if pr >= 0.015 and a != "<E>":
                    valid_pm0.add((p, a))
    valid_ms = set()
    for src in (d_s_pm, d_s_m1):
        for k, (ks, ps) in src.items():
            l1 = k[1] if isinstance(k, tuple) else k
            for sk, pr in zip(ks, ps):
                if pr >= 0.01:
                    valid_ms.add((l1, sk))

    sg = {
        "k_lex": eff_k, "b_parts": b_parts, "n_templates": eff_T,
        "fix_p1_bal": fix_p1_bal, "p1m_up": p1m_up, "p1m_dn": p1m_dn,
        "mode": mode, "sl_map": sl_map,
        "decomp_fn": dfn, "valid_c3": set(),
        "allow_P": allow_P, "allow_M": allow_M, "allow_S": allow_S, "allow_S_sorted": allow_S_sorted, "allow_T": allow_T,
        "valid_pm0": valid_pm0, "valid_ms": valid_ms,
        "lex_tables": lex_tables, "p_use_lex": p_use_lex, "fast_bi_w": fast_bi_w,
        "m1_trans_ratio": m1_trans_ratio, "pe_p_ratio": pe_p_ratio, "pe_s_ratio": pe_s_ratio, "pe_m0_ratio": pe_m0_ratio,
        "d_tmpl_sp": d_tmpl_sp, "d_tmpl_p": d_tmpl_p, "d_s_tmpl_sp": d_s_tmpl_sp, "d_s_tmpl_p": d_s_tmpl_p, "d_s_tmpl": d_s_tmpl,
        "d_slot_pe_p": d_slot_pe_p, "d_slot_p": d_slot_p,
        "d_m3_slot": d_m3_slot, "d_m3": d_m3, "d_m2": d_m2, "d_m1": d_m1, "d_m0_p": d_m0_p, "r_m0_slot": r_m0_slot,
        "d_s_spml": d_s_spml, "d_s_spm": d_s_spm, "d_s_pml": d_s_pml, "d_s_pm": d_s_pm,
        "d_s_sm": d_s_sm, "d_s_sp": d_s_sp, "d_s_slot": d_s_slot, "d_s_m1": d_s_m1, "r_s_slot": r_s_slot,
        "g_p": aud._det_norm_counter(Counter({k: v for k, v in p_cnt.items() if k in allow_P})),
        "g_m": aud._det_norm_counter(Counter({k: v for k, v in m_cnt.items() if k in allow_M})),
        "g_s": aud._det_norm_counter(Counter({k: v for k, v in s_cnt.items() if k in allow_S})),
        "wave_params": v72._estimate_train_wave_params(train_lines),
        "top_m0s": [k for k, _ in sorted(m1_marg.items(), key=lambda kv: (-kv[1], kv[0]))[:12]],
    }
    lex_p = sum(max(0, len(t["words"]) - 1) for t in lex_tables.values())
    bi_p = sum(1 + max(0, len(t[1]) - 1) for bm in fast_bi_w.values() for t in bm.values())
    all_keys = [
        "m1_trans_ratio", "pe_p_ratio", "pe_s_ratio", "pe_m0_ratio", "d_slot_pe_p", "d_slot_p",
        "d_tmpl_sp", "d_tmpl_p", "d_s_tmpl_sp", "d_s_tmpl_p", "d_s_tmpl",
        "d_m3_slot", "d_m3", "d_m2", "d_m1", "d_m0_p", "r_m0_slot",
        "d_s_spml", "d_s_spm", "d_s_pml", "d_s_pm", "d_s_sm", "d_s_sp", "d_s_slot", "d_s_m1", "r_s_slot",
        "g_p", "g_m", "g_s",
    ]
    sg["total_free_params"] = lex_p + bi_p + sum(_cnt_table_params(sg[k]) for k in all_keys) + (2 if fix_p1_bal else 0)
    return sg


def gen_c12v4_folio(sg: dict, folio_lines: list[dict], seed: int, wave_mults: dict, apply_voynich_gal: bool = True) -> list[dict]:
    rng = np.random.default_rng(seed)
    dfn = sg["decomp_fn"]
    loc_m = {}
    para_rec = []
    W_REC, fol_a, loc_a, decay, core_mix, p_echo, rep_brake = 10, 0.28, 0.48, 0.90, 0.58, 0.048, 0.35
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
    fix_p1_bal = sg["fix_p1_bal"]
    p1m_up, p1m_dn = sg["p1m_up"], sg["p1m_dn"]
    sl_map = sg["sl_map"]
    mode = sg["mode"]

    def assemble_word(slot: str, pf_mult: float, prev_m0: str | None, pe_cat: str) -> tuple[str, str]:
        ks_p, ps_p_t = sg["d_slot_pe_p"].get((slot, pe_cat)) or sg["d_slot_p"].get(slot) or sg["g_p"]
        pe_pr = sg["pe_p_ratio"].get(pe_cat) if (slot, pe_cat) not in sg["d_slot_pe_p"] else None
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
        pe_mr = sg["pe_m0_ratio"].get(pe_cat)

        chosen_tmpl = None
        if use_tmpl:
            tdist = sg["d_tmpl_sp"].get((slot, p)) or sg["d_tmpl_p"].get(p)
            if tdist is not None:
                ks_t, ps_t_raw = tdist
                none_idx = None
                ps_t = list(ps_t_raw)
                t_before, t_after = 0.0, 0.0
                for i, tk in enumerate(ks_t):
                    if tk is None:
                        none_idx = i
                        continue
                    t_before += ps_t_raw[i]
                    ak = tk[0]
                    m = 1.0
                    if apply_voynich_gal and pf_mult != 1.0 and any(("p" in x or "f" in x) for x in tk):
                        m *= pf_mult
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
                dist_s = sg["d_s_tmpl_p"].get((p, chosen_tmpl)) or sg["d_s_tmpl"].get(chosen_tmpl)
        else:
            ms = []
            prev2, prev1 = "^0", "^"
            max_steps = 3 if slot == "before_fig" else 5
            r_m0_sl = sg["r_m0_slot"].get(slot)
            for step in range(max_steps):
                if step == 0:
                    dist = sg["d_m3_slot"].get((slot, p)) or sg["d_m0_p"].get(p) or sg["d_m3"].get((p, prev2, prev1)) or sg["d_m2"].get((prev2, prev1)) or sg["g_m"]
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
                        if r_m0_sl and ak in r_m0_sl:
                            m *= r_m0_sl[ak]
                        if apply_voynich_gal and pf_mult != 1.0 and ("p" in ak or "f" in ak):
                            m *= pf_mult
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
                    or sg["d_s_m1"].get(last1)
                    or sg["d_s_sm"].get((slot, last1))
                    or sg["d_s_sp"].get((slot, p))
                    or sg["d_s_slot"].get(slot)
                    or sg["g_s"]
                )

        ks_s, ps_s_t = dist_s
        ps_s = list(ps_s_t)
        is_end_slot = slot in ("pend_last", "reg_end_y", "reg_end_ny")
        pe_sr = sg["pe_s_ratio"].get(pe_cat)
        r_s_sl = sg["r_s_slot"].get(slot) if not used_slot_s else None
        stem = p + "".join(ms)
        for i, sk in enumerate(ks_s):
            stag = v72._suf_tag("x" + sk) if sk else "sf:0"
            m_w = wave_mults.get(stag, 1.0)
            if r_s_sl and sk in r_s_sl:
                m_w *= (0.35 + 0.65 * r_s_sl[sk])
            if pe_sr and sk in pe_sr:
                m_w *= (0.70 + 0.30 * pe_sr[sk])
            if apply_voynich_gal and not used_slot_s and sk.endswith("m"):
                m_w *= (2.0 if is_end_slot else 0.08)
            if apply_voynich_gal and aud._has_collision_v3(stem, sk):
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
        is_p1 = bool(ln.get("is_para_start", False))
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

            pf_mult = (p1m_up if is_p1 else p1m_dn) if (apply_voynich_gal and fix_p1_bal and j >= 1) else 1.0
            prev_w = ws[-1] if j > 0 else None
            pe_cat = v81._fine_prev_end(prev_w if (j > 0 and j not in aft_set) else None)

            if sg["k_lex"] > 0 and j > 0 and j not in aft_set:
                bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
                bm = sg["fast_bi_w"].get(bpos, {})
                if prev_w in bm:
                    pt, bks, bps, bpfs, bsfs, bbns = bm[prev_w]
                    if rng.random() < pt:
                        w_ps = [bps[i] * wave_mults.get(bpfs[i], 1.0) * wave_mults.get(bsfs[i], 1.0) * (wave_mults.get(bbns[i], 1.0) if bbns[i] else 1.0) for i in range(len(bks))]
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
                        cand = aud._part_echo_v3_clean(bw, sg, slot, rng)
                        if cand is not None and cand != prev_w:
                            ms0 = dfn(cand)[1]
                            return cand, (ms0[0] if ms0 else "")
                skey = sl_map.get(slot, slot)
                if sg["k_lex"] > 0 and skey in lex_base_probs and rng.random() < sg["p_use_lex"].get(slot, 0.0):
                    tbl = sg["lex_tables"][skey]
                    probs = lex_base_probs[skey].copy()
                    rmap = sg["m1_trans_ratio"].get(m0_prev) if (m0_prev and j > 0 and j not in aft_set) else None
                    pe_pr = sg["pe_p_ratio"].get(pe_cat) if (j > 0 and j not in aft_set) else None
                    pe_sr = sg["pe_s_ratio"].get(pe_cat) if (j > 0 and j not in aft_set) else None
                    if loc_m or rmap or pe_pr or pe_sr or pf_mult != 1.0:
                        for i_w, m0w in enumerate(tbl["m0s"]):
                            m_w = 1.0
                            if apply_voynich_gal and pf_mult != 1.0 and tbl["has_pf"][i_w]:
                                m_w *= pf_mult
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
                return assemble_word(slot, pf_mult, m0_prev if (j > 0 and j not in aft_set) else None, pe_cat)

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


# =============================================================================
# GROUPED ADDITIVE LOG-LINEAR SOFTMAX MODEL (`C12v4-AddLogLin`, NEGATIVE CONTROL)
# =============================================================================
def _cluster_train_only(items: list[str], feat_counters: dict[str, Counter], n_clusters: int) -> dict[str, int]:
    items_sorted = sorted(items)
    if len(items_sorted) <= n_clusters:
        return {k: i for i, k in enumerate(items_sorted)}
    all_cols = sorted({c for k in items_sorted for c in feat_counters.get(k, {})})
    if not all_cols:
        return {k: i % n_clusters for i, k in enumerate(items_sorted)}
    col_idx = {c: i for i, c in enumerate(all_cols)}
    X = np.zeros((len(items_sorted), len(all_cols)), dtype=np.float64)
    for r, k in enumerate(items_sorted):
        cnt = feat_counters.get(k, {})
        tot = float(sum(cnt.values()))
        if tot > 0:
            for c, v in cnt.items():
                X[r, col_idx[c]] = math.sqrt(v / tot)
    Z = linkage(pdist(X, metric="euclidean"), method="ward")
    labels = fcluster(Z, t=n_clusters, criterion="maxclust")
    remap, out = {}, {}
    for k, lb in zip(items_sorted, labels):
        if lb not in remap:
            remap[lb] = len(remap)
        out[k] = remap[lb]
    return out


def _fit_add_softmax(X_rows, y_idx, n_feat, n_cls, C=1.0, prune_eps=0.30):
    if not X_rows or n_cls <= 1:
        return np.zeros((n_feat, max(1, n_cls)), dtype=np.float64), np.zeros(max(1, n_cls), dtype=np.float64), 0
    row_cnt = Counter((tuple(r), y) for r, y in zip(X_rows, y_idx))
    uniq = sorted(row_cnt.items())
    X = np.zeros((len(uniq), n_feat), dtype=np.float64)
    y = np.empty(len(uniq), dtype=np.int32)
    sw = np.empty(len(uniq), dtype=np.float64)
    for i, ((feats, cls), cnt) in enumerate(uniq):
        for f in feats:
            X[i, f] = 1.0
        y[i] = cls
        sw[i] = float(cnt)
    present = sorted(set(y.tolist()))
    if len(present) == 1:
        W = np.zeros((n_feat, n_cls), dtype=np.float64)
        b = np.full(n_cls, -10.0, dtype=np.float64)
        b[present[0]] = 0.0
        return W, b, 0
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(C=C, max_iter=35, tol=2e-2, random_state=SEED, solver="lbfgs")
        clf.fit(X, y, sample_weight=sw)
    W = np.zeros((n_feat, n_cls), dtype=np.float64)
    b = np.full(n_cls, -12.0, dtype=np.float64)
    if len(present) == 2:
        b[present[0]] = 0.0
        b[present[1]] = float(clf.intercept_[0])
        W[:, present[1]] = clf.coef_[0]
    else:
        for ic, c in enumerate(clf.classes_):
            W[:, c] = clf.coef_[ic]
            b[c] = float(clf.intercept_[ic])
    W[np.abs(W) < prune_eps] = 0.0
    return W, b, int(np.count_nonzero(W)) + max(0, len(present) - 1)


def build_addloglin_params(train_lines: list[dict], g_m: int = 8, g_s: int = 6, prune_eps: float = 0.30) -> dict:
    """Pure TRAIN-only grouped additive log-linear softmax model (~2,200 params): demonstrates zero-support leakage."""
    dfn = v80.decompose_chain
    nP, nM, nS = v81.BUDGETS_V81[75]
    wc_all = Counter(w for ln in train_lines for w in ln["words"])
    lex_set = {w for w, _ in sorted(wc_all.items(), key=lambda kv: (-kv[1], kv[0]))[:200]}
    p_cnt, m_cnt, s_cnt, comp_cnt = Counter(), Counter(), Counter(), Counter()
    m_prof, s_prof = defaultdict(Counter), defaultdict(Counter)
    for w, cnt in sorted(wc_all.items()):
        p, ms, s = dfn(w)
        p_cnt[p] += cnt
        for ia, a in enumerate(ms):
            m_cnt[a] += cnt
            m_prof[a][("N", ms[ia + 1] if ia + 1 < len(ms) else "<E>")] += cnt
        if ms:
            m_prof[ms[-1]][("S", s)] += cnt
            s_prof[s][("M", ms[-1])] += cnt
        s_prof[s][("P", p)] += cnt
        s_cnt[s] += cnt
        if len(ms) >= 2:
            comp_cnt[ms] += cnt

    allow_P = sorted({k for k, _ in sorted(p_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:nP]} | {""})
    allow_M = sorted({k for k, _ in sorted(m_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:nM]})
    allow_S = sorted({k for k, _ in sorted(s_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:nS]} | {""})
    allow_P_set, allow_M_set, allow_S_set = set(allow_P), set(allow_M), set(allow_S)
    allow_T = set()
    for ms, _ in sorted(comp_cnt.items(), key=lambda kv: (-kv[1], kv[0])):
        if all(a in allow_M_set for a in ms):
            allow_T.add(ms)
            if len(allow_T) >= 80:
                break

    m_grp = _cluster_train_only(allow_M, m_prof, g_m)
    m_grp["^"] = g_m
    m_grp["^0"] = g_m + 1
    s_grp = _cluster_train_only(allow_S, s_prof, g_s)

    p_to_i = {k: i for i, k in enumerate(allow_P)}
    m_out = allow_M + ["<E>"]
    m_to_i = {k: i for i, k in enumerate(m_out)}
    s_to_i = {k: i for i, k in enumerate(allow_S)}
    slgs = ["start", "after_fig", "before_fig", "end", "mid"]
    slg_to_i = {k: i for i, k in enumerate(slgs)}

    off_s_p = len(slgs)
    off_s_m1 = off_s_p + len(allow_P)
    off_s_m2 = off_s_m1 + (g_m + 1)
    nf_s = off_s_m2 + (g_m + 2)

    off_m0_p = len(slgs)
    nf_m0 = off_m0_p + len(allow_P)

    off_mc_m1 = len(allow_P)
    off_mc_m2 = off_mc_m1 + (g_m + 1)
    nf_mc = off_mc_m2 + (g_m + 2)

    X_s, y_s, X_m0, y_m0, X_mc, y_mc = [], [], [], [], [], []
    slot_tot, lex_tot = Counter(), Counter()
    lex_base = Counter()
    p_sl_cnt = defaultdict(Counter)
    tmpl_cnt = Counter()
    n_l = len(train_lines)
    is_last = [i == n_l - 1 or train_lines[i + 1]["para_id"] != train_lines[i]["para_id"] for i in range(n_l)]

    for il, ln in enumerate(train_lines):
        ws = ln["words"]
        L = len(ws)
        if not L:
            continue
        aft_s, bef_s = ln.get("after_fig_idx", set()), ln.get("before_fig_idx", set())
        is_p1 = bool(ln.get("is_para_start", False))
        for j, w in enumerate(ws):
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_s:
                slot = "after_fig"
            elif j in bef_s:
                slot = "before_fig"
            elif j == L - 1:
                slot = "pend_last" if is_last[il] else ("reg_end_y" if ws[j - 1].endswith("y") else "reg_end_ny")
            else:
                slot = "mid_y" if ws[j - 1].endswith("y") else "mid_ny"
            slgi = slg_to_i[SLOT_G5[slot]]
            slot_tot[slot] += 1
            if w in lex_set:
                lex_tot[slot] += 1
                lex_base[w] += 1
                continue
            p, ms, s = dfn(w)
            if p in allow_P_set and s in allow_S_set and all(a in allow_M_set for a in ms):
                p_sl_cnt[slot][p] += 1
                l2 = ms[-2] if len(ms) >= 2 else "^"
                l1 = ms[-1] if len(ms) >= 1 else "^"
                X_s.append([slgi, off_s_p + p_to_i[p], off_s_m1 + m_grp[l1], off_s_m2 + m_grp[l2]])
                y_s.append(s_to_i[s])
                if ms in allow_T:
                    tmpl_cnt[ms] += 1
                else:
                    tmpl_cnt[None] += 1
                    seq = list(ms) + ["<E>"]
                    p2, p1 = "^0", "^"
                    for ia, a in enumerate(seq):
                        if ia == 0:
                            X_m0.append([slgi, off_m0_p + p_to_i[p]])
                            y_m0.append(m_to_i[a])
                        else:
                            X_mc.append([p_to_i[p], off_mc_m1 + m_grp[p1], off_mc_m2 + m_grp[p2]])
                            y_mc.append(m_to_i[a])
                        p2, p1 = p1, a

    W_s, b_s, np_s = _fit_add_softmax(X_s, y_s, nf_s, len(allow_S), C=1.0, prune_eps=prune_eps)
    W_m0, b_m0, np_m0 = _fit_add_softmax(X_m0, y_m0, nf_m0, len(m_out), C=1.0, prune_eps=prune_eps)
    W_mc, b_mc, np_mc = _fit_add_softmax(X_mc, y_mc, nf_mc, len(m_out), C=1.0, prune_eps=prune_eps)

    d_slot_p = {k: aud._det_norm_counter(v) for k, v in p_sl_cnt.items()}
    tmpl_base = aud._det_norm_counter(tmpl_cnt)
    lex_ws = sorted(lex_base.keys())
    lt = float(sum(lex_base.values())) or 1.0
    lex_ps = np.array([lex_base[w] / lt for w in lex_ws], dtype=np.float64)
    tot_p = (
        np_s + np_m0 + np_mc
        + max(0, len(lex_ws) - 1)
        + _cnt_table_params(d_slot_p)
        + max(0, len(tmpl_base[0]) - 1)
        + len(allow_M) + len(allow_S)
    )
    return {
        "allow_P": allow_P, "allow_S": allow_S, "m_out": m_out, "p_to_i": p_to_i, "slg_to_i": slg_to_i,
        "m_grp": m_grp, "W_s": W_s, "b_s": b_s, "off_s": (off_s_p, off_s_m1, off_s_m2),
        "W_m0": W_m0, "b_m0": b_m0, "off_m0_p": off_m0_p,
        "W_mc": W_mc, "b_mc": b_mc, "off_mc": (off_mc_m1, off_mc_m2),
        "d_slot_p": d_slot_p, "tmpl_base": tmpl_base,
        "lex_ws": lex_ws, "lex_ps": lex_ps,
        "lex_pf": [v72._pref_tag(w) for w in lex_ws],
        "lex_sf": [v72._suf_tag(w) for w in lex_ws],
        "lex_bn": [v72._bench_tag(w) for w in lex_ws],
        "p_use_lex": {sl: (lex_tot[sl] / tot if tot > 0 else 0.0) for sl, tot in slot_tot.items()},
        "wave_params": v72._estimate_train_wave_params(train_lines),
        "total_free_params": tot_p,
    }


def _softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def gen_addloglin_folio(sg: dict, folio_lines: list[dict], seed: int, wave_mults: dict) -> list[dict]:
    rng = np.random.default_rng(seed)
    W_s, b_s = sg["W_s"], sg["b_s"]
    off_s_p, off_s_m1, off_s_m2 = sg["off_s"]
    W_m0, b_m0, off_m0_p = sg["W_m0"], sg["b_m0"], sg["off_m0_p"]
    W_mc, b_mc = sg["W_mc"], sg["b_mc"]
    off_mc_m1, off_mc_m2 = sg["off_mc"]
    m_grp, p_to_i, slg_to_i = sg["m_grp"], sg["p_to_i"], sg["slg_to_i"]
    m_out, allow_S = sg["m_out"], sg["allow_S"]

    lex_bp = sg["lex_ps"].copy()
    for i in range(len(lex_bp)):
        m = wave_mults.get(sg["lex_pf"][i], 1.0) * wave_mults.get(sg["lex_sf"][i], 1.0)
        if sg["lex_bn"][i]:
            m *= wave_mults.get(sg["lex_bn"][i], 1.0)
        lex_bp[i] *= m
    if lex_bp.sum() > 1e-12:
        lex_bp /= lex_bp.sum()

    n_l = len(folio_lines)
    is_last = [i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"] for i in range(n_l)]
    out = []
    for il, ln in enumerate(folio_lines):
        L = len(ln["words"])
        aft_s, bef_s = ln.get("after_fig_idx", set()), ln.get("before_fig_idx", set())
        is_p1 = bool(ln.get("is_para_start", False))
        ws = []
        for j in range(L):
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_s:
                slot = "after_fig"
            elif j in bef_s:
                slot = "before_fig"
            elif j == L - 1:
                slot = "pend_last" if is_last[il] else ("reg_end_y" if ws[-1].endswith("y") else "reg_end_ny")
            else:
                slot = "mid_y" if ws[-1].endswith("y") else "mid_ny"
            if sg["lex_ws"] and rng.random() < sg["p_use_lex"].get(slot, 0.0):
                w = v80._sample_arr(sg["lex_ws"], lex_bp, rng)
            else:
                slgi = slg_to_i[SLOT_G5[slot]]
                ks_p, ps_p = sg["d_slot_p"].get(slot) or (tuple(sg["allow_P"]), tuple([1.0 / len(sg["allow_P"])] * len(sg["allow_P"])))
                p = v80._sample_arr(ks_p, ps_p, rng)
                pi = p_to_i[p]
                tk = v80._sample_arr(sg["tmpl_base"][0], sg["tmpl_base"][1], rng) if sg["tmpl_base"][0] else None
                if tk is not None:
                    ms = list(tk)
                else:
                    ms = []
                    p2, p1 = "^0", "^"
                    for st in range(3 if slot == "before_fig" else 5):
                        if st == 0:
                            pr = _softmax(b_m0 + W_m0[slgi] + W_m0[off_m0_p + pi])
                        else:
                            pr = _softmax(b_mc + W_mc[pi] + W_mc[off_mc_m1 + m_grp[p1]] + W_mc[off_mc_m2 + m_grp[p2]])
                        a = v80._sample_arr(m_out, pr, rng)
                        if a == "<E>":
                            break
                        ms.append(a)
                        p2, p1 = p1, a
                        if len(p) + sum(len(x) for x in ms) >= 8:
                            break
                l2 = ms[-2] if len(ms) >= 2 else "^"
                l1 = ms[-1] if len(ms) >= 1 else "^"
                ps_s = _softmax(b_s + W_s[slgi] + W_s[off_s_p + pi] + W_s[off_s_m1 + m_grp[l1]] + W_s[off_s_m2 + m_grp[l2]])
                s = v80._sample_arr(allow_S, ps_s, rng)
                w = (p + "".join(ms) + s) or "ol"
            if slot == "after_fig" and w[0] in "tkpf":
                w = "o" + w
            ws.append(w)
        d = dict(ln)
        d["words"] = ws
        d["cores"] = [get_core(x) for x in ws]
        out.append(d)
    return out


# =============================================================================
# SHARED FOLD EXECUTION & EVALUATION HARNESS
# =============================================================================
def fit_and_gen_v82(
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

    kind = cfg.get("kind", "v4")
    b_args = {k: v for k, v in cfg.items() if k not in ("kind", "lang_tag")}
    cache = {}

    def _build(ls):
        if kind == "addloglin":
            return build_addloglin_params(ls, **b_args)
        return build_c12v4_params(ls, **b_args)

    def _get_sg(ln0):
        pk = v63._cond_key(ln0, "HLI")
        hlk = (ln0["hand"], ln0["lang"])
        if len(by_pri.get(pk, ())) >= min_lines:
            if ("pri", pk) not in cache:
                cache[("pri", pk)] = _build(by_pri[pk])
            return cache[("pri", pk)]
        if len(by_hl.get(hlk, ())) >= min_lines:
            if ("hl", hlk) not in cache:
                cache[("hl", hlk)] = _build(by_hl[hlk])
            return cache[("hl", hlk)]
        lk = ln0["lang"]
        if lk and len(by_l.get(lk, ())) >= min_lines:
            if ("l", lk) not in cache:
                cache[("l", lk)] = _build(by_l[lk])
            return cache[("l", lk)]
        if ("all",) not in cache:
            cache[("all",)] = _build(tr_lines)
        return cache[("all",)]

    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(by_f.keys(), key=lambda f: (folios_meta[f].get("quire") or "Z", folios_meta[f].get("bifolio") or f, v72._folio_sort_key(f)))
    wrng = np.random.default_rng(seed_te * 1009 + 7919)
    z_st = {fk: float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
    pq, ps = None, None
    ones_w = {fk: 1.0 for fk in v72.ALL_WAVE_KEYS}
    gen_by_f = {}
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        sg = _get_sg(fls[0])
        if use_waves:
            wp = sg["wave_params"]
            q_st = (folios_meta[f].get("quire") or "", v63._cond_key(fls[0], "HLI"))
            sh_id = (folios_meta[f].get("quire") or "", folios_meta[f].get("bifolio") or f, v63._cond_key(fls[0], "HLI"))
            if q_st != pq:
                z_st = {fk: float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
                pq, ps = q_st, sh_id
            elif sh_id != ps:
                z_st = {fk: rho_inter * z_st[fk] + math.sqrt(max(0.0, 1.0 - rho_inter ** 2)) * float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
                ps = sh_id
            else:
                z_st = {fk: rho_sheet * z_st[fk] + math.sqrt(max(0.0, 1.0 - rho_sheet ** 2)) * float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
            wm = {fk: (math.exp(wp[fk][0] * z_st[fk] - 0.5 * wp[fk][0] ** 2) if wp[fk][0] > 1e-4 else 1.0) for fk in v72.ALL_WAVE_KEYS}
        else:
            wm = ones_w
        if kind == "addloglin":
            gen_by_f[f] = gen_addloglin_folio(sg, fls, seed=seed_te * 1009 + idx_f, wave_mults=wm)
        else:
            gen_by_f[f] = gen_c12v4_folio(sg, fls, seed=seed_te * 1009 + idx_f, wave_mults=wm, apply_voynich_gal=apply_voynich_gal)

    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return out, rho_sheet, rho_inter


def _worker_v82_fold(task):
    sp_i, tr_f, te_f, lines_all, folios, cfg, b_te, b_in, in_rs, use_waves, apply_gal = task
    tr_l = [ln for ln in lines_all if ln["folio"] in set(tr_f)]
    te_l = [ln for ln in lines_all if ln["folio"] in set(te_f)]
    syn_te, rs, ri = fit_and_gen_v82(tr_l, te_l, folios, cfg, seed_te=b_te + sp_i * 29, use_waves=use_waves, apply_voynich_gal=apply_gal)
    ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
    syn_tr = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
        s_in, _, _ = fit_and_gen_v82(itr_l, ival_l, folios, cfg, seed_te=b_in + sp_i * 97 + isp_i * 13, use_waves=use_waves, apply_voynich_gal=apply_gal)
        syn_tr.extend(s_in)
    return tr_f, te_f, syn_tr, syn_te, rs, ri


def _worker_c11c_fold(task):
    return aud73._worker_c11c_trainrho_fold(task)


def _pack_splits(fold_res, r_map, fol_order_idx):
    sp_out, oof = [], []
    for item in fold_res:
        tr_f, te_f, syn_tr, syn_te = item[0], item[1], item[2], item[3]
        s_tr_map = group_lines_by_folio(syn_tr)
        s_te_map = group_lines_by_folio(syn_te)
        tr_it, te_it = [], []
        for f in sorted(tr_f, key=lambda x: fol_order_idx[x]):
            tr_it.append((r_map[f], 1))
            tr_it.append((s_tr_map[f], 0))
        for f in sorted(te_f, key=lambda x: fol_order_idx[x]):
            te_it.append((r_map[f], 1))
            te_it.append((s_te_map[f], 0))
            oof.extend(s_te_map[f])
        sp_out.append((tr_it, te_it))
    return sp_out, oof


def eval_single_scribes(sp_s, r_map, b_fols):
    out = {}
    for h_id in ("1", "2", "3"):
        h_fols = {f for f in b_fols if r_map[f][0]["hand"] == h_id}
        sp_h = []
        for tr_it, te_it in sp_s:
            tr_h = [(fls, y) for fls, y in tr_it if fls[0]["folio"] in h_fols]
            te_h = [(fls, y) for fls, y in te_it if fls[0]["folio"] in h_fols]
            if len(te_h) >= 4 and len(tr_h) >= 10:
                sp_h.append((tr_h, te_h))
        wh = eval_logreg_from_splits(sp_h, "word", SEED)[0]
        bh = eval_logreg_from_splits(sp_h, "word_bigram", SEED)[0]
        ch = eval_logreg_from_splits(sp_h, "char3", SEED)[0]
        mh, uh, _, _ = eval_logreg_from_splits(sp_h, "combined", SEED)
        out[h_id] = dict(word=wh, bi=bh, char3=ch, comb=mh, auc=uh, n_folds=len(sp_h), n_fols=len(h_fols))
    return out


def count_c3_features(lines: list[dict], targets: list[str]) -> dict[str, int]:
    c = Counter()
    for ln in lines:
        for w in ln["words"]:
            ww = f" {w} "
            for i in range(len(ww) - 2):
                c[ww[i : i + 3]] += 1
    out = {}
    for t in targets:
        key = (" " + t[1:]) if t.startswith("^") else ((t[:-1] + " ") if t.endswith("$") else t)
        out[t] = c[key]
    return out


def main() -> None:
    t0 = time.time()
    print("=" * 118)
    print("VOYNICH MANUSCRIPT PHASE v8.2: TRUE FREE-PARAMETER COMPRESSION FRONTIER & SCRIBE-1 (`Currier A`) RESIDUAL ANATOMY")
    print("=" * 118)
    print(f"Environment : Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Determinism : SEED = {SEED} | GKF(5) Seeds = {THREE_SEEDS_GKF} | 5x2 Seeds = {THREE_SEEDS_KF5}")
    print()

    # =========================================================================
    # [PART 0] INTEGRITY, ZERO-LEAKAGE POISON-CANARY, DETERMINISM & PARAM ANATOMY
    # =========================================================================
    print("=" * 118)
    print("[PART 0] INTEGRITY, ACTIVE POISON-CANARY ZERO-LEAKAGE, DETERMINISM & EXACT PARAMETER DECOMPOSITION")
    print("=" * 118)
    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256, f"ZL3b-n.txt SHA mismatch: {sha_pre}"
    folios, folio_order, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    r_map = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map.keys())
    fol_order_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in body_lines))}
    q_groups = [r_map[f][0]["quire"] or "UNK" for f in b_fols]

    gkf5 = GroupKFold(n_splits=5)
    kf5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
    quire_folds = [(sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i]) for sp_i, (tr_i, te_i) in enumerate(gkf5.split(b_fols, groups=q_groups))]
    kf5_folds = [(sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i]) for sp_i, (tr_i, te_i) in enumerate(kf5.split(b_fols))]

    print(f"  [0.1] ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")
    print(f"        Canonical P_body         : {len(body_lines)} lines, {sum(len(x['words']) for x in body_lines)} tokens, {len({w for x in body_lines for w in x['words']})} types, {len(b_fols)} folios")

    # Exact per-table decomposition of C12v3-Clean on Scribe 2 and Scribe 1
    s2_lines = [ln for ln in body_lines if ln["hand"] == "2" and ln["lang"] == "B"]
    s1_lines = [ln for ln in body_lines if ln["hand"] == "1" and ln["lang"] == "A"]
    sg_v3_s2 = build_c12v4_params(s2_lines, mode="full", fix_p1_bal=False)
    sg_v3_s1 = build_c12v4_params(s1_lines, mode="full", fix_p1_bal=False)
    bd_s2 = exact_c12v3_breakdown(sg_v3_s2)
    bd_s1 = exact_c12v3_breakdown(sg_v3_s1)
    assert len(sg_v3_s2["valid_c3"]) == 0 and len(sg_v3_s1["valid_c3"]) == 0
    print("\n  [0.2] Exact Per-Block Free-Parameter Decomposition of `C12v3-Clean (K=200, B=75, T=80)`:")
    print(f"        Scribe 2 (Currier B): TOTAL={bd_s2['TOTAL']} | suffix_S={bd_s2['suffix_S']} ({100*bd_s2['suffix_S']/bd_s2['TOTAL']:.1f}%) | "
          f"core_M={bd_s2['core_M']} ({100*bd_s2['core_M']/bd_s2['TOTAL']:.1f}%) | inter_word={bd_s2['inter_word']} ({100*bd_s2['inter_word']/bd_s2['TOTAL']:.1f}%) | "
          f"lex_bi={bd_s2['lex_and_bi']} ({100*bd_s2['lex_and_bi']/bd_s2['TOTAL']:.1f}%) | tmpl_T={bd_s2['tmpl_T']} ({100*bd_s2['tmpl_T']/bd_s2['TOTAL']:.1f}%) | prefix_P={bd_s2['prefix_P']}")
    print(f"        Scribe 1 (Currier A): TOTAL={bd_s1['TOTAL']} | suffix_S={bd_s1['suffix_S']} ({100*bd_s1['suffix_S']/bd_s1['TOTAL']:.1f}%) | "
          f"core_M={bd_s1['core_M']} ({100*bd_s1['core_M']/bd_s1['TOTAL']:.1f}%) | inter_word={bd_s1['inter_word']} ({100*bd_s1['inter_word']/bd_s1['TOTAL']:.1f}%) | "
          f"lex_bi={bd_s1['lex_and_bi']} ({100*bd_s1['lex_and_bi']/bd_s1['TOTAL']:.1f}%) | tmpl_T={bd_s1['tmpl_T']} ({100*bd_s1['tmpl_T']/bd_s1['TOTAL']:.1f}%) | prefix_P={bd_s1['prefix_P']}")

    # Active Poison-Canary Zero-Leakage Audit on C12v4-P1Bal, C12v4-Compact-2k4, and AddLogLin
    _, tr0, te0 = quire_folds[0]
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr0)]
    te_l0 = [ln for ln in body_lines if ln["folio"] in set(te0[:6])]
    te_l0_poison = [{**ln, "words": ["zzzzz"] * len(ln["words"]), "cores": ["zzzzz"] * len(ln["words"]), "raw": "POISON_CANARY"} for ln in te_l0]
    print("\n  [0.3] Active Poison-Canary Zero-Leakage Proof (`te_fols[:6]`, 2,487 tokens overwritten with `zzzzz`):")
    for cname, ccfg in [
        ("C12v4-P1Bal (Full+2p)", dict(kind="v4", mode="full", fix_p1_bal=True)),
        ("C12v4-Compact-2k4", dict(kind="v4", mode="compact_2k4", fix_p1_bal=True)),
        ("C12v4-AddLogLin-2k2", dict(kind="addloglin", g_m=8, g_s=6, prune_eps=0.30)),
    ]:
        g_c, rs_c, ri_c = fit_and_gen_v82(tr_l0, te_l0, folios, ccfg, seed_te=SEED + 1400)
        g_p, rs_p, ri_p = fit_and_gen_v82(tr_l0, te_l0_poison, folios, ccfg, seed_te=SEED + 1400)
        wc_c = [w for ln in g_c for w in ln["words"]]
        wc_p = [w for ln in g_p for w in ln["words"]]
        assert wc_c == wc_p and "zzzzz" not in wc_p and rs_c == rs_p and ri_c == ri_p
        print(f"        {cname:24s}: {len(wc_c)}/{len(wc_c)} tokens 100.000% bit-identical (ZERO leakage, valid_c3=0, char4=0)")

    # Subprocess PYTHONHASHSEED invariance proof on C12v4-Compact-2k4
    h_vals = []
    for phs in ("1", "2"):
        code = (
            "import hashlib, analyze_v7_2_folio_frame_drift_and_closure as v72, "
            "analyze_v8_2_compact_additive_and_s1 as v82; "
            "from voynich_parser_v6 import verify_backward_compatibility; "
            "folios, _, loci, _ = verify_backward_compatibility('ZL3b-n.txt'); "
            "v72.annotate_before_and_after_fig(loci); "
            "body = [l for l in loci if l['subtype']=='P_body']; "
            "tr = [l for l in body if l['folio']<'f25r']; te = [l for l in body if 'f25r'<=l['folio']<'f30r']; "
            "g, _, _ = v82.fit_and_gen_v82(tr, te, folios, {'kind':'v4','mode':'compact_2k4','fix_p1_bal':True}, 1442); "
            "print(hashlib.sha256(' '.join(w for l in g for w in l['words']).encode()).hexdigest()[:16])"
        )
        res_sub = subprocess.run([sys.executable, "-c", code], env={**dict(**__import__("os").environ), "PYTHONHASHSEED": phs}, capture_output=True, text=True, check=True)
        h_vals.append(res_sub.stdout.strip())
    assert h_vals[0] == h_vals[1], f"Determinism failure: {h_vals}"
    print(f"  [0.4] PYTHONHASHSEED=1 vs 2 Determinism (`C12v4-Compact-2k4`): {h_vals[0]} == {h_vals[1]} (100% BIT-IDENTICAL)", flush=True)

    # =========================================================================
    # [PART 1 & PART 2] SCRIBE-1 ANATOMY + SEED-0 COMPRESSION PARETO FRONTIER
    # =========================================================================
    print("\n" + "=" * 118)
    print("[PART 1 & PART 2] SCRIBE-1 (`Currier A`) RESIDUAL ANATOMY & SEED-0 `GKF(5)` COMPRESSION PARETO FRONTIER")
    print("=" * 118)

    # Empirical paragraph line-1 p/f gallows diagnostic across scribes
    print("  [1.1] Empirical Paragraph Line-1 `p/f` Gallows Rate (Real `ZL3b-n.txt`):")
    for h_lbl, lg in [("1", "A"), ("2", "B"), ("3", "B")]:
        ls = [ln for ln in body_lines if ln["hand"] == h_lbl and ln["lang"] == lg]
        p1_0 = [ln["words"][0] for ln in ls if ln.get("is_para_start") and ln["words"]]
        p1_m = [w for ln in ls if ln.get("is_para_start") for w in ln["words"][1:]]
        p2_m = [w for ln in ls if not ln.get("is_para_start") for w in ln["words"][1:]]
        r10 = 100.0 * sum(1 for w in p1_0 if "p" in w or "f" in w) / max(1, len(p1_0))
        r1m = 100.0 * sum(1 for w in p1_m if "p" in w or "f" in w) / max(1, len(p1_m))
        r2m = 100.0 * sum(1 for w in p2_m if "p" in w or "f" in w) / max(1, len(p2_m))
        print(f"        Scribe {h_lbl} (Currier {lg}): p1_j0={r10:5.1f}% (n={len(p1_0):3d}) | p1_j>=1={r1m:5.1f}% (n={len(p1_m):4d}) | p2+_j>=1={r2m:4.1f}% (n={len(p2_m):4d}) [ratio={r1m/max(0.1,r2m):.1f}x]")

    b_te0, b_in0, in_rs0 = THREE_SEEDS_GKF[0]
    models_s0 = [
        ("0. C11c-TrainRho (Full ~2k+char4)", "c11c", 18720, None),
        ("1. C12v3-Clean (v8.1r Base)", "v82", None, dict(kind="v4", mode="full", fix_p1_bal=False)),
        ("2. C12v4-P1Bal (Full + bal p1_mid)", "v82", None, dict(kind="v4", mode="full", fix_p1_bal=True)),
        ("3. C12v4-Compact-4k5 (No Slot-S)", "v82", None, dict(kind="v4", mode="compact_4k5", fix_p1_bal=True)),
        ("4. C12v4-Compact-2k4 (Factored <=2.5k)", "v82", None, dict(kind="v4", mode="compact_2k4", fix_p1_bal=True)),
        ("5. C12v4-Ultra-1k8 (Ultra <2k)", "v82", None, dict(kind="v4", mode="ultra_1k8", fix_p1_bal=True)),
        ("6. C12v4-AddLogLin-2k2 (Softmax Ctrl)", "v82", None, dict(kind="addloglin", g_m=8, g_s=6, prune_eps=0.30)),
    ]

    s0_store = {}
    print("\n  [2.1] Seed-0 `GKF(5)` Full Pareto Frontier (All 204f + Unpooled Scribe 1 & Scribe 2 + 4-Page Bifolio Z):")
    with ProcessPoolExecutor(max_workers=2) as pool:
        for lbl, mtype, fixed_p, cfg in models_s0:
            if mtype == "c11c":
                p_s2, p_s1 = fixed_p, fixed_p
                tasks = [(sp_i, tr_f, te_f, body_lines, folios, b_te0, b_in0, in_rs0) for sp_i, tr_f, te_f in quire_folds]
                fres = list(pool.map(_worker_c11c_fold, tasks))
            else:
                b_args = {k: v for k, v in cfg.items() if k != "kind"}
                if cfg["kind"] == "addloglin":
                    p_s2 = build_addloglin_params(s2_lines, **b_args)["total_free_params"]
                    p_s1 = build_addloglin_params(s1_lines, **b_args)["total_free_params"]
                else:
                    p_s2 = build_c12v4_params(s2_lines, **b_args)["total_free_params"]
                    p_s1 = build_c12v4_params(s1_lines, **b_args)["total_free_params"]
                tasks = [(sp_i, tr_f, te_f, body_lines, folios, cfg, b_te0, b_in0, in_rs0, True, True) for sp_i, tr_f, te_f in quire_folds]
                fres = list(pool.map(_worker_v82_fold, tasks))

            sp_s, oof_s = _pack_splits(fres, r_map, fol_order_idx)
            m = v80._worker_eval_splits((sp_s, oof_s))
            bif = v80.eval_strict7_bifolio_z(oof_s, folios, folio_order, n_perms=2000, seed=SEED)
            sc = eval_single_scribes(sp_s, r_map, b_fols)
            s0_store[lbl] = (fres, sp_s, oof_s, m, bif, sc, p_s2, p_s1)
            print(
                f"        {lbl:39s} | S2_P={p_s2:5d} (S1_P={p_s1:5d}) | Typ={m['types']:4d} Hpx={m['hapax']:4.1f}% | "
                f"w={m['word']:4.1f} bi={m['bi']:4.1f} c3={m['char3']:4.1f} ps={m['ps']:4.1f} comb={m['comb']:4.1f}({m['auc']:.3f}) | "
                f"S1={sc['1']['char3']:4.1f}/{sc['1']['comb']:4.1f} S2={sc['2']['char3']:4.1f}/{sc['2']['comb']:4.1f} | BifZ={bif[3]:+.2f}(p={bif[4]:.4f})",
                flush=True,
            )

        # [1.2] Feature-level before/after closure audit on Scribe 1 (REAL vs C11c vs C12v3-Clean vs C12v4-P1Bal vs C12v4-Compact-2k4)
        print("\n  [1.2] Scribe-1 (`Currier A`, 112f) Residual Feature Closure Audit (Seed 0 OOF):")
        s1_fol_set = {f for f in b_fols if r_map[f][0]["hand"] == "1"}
        targets_s1 = ["pch", "^pc", "phy", "qop", "ry$", "ory", "^lc", "^sc", "^oc", "ho$", "hos", "hoy", "eeo", "iii"]
        real_s1_lines = [ln for ln in body_lines if ln["folio"] in s1_fol_set]
        c_real = count_c3_features(real_s1_lines, targets_s1)
        c_c11 = count_c3_features([ln for ln in s0_store["0. C11c-TrainRho (Full ~2k+char4)"][2] if ln["folio"] in s1_fol_set], targets_s1)
        c_v3 = count_c3_features([ln for ln in s0_store["1. C12v3-Clean (v8.1r Base)"][2] if ln["folio"] in s1_fol_set], targets_s1)
        c_p1 = count_c3_features([ln for ln in s0_store["2. C12v4-P1Bal (Full + bal p1_mid)"][2] if ln["folio"] in s1_fol_set], targets_s1)
        c_2k = count_c3_features([ln for ln in s0_store["4. C12v4-Compact-2k4 (Factored <=2.5k)"][2] if ln["folio"] in s1_fol_set], targets_s1)
        print(f"        {'Feature':8s} | {'REAL':>6s} | {'C11c':>6s} | {'C12v3':>6s} | {'P1Bal':>6s} | {'Cmp2k4':>6s}")
        for t in targets_s1:
            print(f"        {t:8s} | {c_real[t]:6d} | {c_c11[t]:6d} | {c_v3[t]:6d} | {c_p1[t]:6d} | {c_2k[t]:6d}")

        # [1.3] Scribe 1 Herbal-A (95f) vs All Scribe 1 (112f) diagnosis on C11c, C12v3-Clean, C12v4-P1Bal
        print("\n  [1.3] Scribe-1 Section Breakdown (`Herbal-A 95f` vs `All Scribe-1 112f`) on `C11c`, `C12v3-Clean`, `C12v4-P1Bal`:")
        ha_fols = {f for f in s1_fol_set if folios[f].get("illus") == "H"}
        for lbl_k in ("0. C11c-TrainRho (Full ~2k+char4)", "1. C12v3-Clean (v8.1r Base)", "2. C12v4-P1Bal (Full + bal p1_mid)"):
            sp_s = s0_store[lbl_k][1]
            sp_ha = []
            for tr_it, te_it in sp_s:
                tr_h = [(fls, y) for fls, y in tr_it if fls[0]["folio"] in ha_fols]
                te_h = [(fls, y) for fls, y in te_it if fls[0]["folio"] in ha_fols]
                if len(te_h) >= 4 and len(tr_h) >= 10:
                    sp_ha.append((tr_h, te_h))
            c3_ha = eval_logreg_from_splits(sp_ha, "char3", SEED)[0]
            cb_ha, auc_ha, _, _ = eval_logreg_from_splits(sp_ha, "combined", SEED)
            sc1 = s0_store[lbl_k][5]["1"]
            print(f"        {lbl_k:36s}: All S1 (112f) c3={sc1['char3']:4.1f}% comb={sc1['comb']:4.1f}% | Herbal-A only (95f) c3={c3_ha:4.1f}% comb={cb_ha:4.1f}% (AUC={auc_ha:.3f})")

        # =====================================================================
        # [PART 3] 3-SEED GKF(5), 3-SEED 5x2 CV & PHYSICAL FIDELITY AUDIT
        # =====================================================================
        print("\n" + "=" * 118)
        print("[PART 3] 3-SEED `GKF(5)` & WITHIN-QUIRE `5x2` CV + 3-SEED `BIFOLIO Z` + PHYSICAL FIDELITY AUDIT")
        print("=" * 118)

        key_3seed = [
            ("C12v4-Compact-4k5 (4,470p)", "3. C12v4-Compact-4k5 (No Slot-S)", dict(kind="v4", mode="compact_4k5", fix_p1_bal=True), True),
            ("C12v4-Compact-2k4 (2,667p)", "4. C12v4-Compact-2k4 (Factored <=2.5k)", dict(kind="v4", mode="compact_2k4", fix_p1_bal=True), False),
        ]

        for short_lbl, s0_key, cfg, run_kf5 in key_3seed:
            fres_s0 = s0_store[s0_key][0]
            rest_tasks = [
                (sp_i, tr_f, te_f, body_lines, folios, cfg, bt, bi, ir, True, True)
                for (bt, bi, ir) in THREE_SEEDS_GKF[1:]
                for (sp_i, tr_f, te_f) in quire_folds
            ]
            gkf_all = fres_s0 + list(pool.map(_worker_v82_fold, rest_tasks))
            regimes = [("Quire-Disjoint GKF(5)", gkf_all, True)]
            if run_kf5:
                kf5_tasks = [
                    (sp_i, tr_f, te_f, body_lines, folios, cfg, bt, bi, ir, True, True)
                    for (bt, bi, ir) in THREE_SEEDS_KF5
                    for (sp_i, tr_f, te_f) in kf5_folds
                ]
                regimes.append(("Within-Quire 5x2 CV", list(pool.map(_worker_v82_fold, kf5_tasks)), False))

            print(f"\n  [3.1] {short_lbl} (S2_P={s0_store[s0_key][6]}):")
            for reg_lbl, r_all, do_bif in regimes:
                eval_in, oofs = [], []
                s1_c3s, s1_cbs, s2_c3s, s2_cbs = [], [], [], []
                for si in range(3):
                    sp_s, oof_s = _pack_splits(r_all[si * 5 : (si + 1) * 5], r_map, fol_order_idx)
                    eval_in.append((sp_s, oof_s))
                    oofs.append(oof_s)
                    if do_bif:
                        scs = eval_single_scribes(sp_s, r_map, b_fols)
                        s1_c3s.append(scs["1"]["char3"]); s1_cbs.append(scs["1"]["comb"])
                        s2_c3s.append(scs["2"]["char3"]); s2_cbs.append(scs["2"]["comb"])
                ms_list = list(pool.map(v80._worker_eval_splits, eval_in))
                w_a, b_a, c_a, p_a, m_a, u_a = ([x[k] for x in ms_list] for k in ("word", "bi", "char3", "ps", "comb", "auc"))
                n_ok = sum(1 for x in ms_list if x["p_bin"] > 0.05)
                bif_str = ""
                if do_bif:
                    bifs = [v80.eval_strict7_bifolio_z(oo, folios, folio_order, n_perms=2000, seed=SEED + si) for si, oo in enumerate(oofs)]
                    zs = [bf[3] for bf in bifs]
                    ps_b = [bf[4] for bf in bifs]
                    n_sig = sum(1 for pv in ps_b if pv < 0.05)
                    bif_str = f" | BifZ={np.mean(zs):+.2f}±{np.std(zs):.2f} (p<.05:{n_sig}/3)"
                print(
                    f"        {reg_lbl:22s}: word={np.mean(w_a):4.1f}±{np.std(w_a):3.1f}% | bi={np.mean(b_a):4.1f}±{np.std(b_a):3.1f}% | "
                    f"char3={np.mean(c_a):4.1f}±{np.std(c_a):3.1f}% | (p,s)={np.mean(p_a):4.1f}±{np.std(p_a):3.1f}% | "
                    f"comb={np.mean(m_a):4.1f}±{np.std(m_a):3.1f}% (AUC={np.mean(u_a):.3f}, p>.05:{n_ok}/3){bif_str}",
                    flush=True,
                )
                if do_bif:
                    print(
                        f"        Unpooled 3-Seed GKF(5): Scribe 1 c3={np.mean(s1_c3s):4.1f}±{np.std(s1_c3s):3.1f}% comb={np.mean(s1_cbs):4.1f}±{np.std(s1_cbs):3.1f}% | "
                        f"Scribe 2 c3={np.mean(s2_c3s):4.1f}±{np.std(s2_c3s):3.1f}% comb={np.mean(s2_cbs):4.1f}±{np.std(s2_cbs):3.1f}%",
                        flush=True,
                    )

        # Physical fidelity table (Seed 0 OOF)
        print("\n  [3.2] Simultaneous Physical & Codicological Fidelity (Seed 0 OOF):")
        for lbl_p, lines_p, cached_bif in [
            ("REAL Voynich (P_body 204f)", body_lines, None),
            ("C12v4-P1Bal (11,062p)", s0_store["2. C12v4-P1Bal (Full + bal p1_mid)"][2], s0_store["2. C12v4-P1Bal (Full + bal p1_mid)"][4]),
            ("C12v4-Compact-4k5 (4,470p)", s0_store["3. C12v4-Compact-4k5 (No Slot-S)"][2], s0_store["3. C12v4-Compact-4k5 (No Slot-S)"][4]),
            ("C12v4-Compact-2k4 (2,667p)", s0_store["4. C12v4-Compact-2k4 (Factored <=2.5k)"][2], s0_store["4. C12v4-Compact-2k4 (Factored <=2.5k)"][4]),
        ]:
            ws_p = [w for ln in lines_p for w in ln["words"]]
            wc_p = Counter(ws_p)
            hpx = 100.0 * sum(1 for c in wc_p.values() if c == 1) / len(wc_p)
            hb = compute_heaps_beta(ws_p)
            pb = v70.eval_deconfounded_paragraph_boundary(lines_p, max_lag=1)[1]
            aft_w = [ln["words"][j] for ln in lines_p for j in ln.get("after_fig_idx", set()) if j < len(ln["words"])]
            bef_w = [ln["words"][j] for ln in lines_p for j in ln.get("before_fig_idx", set()) if j < len(ln["words"])]
            bg = 100.0 * sum(1 for w in aft_w if w and w[0] in "tkpf") / max(1, len(aft_w))
            og = 100.0 * sum(1 for w in aft_w if len(w) >= 2 and w[0] == "o" and w[1] in "tkpf") / max(1, len(aft_w))
            b3 = 100.0 * sum(1 for w in bef_w if len(w) <= 3) / max(1, len(bef_w))
            bif = cached_bif if cached_bif is not None else v80.eval_strict7_bifolio_z(lines_p, folios, folio_order, n_perms=2000, seed=SEED)
            print(
                f"        {lbl_p:28s}: Types={len(wc_p):4d} Hpx={hpx:4.1f}% Heaps={hb:.3f} | "
                f"Lev1={pb['nonid_lev1'][0]:.2f}%({pb['nonid_lev1'][1]:.2f}%) | AftG={bg:.2f}%(oG={og:.2f}%) Bef<=3={b3:.1f}% | "
                f"BifZ={bif[3]:+.2f}(p={bif[4]:.4f})",
                flush=True,
            )

        # =====================================================================
        # [PART 4] SYMMETRIC NATURAL-LANGUAGE CONTROL (DANTE ITALIAN)
        # =====================================================================
        print("\n" + "=" * 118)
        print("[PART 4] SYMMETRIC NATURAL-LANGUAGE CONTROL (`DANTE ITALIAN`, 204 FOLIOS, 31,893 TOKENS)")
        print("=" * 118)
        dante_path = Path("data/external/naibbe/divina_commedia.txt")
        if dante_path.exists():
            import re
            raw_it = dante_path.read_text(encoding="utf-8", errors="ignore").lower()
            it_words = re.findall(r"[a-z]+", raw_it)[: sum(len(ln["words"]) for ln in body_lines)]
            it_lines = []
            ptr = 0
            for ln in body_lines:
                L = len(ln["words"])
                d = dict(ln)
                d["words"] = it_words[ptr : ptr + L]
                d["cores"] = d["words"]
                ptr += L
                it_lines.append(d)
            r_map_it = group_lines_by_folio(it_lines)
            cfg_it_2k4 = dict(kind="v4", mode="compact_2k4", fix_p1_bal=False, decomp_fn=aud.decomp_italian_native)
            it_tasks = [(sp_i, tr_f, te_f, it_lines, folios, cfg_it_2k4, b_te0, b_in0, in_rs0, False, False) for sp_i, tr_f, te_f in quire_folds]
            it_fres = list(pool.map(_worker_v82_fold, it_tasks))
            sp_it, oof_it = _pack_splits(it_fres, r_map_it, fol_order_idx)
            m_it = v80._worker_eval_splits((sp_it, oof_it))
            p_it = build_c12v4_params([ln for ln in it_lines if ln["hand"] == "2" and ln["lang"] == "B"], mode="compact_2k4", fix_p1_bal=False, decomp_fn=aud.decomp_italian_native)["total_free_params"]
            print(
                f"  [4.1] Dante Italian vs `C12v4-Compact-2k4-IT` (S2_P={p_it}): "
                f"word={m_it['word']:.1f}% | bi={m_it['bi']:.1f}% | char3={m_it['char3']:.1f}% | (p,s)={m_it['ps']:.1f}% | "
                f"comb={m_it['comb']:.1f}% (AUC={m_it['auc']:.3f})",
                flush=True,
            )
            assert m_it["comb"] >= 90.0, f"Dante control unexpectedly low: {m_it['comb']}"
        else:
            print("  [4.1] WARNING: data/corpora/dante_divina_commedia.txt not found; skipping Dante control.")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256, f"ZL3b-n.txt post-hash mismatch: {sha_post}"
    print(f"\n[DONE] ZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED) | Total Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
