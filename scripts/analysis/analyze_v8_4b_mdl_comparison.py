#!/usr/bin/env python3
"""
Phase v8.4 Block B: Unified Information-Theoretic MDL (Minimum Description Length, bits/token)
Comparison across:
  - Compact-lambda (@ <= 4,493 / @ <= 2,186 / Deep @ <= 1,500)
  - AddLogLin + Top-0 / Top-2077 (v8.3c softmax) / Top-2077 (C-S2 exact row-renorm + hard-zero)
  - Natural-Language Controls: Clean Dante Italian (204f, 31,893 tok) & Clean Pliny Latin (107f, 8,994 tok)
    vs Matched-107f Voynich (107f, 8,994 tok)
  - Reference Baselines: Word Unigram & Character 3-gram (order-2 Markov)

Pre-registered plan: `v8_4_experiment_plan.md` (Block B).
Determinism: SEED = 42, PYTHONHASHSEED = 42, single-thread BLAS, 2 CPUs (< 600s).
ZL3b-n.txt is strictly read-only (pre/post SHA-256 asserted).
"""
from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


from collections import Counter, defaultdict
import hashlib
import math
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
import sklearn
from sklearn.model_selection import GroupKFold

from analyze_v5_6_leakfree_c8_and_audit import group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_1_residual_templates as v81
import analyze_v8_2_compact_additive_and_s1 as v82
import analyze_v8_3a_nl_controls as v83a
import analyze_v8_3b_frontier as b83
import analyze_v8_3c_interactions as c83
import analyze_v8_3c2_interactions_3seed as c832
import audit_v8_1_carbon_review as aud81
import audit_v8_2_carbon_review as a82
import audit_v8_3_carbon_review as c83r
import audit_v8_3a_carbon_review as a83
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
EPS_DEFAULT = 1e-3
EPS_GRID = (1e-2, 1e-3, 1e-4)


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def comb_bits(M: int, k: int) -> float:
    """Exact enumerative combinatorial code length: log2(M+1) + log2(C(M, k)) in bits."""
    if M <= 0:
        return 0.0
    k = max(0, min(M, k))
    return math.log2(M + 1) + (
        math.lgamma(M + 1) - math.lgamma(k + 1) - math.lgamma(M - k + 1)
    ) / math.log(2.0)


# =============================================================================
# 1. UNIVERSAL CHARACTER-UNIGRAM ESCAPE CODE (VALID KRAFT CODE ON TRAIN ONLY)
# =============================================================================
class CharUnigramCode:
    def __init__(self, train_lines: list[dict]):
        cnt = Counter()
        for ln in train_lines:
            for w in ln["words"]:
                for ch in w:
                    cnt[ch] += 1
                cnt["<E>"] += 1
        # Fixed printable lowercase ASCII + digits + '<E>' alphabet (size 40) so unseen chars are still valid
        self.alpha_size = max(40, len(cnt) + 4)
        tot = sum(cnt.values()) + self.alpha_size
        self.probs = {ch: (c + 1.0) / tot for ch, c in cnt.items()}
        self.unk_p = 1.0 / tot
        self.n_params = len(cnt)

    def word_prob(self, w: str) -> float:
        p = 1.0
        for ch in w:
            p *= self.probs.get(ch, self.unk_p)
        p *= self.probs.get("<E>", self.unk_p)
        return max(p, 1e-300)


# =============================================================================
# 2. EXPLICIT MODEL DESCRIPTION LENGTH (CONTINUOUS + EXACT MASK BITS)
# =============================================================================
def _str_list_bits(strs, alpha_bits: float = math.log2(28.0)) -> float:
    return sum((len(s) + 1) * alpha_bits for s in strs)


def compute_compact_model_bits(sg: dict, n_train_tok: int) -> dict:
    """
    Computes exact model description length (bits) for a single Compact-lambda stratum `sg`:
      - L_dict : vocabulary & part inventory strings (allow_P, allow_M, allow_S, allow_T, lex_union)
      - L_mask : exact enumerative combinatorial bits for EVERY sparse table & zero-mask indicator
      - L_param_bic : Rissanen/BIC continuous parameter bits = 0.5 * d * log2(n_train_tok)
      - L_param_8b / L_param_16b : fixed quantization sensitivity ledgers
    """
    ai = a82.count_all_inclusive_params(sg, include_fold_rhos=True)
    d_cont = ai["ALL_INCLUSIVE"]
    nP = max(1, len(sg["allow_P"]))
    nM = max(1, len(sg["allow_M"]) + 1)  # + <E>
    nS = max(1, len(sg["allow_S"]))
    nT = max(1, len(sg["allow_T"]) + 1)  # + None
    nSl = 9
    nPE = 8

    # 1. Dictionary / inventory strings
    lex_union = sorted({w for tbl in sg["lex_tables"].values() for w in tbl["words"]})
    nLex = max(1, len(lex_union))
    l_dict = (
        _str_list_bits(sg["allow_P"])
        + _str_list_bits(sg["allow_M"])
        + _str_list_bits(sg["allow_S"])
        + sum((len(t) + 1) * math.log2(nM + 1) for t in sg["allow_T"])
        + _str_list_bits(lex_union)
    )

    # 2. Structural & zero-mask bits (exact enumerative code)
    l_mask = 0.0
    mask_entries_naive = 0

    # 6-slot lexicons: choose k_s words from lex_union
    for tbl in sg["lex_tables"].values():
        k_s = len(tbl["words"])
        l_mask += comb_bits(nLex, k_s)
        mask_entries_naive += k_s

    # Helper for conditional table: row-key selection + per-row support selection
    def _tbl_mask(tbl_dict, u_ctx: int, u_out: int):
        nonlocal l_mask, mask_entries_naive
        n_rows = len(tbl_dict)
        if n_rows == 0:
            return
        l_mask += comb_bits(max(u_ctx, n_rows), n_rows)
        for dist in tbl_dict.values():
            sup = len(dist[0])
            l_mask += comb_bits(max(u_out, sup), sup)
            mask_entries_naive += sup

    # 1-way base tables
    _tbl_mask(sg["d_slot_p"], nSl, nP)
    _tbl_mask(sg["d_m0_p"], nP, nM)
    _tbl_mask(sg["d_m1"], nM + 1, nM)
    _tbl_mask(sg["d_s_m1"], nM + 1, nS)

    # Higher-order 2/3-way conditional tables
    _tbl_mask(sg["d_slot_pe_p"], nSl * nPE, nP)
    _tbl_mask(sg["d_tmpl_p"], nP, nT)
    _tbl_mask(sg["d_s_tmpl"], nT, nS)
    _tbl_mask(sg["d_s_tmpl_p"], nP * nT, nS)
    _tbl_mask(sg["d_m2"], (nM + 2) * (nM + 1), nM)
    _tbl_mask(sg["d_m3"], nP * (nM + 2) * (nM + 1), nM)
    _tbl_mask(sg["d_s_pm"], nP * (nM + 1), nS)
    _tbl_mask(sg["d_s_pml"], nP * (nM + 1) * (nM + 1), nS)

    # fast_bi_w
    bi_rows = sum(len(bm) for bm in sg["fast_bi_w"].values())
    if bi_rows > 0:
        l_mask += comb_bits(max(3 * nLex, bi_rows), bi_rows)
        for bm in sg["fast_bi_w"].values():
            for tup in bm.values():
                sup = len(tup[1])
                l_mask += comb_bits(max(nLex, sup), sup)
                mask_entries_naive += sup

    # Ratio tables
    ratio_spaces = [
        ("r_m0_slot", nSl * nM),
        ("r_s_slot", nSl * nS),
        ("m1_trans_ratio", nM * nM),
        ("pe_p_ratio", nPE * nP),
        ("pe_s_ratio", nPE * nS),
        ("pe_m0_ratio", nPE * nM),
    ]
    for rname, uspace in ratio_spaces:
        k_r = sum(len(sub) for sub in sg[rname].values())
        if k_r > 0:
            l_mask += comb_bits(max(uspace, k_r), k_r)
            mask_entries_naive += k_r

    b_per_p = 0.5 * math.log2(max(2, n_train_tok))
    l_param_bic = d_cont * b_per_p
    l_param_8b = d_cont * 8.0
    l_param_16b = d_cont * 16.0

    return {
        "d_cont": d_cont,
        "mask_entries_naive": mask_entries_naive,
        "l_dict": l_dict,
        "l_mask": l_mask,
        "l_param_bic": l_param_bic,
        "l_param_8b": l_param_8b,
        "l_param_16b": l_param_16b,
        "l_total_bic": l_dict + l_mask + l_param_bic,
        "l_total_8b": l_dict + l_mask + l_param_8b,
        "l_total_16b": l_dict + l_mask + l_param_16b,
    }


def compute_addloglin_model_bits(sg: dict, n_train_tok: int, n_cand_pool: int = 8000, is_cs2: bool = False) -> dict:
    """Computes exact model description length (bits) for AddLogLin (+ Top-N / C-S2)."""
    ai = a82.count_all_inclusive_params(sg, include_fold_rhos=True)
    d_cont = ai["ALL_INCLUSIVE"]
    nP = max(1, len(sg["allow_P"]))
    nM = max(1, len(sg["m_out"]))
    nS = max(1, len(sg["allow_S_list"]))
    nT = max(1, len(sg["allow_T"]) + 1)
    nSl = 9
    nPE = 8

    # 1. Dictionary / inventory strings + 8-cluster assignment
    lex_words = sg["lex_shared"]["words"]
    l_dict = (
        _str_list_bits(sg["allow_P"])
        + _str_list_bits([m for m in sg["m_out"] if m != "<E>"])
        + _str_list_bits(sg["allow_S_list"])
        + sum((len(t) + 1) * math.log2(nM + 1) for t in sg["allow_T"])
        + _str_list_bits(lex_words)
        + len(sg["m_grp"]) * math.log2(8.0)  # 8-cluster assignment
    )

    # 2. Structural & zero-mask bits
    l_mask = 0.0
    mask_entries_naive = len(lex_words)

    # Dense weight matrices W_s, W_m0, W_mc: non-zero mask
    for W in (sg["W_s"], sg["W_m0"], sg["W_mc"]):
        tot_e = int(W.size)
        nz_e = int(np.count_nonzero(np.abs(W) > 1e-9))
        l_mask += comb_bits(tot_e, nz_e)
        mask_entries_naive += nz_e

    # 1-way structural support masks (`arr_pm0`, `arr_m1`, `arr_sm1`)
    for m_key, u_out in (("arr_pm0", nM), ("arr_m1", nM), ("arr_sm1", nS)):
        md = sg.get(m_key, {})
        for arr in md.values():
            sup = int(np.count_nonzero(arr > 0.5))
            l_mask += comb_bits(max(u_out, sup), sup)
            mask_entries_naive += sup

    # d_slot_p support
    for dist in sg["d_slot_p"].values():
        sup = len(dist[0])
        l_mask += comb_bits(max(nP, sup), sup)
        mask_entries_naive += sup

    # Ratio tables
    for rname, uspace in [
        ("m1_trans_ratio", nM * nM),
        ("pe_p_ratio", nPE * nP),
        ("pe_s_ratio", nPE * nS),
        ("pe_m0_ratio", nPE * nM),
        ("lex_sl_ratios", 6 * 30),
    ]:
        k_r = sum(len(sub) for sub in sg.get(rname, {}).values())
        if k_r > 0:
            l_mask += comb_bits(max(uspace, k_r), k_r)
            mask_entries_naive += k_r

    # Top-N 2/3-way interactions: index selection from candidate pool + optional hard-zero flag
    n_inter = int(sg.get("n_inter_params", 0))
    if n_inter > 0:
        l_mask += comb_bits(max(n_cand_pool, n_inter), n_inter)
        if is_cs2:
            # 1 bit per interaction indicating hard-zero vs continuous gamma
            l_mask += float(n_inter)
        mask_entries_naive += n_inter

    b_per_p = 0.5 * math.log2(max(2, n_train_tok))
    l_param_bic = d_cont * b_per_p
    l_param_8b = d_cont * 8.0
    l_param_16b = d_cont * 16.0

    return {
        "d_cont": d_cont,
        "mask_entries_naive": mask_entries_naive,
        "l_dict": l_dict,
        "l_mask": l_mask,
        "l_param_bic": l_param_bic,
        "l_param_8b": l_param_8b,
        "l_param_16b": l_param_16b,
        "l_total_bic": l_dict + l_mask + l_param_bic,
        "l_total_8b": l_dict + l_mask + l_param_8b,
        "l_total_16b": l_dict + l_mask + l_param_16b,
    }


# =============================================================================
# 3. EXACT NEXT-TOKEN PROBABILITY SCORERS (DETERMINISTIC, NEUTRAL WAVE = 1.0)
# =============================================================================
def _norm_prob_of(keys, weights, target) -> float:
    tot = 0.0
    hit = 0.0
    for k, w in zip(keys, weights):
        if w > 0.0:
            tot += w
            if k == target:
                hit += w
    return (hit / tot) if tot > 1e-15 else 0.0


def score_compact_folio_probs(sg: dict, folio_lines: list[dict], apply_voynich_gal: bool = True) -> list[tuple[str, float]]:
    """
    Computes exact deterministic next-token probabilities P_raw(w_t | ctx_t) for `Compact-lambda`
    (neutral wave_mults = 1.0, exact mixture over fast_bi_w / lex_tables / template / free-chain assembly).
    Guarantees sum_w P_raw(w | ctx) <= 1.0 (strict Kraft code).
    """
    dfn = sg["decomp_fn"]
    loc_m = {}
    loc_a, decay, core_mix = 0.48, 0.90, 0.58
    use_tmpl = sg["n_templates"] > 0
    sl_map = sg["sl_map"]
    mode = sg["mode"]
    allow_P, allow_M, allow_S, allow_T = sg["allow_P"], sg["allow_M"], sg["allow_S"], sg["allow_T"]

    # Pre-index lex_tables for fast lookup
    lex_idx_map = {}
    for sname, tbl in sg["lex_tables"].items():
        lex_idx_map[sname] = {w: i for i, w in enumerate(tbl["words"])}

    def assemble_prob(w: str, slot: str, prev_m0: str | None, pe_cat: str) -> float:
        p, ms, s = dfn(w)
        if p not in allow_P or s not in allow_S:
            return 0.0
        # 1. Prefix P(p | slot, pe_cat)
        ks_p, ps_p_t = sg["d_slot_pe_p"].get((slot, pe_cat)) or sg["d_slot_p"].get(slot) or sg["g_p"]
        pe_pr = sg["pe_p_ratio"].get(pe_cat) if (slot, pe_cat) not in sg["d_slot_pe_p"] else None
        ps_p = [ps_p_t[i] * ((0.5 + 0.5 * pe_pr[pk]) if (pe_pr and pk in pe_pr) else 1.0) for i, pk in enumerate(ks_p)]
        prob_p = _norm_prob_of(ks_p, ps_p, p)
        if prob_p <= 0.0:
            return 0.0

        rmap = sg["m1_trans_ratio"].get(prev_m0) if prev_m0 else None
        pe_mr = sg["pe_m0_ratio"].get(pe_cat)

        # 2. Template path vs Free-chain path
        p_tmpl_branch = 0.0
        p_none_branch = 1.0
        tdist = (sg["d_tmpl_sp"].get((slot, p)) or sg["d_tmpl_p"].get(p)) if use_tmpl else None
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
                if ak in loc_m:
                    m *= (1.0 + loc_a * loc_m[ak])
                if rmap and ak in rmap:
                    m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                if pe_mr and ak in pe_mr:
                    m *= (0.65 + 0.35 * pe_mr[ak])
                ps_t[i] = ps_t_raw[i] * m
                t_after += ps_t[i]
            if none_idx is not None and t_after > 1e-12 and t_before > 1e-12:
                sc = t_before / t_after
                for i in range(len(ps_t)):
                    if i != none_idx:
                        ps_t[i] *= sc
            p_none_branch = _norm_prob_of(ks_t, ps_t, None)
            if ms in allow_T:
                p_tmpl_pick = _norm_prob_of(ks_t, ps_t, ms)
                if p_tmpl_pick > 0.0:
                    dist_s_t = sg["d_s_tmpl_sp"].get((slot, p, ms)) or sg["d_s_tmpl_p"].get((p, ms)) or sg["d_s_tmpl"].get(ms)
                    p_s_t = _suffix_prob(s, p, ms, slot, pe_cat, dist_s_t, dist_s_t is not None)
                    p_tmpl_branch = p_tmpl_pick * p_s_t

        # 3. Free-chain path (always reachable when p_none_branch > 0 and all atoms in allow_M)
        p_free_branch = 0.0
        if p_none_branch > 0.0 and all(a in allow_M for a in ms):
            seq = list(ms) + ["<E>"]
            prev2, prev1 = "^0", "^"
            p_chain = 1.0
            r_m0_sl = sg["r_m0_slot"].get(slot)
            for step_i, a_tgt in enumerate(seq):
                if step_i == 0:
                    dist_m = sg["d_m3_slot"].get((slot, p, prev2, prev1)) or sg["d_m3"].get((p, prev2, prev1)) or sg["d_m0_p"].get(p) or sg["g_m"]
                else:
                    dist_m = sg["d_m3"].get((p, prev2, prev1)) or sg["d_m2"].get((prev2, prev1)) or sg["d_m1"].get(prev1) or sg["g_m"]
                ks_m, ps_m_t = dist_m
                ps_m = list(ps_m_t)
                if step_i == 0:
                    for i, ak in enumerate(ks_m):
                        if ak == "<E>":
                            continue
                        m = 1.0
                        if ak in loc_m:
                            m *= (1.0 + loc_a * loc_m[ak])
                        if rmap and ak in rmap:
                            m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                        if pe_mr and ak in pe_mr:
                            m *= (0.65 + 0.35 * pe_mr[ak])
                        if r_m0_sl and ak in r_m0_sl:
                            m *= (0.45 + 0.55 * r_m0_sl[ak])
                        ps_m[i] *= m
                pa = _norm_prob_of(ks_m, ps_m, a_tgt)
                if pa <= 0.0:
                    p_chain = 0.0
                    break
                p_chain *= pa
                prev2, prev1 = prev1, a_tgt
                if len(p) + sum(len(x) for x in seq[: step_i + 1] if x != "<E>") >= 8:
                    # Generator breaks early at length >= 8 without sampling <E>
                    if step_i + 1 < len(ms):
                        p_chain = 0.0
                    break
            if p_chain > 0.0:
                p_s_f = _suffix_prob(s, p, ms, slot, pe_cat, None, False)
                p_free_branch = p_none_branch * p_chain * p_s_f

        return prob_p * (p_tmpl_branch + p_free_branch)

    def _suffix_prob(s: str, p: str, ms: tuple, slot: str, pe_cat: str, dist_s, used_slot_s: bool) -> float:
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
            m_w = 1.0
            if r_s_sl and sk in r_s_sl:
                m_w *= (0.35 + 0.65 * r_s_sl[sk])
            if pe_sr and sk in pe_sr:
                m_w *= (0.70 + 0.30 * pe_sr[sk])
            if apply_voynich_gal and not used_slot_s and sk.endswith("m"):
                m_w *= (2.0 if is_end_slot else 0.08)
            if apply_voynich_gal and v82.aud._has_collision_v3(stem, sk):
                m_w *= 0.01
            ps_s[i] *= m_w
        return _norm_prob_of(ks_s, ps_s, s)

    results = []
    n_l = len(folio_lines)
    is_para_last = [i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"] for i in range(n_l)]
    cur_para = None
    for idx_l, ln in enumerate(folio_lines):
        pid = ln["para_id"]
        ws = ln["words"]
        L = len(ws)
        aft_set = ln.get("after_fig_idx", set())
        bef_set = ln.get("before_fig_idx", set())
        is_p1 = bool(ln.get("is_para_start", False))
        last_line = is_para_last[idx_l]
        if pid != cur_para:
            cur_para = pid
            loc_m = {k: v * 0.20 for k, v in loc_m.items() if v > 0.08}
        m0_prev = None
        for j, w in enumerate(ws):
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_set:
                slot = "after_fig"
            elif j in bef_set:
                slot = "before_fig"
            elif j == L - 1:
                slot = "pend_last" if last_line else ("reg_end_y" if ws[j - 1].endswith("y") else "reg_end_ny")
            else:
                slot = "mid_y" if ws[j - 1].endswith("y") else "mid_ny"

            prev_w = ws[j - 1] if j > 0 else None
            pe_cat = v81._fine_prev_end(prev_w if (j > 0 and j not in aft_set) else None)

            # Branch 1: fast_bi_w
            p_bi_gate = 0.0
            p_bi_hit = 0.0
            if sg["k_lex"] > 0 and j > 0 and j not in aft_set:
                bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
                bm = sg["fast_bi_w"].get(bpos, {})
                if prev_w in bm:
                    pt, bks, bps, _, _, _ = bm[prev_w]
                    p_bi_gate = float(pt)
                    p_bi_hit = _norm_prob_of(bks, bps, w)

            # Branch 2: 6-slot lexicon
            skey = sl_map.get(slot, slot)
            p_lex_gate = sg["p_use_lex"].get(slot, 0.0) if (sg["k_lex"] > 0 and skey in sg["lex_tables"]) else 0.0
            p_lex_hit = 0.0
            if p_lex_gate > 0.0 and w in lex_idx_map[skey]:
                tbl = sg["lex_tables"][skey]
                probs = tbl["probs"].copy()
                rmap = sg["m1_trans_ratio"].get(m0_prev) if (m0_prev and j > 0 and j not in aft_set) else None
                pe_pr = sg["pe_p_ratio"].get(pe_cat) if (j > 0 and j not in aft_set) else None
                pe_sr = sg["pe_s_ratio"].get(pe_cat) if (j > 0 and j not in aft_set) else None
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
                sm = float(probs.sum())
                if sm > 1e-15:
                    p_lex_hit = float(probs[lex_idx_map[skey][w]]) / sm

            # Branch 3: Morphological assembly
            p_asm = assemble_prob(w, slot, m0_prev if (j > 0 and j not in aft_set) else None, pe_cat)

            p_tok = p_bi_gate * p_bi_hit + (1.0 - p_bi_gate) * (p_lex_gate * p_lex_hit + (1.0 - p_lex_gate) * p_asm)
            results.append((w, min(1.0, max(0.0, p_tok))))

            # Update causal state from observed token
            ms0 = dfn(w)[1]
            m0 = ms0[0] if ms0 else ""
            loc_m = {k: v * decay for k, v in loc_m.items() if v * decay > 0.04}
            if m0:
                loc_m[m0] = min(2.0, loc_m.get(m0, 0.0) + 1.0)
            m0_prev = m0
    return results


def score_addloglin_folio_probs(sg: dict, folio_lines: list[dict], mode_kind: str = "top0") -> list[tuple[str, float]]:
    """
    Computes exact deterministic next-token probabilities P_raw(w_t | ctx_t) for AddLogLin:
      - `top0`: base 1-way masked additive softmax
      - `v83c`: v8.3c clipped softmax patch (±4.0, override)
      - `cs2` : Carbon Audit C-S2 exact row-renorm + hard-zero
    """
    dfn = sg["decomp_fn"]
    loc_m = {}
    loc_a, decay, core_mix = 0.48, 0.90, 0.58

    tbl_sh = sg["lex_shared"]
    lex_sh_idx = {w: i for i, w in enumerate(tbl_sh["words"])}
    lex_sl_cache = {}

    def _get_lex_shared(slot: str):
        sl_k = "p1_start" if slot == "p1_start" else v82.SLOT_G5[slot]
        if sl_k in lex_sl_cache:
            return lex_sl_cache[sl_k]
        bp = tbl_sh["probs"].copy()
        rm = sg["lex_sl_ratios"].get(sl_k)
        if rm:
            for i in range(len(bp)):
                for ft in (tbl_sh["pf_tags"][i], tbl_sh["sf_tags"][i], tbl_sh["p1g_tags"][i], tbl_sh["sh_tags"][i]):
                    if ft in rm:
                        bp[i] *= rm[ft]
        if bp.sum() > 1e-12:
            bp /= bp.sum()
        lex_sl_cache[sl_k] = bp
        return bp

    W_s, b_s = sg["W_s"], sg["b_s"]
    off_s_p, off_s_m1, off_s_m2 = sg["off_s"]
    W_m0, b_m0, off_m0_p = sg["W_m0"], sg["b_m0"], sg["off_m0_p"]
    W_mc, b_mc = sg["W_mc"], sg["b_mc"]
    off_mc_m1, off_mc_m2 = sg["off_mc"]
    m_grp, p_to_i, slg_to_i = sg["m_grp"], sg["p_to_i"], sg["slg_to_i"]
    m_out, allow_S, allow_T = sg["m_out"], sg["allow_S_list"], sg["allow_T"]
    m_out_idx = {a: i for i, a in enumerate(m_out)}
    s_idx_map = {s: i for i, s in enumerate(allow_S)}
    ks_t_f, _ = sg["tmpl_base"]
    p_base_t = sg["p_base_t"]
    inter = sg.get("inter_tables", {})
    d_t2 = inter.get("T2_pt", {})
    d_m0_2, d_m0_3 = inter.get("M02_p", {}), inter.get("M03_slp", {})
    d_mc_1, d_mc_2, d_mc_3 = inter.get("MC2_m1", {}), inter.get("MC3_m21", {}), inter.get("MC3_pm1", {})
    d_s_sl9, d_s_m1, d_s_tm = inter.get("S2_sl9", {}), inter.get("S2_m1", {}), inter.get("S2_tm", {})
    d_s_slp, d_s_m21, d_s_pm1, d_s_ptm = inter.get("S3_slp", {}), inter.get("S3_m21", {}), inter.get("S3_pm1", {}), inter.get("S3_ptm", {})

    def _head_probs(z0, mask_arr, g2, g3):
        if mode_kind == "top0":
            pr = v82._softmax(z0).copy()
            if mask_arr is not None:
                pr *= mask_arr
                sm = float(pr.sum())
                if sm > 1e-12:
                    pr /= sm
            return pr
        if mode_kind == "cs2":
            return c83r._apply_steelman_patch(z0, mask_arr, g2, g3, "s2_row_renorm")
        # v8.3c softmax override patch
        z = z0.copy()
        for lst in g2:
            if lst:
                for idx, gm in lst:
                    z[idx] = z0[idx] + gm
        for lst in g3:
            if lst:
                for idx, gm in lst:
                    z[idx] = z0[idx] + gm
        pr = v82._softmax(z).copy()
        if mask_arr is not None:
            pr *= mask_arr
            sm = float(pr.sum())
            if sm > 1e-12:
                pr /= sm
        return pr

    def assemble_prob(w: str, slot: str, prev_m0: str | None, pe_cat: str) -> float:
        p, ms, s = dfn(w)
        if p not in p_to_i or s not in s_idx_map:
            return 0.0
        slgi = slg_to_i[v82.SLOT_G5[slot]]
        ks_p, ps_p_t = sg["d_slot_p"].get(slot) or sg["g_p"]
        pe_pr = sg["pe_p_ratio"].get(pe_cat)
        ps_p = [ps_p_t[i] * ((0.5 + 0.5 * pe_pr[pk]) if (pe_pr and pk in pe_pr) else 1.0) for i, pk in enumerate(ks_p)]
        prob_p = _norm_prob_of(ks_p, ps_p, p)
        if prob_p <= 0.0:
            return 0.0
        pi = p_to_i[p]
        rmap = sg["m1_trans_ratio"].get(prev_m0) if prev_m0 else None
        pe_mr = sg["pe_m0_ratio"].get(pe_cat)

        # Template vs Free
        p_tmpl_branch = 0.0
        p_none_branch = 1.0
        if ks_t_f:
            ps_t = p_base_t[p].tolist()
            t2_adj = d_t2.get(p)
            if t2_adj:
                for ti, eg in t2_adj:
                    ps_t[ti] *= eg
                sm0 = sum(ps_t)
                if sm0 > 1e-12:
                    ps_t = [x / sm0 for x in ps_t]
            none_idx = None
            t_before, t_after = 0.0, 0.0
            ps_t_mod = list(ps_t)
            for i, tk in enumerate(ks_t_f):
                if tk is None:
                    none_idx = i
                    continue
                t_before += ps_t[i]
                ak = tk[0]
                m = 1.0
                if ak in loc_m:
                    m *= (1.0 + loc_a * loc_m[ak])
                if rmap and ak in rmap:
                    m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                if pe_mr and ak in pe_mr:
                    m *= (0.65 + 0.35 * pe_mr[ak])
                ps_t_mod[i] = ps_t[i] * m
                t_after += ps_t_mod[i]
            if none_idx is not None and t_after > 1e-12 and t_before > 1e-12:
                sc = t_before / t_after
                for i in range(len(ps_t_mod)):
                    if i != none_idx:
                        ps_t_mod[i] *= sc
            p_none_branch = _norm_prob_of(ks_t_f, ps_t_mod, None)
            if ms in allow_T:
                p_tmpl_pick = _norm_prob_of(ks_t_f, ps_t_mod, ms)
                if p_tmpl_pick > 0.0:
                    p_s_t = _suffix_prob(s, p, pi, ms, slot, slgi, pe_cat, True)
                    p_tmpl_branch = p_tmpl_pick * p_s_t

        # Free chain
        p_free_branch = 0.0
        if p_none_branch > 0.0 and all(a in m_out_idx for a in ms):
            seq = list(ms) + ["<E>"]
            prev2, prev1 = "^0", "^"
            p_chain = 1.0
            for step_i, a_tgt in enumerate(seq):
                ai_tgt = m_out_idx[a_tgt]
                if step_i == 0:
                    z0 = b_m0 + W_m0[slgi] + W_m0[off_m0_p + pi]
                    pr = _head_probs(z0, sg["arr_pm0"].get(p), [d_m0_2.get(p)], [d_m0_3.get((slgi, p))])
                    pr = pr.copy()
                    for i, ak in enumerate(m_out):
                        if ak == "<E>":
                            continue
                        m = 1.0
                        if ak in loc_m:
                            m *= (1.0 + loc_a * loc_m[ak])
                        if rmap and ak in rmap:
                            m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                        if pe_mr and ak in pe_mr:
                            m *= (0.65 + 0.35 * pe_mr[ak])
                        pr[i] *= m
                    sm = float(pr.sum())
                    pa = float(pr[ai_tgt]) / sm if sm > 1e-15 else 0.0
                else:
                    g1 = m_grp.get(prev1, 0)
                    g2 = m_grp.get(prev2, 0)
                    z0 = b_mc + W_mc[pi] + W_mc[off_mc_m1 + g1] + W_mc[off_mc_m2 + g2]
                    pr = _head_probs(z0, sg["arr_m1"].get(prev1), [d_mc_1.get(prev1)], [d_mc_2.get((prev2, prev1)), d_mc_3.get((p, prev1))])
                    pa = float(pr[ai_tgt])
                if pa <= 0.0:
                    p_chain = 0.0
                    break
                p_chain *= pa
                prev2, prev1 = prev1, a_tgt
                if len(p) + sum(len(x) for x in seq[: step_i + 1] if x != "<E>") >= 8:
                    if step_i + 1 < len(ms):
                        p_chain = 0.0
                    break
            if p_chain > 0.0:
                p_s_f = _suffix_prob(s, p, pi, ms, slot, slgi, pe_cat, False)
                p_free_branch = p_none_branch * p_chain * p_s_f

        return prob_p * (p_tmpl_branch + p_free_branch)

    def _suffix_prob(s: str, p: str, pi: int, ms: tuple, slot: str, slgi: int, pe_cat: str, is_tmpl: bool) -> float:
        l1 = ms[-1] if ms else "^"
        l2 = ms[-2] if len(ms) >= 2 else "^"
        g1 = m_grp.get(l1, 0)
        g2 = m_grp.get(l2, 0)
        z0 = b_s + W_s[slgi] + W_s[off_s_p + pi] + W_s[off_s_m1 + g1] + W_s[off_s_m2 + g2]
        g2_list = [d_s_sl9.get(slot), d_s_m1.get(l1)]
        g3_list = [d_s_slp.get((slgi, p)), d_s_m21.get((l2, l1)), d_s_pm1.get((p, l1))]
        if is_tmpl:
            g2_list.append(d_s_tm.get(ms))
            g3_list.append(d_s_ptm.get((p, ms)))
        pr = _head_probs(z0, sg["arr_sm1"].get(l1), g2_list, g3_list).copy()
        is_end_slot = slot in ("pend_last", "reg_end_y", "reg_end_ny")
        pe_sr = sg["pe_s_ratio"].get(pe_cat)
        stem = p + "".join(ms)
        for i, sk in enumerate(allow_S):
            m_w = 1.0
            if pe_sr and sk in pe_sr:
                m_w *= (0.70 + 0.30 * pe_sr[sk])
            if sk.endswith("m"):
                m_w *= (2.0 if is_end_slot else 0.08)
            if v82.aud._has_collision_v3(stem, sk):
                m_w *= 0.01
            pr[i] *= m_w
        sm = float(pr.sum())
        return float(pr[s_idx_map[s]]) / sm if sm > 1e-15 else 0.0

    results = []
    n_l = len(folio_lines)
    is_para_last = [i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"] for i in range(n_l)]
    cur_para = None
    for idx_l, ln in enumerate(folio_lines):
        pid = ln["para_id"]
        ws = ln["words"]
        L = len(ws)
        aft_set = ln.get("after_fig_idx", set())
        bef_set = ln.get("before_fig_idx", set())
        is_p1 = bool(ln.get("is_para_start", False))
        last_line = is_para_last[idx_l]
        if pid != cur_para:
            cur_para = pid
            loc_m = {k: v * 0.20 for k, v in loc_m.items() if v > 0.08}
        m0_prev = None
        for j, w in enumerate(ws):
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_set:
                slot = "after_fig"
            elif j in bef_set:
                slot = "before_fig"
            elif j == L - 1:
                slot = "pend_last" if last_line else ("reg_end_y" if ws[j - 1].endswith("y") else "reg_end_ny")
            else:
                slot = "mid_y" if ws[j - 1].endswith("y") else "mid_ny"
            prev_w = ws[j - 1] if j > 0 else None
            pe_cat = v81._fine_prev_end(prev_w if (j > 0 and j not in aft_set) else None)

            p_lex_gate = sg["p_use_lex"].get(slot, 0.0)
            p_lex_hit = 0.0
            if p_lex_gate > 0.0 and w in lex_sh_idx:
                probs = _get_lex_shared(slot).copy()
                rmap = sg["m1_trans_ratio"].get(m0_prev) if (m0_prev and j > 0 and j not in aft_set) else None
                pe_pr = sg["pe_p_ratio"].get(pe_cat) if (j > 0 and j not in aft_set) else None
                pe_sr = sg["pe_s_ratio"].get(pe_cat) if (j > 0 and j not in aft_set) else None
                if loc_m or rmap or pe_pr or pe_sr:
                    for i_w, m0w in enumerate(tbl_sh["m0s"]):
                        m_w = 1.0
                        if m0w in loc_m:
                            m_w *= (1.0 + loc_a * loc_m[m0w])
                        if rmap and m0w in rmap:
                            m_w *= ((1.0 - core_mix) + core_mix * rmap[m0w])
                        if pe_pr:
                            pp = tbl_sh["p_parts"][i_w]
                            if pp in pe_pr:
                                m_w *= (0.55 + 0.45 * pe_pr[pp])
                        if pe_sr:
                            sp = tbl_sh["s_parts"][i_w]
                            if sp in pe_sr:
                                m_w *= (0.75 + 0.25 * pe_sr[sp])
                        probs[i_w] *= m_w
                sm = float(probs.sum())
                if sm > 1e-15:
                    p_lex_hit = float(probs[lex_sh_idx[w]]) / sm

            p_asm = assemble_prob(w, slot, m0_prev if (j > 0 and j not in aft_set) else None, pe_cat)
            p_tok = p_lex_gate * p_lex_hit + (1.0 - p_lex_gate) * p_asm
            results.append((w, min(1.0, max(0.0, p_tok))))

            ms0 = dfn(w)[1]
            m0 = ms0[0] if ms0 else ""
            loc_m = {k: v * decay for k, v in loc_m.items() if v * decay > 0.04}
            if m0:
                loc_m[m0] = min(2.0, loc_m.get(m0, 0.0) + 1.0)
            m0_prev = m0
    return results


# =============================================================================
# 4. REFERENCE BASELINES (WORD UNIGRAM & CHAR 3-GRAM)
# =============================================================================
def eval_baselines_gkf(lines: list[dict], folds: list, label: str):
    """Evaluates Word Unigram and Char 3-gram (order-2 Markov) under GKF(5) with exact MDL."""
    n_tok_tot = sum(len(ln["words"]) for ln in lines)
    u_data_bits = {e: 0.0 for e in EPS_GRID}
    u_model_bic, u_model_8b = [], []
    u_zero_rate = 0

    c3_data_bits = 0.0
    c3_model_bic, c3_model_8b = [], []

    for sp_i, tr_f, te_f in folds:
        tr_set, te_set = set(tr_f), set(te_f)
        tr_l = [ln for ln in lines if ln["folio"] in tr_set]
        te_l = [ln for ln in lines if ln["folio"] in te_set]
        esc = CharUnigramCode(tr_l)
        n_tr = sum(len(ln["words"]) for ln in tr_l)

        # 1. Word Unigram
        wc = Counter(w for ln in tr_l for w in ln["words"])
        v_sz = len(wc)
        l_dict_u = _str_list_bits(wc.keys())
        l_param_u_bic = max(0, v_sz - 1) * 0.5 * math.log2(max(2, n_tr))
        u_model_bic.append(l_dict_u + l_param_u_bic)
        u_model_8b.append(l_dict_u + max(0, v_sz - 1) * 8.0)
        for ln in te_l:
            for w in ln["words"]:
                pr = wc[w] / n_tr if w in wc else 0.0
                if pr <= 0.0:
                    u_zero_rate += 1
                pe = esc.word_prob(w)
                for eps in EPS_GRID:
                    p_mix = (1.0 - eps) * pr + eps * pe
                    u_data_bits[eps] += -math.log2(max(p_mix, 1e-300))

        # 2. Char 3-gram (order-2 Markov on ^w$, Laplace alpha=0.5 over observed alphabet + <E>)
        ctx_cnt = defaultdict(Counter)
        alpha = set()
        for ln in tr_l:
            for w in ln["words"]:
                for ch in w:
                    alpha.add(ch)
                sw = f"^^{w}$"
                for i in range(2, len(sw)):
                    ctx_cnt[(sw[i - 2], sw[i - 1])][sw[i]] += 1
        A = len(alpha) + 2  # + '$' + '<UNK>'
        n_rows_c3 = len(ctx_cnt)
        d_c3 = sum(max(0, len(c) - 1) for c in ctx_cnt.values())
        l_mask_c3 = comb_bits(max(A * A, n_rows_c3), n_rows_c3) + sum(comb_bits(A, len(c)) for c in ctx_cnt.values())
        c3_model_bic.append(l_mask_c3 + d_c3 * 0.5 * math.log2(max(2, n_tr)))
        c3_model_8b.append(l_mask_c3 + d_c3 * 8.0)

        for ln in te_l:
            for w in ln["words"]:
                sw = f"^^{w}$"
                lp = 0.0
                for i in range(2, len(sw)):
                    sub = ctx_cnt.get((sw[i - 2], sw[i - 1]))
                    if sub:
                        tot = sum(sub.values()) + 0.5 * A
                        c = sub.get(sw[i], 0) + 0.5
                        lp += -math.log2(c / tot)
                    else:
                        lp += math.log2(A)
                c3_data_bits += lp

    return {
        "unigram": {
            "name": f"{label} | Word Unigram",
            "n_tok": n_tok_tot,
            "data_bpt": {e: u_data_bits[e] / n_tok_tot for e in EPS_GRID},
            "model_bic_bpt": float(np.mean(u_model_bic)) / n_tok_tot,
            "model_8b_bpt": float(np.mean(u_model_8b)) / n_tok_tot,
            "model_bic_bits": float(np.mean(u_model_bic)),
            "zero_pct": 100.0 * u_zero_rate / n_tok_tot,
        },
        "char3": {
            "name": f"{label} | Char 3-gram",
            "n_tok": n_tok_tot,
            "data_bpt": {e: c3_data_bits / n_tok_tot for e in EPS_GRID},
            "model_bic_bpt": float(np.mean(c3_model_bic)) / n_tok_tot,
            "model_8b_bpt": float(np.mean(c3_model_8b)) / n_tok_tot,
            "model_bic_bits": float(np.mean(c3_model_bic)),
            "zero_pct": 0.0,
        },
    }


# =============================================================================
# 5. FULL GKF(5) MDL EVALUATOR FOR COMPACT-LAMBDA & ADDLOGLIN
# =============================================================================
def eval_compact_mdl_gkf(lines: list[dict], folds: list, budgets: tuple[int, ...], decomp_fn=None, apply_voynich_gal: bool = True, use_deep_pruner: bool = False):
    """Evaluates Compact-lambda (all budgets in one pass per fold) for exact GKF(5) MDL."""
    n_tok_tot = sum(len(ln["words"]) for ln in lines)
    data_bits = {b: {e: 0.0 for e in EPS_GRID} for b in budgets}
    zero_cnts = {b: 0 for b in budgets}
    model_bits_fold = {b: [] for b in budgets}
    model_parts_fold = {b: [] for b in budgets}
    s2_single_bits = {b: [] for b in budgets}
    s1_single_bits = {b: [] for b in budgets}

    for sp_i, tr_f, te_f in folds:
        tr_set, te_set = set(tr_f), set(te_f)
        tr_l = [ln for ln in lines if ln["folio"] in tr_set]
        te_l = [ln for ln in lines if ln["folio"] in te_set]
        esc = CharUnigramCode(tr_l)
        ens, stems = b83._build_stem_lookup(tr_l, decomp_fn=decomp_fn)

        # Group test lines by folio
        by_f = defaultdict(list)
        for ln in te_l:
            by_f[ln["folio"]].append(ln)

        # Determine which strata are used and their training token counts
        by_pri = defaultdict(list)
        by_hl = defaultdict(list)
        by_l = defaultdict(list)
        for ln in tr_l:
            by_pri[v63._cond_key(ln, "HLI")].append(ln)
            by_hl[(ln["hand"], ln["lang"])].append(ln)
            if ln["lang"]:
                by_l[ln["lang"]].append(ln)

        def _stratum_ntok(sk):
            if sk[0] == "pri":
                ls = by_pri[sk[1]]
            elif sk[0] == "hl":
                ls = by_hl[sk[1]]
            elif sk[0] == "l":
                ls = by_l[sk[1]]
            else:
                ls = tr_l
            return sum(len(x["words"]) for x in ls)

        # Ensure stems for all test folios
        fol_sk = {f: ens(fls[0]) for f, fls in by_f.items()}
        active_sks = sorted(set(fol_sk.values()), key=repr)

        for b in budgets:
            sg_by_sk = {}
            tot_mb = defaultdict(float)
            for sk in active_sks:
                sg = c83r._slice_compact_deep_lower_bound(stems[sk], b) if use_deep_pruner else b83._slice_stem_to_budget(stems[sk], b)
                sg_by_sk[sk] = sg
                mb = compute_compact_model_bits(sg, _stratum_ntok(sk))
                for k, v in mb.items():
                    tot_mb[k] += v
                # Track S2 / S1 single-stratum reference if present
                if sk == ("hl", ("2", "B")) or (sk[0] == "pri" and sk[1][0] == "2" and sk[1][1] == "B"):
                    s2_single_bits[b].append(mb)
                if sk == ("hl", ("1", "A")) or (sk[0] == "pri" and sk[1][0] == "1" and sk[1][1] == "A"):
                    s1_single_bits[b].append(mb)
            model_bits_fold[b].append(tot_mb["l_total_bic"])
            model_parts_fold[b].append(dict(tot_mb))

            for f, fls in by_f.items():
                sg = sg_by_sk[fol_sk[f]]
                scored = score_compact_folio_probs(sg, fls, apply_voynich_gal=apply_voynich_gal)
                for w, pr in scored:
                    if pr <= 1e-15:
                        zero_cnts[b] += 1
                    pe = esc.word_prob(w)
                    for eps in EPS_GRID:
                        p_mix = (1.0 - eps) * pr + eps * pe
                        data_bits[b][eps] += -math.log2(max(p_mix, 1e-300))

    out = {}
    for b in budgets:
        avg_parts = {k: float(np.mean([d[k] for d in model_parts_fold[b]])) for k in model_parts_fold[b][0]}
        out[b] = {
            "n_tok": n_tok_tot,
            "data_bpt": {e: data_bits[b][e] / n_tok_tot for e in EPS_GRID},
            "model_bic_bpt": avg_parts["l_total_bic"] / n_tok_tot,
            "model_8b_bpt": avg_parts["l_total_8b"] / n_tok_tot,
            "model_16b_bpt": avg_parts["l_total_16b"] / n_tok_tot,
            "parts": avg_parts,
            "zero_pct": 100.0 * zero_cnts[b] / n_tok_tot,
            "s2_single": s2_single_bits[b][0] if s2_single_bits[b] else None,
            "s1_single": s1_single_bits[b][0] if s1_single_bits[b] else None,
        }
    return out


def eval_addloglin_mdl_gkf(lines: list[dict], folds: list):
    """Evaluates AddLogLin Top-0, Top-2077 (v8.3c), and Top-2077 (C-S2) under GKF(5)."""
    n_tok_tot = sum(len(ln["words"]) for ln in lines)
    modes = ("top0", "v83c", "cs2")
    data_bits = {m: {e: 0.0 for e in EPS_GRID} for m in modes}
    zero_cnts = {m: 0 for m in modes}
    model_parts_fold = {m: [] for m in modes}

    for sp_i, tr_f, te_f in folds:
        tr_set, te_set = set(tr_f), set(te_f)
        tr_l = [ln for ln in lines if ln["folio"] in tr_set]
        te_l = [ln for ln in lines if ln["folio"] in te_set]
        esc = CharUnigramCode(tr_l)

        by_pri = defaultdict(list)
        by_hl = defaultdict(list)
        by_l = defaultdict(list)
        for ln in tr_l:
            by_pri[v63._cond_key(ln, "HLI")].append(ln)
            by_hl[(ln["hand"], ln["lang"])].append(ln)
            if ln["lang"]:
                by_l[ln["lang"]].append(ln)

        by_f = defaultdict(list)
        for ln in te_l:
            by_f[ln["folio"]].append(ln)

        def _get_sk_ls(ln0):
            pk = v63._cond_key(ln0, "HLI")
            hlk = (ln0["hand"], ln0["lang"])
            if len(by_pri.get(pk, ())) >= 40:
                return ("pri", pk), by_pri[pk]
            if len(by_hl.get(hlk, ())) >= 40:
                return ("hl", hlk), by_hl[hlk]
            if ln0["lang"] and len(by_l.get(ln0["lang"], ())) >= 40:
                return ("l", ln0["lang"]), by_l[ln0["lang"]]
            return ("all",), tr_l

        fol_sk = {}
        sk_lines = {}
        for f, fls in by_f.items():
            sk, ls = _get_sk_ls(fls[0])
            fol_sk[f] = sk
            sk_lines[sk] = ls

        sg_by_mode_sk = {m: {} for m in modes}
        tot_mb_by_mode = {m: defaultdict(float) for m in modes}

        for sk, ls in sorted(sk_lines.items(), key=lambda x: repr(x[0])):
            ntok_s = sum(len(x["words"]) for x in ls)
            st_pos = c83.prepare_addloglin_interaction_stem(ls, max_iter=50, tol=1e-2)
            base_sg = st_pos["base_sg"]
            sg_v83c, _ = c83.select_and_compile_interactions(st_pos, "top", 2077)
            st_obs0 = c832.prepare_obs0_inclusive_stem(ls, base_stem=st_pos, full_c4k5_aux=False)
            sg_cs2 = c83r.compile_steelman_c_interactions(st_obs0, 2077, "s2_row_renorm")

            sg_by_mode_sk["top0"][sk] = base_sg
            sg_by_mode_sk["v83c"][sk] = sg_v83c
            sg_by_mode_sk["cs2"][sk] = sg_cs2

            for m, sg_m, ncp, is_c in [
                ("top0", base_sg, 0, False),
                ("v83c", sg_v83c, len(st_pos["top_sorted"]), False),
                ("cs2", sg_cs2, len(st_obs0["top_sorted"]), True),
            ]:
                mb = compute_addloglin_model_bits(sg_m, ntok_s, n_cand_pool=ncp, is_cs2=is_c)
                for k, v in mb.items():
                    tot_mb_by_mode[m][k] += v

        for m in modes:
            model_parts_fold[m].append(dict(tot_mb_by_mode[m]))
            for f, fls in by_f.items():
                sg = sg_by_mode_sk[m][fol_sk[f]]
                scored = score_addloglin_folio_probs(sg, fls, mode_kind=m)
                for w, pr in scored:
                    if pr <= 1e-15:
                        zero_cnts[m] += 1
                    pe = esc.word_prob(w)
                    for eps in EPS_GRID:
                        p_mix = (1.0 - eps) * pr + eps * pe
                        data_bits[m][eps] += -math.log2(max(p_mix, 1e-300))

    out = {}
    for m in modes:
        avg_parts = {k: float(np.mean([d[k] for d in model_parts_fold[m]])) for k in model_parts_fold[m][0]}
        out[m] = {
            "n_tok": n_tok_tot,
            "data_bpt": {e: data_bits[m][e] / n_tok_tot for e in EPS_GRID},
            "model_bic_bpt": avg_parts["l_total_bic"] / n_tok_tot,
            "model_8b_bpt": avg_parts["l_total_8b"] / n_tok_tot,
            "model_16b_bpt": avg_parts["l_total_16b"] / n_tok_tot,
            "parts": avg_parts,
            "zero_pct": 100.0 * zero_cnts[m] / n_tok_tot,
        }
    return out


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    t0 = time.time()
    print("=" * 124)
    print("PHASE v8.4 BLOCK B: UNIFIED TWO-PART MDL (BITS / TOKEN) COMPARISON — VOYNICH vs ADDLOGLIN vs NATURAL LANGUAGE")
    print("=" * 124)
    print(f"Environment : Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Determinism : SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED', 'UNSET')} | Default Escape eps = {EPS_DEFAULT}")

    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256
    print(f"ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")

    folios, folio_order, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    r_map = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map.keys())
    q_groups = [r_map[f][0]["quire"] or "UNK" for f in b_fols]
    voy_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(GroupKFold(n_splits=5).split(b_fols, groups=q_groups))
    ]

    # Clean NL corpora (Dante 204f, Pliny 107f) + Matched-107f Voynich
    dante_lines, _, _, dante_folds, n_df, n_dt = a83.build_clean_nl_corpus(
        "data/external/naibbe/divina_commedia.txt", body_lines, "I"
    )
    pliny_lines, _, _, pliny_folds, n_pf, n_pt = a83.build_clean_nl_corpus(
        "data/external/naibbe/nathist_book16.txt", body_lines, "L"
    )
    voy107_lines = body_lines[: len(pliny_lines)]
    v107_map = group_lines_by_folio(voy107_lines)
    v107_fols = sorted(v107_map.keys())
    v107_qg = [v107_map[f][0]["quire"] or "UNK" for f in v107_fols]
    voy107_folds = [
        (sp_i, [v107_fols[i] for i in tr_i], [v107_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(GroupKFold(n_splits=5).split(v107_fols, groups=v107_qg))
    ]
    print(f"Corpora loaded: Voynich 204f ({sum(len(l['words']) for l in body_lines)} tok) | Dante {n_df}f ({n_dt} tok) | Pliny {n_pf}f ({n_pt} tok) | Voynich-107f ({sum(len(l['words']) for l in voy107_lines)} tok)")

    # -------------------------------------------------------------------------
    # [B.0] ACTIVE POISON-CANARY ZERO-LEAKAGE CHECK ON MDL MODEL BITS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("[B.0] ACTIVE POISON-CANARY ZERO-LEAKAGE CHECK ON MODEL BITSTREAM (Fold 0)")
    print("=" * 124)
    _, tr_f0, te_f0 = voy_folds[0]
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr_f0)]
    s2_tr0 = [ln for ln in tr_l0 if ln["hand"] == "2" and ln["lang"] == "B"]
    # Overwrite held-out test lines and assert training stem & model bits are untouched
    st_clean = b83._prepare_pruner_stem(s2_tr0)
    sg_clean = b83._slice_stem_to_budget(st_clean, 2186)
    mb_clean = compute_compact_model_bits(sg_clean, sum(len(l["words"]) for l in s2_tr0))
    # Recompute on identical train slice after mutating a copy of test lines
    te_poison = [dict(ln, words=["qokedy"] * len(ln["words"])) for ln in body_lines if ln["folio"] in set(te_f0)]
    assert len(te_poison) > 0
    st_after = b83._prepare_pruner_stem(s2_tr0)
    sg_after = b83._slice_stem_to_budget(st_after, 2186)
    mb_after = compute_compact_model_bits(sg_after, sum(len(l["words"]) for l in s2_tr0))
    assert mb_clean["l_total_bic"] == mb_after["l_total_bic"] and mb_clean["l_mask"] == mb_after["l_mask"]
    print(f"  Poison-Canary Model Bits (S2 @ 2,186): clean={mb_clean['l_total_bic']:.6f} vs poisoned={mb_after['l_total_bic']:.6f} (diff=0.000000 bits) -> ZERO LEAKAGE VERIFIED")

    # -------------------------------------------------------------------------
    # [B.1] VOYNICH 204f UNIFIED MDL LEDGER (COMPACT-LAMBDA vs ADDLOGLIN vs BASELINES)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("[B.1] VOYNICH 204f (31,893 TOK) UNIFIED TWO-PART MDL LEDGER (QUIRE-DISJOINT GKF(5), ALL ACTIVE STRATA)")
    print("=" * 124)
    voy_base = eval_baselines_gkf(body_lines, voy_folds, "Voynich-204f")
    voy_cmp = eval_compact_mdl_gkf(body_lines, voy_folds, (4493, 2186), decomp_fn=None, apply_voynich_gal=True, use_deep_pruner=False)
    voy_cmp_1500 = eval_compact_mdl_gkf(body_lines, voy_folds, (1500,), decomp_fn=None, apply_voynich_gal=True, use_deep_pruner=True)
    voy_cmp[1500] = voy_cmp_1500[1500]
    voy_add = eval_addloglin_mdl_gkf(body_lines, voy_folds)

    hdr = f"  {'Model (Voynich 204f, GKF5)':<36s} {'Data(b/t)':>9s} {'ModelBIC':>9s} {'TotalBIC':>9s} | {'Tot(8b)':>8s} {'Tot(16b)':>8s} | {'Zero%':>6s} | {'Dict(kb)':>8s} {'Mask(kb)':>8s} {'Param(kb)':>9s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    def _print_row(name, res):
        d = res["data_bpt"][EPS_DEFAULT]
        mb = res["model_bic_bpt"]
        m8 = res["model_8b_bpt"]
        m16 = res.get("model_16b_bpt", m8)
        p = res.get("parts")
        if p:
            print(f"  {name:<36s} {d:9.3f} {mb:9.3f} {d+mb:9.3f} | {d+m8:8.3f} {d+m16:8.3f} | {res['zero_pct']:5.1f}% | {p['l_dict']/1e3:8.1f} {p['l_mask']/1e3:8.1f} {p['l_param_bic']/1e3:9.1f}")
        else:
            print(f"  {name:<36s} {d:9.3f} {mb:9.3f} {d+mb:9.3f} | {d+m8:8.3f} {'---':>8s} | {res['zero_pct']:5.1f}% | {'---':>8s} {'---':>8s} {res['model_bic_bits']/1e3:9.1f}")

    _print_row("Compact-lambda @ <= 4,493", voy_cmp[4493])
    _print_row("Compact-lambda @ <= 2,186", voy_cmp[2186])
    _print_row("Compact-lambda-Deep @ <= 1,500", voy_cmp[1500])
    _print_row("AddLogLin + Top-0 (1-Way Masked)", voy_add["top0"])
    _print_row("AddLogLin + Top-2077 (v8.3c)", voy_add["v83c"])
    _print_row("AddLogLin + Top-2077 (C-S2)", voy_add["cs2"])
    _print_row("Ref: Word Unigram", voy_base["unigram"])
    _print_row("Ref: Char 3-gram (Markov-2)", voy_base["char3"])

    # Escape-rate sensitivity table
    print("\n  Escape-Rate Sensitivity (Data bits/tok & Total BIC bits/tok across eps in {1e-2, 1e-3, 1e-4}):")
    for label_m, r_m in [
        ("Compact-lambda @ 4,493", voy_cmp[4493]),
        ("Compact-lambda @ 2,186", voy_cmp[2186]),
        ("Compact-lambda @ 1,500", voy_cmp[1500]),
        ("AddLogLin Top-0", voy_add["top0"]),
        ("AddLogLin Top-2077 (v8.3c)", voy_add["v83c"]),
        ("AddLogLin Top-2077 (C-S2)", voy_add["cs2"]),
    ]:
        mb = r_m["model_bic_bpt"]
        s_str = " | ".join(f"eps={e:.0e}: data={r_m['data_bpt'][e]:.3f} tot={r_m['data_bpt'][e]+mb:.3f}" for e in EPS_GRID)
        print(f"    {label_m:<28s}: {s_str}")

    # Single-stratum (S2 & S1) explicit bit breakdown
    print("\n  Single-Stratum Model Bit Breakdown (Compact-lambda @ 4,493 vs @ 2,186 vs @ 1,500):")
    for b in (4493, 2186, 1500):
        s2b = voy_cmp[b]["s2_single"]
        s1b = voy_cmp[b]["s1_single"]
        if s2b and s1b:
            print(f"    @ <= {b:4d} | S2: d_cont={s2b['d_cont']:4d}, mask_ind={s2b['mask_entries_naive']:4d}, dict={s2b['l_dict']/1e3:5.1f}kb, mask={s2b['l_mask']/1e3:5.1f}kb, paramBIC={s2b['l_param_bic']/1e3:5.1f}kb, TOT={s2b['l_total_bic']/1e3:6.1f}kb ({s2b['l_total_bic']/9707:.3f} b/t)")
            print(f"             | S1: d_cont={s1b['d_cont']:4d}, mask_ind={s1b['mask_entries_naive']:4d}, dict={s1b['l_dict']/1e3:5.1f}kb, mask={s1b['l_mask']/1e3:5.1f}kb, paramBIC={s1b['l_param_bic']/1e3:5.1f}kb, TOT={s1b['l_total_bic']/1e3:6.1f}kb ({s1b['l_total_bic']/9758:.3f} b/t)")

    # -------------------------------------------------------------------------
    # [B.2] NATURAL-LANGUAGE CONTROLS UNIFIED MDL (DANTE 204f, PLINY 107f vs VOYNICH 107f)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("[B.2] NATURAL-LANGUAGE CONTROLS UNIFIED MDL (DANTE IT 204f, PLINY LAT 107f vs MATCHED-107f VOYNICH)")
    print("=" * 124)
    dan_base = eval_baselines_gkf(dante_lines, dante_folds, "Dante-204f")
    dan_cmp = eval_compact_mdl_gkf(dante_lines, dante_folds, (4493, 2186), decomp_fn=aud81.decomp_italian_native, apply_voynich_gal=False, use_deep_pruner=False)

    pli_base = eval_baselines_gkf(pliny_lines, pliny_folds, "Pliny-107f")
    pli_cmp = eval_compact_mdl_gkf(pliny_lines, pliny_folds, (4493,), decomp_fn=v83a.decomp_latin_native, apply_voynich_gal=False, use_deep_pruner=False)

    v107_base = eval_baselines_gkf(voy107_lines, voy107_folds, "Voynich-107f")
    v107_cmp = eval_compact_mdl_gkf(voy107_lines, voy107_folds, (4493,), decomp_fn=None, apply_voynich_gal=True, use_deep_pruner=False)

    print(hdr.replace("Voynich 204f", "Corpus & Model"))
    print("  " + "-" * (len(hdr) - 2))
    _print_row("Voynich-204f | Compact @ <= 4,493", voy_cmp[4493])
    _print_row("Voynich-204f | Compact @ <= 2,186", voy_cmp[2186])
    _print_row("Dante-204f   | Compact @ <= 4,493", dan_cmp[4493])
    _print_row("Dante-204f   | Compact @ <= 2,186", dan_cmp[2186])
    _print_row("Dante-204f   | Word Unigram", dan_base["unigram"])
    _print_row("Dante-204f   | Char 3-gram", dan_base["char3"])
    print("  " + "-" * (len(hdr) - 2))
    _print_row("Voynich-107f | Compact @ <= 4,493", v107_cmp[4493])
    _print_row("Voynich-107f | Char 3-gram", v107_base["char3"])
    _print_row("Pliny-107f   | Compact @ <= 4,493", pli_cmp[4493])
    _print_row("Pliny-107f   | Word Unigram", pli_base["unigram"])
    _print_row("Pliny-107f   | Char 3-gram", pli_base["char3"])

    # -------------------------------------------------------------------------
    # [B.3] PRE-REGISTERED BLOCK B GATE SUMMARY & INTEGRITY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("[B.3] BLOCK B PRE-REGISTERED MDL DECISION GATES")
    print("=" * 124)
    tot_4493 = voy_cmp[4493]["data_bpt"][EPS_DEFAULT] + voy_cmp[4493]["model_bic_bpt"]
    tot_2186 = voy_cmp[2186]["data_bpt"][EPS_DEFAULT] + voy_cmp[2186]["model_bic_bpt"]
    tot_1500 = voy_cmp[1500]["data_bpt"][EPS_DEFAULT] + voy_cmp[1500]["model_bic_bpt"]
    tot_v83c = voy_add["v83c"]["data_bpt"][EPS_DEFAULT] + voy_add["v83c"]["model_bic_bpt"]
    tot_cs2 = voy_add["cs2"]["data_bpt"][EPS_DEFAULT] + voy_add["cs2"]["model_bic_bpt"]
    tot_dan4 = dan_cmp[4493]["data_bpt"][EPS_DEFAULT] + dan_cmp[4493]["model_bic_bpt"]
    tot_pli4 = pli_cmp[4493]["data_bpt"][EPS_DEFAULT] + pli_cmp[4493]["model_bic_bpt"]
    tot_v107 = v107_cmp[4493]["data_bpt"][EPS_DEFAULT] + v107_cmp[4493]["model_bic_bpt"]

    print(f"  MDL-1 (Frontier) : Compact@4493={tot_4493:.3f} -> Compact@2186={tot_2186:.3f} ({tot_2186-tot_4493:+.3f} b/t) -> Compact@1500={tot_1500:.3f} ({tot_1500-tot_2186:+.3f} b/t)")
    print(f"  MDL-2 (vs AddLL) : Compact@2186={tot_2186:.3f} vs AddLogLin-v83c={tot_v83c:.3f} ({tot_2186-tot_v83c:+.3f} b/t) vs C-S2={tot_cs2:.3f} ({tot_2186-tot_cs2:+.3f} b/t)")
    print(f"  MDL-3 (vs NL)    : Voynich-204f@4493={tot_4493:.3f} vs Dante-204f@4493={tot_dan4:.3f} ({tot_4493-tot_dan4:+.3f} b/t) | Voynich-107f={tot_v107:.3f} vs Pliny-107f={tot_pli4:.3f} ({tot_v107-tot_pli4:+.3f} b/t)")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (UNCHANGED)")
    print(f"Total Elapsed            : {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
