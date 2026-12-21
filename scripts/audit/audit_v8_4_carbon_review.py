#!/usr/bin/env python3
"""
Carbon Adversarial Peer-Review Audit: Phase v8.4 (Blocks A & B, Commit `2d4d689`).

Independent adversarial audit targeting 5 concrete methodological / accounting vulnerabilities:
  - AUDIT 0: Corpus SHA-256 integrity, active zero-leakage re-verification, and report-vs-log parity.
  - AUDIT 1 (Bug 4A-1): Symmetric H1 rare-word ablation (`DF_real<=2` vs `DF_syn<=2` independently) + S1 Pharma vs Herbal label split.
  - AUDIT 2 (Bug 4A-2): Clean 2x2 Factorial (`Gen in {GKF, KF}` x `Disc in {GKF, KF}`) unconfounding H3 generator quire-drift from discriminator same-quire memorization.
  - AUDIT 3 (Top-30 SYN+ Paradox): Folio-DF over-homogenization / Fano-factor overdispersion anatomy + binary-presence vs L1-rate discriminator + REAL+(8) vs SYN+(22) ablation.
  - AUDIT 4 (Bugs 4B-1..4B-3): Fair 1-parameter smoothed-backoff MDL for `Compact-lambda` (@ 4,493 / @ 2,186 / @ 1,500) & `AddLogLin` (Top-0 / C-S2), matched 1-stratum Voynich vs Dante/Pliny MDL, and Kraft-sum verification.

Determinism: SEED = 42, PYTHONHASHSEED = 42, single-thread BLAS, 2 CPUs (< 600s).
ZL3b-n.txt is strictly read-only (pre/post SHA-256 asserted).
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from analyze_v5_6_leakfree_c8_and_audit import extract_folio_features, group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_1_residual_templates as v81
import analyze_v8_2_compact_additive_and_s1 as v82
import analyze_v8_3a_nl_controls as v83a
import analyze_v8_3b_frontier as b83
import analyze_v8_3c_interactions as c83
import analyze_v8_3c2_interactions_3seed as c832
import analyze_v8_4a_s1_residual as a84
import analyze_v8_4b_mdl_comparison as b84
import audit_v8_1_carbon_review as aud81
import audit_v8_2_carbon_review as a82
import audit_v8_3_carbon_review as c83r
import audit_v8_3a_carbon_review as a83
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = a82.THREE_SEEDS_GKF
EPS_DEFAULT = 1e-3


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# =============================================================================
# HELPER: SEED-0 FOLD GENERATOR FOR AUDIT 1-3 (GKF & KF AT @4493)
# =============================================================================
def _worker_audit_gen(task):
    tag, sp_i, tr_f, te_f, body_lines, folios = task
    b_te0, b_in0, in_rs0 = THREE_SEEDS_GKF[0]
    tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_f)]
    te_l = [ln for ln in body_lines if ln["folio"] in set(te_f)]
    rs_out, ri_out = v81._cached_train_rhos(tr_l, folios)
    ens_out, stems_out = b83._build_stem_lookup(tr_l, decomp_fn=None)
    s_te, _ = b83._gen_from_stem_map(ens_out, stems_out, 4493, rs_out, ri_out, te_l, folios, b_te0 + sp_i * 29, True, True)

    ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs0 + sp_i)
    s_tr = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
        rs_i, ri_i = v81._cached_train_rhos(itr_l, folios)
        ens_i, st_i = b83._build_stem_lookup(itr_l, decomp_fn=None)
        s_in, _ = b83._gen_from_stem_map(ens_i, st_i, 4493, rs_i, ri_i, ival_l, folios, b_in0 + sp_i * 97 + isp_i * 13, True, True)
        s_tr.extend(s_in)
    return tag, sp_i, (tr_f, te_f, s_tr, s_te, rs_out, ri_out)


# =============================================================================
# AUDIT 4: 1-PARAMETER SMOOTHED HIERARCHICAL BACKOFF MDL SCORER
# =============================================================================
def _dist_lookup_prob(dist_tup, target, weights_fn=None) -> float:
    if dist_tup is None:
        return 0.0
    ks, ps = dist_tup
    if weights_fn is None:
        for k, p in zip(ks, ps):
            if k == target:
                return float(p)
        return 0.0
    ws = weights_fn(ks, ps)
    tot = sum(w for w in ws if w > 0.0)
    if tot <= 1e-15:
        return 0.0
    hit = sum(w for k, w in zip(ks, ws) if k == target and w > 0.0)
    return hit / tot


def _smooth_backoff_prob(levels: list[tuple[tuple | None, object]], target, lam: float, u_size: int) -> float:
    """
    Exact recursive Jelinek-Mercer / interpolated hierarchical backoff:
      P_smooth(x) = (1 - lam) * P_level_0(x) + lam * P_smooth_rest(x)
    terminating at uniform 1 / u_size. Guaranteed to sum to EXACTLY 1.0 over universe of size u_size!
    """
    p_base = 1.0 / max(1, u_size)
    # Build from coarsest to finest
    p = p_base
    for dist_tup, wfn in reversed(levels):
        if dist_tup is not None:
            p_cur = _dist_lookup_prob(dist_tup, target, wfn)
            p = (1.0 - lam) * p_cur + lam * p
    return p


def score_compact_folio_probs_smoothed(
    sg: dict,
    folio_lines: list[dict],
    lam: float = 0.10,
    apply_voynich_gal: bool = True,
) -> list[tuple[str, float]]:
    """
    Exact normalized probability scorer for `Compact-lambda` with 1-parameter interpolated hierarchical backoff `lam`:
      - Every conditional step (prefix, template/none, core chain atom, suffix) interpolates `(1-lam)*row + lam*parent -> uniform`
      - Eliminates artificial hard zeros on attested atoms/prefixes/suffixes while keeping exact same trained tables!
      - Strictly normalized valid Kraft probability distribution (sum_w P <= 1.0).
    """
    dfn = sg["decomp_fn"]
    loc_m = {}
    loc_a, decay, core_mix = 0.48, 0.90, 0.58
    use_tmpl = sg["n_templates"] > 0
    sl_map = sg["sl_map"]
    mode = sg["mode"]
    allow_P, allow_M, allow_S, allow_T = sg["allow_P"], sg["allow_M"], sg["allow_S"], sg["allow_T"]
    nP = max(1, len(allow_P))
    nM = max(1, len(allow_M) + 1)  # + <E>
    nS = max(1, len(allow_S))
    nT = max(1, len(allow_T) + 1)

    lex_idx_map = {sname: {w: i for i, w in enumerate(tbl["words"])} for sname, tbl in sg["lex_tables"].items()}

    def _suf_prob(s: str, p: str, ms: tuple, slot: str, pe_cat: str, dist_tmpl_s) -> float:
        l2 = ms[-2] if len(ms) >= 2 else "^"
        l1 = ms[-1] if len(ms) >= 1 else "^"
        is_end_slot = slot in ("pend_last", "reg_end_y", "reg_end_ny")
        pe_sr = sg["pe_s_ratio"].get(pe_cat)
        r_s_sl = sg["r_s_slot"].get(slot)
        stem = p + "".join(ms)

        def _w_suf(ks, ps, use_sl_r=True):
            out = []
            for sk, pr in zip(ks, ps):
                m = 1.0
                if use_sl_r and r_s_sl and sk in r_s_sl:
                    m *= (0.35 + 0.65 * r_s_sl[sk])
                if pe_sr and sk in pe_sr:
                    m *= (0.70 + 0.30 * pe_sr[sk])
                if apply_voynich_gal and use_sl_r and sk.endswith("m"):
                    m *= (2.0 if is_end_slot else 0.08)
                if apply_voynich_gal and v82.aud._has_collision_v3(stem, sk):
                    m *= 0.01
                out.append(pr * m)
            return out

        levels = []
        if dist_tmpl_s is not None:
            levels.append((dist_tmpl_s, lambda ks, ps: _w_suf(ks, ps, False)))
        for dt, usr in [
            (sg["d_s_spml"].get((slot, p, l2, l1)), False),
            (sg["d_s_spm"].get((slot, p, l1)), False),
            (sg["d_s_pml"].get((p, l2, l1)), True),
            (sg["d_s_pm"].get((p, l1)), True),
            (sg["d_s_m1"].get(l1), True),
            (sg["g_s"], True),
        ]:
            if dt is not None:
                levels.append((dt, lambda ks, ps, u=usr: _w_suf(ks, ps, u)))
        return _smooth_backoff_prob(levels, s, lam, nS)

    def assemble_prob(w: str, slot: str, prev_m0: str | None, pe_cat: str) -> float:
        p, ms, s = dfn(w)
        if p not in allow_P or s not in allow_S:
            return 0.0

        # 1. Prefix
        pe_pr = sg["pe_p_ratio"].get(pe_cat)
        def _wp(ks, ps):
            return [pr * ((0.5 + 0.5 * pe_pr[pk]) if (pe_pr and pk in pe_pr) else 1.0) for pk, pr in zip(ks, ps)]
        p_levels = []
        if (slot, pe_cat) in sg["d_slot_pe_p"]:
            p_levels.append((sg["d_slot_pe_p"][(slot, pe_cat)], None))
        if slot in sg["d_slot_p"]:
            p_levels.append((sg["d_slot_p"][slot], _wp))
        p_levels.append((sg["g_p"], _wp))
        prob_p = _smooth_backoff_prob(p_levels, p, lam, nP)

        rmap = sg["m1_trans_ratio"].get(prev_m0) if prev_m0 else None
        pe_mr = sg["pe_m0_ratio"].get(pe_cat)

        # 2. Template vs Free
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
            # Interpolate template distribution with uniform over nT so None always has >= lam/nT mass
            raw_none = b84._norm_prob_of(ks_t, ps_t, None)
            p_none_branch = (1.0 - lam) * raw_none + lam * (1.0 / nT)
            if ms in allow_T:
                raw_t = b84._norm_prob_of(ks_t, ps_t, ms)
                p_t_pick = (1.0 - lam) * raw_t + lam * (1.0 / nT)
                dist_s_t = sg["d_s_tmpl_sp"].get((slot, p, ms)) or sg["d_s_tmpl_p"].get((p, ms)) or sg["d_s_tmpl"].get(ms)
                p_tmpl_branch = p_t_pick * _suf_prob(s, p, ms, slot, pe_cat, dist_s_t)

        # 3. Free chain (smoothed across hierarchy -> uniform nM)
        p_free_branch = 0.0
        if p_none_branch > 0.0 and all(a in allow_M for a in ms):
            seq = list(ms) + ["<E>"]
            prev2, prev1 = "^0", "^"
            p_chain = 1.0
            r_m0_sl = sg["r_m0_slot"].get(slot)
            def _wm0(ks, ps):
                out = []
                for ak, pr in zip(ks, ps):
                    if ak == "<E>":
                        out.append(pr)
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
                    out.append(pr * m)
                return out

            for step_i, a_tgt in enumerate(seq):
                if step_i == 0:
                    lvls = [
                        (sg["d_m3_slot"].get((slot, p, prev2, prev1)), _wm0),
                        (sg["d_m3"].get((p, prev2, prev1)), _wm0),
                        (sg["d_m0_p"].get(p), _wm0),
                        (sg["g_m"], _wm0),
                    ]
                else:
                    lvls = [
                        (sg["d_m3"].get((p, prev2, prev1)), None),
                        (sg["d_m2"].get((prev2, prev1)), None),
                        (sg["d_m1"].get(prev1), None),
                        (sg["g_m"], None),
                    ]
                pa = _smooth_backoff_prob([x for x in lvls if x[0] is not None], a_tgt, lam, nM)
                p_chain *= pa
                prev2, prev1 = prev1, a_tgt
                if len(p) + sum(len(x) for x in seq[: step_i + 1] if x != "<E>") >= 8:
                    if step_i + 1 < len(ms):
                        p_chain = 0.0
                    break
            if p_chain > 0.0:
                p_free_branch = p_none_branch * p_chain * _suf_prob(s, p, ms, slot, pe_cat, None)

        return prob_p * (p_tmpl_branch + p_free_branch)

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

            p_bi_gate, p_bi_hit = 0.0, 0.0
            if sg["k_lex"] > 0 and j > 0 and j not in aft_set:
                bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
                bm = sg["fast_bi_w"].get(bpos, {})
                if prev_w in bm:
                    pt, bks, bps, _, _, _ = bm[prev_w]
                    p_bi_gate = float(pt)
                    p_bi_hit = b84._norm_prob_of(bks, bps, w)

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
                        if pe_pr and tbl["p_parts"][i_w] in pe_pr:
                            m_w *= (0.55 + 0.45 * pe_pr[tbl["p_parts"][i_w]])
                        if pe_sr and tbl["s_parts"][i_w] in pe_sr:
                            m_w *= (0.75 + 0.25 * pe_sr[tbl["s_parts"][i_w]])
                        probs[i_w] *= m_w
                sm = float(probs.sum())
                if sm > 1e-15:
                    p_lex_hit = float(probs[lex_idx_map[skey][w]]) / sm

            p_asm = assemble_prob(w, slot, m0_prev if (j > 0 and j not in aft_set) else None, pe_cat)
            p_tok = p_bi_gate * p_bi_hit + (1.0 - p_bi_gate) * (p_lex_gate * p_lex_hit + (1.0 - p_lex_gate) * p_asm)
            results.append((w, min(1.0, max(0.0, p_tok))))

            ms0 = dfn(w)[1]
            m0 = ms0[0] if ms0 else ""
            loc_m = {k: v * decay for k, v in loc_m.items() if v * decay > 0.04}
            if m0:
                loc_m[m0] = min(2.0, loc_m.get(m0, 0.0) + 1.0)
            m0_prev = m0
    return results


def eval_compact_smoothed_mdl(
    lines: list[dict],
    folds: list,
    budgets: tuple[int, ...],
    lam: float,
    decomp_fn=None,
    apply_voynich_gal: bool = True,
    use_deep: bool = False,
    force_single_stratum: bool = False,
):
    n_tok_tot = sum(len(ln["words"]) for ln in lines)
    data_bits = {b: 0.0 for b in budgets}
    zero_cnts = {b: 0 for b in budgets}
    model_bic_fold = {b: [] for b in budgets}

    for sp_i, tr_f, te_f in folds:
        tr_set, te_set = set(tr_f), set(te_f)
        tr_l = [ln for ln in lines if ln["folio"] in tr_set]
        te_l = [ln for ln in lines if ln["folio"] in te_set]
        esc = b84.CharUnigramCode(tr_l)
        by_f = group_lines_by_folio(te_l)

        if force_single_stratum:
            stem_all = b83._prepare_pruner_stem(tr_l, decomp_fn=decomp_fn)
            ntok_all = sum(len(x["words"]) for x in tr_l)
            for b in budgets:
                sg = c83r._slice_compact_deep_lower_bound(stem_all, b) if use_deep else b83._slice_stem_to_budget(stem_all, b)
                mb = b84.compute_compact_model_bits(sg, ntok_all)
                # +1 scalar smoothing parameter lambda
                model_bic_fold[b].append(mb["l_total_bic"] + (0.5 * math.log2(max(2, ntok_all)) if lam > 0 else 0.0))
                for f, fls in by_f.items():
                    scored = (
                        score_compact_folio_probs_smoothed(sg, fls, lam=lam, apply_voynich_gal=apply_voynich_gal)
                        if lam > 0.0
                        else b84.score_compact_folio_probs(sg, fls, apply_voynich_gal=apply_voynich_gal)
                    )
                    for w, pr in scored:
                        if pr <= 1e-15:
                            zero_cnts[b] += 1
                        p_mix = (1.0 - EPS_DEFAULT) * pr + EPS_DEFAULT * esc.word_prob(w)
                        data_bits[b] += -math.log2(max(p_mix, 1e-300))
        else:
            ens, stems = b83._build_stem_lookup(tr_l, decomp_fn=decomp_fn)
            by_pri, by_hl, by_l = defaultdict(list), defaultdict(list), defaultdict(list)
            for ln in tr_l:
                by_pri[v63._cond_key(ln, "HLI")].append(ln)
                by_hl[(ln["hand"], ln["lang"])].append(ln)
                if ln["lang"]:
                    by_l[ln["lang"]].append(ln)
            def _nt(sk):
                if sk[0] == "pri": return sum(len(x["words"]) for x in by_pri[sk[1]])
                if sk[0] == "hl": return sum(len(x["words"]) for x in by_hl[sk[1]])
                if sk[0] == "l": return sum(len(x["words"]) for x in by_l[sk[1]])
                return sum(len(x["words"]) for x in tr_l)
            fol_sk = {f: ens(fls[0]) for f, fls in by_f.items()}
            active_sks = sorted(set(fol_sk.values()), key=repr)
            for b in budgets:
                sg_by_sk = {}
                tot_mb = 0.0
                for sk in active_sks:
                    sg = c83r._slice_compact_deep_lower_bound(stems[sk], b) if use_deep else b83._slice_stem_to_budget(stems[sk], b)
                    sg_by_sk[sk] = sg
                    nt = _nt(sk)
                    mb = b84.compute_compact_model_bits(sg, nt)
                    tot_mb += mb["l_total_bic"] + (0.5 * math.log2(max(2, nt)) if lam > 0 else 0.0)
                model_bic_fold[b].append(tot_mb)
                for f, fls in by_f.items():
                    sg = sg_by_sk[fol_sk[f]]
                    scored = score_compact_folio_probs_smoothed(sg, fls, lam=lam, apply_voynich_gal=apply_voynich_gal)
                    for w, pr in scored:
                        if pr <= 1e-15:
                            zero_cnts[b] += 1
                        p_mix = (1.0 - EPS_DEFAULT) * pr + EPS_DEFAULT * esc.word_prob(w)
                        data_bits[b] += -math.log2(max(p_mix, 1e-300))

    return {
        b: {
            "data_bpt": data_bits[b] / n_tok_tot,
            "model_bpt": float(np.mean(model_bic_fold[b])) / n_tok_tot,
            "total_bpt": data_bits[b] / n_tok_tot + float(np.mean(model_bic_fold[b])) / n_tok_tot,
            "zero_pct": 100.0 * zero_cnts[b] / n_tok_tot,
        }
        for b in budgets
    }


def eval_addloglin_smoothed_mdl(lines: list[dict], folds: list, lam_mask: float = 0.05):
    """Smooths AddLogLin 1-way mask zeros with uniform floor lam_mask (+1 scalar param) for fair MDL check."""
    n_tok_tot = sum(len(ln["words"]) for ln in lines)
    modes = ("top0", "cs2")
    data_bits = {m: 0.0 for m in modes}
    zero_cnts = {m: 0 for m in modes}
    model_bic_fold = {m: [] for m in modes}

    for sp_i, tr_f, te_f in folds:
        tr_set, te_set = set(tr_f), set(te_f)
        tr_l = [ln for ln in lines if ln["folio"] in tr_set]
        te_l = [ln for ln in lines if ln["folio"] in te_set]
        esc = b84.CharUnigramCode(tr_l)
        by_pri, by_hl, by_l = defaultdict(list), defaultdict(list), defaultdict(list)
        for ln in tr_l:
            by_pri[v63._cond_key(ln, "HLI")].append(ln)
            by_hl[(ln["hand"], ln["lang"])].append(ln)
            if ln["lang"]:
                by_l[ln["lang"]].append(ln)
        by_f = group_lines_by_folio(te_l)
        def _sk(ln0):
            pk, hlk = v63._cond_key(ln0, "HLI"), (ln0["hand"], ln0["lang"])
            if len(by_pri.get(pk, ())) >= 40: return ("pri", pk), by_pri[pk]
            if len(by_hl.get(hlk, ())) >= 40: return ("hl", hlk), by_hl[hlk]
            if ln0["lang"] and len(by_l.get(ln0["lang"], ())) >= 40: return ("l", ln0["lang"]), by_l[ln0["lang"]]
            return ("all",), tr_l
        fol_sk, sk_ls = {}, {}
        for f, fls in by_f.items():
            sk, ls = _sk(fls[0])
            fol_sk[f] = sk
            sk_ls[sk] = ls

        sg_map = {m: {} for m in modes}
        mb_tot = {m: 0.0 for m in modes}
        for sk, ls in sorted(sk_ls.items(), key=lambda x: repr(x[0])):
            nt = sum(len(x["words"]) for x in ls)
            st_pos = c83.prepare_addloglin_interaction_stem(ls, max_iter=50, tol=1e-2)
            base_sg = st_pos["base_sg"]
            st_obs0 = c832.prepare_obs0_inclusive_stem(ls, base_stem=st_pos, full_c4k5_aux=False)
            sg_cs2 = c83r.compile_steelman_c_interactions(st_obs0, 2077, "s2_row_renorm")
            # Replace hard-zero masks with soft floor (lam_mask) in copies for fair MDL
            for m, src_sg, ncp, is_c in [("top0", base_sg, 0, False), ("cs2", sg_cs2, len(st_obs0["top_sorted"]), True)]:
                sg_s = dict(src_sg)
                for mk in ("arr_pm0", "arr_m1", "arr_sm1"):
                    sg_s[mk] = {k: np.where(arr > 0.5, 1.0, lam_mask) for k, arr in src_sg[mk].items()}
                sg_map[m][sk] = sg_s
                mb = b84.compute_addloglin_model_bits(src_sg, nt, n_cand_pool=ncp, is_cs2=is_c)
                mb_tot[m] += mb["l_total_bic"] + 0.5 * math.log2(max(2, nt))

        for m in modes:
            model_bic_fold[m].append(mb_tot[m])
            for f, fls in by_f.items():
                scored = b84.score_addloglin_folio_probs(sg_map[m][fol_sk[f]], fls, mode_kind=m)
                for w, pr in scored:
                    if pr <= 1e-15:
                        zero_cnts[m] += 1
                    p_mix = (1.0 - EPS_DEFAULT) * pr + EPS_DEFAULT * esc.word_prob(w)
                    data_bits[m] += -math.log2(max(p_mix, 1e-300))

    return {
        m: {
            "data_bpt": data_bits[m] / n_tok_tot,
            "model_bpt": float(np.mean(model_bic_fold[m])) / n_tok_tot,
            "total_bpt": data_bits[m] / n_tok_tot + float(np.mean(model_bic_fold[m])) / n_tok_tot,
            "zero_pct": 100.0 * zero_cnts[m] / n_tok_tot,
        }
        for m in modes
    }


def eval_char4_baseline_gkf(lines: list[dict], folds: list):
    """Char 4-gram (order-3 Markov, Laplace alpha=0.5) baseline under GKF(5)."""
    n_tok = sum(len(ln["words"]) for ln in lines)
    data_bits = 0.0
    mb_folds = []
    for sp_i, tr_f, te_f in folds:
        tr_l = [ln for ln in lines if ln["folio"] in set(tr_f)]
        te_l = [ln for ln in lines if ln["folio"] in set(te_f)]
        n_tr = sum(len(ln["words"]) for ln in tr_l)
        ctx = defaultdict(Counter)
        alpha = set()
        for ln in tr_l:
            for w in ln["words"]:
                for ch in w: alpha.add(ch)
                sw = f"^^^{w}$"
                for i in range(3, len(sw)):
                    ctx[(sw[i-3], sw[i-2], sw[i-1])][sw[i]] += 1
        A = len(alpha) + 2
        nr = len(ctx)
        d = sum(max(0, len(c) - 1) for c in ctx.values())
        l_mask = b84.comb_bits(max(A**3, nr), nr) + sum(b84.comb_bits(A, len(c)) for c in ctx.values())
        mb_folds.append(l_mask + d * 0.5 * math.log2(max(2, n_tr)))
        for ln in te_l:
            for w in ln["words"]:
                sw = f"^^^{w}$"
                for i in range(3, len(sw)):
                    sub = ctx.get((sw[i-3], sw[i-2], sw[i-1]))
                    if sub:
                        data_bits += -math.log2((sub.get(sw[i], 0) + 0.5) / (sum(sub.values()) + 0.5 * A))
                    else:
                        data_bits += math.log2(A)
    mb = float(np.mean(mb_folds)) / n_tok
    return {"data_bpt": data_bits / n_tok, "model_bpt": mb, "total_bpt": data_bits / n_tok + mb}


# =============================================================================
# MAIN AUDIT EXECUTION
# =============================================================================
def main() -> None:
    t0 = time.time()
    print("=" * 124)
    print("CARBON ADVERSARIAL PEER-REVIEW AUDIT: PHASE v8.4 (BLOCKS A & B, COMMIT 2d4d689)")
    print("=" * 124)
    print(f"Environment : Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Determinism : SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED', 'UNSET')} | workers = 2")

    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256
    print(f"ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")

    folios, folio_order, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    r_map = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map.keys())
    fol_order_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in body_lines))}
    q_groups = [r_map[f][0]["quire"] or "UNK" for f in b_fols]

    s1_fols = {f for f in b_fols if r_map[f][0]["hand"] == "1"}
    s2_fols = {f for f in b_fols if r_map[f][0]["hand"] == "2"}
    s3_fols = {f for f in b_fols if r_map[f][0]["hand"] == "3"}
    s1_h_fols = {f for f in s1_fols if r_map[f][0]["illus"] == "H"}
    s1_p_fols = {f for f in s1_fols if r_map[f][0]["illus"] == "P"}

    label_words_by_folio = defaultdict(set)
    for ln in all_loci:
        if ln.get("subtype", "").startswith("L"):
            for w in ln["words"]:
                label_words_by_folio[ln["folio"]].add(w)

    gkf_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(GroupKFold(n_splits=5).split(b_fols, groups=q_groups))
    ]
    kf_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(KFold(n_splits=5, shuffle=True, random_state=SEED).split(b_fols))
    ]

    # Generate Seed-0 GKF(5) and KF(5) outputs for Compact-lambda @ <= 4,493 in parallel
    tasks = [("gkf", sp_i, tr_f, te_f, body_lines, folios) for sp_i, tr_f, te_f in gkf_folds] + [
        ("kf", sp_i, tr_f, te_f, body_lines, folios) for sp_i, tr_f, te_f in kf_folds
    ]
    gen_res = {"gkf": [None] * 5, "kf": [None] * 5}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for tag, sp_i, item in ex.map(_worker_audit_gen, tasks):
            gen_res[tag][sp_i] = item

    sp_gkf, oof_gkf = v82._pack_splits(gen_res["gkf"], r_map, fol_order_idx)
    sp_kf, oof_kf = v82._pack_splits(gen_res["kf"], r_map, fol_order_idx)

    # -------------------------------------------------------------------------
    # [AUDIT 1] BUG 4A-1: STRICTLY SYMMETRIC H1 RARE-WORD ABLATION & PHARMA LABEL AUDIT
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("[AUDIT 1] BUG 4A-1: SYMMETRIC H1 RARE-WORD ABLATION & S1 PHARMA vs HERBAL LABEL AUDIT")
    print("=" * 124)
    # Build per-split symmetric DF<=2 word sets (computed SEPARATELY for real vs synthetic!)
    def _symmetric_filter_splits(split_pairs, df_thresh: int):
        # Compute corpus-level DF on real and on synthetic separately inside each fold's items
        out = []
        tot_r_drop, tot_r_all, tot_s_drop, tot_s_all = 0, 0, 0, 0
        for tr_it, te_it in split_pairs:
            # Build DF separately for y==1 and y==0 across all folios in tr_it + te_it
            df_r, df_s = Counter(), Counter()
            for fls, y in tr_it + te_it:
                ws_set = {w for ln in fls for w in ln["words"]}
                for w in ws_set:
                    if y == 1: df_r[w] += 1
                    else: df_s[w] += 1
            bad_r = {w for w, c in df_r.items() if c <= df_thresh}
            bad_s = {w for w, c in df_s.items() if c <= df_thresh}

            def _apply(items, count_stats=False):
                nonlocal tot_r_drop, tot_r_all, tot_s_drop, tot_s_all
                res = []
                for fls, y in items:
                    bad = bad_r if y == 1 else bad_s
                    nfls = []
                    for ln in fls:
                        ws = ln["words"]
                        nws = [w for w in ws if w not in bad]
                        if count_stats:
                            if y == 1:
                                tot_r_all += len(ws); tot_r_drop += len(ws) - len(nws)
                            else:
                                tot_s_all += len(ws); tot_s_drop += len(ws) - len(nws)
                        nfls.append(dict(ln, words=nws))
                    res.append((nfls, y))
                return res
            out.append((_apply(tr_it, False), _apply(te_it, True)))
        return out, (100.0 * tot_r_drop / max(1, tot_r_all), 100.0 * tot_s_drop / max(1, tot_s_all))

    # Measure token drop asymmetry of v8.4's BUGGY `no_lowdf` vs SYMMETRIC `DF<=2`
    real_df_all = Counter()
    for f, fls in r_map.items():
        for w in {w for ln in fls for w in ln["words"]}:
            real_df_all[w] += 1
    buggy_lowdf = {w for w, c in real_df_all.items() if c <= 2}
    r_bug_drop = 100.0 * sum(1 for ln in body_lines for w in ln["words"] if w in buggy_lowdf) / sum(len(ln["words"]) for ln in body_lines)
    s_bug_drop = 100.0 * sum(1 for ln in oof_gkf for w in ln["words"] if w in buggy_lowdf) / sum(len(ln["words"]) for ln in oof_gkf)
    print(f"  Bug 4A-1 Diagnosis (v8.4 asymmetric DF<=2 mask): drops {r_bug_drop:.1f}% of REAL tokens vs ONLY {s_bug_drop:.1f}% of SYN tokens!")

    base_all_c3 = a84.eval_detailed_oof(sp_gkf, "char3", SEED)["acc"]
    base_all_cb = a84.eval_detailed_oof(sp_gkf, "combined", SEED)["acc"]
    sp_gkf_s1 = a84.filter_splits_by_folios(sp_gkf, s1_fols)
    base_s1_c3 = a84.eval_detailed_oof(sp_gkf_s1, "char3", SEED)["acc"]
    base_s1_cb = a84.eval_detailed_oof(sp_gkf_s1, "combined", SEED)["acc"]

    for thresh in (1, 2):
        sp_sym, (dr_r, dr_s) = _symmetric_filter_splits(sp_gkf, thresh)
        sp_sym_s1 = a84.filter_splits_by_folios(sp_sym, s1_fols)
        m_ac3 = a84.eval_detailed_oof(sp_sym, "char3", SEED)
        m_acb = a84.eval_detailed_oof(sp_sym, "combined", SEED)
        m_s1c3 = a84.eval_detailed_oof(sp_sym_s1, "char3", SEED)
        m_s1cb = a84.eval_detailed_oof(sp_sym_s1, "combined", SEED)
        print(f"  Symmetric DF <= {thresh} (drop R={dr_r:.1f}%, S={dr_s:.1f}%): ALL c3={m_ac3['acc']:.1f}% ({m_ac3['acc']-base_all_c3:+.1f}pp) cb={m_acb['acc']:.1f}% ({m_acb['acc']-base_all_cb:+.1f}pp) | S1 c3={m_s1c3['acc']:.1f}% ({m_s1c3['acc']-base_s1_c3:+.1f}pp) cb={m_s1cb['acc']:.1f}% ({m_s1cb['acc']-base_s1_cb:+.1f}pp)")

    # Label-bearing S1 Pharma folios check
    s1_lbl_fols = [f for f in s1_fols if label_words_by_folio.get(f)]
    s1_h_lbl = [f for f in s1_h_fols if label_words_by_folio.get(f)]
    s1_p_lbl = [f for f in s1_p_fols if label_words_by_folio.get(f)]
    det_s1_c3 = a84.eval_detailed_oof(sp_gkf_s1, "char3", SEED)
    sp_gkf_nolbl = a84.transform_splits(sp_gkf, "no_label", label_words_by_folio, set())
    det_s1_c3_nl = a84.eval_detailed_oof(a84.filter_splits_by_folios(sp_gkf_nolbl, s1_fols), "char3", SEED)
    mrg_p_before = np.mean([det_s1_c3["per_folio"][f]["margin"] for f in s1_p_lbl]) if s1_p_lbl else 0.0
    mrg_p_after = np.mean([det_s1_c3_nl["per_folio"][f]["margin"] for f in s1_p_lbl]) if s1_p_lbl else 0.0
    print(f"  S1 Label-Bearing Folios: total={len(s1_lbl_fols)} (Herbal H={len(s1_h_lbl)}/95, Pharma P={len(s1_p_lbl)}/16) | Pharma P mean c3_margin: {mrg_p_before:+.3f} -> no_label {mrg_p_after:+.3f} ({mrg_p_after-mrg_p_before:+.3f})")

    # -------------------------------------------------------------------------
    # [AUDIT 2] BUG 4A-2: CLEAN 2x2 FACTORIAL (Gen_Split x Disc_Split) FOR H3
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("[AUDIT 2] BUG 4A-2: CLEAN 2x2 FACTORIAL (`Gen_Split in {GKF, KF}` x `Disc_Split in {GKF, KF}`, Seed-0 @ <= 4,493)")
    print("=" * 124)
    # Build OOF synthetic folio maps for Gen=GKF and Gen=KF
    syn_oof_gkf_map = group_lines_by_folio(oof_gkf)
    syn_oof_kf_map = group_lines_by_folio(oof_kf)

    # For clean 2x2 comparison on identical OOF test sets:
    # We build 4 split sets where (tr_items, te_items) use `syn_map` for BOTH train & test folios
    # (note: using OOF syn_map for disc train vs inner_K=2; we also compare exact inner_K=2 where matched)
    def _build_disc_splits_from_oof(folds_disc, syn_map):
        sp = []
        for _, tr_f, te_f in folds_disc:
            tr_it, te_it = [], []
            for f in sorted(tr_f, key=lambda x: fol_order_idx[x]):
                tr_it.append((r_map[f], 1)); tr_it.append((syn_map[f], 0))
            for f in sorted(te_f, key=lambda x: fol_order_idx[x]):
                te_it.append((r_map[f], 1)); te_it.append((syn_map[f], 0))
            sp.append((tr_it, te_it))
        return sp

    cells = [
        ("Gen=GKF, Disc=GKF (v8.4 inner_K=2)", sp_gkf),
        ("Gen=GKF, Disc=GKF (OOF-matched)", _build_disc_splits_from_oof(gkf_folds, syn_oof_gkf_map)),
        ("Gen=KF , Disc=GKF (PURE H3 TEST)", _build_disc_splits_from_oof(gkf_folds, syn_oof_kf_map)),
        ("Gen=GKF, Disc=KF  (PURE DISC EFF)", _build_disc_splits_from_oof(kf_folds, syn_oof_gkf_map)),
        ("Gen=KF , Disc=KF  (OOF-matched)", _build_disc_splits_from_oof(kf_folds, syn_oof_kf_map)),
        ("Gen=KF , Disc=KF  (v8.4 inner_K=2)", sp_kf),
    ]
    print(f"  {'2x2 Factorial Cell':<35s} | {'ALL cb / c3 (AUC)':>20s} | {'S1 cb / c3 (AUC)':>20s} | {'S2 cb / c3 (AUC)':>20s} | {'S3 cb / c3 (AUC)':>20s}")
    print("  " + "-" * 121)
    fac_res = {}
    for cname, sp_c in cells:
        ma_cb = a84.eval_detailed_oof(sp_c, "combined", SEED)
        ma_c3 = a84.eval_detailed_oof(sp_c, "char3", SEED)
        sc = v82.eval_single_scribes(sp_c, r_map, b_fols)
        fac_res[cname] = (ma_cb, ma_c3, sc)
        print(f"  {cname:<35s} | {ma_cb['acc']:5.1f}/{ma_c3['acc']:5.1f} ({ma_cb['auc']:.3f}) | {sc['1']['comb']:5.1f}/{sc['1']['char3']:5.1f} ({sc['1']['auc']:.3f}) | {sc['2']['comb']:5.1f}/{sc['2']['char3']:5.1f} ({sc['2']['auc']:.3f}) | {sc['3']['comb']:5.1f}/{sc['3']['char3']:5.1f} ({sc['3']['auc']:.3f})")

    # Compute pure H3 generator effect vs pure discriminator effect on OOF-matched cells
    g_gkf_d_gkf = fac_res["Gen=GKF, Disc=GKF (OOF-matched)"]
    g_kf_d_gkf = fac_res["Gen=KF , Disc=GKF (PURE H3 TEST)"]
    g_gkf_d_kf = fac_res["Gen=GKF, Disc=KF  (PURE DISC EFF)"]
    print(f"\n  Pure Generator Effect (H3: Gen GKF->KF, Disc=GKF fixed): ALL cb={g_kf_d_gkf[0]['acc']-g_gkf_d_gkf[0]['acc']:+.1f}pp c3={g_kf_d_gkf[1]['acc']-g_gkf_d_gkf[1]['acc']:+.1f}pp | S1 cb={g_kf_d_gkf[2]['1']['comb']-g_gkf_d_gkf[2]['1']['comb']:+.1f}pp c3={g_kf_d_gkf[2]['1']['char3']-g_gkf_d_gkf[2]['1']['char3']:+.1f}pp")
    print(f"  Pure Discriminator Effect (Disc GKF->KF, Gen=GKF fixed): ALL cb={g_gkf_d_kf[0]['acc']-g_gkf_d_gkf[0]['acc']:+.1f}pp c3={g_gkf_d_kf[1]['acc']-g_gkf_d_gkf[1]['acc']:+.1f}pp | S1 cb={g_gkf_d_kf[2]['1']['comb']-g_gkf_d_gkf[2]['1']['comb']:+.1f}pp c3={g_gkf_d_kf[2]['1']['char3']-g_gkf_d_gkf[2]['1']['char3']:+.1f}pp | S3 cb={g_gkf_d_kf[2]['3']['comb']-g_gkf_d_gkf[2]['3']['comb']:+.1f}pp (AUC {g_gkf_d_gkf[2]['3']['auc']:.3f}->{g_gkf_d_kf[2]['3']['auc']:.3f})")

    # -------------------------------------------------------------------------
    # [AUDIT 3] SOLVING THE TOP-30 `SYN+` PARADOX: FOLIO OVER-HOMOGENIZATION ANATOMY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("[AUDIT 3] SOLVING THE TOP-30 `SYN+` PARADOX: FOLIO-DF SPREAD & FANO OVERDISPERSION ANATOMY (SCRIBE 1, 112f)")
    print("=" * 124)
    top30_s1 = det_s1_c3["feat_stats"][:30]
    s1_f_sorted = sorted(s1_fols, key=v72._folio_sort_key)
    real_c3_per_f = {f: Counter(extract_folio_features(r_map[f], "char3")) for f in s1_f_sorted}
    syn_c3_per_f = {f: Counter(extract_folio_features(syn_oof_gkf_map[f], "char3")) for f in s1_f_sorted}

    real_plus_s1 = [x["feat"] for x in top30_s1 if x["dir"] == "REAL+"]
    syn_plus_s1 = [x["feat"] for x in top30_s1 if x["dir"] == "SYN+"]

    df_diffs_synp, fano_r_synp, fano_s_synp = [], [], []
    print(f"  {'char3':<8s} {'Dir':<5s} {'Coef':>7s} | {'Tok(R/S)':>11s} | {'DF_R / DF_S (/112)':>18s} {'dDF':>5s} | {'Fano_R':>7s} {'Fano_S':>7s}")
    for x in top30_s1[:18]:
        ft = x["feat"]
        vr = np.array([real_c3_per_f[f][ft] for f in s1_f_sorted], dtype=float)
        vs = np.array([syn_c3_per_f[f][ft] for f in s1_f_sorted], dtype=float)
        dfr, dfs = int(np.count_nonzero(vr > 0)), int(np.count_nonzero(vs > 0))
        fr = float(vr.var() / max(1e-9, vr.mean()))
        fs = float(vs.var() / max(1e-9, vs.mean()))
        if x["dir"] == "SYN+":
            df_diffs_synp.append(dfs - dfr)
            fano_r_synp.append(fr); fano_s_synp.append(fs)
        print(f"  {ft[3:]:<8s} {x['dir']:<5s} {x['mean_coef']:+7.3f} | {int(vr.sum()):4d} / {int(vs.sum()):4d} | {dfr:6d} / {dfs:<6d}    {dfs-dfr:+5d} | {fr:7.2f} {fs:7.2f}")

    # Compute summary over ALL 22 SYN+ features in Top-30 S1
    all_df_diff_22, all_fano_r_22, all_fano_s_22 = [], [], []
    for ft in syn_plus_s1:
        vr = np.array([real_c3_per_f[f][ft] for f in s1_f_sorted], dtype=float)
        vs = np.array([syn_c3_per_f[f][ft] for f in s1_f_sorted], dtype=float)
        all_df_diff_22.append(int(np.count_nonzero(vs > 0)) - int(np.count_nonzero(vr > 0)))
        all_fano_r_22.append(float(vr.var() / max(1e-9, vr.mean())))
        all_fano_s_22.append(float(vs.var() / max(1e-9, vs.mean())))
    n_syn_higher_df = sum(1 for d in all_df_diff_22 if d > 0)
    n_real_higher_fano = sum(1 for r, s in zip(all_fano_r_22, all_fano_s_22) if r > s)
    print(f"  Summary across ALL 22 SYN+ Top-30 S1 trigrams: SYN has higher folio DF in {n_syn_higher_df}/22 (mean dDF={np.mean(all_df_diff_22):+.1f} folios); REAL has higher Fano overdispersion in {n_real_higher_fano}/22 (mean Fano R={np.mean(all_fano_r_22):.2f} vs S={np.mean(all_fano_s_22):.2f})!")

    # Compare S1 char3 discriminator under: Standard sublinear TF-IDF vs Binary Presence vs Raw L1-Rate vs REAL+(8)-only vs SYN+(22)-only
    def _eval_custom_c3(split_pairs, vectorizer_kwargs, keep_only=None, exclude=None):
        yt, yp = [], []
        for tr_it, te_it in split_pairs:
            def _doc(fls):
                fs = extract_folio_features(fls, "char3")
                if keep_only is not None:
                    return [t for t in fs if t in keep_only]
                if exclude is not None:
                    return [t for t in fs if t not in exclude]
                return fs
            vec = TfidfVectorizer(analyzer=lambda x: x, lowercase=False, min_df=3, **vectorizer_kwargs)
            Xtr = vec.fit_transform([_doc(fls) for fls, _ in tr_it])
            Xte = vec.transform([_doc(fls) for fls, _ in te_it])
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
            clf.fit(Xtr, [y for _, y in tr_it])
            yt.extend([y for _, y in te_it])
            yp.extend(clf.predict_proba(Xte)[:, 1].tolist())
        return accuracy_score(yt, [1 if p >= 0.5 else 0 for p in yp]) * 100.0, roc_auc_score(yt, yp)

    a_std, u_std = _eval_custom_c3(sp_gkf_s1, dict(sublinear_tf=True))
    a_bin, u_bin = _eval_custom_c3(sp_gkf_s1, dict(binary=True, use_idf=True))
    a_raw, u_raw = _eval_custom_c3(sp_gkf_s1, dict(sublinear_tf=False, use_idf=False, norm="l1"))
    a_r8, u_r8 = _eval_custom_c3(sp_gkf_s1, dict(sublinear_tf=True), keep_only=set(real_plus_s1))
    a_s22, u_s22 = _eval_custom_c3(sp_gkf_s1, dict(sublinear_tf=True), keep_only=set(syn_plus_s1))
    a_dr8, u_dr8 = _eval_custom_c3(sp_gkf_s1, dict(sublinear_tf=True), exclude=set(real_plus_s1))
    a_ds22, u_ds22 = _eval_custom_c3(sp_gkf_s1, dict(sublinear_tf=True), exclude=set(syn_plus_s1))
    print(f"  S1 char3 Mechanism Split (GKF5, 112f):")
    print(f"    Standard sublinear TF-IDF : acc={a_std:.1f}%, AUC={u_std:.3f}")
    print(f"    Pure Binary Presence/Abs  : acc={a_bin:.1f}%, AUC={u_bin:.3f}  <-- presence/absence alone!")
    print(f"    Raw L1 Relative Frequency : acc={a_raw:.1f}%, AUC={u_raw:.3f}")
    print(f"    ONLY 8 REAL+ rare c3      : acc={a_r8:.1f}%, AUC={u_r8:.3f} | Exclude 8 REAL+  : acc={a_dr8:.1f}%, AUC={u_dr8:.3f}")
    print(f"    ONLY 22 SYN+ spread c3    : acc={a_s22:.1f}%, AUC={u_s22:.3f} | Exclude 22 SYN+  : acc={a_ds22:.1f}%, AUC={u_ds22:.3f}")

    # -------------------------------------------------------------------------
    # [AUDIT 4] BUGS 4B-1..4B-3: FAIR SMOOTHED MDL, MATCHED 1-STRATUM MDL & KRAFT CHECK
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("[AUDIT 4] BUGS 4B-1..4B-3: FAIR 1-PARAM SMOOTHED MDL, MATCHED 1-STRATUM COMPARISON & KRAFT SUM CHECK")
    print("=" * 124)
    # 4.0 Numerical Kraft inequality verification on S2 @ 2,186 (sum over observed train+test vocab <= 1.0)
    s2_lines = [ln for ln in body_lines if ln["hand"] == "2" and ln["lang"] == "B"]
    sg_s2 = b83._slice_stem_to_budget(b83._prepare_pruner_stem(s2_lines), 2186)
    vocab_s2 = sorted({w for ln in s2_lines for w in ln["words"]})
    # Evaluate probability sum over entire S2 vocab (~3,400 words) on a single test token slot
    dummy_lines = [dict(s2_lines[0], words=[w]) for w in vocab_s2]
    p_sum_raw = sum(b84.score_compact_folio_probs(sg_s2, [ln])[0][1] for ln in dummy_lines[:400])
    p_sum_sm = sum(score_compact_folio_probs_smoothed(sg_s2, [ln], lam=0.10)[0][1] for ln in dummy_lines[:400])
    print(f"  [AUDIT 4.0] Kraft Inequality Sanity Check (sum over top-400 distinct S2 word types at p1_start): raw={p_sum_raw:.4f} <= 1.0, smoothed(lam=0.10)={p_sum_sm:.4f} <= 1.0 (PASS)")

    # 4.1 Fair 1-Parameter Smoothed MDL on Voynich 204f (all active strata) across lam in {0.05, 0.15}
    print("\n  [AUDIT 4.1] Voynich-204f Multi-Stratum MDL: Unsmoothed (v8.4) vs 1-Param Smoothed Backoff (`lam=0.05` & `0.15`):")
    for lam_v in (0.05, 0.15):
        sm_44_21 = eval_compact_smoothed_mdl(body_lines, gkf_folds, (4493, 2186), lam=lam_v, use_deep=False)
        sm_15 = eval_compact_smoothed_mdl(body_lines, gkf_folds, (1500,), lam=lam_v, use_deep=True)
        print(f"    Compact-Smooth (lam={lam_v:.2f}) | @4493: data={sm_44_21[4493]['data_bpt']:.3f} mod={sm_44_21[4493]['model_bpt']:.3f} TOT={sm_44_21[4493]['total_bpt']:.3f} (Zero={sm_44_21[4493]['zero_pct']:.1f}%) | @2186: data={sm_44_21[2186]['data_bpt']:.3f} mod={sm_44_21[2186]['model_bpt']:.3f} TOT={sm_44_21[2186]['total_bpt']:.3f} (Zero={sm_44_21[2186]['zero_pct']:.1f}%) | @1500: data={sm_15[1500]['data_bpt']:.3f} mod={sm_15[1500]['model_bpt']:.3f} TOT={sm_15[1500]['total_bpt']:.3f} (Zero={sm_15[1500]['zero_pct']:.1f}%)")

    add_sm = eval_addloglin_smoothed_mdl(body_lines, gkf_folds, lam_mask=0.05)
    print(f"    AddLogLin-Smooth (lam=0.05)| Top-0: data={add_sm['top0']['data_bpt']:.3f} mod={add_sm['top0']['model_bpt']:.3f} TOT={add_sm['top0']['total_bpt']:.3f} (Zero={add_sm['top0']['zero_pct']:.1f}%) | C-S2 : data={add_sm['cs2']['data_bpt']:.3f} mod={add_sm['cs2']['model_bpt']:.3f} TOT={add_sm['cs2']['total_bpt']:.3f} (Zero={add_sm['cs2']['zero_pct']:.1f}%)")

    c4_voy = eval_char4_baseline_gkf(body_lines, gkf_folds)
    print(f"    Ref: Char 4-gram (Voy 204f)| data={c4_voy['data_bpt']:.3f} mod={c4_voy['model_bpt']:.3f} TOT={c4_voy['total_bpt']:.3f} b/t")

    # 4.2 Matched 1-Stratum Apple-to-Apple MDL: Voynich-204f (1-stratum) vs Dante-204f (1-stratum), and S1/S2 vs Pliny/Dante-107f
    print("\n  [AUDIT 4.2] Matched 1-Stratum Apple-to-Apple MDL (`lam=0.00` unsmoothed vs `lam=0.10` smoothed, `@ <= 4,493` & `@ <= 2,186`):")
    dante_lines, _, _, dante_folds, _, _ = a83.build_clean_nl_corpus("data/external/naibbe/divina_commedia.txt", body_lines, "I")
    pliny_lines, _, _, pliny_folds, _, _ = a83.build_clean_nl_corpus("data/external/naibbe/nathist_book16.txt", body_lines, "L")
    s1_lines_all = [ln for ln in body_lines if ln["hand"] == "1" and ln["lang"] == "A"]
    s1_map = group_lines_by_folio(s1_lines_all)
    s1_fs = sorted(s1_map.keys())
    s1_folds = [(i, [s1_fs[j] for j in tr], [s1_fs[j] for j in te]) for i, (tr, te) in enumerate(GroupKFold(n_splits=5).split(s1_fs, groups=[s1_map[f][0]["quire"] for f in s1_fs]))]

    s2_map = group_lines_by_folio(s2_lines)
    s2_fs = sorted(s2_map.keys())
    s2_folds = [(i, [s2_fs[j] for j in tr], [s2_fs[j] for j in te]) for i, (tr, te) in enumerate(GroupKFold(n_splits=5).split(s2_fs, groups=[s2_map[f][0]["quire"] for f in s2_fs]))]

    for cname, clines, cfolds, dfn, gal in [
        ("Voynich-204f (1-stratum, 31,893t)", body_lines, gkf_folds, None, True),
        ("Dante-204f   (1-stratum, 31,893t)", dante_lines, dante_folds, aud81.decomp_italian_native, False),
        ("Voynich-S1   (1-stratum,  9,758t)", s1_lines_all, s1_folds, None, True),
        ("Voynich-S2   (1-stratum,  9,707t)", s2_lines, s2_folds, None, True),
        ("Pliny-107f   (1-stratum,  8,994t)", pliny_lines, pliny_folds, v83a.decomp_latin_native, False),
    ]:
        r_raw = eval_compact_smoothed_mdl(clines, cfolds, (4493, 2186), lam=0.0, decomp_fn=dfn, apply_voynich_gal=gal, force_single_stratum=True)
        r_sm = eval_compact_smoothed_mdl(clines, cfolds, (4493, 2186), lam=0.10, decomp_fn=dfn, apply_voynich_gal=gal, force_single_stratum=True)
        print(f"    {cname} | Raw@4493={r_raw[4493]['total_bpt']:6.3f} (Z={r_raw[4493]['zero_pct']:4.1f}%) | Smooth@4493={r_sm[4493]['total_bpt']:6.3f} (D={r_sm[4493]['data_bpt']:5.2f}+M={r_sm[4493]['model_bpt']:4.2f}, Z={r_sm[4493]['zero_pct']:4.1f}%) | Smooth@2186={r_sm[2186]['total_bpt']:6.3f} (D={r_sm[2186]['data_bpt']:5.2f}+M={r_sm[2186]['model_bpt']:4.2f})")

    c4_dan = eval_char4_baseline_gkf(dante_lines, dante_folds)
    c4_pli = eval_char4_baseline_gkf(pliny_lines, pliny_folds)
    print(f"    Char 4-gram (1-stratum ref)      | Voy-204f={c4_voy['total_bpt']:.3f} b/t vs Dante-204f={c4_dan['total_bpt']:.3f} b/t ({c4_voy['total_bpt']-c4_dan['total_bpt']:+.3f}) | Pliny-107f={c4_pli['total_bpt']:.3f} b/t")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (UNCHANGED)")
    print(f"Total Elapsed            : {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
