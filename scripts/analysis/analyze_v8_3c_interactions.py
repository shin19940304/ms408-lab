#!/usr/bin/env python3
"""
Phase v8.3c: SteelMan-AddLogLin-1WayMasked + Top-N 2/3-Way Interactions Scan (Block C, Seed-0 Grid & Controls).

Pre-registered plan: `v8_3_experiment_plan.md` (Block C: Sections C.1 - C.4).
  - Base model: `SteelMan-AddLogLin-1WayMasked` (`v8.2r`, `2,416` all-inclusive params on S2, `2,557` on S1;
    shares identical `K=200` `lex_shared`, `fast_bi_c`, `_part_echo_v3_clean`, folio waves, and collision
    mechanics with `C12v4r-True2k3`).
  - `[C.0]` Integrity, Poison-Canary, `N=0` Bit-Identity (`31,893 / 31,893` OOF tokens identical to
    `a82.gen_steelman_addloglin_folio`), and Optimizer Convergence Audit (`Caveat C3`: `max_iter=50, tol=1e-2`
    vs fully converged `max_iter=300, tol=1e-4` with per-head `n_iter_` diagnostics).
  - `[C.1]` Train-only attested 2/3-way morphological interaction cells across the 4 generative heads:
      * Suffix head `S`: 2-way `(Slot9, S)`, `(M_last, S)`, `(Tmpl>=2, S)`;
        3-way `(SlotG5, P, S)`, `(M_prev, M_last, S)`, `(P, M_last, S)`, `(P, Tmpl>=2, S)`
      * Template head `T`: 2-way `(P, Tmpl_or_None)`
      * Core start head `M0`: 2-way `(P, M0)`, 3-way `(SlotG5, P, M0)`
      * Core continuation head `MC`: 2-way `(M_prev, M_next)`, 3-way `(M_prev2, M_prev, M_next)`, `(P, M_prev, M_next)`
    2-way cells are ranked by multinomial/Poisson LLR deviance `G^2(obs, exp_add)` against the fitted 1-way additive
    model; 3-way cells are ranked strictly by incremental 3-way residual deviance `G^2(obs, exp_after_2way)` beyond
    2-way. Each selected cell stores `+1` scalar logit offset `gamma = clip(log((obs + 0.5) / (exp_add + 0.5)), -4, +4)`
    applied with specific-context override (zero double-counting).
  - `[C.2]` Primary Seed-0 `GKF(5)` Scan:
      * `Top-N` for `N in {0, 100, 300, 500, 1000, 2077}` (`2,416 + 2,077 = 4,493` all-incl on S2)
      * `Random-N` (`N in {500, 2077}`, uniform sample of attested cells, `SEED + 303`)
      * `Freq-N` (`N in {500, 2077}`, top-`N` by raw training frequency `obs`)
  - `[C.3]` Auxiliary-Machinery Diagnostic Bridge (strictly separated from pre-registered `H3` decision):
      * Tests replacing shared `lex_shared` (`199p`) with `Compact-4k5`'s 6-slot `lex_tables` at `N=0` and `Top-500`
        to decompose the `79.9% -> 61.5%` gap into morphological part interactions vs slot-specific lexicon structure.

Determinism: SEED = 42, PYTHONHASHSEED = 42, single-thread BLAS per worker (`max_workers=2`), ZL3b-n.txt read-only.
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
import warnings

import numpy as np
import scipy
import scipy.sparse
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold

from analyze_v5_6_leakfree_c8_and_audit import get_core, group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_1_residual_templates as v81
import analyze_v8_2_compact_additive_and_s1 as v82
import audit_v8_1_carbon_review as aud81
import audit_v8_2_carbon_review as a82
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = a82.THREE_SEEDS_GKF
N_GRID = (0, 100, 300, 500, 1000, 2077)
CTRL_NS = (500, 2077)
TIME_LIMIT_S = 540.0


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _g2_deviance(obs: float, exp_val: float) -> float:
    e = max(float(exp_val), 1e-9)
    o = float(obs)
    if o <= 0.0:
        return 2.0 * e
    return max(0.0, 2.0 * (o * math.log(o / e) - (o - e)))


def _fit_softmax_with_diag(X_rows, y_idx, n_feat, n_cls, C=1.5, prune_eps=0.28, max_iter=50, tol=1e-2):
    if not X_rows or n_cls <= 1:
        return np.zeros((n_feat, max(1, n_cls)), dtype=np.float64), np.zeros(max(1, n_cls), dtype=np.float64), 0, 0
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
        return W, b, 0, 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X_sp = scipy.sparse.csr_matrix(X)
        clf = LogisticRegression(C=C, max_iter=max_iter, tol=tol, random_state=SEED, solver="lbfgs")
        clf.fit(X_sp, y, sample_weight=sw)
    n_it = int(np.max(clf.n_iter_))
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
    n_p = int(np.count_nonzero(W)) + max(0, len(present) - 1)
    return W, b, n_p, n_it


def prepare_addloglin_interaction_stem(
    train_lines: list[dict],
    decomp_fn=None,
    max_iter: int = 50,
    tol: float = 1e-2,
    use_slot_lex: bool = False,
    force_diag: bool = False,
) -> dict:
    """
    Builds `SteelMan-AddLogLin-1WayMasked` AND extracts all train-only attested 2/3-way morphological
    interaction candidate cells across heads `(S, T, M0, MC)`.
    When `max_iter=50, tol=1e-2, use_slot_lex=False` and `N=0`, generates 100.000% bit-identical OOF
    tokens to `a82.gen_steelman_addloglin_folio`.
    """
    if max_iter == 50 and abs(tol - 1e-2) < 1e-12 and not force_diag:
        base_sg = dict(a82.build_steelman_addloglin_params(train_lines, support_masked=True, decomp_fn=decomp_fn))
        n_iters = None
    else:
        # Strict convergence diagnostic fit (`Caveat C3`)
        base_rep = a82.build_c12v4r_repaired_params(train_lines, mode="true_2k3", decomp_fn=decomp_fn)
        dfn0 = base_rep["decomp_fn"]
        allow_P = sorted(base_rep["allow_P"])
        allow_M = sorted(base_rep["allow_M"])
        allow_S = sorted(base_rep["allow_S"])
        allow_P_set, allow_M_set, allow_S_set = set(allow_P), set(allow_M), set(allow_S)
        allow_T = base_rep["allow_T"]
        lex_set = set(base_rep["lex_shared"]["words"])
        g_m = 8
        wc_all = Counter(w for ln in train_lines for w in ln["words"])
        m_prof = defaultdict(Counter)
        for w, cnt in sorted(wc_all.items()):
            p, ms, s = dfn0(w)
            for ia, a in enumerate(ms):
                m_prof[a][("N", ms[ia + 1] if ia + 1 < len(ms) else "<E>")] += cnt
            if ms:
                m_prof[ms[-1]][("S", s)] += cnt
        m_grp = v82._cluster_train_only(allow_M, m_prof, g_m)
        m_grp["^"] = g_m
        m_grp["^0"] = g_m + 1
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
        mask_pm0, mask_m1, mask_sm1 = defaultdict(set), defaultdict(set), defaultdict(set)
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
                if w in lex_set:
                    continue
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
                slgi = slg_to_i[v82.SLOT_G5[slot]]
                p, ms, s = dfn0(w)
                if p in allow_P_set and s in allow_S_set and all(a in allow_M_set for a in ms):
                    l2 = ms[-2] if len(ms) >= 2 else "^"
                    l1 = ms[-1] if len(ms) >= 1 else "^"
                    X_s.append([slgi, off_s_p + p_to_i[p], off_s_m1 + m_grp[l1], off_s_m2 + m_grp[l2]])
                    y_s.append(s_to_i[s])
                    mask_sm1[l1].add(s_to_i[s])
                    if ms not in allow_T:
                        seq = list(ms) + ["<E>"]
                        p2, p1 = "^0", "^"
                        for ia, a in enumerate(seq):
                            ai = m_to_i[a]
                            if ia == 0:
                                X_m0.append([slgi, off_m0_p + p_to_i[p]])
                                y_m0.append(ai)
                                mask_pm0[p].add(ai)
                            else:
                                X_mc.append([p_to_i[p], off_mc_m1 + m_grp[p1], off_mc_m2 + m_grp[p2]])
                                y_mc.append(ai)
                                mask_m1[p1].add(ai)
                            p2, p1 = p1, a
        W_s, b_s, np_s, it_s = _fit_softmax_with_diag(X_s, y_s, nf_s, len(allow_S), 1.5, 0.28, max_iter, tol)
        W_m0, b_m0, np_m0, it_m0 = _fit_softmax_with_diag(X_m0, y_m0, nf_m0, len(m_out), 1.5, 0.28, max_iter, tol)
        W_mc, b_mc, np_mc, it_mc = _fit_softmax_with_diag(X_mc, y_mc, nf_mc, len(m_out), 1.5, 0.28, max_iter, tol)
        n_iters = (it_s, it_m0, it_mc)
        arr_pm0, arr_m1, arr_sm1 = {}, {}, {}
        n_mask_dof = 0
        for pk, idxs in mask_pm0.items():
            mk = np.zeros(len(m_out), dtype=np.float64)
            for idx in idxs:
                mk[idx] = 1.0
            arr_pm0[pk] = mk
            n_mask_dof += len(idxs)
        for p1k, idxs in mask_m1.items():
            mk = np.zeros(len(m_out), dtype=np.float64)
            for idx in idxs:
                mk[idx] = 1.0
            arr_m1[p1k] = mk
            n_mask_dof += len(idxs)
        for l1k, idxs in mask_sm1.items():
            mk = np.zeros(len(allow_S), dtype=np.float64)
            for idx in idxs:
                mk[idx] = 1.0
            arr_sm1[l1k] = mk
            n_mask_dof += len(idxs)
        tab_p = (
            np_s + np_m0 + np_mc + len(allow_M) + n_mask_dof
            + max(0, len(base_rep["lex_shared"]["words"]) - 1)
            + v82._cnt_table_params(base_rep["lex_sl_ratios"])
            + sum(1 + max(0, len(t[1]) - 1) for t in base_rep["fast_bi_c"].values())
            + v82._cnt_table_params(base_rep["d_slot_p"])
            + max(0, len(base_rep["tmpl_base"][0]) - 1)
            + v82._cnt_table_params(base_rep["r_tmpl_pm0"])
            + v82._cnt_table_params(base_rep["m1_trans_ratio"])
            + v82._cnt_table_params(base_rep["pe_p_ratio"])
            + v82._cnt_table_params(base_rep["pe_s_ratio"])
            + v82._cnt_table_params(base_rep["pe_m0_ratio"])
            + 2
        )
        base_sg = dict(base_rep)
        base_sg.update({
            "mode_r": "steelman_add",
            "support_masked": True,
            "allow_P_list": allow_P, "allow_S_list": allow_S, "m_out": m_out,
            "p_to_i": p_to_i, "slg_to_i": slg_to_i, "m_grp": m_grp,
            "W_s": W_s, "b_s": b_s, "off_s": (off_s_p, off_s_m1, off_s_m2),
            "W_m0": W_m0, "b_m0": b_m0, "off_m0_p": off_m0_p,
            "W_mc": W_mc, "b_mc": b_mc, "off_mc": (off_mc_m1, off_mc_m2),
            "arr_pm0": arr_pm0, "arr_m1": arr_m1, "arr_sm1": arr_sm1,
            "tabular_free_params": tab_p,
        })

    if use_slot_lex:
        # Diagnostic C.3 bridge only: swap `lex_shared` + `lex_sl_ratios` for 6-slot `lex_tables`
        c4k5 = v82.build_c12v4_params(
            train_lines, k_lex=200, b_parts=75, n_templates=80,
            mode="compact_4k5", fix_p1_bal=False, decomp_fn=decomp_fn,
        )
        old_lex_p = max(0, len(base_sg["lex_shared"]["words"]) - 1) + v82._cnt_table_params(base_sg["lex_sl_ratios"])
        new_lex_p = sum(max(0, len(t["words"]) - 1) for t in c4k5["lex_tables"].values())
        base_sg["use_slot_lex"] = True
        base_sg["slot_lex_tables"] = c4k5["lex_tables"]
        base_sg["slot_lex_map"] = dict(c4k5["sl_map"])
        base_sg["p_use_lex"] = dict(c4k5["p_use_lex"])
        base_sg["tabular_free_params"] = base_sg["tabular_free_params"] - old_lex_p + new_lex_p
        lex_set_eff = {w for tbl in c4k5["lex_tables"].values() for w in tbl["words"]}
    else:
        base_sg["use_slot_lex"] = False
        lex_set_eff = set(base_sg["lex_shared"]["words"])

    # Extract exact context counts on TRAIN non-lexicon in-budget tokens
    dfn = base_sg["decomp_fn"]
    allow_P_list = base_sg["allow_P_list"]
    allow_S_list = base_sg["allow_S_list"]
    m_out = base_sg["m_out"]
    allow_P_set = set(allow_P_list)
    allow_S_set = set(allow_S_list)
    allow_M_set = set(base_sg["allow_M"])
    allow_T = base_sg["allow_T"]
    p_to_i = base_sg["p_to_i"]
    slg_to_i = base_sg["slg_to_i"]
    s_to_i = {k: i for i, k in enumerate(allow_S_list)}
    m_to_i = {k: i for i, k in enumerate(m_out)}
    m_grp = base_sg["m_grp"]
    ks_t_f, ps_t_raw_f = base_sg["tmpl_base"]
    t_to_i = {tk: i for i, tk in enumerate(ks_t_f)}

    # Precompute static base template probabilities p_base_t[p]
    p_base_t = {}
    for p in allow_P_list:
        if not ks_t_f:
            p_base_t[p] = np.zeros(0, dtype=np.float64)
            continue
        pm0_r = base_sg["r_tmpl_pm0"].get(p)
        ps_t0 = np.array(ps_t_raw_f, dtype=np.float64)
        t_before, t_after = 0.0, 0.0
        none_idx = None
        for i, tk in enumerate(ks_t_f):
            if tk is None:
                none_idx = i
                continue
            t_before += ps_t_raw_f[i]
            ak = tk[0]
            if pm0_r and ak in pm0_r:
                ps_t0[i] *= pm0_r[ak]
            t_after += ps_t0[i]
        if none_idx is not None and t_after > 1e-12 and t_before > 1e-12:
            sc = t_before / t_after
            for i, tk in enumerate(ks_t_f):
                if tk is not None:
                    ps_t0[i] *= sc
        sm = float(ps_t0.sum())
        p_base_t[p] = ps_t0 / sm if sm > 1e-12 else ps_t0
    base_sg["p_base_t"] = p_base_t

    # Group event counts by unique contexts across the 4 heads
    cnt_T_ctx = Counter()          # p -> total
    obs_T = Counter()              # (p, ti) -> count

    cnt_M0_ctx = Counter()         # (slgi, p) -> total
    obs_M0_3 = Counter()           # (slgi, p, ai) -> count
    obs_M0_2 = Counter()           # (p, ai) -> count
    cnt_M0_p = Counter()           # p -> total

    cnt_MC_ctx = Counter()         # (p, p2, p1) -> total
    obs_MC_2 = Counter()           # (p1, ai) -> count
    obs_MC_3_pm1 = Counter()       # (p, p1, ai) -> count
    obs_MC_3_m21 = Counter()       # (p2, p1, ai) -> count
    cnt_MC_p1 = Counter()
    cnt_MC_pm1 = Counter()
    cnt_MC_m21 = Counter()

    cnt_S_ctx = Counter()          # (slot, slgi, p, tm_k, l2, l1) -> total
    obs_S_sl9 = Counter()          # (slot, si)
    obs_S_m1 = Counter()           # (l1, si)
    obs_S_tm = Counter()           # (tm_k, si)
    obs_S_slp = Counter()          # ((slgi, p), si)
    obs_S_m21 = Counter()          # ((l2, l1), si)
    obs_S_pm1 = Counter()          # ((p, l1), si)
    obs_S_ptm = Counter()          # ((p, tm_k), si)
    cnt_S_tot = 0
    cnt_S_l1 = Counter()
    cnt_S_tm = Counter()
    cnt_S_p = Counter()
    cnt_S_slp = Counter()
    cnt_S_m21 = Counter()
    cnt_S_pm1 = Counter()
    cnt_S_ptm = Counter()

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
            if w in lex_set_eff:
                continue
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
            slgi = slg_to_i[v82.SLOT_G5[slot]]
            p, ms, s = dfn(w)
            if p in allow_P_set and s in allow_S_set and all(a in allow_M_set for a in ms):
                si = s_to_i[s]
                l2 = ms[-2] if len(ms) >= 2 else "^"
                l1 = ms[-1] if len(ms) >= 1 else "^"
                in_t = ms in allow_T
                tm_k = ms if (in_t and len(ms) >= 2) else None

                if ks_t_f:
                    ti = t_to_i[ms if in_t else None]
                    cnt_T_ctx[p] += 1
                    obs_T[(p, ti)] += 1

                cnt_S_ctx[(slot, slgi, p, tm_k, l2, l1)] += 1
                cnt_S_tot += 1
                obs_S_sl9[(slot, si)] += 1
                obs_S_m1[(l1, si)] += 1
                cnt_S_l1[l1] += 1
                cnt_S_p[p] += 1
                obs_S_slp[((slgi, p), si)] += 1
                cnt_S_slp[(slgi, p)] += 1
                obs_S_pm1[((p, l1), si)] += 1
                cnt_S_pm1[(p, l1)] += 1
                if l2 != "^":
                    obs_S_m21[((l2, l1), si)] += 1
                    cnt_S_m21[(l2, l1)] += 1
                if tm_k is not None:
                    obs_S_tm[(tm_k, si)] += 1
                    cnt_S_tm[tm_k] += 1
                    obs_S_ptm[((p, tm_k), si)] += 1
                    cnt_S_ptm[(p, tm_k)] += 1

                if not in_t:
                    seq = list(ms) + ["<E>"]
                    p2, p1 = "^0", "^"
                    for ia, a in enumerate(seq):
                        ai = m_to_i[a]
                        if ia == 0:
                            cnt_M0_ctx[(slgi, p)] += 1
                            cnt_M0_p[p] += 1
                            obs_M0_2[(p, ai)] += 1
                            obs_M0_3[(slgi, p, ai)] += 1
                        else:
                            cnt_MC_ctx[(p, p2, p1)] += 1
                            cnt_MC_p1[p1] += 1
                            cnt_MC_pm1[(p, p1)] += 1
                            cnt_MC_m21[(p2, p1)] += 1
                            obs_MC_2[(p1, ai)] += 1
                            obs_MC_3_pm1[(p, p1, ai)] += 1
                            obs_MC_3_m21[(p2, p1, ai)] += 1
                        p2, p1 = p1, a

    W_s, b_s = base_sg["W_s"], base_sg["b_s"]
    off_s_p, off_s_m1, off_s_m2 = base_sg["off_s"]
    W_m0, b_m0, off_m0_p = base_sg["W_m0"], base_sg["b_m0"], base_sg["off_m0_p"]
    W_mc, b_mc = base_sg["W_mc"], base_sg["b_mc"]
    off_mc_m1, off_mc_m2 = base_sg["off_mc"]
    arr_pm0, arr_m1, arr_sm1 = base_sg["arr_pm0"], base_sg["arr_m1"], base_sg["arr_sm1"]
    slg_names = ["start", "after_fig", "before_fig", "end", "mid"]

    candidates = []  # (score, obs, kind, ctx_key, out_idx, gamma, canon_id, human_desc)

    # ---- HEAD T (2-way Prefix x Template_or_None) ----
    for (p, ti), obs in obs_T.items():
        exp0 = float(cnt_T_ctx[p]) * float(p_base_t[p][ti])
        sc = _g2_deviance(obs, exp0)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        tk = ks_t_f[ti]
        t_lbl = "<FREE>" if tk is None else "+".join(tk)
        cid = f"T2_pt:{p!r}:{ti:03d}"
        candidates.append((sc, int(obs), "T2_pt", p, int(ti), gm, cid, f"T2(P={p or '0'} -> T={t_lbl})"))

    # ---- HEAD M0 (Pass 1: 2-way P -> M0; Pass 2: 3-way SlotG5 x P -> M0) ----
    z0_m0_map = {}
    p0_m0_map = {}
    exp0_M0_2 = defaultdict(lambda: np.zeros(len(m_out), dtype=np.float64))
    exp0_M0_3 = {}
    for (slgi, p), n_c in cnt_M0_ctx.items():
        pi = p_to_i[p]
        z0 = b_m0 + W_m0[slgi] + W_m0[off_m0_p + pi]
        pr = v82._softmax(z0).copy()
        if p in arr_pm0:
            pr *= arr_pm0[p]
            sm = float(pr.sum())
            pr = (pr / sm) if sm > 1e-12 else v82._softmax(z0).copy()
        z0_m0_map[(slgi, p)] = z0
        p0_m0_map[(slgi, p)] = pr
        exp0_M0_2[p] += n_c * pr
        exp0_M0_3[(slgi, p)] = n_c * pr

    gm_M0_2 = defaultdict(list)
    for (p, ai), obs in obs_M0_2.items():
        exp0 = float(exp0_M0_2[p][ai])
        sc = _g2_deviance(obs, exp0)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        gm_M0_2[p].append((ai, gm))
        cid = f"M02_p:{p!r}:{ai:03d}"
        candidates.append((sc, int(obs), "M02_p", p, int(ai), gm, cid, f"M0_2(P={p or '0'} -> {m_out[ai]})"))

    exp2_M0_3 = {}
    for (slgi, p), n_c in cnt_M0_ctx.items():
        z0 = z0_m0_map[(slgi, p)]
        z2 = z0.copy()
        for ai, gm in gm_M0_2.get(p, ()):
            z2[ai] = z0[ai] + gm
        pr2 = v82._softmax(z2).copy()
        if p in arr_pm0:
            pr2 *= arr_pm0[p]
            sm = float(pr2.sum())
            pr2 = (pr2 / sm) if sm > 1e-12 else v82._softmax(z2).copy()
        exp2_M0_3[(slgi, p)] = n_c * pr2

    for (slgi, p, ai), obs in obs_M0_3.items():
        if cnt_M0_ctx[(slgi, p)] >= cnt_M0_p[p]:
            continue
        exp0 = float(exp0_M0_3[(slgi, p)][ai])
        exp2 = float(exp2_M0_3[(slgi, p)][ai])
        sc = _g2_deviance(obs, exp2)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        cid = f"M03_slp:{slgi}:{p!r}:{ai:03d}"
        candidates.append((sc, int(obs), "M03_slp", (slgi, p), int(ai), gm, cid, f"M0_3(sl={slg_names[slgi]},P={p or '0'} -> {m_out[ai]})"))

    # ---- HEAD MC (Pass 1: 2-way M_prev -> M_next; Pass 2: 3-way M_prev2xM_prev & PxM_prev) ----
    z0_mc_map = {}
    exp0_MC_2 = defaultdict(lambda: np.zeros(len(m_out), dtype=np.float64))
    exp0_MC_pm1 = defaultdict(lambda: np.zeros(len(m_out), dtype=np.float64))
    exp0_MC_m21 = defaultdict(lambda: np.zeros(len(m_out), dtype=np.float64))
    for (p, p2, p1), n_c in cnt_MC_ctx.items():
        if p1 not in arr_m1:
            continue
        pi = p_to_i[p]
        z0 = b_mc + W_mc[pi] + W_mc[off_mc_m1 + m_grp[p1]] + W_mc[off_mc_m2 + m_grp[p2]]
        pr = v82._softmax(z0).copy() * arr_m1[p1]
        sm = float(pr.sum())
        if sm <= 1e-12:
            continue
        pr /= sm
        z0_mc_map[(p, p2, p1)] = z0
        v_exp = n_c * pr
        exp0_MC_2[p1] += v_exp
        exp0_MC_pm1[(p, p1)] += v_exp
        exp0_MC_m21[(p2, p1)] += v_exp

    gm_MC_2 = defaultdict(list)
    for (p1, ai), obs in obs_MC_2.items():
        if p1 not in z0_mc_map and p1 not in exp0_MC_2:
            continue
        exp0 = float(exp0_MC_2[p1][ai])
        sc = _g2_deviance(obs, exp0)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        gm_MC_2[p1].append((ai, gm))
        cid = f"MC2_m1:{p1!r}:{ai:03d}"
        candidates.append((sc, int(obs), "MC2_m1", p1, int(ai), gm, cid, f"MC_2(M1={p1} -> {m_out[ai]})"))

    exp2_MC_pm1 = defaultdict(lambda: np.zeros(len(m_out), dtype=np.float64))
    exp2_MC_m21 = defaultdict(lambda: np.zeros(len(m_out), dtype=np.float64))
    for (p, p2, p1), z0 in z0_mc_map.items():
        n_c = cnt_MC_ctx[(p, p2, p1)]
        z2 = z0.copy()
        for ai, gm in gm_MC_2.get(p1, ()):
            z2[ai] = z0[ai] + gm
        pr2 = v82._softmax(z2).copy() * arr_m1[p1]
        sm = float(pr2.sum())
        if sm > 1e-12:
            pr2 /= sm
            v2 = n_c * pr2
            exp2_MC_pm1[(p, p1)] += v2
            exp2_MC_m21[(p2, p1)] += v2

    for (p, p1, ai), obs in obs_MC_3_pm1.items():
        if cnt_MC_pm1[(p, p1)] >= cnt_MC_p1[p1]:
            continue
        exp0 = float(exp0_MC_pm1[(p, p1)][ai])
        exp2 = float(exp2_MC_pm1[(p, p1)][ai])
        sc = _g2_deviance(obs, exp2)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        cid = f"MC3_pm1:{p!r}:{p1!r}:{ai:03d}"
        candidates.append((sc, int(obs), "MC3_pm1", (p, p1), int(ai), gm, cid, f"MC_3(P={p or '0'},M1={p1} -> {m_out[ai]})"))

    for (p2, p1, ai), obs in obs_MC_3_m21.items():
        if cnt_MC_m21[(p2, p1)] >= cnt_MC_p1[p1]:
            continue
        exp0 = float(exp0_MC_m21[(p2, p1)][ai])
        exp2 = float(exp2_MC_m21[(p2, p1)][ai])
        sc = _g2_deviance(obs, exp2)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        cid = f"MC3_m21:{p2!r}:{p1!r}:{ai:03d}"
        candidates.append((sc, int(obs), "MC3_m21", (p2, p1), int(ai), gm, cid, f"MC_3(M2={p2},M1={p1} -> {m_out[ai]})"))

    # ---- HEAD S (Pass 1: 2-way Slot9, M_last, Tmpl>=2; Pass 2: 3-way SlotG5xP, M2xM1, PxM1, PxTmpl>=2) ----
    z0_s_map = {}
    exp0_S_sl9 = defaultdict(lambda: np.zeros(len(allow_S_list), dtype=np.float64))
    exp0_S_m1 = defaultdict(lambda: np.zeros(len(allow_S_list), dtype=np.float64))
    exp0_S_tm = defaultdict(lambda: np.zeros(len(allow_S_list), dtype=np.float64))
    exp0_S_slp = defaultdict(lambda: np.zeros(len(allow_S_list), dtype=np.float64))
    exp0_S_m21 = defaultdict(lambda: np.zeros(len(allow_S_list), dtype=np.float64))
    exp0_S_pm1 = defaultdict(lambda: np.zeros(len(allow_S_list), dtype=np.float64))
    exp0_S_ptm = defaultdict(lambda: np.zeros(len(allow_S_list), dtype=np.float64))

    for ctx, n_c in cnt_S_ctx.items():
        slot, slgi, p, tm_k, l2, l1 = ctx
        pi = p_to_i[p]
        z0 = b_s + W_s[slgi] + W_s[off_s_p + pi] + W_s[off_s_m1 + m_grp[l1]] + W_s[off_s_m2 + m_grp[l2]]
        pr = v82._softmax(z0).copy()
        if l1 in arr_sm1:
            pr *= arr_sm1[l1]
            sm = float(pr.sum())
            pr = (pr / sm) if sm > 1e-12 else v82._softmax(z0).copy()
        z0_s_map[ctx] = z0
        ve = n_c * pr
        exp0_S_sl9[slot] += ve
        exp0_S_m1[l1] += ve
        exp0_S_slp[(slgi, p)] += ve
        exp0_S_pm1[(p, l1)] += ve
        if l2 != "^":
            exp0_S_m21[(l2, l1)] += ve
        if tm_k is not None:
            exp0_S_tm[tm_k] += ve
            exp0_S_ptm[(p, tm_k)] += ve

    gm_S_sl9 = defaultdict(list)
    for (slot, si), obs in obs_S_sl9.items():
        exp0 = float(exp0_S_sl9[slot][si])
        sc = _g2_deviance(obs, exp0)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        gm_S_sl9[slot].append((si, gm))
        cid = f"S2_sl9:{slot}:{si:03d}"
        candidates.append((sc, int(obs), "S2_sl9", slot, int(si), gm, cid, f"S_2(slot={slot} -> -{allow_S_list[si] or '0'})"))

    gm_S_m1 = defaultdict(list)
    for (l1, si), obs in obs_S_m1.items():
        exp0 = float(exp0_S_m1[l1][si])
        sc = _g2_deviance(obs, exp0)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        gm_S_m1[l1].append((si, gm))
        cid = f"S2_m1:{l1!r}:{si:03d}"
        candidates.append((sc, int(obs), "S2_m1", l1, int(si), gm, cid, f"S_2(M_last={l1} -> -{allow_S_list[si] or '0'})"))

    gm_S_tm = defaultdict(list)
    for (tm_k, si), obs in obs_S_tm.items():
        l1 = tm_k[-1]
        if cnt_S_tm[tm_k] >= cnt_S_l1[l1]:
            continue
        exp0 = float(exp0_S_tm[tm_k][si])
        sc = _g2_deviance(obs, exp0)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        gm_S_tm[tm_k].append((si, gm))
        cid = f"S2_tm:{tm_k!r}:{si:03d}"
        candidates.append((sc, int(obs), "S2_tm", tm_k, int(si), gm, cid, f"S_2(Tmpl={'+'.join(tm_k)} -> -{allow_S_list[si] or '0'})"))

    exp2_S_slp = defaultdict(lambda: np.zeros(len(allow_S_list), dtype=np.float64))
    exp2_S_m21 = defaultdict(lambda: np.zeros(len(allow_S_list), dtype=np.float64))
    exp2_S_pm1 = defaultdict(lambda: np.zeros(len(allow_S_list), dtype=np.float64))
    exp2_S_ptm = defaultdict(lambda: np.zeros(len(allow_S_list), dtype=np.float64))

    for ctx, z0 in z0_s_map.items():
        slot, slgi, p, tm_k, l2, l1 = ctx
        n_c = cnt_S_ctx[ctx]
        z2 = z0.copy()
        for lst in (gm_S_sl9.get(slot), gm_S_m1.get(l1), gm_S_tm.get(tm_k) if tm_k is not None else None):
            if lst:
                for si, gm in lst:
                    z2[si] = z0[si] + gm
        pr2 = v82._softmax(z2).copy()
        if l1 in arr_sm1:
            pr2 *= arr_sm1[l1]
            sm = float(pr2.sum())
            pr2 = (pr2 / sm) if sm > 1e-12 else v82._softmax(z2).copy()
        v2 = n_c * pr2
        exp2_S_slp[(slgi, p)] += v2
        exp2_S_pm1[(p, l1)] += v2
        if l2 != "^":
            exp2_S_m21[(l2, l1)] += v2
        if tm_k is not None:
            exp2_S_ptm[(p, tm_k)] += v2

    for ((slgi, p), si), obs in obs_S_slp.items():
        if cnt_S_slp[(slgi, p)] >= cnt_S_p[p]:
            continue
        exp0 = float(exp0_S_slp[(slgi, p)][si])
        exp2 = float(exp2_S_slp[(slgi, p)][si])
        sc = _g2_deviance(obs, exp2)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        cid = f"S3_slp:{slgi}:{p!r}:{si:03d}"
        candidates.append((sc, int(obs), "S3_slp", (slgi, p), int(si), gm, cid, f"S_3(sl={slg_names[slgi]},P={p or '0'} -> -{allow_S_list[si] or '0'})"))

    for ((l2, l1), si), obs in obs_S_m21.items():
        if cnt_S_m21[(l2, l1)] >= cnt_S_l1[l1]:
            continue
        exp0 = float(exp0_S_m21[(l2, l1)][si])
        exp2 = float(exp2_S_m21[(l2, l1)][si])
        sc = _g2_deviance(obs, exp2)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        cid = f"S3_m21:{l2!r}:{l1!r}:{si:03d}"
        candidates.append((sc, int(obs), "S3_m21", (l2, l1), int(si), gm, cid, f"S_3(M2={l2},M1={l1} -> -{allow_S_list[si] or '0'})"))

    for ((p, l1), si), obs in obs_S_pm1.items():
        if cnt_S_pm1[(p, l1)] >= cnt_S_l1[l1]:
            continue
        exp0 = float(exp0_S_pm1[(p, l1)][si])
        exp2 = float(exp2_S_pm1[(p, l1)][si])
        sc = _g2_deviance(obs, exp2)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        cid = f"S3_pm1:{p!r}:{l1!r}:{si:03d}"
        candidates.append((sc, int(obs), "S3_pm1", (p, l1), int(si), gm, cid, f"S_3(P={p or '0'},M1={l1} -> -{allow_S_list[si] or '0'})"))

    for ((p, tm_k), si), obs in obs_S_ptm.items():
        if cnt_S_ptm[(p, tm_k)] >= cnt_S_tm[tm_k] or cnt_S_ptm[(p, tm_k)] >= cnt_S_pm1[(p, tm_k[-1])]:
            continue
        exp0 = float(exp0_S_ptm[(p, tm_k)][si])
        exp2 = float(exp2_S_ptm[(p, tm_k)][si])
        sc = _g2_deviance(obs, exp2)
        gm = float(np.clip(math.log((obs + 0.5) / (exp0 + 0.5)), -4.0, 4.0))
        cid = f"S3_ptm:{p!r}:{tm_k!r}:{si:03d}"
        candidates.append((sc, int(obs), "S3_ptm", (p, tm_k), int(si), gm, cid, f"S_3(P={p or '0'},Tmpl={'+'.join(tm_k)} -> -{allow_S_list[si] or '0'})"))

    top_sorted = sorted(candidates, key=lambda x: (-round(x[0], 10), x[6]))
    freq_sorted = sorted(candidates, key=lambda x: (-x[1], -round(x[0], 10), x[6]))
    canon_sorted = sorted(candidates, key=lambda x: x[6])

    return {
        "base_sg": base_sg,
        "top_sorted": top_sorted,
        "freq_sorted": freq_sorted,
        "canon_sorted": canon_sorted,
        "n_iters": n_iters,
    }


def select_and_compile_interactions(stem: dict, mode: str, n_cells: int, rng_seed: int = SEED + 303) -> tuple[dict, list]:
    """
    Selects `n_cells` from `stem` according to `mode in ('top', 'freq', 'random')` and compiles fast lookup dicts.
    Returns `(sg_with_interactions, selected_list)`.
    """
    base_sg = stem["base_sg"]
    if n_cells <= 0:
        sg = dict(base_sg)
        sg["inter_tables"] = None
        sg["n_inter_params"] = 0
        return sg, []

    if mode == "top":
        sel = stem["top_sorted"][:n_cells]
    elif mode == "freq":
        sel = stem["freq_sorted"][:n_cells]
    elif mode == "random":
        pool = stem["canon_sorted"]
        k = min(n_cells, len(pool))
        rng = np.random.default_rng(rng_seed)
        idxs = sorted(rng.choice(len(pool), size=k, replace=False).tolist())
        sel = [pool[i] for i in idxs]
    else:
        raise ValueError(f"Unknown selection mode: {mode}")

    tables = {
        "T2_pt": defaultdict(list),
        "M02_p": defaultdict(list),
        "M03_slp": defaultdict(list),
        "MC2_m1": defaultdict(list),
        "MC3_m21": defaultdict(list),
        "MC3_pm1": defaultdict(list),
        "S2_sl9": defaultdict(list),
        "S2_m1": defaultdict(list),
        "S2_tm": defaultdict(list),
        "S3_slp": defaultdict(list),
        "S3_m21": defaultdict(list),
        "S3_pm1": defaultdict(list),
        "S3_ptm": defaultdict(list),
    }
    for sc, obs, kind, ctx, oidx, gm, cid, desc in sel:
        if kind == "T2_pt":
            tables[kind][ctx].append((oidx, math.exp(gm)))
        else:
            tables[kind][ctx].append((oidx, gm))

    compiled = {k: dict(v) for k, v in tables.items()}
    sg = dict(base_sg)
    sg["inter_tables"] = compiled
    sg["n_inter_params"] = len(sel)
    sg["tabular_free_params"] = base_sg["tabular_free_params"] + len(sel)
    return sg, sel


def gen_addloglin_interactions_folio(
    sg: dict,
    folio_lines: list[dict],
    seed: int,
    wave_mults: dict,
    apply_voynich_gal: bool = True,
) -> list[dict]:
    """
    Generates a synthetic folio from `SteelMan-AddLogLin-1WayMasked` + compiled 2/3-way `inter_tables`.
    At `N=0` (`inter_tables is None` and `use_slot_lex == False`), 100.000% bit-identical to `a82.gen_steelman_addloglin_folio`.
    """
    inter = sg.get("inter_tables")
    use_slot_lex = bool(sg.get("use_slot_lex", False))
    if inter is None and not use_slot_lex:
        return a82.gen_steelman_addloglin_folio(sg, folio_lines, seed=seed, wave_mults=wave_mults, apply_voynich_gal=apply_voynich_gal)

    rng = np.random.default_rng(seed)
    dfn = sg["decomp_fn"]
    loc_m, para_rec = {}, []
    W_REC, fol_a, loc_a, decay, core_mix, p_echo, rep_brake = 10, 0.28, 0.48, 0.90, 0.58, 0.048, 0.35
    tc = sg["top_m0s"]
    fav_m = set(rng.choice(tc, size=min(4, len(tc)), replace=False).tolist()) if tc else set()
    p1_up, p1_dn = sg["p1_up"], sg["p1_dn"]

    if not use_slot_lex:
        tbl_sh = sg["lex_shared"]
        lex_sh_folio = tbl_sh["probs"].copy()
        for i in range(len(lex_sh_folio)):
            m = wave_mults.get(tbl_sh["pf_tags"][i], 1.0) * wave_mults.get(tbl_sh["sf_tags"][i], 1.0)
            bt = tbl_sh["bn_tags"][i]
            if bt is not None:
                m *= wave_mults.get(bt, 1.0)
            if tbl_sh["m0s"][i] in fav_m:
                m *= (1.0 + fol_a)
            lex_sh_folio[i] *= m
        lex_sl_cache = {}

        def _get_lex_for_slot(slot: str):
            sl_k = "p1_start" if slot == "p1_start" else v82.SLOT_G5[slot]
            if sl_k in lex_sl_cache:
                return tbl_sh, lex_sl_cache[sl_k]
            bp = lex_sh_folio.copy()
            rm = sg["lex_sl_ratios"].get(sl_k)
            if rm:
                for i in range(len(bp)):
                    for ft in (tbl_sh["pf_tags"][i], tbl_sh["sf_tags"][i], tbl_sh["p1g_tags"][i], tbl_sh["sh_tags"][i]):
                        if ft in rm:
                            bp[i] *= rm[ft]
            if bp.sum() > 1e-12:
                bp /= bp.sum()
            lex_sl_cache[sl_k] = bp
            return tbl_sh, bp
    else:
        slot_tbls = sg["slot_lex_tables"]
        lex_sl_cache = {}
        for sl_k, tbl in slot_tbls.items():
            bp = tbl["probs"].copy()
            for i in range(len(bp)):
                m = wave_mults.get(tbl["pf_tags"][i], 1.0) * wave_mults.get(tbl["sf_tags"][i], 1.0)
                bt = tbl["bn_tags"][i]
                if bt is not None:
                    m *= wave_mults.get(bt, 1.0)
                if tbl["m0s"][i] in fav_m:
                    m *= (1.0 + fol_a)
                bp[i] *= m
            if bp.sum() > 1e-12:
                bp /= bp.sum()
            lex_sl_cache[sl_k] = (tbl, bp)

        sl_map_lex = sg["slot_lex_map"]
        empty_lex = ({"words": [], "m0s": [], "p_parts": [], "s_parts": []}, np.zeros(0, dtype=np.float64))

        def _get_lex_for_slot(slot: str):
            sl_k = sl_map_lex.get(slot, slot)
            return lex_sl_cache.get(sl_k, empty_lex)

    W_s, b_s = sg["W_s"], sg["b_s"]
    off_s_p, off_s_m1, off_s_m2 = sg["off_s"]
    W_m0, b_m0, off_m0_p = sg["W_m0"], sg["b_m0"], sg["off_m0_p"]
    W_mc, b_mc = sg["W_mc"], sg["b_mc"]
    off_mc_m1, off_mc_m2 = sg["off_mc"]
    m_grp, p_to_i, slg_to_i = sg["m_grp"], sg["p_to_i"], sg["slg_to_i"]
    m_out, allow_S = sg["m_out"], sg["allow_S_list"]
    allow_T = sg["allow_T"]
    masked = sg["support_masked"]
    suf_wave_base = np.array([wave_mults.get(v72._suf_tag("x" + sk) if sk else "sf:0", 1.0) for sk in allow_S], dtype=np.float64)
    suf_m_end = [i for i, sk in enumerate(allow_S) if sk.endswith("m")]
    w_ch, w_sh = wave_mults.get("bn:ch", 1.0), wave_mults.get("bn:sh", 1.0)
    w_okot, w_chsh = wave_mults.get("pf:okot", 1.0), wave_mults.get("pf:chsh", 1.0)
    ks_t_f, ps_t_raw_f = sg["tmpl_base"]
    p_base_t = sg["p_base_t"]
    tk_has_p = [tk is not None and any("p" in x for x in tk) for tk in ks_t_f]
    tk_bn = [(1 if any("ch" in x for x in tk) else (2 if any("sh" in x for x in tk) else 0)) if tk is not None else 0 for tk in ks_t_f]
    m0_has_p = [("p" in ak) for ak in m_out]
    m0_bn = [1 if "ch" in ak else (2 if "sh" in ak else 0) for ak in m_out]

    d_t2 = inter["T2_pt"] if inter else {}
    d_m0_2 = inter["M02_p"] if inter else {}
    d_m0_3 = inter["M03_slp"] if inter else {}
    d_mc_1 = inter["MC2_m1"] if inter else {}
    d_mc_2 = inter["MC3_m21"] if inter else {}
    d_mc_3 = inter["MC3_pm1"] if inter else {}
    d_s_sl9 = inter["S2_sl9"] if inter else {}
    d_s_m1 = inter["S2_m1"] if inter else {}
    d_s_tm = inter["S2_tm"] if inter else {}
    d_s_slp = inter["S3_slp"] if inter else {}
    d_s_m21 = inter["S3_m21"] if inter else {}
    d_s_pm1 = inter["S3_pm1"] if inter else {}
    d_s_ptm = inter["S3_ptm"] if inter else {}

    def assemble_word(slot: str, p_mult: float, prev_m0: str | None, pe_cat: str) -> tuple[str, str]:
        slgi = slg_to_i[v82.SLOT_G5[slot]]
        ks_p, ps_p_t = sg["d_slot_p"].get(slot) or sg["g_p"]
        pe_pr = sg["pe_p_ratio"].get(pe_cat)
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
        pi = p_to_i[p]

        rmap = sg["m1_trans_ratio"].get(prev_m0) if prev_m0 else None
        pe_mr = sg["pe_m0_ratio"].get(pe_cat)

        chosen_tmpl = None
        if ks_t_f:
            t2_adj = d_t2.get(p)
            if t2_adj is None:
                pm0_r = sg["r_tmpl_pm0"].get(p)
                none_idx = None
                ps_t = list(ps_t_raw_f)
                t_before, t_after = 0.0, 0.0
                for i, tk in enumerate(ks_t_f):
                    if tk is None:
                        none_idx = i
                        continue
                    t_before += ps_t_raw_f[i]
                    ak = tk[0]
                    m = 1.0
                    if pm0_r and ak in pm0_r:
                        m *= pm0_r[ak]
                    if apply_voynich_gal and p_mult != 1.0 and tk_has_p[i]:
                        m *= p_mult
                    if ak in fav_m:
                        m *= (1.0 + fol_a)
                    if ak in loc_m:
                        m *= (1.0 + loc_a * loc_m[ak])
                    if rmap and ak in rmap:
                        m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                    if pe_mr and ak in pe_mr:
                        m *= (0.65 + 0.35 * pe_mr[ak])
                    if tk_bn[i] == 1:
                        m *= w_ch
                    elif tk_bn[i] == 2:
                        m *= w_sh
                    if p == "o" and ak in ("k", "t"):
                        m *= w_okot
                    elif p == "" and ak in ("ch", "sh"):
                        m *= w_chsh
                    ps_t[i] *= m
                    t_after += ps_t[i]
                if none_idx is not None and t_after > 1e-12 and t_before > 1e-12:
                    sc = t_before / t_after
                    for i, tk in enumerate(ks_t_f):
                        if tk is not None:
                            ps_t[i] *= sc
            else:
                ps_t = p_base_t[p].tolist()
                for ti, eg in t2_adj:
                    ps_t[ti] *= eg
                sm0 = sum(ps_t)
                if sm0 > 1e-12:
                    inv = 1.0 / sm0
                    ps_t = [x * inv for x in ps_t]
                none_idx = None
                t_before, t_after = 0.0, 0.0
                for i, tk in enumerate(ks_t_f):
                    if tk is None:
                        none_idx = i
                        continue
                    t_before += ps_t[i]
                    ak = tk[0]
                    m = 1.0
                    if apply_voynich_gal and p_mult != 1.0 and tk_has_p[i]:
                        m *= p_mult
                    if ak in fav_m:
                        m *= (1.0 + fol_a)
                    if ak in loc_m:
                        m *= (1.0 + loc_a * loc_m[ak])
                    if rmap and ak in rmap:
                        m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                    if pe_mr and ak in pe_mr:
                        m *= (0.65 + 0.35 * pe_mr[ak])
                    if tk_bn[i] == 1:
                        m *= w_ch
                    elif tk_bn[i] == 2:
                        m *= w_sh
                    if p == "o" and ak in ("k", "t"):
                        m *= w_okot
                    elif p == "" and ak in ("ch", "sh"):
                        m *= w_chsh
                    ps_t[i] *= m
                    t_after += ps_t[i]
                if none_idx is not None and t_after > 1e-12 and t_before > 1e-12:
                    sc = t_before / t_after
                    for i, tk in enumerate(ks_t_f):
                        if tk is not None:
                            ps_t[i] *= sc
            chosen_tmpl = v80._sample_arr(ks_t_f, ps_t, rng)

        if chosen_tmpl is not None:
            ms = list(chosen_tmpl)
        else:
            ms = []
            p2, p1 = "^0", "^"
            for st in range(3 if slot == "before_fig" else 5):
                if st == 0:
                    z0 = b_m0 + W_m0[slgi] + W_m0[off_m0_p + pi]
                    c2 = d_m0_2.get(p)
                    c3 = d_m0_3.get((slgi, p))
                    if c2 or c3:
                        z_eff = z0.copy()
                        if c2:
                            for ai, gm in c2:
                                z_eff[ai] = z0[ai] + gm
                        if c3:
                            for ai, gm in c3:
                                z_eff[ai] = z0[ai] + gm
                    else:
                        z_eff = z0
                    pr = v82._softmax(z_eff).copy()
                    if masked and p in sg["arr_pm0"]:
                        pr *= sg["arr_pm0"][p]
                        if pr.sum() <= 1e-12:
                            pr = v82._softmax(z_eff).copy()
                    for i, ak in enumerate(m_out):
                        if ak == "<E>" or pr[i] == 0.0:
                            continue
                        m = 1.0
                        if apply_voynich_gal and p_mult != 1.0 and m0_has_p[i]:
                            m *= p_mult
                        if ak in fav_m:
                            m *= (1.0 + fol_a)
                        if ak in loc_m:
                            m *= (1.0 + loc_a * loc_m[ak])
                        if rmap and ak in rmap:
                            m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                        if pe_mr and ak in pe_mr:
                            m *= (0.65 + 0.35 * pe_mr[ak])
                        if m0_bn[i] == 1:
                            m *= w_ch
                        elif m0_bn[i] == 2:
                            m *= w_sh
                        if p == "o" and ak in ("k", "t"):
                            m *= w_okot
                        elif p == "" and ak in ("ch", "sh"):
                            m *= w_chsh
                        pr[i] *= m
                else:
                    z0 = b_mc + W_mc[pi] + W_mc[off_mc_m1 + m_grp[p1]] + W_mc[off_mc_m2 + m_grp[p2]]
                    c1 = d_mc_1.get(p1)
                    c2 = d_mc_2.get((p2, p1))
                    c3 = d_mc_3.get((p, p1))
                    if c1 or c2 or c3:
                        z_eff = z0.copy()
                        for lst in (c1, c2, c3):
                            if lst:
                                for ai, gm in lst:
                                    z_eff[ai] = z0[ai] + gm
                    else:
                        z_eff = z0
                    pr = v82._softmax(z_eff).copy()
                    if masked:
                        if p1 not in sg["arr_m1"]:
                            break
                        pr *= sg["arr_m1"][p1]
                        if pr.sum() <= 1e-12:
                            break
                a = v80._sample_arr(m_out, pr, rng)
                if a == "<E>":
                    break
                ms.append(a)
                p2, p1 = p1, a
                if len(p) + sum(len(x) for x in ms) >= 8:
                    break

        l2 = ms[-2] if len(ms) >= 2 else "^"
        l1 = ms[-1] if len(ms) >= 1 else "^"
        ms_t = tuple(ms)
        tm_k = ms_t if (len(ms_t) >= 2 and ms_t in allow_T) else None
        z0_s = b_s + W_s[slgi] + W_s[off_s_p + pi] + W_s[off_s_m1 + m_grp[l1]] + W_s[off_s_m2 + m_grp[l2]]
        cs1 = d_s_sl9.get(slot)
        cs2 = d_s_m1.get(l1)
        cs3 = d_s_tm.get(tm_k) if tm_k is not None else None
        cs4 = d_s_slp.get((slgi, p))
        cs5 = d_s_m21.get((l2, l1)) if l2 != "^" else None
        cs6 = d_s_pm1.get((p, l1))
        cs7 = d_s_ptm.get((p, tm_k)) if tm_k is not None else None
        if cs1 or cs2 or cs3 or cs4 or cs5 or cs6 or cs7:
            z_s = z0_s.copy()
            for lst in (cs1, cs2, cs3, cs4, cs5, cs6, cs7):
                if lst:
                    for si, gm in lst:
                        z_s[si] = z0_s[si] + gm
        else:
            z_s = z0_s
        ps_s = v82._softmax(z_s).copy()
        if masked and l1 in sg["arr_sm1"]:
            ps_s *= sg["arr_sm1"][l1]
            if ps_s.sum() <= 1e-12:
                ps_s = v82._softmax(z_s).copy()
        is_end_slot = slot in ("pend_last", "reg_end_y", "reg_end_ny")
        pe_sr = sg["pe_s_ratio"].get(pe_cat)
        stem_str = p + "".join(ms)
        ps_s *= suf_wave_base
        if pe_sr:
            for i, sk in enumerate(allow_S):
                if ps_s[i] != 0.0 and sk in pe_sr:
                    ps_s[i] *= (0.70 + 0.30 * pe_sr[sk])
        if apply_voynich_gal:
            m_fac = 2.0 if is_end_slot else 0.08
            for i in suf_m_end:
                ps_s[i] *= m_fac
            if stem_str and (stem_str[-1] in ("a", "i")):
                for i, sk in enumerate(allow_S):
                    if ps_s[i] != 0.0 and aud81._has_collision_v3(stem_str, sk):
                        ps_s[i] *= 0.01
        s = v80._sample_arr(allow_S, ps_s, rng)
        w = (stem_str + s) or "ol"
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
        aft_set, bef_set = ln.get("after_fig_idx", set()), ln.get("before_fig_idx", set())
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

            p_mult = (p1_up if is_p1 else p1_dn) if (apply_voynich_gal and j >= 1) else 1.0
            prev_w = ws[-1] if j > 0 else None
            pe_cat = v81._fine_prev_end(prev_w if (j > 0 and j not in aft_set) else None)

            if j > 0 and j not in aft_set and prev_w in sg["fast_bi_c"]:
                pt, bks, bps, bpfs, bsfs, bbns = sg["fast_bi_c"][prev_w]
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
                        cand = aud81._part_echo_v3_clean(bw, sg, slot, rng)
                        if cand is not None and cand != prev_w:
                            ms0 = dfn(cand)[1]
                            return cand, (ms0[0] if ms0 else "")
                tbl_cur, base_probs = _get_lex_for_slot(slot)
                if len(tbl_cur["words"]) > 0 and rng.random() < sg["p_use_lex"].get(slot, 0.0):
                    probs = base_probs.copy()
                    rmap = sg["m1_trans_ratio"].get(m0_prev) if (m0_prev and j > 0 and j not in aft_set) else None
                    pe_pr = sg["pe_p_ratio"].get(pe_cat) if (j > 0 and j not in aft_set) else None
                    pe_sr = sg["pe_s_ratio"].get(pe_cat) if (j > 0 and j not in aft_set) else None
                    if loc_m or rmap or pe_pr or pe_sr:
                        for i_w, m0w in enumerate(tbl_cur["m0s"]):
                            m_w = 1.0
                            if m0w in loc_m:
                                m_w *= (1.0 + loc_a * loc_m[m0w])
                            if rmap and m0w in rmap:
                                m_w *= ((1.0 - core_mix) + core_mix * rmap[m0w])
                            if pe_pr and tbl_cur["p_parts"][i_w] in pe_pr:
                                m_w *= (0.55 + 0.45 * pe_pr[tbl_cur["p_parts"][i_w]])
                            if pe_sr and tbl_cur["s_parts"][i_w] in pe_sr:
                                m_w *= (0.75 + 0.25 * pe_sr[tbl_cur["s_parts"][i_w]])
                            probs[i_w] *= m_w
                    w = v80._sample_arr(tbl_cur["words"], probs, rng)
                    if apply_voynich_gal and slot == "after_fig" and w[0] in "tkpf":
                        w = "o" + w
                    ms0 = dfn(w)[1]
                    return w, (ms0[0] if ms0 else "")
                return assemble_word(slot, p_mult, m0_prev if (j > 0 and j not in aft_set) else None, pe_cat)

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


def build_interaction_stem_lookup(
    tr_lines: list[dict],
    decomp_fn=None,
    max_iter: int = 50,
    tol: float = 1e-2,
    use_slot_lex: bool = False,
    min_lines: int = 40,
):
    by_l, by_hl, by_pri = defaultdict(list), defaultdict(list), defaultdict(list)
    for ln in tr_lines:
        if ln["lang"]:
            by_l[ln["lang"]].append(ln)
        by_hl[(ln["hand"], ln["lang"])].append(ln)
        by_pri[v63._cond_key(ln, "HLI")].append(ln)

    stems = {}

    def get_key_lines(ln0):
        pk = v63._cond_key(ln0, "HLI")
        hlk = (ln0["hand"], ln0["lang"])
        if len(by_pri.get(pk, ())) >= min_lines:
            return ("pri", pk), by_pri[pk]
        if len(by_hl.get(hlk, ())) >= min_lines:
            return ("hl", hlk), by_hl[hlk]
        lk = ln0["lang"]
        if lk and len(by_l.get(lk, ())) >= min_lines:
            return ("l", lk), by_l[lk]
        return ("all",), tr_lines

    def ensure_stem(ln0):
        k, ls = get_key_lines(ln0)
        if k not in stems:
            stems[k] = prepare_addloglin_interaction_stem(
                ls, decomp_fn=decomp_fn, max_iter=max_iter, tol=tol, use_slot_lex=use_slot_lex,
            )
        return k

    return ensure_stem, stems


def gen_from_interaction_stems(
    ensure_stem,
    stems: dict,
    mode: str,
    n_cells: int,
    rho_sheet: float,
    rho_inter: float,
    te_lines: list[dict],
    folios_meta: dict,
    seed_te: int,
    use_waves: bool = True,
    apply_voynich_gal: bool = True,
) -> tuple[list[dict], int]:
    compiled_cache = {}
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
        sk = ensure_stem(fls[0])
        if sk not in compiled_cache:
            compiled_cache[sk] = select_and_compile_interactions(stems[sk], mode=mode, n_cells=n_cells)[0]
        sg = compiled_cache[sk]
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
        gen_by_f[f] = gen_addloglin_interactions_folio(sg, fls, seed=seed_te * 1009 + idx_f, wave_mults=wm, apply_voynich_gal=apply_voynich_gal)

    max_ai = max(a82.count_all_inclusive_params(v, include_fold_rhos=True)["ALL_INCLUSIVE"] for v in compiled_cache.values())
    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return out, max_ai


def _worker_c_fold_seed0_all(task):
    """
    Fits `SteelMan-AddLogLin-1WayMasked` + 2/3-way interaction pool ONCE for fold `sp_i` (outer + 2 inner splits),
    and generates ALL Seed-0 configurations:
      - Exact `a82` reference (`N=0` bit-identity check)
      - Strict convergence `N=0 (max_iter=300, tol=1e-4)` (`Caveat C3`)
      - `Top-N` for `N in {0, 100, 300, 500, 1000, 2077}`
      - `Random-N` and `Freq-N` for `N in {500, 2077}`
      - `[C.3 Diagnostic Bridge]` `+6-Slot Lexicon` at `N=0` and `Top-500`
    """
    sp_i, tr_f, te_f, body_lines, folios = task
    b_te0, b_in0, in_rs0 = THREE_SEEDS_GKF[0]
    tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_f)]
    te_l = [ln for ln in body_lines if ln["folio"] in set(te_f)]
    rs_out, ri_out = v81._cached_train_rhos(tr_l, folios)

    # 0. Exact `a82` reference outer OOF for 100.000% bit-identity verification
    ref_a82_te, _, _ = a82.fit_and_gen_audit(
        tr_l, te_l, folios, dict(kind="steelman_add", support_masked=True),
        seed_te=b_te0 + sp_i * 29, use_waves=True, apply_voynich_gal=True, min_lines=40,
    )

    # 1. Primary stems (`max_iter=50, tol=1e-2`)
    ens_out, stems_out = build_interaction_stem_lookup(tr_l, decomp_fn=None, max_iter=50, tol=1e-2, use_slot_lex=False)
    ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs0 + sp_i)
    inner_splits = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
        rs_i, ri_i = v81._cached_train_rhos(itr_l, folios)
        ens_i, st_i = build_interaction_stem_lookup(itr_l, decomp_fn=None, max_iter=50, tol=1e-2, use_slot_lex=False)
        inner_splits.append((isp_i, ival_l, rs_i, ri_i, ens_i, st_i))

    def _run_cfg(ens_o, st_o, in_sp, mode, n_c):
        s_te, mai = gen_from_interaction_stems(ens_o, st_o, mode, n_c, rs_out, ri_out, te_l, folios, b_te0 + sp_i * 29, True, True)
        s_tr = []
        for isp_i, ival_l, rs_i, ri_i, ens_i, st_i in in_sp:
            s_in, mi = gen_from_interaction_stems(ens_i, st_i, mode, n_c, rs_i, ri_i, ival_l, folios, b_in0 + sp_i * 97 + isp_i * 13, True, True)
            mai = max(mai, mi)
            s_tr.extend(s_in)
        return (tr_f, te_f, s_tr, s_te, rs_out, ri_out), mai

    out_by_tag = {"ref_a82_te_only": (tr_f, te_f, [], ref_a82_te, rs_out, ri_out)}
    mai_by_tag = {}

    for n_c in N_GRID:
        tag = f"top_{n_c}"
        out_by_tag[tag], mai_by_tag[tag] = _run_cfg(ens_out, stems_out, inner_splits, "top", n_c)

    for n_c in CTRL_NS:
        for cm in ("random", "freq"):
            tag = f"{cm}_{n_c}"
            out_by_tag[tag], mai_by_tag[tag] = _run_cfg(ens_out, stems_out, inner_splits, cm, n_c)

    # 2. Strict optimizer convergence check (`Caveat C3`: `max_iter=300, tol=1e-4` at `N=0`)
    ens_c3_o, st_c3_o = build_interaction_stem_lookup(tr_l, decomp_fn=None, max_iter=300, tol=1e-4, use_slot_lex=False)
    in_c3 = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
        rs_i, ri_i = v81._cached_train_rhos(itr_l, folios)
        ens_i, st_i = build_interaction_stem_lookup(itr_l, decomp_fn=None, max_iter=300, tol=1e-4, use_slot_lex=False)
        in_c3.append((isp_i, ival_l, rs_i, ri_i, ens_i, st_i))
    out_by_tag["strict_c3_n0"], mai_by_tag["strict_c3_n0"] = _run_cfg(ens_c3_o, st_c3_o, in_c3, "top", 0)
    c3_iters = [v["n_iters"] for v in st_c3_o.values() if v["n_iters"] is not None]

    # 3. Diagnostic C.3 bridge: `+6-Slot Lexicon` at `N=0` and `Top-500`
    ens_sl_o, st_sl_o = build_interaction_stem_lookup(tr_l, decomp_fn=None, max_iter=50, tol=1e-2, use_slot_lex=True)
    in_sl = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
        rs_i, ri_i = v81._cached_train_rhos(itr_l, folios)
        ens_i, st_i = build_interaction_stem_lookup(itr_l, decomp_fn=None, max_iter=50, tol=1e-2, use_slot_lex=True)
        in_sl.append((isp_i, ival_l, rs_i, ri_i, ens_i, st_i))
    out_by_tag["diag_slotlex_n0"], mai_by_tag["diag_slotlex_n0"] = _run_cfg(ens_sl_o, st_sl_o, in_sl, "top", 0)
    out_by_tag["diag_slotlex_top500"], mai_by_tag["diag_slotlex_top500"] = _run_cfg(ens_sl_o, st_sl_o, in_sl, "top", 500)

    return sp_i, out_by_tag, mai_by_tag, c3_iters


def main() -> None:
    t0 = time.time()
    print("=" * 122)
    print("PHASE v8.3c: `SteelMan-AddLogLin-1WayMasked` + TOP-N 2/3-WAY INTERACTIONS SCAN (`Block C`, Seed-0 Grid & Controls)")
    print("=" * 122)
    print(f"Environment : Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Determinism : SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED', 'UNSET')} | max_workers = 2 (BLAS=1)")
    print(f"Grid        : Top-N = {N_GRID} | Controls (Random-N, Freq-N) @ N = {CTRL_NS} | Time guard = {TIME_LIMIT_S:.0f}s")
    print()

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
    quire_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(gkf5.split(b_fols, groups=q_groups))
    ]
    s1_lines = [ln for ln in body_lines if ln["hand"] == "1" and ln["lang"] == "A"]
    s2_lines = [ln for ln in body_lines if ln["hand"] == "2" and ln["lang"] == "B"]
    print(f"  [0.1] ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")
    print(f"        Canonical Voynich P_body : {len(body_lines)} lines, {sum(len(x['words']) for x in body_lines)} tokens across {len(b_fols)} folios")

    # =========================================================================
    # [C.0] POISON-CANARY, CONVERGENCE DIAGNOSTIC (C3) & CANDIDATE POOL LEDGER
    # =========================================================================
    print("\n" + "=" * 122)
    print("[C.0] ACTIVE POISON-CANARY (`Top-500`), OPTIMIZER CONVERGENCE (`Caveat C3`) & S2/S1 CANDIDATE POOL LEDGER")
    print("=" * 122)

    # Poison-canary check at Top-500: held-out te_lines replaced with POISON tokens must NEVER alter output
    _, tr_f0, te_f0 = quire_folds[0]
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr_f0)]
    te_l0 = [ln for ln in body_lines if ln["folio"] in set(te_f0)]
    te_l0_poison = [dict(ln, words=["qokedy" if k % 2 == 0 else "daiin" for k in range(len(ln["words"]))]) for ln in te_l0]
    rs0, ri0 = v81._cached_train_rhos(tr_l0, folios)
    ens_p0, st_p0 = build_interaction_stem_lookup(tr_l0)
    g_clean, _ = gen_from_interaction_stems(ens_p0, st_p0, "top", 500, rs0, ri0, te_l0, folios, 2026)
    g_pois, _ = gen_from_interaction_stems(ens_p0, st_p0, "top", 500, rs0, ri0, te_l0_poison, folios, 2026)
    w_cl = [w for ln in g_clean for w in ln["words"]]
    w_po = [w for ln in g_pois for w in ln["words"]]
    assert w_cl == w_po, "Poison-canary FAILED!"
    print(f"  [C.0a] Active Poison-Canary (`Top-500`, Fold 0): {len(w_cl)}/{len(w_cl)} tokens 100.000% bit-identical (ZERO test leakage)")

    # S2 & S1 candidate pool inspection + Caveat C3 n_iter_ comparison
    st_s2_50 = prepare_addloglin_interaction_stem(s2_lines, max_iter=50, tol=1e-2)
    st_s1_50 = prepare_addloglin_interaction_stem(s1_lines, max_iter=50, tol=1e-2)
    st_s2_300 = prepare_addloglin_interaction_stem(s2_lines, max_iter=300, tol=1e-4)
    st_s1_300 = prepare_addloglin_interaction_stem(s1_lines, max_iter=300, tol=1e-4)
    # Also measure `n_iter_` at `(max_iter=50, tol=1e-2)` explicitly via `_fit_softmax_with_diag`
    st_s2_50_diag = prepare_addloglin_interaction_stem(s2_lines, max_iter=50, tol=1e-2, force_diag=True)
    st_s1_50_diag = prepare_addloglin_interaction_stem(s1_lines, max_iter=50, tol=1e-2, force_diag=True)

    p_s2_base = a82.count_all_inclusive_params(st_s2_50["base_sg"], include_fold_rhos=True)["ALL_INCLUSIVE"]
    p_s1_base = a82.count_all_inclusive_params(st_s1_50["base_sg"], include_fold_rhos=True)["ALL_INCLUSIVE"]
    p_s2_c3 = a82.count_all_inclusive_params(st_s2_300["base_sg"], include_fold_rhos=True)["ALL_INCLUSIVE"]
    p_s1_c3 = a82.count_all_inclusive_params(st_s1_300["base_sg"], include_fold_rhos=True)["ALL_INCLUSIVE"]

    print(f"  [C.0b] Optimizer Convergence Audit (`Caveat C3`, L-BFGS `n_iter_` on `(W_s, W_m0, W_mc)`):")
    print(f"         `v8.2r` `(max_iter=50, tol=1e-2)`  | S2 iters={st_s2_50_diag['n_iters']} (ALL={p_s2_base}) | S1 iters={st_s1_50_diag['n_iters']} (ALL={p_s1_base})")
    print(f"         Strict  `(max_iter=300, tol=1e-4)` | S2 iters={st_s2_300['n_iters']} (ALL={p_s2_c3}) | S1 iters={st_s1_300['n_iters']} (ALL={p_s1_c3})")
    print(f"  [C.0c] Attested 2/3-Way Candidate Pool Size: S2 = {len(st_s2_50['top_sorted'])} cells (>= 2,077) | S1 = {len(st_s1_50['top_sorted'])} cells (>= 2,077)")
    assert len(st_s2_50["top_sorted"]) >= 2077 and len(st_s1_50["top_sorted"]) >= 2077

    # Print breakdown of Top-500 and Top-2077 on S1 & S2 by head/order + top 12 concrete Voynich interactions
    for lbl_s, st_s in [("Scribe 1 (Lang A)", st_s1_50), ("Scribe 2 (Lang B)", st_s2_50)]:
        c500 = Counter(x[2] for x in st_s["top_sorted"][:500])
        c2077 = Counter(x[2] for x in st_s["top_sorted"][:2077])
        n2_500 = sum(v for k, v in c500.items() if "2_" in k)
        n3_500 = 500 - n2_500
        n2_2k = sum(v for k, v in c2077.items() if "2_" in k)
        n3_2k = 2077 - n2_2k
        print(f"         {lbl_s:18s} | Top-500: 2-way={n2_500:3d}, 3-way={n3_500:3d} {dict(sorted(c500.items()))}")
        print(f"         {'':18s} | Top-2077: 2-way={n2_2k:4d}, 3-way={n3_2k:4d} {dict(sorted(c2077.items()))}")

    st_full = prepare_addloglin_interaction_stem(body_lines, max_iter=50, tol=1e-2)
    print("\n  [C.0d] Top 12 Concrete Voynich 2/3-Way Morphological Interactions (Overall LLR Ranking):")
    for rk, (sc, obs, kind, _, _, gm, _, desc) in enumerate(st_full["top_sorted"][:12], 1):
        ord_lbl = "2-way" if "2_" in kind else "3-way"
        print(f"         #{rk:02d} [{ord_lbl}] {desc:44s} | obs={obs:4d} | G^2={sc:7.1f} | gamma={gm:+.3f} (x{math.exp(gm):.2f})")
    top_3way_only = [x for x in st_full["top_sorted"] if "3_" in x[2]][:10]
    print("  [C.0e] Top 10 Pure 3-Way Incremental Voynich Morphological Interactions (Beyond 2-Way):")
    for rk, (sc, obs, kind, _, _, gm, _, desc) in enumerate(top_3way_only, 1):
        print(f"         #{rk:02d} [3-way] {desc:44s} | obs={obs:4d} | G^2_resid={sc:6.1f} | gamma={gm:+.3f} (x{math.exp(gm):.2f})")

    # =========================================================================
    # [C.1 - C.3] PARALLEL 5-FOLD SEED-0 GENERATION & EVALUATION
    # =========================================================================
    print("\n" + "=" * 122)
    print("[C.1 - C.3] SEED-0 `GKF(5)` SCAN: `Top-N` (`0..2,077`), `Random-N` & `Freq-N` CONTROLS, `C3` & `+6-Slot Lexicon` BRIDGE")
    print("=" * 122)

    t_gen0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as pool:
        fold_tasks = [(sp_i, tr_f, te_f, body_lines, folios) for sp_i, tr_f, te_f in quire_folds]
        fold_outs = sorted(pool.map(_worker_c_fold_seed0_all, fold_tasks), key=lambda x: x[0])
        dt_gen = time.time() - t_gen0
        all_c3_iters = [it for _, _, _, its in fold_outs for it in its]
        max_it_c3 = tuple(max(x[i] for x in all_c3_iters) for i in range(3))
        print(f"  [Timing] All 5 folds x 13 Seed-0 streams generated in {dt_gen:.1f}s (elapsed {time.time() - t0:.1f}s) | Fold max `n_iter_` (C3 strict) = {max_it_c3}", flush=True)

        # Verify 100.000% bit-identity between `top_0` and `a82.gen_steelman_addloglin_folio`
        oof_ref_words = []
        oof_n0_words = []
        for _, out_d, _, _ in fold_outs:
            s_ref = group_lines_by_folio(out_d["ref_a82_te_only"][3])
            s_n0 = group_lines_by_folio(out_d["top_0"][3])
            for f in sorted(out_d["top_0"][1], key=lambda x: fol_order_idx[x]):
                oof_ref_words.extend(w for ln in s_ref[f] for w in ln["words"])
                oof_n0_words.extend(w for ln in s_n0[f] for w in ln["words"])
        n_id = sum(1 for a, b in zip(oof_ref_words, oof_n0_words) if a == b)
        assert n_id == len(oof_ref_words) == 31893, f"N=0 bit-identity mismatch: {n_id}/{len(oof_ref_words)}"
        print(f"  [Parity] `N=0` vs `v8.2r SteelMan-AddLogLin-1WayMasked`: {n_id}/{len(oof_ref_words)} OOF tokens 100.000% BIT-IDENTICAL!")

        eval_order = (
            [("top_0", "Top-0 (Base AddLogLin-1WayMasked)", 0)]
            + [("strict_c3_n0", "Top-0 (Strict C3: max_iter=300, tol=1e-4)", 0)]
            + [(f"top_{n}", f"Top-{n} (LLR 2/3-Way Interactions)", n) for n in N_GRID if n > 0]
            + [(f"freq_{n}", f"Freq-{n} (Raw-Count Control)", n) for n in CTRL_NS]
            + [(f"random_{n}", f"Random-{n} (Uniform-Cell Control)", n) for n in CTRL_NS]
            + [
                ("diag_slotlex_n0", "[C.3 Bridge] AddLogLin + 6-Slot Lexicon (N=0)", 0),
                ("diag_slotlex_top500", "[C.3 Bridge] AddLogLin + 6-Slot Lexicon (Top-500)", 500),
            ]
        )

        packed = []
        for tag, lbl, n_c in eval_order:
            fres = [fo[1][tag] for fo in fold_outs]
            max_fold_ai = max(fo[2][tag] for fo in fold_outs)
            sp_s, oof_s = v82._pack_splits(fres, r_map, fol_order_idx)
            packed.append((tag, lbl, n_c, max_fold_ai, sp_s, oof_s))

        eval_res = list(pool.map(
            a82._worker_full_eval,
            [(sp_s, oof_s, folios, folio_order, r_map, b_fols, SEED) for _, _, _, _, sp_s, oof_s in packed],
        ))

    # Print formatted results table
    st_s2_sl = prepare_addloglin_interaction_stem(s2_lines, use_slot_lex=True)
    st_s1_sl = prepare_addloglin_interaction_stem(s1_lines, use_slot_lex=True)
    p_s2_sl = a82.count_all_inclusive_params(st_s2_sl["base_sg"], include_fold_rhos=True)["ALL_INCLUSIVE"]
    p_s1_sl = a82.count_all_inclusive_params(st_s1_sl["base_sg"], include_fold_rhos=True)["ALL_INCLUSIVE"]

    metrics_by_tag = {}
    print()
    print(f"  {'Configuration':49s} | {'S2/S1/maxF':16s} | {'Typ(Hpx%)':11s} | {'word':5s} {'bi':5s} {'char3':5s} {'ps':5s} {'comb(AUC)':12s} | {'S1 c3/cb':9s} {'S2 c3/cb':9s} | {'BifZ(p)':14s}")
    print("  " + "-" * 146)
    for (tag, lbl, n_c, max_f_ai, _, _), (m, bif, sc) in zip(packed, eval_res):
        metrics_by_tag[tag] = (m, bif, sc, max_f_ai)
        if tag == "strict_c3_n0":
            s2_p, s1_p = p_s2_c3, p_s1_c3
        elif tag.startswith("diag_slotlex"):
            s2_p = p_s2_sl + min(n_c, len(st_s2_sl["top_sorted"]))
            s1_p = p_s1_sl + min(n_c, len(st_s1_sl["top_sorted"]))
        else:
            s2_p = p_s2_base + min(n_c, len(st_s2_50["top_sorted"]))
            s1_p = p_s1_base + min(n_c, len(st_s1_50["top_sorted"]))
        p_str = f"{s2_p:4d}/{s1_p:4d}/{max_f_ai:4d}"
        print(
            f"  {lbl:49s} | {p_str:16s} | {m['types']:4d}({m['hapax']:4.1f}%) | "
            f"{m['word']:5.1f} {m['bi']:5.1f} {m['char3']:5.1f} {m['ps']:5.1f} {m['comb']:5.1f}({m['auc']:.3f}) | "
            f"{sc['1']['char3']:4.1f}/{sc['1']['comb']:4.1f} {sc['2']['char3']:4.1f}/{sc['2']['comb']:4.1f} | "
            f"{bif[3]:+5.2f}({bif[4]:.4f})",
            flush=True,
        )

    # Assert N=0 reproduces 79.9%
    c_n0 = metrics_by_tag["top_0"][0]["comb"]
    assert abs(c_n0 - 79.9) <= 0.15, f"N=0 parity anchor failed: {c_n0:.2f}% vs 79.9%"

    # =========================================================================
    # [C.4] PRE-REGISTERED HYPOTHESIS EVALUATION (`H3`, `N*`, SPECIFICITY, `True2k3` PARITY)
    # =========================================================================
    print("\n" + "=" * 122)
    print("[C.4] PRE-REGISTERED HYPOTHESIS VERDICTS (`v8_3_experiment_plan.md` Section C.3, Seed-0 Selection)")
    print("=" * 122)

    c_c3 = metrics_by_tag["strict_c3_n0"][0]["comb"]
    print(f"  1. [Caveat C3 Convergence] `N=0` (`max_iter=50, tol=1e-2`) = {c_n0:.1f}% vs Strict (`max_iter=300, tol=1e-4`) = {c_c3:.1f}% (Delta = {c_c3 - c_n0:+.2f}pp)")

    n_star_60s = next((n for n in N_GRID if metrics_by_tag[f"top_{n}"][0]["comb"] <= 69.9), None)
    n_star_strict = next((n for n in N_GRID if metrics_by_tag[f"top_{n}"][0]["comb"] <= 65.5), None)
    n_star_true2k3 = next((n for n in N_GRID if metrics_by_tag[f"top_{n}"][0]["comb"] <= 75.0), None)

    print(f"  2. [Intermediate True2k3 Parity <= 75.0% (same aux)] First N reaching <= 75.0%: N_True2k3 = {n_star_true2k3}")
    print(f"  3. [Back to the 60s <= 69.9%]                       Smallest N reaching <= 69.9%: N* = {n_star_60s}")
    print(f"  4. [Strict Compact-4k5 Band <= 65.5%]               Smallest N reaching <= 65.5%: N*_strict = {n_star_strict}")

    for n_c in CTRL_NS:
        ct = metrics_by_tag[f"top_{n_c}"][0]["comb"]
        cf = metrics_by_tag[f"freq_{n_c}"][0]["comb"]
        cr = metrics_by_tag[f"random_{n_c}"][0]["comb"]
        print(
            f"  5. [Control Specificity @ N={n_c:4d}] Top-{n_c}={ct:.1f}% vs Freq-{n_c}={cf:.1f}% (Delta={cf - ct:+.1f}pp) "
            f"vs Random-{n_c}={cr:.1f}% (Delta={cr - ct:+.1f}pp)"
        )

    c_2077 = metrics_by_tag["top_2077"][0]["comb"]
    d_freq_2077 = metrics_by_tag["freq_2077"][0]["comb"] - c_2077
    d_rand_2077 = metrics_by_tag["random_2077"][0]["comb"] - c_2077
    if n_star_60s is not None:
        # Check specificity at N=500 or N=2077
        ref_n = 500 if n_star_60s <= 500 else 2077
        dt_f = metrics_by_tag[f"freq_{ref_n}"][0]["comb"] - metrics_by_tag[f"top_{ref_n}"][0]["comb"]
        dt_r = metrics_by_tag[f"random_{ref_n}"][0]["comb"] - metrics_by_tag[f"top_{ref_n}"][0]["comb"]
        h3_verdict = "SUPPORTED" if (dt_f >= 4.0 and dt_r >= 4.0) else "PARTIAL (<=69.9% reached, control gap < 4.0pp)"
    else:
        h3_verdict = f"REFUTED (Top-2077 = {c_2077:.1f}% > 69.9% under shared-lexicon aux mechanics)"
    print(f"  6. [Primary H3 Seed-0 Verdict] {h3_verdict}")

    c_sl0 = metrics_by_tag["diag_slotlex_n0"][0]["comb"]
    c_sl500 = metrics_by_tag["diag_slotlex_top500"][0]["comb"]
    c_t500 = metrics_by_tag["top_500"][0]["comb"]
    print(
        f"  7. [C.3 Diagnostic Bridge (`+6-Slot Lexicon`)] "
        f"Shared-Lex N=0 ({c_n0:.1f}%) -> +Top-500 ({c_t500:.1f}%, {c_t500 - c_n0:+.1f}pp) | "
        f"+6-Slot-Lex N=0 ({c_sl0:.1f}%, {c_sl0 - c_n0:+.1f}pp) -> +6-Slot-Lex + Top-500 ({c_sl500:.1f}%, {c_sl500 - c_n0:+.1f}pp)"
    )

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256, f"ZL3b-n.txt modified! {sha_post}"
    print(f"\n  [0.2] ZL3b-n.txt SHA-256 (Post): {sha_post} (UNCHANGED) | Total wall time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
