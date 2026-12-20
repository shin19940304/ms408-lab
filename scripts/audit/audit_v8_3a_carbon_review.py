#!/usr/bin/env python3
"""
Independent Third-Party Peer Review & Adversarial Stress-Test Suite: Phase v8.3a (`Carbon` Audit).

Audits `analyze_v8_3a_nl_controls.py` / `logs/run_v8_3a_nl_controls.log` (commit `a9d35b1`) and pre-validates
the methodological invariants required before proceeding to Phase v8.3 Blocks B and C:

  [AUDIT 1] Code Integrity, 1-to-1 Log Parity, Active Poison-Canary Zero-Leakage, Cross-Process
            `PYTHONHASHSEED` Determinism, and Exact NL Parameter Audit (`Bug 3A-1`, `Bug 3A-2`, `Bug 3A-4`).
  [AUDIT 2] Deconfounding `Bug 3A-1` & `Bug 3A-2` on `Dante Italian` (204f, 31,893 tok, 3-Seed `GKF(5)`):
            Reversing the False `"GRAY (88.4%)"` Verdict to Decisive `PASS (97%+, AUC=0.999)` Under Both
            Clean Single-Author (`v8.1r` standard) and Strictly Budget-Capped (`<= 4,493` all-incl) Protocols.
  [AUDIT 3] Solving the `Pliny Latin` `acc@0.5 = 73.8%` vs `AUC = 0.977` Paradox (`Bug 3A-3`):
            Controlled Length-Truncation Proof (`Dante 204f -> 107f` vs `Pliny 107f` vs `Voynich 107f`),
            Threshold-Free Paired Folio Discrimination (`P(p_real(f) > p_syn(f))`), and Symmetric `inner_K=5` Check.
  [AUDIT 4] Morphological Decomposition Audit (`Italian-decomp` vs `Latin-decomp` on Pliny vs `Voynich`):
            Quantifying Core-Chain Brevity (`mean |M*|`) and Open-Class Lexical Root Incompressibility.
  [AUDIT 5] Pre-Flight Verification of Budget-Exact LLR Pruner (`Compact-lambda`) for Phase v8.3 Block B:
            `31,893 / 31,893` OOF Token Bit-Identity at Ceiling & Mid-Frontier (`<= 3,500` all-incl) Sanity Check.

Determinism: SEED = 42, PYTHONHASHSEED = 42, ProcessPoolExecutor(max_workers=2), ZL3b-n.txt read-only (SHA-256 asserted).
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
from pathlib import Path
import platform
import subprocess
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
import analyze_v7_0_residual_cluster_and_topic_gate as v70
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_1_residual_templates as v81
import analyze_v8_2_compact_additive_and_s1 as v82
import analyze_v8_3a_nl_controls as v83a
import audit_v8_1_carbon_review as aud81
import audit_v8_2_carbon_review as a82
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = a82.THREE_SEEDS_GKF
TIME_LIMIT_S = 560.0


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def count_active_and_all_incl_params(sg: dict, use_waves: bool = True) -> dict[str, int]:
    """Reports both strict `ALL_INCLUSIVE` (+25 upper bound) and active parameters when `use_waves=False`."""
    full = a82.count_all_inclusive_params(sg, include_fold_rhos=True)
    active = full["tabular"] + full["p_use_lex"] + ((full["wave_sigmas"] + full["wave_rhos"]) if use_waves else 0)
    return {**full, "ACTIVE": int(active)}


def build_clean_nl_corpus(cpath: str, body_lines: list[dict], lang_code: str, max_lines: int | None = None):
    """
    Repairs `Bug 3A-1`: restores `v8.1r` (`audit_v8_1_carbon_review.py` L1398-1402) single-author metadata
    (`hand='1', lang=lang_code, illus='T'`, zero fake Voynich plant-drawing wraps) while preserving exact
    folio/line/quire/paragraph geometry.
    """
    src = body_lines if max_lines is None else body_lines[:max_lines]
    dirty_lines, _, _, _, _, ptr = v83a.build_nl_corpus(cpath, src)
    clean_lines = []
    for ln in dirty_lines:
        d = dict(ln)
        d["hand"] = "1"
        d["lang"] = lang_code
        d["illus"] = "T"
        d["after_fig_idx"] = set()
        d["before_fig_idx"] = set()
        clean_lines.append(d)
    r_map_nl = group_lines_by_folio(clean_lines)
    nl_fols = sorted(r_map_nl.keys())
    nl_fol_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in clean_lines))}
    nl_qg = [r_map_nl[f][0]["quire"] or "UNK" for f in nl_fols]
    nl_folds = [
        (sp_i, [nl_fols[i] for i in tr_i], [nl_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(GroupKFold(n_splits=5).split(nl_fols, groups=nl_qg))
    ]
    return clean_lines, r_map_nl, nl_fol_idx, nl_folds, len(nl_fols), ptr


def recompute_c12v4_tabular_params(sg: dict) -> int:
    lex_p = sum(max(0, len(t["words"]) - 1) for t in sg["lex_tables"].values())
    bi_p = sum(1 + max(0, len(t[1]) - 1) for bm in sg["fast_bi_w"].values() for t in bm.values())
    all_keys = [
        "m1_trans_ratio", "pe_p_ratio", "pe_s_ratio", "pe_m0_ratio", "d_slot_pe_p", "d_slot_p",
        "d_tmpl_sp", "d_tmpl_p", "d_s_tmpl_sp", "d_s_tmpl_p", "d_s_tmpl",
        "d_m3_slot", "d_m3", "d_m2", "d_m1", "d_m0_p", "r_m0_slot",
        "d_s_spml", "d_s_spm", "d_s_pml", "d_s_pm", "d_s_sm", "d_s_sp", "d_s_slot", "d_s_m1", "r_s_slot",
        "g_p", "g_m", "g_s",
    ]
    return int(lex_p + bi_p + sum(v82._cnt_table_params(sg[k]) for k in all_keys) + (2 if sg.get("fix_p1_bal") else 0))


def build_c12v4_budget_exact_params(
    train_lines: list[dict],
    budget_all_incl: int = 4493,
    k_lex: int = 200,
    b_parts: int = 75,
    n_templates: int = 80,
    decomp_fn=None,
) -> dict:
    """
    Single-family budget-exact LLR pruner (`Compact-lambda`, repairing `Bug 3A-2` & pre-validating Block B):
      - Starts from exact `Clean Compact-4k5` (`fix_p1_bal=False`, fixed `K=200, B=75, T=80`).
      - If `ALL_INCLUSIVE <= budget_all_incl`, returns `sg` untouched (100% bit-identical).
      - Otherwise ranks every prunable 2/3-way row (`d_m3, d_m2, d_s_pml, d_s_pm, d_s_tmpl_p, d_s_tmpl, d_tmpl_p`),
        `fast_bi_w` row, and ratio cell (`r_m0_slot, r_s_slot, *_ratio`) by train-only divergence-per-DoF
        `G^2 / dof` against its backoff distribution, while NEVER pruning base 1-way support tables
        (`d_slot_p, d_m0_p, d_m1, d_s_m1, g_p, g_m, g_s`) or `K=200` `lex_tables`.
    """
    sg = v82.build_c12v4_params(
        train_lines, k_lex=k_lex, b_parts=b_parts, n_templates=n_templates,
        mode="compact_4k5", fix_p1_bal=False, decomp_fn=decomp_fn,
    )
    cur_ai = a82.count_all_inclusive_params(sg, include_fold_rhos=True)["ALL_INCLUSIVE"]
    if cur_ai <= budget_all_incl:
        return sg

    sg = dict(sg)
    for k in (
        "d_m3", "d_m2", "d_s_pml", "d_s_pm", "d_s_tmpl_p", "d_s_tmpl", "d_tmpl_p",
        "r_m0_slot", "r_s_slot", "m1_trans_ratio", "pe_p_ratio", "pe_s_ratio", "pe_m0_ratio",
    ):
        sg[k] = {ck: (dict(cv) if isinstance(cv, dict) else cv) for ck, cv in sg[k].items()}
    sg["fast_bi_w"] = {bp: dict(bm) for bp, bm in sg["fast_bi_w"].items()}

    dfn = sg["decomp_fn"]
    lex_set = {w for tbl in sg["lex_tables"].values() for w in tbl["words"]}
    allow_P, allow_M, allow_S, allow_T = sg["allow_P"], sg["allow_M"], sg["allow_S"], sg["allow_T"]
    cnt_m3, cnt_m2 = Counter(), Counter()
    cnt_spml, cnt_spm = Counter(), Counter()
    cnt_stmpl_p, cnt_stmpl, cnt_tmpl_p = Counter(), Counter(), Counter()
    cnt_bi = Counter()
    cnt_m0_sl, cnt_s_sl = Counter(), Counter()
    cnt_m1_tr, cnt_pep, cnt_pes, cnt_pem0 = Counter(), Counter(), Counter(), Counter()

    n_l = len(train_lines)
    is_last = [i == n_l - 1 or train_lines[i + 1]["para_id"] != train_lines[i]["para_id"] for i in range(n_l)]
    for il, ln in enumerate(train_lines):
        ws = ln["words"]
        L = len(ws)
        if not L:
            continue
        aft_s, bef_s = ln.get("after_fig_idx", set()), ln.get("before_fig_idx", set())
        is_p1 = bool(ln.get("is_para_start", False))
        prev_m0 = None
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
            prev_w = ws[j - 1] if (j > 0 and j not in aft_s) else None
            pe_cat = v81._fine_prev_end(prev_w)
            bpos = "start" if j == 1 else ("end" if j == L - 1 else "mid")
            if prev_w is not None and prev_w in lex_set and w in lex_set and w != prev_w:
                cnt_bi[(bpos, prev_w)] += 1

            p, ms, s = dfn(w)
            m0 = ms[0] if ms else ""
            if prev_w is not None:
                cnt_pep[(pe_cat, p)] += 1
                cnt_pes[(pe_cat, s)] += 1
                if m0 in allow_M:
                    cnt_pem0[(pe_cat, m0)] += 1
            if m0 in allow_M and j > 0 and j not in aft_s and prev_m0 in allow_M:
                cnt_m1_tr[(prev_m0, m0)] += 1
            prev_m0 = m0 if m0 in allow_M else None

            if w not in lex_set and p in allow_P and s in allow_S and all(a in allow_M for a in ms):
                l2 = ms[-2] if len(ms) >= 2 else "^"
                l1 = ms[-1] if len(ms) >= 1 else "^"
                cnt_spml[(p, l2, l1)] += 1
                cnt_spm[(p, l1)] += 1
                cnt_tmpl_p[p] += 1
                if ms in allow_T:
                    cnt_stmpl_p[(p, ms)] += 1
                    cnt_stmpl[ms] += 1
                else:
                    cnt_s_sl[(slot, s)] += 1
                    seq = list(ms) + ["<E>"]
                    p2, p1 = "^0", "^"
                    for ia, a in enumerate(seq):
                        if ia == 0:
                            cnt_m0_sl[(slot, a)] += 1
                        cnt_m3[(p, p2, p1)] += 1
                        cnt_m2[(p2, p1)] += 1
                        p2, p1 = p1, a

    def _dist_map(dist_tup):
        if not dist_tup:
            return {}
        ks, ps = dist_tup
        return dict(zip(ks, ps))

    g_m_map = _dist_map(sg["g_m"])
    g_s_map = _dist_map(sg["g_s"])
    m1_maps = {k: _dist_map(v) for k, v in sg["d_m1"].items()}
    m0_p_maps = {k: _dist_map(v) for k, v in sg["d_m0_p"].items()}
    s_m1_maps = {k: _dist_map(v) for k, v in sg["d_s_m1"].items()}

    def _kl_row(dist_tup, back_map, n_obs: int) -> tuple[float, int]:
        ks, ps = dist_tup
        dof = max(0, len(ks) - 1)
        if dof == 0:
            return 0.0, 0
        g2 = 0.0
        for x, p in zip(ks, ps):
            if p > 1e-12:
                pb = max(back_map.get(x, 1e-4), 1e-4)
                g2 += 2.0 * n_obs * p * abs(math.log(p / pb))
        return g2 / dof, dof

    candidates = []
    for k, dist in sg["d_m3"].items():
        p, p2, p1 = k
        bmap = m0_p_maps.get(p, g_m_map) if p1 == "^" else m1_maps.get(p1, g_m_map)
        sc, dof = _kl_row(dist, bmap, cnt_m3[k])
        if dof > 0:
            candidates.append((sc, "d_m3", repr(k), k, None, dof))
    for k, dist in sg["d_m2"].items():
        p2, p1 = k
        sc, dof = _kl_row(dist, m1_maps.get(p1, g_m_map), cnt_m2[k])
        if dof > 0:
            candidates.append((sc, "d_m2", repr(k), k, None, dof))
    for k, dist in sg["d_s_pml"].items():
        p, l2, l1 = k
        sc, dof = _kl_row(dist, s_m1_maps.get(l1, g_s_map), cnt_spml[k])
        if dof > 0:
            candidates.append((sc, "d_s_pml", repr(k), k, None, dof))
    for k, dist in sg["d_s_pm"].items():
        p, l1 = k
        sc, dof = _kl_row(dist, s_m1_maps.get(l1, g_s_map), cnt_spm[k])
        if dof > 0:
            candidates.append((sc, "d_s_pm", repr(k), k, None, dof))
    for k, dist in sg["d_s_tmpl_p"].items():
        p, ms = k
        l1 = ms[-1] if ms else "^"
        sc, dof = _kl_row(dist, s_m1_maps.get(l1, g_s_map), cnt_stmpl_p[k])
        if dof > 0:
            candidates.append((sc, "d_s_tmpl_p", repr(k), k, None, dof))
    for ms, dist in sg["d_s_tmpl"].items():
        l1 = ms[-1] if ms else "^"
        sc, dof = _kl_row(dist, s_m1_maps.get(l1, g_s_map), cnt_stmpl[ms])
        if dof > 0:
            candidates.append((sc, "d_s_tmpl", repr(ms), ms, None, dof))
    for p, dist in sg["d_tmpl_p"].items():
        ks, ps = dist
        dof = max(0, len(ks) - 1)
        if dof > 0:
            unif = 1.0 / len(ks)
            g2 = sum(2.0 * cnt_tmpl_p[p] * pr * abs(math.log(max(pr, 1e-12) / unif)) for pr in ps)
            candidates.append((g2 / dof + 50.0, "d_tmpl_p", repr(p), p, None, dof))

    for bp, bm in sg["fast_bi_w"].items():
        for pw, tup in bm.items():
            dof = 1 + max(0, len(tup[1]) - 1)
            sc = (2.0 * cnt_bi[(bp, pw)] * tup[0]) / dof
            candidates.append((sc, "fast_bi_w", f"{bp}:{pw}", bp, pw, dof))

    for rname, rcnt in [
        ("r_m0_slot", cnt_m0_sl), ("r_s_slot", cnt_s_sl), ("m1_trans_ratio", cnt_m1_tr),
        ("pe_p_ratio", cnt_pep), ("pe_s_ratio", cnt_pes), ("pe_m0_ratio", cnt_pem0),
    ]:
        for ctx, sub in sg[rname].items():
            for item, rv in sub.items():
                c_obs = rcnt[(ctx, item)]
                sc = max(0.5, float(c_obs)) * (abs(math.log(max(rv, 1e-4))) ** 2)
                candidates.append((sc, rname, f"{ctx!r}:{item!r}", ctx, item, 1))

    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    need_drop = cur_ai - budget_all_incl
    dropped = 0
    for sc, tname, _, k1, k2, dof in candidates:
        if dropped >= need_drop:
            break
        if tname == "fast_bi_w":
            if k2 in sg["fast_bi_w"].get(k1, {}):
                del sg["fast_bi_w"][k1][k2]
                dropped += dof
        elif k2 is not None:
            sub = sg[tname].get(k1)
            if sub and k2 in sub:
                del sub[k2]
                if not sub:
                    del sg[tname][k1]
                dropped += 1
        else:
            if k1 in sg[tname]:
                del sg[tname][k1]
                dropped += dof

    valid_pm0 = set()
    for (p, p2, p1), (ks, ps) in sg["d_m3"].items():
        if p2 == "^0" and p1 == "^":
            for a, pr in zip(ks, ps):
                if pr >= 0.015 and a != "<E>":
                    valid_pm0.add((p, a))
    for p, (ks, ps) in sg["d_m0_p"].items():
        for a, pr in zip(ks, ps):
            if pr >= 0.015 and a != "<E>":
                valid_pm0.add((p, a))
    valid_ms = set()
    for src in (sg["d_s_pm"], sg["d_s_m1"]):
        for k, (ks, ps) in src.items():
            l1 = k[1] if isinstance(k, tuple) else k
            for sk, pr in zip(ks, ps):
                if pr >= 0.01:
                    valid_ms.add((l1, sk))
    sg["valid_pm0"] = valid_pm0
    sg["valid_ms"] = valid_ms
    sg["total_free_params"] = recompute_c12v4_tabular_params(sg)
    final_ai = a82.count_all_inclusive_params(sg, include_fold_rhos=True)["ALL_INCLUSIVE"]
    assert final_ai <= budget_all_incl, f"Budget overrun after pruning: {final_ai} > {budget_all_incl}"
    return sg


def fit_and_gen_v83a_audit(
    tr_lines: list[dict],
    te_lines: list[dict],
    folios_meta: dict,
    cfg: dict,
    seed_te: int,
    use_waves: bool = True,
    apply_voynich_gal: bool = True,
    min_lines: int = 40,
) -> tuple[list[dict], float, float, int]:
    kind = cfg["kind"]
    if kind in ("v82_orig", "repaired", "v81_clean"):
        out, rs, ri = a82.fit_and_gen_audit(
            tr_lines, te_lines, folios_meta, cfg, seed_te=seed_te,
            use_waves=use_waves, apply_voynich_gal=apply_voynich_gal, min_lines=min_lines,
        )
        return out, rs, ri, -1

    assert kind == "capped_v4"
    rho_sheet, rho_inter = v81._cached_train_rhos(tr_lines, folios_meta) if use_waves else (0.0, 0.0)
    by_l, by_hl, by_pri = defaultdict(list), defaultdict(list), defaultdict(list)
    for ln in tr_lines:
        if ln["lang"]:
            by_l[ln["lang"]].append(ln)
        by_hl[(ln["hand"], ln["lang"])].append(ln)
        by_pri[v63._cond_key(ln, "HLI")].append(ln)

    budget = cfg["budget_all_incl"]
    dfn = cfg.get("decomp_fn")
    cache = {}

    def _build(ls):
        return build_c12v4_budget_exact_params(ls, budget_all_incl=budget, decomp_fn=dfn)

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
        gen_by_f[f] = v82.gen_c12v4_folio(sg, fls, seed=seed_te * 1009 + idx_f, wave_mults=wm, apply_voynich_gal=apply_voynich_gal)

    max_stratum_ai = max(a82.count_all_inclusive_params(v, include_fold_rhos=True)["ALL_INCLUSIVE"] for v in cache.values())
    assert max_stratum_ai <= budget
    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return out, rho_sheet, rho_inter, max_stratum_ai


def _worker_v83a_fold(task):
    sp_i, tr_f, te_f, lines_all, folios, cfg, b_te, b_in, in_rs, use_waves, apply_gal, min_lines, inner_k = task
    tr_l = [ln for ln in lines_all if ln["folio"] in set(tr_f)]
    te_l = [ln for ln in lines_all if ln["folio"] in set(te_f)]
    syn_te, rs, ri, max_ai = fit_and_gen_v83a_audit(
        tr_l, te_l, folios, cfg, seed_te=b_te + sp_i * 29,
        use_waves=use_waves, apply_voynich_gal=apply_gal, min_lines=min_lines,
    )
    if inner_k <= 0:
        return tr_f, te_f, [], syn_te, rs, ri, max_ai
    ikf = KFold(n_splits=inner_k, shuffle=True, random_state=in_rs + sp_i)
    syn_tr = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
        s_in, _, _, _ = fit_and_gen_v83a_audit(
            itr_l, ival_l, folios, cfg, seed_te=b_in + sp_i * 97 + isp_i * 13,
            use_waves=use_waves, apply_voynich_gal=apply_gal, min_lines=min_lines,
        )
        syn_tr.extend(s_in)
    return tr_f, te_f, syn_tr, syn_te, rs, ri, max_ai


def eval_splits_single_pass(task):
    """Single-pass evaluation (zero duplicate TF-IDF/LogReg fits) returning `acc@0.5`, `AUC`, `TPR/TNR`, and `Paired Acc`."""
    sp_all, oof_l = task
    aw = [w for ln in oof_l for w in ln["words"]]
    wc = Counter(aw)
    hpx = 100.0 * sum(1 for c in wc.values() if c == 1) / max(1, len(wc))

    def _run_mode(mode: str):
        min_df = 3 if mode == "char3" else 2
        y_t, y_p = [], []
        paired_w, paired_n = 0.0, 0
        fold_accs, fold_pss = [], []
        for tr_it, te_it in sp_all:
            tr_d = [extract_folio_features(fls, mode) for fls, _ in tr_it]
            tr_y = [y for _, y in tr_it]
            te_d = [extract_folio_features(fls, mode) for fls, _ in te_it]
            te_y = [y for _, y in te_it]
            vec = TfidfVectorizer(analyzer=lambda x: x, lowercase=False, min_df=min_df, sublinear_tf=True)
            Xtr = vec.fit_transform(tr_d)
            Xte = vec.transform(te_d)
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(Xtr, tr_y)
            pr = clf.predict_proba(Xte)[:, 1]
            y_t.extend(te_y)
            y_p.extend(pr.tolist())
            rmap_p = {fls[0]["folio"]: p for (fls, y), p in zip(te_it, pr) if y == 1}
            smap_p = {fls[0]["folio"]: p for (fls, y), p in zip(te_it, pr) if y == 0}
            for f, p_r in rmap_p.items():
                p_s = smap_p[f]
                paired_n += 1
                paired_w += 1.0 if p_r > p_s else (0.5 if p_r == p_s else 0.0)
            fold_accs.append(accuracy_score(te_y, [1 if p >= 0.5 else 0 for p in pr]) * 100.0)
            fold_pss.append(float(np.mean(list(smap_p.values()))))
        acc = accuracy_score(y_t, [1 if p >= 0.5 else 0 for p in y_p]) * 100.0
        auc = roc_auc_score(y_t, y_p)
        n1 = sum(1 for y in y_t if y == 1)
        tpr = 100.0 * sum(1 for p, y in zip(y_p, y_t) if y == 1 and p >= 0.5) / max(1, n1)
        tnr = 100.0 * sum(1 for p, y in zip(y_p, y_t) if y == 0 and p < 0.5) / max(1, n1)
        return {
            "acc": acc, "auc": auc, "paired": 100.0 * paired_w / max(1, paired_n),
            "tpr": tpr, "tnr": tnr,
            "mean_p_real": float(np.mean([p for p, y in zip(y_p, y_t) if y == 1])),
            "mean_p_syn": float(np.mean([p for p, y in zip(y_p, y_t) if y == 0])),
            "fold_accs": fold_accs, "fold_pss": fold_pss,
        }

    dw = _run_mode("word")
    db = _run_mode("word_bigram")
    dc3 = _run_mode("char3")
    dps = v70.eval_family_logreg(sp_all, "slot_morph", SEED)[0]
    dc = _run_mode("combined")
    return {
        "types": len(wc), "hapax": hpx,
        "word": dw["acc"], "bi": db["acc"], "char3": dc3["acc"], "ps": dps,
        "comb": dc["acc"], "auc": dc["auc"],
        "paired_comb": dc["paired"], "paired_word": dw["paired"], "paired_char3": dc3["paired"],
        "tpr": dc["tpr"], "tnr": dc["tnr"],
        "mean_p_real": dc["mean_p_real"], "mean_p_syn": dc["mean_p_syn"],
        "fold_accs": dc["fold_accs"], "fold_pss": dc["fold_pss"],
    }


def main() -> None:
    t0 = time.time()
    print("=" * 118)
    print("INDEPENDENT THIRD-PARTY PEER REVIEW & ADVERSARIAL STRESS-TEST SUITE: PHASE v8.3a (`Carbon` Audit)")
    print("=" * 118)
    print(f"Environment : Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Determinism : SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED', 'UNSET')} | GKF(5) Seeds = {THREE_SEEDS_GKF}")
    print()

    # =========================================================================
    # [AUDIT 1] CODE INTEGRITY, PARITY, POISON-CANARY & 4 METHODOLOGICAL DEFECTS
    # =========================================================================
    print("=" * 118)
    print("[AUDIT 1] CODE INTEGRITY, LOG PARITY, POISON-CANARY PROOF & 4 CONCRETE DEFECTS IN `v8.3a`")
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
    quire_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(GroupKFold(n_splits=5).split(b_fols, groups=q_groups))
    ]
    print(f"  [1.1] ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")
    print(f"        Canonical P_body         : {len(body_lines)} lines, {sum(len(x['words']) for x in body_lines)} tokens, {len({w for x in body_lines for w in x['words']})} types across {len(b_fols)} folios")

    v83a_log = Path("logs/run_v8_3a_nl_controls.log").read_text().replace(" ", "")
    v83a_anchors = [
        "S2=4493/S1=5204", "S2=2186/S1=2427", "comb=61.5±2.0%", "BifZ=-2.55±1.30",
        "comb=90.4%(AUC=0.983)", "comb=92.5%(AUC=0.999)",
        "comb=88.4±1.3%", "comb=89.7±1.4%",
        "comb=73.8%(AUC=0.977)", "comb=86.0%(AUC=0.998)", "VERDICT=GRAY", "VERIFIEDUNCHANGED",
    ]
    ok_a = sum(1 for a in v83a_anchors if a in v83a_log)
    assert ok_a == len(v83a_anchors), f"v8.3a log anchor mismatch: {ok_a}/{len(v83a_anchors)}"
    print(f"  [1.2] v8.3a Log Anchor Integrity : {ok_a}/{len(v83a_anchors)} headline anchors VERIFIED in `logs/run_v8_3a_nl_controls.log`")

    dante_dirty = v83a.build_nl_corpus("data/external/naibbe/divina_commedia.txt", body_lines)
    pliny_dirty = v83a.build_nl_corpus("data/external/naibbe/nathist_book16.txt", body_lines)
    dante_clean = build_clean_nl_corpus("data/external/naibbe/divina_commedia.txt", body_lines, "I")
    pliny_clean = build_clean_nl_corpus("data/external/naibbe/nathist_book16.txt", body_lines, "L")
    n_pl_lines = len(pliny_clean[0])
    dante_107 = build_clean_nl_corpus("data/external/naibbe/divina_commedia.txt", body_lines, "I", max_lines=n_pl_lines)

    voy_107_lines = body_lines[:n_pl_lines]
    rm_v107 = group_lines_by_folio(voy_107_lines)
    vfs107 = sorted(rm_v107.keys())
    vfidx107 = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in voy_107_lines))}
    vfolds107 = [
        (sp_i, [vfs107[i] for i in tr_i], [vfs107[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(GroupKFold(n_splits=5).split(vfs107, groups=[rm_v107[f][0]["quire"] or "UNK" for f in vfs107]))
    ]

    # [1.3] Active Poison-Canary Zero-Leakage Proof
    _, tr0_p, te0_p = pliny_clean[3][0]
    tr_lp = [ln for ln in pliny_clean[0] if ln["folio"] in set(tr0_p)]
    te_lp = [ln for ln in pliny_clean[0] if ln["folio"] in set(te0_p[:6])]
    te_lp_poison = [{**ln, "words": ["zzzzz"] * len(ln["words"]), "cores": ["zzzzz"] * len(ln["words"]), "raw": "POISON_CANARY"} for ln in te_lp]
    for cname, ccfg in [
        ("Clean Compact-4k5 (Latin-native)", v83a.cfg_compact_4k5(v83a.decomp_latin_native)),
        ("Compact-4k5-Capped (<=4,493 Lat)", dict(kind="capped_v4", budget_all_incl=4493, decomp_fn=v83a.decomp_latin_native)),
    ]:
        gc, rsc, ric, _ = fit_and_gen_v83a_audit(tr_lp, te_lp, folios, ccfg, seed_te=SEED + 1400, use_waves=False, apply_voynich_gal=False)
        gp, rsp, rip, _ = fit_and_gen_v83a_audit(tr_lp, te_lp_poison, folios, ccfg, seed_te=SEED + 1400, use_waves=False, apply_voynich_gal=False)
        wc = [w for ln in gc for w in ln["words"]]
        wp = [w for ln in gp for w in ln["words"]]
        assert wc == wp and "zzzzz" not in wp and rsc == rsp and ric == rip
        print(f"  [1.3] Active Poison-Canary `{cname:33s}`: {len(wc)}/{len(wc)} tokens 100.000% bit-identical (ZERO leakage)")

    # [1.4] Cross-Process PYTHONHASHSEED=1 vs 2 Determinism
    hashes = []
    for phs in ("1", "2"):
        cmd_code = (
            "import hashlib, analyze_v7_2_folio_frame_drift_and_closure as v72, analyze_v8_3a_nl_controls as v83a, audit_v8_3a_carbon_review as a83; "
            "from voynich_parser_v6 import verify_backward_compatibility; "
            "folios, _, loci, _ = verify_backward_compatibility('ZL3b-n.txt'); v72.annotate_before_and_after_fig(loci); "
            "body = [l for l in loci if l['subtype']=='P_body']; "
            "clean_l, _, _, folds, _, _ = a83.build_clean_nl_corpus('data/external/naibbe/nathist_book16.txt', body, 'L'); "
            "_, trf, tef = folds[0]; "
            "tr = [l for l in clean_l if l['folio'] in set(trf)]; te = [l for l in clean_l if l['folio'] in set(tef[:6])]; "
            "g, _, _, _ = a83.fit_and_gen_v83a_audit(tr, te, folios, {'kind':'capped_v4','budget_all_incl':4493,'decomp_fn':v83a.decomp_latin_native}, 1442, False, False); "
            "print(hashlib.sha256(' '.join(w for l in g for w in l['words']).encode()).hexdigest()[:16])"
        )
        r_sub = subprocess.run([sys.executable, "-c", cmd_code], env={**os.environ, "PYTHONHASHSEED": phs}, capture_output=True, text=True, check=True)
        hashes.append(r_sub.stdout.strip())
    assert hashes[0] == hashes[1]
    print(f"  [1.4] PYTHONHASHSEED=1 vs 2 Determinism (`Compact-4k5-Capped <=4,493`): {hashes[0]} == {hashes[1]} (100% IDENTICAL)")

    # [1.5] Exact Proof of Bug 3A-1 & Bug 3A-2
    print("\n  [1.5] Bug 3A-1 & Bug 3A-2 Exact Fold-0 Parameter Audit (`ALL_INCLUSIVE` +25 & `ACTIVE` w/ `use_waves`):")
    s2_lines = [ln for ln in body_lines if ln["hand"] == "2" and ln["lang"] == "B"]
    s1_lines = [ln for ln in body_lines if ln["hand"] == "1" and ln["lang"] == "A"]
    p_v_s2 = count_active_and_all_incl_params(v82.build_c12v4_params(s2_lines, mode="compact_4k5", fix_p1_bal=False), use_waves=True)
    p_v_s1 = count_active_and_all_incl_params(v82.build_c12v4_params(s1_lines, mode="compact_4k5", fix_p1_bal=False), use_waves=True)
    print(f"        Voynich Scribe 2 (ref ceiling, waves=ON)          | strata=1 | ALL_INCL={p_v_s2['ALL_INCLUSIVE']:5d} | ACTIVE={p_v_s2['ACTIVE']:5d}")
    print(f"        Voynich Scribe 1 (Currier-A,   waves=ON)          | strata=1 | ALL_INCL={p_v_s1['ALL_INCLUSIVE']:5d} | ACTIVE={p_v_s1['ACTIVE']:5d}")

    def _audit_fold0_nl_params(label: str, lines_nl: list[dict], folds_nl, dfn, capped_budget: int | None = None):
        _, trf0, _ = folds_nl[0]
        trl = [ln for ln in lines_nl if ln["folio"] in set(trf0)]
        by_pri = defaultdict(list)
        for ln in trl:
            by_pri[v63._cond_key(ln, "HLI")].append(ln)
        act_keys = sorted(k for k, ls in by_pri.items() if len(ls) >= 40)
        tot_ai, tot_act = 0, 0
        for k in act_keys:
            if capped_budget is not None:
                sg_k = build_c12v4_budget_exact_params(by_pri[k], budget_all_incl=capped_budget, decomp_fn=dfn)
            else:
                sg_k = v82.build_c12v4_params(by_pri[k], mode="compact_4k5", fix_p1_bal=False, decomp_fn=dfn)
            cp = count_active_and_all_incl_params(sg_k, use_waves=False)
            tot_ai += cp["ALL_INCLUSIVE"]
            tot_act += cp["ACTIVE"]
        print(f"        {label:49s} | strata={len(act_keys)} | ALL_INCL={tot_ai:5d} | ACTIVE={tot_act:5d}", flush=True)
        return len(act_keys), tot_ai

    n_st_dd, p_dd = _audit_fold0_nl_params("v8.3a Dirty-HLI Dante (204f, It-decomp OVERRUN!)", dante_dirty[0], dante_dirty[3], aud81.decomp_italian_native)
    _, p_dc = _audit_fold0_nl_params("Clean 1-Author Dante (204f, It-decomp uncapped)", dante_clean[0], dante_clean[3], aud81.decomp_italian_native)
    _, p_db = _audit_fold0_nl_params("Clean 1-Author Dante (`Compact-4k5-Capped` <=4493)", dante_clean[0], dante_clean[3], aud81.decomp_italian_native, 4493)
    _, p_pd = _audit_fold0_nl_params("v8.3a Dirty-HLI Pliny (107f, Lat-decomp OVERRUN!)", pliny_dirty[0], pliny_dirty[3], v83a.decomp_latin_native)
    _, p_pc = _audit_fold0_nl_params("Clean 1-Author Pliny (107f, Lat-decomp uncapped)", pliny_clean[0], pliny_clean[3], v83a.decomp_latin_native)
    _, p_pb = _audit_fold0_nl_params("Clean 1-Author Pliny (`Compact-4k5-Capped` <=4493)", pliny_clean[0], pliny_clean[3], v83a.decomp_latin_native, 4493)
    assert n_st_dd == 8 and p_dd > 14000 and p_db <= 4493 and p_pb <= 4493

    # =========================================================================
    # PARALLEL EXECUTION BATCH (~15.8 JOB-EQUIVALENTS, ~320s ON 2 WORKERS)
    # =========================================================================
    cfg_4k5_voy = v83a.cfg_compact_4k5()
    cfg_cap_voy_id = dict(kind="capped_v4", budget_all_incl=9008)  # exact unpruned ceiling across all strata incl. Hand-4 ('all',) fallback
    cfg_cap_voy_3k5 = dict(kind="capped_v4", budget_all_incl=3500)

    cfg_it_4k5 = v83a.cfg_compact_4k5(aud81.decomp_italian_native)
    cfg_it_cap = dict(kind="capped_v4", budget_all_incl=4493, decomp_fn=aud81.decomp_italian_native)

    cfg_la_4k5 = v83a.cfg_compact_4k5(v83a.decomp_latin_native)
    cfg_la_cap = dict(kind="capped_v4", budget_all_incl=4493, decomp_fn=v83a.decomp_latin_native)
    cfg_la_2k3 = v83a.cfg_true_2k3(v83a.decomp_latin_native)

    sources = {
        "voy204": (body_lines, quire_folds, r_map, fol_order_idx),
        "voy107": (voy_107_lines, vfolds107, rm_v107, vfidx107),
        "da_dirty": (dante_dirty[0], dante_dirty[3], dante_dirty[1], dante_dirty[2]),
        "da_clean": (dante_clean[0], dante_clean[3], dante_clean[1], dante_clean[2]),
        "da_107": (dante_107[0], dante_107[3], dante_107[1], dante_107[2]),
        "pl_dirty": (pliny_dirty[0], pliny_dirty[3], pliny_dirty[1], pliny_dirty[2]),
        "pl_clean": (pliny_clean[0], pliny_clean[3], pliny_clean[1], pliny_clean[2]),
    }

    s0 = THREE_SEEDS_GKF[0]
    jobs = [
        ("da_dirty_4k5_s0", "da_dirty", cfg_it_4k5, s0, False, False, 2),
    ]
    for si, st in enumerate(THREE_SEEDS_GKF):
        jobs.append((f"da_clean_4k5_s{si}", "da_clean", cfg_it_4k5, st, False, False, 2))
        jobs.append((f"da_clean_cap_s{si}", "da_clean", cfg_it_cap, st, False, False, 2))

    jobs.extend([
        ("pl_dirty_lat_4k5_s0", "pl_dirty", cfg_la_4k5, s0, False, False, 2),
        ("pl_clean_it_4k5_s0", "pl_clean", cfg_it_4k5, s0, False, False, 2),
        ("da_107_it_4k5_s0", "da_107", cfg_it_4k5, s0, False, False, 2),
        ("voy_107_4k5_k2_s0", "voy107", cfg_4k5_voy, s0, True, True, 2),
        ("voy_107_4k5_k5_s0", "voy107", cfg_4k5_voy, s0, True, True, 5),
        ("voy_204_4k5_k2_s0", "voy204", cfg_4k5_voy, s0, True, True, 2),
        ("pl_clean_lat_cap_k5_s0", "pl_clean", cfg_la_cap, s0, False, False, 5),
        ("pl_clean_lat_2k3_k5_s0", "pl_clean", cfg_la_2k3, s0, False, False, 5),
        ("pl_clean_lat_2k3_s0", "pl_clean", cfg_la_2k3, s0, False, False, 2),
    ])
    for si, st in enumerate(THREE_SEEDS_GKF):
        jobs.append((f"pl_clean_lat_4k5_s{si}", "pl_clean", cfg_la_4k5, st, False, False, 2))
        jobs.append((f"pl_clean_lat_cap_s{si}", "pl_clean", cfg_la_cap, st, False, False, 2))

    # Audit 5: outer-only (`inner_k=0`) suffices for 31,893/31,893 OOF token bit-identity check (`voy_204_cap_id_s0`),
    # plus full `inner_k=2` evaluation for mid-frontier `Compact-lambda @ <=3,500`!
    jobs.extend([
        ("voy_204_cap_id_s0", "voy204", cfg_cap_voy_id, s0, True, True, 0),
        ("voy_204_cap_3k5_s0", "voy204", cfg_cap_voy_3k5, s0, True, True, 2),
    ])

    fold_tasks, fold_idx = [], []
    for ji, (tag, skey, cfg, (bt, bi, ir), uw, ag, ik) in enumerate(jobs):
        ls, fds, _, _ = sources[skey]
        for sp_i, tr_f, te_f in fds:
            fold_tasks.append((sp_i, tr_f, te_f, ls, folios, cfg, bt, bi, ir, uw, ag, 40, ik))
            fold_idx.append(ji)

    res = {}
    oof_store = {}
    max_ai_store = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        fold_out = list(pool.map(_worker_v83a_fold, fold_tasks, chunksize=1))
        assert time.time() - t0 < TIME_LIMIT_S, "Time guard exceeded after fold generation"

        eval_jobs, eval_in = [], []
        for ji, (tag, skey, cfg, st, uw, ag, ik) in enumerate(jobs):
            fres_raw = [fo for fo, j in zip(fold_out, fold_idx) if j == ji]
            max_ai_store[tag] = max(fo[6] for fo in fres_raw)
            fres = [fo[:6] for fo in fres_raw]
            _, _, rm, fidx = sources[skey]
            if ik == 0:
                oof_only = []
                for fo in fres:
                    s_te_map = group_lines_by_folio(fo[3])
                    for f in sorted(fo[1], key=lambda x: fidx[x]):
                        oof_only.extend(s_te_map[f])
                oof_store[tag] = oof_only
            else:
                sp_s, oof_s = v82._pack_splits(fres, rm, fidx)
                oof_store[tag] = oof_s
                eval_jobs.append(tag)
                eval_in.append((sp_s, oof_s))

        eval_out = list(pool.map(eval_splits_single_pass, eval_in, chunksize=1))
        for tag, m in zip(eval_jobs, eval_out):
            res[tag] = m

    # =========================================================================
    # [AUDIT 2] DANTE ITALIAN DECONFOUNDING: FALSE "GRAY (88.4%)" -> PASS (97%+)
    # =========================================================================
    print("\n" + "=" * 118)
    print("[AUDIT 2] DECONFOUNDING `Bug 3A-1` & `Bug 3A-2` ON DANTE ITALIAN (204f, 31,893 TOK, 3-SEED `GKF(5)`)")
    print("=" * 118)
    m_dd0 = res["da_dirty_4k5_s0"]
    m_dc0 = res["da_clean_4k5_s0"]
    print(f"  [2.1] Fold-by-Fold Anatomy of `v8.3a` Seed-0 Dante (`88.5%` = Fold-0 Fake-HLI Collapse):")
    print(f"        v8.3a Dirty-HLI (8 strata, {p_dd}p) : fold acc@0.5 = {[round(x, 1) for x in m_dd0['fold_accs']]} | Fold0 meanP(syn)={m_dd0['fold_pss'][0]:.3f} | comb={m_dd0['comb']:.1f}% (TPR={m_dd0['tpr']:.1f}%, TNR={m_dd0['tnr']:.1f}%, paired={m_dd0['paired_comb']:.1f}%, AUC={m_dd0['auc']:.3f})")
    print(f"        Clean 1-Author  (1 stratum, {p_dc}p): fold acc@0.5 = {[round(x, 1) for x in m_dc0['fold_accs']]} | Fold0 meanP(syn)={m_dc0['fold_pss'][0]:.3f} | comb={m_dc0['comb']:.1f}% (TPR={m_dc0['tpr']:.1f}%, TNR={m_dc0['tnr']:.1f}%, paired={m_dc0['paired_comb']:.1f}%, AUC={m_dc0['auc']:.3f})")

    for pre, lbl, p_str in [
        ("da_clean_4k5", "Clean 1-Author Dante vs `Compact-4k5` (uncapped)", f"{p_dc}p"),
        ("da_clean_cap", "Clean 1-Author Dante vs `Compact-4k5-Capped`", "<=4,493p"),
    ]:
        mm = [res[f"{pre}_s{si}"] for si in range(3)]
        mu, sd = float(np.mean([x["comb"] for x in mm])), float(np.std([x["comb"] for x in mm]))
        pmu = float(np.mean([x["paired_comb"] for x in mm]))
        amu = float(np.mean([x["auc"] for x in mm]))
        wmu = float(np.mean([x["word"] for x in mm]))
        bmu = float(np.mean([x["bi"] for x in mm]))
        cmu = float(np.mean([x["char3"] for x in mm]))
        print(f"  [2.2] 3-Seed GKF(5) {lbl:50s} ({p_str:>8s}): word={wmu:4.1f}% | bi={bmu:4.1f}% | char3={cmu:4.1f}% | comb={mu:4.1f}±{sd:3.1f}% | paired={pmu:5.1f}% | AUC={amu:.3f} -> PASS (>=90%)")
        assert mu >= 95.0

    # =========================================================================
    # [AUDIT 3] SOLVING THE PLINY `comb=73.8%` vs `AUC=0.977` PARADOX (`Bug 3A-3`)
    # =========================================================================
    print("\n" + "=" * 118)
    print("[AUDIT 3] SOLVING THE PLINY `acc@0.5 = 73.8%` vs `AUC = 0.977` PARADOX (`Bug 3A-3`: 8,994-TOK THRESHOLD SHIFT)")
    print("=" * 118)
    m_pd0 = res["pl_dirty_lat_4k5_s0"]
    m_pc0 = res["pl_clean_lat_4k5_s0"]
    print(f"  [3.1] Threshold-Shift Anatomy on Seed-0 Pliny (`Latin-native`, 107f / 8,994 tok, `inner_K=2` 40% vs 80% train):")
    print(f"        v8.3a Dirty-HLI Pliny (Lat, {p_pd}p): acc@0.5={m_pd0['comb']:4.1f}% (TPR={m_pd0['tpr']:5.1f}%, TNR={m_pd0['tnr']:4.1f}%, meanP real/syn={m_pd0['mean_p_real']:.3f}/{m_pd0['mean_p_syn']:.3f}) | paired={m_pd0['paired_comb']:5.1f}% | AUC={m_pd0['auc']:.3f}")
    print(f"        Clean 1-Author  Pliny (Lat, {p_pc}p): acc@0.5={m_pc0['comb']:4.1f}% (TPR={m_pc0['tpr']:5.1f}%, TNR={m_pc0['tnr']:4.1f}%, meanP real/syn={m_pc0['mean_p_real']:.3f}/{m_pc0['mean_p_syn']:.3f}) | paired={m_pc0['paired_comb']:5.1f}% | AUC={m_pc0['auc']:.3f}")

    print("\n  [3.2] Controlled Length-Truncation Proof (`204f / 31,893 tok` -> `107f / 8,994 tok`, Seed 0 `inner_K=2`):")
    for tag_c, desc in [
        ("voy_204_4k5_k2_s0",   "REAL Voynich   204f (31,893 tok, Compact-4k5)"),
        ("voy_107_4k5_k2_s0",   "REAL Voynich   107f ( 8,994 tok, Compact-4k5)"),
        ("da_clean_4k5_s0",     "Clean Dante    204f (31,893 tok, It-native)  "),
        ("da_107_it_4k5_s0",    "Clean Dante    107f ( 8,994 tok, It-native!) "),
        ("pl_clean_lat_4k5_s0", "Clean Pliny    107f ( 8,994 tok, Lat-native) "),
        ("pl_clean_it_4k5_s0",  "Clean Pliny    107f ( 8,994 tok, It-mismatch)"),
    ]:
        mc = res[tag_c]
        print(f"        {desc} | acc@0.5={mc['comb']:5.1f}% | paired={mc['paired_comb']:5.1f}% | AUC={mc['auc']:.3f} | word acc/pair={mc['word']:4.1f}/{mc['paired_word']:5.1f}% | c3 acc/pair={mc['char3']:4.1f}/{mc['paired_char3']:5.1f}%")

    print("\n  [3.3] 3-Seed Clean Single-Author `Pliny Latin (Latin-native)` (`inner_K=2` + Symmetric `inner_K=5` Seed-0 Calibration):")
    for pre, k5_tag, lbl, p_str in [
        ("pl_clean_lat_4k5", None,                    "Clean Pliny (Lat) vs `Compact-4k5` (uncapped)", f"{p_pc}p"),
        ("pl_clean_lat_cap", "pl_clean_lat_cap_k5_s0", "Clean Pliny (Lat) vs `Compact-4k5-Capped`", "<=4,493p"),
    ]:
        mm = [res[f"{pre}_s{si}"] for si in range(3)]
        k5_s = f"|| inner_K=5 s0: acc@0.5={res[k5_tag]['comb']:4.1f}% (AUC={res[k5_tag]['auc']:.3f})" if k5_tag else ""
        print(
            f"        {lbl:45s} ({p_str:>8s}) | 3-seed inner_K=2: acc@0.5={np.mean([x['comb'] for x in mm]):4.1f}±{np.std([x['comb'] for x in mm]):3.1f}% "
            f"| paired={np.mean([x['paired_comb'] for x in mm]):5.1f}±{np.std([x['paired_comb'] for x in mm]):3.1f}% "
            f"| AUC={np.mean([x['auc'] for x in mm]):.3f} {k5_s}"
        )
    m2k3_s0 = res["pl_clean_lat_2k3_s0"]
    m2k3_k5 = res["pl_clean_lat_2k3_k5_s0"]
    mv107_k5 = res["voy_107_4k5_k5_s0"]
    print(f"        Clean Pliny (Lat) vs `C12v4r-True2k3`         (<=2,500p) | Seed-0 inner_K=2: acc@0.5={m2k3_s0['comb']:4.1f}% | paired={m2k3_s0['paired_comb']:5.1f}% | AUC={m2k3_s0['auc']:.3f} || inner_K=5 s0: acc@0.5={m2k3_k5['comb']:4.1f}% (AUC={m2k3_k5['auc']:.3f})")
    print(f"        Symmetric Voynich Matched-107f Control        (Seed 0)   | inner_K=2: acc@0.5={res['voy_107_4k5_k2_s0']['comb']:4.1f}% (AUC={res['voy_107_4k5_k2_s0']['auc']:.3f}) || inner_K=5: acc@0.5={mv107_k5['comb']:4.1f}% (AUC={mv107_k5['auc']:.3f}, Delta_NL={res['pl_clean_lat_cap_k5_s0']['comb'] - mv107_k5['comb']:+.1f}pp)")

    # =========================================================================
    # [AUDIT 4] MORPHOLOGICAL DECOMPOSITION & OPEN-CLASS ROOT AUDIT
    # =========================================================================
    print("\n" + "=" * 118)
    print("[AUDIT 4] MORPHOLOGICAL DECOMPOSITION & CORE-BREVITY AUDIT (`VOYNICH` vs `DANTE IT` vs `PLINY IT/LAT`)")
    print("=" * 118)
    for cname, ws_src, dfn in [
        ("REAL Voynich (204f, 31,893t, Voynich decomp)", [w for l in body_lines for w in l["words"]], v80.decompose_chain),
        ("Dante Italian (204f, 31,893t, Italian-native)", [w for l in dante_clean[0] for w in l["words"]], aud81.decomp_italian_native),
        ("Pliny Latin (107f, 8,994t, Italian-mismatch)", [w for l in pliny_clean[0] for w in l["words"]], aud81.decomp_italian_native),
        ("Pliny Latin (107f, 8,994t, Latin-native)    ", [w for l in pliny_clean[0] for w in l["words"]], v83a.decomp_latin_native),
    ]:
        wc_c = Counter(ws_src)
        hpx_c = 100.0 * sum(1 for c in wc_c.values() if c == 1) / len(wc_c)
        pc, mc, sc, cc = Counter(), Counter(), Counter(), Counter()
        for w, c in wc_c.items():
            p, ms, s = dfn(w)
            pc[p] += c
            sc[s] += c
            for a in ms:
                mc[a] += c
            if len(ms) >= 2:
                cc[ms] += c
        aP = {k for k, _ in pc.most_common(7)} | {""}
        aM = {k for k, _ in mc.most_common(32)}
        aS = {k for k, _ in sc.most_common(36)} | {""}
        top80 = {k for k, _ in cc.most_common(80)}
        cov75 = 100.0 * sum(1 for w in ws_src for p, ms, s in [dfn(w)] if p in aP and s in aS and all(a in aM for a in ms)) / len(ws_src)
        mlen = float(np.mean([len(dfn(w)[1]) for w in ws_src]))
        le2 = 100.0 * sum(1 for w in ws_src if len(dfn(w)[1]) <= 2) / len(ws_src)
        t80 = 100.0 * sum(1 for w in ws_src for _, ms, _ in [dfn(w)] if len(ms) <= 1 or ms in top80) / len(ws_src)
        print(f"  [4.1] {cname} | types={len(wc_c):4d} (hpx={hpx_c:4.1f}%) | B=75 cov={cov75:5.2f}% | mean|M*|={mlen:4.2f} | |M*|<=2={le2:5.1f}% | <=1atom+Top80Tmpl={t80:5.1f}%")

    # =========================================================================
    # [AUDIT 5] PRE-FLIGHT VALIDATION OF `Compact-lambda` PRUNER FOR BLOCK B
    # =========================================================================
    print("\n" + "=" * 118)
    print("[AUDIT 5] PRE-FLIGHT VALIDATION OF `Compact-lambda` LLR PRUNER FOR PHASE v8.3 BLOCK B (SEED 0 `GKF(5)`)")
    print("=" * 118)
    w_orig = [w for ln in oof_store["voy_204_4k5_k2_s0"] for w in ln["words"]]
    w_id = [w for ln in oof_store["voy_204_cap_id_s0"] for w in ln["words"]]
    assert w_orig == w_id, "Compact-lambda failed bit-identity at unpruned ceiling!"
    m_v0 = res["voy_204_4k5_k2_s0"]
    m_v35 = res["voy_204_cap_3k5_s0"]
    bif_35 = v80.eval_strict7_bifolio_z(oof_store["voy_204_cap_3k5_s0"], folios, folio_order, n_perms=2000, seed=SEED)
    print(f"  [5.1] Ceiling Bit-Identity (`budget=9,008` incl. Hand-4 `all` fallback vs unpruned `Clean Compact-4k5`): {len(w_id)}/{len(w_orig)} OOF tokens 100.000% IDENTICAL | Seed-0 comb={m_v0['comb']:.1f}% (AUC={m_v0['auc']:.3f})")
    print(f"  [5.2] Mid-Frontier Sanity (`Compact-lambda @ <=3,500` all-incl on BOTH S1 & S2, max fold stratum={max_ai_store['voy_204_cap_3k5_s0']}p):")
    print(f"        Voynich 204f Seed 0: word={m_v35['word']:.1f}% | bi={m_v35['bi']:.1f}% | char3={m_v35['char3']:.1f}% | (p,s)={m_v35['ps']:.1f}% | comb={m_v35['comb']:.1f}% (AUC={m_v35['auc']:.3f}) | BifZ={bif_35[3]:+.2f} (p={bif_35[4]:.4f})")
    assert max_ai_store["voy_204_cap_3k5_s0"] <= 3500
    assert max_ai_store["da_clean_cap_s0"] <= 4493 and max_ai_store["pl_clean_lat_cap_s0"] <= 4493

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256, f"ZL3b-n.txt post-hash mismatch: {sha_post}"
    print(f"\n[DONE] ZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED) | Total Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
