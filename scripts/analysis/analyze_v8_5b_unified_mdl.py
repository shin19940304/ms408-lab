#!/usr/bin/env python3
"""
Phase v8.5 Block B: Complete Generation-Compression Unification (`sample == score`)
and Unified Two-Part MDL (`bits/token`) Showdown vs `Char 3-gram` (`12.942 b/t`).

Evaluates the IDENTICAL single model `Compact-DM-Smooth` (interpolated hierarchical backoff `lam`
+ word-level Polya Urn `alpha_w` + optional train-only latent folio topic mixture `K`) simultaneously
on Quire-Disjoint GKF(5) discriminator realism AND exact Two-Part MDL (bits/token).

Pre-registered plan: `docs/planning/v8_5_experiment_plan.md` (Block B).
Determinism: SEED = 42, PYTHONHASHSEED = 42, single-thread BLAS, 2 CPUs (< 600s).
ZL3b-n.txt is strictly read-only (pre/post SHA-256 asserted).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import sklearn
from sklearn.model_selection import GroupKFold, KFold

from analyze_v5_6_leakfree_c8_and_audit import group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_3a_nl_controls as v83a
import analyze_v8_3b_frontier as b83
import analyze_v8_4a_s1_residual as a84
import analyze_v8_4b_mdl_comparison as b84
import analyze_v8_5a_folio_dispersion as a85
import audit_v8_1_carbon_review as aud81
import audit_v8_2_carbon_review as a82
import audit_v8_3a_carbon_review as a83
import compact_dm_smooth as cdm
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
EPS_DEFAULT = 1e-3
THREE_SEEDS_GKF = a82.THREE_SEEDS_GKF


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def eval_unified_mdl_1s(
    lines: list[dict],
    folds: list,
    budget: int,
    cfg: cdm.CompactDMSmoothConfig,
    n_topics: int = 1,
    decomp_fn=None,
) -> dict:
    """Exact 1-Stratum Two-Part MDL (bits/token) with explicit BIC bits for all extra scalars & topics."""
    n_tok_tot = sum(len(ln["words"]) for ln in lines)
    data_bits = 0.0
    zero_cnt = 0
    model_bic_folds = []
    n_extra = cfg.extra_scalar_count()

    for sp_i, tr_f, te_f in folds:
        tr_set, te_set = set(tr_f), set(te_f)
        tr_l = [ln for ln in lines if ln["folio"] in tr_set]
        te_l = [ln for ln in lines if ln["folio"] in te_set]
        esc = b84.CharUnigramCode(tr_l)
        by_f = group_lines_by_folio(te_l)

        stem_all = b83._prepare_pruner_stem(tr_l, decomp_fn=decomp_fn)
        ntok_all = sum(len(x["words"]) for x in tr_l)
        sg = b83._slice_stem_to_budget(stem_all, budget)
        tm = cdm.fit_folio_topics(tr_l, sg, n_topics=n_topics, shrink_k=15.0, seed=SEED) if n_topics > 1 else None
        mb = b84.compute_compact_model_bits(sg, ntok_all)
        n_top_p = tm["n_free_params"] if tm is not None else 0
        extra_bits = 0.5 * (n_extra + n_top_p) * math.log2(max(2, ntok_all))
        model_bic_folds.append(mb["l_total_bic"] + extra_bits)
        for f, fls in by_f.items():
            fb, zc = cdm.score_folio_mixture_bits(sg, fls, cfg, tm, esc, eps=EPS_DEFAULT)
            data_bits += fb
            zero_cnt += zc

    d_bpt = data_bits / n_tok_tot
    m_bpt = float(np.mean(model_bic_folds)) / n_tok_tot
    return {
        "data_bpt": d_bpt,
        "model_bpt": m_bpt,
        "total_bpt": d_bpt + m_bpt,
        "zero_pct": 100.0 * zero_cnt / n_tok_tot,
    }


def _worker_mdl_and_gen_fold(task):
    """
    Computes BOTH exact MDL (1-stratum & multi-stratum) and exact OOF generation
    for a list of `(job_key, budget, n_topics, cfg, do_gen)` specs on a single GKF(5) fold.
    """
    sp_i, tr_f, te_f, body_lines, folios, job_specs, seed0 = task
    tr_set, te_set = set(tr_f), set(te_f)
    tr_l = [ln for ln in body_lines if ln["folio"] in tr_set]
    te_l = [ln for ln in body_lines if ln["folio"] in te_set]
    esc = b84.CharUnigramCode(tr_l)
    by_f = group_lines_by_folio(te_l)

    ens_out, stems_out = b83._build_stem_lookup(tr_l, decomp_fn=None)
    by_pri, by_hl, by_l = defaultdict(list), defaultdict(list), defaultdict(list)
    tr_by_sk = defaultdict(list)
    for ln in tr_l:
        by_pri[v63._cond_key(ln, "HLI")].append(ln)
        by_hl[(ln["hand"], ln["lang"])].append(ln)
        if ln["lang"]:
            by_l[ln["lang"]].append(ln)
        tr_by_sk[ens_out(ln)].append(ln)
    def _nt(sk):
        if sk[0] == "pri": return sum(len(x["words"]) for x in by_pri[sk[1]])
        if sk[0] == "hl": return sum(len(x["words"]) for x in by_hl[sk[1]])
        if sk[0] == "l": return sum(len(x["words"]) for x in by_l[sk[1]])
        return sum(len(x["words"]) for x in tr_l)
    fol_sk = {f: ens_out(fls[0]) for f, fls in by_f.items()}
    active_sks = sorted(set(fol_sk.values()), key=repr)

    stem_1s = b83._prepare_pruner_stem(tr_l, decomp_fn=None)
    ntok_all = sum(len(x["words"]) for x in tr_l)

    b_te, b_in, in_rs = seed0
    ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
    inner_sp = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
        ens_i, st_i = b83._build_stem_lookup(itr_l, decomp_fn=None)
        inner_sp.append((isp_i, itr_l, ival_l, ens_i, st_i))

    sg_1s_cache, mb_1s_cache, tm_1s_cache = {}, {}, {}
    sg_ms_cache, mb_ms_cache, tm_ms_cache = {}, {}, {}
    for bud in sorted({spec[1] for spec in job_specs}):
        sg1 = b83._slice_stem_to_budget(stem_1s, bud)
        sg_1s_cache[bud] = sg1
        mb_1s_cache[bud] = b84.compute_compact_model_bits(sg1, ntok_all)["l_total_bic"]
        sgm, tot_mb = {}, 0.0
        for sk in active_sks:
            s_cur = b83._slice_stem_to_budget(stems_out[sk], bud)
            sgm[sk] = s_cur
            tot_mb += b84.compute_compact_model_bits(s_cur, _nt(sk))["l_total_bic"]
        sg_ms_cache[bud] = sgm
        mb_ms_cache[bud] = tot_mb

    for bud, nt_k in sorted({(spec[1], spec[2]) for spec in job_specs}):
        if nt_k > 1:
            tm_1s_cache[(bud, nt_k)] = cdm.fit_folio_topics(tr_l, sg_1s_cache[bud], n_topics=nt_k, shrink_k=15.0, seed=SEED)
            tm_ms_cache[(bud, nt_k)] = {
                sk: cdm.fit_folio_topics(tr_by_sk[sk] if len(tr_by_sk[sk]) >= 40 else tr_l, sg_ms_cache[bud][sk], n_topics=nt_k, shrink_k=15.0, seed=SEED)
                for sk in active_sks
            }
        else:
            tm_1s_cache[(bud, nt_k)] = None
            tm_ms_cache[(bud, nt_k)] = {sk: None for sk in active_sks}

    out = {}
    for jkey, bud, n_top, cfg, do_gen, do_ms in job_specs:
        n_extra = cfg.extra_scalar_count()
        # 1-stratum MDL (always computed)
        sg1 = sg_1s_cache[bud]
        tm1 = tm_1s_cache[(bud, n_top)]
        d1, z1 = 0.0, 0
        for f, fls in by_f.items():
            fb, zc = cdm.score_folio_mixture_bits(sg1, fls, cfg, tm1, esc, eps=EPS_DEFAULT)
            d1 += fb
            z1 += zc
        n_tp1 = tm1["n_free_params"] if tm1 is not None else 0
        m1 = mb_1s_cache[bud] + 0.5 * (n_extra + n_tp1) * math.log2(max(2, ntok_all))

        # Multi-stratum MDL (computed on anchor points)
        dm, mm, zm = -1.0, 0.0, 0
        if do_ms:
            sgm = sg_ms_cache[bud]
            tmm = tm_ms_cache[(bud, n_top)]
            dm, zm = 0.0, 0
            for f, fls in by_f.items():
                sk = fol_sk[f]
                fb, zc = cdm.score_folio_mixture_bits(sgm[sk], fls, cfg, tmm[sk], esc, eps=EPS_DEFAULT)
                dm += fb
                zm += zc
            mm = mb_ms_cache[bud] + sum(
                0.5 * (n_extra + (tmm[sk]["n_free_params"] if tmm[sk] is not None else 0)) * math.log2(max(2, _nt(sk)))
                for sk in active_sks
            )

        gen_pack = None
        if do_gen:
            s_te = a85._gen_corpus_from_stems(tr_l, ens_out, stems_out, bud, 0.0, 0.0, te_l, folios, b_te + sp_i * 29, cfg, n_topics=n_top)
            s_tr = []
            for isp_i, itr_l, ival_l, ens_i, st_i in inner_sp:
                s_tr.extend(a85._gen_corpus_from_stems(itr_l, ens_i, st_i, bud, 0.0, 0.0, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, cfg, n_topics=n_top))
            gen_pack = (tr_f, te_f, s_tr, s_te)

        out[jkey] = (d1, m1, z1, dm, mm, zm, gen_pack)
    return sp_i, out


def main() -> None:
    t0 = time.time()
    print("=" * 108)
    print("Phase v8.5 Block B: Unified Generation-Compression (`sample == score`) & MDL `< 12.94 b/t` Showdown")
    print("=" * 108)
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | SciPy {scipy.__version__} | scikit-learn {sklearn.__version__}")
    print(f"SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED')} | BLAS threads = {os.environ.get('OMP_NUM_THREADS')}")

    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256
    print(f"ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")

    folios, folio_order, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    r_map = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map.keys())
    q_groups = [r_map[f][0]["quire"] or "UNK" for f in b_fols]
    s1_fols = {f for f in b_fols if r_map[f][0]["hand"] == "1"}
    gkf_folds_idx = [(sp_i, [b_fols[i] for i in tri], [b_fols[i] for i in tei]) for sp_i, (tri, tei) in enumerate(GroupKFold(n_splits=5).split(b_fols, groups=q_groups))]
    n_tok_v = sum(len(ln["words"]) for ln in body_lines)

    # -------------------------------------------------------------------------
    # [B.0] ACTIVE POISON-CANARY ZERO-LEAKAGE CHECK ON MDL MODEL BITS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 108)
    print("[B.0] ACTIVE POISON-CANARY ZERO-LEAKAGE CHECK (MDL MODEL BITS + TOPIC MODEL)")
    print("=" * 108)
    _, tr_f0, te_f0 = gkf_folds_idx[0]
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr_f0)]
    poison_body = []
    for ln in body_lines:
        if ln["folio"] in set(te_f0):
            d = dict(ln)
            d["words"] = ["qokedy" if (i % 2 == 0) else "daiin" for i in range(len(ln["words"]))]
            poison_body.append(d)
        else:
            poison_body.append(ln)
    st_clean = b83._prepare_pruner_stem(tr_l0, decomp_fn=None)
    st_poison = b83._prepare_pruner_stem([ln for ln in poison_body if ln["folio"] in set(tr_f0)], decomp_fn=None)
    sg_c0 = b83._slice_stem_to_budget(st_clean, 2186)
    sg_p0 = b83._slice_stem_to_budget(st_poison, 2186)
    mb_clean = b84.compute_compact_model_bits(sg_c0, sum(len(x["words"]) for x in tr_l0))["l_total_bic"]
    mb_poison = b84.compute_compact_model_bits(sg_p0, sum(len(x["words"]) for x in tr_l0))["l_total_bic"]
    tm_c0 = cdm.fit_folio_topics(tr_l0, sg_c0, n_topics=6, shrink_k=15.0, seed=SEED)
    tm_p0 = cdm.fit_folio_topics([ln for ln in poison_body if ln["folio"] in set(tr_f0)], sg_p0, n_topics=6, shrink_k=15.0, seed=SEED)
    assert abs(mb_clean - mb_poison) == 0.0 and tm_c0["pis"] == tm_p0["pis"]
    print(f"  Fold-0 1-Stratum L_model (Clean vs Poison): {mb_clean:.6f} vs {mb_poison:.6f} bits (diff = 0.000000, topics 100.000% identical)")

    # -------------------------------------------------------------------------
    # [B.1] REFERENCE BASELINES ON VOYNICH-204f (Char 3-gram & Word Unigram)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 108)
    print("[B.1] REFERENCE BASELINES (VOYNICH-204f, QUIRE-DISJOINT GKF(5))")
    print("=" * 108)
    v_base = b84.eval_baselines_gkf(body_lines, gkf_folds_idx, "Voynich-204f")
    u_d, u_m = v_base["unigram"]["data_bpt"][EPS_DEFAULT], v_base["unigram"]["model_bic_bpt"]
    c3_d, c3_m = v_base["char3"]["data_bpt"][EPS_DEFAULT], v_base["char3"]["model_bic_bpt"]
    c3_ref = c3_d + c3_m
    print(f"  Word Unigram : Data {u_d:.3f} + Model {u_m:.3f} = {u_d + u_m:.3f} b/t")
    print(f"  Char 3-gram  : Data {c3_d:.3f} + Model {c3_m:.3f} = {c3_ref:.3f} b/t  <-- TARGET TO BEAT")

    # -------------------------------------------------------------------------
    # [B.2] TRADE-OFF CURVE: LAMBDA SWEEP + OVERDISPERSION ABLATION (IDENTICAL MODEL)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 108)
    print("[B.2] GENERATION-COMPRESSION TRADE-OFF CURVE (IDENTICAL SINGLE MODEL `sample == score`, @ <= 2,186)")
    print("=" * 108)
    # (job_key, budget, n_topics, cfg, do_gen, do_ms)
    job_specs = [
        # 1. Base-Smooth (no folio dispersion) lam sweep
        ("base_l00",     2186, 1, cdm.CompactDMSmoothConfig(lam=0.00, alpha_w=0.0),   True,  True),
        ("base_l02",     2186, 1, cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=0.0),   True,  False),
        ("base_l05",     2186, 1, cdm.CompactDMSmoothConfig(lam=0.05, alpha_w=0.0),   True,  False),
        ("base_l10",     2186, 1, cdm.CompactDMSmoothConfig(lam=0.10, alpha_w=0.0),   True,  True),
        # 2. Word Polya Urn only
        ("w200_l05",     2186, 1, cdm.CompactDMSmoothConfig(lam=0.05, alpha_w=200.0), False, False),
        ("w200_l10",     2186, 1, cdm.CompactDMSmoothConfig(lam=0.10, alpha_w=200.0), True,  True),
        ("w60_l10",      2186, 1, cdm.CompactDMSmoothConfig(lam=0.10, alpha_w=60.0),  False, False),
        # 3. Unified Latent Folio Topics (K=6) + Word Polya Urn (alpha_w=200) lam sweep
        ("K6_w200_l00",  2186, 6, cdm.CompactDMSmoothConfig(lam=0.00, alpha_w=200.0), True,  False),
        ("K6_w200_l02",  2186, 6, cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0), True,  True),
        ("K6_w200_l05",  2186, 6, cdm.CompactDMSmoothConfig(lam=0.05, alpha_w=200.0), True,  True),
        ("K6_w200_l10",  2186, 6, cdm.CompactDMSmoothConfig(lam=0.10, alpha_w=200.0), True,  False),
        # 4. Budget 4493 comparison
        ("K6_4493_l05",  4493, 6, cdm.CompactDMSmoothConfig(lam=0.05, alpha_w=200.0), False, False),
    ]

    tasks = [(sp_i, tr_f, te_f, body_lines, folios, job_specs, THREE_SEEDS_GKF[0]) for sp_i, tr_f, te_f in gkf_folds_idx]
    fold_res = defaultdict(list)
    with ProcessPoolExecutor(max_workers=2) as ex:
        for sp_i, out_d in ex.map(_worker_mdl_and_gen_fold, tasks):
            for k, v in out_d.items():
                fold_res[k].append((sp_i, v))

    def _agg(jkey):
        items = sorted(fold_res[jkey], key=lambda x: x[0])
        d1 = sum(x[1][0] for x in items) / n_tok_v
        m1 = float(np.mean([x[1][1] for x in items])) / n_tok_v
        z1 = 100.0 * sum(x[1][2] for x in items) / n_tok_v
        has_ms = items[0][1][3] >= 0.0
        dm = sum(x[1][3] for x in items) / n_tok_v if has_ms else -1.0
        mm = float(np.mean([x[1][4] for x in items])) / n_tok_v if has_ms else 0.0
        zm = 100.0 * sum(x[1][5] for x in items) / n_tok_v if has_ms else 0.0
        gen_metrics = None
        if items[0][1][6] is not None:
            sp = []
            for _, tup in items:
                tr_f, te_f, s_tr, s_te = tup[6]
                s_tr_m, s_te_m = group_lines_by_folio(s_tr), group_lines_by_folio(s_te)
                tr_it = [(r_map[f], 1) for f in tr_f] + [(s_tr_m[f], 0) for f in tr_f]
                te_it = [(r_map[f], 1) for f in te_f] + [(s_te_m[f], 0) for f in te_f]
                sp.append((tr_it, te_it))
            ev_cb = a84.eval_detailed_oof(sp, "combined", seed=SEED)
            ev_c3 = a84.eval_detailed_oof(sp, "char3", seed=SEED)
            sub_s1 = a84.filter_splits_by_folios(sp, s1_fols)
            ev_s1c3 = a84.eval_detailed_oof(sub_s1, "char3", seed=SEED)
            gen_metrics = (ev_cb["acc"], ev_c3["acc"], ev_s1c3["acc"], ev_s1c3["auc"])
        return dict(d1=d1, m1=m1, t1=d1 + m1, z1=z1, has_ms=has_ms, dm=dm, mm=mm, tm=dm + mm, zm=zm, gen=gen_metrics)

    print(f"{'Model':<14} | {'1S_Data':>7} {'1S_Mod':>6} {'1S_MDL':>7} {'vs_C3':>7} {'1S_Z%':>5} | {'MS_MDL':>7} {'MS_Z%':>5} | {'ALL_cb':>6} {'ALL_c3':>6} {'S1_c3':>6} {'S1_AUC':>6}")
    print("-" * 118)
    agg_map = {}
    for jkey, bud, n_top, cfg, _, _ in job_specs:
        r = _agg(jkey)
        agg_map[jkey] = r
        delta_c3 = r["t1"] - c3_ref
        ms_str = f"{r['tm']:7.3f} {r['zm']:4.1f}%" if r["has_ms"] else "    -      - "
        if r["gen"] is not None:
            acb, ac3, s13, s1a = r["gen"]
            gstr = f"{acb:5.1f}% {ac3:5.1f}% {s13:5.1f}% {s1a:6.3f}"
        else:
            gstr = "   -      -      -      -"
        print(f"{jkey:<14} | {r['d1']:7.3f} {r['m1']:6.3f} {r['t1']:7.3f} {delta_c3:+7.3f} {r['z1']:4.1f}% | {ms_str} | {gstr}")

    # -------------------------------------------------------------------------
    # [B.3] MATCHED 1-STRATUM NATURAL-LANGUAGE MDL CONTROLS (DANTE & PLINY vs VOYNICH)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 108)
    print("[B.3] MATCHED 1-STRATUM MDL CONTROLS: VOYNICH vs DANTE (204f) & PLINY (107f) @ <= 2,186 (lam=0.05)")
    print("=" * 108)
    dante_lines, _, _, dante_folds, n_df, n_dt = a83.build_clean_nl_corpus(
        "data/external/naibbe/divina_commedia.txt", body_lines, "I"
    )
    pliny_lines, _, _, pliny_folds, n_pf, n_pt = a83.build_clean_nl_corpus(
        "data/external/naibbe/nathist_book16.txt", body_lines, "L"
    )
    s1_lines = [ln for ln in body_lines if ln["hand"] == "1"]
    s2_lines = [ln for ln in body_lines if ln["hand"] == "2"]
    def _make_sub_folds(sub_lines):
        rm = group_lines_by_folio(sub_lines)
        fs = sorted(rm.keys())
        qg = [rm[f][0]["quire"] or "UNK" for f in fs]
        return [(i, [fs[j] for j in tri], [fs[j] for j in tei]) for i, (tri, tei) in enumerate(GroupKFold(n_splits=5).split(fs, groups=qg))]

    s1_folds = _make_sub_folds(s1_lines)
    s2_folds = _make_sub_folds(s2_lines)

    cfg_nl_05 = cdm.CompactDMSmoothConfig(lam=0.05, alpha_w=200.0, apply_voynich_gal=False)
    cfg_v_05  = cdm.CompactDMSmoothConfig(lam=0.05, alpha_w=200.0, apply_voynich_gal=True)

    d_base = b84.eval_baselines_gkf(dante_lines, dante_folds, "Dante-204f")
    p_base = b84.eval_baselines_gkf(pliny_lines, pliny_folds, "Pliny-107f")
    nl_jobs = [
        ("dante", dante_lines, dante_folds, 2186, cfg_nl_05, 6, aud81.decomp_italian_native),
        ("pliny", pliny_lines, pliny_folds, 2186, cfg_nl_05, 6, v83a.decomp_latin_native),
        ("s1",    s1_lines,    s1_folds,    2186, cfg_v_05,  6, None),
        ("s2",    s2_lines,    s2_folds,    2186, cfg_v_05,  6, None),
    ]
    nl_res = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(eval_unified_mdl_1s, ls, fs, bud, c, nt, df): k for k, ls, fs, bud, c, nt, df in nl_jobs}
        for fut, k in futs.items():
            nl_res[k] = fut.result()

    d_dm, p_dm, s1_dm, s2_dm = nl_res["dante"], nl_res["pliny"], nl_res["s1"], nl_res["s2"]
    d_c3_tot = d_base["char3"]["data_bpt"][EPS_DEFAULT] + d_base["char3"]["model_bic_bpt"]
    p_c3_tot = p_base["char3"]["data_bpt"][EPS_DEFAULT] + p_base["char3"]["model_bic_bpt"]
    v_k6 = agg_map["K6_w200_l05"]
    print(f"  [31.9k tok] Voynich-204f K6+w200(l=0.05) : Data {v_k6['d1']:6.3f} + Mod {v_k6['m1']:5.3f} = {v_k6['t1']:6.3f} b/t (Z={v_k6['z1']:.1f}%) | C3={c3_ref:.3f}")
    print(f"  [31.9k tok] Dante-204f   K6+w200(l=0.05) : Data {d_dm['data_bpt']:6.3f} + Mod {d_dm['model_bpt']:5.3f} = {d_dm['total_bpt']:6.3f} b/t (Z={d_dm['zero_pct']:.1f}%) | C3={d_c3_tot:.3f} | V-D={v_k6['t1']-d_dm['total_bpt']:+.3f}")
    print(f"  [~9.7k tok] Voynich-S1   K6+w200(l=0.05) : Data {s1_dm['data_bpt']:6.3f} + Mod {s1_dm['model_bpt']:5.3f} = {s1_dm['total_bpt']:6.3f} b/t (Z={s1_dm['zero_pct']:.1f}%)")
    print(f"  [~9.7k tok] Voynich-S2   K6+w200(l=0.05) : Data {s2_dm['data_bpt']:6.3f} + Mod {s2_dm['model_bpt']:5.3f} = {s2_dm['total_bpt']:6.3f} b/t (Z={s2_dm['zero_pct']:.1f}%)")
    print(f"  [~9.0k tok] Pliny-107f   K6+w200(l=0.05) : Data {p_dm['data_bpt']:6.3f} + Mod {p_dm['model_bpt']:5.3f} = {p_dm['total_bpt']:6.3f} b/t (Z={p_dm['zero_pct']:.1f}%) | C3={p_c3_tot:.3f}")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
