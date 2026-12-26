#!/usr/bin/env python3
"""
Phase v8.8: Workshop Origin Asymmetry (Scribe 1 Early Quires A-C -> Scribes 2-5),
Full-Vocabulary Oracle Ceiling Benchmark, and `fast_bi_w` KL-Pruning Repair (`<= 2,186` Strict Cap).

Pre-registered plan: `docs/planning/v8_8_workshop_origin_and_oracle_plan.md`.
Determinism: SEED = 42, PYTHONHASHSEED = 42, single-thread BLAS, <= 2 CPUs (< 600s; --smoke <= 25s).
ZL3b-n.txt is strictly read-only (pre/post SHA-256 asserted).
"""
from __future__ import annotations

import argparse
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

for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(Path(__file__).resolve().parents[1] / _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold

from analyze_v5_6_leakfree_c8_and_audit import group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_2_compact_additive_and_s1 as v82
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
THREE_SEEDS_GKF = a82.THREE_SEEDS_GKF
EPS_DEFAULT = 1e-3

_ORIG_PREPARE_PRUNER_STEM = b83._prepare_pruner_stem


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# =============================================================================
# 1. `Bug 8.3-bi` REPAIR: MATCHING `bpos` KEY & G^2 KL-GAIN SCORING FOR `fast_bi_w`
# =============================================================================
def prepare_pruner_stem_bikl_fixed(train_lines: list[dict], decomp_fn=None):
    """
    Repairs `Bug 8.3-bi` in `analyze_v8_3b_frontier._prepare_pruner_stem`:
      - In `mode='compact_4k5'`, `base_sg['fast_bi_w']` stores bigrams under key `bp = 'all'`,
        whereas `cnt_bi` previously indexed `('start'|'mid'|'end', prev_w)`, causing
        `cnt_bi[(bp, pw)] == 0` (`sc = 0.00`) for 100% of `fast_bi_w` entries!
      - Scores each `fast_bi_w` entry via per-DoF log-likelihood ratio G^2 against the
        train-only unigram baseline (matching `_kl_row` on all other conditional tables).
    """
    base_sg, cur_ai, old_cands = _ORIG_PREPARE_PRUNER_STEM(train_lines, decomp_fn=decomp_fn)
    mode = base_sg["mode"]
    lex_set = {w for tbl in base_sg["lex_tables"].values() for w in tbl["words"]}
    unig = Counter(w for ln in train_lines for w in ln["words"])
    tot_u = max(1, sum(unig.values()))
    cnt_bi_fixed = Counter()
    for ln in train_lines:
        ws = ln["words"]
        L = len(ws)
        aft_s = ln.get("after_fig_idx", set())
        for j in range(1, L):
            if j in aft_s:
                continue
            prev_w, w = ws[j - 1], ws[j]
            bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
            if prev_w in lex_set and w in lex_set and w != prev_w:
                cnt_bi_fixed[(bpos, prev_w)] += 1

    new_cands = [c for c in old_cands if c[1] != "fast_bi_w"]
    for bp, bm in base_sg["fast_bi_w"].items():
        for pw, tup in bm.items():
            pt, bks, bps = tup[0], tup[1], tup[2]
            dof = 1 + max(0, len(bks) - 1)
            n_obs = cnt_bi_fixed[(bp, pw)]
            g2 = 0.0
            for xw, pr in zip(bks, bps):
                if pr > 1e-12:
                    pb = max(unig[xw] / tot_u, 1e-4)
                    g2 += 2.0 * n_obs * pr * abs(math.log(pr / pb))
            sc = g2 / max(1, dof)
            new_cands.append((sc, "fast_bi_w", f"{bp}:{pw}", bp, pw, dof))
    new_cands.sort(key=lambda x: (x[0], x[1], x[2]))
    return base_sg, cur_ai, new_cands


def build_stem_lookup_custom(train_lines: list[dict], use_bikl_fix: bool, decomp_fn=None):
    fn_prep = prepare_pruner_stem_bikl_fixed if use_bikl_fix else _ORIG_PREPARE_PRUNER_STEM
    by_hli = defaultdict(list)
    by_hl = defaultdict(list)
    for ln in train_lines:
        by_hli[v63._cond_key(ln, "HLI")].append(ln)
        by_hl[v63._cond_key(ln, "HL")].append(ln)
    stems = {}

    def ensure_stem(ln):
        k_hli = ("HLI", v63._cond_key(ln, "HLI"))
        if len(by_hli[k_hli[1]]) >= 40:
            k, ls = k_hli, by_hli[k_hli[1]]
        else:
            k_hl = ("HL", v63._cond_key(ln, "HL"))
            if len(by_hl[k_hl[1]]) >= 40:
                k, ls = k_hl, by_hl[k_hl[1]]
            else:
                k, ls = ("ALL", "ALL"), train_lines
        if k not in stems:
            stems[k] = fn_prep(ls, decomp_fn=decomp_fn)
        return k

    for ln in train_lines:
        ensure_stem(ln)
    return ensure_stem, stems


def gen_compact_corpus_strict_cap(
    tr_lines: list[dict],
    ens_fn,
    stems: dict,
    total_cap: int | None,
    stem_cap_override: int | None,
    te_lines: list[dict],
    folios: dict,
    sd_val: int,
    cfg: cdm.CompactDMSmoothConfig,
    n_topics: int = 6,
) -> tuple[list[dict], int, int]:
    """
    Generates synthetic lines while strictly asserting total parameter cap when `total_cap` is set:
      total_params = stem_all_inclusive + topic_free_params + extra_scalars <= total_cap.
    Returns `(gen_lines, max_total_params_observed, total_bi_keys_across_strata)`.
    """
    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(
        by_f.keys(),
        key=lambda f: (folios[f].get("quire") or "Z", folios[f].get("bifolio") or f, v72._folio_sort_key(f)),
    )
    tr_by_sk = defaultdict(list)
    for ln in tr_lines:
        tr_by_sk[ens_fn(ln)].append(ln)

    sg_cache = {}
    top_cache = {}
    max_tot_p = 0
    bi_cnt_map = {}

    n_extra_scalars = cfg.extra_scalar_count() + (1 if cfg.use_echo_brake else 0)
    gen_by_f = {}
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        sk = ens_fn(fls[0])
        if sk not in sg_cache:
            src_l = tr_by_sk[sk] if len(tr_by_sk[sk]) >= 40 else tr_lines
            # Fit topics first on base stem's decomp_fn (`fit_folio_topics` depends ONLY on `sg['decomp_fn']` and `src_l`!)
            base_sg_ref = stems[sk][0]
            tm_mod = cdm.fit_folio_topics(src_l, base_sg_ref, n_topics=n_topics, shrink_k=15.0, seed=SEED) if n_topics > 1 else None
            n_top_p = tm_mod["n_free_params"] if tm_mod is not None else 0
            if total_cap is not None:
                stem_bud = total_cap - n_top_p - n_extra_scalars
            else:
                assert stem_cap_override is not None
                stem_bud = stem_cap_override
            sg = b83._slice_stem_to_budget(stems[sk], stem_bud)
            stem_ai = a82.count_all_inclusive_params(sg, include_fold_rhos=True)["ALL_INCLUSIVE"]
            tot_p = stem_ai + n_top_p + n_extra_scalars
            if total_cap is not None:
                assert tot_p <= total_cap, f"Parameter cap exceeded: {tot_p} > {total_cap}"
            max_tot_p = max(max_tot_p, tot_p)
            bi_cnt_map[sk] = sum(len(bm) for bm in sg["fast_bi_w"].values())
            sg_cache[sk] = sg
            top_cache[sk] = tm_mod

        sg = sg_cache[sk]
        tm_mod = top_cache[sk]
        tmult = None
        if tm_mod is not None:
            trng = np.random.default_rng(sd_val * 2027 + idx_f * 17)
            zi = int(trng.choice(len(tm_mod["pis"]), p=tm_mod["pis"]))
            tmult = tm_mod["topics"][zi]
        gen_by_f[f] = cdm.sample_folio_unified(
            sg, fls, seed=sd_val * 1009 + idx_f, cfg=cfg, wave_mults=None, topic_mults=tmult
        )

    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return out, max_tot_p, sum(bi_cnt_map.values())


# =============================================================================
# 2. FULL-VOCABULARY EMPIRICAL ORACLES (STRICT TRAIN-ONLY QUIRE-DISJOINT)
# =============================================================================
def gen_oracle_corpus(tr_lines: list[dict], te_lines: list[dict], mode: str, sd_val: int) -> list[dict]:
    """
    Generates synthetic folios using unrestricted full-vocabulary empirical distributions
    learned strictly from `tr_lines` (grouped by HLI -> HL -> ALL fallback):
      - `oracle_unigram`: exact empirical word unigram sampling (all ~6,000+ train types)
      - `oracle_unigram_norep`: empirical word unigram + adjacent duplicate rejection (matching real ~0.9% adj-rep)
      - `oracle_bigram`: line-start empirical unigram + exact empirical word-bigram Markov transitions
    """
    by_hli = defaultdict(list)
    by_hl = defaultdict(list)
    for ln in tr_lines:
        by_hli[v63._cond_key(ln, "HLI")].append(ln)
        by_hl[v63._cond_key(ln, "HL")].append(ln)

    pools = {}

    def _get_pool(ln):
        k_hli = ("HLI", v63._cond_key(ln, "HLI"))
        if len(by_hli[k_hli[1]]) >= 20:
            k, ls = k_hli, by_hli[k_hli[1]]
        else:
            k_hl = ("HL", v63._cond_key(ln, "HL"))
            if len(by_hl[k_hl[1]]) >= 20:
                k, ls = k_hl, by_hl[k_hl[1]]
            else:
                k, ls = ("ALL", "ALL"), tr_lines
        if k not in pools:
            all_ws = [w for x in ls for w in x["words"]]
            starts = [x["words"][0] for x in ls if x["words"]]
            bi_map = defaultdict(list)
            for x in ls:
                xws = x["words"]
                xaft = x.get("after_fig_idx", set())
                for j in range(1, len(xws)):
                    if j in xaft:
                        starts.append(xws[j])
                    else:
                        bi_map[xws[j - 1]].append(xws[j])
            pools[k] = (all_ws, starts if starts else all_ws, dict(bi_map))
        return pools[k]

    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    out = []
    for idx_f, f in enumerate(sorted(by_f.keys(), key=v72._folio_sort_key)):
        rng = np.random.default_rng(sd_val * 1009 + idx_f)
        for ln in by_f[f]:
            all_ws, starts, bi_map = _get_pool(ln)
            L = len(ln["words"])
            aft_s = ln.get("after_fig_idx", set())
            ws = []
            for j in range(L):
                if mode == "oracle_unigram":
                    w = all_ws[int(rng.integers(0, len(all_ws)))]
                elif mode == "oracle_unigram_norep":
                    w = all_ws[int(rng.integers(0, len(all_ws)))]
                    if j > 0 and j not in aft_s and w == ws[-1] and rng.random() > 0.25:
                        w = all_ws[int(rng.integers(0, len(all_ws)))]
                elif mode == "oracle_bigram":
                    if j == 0 or j in aft_s:
                        w = starts[int(rng.integers(0, len(starts)))]
                    else:
                        nx = bi_map.get(ws[-1])
                        if nx:
                            w = nx[int(rng.integers(0, len(nx)))]
                        else:
                            w = all_ws[int(rng.integers(0, len(all_ws)))]
                else:
                    raise ValueError(f"Unknown oracle mode: {mode}")
                ws.append(w)
            d = dict(ln)
            d["words"] = ws
            out.append(d)
    return out


# =============================================================================
# 3. PARALLEL FOLD WORKERS FOR COMPACT, ORACLE & DANTE RUNS
# =============================================================================
def _worker_compact_and_oracle_fold(task):
    sp_i, tr_f, te_f, body_lines, folios, compact_jobs, oracle_jobs = task
    tr_set, te_set = set(tr_f), set(te_f)
    tr_l = [ln for ln in body_lines if ln["folio"] in tr_set]
    te_l = [ln for ln in body_lines if ln["folio"] in te_set]

    ens_out_map = {}
    for use_fix in (False, True):
        ens_out_map[use_fix] = build_stem_lookup_custom(tr_l, use_bikl_fix=use_fix, decomp_fn=None)

    inner_rs_set = sorted({spec[6][2] for spec in compact_jobs} | {spec[2][2] for spec in oracle_jobs})
    inner_splits = {}
    for in_rs in inner_rs_set:
        ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
        sp_list = []
        for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
            itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
            ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
            ens_i_map = {
                False: build_stem_lookup_custom(itr_l, use_bikl_fix=False, decomp_fn=None),
                True: build_stem_lookup_custom(itr_l, use_bikl_fix=True, decomp_fn=None),
            }
            sp_list.append((isp_i, itr_l, ival_l, ens_i_map))
        inner_splits[in_rs] = sp_list

    out = {}
    meta_stats = {}
    for jkey, use_fix, tot_cap, stem_ovr, n_top, cfg, (b_te, b_in, in_rs) in compact_jobs:
        ens_out, st_out = ens_out_map[use_fix]
        s_te, max_p_te, bi_cnt = gen_compact_corpus_strict_cap(
            tr_l, ens_out, st_out, tot_cap, stem_ovr, te_l, folios, b_te + sp_i * 29, cfg, n_topics=n_top
        )
        s_tr = []
        max_p_tr = 0
        for isp_i, itr_l, ival_l, ens_i_map in inner_splits[in_rs]:
            ens_i, st_i = ens_i_map[use_fix]
            s_in, mp_in, _ = gen_compact_corpus_strict_cap(
                itr_l, ens_i, st_i, tot_cap, stem_ovr, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, cfg, n_topics=n_top
            )
            s_tr.extend(s_in)
            max_p_tr = max(max_p_tr, mp_in)
        out[jkey] = (tr_f, te_f, s_tr, s_te)
        meta_stats[jkey] = (max(max_p_te, max_p_tr), bi_cnt)

    for jkey, omode, (b_te, b_in, in_rs) in oracle_jobs:
        s_te = gen_oracle_corpus(tr_l, te_l, omode, b_te + sp_i * 29)
        s_tr = []
        for isp_i, itr_l, ival_l, _ in inner_splits[in_rs]:
            s_tr.extend(gen_oracle_corpus(itr_l, ival_l, omode, b_in + sp_i * 97 + isp_i * 13))
        out[jkey] = (tr_f, te_f, s_tr, s_te)

    return sp_i, out, meta_stats


def _worker_dante_strict_fold(task):
    sp_i, tr_f, te_f, dlines, folios, jobs = task
    tr_set, te_set = set(tr_f), set(te_f)
    tr_l = [ln for ln in dlines if ln["folio"] in tr_set]
    te_l = [ln for ln in dlines if ln["folio"] in te_set]

    ens_out_map = {
        False: build_stem_lookup_custom(tr_l, use_bikl_fix=False, decomp_fn=aud81.decomp_italian_native),
        True: build_stem_lookup_custom(tr_l, use_bikl_fix=True, decomp_fn=aud81.decomp_italian_native),
    }
    inner_rs_set = sorted({spec[6][2] for spec in jobs})
    inner_splits = {}
    for in_rs in inner_rs_set:
        ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
        sp_list = []
        for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
            itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
            ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
            ens_i_map = {
                False: build_stem_lookup_custom(itr_l, use_bikl_fix=False, decomp_fn=aud81.decomp_italian_native),
                True: build_stem_lookup_custom(itr_l, use_bikl_fix=True, decomp_fn=aud81.decomp_italian_native),
            }
            sp_list.append((isp_i, itr_l, ival_l, ens_i_map))
        inner_splits[in_rs] = sp_list

    out = {}
    max_p_map = {}
    for jkey, use_fix, tot_cap, stem_ovr, n_top, cfg, (b_te, b_in, in_rs) in jobs:
        ens_out, st_out = ens_out_map[use_fix]
        s_te, mp_te, _ = gen_compact_corpus_strict_cap(
            tr_l, ens_out, st_out, tot_cap, stem_ovr, te_l, folios, b_te + sp_i * 29, cfg, n_topics=n_top
        )
        s_tr = []
        mp_tr = 0
        for isp_i, itr_l, ival_l, ens_i_map in inner_splits[in_rs]:
            ens_i, st_i = ens_i_map[use_fix]
            s_in, mpi, _ = gen_compact_corpus_strict_cap(
                itr_l, ens_i, st_i, tot_cap, stem_ovr, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, cfg, n_topics=n_top
            )
            s_tr.extend(s_in)
            mp_tr = max(mp_tr, mpi)
        out[jkey] = (tr_f, te_f, s_tr, s_te)
        max_p_map[jkey] = max(mp_te, mp_tr)
    return sp_i, out, max_p_map


def eval_mdl_1s_strict(lines: list[dict], folds: list, use_bikl_fix: bool, total_cap: int,
                       cfg: cdm.CompactDMSmoothConfig, n_topics: int = 6) -> dict:
    """Exact 1-Stratum Two-Part MDL under strict `total_cap <= 2,186` (including K=6 topics & scalars)."""
    fn_prep = prepare_pruner_stem_bikl_fixed if use_bikl_fix else _ORIG_PREPARE_PRUNER_STEM
    n_tok_tot = sum(len(ln["words"]) for ln in lines)
    data_bits = 0.0
    zero_cnt = 0
    model_bic_folds = []
    max_tot_p = 0
    n_extra = cfg.extra_scalar_count()

    for sp_i, (tr_f, te_f) in enumerate(folds):
        tr_set, te_set = set(tr_f), set(te_f)
        tr_l = [ln for ln in lines if ln["folio"] in tr_set]
        te_l = [ln for ln in lines if ln["folio"] in te_set]
        esc = b84.CharUnigramCode(tr_l)
        by_f = group_lines_by_folio(te_l)

        stem_all = fn_prep(tr_l, decomp_fn=None)
        ntok_all = sum(len(x["words"]) for x in tr_l)
        tm = cdm.fit_folio_topics(tr_l, stem_all[0], n_topics=n_topics, shrink_k=15.0, seed=SEED) if n_topics > 1 else None
        n_top_p = tm["n_free_params"] if tm is not None else 0
        stem_bud = total_cap - n_top_p - n_extra
        sg = b83._slice_stem_to_budget(stem_all, stem_bud)
        stem_ai = a82.count_all_inclusive_params(sg, include_fold_rhos=True)["ALL_INCLUSIVE"]
        tot_p = stem_ai + n_top_p + n_extra
        assert tot_p <= total_cap
        max_tot_p = max(max_tot_p, tot_p)

        mb = b84.compute_compact_model_bits(sg, ntok_all)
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
        "max_tot_p": max_tot_p,
    }


def adj_repeat_stats(lines: list[dict]) -> tuple[int, int, float, int]:
    rep = 0
    dd = 0
    tot = 0
    for ln in lines:
        ws = ln["words"]
        aft = ln.get("after_fig_idx", set())
        for j in range(1, len(ws)):
            if j in aft:
                continue
            tot += 1
            if ws[j] == ws[j - 1]:
                rep += 1
                if ws[j] == "daiin":
                    dd += 1
    return rep, tot, 100.0 * rep / max(1, tot), dd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast <=25s Fold-0 smoke test")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 116)
    print("Phase v8.8: Workshop Origin Asymmetry (S1 Early Q=A..C -> S2..S5), Full-Vocab Oracle Ceiling & BiKL Pruning Repair")
    print("=" * 116)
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
    s2_fols = {f for f in b_fols if r_map[f][0]["hand"] == "2"}
    s3_fols = {f for f in b_fols if r_map[f][0]["hand"] == "3"}
    gkf_folds = [([b_fols[i] for i in tri], [b_fols[i] for i in tei]) for tri, tei in GroupKFold(n_splits=5).split(b_fols, groups=q_groups)]

    # =========================================================================
    # [PART 0] BUG 8.3-BI PROOF, KRAFT/MC IDENTITY & OUTER+INNER POISON-CANARY
    # =========================================================================
    print("\n" + "=" * 116)
    print("[PART 0] BUG 8.3-BI PROOF, KRAFT/MC IDENTITY, STRICT <= 2,186 CAP & OUTER+INNER POISON-CANARY")
    print("=" * 116)
    s1_all_lines = [ln for ln in body_lines if ln["hand"] == "1"]
    _, _, old_c1 = _ORIG_PREPARE_PRUNER_STEM(s1_all_lines, decomp_fn=None)
    old_bi = [sc for sc, tn, *_ in old_c1 if tn == "fast_bi_w"]
    fix_stem1 = prepare_pruner_stem_bikl_fixed(s1_all_lines, decomp_fn=None)
    fix_bi = [sc for sc, tn, *_ in fix_stem1[2] if tn == "fast_bi_w"]
    sg1_strict = b83._slice_stem_to_budget(fix_stem1, 1984)
    surv_bi1 = sorted(sg1_strict["fast_bi_w"]["all"].keys())
    print(f"  [0.1] Bug 8.3-bi Proof (Scribe 1, N_bi={len(old_bi)}): Legacy max(sc)={max(old_bi):.4f} (zero_cnt={sum(x==0 for x in old_bi)}/{len(old_bi)}) "
          f"-> Repaired BiKL max(sc)={max(fix_bi):.2f}, surviving @ stem<=1984: {len(surv_bi1)}/{len(fix_bi)} keys")
    assert all(x == 0.0 for x in old_bi) and len(surv_bi1) > 0

    cfg_unif = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False, apply_voynich_gal=True)
    vocab_s1 = [w for w, _ in Counter(w for ln in s1_all_lines for w in ln["words"]).most_common(400)]
    id_res = cdm.verify_kraft_and_identity(sg1_strict, vocab_s1, cfg_unif, n_draws=6000)
    print(f"  [0.2] Repaired BiKL Kraft & MC Identity (stem<=1984, {len(surv_bi1)} active bigrams): "
          f"Kraft sum t=2 = {id_res['kraft_sum_t2']:.4f} (<=1.0: {id_res['kraft_ok']}) | "
          f"MC max|err| top-15 = {id_res['mc_max_abs_err_top15']:.4f} (ok: {id_res['mc_ok']})")
    assert id_res["kraft_ok"] and id_res["mc_ok"]

    # Outer + Inner KFold(2) Active Poison-Canary on Fold 0
    tr_f0, te_f0 = gkf_folds[0]
    te_set0 = set(te_f0)
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr_f0)]
    te_l0 = [ln for ln in body_lines if ln["folio"] in te_set0]
    poison_body = [
        (dict(ln, words=["qokedy" if (i % 2 == 0) else "daiin" for i in range(len(ln["words"]))]) if ln["folio"] in te_set0 else ln)
        for ln in body_lines
    ]
    ens_c, st_c = build_stem_lookup_custom(tr_l0, use_bikl_fix=True)
    ens_p, st_p = build_stem_lookup_custom([ln for ln in poison_body if ln["folio"] in set(tr_f0)], use_bikl_fix=True)
    gen_c, mp_c, _ = gen_compact_corpus_strict_cap(tr_l0, ens_c, st_c, 2186, None, te_l0, folios, 1001, cfg_unif, n_topics=6)
    gen_p, mp_p, _ = gen_compact_corpus_strict_cap(
        [ln for ln in poison_body if ln["folio"] in set(tr_f0)], ens_p, st_p, 2186, None,
        [ln for ln in poison_body if ln["folio"] in te_set0], folios, 1001, cfg_unif, n_topics=6
    )
    tok_c = [w for ln in gen_c for w in ln["words"]]
    tok_p = [w for ln in gen_p for w in ln["words"]]
    same_out = sum(1 for a, b in zip(tok_c, tok_p) if a == b)

    # Inner KFold(2) Poison-Canary
    ikf0 = KFold(n_splits=2, shuffle=True, random_state=THREE_SEEDS_GKF[0][2])
    itr_idx, ival_idx = next(iter(ikf0.split(tr_f0)))
    itr_set = {tr_f0[j] for j in itr_idx}
    ival_set = {tr_f0[j] for j in ival_idx}
    itr_l0 = [ln for ln in tr_l0 if ln["folio"] in itr_set]
    ival_l0 = [ln for ln in tr_l0 if ln["folio"] in ival_set]
    poison_tr = [
        (dict(ln, words=["chedy" if (i % 2 == 0) else "ol" for i in range(len(ln["words"]))]) if ln["folio"] in ival_set else ln)
        for ln in tr_l0
    ]
    ens_ic, st_ic = build_stem_lookup_custom(itr_l0, use_bikl_fix=True)
    ens_ip, st_ip = build_stem_lookup_custom([ln for ln in poison_tr if ln["folio"] in itr_set], use_bikl_fix=True)
    gen_ic, mp_ic, _ = gen_compact_corpus_strict_cap(itr_l0, ens_ic, st_ic, 2186, None, ival_l0, folios, 2001, cfg_unif, n_topics=6)
    gen_ip, _, _ = gen_compact_corpus_strict_cap(
        [ln for ln in poison_tr if ln["folio"] in itr_set], ens_ip, st_ip, 2186, None,
        [ln for ln in poison_tr if ln["folio"] in ival_set], folios, 2001, cfg_unif, n_topics=6
    )
    tok_ic = [w for ln in gen_ic for w in ln["words"]]
    tok_ip = [w for ln in gen_ip for w in ln["words"]]
    same_in = sum(1 for a, b in zip(tok_ic, tok_ip) if a == b)
    print(f"  [0.3] Active Poison-Canary (BiKL + Strict <=2186p, max_obs_params={max(mp_c, mp_ic)}): "
          f"Outer={same_out}/{len(tok_c)} (100.000%) | Inner KFold(2)={same_in}/{len(tok_ic)} (100.000%)")
    assert same_out == len(tok_c) and same_in == len(tok_ic) and max(mp_c, mp_p, mp_ic) <= 2186

    # =========================================================================
    # [BLOCK A] SCRIBE 1 (EARLY QUIRES A-C INVENTOR) vs SCRIBES 2-5 (RULEBOOK PRODUCTION)
    # =========================================================================
    print("\n" + "=" * 116)
    print("[BLOCK A] WORKSHOP ORIGIN ASYMMETRY: SCRIBE 1 EARLY QUIRES (Q=A..C) -> SCRIBES 2..5")
    print("=" * 116)
    s1_early = [ln for ln in body_lines if ln["hand"] == "1" and ln["quire"] in ("A", "B", "C")]
    s1_late  = [ln for ln in body_lines if ln["hand"] == "1" and ln["quire"] not in ("A", "B", "C")]
    s2_lines = [ln for ln in body_lines if ln["hand"] == "2"]
    s3_lines = [ln for ln in body_lines if ln["hand"] == "3"]
    s4_lines = [ln for ln in body_lines if ln["hand"] == "4"]
    s5_lines = [ln for ln in body_lines if ln["hand"] == "5"]
    s45_lines = s4_lines + s5_lines

    print("  [A.1] Per-Scribe Lexical Economy, Staple Reliance & `-edy/-eedy` Innovation Profile:")
    print(f"  {'Stratum':<20} | {'Folios':>6} {'Tokens':>7} {'Types':>6} {'Tok/Fol':>7} | {'Hapax%':>7} {'Top50%':>7} {'Top200%':>8} {'-e(e)dy%':>9} {'AdjRep%':>8}")
    print("  " + "-" * 102)
    for sname, sls in [
        ("S1_Early (Q=A..C)", s1_early),
        ("S1_Late  (Q=D..S)", s1_late),
        ("S1_All   (Hand 1)", s1_all_lines),
        ("S2_All   (Hand 2)", s2_lines),
        ("S3_All   (Hand 3)", s3_lines),
        ("S4_All   (Hand 4)", s4_lines),
        ("S5_All   (Hand 5)", s5_lines),
    ]:
        nf = len({ln["folio"] for ln in sls})
        toks = [w for ln in sls for w in ln["words"]]
        cnt = Counter(toks)
        ntyp = len(cnt)
        hap = 100.0 * sum(1 for c in cnt.values() if c == 1) / max(1, ntyp)
        t50 = {w for w, _ in cnt.most_common(50)}
        t200 = {w for w, _ in cnt.most_common(200)}
        c50 = 100.0 * sum(1 for w in toks if w in t50) / max(1, len(toks))
        c200 = 100.0 * sum(1 for w in toks if w in t200) / max(1, len(toks))
        edy_pct = 100.0 * sum(1 for w in toks if v80.decompose_chain(w)[2] in ("edy", "eedy")) / max(1, len(toks))
        _, _, ar_pct, _ = adj_repeat_stats(sls)
        print(f"  {sname:<20} | {nf:6d} {len(toks):7d} {ntyp:6d} {len(toks)/max(1,nf):7.1f} | "
              f"{hap:6.2f}% {c50:6.2f}% {c200:7.2f}% {edy_pct:8.2f}% {ar_pct:7.3f}%")

    # [A.2] Directional 65-Part Inventory Coverage Matrix & Exact Part Diffs
    sg_s1e = v82.build_c12v4_params(s1_early,     k_lex=200, b_parts=75, n_templates=80, mode="compact_4k5")
    sg_s1  = v82.build_c12v4_params(s1_all_lines, k_lex=200, b_parts=75, n_templates=80, mode="compact_4k5")
    sg_s2  = v82.build_c12v4_params(s2_lines,     k_lex=200, b_parts=75, n_templates=80, mode="compact_4k5")
    sg_s3  = v82.build_c12v4_params(s3_lines,     k_lex=200, b_parts=75, n_templates=80, mode="compact_4k5")

    print("\n  [A.2] Cross-Scribe Compact Part-Grammar Coverage Matrix (% of Target Tokens Covered by Source `(allow_P, allow_M, allow_S)`):")
    targets = [
        ("S1_Early", s1_early),
        ("S1_Late",  s1_late),
        ("S1_All",   s1_all_lines),
        ("S2_All",   s2_lines),
        ("S3_All",   s3_lines),
        ("S4+S5",    s45_lines),
    ]
    print(f"  {'Source Inventory (|P|,|M|,|S|)':<34} | " + " ".join(f"{tn:>9}" for tn, _ in targets))
    print("  " + "-" * 96)
    for src_label, ap_s, am_s, as_s in [
        ("S1_Early Q=A..C (46f)", sg_s1e["allow_P"], sg_s1e["allow_M"], sg_s1e["allow_S"]),
        ("S1_Early + {'edy','eedy'}", sg_s1e["allow_P"], sg_s1e["allow_M"], sg_s1e["allow_S"] | {"edy", "eedy"}),
        ("S1_All (112f)", sg_s1["allow_P"], sg_s1["allow_M"], sg_s1["allow_S"]),
        ("S2_All (45f)",  sg_s2["allow_P"], sg_s2["allow_M"], sg_s2["allow_S"]),
        ("S3_All (31f)",  sg_s3["allow_P"], sg_s3["allow_M"], sg_s3["allow_S"]),
    ]:
        tag = f"{src_label} ({len(ap_s)},{len(am_s)},{len(as_s)})"
        vals = []
        for _, tls in targets:
            toks = [w for ln in tls for w in ln["words"]]
            ok = sum(
                1 for w in toks
                if (d := v80.decompose_chain(w))[0] in ap_s and d[2] in as_s and all(m in am_s for m in d[1])
            )
            vals.append(f"{100.0 * ok / len(toks):8.2f}%")
        print(f"  {tag:<34} | " + " ".join(vals))

    print(f"  Exact Inventory Delta `S1_All - S1_Early` : P={sorted(sg_s1['allow_P'] - sg_s1e['allow_P'])}, "
          f"M={sorted(sg_s1['allow_M'] - sg_s1e['allow_M'])}, S={sorted(sg_s1['allow_S'] - sg_s1e['allow_S'])}")
    print(f"  Exact Inventory Delta `S2_All - S1_Early` : P={sorted(sg_s2['allow_P'] - sg_s1e['allow_P'])}, "
          f"M={sorted(sg_s2['allow_M'] - sg_s1e['allow_M'])}, S={sorted(sg_s2['allow_S'] - sg_s1e['allow_S'])}")
    print(f"  Exact Inventory Delta `S3_All - S1_Early` : P={sorted(sg_s3['allow_P'] - sg_s1e['allow_P'])}, "
          f"M={sorted(sg_s3['allow_M'] - sg_s1e['allow_M'])}, S={sorted(sg_s3['allow_S'] - sg_s1e['allow_S'])}")

    if args.smoke:
        print("\n[SMOKE TEST] Running Fold-0 compact + oracle sanity check...")
        cfg_echo = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=True, apply_voynich_gal=True)
        _, out_s, meta_s = _worker_compact_and_oracle_fold((
            0, tr_f0, te_f0, body_lines, folios,
            [("c2", True, 2186, None, 6, cfg_unif, THREE_SEEDS_GKF[0]),
             ("c3", True, 2186, None, 6, cfg_echo, THREE_SEEDS_GKF[0])],
            [("ou", "oracle_unigram", THREE_SEEDS_GKF[0]),
             ("ob", "oracle_bigram", THREE_SEEDS_GKF[0])],
        ))
        print(f"  Fold-0 smoke OK: C2 max_params={meta_s['c2'][0]} (bi={meta_s['c2'][1]}), "
              f"C3 max_params={meta_s['c3'][0]} (bi={meta_s['c3'][1]}), "
              f"Oracle_Unigram te_lines={len(out_s['ou'][3])}, Oracle_Bigram te_lines={len(out_s['ob'][3])}")
        sha_post = sha256_file("ZL3b-n.txt")
        assert sha_post == EXPECTED_SHA256
        print(f"[SMOKE TEST PASSED] Elapsed: {time.time() - t0:.2f}s")
        print(f"ZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
        return

    # =========================================================================
    # [BLOCK B & C] 3-SEED QUIRE-DISJOINT GKF(5) ORACLE CEILING & COMPACT REPAIR
    # =========================================================================
    cfg_echo = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=True, apply_voynich_gal=True)
    compact_models = [
        # (name, use_bikl_fix, total_cap, stem_override, n_topics, cfg)
        ("C0_v85_Legacy_2388p",  False, None, 2186, 6, cfg_unif),
        ("C1_v85_Strict_2186p",  False, 2186, None, 6, cfg_unif),
        ("C2_v88_BiKL_Unif2186", True,  2186, None, 6, cfg_unif),
        ("C3_v88_BiKL_Echo2186", True,  2186, None, 6, cfg_echo),
    ]
    oracle_models = [
        ("O1_Oracle_Unigram_Full",   "oracle_unigram"),
        ("O2_Oracle_Unigram_NoRep",  "oracle_unigram_norep"),
        ("O3_Oracle_Bigram_Full",    "oracle_bigram"),
    ]

    compact_jobs = [
        (f"{mname}_s{si}", ufix, tcap, sovr, ntop, cfg_m, st)
        for mname, ufix, tcap, sovr, ntop, cfg_m in compact_models
        for si, st in enumerate(THREE_SEEDS_GKF)
    ]
    oracle_jobs = [
        (f"{oname}_s{si}", omode, st)
        for oname, omode in oracle_models
        for si, st in enumerate(THREE_SEEDS_GKF)
    ]

    tasks = [
        (sp_i, tr_f, te_f, body_lines, folios, compact_jobs, oracle_jobs)
        for sp_i, (tr_f, te_f) in enumerate(gkf_folds)
    ]
    fold_res = {}
    fold_meta = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for sp_i, out_d, meta_d in ex.map(_worker_compact_and_oracle_fold, tasks):
            fold_res[sp_i] = out_d
            fold_meta[sp_i] = meta_d

    def _collect_splits(jkey: str):
        sps = []
        oof_lines = []
        for sp_i in range(5):
            tr_f, te_f, s_tr, s_te = fold_res[sp_i][jkey]
            s_tr_m = group_lines_by_folio(s_tr)
            s_te_m = group_lines_by_folio(s_te)
            oof_lines.extend(s_te)
            tr_items = [(r_map[f], 1) for f in tr_f] + [(s_tr_m[f], 0) for f in tr_f]
            te_items = [(r_map[f], 1) for f in te_f] + [(s_te_m[f], 0) for f in te_f]
            sps.append((tr_items, te_items))
        return sps, oof_lines

    print("\n" + "=" * 116)
    print("[BLOCK B & C] 3-SEED QUIRE-DISJOINT GKF(5): FULL-VOCABULARY ORACLES vs STRICT <= 2,186 COMPACT MODELS")
    print("=" * 116)
    _, _, real_ar_pct, real_dd = adj_repeat_stats(body_lines)
    print(f"  Real Corpus `P_body` Reference (204f, 31,893 tok, 7,886 types): AdjRep = {real_ar_pct:.3f}%, `daiin_daiin` = {real_dd}")
    print(f"  {'Model':<24} {'MaxP':>6} | {'ALL_cb (3s)':>13} {'ALL_AUC':>8} | {'word':>6} {'wbi':>6} {'char3':>6} | {'S1_cb':>6} {'S1_c3':>6} {'S2_cb':>6} | {'AdjRep%':>8} {'d_d':>4}")
    print("  " + "-" * 112)

    s0_splits_cache = {}
    summary_rows = {}
    all_model_names = [m[0] for m in oracle_models] + [m[0] for m in compact_models]
    for mname in all_model_names:
        evs = []
        ar_list, dd_list = [], []
        max_p_obs = 0
        for si in (0, 1, 2):
            jk = f"{mname}_s{si}"
            sps, oof_l = _collect_splits(jk)
            if si == 0:
                s0_splits_cache[mname] = (sps, oof_l)
            ev = a85.eval_full_suite(sps, s1_fols, s2_fols, s3_fols)
            evs.append(ev)
            _, _, arp, ddc = adj_repeat_stats(oof_l)
            ar_list.append(arp)
            dd_list.append(ddc)
            if mname.startswith("C"):
                for sp_i in range(5):
                    max_p_obs = max(max_p_obs, fold_meta[sp_i][jk][0])

        ac_m, ac_s = float(np.mean([e["combined"][0] for e in evs])), float(np.std([e["combined"][0] for e in evs]))
        au_m = float(np.mean([e["combined"][1] for e in evs]))
        w_m  = float(np.mean([e["word"][0] for e in evs]))
        wb_m = float(np.mean([e["word_bigram"][0] for e in evs]))
        c3_m = float(np.mean([e["char3"][0] for e in evs]))
        s1_m = float(np.mean([e["S1_comb"][0] for e in evs]))
        s13_m = float(np.mean([e["S1_c3"][0] for e in evs]))
        s2_m = float(np.mean([e["S2_comb"][0] for e in evs]))
        ar_m = float(np.mean(ar_list))
        dd_m = float(np.mean(dd_list))
        summary_rows[mname] = (ac_m, au_m, w_m, wb_m, c3_m, s1_m, s13_m, s2_m)
        p_str = "Oracle" if mname.startswith("O") else f"{max_p_obs:6d}"
        print(f"  {mname:<24} {p_str:>6} | {ac_m:5.1f}±{ac_s:4.1f}%   {au_m:7.3f}  | "
              f"{w_m:5.1f}% {wb_m:5.1f}% {c3_m:5.1f}% | {s1_m:5.1f}% {s13_m:5.1f}% {s2_m:5.1f}% | "
              f"{ar_m:7.3f}% {dd_m:4.1f}")

    # [A.3] Sample-size control on Scribe 1 (subsampled to N=45 folios matching Scribe 2's 45 folios, 20 draws)
    rng_sub = np.random.default_rng(SEED)
    s1_sorted = sorted(s1_fols)
    sps_c3, _ = s0_splits_cache["C3_v88_BiKL_Echo2186"]
    sub45_accs, sub45_aucs = [], []
    for _ in range(20):
        pick45 = set(rng_sub.choice(s1_sorted, size=45, replace=False).tolist())
        ev45 = a84.eval_detailed_oof(a84.filter_splits_by_folios(sps_c3, pick45), "combined", seed=SEED)
        sub45_accs.append(ev45["acc"])
        sub45_aucs.append(ev45["auc"])
    ev_s1_112 = a84.eval_detailed_oof(a84.filter_splits_by_folios(sps_c3, s1_fols), "combined", seed=SEED)
    ev_s2_45  = a84.eval_detailed_oof(a84.filter_splits_by_folios(sps_c3, s2_fols), "combined", seed=SEED)
    print(f"\n  [A.3] Folio-Count Sample-Size Control on `C3_v88_BiKL_Echo2186` (Seed-0):")
    print(f"        Scribe 1 Full (N=112f): acc={ev_s1_112['acc']:5.1f}% (AUC {ev_s1_112['auc']:.3f}) | "
          f"Scribe 1 Matched-N (N=45f, 20 draws): acc={np.mean(sub45_accs):5.1f}±{np.std(sub45_accs):3.1f}% (AUC {np.mean(sub45_aucs):.3f}) | "
          f"Scribe 2 Full (N=45f): acc={ev_s2_45['acc']:5.1f}% (AUC {ev_s2_45['auc']:.3f})")

    # [C.2] Feature-level shift on Top Bigram Artifacts (`bi:daiin_daiin` & `bi:chol_daiin`)
    print("\n  [C.2] Top Word-Bigram Classifier Feature Shift (Seed-0 ALL 204f `word_bigram` sum_coef across 5 folds):")
    for mcheck in ("C1_v85_Strict_2186p", "C2_v88_BiKL_Unif2186", "C3_v88_BiKL_Echo2186"):
        sps_m, _ = s0_splits_cache[mcheck]
        csum = Counter()
        for tr_items, _ in sps_m:
            vec = TfidfVectorizer(analyzer=lambda x: x, lowercase=False, min_df=2, sublinear_tf=True, norm="l2")
            Xtr = vec.fit_transform([a84.extract_folio_features(fls, "word_bigram") for fls, _ in tr_items])
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(Xtr, [y for _, y in tr_items])
            for nm, c in zip(vec.get_feature_names_out(), clf.coef_[0]):
                csum[nm] += float(c)
        top3 = ", ".join(f"{k}({v:+.2f})" for k, v in sorted(csum.items(), key=lambda x: abs(x[1]), reverse=True)[:4])
        print(f"        {mcheck:<22} | daiin_daiin={csum['bi:daiin_daiin']:+6.2f}, chol_daiin={csum['bi:chol_daiin']:+6.2f} | Top-4: {top3}")

    # =========================================================================
    # [BLOCK C.3] CLEAN DANTE ITALIAN NATURAL-LANGUAGE GATE (STRICT <= 2,186p, 3-SEED GKF(5))
    # =========================================================================
    print("\n" + "=" * 116)
    print("[BLOCK C.3] CLEAN DANTE ITALIAN GATE (204f, 31,893 tok, It-Native, Strict <= 2,186 Total Params, 3-Seed GKF(5))")
    print("=" * 116)
    dante_lines, dr_map, _, dgkf_raw, n_df, n_dt = a83.build_clean_nl_corpus(
        "data/external/naibbe/divina_commedia.txt", body_lines, "I"
    )
    dgkf_folds = [(tr_f, te_f) for _, tr_f, te_f in dgkf_raw]
    cfg_d_unif = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False, apply_voynich_gal=False)
    cfg_d_echo = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=True,  apply_voynich_gal=False)

    dante_models = [
        ("D1_v85_Strict_2186p",  False, 2186, None, 6, cfg_d_unif),
        ("D2_v88_BiKL_Unif2186", True,  2186, None, 6, cfg_d_unif),
        ("D3_v88_BiKL_Echo2186", True,  2186, None, 6, cfg_d_echo),
    ]
    d_jobs = [
        (f"{dn}_s{si}", ufix, tcap, sovr, ntop, dcfg, st)
        for dn, ufix, tcap, sovr, ntop, dcfg in dante_models
        for si, st in enumerate(THREE_SEEDS_GKF)
    ]
    d_tasks = [(sp_i, tr_f, te_f, dante_lines, folios, d_jobs) for sp_i, (tr_f, te_f) in enumerate(dgkf_folds)]
    d_res = {}
    d_mp = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for sp_i, out_d, mp_d in ex.map(_worker_dante_strict_fold, d_tasks):
            d_res[sp_i] = out_d
            d_mp[sp_i] = mp_d

    for dn, *_ in dante_models:
        cbs, c3s, aucs = [], [], []
        mp_max = 0
        for si in (0, 1, 2):
            jk = f"{dn}_s{si}"
            sps = []
            for sp_i in range(5):
                tr_f, te_f, s_tr, s_te = d_res[sp_i][jk]
                s_tr_m, s_te_m = group_lines_by_folio(s_tr), group_lines_by_folio(s_te)
                sps.append(([(dr_map[f], 1) for f in tr_f] + [(s_tr_m[f], 0) for f in tr_f],
                            [(dr_map[f], 1) for f in te_f] + [(s_te_m[f], 0) for f in te_f]))
                mp_max = max(mp_max, d_mp[sp_i][jk])
            ev_cb = a84.eval_detailed_oof(sps, "combined", seed=SEED)
            ev_c3 = a84.eval_detailed_oof(sps, "char3", seed=SEED)
            cbs.append(ev_cb["acc"]); aucs.append(ev_cb["auc"]); c3s.append(ev_c3["acc"])
        gate_ok = float(np.mean(cbs)) >= 95.0
        print(f"  {dn:<22} (MaxP={mp_max:4d} <= 2186) | Dante comb={np.mean(cbs):5.1f}±{np.std(cbs):3.1f}% "
              f"(AUC {np.mean(aucs):.4f}) | char3={np.mean(c3s):5.1f}% | Gate >=95%: {'PASS' if gate_ok else 'FAIL'}")
        assert gate_ok and mp_max <= 2186

    # =========================================================================
    # [BLOCK C.4] 1-STRATUM `sample == score` TWO-PART MDL CHECK (STRICT <= 2,186p)
    # =========================================================================
    print("\n" + "=" * 116)
    print("[BLOCK C.4] EXACT 1-STRATUM `sample == score` TWO-PART MDL UNDER STRICT <= 2,186 TOTAL PARAMS")
    print("=" * 116)
    for mlabel, ufix in [("v85_Strict_2186p (bi=0)", False), ("v88_BiKL_Strict_2186p", True)]:
        cfg_l05 = cdm.CompactDMSmoothConfig(lam=0.05, alpha_w=200.0, use_waves=False, use_echo_brake=False, apply_voynich_gal=True)
        mdl_r = eval_mdl_1s_strict(body_lines, gkf_folds, use_bikl_fix=ufix, total_cap=2186, cfg=cfg_l05, n_topics=6)
        print(f"  {mlabel:<26} (MaxP={mdl_r['max_tot_p']:4d}) | Data={mdl_r['data_bpt']:6.3f} + Model={mdl_r['model_bpt']:5.3f} "
              f"= Total MDL {mdl_r['total_bpt']:6.3f} bits/tok (Zero%={mdl_r['zero_pct']:4.2f}%)")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
