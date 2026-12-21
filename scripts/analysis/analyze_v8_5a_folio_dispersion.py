#!/usr/bin/env python3
"""
Phase v8.5 Block A: Scribe-1 Folio-Level Overdispersion (Latent Folio Topics + Word Polya Urn)
and Natural-Language Gate Verification (`Clean Dante Italian >= 95%`).

Pre-registered plan: `docs/planning/v8_5_experiment_plan.md` (Block A).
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
import time

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from analyze_v5_6_leakfree_c8_and_audit import group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_1_residual_templates as v81
import analyze_v8_3b_frontier as b83
import analyze_v8_4a_s1_residual as a84
import audit_v8_1_carbon_review as aud81
import audit_v8_2_carbon_review as a82
import audit_v8_3a_carbon_review as a83
import compact_dm_smooth as cdm
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = a82.THREE_SEEDS_GKF

# Top-22 SYN+ S1 trigrams identified in v8.4-r Audit 3 (fixed before execution)
TOP22_SYN_PLUS_S1 = [
    "eod", "eol", "eor", "eey", "oda", "heo", "^sa", "oke", "eeo", "^ck",
    "edy", "kee", "^lk", "ey$", "che", "sho", "cho", "she", "dai", "iin",
    "ain", "ol$",
]

# Pre-registered configurations: (name, n_topics, CompactDMSmoothConfig)
CONFIGS_ABLATION = [
    ("A0_base",           1, cdm.CompactDMSmoothConfig(lam=0.00, alpha_w=0.0,   use_waves=True,  use_echo_brake=True,  apply_voynich_gal=True)),
    ("A0_unif_base",      1, cdm.CompactDMSmoothConfig(lam=0.00, alpha_w=0.0,   use_waves=False, use_echo_brake=False, apply_voynich_gal=True)),
    ("A1_word_250",       1, cdm.CompactDMSmoothConfig(lam=0.00, alpha_w=250.0, use_waves=True,  use_echo_brake=True,  apply_voynich_gal=True)),
    ("A2_topic_K6",       6, cdm.CompactDMSmoothConfig(lam=0.00, alpha_w=0.0,   use_waves=False, use_echo_brake=False, apply_voynich_gal=True)),
    ("A3_unif_K6_w200",   6, cdm.CompactDMSmoothConfig(lam=0.00, alpha_w=200.0, use_waves=False, use_echo_brake=False, apply_voynich_gal=True)),
    ("A3_unif_K6_l02",    6, cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False, apply_voynich_gal=True)),
    ("A4_wav_K4_w200",    4, cdm.CompactDMSmoothConfig(lam=0.00, alpha_w=200.0, use_waves=True,  use_echo_brake=True,  apply_voynich_gal=True)),
]


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _gen_corpus_from_stems(tr_lines: list[dict], ens_fn, stems: dict, budget: int, rs_v: float, ri_v: float,
                           te_lines: list[dict], folios: dict, sd_val: int,
                           cfg: cdm.CompactDMSmoothConfig, n_topics: int = 1) -> list[dict]:
    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(
        by_f.keys(),
        key=lambda f: (folios[f].get("quire") or "Z", folios[f].get("bifolio") or f, v72._folio_sort_key(f)),
    )
    tr_by_sk = defaultdict(list)
    if n_topics > 1:
        for ln in tr_lines:
            tr_by_sk[ens_fn(ln)].append(ln)

    sg_cache = {}
    top_cache = {}
    wrng = np.random.default_rng(sd_val * 1009 + 7919)
    z_st = {fk: float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
    pq, ps = None, None
    gen_by_f = {}
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        sk = ens_fn(fls[0])
        if sk not in sg_cache:
            sg_cache[sk] = b83._slice_stem_to_budget(stems[sk], budget)
            if n_topics > 1:
                src_l = tr_by_sk[sk] if len(tr_by_sk[sk]) >= 40 else tr_lines
                top_cache[sk] = cdm.fit_folio_topics(src_l, sg_cache[sk], n_topics=n_topics, shrink_k=15.0, seed=SEED)
            else:
                top_cache[sk] = None
        sg = sg_cache[sk]
        tm_mod = top_cache[sk]
        tmult = None
        if tm_mod is not None:
            trng = np.random.default_rng(sd_val * 2027 + idx_f * 17)
            zi = int(trng.choice(len(tm_mod["pis"]), p=tm_mod["pis"]))
            tmult = tm_mod["topics"][zi]
        wm = None
        if cfg.use_waves:
            wp = sg["wave_params"]
            pk = v63._cond_key(fls[0], "HLI")
            q_st = (folios[f].get("quire") or "", pk)
            sh_id = (folios[f].get("quire") or "", folios[f].get("bifolio") or f, pk)
            if q_st != pq:
                z_st = {fk: float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
                pq, ps = q_st, sh_id
            elif sh_id != ps:
                z_st = {fk: ri_v * z_st[fk] + math.sqrt(max(0.0, 1.0 - ri_v ** 2)) * float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
                ps = sh_id
            else:
                z_st = {fk: rs_v * z_st[fk] + math.sqrt(max(0.0, 1.0 - rs_v ** 2)) * float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
            wm = {fk: (math.exp(wp[fk][0] * z_st[fk] - 0.5 * wp[fk][0] ** 2) if wp[fk][0] > 1e-4 else 1.0) for fk in v72.ALL_WAVE_KEYS}
        gen_by_f[f] = cdm.sample_folio_unified(sg, fls, seed=sd_val * 1009 + idx_f, cfg=cfg, wave_mults=wm, topic_mults=tmult)
    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return out


def _worker_voynich_fold(task):
    sp_i, tr_f, te_f, body_lines, folios, job_specs = task
    # job_specs: list of (job_key, budget, n_topics, cfg, seed_tuple)
    tr_set, te_set = set(tr_f), set(te_f)
    tr_l = [ln for ln in body_lines if ln["folio"] in tr_set]
    te_l = [ln for ln in body_lines if ln["folio"] in te_set]
    rs_out, ri_out = v81._cached_train_rhos(tr_l, folios)
    ens_out, stems_out = b83._build_stem_lookup(tr_l, decomp_fn=None)

    inner_stems = {}
    for in_rs in sorted({spec[4][2] for spec in job_specs}):
        ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
        sp_list = []
        for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
            itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
            ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
            rs_i, ri_i = v81._cached_train_rhos(itr_l, folios)
            ens_i, st_i = b83._build_stem_lookup(itr_l, decomp_fn=None)
            sp_list.append((isp_i, itr_l, ival_l, rs_i, ri_i, ens_i, st_i))
        inner_stems[in_rs] = sp_list

    out = {}
    for jkey, bud, n_top, cfg, (b_te, b_in, in_rs) in job_specs:
        s_te = _gen_corpus_from_stems(tr_l, ens_out, stems_out, bud, rs_out, ri_out, te_l, folios, b_te + sp_i * 29, cfg, n_topics=n_top)
        s_tr = []
        for isp_i, itr_l, ival_l, rs_i, ri_i, ens_i, st_i in inner_stems[in_rs]:
            s_tr.extend(_gen_corpus_from_stems(itr_l, ens_i, st_i, bud, rs_i, ri_i, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, cfg, n_topics=n_top))
        out[jkey] = (tr_f, te_f, s_tr, s_te)
    return sp_i, out


def _worker_dante_fold(task):
    sp_i, tr_f, te_f, lines, folios, job_specs = task
    tr_set, te_set = set(tr_f), set(te_f)
    tr_l = [ln for ln in lines if ln["folio"] in tr_set]
    te_l = [ln for ln in lines if ln["folio"] in te_set]
    ens_out, stems_out = b83._build_stem_lookup(tr_l, decomp_fn=aud81.decomp_italian_native)

    inner_stems = {}
    for in_rs in sorted({spec[4][2] for spec in job_specs}):
        ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
        sp_list = []
        for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
            itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
            ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
            ens_i, st_i = b83._build_stem_lookup(itr_l, decomp_fn=aud81.decomp_italian_native)
            sp_list.append((isp_i, itr_l, ival_l, ens_i, st_i))
        inner_stems[in_rs] = sp_list

    out = {}
    for jkey, bud, n_top, cfg, (b_te, b_in, in_rs) in job_specs:
        s_te = _gen_corpus_from_stems(tr_l, ens_out, stems_out, bud, 0.0, 0.0, te_l, folios, b_te + sp_i * 29, cfg, n_topics=n_top)
        s_tr = []
        for isp_i, itr_l, ival_l, ens_i, st_i in inner_stems[in_rs]:
            s_tr.extend(_gen_corpus_from_stems(itr_l, ens_i, st_i, bud, 0.0, 0.0, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, cfg, n_topics=n_top))
        out[jkey] = (tr_f, te_f, s_tr, s_te)
    return sp_i, out


def eval_s1_binary_vs_l1(split_pairs_s1, seed: int = 42) -> dict:
    out = {}
    for name, kw in [
        ("std", dict(sublinear_tf=True, use_idf=True, binary=False, norm="l2")),
        ("binary", dict(sublinear_tf=False, use_idf=False, binary=True, norm="l2")),
        ("l1", dict(sublinear_tf=False, use_idf=False, binary=False, norm="l1")),
    ]:
        yt, yp, ypr = [], [], []
        for tr_items, te_items in split_pairs_s1:
            tr_docs = [a84.extract_folio_features(fls, "char3") for fls, _ in tr_items]
            te_docs = [a84.extract_folio_features(fls, "char3") for fls, _ in te_items]
            tr_y = [y for _, y in tr_items]
            te_y = [y for _, y in te_items]
            vec = TfidfVectorizer(analyzer=lambda x: x, lowercase=False, min_df=3, **kw)
            Xtr = vec.fit_transform(tr_docs)
            Xte = vec.transform(te_docs)
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
            clf.fit(Xtr, tr_y)
            pr = clf.predict_proba(Xte)[:, 1]
            yt.extend(te_y)
            yp.extend((pr >= 0.5).astype(int).tolist())
            ypr.extend(pr.tolist())
        out[name] = (100.0 * accuracy_score(yt, yp), float(roc_auc_score(yt, ypr)))
    return out


def compute_s1_trigram_dispersion(r_map: dict, s_map: dict, s1_fols: list[str], trigrams: list[str]) -> dict:
    def _folio_c3(fls):
        c = Counter()
        for ln in fls:
            for w in ln["words"]:
                sw = f"^{w}$"
                for i in range(len(sw) - 2):
                    c[sw[i : i + 3]] += 1
        return c

    r_c3 = {f: _folio_c3(r_map[f]) for f in s1_fols}
    s_c3 = {f: _folio_c3(s_map[f]) for f in s1_fols}
    per_tg = {}
    ddfs, fano_r, fano_s = [], [], []
    for tg in trigrams:
        rv = np.array([r_c3[f].get(tg, 0) for f in s1_fols], dtype=float)
        sv = np.array([s_c3[f].get(tg, 0) for f in s1_fols], dtype=float)
        rdf = int((rv > 0).sum())
        sdf = int((sv > 0).sum())
        ddf = sdf - rdf
        rf = float(rv.var() / max(rv.mean(), 1e-12))
        sf = float(sv.var() / max(sv.mean(), 1e-12))
        per_tg[tg] = (rdf, sdf, ddf, rf, sf)
        ddfs.append(ddf)
        fano_r.append(rf)
        fano_s.append(sf)
    return {
        "mean_ddf": float(np.mean(ddfs)),
        "mean_abs_ddf": float(np.mean(np.abs(ddfs))),
        "mean_fano_r": float(np.mean(fano_r)),
        "mean_fano_s": float(np.mean(fano_s)),
        "per_tg": per_tg,
    }


def eval_full_suite(split_pairs, s1_fols, s2_fols, s3_fols) -> dict:
    res = {}
    for m in ("combined", "char3", "word", "word_bigram"):
        ev = a84.eval_detailed_oof(split_pairs, m, seed=SEED)
        res[m] = (ev["acc"], ev["auc"])
    for tag, fset in [("S1", s1_fols), ("S2", s2_fols), ("S3", s3_fols)]:
        sub = a84.filter_splits_by_folios(split_pairs, fset)
        ev_c = a84.eval_detailed_oof(sub, "combined", seed=SEED)
        ev_3 = a84.eval_detailed_oof(sub, "char3", seed=SEED)
        res[f"{tag}_comb"] = (ev_c["acc"], ev_c["auc"])
        res[f"{tag}_c3"] = (ev_3["acc"], ev_3["auc"])
    return res


def main() -> None:
    t0 = time.time()
    print("=" * 104)
    print("Phase v8.5 Block A: Scribe-1 Folio Overdispersion (Latent Folio Topics + Word Polya Urn) & Dante Gate")
    print("=" * 104)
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
    s1_list = sorted(s1_fols)
    gkf_folds = [([b_fols[i] for i in tri], [b_fols[i] for i in tei]) for tri, tei in GroupKFold(n_splits=5).split(b_fols, groups=q_groups)]

    # -------------------------------------------------------------------------
    # [A.0] KRAFT, SAMPLE=SCORE IDENTITY & ACTIVE POISON-CANARY CHECK
    # -------------------------------------------------------------------------
    print("\n" + "=" * 104)
    print("[A.0] KRAFT NORMALIZATION, SAMPLE=SCORE IDENTITY & ACTIVE POISON-CANARY CHECK")
    print("=" * 104)
    s2_lines = [ln for ln in body_lines if ln["hand"] == "2"]
    stem_chk = b83._prepare_pruner_stem(s2_lines, decomp_fn=None)
    sg_chk = b83._slice_stem_to_budget(stem_chk, 2186)
    vocab_chk = [w for w, _ in Counter(w for ln in s2_lines for w in ln["words"]).most_common(400)]
    cfg_chk = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False)
    id_res = cdm.verify_kraft_and_identity(sg_chk, vocab_chk, cfg_chk, n_draws=6000)
    print(f"  Kraft sum t=2 (top-400 S2) = {id_res['kraft_sum_t2']:.4f} (<=1.0: {id_res['kraft_ok']}) | "
          f"MC max|err| top-15 = {id_res['mc_max_abs_err_top15']:.4f} (ok: {id_res['mc_ok']})")
    assert id_res["kraft_ok"] and id_res["mc_ok"]

    tr_f0, te_f0 = gkf_folds[0]
    te_set0 = set(te_f0)
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr_f0)]
    te_l0 = [ln for ln in body_lines if ln["folio"] in te_set0]
    poison_body = []
    for ln in body_lines:
        if ln["folio"] in te_set0:
            d = dict(ln)
            d["words"] = ["qokedy" if (i % 2 == 0) else "daiin" for i in range(len(ln["words"]))]
            poison_body.append(d)
        else:
            poison_body.append(ln)
    ens_c, st_c = b83._build_stem_lookup(tr_l0, decomp_fn=None)
    ens_p, st_p = b83._build_stem_lookup([ln for ln in poison_body if ln["folio"] in set(tr_f0)], decomp_fn=None)
    gen_c = _gen_corpus_from_stems(tr_l0, ens_c, st_c, 2186, 0.0, 0.0, te_l0, folios, 1001, cfg_chk, n_topics=6)
    gen_p = _gen_corpus_from_stems([ln for ln in poison_body if ln["folio"] in set(tr_f0)], ens_p, st_p, 2186, 0.0, 0.0,
                                   [ln for ln in poison_body if ln["folio"] in te_set0], folios, 1001, cfg_chk, n_topics=6)
    tok_c = [w for ln in gen_c for w in ln["words"]]
    tok_p = [w for ln in gen_p for w in ln["words"]]
    same = sum(1 for a, b in zip(tok_c, tok_p) if a == b)
    print(f"  Active Poison-Canary (Fold 0, K=6 topics + alpha_w=200): {same}/{len(tok_c)} ({100.0 * same / len(tok_c):.3f}% bit-identical)")
    assert same == len(tok_c)

    # -------------------------------------------------------------------------
    # [A.1] SEED-0 ABLATION SWEEP (@ <= 2,186) + 3-SEED MAIN VERIFICATION (@ 2186 & 4493)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 104)
    print("[A.1] SEED-0 ABLATION SWEEP ON QUIRE-DISJOINT GKF(5) (@ <= 2,186)")
    print("=" * 104)
    cfg_map = {n: (nt, c) for n, nt, c in CONFIGS_ABLATION}
    selected_2186 = ["A0_base", "A1_word_250", "A3_unif_K6_w200", "A3_unif_K6_l02"]
    selected_4493 = ["A0_base", "A3_unif_K6_w200", "A3_unif_K6_l02"]

    job_specs_all = []
    # Seed-0 full ablation at 2186
    for cname, n_top, cfg in CONFIGS_ABLATION:
        job_specs_all.append((f"{cname}_2186_s0", 2186, n_top, cfg, THREE_SEEDS_GKF[0]))
    # Seeds 1..2 for selected at 2186, and Seeds 0..2 for selected at 4493
    for cname in selected_2186:
        n_top, cfg = cfg_map[cname]
        for si in (1, 2):
            job_specs_all.append((f"{cname}_2186_s{si}", 2186, n_top, cfg, THREE_SEEDS_GKF[si]))
    for cname in selected_4493:
        n_top, cfg = cfg_map[cname]
        for si in (0, 1, 2):
            job_specs_all.append((f"{cname}_4493_s{si}", 4493, n_top, cfg, THREE_SEEDS_GKF[si]))

    tasks = [(sp_i, tr_f, te_f, body_lines, folios, job_specs_all) for sp_i, (tr_f, te_f) in enumerate(gkf_folds)]
    fold_out = defaultdict(list)
    with ProcessPoolExecutor(max_workers=2) as ex:
        for sp_i, out_d in ex.map(_worker_voynich_fold, tasks):
            for k, v in out_d.items():
                fold_out[k].append((sp_i, v))

    def _to_splits(key_name):
        items = sorted(fold_out[key_name], key=lambda x: x[0])
        sp, s_oof = [], {}
        for _, (tr_f, te_f, s_tr, s_te) in items:
            s_tr_m, s_te_m = group_lines_by_folio(s_tr), group_lines_by_folio(s_te)
            s_oof.update(s_te_m)
            tr_it = [(r_map[f], 1) for f in tr_f] + [(s_tr_m[f], 0) for f in tr_f]
            te_it = [(r_map[f], 1) for f in te_f] + [(s_te_m[f], 0) for f in te_f]
            sp.append((tr_it, te_it))
        return sp, s_oof

    print(f"{'Config':<17} {'Bud':>4} | {'ALL_cb':>6} {'ALL_c3':>6} {'word':>6} {'wbi':>6} | {'S1_c3':>6} {'S1_AUC':>6} {'S1_cb':>6} | {'S2_cb':>6} {'S3_cb':>6} | {'dDF22':>6} {'FanoS':>5}")
    print("-" * 118)
    s0_cache = {}
    for cname, _, _ in CONFIGS_ABLATION:
        jk = f"{cname}_2186_s0"
        sp, s_oof = _to_splits(jk)
        ev = eval_full_suite(sp, s1_fols, s2_fols, s3_fols)
        disp = compute_s1_trigram_dispersion(r_map, s_oof, s1_list, TOP22_SYN_PLUS_S1)
        s0_cache[jk] = (ev, disp, sp, s_oof)
        print(f"{cname:<17} {2186:>4} | {ev['combined'][0]:5.1f}% {ev['char3'][0]:5.1f}% {ev['word'][0]:5.1f}% {ev['word_bigram'][0]:5.1f}% | "
              f"{ev['S1_c3'][0]:5.1f}% {ev['S1_c3'][1]:6.3f} {ev['S1_comb'][0]:5.1f}% | "
              f"{ev['S2_comb'][0]:5.1f}% {ev['S3_comb'][0]:5.1f}% | {disp['mean_ddf']:+5.1f}f {disp['mean_fano_s']:5.2f}")

    # -------------------------------------------------------------------------
    # [A.2] S1 MECHANISM ANATOMY: BINARY vs L1 AUC & TOP-8 TRIGRAMS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 104)
    print("[A.2] S1 MECHANISM ANATOMY (@ <= 2,186, SEED-0): BINARY vs L1 AUC & KEY TRIGRAM DISPERSION")
    print("=" * 104)
    key_tgs = ["eod", "eol", "eor", "eey", "oda", "heo", "^sa", "oke"]
    for cname in ("A0_base", "A0_unif_base", "A1_word_250", "A3_unif_K6_w200", "A3_unif_K6_l02", "A4_wav_K4_w200"):
        ev, disp, sp, _ = s0_cache[f"{cname}_2186_s0"]
        sub_s1 = a84.filter_splits_by_folios(sp, s1_fols)
        bl = eval_s1_binary_vs_l1(sub_s1, seed=SEED)
        print(f"  {cname:<16}: Std={bl['std'][0]:5.1f}% (AUC {bl['std'][1]:.3f}) | "
              f"Binary={bl['binary'][0]:5.1f}% (AUC {bl['binary'][1]:.3f}) | "
              f"L1={bl['l1'][0]:5.1f}% (AUC {bl['l1'][1]:.3f}) | "
              f"Top22 dDF={disp['mean_ddf']:+5.1f}f (|dDF|={disp['mean_abs_ddf']:.1f}f), Fano R={disp['mean_fano_r']:.2f} vs S={disp['mean_fano_s']:.2f}")
        tg_str = " ".join(f"{tg}:{disp['per_tg'][tg][2]:+d}f({disp['per_tg'][tg][4]:.1f})" for tg in key_tgs)
        print(f"                    Key dDF(FanoS): {tg_str}")

    # -------------------------------------------------------------------------
    # [A.3] 3-SEED QUIRE-DISJOINT GKF(5) MAIN VERIFICATION (@ 2,186 & @ 4,493)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 104)
    print("[A.3] 3-SEED QUIRE-DISJOINT GKF(5) MAIN VERIFICATION (@ <= 2,186 and @ <= 4,493)")
    print("=" * 104)
    print(f"{'Config':<17} {'Bud':>4} | {'ALL_comb (3s)':>14} {'ALL_c3 (3s)':>13} | {'S1_c3 (3s)':>13} {'S1_AUC (3s)':>13} {'S1_cb (3s)':>13} | {'dDF22':>6} {'FanoS':>5}")
    print("-" * 118)
    for bud, sel_list in [(2186, selected_2186), (4493, selected_4493)]:
        for cname in sel_list:
            evs, disps = [], []
            for si in (0, 1, 2):
                jk = f"{cname}_{bud}_s{si}"
                if jk in s0_cache:
                    ev, disp = s0_cache[jk][0], s0_cache[jk][1]
                else:
                    sp, s_oof = _to_splits(jk)
                    ev = eval_full_suite(sp, s1_fols, s2_fols, s3_fols)
                    disp = compute_s1_trigram_dispersion(r_map, s_oof, s1_list, TOP22_SYN_PLUS_S1)
                evs.append(ev)
                disps.append(disp)
            def _ms(arr):
                return float(np.mean(arr)), float(np.std(arr))
            ac_m, ac_s = _ms([e["combined"][0] for e in evs])
            a3_m, a3_s = _ms([e["char3"][0] for e in evs])
            s13_m, s13_s = _ms([e["S1_c3"][0] for e in evs])
            s1a_m, s1a_s = _ms([e["S1_c3"][1] for e in evs])
            s1c_m, s1c_s = _ms([e["S1_comb"][0] for e in evs])
            ddf_m = float(np.mean([d["mean_ddf"] for d in disps]))
            fano_m = float(np.mean([d["mean_fano_s"] for d in disps]))
            print(f"{cname:<17} {bud:>4} | {ac_m:5.1f}±{ac_s:4.1f}%   {a3_m:5.1f}±{a3_s:4.1f}%  | "
                  f"{s13_m:5.1f}±{s13_s:4.1f}%  {s1a_m:5.3f}±{s1a_s:5.3f}  {s1c_m:5.1f}±{s1c_s:4.1f}%  | {ddf_m:+5.1f}f {fano_m:5.2f}")

    # Note: [A.4] Clean Dante Italian 3-seed gate is executed in standalone
    # `scripts/analysis/analyze_v8_5a_dante_gate.py` (to stay comfortably under 600s per script).

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
