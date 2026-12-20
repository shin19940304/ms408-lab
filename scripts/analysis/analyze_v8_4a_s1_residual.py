#!/usr/bin/env python3
"""
Phase v8.4 Block A: Scribe-1 (Language A) & `char3` Residual Dissection
and Pre-Registered Falsification Tests for H1 (Lexical/Topic/Label),
H2 (Local Morphological/Spelling Deficit), and H3 (Inter-Quire Drift).

Pre-registered plan: `v8_4_experiment_plan.md` (Block A).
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
from scipy.spatial.distance import jensenshannon
from scipy.stats import mannwhitneyu, spearmanr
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
import analyze_v8_3b_frontier as b83
import audit_v8_2_carbon_review as a82
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = a82.THREE_SEEDS_GKF
BUDGETS = (4493, 2186)


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# =============================================================================
# 1. WORKER: GENERATE OOF FOLDS FOR BOTH GKF(5) AND KF(5)
# =============================================================================
def _worker_fold_gen(task):
    """Generates Compact-lambda @ 4493 and @ 2186 (Seed-0..2 for GKF, Seed-0 for KF) + S1-expanded diag."""
    tag, sp_i, tr_f, te_f, body_lines, folios, seeds_to_run, run_s1_expand = task
    tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_f)]
    te_l = [ln for ln in body_lines if ln["folio"] in set(te_f)]
    rs_out, ri_out = v81._cached_train_rhos(tr_l, folios)
    ens_out, stems_out = b83._build_stem_lookup(tr_l, decomp_fn=None)

    inner_stems = {}
    for in_rs in sorted({st[2] for st in seeds_to_run}):
        ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
        sp_list = []
        for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
            itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
            ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
            rs_i, ri_i = v81._cached_train_rhos(itr_l, folios)
            ens_i, st_i = b83._build_stem_lookup(itr_l, decomp_fn=None)
            sp_list.append((isp_i, ival_l, rs_i, ri_i, ens_i, st_i))
        inner_stems[in_rs] = sp_list

    out_by_key = {}
    for bud in BUDGETS:
        per_seed = []
        for b_te, b_in, in_rs in seeds_to_run:
            s_te, _ = b83._gen_from_stem_map(
                ens_out, stems_out, bud, rs_out, ri_out, te_l, folios, b_te + sp_i * 29, True, True
            )
            s_tr = []
            for isp_i, ival_l, rs_i, ri_i, ens_i, st_i in inner_stems[in_rs]:
                s_in, _ = b83._gen_from_stem_map(
                    ens_i, st_i, bud, rs_i, ri_i, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, True, True
                )
                s_tr.extend(s_in)
            per_seed.append((tr_f, te_f, s_tr, s_te, rs_out, ri_out))
        out_by_key[f"{tag}_lam_{bud}"] = per_seed

    # Diagnostic H2-c: S1 Morphological Expansion (Train-Only, K=350, B=75, T=200, unpruned on S1)
    if run_s1_expand:
        b_te0, b_in0, in_rs0 = seeds_to_run[0]
        def _gen_s1_exp(tr_sub, te_sub, rs_v, ri_v, sd_val):
            by_pri = defaultdict(list)
            by_hl = defaultdict(list)
            by_l = defaultdict(list)
            for ln in tr_sub:
                by_pri[v63._cond_key(ln, "HLI")].append(ln)
                by_hl[(ln["hand"], ln["lang"])].append(ln)
                if ln["lang"]:
                    by_l[ln["lang"]].append(ln)
            sg_cache = {}
            by_f = defaultdict(list)
            for ln in te_sub:
                by_f[ln["folio"]].append(ln)
            f_ord = sorted(by_f.keys(), key=lambda f: (folios[f].get("quire") or "Z", folios[f].get("bifolio") or f, v72._folio_sort_key(f)))
            wrng = np.random.default_rng(sd_val * 1009 + 7919)
            z_st = {fk: float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
            pq, ps = None, None
            gen_by_f = {}
            for idx_f, f in enumerate(f_ord):
                fls = by_f[f]
                ln0 = fls[0]
                pk = v63._cond_key(ln0, "HLI")
                hlk = (ln0["hand"], ln0["lang"])
                if len(by_pri.get(pk, ())) >= 40:
                    sk, ls = ("pri", pk), by_pri[pk]
                elif len(by_hl.get(hlk, ())) >= 40:
                    sk, ls = ("hl", hlk), by_hl[hlk]
                elif ln0["lang"] and len(by_l.get(ln0["lang"], ())) >= 40:
                    sk, ls = ("l", ln0["lang"]), by_l[ln0["lang"]]
                else:
                    sk, ls = ("all",), tr_sub
                if sk not in sg_cache:
                    if ln0["hand"] == "1":
                        sg_cache[sk] = v82.build_c12v4_params(
                            ls, k_lex=350, b_parts=75, n_templates=200, mode="compact_4k5", fix_p1_bal=False
                        )
                    else:
                        st = b83._prepare_pruner_stem(ls, decomp_fn=None)
                        sg_cache[sk] = b83._slice_stem_to_budget(st, 4493)
                sg = sg_cache[sk]
                wp = sg["wave_params"]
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
                gen_by_f[f] = v82.gen_c12v4_folio(sg, fls, seed=sd_val * 1009 + idx_f, wave_mults=wm, apply_voynich_gal=True)
            out = []
            for f in sorted(by_f.keys(), key=v72._folio_sort_key):
                out.extend(gen_by_f[f])
            return out

        s_te_e = _gen_s1_exp(tr_l, te_l, rs_out, ri_out, b_te0 + sp_i * 29)
        s_tr_e = []
        ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs0 + sp_i)
        for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
            itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
            ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
            rs_i, ri_i = v81._cached_train_rhos(itr_l, folios)
            s_tr_e.extend(_gen_s1_exp(itr_l, ival_l, rs_i, ri_i, b_in0 + sp_i * 97 + isp_i * 13))
        out_by_key[f"{tag}_s1_exp"] = [(tr_f, te_f, s_tr_e, s_te_e, rs_out, ri_out)]

    return tag, sp_i, out_by_key


# =============================================================================
# 2. DETAILED OOF DISCRIMINATOR & FEATURE / FOLIO EXTRACTOR
# =============================================================================
def eval_detailed_oof(split_pairs, mode: str, seed: int = 42, exclude_feats: set[str] | None = None):
    """
    Runs the exact v8.x TF-IDF + L2 LogisticRegression discriminator and returns:
      - acc, auc, paired_acc
      - per_folio: dict[folio] -> {p_real, p_syn, margin, paired_hit, fold_i}
      - feat_stats: list of dicts sorted by |mean_coef| (coef, sign_pos, sign_neg, n_folds_present)
    """
    min_df = 3 if mode == "char3" else 2
    y_true_all, y_prob_all = [], []
    per_folio = defaultdict(dict)
    coef_folds = defaultdict(list)
    n_sp = len(split_pairs)

    for fi, (tr_items, te_items) in enumerate(split_pairs):
        if exclude_feats:
            tr_docs = [[t for t in extract_folio_features(fls, mode) if t not in exclude_feats] for fls, _ in tr_items]
            te_docs = [[t for t in extract_folio_features(fls, mode) if t not in exclude_feats] for fls, _ in te_items]
        else:
            tr_docs = [extract_folio_features(fls, mode) for fls, _ in tr_items]
            te_docs = [extract_folio_features(fls, mode) for fls, _ in te_items]
        tr_y = [y for _, y in tr_items]
        te_y = [y for _, y in te_items]

        vec = TfidfVectorizer(analyzer=lambda x: x, lowercase=False, min_df=min_df, sublinear_tf=True)
        X_tr = vec.fit_transform(tr_docs)
        X_te = vec.transform(te_docs)
        fnames = list(vec.get_feature_names_out())

        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(X_tr, tr_y)
        probs = clf.predict_proba(X_te)[:, 1]
        y_true_all.extend(te_y)
        y_prob_all.extend(probs.tolist())

        for (fls, y), p in zip(te_items, probs):
            fol = fls[0]["folio"]
            per_folio[fol]["fold"] = fi
            if y == 1:
                per_folio[fol]["p_real"] = float(p)
            else:
                per_folio[fol]["p_syn"] = float(p)

        coefs = clf.coef_[0]
        for fname, c in zip(fnames, coefs):
            coef_folds[fname].append(float(c))

    paired_hits = []
    for fol, d in per_folio.items():
        if "p_real" in d and "p_syn" in d:
            d["margin"] = d["p_real"] - d["p_syn"]
            d["paired_hit"] = 1 if d["p_real"] > d["p_syn"] else 0
            paired_hits.append(d["paired_hit"])

    feat_stats = []
    for fname, cs in coef_folds.items():
        # Average over all n_sp folds (0 where absent)
        mean_c = sum(cs) / n_sp
        n_pos = sum(1 for c in cs if c > 0)
        n_neg = sum(1 for c in cs if c < 0)
        dom_cons = max(n_pos, n_neg)
        feat_stats.append({
            "feat": fname,
            "mean_coef": mean_c,
            "abs_coef": abs(mean_c),
            "sign_cons": dom_cons,
            "n_folds": n_sp,
            "dir": "REAL+" if mean_c > 0 else "SYN+",
        })
    feat_stats.sort(key=lambda x: -x["abs_coef"])

    acc = accuracy_score(y_true_all, [1 if p >= 0.5 else 0 for p in y_prob_all]) * 100.0
    auc = roc_auc_score(y_true_all, y_prob_all)
    paired_acc = (sum(paired_hits) / len(paired_hits) * 100.0) if paired_hits else 0.0
    return {
        "acc": acc,
        "auc": auc,
        "paired_acc": paired_acc,
        "per_folio": dict(per_folio),
        "feat_stats": feat_stats,
    }


def filter_splits_by_folios(split_pairs, keep_folios: set[str]):
    out = []
    for tr_it, te_it in split_pairs:
        tr_h = [(fls, y) for fls, y in tr_it if fls[0]["folio"] in keep_folios]
        te_h = [(fls, y) for fls, y in te_it if fls[0]["folio"] in keep_folios]
        if len(te_h) >= 4 and len(tr_h) >= 10:
            out.append((tr_h, te_h))
    return out


def transform_folio_lines(fls, mode: str, label_words_by_folio: dict, low_df_words: set[str]):
    """Applies counterfactual H1 token filtering to both real and synthetic folio lines identically."""
    fol = fls[0]["folio"]
    lbl_ws = label_words_by_folio.get(fol, set())
    seen = set()
    new_fls = []
    for ln in fls:
        ws = ln["words"]
        if mode == "no_label":
            nws = [w for w in ws if w not in lbl_ws]
        elif mode == "no_burst":
            nws = []
            for w in ws:
                if w not in seen:
                    seen.add(w)
                    nws.append(w)
        elif mode == "no_lowdf":
            nws = [w for w in ws if w not in low_df_words]
        else:
            nws = list(ws)
        d = dict(ln)
        d["words"] = nws
        new_fls.append(d)
    return new_fls


def transform_splits(split_pairs, mode: str, label_words_by_folio: dict, low_df_words: set[str]):
    out = []
    for tr_it, te_it in split_pairs:
        tr_n = [(transform_folio_lines(fls, mode, label_words_by_folio, low_df_words), y) for fls, y in tr_it]
        te_n = [(transform_folio_lines(fls, mode, label_words_by_folio, low_df_words), y) for fls, y in te_it]
        out.append((tr_n, te_n))
    return out


def char3_counter_and_examples(lines):
    c3_cnt = Counter()
    c3_words = defaultdict(Counter)
    n_tok = 0
    for ln in lines:
        for w in ln["words"]:
            n_tok += 1
            sw = f"^{w}$"
            for i in range(len(sw) - 2):
                g = f"c3:{sw[i:i + 3]}"
                c3_cnt[g] += 1
                c3_words[g][w] += 1
    return c3_cnt, c3_words, n_tok


def classify_c3_pos(feat: str) -> str:
    s = feat[3:] if feat.startswith("c3:") else feat
    if s.startswith("^") and s.endswith("$"):
        return "whole"
    if s.startswith("^"):
        return "init"
    if s.endswith("$"):
        return "final"
    return "mid"


def char3_jsd(lines_a, lines_b) -> float:
    ca, _, _ = char3_counter_and_examples(lines_a)
    cb, _, _ = char3_counter_and_examples(lines_b)
    vocab = sorted(set(ca.keys()) | set(cb.keys()))
    if not vocab:
        return 0.0
    pa = np.array([ca[k] for k in vocab], dtype=float)
    pb = np.array([cb[k] for k in vocab], dtype=float)
    pa /= pa.sum()
    pb /= pb.sum()
    return float(jensenshannon(pa, pb, base=2.0) ** 2)  # JSD in bits


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    t0 = time.time()
    print("=" * 118)
    print("PHASE v8.4 BLOCK A: SCRIBE-1 (LANG A) & `char3` RESIDUAL DISSECTION + H1/H2/H3 FALSIFICATION TESTS")
    print("=" * 118)
    print(f"Environment : Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Determinism : SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED', 'UNSET')} | GKF(5) Seeds = {THREE_SEEDS_GKF} | workers = 2")

    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256
    print(f"ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")

    folios, folio_order, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    r_map = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map.keys())
    q_groups = [r_map[f][0]["quire"] or "UNK" for f in b_fols]

    # Collect all label words per folio from all_loci (subtypes starting with 'L')
    label_words_by_folio = defaultdict(set)
    for ln in all_loci:
        if ln.get("subtype", "").startswith("L"):
            for w in ln["words"]:
                label_words_by_folio[ln["folio"]].add(w)

    s1_fols = {f for f in b_fols if r_map[f][0]["hand"] == "1"}
    s2_fols = {f for f in b_fols if r_map[f][0]["hand"] == "2"}
    s3_fols = {f for f in b_fols if r_map[f][0]["hand"] == "3"}

    # Folio document frequency for H1 low-DF test (computed on real corpus for descriptive/ablation check)
    word_df = Counter()
    for f, fls in r_map.items():
        for w in {w for ln in fls for w in ln["words"]}:
            word_df[w] += 1
    low_df_words = {w for w, c in word_df.items() if c <= 2}

    print(f"Canonical P_body : {len(body_lines)} lines, {sum(len(x['words']) for x in body_lines)} tokens, {len(b_fols)} folios")
    print(f"Scribe counts    : S1={len(s1_fols)} fols, S2={len(s2_fols)} fols, S3={len(s3_fols)} fols | Label folios={len(label_words_by_folio)}")

    # Build GKF(5) (Quire-Disjoint) and KF(5) (Folio-Random) splits
    gkf_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(GroupKFold(n_splits=5).split(b_fols, groups=q_groups))
    ]
    kf_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(KFold(n_splits=5, shuffle=True, random_state=SEED).split(b_fols))
    ]

    # -------------------------------------------------------------------------
    # [A.0] ACTIVE HELD-OUT POISON-CANARY ZERO-LEAKAGE PROOF
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("[A.0] ACTIVE HELD-OUT POISON-CANARY ZERO-LEAKAGE CHECK (`Compact-lambda @ <= 4,493`, Fold 0)")
    print("=" * 118)
    sp0, tr_f0, te_f0 = gkf_folds[0]
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr_f0)]
    te_l0 = [ln for ln in body_lines if ln["folio"] in set(te_f0)]
    te_l0_poison = []
    for ln in te_l0:
        d = dict(ln)
        d["words"] = ["qokedy" if i % 2 == 0 else "daiin" for i in range(len(ln["words"]))]
        te_l0_poison.append(d)
    rs0, ri0 = v81._cached_train_rhos(tr_l0, folios)
    ens0, st0 = b83._build_stem_lookup(tr_l0, decomp_fn=None)
    s_clean, _ = b83._gen_from_stem_map(ens0, st0, 4493, rs0, ri0, te_l0, folios, THREE_SEEDS_GKF[0][0], True, True)
    s_poison, _ = b83._gen_from_stem_map(ens0, st0, 4493, rs0, ri0, te_l0_poison, folios, THREE_SEEDS_GKF[0][0], True, True)
    tok_clean = [w for ln in s_clean for w in ln["words"]]
    tok_poison = [w for ln in s_poison for w in ln["words"]]
    n_eq = sum(1 for a, b in zip(tok_clean, tok_poison) if a == b)
    assert n_eq == len(tok_clean) and len(tok_clean) == len(tok_poison)
    print(f"  Poison-Canary Result: {n_eq} / {len(tok_clean)} ({100.0 * n_eq / len(tok_clean):.3f}%) BIT-IDENTICAL -> ZERO LEAKAGE VERIFIED")

    # -------------------------------------------------------------------------
    # GENERATE ALL GKF(5) (3-seed) & KF(5) (Seed-0) + S1-EXPANSION IN PARALLEL
    # -------------------------------------------------------------------------
    tasks = []
    for sp_i, tr_f, te_f in gkf_folds:
        tasks.append(("gkf", sp_i, tr_f, te_f, body_lines, folios, THREE_SEEDS_GKF, True))
    for sp_i, tr_f, te_f in kf_folds:
        tasks.append(("kf", sp_i, tr_f, te_f, body_lines, folios, [THREE_SEEDS_GKF[0]], True))

    fold_res = defaultdict(lambda: [None] * 5)
    with ProcessPoolExecutor(max_workers=2) as ex:
        for tag, sp_i, out_d in ex.map(_worker_fold_gen, tasks):
            for k, val in out_d.items():
                fold_res[k][sp_i] = val

    fol_order_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in body_lines))}

    def _pack_for_key(key: str, seed_idx: int = 0):
        flist = [fold_res[key][i][seed_idx] for i in range(5)]
        return v82._pack_splits(flist, r_map, fol_order_idx)

    # -------------------------------------------------------------------------
    # [A.1] ANCHOR REPRODUCTION: OVERALL & PER-SCRIBE (GKF(5) 3-SEED & SEED-0)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("[A.1] ANCHOR REPRODUCTION: OVERALL & PER-SCRIBE ACCURACY (`Compact-lambda @ 4,493` & `@ 2,186`, GKF(5))")
    print("=" * 118)
    for bud in BUDGETS:
        key = f"gkf_lam_{bud}"
        s_comb, s_c3, s_w, s_bi, s_auc = [], [], [], [], []
        sc_by_h = {h: defaultdict(list) for h in ("1", "2", "3")}
        for si in range(3):
            sp_s, oof_s = _pack_for_key(key, si)
            m = v80._worker_eval_splits((sp_s, oof_s))
            s_comb.append(m["comb"])
            s_c3.append(m["char3"])
            s_w.append(m["word"])
            s_bi.append(m["bi"])
            s_auc.append(m["auc"])
            sc = v82.eval_single_scribes(sp_s, r_map, b_fols)
            for h in ("1", "2", "3"):
                for mk in ("comb", "char3", "word", "bi", "auc"):
                    sc_by_h[h][mk].append(sc[h][mk])
        print(f"  Compact-lambda @ <= {bud} (3-seed GKF(5)):")
        print(f"    ALL (204f) : comb={np.mean(s_comb):.1f}±{np.std(s_comb):.1f}% (s0={s_comb[0]:.1f}%) | char3={np.mean(s_c3):.1f}±{np.std(s_c3):.1f}% (s0={s_c3[0]:.1f}%) | word={np.mean(s_w):.1f}% | bi={np.mean(s_bi):.1f}% | AUC={np.mean(s_auc):.3f}")
        for h in ("1", "2", "3"):
            nf = len(s1_fols) if h == "1" else (len(s2_fols) if h == "2" else len(s3_fols))
            print(f"    Hand {h} ({nf:3d}f): comb={np.mean(sc_by_h[h]['comb']):.1f}±{np.std(sc_by_h[h]['comb']):.1f}% (s0={sc_by_h[h]['comb'][0]:.1f}%) | char3={np.mean(sc_by_h[h]['char3']):.1f}±{np.std(sc_by_h[h]['char3']):.1f}% (s0={sc_by_h[h]['char3'][0]:.1f}%) | word={np.mean(sc_by_h[h]['word']):.1f}% | bi={np.mean(sc_by_h[h]['bi']):.1f}% | AUC={np.mean(sc_by_h[h]['auc']):.3f}")

    # Detailed Seed-0 OOF for @4493 (primary) and @2186 (frontier)
    sp_4493, oof_4493 = _pack_for_key("gkf_lam_4493", 0)
    sp_2186, oof_2186 = _pack_for_key("gkf_lam_2186", 0)
    sp_4493_s1 = filter_splits_by_folios(sp_4493, s1_fols)
    sp_2186_s1 = filter_splits_by_folios(sp_2186, s1_fols)

    det_all_c3 = eval_detailed_oof(sp_4493, "char3", SEED)
    det_all_cb = eval_detailed_oof(sp_4493, "combined", SEED)
    det_s1_c3 = eval_detailed_oof(sp_4493_s1, "char3", SEED)
    det_s1_cb = eval_detailed_oof(sp_4493_s1, "combined", SEED)

    det_2186_all_c3 = eval_detailed_oof(sp_2186, "char3", SEED)
    det_2186_s1_c3 = eval_detailed_oof(sp_2186_s1, "char3", SEED)

    # -------------------------------------------------------------------------
    # [A.2] TOP-30 DISCRIMINATIVE `char3` FEATURES & MOST DETECTABLE S1 FOLIOS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("[A.2a] TOP-30 DISCRIMINATIVE `char3` FEATURES — OVERALL 204 FOLIOS (`Compact-lambda @ <= 4,493`, Seed-0 GKF(5))")
    print("=" * 118)
    real_c3_all, real_w_all, n_real_all = char3_counter_and_examples(body_lines)
    syn_c3_all, syn_w_all, n_syn_all = char3_counter_and_examples(oof_4493)
    top30_all = det_all_c3["feat_stats"][:30]
    n_cons4_all = sum(1 for x in top30_all if x["sign_cons"] >= 4)
    n_real_dir_all = sum(1 for x in top30_all if x["dir"] == "REAL+")
    print(f"  Overall char3: acc={det_all_c3['acc']:.1f}%, paired={det_all_c3['paired_acc']:.1f}%, AUC={det_all_c3['auc']:.3f} | Top-30 sign consistency >=4/5: {n_cons4_all}/30 ({100*n_cons4_all/30:.1f}%) | REAL+={n_real_dir_all}, SYN+={30-n_real_dir_all}")
    print(f"  {'Rk':>2s} {'char3':<9s} {'Pos':<5s} {'Dir':<5s} {'Coef':>7s} {'Cons':>4s} {'Real/10k':>8s} {'Syn/10k':>8s} {'Ratio':>6s}  Top Real Examples | Top Syn Examples")
    for idx, x in enumerate(top30_all, 1):
        f = x["feat"]
        rr = 1e4 * real_c3_all[f] / max(1, n_real_all)
        sr = 1e4 * syn_c3_all[f] / max(1, n_syn_all)
        rat = (rr + 0.01) / (sr + 0.01)
        rex = ",".join(w for w, _ in real_w_all[f].most_common(3))
        sex = ",".join(w for w, _ in syn_w_all[f].most_common(3))
        print(f"  {idx:2d} {f[3:]:<9s} {classify_c3_pos(f):<5s} {x['dir']:<5s} {x['mean_coef']:+7.3f} {x['sign_cons']}/5  {rr:8.1f} {sr:8.1f} {rat:6.2f}  {rex} | {sex}")

    print("\n" + "=" * 118)
    print("[A.2b] TOP-30 DISCRIMINATIVE `char3` FEATURES — SCRIBE-1 ONLY (112 FOLIOS, `Compact-lambda @ <= 4,493`, Seed-0 GKF(5))")
    print("=" * 118)
    s1_real_lines = [ln for ln in body_lines if ln["folio"] in s1_fols]
    s1_syn_lines = [ln for ln in oof_4493 if ln["folio"] in s1_fols]
    real_c3_s1, real_w_s1, n_real_s1 = char3_counter_and_examples(s1_real_lines)
    syn_c3_s1, syn_w_s1, n_syn_s1 = char3_counter_and_examples(s1_syn_lines)
    top30_s1 = det_s1_c3["feat_stats"][:30]
    n_cons4_s1 = sum(1 for x in top30_s1 if x["sign_cons"] >= 4)
    n_real_dir_s1 = sum(1 for x in top30_s1 if x["dir"] == "REAL+")
    overlap_top30 = len({x["feat"] for x in top30_all} & {x["feat"] for x in top30_s1})
    print(f"  S1 char3: acc={det_s1_c3['acc']:.1f}%, paired={det_s1_c3['paired_acc']:.1f}%, AUC={det_s1_c3['auc']:.3f} | Top-30 sign consistency >=4/5: {n_cons4_s1}/30 ({100*n_cons4_s1/30:.1f}%) | REAL+={n_real_dir_s1}, SYN+={30-n_real_dir_s1} | Overlap w/ All Top-30: {overlap_top30}/30")
    print(f"  {'Rk':>2s} {'char3':<9s} {'Pos':<5s} {'Dir':<5s} {'Coef':>7s} {'Cons':>4s} {'Real/10k':>8s} {'Syn/10k':>8s} {'Ratio':>6s}  Top Real Examples | Top Syn Examples")
    for idx, x in enumerate(top30_s1, 1):
        f = x["feat"]
        rr = 1e4 * real_c3_s1[f] / max(1, n_real_s1)
        sr = 1e4 * syn_c3_s1[f] / max(1, n_syn_s1)
        rat = (rr + 0.01) / (sr + 0.01)
        rex = ",".join(w for w, _ in real_w_s1[f].most_common(3))
        sex = ",".join(w for w, _ in syn_w_s1[f].most_common(3))
        print(f"  {idx:2d} {f[3:]:<9s} {classify_c3_pos(f):<5s} {x['dir']:<5s} {x['mean_coef']:+7.3f} {x['sign_cons']}/5  {rr:8.1f} {sr:8.1f} {rat:6.2f}  {rex} | {sex}")

    # Per-folio Scribe-1 table (Top-20 most detectable by combined margin + char3 margin)
    print("\n" + "=" * 118)
    print("[A.2c] MOST DETECTABLE SCRIBE-1 FOLIOS (TOP 20 BY S1-`combined` OOF MARGIN) & QUIRE/SECTION SUMMARY")
    print("=" * 118)
    s1_folio_rows = []
    # Precompute GKF(5) train-to-folio char3 JSD for H3-b
    fold_train_s1_lines = {}
    for sp_i, tr_f, te_f in gkf_folds:
        tr_set = set(tr_f)
        fold_train_s1_lines[sp_i] = [ln for ln in body_lines if ln["folio"] in tr_set and ln["folio"] in s1_fols]

    for f in sorted(s1_fols, key=v72._folio_sort_key):
        fls = r_map[f]
        ws = [w for ln in fls for w in ln["words"]]
        ntok = len(ws)
        ttr = len(set(ws)) / max(1, ntok)
        wc = Counter(ws)
        burst_rate = sum(c for c in wc.values() if c >= 2) / max(1, ntok)
        df1_rate = sum(1 for w in ws if word_df[w] == 1) / max(1, ntok)
        lbl_ws = label_words_by_folio.get(f, set())
        lbl_ov = sum(1 for w in ws if w in lbl_ws) / max(1, ntok)
        d_cb = det_s1_cb["per_folio"][f]
        d_c3 = det_s1_c3["per_folio"][f]
        d_all = det_all_c3["per_folio"][f]
        fi = d_cb["fold"]
        jsd_val = char3_jsd(fls, fold_train_s1_lines[fi])
        s1_folio_rows.append({
            "folio": f,
            "quire": fls[0]["quire"],
            "illus": fls[0]["illus"],
            "fold": fi,
            "n_tok": ntok,
            "ttr": ttr,
            "burst": burst_rate,
            "df1": df1_rate,
            "lbl_ov": lbl_ov,
            "jsd": jsd_val,
            "cb_margin": d_cb["margin"],
            "cb_pr": d_cb["p_real"],
            "cb_ps": d_cb["p_syn"],
            "c3_margin": d_c3["margin"],
            "all_c3_margin": d_all["margin"],
        })

    s1_folio_rows.sort(key=lambda r: -r["cb_margin"])
    print(f"  {'Rk':>2s} {'Folio':<6s} {'Q':<2s} {'Sec':<3s} {'Fold':>4s} {'Tok':>4s} {'cbMrg':>7s} {'c3Mrg':>7s} {'AllC3':>7s} {'TTR':>5s} {'Burst':>5s} {'DF1':>5s} {'LblOv':>5s} {'JSD':>6s}")
    for idx, r in enumerate(s1_folio_rows[:20], 1):
        print(f"  {idx:2d} {r['folio']:<6s} {r['quire']:<2s} {r['illus']:<3s} {r['fold']:4d} {r['n_tok']:4d} {r['cb_margin']:+7.3f} {r['c3_margin']:+7.3f} {r['all_c3_margin']:+7.3f} {r['ttr']:5.2f} {r['burst']:5.2f} {r['df1']:5.2f} {r['lbl_ov']:5.2f} {r['jsd']:6.3f}")

    # Quire-level summary for S1
    print("\n  Scribe-1 Quire-Level Breakdown (Binding Order):")
    print(f"  {'Quire':<5s} {'Sec':<6s} {'Fols':>4s} {'Tok':>5s} {'MeanTok':>7s} {'cbMrg':>7s} {'cbPair%':>8s} {'c3Mrg':>7s} {'c3Pair%':>8s} {'MeanJSD':>8s}")
    for q in ["A", "B", "C", "D", "E", "F", "G", "O", "Q", "S"]:
        qr = [r for r in s1_folio_rows if r["quire"] == q]
        secs = "/".join(sorted({r["illus"] for r in qr}))
        cb_p = 100.0 * sum(1 for r in qr if r["cb_margin"] > 0) / len(qr)
        c3_p = 100.0 * sum(1 for r in qr if r["c3_margin"] > 0) / len(qr)
        print(f"  {q:<5s} {secs:<6s} {len(qr):4d} {sum(r['n_tok'] for r in qr):5d} {np.mean([r['n_tok'] for r in qr]):7.1f} {np.mean([r['cb_margin'] for r in qr]):+7.3f} {cb_p:7.1f}% {np.mean([r['c3_margin'] for r in qr]):+7.3f} {c3_p:7.1f}% {np.mean([r['jsd'] for r in qr]):8.3f}")

    # -------------------------------------------------------------------------
    # [A.3] HYPOTHESIS H1 FALSIFICATION TESTS (LEXICAL / TOPIC / LABEL)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("[A.3] HYPOTHESIS H1 FALSIFICATION TESTS (LEXICAL BURST / LABEL OVERLAP / PAGE-SPECIFIC WORDS)")
    print("=" * 118)
    cb_m = np.array([r["cb_margin"] for r in s1_folio_rows])
    c3_m = np.array([r["c3_margin"] for r in s1_folio_rows])
    for col, label in [
        ("lbl_ov", "Same-folio label overlap rate"),
        ("df1", "Folio-exclusive word rate (DF=1)"),
        ("burst", "Within-folio repeat/burst rate"),
        ("ttr", "Type-Token Ratio (TTR)"),
        ("n_tok", "Folio token length"),
    ]:
        vals = np.array([r[col] for r in s1_folio_rows])
        r1, p1 = spearmanr(vals, cb_m)
        r2, p2 = spearmanr(vals, c3_m)
        top20_v = np.mean([r[col] for r in s1_folio_rows[:20]])
        bot20_v = np.mean([r[col] for r in s1_folio_rows[-20:]])
        u_stat, u_p = mannwhitneyu([r[col] for r in s1_folio_rows[:20]], [r[col] for r in s1_folio_rows[-20:]])
        print(f"  H1-a {label:<34s}: rho(cbMrg)={r1:+.3f} (p={p1:.4f}) | rho(c3Mrg)={r2:+.3f} (p={p2:.4f}) | Top20={top20_v:.3f} vs Bot20={bot20_v:.3f} (MW p={u_p:.4f})")

    # H1-b Counterfactual Ablations
    base_all_c3 = det_all_c3["acc"]
    base_all_cb = det_all_cb["acc"]
    base_s1_c3 = det_s1_c3["acc"]
    base_s1_cb = det_s1_cb["acc"]
    print("\n  H1-b Counterfactual Token-Masking Ablations (`Compact-lambda @ <= 4,493`, Seed-0 GKF(5)):")
    h1_max_red_s1 = 0.0
    h1_max_red_c3 = 0.0
    for abl_mode, desc in [
        ("no_label", "Mask same-folio label-shared words"),
        ("no_burst", "Deduplicate within-folio repeats (keep 1st only)"),
        ("no_lowdf", "Remove corpus-rare words (DF <= 2)"),
    ]:
        sp_all_abl = transform_splits(sp_4493, abl_mode, label_words_by_folio, low_df_words)
        sp_s1_abl = filter_splits_by_folios(sp_all_abl, s1_fols)
        m_all_c3 = eval_detailed_oof(sp_all_abl, "char3", SEED)
        m_all_cb = eval_detailed_oof(sp_all_abl, "combined", SEED)
        m_s1_c3 = eval_detailed_oof(sp_s1_abl, "char3", SEED)
        m_s1_cb = eval_detailed_oof(sp_s1_abl, "combined", SEED)
        d_c3 = m_all_c3["acc"] - base_all_c3
        d_s1 = m_s1_cb["acc"] - base_s1_cb
        red_c3 = -d_c3 / max(1e-6, base_all_c3 - 50.0) * 100.0
        red_s1 = -d_s1 / max(1e-6, base_s1_cb - 50.0) * 100.0
        h1_max_red_c3 = max(h1_max_red_c3, red_c3)
        h1_max_red_s1 = max(h1_max_red_s1, red_s1)
        print(f"    {desc:<50s} | ALL c3={m_all_c3['acc']:.1f}% ({d_c3:+.1f}pp, red={red_c3:+.1f}%) cb={m_all_cb['acc']:.1f}% | S1 c3={m_s1_c3['acc']:.1f}% cb={m_s1_cb['acc']:.1f}% ({d_s1:+.1f}pp, red={red_s1:+.1f}%)")

    # -------------------------------------------------------------------------
    # [A.4] HYPOTHESIS H2 FALSIFICATION TESTS (LOCAL MORPHOLOGY / SPELLING RULES)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("[A.4] HYPOTHESIS H2 FALSIFICATION TESTS (LOCAL SPELLING/MORPHOLOGY DEFICIT)")
    print("=" * 118)
    # H2-a: Decompose Top-30 S1 char3 errors by generator origin (lex vs template vs free assembly)
    s1_base_sg = b83._slice_stem_to_budget(b83._prepare_pruner_stem(s1_real_lines), 4493)
    s1_lex = {w for tbl in s1_base_sg["lex_tables"].values() for w in tbl["words"]}
    s1_allow_T = s1_base_sg["allow_T"]
    dfn = s1_base_sg["decomp_fn"]

    def _origin_split(lines, target_c3s):
        cnt = Counter()
        tot = 0
        for ln in lines:
            for w in ln["words"]:
                sw = f"^{w}$"
                gs = [f"c3:{sw[i:i + 3]}" for i in range(len(sw) - 2)]
                hits = sum(1 for g in gs if g in target_c3s)
                if hits == 0:
                    continue
                tot += hits
                if w in s1_lex:
                    cnt["lex_200"] += hits
                else:
                    _, ms, _ = dfn(w)
                    if ms in s1_allow_T:
                        cnt["tmpl_80"] += hits
                    else:
                        cnt["free_asm"] += hits
        return cnt, tot

    top30_s1_set = {x["feat"] for x in top30_s1}
    top30_all_set = {x["feat"] for x in top30_all}
    orig_real, tot_or = _origin_split(s1_real_lines, top30_s1_set)
    orig_syn, tot_os = _origin_split(s1_syn_lines, top30_s1_set)
    print(f"  H2-a Top-30 S1 char3 occurrences by generator path:")
    print(f"    REAL S1 ({tot_or:5d} hits): lex_200={100*orig_real['lex_200']/max(1,tot_or):.1f}% | tmpl_80={100*orig_real['tmpl_80']/max(1,tot_or):.1f}% | free_asm={100*orig_real['free_asm']/max(1,tot_or):.1f}%")
    print(f"    SYN  S1 ({tot_os:5d} hits): lex_200={100*orig_syn['lex_200']/max(1,tot_os):.1f}% | tmpl_80={100*orig_syn['tmpl_80']/max(1,tot_os):.1f}% | free_asm={100*orig_syn['free_asm']/max(1,tot_os):.1f}%")
    # Also check how many of Top-30 S1 features are REAL+ vs SYN+ and position distribution
    pos_dist_all = Counter(classify_c3_pos(x["feat"]) for x in top30_all)
    pos_dist_s1 = Counter(classify_c3_pos(x["feat"]) for x in top30_s1)
    print(f"    Position dist (Top-30 ALL): {dict(pos_dist_all)} | (Top-30 S1): {dict(pos_dist_s1)}")

    # H2-b: Mask Top-30 char3 features from the discriminator
    m_all_drop30 = eval_detailed_oof(sp_4493, "char3", SEED, exclude_feats=top30_all_set)
    m_s1_drop30 = eval_detailed_oof(sp_4493_s1, "char3", SEED, exclude_feats=top30_s1_set)
    print(f"  H2-b Drop Top-30 char3 features from classifier:")
    print(f"    ALL char3: {base_all_c3:.1f}% -> {m_all_drop30['acc']:.1f}% ({m_all_drop30['acc']-base_all_c3:+.1f}pp, AUC {det_all_c3['auc']:.3f}->{m_all_drop30['auc']:.3f})")
    print(f"    S1  char3: {base_s1_c3:.1f}% -> {m_s1_drop30['acc']:.1f}% ({m_s1_drop30['acc']-base_s1_c3:+.1f}pp, AUC {det_s1_c3['auc']:.3f}->{m_s1_drop30['auc']:.3f})")

    # H2-c: S1 Morphological Expansion (K=350, T=200, unpruned on S1, Train-Only) under GKF(5) and KF(5)
    sp_gkf_exp, _ = _pack_for_key("gkf_s1_exp", 0)
    sp_kf_exp, _ = _pack_for_key("kf_s1_exp", 0)
    m_gkf_exp_all_c3 = eval_detailed_oof(sp_gkf_exp, "char3", SEED)
    m_gkf_exp_all_cb = eval_detailed_oof(sp_gkf_exp, "combined", SEED)
    m_gkf_exp_s1_c3 = eval_detailed_oof(filter_splits_by_folios(sp_gkf_exp, s1_fols), "char3", SEED)
    m_gkf_exp_s1_cb = eval_detailed_oof(filter_splits_by_folios(sp_gkf_exp, s1_fols), "combined", SEED)

    m_kf_exp_all_c3 = eval_detailed_oof(sp_kf_exp, "char3", SEED)
    m_kf_exp_s1_c3 = eval_detailed_oof(filter_splits_by_folios(sp_kf_exp, s1_fols), "char3", SEED)
    m_kf_exp_s1_cb = eval_detailed_oof(filter_splits_by_folios(sp_kf_exp, s1_fols), "combined", SEED)
    print(f"  H2-c Train-Only S1 Morphological Expansion (K=350, T=200, unpruned S1):")
    print(f"    GKF(5): ALL c3={m_gkf_exp_all_c3['acc']:.1f}% ({m_gkf_exp_all_c3['acc']-base_all_c3:+.1f}pp) cb={m_gkf_exp_all_cb['acc']:.1f}% | S1 c3={m_gkf_exp_s1_c3['acc']:.1f}% ({m_gkf_exp_s1_c3['acc']-base_s1_c3:+.1f}pp) cb={m_gkf_exp_s1_cb['acc']:.1f}% ({m_gkf_exp_s1_cb['acc']-base_s1_cb:+.1f}pp)")

    # -------------------------------------------------------------------------
    # [A.5] HYPOTHESIS H3 FALSIFICATION TESTS (INTER-QUIRE DRIFT: GKF(5) vs KF(5))
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("[A.5] HYPOTHESIS H3 FALSIFICATION TESTS (INTER-QUIRE DRIFT: QUIRE-DISJOINT GKF(5) vs FOLIO-RANDOM KF(5))")
    print("=" * 118)
    h3_deltas = {}
    for bud in BUDGETS:
        sp_g, oof_g = _pack_for_key(f"gkf_lam_{bud}", 0)
        sp_k, oof_k = _pack_for_key(f"kf_lam_{bud}", 0)
        mg = v80._worker_eval_splits((sp_g, oof_g))
        mk = v80._worker_eval_splits((sp_k, oof_k))
        scg = v82.eval_single_scribes(sp_g, r_map, b_fols)
        sck = v82.eval_single_scribes(sp_k, r_map, b_fols)
        h3_deltas[bud] = (mg, mk, scg, sck)
        print(f"  Compact-lambda @ <= {bud} (Seed-0):")
        print(f"    ALL  : GKF comb={mg['comb']:.1f}% c3={mg['char3']:.1f}% (AUC {mg['auc']:.3f}) -> KF comb={mk['comb']:.1f}% ({mk['comb']-mg['comb']:+.1f}pp) c3={mk['char3']:.1f}% ({mk['char3']-mg['char3']:+.1f}pp, AUC {mk['auc']:.3f})")
        for h in ("1", "2", "3"):
            print(f"    Hand {h}: GKF comb={scg[h]['comb']:.1f}% c3={scg[h]['char3']:.1f}% (AUC {scg[h]['auc']:.3f}) -> KF comb={sck[h]['comb']:.1f}% ({sck[h]['comb']-scg[h]['comb']:+.1f}pp) c3={sck[h]['char3']:.1f}% ({sck[h]['char3']-scg[h]['char3']:+.1f}pp, AUC {sck[h]['auc']:.3f})")
    print(f"  KF(5) + S1 Morphological Expansion: ALL c3={m_kf_exp_all_c3['acc']:.1f}% | S1 c3={m_kf_exp_s1_c3['acc']:.1f}% cb={m_kf_exp_s1_cb['acc']:.1f}%")

    # H3-b: Train-to-folio char3 JSD correlation & Early (A-G) vs Late (O,Q,S) / H vs P comparison
    jsd_vals = np.array([r["jsd"] for r in s1_folio_rows])
    r_jsd_cb, p_jsd_cb = spearmanr(jsd_vals, cb_m)
    r_jsd_c3, p_jsd_c3 = spearmanr(jsd_vals, c3_m)
    print(f"\n  H3-b Train-to-Folio char3 JSD vs OOF Margin (112 S1 folios):")
    print(f"    Spearman(JSD, S1 cb_margin) = {r_jsd_cb:+.3f} (p = {p_jsd_cb:.4g})")
    print(f"    Spearman(JSD, S1 c3_margin) = {r_jsd_c3:+.3f} (p = {p_jsd_c3:.4g})")

    early_r = [r for r in s1_folio_rows if r["quire"] in {"A", "B", "C", "D", "E", "F", "G"}]
    late_r = [r for r in s1_folio_rows if r["quire"] in {"O", "Q", "S"}]
    h_r = [r for r in s1_folio_rows if r["illus"] == "H"]
    p_r = [r for r in s1_folio_rows if r["illus"] == "P"]
    _, p_el = mannwhitneyu([r["cb_margin"] for r in early_r], [r["cb_margin"] for r in late_r])
    _, p_hp = mannwhitneyu([r["cb_margin"] for r in h_r], [r["cb_margin"] for r in p_r])
    print(f"    Early quires A-G ({len(early_r)}f): mean cbMrg={np.mean([r['cb_margin'] for r in early_r]):+.3f}, c3Mrg={np.mean([r['c3_margin'] for r in early_r]):+.3f}, meanJSD={np.mean([r['jsd'] for r in early_r]):.3f}")
    print(f"    Late  quires O,Q,S ({len(late_r)}f): mean cbMrg={np.mean([r['cb_margin'] for r in late_r]):+.3f}, c3Mrg={np.mean([r['c3_margin'] for r in late_r]):+.3f}, meanJSD={np.mean([r['jsd'] for r in late_r]):.3f} (MW p={p_el:.4f})")
    print(f"    Section H ({len(h_r)}f) vs P ({len(p_r)}f): H cbMrg={np.mean([r['cb_margin'] for r in h_r]):+.3f} vs P cbMrg={np.mean([r['cb_margin'] for r in p_r]):+.3f} (MW p={p_hp:.4f})")

    # Cross-quire pairwise char3 JSD within S1 vs within S2
    s1_q_lines = defaultdict(list)
    for f in s1_fols:
        s1_q_lines[r_map[f][0]["quire"]].extend(r_map[f])
    s2_q_lines = defaultdict(list)
    for f in s2_fols:
        s2_q_lines[r_map[f][0]["quire"]].extend(r_map[f])
    q1_keys = sorted(s1_q_lines.keys())
    q2_keys = sorted(s2_q_lines.keys())
    jsd_s1_pairs = [char3_jsd(s1_q_lines[a], s1_q_lines[b]) for i, a in enumerate(q1_keys) for b in q1_keys[i + 1:]]
    jsd_s2_pairs = [char3_jsd(s2_q_lines[a], s2_q_lines[b]) for i, a in enumerate(q2_keys) for b in q2_keys[i + 1:]]
    print(f"    Inter-quire pairwise char3 JSD: Scribe 1 (10 quires) mean={np.mean(jsd_s1_pairs):.4f}±{np.std(jsd_s1_pairs):.4f} | Scribe 2 (6 quires) mean={np.mean(jsd_s2_pairs):.4f}±{np.std(jsd_s2_pairs):.4f}")

    # -------------------------------------------------------------------------
    # [A.6] PRE-REGISTERED VERDICT SUMMARY & INTEGRITY CHECK
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("[A.6] BLOCK A PRE-REGISTERED VERDICT SUMMARY")
    print("=" * 118)
    mg4, mk4, scg4, sck4 = h3_deltas[4493]
    dkf_c3 = mg4["char3"] - mk4["char3"]
    dkf_s1 = scg4["1"]["comb"] - sck4["1"]["comb"]
    surv_c3_pct = (mk4["char3"] - 50.0) / max(1e-6, mg4["char3"] - 50.0) * 100.0
    surv_s1_pct = (sck4["1"]["comb"] - 50.0) / max(1e-6, scg4["1"]["comb"] - 50.0) * 100.0
    print(f"  H1 (Lexical/Label/Burst) : max residual reduction c3={h1_max_red_c3:+.1f}%, S1_cb={h1_max_red_s1:+.1f}% (Gate: >=30%)")
    print(f"  H2 (Local Morphology)    : Top-30 sign consistency ALL={n_cons4_all}/30, S1={n_cons4_s1}/30 (Gate: >=24/30) | KF(5) residual survival c3={surv_c3_pct:.1f}%, S1_cb={surv_s1_pct:.1f}% (Gate: >=70%) | S1-Exp Delta_c3={m_gkf_exp_s1_c3['acc']-base_s1_c3:+.1f}pp")
    print(f"  H3 (Inter-Quire Drift)   : GKF->KF drop ALL_c3={dkf_c3:+.1f}pp, S1_cb={dkf_s1:+.1f}pp (Gate: >=4.0pp / >=3.0pp) | JSD Spearman p(cb)={p_jsd_cb:.4g}, p(c3)={p_jsd_c3:.4g}")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (UNCHANGED)")
    print(f"Total Elapsed            : {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
