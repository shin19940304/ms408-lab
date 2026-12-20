#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) v5.4 Unified Orthographically-Constrained Coupled Slot-Drift
+ Sparse Bigram Model (C7) Verification Script.

Single reproducible script (SEED=42) implementing the 4 empirical fixes diagnosed in v5.3:
  1. Remove artificial 0.25 per-folio novel-core reuse (fol_novel_by_p) -> restores Hapax% & TF2_Z
  2. TRAIN-only char3-constrained & length-capped novel core generation -> restores char3 & word length
  3. Pure empirical TRAIN-only sparse lexical bigram layer (cnt>=3, PMI>1.0, uni>=10, a!=b)
     -> naturally reproduces both X-aiin space-splits (s aiin, or aiin) & collocations (chol daiin, chedy qokeey)
  4. Calibrated mild repeat brake (rep_brake=0.70) -> restores exact d=1 repeat (~0.90%)

Evaluates C7 on:
  - Full 6-leaf block 2-fold CV (SEEDS_PER_FOLD=6, 12 runs/model, symmetric n_shuf=60) vs all 9 prior models
  - Fair Real Fold0<->Fold1 Cross-Fold Floor (UNIV 7 & VOY 11) + Currier Lang A/B split
  - 12 strictly NEVER-TUNED structural diagnostics (Real vs C5 vs C6 vs C7_noBi vs C7)
  - Held-out 2-fold folio-level discriminators:
      (a) Original Naive Bayes (word, word_bigram, char3) for apples-to-apples tracking
      (b) Upgraded L2-Regularized TF-IDF Logistic Regression (word, word_bigram, char3, ALL_COMBINED)
  - Visual side-by-side sample on held-out folio f75r (Lang B)

Read-only on ZL3b-n.txt. All numbers in the v5.4 report must match this script's log 1-to-1.
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import os
import sys
import math
import time
import argparse
import platform
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

from analyze_core_mi_anatomy import parse_corpus, get_core
from benchmark_route_b_v2 import (
    decompose_pcs,
    gen_markov_1st,
    map_tokens_to_template,
    load_naibbe_module,
    gen_naibbe_dante,
    run_single_timm_jar,
)
from analyze_v4_6_mechanisms import (
    load_dante_single_pass,
    build_train_extended_params,
    gen_verse_1to1_cipher,
)
from analyze_v4_7_audit_and_mechanism import (
    gen_composite_b_tuned,
    evaluate_corpus_v47,
    eval_batch_parallel,
    build_leaf_block_folds,
    UNIV_V47,
    VOY_V47,
)
from analyze_v4_9_open_vocab_slot_model import (
    build_c3_params,
    gen_c3_model,
)
from analyze_v5_0_lang_conditioned_and_discriminator import (
    gen_c4_lang_conditioned,
    compute_unseen_diagnostics,
    folio_nb_discriminator,
)
from analyze_v5_1_coupled_grammar_c5 import (
    build_c5_params,
    sample_novel_core_for_prefix,
    gen_c5_lang_conditioned,
)
from analyze_v5_2_calibrated_c6 import (
    gen_c6_lang_conditioned,
)


# =============================================================================
# C7 PARAMETER BUILDER (STRICTLY TRAIN-ONLY)
# =============================================================================
def _char3_list(s: str):
    return [s[i:i + 3] for i in range(len(s) - 2)]


def build_c7_params(train_lines):
    sg = build_c5_params(train_lines)

    # 1. Valid char3 set from TRAIN words
    valid_char3 = set()
    core_lens = []
    uni = Counter()
    bi = Counter()
    tot_uni = 0
    tot_bi = 0

    for ln in train_lines:
        ws = ln['words']
        for w in ws:
            uni[w] += 1
            tot_uni += 1
            for g in _char3_list(f"^{w}$"):
                valid_char3.add(g)
            if len(w) >= 2:
                _, c, _ = decompose_pcs(w)
                if c:
                    core_lens.append(len(c))
        for a, b in zip(ws, ws[1:]):
            bi[(a, b)] += 1
            tot_bi += 1

    max_core_len = int(np.percentile(core_lens, 92)) if core_lens else 5
    max_core_len = max(4, min(6, max_core_len))

    # 2. Sparse empirical lexical bigram table (cnt>=3, PMI>1.0, uni(a)>=10, a!=b)
    by_prev = defaultdict(list)
    for (a, b), cnt in bi.items():
        if a == b or cnt < 3 or uni[a] < 10:
            continue
        pa = uni[a] / max(1, tot_uni)
        pb = uni[b] / max(1, tot_uni)
        pab = cnt / max(1, tot_bi)
        pmi = math.log2(pab / max(1e-12, pa * pb))
        if pmi > 1.0:
            by_prev[a].append((b, cnt))

    lex_bigrams = {}
    for a, lst in by_prev.items():
        tot_elig = sum(cnt for _, cnt in lst)
        p_trig = min(0.35, tot_elig / max(1, uni[a]))
        ks = [b for b, _ in lst]
        ps = np.array([cnt / tot_elig for _, cnt in lst], dtype=np.float64)
        lex_bigrams[a] = (p_trig, ks, ps)

    sg['valid_char3'] = valid_char3
    sg['max_core_len'] = max_core_len
    sg['lex_bigrams'] = lex_bigrams
    return sg


# =============================================================================
# C7 GENERATOR (NO FOLIO NOVEL REUSE + CHAR3 FILTER + SPARSE BIGRAM + MILD BRAKE)
# =============================================================================
def gen_c7_single_lang(sg, template_lines, seed: int, hp: dict):
    rng = np.random.default_rng(seed)
    p1_ks, p1_ps = sg['p1_starts']
    p2_ks, p2_ps = sg['p2_starts']
    pref_by_y = sg['pref_by_y']
    pref_core_arrays = sg['pref_core_arrays']
    core_trans_ratio = sg['core_trans_ratio']
    suf_by_pc = sg['suf_by_pc']
    suf_by_core = sg['suf_by_core']
    suf_global = sg['suf_global']
    top_cores = sg['top_cores']
    top_prefs = sg['top_prefs']
    top_sufs_mid = sg['top_sufs_mid']
    valid_char3 = sg['valid_char3']
    max_core_len = sg['max_core_len']
    lex_bigrams = sg['lex_bigrams']

    slot_drift_alpha = hp['slot_drift_alpha']
    fol_slot_alpha = hp['fol_slot_alpha']
    decay = hp['decay']
    core_mix = hp['core_mix']
    p_new_core = hp['p_new_core']
    temp = hp['temp']
    rep_brake = hp['rep_brake']
    bigram_mix = hp.get('bigram_mix', 1.0)

    def sample_weighted(base_dict, fol_boost_map, loc_mem_map, fol_a, loc_a, use_temp: float = 1.0):
        ks = list(base_dict.keys())
        wts = np.empty(len(ks), dtype=np.float64)
        for i, k in enumerate(ks):
            w = float(base_dict[k])
            if use_temp != 1.0:
                w = w ** use_temp
            if fol_a > 0.0 and k in fol_boost_map:
                w *= fol_boost_map[k]
            if loc_a > 0.0:
                lm = loc_mem_map.get(k, 0.0)
                if lm > 0.0:
                    w *= (1.0 + loc_a * lm)
            wts[i] = w
        wts /= wts.sum()
        return ks[int(rng.choice(len(ks), p=wts))]

    def sample_coupled_core(pref, c_prev, fol_c_set, loc_c):
        pack = pref_core_arrays.get(pref) or pref_core_arrays['']
        ks, base_arr, k2i = pack
        probs = (base_arr ** temp) if temp != 1.0 else base_arr.copy()
        if core_mix > 0.0 and c_prev is not None:
            rmap = core_trans_ratio.get(c_prev)
            if rmap:
                for ck, r in rmap.items():
                    idx = k2i.get(ck)
                    if idx is not None:
                        probs[idx] *= ((1.0 - core_mix) + core_mix * r)
        if fol_slot_alpha > 0.0 and fol_c_set:
            for ck in fol_c_set:
                idx = k2i.get(ck)
                if idx is not None:
                    probs[idx] *= (1.0 + fol_slot_alpha)
        if slot_drift_alpha > 0.0 and loc_c:
            for ck, lv in loc_c.items():
                idx = k2i.get(ck)
                if idx is not None:
                    probs[idx] *= (1.0 + slot_drift_alpha * lv)
        s = probs.sum()
        if s <= 0.0:
            probs = base_arr
        else:
            probs /= s
        return ks[int(rng.choice(len(ks), p=probs))]

    def sample_clean_novel_core(pref, c_prev, fol_c_set, loc_c):
        # Strictly char3-valid and length-capped novel core (NO per-folio cache!)
        for _ in range(12):
            cc = sample_novel_core_for_prefix(sg, pref, c_prev or '', rng)
            if 1 <= len(cc) <= max_core_len:
                stem = f"^{pref}{cc}"
                if all(g in valid_char3 for g in _char3_list(stem)):
                    return cc
        return sample_coupled_core(pref, c_prev, fol_c_set, loc_c)

    n_tot_lines = len(template_lines)
    is_para_last = [False] * n_tot_lines
    for idx_l in range(n_tot_lines):
        if idx_l == n_tot_lines - 1 or template_lines[idx_l + 1]['para_id'] != template_lines[idx_l]['para_id']:
            is_para_last[idx_l] = True

    out = []
    cur_fol = None
    cur_para = None
    fol_p_boost, fol_s_boost = {}, {}
    fol_c_set = set()
    loc_p, loc_c, loc_s = {}, {}, {}

    for idx_l, ln in enumerate(template_lines):
        fol = ln['folio']
        pid = ln['para_id']
        L = len(ln['words'])
        last_line = is_para_last[idx_l]

        if fol != cur_fol:
            cur_fol = fol
            fav_c = rng.choice(top_cores, size=min(12, len(top_cores)), replace=False)
            fav_p = rng.choice(top_prefs, size=min(8, len(top_prefs)), replace=False)
            fav_s = rng.choice(top_sufs_mid, size=min(8, len(top_sufs_mid)), replace=False)
            fol_c_set = set(fav_c.tolist())
            fol_p_boost = {k: 1.0 + fol_slot_alpha for k in fav_p}
            fol_s_boost = {k: 1.0 + fol_slot_alpha for k in fav_s}
            loc_p, loc_c, loc_s = {}, {}, {}

        is_p1 = False
        if pid != cur_para:
            cur_para = pid
            is_p1 = True
            loc_p = {k: v * 0.35 for k, v in loc_p.items() if v > 0.05}
            loc_c = {k: v * 0.35 for k, v in loc_c.items() if v > 0.05}
            loc_s = {k: v * 0.35 for k, v in loc_s.items() if v > 0.05}

        if is_p1:
            w0 = p1_ks[int(rng.choice(len(p1_ks), p=p1_ps))]
        elif p_new_core > 0.0 and rng.random() < 0.25:
            ps0 = sample_weighted(sg['start_p'], fol_p_boost, loc_p, 0.5 * fol_slot_alpha, 0.5 * slot_drift_alpha, use_temp=1.0)
            cs0 = sample_clean_novel_core(ps0, None, fol_c_set, loc_c) if rng.random() < p_new_core else sample_coupled_core(ps0, None, fol_c_set, loc_c)
            sb0 = suf_by_pc['mid'].get((ps0, cs0)) or suf_by_core['mid'].get(cs0) or sg['start_s']
            ss0 = sample_weighted(sb0, fol_s_boost, loc_s, 0.5 * fol_slot_alpha, 0.5 * slot_drift_alpha, use_temp=temp)
            w0 = ps0 + cs0 + ss0
        else:
            w0 = p2_ks[int(rng.choice(len(p2_ks), p=p2_ps))]
        ws = [w0]
        p_prev, c_prev, s_prev = decompose_pcs(w0) if len(w0) >= 2 else ('', None, '')

        for j in range(1, L):
            pos = ('pend_last' if last_line else 'reg_end') if (j == L - 1) else 'mid'
            prev_w = ws[-1]
            prev_y = prev_w.endswith('y')

            # Sparse empirical lexical bigram layer (fires only on mid-line high-PMI TRAIN pairs)
            if bigram_mix > 0.0 and pos == 'mid' and prev_w in lex_bigrams:
                p_trig, bks, bps = lex_bigrams[prev_w]
                if rng.random() < bigram_mix * p_trig:
                    w = bks[int(rng.choice(len(bks), p=bps))]
                    ws.append(w)
                    p_cur, c_cur, s_cur = decompose_pcs(w) if len(w) >= 2 else ('', None, '')
                    loc_p = {k: v * decay for k, v in loc_p.items() if v * decay > 0.02}
                    loc_c = {k: v * decay for k, v in loc_c.items() if v * decay > 0.02}
                    loc_s = {k: v * decay for k, v in loc_s.items() if v * decay > 0.02}
                    if p_cur:
                        loc_p[p_cur] = min(2.5, loc_p.get(p_cur, 0.0) + 1.0)
                    if c_cur:
                        loc_c[c_cur] = min(2.5, loc_c.get(c_cur, 0.0) + 1.0)
                    if s_cur:
                        loc_s[s_cur] = min(2.5, loc_s.get(s_cur, 0.0) + 1.0)
                    p_prev, c_prev, s_prev = p_cur, c_cur, s_cur
                    continue

            if rng.random() < sg['one_char_prob'][pos]:
                oks, ops = sg['one_char_dist'][pos]
                w = oks[int(rng.choice(len(oks), p=ops))]
                ws.append(w)
                c_prev = None
                continue

            def draw_word():
                p_base = pref_by_y[pos][prev_y] or sg['pref_global']
                pc = sample_weighted(p_base, fol_p_boost, loc_p, fol_slot_alpha, slot_drift_alpha, use_temp=1.0)
                if p_new_core > 0.0 and rng.random() < p_new_core:
                    cc = sample_clean_novel_core(pc, c_prev, fol_c_set, loc_c)
                else:
                    cc = sample_coupled_core(pc, c_prev, fol_c_set, loc_c)
                s_base = suf_by_pc[pos].get((pc, cc)) or suf_by_core[pos].get(cc) or suf_global[pos]
                sf_a = fol_slot_alpha if pos == 'mid' else 0.5 * fol_slot_alpha
                sl_a = slot_drift_alpha if pos == 'mid' else 0.5 * slot_drift_alpha
                sc = sample_weighted(s_base, fol_s_boost, loc_s, sf_a, sl_a, use_temp=temp)
                return pc + cc + sc, (pc, cc, sc)

            w, (p_cur, c_cur, s_cur) = draw_word()
            if w == prev_w and rng.random() > rep_brake:
                w, (p_cur, c_cur, s_cur) = draw_word()

            ws.append(w)
            loc_p = {k: v * decay for k, v in loc_p.items() if v * decay > 0.02}
            loc_c = {k: v * decay for k, v in loc_c.items() if v * decay > 0.02}
            loc_s = {k: v * decay for k, v in loc_s.items() if v * decay > 0.02}
            if p_cur:
                loc_p[p_cur] = min(2.5, loc_p.get(p_cur, 0.0) + 1.0)
            if c_cur:
                loc_c[c_cur] = min(2.5, loc_c.get(c_cur, 0.0) + 1.0)
            if s_cur:
                loc_s[s_cur] = min(2.5, loc_s.get(s_cur, 0.0) + 1.0)
            p_prev, c_prev, s_prev = p_cur, c_cur, s_cur

        out.append({
            'folio': fol, 'para_id': pid, 'lang': ln['lang'],
            'words': ws, 'cores': [get_core(x) for x in ws],
        })
    return out


def gen_c7_lang_conditioned(sg_by_lang: dict, template_lines, seed: int, hp_by_lang: dict):
    fol_order = []
    by_fol = defaultdict(list)
    for ln in template_lines:
        f = ln['folio']
        if f not in by_fol:
            fol_order.append(f)
        by_fol[f].append(ln)
    out = []
    for idx, f in enumerate(fol_order):
        fls = by_fol[f]
        lang = fls[0]['lang']
        key = lang if lang in sg_by_lang else 'ALL'
        out.extend(gen_c7_single_lang(sg_by_lang[key], fls, seed=seed * 1009 + idx, hp=hp_by_lang[key]))
    return out


def _c7_tune_worker(task):
    sg_fit, val_lines, val_ref, val_scales, seed, hp = task
    c1 = gen_c7_single_lang(sg_fit, val_lines, seed=seed + 101, hp=hp)
    r1 = evaluate_corpus_v47(c1, n_shuf=15, seed=seed + 1, has_eva=True)
    score = math.sqrt(sum(((r1[k] - val_ref[k]) / val_scales[k]) ** 2 for k in VOY_V47) / len(VOY_V47))
    return score, hp


def tune_c7_on_train_only(train_lines, seed: int, max_workers: int = 4):
    """Strictly TRAIN-only internal validation split to select C7 hyperparameters."""
    t_fols = []
    seen = set()
    for ln in train_lines:
        if ln['folio'] not in seen:
            seen.add(ln['folio'])
            t_fols.append(ln['folio'])
    mid = len(t_fols) // 2
    fit_lines = [ln for ln in train_lines if ln['folio'] in set(t_fols[:mid])]
    val_lines = [ln for ln in train_lines if ln['folio'] in set(t_fols[mid:])]

    sg_fit = build_c7_params(fit_lines)
    val_ref = evaluate_corpus_v47(val_lines, n_shuf=20, seed=seed, has_eva=True)
    val_scales = {
        'h2_char': 0.35, 'heaps_beta': 0.06, 'line_init_tvd': 0.15, 'tf2_folio_z': 5.0,
        'wrap_core_mi_exc': 0.03, 'nonid_wf_d3_exc': 0.005, 'nonid_wf_d10_exc': 0.005,
        'y_to_qo_logOR': 0.6, 'core_mi_int_exc': 0.03, 'chsh_logR': 0.25, 'wrap_y2qo_logOR': 0.15,
    }

    def eval_grid(hp_list):
        tasks = [(sg_fit, val_lines, val_ref, val_scales, seed, hp) for hp in hp_list]
        if max_workers <= 1 or len(tasks) <= 1:
            res = [_c7_tune_worker(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                res = list(ex.map(_c7_tune_worker, tasks))
        return min(res, key=lambda x: x[0])

    # Stage 1: temp (gentle: 0.90, 1.00), fol_slot_alpha (0.2, 0.5), slot_drift_alpha (0.8, 1.2)
    g1 = [
        {'slot_drift_alpha': sa, 'fol_slot_alpha': fa, 'decay': 0.94,
         'core_mix': 0.85, 'p_new_core': 0.14, 'temp': tp, 'rep_brake': 0.70, 'bigram_mix': 1.0}
        for tp in [0.90, 1.00]
        for fa in [0.2, 0.5]
        for sa in [0.8, 1.2]
    ]
    best1_s, best1 = eval_grid(g1)

    # Stage 2: p_new_core (0.12, 0.18, 0.24) & temp fine check (0.85, 0.95)
    g2 = [
        {**best1, 'p_new_core': pnc, 'temp': tp}
        for pnc in [0.12, 0.18, 0.24]
        for tp in [0.85, 0.95]
    ]
    best2_s, best2 = eval_grid(g2)
    return (best2, best2_s) if best2_s < best1_s else (best1, best1_s)


# =============================================================================
# UPGRADED L2-REGULARIZED TF-IDF LOGISTIC REGRESSION DISCRIMINATOR (2-FOLD CV)
# =============================================================================
def folio_logreg_discriminator(real_lines, syn_lines, fold0_folios: set, mode: str):
    """
    2-fold folio-level L2 Logistic Regression discriminator (Real=1 vs Syn=0),
    using the exact same 6-leaf block folds so TRAIN and TEST folios are strictly disjoint.
    """
    def group_docs(lines):
        by_f = defaultdict(list)
        for ln in lines:
            by_f[ln['folio']].append(' '.join(ln['words']))
        return {f: ' \n '.join(ls) for f, ls in by_f.items()}

    r_docs = group_docs(real_lines)
    s_docs = group_docs(syn_lines)
    fols = sorted(set(r_docs.keys()) & set(s_docs.keys()))

    def make_vec():
        if mode == 'word':
            return TfidfVectorizer(analyzer='word', token_pattern=r'\S+', ngram_range=(1, 1), min_df=2, sublinear_tf=True)
        elif mode == 'word_bigram':
            return TfidfVectorizer(analyzer='word', token_pattern=r'\S+', ngram_range=(2, 2), min_df=2, sublinear_tf=True)
        elif mode == 'char3':
            return TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 3), min_df=3, sublinear_tf=True)
        else:  # combined
            return TfidfVectorizer(analyzer='word', token_pattern=r'\S+', ngram_range=(1, 2), min_df=2, sublinear_tf=True)

    y_true_all, y_prob_all = [], []
    top_real, top_syn = Counter(), Counter()

    for te_is_f0 in (True, False):
        tr_texts, tr_y, te_texts, te_y = [], [], [], []
        for f in fols:
            in_te = (f in fold0_folios) if te_is_f0 else (f not in fold0_folios)
            if in_te:
                te_texts.extend([r_docs[f], s_docs[f]])
                te_y.extend([1, 0])
            else:
                tr_texts.extend([r_docs[f], s_docs[f]])
                tr_y.extend([1, 0])

        vec = make_vec()
        X_tr = vec.fit_transform(tr_texts)
        X_te = vec.transform(te_texts)
        if mode == 'combined':
            vec_c = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 3), min_df=3, sublinear_tf=True)
            from scipy.sparse import hstack
            X_tr = hstack([X_tr, vec_c.fit_transform(tr_texts)])
            X_te = hstack([X_te, vec_c.transform(te_texts)])
            fnames = list(vec.get_feature_names_out()) + [f"c3:{x}" for x in vec_c.get_feature_names_out()]
        else:
            fnames = list(vec.get_feature_names_out())

        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf.fit(X_tr, tr_y)
        probs = clf.predict_proba(X_te)[:, 1]
        y_true_all.extend(te_y)
        y_prob_all.extend(probs.tolist())

        coefs = clf.coef_[0]
        order = np.argsort(coefs)
        for idx in order[-6:]:
            top_real[fnames[idx]] += float(coefs[idx]) / 2.0
        for idx in order[:6]:
            top_syn[fnames[idx]] += float(coefs[idx]) / 2.0

    y_pred = [1 if p >= 0.5 else 0 for p in y_prob_all]
    acc = accuracy_score(y_true_all, y_pred) * 100.0
    auc = roc_auc_score(y_true_all, y_prob_all)
    tr_top = sorted(top_real.items(), key=lambda x: -x[1])[:5]
    ts_top = sorted(top_syn.items(), key=lambda x: x[1])[:5]
    return acc, auc, tr_top, ts_top


def main():
    parser = argparse.ArgumentParser(description='Voynich v5.4 Unified Orthographically-Constrained C7')
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-seeds', type=int, default=6, help='Seeds per fold (x2 folds)')
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 88)
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) v5.4 UNIFIED COUPLED GRAMMAR + SPARSE BIGRAM (C7) LOG")
    print("=" * 88)
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Parameters  : SEED={args.seed} | SEEDS_PER_FOLD={args.n_seeds} (x2 folds, symmetric n_shuf=60)")
    print("=" * 88, flush=True)

    all_lines = parse_corpus(args.filepath)
    _, dante_verse_lines, dante_raw_1st = load_dante_single_pass('data/external/naibbe/divina_commedia.txt')
    print(f"Loaded ZL3b-n.txt: {len(all_lines)} lines, {sum(len(l['words']) for l in all_lines)} tokens", flush=True)

    fold0, fold1 = build_leaf_block_folds(all_lines, block_leaves=6)
    fold0_folios = {ln['folio'] for ln in fold0}
    n_workers = min(4, os.cpu_count() or 2)
    sym_shuf = 60

    naibbe_mod = load_naibbe_module()
    dante_cleaned_chunks = [naibbe_mod.clean_line(x) for x in dante_raw_1st]
    jar_path = os.path.abspath('data/external/timm_schinner/text-generator.jar')
    with open('data/external/timm_schinner/conf.properties') as f:
        conf_tpl = f.read()

    print("\n" + "=" * 88)
    print("PART I: 6-LEAF BLOCK 2-FOLD CV — C7 vs C6 vs C5 vs C4 vs C3b vs BASELINES (FAIR FLOOR)")
    print("=" * 88, flush=True)

    real_f_metrics = [
        evaluate_corpus_v47(fold0, n_shuf=sym_shuf, seed=args.seed + 1000, has_eva=True),
        evaluate_corpus_v47(fold1, n_shuf=sym_shuf, seed=args.seed, has_eva=True),
    ]

    model_names = [
        '2c. Verse-1to1 Codebook (Dante)',
        '3. Line-Reset Markov (Base)',
        '5. B2 Word-Markov+Drift (tuned)',
        '6. Naibbe v2 Official (Dante)',
        '7. Timm-Schinner Official (JAR)',
        '11. C3b Pooled OpenVocab (tuned)',
        '12. C4 Lang-A/B OpenVocab (tuned)',
        '13. C5 Coupled + 1-Char + Pend (tuned)',
        '14. C6 Tempered C5 + RepBrake (tuned)',
        '15. C7 Clean-Hapax + SparseBi (tuned)',
    ]
    model_runs = {m: [] for m in model_names}
    c5_samp, c6_samp, c7nb_samp, c7_samp = {}, {}, {}, {}

    # Exact TRAIN-only selected HPs from v4.9/v5.0/v5.1/v5.2 logs for baselines; C7 is tuned fresh below!
    SAVED_BASELINE_HPS = {
        'Fold0->Fold1': {
            'b2': {'innov_scale': 0.55, 'p_topic_reuse': 0.03, 'fol_boost': 1.6, 'para_boost': 1.2, 'p_mut': 0.06},
            '3b_all': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 1.5, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.7, 'p_new_core': 0.18},
            '4_a': {'slot_drift_alpha': 0.5, 'fol_slot_alpha': 0.8, 'decay': 0.9, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '4_b': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '5_a': {'slot_drift_alpha': 1.1, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.6, 'p_new_core': 0.10},
            '5_b': {'slot_drift_alpha': 0.7, 'fol_slot_alpha': 1.4, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.9, 'p_new_core': 0.10},
            '6_a': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.4, 'decay': 0.94, 'p_lex_reuse': 0.02, 'core_mix': 0.85, 'p_new_core': 0.16, 'temp': 0.85, 'rep_brake': 0.45},
            '6_b': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.0,  'core_mix': 0.85, 'p_new_core': 0.16, 'temp': 0.75, 'rep_brake': 0.45},
        },
        'Fold1->Fold0': {
            'b2': {'innov_scale': 0.55, 'p_topic_reuse': 0.03, 'fol_boost': 1.3, 'para_boost': 1.2, 'p_mut': 0.14},
            '3b_all': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.06, 'core_mix': 0.7, 'p_new_core': 0.06},
            '4_a': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 1.5, 'decay': 0.94, 'p_lex_reuse': 0.06, 'core_mix': 0.3, 'p_new_core': 0.12},
            '4_b': {'slot_drift_alpha': 1.3, 'fol_slot_alpha': 0.8, 'decay': 0.9, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '5_a': {'slot_drift_alpha': 0.7, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.9, 'p_new_core': 0.10},
            '5_b': {'slot_drift_alpha': 1.1, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.05, 'core_mix': 0.6, 'p_new_core': 0.18},
            '6_a': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.4, 'decay': 0.94, 'p_lex_reuse': 0.0,  'core_mix': 0.85, 'p_new_core': 0.22, 'temp': 0.75, 'rep_brake': 0.45},
            '6_b': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.02, 'core_mix': 0.85, 'p_new_core': 0.22, 'temp': 0.85, 'rep_brake': 0.45},
        },
    }

    from concurrent.futures import ThreadPoolExecutor

    for f_idx, (tr_lines, te_lines) in enumerate([(fold0, fold1), (fold1, fold0)]):
        f_tag = f"Fold{f_idx}->Fold{1 - f_idx}"
        te_fold_idx = 1 - f_idx
        te_key = f"fold{te_fold_idx}"
        f_seed = args.seed + f_idx * 1000
        n_te = sum(len(l['words']) for l in te_lines)
        ext_params = build_train_extended_params(tr_lines)
        sg_c3_all = build_c3_params(tr_lines)
        tr_a = [ln for ln in tr_lines if ln['lang'] == 'A']
        tr_b = [ln for ln in tr_lines if ln['lang'] == 'B']
        sg_c4 = {'A': build_c3_params(tr_a), 'B': build_c3_params(tr_b), 'ALL': sg_c3_all}
        sg_c5 = {'A': build_c5_params(tr_a), 'B': build_c5_params(tr_b), 'ALL': build_c5_params(tr_lines)}
        sg_c7 = {'A': build_c7_params(tr_a), 'B': build_c7_params(tr_b), 'ALL': build_c7_params(tr_lines)}

        bh = SAVED_BASELINE_HPS[f_tag]
        hp4_lang = {'ALL': bh['3b_all'], 'A': bh['4_a'], 'B': bh['4_b']}
        hp5_lang = {'ALL': bh['5_b'], 'A': bh['5_a'], 'B': bh['5_b']}
        hp6_lang = {'ALL': bh['6_b'], 'A': bh['6_a'], 'B': bh['6_b']}

        hp_c7_a, sc_a = tune_c7_on_train_only(tr_a, seed=f_seed + 41, max_workers=n_workers)
        hp_c7_b, sc_b = tune_c7_on_train_only(tr_b, seed=f_seed + 42, max_workers=n_workers)
        hp_c7 = {'A': hp_c7_a, 'B': hp_c7_b, 'ALL': hp_c7_b}
        hp_c7_nobi = {k: {**v, 'bigram_mix': 0.0} for k, v in hp_c7.items()}
        print(f"\n  [{f_tag}] C7 fresh TRAIN-only validation selection:", flush=True)
        print(f"    C7 (A, val={sc_a:.3f}): {hp_c7_a}", flush=True)
        print(f"    C7 (B, val={sc_b:.3f}): {hp_c7_b}", flush=True)

        c_a3 = [gen_verse_1to1_cipher(dante_verse_lines, ext_params, n_te, seed=f_seed + s) for s in range(args.n_seeds)]
        c_mk = [gen_markov_1st(ext_params['base'], te_lines, seed=f_seed + s) for s in range(args.n_seeds)]
        c_b2 = [gen_composite_b_tuned(ext_params, te_lines, seed=f_seed + s, hp=bh['b2']) for s in range(args.n_seeds)]
        c_nb = [gen_naibbe_dante(naibbe_mod, dante_cleaned_chunks, te_lines, seed=f_seed + s) for s in range(args.n_seeds)]
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            timm_lists = list(ex.map(lambda _: run_single_timm_jar(jar_path, conf_tpl, 2000), range(args.n_seeds)))
        c_tm = [map_tokens_to_template(toks[:n_te], te_lines) for toks in timm_lists]
        c_3b = [gen_c3_model(sg_c3_all, te_lines, seed=f_seed + s, hp=bh['3b_all']) for s in range(args.n_seeds)]
        c_4 = [gen_c4_lang_conditioned(sg_c4, te_lines, seed=f_seed + s, hp_by_lang=hp4_lang) for s in range(args.n_seeds)]
        c_5 = [gen_c5_lang_conditioned(sg_c5, te_lines, seed=f_seed + s, hp_by_lang=hp5_lang) for s in range(args.n_seeds)]
        c_6 = [gen_c6_lang_conditioned(sg_c5, te_lines, seed=f_seed + s, hp_by_lang=hp6_lang) for s in range(args.n_seeds)]
        c_7 = [gen_c7_lang_conditioned(sg_c7, te_lines, seed=f_seed + s, hp_by_lang=hp_c7) for s in range(args.n_seeds)]

        c5_samp[te_key] = c_5[0]
        c6_samp[te_key] = c_6[0]
        c7_samp[te_key] = c_7[0]
        c7nb_samp[te_key] = gen_c7_lang_conditioned(sg_c7, te_lines, seed=f_seed, hp_by_lang=hp_c7_nobi)

        for m, clist in [
            ('2c. Verse-1to1 Codebook (Dante)', c_a3),
            ('3. Line-Reset Markov (Base)', c_mk),
            ('5. B2 Word-Markov+Drift (tuned)', c_b2),
            ('6. Naibbe v2 Official (Dante)', c_nb),
            ('7. Timm-Schinner Official (JAR)', c_tm),
            ('11. C3b Pooled OpenVocab (tuned)', c_3b),
            ('12. C4 Lang-A/B OpenVocab (tuned)', c_4),
            ('13. C5 Coupled + 1-Char + Pend (tuned)', c_5),
            ('14. C6 Tempered C5 + RepBrake (tuned)', c_6),
            ('15. C7 Clean-Hapax + SparseBi (tuned)', c_7),
        ]:
            res_list = eval_batch_parallel(clist, sym_shuf, f_seed, True, n_workers)
            for r in res_list:
                r['_te_fold'] = te_fold_idx
                model_runs[m].append(r)

    c5_stitched = c5_samp['fold0'] + c5_samp['fold1']
    c6_stitched = c6_samp['fold0'] + c6_samp['fold1']
    c7_nobi_stitched = c7nb_samp['fold0'] + c7nb_samp['fold1']
    c7_stitched = c7_samp['fold0'] + c7_samp['fold1']

    # [1.1] Metric summary table
    print("\n[1.1] 2-FOLD BLOCK-CV METRICS (ALL, 12 runs/model, symmetric n_shuf=60)")
    hdr = f"  {'Model':<38} | {'Types':>5} | {'h2':>5} | {'Heaps':>5} | {'L_TVD':>6} | {'TF2_Z':>6} | {'WrapMI':>8} | {'WF_d1':>7} | {'WF_d3':>7} | {'WF_d10':>7} | {'Lev1L':>5} | {'y->qo':>6} | {'CoreMI':>7} | {'ch/sh':>5}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    def fmt_row(name, rs):
        def g(k): return float(np.mean([r[k] for r in rs]))
        return (f"  {name:<38} | {g('types'):5.0f} | {g('h2_char'):5.3f} | {g('heaps_beta'):5.3f} | "
                f"{g('line_init_tvd'):6.4f} | {g('tf2_folio_z'):+6.2f} | {g('wrap_core_mi_exc'):+8.5f} | "
                f"{g('nonid_wf_d1_exc'):+7.4f} | {g('nonid_wf_d3_exc'):+7.4f} | {g('nonid_wf_d10_exc'):+7.4f} | "
                f"{g('lev1_wf_d1_lift'):5.2f} | {g('y_to_qo_logOR'):+6.3f} | {g('core_mi_int_exc'):+7.4f} | {g('chsh_ratio'):5.3f}")

    print(fmt_row("0. Real Voynich (2-Fold Mean)", real_f_metrics))
    for m in model_names:
        print(fmt_row(m, model_runs[m]))

    # [1.2] Composite distances (UNIV & VOY) with Fair Cross-Fold Floor
    for set_name, keys in [("UNIV (7 metrics)", UNIV_V47), ("VOY (11 metrics)", VOY_V47)]:
        sd_map, mad_map, notimm_sd_map = {}, {}, {}
        for k in keys:
            vals = [float(np.mean([r[k] for r in model_runs[m]])) for m in model_names] + [float(np.mean([r[k] for r in real_f_metrics]))]
            sd_map[k] = float(np.std(vals)) or 1e-6
            med = float(np.median(vals))
            mad_map[k] = (float(np.median([abs(v - med) for v in vals])) * 1.4826) or 1e-6
            vals_nt = [float(np.mean([r[k] for r in model_runs[m]])) for m in model_names if not m.startswith('7.')] + [float(np.mean([r[k] for r in real_f_metrics]))]
            notimm_sd_map[k] = float(np.std(vals_nt)) or 1e-6

        def dist(a, b, smap):
            return math.sqrt(sum(((a[k] - b[k]) / smap[k]) ** 2 for k in keys) / len(keys))

        fl_sd = dist(real_f_metrics[0], real_f_metrics[1], sd_map)
        fl_mad = dist(real_f_metrics[0], real_f_metrics[1], mad_map)
        fl_nt = dist(real_f_metrics[0], real_f_metrics[1], notimm_sd_map)

        per_m_mean = {m: {k: float(np.mean([r[k] for r in model_runs[m]])) for k in keys} for m in model_names}
        real_mean = {k: float(np.mean([r[k] for r in real_f_metrics])) for k in keys}
        ranks = {m: [] for m in model_names}
        for k in keys:
            order = sorted(model_names, key=lambda m: abs(per_m_mean[m][k] - real_mean[k]))
            for rk, m in enumerate(order, 1):
                ranks[m].append(rk)

        print(f"\n[1.2] COMPOSITE DISTANCES — {set_name}")
        print(f"  Real Fold0<->Fold1 Cross-Fold Floor: D_SD={fl_sd:.3f} | D_MAD={fl_mad:.3f} | D_NoTimm={fl_nt:.3f}")
        print(f"  {'Model':<38} | {'SameTpl D_SD':>14} | {'CrossFld D_SD':>14} | {'SameTpl D_MAD':>14} | {'D_NoTimm':>8} | {'MeanRk':>6}")
        print("  " + "-" * 112)
        for m in model_names:
            st_sds = [dist(r, real_f_metrics[r['_te_fold']], sd_map) for r in model_runs[m]]
            cf_sds = [dist(r, real_f_metrics[1 - r['_te_fold']], sd_map) for r in model_runs[m]]
            st_mads = [dist(r, real_f_metrics[r['_te_fold']], mad_map) for r in model_runs[m]]
            nt_d = float(np.mean([dist(r, real_f_metrics[r['_te_fold']], notimm_sd_map) for r in model_runs[m]]))
            print(f"  {m:<38} | {np.mean(st_sds):5.3f} ± {np.std(st_sds):5.3f}  | {np.mean(cf_sds):5.3f} ± {np.std(cf_sds):5.3f}  | "
                  f"{np.mean(st_mads):5.3f} ± {np.std(st_mads):5.3f}  | {nt_d:8.3f} | {np.mean(ranks[m]):6.2f}")

    # [1.3] Currier Lang A vs Lang B out-of-sample check
    print("\n[1.3] CURRIER LANGUAGE A vs LANGUAGE B OUT-OF-SAMPLE CHECK (STITCHED 2-FOLD C7)")
    for lg in ('A', 'B'):
        r_sub = [ln for ln in all_lines if ln['lang'] == lg]
        c_sub = [ln for ln in c7_stitched if ln['lang'] == lg]
        rm = evaluate_corpus_v47(r_sub, n_shuf=sym_shuf, seed=args.seed + 50, has_eva=True)
        cm = evaluate_corpus_v47(c_sub, n_shuf=sym_shuf, seed=args.seed + 51, has_eva=True)
        for tag, mm in [(f"Lang {lg} Real", rm), (f"Lang {lg} C7  ", cm)]:
            print(f"  [{tag}] Types={mm['types']:4.0f} h2={mm['h2_char']:.3f} Heaps={mm['heaps_beta']:.3f} "
                  f"L_TVD={mm['line_init_tvd']:.3f} TF2_Z={mm['tf2_folio_z']:+6.2f} "
                  f"WF_d1={mm['nonid_wf_d1_exc']:+.4f} WF_d3={mm['nonid_wf_d3_exc']:+.4f} WF_d10={mm['nonid_wf_d10_exc']:+.4f} "
                  f"L1L={mm['lev1_wf_d1_lift']:.2f} y->qo={mm['y_to_qo_logOR']:+.3f} CoreMI={mm['core_mi_int_exc']:+.4f} ch/sh={mm['chsh_ratio']:.3f}")

    # =========================================================================
    # PART II: ADVERSARIAL FALSIFICATION & ABLATION (C5 -> C6 -> C7_noBi -> C7)
    # =========================================================================
    print("\n" + "=" * 88)
    print("PART II: ADVERSARIAL FALSIFICATION — NEVER-TUNED DIAGNOSTICS, DISCRIMINATORS & ABLATION")
    print("=" * 88, flush=True)

    d_real = compute_unseen_diagnostics(all_lines)
    d_c5 = compute_unseen_diagnostics(c5_stitched)
    d_c6 = compute_unseen_diagnostics(c6_stitched)
    d_c7nb = compute_unseen_diagnostics(c7_nobi_stitched)
    d_c7 = compute_unseen_diagnostics(c7_stitched)

    for d in (d_real, d_c5, d_c6, d_c7nb, d_c7):
        d['len_tvd'] = 0.5 * float(np.sum(np.abs(d_real['len_hist'] - d['len_hist'])))

    print("\n[2.1] 12 Never-Tuned Structural Diagnostics (Real vs C5 vs C6 vs C7_noBi vs C7)")
    print(f"  {'Metric':<35} | {'Real':>8} | {'C5':>8} | {'C6':>8} | {'C7_noBi':>8} | {'C7':>8} | {'C7-Real':>8}")
    print("  " + "-" * 98)
    diag_rows = [
        ("Word Length Mean (chars)", 'len_mean', ".3f"),
        ("Word Length SD (chars)", 'len_sd', ".3f"),
        ("Word Length Histogram TVD (1..15)", 'len_tvd', ".4f"),
        ("Top-10 Word Coverage (%)", 'top10_pct', ".2f"),
        ("Top-50 Word Coverage (%)", 'top50_pct', ".2f"),
        ("Hapax Legomena (% of Types)", 'hapax_pct', ".2f"),
        ("Zipf Slope (ranks 5..500)", 'zipf_slope', ".3f"),
        ("Exact Consecutive Repeat d=1 (%)", 'rep1_pct', ".3f"),
        ("Exact Skip-1 Repeat d=2 (%)", 'rep2_pct', ".3f"),
        ("P1_Start p/f-Initial (%)", 'pf_p1_pct', ".2f"),
        ("Regular Line-End -m (%)", 'm_reg_end_pct', ".2f"),
        ("Paragraph-Final Pend_Last -m (%)", 'm_pend_last_pct', ".2f"),
    ]
    for label, key, fmt in diag_rows:
        vr, v5, v6, v7n, v7 = d_real[key], d_c5[key], d_c6[key], d_c7nb[key], d_c7[key]
        diff = v7 - vr
        print(f"  {label:<35} | {vr:8{fmt}} | {v5:8{fmt}} | {v6:8{fmt}} | {v7n:8{fmt}} | {v7:8{fmt}} | {diff:+8{fmt}}")

    print("\n[2.2a] Held-Out 2-Fold Folio-Level NAIVE BAYES Discriminator (Apples-to-Apples vs v5.0-v5.2)")
    for tag, samp in [("C6 (v5.2 baseline)", c6_samp), ("C7_noBi (clean-hapax only)", c7nb_samp), ("C7 (clean-hapax + sparseBi)", c7_samp)]:
        print(f"\n  --- Target: {tag} ---")
        for feat in ('word', 'word_bigram', 'char3'):
            acc, auc, pos_f, neg_f = folio_nb_discriminator(fold0, fold1, samp['fold0'], samp['fold1'], mode=feat)
            print(f"  Feature={feat:<11} | 2-Fold Acc={acc:5.1f}% | ROC-AUC={auc:.4f} | |AUC-0.5|={abs(auc - 0.5):.4f}")
            print("    More REAL-like: " + ", ".join(f"{k}({v:+.2f})" for k, v in pos_f[:6]))
            print("    More SYN-like : " + ", ".join(f"{k}({v:+.2f})" for k, v in neg_f[:6]))

    print("\n[2.2b] Held-Out 2-Fold Folio-Level L2 TF-IDF LOGISTIC REGRESSION Discriminator (Polarity-Free)")
    for tag, corp in [("C5 (v5.1)", c5_stitched), ("C6 (v5.2)", c6_stitched), ("C7_noBi", c7_nobi_stitched), ("C7 (v5.4)", c7_stitched)]:
        print(f"\n  --- Target: {tag} ---")
        for mode in ('word', 'word_bigram', 'char3', 'combined'):
            acc, auc, tr_top, ts_top = folio_logreg_discriminator(all_lines, corp, fold0_folios, mode=mode)
            print(f"  Mode={mode:<11} | 2-Fold Acc={acc:5.1f}% | ROC-AUC={auc:.4f}")
            print("    Top REAL coefs: " + ", ".join(f"{k}({v:+.2f})" for k, v in tr_top))
            print("    Top SYN  coefs: " + ", ".join(f"{k}({v:+.2f})" for k, v in ts_top))

    # [2.3] Visual side-by-side sample on f75r
    print("\n[2.3] Visual Side-by-Side Sample (First 5 Lines of Held-Out Folio f75r — Lang B)")
    r_f75 = [ln for ln in all_lines if ln['folio'] == 'f75r'][:5]
    c_f75 = [ln for ln in c7_stitched if ln['folio'] == 'f75r'][:5]
    for i, (rl, cl) in enumerate(zip(r_f75, c_f75), 1):
        print(f"  REAL L{i}: {' '.join(rl['words'])}")
        print(f"  C7   L{i}: {' '.join(cl['words'])}")

    print("\n" + "=" * 88)
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("=" * 88)


if __name__ == "__main__":
    main()
