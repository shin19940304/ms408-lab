#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Phase v6.0:
Complete Corpus Inventory, Scribe ($H) vs Illustration ($I) vs Quire ($Q)
Factorial Decomposition, C8 Conditioning Ablation (Leak-Free 5-Fold CV),
and Label/Circular Baseline Anatomy.

Implements Stage 1 (v6.0) of roadmap_v6_content_identification.md:
  Part 1: Complete ZL3b-n.txt inventory (all 227 folios, 5,349 non-empty loci,
          35,996 tokens) with strict v4/v5 P_body backward-compatibility assertion.
  Part 2: 2x2 factorial separation of Scribe ($H) vs Illustration ($I) vs Quire ($Q)
          across natural controlled pairs (fixing $H,$L for pure $I; fixing $I,$L
          for pure $H; fixing $H,$I,$L for pure $Q drift baseline), measuring:
            - Slot-level JSD (Prefix, Suffix, Core, Word, Top-30 Func, Mid-Freq Content)
              with 1,000-folio-permutation p-values & Z-scores
            - Stratified 5-Fold Folio CV AUC/Acc (word, core, affix, char3)
            - Orthographic & split-rate profiles (ch/(ch+sh), X aiin splits, affixes)
  Part 3: Strictly leak-free 5-Fold Folio CV discriminator ablation comparing
          C8-ALL vs C8-L vs C8-H vs C8-I vs C8-HI (fixed v5.6 C8 hyperparameters),
          plus structural metrics (Hapax%, TF2_Z, WF_d3, WF_d10, CoreMI).
  Part 4: Baseline morphological anatomy of Labels (Lf, Lz, L_other) & Circular/Radial
          texts (C_circular, R_radial) vs Body paragraphs (P_body).

Read-only on ZL3b-n.txt. SEED = 42. All numbers in reports match this log 1-to-1.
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

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold

from voynich_parser_v6 import (
    verify_backward_compatibility,
    ILLUS_NAMES,
    is_label_category,
    is_circular_or_radial,
)
from analyze_v4_7_audit_and_mechanism import evaluate_corpus_v47
from analyze_v5_6_leakfree_c8_and_audit import (
    build_c8_params,
    gen_c8_single_lang,
    group_lines_by_folio,
    eval_logreg_from_splits,
)

# Unified v5.6 C8 hyperparameters (held strictly constant across ALL/L/H/I/HI)
C8_FIXED_HP = {
    'slot_drift_alpha': 1.0,
    'fol_slot_alpha': 0.85,
    'decay': 0.94,
    'p_lex_reuse': 0.015,
    'core_mix': 0.85,
    'p_new_core': 0.22,
    'temp': 0.92,
    'rep_brake': 0.55,
    'bigram_mix': 1.0,
}


# =============================================================================
# STATISTICAL UTILITIES (JSD + FAST FOLIO PERMUTATION TEST)
# =============================================================================
def jsd_from_counts(c1: np.ndarray, c2: np.ndarray) -> float:
    """Jensen-Shannon Divergence (base-2 bits, in [0, 1]) between two count vectors."""
    s1 = float(c1.sum())
    s2 = float(c2.sum())
    if s1 <= 0.0 or s2 <= 0.0:
        return 0.0
    p = c1 / s1
    q = c2 / s2
    m = 0.5 * (p + q)
    mask_p = p > 0
    mask_q = q > 0
    kl_pm = float(np.sum(p[mask_p] * np.log2(p[mask_p] / m[mask_p])))
    kl_qm = float(np.sum(q[mask_q] * np.log2(q[mask_q] / m[mask_q])))
    return 0.5 * (kl_pm + kl_qm)


def build_folio_count_matrix(folios_a, folios_b, item_extractor, vocab_filter=None):
    """
    Build (N_folios, V) count matrix for fast vectorized folio-permutation JSD tests.
    folios_a, folios_b: lists of lists-of-lines (one list per folio).
    """
    all_fols = folios_a + folios_b
    n_a = len(folios_a)
    per_fol_counters = [Counter(item_extractor(fls)) for fls in all_fols]
    tot = Counter()
    for c in per_fol_counters:
        tot.update(c)
    if vocab_filter is not None:
        vocab = [k for k in tot.keys() if vocab_filter(k, tot)]
    else:
        vocab = list(tot.keys())
    v2i = {k: i for i, k in enumerate(vocab)}
    mat = np.zeros((len(all_fols), len(vocab)), dtype=np.float64)
    for r, c in enumerate(per_fol_counters):
        for k, v in c.items():
            idx = v2i.get(k)
            if idx is not None:
                mat[r, idx] = v
    return mat, n_a, vocab


def folio_perm_jsd(mat: np.ndarray, n_a: int, n_perm: int = 1000, seed: int = 42):
    """
    Compute observed JSD(GroupA, GroupB) and exact folio-level permutation null
    (mean, sd, Z, one-sided p-value).
    """
    n_tot = mat.shape[0]
    if mat.shape[1] == 0 or n_a == 0 or n_a == n_tot:
        return 0.0, 0.0, 0.0, 1.0
    tot_vec = mat.sum(axis=0)
    obs_a = mat[:n_a].sum(axis=0)
    obs_b = tot_vec - obs_a
    obs = jsd_from_counts(obs_a, obs_b)

    rng = np.random.default_rng(seed)
    nulls = np.empty(n_perm, dtype=np.float64)
    idx_all = np.arange(n_tot)
    for t in range(n_perm):
        perm = rng.permutation(idx_all)
        pa = mat[perm[:n_a]].sum(axis=0)
        pb = tot_vec - pa
        nulls[t] = jsd_from_counts(pa, pb)

    mu = float(nulls.mean())
    sd = float(nulls.std(ddof=1))
    z = (obs - mu) / sd if sd > 1e-12 else 0.0
    p = float((np.sum(nulls >= obs) + 1) / (n_perm + 1))
    return obs, mu, z, p


def extract_pair_features(fls, mode: str):
    feats = []
    if mode == 'word':
        for ln in fls:
            feats.extend(ln['words'])
    elif mode == 'core':
        for ln in fls:
            feats.extend(ln['cores'])
    elif mode == 'affix':
        for ln in fls:
            for p, _c, s in ln['pcs']:
                feats.append(f"P:{p}")
                feats.append(f"S:{s}")
    elif mode == 'char3':
        for ln in fls:
            for w in ln['words']:
                sw = f"^{w}$"
                for i in range(len(sw) - 2):
                    feats.append(sw[i:i + 3])
    return feats


def eval_pair_classifier(fols_a, fols_b, mode: str, seed: int = 42):
    """Stratified 5-fold folio CV (balanced L2 LogReg) returning Acc%, AUC, top A/B features."""
    n_min = min(len(fols_a), len(fols_b))
    n_splits = min(5, n_min)
    items = [(fls, 1) for fls in fols_a] + [(fls, 0) for fls in fols_b]
    ys = np.array([y for _, y in items])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    y_true, y_prob = [], []
    top_a, top_b = Counter(), Counter()
    min_df = 2 if len(items) >= 12 else 1

    for tr_idx, te_idx in skf.split(np.zeros(len(items)), ys):
        tr_docs = [extract_pair_features(items[i][0], mode) for i in tr_idx]
        tr_y = [items[i][1] for i in tr_idx]
        te_docs = [extract_pair_features(items[i][0], mode) for i in te_idx]
        te_y = [items[i][1] for i in te_idx]

        vec = TfidfVectorizer(analyzer=lambda x: x, lowercase=False, min_df=min_df, sublinear_tf=True)
        X_tr = vec.fit_transform(tr_docs)
        X_te = vec.transform(te_docs)
        fnames = list(vec.get_feature_names_out())

        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', random_state=seed)
        clf.fit(X_tr, tr_y)
        probs = clf.predict_proba(X_te)[:, 1]
        y_true.extend(te_y)
        y_prob.extend(probs.tolist())

        coefs = clf.coef_[0]
        order = np.argsort(coefs)
        for idx in order[-5:]:
            top_a[fnames[idx]] += float(coefs[idx]) / n_splits
        for idx in order[:5]:
            top_b[fnames[idx]] += float(coefs[idx]) / n_splits

    acc = accuracy_score(y_true, [1 if p >= 0.5 else 0 for p in y_prob]) * 100.0
    auc = roc_auc_score(y_true, y_prob)
    return acc, auc, sorted(top_a.items(), key=lambda x: -x[1])[:5], sorted(top_b.items(), key=lambda x: x[1])[:5]


def compute_orthographic_profile(lines):
    """Compute orthographic & functional slot indicators for a list of lines."""
    n_tok = 0
    ch_cnt = 0
    sh_cnt = 0
    qo_cnt = 0
    edy_cnt = 0
    aiin_cnt = 0
    ol_al_cnt = 0
    one_char_cnt = 0
    # X aiin split rates: P(X followed by aiin | X + aiin or Xaiin)
    split_x = {'or': [0, 0], 'ar': [0, 0], 's': [0, 0], 'r': [0, 0]}

    for ln in lines:
        ws = ln['words']
        n_tok += len(ws)
        for i, w in enumerate(ws):
            if len(w) == 1:
                one_char_cnt += 1
            if 'ch' in w:
                ch_cnt += 1
            if 'sh' in w:
                sh_cnt += 1
            if w.startswith('qo'):
                qo_cnt += 1
            if w.endswith('edy'):
                edy_cnt += 1
            if w.endswith('aiin'):
                aiin_cnt += 1
            if w.endswith('ol') or w.endswith('al'):
                ol_al_cnt += 1
            for x in split_x:
                if w == f"{x}aiin":
                    split_x[x][1] += 1
                elif w == x and i + 1 < len(ws) and ws[i + 1] == 'aiin':
                    split_x[x][0] += 1

    def pct(a, b):
        return (100.0 * a / b) if b > 0 else 0.0

    splits = {x: pct(v[0], v[0] + v[1]) for x, v in split_x.items()}
    split_denoms = {x: v[0] + v[1] for x, v in split_x.items()}
    return {
        'n_tok': n_tok,
        'ch_share': pct(ch_cnt, ch_cnt + sh_cnt),
        'qo_pct': pct(qo_cnt, n_tok),
        'edy_pct': pct(edy_cnt, n_tok),
        'aiin_pct': pct(aiin_cnt, n_tok),
        'ol_al_pct': pct(ol_al_cnt, n_tok),
        'one_char_pct': pct(one_char_cnt, n_tok),
        'splits': splits,
        'split_denoms': split_denoms,
    }


# =============================================================================
# PART 3: C8 CONDITIONED GENERATOR ABLATION (ALL / L / H / I / HI)
# =============================================================================
def _group_key_for_line(ln, cond_mode: str):
    if cond_mode == 'ALL':
        return 'ALL'
    if cond_mode == 'L':
        return ln['lang'] if ln['lang'] else 'NONE'
    if cond_mode == 'H':
        return ln['hand'] if ln['hand'] else 'NONE'
    if cond_mode == 'I':
        return ln['illus'] if ln['illus'] else 'NONE'
    if cond_mode == 'HI':
        h = ln['hand'] if ln['hand'] else 'NONE'
        i = ln['illus'] if ln['illus'] else 'NONE'
        return f"{h}_{i}"
    raise ValueError(cond_mode)


def build_and_gen_c8_conditioned(tr_lines, te_template_lines, cond_mode: str, seed: int, min_lines: int = 50):
    """
    Strictly TRAIN-only C8 parameter builder and generator for any conditioning mode:
      ALL, L, H, I, HI.
    Rare strata (< min_lines in TRAIN) back off hierarchically:
      HI -> H -> L -> ALL;  H/I -> L -> ALL;  L -> ALL.
    ZERO access to TEST words!
    """
    sg_cache = {'ALL': build_c8_params(tr_lines)}

    # Pre-build L backoff models
    by_l = defaultdict(list)
    for ln in tr_lines:
        if ln['lang']:
            by_l[ln['lang']].append(ln)
    sg_l = {}
    for k, lns in by_l.items():
        if len(lns) >= min_lines:
            sg_l[k] = build_c8_params(lns)

    # Pre-build H backoff models (used for H and HI backoff)
    sg_h = {}
    if cond_mode in ('H', 'HI'):
        by_h = defaultdict(list)
        for ln in tr_lines:
            if ln['hand']:
                by_h[ln['hand']].append(ln)
        for k, lns in by_h.items():
            if len(lns) >= min_lines:
                sg_h[k] = build_c8_params(lns)

    # Build primary conditioned strata
    sg_primary = {}
    if cond_mode == 'ALL':
        sg_primary['ALL'] = sg_cache['ALL']
    elif cond_mode == 'L':
        sg_primary = sg_l
    elif cond_mode == 'H':
        sg_primary = sg_h
    elif cond_mode in ('I', 'HI'):
        by_k = defaultdict(list)
        for ln in tr_lines:
            by_k[_group_key_for_line(ln, cond_mode)].append(ln)
        for k, lns in by_k.items():
            if len(lns) >= min_lines:
                sg_primary[k] = build_c8_params(lns)

    # Generate folio-by-folio on te_template_lines
    fol_order = []
    by_fol = defaultdict(list)
    for ln in te_template_lines:
        f = ln['folio']
        if f not in by_fol:
            fol_order.append(f)
        by_fol[f].append(ln)

    out = []
    for idx, f in enumerate(fol_order):
        fls = by_fol[f]
        ln0 = fls[0]
        k = _group_key_for_line(ln0, cond_mode)
        if k in sg_primary:
            sg_use = sg_primary[k]
        elif cond_mode == 'HI' and ln0['hand'] in sg_h:
            sg_use = sg_h[ln0['hand']]
        elif ln0['lang'] in sg_l:
            sg_use = sg_l[ln0['lang']]
        else:
            sg_use = sg_cache['ALL']

        gen_fls = gen_c8_single_lang(sg_use, fls, seed=seed * 1009 + idx, hp=C8_FIXED_HP)
        # Preserve metadata tags for downstream analysis
        for gln, orig in zip(gen_fls, fls):
            gln['hand'] = orig['hand']
            gln['illus'] = orig['illus']
            gln['quire'] = orig['quire']
        out.extend(gen_fls)

    return out, sorted(sg_primary.keys())


def eval_c8_cond_leakfree_5fold(body_lines, cond_mode: str, n_splits: int = 5, seed: int = 42):
    """
    Strictly leak-free 5-Fold Folio CV over ALL 204 body folios:
      Inside each fold:
        - Fit C8-{cond_mode} ONLY on 4/5 tr_fols
        - Generate Syn_tr (on tr_fols) and Syn_te (on te_fols)
        - Fit L2-LogReg on (Real_tr, Syn_tr), test on unseen (Real_te, Syn_te)
    Also returns concatenated out-of-fold synthetic corpus (Syn_oof, 100% leak-free!)
    for direct structural metric comparison (Hapax%, TF2_Z, WF_d3, WF_d10, CoreMI).
    """
    r_map = group_lines_by_folio(body_lines)
    fols = sorted(r_map.keys())
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    split_pairs = []
    syn_oof_lines = []
    active_strata_counts = []

    for sp_idx, (tr_idx, te_idx) in enumerate(kf.split(fols)):
        tr_set = {fols[i] for i in tr_idx}
        te_set = {fols[i] for i in te_idx}
        tr_lines = [ln for ln in body_lines if ln['folio'] in tr_set]
        te_lines = [ln for ln in body_lines if ln['folio'] in te_set]

        syn_tr, strata = build_and_gen_c8_conditioned(tr_lines, tr_lines, cond_mode, seed=seed + sp_idx * 17)
        syn_te, _ = build_and_gen_c8_conditioned(tr_lines, te_lines, cond_mode, seed=seed + 500 + sp_idx * 17)
        active_strata_counts.append(len(strata))
        syn_oof_lines.extend(syn_te)

        s_tr_map = group_lines_by_folio(syn_tr)
        s_te_map = group_lines_by_folio(syn_te)

        tr_items = []
        for i in tr_idx:
            f = fols[i]
            tr_items.extend([(r_map[f], 1), (s_tr_map[f], 0)])
        te_items = []
        for i in te_idx:
            f = fols[i]
            te_items.extend([(r_map[f], 1), (s_te_map[f], 0)])
        split_pairs.append((tr_items, te_items))

    disc_res = {}
    for mode in ('word', 'word_bigram', 'char3', 'combined'):
        disc_res[mode] = eval_logreg_from_splits(split_pairs, mode=mode, seed=seed)

    # Restore manuscript folio order on syn_oof_lines for structural evaluation
    order_map = {f: i for i, f in enumerate(dict.fromkeys(ln['folio'] for ln in body_lines))}
    syn_oof_ordered = sorted(syn_oof_lines, key=lambda ln: order_map[ln['folio']])
    struct_res = evaluate_corpus_v47(syn_oof_ordered, n_shuf=40, seed=seed, has_eva=True)

    # Compute Hapax% on syn_oof_ordered
    wc = Counter(w for ln in syn_oof_ordered for w in ln['words'])
    hapax_pct = 100.0 * sum(1 for v in wc.values() if v == 1) / max(1, len(wc))
    struct_res['hapax_pct'] = hapax_pct
    struct_res['n_types'] = len(wc)
    struct_res['mean_strata'] = float(np.mean(active_strata_counts))
    return disc_res, struct_res


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='Voynich Phase v6.0: Complete Parser & $H vs $I vs $Q Decomposition')
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-perm', type=int, default=1000)
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 92)
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) PHASE v6.0: COMPLETE PARSER & $H vs $I vs $Q DECOMPOSITION")
    print("=" * 92)
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Parameters  : SEED={args.seed} | FOLIO_PERMUTATIONS={args.n_perm}")
    print("=" * 92, flush=True)

    # -------------------------------------------------------------------------
    # PART 1: COMPLETE CORPUS INVENTORY & BACKWARD COMPATIBILITY ASSERTION
    # -------------------------------------------------------------------------
    folios, folio_order, loci, stats = verify_backward_compatibility(args.filepath)
    body_lines = [ln for ln in loci if ln['category'] == 'P_body']
    body_vocab = {w for ln in body_lines for w in ln['words']}

    print("\n" + "=" * 92)
    print("PART 1: COMPLETE ZL3b-n.txt INVENTORY (v4/v5 P_body 100% COMPATIBILITY VERIFIED)")
    print("=" * 92)
    print(f"Folios parsed: {stats['total_folios']} | Raw loci: {stats['raw_locus_total']} | "
          f"Non-empty loci: {stats['nonempty_loci']} | Unmatched lines: {len(stats['unmatched_lines'])}")
    print(f"Total cleaned EVA tokens across ALL loci: {sum(len(ln['words']) for ln in loci):,}")
    print(f"P_body compatibility check: {len(body_lines)} lines, "
          f"{sum(len(ln['words']) for ln in body_lines):,} tokens, {len(body_vocab):,} types (EXACT MATCH with v4/v5!)\n")

    cats = ['P_body', 'Pb_bottom', 'Lf_pharma_label', 'Lz_zodiac_label', 'L_other_label', 'C_circular', 'R_radial']
    print(f"  {'Category':18s} | {'Folios':>6s} | {'Lines':>6s} | {'Tokens':>7s} | {'Types':>6s} | {'MeanLen':>7s} | {'Hapax%':>6s} | {'InBody%':>7s}")
    print("  " + "-" * 86)
    for cat in cats:
        cl = [ln for ln in loci if ln['category'] == cat]
        ws = [w for ln in cl for w in ln['words']]
        wc = Counter(ws)
        f_cnt = len({ln['folio'] for ln in cl})
        mlen = float(np.mean([len(w) for w in ws])) if ws else 0.0
        hap = 100.0 * sum(1 for v in wc.values() if v == 1) / max(1, len(wc))
        in_body_tok = 100.0 * sum(1 for w in ws if w in body_vocab) / max(1, len(ws))
        print(f"  {cat:18s} | {f_cnt:6d} | {len(cl):6d} | {len(ws):7d} | {len(wc):6d} | {mlen:7.3f} | {hap:5.1f}% | {in_body_tok:6.1f}%")

    # Cross-tabulation of ($H, $I, $L)
    print("\n[1.2] ($H, $I, $L) CROSS-TABULATION (Folios, Quires, Body Tokens, Label Tokens, Circ/Rad Tokens)")
    hil_folios = defaultdict(list)
    for f in folio_order:
        m = folios[f]
        key = (m['hand'] or '?', m['illus'] or '?', m['lang'] or '?')
        hil_folios[key].append(f)

    by_f_cat_tok = defaultdict(lambda: Counter())
    for ln in loci:
        by_f_cat_tok[ln['folio']][ln['category']] += len(ln['words'])

    print(f"  {'$H':>3s} {'$I':>3s} {'$L':>3s} | {'IllusName':14s} | {'Fols':>4s} | {'BodyF':>5s} | {'BodyTok':>7s} | {'LblTok':>6s} | {'CRTok':>5s} | Quires")
    print("  " + "-" * 88)
    for (h, il, lg) in sorted(hil_folios.keys()):
        flist = hil_folios[(h, il, lg)]
        qs = sorted({folios[f]['quire'] or '?' for f in flist})
        bt = sum(by_f_cat_tok[f]['P_body'] for f in flist)
        bf = sum(1 for f in flist if by_f_cat_tok[f]['P_body'] > 0)
        lt = sum(by_f_cat_tok[f]['Lf_pharma_label'] + by_f_cat_tok[f]['Lz_zodiac_label'] + by_f_cat_tok[f]['L_other_label'] for f in flist)
        ct = sum(by_f_cat_tok[f]['C_circular'] + by_f_cat_tok[f]['R_radial'] for f in flist)
        iname = ILLUS_NAMES.get(il, il)
        print(f"  {h:>3s} {il:>3s} {lg:>3s} | {iname:14s} | {len(flist):4d} | {bf:5d} | {bt:7d} | {lt:6d} | {ct:5d} | {','.join(qs)}")

    # -------------------------------------------------------------------------
    # PART 2: 2x2 FACTORIAL DECOMPOSITION ($H vs $I vs $Q DRIFT CONTROL)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("PART 2: SCRIBE ($H) vs ILLUSTRATION ($I) vs QUIRE ($Q) FACTORIAL DECOMPOSITION (P_body)")
    print("=" * 92, flush=True)

    body_by_fol = group_lines_by_folio(body_lines)
    body_folios_ordered = [f for f in folio_order if f in body_by_fol]

    def sel_fols(pred):
        return [body_by_fol[f] for f in body_folios_ordered if pred(folios[f])]

    # Natural controlled pairs
    h1_ih_early = sel_fols(lambda m: m['hand'] == '1' and m['illus'] == 'H' and m['lang'] == 'A' and m['quire'] in ('A', 'B', 'C', 'D'))
    h1_ih_late  = sel_fols(lambda m: m['hand'] == '1' and m['illus'] == 'H' and m['lang'] == 'A' and m['quire'] in ('E', 'F', 'G', 'H'))

    h2_ib_all = sel_fols(lambda m: m['hand'] == '2' and m['illus'] == 'B' and m['lang'] == 'B')
    h2_ib_1st, h2_ib_2nd = h2_ib_all[:len(h2_ib_all)//2], h2_ib_all[len(h2_ib_all)//2:]

    h3_is_all = sel_fols(lambda m: m['hand'] == '3' and m['illus'] == 'S' and m['lang'] == 'B')
    h3_is_1st, h3_is_2nd = h3_is_all[:len(h3_is_all)//2], h3_is_all[len(h3_is_all)//2:]

    pairs = [
        ("PURE $I #1 | H=2,L=B: Herbal(H) vs Balneo(B)",
         sel_fols(lambda m: m['hand'] == '2' and m['illus'] == 'H' and m['lang'] == 'B'),
         sel_fols(lambda m: m['hand'] == '2' and m['illus'] == 'B' and m['lang'] == 'B'),
         "H2_Herbal", "H2_Balneo"),

        ("PURE $I #2 | H=1,L=A: Herbal(H) vs Pharma(P)",
         sel_fols(lambda m: m['hand'] == '1' and m['illus'] == 'H' and m['lang'] == 'A'),
         sel_fols(lambda m: m['hand'] == '1' and m['illus'] == 'P' and m['lang'] == 'A'),
         "H1_Herbal", "H1_Pharma"),

        ("PURE $I #3 | H=3,L=B: Stars(S) vs Herbal(H)",
         sel_fols(lambda m: m['hand'] == '3' and m['illus'] == 'S' and m['lang'] == 'B'),
         sel_fols(lambda m: m['hand'] == '3' and m['illus'] == 'H' and m['lang'] == 'B'),
         "H3_Stars", "H3_Herbal"),

        ("PURE $H #1 | I=H,L=B: Hand 2 vs Hand 3",
         sel_fols(lambda m: m['hand'] == '2' and m['illus'] == 'H' and m['lang'] == 'B'),
         sel_fols(lambda m: m['hand'] == '3' and m['illus'] == 'H' and m['lang'] == 'B'),
         "H2_Herbal", "H3_Herbal"),

        ("PURE $H #2 | I=H,L=B: Hand 2 vs Hand 5",
         sel_fols(lambda m: m['hand'] == '2' and m['illus'] == 'H' and m['lang'] == 'B'),
         sel_fols(lambda m: m['hand'] == '5' and m['illus'] == 'H' and m['lang'] == 'B'),
         "H2_Herbal", "H5_Herbal"),

        ("PURE $H #3 | I=H,L=B: Hand 3 vs Hand 5",
         sel_fols(lambda m: m['hand'] == '3' and m['illus'] == 'H' and m['lang'] == 'B'),
         sel_fols(lambda m: m['hand'] == '5' and m['illus'] == 'H' and m['lang'] == 'B'),
         "H3_Herbal", "H5_Herbal"),

        ("CROSS-L $H | I=H: Hand 1(A) vs Hand 2(B)",
         sel_fols(lambda m: m['hand'] == '1' and m['illus'] == 'H' and m['lang'] == 'A'),
         sel_fols(lambda m: m['hand'] == '2' and m['illus'] == 'H' and m['lang'] == 'B'),
         "H1_HerbalA", "H2_HerbalB"),

        ("QUIRE CTL #1 | H=1,I=H,L=A: Q(A-D) vs Q(E-H)",
         h1_ih_early, h1_ih_late, "H1_Q_AD", "H1_Q_EH"),

        ("QUIRE CTL #2 | H=2,I=B,L=B: 1stHalf vs 2ndHalf",
         h2_ib_1st, h2_ib_2nd, "H2B_1st", "H2B_2nd"),

        ("QUIRE CTL #3 | H=3,I=S,L=B: 1stHalf vs 2ndHalf",
         h3_is_1st, h3_is_2nd, "H3S_1st", "H3S_2nd"),
    ]

    ext_pref = lambda fls: [p for ln in fls for p, _, _ in ln['pcs']]
    ext_suf  = lambda fls: [s for ln in fls for _, _, s in ln['pcs']]
    ext_core = lambda fls: [c for ln in fls for c in ln['cores']]
    ext_word = lambda fls: [w for ln in fls for w in ln['words']]

    print("\n[2.1] SLOT-LEVEL JSD (bits) & 1,000-FOLIO-PERMUTATION Z-SCORES (obs / Z / p)")
    print(f"  {'Comparison':46s} | {'N_f':>7s} | {'Pref JSD(Z)':>14s} | {'Suf JSD(Z)':>14s} | {'Core JSD(Z)':>14s} | {'Word JSD(Z)':>14s} | {'Top30(Z)':>12s} | {'Mid5-30(Z)':>12s}")
    print("  " + "-" * 145)

    pair_details = []
    for pidx, (label, fa, fb, na, nb) in enumerate(pairs):
        s_base = args.seed + pidx * 100
        # Prefix, Suffix, Core, Word
        m_p, na_n, _ = build_folio_count_matrix(fa, fb, ext_pref)
        m_s, _, _    = build_folio_count_matrix(fa, fb, ext_suf)
        m_c, _, _    = build_folio_count_matrix(fa, fb, ext_core)
        m_w, _, _    = build_folio_count_matrix(fa, fb, ext_word)

        # Top-30 functional candidates vs Mid-freq (5..30) content candidates
        tot_w = Counter(w for fls in (fa + fb) for ln in fls for w in ln['words'])
        top30_set = {w for w, _ in tot_w.most_common(30)}
        m_t30, _, _  = build_folio_count_matrix(fa, fb, ext_word, vocab_filter=lambda k, _: k in top30_set)
        m_mid, _, _  = build_folio_count_matrix(fa, fb, ext_word, vocab_filter=lambda k, t: 5 <= t[k] <= 30)

        jp = folio_perm_jsd(m_p, na_n, args.n_perm, s_base + 1)
        js = folio_perm_jsd(m_s, na_n, args.n_perm, s_base + 2)
        jc = folio_perm_jsd(m_c, na_n, args.n_perm, s_base + 3)
        jw = folio_perm_jsd(m_w, na_n, args.n_perm, s_base + 4)
        jt = folio_perm_jsd(m_t30, na_n, args.n_perm, s_base + 5)
        jm = folio_perm_jsd(m_mid, na_n, args.n_perm, s_base + 6)

        def fmt_jz(tup, wide=True):
            obs, _mu, z, p = tup
            star = "*" if p < 0.05 else " "
            if wide:
                return f"{obs:.4f}({z:+5.1f}){star}"
            return f"{obs:.3f}({z:+4.1f}){star}"

        nf_str = f"{len(fa):2d}v{len(fb):<2d}"
        print(f"  {label:46s} | {nf_str:>7s} | {fmt_jz(jp):>14s} | {fmt_jz(js):>14s} | "
              f"{fmt_jz(jc):>14s} | {fmt_jz(jw):>14s} | {fmt_jz(jt, False):>12s} | {fmt_jz(jm, False):>12s}", flush=True)

        # Classifiers + orthographic profile
        clf_res = {}
        for cm in ('word', 'core', 'affix', 'char3'):
            clf_res[cm] = eval_pair_classifier(fa, fb, cm, seed=args.seed)
        prof_a = compute_orthographic_profile([ln for fls in fa for ln in fls])
        prof_b = compute_orthographic_profile([ln for fls in fb for ln in fls])
        pair_details.append((label, na, nb, len(fa), len(fb), clf_res, prof_a, prof_b, (jp, js, jc, jw, jt, jm)))

    print("\n[2.2] STRATIFIED 5-FOLD FOLIO CV SEPARABILITY (Acc% / AUC) BY FEATURE LAYER")
    print(f"  {'Comparison':46s} | {'word Acc/AUC':>15s} | {'core Acc/AUC':>15s} | {'affix Acc/AUC':>15s} | {'char3 Acc/AUC':>15s}")
    print("  " + "-" * 116)
    for label, na, nb, lfa, lfb, clf_res, pa, pb, _ in pair_details:
        w_a, w_u, _, _ = clf_res['word']
        c_a, c_u, _, _ = clf_res['core']
        a_a, a_u, _, _ = clf_res['affix']
        g_a, g_u, _, _ = clf_res['char3']
        print(f"  {label:46s} | {w_a:5.1f}% / {w_u:.4f} | {c_a:5.1f}% / {c_u:.4f} | {a_a:5.1f}% / {a_u:.4f} | {g_a:5.1f}% / {g_u:.4f}")

    print("\n[2.3] ORTHOGRAPHIC HABITS & TOP DISCRIMINATIVE WORDS / CORES FOR KEY PAIRS")
    for label, na, nb, lfa, lfb, clf_res, pa, pb, _ in pair_details[:7]:
        print(f"\n  >> {label}  ({na}: {lfa}f/{pa['n_tok']}tok vs {nb}: {lfb}f/{pb['n_tok']}tok)")
        print(f"     ch/(ch+sh): {pa['ch_share']:5.1f}% vs {pb['ch_share']:5.1f}% | "
              f"qo-: {pa['qo_pct']:4.1f}% vs {pb['qo_pct']:4.1f}% | "
              f"-edy: {pa['edy_pct']:4.1f}% vs {pb['edy_pct']:4.1f}% | "
              f"-aiin: {pa['aiin_pct']:4.1f}% vs {pb['aiin_pct']:4.1f}% | "
              f"-ol/al: {pa['ol_al_pct']:4.1f}% vs {pb['ol_al_pct']:4.1f}% | "
              f"1ch: {pa['one_char_pct']:4.2f}% vs {pb['one_char_pct']:4.2f}%")
        print(f"     X aiin splits: or={pa['splits']['or']:4.1f}%({pa['split_denoms']['or']}) vs {pb['splits']['or']:4.1f}%({pb['split_denoms']['or']}) | "
              f"ar={pa['splits']['ar']:4.1f}%({pa['split_denoms']['ar']}) vs {pb['splits']['ar']:4.1f}%({pb['split_denoms']['ar']}) | "
              f"s={pa['splits']['s']:4.1f}%({pa['split_denoms']['s']}) vs {pb['splits']['s']:4.1f}%({pb['split_denoms']['s']})")
        _, _, top_wa, top_wb = clf_res['word']
        _, _, top_ca, top_cb = clf_res['core']
        print(f"     Top Words {na}: {', '.join(f'{w}({v:+.2f})' for w, v in top_wa)}")
        print(f"     Top Words {nb}: {', '.join(f'{w}({v:+.2f})' for w, v in top_wb)}")
        print(f"     Top Cores {na}: {', '.join(f'{w}({v:+.2f})' for w, v in top_ca)}")
        print(f"     Top Cores {nb}: {', '.join(f'{w}({v:+.2f})' for w, v in top_cb)}")

    # -------------------------------------------------------------------------
    # PART 3: C8 CONDITIONING ABLATION (ALL vs L vs H vs I vs HI) — LEAK-FREE 5-FOLD CV
    # -------------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("PART 3: C8 CONDITIONING ABLATION (ALL vs $L vs $H vs $I vs $H+$I) — LEAK-FREE 5-FOLD CV")
    print("=" * 92, flush=True)
    print(f"Fixed v5.6 C8 HPs: {C8_FIXED_HP}")
    print("Protocol: Strictly leak-free 5-fold folio CV over ALL 204 body folios (zero te_fols contact!).\n", flush=True)

    # Evaluate Real Voynich structural metrics once for reference
    real_struct = evaluate_corpus_v47(body_lines, n_shuf=40, seed=args.seed, has_eva=True)
    real_wc = Counter(w for ln in body_lines for w in ln['words'])
    real_struct['hapax_pct'] = 100.0 * sum(1 for v in real_wc.values() if v == 1) / len(real_wc)
    real_struct['n_types'] = len(real_wc)

    c8_modes = ['ALL', 'L', 'H', 'I', 'HI']
    c8_results = {}
    for cm in c8_modes:
        t_c = time.time()
        d_res, s_res = eval_c8_cond_leakfree_5fold(body_lines, cm, n_splits=5, seed=args.seed)
        c8_results[cm] = (d_res, s_res)
        print(f"  Completed C8-{cm:<3s} in {time.time() - t_c:5.1f}s (mean active strata={s_res['mean_strata']:.1f})", flush=True)

    print("\n[3.1] LEAK-FREE 5-FOLD CV DISCRIMINATOR (ALL 204 BODY FOLIOS, LINE-AWARE)")
    print(f"  {'Model':10s} | {'Strata':>6s} | {'word Acc/AUC':>16s} | {'bigram Acc/AUC':>16s} | {'char3 Acc/AUC':>16s} | {'combined Acc/AUC':>17s}")
    print("  " + "-" * 94)
    for cm in c8_modes:
        d_res, s_res = c8_results[cm]
        wa, wu, _, _ = d_res['word']
        ba, bu, _, _ = d_res['word_bigram']
        ca, cu, _, _ = d_res['char3']
        xa, xu, _, _ = d_res['combined']
        print(f"  C8-{cm:<7s} | {s_res['mean_strata']:6.1f} | {wa:5.1f}% / {wu:.4f}  | {ba:5.1f}% / {bu:.4f}  | {ca:5.1f}% / {cu:.4f}  | {xa:5.1f}% / {xu:.4f}")

    print("\n[3.2] OUT-OF-FOLD STRUCTURAL METRICS (100% LEAK-FREE OOF SYNTHETIC CORPUS vs REAL)")
    print(f"  {'Model':10s} | {'Types':>6s} | {'Hapax%':>7s} | {'TF2_Z':>7s} | {'WF_d3':>8s} | {'WF_d10':>8s} | {'CoreMI':>8s} | {'y->qo OR':>8s}")
    print("  " + "-" * 78)
    print(f"  {'REAL':10s} | {real_struct['n_types']:6d} | {real_struct['hapax_pct']:6.2f}% | "
          f"{real_struct['tf2_folio_z']:+7.2f} | {real_struct['nonid_wf_d3_exc']:+8.4f} | "
          f"{real_struct['nonid_wf_d10_exc']:+8.4f} | {real_struct['core_mi_int_exc']:+8.4f} | {real_struct['y_to_qo_logOR']:+8.3f}")
    for cm in c8_modes:
        _, s_res = c8_results[cm]
        print(f"  C8-{cm:<7s} | {s_res['n_types']:6d} | {s_res['hapax_pct']:6.2f}% | "
              f"{s_res['tf2_folio_z']:+7.2f} | {s_res['nonid_wf_d3_exc']:+8.4f} | "
              f"{s_res['nonid_wf_d10_exc']:+8.4f} | {s_res['core_mi_int_exc']:+8.4f} | {s_res['y_to_qo_logOR']:+8.3f}")

    print("\n[3.3] TOP RESIDUAL FEATURES FOR C8-HI (WHAT REMAINS UNEXPLAINED EVEN AFTER $H+$I CONDITIONING)")
    d_hi, _ = c8_results['HI']
    for mode in ('word', 'word_bigram', 'char3', 'combined'):
        acc, auc, tr, ts = d_hi[mode]
        print(f"  Mode={mode:<11s} (Acc={acc:5.1f}%, AUC={auc:.4f})")
        print(f"    More REAL: {', '.join(f'{k}({v:+.2f})' for k, v in tr)}")
        print(f"    More SYN : {', '.join(f'{k}({v:+.2f})' for k, v in ts)}")

    # -------------------------------------------------------------------------
    # PART 4: BASELINE MORPHOLOGICAL ANATOMY OF LABELS & CIRCULAR/RADIAL TEXTS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("PART 4: LABELS (1,112 TOKENS) & CIRCULAR/RADIAL (2,463 TOKENS) vs BODY BASELINE ANATOMY")
    print("=" * 92)
    key_func_words = ['daiin', 'chedy', 'shedy', 'ol', 'or', 'qokedy', 'qokeedy', 'chol', 'ar', 'al']
    print(f"  {'Category':18s} | {'Tok':>6s} | {'qo-%':>5s} | {'o-%':>5s} | {'y-%':>5s} | {'-dy%':>5s} | {'-aiin%':>6s} | {'-ol/al%':>7s} | {'Func10%':>7s}")
    print("  " + "-" * 86)
    for cat in cats:
        cl = [ln for ln in loci if ln['category'] == cat]
        ws = [w for ln in cl for w in ln['words']]
        pcs = [p for ln in cl for p in ln['pcs']]
        n = max(1, len(ws))
        qo_p = 100.0 * sum(1 for p, _, _ in pcs if p == 'qo') / n
        o_p  = 100.0 * sum(1 for p, _, _ in pcs if p == 'o') / n
        y_p  = 100.0 * sum(1 for p, _, _ in pcs if p == 'y') / n
        dy_p = 100.0 * sum(1 for w in ws if w.endswith('dy')) / n
        ai_p = 100.0 * sum(1 for w in ws if w.endswith('aiin')) / n
        oa_p = 100.0 * sum(1 for w in ws if w.endswith('ol') or w.endswith('al')) / n
        fn_p = 100.0 * sum(1 for w in ws if w in key_func_words) / n
        print(f"  {cat:18s} | {len(ws):6d} | {qo_p:4.1f}% | {o_p:4.1f}% | {y_p:4.1f}% | {dy_p:4.1f}% | {ai_p:5.1f}% | {oa_p:6.1f}% | {fn_p:6.1f}%")

    print("\n  Top-10 frequent words per category:")
    for cat in cats:
        ws = [w for ln in loci if ln['category'] == cat for w in ln['words']]
        top10 = Counter(ws).most_common(10)
        print(f"    {cat:18s}: {', '.join(f'{w}({c})' for w, c in top10)}")

    print("\n" + "=" * 92)
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("=" * 92)


if __name__ == '__main__':
    main()
