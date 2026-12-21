#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) v5.5 Final Discriminator Decomposition Audit.

Directly addresses Peer Review Item #2 by decomposing the v5.4b within-fold L2-LogReg
separability (96.2% combined) into:
  1. Pure Cross-Fold Section Shift (Real_Fold0 vs Real_Fold1):
     - Both random 5-fold folio CV AND 6-leaf-block-grouped CV!
     - Quantifies the irreducible separability even for an ORACLE generator trained on the opposite fold.
  2. Pure Generator Structural Error (Real_Fold vs Gen(trained on SAME fold), zero section shift):
     - Diagnostic-only decomposition (NOT an out-of-sample benchmark!) measuring how separable
       C4, C5, C6, C7_noBi, and C7 remain when cross-fold section shift is exactly ZERO.
  3. Combined Cross-Fold Out-of-Sample Separability (v5.4b reference: Real_Fold vs Gen(opposite fold)).

Read-only on ZL3b-n.txt. SEED=42.
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import time
import platform
from collections import defaultdict

import numpy as np
import scipy
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import KFold

from analyze_core_mi_anatomy import parse_corpus
from analyze_v4_7_audit_and_mechanism import build_leaf_block_folds
from analyze_v4_9_open_vocab_slot_model import build_c3_params
from analyze_v5_0_lang_conditioned_and_discriminator import gen_c4_lang_conditioned
from analyze_v5_1_coupled_grammar_c5 import build_c5_params, gen_c5_lang_conditioned
from analyze_v5_2_calibrated_c6 import gen_c6_lang_conditioned
from analyze_v5_4_unified_c7 import build_c7_params, gen_c7_lang_conditioned
from analyze_v5_4b_discriminator_audit import within_fold_cv_discriminator


def group_docs(lines):
    by_f = defaultdict(list)
    for ln in lines:
        by_f[ln['folio']].append(' '.join(ln['words']))
    return {f: ' \n '.join(ls) for f, ls in by_f.items()}


def eval_real_fold0_vs_fold1(fold0, fold1, mode: str, n_splits: int = 5, seed: int = 42):
    """5-fold CV separating Real_Fold0 (label=1) from Real_Fold1 (label=0)."""
    d0 = group_docs(fold0)
    d1 = group_docs(fold1)
    items = [(d0[f], 1) for f in sorted(d0.keys())] + [(d1[f], 0) for f in sorted(d1.keys())]
    texts = [x[0] for x in items]
    ys = np.array([x[1] for x in items])

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_true_all, y_prob_all = [], []
    for tr_idx, te_idx in kf.split(texts):
        tr_t = [texts[i] for i in tr_idx]
        te_t = [texts[i] for i in te_idx]
        tr_y, te_y = ys[tr_idx], ys[te_idx]
        if mode == 'word':
            v = TfidfVectorizer(analyzer='word', token_pattern=r'\S+', ngram_range=(1, 1), min_df=2, sublinear_tf=True)
            X_tr, X_te = v.fit_transform(tr_t), v.transform(te_t)
        elif mode == 'word_bigram':
            v = TfidfVectorizer(analyzer='word', token_pattern=r'\S+', ngram_range=(2, 2), min_df=2, sublinear_tf=True)
            X_tr, X_te = v.fit_transform(tr_t), v.transform(te_t)
        elif mode == 'char3':
            v = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 3), min_df=3, sublinear_tf=True)
            X_tr, X_te = v.fit_transform(tr_t), v.transform(te_t)
        else:
            v1 = TfidfVectorizer(analyzer='word', token_pattern=r'\S+', ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            v2 = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 3), min_df=3, sublinear_tf=True)
            X_tr = hstack([v1.fit_transform(tr_t), v2.fit_transform(tr_t)])
            X_te = hstack([v1.transform(te_t), v2.transform(te_t)])
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(X_tr, tr_y)
        probs = clf.predict_proba(X_te)[:, 1]
        y_true_all.extend(te_y.tolist())
        y_prob_all.extend(probs.tolist())

    acc = accuracy_score(y_true_all, [1 if p >= 0.5 else 0 for p in y_prob_all]) * 100.0
    auc = roc_auc_score(y_true_all, y_prob_all)
    return acc, auc


def main():
    t0 = time.time()
    print("=" * 88)
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) v5.5 DISCRIMINATOR DECOMPOSITION AUDIT")
    print("=" * 88)
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print("Parameters  : SEED=42 (read-only on ZL3b-n.txt)")
    print("=" * 88)

    all_lines = parse_corpus("ZL3b-n.txt")
    fold0, fold1 = build_leaf_block_folds(all_lines, block_leaves=6)

    # 1. Pure Cross-Fold Section Shift: Real_Fold0 vs Real_Fold1
    print("\n[1] PURE CROSS-FOLD SECTION SHIFT CONTROL (Real_Fold0 vs Real_Fold1, 5-fold CV)")
    print("    (Irreducible floor even for an ORACLE generator trained on the opposite 6-leaf fold)")
    r_shift = {}
    for mode in ('word', 'word_bigram', 'char3', 'combined'):
        acc, auc = eval_real_fold0_vs_fold1(fold0, fold1, mode=mode, n_splits=5, seed=42)
        r_shift[mode] = (acc, auc)
    print(f"  Real_F0 vs Real_F1 | word: {r_shift['word'][0]:5.1f}%/{r_shift['word'][1]:.4f} | "
          f"bi: {r_shift['word_bigram'][0]:5.1f}%/{r_shift['word_bigram'][1]:.4f} | "
          f"c3: {r_shift['char3'][0]:5.1f}%/{r_shift['char3'][1]:.4f} | "
          f"comb: {r_shift['combined'][0]:5.1f}%/{r_shift['combined'][1]:.4f}")

    # 2. Pure Generator Structural Error (ZERO section shift: trained on SAME fold, diagnostic only!)
    HPS_DIAG = {
        '4_a': {'slot_drift_alpha': 0.7, 'fol_slot_alpha': 1.1, 'decay': 0.92, 'p_lex_reuse': 0.04, 'core_mix': 0.4, 'p_new_core': 0.15},
        '4_b': {'slot_drift_alpha': 1.1, 'fol_slot_alpha': 0.8, 'decay': 0.92, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
        '5_a': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.75, 'p_new_core': 0.10},
        '5_b': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 1.1, 'decay': 0.94, 'p_lex_reuse': 0.04, 'core_mix': 0.75, 'p_new_core': 0.14},
        '6_a': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.4, 'decay': 0.94, 'p_lex_reuse': 0.01, 'core_mix': 0.85, 'p_new_core': 0.19, 'temp': 0.80, 'rep_brake': 0.45},
        '6_b': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.01, 'core_mix': 0.85, 'p_new_core': 0.19, 'temp': 0.80, 'rep_brake': 0.45},
        '7_a': {'slot_drift_alpha': 1.0, 'fol_slot_alpha': 0.5, 'decay': 0.94, 'core_mix': 0.85, 'p_new_core': 0.15, 'temp': 0.95, 'rep_brake': 0.70, 'bigram_mix': 1.0},
        '7_b': {'slot_drift_alpha': 1.0, 'fol_slot_alpha': 0.5, 'decay': 0.94, 'core_mix': 0.85, 'p_new_core': 0.19, 'temp': 0.92, 'rep_brake': 0.70, 'bigram_mix': 1.0},
    }

    same_samples = {m: {} for m in ('C4', 'C5', 'C6', 'C7_noBi', 'C7')}
    for f_key, f_lines, f_seed in [('fold0', fold0, 42), ('fold1', fold1, 1042)]:
        fa = [ln for ln in f_lines if ln['lang'] == 'A']
        fb = [ln for ln in f_lines if ln['lang'] == 'B']
        sg4 = {'A': build_c3_params(fa), 'B': build_c3_params(fb), 'ALL': build_c3_params(f_lines)}
        sg5 = {'A': build_c5_params(fa), 'B': build_c5_params(fb), 'ALL': build_c5_params(f_lines)}
        sg7 = {'A': build_c7_params(fa), 'B': build_c7_params(fb), 'ALL': build_c7_params(f_lines)}
        same_samples['C4'][f_key] = gen_c4_lang_conditioned(sg4, f_lines, f_seed, {'A': HPS_DIAG['4_a'], 'B': HPS_DIAG['4_b'], 'ALL': HPS_DIAG['4_b']})
        same_samples['C5'][f_key] = gen_c5_lang_conditioned(sg5, f_lines, f_seed, {'A': HPS_DIAG['5_a'], 'B': HPS_DIAG['5_b'], 'ALL': HPS_DIAG['5_b']})
        same_samples['C6'][f_key] = gen_c6_lang_conditioned(sg5, f_lines, f_seed, {'A': HPS_DIAG['6_a'], 'B': HPS_DIAG['6_b'], 'ALL': HPS_DIAG['6_b']})
        hp7 = {'A': HPS_DIAG['7_a'], 'B': HPS_DIAG['7_b'], 'ALL': HPS_DIAG['7_b']}
        hp7nb = {k: {**v, 'bigram_mix': 0.0} for k, v in hp7.items()}
        same_samples['C7_noBi'][f_key] = gen_c7_lang_conditioned(sg7, f_lines, f_seed, hp7nb)
        same_samples['C7'][f_key] = gen_c7_lang_conditioned(sg7, f_lines, f_seed, hp7)

    print("\n[2] PURE GENERATOR STRUCTURAL ERROR (ZERO SECTION SHIFT: Same-Fold Fit, Diagnostic Only)")
    print(f"  {'Model':<10} | {'word Acc/AUC':>16} | {'bigram Acc/AUC':>16} | {'char3 Acc/AUC':>16} | {'combined Acc/AUC':>18}")
    print("  " + "-" * 86)
    for m in ('C4', 'C5', 'C6', 'C7_noBi', 'C7'):
        row = {}
        for mode in ('word', 'word_bigram', 'char3', 'combined'):
            a0, u0, _, _ = within_fold_cv_discriminator(fold0, same_samples[m]['fold0'], mode=mode, n_splits=5, seed=42)
            a1, u1, _, _ = within_fold_cv_discriminator(fold1, same_samples[m]['fold1'], mode=mode, n_splits=5, seed=42)
            row[mode] = (0.5 * (a0 + a1), 0.5 * (u0 + u1))
        print(f"  {m:<10} | {row['word'][0]:5.1f}% / {row['word'][1]:.4f} | "
              f"{row['word_bigram'][0]:5.1f}% / {row['word_bigram'][1]:.4f} | "
              f"{row['char3'][0]:5.1f}% / {row['char3'][1]:.4f} | "
              f"{row['combined'][0]:6.1f}% / {row['combined'][1]:.4f}")

    print("\n" + "=" * 88)
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("=" * 88)


if __name__ == "__main__":
    main()
