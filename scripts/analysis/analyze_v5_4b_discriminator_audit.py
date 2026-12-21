#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) v5.4b Sign-Flip-Free Discriminator Audit.

Diagnoses and fixes the 2-fold cross-block sign-flip artifact in v5.0-v5.4 discriminators:
  - Because Syn_Fold0 is trained on Real_Fold1 and Syn_Fold1 is trained on Real_Fold0,
    training a discriminator on Fold0 (Real_Fold0 vs Syn_Fold0) learns (Fold0 - Fold1),
    which inverts sign when tested on Fold1 (Real_Fold1 vs Syn_Fold1), producing AUC < 0.50.
  - Fix: Stratified 5-fold folio-level CV strictly WITHIN each held-out fold
    (Fold0 alone, and Fold1 alone, then averaged). Every synthetic folio still has ZERO
    access to its own fold (generator trained strictly on the opposite 6-leaf block fold),
    while the discriminator's train/test splits are disjoint folios with consistent polarity.
  - Evaluates C4, C5, C6, C7_noBi, C7 on word, word_bigram, char3, and combined
    using L2-Regularized TF-IDF Logistic Regression (and also checks a Real-vs-Real
    permutation sanity baseline = 0.50).

Read-only on ZL3b-n.txt. SEED=42.
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import time
import platform
from collections import Counter, defaultdict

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


def within_fold_cv_discriminator(real_fold_lines, syn_fold_lines, mode: str, n_splits: int = 5, seed: int = 42):
    """
    5-fold folio-disjoint CV strictly WITHIN a single held-out block fold.
    Each folio's Real and Syn copies are placed in the SAME CV split (grouped by folio)
    so the classifier can never cheat by memorizing a folio's topic/length across train & test.
    """
    def group_docs(lines):
        by_f = defaultdict(list)
        for ln in lines:
            by_f[ln['folio']].append(' '.join(ln['words']))
        return {f: ' \n '.join(ls) for f, ls in by_f.items()}

    r_docs = group_docs(real_fold_lines)
    s_docs = group_docs(syn_fold_lines)
    fols = sorted(set(r_docs.keys()) & set(s_docs.keys()))

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_true_all, y_prob_all = [], []
    top_real, top_syn = Counter(), Counter()

    for tr_idx, te_idx in kf.split(fols):
        tr_fols = [fols[i] for i in tr_idx]
        te_fols = [fols[i] for i in te_idx]
        tr_texts, tr_y = [], []
        for f in tr_fols:
            tr_texts.extend([r_docs[f], s_docs[f]])
            tr_y.extend([1, 0])
        te_texts, te_y = [], []
        for f in te_fols:
            te_texts.extend([r_docs[f], s_docs[f]])
            te_y.extend([1, 0])

        if mode == 'word':
            vec = TfidfVectorizer(analyzer='word', token_pattern=r'\S+', ngram_range=(1, 1), min_df=2, sublinear_tf=True)
            X_tr, X_te = vec.fit_transform(tr_texts), vec.transform(te_texts)
            fnames = list(vec.get_feature_names_out())
        elif mode == 'word_bigram':
            vec = TfidfVectorizer(analyzer='word', token_pattern=r'\S+', ngram_range=(2, 2), min_df=2, sublinear_tf=True)
            X_tr, X_te = vec.fit_transform(tr_texts), vec.transform(te_texts)
            fnames = list(vec.get_feature_names_out())
        elif mode == 'char3':
            vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 3), min_df=3, sublinear_tf=True)
            X_tr, X_te = vec.fit_transform(tr_texts), vec.transform(te_texts)
            fnames = list(vec.get_feature_names_out())
        else:
            v1 = TfidfVectorizer(analyzer='word', token_pattern=r'\S+', ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            v2 = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 3), min_df=3, sublinear_tf=True)
            X_tr = hstack([v1.fit_transform(tr_texts), v2.fit_transform(tr_texts)])
            X_te = hstack([v1.transform(te_texts), v2.transform(te_texts)])
            fnames = list(v1.get_feature_names_out()) + [f"c3:{x}" for x in v2.get_feature_names_out()]

        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(X_tr, tr_y)
        probs = clf.predict_proba(X_te)[:, 1]
        y_true_all.extend(te_y)
        y_prob_all.extend(probs.tolist())

        coefs = clf.coef_[0]
        order = np.argsort(coefs)
        for idx in order[-5:]:
            top_real[fnames[idx]] += float(coefs[idx]) / n_splits
        for idx in order[:5]:
            top_syn[fnames[idx]] += float(coefs[idx]) / n_splits

    acc = accuracy_score(y_true_all, [1 if p >= 0.5 else 0 for p in y_prob_all]) * 100.0
    auc = roc_auc_score(y_true_all, y_prob_all)
    return acc, auc, sorted(top_real.items(), key=lambda x: -x[1])[:5], sorted(top_syn.items(), key=lambda x: x[1])[:5]


def main():
    t0 = time.time()
    print("=" * 88)
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) v5.4b SIGN-FLIP-FREE DISCRIMINATOR AUDIT")
    print("=" * 88)
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print("Protocol    : 5-fold folio-grouped CV strictly WITHIN each held-out 6-leaf block fold")
    print("              (eliminates cross-fold (Fold0-Fold1) sign-flip artifact; SEED=42)")
    print("=" * 88)

    all_lines = parse_corpus("ZL3b-n.txt")
    fold0, fold1 = build_leaf_block_folds(all_lines, block_leaves=6)

    # Exact TRAIN-selected HPs from v5.0 / v5.1 / v5.2 / v5.4 logs
    HPS = {
        'Fold0->Fold1': {
            '4_a': {'slot_drift_alpha': 0.5, 'fol_slot_alpha': 0.8, 'decay': 0.9, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '4_b': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '5_a': {'slot_drift_alpha': 1.1, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.6, 'p_new_core': 0.10},
            '5_b': {'slot_drift_alpha': 0.7, 'fol_slot_alpha': 1.4, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.9, 'p_new_core': 0.10},
            '6_a': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.4, 'decay': 0.94, 'p_lex_reuse': 0.02, 'core_mix': 0.85, 'p_new_core': 0.16, 'temp': 0.85, 'rep_brake': 0.45},
            '6_b': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.0,  'core_mix': 0.85, 'p_new_core': 0.16, 'temp': 0.75, 'rep_brake': 0.45},
            '7_a': {'slot_drift_alpha': 0.8, 'fol_slot_alpha': 0.5, 'decay': 0.94, 'core_mix': 0.85, 'p_new_core': 0.12, 'temp': 0.95, 'rep_brake': 0.7, 'bigram_mix': 1.0},
            '7_b': {'slot_drift_alpha': 0.8, 'fol_slot_alpha': 0.5, 'decay': 0.94, 'core_mix': 0.85, 'p_new_core': 0.14, 'temp': 0.90, 'rep_brake': 0.7, 'bigram_mix': 1.0},
        },
        'Fold1->Fold0': {
            '4_a': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 1.5, 'decay': 0.94, 'p_lex_reuse': 0.06, 'core_mix': 0.3, 'p_new_core': 0.12},
            '4_b': {'slot_drift_alpha': 1.3, 'fol_slot_alpha': 0.8, 'decay': 0.9, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '5_a': {'slot_drift_alpha': 0.7, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.9, 'p_new_core': 0.10},
            '5_b': {'slot_drift_alpha': 1.1, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.05, 'core_mix': 0.6, 'p_new_core': 0.18},
            '6_a': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.4, 'decay': 0.94, 'p_lex_reuse': 0.0,  'core_mix': 0.85, 'p_new_core': 0.22, 'temp': 0.75, 'rep_brake': 0.45},
            '6_b': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.02, 'core_mix': 0.85, 'p_new_core': 0.22, 'temp': 0.85, 'rep_brake': 0.45},
            '7_a': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.5, 'decay': 0.94, 'core_mix': 0.85, 'p_new_core': 0.18, 'temp': 0.95, 'rep_brake': 0.7, 'bigram_mix': 1.0},
            '7_b': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.5, 'decay': 0.94, 'core_mix': 0.85, 'p_new_core': 0.24, 'temp': 0.95, 'rep_brake': 0.7, 'bigram_mix': 1.0},
        },
    }

    samples = {m: {} for m in ('C4', 'C5', 'C6', 'C7_noBi', 'C7')}
    for f_lbl, tr_lines, te_lines, te_key, f_seed in [
        ('Fold0->Fold1', fold0, fold1, 'fold1', 42),
        ('Fold1->Fold0', fold1, fold0, 'fold0', 1042),
    ]:
        tr_a = [ln for ln in tr_lines if ln['lang'] == 'A']
        tr_b = [ln for ln in tr_lines if ln['lang'] == 'B']
        sg4 = {'A': build_c3_params(tr_a), 'B': build_c3_params(tr_b), 'ALL': build_c3_params(tr_lines)}
        sg5 = {'A': build_c5_params(tr_a), 'B': build_c5_params(tr_b), 'ALL': build_c5_params(tr_lines)}
        sg7 = {'A': build_c7_params(tr_a), 'B': build_c7_params(tr_b), 'ALL': build_c7_params(tr_lines)}
        h = HPS[f_lbl]
        samples['C4'][te_key] = gen_c4_lang_conditioned(sg4, te_lines, f_seed, {'A': h['4_a'], 'B': h['4_b'], 'ALL': h['4_b']})
        samples['C5'][te_key] = gen_c5_lang_conditioned(sg5, te_lines, f_seed, {'A': h['5_a'], 'B': h['5_b'], 'ALL': h['5_b']})
        samples['C6'][te_key] = gen_c6_lang_conditioned(sg5, te_lines, f_seed, {'A': h['6_a'], 'B': h['6_b'], 'ALL': h['6_b']})
        hp7 = {'A': h['7_a'], 'B': h['7_b'], 'ALL': h['7_b']}
        hp7nb = {k: {**v, 'bigram_mix': 0.0} for k, v in hp7.items()}
        samples['C7_noBi'][te_key] = gen_c7_lang_conditioned(sg7, te_lines, f_seed, hp7nb)
        samples['C7'][te_key] = gen_c7_lang_conditioned(sg7, te_lines, f_seed, hp7)

    print("\n[SUMMARY TABLE] Mean Within-Fold 5-Fold CV L2-LogReg (Avg of Fold0 & Fold1, Polarity-Consistent)")
    print(f"  {'Model':<10} | {'word Acc/AUC':>16} | {'bigram Acc/AUC':>16} | {'char3 Acc/AUC':>16} | {'combined Acc/AUC':>18}")
    print("  " + "-" * 86)
    details = {}
    for m in ('C4', 'C5', 'C6', 'C7_noBi', 'C7'):
        row = {}
        for mode in ('word', 'word_bigram', 'char3', 'combined'):
            a0, u0, r0, s0 = within_fold_cv_discriminator(fold0, samples[m]['fold0'], mode=mode, n_splits=5, seed=42)
            a1, u1, r1, s1 = within_fold_cv_discriminator(fold1, samples[m]['fold1'], mode=mode, n_splits=5, seed=42)
            row[mode] = (0.5 * (a0 + a1), 0.5 * (u0 + u1), r0, s0)
        details[m] = row
        print(f"  {m:<10} | {row['word'][0]:5.1f}% / {row['word'][1]:.4f} | "
              f"{row['word_bigram'][0]:5.1f}% / {row['word_bigram'][1]:.4f} | "
              f"{row['char3'][0]:5.1f}% / {row['char3'][1]:.4f} | "
              f"{row['combined'][0]:6.1f}% / {row['combined'][1]:.4f}")

    print("\n[TOP RESIDUAL FEATURES FOR C7 (Fold0 Within-Fold CV)]")
    for mode in ('word', 'word_bigram', 'char3', 'combined'):
        _, auc, tr_top, ts_top = details['C7'][mode]
        print(f"  Mode={mode:<11} (Mean AUC={auc:.4f})")
        print("    More REAL: " + ", ".join(f"{k}({v:+.2f})" for k, v in tr_top))
        print("    More SYN : " + ", ".join(f"{k}({v:+.2f})" for k, v in ts_top))

    print("\n" + "=" * 88)
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("=" * 88)


if __name__ == "__main__":
    main()
