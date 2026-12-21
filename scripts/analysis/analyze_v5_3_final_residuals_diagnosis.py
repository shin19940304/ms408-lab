#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) v5.3 Empirical Diagnosis of the Final 3 Structural Residuals:
  Part I   : Anatomy of Real Voynich Hapax Legomena (71.49% of types) vs C5/C6
             - Attested-slot recombination vs novel core vs Levenshtein-1 neighbor
             - Word-length distribution of TF=1 vs TF>=2
             - Out-of-fold char3 novelty rate (Real vs C5 vs C6)
  Part II  : Anatomy of Real-Only 2-Word Collocations (word_bigram AUC 0.7865)
             - Top frequency & top PMI word bigrams (Lang A vs Lang B)
             - Space-split test: "X aiin" vs "Xaiin" (s, or, r, l, d, o, y, ol, ar)
             - Out-of-fold bigram coverage by top-K TRAIN bigrams
  Part III : Anatomy of TF2_Z (+6.29 Real vs +16.10 C6) & Folio-Burstiness
             - Distinct folios per TF=2, TF=3..5, TF=6..20 type (Real vs C5 vs C6)
             - Ablation of C6's fol_slot_alpha vs slot_drift_alpha vs fol_novel_by_p

Read-only on ZL3b-n.txt. Single reproducible script (SEED=42).
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import os
import sys
import math
import time
import platform
from collections import Counter, defaultdict

import numpy as np
import scipy

from analyze_core_mi_anatomy import parse_corpus
from benchmark_route_b_v2 import decompose_pcs
from analyze_v4_7_audit_and_mechanism import build_leaf_block_folds, evaluate_corpus_v47
from analyze_v5_1_coupled_grammar_c5 import build_c5_params, gen_c5_lang_conditioned
from analyze_v5_2_calibrated_c6 import gen_c6_lang_conditioned


def lev1_fast(a: str, b: str) -> bool:
    """True iff Levenshtein distance(a, b) <= 1."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if a == b:
        return True
    if la == lb:
        diffs = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                diffs += 1
                if diffs > 1:
                    return False
        return True
    # Ensure a is shorter
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diffs = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def char3_set(word: str) -> set:
    s = f"^{word}$"
    return {s[i:i + 3] for i in range(len(s) - 2)}


def get_tokens_by_folio(lines):
    by_fol = defaultdict(list)
    for l in lines:
        by_fol[l['folio']].extend(l['words'])
    return by_fol


def analyze_hapax_anatomy(lines, label: str):
    all_toks = [w for l in lines for w in l['words']]
    tf = Counter(all_toks)
    hapax_words = [w for w, c in tf.items() if c == 1]
    multi_words = {w for w, c in tf.items() if c >= 2}

    # Slot inventories of TF>=2 words
    p_multi, c_multi, s_multi = set(), set(), set()
    pc_multi = set()
    c3_multi = set()
    multi_by_len = defaultdict(list)
    for w in multi_words:
        p, c, s = decompose_pcs(w)
        p_multi.add(p)
        c_multi.add(c)
        s_multi.add(s)
        pc_multi.add((p, c))
        c3_multi.update(char3_set(w))
        multi_by_len[len(w)].append(w)

    # Folio map for hapax
    by_fol = get_tokens_by_folio(lines)
    fol_multi = {}
    for fol, toks in by_fol.items():
        fol_multi[fol] = {w for w in toks if tf[w] >= 2}
    hapax_fol = {}
    for fol, toks in by_fol.items():
        for w in toks:
            if tf[w] == 1:
                hapax_fol[w] = fol

    n_hap = len(hapax_words)
    n_all_slots_known = 0
    n_pc_known_s_known = 0
    n_novel_core = 0
    n_novel_char3 = 0
    n_lev1_corpus = 0
    n_lev1_same_fol = 0

    for w in hapax_words:
        p, c, s = decompose_pcs(w)
        if p in p_multi and c in c_multi and s in s_multi:
            n_all_slots_known += 1
        if (p, c) in pc_multi and s in s_multi:
            n_pc_known_s_known += 1
        if c not in c_multi:
            n_novel_core += 1
        if any(g not in c3_multi for g in char3_set(w)):
            n_novel_char3 += 1

        # Lev-1 in same folio (among TF>=2)
        fol = hapax_fol[w]
        lw = len(w)
        if any(abs(len(mw) - lw) <= 1 and lev1_fast(w, mw) for mw in fol_multi[fol]):
            n_lev1_same_fol += 1
            n_lev1_corpus += 1
        else:
            # Check corpus-wide TF>=2 of length lw-1..lw+1
            found = False
            for cl in (lw - 1, lw, lw + 1):
                for mw in multi_by_len.get(cl, ()):
                    if lev1_fast(w, mw):
                        found = True
                        break
                if found:
                    break
            if found:
                n_lev1_corpus += 1

    len_hap = np.mean([len(w) for w in hapax_words])
    len_mul_types = np.mean([len(w) for w in multi_words])
    len_mul_toks = np.mean([len(w) for w in all_toks if tf[w] >= 2])
    hap_tok_share = n_hap / len(all_toks) * 100.0
    hap_type_share = n_hap / len(tf) * 100.0

    print(f"  [{label}] Types={len(tf)} | Hapax={n_hap} ({hap_type_share:.2f}% types, {hap_tok_share:.2f}% tokens)")
    print(f"    Mean Len: Hapax={len_hap:.3f} | TF>=2 types={len_mul_types:.3f} | TF>=2 tokens={len_mul_toks:.3f}")
    print(f"    Slots all in TF>=2 (p,c,s)   : {n_all_slots_known:4d} / {n_hap} ({100.0*n_all_slots_known/n_hap:.1f}%)")
    print(f"    (p,c) pair & s in TF>=2      : {n_pc_known_s_known:4d} / {n_hap} ({100.0*n_pc_known_s_known/n_hap:.1f}%)")
    print(f"    Novel core (c not in TF>=2)  : {n_novel_core:4d} / {n_hap} ({100.0*n_novel_core/n_hap:.1f}%)")
    print(f"    Contains unseen char3        : {n_novel_char3:4d} / {n_hap} ({100.0*n_novel_char3/n_hap:.1f}%)")
    print(f"    Lev<=1 to TF>=2 (same folio) : {n_lev1_same_fol:4d} / {n_hap} ({100.0*n_lev1_same_fol/n_hap:.1f}%)")
    print(f"    Lev<=1 to TF>=2 (any corpus) : {n_lev1_corpus:4d} / {n_hap} ({100.0*n_lev1_corpus/n_hap:.1f}%)")


def analyze_bigrams(lines):
    uni_all = Counter()
    bi_all = Counter()
    bi_lang = {'A': Counter(), 'B': Counter()}
    uni_lang = {'A': Counter(), 'B': Counter()}
    total_bi = 0
    total_uni = 0

    for l in lines:
        toks = l['words']
        lang = l['lang']
        for w in toks:
            uni_all[w] += 1
            total_uni += 1
            if lang in ('A', 'B'):
                uni_lang[lang][w] += 1
        for a, b in zip(toks, toks[1:]):
            bi_all[(a, b)] += 1
            total_bi += 1
            if lang in ('A', 'B'):
                bi_lang[lang][(a, b)] += 1

    print(f"  Total within-line bigrams: {total_bi} | Unique bigrams: {len(bi_all)}")
    print("\n  [2.1] Top 20 Most Frequent Within-Line Word Bigrams (Real Voynich):")
    print(f"    {'Bigram':<22} | {'Count':>5} | {'LangA':>5} | {'LangB':>5} | {'PMI':>6} | {'ExpIndep':>8}")
    print("    " + "-" * 66)
    for (a, b), cnt in bi_all.most_common(20):
        pa = uni_all[a] / total_uni
        pb = uni_all[b] / total_uni
        pab = cnt / total_bi
        pmi = math.log2(pab / (pa * pb))
        exp = pa * pb * total_bi
        print(f"    {a + ' ' + b:<22} | {cnt:5d} | {bi_lang['A'][(a,b)]:5d} | {bi_lang['B'][(a,b)]:5d} | {pmi:+6.2f} | {exp:8.2f}")

    print("\n  [2.2] Top 20 Highest-PMI Word Bigrams (Count >= 10):")
    pmi_rows = []
    for (a, b), cnt in bi_all.items():
        if cnt < 10:
            continue
        pa = uni_all[a] / total_uni
        pb = uni_all[b] / total_uni
        pab = cnt / total_bi
        pmi = math.log2(pab / (pa * pb))
        exp = pa * pb * total_bi
        pmi_rows.append((pmi, cnt, a, b, exp))
    pmi_rows.sort(reverse=True)
    print(f"    {'Bigram':<22} | {'Count':>5} | {'LangA':>5} | {'LangB':>5} | {'PMI':>6} | {'ExpIndep':>8}")
    print("    " + "-" * 66)
    for pmi, cnt, a, b, exp in pmi_rows[:20]:
        print(f"    {a + ' ' + b:<22} | {cnt:5d} | {bi_lang['A'][(a,b)]:5d} | {bi_lang['B'][(a,b)]:5d} | {pmi:+6.2f} | {exp:8.2f}")

    print("\n  [2.3] Space-Split Diagnostic: 'X aiin' vs 'Xaiin' (and 'X ar'/'X al'/'X ol'):")
    prefixes_test = ['s', 'or', 'r', 'l', 'd', 'o', 'y', 'ol', 'ar', 'al', 'qok', 'ok', 'ot', 'ch', 'sh']
    print(f"    {'Prefix X':<8} | {'X aiin':>7} | {'Xaiin':>7} | {'Split%':>7} | {'A(X aiin/Xaiin)':>16} | {'B(X aiin/Xaiin)':>16}")
    print("    " + "-" * 74)
    for px in prefixes_test:
        sp = bi_all[(px, 'aiin')]
        jn = uni_all[px + 'aiin']
        if sp + jn == 0:
            continue
        sp_pct = 100.0 * sp / (sp + jn)
        a_sp, a_jn = bi_lang['A'][(px, 'aiin')], uni_lang['A'][px + 'aiin']
        b_sp, b_jn = bi_lang['B'][(px, 'aiin')], uni_lang['B'][px + 'aiin']
        print(f"    {px:<8} | {sp:7d} | {jn:7d} | {sp_pct:6.1f}% | {f'{a_sp}/{a_jn}':>16} | {f'{b_sp}/{b_jn}':>16}")

    # Also check how many bigrams are exact consecutive repeats vs distinct collocations
    n_rep = sum(cnt for (a, b), cnt in bi_all.items() if a == b)
    n_ge3 = sum(cnt for (a, b), cnt in bi_all.items() if cnt >= 3)
    n_ge5 = sum(cnt for (a, b), cnt in bi_all.items() if cnt >= 5)
    print(f"\n  [2.4] Bigram Concentration: exact-repeat={n_rep} ({100*n_rep/total_bi:.2f}%), "
          f"count>=3 covers {100*n_ge3/total_bi:.1f}% tokens ({sum(1 for c in bi_all.values() if c>=3)} types), "
          f"count>=5 covers {100*n_ge5/total_bi:.1f}% tokens ({sum(1 for c in bi_all.values() if c>=5)} types)")


def analyze_folio_burstiness(lines, label: str):
    by_fol = get_tokens_by_folio(lines)
    tf = Counter(w for l in lines for w in l['words'])
    fol_counts = defaultdict(Counter)
    for fol, toks in by_fol.items():
        for w in toks:
            fol_counts[w][fol] += 1

    # For TF=2, TF=3..5, TF=6..20, compute mean distinct folios and % confined to 1 folio
    print(f"  [{label}] Folio-Clustering by Word Frequency Band:")
    for band_name, lo, hi in [("TF=2", 2, 2), ("TF=3..5", 3, 5), ("TF=6..20", 6, 20), ("TF>=21", 21, 999999)]:
        ws = [w for w, c in tf.items() if lo <= c <= hi]
        if not ws:
            continue
        n_fols = [len(fol_counts[w]) for w in ws]
        one_fol = sum(1 for nf in n_fols if nf == 1) / len(ws) * 100.0
        mean_nf = float(np.mean(n_fols))
        mean_tf = float(np.mean([tf[w] for w in ws]))
        # Concentration ratio: (total_count / n_folios)
        conc = float(np.mean([tf[w] / len(fol_counts[w]) for w in ws]))
        print(f"    {band_name:<9} (n={len(ws):4d} types): mean_TF={mean_tf:5.2f} | mean_folios={mean_nf:5.2f} | 1-folio-only={one_fol:5.1f}% | tok/fol={conc:4.2f}")


def main():
    t0 = time.time()
    print("=" * 88)
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) v5.3 FINAL RESIDUALS EMPIRICAL DIAGNOSIS")
    print("=" * 88)
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}")
    print("Parameters  : SEED=42 (read-only on ZL3b-n.txt)")
    print("=" * 88)

    lines = parse_corpus("ZL3b-n.txt")
    print(f"Loaded ZL3b-n.txt: {len(lines)} lines, {sum(len(l['words']) for l in lines)} tokens\n")

    # Build 2-fold stitched C5 and C6 corpora using exact v5.1/v5.2 TRAIN-selected HPs
    fold0, fold1 = build_leaf_block_folds(lines, block_leaves=6)
    folds = [(fold0, fold1), (fold1, fold0)]
    hp_c5 = {
        'A': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.0, 'core_mix': 0.85, 'p_new_core': 0.16},
        'B': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.0, 'core_mix': 0.85, 'p_new_core': 0.16},
        'ALL': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.0, 'core_mix': 0.85, 'p_new_core': 0.16},
    }
    hp_c6_by_fold = [
        {
            'A': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.4, 'decay': 0.94, 'p_lex_reuse': 0.02, 'core_mix': 0.85, 'p_new_core': 0.16, 'temp': 0.85, 'rep_brake': 0.45},
            'B': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.0,  'core_mix': 0.85, 'p_new_core': 0.16, 'temp': 0.75, 'rep_brake': 0.45},
            'ALL': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.0,  'core_mix': 0.85, 'p_new_core': 0.16, 'temp': 0.75, 'rep_brake': 0.45},
        },
        {
            'A': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.4, 'decay': 0.94, 'p_lex_reuse': 0.0,  'core_mix': 0.85, 'p_new_core': 0.22, 'temp': 0.75, 'rep_brake': 0.45},
            'B': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.02, 'core_mix': 0.85, 'p_new_core': 0.22, 'temp': 0.85, 'rep_brake': 0.45},
            'ALL': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.02, 'core_mix': 0.85, 'p_new_core': 0.22, 'temp': 0.85, 'rep_brake': 0.45},
        },
    ]

    c5_stitched, c6_stitched = [], []
    # Also test C6 ablation with fol_slot_alpha=0.0 to isolate TF2_Z driver!
    c6_nofol_stitched = []
    for f_idx, (tr_lines, te_lines) in enumerate(folds):
        sg_map = {
            'A': build_c5_params([l for l in tr_lines if l['lang'] == 'A']),
            'B': build_c5_params([l for l in tr_lines if l['lang'] == 'B']),
            'ALL': build_c5_params(tr_lines),
        }
        c5_stitched.extend(gen_c5_lang_conditioned(sg_map, te_lines, 42 + f_idx, hp_c5))
        c6_stitched.extend(gen_c6_lang_conditioned(sg_map, te_lines, 42 + f_idx, hp_c6_by_fold[f_idx]))
        hp_nofol = {
            lang: {**cfg, 'fol_slot_alpha': 0.0}
            for lang, cfg in hp_c6_by_fold[f_idx].items()
        }
        c6_nofol_stitched.extend(gen_c6_lang_conditioned(sg_map, te_lines, 42 + f_idx, hp_nofol))

    print("=" * 88)
    print("PART I: HAPAX LEGOMENA ANATOMY (REAL VOYNICH vs C5 vs C6)")
    print("=" * 88)
    analyze_hapax_anatomy(lines, "Real Voynich")
    print()
    analyze_hapax_anatomy(c5_stitched, "C5 Stitched")
    print()
    analyze_hapax_anatomy(c6_stitched, "C6 Stitched")

    # Out-of-fold char3 novelty check (TRAIN -> TEST)
    print("\n  [1.2] Out-of-Fold char3 Novelty (TEST tokens containing char3 never seen in TRAIN):")
    for name, corpus in [("Real Voynich", lines), ("C5 Stitched", c5_stitched), ("C6 Stitched", c6_stitched)]:
        # Map folios to fold index
        f0_fols = {l['folio'] for l in folds[0][1]}
        tr0 = [l for l in corpus if l['folio'] not in f0_fols]
        te0 = [l for l in corpus if l['folio'] in f0_fols]
        # For synthetic stitched, compare against Real TRAIN char3!
        real_tr0_c3 = set()
        for l in folds[0][0]:
            for w in l['words']:
                real_tr0_c3.update(char3_set(w))
        te_toks = [w for l in te0 for w in l['words']]
        te_types = set(te_toks)
        tok_nov = sum(1 for w in te_toks if any(g not in real_tr0_c3 for g in char3_set(w)))
        typ_nov = sum(1 for w in te_types if any(g not in real_tr0_c3 for g in char3_set(w)))
        print(f"    {name:<14}: {tok_nov:4d}/{len(te_toks)} tokens ({100*tok_nov/len(te_toks):.2f}%) | "
              f"{typ_nov:4d}/{len(te_types)} types ({100*typ_nov/len(te_types):.2f}%)")

    print("\n" + "=" * 88)
    print("PART II: WORD BIGRAM COLLOCATION & SPACE-SPLIT ANATOMY (REAL VOYNICH)")
    print("=" * 88)
    analyze_bigrams(lines)

    # Out-of-fold bigram persistence: how often do TRAIN top-K bigrams recur in TEST?
    print("\n  [2.5] Out-of-Fold Bigram Generalization (TRAIN -> TEST):")
    for K in (20, 50, 100, 250, 500):
        tot_te_bi = 0
        hit_te_bi = 0
        for tr_l, te_l in folds:
            tr_bi = Counter((a, b) for l in tr_l for a, b in zip(l['words'], l['words'][1:]))
            topk = {bg for bg, _ in tr_bi.most_common(K)}
            for l in te_l:
                for bg in zip(l['words'], l['words'][1:]):
                    tot_te_bi += 1
                    if bg in topk:
                        hit_te_bi += 1
        print(f"    TRAIN Top-{K:<3d} bigrams cover {hit_te_bi:4d}/{tot_te_bi} ({100*hit_te_bi/tot_te_bi:.2f}%) of TEST bigrams")

    print("\n" + "=" * 88)
    print("PART III: TF2_Z & FOLIO-CLUSTERING ANATOMY (REAL vs C5 vs C6 vs C6-NoFolBoost)")
    print("=" * 88)
    analyze_folio_burstiness(lines, "Real Voynich")
    print()
    analyze_folio_burstiness(c5_stitched, "C5 Stitched")
    print()
    analyze_folio_burstiness(c6_stitched, "C6 Stitched")
    print()
    analyze_folio_burstiness(c6_nofol_stitched, "C6 (fol_slot_alpha=0)")

    # Evaluate TF2_Z and WF_d1/d3/d10 on C6 vs C6_nofol directly!
    print("\n  [3.2] Direct Metric Check (Real vs C6 vs C6-NoFolBoost, n_shuf=60):")
    for name, corp in [("Real Voynich", lines), ("C6 Stitched", c6_stitched), ("C6 (fol_slot_alpha=0)", c6_nofol_stitched)]:
        m = evaluate_corpus_v47(corp, seed=42, n_shuf=60, has_eva=True)
        n_types = len({w for l in corp for w in l['words']})
        print(f"    {name:<22}: Types={n_types:4d} | TF2_Z={m['tf2_folio_z']:+6.2f} | "
              f"WF_d1={m['nonid_wf_d1_exc']:+.4f} | WF_d3={m['nonid_wf_d3_exc']:+.4f} | WF_d10={m['nonid_wf_d10_exc']:+.4f} | "
              f"Heaps={m['heaps_beta']:.3f}")

    print("\n" + "=" * 88)
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("=" * 88)


if __name__ == "__main__":
    main()
