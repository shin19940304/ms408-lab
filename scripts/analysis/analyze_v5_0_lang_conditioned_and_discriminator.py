#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) v5.0 Verification Script:
  PART I  : Currier Language A / B Conditioned Open-Vocab Slot-Drift Model (C4)
            Clean 1-factor ablation over C3b (pooled) on the exact 6-Leaf Block 2-Fold CV
            (zero r/v leak, TRAIN-only tuning, symmetric n_shuf=60), evaluated on ALL,
            Lang A only, and Lang B only.
  PART II : Adversarial Falsification — 6 Brand-New, Never-Tuned Structural Diagnostics
            trying to break C4 vs Real Voynich:
              1. Word-length distribution (mean, SD, histogram TVD)
              2. Frequency spectrum (top-10%, top-50%, hapax%, Zipf slope)
              3. Exact short-range repetition (w_i==w_{i+1}, w_i==w_{i+2})
              4. Boundary & paragraph profile (P1_Start p/f%, LineEnd -m% vs Pend_Last -m%)
              5. Held-out Folio-Level Real-vs-C4 Discriminator (2-Fold CV, word & char 3-gram
                 log-odds Naive Bayes) -> AUC/Accuracy + Top Discriminative Features revealing
                 what Real Voynich still has that C4 lacks!
              6. Side-by-side visual text sample (Real vs C4 on held-out folio).

Read-only on ZL3b-n.txt. All numbers in the v5.0 report must match this script's log 1-to-1.
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import os
import sys
import re
import math
import time
import argparse
import platform
from collections import Counter, defaultdict

import numpy as np
import scipy
from scipy.stats import spearmanr

from analyze_core_mi_anatomy import parse_corpus, get_core
from benchmark_route_b_v2 import decompose_pcs, mean_ci95
from analyze_v4_7_audit_and_mechanism import (
    evaluate_corpus_v47,
    eval_batch_parallel,
    build_leaf_block_folds,
    UNIV_V47,
    VOY_V47,
)
from analyze_v4_8_slot_drift_and_k1_wall import tune_c_on_train_only
from analyze_v4_9_open_vocab_slot_model import (
    build_c3_params,
    gen_c3_model,
    tune_c3_on_train_only,
)


# =============================================================================
# PART I: CURRIER-CONDITIONED SLOT-DRIFT MODEL (C4)
# =============================================================================
def gen_c4_lang_conditioned(sg_by_lang: dict, template_lines, seed: int, hp_by_lang: dict):
    """
    Exact same generator as C3b, except each folio uses the TRAIN-only parameter table
    and TRAIN-only hyperparameters of its Currier language ('A', 'B', or fallback 'ALL').
    ZERO access to TEST words.
    """
    # Group template lines by contiguous folio blocks while preserving original order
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
        gen_fl = gen_c3_model(sg_by_lang[key], fls, seed=seed * 1009 + idx, hp=hp_by_lang[key])
        out.extend(gen_fl)
    return out


# =============================================================================
# PART II: ADVERSARIAL FALSIFICATION DIAGNOSTICS (NEVER-TUNED TESTS)
# =============================================================================
def compute_unseen_diagnostics(lines):
    """Compute 4 families of NEVER-TUNED structural diagnostics on a corpus."""
    words = [w for ln in lines for w in ln['words']]
    N = len(words)
    wc = Counter(words)
    V = len(wc)

    # 1. Word-length distribution (1..15)
    lens = np.array([len(w) for w in words], dtype=np.float64)
    len_hist = np.array([np.sum(lens == k) for k in range(1, 16)], dtype=np.float64)
    len_hist /= max(1.0, len_hist.sum())

    # 2. Frequency spectrum & Zipf slope
    freqs = np.array(sorted(wc.values(), reverse=True), dtype=np.float64)
    top10_pct = 100.0 * freqs[:10].sum() / N
    top50_pct = 100.0 * freqs[:50].sum() / N
    hapax_pct = 100.0 * sum(1 for c in wc.values() if c == 1) / V
    # Zipf slope on ranks 5..500
    r_hi = min(500, len(freqs))
    ranks = np.arange(5, r_hi + 1, dtype=np.float64)
    slope = float(np.polyfit(np.log(ranks), np.log(freqs[4:r_hi]), 1)[0])

    # 3. Exact short-range repetitions within line (d=1, d=2)
    rep1 = tot1 = rep2 = tot2 = 0
    for ln in lines:
        ws = ln['words']
        for i in range(len(ws) - 1):
            tot1 += 1
            if ws[i] == ws[i + 1]:
                rep1 += 1
        for i in range(len(ws) - 2):
            tot2 += 1
            if ws[i] == ws[i + 2]:
                rep2 += 1

    # 4. Paragraph / Line boundary profile
    by_para = defaultdict(list)
    for ln in lines:
        by_para[ln['para_id']].append(ln)
    p1_starts, p2_ends, pend_lasts = [], [], []
    for pid, pls in by_para.items():
        if pls and pls[0]['words']:
            p1_starts.append(pls[0]['words'][0])
        for idx_l, ln in enumerate(pls):
            if not ln['words']:
                continue
            if idx_l == len(pls) - 1:
                pend_lasts.append(ln['words'][-1])
            else:
                p2_ends.append(ln['words'][-1])

    pf_p1 = 100.0 * sum(1 for w in p1_starts if w[0] in ('p', 'f')) / max(1, len(p1_starts))
    m_reg = 100.0 * sum(1 for w in p2_ends if w.endswith('m')) / max(1, len(p2_ends))
    m_pend = 100.0 * sum(1 for w in pend_lasts if w.endswith('m')) / max(1, len(pend_lasts))

    return {
        'len_mean': float(np.mean(lens)),
        'len_sd': float(np.std(lens, ddof=1)),
        'len_hist': len_hist,
        'top10_pct': top10_pct,
        'top50_pct': top50_pct,
        'hapax_pct': hapax_pct,
        'zipf_slope': slope,
        'rep1_pct': 100.0 * rep1 / max(1, tot1),
        'rep2_pct': 100.0 * rep2 / max(1, tot2),
        'pf_p1_pct': pf_p1,
        'm_reg_end_pct': m_reg,
        'm_pend_last_pct': m_pend,
    }


def folio_nb_discriminator(real_f0, real_f1, syn_f0, syn_f1, mode: str = 'word'):
    """
    2-Fold Cross-Validated Folio-Level Multinomial Naive Bayes Discriminator (Real vs Synthetic).
    Trains on Fold0 (Real0 vs Syn0), tests on Fold1 (Real1 vs Syn1), and vice versa.
    Returns (accuracy, roc_auc, top_real_features, top_syn_features).
    """
    def extract_folio_feats(lines):
        by_f = defaultdict(Counter)
        for ln in lines:
            f = ln['folio']
            ws = ln['words']
            if mode == 'word':
                for w in ws:
                    by_f[f][w] += 1
            elif mode == 'word_bigram':
                for i in range(len(ws) - 1):
                    by_f[f][f"{ws[i]} {ws[i+1]}"] += 1
            elif mode == 'char3':
                for w in ws:
                    ww = f"^{w}$"
                    for i in range(len(ww) - 2):
                        by_f[f][ww[i:i + 3]] += 1
        return by_f

    r0, r1 = extract_folio_feats(real_f0), extract_folio_feats(real_f1)
    s0, s1 = extract_folio_feats(syn_f0), extract_folio_feats(syn_f1)

    y_true, y_score = [], []
    pooled_ll = Counter()

    for tr_r, tr_s, te_r, te_s in [(r0, s0, r1, s1), (r1, s1, r0, s0)]:
        cnt_r, cnt_s = Counter(), Counter()
        for c in tr_r.values():
            cnt_r.update(c)
        for c in tr_s.values():
            cnt_s.update(c)
        vocab = set(cnt_r.keys()) | set(cnt_s.keys())
        V = len(vocab)
        tot_r = sum(cnt_r.values()) + V
        tot_s = sum(cnt_s.values()) + V

        log_odds = {}
        for feat in vocab:
            lo = math.log((cnt_r[feat] + 1.0) / tot_r) - math.log((cnt_s[feat] + 1.0) / tot_s)
            log_odds[feat] = lo
            if cnt_r[feat] + cnt_s[feat] >= 15:
                pooled_ll[feat] += 0.5 * lo

        for label, d_te in [(1, te_r), (0, te_s)]:
            for f, c in d_te.items():
                sc = sum(v * log_odds.get(k, 0.0) for k, v in c.items()) / max(1, sum(c.values()))
                y_true.append(label)
                y_score.append(sc)

    y_true = np.array(y_true)
    y_score = np.array(y_score)
    acc = 100.0 * float(np.mean((y_score > 0) == (y_true == 1)))

    # Exact ROC-AUC via Mann-Whitney U
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    auc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))

    top_real = sorted(pooled_ll.items(), key=lambda x: x[1], reverse=True)[:8]
    top_syn = sorted(pooled_ll.items(), key=lambda x: x[1])[:8]
    return acc, auc, top_real, top_syn


def main():
    parser = argparse.ArgumentParser(description='Voynich v5.0 Lang-Conditioned Slot-Drift & Discriminator')
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-seeds', type=int, default=8, help='Seeds per fold (x2 folds)')
    args = parser.parse_args()

    t0 = time.time()
    print("========================================================================================")
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) v5.0 LANG-CONDITIONED MODEL (C4) & DISCRIMINATOR LOG")
    print("========================================================================================")
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}")
    print(f"Parameters  : SEED={args.seed} | SEEDS_PER_FOLD={args.n_seeds} (x2 folds, symmetric n_shuf=60)")
    print("========================================================================================", flush=True)

    all_lines = parse_corpus(args.filepath)
    print(f"Loaded ZL3b-n.txt: {len(all_lines)} lines, {sum(len(l['words']) for l in all_lines)} tokens", flush=True)

    fold0, fold1 = build_leaf_block_folds(all_lines, block_leaves=6)
    n_workers = min(4, os.cpu_count() or 2)
    sym_shuf = 60

    print("\n========================================================================================")
    print("PART I: CURRIER-CONDITIONED C4 vs POOLED C3b ON 6-LEAF BLOCK 2-FOLD CV")
    print("========================================================================================", flush=True)

    runs_c3b, runs_c4 = [], []
    real_folds = []
    c4_sample_f0, c4_sample_f1 = None, None
    c3b_sample_f0, c3b_sample_f1 = None, None

    for fold_lbl, tr_lines, te_lines, f_seed in [('Fold0->Fold1', fold0, fold1, args.seed), ('Fold1->Fold0', fold1, fold0, args.seed + 1000)]:
        # Pooled C3b params + tuning
        sg_all = build_c3_params(tr_lines)
        _, _, hp_c2_all, _ = tune_c_on_train_only(tr_lines, seed=f_seed)
        _, _, hp_c3b_all, s_3b_all = tune_c3_on_train_only(tr_lines, base_c2_hp=hp_c2_all, seed=f_seed)

        # Lang-conditioned C4 params + per-language TRAIN-only tuning
        tr_a = [ln for ln in tr_lines if ln['lang'] == 'A']
        tr_b = [ln for ln in tr_lines if ln['lang'] == 'B']
        sg_by_lang = {'ALL': sg_all, 'A': build_c3_params(tr_a), 'B': build_c3_params(tr_b)}
        _, _, hp_c2_a, _ = tune_c_on_train_only(tr_a, seed=f_seed + 11)
        _, _, hp_c3b_a, s_a = tune_c3_on_train_only(tr_a, base_c2_hp=hp_c2_a, seed=f_seed + 11)
        _, _, hp_c2_b, _ = tune_c_on_train_only(tr_b, seed=f_seed + 22)
        _, _, hp_c3b_b, s_b = tune_c3_on_train_only(tr_b, base_c2_hp=hp_c2_b, seed=f_seed + 22)
        hp_by_lang = {'ALL': hp_c3b_all, 'A': hp_c3b_a, 'B': hp_c3b_b}

        print(f"\n  [{fold_lbl}] TRAIN-only validation selection:", flush=True)
        print(f"    C3b (ALL, val={s_3b_all:.3f}): {hp_c3b_all}", flush=True)
        print(f"    C4  (A,   val={s_a:.3f}): {hp_c3b_a}", flush=True)
        print(f"    C4  (B,   val={s_b:.3f}): {hp_c3b_b}", flush=True)

        res_te = evaluate_corpus_v47(te_lines, n_shuf=sym_shuf, seed=f_seed, has_eva=True)
        real_folds.append((fold_lbl, res_te))

        c_3b = [gen_c3_model(sg_all, te_lines, seed=f_seed + s, hp=hp_c3b_all) for s in range(args.n_seeds)]
        c_4 = [gen_c4_lang_conditioned(sg_by_lang, te_lines, seed=f_seed + s, hp_by_lang=hp_by_lang) for s in range(args.n_seeds)]

        if fold_lbl == 'Fold0->Fold1':
            c3b_sample_f1, c4_sample_f1 = c_3b[0], c_4[0]
        else:
            c3b_sample_f0, c4_sample_f0 = c_3b[0], c_4[0]

        r3 = eval_batch_parallel(c_3b, sym_shuf, f_seed, True, n_workers)
        r4 = eval_batch_parallel(c_4, sym_shuf, f_seed, True, n_workers)
        for r in r3:
            r['_fold_ref'] = res_te
        for r in r4:
            r['_fold_ref'] = res_te
        runs_c3b.extend(r3)
        runs_c4.extend(r4)

    entries = [
        ('0. Real Voynich (2-Fold Mean)', [real_folds[0][1], real_folds[1][1]]),
        ('11. C3b Pooled OpenVocab (tuned)', runs_c3b),
        ('12. C4 Lang-A/B Conditioned (tuned)', runs_c4),
    ]

    print(f"\n[1.1] 2-FOLD BLOCK-CV METRICS (ALL, {2*args.n_seeds} runs/model, symmetric n_shuf=60)")
    h1 = f"  {'Model':<36} | {'Types':>5} | {'h2':>5} | {'Heaps':>5} | {'L_TVD':>6} | {'TF2_Z':>6} | {'WrapMI':>8} | {'WF_d1':>7} | {'WF_d3':>7} | {'WF_d10':>7} | {'Lev1L':>5} | {'y->qo':>6} | {'CoreMI':>7} | {'ch/sh':>5}"
    print(h1)
    print("  " + "-" * (len(h1) - 2))
    for name, runs in entries:
        m = lambda k: mean_ci95([r[k] for r in runs])[0]
        print(
            f"  {name:<36} | {m('types'):5.0f} | {m('h2_char'):5.3f} | {m('heaps_beta'):5.3f} | "
            f"{m('line_init_tvd'):6.4f} | {m('tf2_folio_z'):+6.2f} | {m('wrap_core_mi_exc'):+8.5f} | "
            f"{m('nonid_wf_d1_exc'):+7.4f} | {m('nonid_wf_d3_exc'):+7.4f} | {m('nonid_wf_d10_exc'):+7.4f} | "
            f"{m('lev1_wf_d1_lift'):5.2f} | {m('y_to_qo_logOR'):+6.3f} | {m('core_mi_int_exc'):+7.4f} | {m('chsh_ratio'):5.3f}"
        )

    # Separate Currier Language A & Language B Out-of-Sample Check (Stitched 2-Fold)
    print(f"\n[1.2] CURRIER LANGUAGE A vs LANGUAGE B OUT-OF-SAMPLE CHECK (STITCHED 2-FOLD)")
    c3b_full = c3b_sample_f0 + c3b_sample_f1
    c4_full = c4_sample_f0 + c4_sample_f1
    for lang in ['A', 'B']:
        r_sub = [ln for ln in all_lines if ln['lang'] == lang]
        c3_sub = [ln for ln in c3b_full if ln['lang'] == lang]
        c4_sub = [ln for ln in c4_full if ln['lang'] == lang]
        er = evaluate_corpus_v47(r_sub, n_shuf=sym_shuf, seed=args.seed, has_eva=True)
        e3 = evaluate_corpus_v47(c3_sub, n_shuf=sym_shuf, seed=args.seed, has_eva=True)
        e4 = evaluate_corpus_v47(c4_sub, n_shuf=sym_shuf, seed=args.seed, has_eva=True)
        for lbl, e in [(f'Lang {lang} Real', er), (f'Lang {lang} C3b ', e3), (f'Lang {lang} C4  ', e4)]:
            print(
                f"  [{lbl}] Types={e['types']:4d} h2={e['h2_char']:.3f} Heaps={e['heaps_beta']:.3f} "
                f"L_TVD={e['line_init_tvd']:.3f} TF2_Z={e['tf2_folio_z']:+5.2f} "
                f"WF_d1={e['nonid_wf_d1_exc']:+.4f} WF_d3={e['nonid_wf_d3_exc']:+.4f} WF_d10={e['nonid_wf_d10_exc']:+.4f} "
                f"L1L={e['lev1_wf_d1_lift']:.2f} y->qo={e['y_to_qo_logOR']:+.3f} CoreMI={e['core_mi_int_exc']:+.4f} ch/sh={e['chsh_ratio']:.3f}"
            )

    # PART II: ADVERSARIAL FALSIFICATION (NEVER-TUNED DIAGNOSTICS + DISCRIMINATOR)
    print("\n========================================================================================")
    print("PART II: ADVERSARIAL FALSIFICATION — NEVER-TUNED TESTS TRYING TO BREAK C4")
    print("========================================================================================", flush=True)

    d_real = compute_unseen_diagnostics(all_lines)
    d_c4 = compute_unseen_diagnostics(c4_full)
    len_tvd = 0.5 * float(np.sum(np.abs(d_real['len_hist'] - d_c4['len_hist'])))

    print("\n[2.1] Never-Tuned Structural Diagnostics (Real Full vs Stitched Out-of-Sample C4)")
    print(f"  Metric                              |      Real |        C4 |      Diff")
    print("  ------------------------------------------------------------------------")
    rows = [
        ('Word Length Mean (chars)', d_real['len_mean'], d_c4['len_mean'], '.3f'),
        ('Word Length SD (chars)', d_real['len_sd'], d_c4['len_sd'], '.3f'),
        ('Word Length Histogram TVD (1..15)', 0.0, len_tvd, '.4f'),
        ('Top-10 Word Coverage (%)', d_real['top10_pct'], d_c4['top10_pct'], '.2f'),
        ('Top-50 Word Coverage (%)', d_real['top50_pct'], d_c4['top50_pct'], '.2f'),
        ('Hapax Legomena (% of Types)', d_real['hapax_pct'], d_c4['hapax_pct'], '.2f'),
        ('Zipf Slope (ranks 5..500)', d_real['zipf_slope'], d_c4['zipf_slope'], '.3f'),
        ('Exact Consecutive Repeat d=1 (%)', d_real['rep1_pct'], d_c4['rep1_pct'], '.3f'),
        ('Exact Skip-1 Repeat d=2 (%)', d_real['rep2_pct'], d_c4['rep2_pct'], '.3f'),
        ('P1_Start p/f-Initial (%)', d_real['pf_p1_pct'], d_c4['pf_p1_pct'], '.2f'),
        ('Regular Line-End -m (%)', d_real['m_reg_end_pct'], d_c4['m_reg_end_pct'], '.2f'),
        ('Paragraph-Final Pend_Last -m (%)', d_real['m_pend_last_pct'], d_c4['m_pend_last_pct'], '.2f'),
    ]
    for lbl, rv, cv, sp in rows:
        print(f"  {lbl:<35} | {rv:9{sp}} | {cv:9{sp}} | {cv - rv:+9{sp}}")

    print("\n[2.2] Held-Out 2-Fold Folio-Level Real-vs-C4 Discriminator (Multinomial Naive Bayes)")
    for mode in ['word', 'word_bigram', 'char3']:
        acc, auc, top_r, top_s = folio_nb_discriminator(fold0, fold1, c4_sample_f0, c4_sample_f1, mode=mode)
        print(f"  Feature={mode:<11} | 2-Fold Acc={acc:5.1f}% | ROC-AUC={auc:.4f}")
        print(f"    More REAL-like: {', '.join(f'{k}({v:+.2f})' for k, v in top_r[:6])}")
        print(f"    More C4-like  : {', '.join(f'{k}({v:+.2f})' for k, v in top_s[:6])}")

    print("\n[2.3] Visual Side-by-Side Sample (First 5 Lines of Held-Out Folio f75r — Lang B)")
    r_75 = [ln['words'] for ln in all_lines if ln['folio'] == 'f75r'][:5]
    c_75 = [ln['words'] for ln in c4_full if ln['folio'] == 'f75r'][:5]
    for i in range(min(len(r_75), len(c_75))):
        print(f"  REAL L{i+1}: {' '.join(r_75[i])}")
        print(f"  C4   L{i+1}: {' '.join(c_75[i])}")

    print("\n========================================================================================")
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("========================================================================================")


if __name__ == '__main__':
    main()
