#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) v4.8 Mechanism Verification Script.
Single reproducible script (SEED=42) investigating the two core open questions from v4.7:

  PART I  : Anatomy of the k=1 Paragraph Wall (Folio-Level Paired Wilcoxon)
            Controls for P1-vocabulary asymmetry (SamePara L1->L2 vs CrossPara End->L1),
            boundary-word stripping (interior words[1:-1] only), and stub-line exclusion (len>=4).
  PART II : Model-Free Diagnostic of d=2..10 Local Spelling Drift on Real Voynich
            Decomposes Real Voynich's non-identical similarity & Lev==1 lift against:
              (a) Folio-level word shuffle (baseline)
              (b) Paragraph-level independent (prefix, core, suffix) slot recombination
              (c) Local-window (W=15, W=25 words) independent slot recombination
  PART III: Compositional Slot-Grammar + Local Slot-Preference Drift Models (C1, C2)
            Tested on the exact v4.7 Leak-Free 6-Leaf Block 2-Fold CV Benchmark (Fold0<->Fold1),
            with TRAIN-only internal validation tuning, symmetric n_shuf=60, and 4-method
            distance robustness checks (D_SD, D_MAD, D_NoTimm, MeanRank) alongside v4.7 baselines.

Read-only on ZL3b-n.txt. All numbers in the v4.8 report must match this script's log 1-to-1.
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
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import numpy as np
import scipy
from scipy.stats import fisher_exact, wilcoxon

from analyze_core_mi_anatomy import parse_corpus, get_core
from benchmark_route_b_v2 import (
    decompose_pcs,
    word_char_bigrams,
    gen_markov_1st,
    map_tokens_to_template,
    load_naibbe_module,
    gen_naibbe_dante,
    run_single_timm_jar,
    mean_ci95,
)
from analyze_v4_6_mechanisms import (
    load_dante_single_pass,
    sim_bg,
    build_word_pair_cache,
    compute_nonid_within_group_decay,
    build_train_extended_params,
    gen_verse_1to1_cipher,
)
from analyze_v4_7_audit_and_mechanism import (
    gen_composite_b_tuned,
    evaluate_corpus_v47,
    eval_batch_parallel,
    tune_b_on_train_only,
    build_leaf_block_folds,
    UNIV_V47,
    VOY_V47,
)


# =============================================================================
# PART I: ANATOMY OF THE k=1 PARAGRAPH WALL (P1-MATCHED, INTERIOR, NO-STUB)
# =============================================================================
def run_part1_k1_wall_anatomy(all_lines):
    print("\n========================================================================================")
    print("PART I: ANATOMY OF THE k=1 PARAGRAPH WALL (P1-MATCHED & INTERIOR CONTROLS)")
    print("========================================================================================", flush=True)

    all_w = [w for ln in all_lines for w in ln['words']]
    wc = Counter(all_w)
    rare_set = {w for w, c in wc.items() if 2 <= c <= 10}
    w2id, id2w, id2bg, _ = build_word_pair_cache(all_w)
    bg_cache = {}

    def get_bg(x, y):
        k = (x, y) if x < y else (y, x)
        v = bg_cache.get(k)
        if v is None:
            v = sim_bg(id2bg[x], id2bg[y])
            bg_cache[k] = v
        return v

    by_fol = defaultdict(list)
    for ln in all_lines:
        by_fol[ln['folio']].append(ln)

    def eval_k1_control(title: str, same_mode: str, interior_only: bool, min_line_len: int):
        """
        same_mode:
          'all_same' : all SamePara adjacent pairs (L1->L2 and L2+->Next) vs CrossPara (End->L1)
          'l1_l2'    : P1-matched! ONLY SamePara (L1->L2) vs CrossPara (End->L1)
          'l2_next'  : ONLY SamePara (L2+->Next) vs CrossPara (End->L1)
        """
        fol_same = defaultdict(lambda: [0, 0, 0.0, 0, 0, 0])  # eq, n, bg_sum, bg_n, req, rn
        fol_cross = defaultdict(lambda: [0, 0, 0.0, 0, 0, 0])

        for fol, fl in by_fol.items():
            if len({l['para_id'] for l in fl}) < 2:
                continue
            p_line_idx = []
            prev_p = None
            idx_in_p = 0
            for l in fl:
                if l['para_id'] != prev_p:
                    prev_p = l['para_id']
                    idx_in_p = 0
                else:
                    idx_in_p += 1
                p_line_idx.append(idx_in_p)

            for i in range(len(fl) - 1):
                a, b = fl[i], fl[i + 1]
                if len(a['words']) < min_line_len or len(b['words']) < min_line_len:
                    continue
                ws1 = a['words'][1:-1] if interior_only else a['words']
                ws2 = b['words'][1:-1] if interior_only else b['words']
                if not ws1 or not ws2:
                    continue
                same = (a['para_id'] == b['para_id'])
                if same:
                    if same_mode == 'l1_l2' and p_line_idx[i] != 0:
                        continue
                    if same_mode == 'l2_next' and p_line_idx[i] == 0:
                        continue
                    acc = fol_same[fol]
                else:
                    acc = fol_cross[fol]

                for w1 in ws1:
                    id1 = w2id[w1]
                    r1 = w1 in rare_set
                    for w2 in ws2:
                        id2 = w2id[w2]
                        acc[1] += 1
                        if id1 == id2:
                            acc[0] += 1
                            if r1:
                                acc[4] += 1
                        else:
                            acc[2] += get_bg(id1, id2)
                            acc[3] += 1
                        if r1 and (w2 in rare_set):
                            acc[5] += 1

        common = sorted(set(fol_same.keys()) & set(fol_cross.keys()))
        sa, ca, sb, cb = [], [], [], []
        tot_s = [0, 0, 0, 0]
        tot_c = [0, 0, 0, 0]
        for fol in common:
            sf, cf = fol_same[fol], fol_cross[fol]
            if sf[1] > 0 and cf[1] > 0 and sf[3] > 0 and cf[3] > 0:
                sa.append(100.0 * sf[0] / sf[1])
                ca.append(100.0 * cf[0] / cf[1])
                sb.append(sf[2] / sf[3])
                cb.append(cf[2] / cf[3])
                tot_s[0] += sf[0]; tot_s[1] += sf[1]; tot_s[2] += sf[4]; tot_s[3] += sf[5]
                tot_c[0] += cf[0]; tot_c[1] += cf[1]; tot_c[2] += cf[4]; tot_c[3] += cf[5]

        da = np.array(sa) - np.array(ca)
        db = np.array(sb) - np.array(cb)
        _, p_wa = wilcoxon(da[da != 0]) if np.any(da != 0) else (0, 1.0)
        _, p_wb = wilcoxon(db[db != 0]) if np.any(db != 0) else (0, 1.0)
        _, p_fr = fisher_exact([[tot_s[2], tot_s[3] - tot_s[2]], [tot_c[2], tot_c[3] - tot_c[2]]]) if (tot_s[3] and tot_c[3]) else (1.0, 1.0)
        print(
            f"  {title:<46} | n={len(sa):3d}f | "
            f"AllEq: {np.mean(sa):.3f}% vs {np.mean(ca):.3f}% (diff={np.mean(da):+.3f}%, S>C {100*np.mean(da>0):4.1f}%, Wil p={p_wa:.2e}) | "
            f"BG: {np.mean(db):+.5f} (S>C {100*np.mean(db>0):4.1f}%, p={p_wb:.2e}) | "
            f"Rare: {tot_s[2]}/{tot_s[3]} vs {tot_c[2]}/{tot_c[3]} (p={p_fr:.3f})"
        )

    print("\n[1.1] Folio-Level Paired Wilcoxon Decomposition of k=1 Adjacent-Line Paragraph Wall")
    eval_k1_control('1. Uncontrolled (All SamePara vs CrossPara)', 'all_same', False, 1)
    eval_k1_control('2. P1-Matched (L1->L2 vs CrossPara End->L1)', 'l1_l2', False, 1)
    eval_k1_control('3. P1-Matched + Interior Only (words[1:-1])', 'l1_l2', True, 3)
    eval_k1_control('4. P1-Matched + No Short Stubs (len>=4)', 'l1_l2', False, 4)
    eval_k1_control('5. P1-Matched + Interior + No Stubs (len>=4)', 'l1_l2', True, 4)
    eval_k1_control('6. L2+->Next vs CrossPara (Interior, len>=4)', 'l2_next', True, 4)


# =============================================================================
# PART II: MODEL-FREE SLOT-RECOMBINATION DIAGNOSTIC ON REAL VOYNICH
# =============================================================================
def recombine_slots_in_windows(all_lines, mode: str, win_size: int, seed: int):
    """
    Recombines (prefix, core, suffix) independently within each paragraph or within
    each contiguous local window of win_size words inside a folio.
    Preserves EXACT local slot distributions while destroying word-to-word copying!
    """
    rng = np.random.default_rng(seed)
    out = []
    if mode == 'para':
        by_para = defaultdict(list)
        para_order = []
        for ln in all_lines:
            pid = ln['para_id']
            if pid not in by_para:
                para_order.append(pid)
            by_para[pid].append(ln)
        for pid in para_order:
            pls = by_para[pid]
            ws = [w for ln in pls for w in ln['words']]
            pcs = [decompose_pcs(w) for w in ws]
            ps = [x[0] for x in pcs]
            cs = [x[1] for x in pcs]
            ss = [x[2] for x in pcs]
            rng.shuffle(ps)
            rng.shuffle(cs)
            rng.shuffle(ss)
            new_ws = [p + c + s for p, c, s in zip(ps, cs, ss)]
            pos = 0
            for ln in pls:
                L = len(ln['words'])
                w_slice = new_ws[pos:pos + L]
                pos += L
                out.append({
                    'folio': ln['folio'], 'para_id': pid, 'lang': ln['lang'],
                    'words': w_slice, 'cores': [get_core(x) for x in w_slice],
                })
    else:
        by_fol = defaultdict(list)
        fol_order = []
        for ln in all_lines:
            f = ln['folio']
            if f not in by_fol:
                fol_order.append(f)
            by_fol[f].append(ln)
        for f in fol_order:
            fls = by_fol[f]
            ws = [w for ln in fls for w in ln['words']]
            new_ws = []
            for start in range(0, len(ws), win_size):
                chunk = ws[start:start + win_size]
                pcs = [decompose_pcs(w) for w in chunk]
                ps = [x[0] for x in pcs]
                cs = [x[1] for x in pcs]
                ss = [x[2] for x in pcs]
                rng.shuffle(ps)
                rng.shuffle(cs)
                rng.shuffle(ss)
                new_ws.extend([p + c + s for p, c, s in zip(ps, cs, ss)])
            pos = 0
            for ln in fls:
                L = len(ln['words'])
                w_slice = new_ws[pos:pos + L]
                pos += L
                out.append({
                    'folio': f, 'para_id': ln['para_id'], 'lang': ln['lang'],
                    'words': w_slice, 'cores': [get_core(x) for x in w_slice],
                })
    return out


def run_part2_slot_recombination_diagnostic(all_lines, n_shuf: int, seed: int):
    print("\n========================================================================================")
    print("PART II: MODEL-FREE SLOT-RECOMBINATION DIAGNOSTIC (HOW MUCH DOES LOCAL SLOT DRIFT EXPLAIN?)")
    print("========================================================================================", flush=True)

    dists = [1, 2, 3, 5, 10, 20]
    n_s = min(n_shuf, 100)
    real_wf = compute_nonid_within_group_decay(all_lines, 'folio', dists, n_shuf=n_s, seed=seed)

    # Average over 5 independent slot-recombination draws for stability
    configs = [
        ('Paragraph Indep. Slot Recomb.', 'para', 0),
        ('Window W=25 Indep. Slot Recomb.', 'win', 25),
        ('Window W=15 Indep. Slot Recomb.', 'win', 15),
    ]
    recomb_res = {}
    for lbl, mode, wsz in configs:
        acc_bg = {d: [] for d in dists}
        acc_l1 = {d: [] for d in dists}
        for r in range(5):
            rc = recombine_slots_in_windows(all_lines, mode=mode, win_size=wsz, seed=seed + 100 + r)
            wf = compute_nonid_within_group_decay(rc, 'folio', dists, n_shuf=min(n_s, 40), seed=seed + r)
            for d in dists:
                acc_bg[d].append(wf[d]['exc_bg'])
                acc_l1[d].append(wf[d]['l1_lift'])
        recomb_res[lbl] = {d: (float(np.mean(acc_bg[d])), float(np.mean(acc_l1[d]))) for d in dists}

    print(f"\n[2.1] Within-Folio Non-Identical BG Excess (WF_Exc) & Lev==1 Lift: Real vs Independent Slot Recombination")
    print(f"  {'d':>3} | {'Real WF_Exc (L1L)':>19} | {'Para SlotRecomb':>19} | {'Win25 SlotRecomb':>19} | {'Win15 SlotRecomb':>19} | {'Win15 % of Real':>15}")
    print("  " + "-" * 108)
    for d in dists:
        rb, rl = real_wf[d]['exc_bg'], real_wf[d]['l1_lift']
        p_b, p_l = recomb_res['Paragraph Indep. Slot Recomb.'][d]
        w25_b, w25_l = recomb_res['Window W=25 Indep. Slot Recomb.'][d]
        w15_b, w15_l = recomb_res['Window W=15 Indep. Slot Recomb.'][d]
        pct = 100.0 * w15_b / rb if rb > 1e-6 else float('nan')
        print(
            f"  {d:3d} | {rb:+.4f} ({rl:4.2f}x)    | {p_b:+.4f} ({p_l:4.2f}x)    | "
            f"{w25_b:+.4f} ({w25_l:4.2f}x)    | {w15_b:+.4f} ({w15_l:4.2f}x)    | {pct:14.1f}%"
        )


# =============================================================================
# PART III: COMPOSITIONAL SLOT-GRAMMAR + LOCAL SLOT-PREFERENCE DRIFT (C1, C2)
# =============================================================================
def build_slot_grammar_params(train_lines):
    """
    Learn purely compositional slot-level parameters strictly from TRAIN (ZERO TEST access):
      - Position-specific (P1_Start, P2_Start, Mid, End) prefix/core/suffix distributions
      - Inter-word slot transitions:
          P(prefix_t | prev_ends_y, pos)
          P(core_t   | prev_core, pos)
          P(suffix_t | core_t, pos)
      - Folio-level slot-preference statistics & TRAIN vocabulary for C2 lexical reuse.
    """
    def to_dist(cnt):
        ks = list(cnt.keys())
        ps = np.array([cnt[k] for k in ks], dtype=np.float64)
        ps /= ps.sum()
        return ks, ps

    # Position-specific word starts (for P1_Start & P2_Start) and slot counts
    p1_start_cnt = Counter()
    p2_start_cnt = Counter()
    pref_by_y = {False: Counter(), True: Counter()}
    pref_end_by_y = {False: Counter(), True: Counter()}
    core_by_prev = defaultdict(Counter)
    core_global = Counter()
    suf_by_core_mid = defaultdict(Counter)
    suf_by_core_end = defaultdict(Counter)
    suf_mid_global = Counter()
    suf_end_global = Counter()
    pref_global = Counter()
    # Empirical valid (p, c, s) or (p, c) smoothing
    all_words = Counter()
    by_fol_words = defaultdict(Counter)

    prev_para = None
    for ln in train_lines:
        ws = ln['words']
        if not ws:
            continue
        is_p1 = (ln['para_id'] != prev_para)
        prev_para = ln['para_id']
        if is_p1:
            p1_start_cnt[ws[0]] += 1
        else:
            p2_start_cnt[ws[0]] += 1

        pcs = [decompose_pcs(w) for w in ws]
        L = len(ws)
        for i, (w, (p, c, s)) in enumerate(zip(ws, pcs)):
            all_words[w] += 1
            by_fol_words[ln['folio']][w] += 1
            pref_global[p] += 1
            core_global[c] += 1
            is_end = (i == L - 1)
            if is_end:
                suf_by_core_end[c][s] += 1
                suf_end_global[s] += 1
            else:
                suf_by_core_mid[c][s] += 1
                suf_mid_global[s] += 1
            if i > 0:
                prev_w = ws[i - 1]
                prev_c = pcs[i - 1][1]
                prev_y = prev_w.endswith('y')
                if is_end:
                    pref_end_by_y[prev_y][p] += 1
                else:
                    pref_by_y[prev_y][p] += 1
                core_by_prev[prev_c][c] += 1

    # Convert to compact arrays
    ranked_vocab = [w for w, _ in all_words.most_common()]
    top_cores = [c for c, _ in core_global.most_common(80)]
    top_prefs = [p for p, _ in pref_global.most_common(40)]
    top_sufs_mid = [s for s, _ in suf_mid_global.most_common(40)]

    return {
        'p1_starts': to_dist(p1_start_cnt),
        'p2_starts': to_dist(p2_start_cnt),
        'pref_by_y': {k: dict(v) for k, v in pref_by_y.items()},
        'pref_end_by_y': {k: dict(v) for k, v in pref_end_by_y.items()},
        'core_by_prev': {k: dict(v) for k, v in core_by_prev.items()},
        'core_global': dict(core_global),
        'suf_by_core_mid': {k: dict(v) for k, v in suf_by_core_mid.items()},
        'suf_by_core_end': {k: dict(v) for k, v in suf_by_core_end.items()},
        'suf_mid_global': dict(suf_mid_global),
        'suf_end_global': dict(suf_end_global),
        'pref_global': dict(pref_global),
        'ranked_vocab': ranked_vocab,
        'top_cores': top_cores,
        'top_prefs': top_prefs,
        'top_sufs_mid': top_sufs_mid,
    }


def gen_slot_drift_model(sg_params, template_lines, seed: int, hp: dict):
    """
    Compositional Slot-Grammar + Smooth Local Slot-Preference Drift (C1 & C2).
    Generates words from (prefix, core, suffix) transitions rather than memorizing full
    word-to-word Markov pairs, with:
      - Folio-level slot preferences (persistent across the page)
      - Smoothly-drifting local slot preferences (updated every ~window steps / exponentially decaying)
      - Optional folio lexical topic pool (p_lex_reuse > 0 for C2, 0 for pure compositional C1)
    ZERO access to TEST words.
    """
    rng = np.random.default_rng(seed)
    p1_ks, p1_ps = sg_params['p1_starts']
    p2_ks, p2_ps = sg_params['p2_starts']
    pref_by_y = sg_params['pref_by_y']
    pref_end_by_y = sg_params['pref_end_by_y']
    core_by_prev = sg_params['core_by_prev']
    core_global = sg_params['core_global']
    suf_by_core_mid = sg_params['suf_by_core_mid']
    suf_by_core_end = sg_params['suf_by_core_end']
    suf_mid_global = sg_params['suf_mid_global']
    suf_end_global = sg_params['suf_end_global']
    top_cores = sg_params['top_cores']
    top_prefs = sg_params['top_prefs']
    top_sufs_mid = sg_params['top_sufs_mid']

    slot_drift_alpha = hp['slot_drift_alpha']  # strength of local sliding-window slot preference
    fol_slot_alpha = hp['fol_slot_alpha']      # strength of folio-level slot preference
    decay = hp['decay']                        # exponential decay per token for local slot memory
    p_lex_reuse = hp['p_lex_reuse']            # 0.0 for C1 (pure compositional), >0 for C2

    def sample_weighted(base_dict, fol_boost_map, loc_mem_map, fol_a, loc_a):
        ks = list(base_dict.keys())
        wts = np.empty(len(ks), dtype=np.float64)
        for i, k in enumerate(ks):
            w = float(base_dict[k])
            if fol_a > 0.0 and k in fol_boost_map:
                w *= fol_boost_map[k]
            if loc_a > 0.0:
                lm = loc_mem_map.get(k, 0.0)
                if lm > 0.0:
                    w *= (1.0 + loc_a * lm)
            wts[i] = w
        wts /= wts.sum()
        return ks[int(rng.choice(len(ks), p=wts))]

    out = []
    cur_fol = None
    cur_para = None
    fol_p_boost = {}
    fol_c_boost = {}
    fol_s_boost = {}
    fol_lex_pool = []
    loc_p = {}
    loc_c = {}
    loc_s = {}

    for ln in template_lines:
        fol = ln['folio']
        pid = ln['para_id']
        L = len(ln['words'])

        if fol != cur_fol:
            cur_fol = fol
            # Draw folio-level slot preferences (sparse subset of favored prefixes, cores, suffixes)
            fav_c = rng.choice(top_cores, size=min(12, len(top_cores)), replace=False)
            fav_p = rng.choice(top_prefs, size=min(8, len(top_prefs)), replace=False)
            fav_s = rng.choice(top_sufs_mid, size=min(8, len(top_sufs_mid)), replace=False)
            fol_c_boost = {k: 1.0 + fol_slot_alpha for k in fav_c}
            fol_p_boost = {k: 1.0 + fol_slot_alpha for k in fav_p}
            fol_s_boost = {k: 1.0 + fol_slot_alpha for k in fav_s}
            loc_p, loc_c, loc_s = {}, {}, {}
            # Folio lexical pool for C2 (drawn compositionally from folio slot preferences!)
            fol_lex_pool = []
            if p_lex_reuse > 0.0:
                for _ in range(35):
                    p0 = sample_weighted(sg_params['pref_global'], fol_p_boost, {}, fol_slot_alpha, 0.0)
                    c0 = sample_weighted(core_global, fol_c_boost, {}, fol_slot_alpha, 0.0)
                    sb = suf_by_core_mid.get(c0) or suf_mid_global
                    s0 = sample_weighted(sb, fol_s_boost, {}, fol_slot_alpha, 0.0)
                    w0 = p0 + c0 + s0
                    if len(w0) >= 2:
                        fol_lex_pool.append(w0)

        is_p1 = False
        if pid != cur_para:
            cur_para = pid
            is_p1 = True
            # Mild reset of local slot memory at paragraph boundary (keeps folio preference intact)
            loc_p = {k: v * 0.35 for k, v in loc_p.items() if v > 0.05}
            loc_c = {k: v * 0.35 for k, v in loc_c.items() if v > 0.05}
            loc_s = {k: v * 0.35 for k, v in loc_s.items() if v > 0.05}

        # Line-initial word (resets inter-word Markov at every line break!)
        w0 = p1_ks[int(rng.choice(len(p1_ks), p=p1_ps))] if is_p1 else p2_ks[int(rng.choice(len(p2_ks), p=p2_ps))]
        ws = [w0]
        p_prev, c_prev, s_prev = decompose_pcs(w0)

        for j in range(1, L):
            is_end = (j == L - 1)
            prev_w = ws[-1]
            prev_y = prev_w.endswith('y')

            if p_lex_reuse > 0.0 and fol_lex_pool and rng.random() < p_lex_reuse:
                w = fol_lex_pool[int(rng.integers(0, len(fol_lex_pool)))]
                p_cur, c_cur, s_cur = decompose_pcs(w)
            else:
                # 1. Sample prefix conditioned on prev word ending in -y (+ local & folio slot drift)
                p_base = pref_end_by_y[prev_y] if is_end else pref_by_y[prev_y]
                p_cur = sample_weighted(p_base, fol_p_boost, loc_p, fol_slot_alpha, slot_drift_alpha)

                # 2. Sample core conditioned on prev_core (+ local & folio slot drift)
                c_base = core_by_prev.get(c_prev)
                if not c_base or len(c_base) < 3:
                    c_base = core_global
                c_cur = sample_weighted(c_base, fol_c_boost, loc_c, fol_slot_alpha, slot_drift_alpha)

                # 3. Sample suffix conditioned on core & line-end (+ local & folio slot drift)
                if is_end:
                    s_base = suf_by_core_end.get(c_cur) or suf_end_global
                    s_cur = sample_weighted(s_base, fol_s_boost, loc_s, 0.5 * fol_slot_alpha, 0.5 * slot_drift_alpha)
                else:
                    s_base = suf_by_core_mid.get(c_cur) or suf_mid_global
                    s_cur = sample_weighted(s_base, fol_s_boost, loc_s, fol_slot_alpha, slot_drift_alpha)

                w = p_cur + c_cur + s_cur
                if len(w) < 2:
                    w = 'daiin'
                    p_cur, c_cur, s_cur = decompose_pcs(w)

            ws.append(w)

            # Exponentially decay local slot memory & reinforce current word's slots
            loc_p = {k: v * decay for k, v in loc_p.items() if v * decay > 0.02}
            loc_c = {k: v * decay for k, v in loc_c.items() if v * decay > 0.02}
            loc_s = {k: v * decay for k, v in loc_s.items() if v * decay > 0.02}
            if p_cur:
                loc_p[p_cur] = min(3.0, loc_p.get(p_cur, 0.0) + 1.0)
            if c_cur:
                loc_c[c_cur] = min(3.0, loc_c.get(c_cur, 0.0) + 1.0)
            if s_cur:
                loc_s[s_cur] = min(3.0, loc_s.get(s_cur, 0.0) + 1.0)
            p_prev, c_prev, s_prev = p_cur, c_cur, s_cur

        out.append({
            'folio': fol, 'para_id': pid, 'lang': ln['lang'],
            'words': ws, 'cores': [get_core(x) for x in ws],
        })
    return out


def tune_c_on_train_only(train_lines, seed: int):
    """Strictly TRAIN-only internal validation split to select C1 (p_lex_reuse=0) and C2 (p_lex_reuse>0)."""
    t_fols = []
    seen = set()
    for ln in train_lines:
        if ln['folio'] not in seen:
            seen.add(ln['folio'])
            t_fols.append(ln['folio'])
    mid = len(t_fols) // 2
    fit_set = set(t_fols[:mid])
    val_set = set(t_fols[mid:])
    fit_lines = [ln for ln in train_lines if ln['folio'] in fit_set]
    val_lines = [ln for ln in train_lines if ln['folio'] in val_set]

    sg_fit = build_slot_grammar_params(fit_lines)
    val_ref = evaluate_corpus_v47(val_lines, n_shuf=25, seed=seed, has_eva=True)

    val_scales = {
        'h2_char': 0.35, 'heaps_beta': 0.06, 'line_init_tvd': 0.15, 'tf2_folio_z': 5.0,
        'wrap_core_mi_exc': 0.03, 'nonid_wf_d3_exc': 0.005, 'nonid_wf_d10_exc': 0.005,
        'y_to_qo_logOR': 0.6, 'core_mi_int_exc': 0.03, 'chsh_logR': 0.25, 'wrap_y2qo_logOR': 0.15,
    }

    def score_hp(hp):
        c1 = gen_slot_drift_model(sg_fit, val_lines, seed=seed + 101, hp=hp)
        r1 = evaluate_corpus_v47(c1, n_shuf=20, seed=seed + 1, has_eva=True)
        sq = sum(((r1[k] - val_ref[k]) / val_scales[k]) ** 2 for k in VOY_V47)
        return math.sqrt(sq / len(VOY_V47))

    c1_grid = [
        {'slot_drift_alpha': sa, 'fol_slot_alpha': fa, 'decay': dc, 'p_lex_reuse': 0.0}
        for sa in [0.5, 0.9, 1.3]
        for fa in [0.8, 1.5]
        for dc in [0.90, 0.94]
    ]
    best_c1, best_c1_s = None, 1e9
    for hp in c1_grid:
        s = score_hp(hp)
        if s < best_c1_s:
            best_c1_s, best_c1 = s, hp

    best_c2, best_c2_s = None, 1e9
    for pl in [0.03, 0.06]:
        hp = dict(best_c1)
        hp['p_lex_reuse'] = pl
        s = score_hp(hp)
        if s < best_c2_s:
            best_c2_s, best_c2 = s, hp

    return best_c1, best_c1_s, best_c2, best_c2_s


def run_part3_slot_drift_benchmark(all_lines, dante_verse_lines, dante_raw_1st, n_seeds_per_fold: int, seed: int):
    print("\n========================================================================================")
    print("PART III: COMPOSITIONAL SLOT-DRIFT MODELS (C1, C2) ON 6-LEAF BLOCK 2-FOLD CV")
    print("========================================================================================", flush=True)

    fold0, fold1 = build_leaf_block_folds(all_lines, block_leaves=6)
    n_workers = min(4, os.cpu_count() or 2)
    sym_shuf = 60

    naibbe_mod = load_naibbe_module()
    dante_cleaned_chunks = [naibbe_mod.clean_line(x) for x in dante_raw_1st]
    jar_path = os.path.abspath('data/external/timm_schinner/text-generator.jar')
    with open('data/external/timm_schinner/conf.properties') as f:
        conf_tpl = f.read()

    model_specs = [
        ('2c. Verse-1to1 Codebook (Dante)', True),
        ('3. Line-Reset Markov (Base)', True),
        ('5. B2 Word-Markov+Drift (tuned)', True),
        ('6. Naibbe v2 Official (Dante)', True),
        ('7. Timm-Schinner Official (JAR)', True),
        ('8. C1 Pure Slot-Grammar+Drift (tuned)', True),
        ('9. C2 Slot-Drift + FolioPool (tuned)', True),
    ]
    all_runs = {name: [] for name, _ in model_specs}
    real_folds = []

    fold_pairs = [('Fold0->Fold1', fold0, fold1, seed), ('Fold1->Fold0', fold1, fold0, seed + 1000)]

    for fold_lbl, tr_lines, te_lines, f_seed in fold_pairs:
        n_te = sum(len(ln['words']) for ln in te_lines)
        ext_params = build_train_extended_params(tr_lines)
        sg_params = build_slot_grammar_params(tr_lines)
        _, _, hp_b2, s_b2 = tune_b_on_train_only(tr_lines, seed=f_seed)
        hp_c1, s_c1, hp_c2, s_c2 = tune_c_on_train_only(tr_lines, seed=f_seed)

        print(f"\n  [{fold_lbl}] TRAIN-only validation selection:", flush=True)
        print(f"    B2 (val={s_b2:.3f}): {hp_b2}", flush=True)
        print(f"    C1 (val={s_c1:.3f}): {hp_c1}", flush=True)
        print(f"    C2 (val={s_c2:.3f}): {hp_c2}", flush=True)

        res_te = evaluate_corpus_v47(te_lines, n_shuf=sym_shuf, seed=f_seed, has_eva=True)
        real_folds.append((fold_lbl, res_te))

        c_a3 = [gen_verse_1to1_cipher(dante_verse_lines, ext_params, n_te, seed=f_seed + s) for s in range(n_seeds_per_fold)]
        c_mk = [gen_markov_1st(ext_params['base'], te_lines, seed=f_seed + s) for s in range(n_seeds_per_fold)]
        c_b2 = [gen_composite_b_tuned(ext_params, te_lines, seed=f_seed + s, hp=hp_b2) for s in range(n_seeds_per_fold)]
        c_nb = [gen_naibbe_dante(naibbe_mod, dante_cleaned_chunks, te_lines, seed=f_seed + s) for s in range(n_seeds_per_fold)]
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            timm_lists = list(ex.map(lambda _: run_single_timm_jar(jar_path, conf_tpl, 2000), range(n_seeds_per_fold)))
        c_tm = [map_tokens_to_template(toks[:n_te], te_lines) for toks in timm_lists]
        c_c1 = [gen_slot_drift_model(sg_params, te_lines, seed=f_seed + s, hp=hp_c1) for s in range(n_seeds_per_fold)]
        c_c2 = [gen_slot_drift_model(sg_params, te_lines, seed=f_seed + s, hp=hp_c2) for s in range(n_seeds_per_fold)]

        batches = [
            ('2c. Verse-1to1 Codebook (Dante)', c_a3),
            ('3. Line-Reset Markov (Base)', c_mk),
            ('5. B2 Word-Markov+Drift (tuned)', c_b2),
            ('6. Naibbe v2 Official (Dante)', c_nb),
            ('7. Timm-Schinner Official (JAR)', c_tm),
            ('8. C1 Pure Slot-Grammar+Drift (tuned)', c_c1),
            ('9. C2 Slot-Drift + FolioPool (tuned)', c_c2),
        ]
        for mname, clist in batches:
            res_list = eval_batch_parallel(clist, sym_shuf, f_seed, True, n_workers)
            for r in res_list:
                r['_fold_ref'] = res_te
            all_runs[mname].extend(res_list)

    real_mean = {k: 0.5 * (real_folds[0][1][k] + real_folds[1][1][k]) for k in real_folds[0][1].keys()}
    entries = [('0. Real Voynich (2-Fold Mean)', [real_folds[0][1], real_folds[1][1]], True)] + [
        (mname, all_runs[mname], True) for mname, _ in model_specs
    ]

    def fmt(v, w, spec):
        return f"{'N/A':>{w}}" if math.isnan(v) else f"{v:{spec}}"

    print(f"\n[3.1] 2-FOLD BLOCK-CV METRICS ({2*n_seeds_per_fold} runs/model, symmetric n_shuf=60)")
    h1 = f"  {'Model':<38} | {'Types':>5} | {'h2':>5} | {'Heaps':>5} | {'L_TVD':>6} | {'TF2_Z':>6} | {'WrapMI':>8} | {'WF_d1':>7} | {'WF_d3':>7} | {'WF_d10':>7} | {'Lev1L':>5}"
    print(h1)
    print("  " + "-" * (len(h1) - 2))
    for name, runs, _ in entries:
        m = lambda k: mean_ci95([r[k] for r in runs])[0]
        print(
            f"  {name:<38} | {m('types'):5.0f} | {m('h2_char'):5.3f} | {m('heaps_beta'):5.3f} | "
            f"{m('line_init_tvd'):6.4f} | {m('tf2_folio_z'):+6.2f} | {fmt(m('wrap_core_mi_exc'), 8, '+8.5f')} | "
            f"{fmt(m('nonid_wf_d1_exc'), 7, '+7.4f')} | {fmt(m('nonid_wf_d3_exc'), 7, '+7.4f')} | "
            f"{fmt(m('nonid_wf_d10_exc'), 7, '+7.4f')} | {fmt(m('lev1_wf_d1_lift'), 5, '5.2f')}"
        )

    print(f"\n[3.2] WITHIN-LINE & WRAP VOYNICH-SCRIPT RULES")
    h2 = f"  {'Model':<38} | {'y->qo_lOR':>9} | {'Wrap_y2qo':>9} | {'CoreMI_E':>8} | {'ch/sh_R':>7}"
    print(h2)
    print("  " + "-" * (len(h2) - 2))
    for name, runs, _ in entries:
        m = lambda k: mean_ci95([r[k] for r in runs])[0]
        print(
            f"  {name:<38} | {fmt(m('y_to_qo_logOR'), 9, '+9.3f')} | {fmt(m('wrap_y2qo_logOR'), 9, '+9.3f')} | "
            f"{fmt(m('core_mi_int_exc'), 8, '+8.5f')} | {fmt(m('chsh_ratio'), 7, '7.3f')}"
        )

    model_means = {name: {k: mean_ci95([r[k] for r in runs])[0] for k in VOY_V47} for name, runs, _ in entries}

    def build_scales(keys, excl_timm=False, use_mad=False):
        scales = {}
        for k in keys:
            vals = [
                model_means[n][k]
                for n, _, _ in entries[1:]
                if (not excl_timm or 'Timm' not in n) and not math.isnan(model_means[n][k])
            ]
            arr = np.array(vals, dtype=np.float64)
            if use_mad:
                med = float(np.median(arr))
                mad = float(np.median(np.abs(arr - med))) * 1.4826
                scales[k] = mad if mad > 1e-9 else (float(np.std(arr, ddof=1)) or 1.0)
            else:
                scales[k] = float(np.std(arr, ddof=1)) or 1.0
        return scales

    def calc_dist_runs(runs, keys, scales):
        ds = []
        for r in runs:
            ref = r.get('_fold_ref', real_mean)
            sq = sum(((r[k] - ref[k]) / scales[k]) ** 2 for k in keys)
            ds.append(math.sqrt(sq / len(keys)))
        return mean_ci95(ds)

    def calc_mean_rank(keys):
        cands = [n for n, _, _ in entries[1:]]
        rk_sum = Counter()
        for k in keys:
            errs = sorted((abs(model_means[n][k] - real_mean[k]), n) for n in cands)
            for idx, (_, n) in enumerate(errs):
                rk_sum[n] += (idx + 1)
        return {n: rk_sum[n] / len(keys) for n in cands}

    def real_self_dist(keys, scales):
        f0, f1 = real_folds[0][1], real_folds[1][1]
        return math.sqrt(sum(((f0[k] - f1[k]) / scales[k]) ** 2 for k in keys) / len(keys))

    for lbl, keys in [('UNIV (7 metrics)', UNIV_V47), ('VOY (11 metrics)', VOY_V47)]:
        s_sd = build_scales(keys, excl_timm=False, use_mad=False)
        s_mad = build_scales(keys, excl_timm=False, use_mad=True)
        s_nt = build_scales(keys, excl_timm=True, use_mad=False)
        rks = calc_mean_rank(keys)
        print(f"\n[3.3] COMPOSITE DISTANCES — {lbl}")
        print(f"  Real Fold0<->Fold1 Natural Floor: D_SD={real_self_dist(keys, s_sd):.3f} | D_MAD={real_self_dist(keys, s_mad):.3f} | D_NoTimm={real_self_dist(keys, s_nt):.3f}")
        print(f"  {'Model':<38} | {'D_SD (±95%CI)':>16} | {'D_MAD (±95%CI)':>16} | {'D_NoTimm':>10} | {'MeanRank':>8}")
        print("  " + "-" * 100)
        for name, runs, _ in entries[1:]:
            d1, c1 = calc_dist_runs(runs, keys, s_sd)
            d2, c2 = calc_dist_runs(runs, keys, s_mad)
            d3, _ = calc_dist_runs(runs, keys, s_nt)
            print(f"  {name:<38} | {d1:6.3f} ± {c1:5.3f}   | {d2:6.3f} ± {c2:5.3f}   | {d3:10.3f} | {rks[name]:8.2f}")


def main():
    parser = argparse.ArgumentParser(description='Voynich v4.8 Slot-Drift & k=1 Paragraph Wall Verification')
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shuffles', type=int, default=100)
    parser.add_argument('--n-seeds', type=int, default=10, help='Seeds per fold (x2 folds)')
    args = parser.parse_args()

    t0 = time.time()
    print("========================================================================================")
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) v4.8 SLOT-DRIFT & k=1 PARAGRAPH WALL VERIFICATION LOG")
    print("========================================================================================")
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}")
    print(f"Parameters  : SEED={args.seed} | SHUFFLES={args.shuffles} | SEEDS_PER_FOLD={args.n_seeds} (x2 folds)")
    print("========================================================================================", flush=True)

    all_lines = parse_corpus(args.filepath)
    _, dante_verse_lines, dante_raw_1st = load_dante_single_pass('data/external/naibbe/divina_commedia.txt')
    print(f"Loaded ZL3b-n.txt: {len(all_lines)} lines, {sum(len(l['words']) for l in all_lines)} tokens", flush=True)

    run_part1_k1_wall_anatomy(all_lines)
    run_part2_slot_recombination_diagnostic(all_lines, n_shuf=args.shuffles, seed=args.seed)
    run_part3_slot_drift_benchmark(all_lines, dante_verse_lines, dante_raw_1st, n_seeds_per_fold=args.n_seeds, seed=args.seed)

    print("\n========================================================================================")
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("========================================================================================")


if __name__ == '__main__':
    main()
