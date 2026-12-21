#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) v5.1 Coupled Slot-Grammar (C5) & Fair-Floor / Adversarial Audit.
Single reproducible script (SEED=42) addressing ALL 5 issues from the Carbon peer review
(peer_review_v4_7_to_v5_0_carbon.md):

  PART I  : Folio-Whole vs Paragraph vs Local-Window (W=15) Slot Recombination Control
            (Carbon Issue 4: separates identical-to-nonidentical spillover from true local drift).
  PART II : C5 Model (Coupled Word-Internal P(core | prefix) + Ratio-Preserving Core Transition
            P_trans/P_global + Natural 1-Char Token Class + Regular_End vs Pend_Last Separation +
            Currier A/B Conditioning) on the exact 6-Leaf Block 2-Fold CV Benchmark
            (zero r/v leak, TRAIN-only validation tuning, symmetric n_shuf=60).
            Reports BOTH same-template distance AND symmetric cross-fold distance
            || Model(Fold_0) - Real(Fold_1) || vs || Real(Fold_0) - Real(Fold_1) || (Carbon Issue 1),
            plus full 4-scale distances (D_SD, D_MAD, D_NoTimm, MeanRank) for C3b, C4, and C5 (Issue 3).
  PART III: Adversarial Falsification & Real-vs-C5 Discriminator Re-Match (Carbon Issue 2)
            Compares Real vs C4 vs C5 on all 12 never-tuned diagnostics + 2-Fold CV Naive Bayes
            discriminator (word, word_bigram, char3) + side-by-side f75r text sample.

Read-only on ZL3b-n.txt. All numbers in the v5.1 report must match this script's log 1-to-1.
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

from analyze_core_mi_anatomy import parse_corpus, get_core
from benchmark_route_b_v2 import (
    decompose_pcs,
    gen_markov_1st,
    map_tokens_to_template,
    load_naibbe_module,
    gen_naibbe_dante,
    run_single_timm_jar,
    mean_ci95,
)
from analyze_v4_6_mechanisms import (
    load_dante_single_pass,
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
from analyze_v4_8_slot_drift_and_k1_wall import (
    recombine_slots_in_windows,
    tune_c_on_train_only,
)
from analyze_v4_9_open_vocab_slot_model import (
    build_c3_params,
    gen_c3_model,
    tune_c3_on_train_only,
)
from analyze_v5_0_lang_conditioned_and_discriminator import (
    gen_c4_lang_conditioned,
    compute_unseen_diagnostics,
    folio_nb_discriminator,
)


# =============================================================================
# PART I: FOLIO-WHOLE vs PARAGRAPH vs W=15 SLOT RECOMBINATION (CARBON ISSUE 4)
# =============================================================================
def recombine_slots_whole_folio(all_lines, seed: int):
    """Independently shuffles (prefix, core, suffix) across the ENTIRE folio (zero local window)."""
    rng = np.random.default_rng(seed)
    by_fol = defaultdict(list)
    fol_order = []
    for ln in all_lines:
        f = ln['folio']
        if f not in by_fol:
            fol_order.append(f)
        by_fol[f].append(ln)

    out = []
    for f in fol_order:
        fls = by_fol[f]
        ws = [w for ln in fls for w in ln['words']]
        pcs = [decompose_pcs(w) for w in ws]
        ps = [x[0] for x in pcs]
        cs = [x[1] for x in pcs]
        ss = [x[2] for x in pcs]
        rng.shuffle(ps)
        rng.shuffle(cs)
        rng.shuffle(ss)
        new_ws = [p + c + s for p, c, s in zip(ps, cs, ss)]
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


def run_part1_slot_recomb_control(all_lines, seed: int):
    print("\n========================================================================================")
    print("PART I: SLOT-RECOMBINATION SPILLOVER CONTROL (FOLIO-WHOLE vs PARA vs W=15, CARBON ISSUE 4)")
    print("========================================================================================", flush=True)
    dists = [1, 2, 3, 5, 10, 20]
    real_wf = compute_nonid_within_group_decay(all_lines, 'folio', dists, n_shuf=80, seed=seed)

    res = {}
    for lbl, fn in [
        ('FolioWhole', lambda s: recombine_slots_whole_folio(all_lines, s)),
        ('Para', lambda s: recombine_slots_in_windows(all_lines, 'para', 0, s)),
        ('Win15', lambda s: recombine_slots_in_windows(all_lines, 'win', 15, s)),
    ]:
        acc_bg = {d: [] for d in dists}
        acc_l1 = {d: [] for d in dists}
        for r in range(5):
            rc = fn(seed + 100 + r)
            wf = compute_nonid_within_group_decay(rc, 'folio', dists, n_shuf=30, seed=seed + r)
            for d in dists:
                acc_bg[d].append(wf[d]['exc_bg'])
                acc_l1[d].append(wf[d]['l1_lift'])
        res[lbl] = {d: (float(np.mean(acc_bg[d])), float(np.mean(acc_l1[d]))) for d in dists}

    print(f"  {'d':>3} | {'Real WF_Exc (L1L)':>18} | {'FolioWhole (null)':>18} | {'Para Recomb':>18} | {'Win15 Recomb':>18} | {'Net(Win15-Fol) %':>16}")
    print("  " + "-" * 105)
    for d in dists:
        rb, rl = real_wf[d]['exc_bg'], real_wf[d]['l1_lift']
        fb, fl = res['FolioWhole'][d]
        pb, pl = res['Para'][d]
        wb, wl = res['Win15'][d]
        net_pct = 100.0 * (wb - fb) / rb if rb > 1e-6 else float('nan')
        print(
            f"  {d:3d} | {rb:+.4f} ({rl:4.2f}x)   | {fb:+.4f} ({fl:4.2f}x)   | "
            f"{pb:+.4f} ({pl:4.2f}x)   | {wb:+.4f} ({wl:4.2f}x)   | {net_pct:15.1f}%"
        )


# =============================================================================
# PART II: C5 COUPLED SLOT-GRAMMAR MODEL (PREFIX->CORE COUPLING + 1-CHAR + PEND)
# =============================================================================
def build_c5_params(train_lines):
    """
    Strictly TRAIN-only parameters for C5:
      1. Word-internal prefix->core coupling: P(core | prefix) so forbidden combos
         like *qochedy / *qoshedy / *ochedy / *oshedy are structurally eliminated.
      2. Ratio-preserving core transition factors: R(c_t | c_{t-1}) = P_trans / P_global
         so ch<->sh repulsion and CoreMI survive prefix coupling & smoothing.
      3. Prefix-conditioned 2nd-order character Markov over unique TRAIN cores for
         open-vocabulary core generation (respecting prefix phonotactics!).
      4. Natural 1-char standalone token class per position (Mid, RegEnd, PendLast).
      5. Separate Regular_End vs Pend_Last suffix and prefix distributions.
    """
    def to_dist(cnt):
        ks = list(cnt.keys())
        ps = np.array([cnt[k] for k in ks], dtype=np.float64)
        ps /= ps.sum()
        return ks, ps

    def build_char_markov(str_list):
        t2, t1 = defaultdict(Counter), defaultdict(Counter)
        for st in str_list:
            seq = ['^', '^'] + list(st) + ['$']
            for i in range(2, len(seq)):
                t2[(seq[i - 2], seq[i - 1])][seq[i]] += 1
                t1[seq[i - 1]][seq[i]] += 1
        d2 = {k: to_dist(v) for k, v in t2.items()}
        d1 = {k: to_dist(v) for k, v in t1.items()}
        return d2, d1

    by_para = defaultdict(list)
    for ln in train_lines:
        by_para[ln['para_id']].append(ln)

    p1_start_cnt = Counter()
    p2_start_cnt = Counter()
    one_char_cnt = {'mid': Counter(), 'reg_end': Counter(), 'pend_last': Counter()}
    pos_tot = Counter()
    pos_1c = Counter()

    pref_by_y = {'mid': {False: Counter(), True: Counter()},
                 'reg_end': {False: Counter(), True: Counter()},
                 'pend_last': {False: Counter(), True: Counter()}}
    pref_global = Counter()
    core_global = Counter()
    core_by_pref = defaultdict(Counter)
    core_by_prev = defaultdict(Counter)
    suf_by_pc = {'mid': defaultdict(Counter), 'reg_end': defaultdict(Counter), 'pend_last': defaultdict(Counter)}
    suf_by_core = {'mid': defaultdict(Counter), 'reg_end': defaultdict(Counter), 'pend_last': defaultdict(Counter)}
    suf_global = {'mid': Counter(), 'reg_end': Counter(), 'pend_last': Counter()}
    start_p, start_c, start_s = Counter(), Counter(), Counter()

    for pid, pls in by_para.items():
        n_l = len(pls)
        for l_idx, ln in enumerate(pls):
            ws = ln['words']
            if not ws:
                continue
            is_p1 = (l_idx == 0)
            is_last_line = (l_idx == n_l - 1)
            if is_p1:
                p1_start_cnt[ws[0]] += 1
            else:
                p2_start_cnt[ws[0]] += 1
                if len(ws[0]) >= 2:
                    p0, c0, s0 = decompose_pcs(ws[0])
                    start_p[p0] += 1; start_c[c0] += 1; start_s[s0] += 1

            pcs = [decompose_pcs(w) for w in ws]
            L = len(ws)
            for i, (w, (p, c, s)) in enumerate(zip(ws, pcs)):
                if i == L - 1:
                    pos = 'pend_last' if is_last_line else 'reg_end'
                else:
                    pos = 'mid'
                if i > 0:
                    pos_tot[pos] += 1
                    if len(w) == 1:
                        pos_1c[pos] += 1
                        one_char_cnt[pos][w] += 1
                        continue
                if len(w) == 1:
                    continue

                pref_global[p] += 1
                core_global[c] += 1
                core_by_pref[p][c] += 1
                suf_by_pc[pos][(p, c)][s] += 1
                suf_by_core[pos][c][s] += 1
                suf_global[pos][s] += 1

                if i > 0:
                    prev_w = ws[i - 1]
                    prev_c = pcs[i - 1][1]
                    prev_y = prev_w.endswith('y')
                    pref_by_y[pos][prev_y][p] += 1
                    if len(prev_w) >= 2:
                        core_by_prev[prev_c][c] += 1

    # Normalized global core probs & transition ratios R(c | c_prev) = P(c | c_prev) / P(c)
    cg_tot = float(sum(core_global.values()))
    core_global_p = {k: v / cg_tot for k, v in core_global.items()}

    # Smoothed transition multiplier: for each prev_c, store {c: P_trans(c|prev_c) / P_global(c)}
    # Using Dirichlet/Laplace smoothing alpha=1.0 toward P_global so rare cores don't explode
    core_trans_ratio = {}
    for pc, cnt in core_by_prev.items():
        tot_pc = float(sum(cnt.values()))
        if tot_pc < 5:
            continue
        # Only store ratio for cores seen with pc or top cores where repulsion matters (e.g. ch/sh!)
        ratios = {}
        alpha_s = 10.0
        for c, gp in core_global_p.items():
            obs = cnt.get(c, 0)
            p_sm = (obs + alpha_s * gp) / (tot_pc + alpha_s)
            r = p_sm / gp
            if abs(r - 1.0) > 0.05:
                ratios[c] = r
        core_trans_ratio[pc] = ratios

    # Prefix-conditioned char Markov for novel cores (fallback to global unique cores)
    global_cm = build_char_markov([c for c in core_global.keys() if len(c) >= 1])
    pref_cm = {}
    for p, cnt in core_by_pref.items():
        uc = [c for c in cnt.keys() if len(c) >= 1]
        if len(uc) >= 15:
            pref_cm[p] = build_char_markov(uc)

    # Pre-build core arrays per prefix for fast sampling
    pref_core_arrays = {}
    for p, cnt in core_by_pref.items():
        ks = list(cnt.keys())
        arr = np.array([cnt[k] for k in ks], dtype=np.float64)
        arr /= arr.sum()
        k2i = {k: i for i, k in enumerate(ks)}
        pref_core_arrays[p] = (ks, arr, k2i)

    one_char_prob = {pos: (pos_1c[pos] / pos_tot[pos] if pos_tot[pos] > 0 else 0.0) for pos in ['mid', 'reg_end', 'pend_last']}
    one_char_dist = {pos: (to_dist(one_char_cnt[pos]) if one_char_cnt[pos] else (['s'], np.array([1.0]))) for pos in ['mid', 'reg_end', 'pend_last']}

    return {
        'p1_starts': to_dist(p1_start_cnt),
        'p2_starts': to_dist(p2_start_cnt),
        'one_char_prob': one_char_prob,
        'one_char_dist': one_char_dist,
        'pref_by_y': {pos: {k: dict(v) for k, v in d.items()} for pos, d in pref_by_y.items()},
        'pref_global': dict(pref_global),
        'core_global': dict(core_global),
        'pref_core_arrays': pref_core_arrays,
        'core_trans_ratio': core_trans_ratio,
        'suf_by_pc': {pos: {k: dict(v) for k, v in d.items()} for pos, d in suf_by_pc.items()},
        'suf_by_core': {pos: {k: dict(v) for k, v in d.items()} for pos, d in suf_by_core.items()},
        'suf_global': {pos: dict(v) for pos, v in suf_global.items()},
        'start_p': dict(start_p), 'start_c': dict(start_c), 'start_s': dict(start_s),
        'top_cores': [c for c, _ in core_global.most_common(80)],
        'top_prefs': [p for p, _ in pref_global.most_common(40)],
        'top_sufs_mid': [s for s, _ in suf_global['mid'].most_common(40)],
        'global_cm': global_cm,
        'pref_cm': pref_cm,
    }


def sample_novel_core_for_prefix(sg, pref: str, prev_core: str, rng):
    """Sample a Voynich-legal novel core conditioned on prefix phonotactics (respects ch/sh avoidance)."""
    t2, t1 = sg['pref_cm'].get(pref, sg['global_cm'])
    avoid_ch = (prev_core in ('ch', 'sh') and rng.random() < 0.35)
    for _ in range(10):
        prev2, prev1 = '^', '^'
        chars = []
        for _step in range(8):
            dist = t2.get((prev2, prev1)) or t1.get(prev1)
            if not dist:
                break
            ks, ps = dist
            ch = ks[int(rng.choice(len(ks), p=ps))]
            if ch == '$':
                break
            chars.append(ch)
            prev2, prev1 = prev1, ch
        if 2 <= len(chars) <= 6:
            cand = ''.join(chars)
            if avoid_ch and (cand.startswith('ch') or cand.startswith('sh')):
                continue
            return cand
    ks, arr, _ = sg['pref_core_arrays'].get(pref, (['che'], np.array([1.0]), {'che': 0}))
    return ks[int(rng.choice(len(ks), p=arr))]


def gen_c5_single_lang(sg, template_lines, seed: int, hp: dict):
    """
    C5 generator for a single language subset (called per folio by gen_c5_lang_conditioned).
    Enforces:
      - P(core | prefix) coupling (zero forbidden combos like *qochedy)
      - Multiplicative ratio transition [(1 - core_mix) + core_mix * R(c | c_prev)]
      - Natural 1-char tokens per position
      - Regular_End vs Pend_Last separation
    """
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

    slot_drift_alpha = hp['slot_drift_alpha']
    fol_slot_alpha = hp['fol_slot_alpha']
    decay = hp['decay']
    p_lex_reuse = hp['p_lex_reuse']
    core_mix = hp['core_mix']
    p_new_core = hp['p_new_core']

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

    def sample_coupled_core(pref, c_prev, fol_c_set, loc_c):
        pack = pref_core_arrays.get(pref)
        if not pack:
            pack = pref_core_arrays['']
        ks, base_arr, k2i = pack
        probs = base_arr.copy()
        # Apply ratio-preserving transition multiplier from c_prev (preserves ch<->sh repulsion!)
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

    # Identify paragraph-last lines in template_lines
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
    fol_lex_pool = []
    fol_novel_by_p = defaultdict(list)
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
            fol_novel_by_p = defaultdict(list)
            fol_lex_pool = []
            if p_lex_reuse > 0.0:
                for _ in range(35):
                    p0 = sample_weighted(sg['pref_global'], fol_p_boost, {}, fol_slot_alpha, 0.0)
                    c0 = sample_coupled_core(p0, None, fol_c_set, {})
                    sb = suf_by_pc['mid'].get((p0, c0)) or suf_by_core['mid'].get(c0) or suf_global['mid']
                    s0 = sample_weighted(sb, fol_s_boost, {}, fol_slot_alpha, 0.0)
                    fol_lex_pool.append(p0 + c0 + s0)

        is_p1 = False
        if pid != cur_para:
            cur_para = pid
            is_p1 = True
            loc_p = {k: v * 0.35 for k, v in loc_p.items() if v > 0.05}
            loc_c = {k: v * 0.35 for k, v in loc_c.items() if v > 0.05}
            loc_s = {k: v * 0.35 for k, v in loc_s.items() if v > 0.05}

        # Line-initial word
        if is_p1:
            w0 = p1_ks[int(rng.choice(len(p1_ks), p=p1_ps))]
        elif p_new_core > 0.0 and rng.random() < 0.20:
            ps0 = sample_weighted(sg['start_p'], fol_p_boost, loc_p, 0.5 * fol_slot_alpha, 0.5 * slot_drift_alpha)
            cs0 = sample_novel_core_for_prefix(sg, ps0, '', rng) if rng.random() < p_new_core else sample_coupled_core(ps0, None, fol_c_set, loc_c)
            sb0 = suf_by_pc['mid'].get((ps0, cs0)) or suf_by_core['mid'].get(cs0) or sg['start_s']
            ss0 = sample_weighted(sb0, fol_s_boost, loc_s, 0.5 * fol_slot_alpha, 0.5 * slot_drift_alpha)
            w0 = ps0 + cs0 + ss0
        else:
            w0 = p2_ks[int(rng.choice(len(p2_ks), p=p2_ps))]
        ws = [w0]
        p_prev, c_prev, s_prev = decompose_pcs(w0) if len(w0) >= 2 else ('', None, '')

        for j in range(1, L):
            pos = ('pend_last' if last_line else 'reg_end') if (j == L - 1) else 'mid'
            prev_w = ws[-1]
            prev_y = prev_w.endswith('y')

            # Natural 1-char standalone token class
            if rng.random() < sg['one_char_prob'][pos]:
                oks, ops = sg['one_char_dist'][pos]
                w = oks[int(rng.choice(len(oks), p=ops))]
                ws.append(w)
                c_prev = None
                continue

            if p_lex_reuse > 0.0 and fol_lex_pool and pos == 'mid' and rng.random() < p_lex_reuse:
                w = fol_lex_pool[int(rng.integers(0, len(fol_lex_pool)))]
                p_cur, c_cur, s_cur = decompose_pcs(w)
            else:
                p_base = pref_by_y[pos][prev_y] or sg['pref_global']
                p_cur = sample_weighted(p_base, fol_p_boost, loc_p, fol_slot_alpha, slot_drift_alpha)

                if p_new_core > 0.0 and rng.random() < p_new_core:
                    if fol_novel_by_p[p_cur] and rng.random() < 0.30:
                        c_cur = fol_novel_by_p[p_cur][int(rng.integers(0, len(fol_novel_by_p[p_cur])))]
                    else:
                        c_cur = sample_novel_core_for_prefix(sg, p_cur, c_prev or '', rng)
                        if len(fol_novel_by_p[p_cur]) < 6:
                            fol_novel_by_p[p_cur].append(c_cur)
                else:
                    c_cur = sample_coupled_core(p_cur, c_prev, fol_c_set, loc_c)

                s_base = suf_by_pc[pos].get((p_cur, c_cur)) or suf_by_core[pos].get(c_cur) or suf_global[pos]
                sf_a = fol_slot_alpha if pos == 'mid' else 0.5 * fol_slot_alpha
                sl_a = slot_drift_alpha if pos == 'mid' else 0.5 * slot_drift_alpha
                s_cur = sample_weighted(s_base, fol_s_boost, loc_s, sf_a, sl_a)
                w = p_cur + c_cur + s_cur

            ws.append(w)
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


def gen_c5_lang_conditioned(sg_by_lang: dict, template_lines, seed: int, hp_by_lang: dict):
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
        out.extend(gen_c5_single_lang(sg_by_lang[key], fls, seed=seed * 1009 + idx, hp=hp_by_lang[key]))
    return out


def _c5_tune_worker(task):
    sg_fit, val_lines, val_ref, val_scales, seed, hp = task
    c1 = gen_c5_single_lang(sg_fit, val_lines, seed=seed + 101, hp=hp)
    r1 = evaluate_corpus_v47(c1, n_shuf=15, seed=seed + 1, has_eva=True)
    score = math.sqrt(sum(((r1[k] - val_ref[k]) / val_scales[k]) ** 2 for k in VOY_V47) / len(VOY_V47))
    return score, hp


def tune_c5_on_train_only(train_lines, seed: int, max_workers: int = 4):
    """Strictly TRAIN-only internal validation split to select C5 hyperparameters (parallelized)."""
    t_fols = []
    seen = set()
    for ln in train_lines:
        if ln['folio'] not in seen:
            seen.add(ln['folio'])
            t_fols.append(ln['folio'])
    mid = len(t_fols) // 2
    fit_lines = [ln for ln in train_lines if ln['folio'] in set(t_fols[:mid])]
    val_lines = [ln for ln in train_lines if ln['folio'] in set(t_fols[mid:])]

    sg_fit = build_c5_params(fit_lines)
    val_ref = evaluate_corpus_v47(val_lines, n_shuf=20, seed=seed, has_eva=True)
    val_scales = {
        'h2_char': 0.35, 'heaps_beta': 0.06, 'line_init_tvd': 0.15, 'tf2_folio_z': 5.0,
        'wrap_core_mi_exc': 0.03, 'nonid_wf_d3_exc': 0.005, 'nonid_wf_d10_exc': 0.005,
        'y_to_qo_logOR': 0.6, 'core_mi_int_exc': 0.03, 'chsh_logR': 0.25, 'wrap_y2qo_logOR': 0.15,
    }

    def eval_grid(hp_list):
        tasks = [(sg_fit, val_lines, val_ref, val_scales, seed, hp) for hp in hp_list]
        if max_workers <= 1 or len(tasks) <= 1:
            res = [_c5_tune_worker(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                res = list(ex.map(_c5_tune_worker, tasks))
        return min(res, key=lambda x: x[0])

    # Stage 1: slot_drift_alpha & fol_slot_alpha & core_mix (8 configs in parallel)
    g1 = [
        {'slot_drift_alpha': sa, 'fol_slot_alpha': fa, 'decay': 0.94,
         'p_lex_reuse': 0.03, 'core_mix': cm, 'p_new_core': 0.10}
        for sa in [0.7, 1.1]
        for fa in [0.8, 1.4]
        for cm in [0.6, 0.9]
    ]
    best1_s, best1 = eval_grid(g1)

    # Stage 2: p_new_core & p_lex_reuse (6 configs in parallel)
    g2 = [
        {**best1, 'p_new_core': pnc, 'p_lex_reuse': pl}
        for pnc in [0.06, 0.12, 0.18]
        for pl in [0.02, 0.05]
    ]
    best2_s, best2 = eval_grid(g2)
    return (best2, best2_s) if best2_s < best1_s else (best1, best1_s)


def main():
    parser = argparse.ArgumentParser(description='Voynich v5.1 Coupled Grammar C5 & Fair-Floor Audit')
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-seeds', type=int, default=6, help='Seeds per fold (x2 folds)')
    args = parser.parse_args()

    t0 = time.time()
    print("========================================================================================")
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) v5.1 COUPLED SLOT-GRAMMAR (C5) & ADVERSARIAL AUDIT LOG")
    print("========================================================================================")
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}")
    print(f"Parameters  : SEED={args.seed} | SEEDS_PER_FOLD={args.n_seeds} (x2 folds, symmetric n_shuf=60)")
    print("========================================================================================", flush=True)

    all_lines = parse_corpus(args.filepath)
    _, dante_verse_lines, dante_raw_1st = load_dante_single_pass('data/external/naibbe/divina_commedia.txt')
    print(f"Loaded ZL3b-n.txt: {len(all_lines)} lines, {sum(len(l['words']) for l in all_lines)} tokens", flush=True)

    # PART I: Slot recombination spillover control
    run_part1_slot_recomb_control(all_lines, seed=args.seed)

    # PART II: 6-Leaf Block 2-Fold CV Benchmark (with Fair Cross-Fold Floor!)
    print("\n========================================================================================")
    print("PART II: 6-LEAF BLOCK 2-FOLD CV — C5 vs C4 vs C3b vs BASELINES (FAIR CROSS-FOLD FLOOR)")
    print("========================================================================================", flush=True)

    fold0, fold1 = build_leaf_block_folds(all_lines, block_leaves=6)
    n_workers = min(4, os.cpu_count() or 2)
    sym_shuf = 60

    naibbe_mod = load_naibbe_module()
    dante_cleaned_chunks = [naibbe_mod.clean_line(x) for x in dante_raw_1st]
    jar_path = os.path.abspath('data/external/timm_schinner/text-generator.jar')
    with open('data/external/timm_schinner/conf.properties') as f:
        conf_tpl = f.read()

    # Exact TRAIN-only selected HPs from v4.9/v5.0 logs (for baseline models; C5 is tuned fresh below!)
    SAVED_BASELINE_HPS = {
        'Fold0->Fold1': {
            'b2': {'innov_scale': 0.55, 'p_topic_reuse': 0.03, 'fol_boost': 1.6, 'para_boost': 1.2, 'p_mut': 0.06},
            '3b_all': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 1.5, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.7, 'p_new_core': 0.18},
            '4_a': {'slot_drift_alpha': 0.5, 'fol_slot_alpha': 0.8, 'decay': 0.9, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '4_b': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
        },
        'Fold1->Fold0': {
            'b2': {'innov_scale': 0.55, 'p_topic_reuse': 0.03, 'fol_boost': 1.3, 'para_boost': 1.2, 'p_mut': 0.14},
            '3b_all': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.06, 'core_mix': 0.7, 'p_new_core': 0.06},
            '4_a': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 1.5, 'decay': 0.94, 'p_lex_reuse': 0.06, 'core_mix': 0.3, 'p_new_core': 0.12},
            '4_b': {'slot_drift_alpha': 1.3, 'fol_slot_alpha': 0.8, 'decay': 0.9, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
        },
    }

    model_specs = [
        '2c. Verse-1to1 Codebook (Dante)',
        '3. Line-Reset Markov (Base)',
        '5. B2 Word-Markov+Drift (tuned)',
        '6. Naibbe v2 Official (Dante)',
        '7. Timm-Schinner Official (JAR)',
        '11. C3b Pooled OpenVocab (tuned)',
        '12. C4 Lang-A/B OpenVocab (tuned)',
        '13. C5 Coupled + 1-Char + Pend (tuned)',
    ]
    all_runs = {m: [] for m in model_specs}
    real_folds = {}
    c4_samp, c5_samp = {}, {}

    for fold_lbl, tr_lines, te_lines, te_key, f_seed in [
        ('Fold0->Fold1', fold0, fold1, 'fold1', args.seed),
        ('Fold1->Fold0', fold1, fold0, 'fold0', args.seed + 1000),
    ]:
        n_te = sum(len(ln['words']) for ln in te_lines)
        ext_params = build_train_extended_params(tr_lines)
        sg3_all = build_c3_params(tr_lines)
        tr_a = [ln for ln in tr_lines if ln['lang'] == 'A']
        tr_b = [ln for ln in tr_lines if ln['lang'] == 'B']
        sg3_lang = {'ALL': sg3_all, 'A': build_c3_params(tr_a), 'B': build_c3_params(tr_b)}
        sg5_lang = {'ALL': build_c5_params(tr_lines), 'A': build_c5_params(tr_a), 'B': build_c5_params(tr_b)}

        bh = SAVED_BASELINE_HPS[fold_lbl]
        hp_b2 = bh['b2']
        hp_3b_all = bh['3b_all']
        hp4_lang = {'ALL': hp_3b_all, 'A': bh['4_a'], 'B': bh['4_b']}

        hp5_a, s5_a = tune_c5_on_train_only(tr_a, seed=f_seed + 31, max_workers=n_workers)
        hp5_b, s5_b = tune_c5_on_train_only(tr_b, seed=f_seed + 32, max_workers=n_workers)
        hp5_lang = {'ALL': hp5_b, 'A': hp5_a, 'B': hp5_b}

        print(f"\n  [{fold_lbl}] C5 fresh TRAIN-only validation selection (baselines use v4.9/v5.0 TRAIN-selected HPs):", flush=True)
        print(f"    C5  (A,   val={s5_a:.3f}): {hp5_a}", flush=True)
        print(f"    C5  (B,   val={s5_b:.3f}): {hp5_b}", flush=True)

        res_te = evaluate_corpus_v47(te_lines, n_shuf=sym_shuf, seed=f_seed, has_eva=True)
        real_folds[te_key] = res_te

        c_a3 = [gen_verse_1to1_cipher(dante_verse_lines, ext_params, n_te, seed=f_seed + s) for s in range(args.n_seeds)]
        c_mk = [gen_markov_1st(ext_params['base'], te_lines, seed=f_seed + s) for s in range(args.n_seeds)]
        c_b2 = [gen_composite_b_tuned(ext_params, te_lines, seed=f_seed + s, hp=hp_b2) for s in range(args.n_seeds)]
        c_nb = [gen_naibbe_dante(naibbe_mod, dante_cleaned_chunks, te_lines, seed=f_seed + s) for s in range(args.n_seeds)]
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            timm_lists = list(ex.map(lambda _: run_single_timm_jar(jar_path, conf_tpl, 2000), range(args.n_seeds)))
        c_tm = [map_tokens_to_template(toks[:n_te], te_lines) for toks in timm_lists]
        c_3b = [gen_c3_model(sg3_all, te_lines, seed=f_seed + s, hp=hp_3b_all) for s in range(args.n_seeds)]
        c_4 = [gen_c4_lang_conditioned(sg3_lang, te_lines, seed=f_seed + s, hp_by_lang=hp4_lang) for s in range(args.n_seeds)]
        c_5 = [gen_c5_lang_conditioned(sg5_lang, te_lines, seed=f_seed + s, hp_by_lang=hp5_lang) for s in range(args.n_seeds)]

        c4_samp[te_key] = c_4[0]
        c5_samp[te_key] = c_5[0]

        for mname, clist in [
            ('2c. Verse-1to1 Codebook (Dante)', c_a3),
            ('3. Line-Reset Markov (Base)', c_mk),
            ('5. B2 Word-Markov+Drift (tuned)', c_b2),
            ('6. Naibbe v2 Official (Dante)', c_nb),
            ('7. Timm-Schinner Official (JAR)', c_tm),
            ('11. C3b Pooled OpenVocab (tuned)', c_3b),
            ('12. C4 Lang-A/B OpenVocab (tuned)', c_4),
            ('13. C5 Coupled + 1-Char + Pend (tuned)', c_5),
        ]:
            res_list = eval_batch_parallel(clist, sym_shuf, f_seed, True, n_workers)
            for r in res_list:
                r['_te_key'] = te_key
            all_runs[mname].extend(res_list)

    real_mean = {k: 0.5 * (real_folds['fold0'][k] + real_folds['fold1'][k]) for k in real_folds['fold0'].keys()}
    entries = [('0. Real Voynich (2-Fold Mean)', [real_folds['fold0'], real_folds['fold1']])] + [
        (m, all_runs[m]) for m in model_specs
    ]

    print(f"\n[2.1] 2-FOLD BLOCK-CV METRICS (ALL, {2*args.n_seeds} runs/model, symmetric n_shuf=60)")
    h1 = f"  {'Model':<38} | {'Types':>5} | {'h2':>5} | {'Heaps':>5} | {'L_TVD':>6} | {'TF2_Z':>6} | {'WrapMI':>8} | {'WF_d1':>7} | {'WF_d3':>7} | {'WF_d10':>7} | {'Lev1L':>5} | {'y->qo':>6} | {'CoreMI':>7} | {'ch/sh':>5}"
    print(h1)
    print("  " + "-" * (len(h1) - 2))
    for name, runs in entries:
        m = lambda k: mean_ci95([r[k] for r in runs])[0]
        print(
            f"  {name:<38} | {m('types'):5.0f} | {m('h2_char'):5.3f} | {m('heaps_beta'):5.3f} | "
            f"{m('line_init_tvd'):6.4f} | {m('tf2_folio_z'):+6.2f} | {m('wrap_core_mi_exc'):+8.5f} | "
            f"{m('nonid_wf_d1_exc'):+7.4f} | {m('nonid_wf_d3_exc'):+7.4f} | {m('nonid_wf_d10_exc'):+7.4f} | "
            f"{m('lev1_wf_d1_lift'):5.2f} | {m('y_to_qo_logOR'):+6.3f} | {m('core_mi_int_exc'):+7.4f} | {m('chsh_ratio'):5.3f}"
        )

    # Composite distances: BOTH Same-Template AND Symmetric Cross-Fold (Carbon Issue 1!)
    model_means = {name: {k: mean_ci95([r[k] for r in runs])[0] for k in VOY_V47} for name, runs in entries}

    def build_scales(keys, excl_timm=False, use_mad=False):
        scales = {}
        for k in keys:
            vals = [model_means[n][k] for n, _ in entries[1:] if (not excl_timm or 'Timm' not in n)]
            arr = np.array(vals, dtype=np.float64)
            if use_mad:
                med = float(np.median(arr))
                mad = float(np.median(np.abs(arr - med))) * 1.4826
                scales[k] = mad if mad > 1e-9 else (float(np.std(arr, ddof=1)) or 1.0)
            else:
                scales[k] = float(np.std(arr, ddof=1)) or 1.0
        return scales

    def calc_dist_runs(runs, keys, scales, cross_fold=False):
        ds = []
        for r in runs:
            tk = r['_te_key']
            ref = real_folds['fold1' if tk == 'fold0' else 'fold0'] if cross_fold else real_folds[tk]
            ds.append(math.sqrt(sum(((r[k] - ref[k]) / scales[k]) ** 2 for k in keys) / len(keys)))
        return mean_ci95(ds)

    def calc_mean_rank(keys):
        cands = [n for n, _ in entries[1:]]
        rk_sum = Counter()
        for k in keys:
            errs = sorted((abs(model_means[n][k] - real_mean[k]), n) for n in cands)
            for idx, (_, n) in enumerate(errs):
                rk_sum[n] += (idx + 1)
        return {n: rk_sum[n] / len(keys) for n in cands}

    def real_self_dist(keys, scales):
        f0, f1 = real_folds['fold0'], real_folds['fold1']
        return math.sqrt(sum(((f0[k] - f1[k]) / scales[k]) ** 2 for k in keys) / len(keys))

    for lbl, keys in [('UNIV (7 metrics)', UNIV_V47), ('VOY (11 metrics)', VOY_V47)]:
        s_sd = build_scales(keys, excl_timm=False, use_mad=False)
        s_mad = build_scales(keys, excl_timm=False, use_mad=True)
        s_nt = build_scales(keys, excl_timm=True, use_mad=False)
        rks = calc_mean_rank(keys)
        print(f"\n[2.2] COMPOSITE DISTANCES — {lbl} (Includes FAIR Symmetric Cross-Fold Distance!)")
        print(f"  Real Fold0<->Fold1 Cross-Fold Floor: D_SD={real_self_dist(keys, s_sd):.3f} | D_MAD={real_self_dist(keys, s_mad):.3f} | D_NoTimm={real_self_dist(keys, s_nt):.3f}")
        print(f"  {'Model':<38} | {'SameTpl D_SD':>15} | {'CrossFld D_SD':>15} | {'SameTpl D_MAD':>15} | {'D_NoTimm':>8} | {'MeanRk':>6}")
        print("  " + "-" * 112)
        for name, runs in entries[1:]:
            d1, c1 = calc_dist_runs(runs, keys, s_sd, cross_fold=False)
            dx, cx = calc_dist_runs(runs, keys, s_sd, cross_fold=True)
            d2, c2 = calc_dist_runs(runs, keys, s_mad, cross_fold=False)
            d3, _ = calc_dist_runs(runs, keys, s_nt, cross_fold=False)
            print(f"  {name:<38} | {d1:5.3f} ± {c1:5.3f}  | {dx:5.3f} ± {cx:5.3f}  | {d2:5.3f} ± {c2:5.3f}  | {d3:8.3f} | {rks[name]:6.2f}")

    # Currier A vs B check for C5
    print("\n[2.3] CURRIER LANGUAGE A vs LANGUAGE B OUT-OF-SAMPLE CHECK (STITCHED 2-FOLD C5)")
    c4_full = c4_samp['fold0'] + c4_samp['fold1']
    c5_full = c5_samp['fold0'] + c5_samp['fold1']
    for lang in ['A', 'B']:
        r_sub = [ln for ln in all_lines if ln['lang'] == lang]
        c5_sub = [ln for ln in c5_full if ln['lang'] == lang]
        er = evaluate_corpus_v47(r_sub, n_shuf=sym_shuf, seed=args.seed, has_eva=True)
        e5 = evaluate_corpus_v47(c5_sub, n_shuf=sym_shuf, seed=args.seed, has_eva=True)
        for lbl, e in [(f'Lang {lang} Real', er), (f'Lang {lang} C5  ', e5)]:
            print(
                f"  [{lbl}] Types={e['types']:4d} h2={e['h2_char']:.3f} Heaps={e['heaps_beta']:.3f} "
                f"L_TVD={e['line_init_tvd']:.3f} TF2_Z={e['tf2_folio_z']:+5.2f} "
                f"WF_d1={e['nonid_wf_d1_exc']:+.4f} WF_d3={e['nonid_wf_d3_exc']:+.4f} WF_d10={e['nonid_wf_d10_exc']:+.4f} "
                f"L1L={e['lev1_wf_d1_lift']:.2f} y->qo={e['y_to_qo_logOR']:+.3f} CoreMI={e['core_mi_int_exc']:+.4f} ch/sh={e['chsh_ratio']:.3f}"
            )

    # PART III: ADVERSARIAL FALSIFICATION RE-MATCH (REAL vs C4 vs C5)
    print("\n========================================================================================")
    print("PART III: ADVERSARIAL FALSIFICATION RE-MATCH — REAL vs C4 vs C5 (CARBON ISSUE 2)")
    print("========================================================================================", flush=True)
    d_real = compute_unseen_diagnostics(all_lines)
    d_c4 = compute_unseen_diagnostics(c4_full)
    d_c5 = compute_unseen_diagnostics(c5_full)
    tvd4 = 0.5 * float(np.sum(np.abs(d_real['len_hist'] - d_c4['len_hist'])))
    tvd5 = 0.5 * float(np.sum(np.abs(d_real['len_hist'] - d_c5['len_hist'])))

    print("\n[3.1] 12 Never-Tuned Structural Diagnostics (Real vs C4 vs C5)")
    print(f"  {'Metric':<35} | {'Real':>9} | {'C4':>9} | {'C5':>9} | {'C5-Real':>9}")
    print("  " + "-" * 83)
    for lbl, rv, v4, v5, sp in [
        ('Word Length Mean (chars)', d_real['len_mean'], d_c4['len_mean'], d_c5['len_mean'], '.3f'),
        ('Word Length SD (chars)', d_real['len_sd'], d_c4['len_sd'], d_c5['len_sd'], '.3f'),
        ('Word Length Histogram TVD (1..15)', 0.0, tvd4, tvd5, '.4f'),
        ('Top-10 Word Coverage (%)', d_real['top10_pct'], d_c4['top10_pct'], d_c5['top10_pct'], '.2f'),
        ('Top-50 Word Coverage (%)', d_real['top50_pct'], d_c4['top50_pct'], d_c5['top50_pct'], '.2f'),
        ('Hapax Legomena (% of Types)', d_real['hapax_pct'], d_c4['hapax_pct'], d_c5['hapax_pct'], '.2f'),
        ('Zipf Slope (ranks 5..500)', d_real['zipf_slope'], d_c4['zipf_slope'], d_c5['zipf_slope'], '.3f'),
        ('Exact Consecutive Repeat d=1 (%)', d_real['rep1_pct'], d_c4['rep1_pct'], d_c5['rep1_pct'], '.3f'),
        ('Exact Skip-1 Repeat d=2 (%)', d_real['rep2_pct'], d_c4['rep2_pct'], d_c5['rep2_pct'], '.3f'),
        ('P1_Start p/f-Initial (%)', d_real['pf_p1_pct'], d_c4['pf_p1_pct'], d_c5['pf_p1_pct'], '.2f'),
        ('Regular Line-End -m (%)', d_real['m_reg_end_pct'], d_c4['m_reg_end_pct'], d_c5['m_reg_end_pct'], '.2f'),
        ('Paragraph-Final Pend_Last -m (%)', d_real['m_pend_last_pct'], d_c4['m_pend_last_pct'], d_c5['m_pend_last_pct'], '.2f'),
    ]:
        print(f"  {lbl:<35} | {rv:9{sp}} | {v4:9{sp}} | {v5:9{sp}} | {v5 - rv:+9{sp}}")

    print("\n[3.2] Held-Out 2-Fold Folio-Level Discriminator Re-Match (Real vs C4  -->  Real vs C5)")
    for mdl_lbl, s0, s1 in [('C4 (uncoupled, no 1-char)', c4_samp['fold0'], c4_samp['fold1']),
                            ('C5 (coupled + 1-char + pend)', c5_samp['fold0'], c5_samp['fold1'])]:
        print(f"\n  --- Target: {mdl_lbl} ---")
        for mode in ['word', 'word_bigram', 'char3']:
            acc, auc, top_r, top_s = folio_nb_discriminator(fold0, fold1, s0, s1, mode=mode)
            print(f"  Feature={mode:<11} | 2-Fold Acc={acc:5.1f}% | ROC-AUC={auc:.4f}")
            print(f"    More REAL-like: {', '.join(f'{k}({v:+.2f})' for k, v in top_r[:6])}")
            print(f"    More SYN-like : {', '.join(f'{k}({v:+.2f})' for k, v in top_s[:6])}")

    print("\n[3.3] Visual Side-by-Side Sample (First 5 Lines of Held-Out Folio f75r — Lang B)")
    r_75 = [ln['words'] for ln in all_lines if ln['folio'] == 'f75r'][:5]
    c_75 = [ln['words'] for ln in c5_full if ln['folio'] == 'f75r'][:5]
    for i in range(min(len(r_75), len(c_75))):
        print(f"  REAL L{i+1}: {' '.join(r_75[i])}")
        print(f"  C5   L{i+1}: {' '.join(c_75[i])}")

    print("\n========================================================================================")
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("========================================================================================")


if __name__ == '__main__':
    main()
