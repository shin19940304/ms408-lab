#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) v4.7 Peer-Review Audit & Mechanism Verification Script.
Single reproducible script (SEED=42) addressing all Critical and Major issues from the v4.6 Opus peer review:

  PART I  : Vertical vs Adjacent-Line Drift (SC vs DC Interaction, Left/Right/Equal-Length)
            & Horizontal Column Gradient with Within-Line Permutation Null (Full vs Skip-Col0).
  PART II : Distance-Matched Paragraph Boundary & Cohesion (Line Distance k=1, 2-3, 4-6, 7-12;
            ALL vs P2+-Only; Folio-Level Paired Wilcoxon eliminating token-pair pseudo-replication).
  PART III: Separating Adjacent-Word Grammar (d=1,2) from True Local Drift (d>=3)
            & Direct Timm-Schinner Self-Citation Predecessor-Location Profile.
  PART IV : Leak-Free 6-Leaf Block 2-Fold Cross-Validation Benchmark (Fold0<->Fold1, zero r/v leak),
            Strict TRAIN-Only Internal Validation Tuning for B1/B2, Symmetric Shuffles,
            and 4-Method Distance Robustness Check (SD, MAD, LOO-NoTimm, MeanRank).

Read-only on ZL3b-n.txt. All numbers in the v4.7 report must match this script's log 1-to-1.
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
from scipy.stats import fisher_exact, wilcoxon, t as student_t

from analyze_core_mi_anatomy import parse_corpus, get_core, mi_plugin_and_mm_fast
from benchmark_route_b_v2 import (
    decompose_pcs,
    word_char_bigrams,
    compute_h2_char,
    compute_heaps_beta,
    compute_line_init_tvd,
    compute_tf2_folio_z,
    compute_y_to_qo_logOR,
    compute_core_mi_and_anatomy,
    gen_markov_1st,
    map_tokens_to_template,
    load_naibbe_module,
    gen_naibbe_dante,
    run_single_timm_jar,
    mean_ci95,
)
from analyze_v4_6_mechanisms import (
    strip_accents_ascii,
    load_dante_single_pass,
    is_lev1,
    sim_bg,
    build_word_pair_cache,
    compute_nonid_within_group_decay,
    make_dante_verse_corpus,
    build_train_extended_params,
    sample_slot_word,
    gen_word_1to1_cipher,
    gen_morph_preserving_cipher,
    gen_verse_1to1_cipher,
    compute_wrap_metrics,
)


# =============================================================================
# PART I: VERTICAL SC-vs-DC INTERACTION & COLUMN GRADIENT WITH NULL
# =============================================================================
def analyze_vertical_interaction(lines, n_shuf: int, seed: int, excl_p1: bool = True):
    """
    Tests whether adjacent-line same-column similarity (SC) exceeds adjacent-line
    different-column similarity (DC) beyond within-paragraph line-order shuffle null.
    Evaluates:
      - Left-aligned (all adjacent P2+ lines)
      - Right-aligned (all adjacent P2+ lines)
      - Equal-length adjacent lines (|L_i - L_{i+1}| == 0)
    For BOTH NonId_BG and ExactEq%, plus adjacent line-length autocorrelation.
    """
    rng = np.random.default_rng(seed)
    by_para = defaultdict(list)
    for ln in lines:
        by_para[ln['para_id']].append(ln)

    all_w = [w for ln in lines for w in ln['words']]
    w2id, id2w, id2bg, _ = build_word_pair_cache(all_w)
    bg_cache = {}

    def get_bg(x, y):
        key = (x, y) if x < y else (y, x)
        v = bg_cache.get(key)
        if v is None:
            v = sim_bg(id2bg[x], id2bg[y])
            bg_cache[key] = v
        return v

    paras = []
    para_lens = []
    for pid, pls in by_para.items():
        sub = pls[1:] if excl_p1 else pls
        if len(sub) < 3:
            continue
        wlists = [[w2id[w] for w in ln['words'][1:-1]] for ln in sub]
        flens = [len(ln['words']) for ln in sub]
        if sum(1 for wl in wlists if wl) >= 3:
            paras.append(wlists)
            para_lens.append(flens)

    # Precompute pairwise (i, j) stats for each paragraph and each mode ONCE (100% exact, ~100x faster!)
    def precompute_para_matrices(align: str, equal_len_only: bool):
        mats = []
        for pl in paras:
            m = len(pl)
            # Store 6 float64 matrices of shape (m, m): sc_bg, sc_n, dc_bg, dc_n, sc_eq, sc_tot, dc_eq, dc_tot
            arr = np.zeros((m, m, 8), dtype=np.float64)
            for i in range(m):
                a0 = pl[i]
                if not a0:
                    continue
                a = a0[::-1] if align == 'right' else a0
                for j in range(i + 1, m):
                    b0 = pl[j]
                    if not b0 or (equal_len_only and len(a0) != len(b0)):
                        continue
                    b = b0[::-1] if align == 'right' else b0
                    sc_bg = dc_bg = 0.0
                    sc_n = dc_n = sc_eq = sc_tot = dc_eq = dc_tot = 0
                    for c1, x in enumerate(a):
                        for c2, y in enumerate(b):
                            if c1 == c2:
                                sc_tot += 1
                                if x == y:
                                    sc_eq += 1
                                else:
                                    sc_n += 1
                                    sc_bg += get_bg(x, y)
                            else:
                                dc_tot += 1
                                if x == y:
                                    dc_eq += 1
                                else:
                                    dc_n += 1
                                    dc_bg += get_bg(x, y)
                    vals = (sc_bg, sc_n, dc_bg, dc_n, sc_eq, sc_tot, dc_eq, dc_tot)
                    arr[i, j, :] = vals
                    arr[j, i, :] = vals
            mats.append(arr)
        return mats

    def eval_from_mats(mats, perm_list=None):
        tot = np.zeros(8, dtype=np.float64)
        for idx, mat in enumerate(mats):
            m = mat.shape[0]
            if perm_list is None:
                for i in range(m - 1):
                    tot += mat[i, i + 1]
            else:
                p = perm_list[idx]
                for i in range(m - 1):
                    tot += mat[p[i], p[i + 1]]
        sc_bg, sc_n, dc_bg, dc_n, sc_eq, sc_tot, dc_eq, dc_tot = tot
        m_sc = sc_bg / sc_n if sc_n else float('nan')
        m_dc = dc_bg / dc_n if dc_n else float('nan')
        eq_sc = 100.0 * sc_eq / sc_tot if sc_tot else float('nan')
        eq_dc = 100.0 * dc_eq / dc_tot if dc_tot else float('nan')
        return m_sc, m_dc, m_sc - m_dc, eq_sc, eq_dc, eq_sc - eq_dc, int(sc_tot)

    def mean_len_diff(len_lists):
        diffs = [abs(fl[i] - fl[i + 1]) for fl in len_lists for i in range(len(fl) - 1)]
        return float(np.mean(diffs)) if diffs else float('nan')

    perms = [[rng.permutation(len(pl)) for pl in paras] for _ in range(n_shuf)]

    obs_ld = mean_len_diff(para_lens)
    sh_ld = np.array([mean_len_diff([[fl[k] for k in p[idx]] for idx, fl in enumerate(para_lens)]) for p in perms])
    ld_sd = float(np.std(sh_ld, ddof=1)) if n_shuf > 1 else 1e-12
    ld_z = (obs_ld - float(np.mean(sh_ld))) / (ld_sd or 1e-12)

    modes = [('left', False), ('right', False), ('left', True)]
    out_modes = {}
    for align, eq_only in modes:
        key = f"{align}{'_eqlen' if eq_only else ''}"
        mats = precompute_para_matrices(align=align, equal_len_only=eq_only)
        o = eval_from_mats(mats, perm_list=None)
        arr = np.empty((n_shuf, 6), dtype=np.float64)
        for t, p in enumerate(perms):
            res = eval_from_mats(mats, perm_list=p)
            arr[t, :] = res[:6]

        def z_p(obs_v, col_idx):
            col = arr[:, col_idx]
            valid = col[~np.isnan(col)]
            if len(valid) < 2 or math.isnan(obs_v):
                return float('nan'), float('nan'), float('nan')
            m = float(np.mean(valid))
            sd = float(np.std(valid, ddof=1)) or 1e-12
            p_val = (int(np.sum(valid >= obs_v)) + 1) / (len(valid) + 1)
            return obs_v - m, (obs_v - m) / sd, p_val

        sc_e, sc_z, sc_p = z_p(o[0], 0)
        dc_e, dc_z, dc_p = z_p(o[1], 1)
        int_e, int_z, int_p = z_p(o[2], 2)
        eq_sc_e, eq_sc_z, _ = z_p(o[3], 3)
        eq_dc_e, eq_dc_z, _ = z_p(o[4], 4)
        eq_int_e, eq_int_z, eq_int_p = z_p(o[5], 5)
        out_modes[key] = {
            'n_sc': o[6],
            'sc_exc': sc_e, 'sc_z': sc_z,
            'dc_exc': dc_e, 'dc_z': dc_z,
            'int_obs': o[2], 'int_exc': int_e, 'int_z': int_z, 'int_p': int_p,
            'eq_sc_exc': eq_sc_e, 'eq_sc_z': eq_sc_z,
            'eq_dc_exc': eq_dc_e, 'eq_dc_z': eq_dc_z,
            'eq_int_exc': eq_int_e, 'eq_int_z': eq_int_z, 'eq_int_p': eq_int_p,
        }

    return {
        'len_diff_obs': obs_ld,
        'len_diff_shuf': float(np.mean(sh_ld)),
        'len_diff_z': ld_z,
        'modes': out_modes,
    }


def analyze_colgrad_with_null(lines, n_shuf: int, seed: int, excl_p1: bool = True):
    """
    Tests horizontal column gradient (lag >= 3 SameCol - DiffCol on P2+ interior)
    against within-line interior word permutation null, for BOTH full interior and skip_col0.
    Uses exact precomputed per-pair similarity & non-identity matrices for 50x speedup.
    """
    rng = np.random.default_rng(seed)
    by_para = defaultdict(list)
    for ln in lines:
        by_para[ln['para_id']].append(ln)

    all_w = [w for ln in lines for w in ln['words']]
    w2id, id2w, id2bg, _ = build_word_pair_cache(all_w)
    bg_cache = {}

    def get_bg(x, y):
        key = (x, y) if x < y else (y, x)
        v = bg_cache.get(key)
        if v is None:
            v = sim_bg(id2bg[x], id2bg[y])
            bg_cache[key] = v
        return v

    paras4 = []
    for pid, pls in by_para.items():
        sub = pls[1:] if excl_p1 else pls
        if len(sub) < 4:
            continue
        wlists = [[w2id[w] for w in ln['words'][1:-1]] for ln in sub]
        paras4.append(wlists)

    # Precompute (p_idx, i, j, bm_list, nm_list, tot_b, tot_n, row_b, col_b, row_n, col_n, la, lb)
    pair_mats = []
    for p_idx, pl in enumerate(paras4):
        for i in range(len(pl)):
            a = pl[i]
            if not a:
                continue
            la = len(a)
            for j in range(i + 3, len(pl)):
                b = pl[j]
                if not b:
                    continue
                lb = len(b)
                bm = [[0.0] * lb for _ in range(la)]
                nm = [[0] * lb for _ in range(la)]
                row_b = [0.0] * la
                col_b = [0.0] * lb
                row_n = [0] * la
                col_n = [0] * lb
                tot_b = 0.0
                tot_n = 0
                for r, x in enumerate(a):
                    br = bm[r]
                    nr = nm[r]
                    rb = 0.0
                    rn = 0
                    for c, y in enumerate(b):
                        if x != y:
                            v = get_bg(x, y)
                            br[c] = v
                            nr[c] = 1
                            rb += v
                            col_b[c] += v
                            rn += 1
                            col_n[c] += 1
                    row_b[r] = rb
                    row_n[r] = rn
                    tot_b += rb
                    tot_n += rn
                pair_mats.append((p_idx, i, j, bm, nm, tot_b, tot_n, row_b, col_b, row_n, col_n, la, lb))

    def eval_cg_fast(perm_tables, skip_col0: bool):
        sc = dc = 0.0
        sc_n = dc_n = 0
        if not skip_col0:
            for p_idx, i, j, bm, nm, tot_b, tot_n, _, _, _, _, la, lb in pair_mats:
                dlen = la if la < lb else lb
                tr_b = 0.0
                tr_n = 0
                if perm_tables is None:
                    for k in range(dlen):
                        tr_b += bm[k][k]
                        tr_n += nm[k][k]
                else:
                    pi = perm_tables[p_idx][i]
                    pj = perm_tables[p_idx][j]
                    for k in range(dlen):
                        r = pi[k]
                        c = pj[k]
                        tr_b += bm[r][c]
                        tr_n += nm[r][c]
                sc += tr_b
                sc_n += tr_n
                dc += (tot_b - tr_b)
                dc_n += (tot_n - tr_n)
        else:
            for p_idx, i, j, bm, nm, tot_b, tot_n, row_b, col_b, row_n, col_n, la, lb in pair_mats:
                if la <= 1 or lb <= 1:
                    continue
                dlen = la if la < lb else lb
                tr_b = 0.0
                tr_n = 0
                if perm_tables is None:
                    r0, c0 = 0, 0
                    for k in range(1, dlen):
                        tr_b += bm[k][k]
                        tr_n += nm[k][k]
                else:
                    pi = perm_tables[p_idx][i]
                    pj = perm_tables[p_idx][j]
                    r0, c0 = pi[0], pj[0]
                    for k in range(1, dlen):
                        r = pi[k]
                        c = pj[k]
                        tr_b += bm[r][c]
                        tr_n += nm[r][c]
                sub_tot_b = tot_b - row_b[r0] - col_b[c0] + bm[r0][c0]
                sub_tot_n = tot_n - row_n[r0] - col_n[c0] + nm[r0][c0]
                sc += tr_b
                sc_n += tr_n
                dc += (sub_tot_b - tr_b)
                dc_n += (sub_tot_n - tr_n)
        return (sc / sc_n - dc / dc_n) if (sc_n > 0 and dc_n > 0) else float('nan')

    perm_draws = [
        [[rng.permutation(len(l)).tolist() if len(l) > 1 else list(range(len(l))) for l in pl] for pl in paras4]
        for _ in range(n_shuf)
    ]

    out = {}
    for skip in [False, True]:
        obs = eval_cg_fast(None, skip_col0=skip)
        if math.isnan(obs):
            out[skip] = {'obs': float('nan'), 'null': float('nan'), 'exc': float('nan'), 'z': float('nan'), 'p': float('nan')}
            continue
        nulls = np.array([eval_cg_fast(pt, skip_col0=skip) for pt in perm_draws], dtype=np.float64)
        m = float(np.mean(nulls))
        sd = float(np.std(nulls, ddof=1)) if n_shuf > 1 else 1e-12
        out[skip] = {
            'obs': obs, 'null': m, 'exc': obs - m,
            'z': (obs - m) / (sd or 1e-12),
            'p': (int(np.sum(nulls >= obs)) + 1) / (n_shuf + 1),
        }
    return out


def slice_template_to_tokens(template_lines, tokens):
    """Truncate template_lines to the longest prefix whose total tokens <= len(tokens)."""
    out_tpl = []
    acc = 0
    lim = len(tokens)
    for ln in template_lines:
        L = len(ln['words'])
        if acc + L > lim:
            break
        out_tpl.append(ln)
        acc += L
    return map_tokens_to_template(tokens[:acc], out_tpl)


def run_part1_vertical_and_colgrad_audit(all_lines, dante_tokens, naibbe_pub_tokens, timm_pub_tokens, n_shuf: int, seed: int):
    print("\n========================================================================================")
    print("PART I: VERTICAL SC-vs-DC INTERACTION & COLUMN GRADIENT AUDIT (C-1, C-2)")
    print("========================================================================================", flush=True)

    lines_a = [ln for ln in all_lines if ln['lang'] == 'A']
    lines_b = [ln for ln in all_lines if ln['lang'] == 'B']
    n_all = sum(len(ln['words']) for ln in all_lines)
    dante_wrap = map_tokens_to_template(dante_tokens[:n_all], all_lines)
    naibbe_ctrl = slice_template_to_tokens(all_lines, naibbe_pub_tokens)
    timm_ctrl = slice_template_to_tokens(all_lines, timm_pub_tokens)

    corpora = [
        ('Real Voynich (ALL)', all_lines),
        ('Real Voynich (Lang A)', lines_a),
        ('Real Voynich (Lang B)', lines_b),
        ('Dante Wrap (IT)', dante_wrap),
        ('Naibbe Official', naibbe_ctrl),
        ('Timm-Schinner Official', timm_ctrl),
    ]

    print(f"\n[1.1] Adjacent-Line Vertical SC vs DC Interaction (P2+ Interior, {n_shuf} Line-Order Shuffles)")
    print(f"  {'Corpus':<24} | {'Mode':<10} | {'SC_E (Z)':>16} | {'DC_E (Z)':>16} | {'Int(SC-DC) E (Z, p)':>24} | {'Eq_Int E (Z, p)':>20}")
    print("  " + "-" * 124)
    for name, corp in corpora:
        r = analyze_vertical_interaction(corp, n_shuf=n_shuf, seed=seed, excl_p1=True)
        for mkey in ['left', 'right', 'left_eqlen']:
            m = r['modes'][mkey]
            print(
                f"  {name:<24} | {mkey:<10} | {m['sc_exc']:+.5f} ({m['sc_z']:+5.2f}) | "
                f"{m['dc_exc']:+.5f} ({m['dc_z']:+5.2f}) | "
                f"{m['int_exc']:+.5f} ({m['int_z']:+5.2f}, p={m['int_p']:.3f}) | "
                f"{m['eq_int_exc']:+5.3f}% ({m['eq_int_z']:+5.2f}, p={m['eq_int_p']:.2f})"
            )
        print(f"    -> Line-length autocorr: mean |L_i - L_(i+1)| = {r['len_diff_obs']:.3f} vs shuf {r['len_diff_shuf']:.3f} (Z={r['len_diff_z']:+.2f})", flush=True)

    n_cg = min(n_shuf, 500)
    print(f"\n[1.2] Horizontal Column Gradient (lag>=3 SC-DC, P2+ Interior, {n_cg} Within-Line Permutations)")
    print(f"  {'Corpus':<24} | {'Full Interior SC-DC (Null, Z, p)':>38} | {'Skip Col0 (Excl. 2nd Word) (Null, Z, p)':>40}")
    print("  " + "-" * 109)
    for name, corp in corpora:
        cg = analyze_colgrad_with_null(corp, n_shuf=n_cg, seed=seed, excl_p1=True)
        c0, c1 = cg[False], cg[True]
        print(
            f"  {name:<24} | {c0['obs']:+.5f} (null {c0['null']:+.5f}, Z={c0['z']:+5.2f}, p={c0['p']:.4f}) | "
            f"{c1['obs']:+.5f} (null {c1['null']:+.5f}, Z={c1['z']:+5.2f}, p={c1['p']:.4f})"
        )


# =============================================================================
# PART II: DISTANCE-MATCHED PARAGRAPH BOUNDARY & FOLIO-LEVEL WILCOXON (M-2)
# =============================================================================
def run_part2_distance_matched_paragraph(all_lines):
    print("\n========================================================================================")
    print("PART II: DISTANCE-MATCHED PARAGRAPH COHESION & FOLIO-LEVEL WILCOXON (M-2)")
    print("========================================================================================", flush=True)

    all_w = [w for ln in all_lines for w in ln['words']]
    wc = Counter(all_w)
    rare_set = {w for w, c in wc.items() if 2 <= c <= 10}
    w2id, id2w, id2bg, _ = build_word_pair_cache(all_w)
    bg_cache = {}

    def get_bg(x, y):
        key = (x, y) if x < y else (y, x)
        v = bg_cache.get(key)
        if v is None:
            v = sim_bg(id2bg[x], id2bg[y])
            bg_cache[key] = v
        return v

    by_fol = defaultdict(list)
    for ln in all_lines:
        by_fol[ln['folio']].append(ln)

    bins = [(1, 1), (2, 3), (4, 6), (7, 12)]

    for mode_lbl, filt_name in [
        ('ALL line pairs (multi-paragraph folios)', 'all'),
        ('P2+-ONLY line pairs (excluding paragraph-first line P1)', 'p2_only'),
        ('Pairs involving a P1 line (P1 vs P2+ / CrossPara)', 'has_p1'),
    ]:
        pooled = defaultdict(lambda: [0, 0, 0, 0, 0.0, 0])  # eq, n, req, rn, bg_sum, bg_n
        per_fol = defaultdict(lambda: defaultdict(lambda: [0, 0, 0.0, 0]))  # bin -> fol -> [same_eq, same_n, ...]
        per_fol_cross = defaultdict(lambda: defaultdict(lambda: [0, 0, 0.0, 0]))

        for fol, fl in by_fol.items():
            if len({l['para_id'] for l in fl}) < 2:
                continue
            p1_idx = set()
            seen_p = set()
            for idx, l in enumerate(fl):
                if l['para_id'] not in seen_p:
                    seen_p.add(l['para_id'])
                    p1_idx.add(idx)

            for i in range(len(fl)):
                for j in range(i + 1, min(len(fl), i + 13)):
                    is_p1_pair = (i in p1_idx) or (j in p1_idx)
                    if filt_name == 'p2_only' and is_p1_pair:
                        continue
                    if filt_name == 'has_p1' and not is_p1_pair:
                        continue
                    k = j - i
                    b = next(bb for bb in bins if bb[0] <= k <= bb[1])
                    same = (fl[i]['para_id'] == fl[j]['para_id'])
                    acc = pooled[(b, same)]
                    facc = per_fol[b][fol] if same else per_fol_cross[b][fol]
                    for w1 in fl[i]['words']:
                        id1 = w2id[w1]
                        r1 = w1 in rare_set
                        for w2 in fl[j]['words']:
                            id2 = w2id[w2]
                            acc[1] += 1
                            facc[1] += 1
                            if id1 == id2:
                                acc[0] += 1
                                facc[0] += 1
                                if r1:
                                    acc[2] += 1
                            else:
                                bv = get_bg(id1, id2)
                                acc[4] += bv
                                acc[5] += 1
                                facc[2] += bv
                                facc[3] += 1
                            if r1 and (w2 in rare_set):
                                acc[3] += 1

        print(f"\n[2.1] {mode_lbl}")
        print(f"  {'Dist k':<7} | {'SAME AllEq%':>11} | {'CROSS AllEq%':>12} | {'SAME Rare (rate)':>17} | {'CROSS Rare (rate)':>18} | {'SAME BG':>7} | {'CROSS BG':>8} | {'Fisher(All, Rare)':>19}")
        print("  " + "-" * 119)
        for b in bins:
            s = pooled[(b, True)]
            c = pooled[(b, False)]
            if s[1] == 0 or c[1] == 0:
                continue
            _, pa = fisher_exact([[s[0], s[1] - s[0]], [c[0], c[1] - c[0]]])
            if s[3] > 0 and c[3] > 0:
                _, pr = fisher_exact([[s[2], s[3] - s[2]], [c[2], c[3] - c[2]]])
            else:
                pr = float('nan')
            print(
                f"  k={b[0]}-{b[1]:<3d} | {100*s[0]/s[1]:10.3f}% | {100*c[0]/c[1]:11.3f}% | "
                f"{s[2]:3d}/{s[3]:<5d} ({100*s[2]/max(1,s[3]):5.3f}%) | "
                f"{c[2]:3d}/{c[3]:<5d} ({100*c[2]/max(1,c[3]):5.3f}%) | "
                f"{s[4]/max(1,s[5]):7.4f} | {c[4]/max(1,c[5]):8.4f} | "
                f"{pa:.2e}, {pr:.3f}"
            )

        if filt_name in ('all', 'p2_only'):
            print(f"  -> Folio-level Paired Wilcoxon (unit = folio, eliminating token-pair pseudo-replication):")
            for b in bins[:3]:
                common_fols = sorted(set(per_fol[b].keys()) & set(per_fol_cross[b].keys()))
                sa_v, ca_v, sb_v, cb_v = [], [], [], []
                for fol in common_fols:
                    sf, cf = per_fol[b][fol], per_fol_cross[b][fol]
                    if sf[1] > 0 and cf[1] > 0 and sf[3] > 0 and cf[3] > 0:
                        sa_v.append(100.0 * sf[0] / sf[1])
                        ca_v.append(100.0 * cf[0] / cf[1])
                        sb_v.append(sf[2] / sf[3])
                        cb_v.append(cf[2] / cf[3])
                if len(sa_v) >= 10:
                    da = np.array(sa_v) - np.array(ca_v)
                    db = np.array(sb_v) - np.array(cb_v)
                    _, p_wa = wilcoxon(da[da != 0]) if np.any(da != 0) else (0, 1.0)
                    _, p_wb = wilcoxon(db[db != 0]) if np.any(db != 0) else (0, 1.0)
                    win_a = 100.0 * float(np.mean(da > 0))
                    win_b = 100.0 * float(np.mean(db > 0))
                    print(
                        f"     k={b[0]}-{b[1]:<2d} (n={len(sa_v):3d} folios): "
                        f"AllEq diff={np.mean(da):+.3f}% (Same>Cross {win_a:4.1f}%, Wil p={p_wa:.2e}) | "
                        f"NonId_BG diff={np.mean(db):+.5f} (Same>Cross {win_b:4.1f}%, Wil p={p_wb:.2e})"
                    )


# =============================================================================
# PART III: GRAMMAR vs LOCAL DRIFT & TIMM-SCHINNER SELF-CITATION PROFILE
# =============================================================================
def compute_lev1_predecessor_profile(lines, max_back: int = 50):
    """
    For each token in each folio, looks back up to max_back tokens in the same folio
    for the nearest earlier DISTINCT word with Lev==1.
    Returns percentage breakdown by line lag: same_line (0), prev_line (1), lag 2-3, lag 4+, none.
    """
    by_fol = defaultdict(list)
    for ln in lines:
        by_fol[ln['folio']].append(ln)

    l1_cache = {}

    def is_l1(a, b):
        if a == b or abs(len(a) - len(b)) > 1:
            return False
        k = (a, b) if a < b else (b, a)
        v = l1_cache.get(k)
        if v is None:
            v = is_lev1(a, b)
            l1_cache[k] = v
        return v

    counts = Counter()
    total = 0
    for fol, fl in by_fol.items():
        seq = []
        for l_idx, ln in enumerate(fl):
            for w in ln['words']:
                seq.append((w, l_idx))
        for i, (w, l_i) in enumerate(seq):
            total += 1
            found = 'none'
            lo = max(0, i - max_back)
            for j in range(i - 1, lo - 1, -1):
                wj, l_j = seq[j]
                if is_l1(w, wj):
                    dl = l_i - l_j
                    if dl == 0:
                        found = 'same_line'
                    elif dl == 1:
                        found = 'prev_line'
                    elif dl <= 3:
                        found = 'lag_2_3'
                    else:
                        found = 'lag_4p'
                    break
            counts[found] += 1

    return {k: 100.0 * counts[k] / total for k in ['same_line', 'prev_line', 'lag_2_3', 'lag_4p', 'none']}, total


def compute_block2_null_decay(lines, dists, n_shuf: int, seed: int):
    """
    Within-folio 2-word block shuffle null vs observed non-identical bigram similarity.
    Preserves half of adjacent bigrams while scrambling local drift beyond d>=2.
    """
    rng = np.random.default_rng(seed)
    all_w = [w for ln in lines for w in ln['words']]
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
    for ln in lines:
        for w in ln['words']:
            by_fol[ln['folio']].append(w2id[w])
    fol_seqs = [v for v in by_fol.values() if len(v) > 2]

    def eval_d(seqs, d):
        s = 0.0
        n = 0
        for seq in seqs:
            for i in range(len(seq) - d):
                x, y = seq[i], seq[i + d]
                if x != y:
                    s += get_bg(x, y)
                    n += 1
        return s / n if n else float('nan')

    out = {}
    for d in dists:
        obs = eval_d(fol_seqs, d)
        sh_vals = np.empty(n_shuf, dtype=np.float64)
        for t in range(n_shuf):
            sh_seqs = []
            for seq in fol_seqs:
                blocks = [seq[k:k + 2] for k in range(0, len(seq), 2)]
                perm = rng.permutation(len(blocks))
                flat = [x for idx in perm for x in blocks[idx]]
                sh_seqs.append(flat)
            sh_vals[t] = eval_d(sh_seqs, d)
        m = float(np.mean(sh_vals))
        sd = float(np.std(sh_vals, ddof=1)) or 1e-12
        out[d] = {'obs': obs, 'exp': m, 'exc': obs - m, 'z': (obs - m) / sd}
    return out


def run_part3_drift_vs_timm(all_lines, dante_tokens, timm_pub_tokens, n_shuf: int, seed: int):
    print("\n========================================================================================")
    print("PART III: ADJACENT GRAMMAR vs LOCAL DRIFT & TIMM-SCHINNER COMPARISON (M-1, M-6)")
    print("========================================================================================", flush=True)

    lines_a = [ln for ln in all_lines if ln['lang'] == 'A']
    lines_b = [ln for ln in all_lines if ln['lang'] == 'B']
    n_all = sum(len(ln['words']) for ln in all_lines)
    dante_wrap = map_tokens_to_template(dante_tokens[:n_all], all_lines)
    timm_ctrl = slice_template_to_tokens(all_lines, timm_pub_tokens)

    # 3.1 Word shuffle vs 2-word block shuffle on Real Voynich ALL
    n_b = min(n_shuf, 100)
    wf_word = compute_nonid_within_group_decay(all_lines, 'folio', [1, 2, 3, 5, 10, 20], n_shuf=n_b, seed=seed)
    wf_blk2 = compute_block2_null_decay(all_lines, [1, 2, 3, 5, 10, 20], n_shuf=n_b, seed=seed)

    print(f"\n[3.1] Real Voynich (ALL): Standard Word Shuffle vs 2-Word Block Shuffle ({n_b} shuffles)")
    print(f"  {'d':>3} | {'Obs_BG':>7} | {'WordShuf Exc (Z)':>18} | {'Block2Shuf Exc (Z)':>20} | {'Lev1%(Obs)':>10} | {'Lev1_Lift':>9}")
    print("  " + "-" * 82)
    for d in [1, 2, 3, 5, 10, 20]:
        rw = wf_word[d]
        rb = wf_blk2[d]
        print(
            f"  {d:3d} | {rw['obs_bg']:7.4f} | {rw['exc_bg']:+8.4f} ({rw['z_bg']:+6.2f}) | "
            f"{rb['exc']:+9.4f} ({rb['z']:+6.2f}) | {100*rw['obs_l1']:9.2f}% | {rw['l1_lift']:9.2f}"
        )

    # 3.2 Timm-Schinner vs Real Voynich Lev==1 decay & predecessor location profile
    print(f"\n[3.2] Lev==1 Nearest-Predecessor Location Profile (within last 50 tokens in same folio)")
    print(f"  {'Corpus':<24} | {'N_tok':>6} | {'SameLine':>8} | {'PrevLine':>8} | {'Lag 2-3':>8} | {'Lag 4+':>8} | {'Any<=50':>8} | {'None':>7}")
    print("  " + "-" * 96)
    for name, corp in [
        ('Real Voynich (ALL)', all_lines),
        ('Real Voynich (Lang A)', lines_a),
        ('Real Voynich (Lang B)', lines_b),
        ('Dante Wrap (IT)', dante_wrap),
        ('Timm-Schinner Official', timm_ctrl),
    ]:
        prof, n_tok = compute_lev1_predecessor_profile(corp, max_back=50)
        any_hit = 100.0 - prof['none']
        print(
            f"  {name:<24} | {n_tok:6d} | {prof['same_line']:7.2f}% | {prof['prev_line']:7.2f}% | "
            f"{prof['lag_2_3']:7.2f}% | {prof['lag_4p']:7.2f}% | {any_hit:7.2f}% | {prof['none']:6.2f}%"
        )

    print(f"\n[3.3] Direct Decay Profile Comparison: Real Voynich vs Timm-Schinner Official ({n_b} shuffles)")
    wf_timm = compute_nonid_within_group_decay(timm_ctrl, 'folio', [1, 2, 3, 5, 10, 20, 50], n_shuf=n_b, seed=seed)
    wf_real7 = compute_nonid_within_group_decay(all_lines, 'folio', [1, 2, 3, 5, 10, 20, 50], n_shuf=n_b, seed=seed)
    print(f"  {'d':>3} | {'Real WF_Exc':>11} | {'Real Lev1L':>10} | {'Timm WF_Exc':>11} | {'Timm Lev1L':>10}")
    print("  " + "-" * 58)
    for d in [1, 2, 3, 5, 10, 20, 50]:
        rr, rt = wf_real7[d], wf_timm[d]
        print(f"  {d:3d} | {rr['exc_bg']:+11.4f} | {rr['l1_lift']:10.2f} | {rt['exc_bg']:+11.4f} | {rt['l1_lift']:10.2f}")


# =============================================================================
# PART IV: 6-LEAF BLOCK 2-FOLD CV BENCHMARK + TRAIN-ONLY TUNING (M-3, M-4, M-5)
# =============================================================================
def gen_composite_b_tuned(ext_params, template_lines, seed: int, hp: dict):
    """
    Composite B1 (p_mut=0) / B2 (p_mut>0) with ALL scalar hyperparameters passed explicitly
    from TRAIN-only internal validation selection (zero TEST tuning).
    """
    rng = np.random.default_rng(seed)
    vocab = ext_params['vocab']
    w_probs = ext_params['w_probs']
    slot = ext_params['slot']
    p1_ks, p1_ps = ext_params['p1_starts']
    p2_ks, p2_ps = ext_params['p2_starts']
    end_bias = ext_params['end_bias']
    trans_counts = ext_params['trans_counts']
    by_core = ext_params['by_core']
    by_pc = ext_params['by_pc']
    by_suf = ext_params['by_suf']
    (pk, pp), (ck, cp), (sk, sp) = slot

    p_innov = min(0.22, max(0.05, hp['innov_scale'] * ext_params['oov_rate_train']))
    p_topic_reuse = hp['p_topic_reuse']
    fol_boost = hp['fol_boost']
    para_boost = hp['para_boost']
    p_mut = hp['p_mut']

    out = []
    cur_folio = None
    cur_para = None
    fol_pool = []
    fol_seen = Counter()
    para_seen = Counter()
    para_recent = []

    def draw_variant(ref_word: str, prev_word: str):
        rp, rc, rs = decompose_pcs(ref_word)
        want_qo = prev_word.endswith('y')
        mode = int(rng.integers(0, 3))
        if mode == 0:
            cands = [(w, cnt) for w, cnt in by_pc.get((rp, rc), []) if w != ref_word]
        elif mode == 1:
            cands = [(w, cnt) for w, cnt in by_core.get(rc, []) if w != ref_word]
        else:
            cands = [(w, cnt) for w, cnt in by_suf.get(rs, []) if w != ref_word]
        if cands:
            ws_c = [w for w, _ in cands]
            wts = np.array([cnt for _, cnt in cands], dtype=np.float64)
            if want_qo:
                for idx_w, w in enumerate(ws_c):
                    if w.startswith('qo'):
                        wts[idx_w] *= 3.5
            wts /= wts.sum()
            return ws_c[int(rng.choice(len(ws_c), p=wts))]
        if mode == 0:
            cand = rp + rc + sk[int(rng.choice(len(sk), p=sp))]
        elif mode == 1:
            np_ = 'qo' if (want_qo and rng.random() < 0.4) else pk[int(rng.choice(len(pk), p=pp))]
            cand = np_ + rc + rs
        else:
            cand = rp + ck[int(rng.choice(len(ck), p=cp))] + rs
        return cand if cand != ref_word and len(cand) >= 2 else sample_slot_word(slot, rng)

    for ln in template_lines:
        fol = ln['folio']
        pid = ln['para_id']
        L = len(ln['words'])

        if fol != cur_folio:
            cur_folio = fol
            fol_seen = Counter()
            fol_pool = [sample_slot_word(slot, rng) for _ in range(30)]
            tail = ext_params['ranked_vocab'][300:]
            if tail:
                t_idx = rng.integers(0, len(tail), size=20)
                fol_pool.extend([tail[i] for i in t_idx])

        is_p1 = False
        if pid != cur_para:
            cur_para = pid
            is_p1 = True
            para_seen = Counter()
            para_recent = []

        w = p1_ks[int(rng.choice(len(p1_ks), p=p1_ps))] if is_p1 else p2_ks[int(rng.choice(len(p2_ks), p=p2_ps))]
        ws = [w]
        fol_seen[w] += 1
        para_seen[w] += 1
        para_recent.append(w)

        for j in range(1, L):
            prev_w = ws[-1]
            is_end = (j == L - 1)
            u_draw = rng.random()
            if p_mut > 0.0 and para_recent and u_draw < p_mut:
                win = para_recent[-15:]
                w = draw_variant(win[int(rng.integers(0, len(win)))], prev_w)
            elif u_draw < p_mut + p_topic_reuse:
                w = fol_pool[int(rng.integers(0, len(fol_pool)))]
            elif u_draw < p_mut + p_topic_reuse + p_innov:
                w = sample_slot_word(slot, rng)
                if rng.random() < 0.25:
                    fol_pool.append(w)
            else:
                tc = trans_counts.get(prev_w)
                if tc:
                    ks = list(tc.keys())
                    wts = np.array([tc[k] for k in ks], dtype=np.float64)
                    for idx_k, k in enumerate(ks):
                        if fol_seen[k] > 0:
                            wts[idx_k] *= fol_boost
                        if para_seen[k] > 0:
                            wts[idx_k] *= para_boost
                        if is_end:
                            wts[idx_k] *= end_bias.get(k, 1.0)
                    wts /= wts.sum()
                    w = ks[int(rng.choice(len(ks), p=wts))]
                else:
                    w = vocab[int(rng.choice(len(vocab), p=w_probs))]
            ws.append(w)
            fol_seen[w] += 1
            para_seen[w] += 1
            para_recent.append(w)
            if len(para_recent) > 25:
                para_recent.pop(0)

        out.append({
            'folio': fol, 'para_id': pid, 'lang': ln['lang'],
            'words': ws, 'cores': [get_core(x) for x in ws],
        })
    return out


def evaluate_corpus_v47(lines, n_shuf: int, seed: int, has_eva: bool = True):
    """Symmetric evaluation of all v4.7 metrics (including grammar-free WF_d3 and WF_d10)."""
    rng = np.random.default_rng(seed)
    words = [w for ln in lines for w in ln['words']]

    types = len(set(words))
    h2_char = compute_h2_char(words)
    heaps_beta = compute_heaps_beta(words)
    line_init_tvd = compute_line_init_tvd(lines)
    tf2_z, _ = compute_tf2_folio_z(lines, n_shuf, rng)
    y_to_qo_lor = compute_y_to_qo_logOR(lines) if has_eva else float('nan')
    core_res = compute_core_mi_and_anatomy(lines, n_shuf, rng)
    wrap_mi_exc, wrap_y2qo_lor = compute_wrap_metrics(lines, n_shuf, rng)
    if not has_eva:
        wrap_y2qo_lor = float('nan')

    wf = compute_nonid_within_group_decay(lines, 'folio', [1, 3, 10], n_shuf=min(n_shuf, 25), seed=seed)
    wf_d1, wf_d3, wf_d10 = wf[1], wf[3], wf[10]

    return {
        'types': types,
        'h2_char': h2_char,
        'heaps_beta': heaps_beta,
        'line_init_tvd': line_init_tvd,
        'tf2_folio_z': tf2_z,
        'y_to_qo_logOR': y_to_qo_lor,
        'core_mi_int_exc': core_res['core_mi_int_exc'],
        'chsh_ratio': core_res['chsh_ratio'] if has_eva else float('nan'),
        'chsh_logR': core_res['chsh_logR'] if has_eva else float('nan'),
        'wrap_core_mi_exc': wrap_mi_exc,
        'wrap_y2qo_logOR': wrap_y2qo_lor,
        'nonid_wf_d1_exc': wf_d1['exc_bg'],
        'nonid_wf_d3_exc': wf_d3['exc_bg'],
        'nonid_wf_d10_exc': wf_d10['exc_bg'],
        'lev1_wf_d1_lift': wf_d1['l1_lift'],
    }


UNIV_V47 = ['h2_char', 'heaps_beta', 'line_init_tvd', 'tf2_folio_z', 'wrap_core_mi_exc', 'nonid_wf_d3_exc', 'nonid_wf_d10_exc']
VOY_V47 = UNIV_V47 + ['y_to_qo_logOR', 'core_mi_int_exc', 'chsh_logR', 'wrap_y2qo_logOR']


def _eval_v47_worker(task):
    lines, n_shuf, seed, has_eva = task
    return evaluate_corpus_v47(lines, n_shuf=n_shuf, seed=seed, has_eva=has_eva)


def eval_batch_parallel(corpus_list, n_shuf: int, base_seed: int, has_eva: bool, max_workers: int):
    tasks = [(corp, n_shuf, base_seed + s, has_eva) for s, corp in enumerate(corpus_list)]
    if max_workers <= 1 or len(tasks) <= 2:
        return [_eval_v47_worker(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(_eval_v47_worker, tasks))


def tune_b_on_train_only(train_lines, seed: int):
    """
    Strictly TRAIN-only internal validation split (first half of TRAIN folios -> second half)
    to select B1 (p_mut=0) and B2 (p_mut>0) hyperparameters without touching TEST.
    """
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

    fit_params = build_train_extended_params(fit_lines)
    val_ref = evaluate_corpus_v47(val_lines, n_shuf=25, seed=seed, has_eva=True)

    # Fixed rough scale factors derived from natural ranges (independent of TEST)
    val_scales = {
        'h2_char': 0.35, 'heaps_beta': 0.06, 'line_init_tvd': 0.15, 'tf2_folio_z': 5.0,
        'wrap_core_mi_exc': 0.03, 'nonid_wf_d3_exc': 0.005, 'nonid_wf_d10_exc': 0.005,
        'y_to_qo_logOR': 0.6, 'core_mi_int_exc': 0.03, 'chsh_logR': 0.25, 'wrap_y2qo_logOR': 0.15,
    }

    def score_hp(hp):
        c1 = gen_composite_b_tuned(fit_params, val_lines, seed=seed + 101, hp=hp)
        c2 = gen_composite_b_tuned(fit_params, val_lines, seed=seed + 202, hp=hp)
        r1 = evaluate_corpus_v47(c1, n_shuf=20, seed=seed + 1, has_eva=True)
        r2 = evaluate_corpus_v47(c2, n_shuf=20, seed=seed + 2, has_eva=True)
        sq = 0.0
        for k in VOY_V47:
            mv = 0.5 * (r1[k] + r2[k])
            sq += ((mv - val_ref[k]) / val_scales[k]) ** 2
        return math.sqrt(sq / len(VOY_V47))

    b1_grid = [
        {'innov_scale': sc, 'p_topic_reuse': pt, 'fol_boost': fb, 'para_boost': pb, 'p_mut': 0.0}
        for sc in [0.55, 0.75]
        for pt in [0.015, 0.030]
        for fb in [1.3, 1.6]
        for pb in [1.2]
    ]
    best_b1, best_b1_s = None, 1e9
    for hp in b1_grid:
        s = score_hp(hp)
        if s < best_b1_s:
            best_b1_s, best_b1 = s, hp

    best_b2, best_b2_s = None, 1e9
    for pm in [0.06, 0.10, 0.14]:
        hp = dict(best_b1)
        hp['p_mut'] = pm
        s = score_hp(hp)
        if s < best_b2_s:
            best_b2_s, best_b2 = s, hp

    return best_b1, best_b1_s, best_b2, best_b2_s


def build_leaf_block_folds(all_lines, block_leaves: int = 6):
    """Group by physical leaf number so r/v sides NEVER split across folds, into interleaved contiguous blocks."""
    leaves = []
    seen = set()
    leaf_of_folio = {}
    for ln in all_lines:
        f = ln['folio']
        if f not in leaf_of_folio:
            m = re.match(r'f(\d+)', f)
            lf = int(m.group(1)) if m else f
            leaf_of_folio[f] = lf
            if lf not in seen:
                seen.add(lf)
                leaves.append(lf)
    fold0_leaves = {lf for i, lf in enumerate(leaves) if (i // block_leaves) % 2 == 0}
    fold0 = [ln for ln in all_lines if leaf_of_folio[ln['folio']] in fold0_leaves]
    fold1 = [ln for ln in all_lines if leaf_of_folio[ln['folio']] not in fold0_leaves]
    return fold0, fold1


def run_part4_block_cv_benchmark(all_lines, dante_tokens, dante_verse_lines, dante_raw_1st, n_seeds_per_fold: int, seed: int):
    print("\n========================================================================================")
    print("PART IV: 6-LEAF BLOCK 2-FOLD CV BENCHMARK & TRAIN-ONLY TUNING (M-3, M-4, M-5)")
    print("========================================================================================", flush=True)

    fold0, fold1 = build_leaf_block_folds(all_lines, block_leaves=6)
    n0 = sum(len(ln['words']) for ln in fold0)
    n1 = sum(len(ln['words']) for ln in fold1)
    f0_cnt = len({ln['folio'] for ln in fold0})
    f1_cnt = len({ln['folio'] for ln in fold1})
    print(f"  Block Split (6 contiguous leaves/block, zero r/v leak):")
    print(f"    Fold 0: {f0_cnt} folios, {n0} tokens | Fold 1: {f1_cnt} folios, {n1} tokens")
    print(f"  Symmetric evaluation: n_shuf=60 for BOTH Real TEST and every model | {n_seeds_per_fold} seeds/fold x 2 folds = {2*n_seeds_per_fold} runs", flush=True)

    n_workers = min(4, os.cpu_count() or 2)
    sym_shuf = 60

    naibbe_mod = load_naibbe_module()
    dante_cleaned_chunks = [naibbe_mod.clean_line(x) for x in dante_raw_1st]
    jar_path = os.path.abspath('data/external/timm_schinner/text-generator.jar')
    with open('data/external/timm_schinner/conf.properties') as f:
        conf_tpl = f.read()

    # Collect per-fold results for each model
    model_specs = [
        ('1a. Dante Italian (Wrap)', False),
        ('1b. Dante Italian (Native Verse)', False),
        ('2a. Word-1to1 Codebook (Dante Wrap)', True),
        ('2b. Morph-Preserv Codebook (Dante)', True),
        ('2c. Verse-1to1 Codebook (Dante Verse)', True),
        ('3. Line-Reset Markov (Base)', True),
        ('4. Pos+Topic Reset Markov (B1, tuned)', True),
        ('5. B1 + Local Variant Drift (B2, tuned)', True),
        ('6. Naibbe v2 Official (Dante)', True),
        ('7. Timm-Schinner Official (JAR)', True),
    ]
    all_runs = {name: [] for name, _ in model_specs}
    real_folds = []

    fold_pairs = [('Fold0->Fold1', fold0, fold1, seed), ('Fold1->Fold0', fold1, fold0, seed + 1000)]

    for fold_lbl, tr_lines, te_lines, f_seed in fold_pairs:
        n_te = sum(len(ln['words']) for ln in te_lines)
        ext_params = build_train_extended_params(tr_lines)
        hp_b1, s_b1, hp_b2, s_b2 = tune_b_on_train_only(tr_lines, seed=f_seed)
        print(f"\n  [{fold_lbl}] TRAIN-only OOV={ext_params['oov_rate_train']:.4f}", flush=True)
        print(f"    Selected B1 (val={s_b1:.3f}): {hp_b1}", flush=True)
        print(f"    Selected B2 (val={s_b2:.3f}): {hp_b2}", flush=True)

        res_te = evaluate_corpus_v47(te_lines, n_shuf=sym_shuf, seed=f_seed, has_eva=True)
        real_folds.append((fold_lbl, res_te))

        rng_off = np.random.default_rng(f_seed)
        c_dw, c_dv = [], []
        for s in range(n_seeds_per_fold):
            off = int(rng_off.integers(0, len(dante_tokens) - n_te - 1))
            c_dw.append(map_tokens_to_template(dante_tokens[off:off + n_te], te_lines))
            v_off = int(rng_off.integers(0, len(dante_verse_lines) - 2700))
            c_dv.append(make_dante_verse_corpus(dante_verse_lines, n_te, v_off, fol_size=20))

        c_a1 = [gen_word_1to1_cipher(dante_tokens, ext_params, te_lines, seed=f_seed + s) for s in range(n_seeds_per_fold)]
        c_a2 = [gen_morph_preserving_cipher(dante_tokens, ext_params, te_lines, seed=f_seed + s) for s in range(n_seeds_per_fold)]
        c_a3 = [gen_verse_1to1_cipher(dante_verse_lines, ext_params, n_te, seed=f_seed + s) for s in range(n_seeds_per_fold)]
        c_mk = [gen_markov_1st(ext_params['base'], te_lines, seed=f_seed + s) for s in range(n_seeds_per_fold)]
        c_b1 = [gen_composite_b_tuned(ext_params, te_lines, seed=f_seed + s, hp=hp_b1) for s in range(n_seeds_per_fold)]
        c_b2 = [gen_composite_b_tuned(ext_params, te_lines, seed=f_seed + s, hp=hp_b2) for s in range(n_seeds_per_fold)]
        c_nb = [gen_naibbe_dante(naibbe_mod, dante_cleaned_chunks, te_lines, seed=f_seed + s) for s in range(n_seeds_per_fold)]
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            timm_lists = list(ex.map(lambda _: run_single_timm_jar(jar_path, conf_tpl, 2000), range(n_seeds_per_fold)))
        c_tm = [map_tokens_to_template(toks[:n_te], te_lines) for toks in timm_lists]

        batches = [
            ('1a. Dante Italian (Wrap)', c_dw, False),
            ('1b. Dante Italian (Native Verse)', c_dv, False),
            ('2a. Word-1to1 Codebook (Dante Wrap)', c_a1, True),
            ('2b. Morph-Preserv Codebook (Dante)', c_a2, True),
            ('2c. Verse-1to1 Codebook (Dante Verse)', c_a3, True),
            ('3. Line-Reset Markov (Base)', c_mk, True),
            ('4. Pos+Topic Reset Markov (B1, tuned)', c_b1, True),
            ('5. B1 + Local Variant Drift (B2, tuned)', c_b2, True),
            ('6. Naibbe v2 Official (Dante)', c_nb, True),
            ('7. Timm-Schinner Official (JAR)', c_tm, True),
        ]
        for mname, clist, has_eva in batches:
            res_list = eval_batch_parallel(clist, sym_shuf, f_seed, has_eva, n_workers)
            for r in res_list:
                r['_fold_ref'] = res_te
            all_runs[mname].extend(res_list)

    # Mean across the 2 Real folds as display reference; per-run distances computed against each run's OWN held-out fold!
    real_mean = {k: 0.5 * (real_folds[0][1][k] + real_folds[1][1][k]) for k in real_folds[0][1].keys()}
    real_diff = {k: abs(real_folds[0][1][k] - real_folds[1][1][k]) for k in real_folds[0][1].keys()}

    entries = [('0. Real Voynich (2-Fold Mean)', [real_folds[0][1], real_folds[1][1]], True)] + [
        (mname, all_runs[mname], is_v) for mname, is_v in model_specs
    ]

    def fmt(v, w, spec):
        return f"{'N/A':>{w}}" if math.isnan(v) else f"{v:{spec}}"

    print(f"\n[4.1] 2-FOLD BLOCK-CV METRICS (Mean across both held-out folds; {2*n_seeds_per_fold} runs/model)")
    h1 = f"  {'Model':<40} | {'Types':>5} | {'h2':>5} | {'Heaps':>5} | {'L_TVD':>6} | {'TF2_Z':>6} | {'WrapMI':>8} | {'WF_d1':>7} | {'WF_d3':>7} | {'WF_d10':>7} | {'Lev1L':>5}"
    print(h1)
    print("  " + "-" * (len(h1) - 2))
    for name, runs, _ in entries:
        m = lambda k: mean_ci95([r[k] for r in runs])[0]
        print(
            f"  {name:<40} | {m('types'):5.0f} | {m('h2_char'):5.3f} | {m('heaps_beta'):5.3f} | "
            f"{m('line_init_tvd'):6.4f} | {m('tf2_folio_z'):+6.2f} | {fmt(m('wrap_core_mi_exc'), 8, '+8.5f')} | "
            f"{fmt(m('nonid_wf_d1_exc'), 7, '+7.4f')} | {fmt(m('nonid_wf_d3_exc'), 7, '+7.4f')} | "
            f"{fmt(m('nonid_wf_d10_exc'), 7, '+7.4f')} | {fmt(m('lev1_wf_d1_lift'), 5, '5.2f')}"
        )
    print(
        f"  {'  (Real Fold0 vs Fold1 |diff|)':<40} | {real_diff['types']:5.0f} | {real_diff['h2_char']:5.3f} | "
        f"{real_diff['heaps_beta']:5.3f} | {real_diff['line_init_tvd']:6.4f} | {real_diff['tf2_folio_z']:6.2f} | "
        f"{real_diff['wrap_core_mi_exc']:8.5f} | {real_diff['nonid_wf_d1_exc']:7.4f} | "
        f"{real_diff['nonid_wf_d3_exc']:7.4f} | {real_diff['nonid_wf_d10_exc']:7.4f} | {real_diff['lev1_wf_d1_lift']:5.2f}"
    )

    print(f"\n[4.2] WITHIN-LINE & WRAP VOYNICH-SCRIPT RULES (2-Fold Block-CV)")
    h2 = f"  {'Model':<40} | {'y->qo_lOR':>9} | {'Wrap_y2qo':>9} | {'CoreMI_E':>8} | {'ch/sh_R':>7}"
    print(h2)
    print("  " + "-" * (len(h2) - 2))
    for name, runs, _ in entries:
        m = lambda k: mean_ci95([r[k] for r in runs])[0]
        print(
            f"  {name:<40} | {fmt(m('y_to_qo_logOR'), 9, '+9.3f')} | {fmt(m('wrap_y2qo_logOR'), 9, '+9.3f')} | "
            f"{fmt(m('core_mi_int_exc'), 8, '+8.5f')} | {fmt(m('chsh_ratio'), 7, '7.3f')}"
        )

    # 4-Method Distance Robustness Check (computed on model means vs held-out fold refs)
    model_means = {name: {k: mean_ci95([r[k] for r in runs])[0] for k in VOY_V47} for name, runs, _ in entries}

    def build_scales(keys, eva_only=False, excl_timm=False, use_mad=False):
        scales = {}
        for k in keys:
            vals = [
                model_means[n][k]
                for n, _, iv in entries
                if n != '0. Real Voynich (2-Fold Mean)'
                and (not eva_only or iv)
                and (not excl_timm or 'Timm' not in n)
                and not math.isnan(model_means[n][k])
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
            sq = 0.0
            ok = True
            for k in keys:
                if math.isnan(r[k]) or math.isnan(ref[k]):
                    ok = False
                    break
                sq += ((r[k] - ref[k]) / scales[k]) ** 2
            ds.append(math.sqrt(sq / len(keys)) if ok else float('nan'))
        return mean_ci95(ds)

    def calc_mean_rank(keys, eva_only=False):
        cands = [n for n, _, iv in entries if n != '0. Real Voynich (2-Fold Mean)' and (not eva_only or iv)]
        rk_sum = Counter()
        for k in keys:
            errs = sorted((abs(model_means[n][k] - real_mean[k]), n) for n in cands)
            for idx, (_, n) in enumerate(errs):
                rk_sum[n] += (idx + 1)
        return {n: rk_sum[n] / len(keys) for n in cands}

    # Real Fold0 vs Fold1 self-distance floor
    def real_self_dist(keys, scales):
        f0, f1 = real_folds[0][1], real_folds[1][1]
        return math.sqrt(sum(((f0[k] - f1[k]) / scales[k]) ** 2 for k in keys) / len(keys))

    u_sd = build_scales(UNIV_V47, eva_only=False, excl_timm=False, use_mad=False)
    u_mad = build_scales(UNIV_V47, eva_only=False, excl_timm=False, use_mad=True)
    u_notimm = build_scales(UNIV_V47, eva_only=False, excl_timm=True, use_mad=False)
    u_rk = calc_mean_rank(UNIV_V47, eva_only=False)

    v_sd = build_scales(VOY_V47, eva_only=True, excl_timm=False, use_mad=False)
    v_mad = build_scales(VOY_V47, eva_only=True, excl_timm=False, use_mad=True)
    v_notimm = build_scales(VOY_V47, eva_only=True, excl_timm=True, use_mad=False)
    v_rk = calc_mean_rank(VOY_V47, eva_only=True)

    print(f"\n[4.3] COMPOSITE DISTANCE ROBUSTNESS CHECK (UNIV 7 metrics: {', '.join(UNIV_V47)})")
    print(f"  Real Fold0<->Fold1 Natural Floor: D_SD={real_self_dist(UNIV_V47, u_sd):.3f} | D_MAD={real_self_dist(UNIV_V47, u_mad):.3f} | D_NoTimm={real_self_dist(UNIV_V47, u_notimm):.3f}")
    print(f"  {'Model':<40} | {'D_SD (±95%CI)':>16} | {'D_MAD (±95%CI)':>16} | {'D_NoTimm':>10} | {'MeanRank':>8}")
    print("  " + "-" * 102)
    for name, runs, _ in entries[1:]:
        d1, c1 = calc_dist_runs(runs, UNIV_V47, u_sd)
        d2, c2 = calc_dist_runs(runs, UNIV_V47, u_mad)
        d3, _ = calc_dist_runs(runs, UNIV_V47, u_notimm)
        print(f"  {name:<40} | {d1:6.3f} ± {c1:5.3f}   | {d2:6.3f} ± {c2:5.3f}   | {d3:10.3f} | {u_rk[name]:8.2f}")

    print(f"\n[4.4] COMPOSITE DISTANCE ROBUSTNESS CHECK (VOY 11 metrics: UNIV + y->qo, CoreMI, ch/sh, Wrap_y2qo)")
    print(f"  Real Fold0<->Fold1 Natural Floor: D_SD={real_self_dist(VOY_V47, v_sd):.3f} | D_MAD={real_self_dist(VOY_V47, v_mad):.3f} | D_NoTimm={real_self_dist(VOY_V47, v_notimm):.3f}")
    print(f"  {'Model':<40} | {'D_SD (±95%CI)':>16} | {'D_MAD (±95%CI)':>16} | {'D_NoTimm':>10} | {'MeanRank':>8}")
    print("  " + "-" * 102)
    for name, runs, is_v in entries[1:]:
        if not is_v:
            continue
        d1, c1 = calc_dist_runs(runs, VOY_V47, v_sd)
        d2, c2 = calc_dist_runs(runs, VOY_V47, v_mad)
        d3, _ = calc_dist_runs(runs, VOY_V47, v_notimm)
        print(f"  {name:<40} | {d1:6.3f} ± {c1:5.3f}   | {d2:6.3f} ± {c2:5.3f}   | {d3:10.3f} | {v_rk[name]:8.2f}")


def main():
    parser = argparse.ArgumentParser(description='Voynich v4.7 Peer-Review Audit & Mechanism Verification')
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shuffles', type=int, default=1000)
    parser.add_argument('--n-seeds', type=int, default=15, help='Seeds per fold (x2 folds)')
    args = parser.parse_args()

    t0 = time.time()
    print("========================================================================================")
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) v4.7 PEER-REVIEW AUDIT & MECHANISM VERIFICATION LOG")
    print("========================================================================================")
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}")
    print(f"Parameters  : SEED={args.seed} | SHUFFLES={args.shuffles} | SEEDS_PER_FOLD={args.n_seeds} (x2 folds)")
    print("========================================================================================", flush=True)

    all_lines = parse_corpus(args.filepath)
    dante_tokens, dante_verse_lines, dante_raw_1st = load_dante_single_pass('data/external/naibbe/divina_commedia.txt')
    with open('data/external/naibbe/nathist_output_ciphertext.txt', 'r', encoding='utf-8', errors='ignore') as f:
        naibbe_pub_tokens = re.findall(r'[a-z]+', f.read().lower())
    with open('data/external/timm_schinner/generated_text.txt', 'r', encoding='utf-8', errors='ignore') as f:
        timm_pub_tokens = re.findall(r'[a-z]+', ' '.join(l for l in f if not l.startswith('#')).lower())

    print(f"Loaded ZL3b-n.txt: {len(all_lines)} lines, {sum(len(l['words']) for l in all_lines)} tokens")
    print(f"Loaded Dante 1st-pass (deduped): {len(dante_verse_lines)} verse lines, {len(dante_tokens)} tokens", flush=True)

    run_part1_vertical_and_colgrad_audit(all_lines, dante_tokens, naibbe_pub_tokens, timm_pub_tokens, n_shuf=args.shuffles, seed=args.seed)
    run_part2_distance_matched_paragraph(all_lines)
    run_part3_drift_vs_timm(all_lines, dante_tokens, timm_pub_tokens, n_shuf=args.shuffles, seed=args.seed)
    run_part4_block_cv_benchmark(all_lines, dante_tokens, dante_verse_lines, dante_raw_1st, n_seeds_per_fold=args.n_seeds, seed=args.seed)

    print("\n========================================================================================")
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("========================================================================================")


if __name__ == '__main__':
    main()
