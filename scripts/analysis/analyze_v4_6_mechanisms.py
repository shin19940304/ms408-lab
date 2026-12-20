#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) v4.6 Structural Mechanism Verification Suite
============================================================================

Single reproducible script (SEED=42) covering three pre-registered analyses:

Part I: Paragraph-First-Line (<%>) & Paragraph-Boundary Anatomy
  1. Word-structure profile across 7 structural positions
     (P1_Start, P1_Mid, P1_End, P2_Start, P2_Mid, P2_End, Pend_Last) overall & by Currier A/B.
  2. Within-line sequential rules inside P1 vs P2+ (1,000 within-line interior shuffles):
     CoreMI Excess, (-y -> qo-) CMH OR, ch<->sh repulsion, k -> ch/sh, ol -> ch/sh, exact rep%.
  3. Within-folio paragraph boundary as a lexical/topic wall:
     - Adjacent line-pairs inside the SAME folio:
       SamePara (L1->L2) vs SamePara (L2+->Next) vs CrossPara (PrevEnd->NextL1)
       with Fisher exact tests on exact word & rare-word (TF 2-10) sharing.
     - Token-pair probability test (length-unbiased) on 154 multi-paragraph folios:
       P1 words reappearing in Same-Para P2+ vs Other-Para P2+ within the SAME folio
       (paired Wilcoxon signed-rank test).

Part II: Decomposition of Non-Identical Short-Range Spelling Similarity
  1. Three-level hierarchical distance-decay control (d = 1, 2, 3, 5, 10, 25, 50, 100):
     - Distant-Folio baseline (|df| >= 20)
     - Exact Folio-Weight-Matched Within-Folio shuffle baseline
     - Exact Paragraph-Weight-Matched Within-Paragraph shuffle baseline
     Decomposed into: Bigram Jaccard, Prefix match, Core match, Suffix match, and
     Edit-distance-1 (Lev==1) rate & lift. Compared against Dante, Pliny, Naibbe, Timm-Schinner.
  2. Horizontal Column Gradient vs True Vertical Line-Above Drift (P2+, interior columns only):
     - Same-column (j==k) vs Different-column (j!=k) across line lags 1, 2, >=3.
     - Exact within-paragraph line-order permutation test (1,000 shuffles) for adjacent vertical
       similarity & exact repetition, compared against Dante (Wrap & Native Verse), Naibbe, Timm.

Part III: Zero-Leakage Simultaneous-Constraint Model Benchmark (TRAIN Odd 102f -> TEST Even 102f)
  Evaluates 10 candidate/baseline models (30 seeds, 95% CI, N=15,692 matched template) on
  10 pre-registered unembedded metrics spanning all v4.4 + v4.5 constraints:
    - Universal 6 metrics (D_v46_univ):
        h2_char, heaps_beta, line_init_tvd, tf2_folio_z, wrap_core_mi_exc, nonid_wf_d1_exc
    - Voynich-script 10 metrics (D_v46_voy):
        above 6 + y_to_qo_logOR, core_mi_int_exc, chsh_logR, wrap_y2qo_logOR
    - Diagnostic extras:
        types, mean_len, lev1_wf_d1_lift, col_grad_diff
  Models:
    0. Real Voynich (TEST, Even 102f)
    1a. Natural Italian (Dante, Continuous Wrap)
    1b. Natural Italian (Dante, Native Verse Lines — tests 1-line-per-clause natural language)
    2a. Word-Preserving 1-to-1 Cipher (Dante -> Voynich TRAIN vocab)
    2b. Morphology-Preserving Cipher (Dante Stem+Ending -> Voynich TRAIN Core+Suffix)
    3. Line-Reset Markov (v4.4 Baseline, TRAIN-only)
    4. Pos+Topic Line-Reset Markov (Candidate B1, TRAIN-only, no local mutation)
    5. B1 + Mild Local Variant Drift (Candidate B2, TRAIN-only, ablation +1 mechanism)
    6. Naibbe v2 Official (Greshko 2025, Dante 30s)
    7. Timm & Schinner Official (2020 JAR, 30s)

Usage:
    python3 analyze_v4_6_mechanisms.py ZL3b-n.txt [--seed 42] [--n-seeds 30] [--shuffles 1000]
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
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import numpy as np
import scipy
from scipy.stats import fisher_exact, wilcoxon, t as student_t

from analyze_core_mi_anatomy import parse_corpus, get_core, mi_plugin_and_mm_fast
from analyze_line_wrap_and_decay import cmh_binary
from benchmark_route_b_v2 import (
    map_tokens_to_template,
    truncate_template,
    word_char_bigrams,
    compute_h2_char,
    compute_heaps_beta,
    compute_line_init_tvd,
    compute_tf2_folio_z,
    compute_y_to_qo_logOR,
    compute_core_mi_and_anatomy,
    decompose_pcs,
    fit_train_models,
    gen_markov_1st,
    load_naibbe_module,
    gen_naibbe_dante,
    run_single_timm_jar,
    mean_ci95,
)


# =============================================================================
# SHARED HELPERS
# =============================================================================
def strip_accents_ascii(s: str) -> str:
    return unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode('ascii')


def load_dante_single_pass(path: str):
    """
    Load the first complete pass of Dante's Divina Commedia (lines before the
    duplicate second copy starting at the second 'INFERNO').
    Returns:
      - flat_tokens: list[str]
      - verse_lines: list[(para_id, list[str])] preserving authentic tercet lines
      - raw_lines_1st: list[str] for Naibbe encryption
    """
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        raw_all = f.readlines()

    # Stop at the duplicate second INFERNO marker (verified around line 19,245)
    raw_1st = []
    seen_end = False
    for idx, line in enumerate(raw_all):
        if idx > 1000 and 'INFERNO' in line:
            before = line.split('INFERNO')[0]
            if before.strip():
                raw_1st.append(before + '\n')
            seen_end = True
            break
        raw_1st.append(line)

    verse_lines = []
    flat_tokens = []
    para_id = 0
    in_para = False
    for line in raw_1st:
        s = line.strip()
        if not s:
            if in_para:
                para_id += 1
                in_para = False
            continue
        if s.isupper() or s.startswith('Canto ') or s in ('Inferno', 'Purgatorio', 'Paradiso'):
            continue
        clean_s = strip_accents_ascii(s).lower()
        ws = re.findall(r'[a-z]+', clean_s)
        if ws:
            flat_tokens.extend(ws)
            if len(ws) >= 2:
                verse_lines.append((para_id, ws))
                in_para = True
    return flat_tokens, verse_lines, raw_1st


def is_lev1(a: str, b: str) -> bool:
    """Fast exact check whether Levenshtein edit distance between a and b is exactly 1."""
    la, lb = len(a), len(b)
    if a == b or abs(la - lb) > 1:
        return False
    if la == lb:
        diff = 0
        for x, y in zip(a, b):
            if x != y:
                diff += 1
                if diff > 1:
                    return False
        return diff == 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diff = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diff += 1
            if diff > 1:
                return False
            j += 1
    return True


def sim_bg(s1: frozenset, s2: frozenset) -> float:
    u = len(s1 | s2)
    return len(s1 & s2) / u if u else 0.0


def build_word_pair_cache(words_iter):
    """Map unique words to integer IDs with precomputed bigram sets & (p, c, s)."""
    w2id = {}
    id2w = []
    id2bg = []
    id2pcs = []
    for w in words_iter:
        if w not in w2id:
            w2id[w] = len(id2w)
            id2w.append(w)
            id2bg.append(word_char_bigrams(w))
            id2pcs.append(decompose_pcs(w))
    return w2id, id2w, id2bg, id2pcs


# =============================================================================
# PART I: PARAGRAPH FIRST LINE (<%>) & PARAGRAPH BOUNDARY ANATOMY
# =============================================================================
def run_part1_paragraph_anatomy(all_lines, n_shuf: int, seed: int):
    print("\n========================================================================================")
    print("PART I: PARAGRAPH-FIRST-LINE (<%>) & PARAGRAPH-BOUNDARY ANATOMY")
    print("========================================================================================", flush=True)

    paras = defaultdict(list)
    for ln in all_lines:
        paras[ln['para_id']].append(ln)

    # 1.1 Position Profile
    def print_pos_profile(sub_lines, title):
        sub_paras = defaultdict(list)
        for ln in sub_lines:
            sub_paras[ln['para_id']].append(ln)
        buckets = defaultdict(list)
        for pid, pls in sub_paras.items():
            for li, ln in enumerate(pls):
                ws = ln['words']
                for wi, w in enumerate(ws):
                    if li == 0:
                        if wi == 0:
                            buckets['P1_Start'].append(w)
                        elif wi == len(ws) - 1:
                            buckets['P1_End'].append(w)
                        else:
                            buckets['P1_Mid'].append(w)
                    else:
                        if wi == 0:
                            buckets['P2_Start'].append(w)
                        elif wi == len(ws) - 1:
                            if li == len(pls) - 1:
                                buckets['Pend_Last'].append(w)
                            else:
                                buckets['P2_End'].append(w)
                        else:
                            buckets['P2_Mid'].append(w)

        print(f"\n[1.1] Word-Structure Profile by Paragraph Position — {title}")
        hdr = f"  {'Position':<11} | {'N':>6} | {'MeanL':>5} | {'p/f_in%':>7} | {'gal_in%':>7} | {'gal_any%':>8} | {'qo-%':>6} | {'o/y-%':>6} | {'-y%':>6} | {'-m%':>6}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for k in ['P1_Start', 'P1_Mid', 'P1_End', 'P2_Start', 'P2_Mid', 'P2_End', 'Pend_Last']:
            ws = buckets[k]
            if not ws:
                continue
            n = len(ws)
            ml = float(np.mean([len(w) for w in ws]))
            pf_in = 100.0 * float(np.mean([w[0] in 'pf' for w in ws]))
            gal_in = 100.0 * float(np.mean([w[0] in 'pfkt' for w in ws]))
            gal_any = 100.0 * float(np.mean([any(c in 'pfkt' for c in w) for w in ws]))
            qo = 100.0 * float(np.mean([w.startswith('qo') for w in ws]))
            oy = 100.0 * float(np.mean([w[0] in 'oy' for w in ws]))
            ey = 100.0 * float(np.mean([w.endswith('y') for w in ws]))
            em = 100.0 * float(np.mean([w.endswith('m') for w in ws]))
            print(f"  {k:<11} | {n:6d} | {ml:5.2f} | {pf_in:6.2f}% | {gal_in:6.2f}% | {gal_any:7.2f}% | {qo:5.2f}% | {oy:5.2f}% | {ey:5.2f}% | {em:5.2f}%")

    print_pos_profile(all_lines, "ALL (707 paragraphs, 31,893 tokens)")
    print_pos_profile([l for l in all_lines if l['lang'] == 'A'], "Currier Language A")
    print_pos_profile([l for l in all_lines if l['lang'] == 'B'], "Currier Language B")

    # 1.2 Within-Line Sequential Rules in P1 vs P2+ (1,000 Within-Line Interior Shuffles)
    print(f"\n[1.2] Within-Line Sequential Rules: Paragraph Line 1 (P1) vs Line 2+ (P2+) ({n_shuf} within-line shuffles)")
    all_cores = [c for ln in all_lines for c in ln['cores']]
    top20 = [c for c, _ in Counter(all_cores).most_common(20)]
    c2id = {c: i for i, c in enumerate(top20)}
    K = 21

    p1_lines, p2_lines = [], []
    seen_p = set()
    for ln in all_lines:
        if ln['para_id'] not in seen_p:
            seen_p.add(ln['para_id'])
            p1_lines.append(ln)
        else:
            p2_lines.append(ln)

    def eval_within_line_subset(sub_lines, interior_only: bool, rng):
        flat_c, flat_g, flat_w, left, right = [], [], [], [], []
        cmh_triples = []
        pos = 0
        for gi, ln in enumerate(sub_lines):
            ws = ln['words']
            cs = [c2id.get(c, 20) for c in ln['cores']]
            if interior_only:
                if len(ws) < 4:
                    continue
                ws = ws[1:-1]
                cs = cs[1:-1]
            else:
                if len(ws) < 2:
                    continue
            for j in range(len(ws)):
                flat_c.append(cs[j])
                flat_g.append(gi)
                flat_w.append(ws[j])
                if j + 1 < len(ws):
                    left.append(pos + j)
                    right.append(pos + j + 1)
                    cmh_triples.append((ln['folio'], ws[j].endswith('y'), ws[j + 1].startswith('qo')))
            pos += len(ws)

        fc = np.array(flat_c, dtype=np.int32)
        fg = np.array(flat_g, dtype=np.float64)
        left_a = np.array(left, dtype=np.int32)
        right_a = np.array(right, dtype=np.int32)
        n_pairs = len(left_a)

        _, r_mm, _ = mi_plugin_and_mm_fast(fc[left_a], fc[right_a], K)
        idx_ch, idx_sh, idx_k, idx_ol = c2id.get('ch'), c2id.get('sh'), c2id.get('k'), c2id.get('ol')

        def count_pat(a, b):
            chsh = int(np.sum(((a == idx_ch) & (b == idx_sh)) | ((a == idx_sh) & (b == idx_ch))))
            k_cs = int(np.sum((a == idx_k) & ((b == idx_ch) | (b == idx_sh))))
            ol_cs = int(np.sum((a == idx_ol) & ((b == idx_ch) | (b == idx_sh))))
            cs_ol = int(np.sum(((a == idx_ch) | (a == idx_sh)) & (b == idx_ol)))
            return chsh, k_cs, ol_cs, cs_ol

        obs_chsh, obs_k, obs_ol, obs_rev_ol = count_pat(fc[left_a], fc[right_a])
        rep_real = 100.0 * float(np.mean([flat_w[i] == flat_w[j] for i, j in zip(left, right)]))

        s_mm = np.empty(n_shuf)
        s_chsh = np.empty(n_shuf)
        s_k = np.empty(n_shuf)
        s_ol = np.empty(n_shuf)
        for t in range(n_shuf):
            order = np.argsort(fg + rng.random(len(fc)))
            sc = fc[order]
            a, b = sc[left_a], sc[right_a]
            _, s_mm[t], _ = mi_plugin_and_mm_fast(a, b, K)
            s_chsh[t], s_k[t], s_ol[t], _ = count_pat(a, b)

        exc_mm = r_mm - float(np.mean(s_mm))
        sd_mm = float(np.std(s_mm, ddof=1)) or 1e-12
        z_mm = exc_mm / sd_mm
        p_mm = (int(np.sum(s_mm >= r_mm)) + 1) / (n_shuf + 1)
        chsh_r = obs_chsh / float(np.mean(s_chsh)) if np.mean(s_chsh) > 0 else float('nan')
        k_r = obs_k / float(np.mean(s_k)) if np.mean(s_k) > 0 else float('nan')
        ol_r = obs_ol / float(np.mean(s_ol)) if np.mean(s_ol) > 0 else float('nan')
        or_cmh, ci_lo, ci_hi, p_cmh = cmh_binary(cmh_triples)
        return {
            'n': n_pairs, 'r_mm': r_mm, 'exc_mm': exc_mm, 'z_mm': z_mm, 'p_mm': p_mm,
            'or_cmh': or_cmh, 'ci_lo': ci_lo, 'ci_hi': ci_hi, 'p_cmh': p_cmh,
            'chsh_r': chsh_r, 'k_r': k_r, 'ol_r': ol_r, 'obs_ol': obs_ol, 'obs_rev_ol': obs_rev_ol,
            'rep_pct': rep_real,
        }

    rng1 = np.random.default_rng(seed)
    hdr = f"  {'Subset':<24} | {'n_pair':>6} | {'CoreMI_E':>8} | {'Z_MI':>6} | {'p_MI':>6} | {'y->qo CMH OR [95% CI]':>23} | {'ch/sh':>5} | {'k->cs':>5} | {'ol->cs(rev)':>11} | {'Rep%':>5}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for lbl, sub, inter in [
        ('P1 (All within-line)', p1_lines, False),
        ('P2+ (All within-line)', p2_lines, False),
        ('P1 (Interior only)', p1_lines, True),
        ('P2+ (Interior only)', p2_lines, True),
        ('P1 Lang B (Interior)', [l for l in p1_lines if l['lang'] == 'B'], True),
        ('P2+ Lang B (Interior)', [l for l in p2_lines if l['lang'] == 'B'], True),
    ]:
        r = eval_within_line_subset(sub, inter, rng1)
        ci_s = f"{r['or_cmh']:5.2f} [{r['ci_lo']:4.2f}-{r['ci_hi']:4.2f}]"
        ol_s = f"{r['obs_ol']:3d}/{r['obs_rev_ol']:<3d}({r['ol_r']:.2f})"
        print(f"  {lbl:<24} | {r['n']:6d} | {r['exc_mm']:+8.5f} | {r['z_mm']:+6.2f} | {r['p_mm']:6.4f} | {ci_s:>23} | {r['chsh_r']:5.3f} | {r['k_r']:5.3f} | {ol_s:>11} | {r['rep_pct']:4.2f}%")

    # 1.3 Paragraph Boundary as Topic Wall: Adjacent Line Pairs Within Same Folio
    print("\n[1.3] Adjacent Line-Pair Comparison Within the SAME Folio (Physical Distance = 1 Line)")
    all_wc = Counter(w for ln in all_lines for w in ln['words'])
    rare_set = {w for w, c in all_wc.items() if 2 <= c <= 10}

    p_line_idx = []
    cur_p = None
    idx = 0
    for ln in all_lines:
        if ln['para_id'] != cur_p:
            cur_p = ln['para_id']
            idx = 0
        else:
            idx += 1
        p_line_idx.append(idx)

    p1_p2, p2_p3, cross_para = [], [], []
    for i in range(len(all_lines) - 1):
        a, b = all_lines[i], all_lines[i + 1]
        if a['folio'] != b['folio']:
            continue
        if a['para_id'] == b['para_id']:
            if p_line_idx[i] == 0:
                p1_p2.append((a, b))
            else:
                p2_p3.append((a, b))
        else:
            cross_para.append((a, b))

    def adj_line_pair_stats(lp_list):
        tot = eq_all = rare_p = eq_rare = nonid_n = l1_sum = 0
        bg_sum = 0.0
        for l1, l2 in lp_list:
            ws1, ws2 = l1['words'], l2['words']
            bg1 = [word_char_bigrams(w) for w in ws1]
            bg2 = [word_char_bigrams(w) for w in ws2]
            for i, w1 in enumerate(ws1):
                r1 = w1 in rare_set
                for j, w2 in enumerate(ws2):
                    tot += 1
                    if w1 == w2:
                        eq_all += 1
                        if r1:
                            eq_rare += 1
                    else:
                        nonid_n += 1
                        bg_sum += sim_bg(bg1[i], bg2[j])
                        if is_lev1(w1, w2):
                            l1_sum += 1
                    if r1 and (w2 in rare_set):
                        rare_p += 1
        return {
            'n_lp': len(lp_list), 'tot': tot, 'eq_all': eq_all,
            'rare_p': rare_p, 'eq_rare': eq_rare,
            'nonid_n': nonid_n, 'bg': bg_sum / nonid_n if nonid_n else 0.0,
            'l1': l1_sum, 'l1_pct': 100.0 * l1_sum / nonid_n if nonid_n else 0.0,
        }

    st_p1p2 = adj_line_pair_stats(p1_p2)
    st_p2p3 = adj_line_pair_stats(p2_p3)
    st_xpara = adj_line_pair_stats(cross_para)

    print(f"  {'Adjacent Line Type':<22} | {'n_lines':>7} | {'All Pairs':>9} | {'ExactEq (rate)':>16} | {'RarePairs':>9} | {'RareEq (rate)':>15} | {'NonId_BG':>8} | {'Lev1%':>6}")
    print("  " + "-" * 108)
    for lbl, st in [('SamePara L1 -> L2', st_p1p2), ('SamePara L2+ -> Next', st_p2p3), ('CrossPara End -> L1', st_xpara)]:
        eq_r = 100.0 * st['eq_all'] / st['tot']
        req_r = 100.0 * st['eq_rare'] / st['rare_p'] if st['rare_p'] else 0.0
        print(f"  {lbl:<22} | {st['n_lp']:7d} | {st['tot']:9d} | {st['eq_all']:4d} ({eq_r:6.3f}%) | {st['rare_p']:9d} | {st['eq_rare']:3d} ({req_r:6.3f}%) | {st['bg']:8.4f} | {st['l1_pct']:5.2f}%")

    # Exact Fisher tests comparing SamePara L1->L2 vs CrossPara End->L1, and SamePara L2+ vs CrossPara
    or_all_1, p_all_1 = fisher_exact([[st_p1p2['eq_all'], st_p1p2['tot'] - st_p1p2['eq_all']],
                                      [st_xpara['eq_all'], st_xpara['tot'] - st_xpara['eq_all']]])
    or_rare_1, p_rare_1 = fisher_exact([[st_p1p2['eq_rare'], st_p1p2['rare_p'] - st_p1p2['eq_rare']],
                                        [st_xpara['eq_rare'], st_xpara['rare_p'] - st_xpara['eq_rare']]])
    or_all_2, p_all_2 = fisher_exact([[st_p2p3['eq_all'], st_p2p3['tot'] - st_p2p3['eq_all']],
                                      [st_xpara['eq_all'], st_xpara['tot'] - st_xpara['eq_all']]])
    or_rare_2, p_rare_2 = fisher_exact([[st_p2p3['eq_rare'], st_p2p3['rare_p'] - st_p2p3['eq_rare']],
                                        [st_xpara['eq_rare'], st_xpara['rare_p'] - st_xpara['eq_rare']]])
    print(f"  Fisher Exact (SamePara L1->L2 vs CrossPara End->L1): AllEq OR={or_all_1:.2f} (p={p_all_1:.2e}) | RareEq OR={or_rare_1:.2f} (p={p_rare_1:.2e})")
    print(f"  Fisher Exact (SamePara L2+    vs CrossPara End->L1): AllEq OR={or_all_2:.2f} (p={p_all_2:.2e}) | RareEq OR={or_rare_2:.2f} (p={p_rare_2:.2e})")

    # 1.4 Token-Pair Unbiased Topic Test: P1 -> SamePara P2+ vs P1 -> OtherPara P2+ (Within SAME Folio)
    print("\n[1.4] Paragraph-Level Topic Cohesion (Length-Unbiased Token-Pair Probability Within SAME Folio, 154 Multi-Para Folios)")
    by_fol_para = defaultdict(lambda: defaultdict(list))
    for ln in all_lines:
        by_fol_para[ln['folio']][ln['para_id']].append(ln)

    fol_same_all, fol_diff_all = [], []
    fol_same_rare, fol_diff_rare = [], []
    fol_same_bg, fol_diff_bg = [], []
    tot_same_eq = tot_same_n = tot_diff_eq = tot_diff_n = 0
    tot_same_req = tot_same_rn = tot_diff_req = tot_diff_rn = 0

    for fol, pdict in by_fol_para.items():
        if len(pdict) < 2:
            continue
        pids = list(pdict.keys())
        p1_ws = {pid: pdict[pid][0]['words'] for pid in pids}
        p2_ws = {pid: [w for ln in pdict[pid][1:] for w in ln['words']] for pid in pids}
        p1_bgs = {pid: [word_char_bigrams(w) for w in p1_ws[pid]] for pid in pids}
        p2_bgs = {pid: [word_char_bigrams(w) for w in p2_ws[pid]] for pid in pids}

        sa_eq = sa_n = da_eq = da_n = 0
        sr_eq = sr_n = dr_eq = dr_n = 0
        sb_sum = sb_n = db_sum = db_n = 0.0

        for pid in pids:
            w1s, b1s = p1_ws[pid], p1_bgs[pid]
            if not w1s or not p2_ws[pid]:
                continue
            # Same paragraph P2+
            for i, w1 in enumerate(w1s):
                r1 = w1 in rare_set
                for j, w2 in enumerate(p2_ws[pid]):
                    sa_n += 1
                    if w1 == w2:
                        sa_eq += 1
                        if r1:
                            sr_eq += 1
                    else:
                        sb_sum += sim_bg(b1s[i], p2_bgs[pid][j])
                        sb_n += 1
                    if r1 and (w2 in rare_set):
                        sr_n += 1
            # Other paragraphs P2+ in SAME folio
            for qid in pids:
                if qid == pid or not p2_ws[qid]:
                    continue
                for i, w1 in enumerate(w1s):
                    r1 = w1 in rare_set
                    for j, w2 in enumerate(p2_ws[qid]):
                        da_n += 1
                        if w1 == w2:
                            da_eq += 1
                            if r1:
                                dr_eq += 1
                        else:
                            db_sum += sim_bg(b1s[i], p2_bgs[qid][j])
                            db_n += 1
                        if r1 and (w2 in rare_set):
                            dr_n += 1

        if sa_n > 0 and da_n > 0:
            fol_same_all.append(sa_eq / sa_n)
            fol_diff_all.append(da_eq / da_n)
            fol_same_bg.append(sb_sum / sb_n)
            fol_diff_bg.append(db_sum / db_n)
            tot_same_eq += sa_eq; tot_same_n += sa_n
            tot_diff_eq += da_eq; tot_diff_n += da_n
        if sr_n > 0 and dr_n > 0:
            fol_same_rare.append(sr_eq / sr_n)
            fol_diff_rare.append(dr_eq / dr_n)
            tot_same_req += sr_eq; tot_same_rn += sr_n
            tot_diff_req += dr_eq; tot_diff_rn += dr_n

    _, p_wil_all = wilcoxon(fol_same_all, fol_diff_all)
    _, p_wil_bg = wilcoxon(fol_same_bg, fol_diff_bg)
    diff_rare_nz = [a - b for a, b in zip(fol_same_rare, fol_diff_rare) if a != b]
    p_wil_rare = float(wilcoxon(diff_rare_nz).pvalue) if len(diff_rare_nz) >= 5 else float('nan')
    or_p_all, p_f_all = fisher_exact([[tot_same_eq, tot_same_n - tot_same_eq], [tot_diff_eq, tot_diff_n - tot_diff_eq]])
    or_p_rare, p_f_rare = fisher_exact([[tot_same_req, tot_same_rn - tot_same_req], [tot_diff_req, tot_diff_rn - tot_diff_req]])

    print(f"  Paired Folio Means (n={len(fol_same_all)} folios):")
    print(f"    All-word  P(w_P1 == w_P2+) : SamePara={100*np.mean(fol_same_all):.3f}% vs OtherPara={100*np.mean(fol_diff_all):.3f}% | Wilcoxon p={p_wil_all:.3e} | Pooled Fisher OR={or_p_all:.2f} (p={p_f_all:.2e})")
    print(f"    Rare-word P(w_P1 == w_P2+) : SamePara={100*np.mean(fol_same_rare):.3f}% vs OtherPara={100*np.mean(fol_diff_rare):.3f}% (n={len(fol_same_rare)}) | Wilcoxon p={p_wil_rare:.3e} | Pooled Fisher OR={or_p_rare:.2f} (p={p_f_rare:.2e})")
    print(f"    NonId_BG  (P1 vs P2+)      : SamePara={np.mean(fol_same_bg):.5f} vs OtherPara={np.mean(fol_diff_bg):.5f} (diff={np.mean(fol_same_bg)-np.mean(fol_diff_bg):+.5f}) | Wilcoxon p={p_wil_bg:.3e}")


# =============================================================================
# PART II: DECOMPOSITION OF NON-IDENTICAL SPELLING SIMILARITY & VERTICAL DRIFT
# =============================================================================
def compute_nonid_within_group_decay(lines, group_key: str, dists, n_shuf: int, seed: int):
    """
    Exact group-weight-matched within-group (folio or para_id) non-identical similarity decay.
    Vectorized with scipy.sparse for exact bigram Jaccard and bitmask pre-filtering for exact Lev==1.
    Returns dict[d] -> stats dict.
    """
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(seed)
    all_w = [w for ln in lines for w in ln['words']]
    w2id, id2w, id2bg, id2pcs = build_word_pair_cache(all_w)
    V = len(id2w)

    # Build sparse binary matrix M (V x B) for word character bigrams
    bg2col = {}
    rows, cols = [], []
    bg_lens = np.empty(V, dtype=np.float64)
    w_lens = np.empty(V, dtype=np.int32)
    w_masks = np.zeros(V, dtype=np.uint32)
    p2id, c2id, s2id = {'': 0}, {}, {'': 0}
    p_arr = np.empty(V, dtype=np.int32)
    c_arr = np.empty(V, dtype=np.int32)
    s_arr = np.empty(V, dtype=np.int32)

    for wid, (w, bgs, (p, c, s)) in enumerate(zip(id2w, id2bg, id2pcs)):
        bg_lens[wid] = len(bgs)
        w_lens[wid] = len(w)
        mask = 0
        for ch in w:
            oc = ord(ch) - 97
            if 0 <= oc < 26:
                mask |= (1 << oc)
        w_masks[wid] = mask
        p_arr[wid] = p2id.setdefault(p, len(p2id))
        c_arr[wid] = c2id.setdefault(c, len(c2id))
        s_arr[wid] = s2id.setdefault(s, len(s2id))
        for bg in bgs:
            col = bg2col.get(bg)
            if col is None:
                col = len(bg2col)
                bg2col[bg] = col
            rows.append(wid)
            cols.append(col)

    M = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(V, max(1, len(bg2col))))

    groups = defaultdict(list)
    for ln in lines:
        g = ln[group_key]
        for w in ln['words']:
            groups[g].append(w2id[w])
    group_arrs = [np.array(v, dtype=np.int32) for v in groups.values() if len(v) > 1]

    l1_cache = {}

    def eval_pairs_fast(arr_a: np.ndarray, arr_b: np.ndarray):
        neq = (arr_a != arr_b)
        a = arr_a[neq]
        b = arr_b[neq]
        n = len(a)
        if n == 0:
            return 0, 0.0, 0.0, 0.0, 0.0, 0.0

        # Exact vectorized bigram Jaccard: |A & B| / (|A| + |B| - |A & B|)
        inter = np.asarray(M[a].multiply(M[b]).sum(axis=1)).ravel().astype(np.float64)
        union = bg_lens[a] + bg_lens[b] - inter
        bg_mean = float(np.mean(np.where(union > 0, inter / union, 0.0)))

        # Exact vectorized prefix / core / suffix match
        pa, pb = p_arr[a], p_arr[b]
        sa, sb = s_arr[a], s_arr[b]
        p_mean = float(np.mean((pa == pb) & (pa != 0)))
        c_mean = float(np.mean(c_arr[a] == c_arr[b]))
        s_mean = float(np.mean((sa == sb) & (sa != 0)))

        # Exact Lev==1 with fast length + 2-bit popcount prefilter
        len_ok = np.abs(w_lens[a] - w_lens[b]) <= 1
        xor = w_masks[a] ^ w_masks[b]
        # Necessary condition for Lev==1: at most 2 distinct char bits differ (one removed, one added)
        # x & (x-1) clears lowest bit; applying twice == 0 means popcount <= 2
        pop_le2 = ((xor & (xor - np.uint32(1))) & ((xor & (xor - np.uint32(1))) - np.uint32(1))) == 0
        cand_idx = np.nonzero(len_ok & pop_le2)[0]
        l1_cnt = 0
        for idx in cand_idx.tolist():
            x = int(a[idx])
            y = int(b[idx])
            key = (x, y) if x < y else (y, x)
            v = l1_cache.get(key)
            if v is None:
                v = 1 if is_lev1(id2w[x], id2w[y]) else 0
                l1_cache[key] = v
            l1_cnt += v
        return n, bg_mean, p_mean, c_mean, s_mean, l1_cnt / n

    results = {}
    for d in dists:
        obs_a, obs_b = [], []
        active_groups = []
        for arr in group_arrs:
            if len(arr) > d:
                active_groups.append(arr)
                obs_a.append(arr[:-d])
                obs_b.append(arr[d:])
        if not obs_a:
            continue
        oa = np.concatenate(obs_a)
        ob = np.concatenate(obs_b)
        n_obs, o_bg, o_p, o_c, o_s, o_l1 = eval_pairs_fast(oa, ob)

        shuf_bg = np.empty(n_shuf)
        shuf_p = np.empty(n_shuf)
        shuf_c = np.empty(n_shuf)
        shuf_s = np.empty(n_shuf)
        shuf_l1 = np.empty(n_shuf)
        for t in range(n_shuf):
            sa_list, sb_list = [], []
            for arr in active_groups:
                perm = rng.permutation(arr)
                sa_list.append(perm[:-d])
                sb_list.append(perm[d:])
            _, shuf_bg[t], shuf_p[t], shuf_c[t], shuf_s[t], shuf_l1[t] = eval_pairs_fast(
                np.concatenate(sa_list), np.concatenate(sb_list)
            )
        e_bg = float(np.mean(shuf_bg))
        sd_bg = float(np.std(shuf_bg, ddof=1)) or 1e-12
        e_l1 = float(np.mean(shuf_l1))
        sd_l1 = float(np.std(shuf_l1, ddof=1)) or 1e-12
        results[d] = {
            'n': n_obs,
            'obs_bg': o_bg, 'exp_bg': e_bg, 'exc_bg': o_bg - e_bg,
            'z_bg': (o_bg - e_bg) / sd_bg,
            'p_bg': (int(np.sum(shuf_bg >= o_bg)) + 1) / (n_shuf + 1),
            'obs_p': o_p, 'exc_p': o_p - float(np.mean(shuf_p)),
            'obs_c': o_c, 'exc_c': o_c - float(np.mean(shuf_c)),
            'obs_s': o_s, 'exc_s': o_s - float(np.mean(shuf_s)),
            'obs_l1': o_l1, 'exp_l1': e_l1,
            'l1_lift': (o_l1 / e_l1) if e_l1 > 0 else float('nan'),
            'z_l1': (o_l1 - e_l1) / sd_l1,
        }
    return results


def compute_vertical_and_colgrad(lines, n_shuf: int, seed: int, excl_p1: bool = True):
    """
    Separate horizontal column gradient (SameCol - DiffCol at lag >= 3) from
    adjacent-line vertical drift (lag=1 SameCol vs within-paragraph line-order shuffle).
    Strictly restricted to interior words (index 1..L-2) of P2+ lines (unless excl_p1=False).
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

    # 1. Lag decomposition (lag=1, lag=2, lag>=3) on paras with >=4 target lines
    lag_stats = {}
    for lag_lbl, cond in [('lag=1', lambda d: d == 1), ('lag=2', lambda d: d == 2), ('lag>=3', lambda d: d >= 3)]:
        sc_bg = dc_bg = 0.0
        sc_n = dc_n = sc_eq = sc_tot = dc_eq = dc_tot = 0
        for pid, pls in by_para.items():
            sub = pls[1:] if excl_p1 else pls
            if len(sub) < 4:
                continue
            wlists = [[w2id[w] for w in ln['words'][1:-1]] for ln in sub]
            for i in range(len(wlists)):
                for j in range(i + 1, len(wlists)):
                    if not cond(j - i):
                        continue
                    a, b = wlists[i], wlists[j]
                    if not a or not b:
                        continue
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
        lag_stats[lag_lbl] = {
            'sc_bg': sc_bg / sc_n if sc_n else float('nan'),
            'dc_bg': dc_bg / dc_n if dc_n else float('nan'),
            'diff_bg': (sc_bg / sc_n - dc_bg / dc_n) if (sc_n and dc_n) else float('nan'),
            'sc_eq': 100.0 * sc_eq / sc_tot if sc_tot else float('nan'),
            'dc_eq': 100.0 * dc_eq / dc_tot if dc_tot else float('nan'),
            'sc_n': sc_n,
        }

    # 2. Exact within-paragraph line-order permutation test (preserves exact column j!)
    para_line_ids = []
    for pid, pls in by_para.items():
        sub = pls[1:] if excl_p1 else pls
        if len(sub) < 3:
            continue
        wlists = [[w2id[w] for w in ln['words'][1:-1]] for ln in sub]
        if sum(1 for wl in wlists if wl) >= 3:
            para_line_ids.append(wlists)

    def eval_adj_vertical(pl_list):
        tot = eq = nonid = 0
        bg_s = 0.0
        for pls in pl_list:
            for i in range(len(pls) - 1):
                a, b = pls[i], pls[i + 1]
                L = min(len(a), len(b))
                for j in range(L):
                    x, y = a[j], b[j]
                    tot += 1
                    if x == y:
                        eq += 1
                    else:
                        nonid += 1
                        bg_s += get_bg(x, y)
        return tot, (eq / tot if tot else 0.0), (bg_s / nonid if nonid else 0.0)

    n_vert, r_eq, r_bg = eval_adj_vertical(para_line_ids)
    s_eq = np.empty(n_shuf)
    s_bg = np.empty(n_shuf)
    for t in range(n_shuf):
        shuf_pl = [[pls[k] for k in rng.permutation(len(pls))] for pls in para_line_ids]
        _, s_eq[t], s_bg[t] = eval_adj_vertical(shuf_pl)

    exc_bg = r_bg - float(np.mean(s_bg))
    sd_bg = float(np.std(s_bg, ddof=1)) if n_shuf > 1 else 0.0
    sd_eq = float(np.std(s_eq, ddof=1)) if n_shuf > 1 else 0.0
    z_bg = exc_bg / sd_bg if sd_bg > 0 else float('nan')
    p_bg = (int(np.sum(s_bg >= r_bg)) + 1) / (n_shuf + 1)
    z_eq = (r_eq - float(np.mean(s_eq))) / sd_eq if sd_eq > 0 else float('nan')
    return {
        'lags': lag_stats,
        'n_vert': n_vert,
        'vert_eq_pct': 100.0 * r_eq,
        'vert_eq_shuf_pct': 100.0 * float(np.mean(s_eq)),
        'vert_eq_z': z_eq,
        'vert_bg': r_bg,
        'vert_bg_shuf': float(np.mean(s_bg)),
        'vert_bg_exc': exc_bg,
        'vert_bg_z': z_bg,
        'vert_bg_p': p_bg,
    }


def make_dante_verse_corpus(verse_lines, target_tokens: int, start_line: int, fol_size: int = 20):
    """Slice authentic Dante tercet lines into a matched-token corpus with native line & tercet boundaries."""
    out = []
    tot = 0
    idx = start_line
    line_in_fol = 0
    fol_id = 0
    while tot < target_tokens and idx < len(verse_lines):
        pid, ws = verse_lines[idx]
        idx += 1
        if tot + len(ws) > target_tokens:
            rem = target_tokens - tot
            if rem >= 2:
                ws = ws[:rem]
            else:
                break
        out.append({
            'folio': f'dv{fol_id:03d}',
            'para_id': pid,
            'lang': 'IT',
            'words': ws,
            'cores': [get_core(w) for w in ws],
        })
        tot += len(ws)
        line_in_fol += 1
        if line_in_fol >= fol_size:
            fol_id += 1
            line_in_fol = 0
    return out


def run_part2_similarity_anatomy(all_lines, dante_tokens, dante_verse_lines, pliny_tokens, naibbe_pub_tokens, timm_pub_tokens, n_shuf: int, seed: int):
    print("\n========================================================================================")
    print("PART II: DECOMPOSITION OF NON-IDENTICAL SPELLING SIMILARITY & VERTICAL/COLUMN STRUCTURE")
    print("========================================================================================", flush=True)

    shuf_d = min(n_shuf, 200)
    dists_full = [1, 2, 3, 5, 10, 25, 50, 100]
    wf_res = compute_nonid_within_group_decay(all_lines, 'folio', dists_full, n_shuf=shuf_d, seed=seed)
    wp_res = compute_nonid_within_group_decay(all_lines, 'para_id', [1, 2, 3, 5, 10, 20], n_shuf=shuf_d, seed=seed + 1)

    print(f"\n[2.1] Exact Folio-Weight-Matched Within-Folio Control (Real Voynich ALL, {shuf_d} exact shuffles)")
    hdr = f"  {'d':>4} | {'n_nonid':>7} | {'Obs_BG':>6} | {'Exp_BG':>6} | {'WF_Exc':>7} | {'Z_BG':>6} | {'p_BG':>6} | {'Pref_E':>7} | {'Core_E':>7} | {'Suff_E':>7} | {'Lev1%':>6} | {'Lev1_L':>6}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for d in dists_full:
        r = wf_res[d]
        print(f"  {d:4d} | {r['n']:7d} | {r['obs_bg']:6.4f} | {r['exp_bg']:6.4f} | {r['exc_bg']:+7.4f} | {r['z_bg']:+6.2f} | {r['p_bg']:6.4f} | {r['exc_p']:+7.4f} | {r['exc_c']:+7.4f} | {r['exc_s']:+7.4f} | {100*r['obs_l1']:5.2f}% | {r['l1_lift']:6.2f}")

    print(f"\n[2.2] Exact Paragraph-Weight-Matched Within-Paragraph Control (Real Voynich ALL, {shuf_d} exact shuffles)")
    print(hdr.replace('WF_Exc', 'WP_Exc'))
    print("  " + "-" * (len(hdr) - 2))
    for d in [1, 2, 3, 5, 10, 20]:
        r = wp_res[d]
        print(f"  {d:4d} | {r['n']:7d} | {r['obs_bg']:6.4f} | {r['exp_bg']:6.4f} | {r['exc_bg']:+7.4f} | {r['z_bg']:+6.2f} | {r['p_bg']:6.4f} | {r['exc_p']:+7.4f} | {r['exc_c']:+7.4f} | {r['exc_s']:+7.4f} | {100*r['obs_l1']:5.2f}% | {r['l1_lift']:6.2f}")

    # Cross-corpus comparison at d=1, 2, 10 (Within-Folio exact control)
    print(f"\n[2.3] Cross-Corpus Within-Folio Non-Identical Similarity & Lev==1 Lift (d=1, d=2, d=10; {shuf_d} shuffles)")
    n_all = sum(len(l['words']) for l in all_lines)
    dante_wrap = map_tokens_to_template(dante_tokens[:n_all], all_lines)
    dante_verse = make_dante_verse_corpus(dante_verse_lines, n_all, 0, fol_size=20)
    tpl_pl = truncate_template(all_lines, len(pliny_tokens))
    pliny_corp = map_tokens_to_template(pliny_tokens[:sum(len(l['words']) for l in tpl_pl)], tpl_pl)
    naibbe_corp = map_tokens_to_template(naibbe_pub_tokens[:n_all], all_lines)
    tpl_tm = truncate_template(all_lines, len(timm_pub_tokens))
    timm_corp = map_tokens_to_template(timm_pub_tokens[:sum(len(l['words']) for l in tpl_tm)], tpl_tm)

    corpora_p2 = [
        ('Real Voynich (ALL)', all_lines),
        ('Real Voynich (Lang A)', [l for l in all_lines if l['lang'] == 'A']),
        ('Real Voynich (Lang B)', [l for l in all_lines if l['lang'] == 'B']),
        ('Natural Italian (Dante Wrap)', dante_wrap),
        ('Natural Italian (Dante Verse)', dante_verse),
        ('Natural Latin (Pliny Bk16)', pliny_corp),
        ('Naibbe Official (Pliny)', naibbe_corp),
        ('Timm-Schinner Official (Pub)', timm_corp),
    ]

    hdr2 = f"  {'Corpus':<30} | {'WF_Exc(d=1)':>11} {'Z1':>6} | {'WF_Exc(d=2)':>11} | {'WF_Exc(d=10)':>12} | {'Lev1%(d=1)':>10} {'L1_Lift':>7}"
    print(hdr2)
    print("  " + "-" * (len(hdr2) - 2))
    for lbl, corp in corpora_p2:
        rr = compute_nonid_within_group_decay(corp, 'folio', [1, 2, 10], n_shuf=shuf_d, seed=seed)
        r1, r2, r10 = rr[1], rr[2], rr[10]
        print(f"  {lbl:<30} | {r1['exc_bg']:+11.4f} {r1['z_bg']:+6.2f} | {r2['exc_bg']:+11.4f} | {r10['exc_bg']:+12.4f} | {100*r1['obs_l1']:9.2f}% {r1['l1_lift']:7.2f}")

    # 2.4 Horizontal Column Gradient vs Vertical Line-Above Drift
    print(f"\n[2.4] Horizontal Column Gradient vs True Vertical Line-Above Drift (P2+ Interior Only, {n_shuf} Line-Order Shuffles)")
    hdr3 = f"  {'Corpus':<28} | {'lag1 SC-DC':>10} | {'lag>=3 SC-DC':>12} | {'VertBG_E':>8} {'Z_vBG':>6} {'p_vBG':>6} | {'VertEq%':>7} {'(Shuf%)':>7} {'Z_Eq':>6}"
    print(hdr3)
    print("  " + "-" * (len(hdr3) - 2))
    for lbl, corp, ep1 in [
        ('Real Voynich (ALL)', all_lines, True),
        ('Real Voynich (Lang A)', [l for l in all_lines if l['lang'] == 'A'], True),
        ('Real Voynich (Lang B)', [l for l in all_lines if l['lang'] == 'B'], True),
        ('Natural Italian (Dante Wrap)', dante_wrap, True),
        ('Natural Italian (Dante Verse)', dante_verse, False),
        ('Naibbe Official (Pliny)', naibbe_corp, True),
        ('Timm-Schinner Official (Pub)', timm_corp, True),
    ]:
        vr = compute_vertical_and_colgrad(corp, n_shuf=n_shuf, seed=seed, excl_p1=ep1)
        l1_d = vr['lags']['lag=1']['diff_bg']
        l3_d = vr['lags']['lag>=3']['diff_bg']
        l1_s = f"{l1_d:+10.5f}" if not math.isnan(l1_d) else f"{'N/A':>10}"
        l3_s = f"{l3_d:+12.5f}" if not math.isnan(l3_d) else f"{'N/A':>12}"
        print(f"  {lbl:<28} | {l1_s} | {l3_s} | {vr['vert_bg_exc']:+8.4f} {vr['vert_bg_z']:+6.2f} {vr['vert_bg_p']:6.4f} | {vr['vert_eq_pct']:6.3f}% {vr['vert_eq_shuf_pct']:6.3f}% {vr['vert_eq_z']:+6.2f}")


# =============================================================================
# PART III: ZERO-LEAKAGE CANDIDATE MECHANISMS & 10-METRIC BENCHMARK
# =============================================================================
def build_train_extended_params(train_lines):
    """
    Fit ALL parameters strictly on TRAIN (102 odd folios) with ZERO access to TEST.
    Also estimates OOV/innovation rate strictly via TRAIN internal split (first 51f vs last 51f).
    """
    base = fit_train_models(train_lines)
    vocab, w_probs = base['unigram']
    (pk, pp), (ck, cp), (sk, sp) = base['slot']

    # Estimate internal OOV rate on TRAIN (first 51 folios -> last 51 folios)
    tr_folios = []
    seen_f = set()
    for ln in train_lines:
        if ln['folio'] not in seen_f:
            seen_f.add(ln['folio'])
            tr_folios.append(ln['folio'])
    half = len(tr_folios) // 2
    f_first = set(tr_folios[:half])
    w_first = set(w for ln in train_lines if ln['folio'] in f_first for w in ln['words'])
    toks_second = [w for ln in train_lines if ln['folio'] not in f_first for w in ln['words']]
    oov_rate_train = float(np.mean([w not in w_first for w in toks_second]))

    # Position-specific distributions from TRAIN
    p1_starts = Counter()
    p2_starts = Counter()
    end_counts = Counter()
    mid_counts = Counter()
    trans_counts = defaultdict(Counter)
    seen_para = set()
    for ln in train_lines:
        ws = ln['words']
        if not ws:
            continue
        if ln['para_id'] not in seen_para:
            seen_para.add(ln['para_id'])
            p1_starts[ws[0]] += 1
        else:
            p2_starts[ws[0]] += 1
        if len(ws) >= 2:
            end_counts[ws[-1]] += 1
            for w in ws[1:-1]:
                mid_counts[w] += 1
        for i in range(len(ws) - 1):
            trans_counts[ws[i]][ws[i + 1]] += 1

    def to_dist(cnt):
        ks = list(cnt.keys())
        ps = np.array([cnt[k] for k in ks], dtype=np.float64)
        ps /= ps.sum()
        return ks, ps

    tot_end = max(1, sum(end_counts.values()))
    tot_mid = max(1, sum(mid_counts.values()))
    end_bias = {}
    for w in vocab:
        p_e = (end_counts[w] + 0.2) / (tot_end + 0.2 * len(vocab))
        p_m = (mid_counts[w] + 0.2) / (tot_mid + 0.2 * len(vocab))
        end_bias[w] = float(np.clip(p_e / p_m, 0.25, 4.0))

    # Build vocabulary frequency-ranked lists & (prefix+core) / suffix tables for Ciphers
    wc = Counter(w for ln in train_lines for w in ln['words'])
    ranked_vocab = [w for w, _ in wc.most_common()]

    pc_cnt = Counter()
    suf_cnt = Counter()
    short_cnt = Counter()
    # Also index TRAIN vocab by core, by (pref, core), by suffix for fast B2 variant sampling
    by_core = defaultdict(list)
    by_pc = defaultdict(list)
    by_suf = defaultdict(list)
    for w, cnt in wc.items():
        p, c, s = decompose_pcs(w)
        pc_cnt[(p, c)] += cnt
        suf_cnt[s] += cnt
        if len(w) <= 3:
            short_cnt[w] += cnt
        by_core[c].append((w, cnt))
        by_pc[(p, c)].append((w, cnt))
        by_suf[s].append((w, cnt))

    ranked_pc = [k for k, _ in pc_cnt.most_common()]
    ranked_suf = [k for k, _ in suf_cnt.most_common()]
    ranked_short = [k for k, _ in short_cnt.most_common()]

    # Folio-level rare/topic counts in TRAIN to calibrate B1/B2
    fol_vocab_sizes = []
    by_fol = defaultdict(list)
    for ln in train_lines:
        by_fol[ln['folio']].extend(ln['words'])
    for fol, ws in by_fol.items():
        fol_vocab_sizes.append(len(set(ws)) / max(1, len(ws)))

    return {
        'base': base,
        'vocab': vocab,
        'w_probs': w_probs,
        'wc': wc,
        'ranked_vocab': ranked_vocab,
        'ranked_pc': ranked_pc,
        'ranked_suf': ranked_suf,
        'ranked_short': ranked_short,
        'slot': ((pk, pp), (ck, cp), (sk, sp)),
        'p1_starts': to_dist(p1_starts),
        'p2_starts': to_dist(p2_starts),
        'end_bias': end_bias,
        'trans_counts': trans_counts,
        'oov_rate_train': oov_rate_train,
        'by_core': by_core,
        'by_pc': by_pc,
        'by_suf': by_suf,
    }


def sample_slot_word(slot_params, rng):
    (pk, pp), (ck, cp), (sk, sp) = slot_params
    p = pk[int(rng.choice(len(pk), p=pp))]
    c = ck[int(rng.choice(len(ck), p=cp))]
    s = sk[int(rng.choice(len(sk), p=sp))]
    return p + c + s


def gen_word_1to1_cipher(dante_tokens, ext_params, template_lines, seed: int):
    """
    Candidate A1: Word-Preserving 1-to-1 Frequency-Rank Substitution Cipher.
    Maps each unique Italian word type in the slice to a unique Voynich word from TRAIN
    (sorted by frequency rank; overflow types get unique 3-slot Voynich-like codewords).
    Preserves exact word boundaries, syntax, and topical clustering!
    """
    rng = np.random.default_rng(seed)
    needed = sum(len(ln['words']) for ln in template_lines)
    off = int(rng.integers(0, len(dante_tokens) - needed - 1))
    slice_toks = dante_tokens[off:off + needed]

    ranked_src = [w for w, _ in Counter(slice_toks).most_common()]
    ranked_tgt = ext_params['ranked_vocab']
    used = set()
    mapping = {}
    t_idx = 0
    for sw in ranked_src:
        if t_idx < len(ranked_tgt):
            cw = ranked_tgt[t_idx]
            t_idx += 1
        else:
            cw = sample_slot_word(ext_params['slot'], rng)
            while cw in used or len(cw) < 2:
                cw = sample_slot_word(ext_params['slot'], rng)
        used.add(cw)
        mapping[sw] = cw

    enc = [mapping[w] for w in slice_toks]
    return map_tokens_to_template(enc, template_lines)


def split_italian_stem_ending(w: str):
    """Simple deterministic stem+ending splitter for Italian morphology test."""
    if len(w) <= 2:
        return None, w  # function word
    if len(w) <= 4:
        return w[:-1], w[-1:]
    return w[:-2], w[-2:]


def gen_morph_preserving_cipher(dante_tokens, ext_params, template_lines, seed: int):
    """
    Candidate A2: Morphology-Preserving Cipher (Italian Stem+Ending -> Voynich Core+Suffix).
    Tests whether natural-language inflectional/derivational stem sharing produces
    Voynich's non-identical short-range spelling similarity (Finding 4).
    """
    rng = np.random.default_rng(seed)
    needed = sum(len(ln['words']) for ln in template_lines)
    off = int(rng.integers(0, len(dante_tokens) - needed - 1))
    slice_toks = dante_tokens[off:off + needed]

    func_cnt = Counter()
    stem_cnt = Counter()
    end_cnt = Counter()
    decomps = []
    for w in slice_toks:
        st, en = split_italian_stem_ending(w)
        decomps.append((st, en))
        if st is None:
            func_cnt[en] += 1
        else:
            stem_cnt[st] += 1
            end_cnt[en] += 1

    # Map function words -> short Voynich words
    r_short = ext_params['ranked_short']
    func_map = {}
    for i, (fw, _) in enumerate(func_cnt.most_common()):
        func_map[fw] = r_short[i % len(r_short)]

    # Map stems -> Voynich (prefix, core)
    r_pc = ext_params['ranked_pc']
    (pk, pp), (ck, cp), (sk, sp) = ext_params['slot']
    stem_map = {}
    used_pc = set()
    for i, (st, _) in enumerate(stem_cnt.most_common()):
        if i < len(r_pc):
            p, c = r_pc[i]
        else:
            p = pk[int(rng.choice(len(pk), p=pp))]
            c = ck[int(rng.choice(len(ck), p=cp))]
            while (p, c) in used_pc:
                p = pk[int(rng.choice(len(pk), p=pp))]
                c = ck[int(rng.choice(len(ck), p=cp))]
        used_pc.add((p, c))
        stem_map[st] = p + c

    # Map endings -> Voynich suffixes
    r_suf = [s for s in ext_params['ranked_suf'] if s != '']
    end_map = {}
    for i, (en, _) in enumerate(end_cnt.most_common()):
        end_map[en] = r_suf[i % len(r_suf)]

    enc = []
    for st, en in decomps:
        if st is None:
            enc.append(func_map[en])
        else:
            enc.append(stem_map[st] + end_map[en])
    return map_tokens_to_template(enc, template_lines)


def gen_verse_1to1_cipher(dante_verse_lines, ext_params, target_tokens: int, seed: int):
    """
    Candidate A1-Verse: Word-Preserving 1-to-1 Cipher applied to Dante's AUTHENTIC tercet verse lines.
    Tests whether '1-line-per-clause natural language + clean word-preserving cipher' can satisfy
    both line-wrap reset and Voynich's micro/local constraints simultaneously.
    """
    rng = np.random.default_rng(seed)
    v_off = int(rng.integers(0, len(dante_verse_lines) - 2600))
    verse_corp = make_dante_verse_corpus(dante_verse_lines, target_tokens, v_off, fol_size=20)
    flat_src = [w for ln in verse_corp for w in ln['words']]

    ranked_src = [w for w, _ in Counter(flat_src).most_common()]
    ranked_tgt = ext_params['ranked_vocab']
    used = set()
    mapping = {}
    t_idx = 0
    for sw in ranked_src:
        if t_idx < len(ranked_tgt):
            cw = ranked_tgt[t_idx]
            t_idx += 1
        else:
            cw = sample_slot_word(ext_params['slot'], rng)
            while cw in used or len(cw) < 2:
                cw = sample_slot_word(ext_params['slot'], rng)
        used.add(cw)
        mapping[sw] = cw

    out = []
    for ln in verse_corp:
        ws = [mapping[w] for w in ln['words']]
        out.append({
            'folio': ln['folio'],
            'para_id': ln['para_id'],
            'lang': 'V',
            'words': ws,
            'cores': [get_core(x) for x in ws],
        })
    return out


def gen_composite_b(ext_params, template_lines, seed: int, p_mut: float = 0.0):
    """
    Candidate B1 (p_mut = 0.0): Positional Line-Reset Markov + Folio/Paragraph Topic Pool + 3-Slot Innovation.
    Candidate B2 (p_mut > 0.0): Exact same generator + 1 additional mechanism: mild local spelling-variant
                                drift (sampling a distinct 1-component variant of a recent word in the
                                same paragraph with probability p_mut).
    ZERO access to TEST words; all tables & innovation rate calibrated strictly on TRAIN.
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

    # Pre-fixed theory-grounded hyperparameters (calibrated from TRAIN OOV, zero TEST tuning):
    p_innov = min(0.18, max(0.05, 0.55 * ext_params['oov_rate_train']))
    p_topic_reuse = 0.025
    fol_boost = 1.4
    para_boost = 1.3

    out = []
    cur_folio = None
    cur_para = None
    fol_pool = []
    fol_seen = Counter()
    para_seen = Counter()
    para_recent = []

    def draw_variant(ref_word: str, prev_word: str):
        """Generate a distinct spelling variant of ref_word (different word, 1 component altered)."""
        rp, rc, rs = decompose_pcs(ref_word)
        want_qo = prev_word.endswith('y')
        mode = int(rng.integers(0, 3))
        cands = []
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
            ns = sk[int(rng.choice(len(sk), p=sp))]
            cand = rp + rc + ns
        elif mode == 1:
            np_ = 'qo' if (want_qo and rng.random() < 0.4) else pk[int(rng.choice(len(pk), p=pp))]
            cand = np_ + rc + rs
        else:
            nc = ck[int(rng.choice(len(ck), p=cp))]
            cand = rp + nc + rs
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

        ws = []
        if is_p1:
            w = p1_ks[int(rng.choice(len(p1_ks), p=p1_ps))]
        else:
            w = p2_ks[int(rng.choice(len(p2_ks), p=p2_ps))]
        ws.append(w)
        fol_seen[w] += 1
        para_seen[w] += 1
        para_recent.append(w)

        for j in range(1, L):
            prev_w = ws[-1]
            is_end = (j == L - 1)
            u_draw = rng.random()

            if p_mut > 0.0 and para_recent and u_draw < p_mut:
                win = para_recent[-15:]
                ref_w = win[int(rng.integers(0, len(win)))]
                w = draw_variant(ref_w, prev_w)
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
            'folio': fol,
            'para_id': pid,
            'lang': ln['lang'],
            'words': ws,
            'cores': [get_core(x) for x in ws],
        })
    return out


# =============================================================================
# PART III EVALUATION: 11 UNEMBEDDED METRICS (v4.4 + v4.5 + v4.6)
# =============================================================================
def compute_wrap_metrics(lines, n_shuf: int, rng):
    """Same-paragraph across-line-wrap CoreMI excess and (-y -> qo-) logOR."""
    all_cores = [c for ln in lines for c in ln['cores']]
    top20 = [c for c, _ in Counter(all_cores).most_common(20)]
    c2id = {c: i for i, c in enumerate(top20)}
    K = 21

    f2id = {}
    fids, c1, c2 = [], [], []
    a = b = c = d = 0
    for i in range(len(lines) - 1):
        ln, nxt = lines[i], lines[i + 1]
        if ln['folio'] == nxt['folio'] and ln['para_id'] == nxt['para_id']:
            w1, w2 = ln['words'][-1], nxt['words'][0]
            fids.append(f2id.setdefault(ln['folio'], len(f2id)))
            c1.append(c2id.get(ln['cores'][-1], 20))
            c2.append(c2id.get(nxt['cores'][0], 20))
            y1, q2 = w1.endswith('y'), w2.startswith('qo')
            if y1 and q2:
                a += 1
            elif y1 and not q2:
                b += 1
            elif not y1 and q2:
                c += 1
            else:
                d += 1

    if len(c1) < 20:
        return float('nan'), float('nan')

    c1_a = np.array(c1, dtype=np.int32)
    c2_a = np.array(c2, dtype=np.int32)
    fg = np.array(fids, dtype=np.float64)
    _, r_mm, _ = mi_plugin_and_mm_fast(c1_a, c2_a, K)
    s_mm = np.empty(n_shuf)
    for t in range(n_shuf):
        order = np.argsort(fg + rng.random(len(c2_a)))
        _, s_mm[t], _ = mi_plugin_and_mm_fast(c1_a, c2_a[order], K)
    wrap_mi_exc = r_mm - float(np.mean(s_mm))

    if (a + c) == 0 or (b + d) == 0 or (a + b) == 0 or (c + d) == 0:
        wrap_y2qo_lor = float('nan')
    else:
        wrap_y2qo_lor = math.log(((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5)))
    return wrap_mi_exc, wrap_y2qo_lor


def evaluate_corpus_v46(lines, n_shuf: int, seed: int, has_eva: bool = True):
    """Compute all 11 pre-registered v4.6 metrics + diagnostic metrics."""
    rng = np.random.default_rng(seed)
    words = [w for ln in lines for w in ln['words']]

    types = len(set(words))
    mean_len = float(np.mean([len(w) for w in words]))
    h2_char = compute_h2_char(words)
    heaps_beta = compute_heaps_beta(words)
    line_init_tvd = compute_line_init_tvd(lines)
    tf2_z, _ = compute_tf2_folio_z(lines, min(n_shuf, 100), rng)
    y_to_qo_lor = compute_y_to_qo_logOR(lines) if has_eva else float('nan')
    core_res = compute_core_mi_and_anatomy(lines, n_shuf, rng)
    wrap_mi_exc, wrap_y2qo_lor = compute_wrap_metrics(lines, min(n_shuf, 100), rng)
    if not has_eva:
        wrap_y2qo_lor = float('nan')

    # Within-folio exact non-identical d=1 and d=10 similarity excess & Lev==1 lift
    wf = compute_nonid_within_group_decay(lines, 'folio', [1, 10], n_shuf=min(n_shuf, 20), seed=seed)
    wf_d1, wf_d10 = wf[1], wf[10]

    # Quick column gradient diagnostic (SameCol - DiffCol at lag>=3, P2+ interior)
    vr = compute_vertical_and_colgrad(lines, n_shuf=1, seed=seed, excl_p1=(lines[0]['lang'] not in ('IT', 'V')))
    col_grad = vr['lags']['lag>=3']['diff_bg']

    return {
        'types': types,
        'mean_len': mean_len,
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
        'nonid_wf_d10_exc': wf_d10['exc_bg'],
        'lev1_wf_d1_lift': wf_d1['l1_lift'],
        'col_grad_diff': col_grad,
    }


UNIV_V46 = ['h2_char', 'heaps_beta', 'line_init_tvd', 'tf2_folio_z', 'wrap_core_mi_exc', 'nonid_wf_d1_exc', 'nonid_wf_d10_exc']
VOY_V46 = UNIV_V46 + ['y_to_qo_logOR', 'core_mi_int_exc', 'chsh_logR', 'wrap_y2qo_logOR']


def _eval_v46_worker(task):
    lines, n_shuf, seed, has_eva = task
    return evaluate_corpus_v46(lines, n_shuf=n_shuf, seed=seed, has_eva=has_eva)


def eval_batch_parallel(corpus_list, n_shuf: int, base_seed: int, has_eva: bool, max_workers: int):
    tasks = [(corp, n_shuf, base_seed + s, has_eva) for s, corp in enumerate(corpus_list)]
    if max_workers <= 1 or len(tasks) <= 2:
        return [_eval_v46_worker(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(_eval_v46_worker, tasks))


def run_part3_benchmark(all_lines, dante_tokens, dante_verse_lines, dante_raw_1st, n_seeds: int, seed: int):
    print("\n========================================================================================")
    print("PART III: ZERO-LEAKAGE SIMULTANEOUS-CONSTRAINT MODEL BENCHMARK (v4.6, 11 METRICS)")
    print("========================================================================================", flush=True)

    folios = []
    seen = set()
    for ln in all_lines:
        if ln['folio'] not in seen:
            seen.add(ln['folio'])
            folios.append(ln['folio'])
    train_folios = set(folios[::2])
    test_folios = set(folios[1::2])
    train_lines = [ln for ln in all_lines if ln['folio'] in train_folios]
    test_lines = [ln for ln in all_lines if ln['folio'] in test_folios]
    n_train = sum(len(ln['words']) for ln in train_lines)
    n_test = sum(len(ln['words']) for ln in test_lines)

    ext_params = build_train_extended_params(train_lines)
    n_workers = min(4, os.cpu_count() or 2)
    print(f"  Split: TRAIN (Odd 102f) = {n_train} tokens | TEST (Even 102f) = {n_test} tokens")
    print(f"  TRAIN internal half-split OOV rate = {ext_params['oov_rate_train']:.4f} (sets B1/B2 innovation rate)")
    print(f"  Multi-seed runs: {n_seeds} seeds (95% CI via t-distribution, df={max(1, n_seeds-1)}, workers={n_workers})", flush=True)

    # 0. Real Voynich TEST (high-precision single evaluation)
    res_real = evaluate_corpus_v46(test_lines, n_shuf=500, seed=seed, has_eva=True)

    shuf_s = 40
    rng_off = np.random.default_rng(seed)

    # 1a & 1b. Dante Wrap & Dante Native Verse
    print("  [Running 1a. Dante Wrap & 1b. Dante Native Verse...]", flush=True)
    c_dw, c_dv = [], []
    for s in range(n_seeds):
        off = int(rng_off.integers(0, len(dante_tokens) - n_test - 1))
        c_dw.append(map_tokens_to_template(dante_tokens[off:off + n_test], test_lines))
        v_off = int(rng_off.integers(0, len(dante_verse_lines) - 2600))
        c_dv.append(make_dante_verse_corpus(dante_verse_lines, n_test, v_off, fol_size=20))
    m_dante_wrap = eval_batch_parallel(c_dw, shuf_s, seed, False, n_workers)
    m_dante_verse = eval_batch_parallel(c_dv, shuf_s, seed, False, n_workers)

    # 2a, 2b, 2c. Word-1to1, Morph-Preserving, and Verse-1to1 Ciphers
    print("  [Running 2a. Word-1to1, 2b. Morph-Preserving, 2c. Verse-1to1 Ciphers (Dante -> Voy TRAIN)...]", flush=True)
    c_a1 = [gen_word_1to1_cipher(dante_tokens, ext_params, test_lines, seed=seed + s) for s in range(n_seeds)]
    c_a2 = [gen_morph_preserving_cipher(dante_tokens, ext_params, test_lines, seed=seed + s) for s in range(n_seeds)]
    c_a3 = [gen_verse_1to1_cipher(dante_verse_lines, ext_params, n_test, seed=seed + s) for s in range(n_seeds)]
    m_w1to1 = eval_batch_parallel(c_a1, shuf_s, seed, True, n_workers)
    m_morph = eval_batch_parallel(c_a2, shuf_s, seed, True, n_workers)
    m_v1to1 = eval_batch_parallel(c_a3, shuf_s, seed, True, n_workers)

    # 3, 4, 5. Ablation Ladder: Line-Reset Markov -> B1 (+Pos & Topic) -> B2 (+Mild Local Variant Drift)
    print("  [Running 3. Markov Baseline, 4. B1 (Pos+Topic), 5. B2 (+Local Variant Drift)...]", flush=True)
    c_mk = [gen_markov_1st(ext_params['base'], test_lines, seed=seed + s) for s in range(n_seeds)]
    c_b1 = [gen_composite_b(ext_params, test_lines, seed=seed + s, p_mut=0.0) for s in range(n_seeds)]
    c_b2 = [gen_composite_b(ext_params, test_lines, seed=seed + s, p_mut=0.12) for s in range(n_seeds)]
    m_markov = eval_batch_parallel(c_mk, shuf_s, seed, True, n_workers)
    m_b1 = eval_batch_parallel(c_b1, shuf_s, seed, True, n_workers)
    m_b2 = eval_batch_parallel(c_b2, shuf_s, seed, True, n_workers)

    # 6. Naibbe v2 Official (Dante)
    print(f"  [Running 6. Naibbe v2 Official (Dante, {n_seeds}s)...]", flush=True)
    naibbe_mod = load_naibbe_module()
    dante_cleaned_chunks = [naibbe_mod.clean_line(x) for x in dante_raw_1st]
    c_nb = [gen_naibbe_dante(naibbe_mod, dante_cleaned_chunks, test_lines, seed=seed + s) for s in range(n_seeds)]
    m_naibbe = eval_batch_parallel(c_nb, shuf_s, seed, True, n_workers)

    # 7. Timm & Schinner Official (JAR)
    print(f"  [Running 7. Timm & Schinner Official (JAR, {n_seeds}s)...]", flush=True)
    jar_path = os.path.abspath('data/external/timm_schinner/text-generator.jar')
    with open('data/external/timm_schinner/conf.properties') as f:
        conf_tpl = f.read()
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        timm_lists = list(ex.map(lambda _: run_single_timm_jar(jar_path, conf_tpl, 2000), range(n_seeds)))
    c_tm = [map_tokens_to_template(toks[:n_test], test_lines) for toks in timm_lists]
    m_timm = eval_batch_parallel(c_tm, shuf_s, seed, True, n_workers)

    entries = [
        ('0. Real Voynich (TEST, Even 102f)', [res_real], True),
        (f'1a. Dante Italian (Wrap, {n_seeds}s)', m_dante_wrap, False),
        (f'1b. Dante Italian (Native Verse, {n_seeds}s)', m_dante_verse, False),
        (f'2a. Word-1to1 Cipher (Dante Wrap, {n_seeds}s)', m_w1to1, True),
        (f'2b. Morph-Preserv Cipher (Dante, {n_seeds}s)', m_morph, True),
        (f'2c. Verse-1to1 Cipher (Dante Verse, {n_seeds}s)', m_v1to1, True),
        (f'3. Line-Reset Markov (Base, {n_seeds}s)', m_markov, True),
        (f'4. Pos+Topic Reset Markov (B1, {n_seeds}s)', m_b1, True),
        (f'5. B1 + Local Variant Drift (B2, {n_seeds}s)', m_b2, True),
        (f'6. Naibbe v2 Official (Dante, {n_seeds}s)', m_naibbe, True),
        (f'7. Timm-Schinner Official (JAR, {n_seeds}s)', m_timm, True),
    ]

    model_means = {name: {k: mean_ci95([r[k] for r in runs])[0] for k in VOY_V46} for name, runs, _ in entries}
    univ_scales = {k: (float(np.std([model_means[n][k] for n, _, _ in entries if not math.isnan(model_means[n][k])], ddof=1)) or 1.0) for k in UNIV_V46}
    voy_scales = {k: (float(np.std([model_means[n][k] for n, _, iv in entries if iv and not math.isnan(model_means[n][k])], ddof=1)) or 1.0) for k in VOY_V46}

    def calc_dist(run_d, ref_d, keys, scales):
        sq = 0.0
        for k in keys:
            if math.isnan(run_d[k]) or math.isnan(ref_d[k]):
                return float('nan')
            sq += ((run_d[k] - ref_d[k]) / scales[k]) ** 2
        return math.sqrt(sq / len(keys))

    def fmt(v, w, spec):
        return f"{'N/A':>{w}}" if math.isnan(v) else f"{v:{spec}}"

    print("\n[3.1] MACRO, LINE-BOUNDARY, RESET & NON-IDENTICAL SIMILARITY METRICS (N=15,692)")
    h1 = f"  {'Model':<44} | {'Types':>5} | {'h2':>5} | {'Heaps':>5} | {'L_TVD':>6} | {'TF2_Z':>6} | {'WrapMI':>8} | {'WF_d1':>7} | {'WF_d10':>7} | {'Lev1L':>5} | {'ColGr':>7}"
    print(h1)
    print("  " + "-" * (len(h1) - 2))
    for name, runs, _ in entries:
        m = lambda k: mean_ci95([r[k] for r in runs])[0]
        print(
            f"  {name:<44} | {m('types'):5.0f} | {m('h2_char'):5.3f} | {m('heaps_beta'):5.3f} | "
            f"{m('line_init_tvd'):6.4f} | {m('tf2_folio_z'):+6.2f} | {fmt(m('wrap_core_mi_exc'), 8, '+8.5f')} | "
            f"{fmt(m('nonid_wf_d1_exc'), 7, '+7.4f')} | {fmt(m('nonid_wf_d10_exc'), 7, '+7.4f')} | "
            f"{fmt(m('lev1_wf_d1_lift'), 5, '5.2f')} | {fmt(m('col_grad_diff'), 7, '+7.4f')}"
        )

    print("\n[3.2] WITHIN-LINE & WRAP VOYNICH-SCRIPT RULES (N=15,692)")
    h2 = f"  {'Model':<44} | {'y->qo_lOR':>9} | {'Wrap_y2qo':>9} | {'CoreMI_E':>8} | {'ch/sh_R':>7}"
    print(h2)
    print("  " + "-" * (len(h2) - 2))
    for name, runs, _ in entries:
        m = lambda k: mean_ci95([r[k] for r in runs])[0]
        print(
            f"  {name:<44} | {fmt(m('y_to_qo_logOR'), 9, '+9.3f')} | {fmt(m('wrap_y2qo_logOR'), 9, '+9.3f')} | "
            f"{fmt(m('core_mi_int_exc'), 8, '+8.5f')} | {fmt(m('chsh_ratio'), 7, '7.3f')}"
        )

    print("\n[3.3] PRE-REGISTERED v4.6 COMPOSITE DISTANCES FROM REAL VOYNICH TEST (Mean ± 95% CI, lower = closer)")
    print(f"  D_v46_univ ({len(UNIV_V46)}): {', '.join(UNIV_V46)}")
    print(f"  D_v46_voy  ({len(VOY_V46)}): {', '.join(VOY_V46)}")
    print(f"\n  {'Model':<44} | {'D_v46_univ (7 metrics)':>24} | {'D_v46_voy (11 metrics)':>24}")
    print("  " + "-" * 98)
    for name, runs, is_v in entries:
        du_m, du_ci = mean_ci95([calc_dist(r, res_real, UNIV_V46, univ_scales) for r in runs])
        du_s = f"{du_m:.3f} ± {du_ci:.3f}" if len(runs) > 1 else f"{du_m:.3f} (ref)"
        if is_v:
            dv_m, dv_ci = mean_ci95([calc_dist(r, res_real, VOY_V46, voy_scales) for r in runs])
            dv_s = f"{dv_m:.3f} ± {dv_ci:.3f}" if len(runs) > 1 else f"{dv_m:.3f} (ref)"
        else:
            dv_s = "N/A (non-EVA)"
        print(f"  {name:<44} | {du_s:>24} | {dv_s:>24}")


def main():
    parser = argparse.ArgumentParser(description="Voynich v4.6 Mechanism Verification Suite")
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-seeds', type=int, default=30)
    parser.add_argument('--shuffles', type=int, default=1000)
    args = parser.parse_args()

    t0 = time.time()
    print("========================================================================================")
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) v4.6 MECHANISM VERIFICATION LOG")
    print("========================================================================================")
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}")
    print(f"Parameters  : SEED={args.seed} | SHUFFLES={args.shuffles} | MULTI-SEEDS={args.n_seeds}")
    print("========================================================================================", flush=True)

    all_lines = parse_corpus(args.filepath)
    dante_tokens, dante_verse_lines, dante_raw_1st = load_dante_single_pass('data/external/naibbe/divina_commedia.txt')
    with open('data/external/naibbe/nathist_book16.txt', 'r', encoding='utf-8', errors='ignore') as f:
        pliny_tokens = re.findall(r'[a-z]+', strip_accents_ascii(f.read()).lower())
    with open('data/external/naibbe/nathist_output_ciphertext.txt', 'r', encoding='utf-8', errors='ignore') as f:
        naibbe_pub_tokens = re.findall(r'[a-z]+', f.read().lower())
    with open('data/external/timm_schinner/generated_text.txt', 'r', encoding='utf-8', errors='ignore') as f:
        timm_pub_tokens = re.findall(r'[a-z]+', ' '.join(l for l in f if not l.startswith('#')).lower())

    print(f"Loaded ZL3b-n.txt: {len(all_lines)} lines, {sum(len(l['words']) for l in all_lines)} tokens")
    print(f"Loaded Dante 1st-pass (deduped): {len(dante_verse_lines)} verse lines, {len(dante_tokens)} tokens", flush=True)

    run_part1_paragraph_anatomy(all_lines, n_shuf=args.shuffles, seed=args.seed)
    run_part2_similarity_anatomy(
        all_lines, dante_tokens, dante_verse_lines, pliny_tokens, naibbe_pub_tokens, timm_pub_tokens,
        n_shuf=args.shuffles, seed=args.seed
    )
    run_part3_benchmark(all_lines, dante_tokens, dante_verse_lines, dante_raw_1st, n_seeds=args.n_seeds, seed=args.seed)

    print("\n========================================================================================")
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("========================================================================================")


if __name__ == '__main__':
    main()
