#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Core-to-Core MI Hierarchical Shuffle & Pair Anatomy Script (v4.4 / Priority A)

Tests whether the positive Core-to-Core MI excess observed under within-folio shuffling
survives stricter hierarchical controls:
  1. Within-Folio shuffle (reproduces verify_core_mi_v4_3.py)
  2. Within-Paragraph shuffle (707 IVTFF <%>..<$> paragraphs; controls for paragraph-level vocabulary shift)
  3. Within-Line shuffle (controls for line-level vocabulary concentration)
  4. Within-Line Interior-Only shuffle (excludes line-initial and line-final tokens; controls for line-boundary bias)

Also decomposes the surviving signal into:
  - Boundary rule control: excluding (-y -> qo-) pairs, excluding any qo- pairs, and stratifying by prev_y / next_qo
  - Self-transition (C1 == C2) vs non-self (C1 != C2) pairs, and exact word repetition (w1 == w2)
  - Currier Language A vs Language B stratification
  - Specific (C1, C2) pair enrichment & depletion (Z-score, empirical p-value, BH-FDR, MI contribution)
  - Directional asymmetry test: O(C1, C2) vs O(C2, C1) via exact two-sided binomial test

Usage:
    python3 analyze_core_mi_anatomy.py ZL3b-n.txt [--seed 42] [--shuffles 1000]
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import re
import math
import time
import argparse
import platform
from collections import Counter, defaultdict

import numpy as np
import scipy
from scipy.stats import binomtest

FOLIO_RE = re.compile(r'^<([^>\.]+)>\s+<!(.*?)>')
LOCUS_RE = re.compile(r'^<([^>\.]+)\.(\d+),([^>]+)>\s+(.*)$')

PREFIXES = ['qo', 'o', 'y', 'd', 's', 'l']
SUFFIXES = [
    'eeody', 'eody', 'eedy', 'edy', 'ody', 'idy', 'dy',
    'aiin', 'aiir', 'oiin', 'ain', 'iin', 'in',
    'eeey', 'eey', 'ey', 'oy', 'y',
    'eol', 'eor', 'eal', 'ear', 'eam', 'eom',
    'am', 'om', 'm', 'al', 'ol', 'ar', 'or', 's', 'd'
]


def clean_voynich_v4(raw: str):
    """Canonical v4 preprocessing (matches verify_core_mi_v4_3.py exactly)."""
    t = re.sub(r'<!.*?>', '', raw)
    t = re.sub(r'<[^>]+>', ' ', t)
    t = re.sub(r'\[([^:\]]+):[^\]]*\]', r'\1', t)
    t = t.replace('{', '').replace('}', '')
    t = re.sub(r'@\d+;', '', t)
    t = t.replace(',', '')
    return [w for w in re.split(r'[\.\s]+', t) if w and re.match(r'^[a-z]+$', w)]


def get_core(w: str) -> str:
    """Canonical v4 core extractor (matches verify_core_mi_v4_3.py exactly)."""
    for p in PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 2:
            if p == 's' and w.startswith('sh'):
                continue
            w = w[len(p):]
            break
    for s in SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 1:
            w = w[:-len(s)]
            break
    return w


def parse_corpus(filepath: str):
    """Parse ZL3b-n.txt into structured lines with folio, paragraph_id, hand, language, words, cores."""
    folio_meta = {}
    lines = []
    para_idx = -1

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            mf = FOLIO_RE.match(s)
            if mf:
                folio = mf.group(1)
                meta_str = mf.group(2)
                m_l = re.search(r'\$L=([A-Z])', meta_str)
                m_h = re.search(r'\$H=([0-9A-Z])', meta_str)
                folio_meta[folio] = {
                    'lang': m_l.group(1) if m_l else None,
                    'hand': m_h.group(1) if m_h else None,
                }
                continue

            ml = LOCUS_RE.match(s)
            if not ml:
                continue
            folio, num, ltype, raw = ml.groups()
            if 'P' in ltype and 'Pb' not in ltype:
                if '<%>' in raw:
                    para_idx += 1
                ws = clean_voynich_v4(raw)
                if ws:
                    meta = folio_meta.get(folio, {'lang': None, 'hand': None})
                    lines.append({
                        'folio': folio,
                        'para_id': para_idx,
                        'lang': meta['lang'],
                        'hand': meta['hand'],
                        'words': ws,
                        'cores': [get_core(w) for w in ws],
                    })
    return lines


def mi_plugin_and_mm_fast(a: np.ndarray, b: np.ndarray, K: int):
    """Exact Plugin MI and Miller-Madow bias-corrected MI using bincount for small K."""
    n = len(a)
    if n == 0:
        return 0.0, 0.0, 0
    if K <= 100:
        ca = np.bincount(a, minlength=K)
        cb = np.bincount(b, minlength=K)
        cab = np.bincount(a * K + b, minlength=K * K)
        ca = ca[ca > 0]
        cb = cb[cb > 0]
        cab = cab[cab > 0]
    else:
        _, ca = np.unique(a, return_counts=True)
        _, cb = np.unique(b, return_counts=True)
        keys = a.astype(np.int64) * (K + 1) + b.astype(np.int64)
        _, cab = np.unique(keys, return_counts=True)

    pa = ca / n
    pb = cb / n
    pab = cab / n
    ha = -float(np.sum(pa * np.log2(pa)))
    hb = -float(np.sum(pb * np.log2(pb)))
    hab = -float(np.sum(pab * np.log2(pab)))
    mi_plug = ha + hb - hab
    mm_corr = (len(cab) - len(ca) - len(cb) + 1) / (2.0 * n * math.log(2.0))
    mi_mm = mi_plug - mm_corr
    return mi_plug, mi_mm, int(len(cab))


def build_flat_arrays(lines, c2id, top_n, mode: str):
    """
    Build flat token arrays, integer group_id (for exact vectorized within-group permutation),
    and adjacent pair indices (left_idx, right_idx).
    """
    flat_cores = []
    flat_groups = []
    flat_ends_y = []
    flat_starts_qo = []
    flat_word_id = []
    word2id = {}
    left_idx = []
    right_idx = []

    group_map = {}
    pos = 0

    for line_i, ln in enumerate(lines):
        ws = ln['words']
        cs = ln['cores']
        if mode == 'line_interior':
            if len(ws) < 4:
                continue
            ws = ws[1:-1]
            cs = cs[1:-1]

        if mode == 'folio':
            gkey = ln['folio']
        elif mode == 'para':
            gkey = ln['para_id']
        elif mode in ('line', 'line_interior'):
            gkey = line_i
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if gkey not in group_map:
            group_map[gkey] = len(group_map)
        gid = group_map[gkey]

        ln_len = len(ws)
        for j in range(ln_len):
            w = ws[j]
            c = cs[j]
            cid = c2id.get(c, top_n) if top_n is not None else c2id[c]
            if w not in word2id:
                word2id[w] = len(word2id)
            flat_cores.append(cid)
            flat_groups.append(gid)
            flat_ends_y.append(w.endswith('y'))
            flat_starts_qo.append(w.startswith('qo'))
            flat_word_id.append(word2id[w])
            if j + 1 < ln_len:
                left_idx.append(pos + j)
                right_idx.append(pos + j + 1)
        pos += ln_len

    return {
        'cores': np.array(flat_cores, dtype=np.int32),
        'groups': np.array(flat_groups, dtype=np.float64),
        'ends_y': np.array(flat_ends_y, dtype=np.bool_),
        'starts_qo': np.array(flat_starts_qo, dtype=np.bool_),
        'word_id': np.array(flat_word_id, dtype=np.int32),
        'left': np.array(left_idx, dtype=np.int32),
        'right': np.array(right_idx, dtype=np.int32),
    }


def run_shuffle_test(lines, c2id, top_n, K, mode: str, n_shuf: int, seed: int):
    data = build_flat_arrays(lines, c2id, top_n, mode)
    cores = data['cores']
    groups = data['groups']
    left = data['left']
    right = data['right']
    n_tok = len(cores)

    a_real = cores[left]
    b_real = cores[right]
    n_pairs = len(a_real)
    r_plug, r_mm, r_mab = mi_plugin_and_mm_fast(a_real, b_real, K)

    rng = np.random.default_rng(seed)
    s_plugs = np.empty(n_shuf)
    s_mms = np.empty(n_shuf)
    s_mabs = np.empty(n_shuf)

    for t in range(n_shuf):
        order = np.argsort(groups + rng.random(n_tok))
        sc = cores[order]
        s_plugs[t], s_mms[t], s_mabs[t] = mi_plugin_and_mm_fast(sc[left], sc[right], K)

    mean_plug = float(np.mean(s_plugs))
    mean_mm = float(np.mean(s_mms))
    sd_mm = float(np.std(s_mms, ddof=1))
    exc_plug = r_plug - mean_plug
    exc_mm = r_mm - mean_mm
    p_mm_high = (int(np.sum(s_mms >= r_mm)) + 1) / (n_shuf + 1)
    p_mm_low = (int(np.sum(s_mms <= r_mm)) + 1) / (n_shuf + 1)
    z_mm = exc_mm / sd_mm if sd_mm > 0 else float('nan')

    return {
        'n_pairs': n_pairs,
        'r_plug': r_plug, 's_plug': mean_plug, 'exc_plug': exc_plug,
        'r_mm': r_mm, 's_mm': mean_mm, 'sd_mm': sd_mm, 'exc_mm': exc_mm,
        'z_mm': z_mm, 'p_high': p_mm_high, 'p_low': p_mm_low,
        'r_mab': r_mab, 's_mab': float(np.mean(s_mabs)),
    }


def run_filtered_line_shuffle_suite(lines, c2id, top_n, K, n_shuf: int, seed: int, mode: str = 'line'):
    """
    Vectorized within-line shuffle evaluating all boundary/repetition filters on the same
    within-line token permutations (tokens moved as whole (word, core) units).
    """
    data = build_flat_arrays(lines, c2id, top_n, mode)
    cores = data['cores']
    groups = data['groups']
    ends_y = data['ends_y']
    starts_qo = data['starts_qo']
    word_id = data['word_id']
    left = data['left']
    right = data['right']
    n_tok = len(cores)

    filter_defs = [
        ('All adjacent pairs', lambda c1, c2, y1, q2, w1, w2: np.ones(len(c1), dtype=np.bool_)),
        ('Excl. (-y -> qo-) pairs', lambda c1, c2, y1, q2, w1, w2: ~(y1 & q2)),
        ('Excl. ALL next=qo- pairs', lambda c1, c2, y1, q2, w1, w2: ~q2),
        ('Excl. ALL prev=-y pairs', lambda c1, c2, y1, q2, w1, w2: ~y1),
        ('Excl. exact word repeat (w1==w2)', lambda c1, c2, y1, q2, w1, w2: w1 != w2),
        ('Excl. core repeat (C1==C2)', lambda c1, c2, y1, q2, w1, w2: c1 != c2),
        ('Excl. (-y->qo-) & core repeat', lambda c1, c2, y1, q2, w1, w2: (~(y1 & q2)) & (c1 != c2)),
        ('Excl. next=qo- & core repeat', lambda c1, c2, y1, q2, w1, w2: (~q2) & (c1 != c2)),
    ]

    # Real values
    c1_r, c2_r = cores[left], cores[right]
    y1_r, q2_r = ends_y[left], starts_qo[right]
    w1_r, w2_r = word_id[left], word_id[right]

    real_res = []
    for label, fn in filter_defs:
        m = fn(c1_r, c2_r, y1_r, q2_r, w1_r, w2_r)
        _, r_mm, _ = mi_plugin_and_mm_fast(c1_r[m], c2_r[m], K)
        real_res.append((label, int(np.sum(m)), r_mm))

    rng = np.random.default_rng(seed)
    s_mms = np.empty((len(filter_defs), n_shuf))

    for t in range(n_shuf):
        order = np.argsort(groups + rng.random(n_tok))
        sc = cores[order]
        sy = ends_y[order]
        sq = starts_qo[order]
        sw = word_id[order]

        c1, c2 = sc[left], sc[right]
        y1, q2 = sy[left], sq[right]
        w1, w2 = sw[left], sw[right]

        for fi, (_, fn) in enumerate(filter_defs):
            m = fn(c1, c2, y1, q2, w1, w2)
            _, s_mms[fi, t], _ = mi_plugin_and_mm_fast(c1[m], c2[m], K)

    results = []
    for fi, (label, n_real, r_mm) in enumerate(real_res):
        arr = s_mms[fi]
        mean_mm = float(np.mean(arr))
        sd_mm = float(np.std(arr, ddof=1))
        exc_mm = r_mm - mean_mm
        z_mm = exc_mm / sd_mm if sd_mm > 0 else float('nan')
        p_high = (int(np.sum(arr >= r_mm)) + 1) / (n_shuf + 1)
        results.append({
            'label': label, 'n_real': n_real,
            'r_mm': r_mm, 's_mm': mean_mm, 'exc_mm': exc_mm,
            'z_mm': z_mm, 'p_high': p_high,
        })
    return results


def analyze_pair_anatomy(lines, top_cores, n_shuf: int, seed: int, interior_only: bool = False):
    top_n = len(top_cores)
    K = top_n + 1
    labels = list(top_cores) + ['<OTHER>']
    c2id = {c: i for i, c in enumerate(top_cores)}

    mode = 'line_interior' if interior_only else 'line'
    data = build_flat_arrays(lines, c2id, top_n, mode)
    cores = data['cores']
    groups = data['groups']
    left = data['left']
    right = data['right']
    n_tok = len(cores)

    a_real = cores[left]
    b_real = cores[right]
    n_pairs = len(a_real)

    obs_mat = np.bincount(a_real * K + b_real, minlength=K * K).reshape(K, K)

    rng = np.random.default_rng(seed)
    sum_mat = np.zeros((K, K), dtype=np.float64)
    sum2_mat = np.zeros((K, K), dtype=np.float64)
    ge_mat = np.zeros((K, K), dtype=np.int32)
    le_mat = np.zeros((K, K), dtype=np.int32)

    for _ in range(n_shuf):
        order = np.argsort(groups + rng.random(n_tok))
        sc = cores[order]
        m = np.bincount(sc[left] * K + sc[right], minlength=K * K).reshape(K, K)
        sum_mat += m
        sum2_mat += m * m
        ge_mat += (m >= obs_mat)
        le_mat += (m <= obs_mat)

    mean_mat = sum_mat / n_shuf
    var_mat = np.maximum(0.0, (sum2_mat - n_shuf * mean_mat * mean_mat) / (n_shuf - 1))
    sd_mat = np.sqrt(var_mat)

    pa = obs_mat.sum(axis=1) / n_pairs
    pb = obs_mat.sum(axis=0) / n_pairs
    pab = obs_mat / n_pairs

    records = []
    self_mi = 0.0
    nonself_mi = 0.0
    other_mi = 0.0

    for i in range(K):
        for j in range(K):
            mi_c = 0.0
            if pab[i, j] > 0 and pa[i] > 0 and pb[j] > 0:
                mi_c = float(pab[i, j] * math.log2(pab[i, j] / (pa[i] * pb[j])))
            if i == top_n or j == top_n:
                other_mi += mi_c
                continue
            if i == j:
                self_mi += mi_c
            else:
                nonself_mi += mi_c

            obs = int(obs_mat[i, j])
            exp = float(mean_mat[i, j])
            sd = float(sd_mat[i, j])
            z = (obs - exp) / sd if sd > 0 else 0.0
            p_hi = (int(ge_mat[i, j]) + 1) / (n_shuf + 1)
            p_lo = (int(le_mat[i, j]) + 1) / (n_shuf + 1)
            p_two = min(1.0, 2.0 * min(p_hi, p_lo))
            ratio = obs / exp if exp > 0 else float('inf')

            rev_obs = int(obs_mat[j, i])
            if i != j and (obs + rev_obs) > 0:
                p_asym = float(binomtest(obs, obs + rev_obs, 0.5).pvalue)
            else:
                p_asym = 1.0

            records.append({
                'c1': labels[i], 'c2': labels[j], 'is_self': (i == j),
                'obs': obs, 'exp': exp, 'sd': sd, 'diff': obs - exp,
                'ratio': ratio, 'z': z, 'p_hi': p_hi, 'p_lo': p_lo, 'p_two': p_two,
                'mi_c': mi_c, 'rev_obs': rev_obs, 'p_asym': p_asym,
            })

    m_tests = len(records)
    sorted_idx = sorted(range(m_tests), key=lambda idx: records[idx]['p_two'])
    prev_q = 1.0
    for rank_rev, idx in enumerate(reversed(sorted_idx)):
        rank = m_tests - rank_rev
        q = min(prev_q, records[idx]['p_two'] * m_tests / rank)
        records[idx]['q_fdr'] = q
        prev_q = q

    return records, {
        'n_pairs': n_pairs,
        'self_mi': self_mi,
        'nonself_mi': nonself_mi,
        'other_mi': other_mi,
        'total_mi': self_mi + nonself_mi + other_mi,
    }


def main():
    parser = argparse.ArgumentParser(description="Voynich CoreMI hierarchical shuffle & pair anatomy (Priority A)")
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shuffles', type=int, default=1000)
    args = parser.parse_args()

    t0 = time.time()
    lines = parse_corpus(args.filepath)
    all_words = [w for ln in lines for w in ln['words']]
    all_cores = [c for ln in lines for c in ln['cores']]
    core_counts = Counter(all_cores)
    n_folios = len({ln['folio'] for ln in lines})
    n_paras = len({ln['para_id'] for ln in lines})
    n_lines = len(lines)

    print("================================================================================")
    print("VOYNICH CORE-TO-CORE MI HIERARCHICAL SHUFFLE & ANATOMY LOG (v4.4 / Priority A)")
    print("================================================================================")
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}")
    print(f"Random Seed : {args.seed} | Shuffles: {args.shuffles}")
    print(f"Corpus      : {len(all_words)} tokens, {len(core_counts)} unique cores (v4 canonical)")
    print(f"Structure   : {n_folios} folios, {n_paras} paragraphs (<%>..<$>), {n_lines} non-empty lines")
    print("================================================================================", flush=True)

    # -------------------------------------------------------------------------
    # [1] HIERARCHICAL SHUFFLE CONTROLS
    # -------------------------------------------------------------------------
    print("\n=== [1] HIERARCHICAL SHUFFLE CONTROLS (Miller-Madow MI, bits) ===")
    modes = [
        ('folio', 'Within-Folio'),
        ('para', 'Within-Paragraph'),
        ('line', 'Within-Line'),
        ('line_interior', 'Within-Line (Interior)'),
    ]

    for top_n in [5, 10, 20, 30, 50]:
        top_set = [c for c, _ in core_counts.most_common(top_n)]
        c2id = {c: i for i, c in enumerate(top_set)}
        K = top_n + 1
        print(f"\n--- Top {top_n:2d} + Other (K={K}) ---")
        print(f"  {'Baseline':<24} | {'n_pairs':>7} | {'Real_MM':>8} | {'Shuf_MM':>8} | {'Excess':>9} | {'Z':>7} | {'p_high':>7}")
        for mode_key, mode_label in modes:
            res = run_shuffle_test(lines, c2id, top_n, K, mode_key, args.shuffles, args.seed)
            print(f"  {mode_label:<24} | {res['n_pairs']:7d} | {res['r_mm']:8.5f} | {res['s_mm']:8.5f} | {res['exc_mm']:+9.5f} | {res['z_mm']:7.2f} | {res['p_high']:7.4f}", flush=True)

    # -------------------------------------------------------------------------
    # [2] BOUNDARY RULE (-y -> qo-) & REPETITION CONTROLS
    # -------------------------------------------------------------------------
    print("\n=== [2] BOUNDARY RULE (-y -> qo-) & REPETITION CONTROLS ===")
    for top_n in [20, 50]:
        top_set = [c for c, _ in core_counts.most_common(top_n)]
        c2id = {c: i for i, c in enumerate(top_set)}
        K = top_n + 1
        for mode_key, mode_label in [('line', 'Within-Line'), ('line_interior', 'Within-Line (Interior)')]:
            print(f"\n--- Top {top_n} + Other (K={K}), {mode_label} ({args.shuffles} runs) ---")
            print(f"  {'Filter':<34} | {'n_real':>7} | {'Real_MM':>8} | {'Shuf_MM':>8} | {'Excess':>9} | {'Z':>7} | {'p_high':>7}")
            suite = run_filtered_line_shuffle_suite(lines, c2id, top_n, K, args.shuffles, args.seed, mode=mode_key)
            for res in suite:
                print(f"  {res['label']:<34} | {res['n_real']:7d} | {res['r_mm']:8.5f} | {res['s_mm']:8.5f} | {res['exc_mm']:+9.5f} | {res['z_mm']:7.2f} | {res['p_high']:7.4f}", flush=True)

    # -------------------------------------------------------------------------
    # [3] CURRIER LANGUAGE A vs B STRATIFICATION
    # -------------------------------------------------------------------------
    print("\n=== [3] CURRIER LANGUAGE A vs B STRATIFICATION (Top 20 + Other, K=21) ===")
    top20 = [c for c, _ in core_counts.most_common(20)]
    c2id_20 = {c: i for i, c in enumerate(top20)}
    for lang_val in ['A', 'B']:
        sub_lines = [ln for ln in lines if ln['lang'] == lang_val]
        print(f"\n--- Currier Language {lang_val} ({len(sub_lines)} lines) ---")
        print(f"  {'Baseline':<24} | {'n_pairs':>7} | {'Real_MM':>8} | {'Shuf_MM':>8} | {'Excess':>9} | {'Z':>7} | {'p_high':>7}")
        for mode_key, mode_label in modes:
            res = run_shuffle_test(sub_lines, c2id_20, 20, 21, mode_key, args.shuffles, args.seed)
            print(f"  {mode_label:<24} | {res['n_pairs']:7d} | {res['r_mm']:8.5f} | {res['s_mm']:8.5f} | {res['exc_mm']:+9.5f} | {res['z_mm']:7.2f} | {res['p_high']:7.4f}", flush=True)

    # -------------------------------------------------------------------------
    # [4] PAIR-LEVEL ANATOMY (Top 20 cores)
    # -------------------------------------------------------------------------
    print("\n=== [4] PAIR-LEVEL ANATOMY (Top 20 Cores, Within-Line Shuffle) ===")
    print(f"Top 20 cores: {', '.join(f'{c}({core_counts[c]})' for c in top20)}")

    for label_scope, int_only in [("ALL WITHIN-LINE PAIRS", False), ("INTERIOR-ONLY PAIRS (excl. line-start & line-end)", True)]:
        records, summary = analyze_pair_anatomy(lines, top20, args.shuffles, args.seed, interior_only=int_only)
        print(f"\n--- {label_scope} (n_pairs={summary['n_pairs']}) ---")
        print(f"  Plugin MI decomposition: Total={summary['total_mi']:.5f}b | Self(C1==C2)={summary['self_mi']:.5f}b | NonSelf(Top20)={summary['nonself_mi']:.5f}b | Other={summary['other_mi']:.5f}b")
        sig_fdr = [r for r in records if r['q_fdr'] < 0.05]
        print(f"  Significant pairs (BH-FDR q < 0.05 out of 400): {len(sig_fdr)} (enriched: {sum(r['z'] > 0 for r in sig_fdr)}, depleted: {sum(r['z'] < 0 for r in sig_fdr)})")

        print("\n  [Top 15 ENRICHED pairs vs Within-Line Shuffle]")
        print(f"  {'Pair (C1 -> C2)':<16} | {'Obs':>5} | {'Exp':>6} | {'Ratio':>6} | {'Z':>6} | {'q_FDR':>7} | {'Rev':>5} | {'p_asym':>9}")
        for r in sorted(records, key=lambda x: x['z'], reverse=True)[:15]:
            pair_str = f"{r['c1']} -> {r['c2']}" + ("*" if r['is_self'] else "")
            print(f"  {pair_str:<16} | {r['obs']:5d} | {r['exp']:6.1f} | {r['ratio']:6.2f} | {r['z']:+6.2f} | {r['q_fdr']:7.4f} | {r['rev_obs']:5d} | {r['p_asym']:9.2e}")

        print("\n  [Top 10 DEPLETED pairs vs Within-Line Shuffle]")
        print(f"  {'Pair (C1 -> C2)':<16} | {'Obs':>5} | {'Exp':>6} | {'Ratio':>6} | {'Z':>6} | {'q_FDR':>7} | {'Rev':>5} | {'p_asym':>9}")
        for r in sorted(records, key=lambda x: x['z'])[:10]:
            pair_str = f"{r['c1']} -> {r['c2']}" + ("*" if r['is_self'] else "")
            print(f"  {pair_str:<16} | {r['obs']:5d} | {r['exp']:6.1f} | {r['ratio']:6.2f} | {r['z']:+6.2f} | {r['q_fdr']:7.4f} | {r['rev_obs']:5d} | {r['p_asym']:9.2e}")

    # -------------------------------------------------------------------------
    # [5] WORD-LEVEL BREAKDOWN OF TOP ENRICHED INTERIOR PAIRS
    # -------------------------------------------------------------------------
    print("\n=== [5] WORD-LEVEL BREAKDOWN OF TOP ENRICHED INTERIOR PAIRS ===")
    records_int, _ = analyze_pair_anatomy(lines, top20, args.shuffles, args.seed, interior_only=True)
    top_enr = sorted(records_int, key=lambda x: x['z'], reverse=True)[:15]

    pair_word_counts = defaultdict(Counter)
    pair_y_qo = defaultdict(lambda: [0, 0])
    for ln in lines:
        ws = ln['words']
        cs = ln['cores']
        if len(ws) < 4:
            continue
        for i in range(1, len(ws) - 2):
            key = (cs[i], cs[i + 1])
            pair_word_counts[key][(ws[i], ws[i + 1])] += 1
            pair_y_qo[key][1] += 1
            if ws[i].endswith('y') and ws[i + 1].startswith('qo'):
                pair_y_qo[key][0] += 1

    for r in top_enr:
        key = (r['c1'], r['c2'])
        yqo, tot = pair_y_qo[key]
        pct = 100.0 * yqo / tot if tot else 0.0
        top_w = ", ".join(f"{w1} {w2}({cnt})" for (w1, w2), cnt in pair_word_counts[key].most_common(5))
        print(f"  {r['c1']:<5} -> {r['c2']:<5} (Obs={tot:3d}, Z={r['z']:+5.2f}, -y->qo-={pct:4.1f}%): {top_w}")

    # -------------------------------------------------------------------------
    # [6] PROGRESSIVE EXCLUSION OF SHORT TOKENS & STRICT RESIDUAL PAIR ANATOMY
    # -------------------------------------------------------------------------
    print("\n=== [6] PROGRESSIVE EXCLUSION ON INTERIOR-ONLY PAIRS (Top 20 + Other, Within-Line Shuffle) ===")
    data_int = build_flat_arrays(lines, c2id_20, 20, 'line_interior')
    words_int = [w for ln in lines if len(ln['words']) >= 4 for w in ln['words'][1:-1]]
    wlen_int = np.array([len(w) for w in words_int], dtype=np.int32)
    is_aiin_int = np.array([w in ('aiin', 'ain', 'oiin', 'aiir') for w in words_int], dtype=np.bool_)

    c_i = data_int['cores']
    g_i = data_int['groups']
    y_i = data_int['ends_y']
    q_i = data_int['starts_qo']
    l_i, r_i = data_int['left'], data_int['right']
    n_tok_i = len(c_i)

    prog_filters = [
        ('Base: Interior Excl. next=qo- & C1==C2', lambda c1, c2, y1, q2, l1, l2, a2: (~q2) & (c1 != c2)),
        ('+ Excl. 1-char words (len<=1)',          lambda c1, c2, y1, q2, l1, l2, a2: (~q2) & (c1 != c2) & (l1 >= 2) & (l2 >= 2)),
        ('+ Excl. 1-char & w2 in {aiin,ain,oiin}', lambda c1, c2, y1, q2, l1, l2, a2: (~q2) & (c1 != c2) & (l1 >= 2) & (l2 >= 2) & (~a2)),
        ('+ Excl. 1-char, aiin, AND prev=-y',      lambda c1, c2, y1, q2, l1, l2, a2: (~q2) & (c1 != c2) & (l1 >= 2) & (l2 >= 2) & (~a2) & (~y1)),
        ('+ Excl. ALL <=2-char words (len<=2)',    lambda c1, c2, y1, q2, l1, l2, a2: (~q2) & (c1 != c2) & (l1 >= 3) & (l2 >= 3)),
    ]

    c1_r, c2_r = c_i[l_i], c_i[r_i]
    y1_r, q2_r = y_i[l_i], q_i[r_i]
    l1_r, l2_r = wlen_int[l_i], wlen_int[r_i]
    a2_r = is_aiin_int[r_i]

    rng_p = np.random.default_rng(args.seed)
    s_prog = np.empty((len(prog_filters), args.shuffles))
    K21 = 21
    sum_strict = np.zeros((K21, K21), dtype=np.float64)
    sum2_strict = np.zeros((K21, K21), dtype=np.float64)

    for t in range(args.shuffles):
        order = np.argsort(g_i + rng_p.random(n_tok_i))
        sc, sy, sq, sl, sa = c_i[order], y_i[order], q_i[order], wlen_int[order], is_aiin_int[order]
        c1, c2 = sc[l_i], sc[r_i]
        y1, q2 = sy[l_i], sq[r_i]
        l1, l2 = sl[l_i], sl[r_i]
        a2 = sa[r_i]
        for fi, (_, fn) in enumerate(prog_filters):
            m = fn(c1, c2, y1, q2, l1, l2, a2)
            _, s_prog[fi, t], _ = mi_plugin_and_mm_fast(c1[m], c2[m], K21)
            if fi == len(prog_filters) - 1:
                mat = np.bincount(c1[m] * K21 + c2[m], minlength=K21 * K21).reshape(K21, K21)
                sum_strict += mat
                sum2_strict += mat * mat

    print(f"  {'Filter':<42} | {'n_real':>6} | {'Real_MM':>8} | {'Shuf_MM':>8} | {'Excess':>9} | {'Z':>7} | {'p_high':>7}")
    for fi, (lbl, fn) in enumerate(prog_filters):
        m = fn(c1_r, c2_r, y1_r, q2_r, l1_r, l2_r, a2_r)
        _, r_mm, _ = mi_plugin_and_mm_fast(c1_r[m], c2_r[m], K21)
        s_mean = float(np.mean(s_prog[fi]))
        s_sd = float(np.std(s_prog[fi], ddof=1))
        exc = r_mm - s_mean
        z = exc / s_sd if s_sd > 0 else float('nan')
        p_hi = (int(np.sum(s_prog[fi] >= r_mm)) + 1) / (args.shuffles + 1)
        print(f"  {lbl:<42} | {int(np.sum(m)):6d} | {r_mm:8.5f} | {s_mean:8.5f} | {exc:+9.5f} | {z:+7.2f} | {p_hi:7.4f}")

    m_strict_r = prog_filters[-1][1](c1_r, c2_r, y1_r, q2_r, l1_r, l2_r, a2_r)
    obs_strict = np.bincount(c1_r[m_strict_r] * K21 + c2_r[m_strict_r], minlength=K21 * K21).reshape(K21, K21)
    exp_strict = sum_strict / args.shuffles
    sd_strict = np.sqrt(np.maximum(0.0, (sum2_strict - args.shuffles * exp_strict * exp_strict) / (args.shuffles - 1)))

    strict_recs = []
    for i in range(20):
        for j in range(20):
            if i == j:
                continue
            o, e, s = int(obs_strict[i, j]), float(exp_strict[i, j]), float(sd_strict[i, j])
            z = (o - e) / s if s > 0 else 0.0
            strict_recs.append((z, top20[i], top20[j], o, e))

    print("\n  [Top 10 ENRICHED pairs: Interior, Excl. next=qo-, C1!=C2, word len >= 3]")
    for z, c1, c2, o, e in sorted(strict_recs, reverse=True)[:10]:
        print(f"    {c1:<5} -> {c2:<5} | Obs={o:4d} | Exp={e:5.1f} | Ratio={o / e if e > 0 else 0:5.2f} | Z={z:+6.2f}")

    print("\n  [Top 10 DEPLETED pairs: Interior, Excl. next=qo-, C1!=C2, word len >= 3]")
    for z, c1, c2, o, e in sorted(strict_recs)[:10]:
        print(f"    {c1:<5} -> {c2:<5} | Obs={o:4d} | Exp={e:5.1f} | Ratio={o / e if e > 0 else 0:5.2f} | Z={z:+6.2f}")

    print("\n--------------------------------------------------------------------------------")
    print(f"Elapsed: {time.time() - t0:.1f}s")
    print("================================================================================")


if __name__ == '__main__':
    main()
