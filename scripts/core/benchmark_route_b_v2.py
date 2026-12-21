#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Route B v2: Zero-Leakage, Primary-Source Benchmark
==================================================================================

Addresses all methodological requirements from third-party peer review of Route B v1:
  1. Strict Zero-Leakage Split:
     - TRAIN = 102 Odd folios (16,201 tokens, 4,788 types; 57 Lang A / 41 Lang B / 4 None)
     - TEST  = 102 Even folios (15,692 tokens, 4,808 types; 57 Lang A / 40 Lang B / 5 None)
     All parametric models are fitted ONLY on TRAIN and evaluated on the held-out TEST template.
  2. Authentic Historical Plaintext Baselines (bundled under data/external/naibbe/):
     - 14th-c. Italian: Dante, Divina Commedia (30 random-offset 15,692-token slices)
     - Classical Latin: Pliny the Elder, Naturalis Historia Book 16 (native 8,999 tokens, no wrap)
  3. Direct Comparison with Unmodified Official Primary-Source Outputs & Generators:
     - Naibbe Cipher (Greshko 2025, Cryptologia): official published Pliny ciphertext + 30-seed runs of official naibbe_v2.py on Dante
     - Self-Citation (Timm & Schinner 2020, Cryptologia): official published generated_text.txt + 30 independent runs of official text-generator.jar
  4. Strict Evaluation Controls:
     - Exact matched token count (N=15,692) and folio/line layout template
     - Script-independent universal composite distance (D_univ, 5 metrics) for ALL models
     - Voynich-script composite distance (D_voy, 8 metrics, including Priority A CoreMI & ch/sh repulsion) for all Voynich-alphabet models
     - 30-seed mean and 95% confidence intervals (t-distribution, df=29)
     - 1,000-shuffle rank p-values for primary single-corpus evaluations

Usage:
    python3 benchmark_route_b_v2.py ZL3b-n.txt [--seed 42] [--n-seeds 30]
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
import shutil
import random
import tempfile
import argparse
import platform
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy
from scipy.stats import ks_2samp, t as student_t

from analyze_core_mi_anatomy import (
    parse_corpus, get_core, mi_plugin_and_mm_fast, PREFIXES, SUFFIXES
)

# -----------------------------------------------------------------------------
# Layout Mapping Helper
# -----------------------------------------------------------------------------
def map_tokens_to_template(tokens, template_lines):
    """Map a flat list of tokens onto the exact (folio, line_length) template."""
    needed = sum(len(ln['words']) for ln in template_lines)
    if len(tokens) < needed:
        raise ValueError(f"Not enough tokens: got {len(tokens)}, need {needed}")
    mapped = []
    idx = 0
    for ln in template_lines:
        L = len(ln['words'])
        ws = tokens[idx:idx + L]
        idx += L
        mapped.append({
            'folio': ln['folio'],
            'para_id': ln['para_id'],
            'lang': ln['lang'],
            'words': ws,
            'cores': [get_core(w) for w in ws],
        })
    return mapped


def truncate_template(template_lines, max_tokens: int):
    """Truncate template lines cleanly to at most max_tokens without splitting a line arbitrarily."""
    out = []
    tot = 0
    for ln in template_lines:
        L = len(ln['words'])
        if tot + L <= max_tokens:
            out.append(ln)
            tot += L
        else:
            rem = max_tokens - tot
            if rem >= 4:
                out.append({
                    'folio': ln['folio'],
                    'para_id': ln['para_id'],
                    'lang': ln['lang'],
                    'words': ln['words'][:rem],
                    'cores': ln['cores'][:rem],
                })
                tot += rem
            break
    return out


# -----------------------------------------------------------------------------
# Pre-Registered Unembedded Metrics
# -----------------------------------------------------------------------------
def compute_h2_char(words):
    """Character conditional entropy H(c_t | c_{t-1}) with word boundary markers ^ and $."""
    bi = Counter()
    uni = Counter()
    for w in words:
        s = '^' + w + '$'
        for i in range(len(s) - 1):
            uni[s[i]] += 1
            bi[(s[i], s[i + 1])] += 1
    total = sum(bi.values())
    if total == 0:
        return 0.0
    h2 = 0.0
    for (c1, c2), cnt in bi.items():
        p_xy = cnt / total
        p_y_given_x = cnt / uni[c1]
        h2 -= p_xy * math.log2(p_y_given_x)
    return h2


def compute_heaps_beta(words):
    """Heaps' law exponent beta via OLS log-log slope of V(n) vs n."""
    n_tot = len(words)
    checkpoints = np.linspace(max(500, n_tot // 20), n_tot, 20, dtype=int)
    seen = set()
    xs, ys = [], []
    cp_idx = 0
    for i, w in enumerate(words, 1):
        seen.add(w)
        while cp_idx < len(checkpoints) and i == checkpoints[cp_idx]:
            xs.append(math.log(i))
            ys.append(math.log(len(seen)))
            cp_idx += 1
    xs = np.array(xs)
    ys = np.array(ys)
    slope = float(np.polyfit(xs, ys, 1)[0])
    return slope


def word_char_bigrams(w):
    s = '^' + w + '$'
    return frozenset(s[i:i + 2] for i in range(len(s) - 1))


def compute_adj_sim_excess(lines, n_shuf: int, rng):
    """Excess adjacent-word character-bigram Jaccard similarity minus within-line shuffle."""
    # Precompute unique word bigram sets
    bg_cache = {}
    flat_words = []
    flat_groups = []
    left, right = [], []
    pos = 0
    for gi, ln in enumerate(lines):
        ws = ln['words']
        L = len(ws)
        for j, w in enumerate(ws):
            if w not in bg_cache:
                bg_cache[w] = word_char_bigrams(w)
            flat_words.append(w)
            flat_groups.append(gi)
            if j + 1 < L:
                left.append(pos + j)
                right.append(pos + j + 1)
        pos += L

    # Map words to int IDs and cache pairwise jaccard lazily
    w2id = {}
    id2bg = []
    flat_ids = np.empty(len(flat_words), dtype=np.int32)
    for i, w in enumerate(flat_words):
        wid = w2id.get(w)
        if wid is None:
            wid = len(id2bg)
            w2id[w] = wid
            id2bg.append(bg_cache[w])
        flat_ids[i] = wid

    sim_cache = {}

    def mean_pair_sim(ids_arr):
        tot = 0.0
        a = ids_arr[left]
        b = ids_arr[right]
        for x, y in zip(a.tolist(), b.tolist()):
            if x == y:
                tot += 1.0
                continue
            key = (x, y) if x < y else (y, x)
            val = sim_cache.get(key)
            if val is None:
                s1, s2 = id2bg[x], id2bg[y]
                u = len(s1 | s2)
                val = len(s1 & s2) / u if u else 0.0
                sim_cache[key] = val
            tot += val
        return tot / len(a) if len(a) else 0.0

    real_sim = mean_pair_sim(flat_ids)
    groups = np.array(flat_groups, dtype=np.float64)
    n_tok = len(flat_ids)
    shuf_sims = np.empty(n_shuf)
    for t in range(n_shuf):
        order = np.argsort(groups + rng.random(n_tok))
        shuf_sims[t] = mean_pair_sim(flat_ids[order])
    exc = real_sim - float(np.mean(shuf_sims))
    return real_sim, exc


def compute_line_init_tvd(lines):
    """Total Variation Distance between line-initial and mid-line first-character distributions."""
    init_c = Counter()
    mid_c = Counter()
    for ln in lines:
        ws = ln['words']
        if len(ws) < 2:
            continue
        init_c[ws[0][0]] += 1
        for w in ws[1:]:
            mid_c[w[0]] += 1
    n1 = sum(init_c.values())
    n2 = sum(mid_c.values())
    if n1 == 0 or n2 == 0:
        return 0.0
    chars = set(init_c.keys()) | set(mid_c.keys())
    tvd = 0.5 * sum(abs(init_c[c] / n1 - mid_c[c] / n2) for c in chars)
    return float(tvd)


def compute_tf2_folio_z(lines, n_shuf: int, rng):
    """Z-score of single-folio TF==2 words vs corpus-wide folio-assignment shuffle."""
    folio_ids = []
    word_ids = []
    w2id = {}
    f2id = {}
    for ln in lines:
        fid = f2id.setdefault(ln['folio'], len(f2id))
        for w in ln['words']:
            wid = w2id.setdefault(w, len(w2id))
            folio_ids.append(fid)
            word_ids.append(wid)

    word_ids = np.array(word_ids, dtype=np.int32)
    folio_ids = np.array(folio_ids, dtype=np.int32)
    counts = np.bincount(word_ids)
    tf2_words = np.where(counts == 2)[0]
    if len(tf2_words) == 0:
        return 0.0, 0

    # Positions of all TF==2 tokens: each TF==2 word appears exactly twice
    is_tf2 = (counts[word_ids] == 2)
    tf2_w = word_ids[is_tf2]
    tf2_f = folio_ids[is_tf2]
    # Sort by word_id so consecutive pairs (2k, 2k+1) are the two occurrences of the same word
    order_w = np.argsort(tf2_w)
    f_pairs = tf2_f[order_w].reshape(-1, 2)
    obs = int(np.sum(f_pairs[:, 0] == f_pairs[:, 1]))

    # Under corpus-wide shuffle, we permute folio_ids across all tokens and check the same pairs
    # Equivalent to drawing 2*M folio_ids without replacement from folio_ids!
    n_tot = len(folio_ids)
    n_tf2_tok = len(tf2_w)
    shuf_obs = np.empty(n_shuf)
    for t in range(n_shuf):
        draw = rng.choice(folio_ids, size=n_tf2_tok, replace=False).reshape(-1, 2)
        shuf_obs[t] = np.sum(draw[:, 0] == draw[:, 1])

    sd = float(np.std(shuf_obs, ddof=1))
    mean = float(np.mean(shuf_obs))
    z = (obs - mean) / sd if sd > 0 else 0.0
    return z, obs


def compute_y_to_qo_logOR(lines):
    """Within-line log Odds Ratio of (next starts with 'qo') given (prev ends with 'y')."""
    a = b = c = d = 0  # a: y->qo, b: y->!qo, c: !y->qo, d: !y->!qo
    for ln in lines:
        ws = ln['words']
        for i in range(len(ws) - 1):
            y1 = ws[i].endswith('y')
            q2 = ws[i + 1].startswith('qo')
            if y1 and q2:
                a += 1
            elif y1 and not q2:
                b += 1
            elif not y1 and q2:
                c += 1
            else:
                d += 1
    if (a + c) == 0:
        return float('nan')
    # Haldane-Anscombe 0.5 correction if any cell is 0
    aa, bb, cc, dd = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if min(a, b, c, d) == 0 else (a, b, c, d)
    return math.log((aa * dd) / (bb * cc))


def compute_core_mi_and_anatomy(lines, n_shuf: int, rng):
    """
    Priority A unembedded metrics on Within-Line Interior-Only pairs (Top 20 + Other):
      - core_mi_int_exc: Miller-Madow CoreMI excess over within-line interior shuffle
      - core_mi_noqo_exc: Same after excluding next=qo- and C1==C2
      - chsh_repul_logR: log(Obs/Exp) of (ch->sh + sh->ch) under within-line interior shuffle
      - k_chsh_ratio: Obs/Exp of (k->ch + k->sh) under within-line interior shuffle
      - ol_chsh_ratio: Obs/Exp of (ol->ch + ol->sh) under within-line interior shuffle
      - p_mi_high: empirical rank p-value of core_mi_int_exc
    """
    all_cores = [c for ln in lines for c in ln['cores']]
    core_counts = Counter(all_cores)
    top20 = [c for c, _ in core_counts.most_common(20)]
    c2id = {c: i for i, c in enumerate(top20)}
    K = 21

    flat_cores = []
    flat_groups = []
    flat_qo = []
    left, right = [], []
    pos = 0
    for gi, ln in enumerate(lines):
        ws = ln['words']
        cs = ln['cores']
        if len(ws) < 4:
            continue
        sub_w = ws[1:-1]
        sub_c = cs[1:-1]
        L = len(sub_w)
        for j in range(L):
            flat_cores.append(c2id.get(sub_c[j], 20))
            flat_groups.append(gi)
            flat_qo.append(sub_w[j].startswith('qo'))
            if j + 1 < L:
                left.append(pos + j)
                right.append(pos + j + 1)
        pos += L

    cores = np.array(flat_cores, dtype=np.int32)
    groups = np.array(flat_groups, dtype=np.float64)
    starts_qo = np.array(flat_qo, dtype=np.bool_)
    left = np.array(left, dtype=np.int32)
    right = np.array(right, dtype=np.int32)
    n_tok = len(cores)

    c1_r, c2_r = cores[left], cores[right]
    q2_r = starts_qo[right]
    _, r_mm, _ = mi_plugin_and_mm_fast(c1_r, c2_r, K)

    m_nq_r = (~q2_r) & (c1_r != c2_r)
    _, r_mm_nq, _ = mi_plugin_and_mm_fast(c1_r[m_nq_r], c2_r[m_nq_r], K)

    # Named core indices (may be absent in Italian/Latin)
    idx_ch = c2id.get('ch')
    idx_sh = c2id.get('sh')
    idx_k = c2id.get('k')
    idx_ol = c2id.get('ol')

    def count_named(c1, c2):
        chsh = 0
        k_chsh = 0
        ol_chsh = 0
        if idx_ch is not None and idx_sh is not None:
            chsh = int(np.sum(((c1 == idx_ch) & (c2 == idx_sh)) | ((c1 == idx_sh) & (c2 == idx_ch))))
        if idx_k is not None and (idx_ch is not None or idx_sh is not None):
            m_t = np.zeros(len(c2), dtype=np.bool_)
            if idx_ch is not None:
                m_t |= (c2 == idx_ch)
            if idx_sh is not None:
                m_t |= (c2 == idx_sh)
            k_chsh = int(np.sum((c1 == idx_k) & m_t))
        if idx_ol is not None and (idx_ch is not None or idx_sh is not None):
            m_t = np.zeros(len(c2), dtype=np.bool_)
            if idx_ch is not None:
                m_t |= (c2 == idx_ch)
            if idx_sh is not None:
                m_t |= (c2 == idx_sh)
            ol_chsh = int(np.sum((c1 == idx_ol) & m_t))
        return chsh, k_chsh, ol_chsh

    obs_chsh, obs_k_chsh, obs_ol_chsh = count_named(c1_r, c2_r)

    s_mm = np.empty(n_shuf)
    s_mm_nq = np.empty(n_shuf)
    s_chsh = np.empty(n_shuf)
    s_k_chsh = np.empty(n_shuf)
    s_ol_chsh = np.empty(n_shuf)

    for t in range(n_shuf):
        order = np.argsort(groups + rng.random(n_tok))
        sc = cores[order]
        sq = starts_qo[order]
        a, b = sc[left], sc[right]
        _, s_mm[t], _ = mi_plugin_and_mm_fast(a, b, K)
        m_nq = (~sq[right]) & (a != b)
        _, s_mm_nq[t], _ = mi_plugin_and_mm_fast(a[m_nq], b[m_nq], K)
        s_chsh[t], s_k_chsh[t], s_ol_chsh[t] = count_named(a, b)

    exc_mm = r_mm - float(np.mean(s_mm))
    exc_mm_nq = r_mm_nq - float(np.mean(s_mm_nq))
    p_hi = (int(np.sum(s_mm >= r_mm)) + 1) / (n_shuf + 1)

    exp_chsh = float(np.mean(s_chsh))
    exp_k_chsh = float(np.mean(s_k_chsh))
    exp_ol_chsh = float(np.mean(s_ol_chsh))

    chsh_ratio = (obs_chsh / exp_chsh) if exp_chsh > 0 else float('nan')
    chsh_logR = math.log((obs_chsh + 0.5) / (exp_chsh + 0.5)) if exp_chsh > 0 else float('nan')
    k_chsh_ratio = (obs_k_chsh / exp_k_chsh) if exp_k_chsh > 0 else float('nan')
    ol_chsh_ratio = (obs_ol_chsh / exp_ol_chsh) if exp_ol_chsh > 0 else float('nan')

    return {
        'core_mi_int_exc': exc_mm,
        'core_mi_noqo_exc': exc_mm_nq,
        'p_mi_high': p_hi,
        'chsh_ratio': chsh_ratio,
        'chsh_logR': chsh_logR,
        'k_chsh_ratio': k_chsh_ratio,
        'ol_chsh_ratio': ol_chsh_ratio,
    }


def evaluate_corpus(lines, ref_lens, n_shuf: int, seed: int):
    """Compute full suite of pre-registered unembedded metrics on a line-structured corpus."""
    rng = np.random.default_rng(seed)
    words = [w for ln in lines for w in ln['words']]
    lens = [len(w) for w in words]

    types = len(set(words))
    mean_len = float(np.mean(lens))
    len_ks = float(ks_2samp(lens, ref_lens).statistic)
    h2_char = compute_h2_char(words)
    heaps_beta = compute_heaps_beta(words)
    adj_sim_real, adj_sim_exc = compute_adj_sim_excess(lines, min(n_shuf, 200), rng)
    line_init_tvd = compute_line_init_tvd(lines)
    tf2_z, tf2_obs = compute_tf2_folio_z(lines, min(n_shuf, 200), rng)
    y_to_qo_logOR = compute_y_to_qo_logOR(lines)
    core_res = compute_core_mi_and_anatomy(lines, n_shuf, rng)

    return {
        'tokens': len(words),
        'types': types,
        'mean_len': mean_len,
        'len_ks': len_ks,
        'h2_char': h2_char,
        'heaps_beta': heaps_beta,
        'adj_sim_real': adj_sim_real,
        'adj_sim_exc': adj_sim_exc,
        'line_init_tvd': line_init_tvd,
        'tf2_folio_z': tf2_z,
        'tf2_obs': tf2_obs,
        'y_to_qo_logOR': y_to_qo_logOR,
        **core_res,
    }


# -----------------------------------------------------------------------------
# Zero-Leakage Train-Fitted Models (Fitted strictly on TRAIN Odd Folios)
# -----------------------------------------------------------------------------
def decompose_pcs(w: str):
    """Decompose word into (prefix, core, suffix) using canonical v4 lists."""
    pref = ''
    rem = w
    for p in PREFIXES:
        if rem.startswith(p) and len(rem) - len(p) >= 2:
            if p == 's' and rem.startswith('sh'):
                continue
            pref = p
            rem = rem[len(p):]
            break
    suff = ''
    for s in SUFFIXES:
        if rem.endswith(s) and len(rem) - len(s) >= 1:
            suff = s
            rem = rem[:-len(s)]
            break
    return pref, rem, suff


def fit_train_models(train_lines):
    """Estimate all parameters strictly from TRAIN folios (ZERO access to TEST)."""
    train_words = [w for ln in train_lines for w in ln['words']]
    w_counts = Counter(train_words)
    vocab = list(w_counts.keys())
    w_probs = np.array([w_counts[w] for w in vocab], dtype=np.float64)
    w_probs /= w_probs.sum()

    # 3-slot marginal tables (Prefix, Core, Suffix)
    p_cnt, c_cnt, s_cnt = Counter(), Counter(), Counter()
    for w in train_words:
        p, c, s = decompose_pcs(w)
        p_cnt[p] += 1
        c_cnt[c] += 1
        s_cnt[s] += 1

    def to_dist(cnt):
        ks = list(cnt.keys())
        ps = np.array([cnt[k] for k in ks], dtype=np.float64)
        ps /= ps.sum()
        return ks, ps

    slot_params = (to_dist(p_cnt), to_dist(c_cnt), to_dist(s_cnt))

    # 1st-order word Markov transitions (within-line from TRAIN only)
    trans = defaultdict(Counter)
    line_starts = Counter()
    for ln in train_lines:
        ws = ln['words']
        if not ws:
            continue
        line_starts[ws[0]] += 1
        for i in range(len(ws) - 1):
            trans[ws[i]][ws[i + 1]] += 1

    ls_keys, ls_probs = to_dist(line_starts)
    trans_dist = {w: to_dist(c) for w, c in trans.items()}

    return {
        'unigram': (vocab, w_probs),
        'slot': slot_params,
        'markov': (ls_keys, ls_probs, trans_dist),
    }


def gen_unigram(train_params, template_lines, seed: int):
    rng = np.random.default_rng(seed)
    vocab, probs = train_params['unigram']
    n = sum(len(ln['words']) for ln in template_lines)
    idx = rng.choice(len(vocab), size=n, p=probs)
    toks = [vocab[i] for i in idx]
    return map_tokens_to_template(toks, template_lines)


def gen_slot_cardan(train_params, template_lines, seed: int):
    rng = np.random.default_rng(seed)
    (pk, pp), (ck, cp), (sk, sp) = train_params['slot']
    n = sum(len(ln['words']) for ln in template_lines)
    pi = rng.choice(len(pk), size=n, p=pp)
    ci = rng.choice(len(ck), size=n, p=cp)
    si = rng.choice(len(sk), size=n, p=sp)
    toks = [pk[a] + ck[b] + sk[c] for a, b, c in zip(pi, ci, si)]
    return map_tokens_to_template(toks, template_lines)


def gen_markov_1st(train_params, template_lines, seed: int):
    rng = np.random.default_rng(seed)
    ls_keys, ls_probs, trans_dist = train_params['markov']
    vocab, w_probs = train_params['unigram']
    out = []
    for ln in template_lines:
        L = len(ln['words'])
        ws = []
        w = ls_keys[int(rng.choice(len(ls_keys), p=ls_probs))]
        ws.append(w)
        for _ in range(L - 1):
            td = trans_dist.get(w)
            if td is not None:
                ks, ps = td
                w = ks[int(rng.choice(len(ks), p=ps))]
            else:
                w = vocab[int(rng.choice(len(vocab), p=w_probs))]
            ws.append(w)
        out.append({
            'folio': ln['folio'],
            'para_id': ln['para_id'],
            'lang': ln['lang'],
            'words': ws,
            'cores': [get_core(x) for x in ws],
        })
    return out


# -----------------------------------------------------------------------------
# Official External Generators (Naibbe v2 & Timm-Schinner JAR)
# -----------------------------------------------------------------------------
def load_naibbe_module():
    """Load unmodified official data/external/naibbe/naibbe_v2.py cleanly."""
    cwd_orig = os.getcwd()
    naibbe_dir = os.path.abspath('data/external/naibbe')
    os.chdir(naibbe_dir)
    try:
        if naibbe_dir not in sys.path:
            sys.path.insert(0, naibbe_dir)
        import naibbe_v2
        return naibbe_v2
    finally:
        os.chdir(cwd_orig)


def gen_naibbe_dante(naibbe_mod, dante_cleaned_chunks, template_lines, seed: int):
    """Encrypt a random-offset slice of Dante's Divina Commedia using official naibbe_v2.py."""
    random.seed(seed)
    needed = sum(len(ln['words']) for ln in template_lines)
    start_idx = random.randint(0, len(dante_cleaned_chunks) - 1200)
    toks = []
    i = start_idx
    while len(toks) < needed and i < len(dante_cleaned_chunks):
        chunk = dante_cleaned_chunks[i]
        i += 1
        if chunk:
            enc = naibbe_mod.encrypt_naibbe(
                chunk, naibbe_mod.naibbe_tables, naibbe_mod.placeholder_to_glyph,
                use_78=naibbe_mod.USE_78_CARD_DECK
            )
            toks.extend(enc)
    return map_tokens_to_template(toks[:needed], template_lines)


def run_single_timm_jar(jar_path, conf_template, lines_to_create=2000):
    """Run official Timm & Schinner text-generator.jar once in a temp dir."""
    d = tempfile.mkdtemp()
    try:
        cfg = conf_template.replace('text.lines_to_create=1200', f'text.lines_to_create={lines_to_create}')
        cfg = cfg.replace('save.path=./generate/', f'save.path={d}/')
        with open(os.path.join(d, 'conf.properties'), 'w') as f:
            f.write(cfg)
        subprocess.run(['java', '-jar', jar_path], cwd=d, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        out_p = os.path.join(d, 'generated_text.txt')
        toks = []
        with open(out_p, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if line.startswith('#'):
                    continue
                ws = re.findall(r'[a-z]+', line.lower())
                toks.extend(ws)
        return toks
    finally:
        shutil.rmtree(d)


# -----------------------------------------------------------------------------
# Aggregation & Pre-Registered Composite Distance
# -----------------------------------------------------------------------------
UNIV_METRICS = ['h2_char', 'heaps_beta', 'adj_sim_exc', 'line_init_tvd', 'tf2_folio_z']
VOY_METRICS = UNIV_METRICS + ['y_to_qo_logOR', 'core_mi_int_exc', 'chsh_logR']


def mean_ci95(vals):
    arr = np.array([v for v in vals if not math.isnan(v)], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return float('nan'), float('nan')
    m = float(np.mean(arr))
    if n == 1:
        return m, 0.0
    se = float(np.std(arr, ddof=1)) / math.sqrt(n)
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    return m, t_crit * se


def main():
    parser = argparse.ArgumentParser(description="Voynich Route B v2 Zero-Leak Primary-Source Benchmark")
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-seeds', type=int, default=30)
    args = parser.parse_args()

    t0 = time.time()
    all_lines = parse_corpus(args.filepath)

    # Strict Odd (TRAIN) vs Even (TEST) folio split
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
    ref_lens = [len(w) for ln in test_lines for w in ln['words']]

    print("========================================================================================")
    print("VOYNICH ROUTE B v2: ZERO-LEAKAGE & PRIMARY-SOURCE BENCHMARK LOG")
    print("========================================================================================")
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}")
    print(f"Random Seed : {args.seed} | Multi-seed runs: {args.n_seeds} (95% CI via t-dist)")
    print(f"Split       : TRAIN (Odd  102 folios) = {n_train} tokens | TEST (Even 102 folios) = {n_test} tokens")
    print("========================================================================================", flush=True)

    train_params = fit_train_models(train_lines)
    naibbe_mod = load_naibbe_module()

    # Load external plaintexts & official published outputs
    with open('data/external/naibbe/divina_commedia.txt', 'r', encoding='utf-8', errors='ignore') as f:
        dante_raw_lines = f.readlines()
    dante_tokens = re.findall(r'[a-z]+', ' '.join(dante_raw_lines).lower())
    dante_cleaned_chunks = [naibbe_mod.clean_line(x) for x in dante_raw_lines]

    with open('data/external/naibbe/nathist_book16.txt', 'r', encoding='utf-8', errors='ignore') as f:
        pliny_tokens = re.findall(r'[a-z]+', f.read().lower())

    with open('data/external/naibbe/nathist_output_ciphertext.txt', 'r', encoding='utf-8', errors='ignore') as f:
        naibbe_pub_tokens = re.findall(r'[a-z]+', f.read().lower())

    with open('data/external/timm_schinner/generated_text.txt', 'r', encoding='utf-8', errors='ignore') as f:
        timm_pub_tokens = re.findall(r'[a-z]+', ' '.join(l for l in f if not l.startswith('#')).lower())

    # 1. Single-corpus primary evaluations (1,000 shuffles)
    print("\n[Running primary single-corpus evaluations (1,000 shuffles)...]", flush=True)
    res_voy_test = evaluate_corpus(test_lines, ref_lens, n_shuf=1000, seed=args.seed)
    res_naibbe_pub = evaluate_corpus(map_tokens_to_template(naibbe_pub_tokens[:n_test], test_lines), ref_lens, n_shuf=1000, seed=args.seed)

    # Matched-length comparisons for native shorter published corpora (Pliny 8,999; Timm pub 10,832)
    tpl_pliny = truncate_template(test_lines, len(pliny_tokens))
    n_pliny = sum(len(ln['words']) for ln in tpl_pliny)
    ref_lens_pliny = [len(w) for ln in tpl_pliny for w in ln['words']]
    res_voy_8999 = evaluate_corpus(tpl_pliny, ref_lens_pliny, n_shuf=1000, seed=args.seed)
    res_pliny_lat = evaluate_corpus(map_tokens_to_template(pliny_tokens[:n_pliny], tpl_pliny), ref_lens_pliny, n_shuf=1000, seed=args.seed)

    tpl_timm_pub = truncate_template(test_lines, len(timm_pub_tokens))
    n_tpub = sum(len(ln['words']) for ln in tpl_timm_pub)
    ref_lens_tpub = [len(w) for ln in tpl_timm_pub for w in ln['words']]
    res_timm_pub = evaluate_corpus(map_tokens_to_template(timm_pub_tokens[:n_tpub], tpl_timm_pub), ref_lens_tpub, n_shuf=1000, seed=args.seed)

    # 2. 30-seed stochastic model evaluations (100 shuffles per seed -> 3,000 total shuffles per model)
    n_seeds = args.n_seeds
    shuf_per_seed = 100
    multi_results = {}

    print(f"[Running {n_seeds}-seed evaluations for Dante, Naibbe-v2, Slot, Markov, Unigram...]", flush=True)
    rng_off = np.random.default_rng(args.seed)

    # 2a. Natural Italian (Dante)
    dante_runs = []
    for s in range(n_seeds):
        off = int(rng_off.integers(0, len(dante_tokens) - n_test - 1))
        sl = map_tokens_to_template(dante_tokens[off:off + n_test], test_lines)
        dante_runs.append(evaluate_corpus(sl, ref_lens, n_shuf=shuf_per_seed, seed=args.seed + s))
    multi_results[f'1. Natural Italian (Dante, {n_seeds}s)'] = dante_runs

    # 2b. Naibbe v2 Official Code (Dante Italian, 30 seeds)
    naibbe_runs = []
    for s in range(n_seeds):
        sl = gen_naibbe_dante(naibbe_mod, dante_cleaned_chunks, test_lines, seed=args.seed + s)
        naibbe_runs.append(evaluate_corpus(sl, ref_lens, n_shuf=shuf_per_seed, seed=args.seed + s))
    multi_results[f'3b. Naibbe v2 Official (Dante, {n_seeds}s)'] = naibbe_runs

    # 2c. Timm & Schinner Official JAR (30 independent runs in parallel threads)
    print(f"[Running {n_seeds} independent Timm & Schinner official JAR executions...]", flush=True)
    jar_path = os.path.abspath('data/external/timm_schinner/text-generator.jar')
    with open('data/external/timm_schinner/conf.properties') as f:
        conf_tpl = f.read()

    with ThreadPoolExecutor(max_workers=4) as ex:
        timm_token_lists = list(ex.map(lambda _: run_single_timm_jar(jar_path, conf_tpl, 2000), range(n_seeds)))

    timm_runs = []
    for s, toks in enumerate(timm_token_lists):
        sl = map_tokens_to_template(toks[:n_test], test_lines)
        timm_runs.append(evaluate_corpus(sl, ref_lens, n_shuf=shuf_per_seed, seed=args.seed + s))
    multi_results[f'4b. Timm-Schinner JAR ({n_seeds}s)'] = timm_runs

    # 2d. Zero-Leak Train-Fitted Models (30 seeds each)
    slot_runs, markov_runs, unigram_runs = [], [], []
    for s in range(n_seeds):
        slot_runs.append(evaluate_corpus(gen_slot_cardan(train_params, test_lines, args.seed + s), ref_lens, n_shuf=shuf_per_seed, seed=args.seed + s))
        markov_runs.append(evaluate_corpus(gen_markov_1st(train_params, test_lines, args.seed + s), ref_lens, n_shuf=shuf_per_seed, seed=args.seed + s))
        unigram_runs.append(evaluate_corpus(gen_unigram(train_params, test_lines, args.seed + s), ref_lens, n_shuf=shuf_per_seed, seed=args.seed + s))

    multi_results[f'5. 3-Slot Cardan (Zero-Leak, {n_seeds}s)'] = slot_runs
    multi_results[f'6. 1st-Order Markov (Zero-Leak, {n_seeds}s)'] = markov_runs
    multi_results[f'7. Unigram Null (Zero-Leak, {n_seeds}s)'] = unigram_runs

    # Combine all full-length (N=15,692) model summaries
    all_entries = [
        ('0. Real Voynich (TEST, Even 102f)', [res_voy_test], True),
        (f'1. Natural Italian (Dante, {n_seeds}s)', multi_results[f'1. Natural Italian (Dante, {n_seeds}s)'], False),
        ('3a. Naibbe Official Pub (Pliny)', [res_naibbe_pub], True),
        (f'3b. Naibbe v2 Official (Dante, {n_seeds}s)', multi_results[f'3b. Naibbe v2 Official (Dante, {n_seeds}s)'], True),
        (f'4b. Timm-Schinner JAR ({n_seeds}s)', multi_results[f'4b. Timm-Schinner JAR ({n_seeds}s)'], True),
        (f'5. 3-Slot Cardan (Zero-Leak, {n_seeds}s)', multi_results[f'5. 3-Slot Cardan (Zero-Leak, {n_seeds}s)'], True),
        (f'6. 1st-Order Markov (Zero-Leak, {n_seeds}s)', multi_results[f'6. 1st-Order Markov (Zero-Leak, {n_seeds}s)'], True),
        (f'7. Unigram Null (Zero-Leak, {n_seeds}s)', multi_results[f'7. Unigram Null (Zero-Leak, {n_seeds}s)'], True),
    ]

    # Compute cross-model SDs for pre-registered standardized L2 distances (D_univ, D_voy)
    def get_means(runs, keys):
        return {k: mean_ci95([r[k] for r in runs])[0] for k in keys}

    model_means = {name: get_means(runs, VOY_METRICS) for name, runs, _ in all_entries}
    univ_scales = {}
    for k in UNIV_METRICS:
        vals = [model_means[name][k] for name, _, _ in all_entries if not math.isnan(model_means[name][k])]
        univ_scales[k] = float(np.std(vals, ddof=1)) or 1.0

    voy_scales = {}
    for k in VOY_METRICS:
        vals = [model_means[name][k] for name, _, is_v in all_entries if is_v and not math.isnan(model_means[name][k])]
        voy_scales[k] = float(np.std(vals, ddof=1)) or 1.0

    def calc_dist(run_dict, ref_dict, keys, scales):
        sq = 0.0
        for k in keys:
            if math.isnan(run_dict[k]) or math.isnan(ref_dict[k]):
                return float('nan')
            sq += ((run_dict[k] - ref_dict[k]) / scales[k]) ** 2
        return math.sqrt(sq / len(keys))

    # -------------------------------------------------------------------------
    # PRINT TABLES
    # -------------------------------------------------------------------------
    print("\n=== [1] VOCABULARY, LENGTH & UNIVERSAL METRICS (N=15,692 matched template) ===")
    hdr1 = f"{'Model':<38} | {'Types':>6} | {'MeanL':>5} | {'LenKS':>5} | {'h2_chr':>6} | {'HeapsB':>6} | {'AdjSimE':>7} | {'LineTVD':>7} | {'TF2_Z':>6}"
    print(hdr1)
    print("-" * len(hdr1))
    for name, runs, _ in all_entries:
        m = lambda k: mean_ci95([r[k] for r in runs])[0]
        print(f"{name:<38} | {m('types'):6.0f} | {m('mean_len'):5.2f} | {m('len_ks'):5.3f} | {m('h2_char'):6.3f} | {m('heaps_beta'):6.3f} | {m('adj_sim_exc'):+7.4f} | {m('line_init_tvd'):7.4f} | {m('tf2_folio_z'):+6.2f}")

    print("\n=== [2] VOYNICH-SCRIPT & PRIORITY-A UNEMBEDDED METRICS (N=15,692 matched template) ===")
    hdr2 = f"{'Model':<38} | {'y->qo_lOR':>9} | {'CoreMI_E':>8} | {'NoQo_MI':>8} | {'ch/sh_R':>7} | {'k->ch/sh':>8} | {'ol->ch/sh':>9}"
    print(hdr2)
    print("-" * len(hdr2))
    def fmt_val(v, width, spec):
        return f"{'N/A':>{width}}" if math.isnan(v) else f"{v:{spec}}"
    for name, runs, _ in all_entries:
        m = lambda k: mean_ci95([r[k] for r in runs])[0]
        print(
            f"{name:<38} | {fmt_val(m('y_to_qo_logOR'), 9, '+9.3f')} | "
            f"{fmt_val(m('core_mi_int_exc'), 8, '+8.5f')} | {fmt_val(m('core_mi_noqo_exc'), 8, '+8.5f')} | "
            f"{fmt_val(m('chsh_ratio'), 7, '7.3f')} | {fmt_val(m('k_chsh_ratio'), 8, '8.3f')} | "
            f"{fmt_val(m('ol_chsh_ratio'), 9, '9.3f')}"
        )

    print("\n=== [3] PRE-REGISTERED COMPOSITE DISTANCES FROM REAL VOYNICH TEST (Mean ± 95% CI, lower = closer) ===")
    print(f"  D_univ metrics ({len(UNIV_METRICS)}): {', '.join(UNIV_METRICS)}")
    print(f"  D_voy  metrics ({len(VOY_METRICS)}): {', '.join(VOY_METRICS)}")
    print(f"\n  {'Model':<38} | {'D_univ (Mean ± 95% CI)':>24} | {'D_voy (Mean ± 95% CI)':>24}")
    print("  " + "-" * 92)
    for name, runs, is_v in all_entries:
        du_vals = [calc_dist(r, res_voy_test, UNIV_METRICS, univ_scales) for r in runs]
        du_m, du_ci = mean_ci95(du_vals)
        du_str = f"{du_m:.3f} ± {du_ci:.3f}" if len(runs) > 1 else f"{du_m:.3f} (single)"
        if is_v:
            dv_vals = [calc_dist(r, res_voy_test, VOY_METRICS, voy_scales) for r in runs]
            dv_m, dv_ci = mean_ci95(dv_vals)
            dv_str = f"{dv_m:.3f} ± {dv_ci:.3f}" if len(runs) > 1 else f"{dv_m:.3f} (single)"
        else:
            dv_str = "N/A (non-EVA)"
        print(f"  {name:<38} | {du_str:>24} | {dv_str:>24}")

    print("\n=== [4] MATCHED-LENGTH CHECKS FOR SHORTER OFFICIAL CORPORA (NO WRAPPING) ===")
    print(f"  [Pliny Latin Bk16 vs Voynich TEST at N={n_pliny}]")
    for lbl, r in [(f"Voynich TEST (first {n_pliny})", res_voy_8999), (f"Natural Latin (Pliny Bk16, {n_pliny})", res_pliny_lat)]:
        print(f"    {lbl:<38} | Types={r['types']:4d} | h2={r['h2_char']:.3f} | HeapsB={r['heaps_beta']:.3f} | AdjSimE={r['adj_sim_exc']:+.4f} | LineTVD={r['line_init_tvd']:.4f} | TF2_Z={r['tf2_folio_z']:+.2f}")
    print(f"  [Timm-Schinner Official Published generated_text.txt at N={n_tpub}]")
    r = res_timm_pub
    print(f"    {'Timm-Schinner Official Pub':<38} | Types={r['types']:4d} | h2={r['h2_char']:.3f} | HeapsB={r['heaps_beta']:.3f} | AdjSimE={r['adj_sim_exc']:+.4f} | LineTVD={r['line_init_tvd']:.4f} | TF2_Z={r['tf2_folio_z']:+.2f} | y->qo_lOR={r['y_to_qo_logOR']:+.3f} | CoreMI_E={r['core_mi_int_exc']:+.5f} | ch/sh_R={r['chsh_ratio']:.3f}")

    print("\n----------------------------------------------------------------------------------------")
    print(f"Elapsed: {time.time() - t0:.1f}s")
    print("========================================================================================")


if __name__ == '__main__':
    main()
