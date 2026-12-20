#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Line-Wrap Reset & Distance-Decay Anatomy Script (v4.5)
======================================================================================

Two decisive structural tests on ZL3b-n.txt (v4 canonical) with matched primary-source controls:

Part A: Line-Wrap Reset Test (Within-Paragraph Line-End -> Next-Line-Start)
  Tests whether sequential dependencies observed within lines survive across line breaks
  inside the same IVTFF paragraph (<%>..<$>), or reset to zero:
    1. Core-to-Core MI (Top 20 + Other, Miller-Madow) vs 1,000-shuffle marginal-preserving null
       (line_starts shuffled ONLY among line_starts in the same folio, preserving exact
        line-end and line-start positional distributions!)
    2. (-y -> qo-) boundary Odds Ratio (Fisher exact + 95% CI + folio-stratified CMH)
    3. ch<->sh mutual repulsion & k -> {ch, sh} alternation (Obs/Exp ratio vs marginal-preserving null)
    4. Adjacent-word character-bigram Jaccard similarity excess & exact word repetition rate
  Controls: Natural Italian (Dante), Natural Latin (Pliny Bk16), Naibbe Official (Pliny),
            Timm & Schinner Official (generated_text.txt), all mapped to exact Voynich line template.

Part B: Distance-Decay Curve (True Topicality vs Local Self-Citation)
  Measures token-repetition lift L(d) = P(w_t == w_{t+d}) / P_global_iid across logarithmic
  distance bins d = 1, 2-3, 4-7, 8-15, 16-31, 32-63, 64-127, 128-255, plus
  Same-Folio (d>=50), Adjacent-Folio (|df|=1), and Distant-Folio (|df|>=20):
    - All tokens
    - Rare / content-like tokens only (TF in [2, 10])
    - Non-identical adjacent/lagged word character-bigram Jaccard similarity S(d)

Usage:
    python3 analyze_line_wrap_and_decay.py ZL3b-n.txt [--seed 42] [--shuffles 1000]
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
from scipy.stats import fisher_exact

from analyze_core_mi_anatomy import parse_corpus, get_core, mi_plugin_and_mm_fast
from benchmark_route_b_v2 import (
    map_tokens_to_template, truncate_template, word_char_bigrams
)


def fisher_or_ci(a, b, c, d):
    or_val, p_val = fisher_exact([[a, b], [c, d]])
    aa, bb, cc, dd = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if min(a, b, c, d) == 0 else (a, b, c, d)
    or_c = (aa * dd) / (bb * cc)
    se = math.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
    return or_val, math.exp(math.log(or_c) - 1.96 * se), math.exp(math.log(or_c) + 1.96 * se), p_val


def cmh_binary(pairs_with_folio):
    """Folio-stratified CMH test with Robins-Breslow-Greenland 95% CI on list of (folio, x_bool, y_bool)."""
    by_f = defaultdict(lambda: [0, 0, 0, 0])
    for fol, x, y in pairs_with_folio:
        if x and y:
            by_f[fol][0] += 1
        elif x and not y:
            by_f[fol][1] += 1
        elif not x and y:
            by_f[fol][2] += 1
        else:
            by_f[fol][3] += 1

    num = den = sum_a = sum_ea = sum_va = 0.0
    p_sum = q_sum = r_sum = s_sum = 0.0
    for a, b, c, d in by_f.values():
        n = a + b + c + d
        if n <= 1 or (a + b) == 0 or (c + d) == 0 or (a + c) == 0 or (b + d) == 0:
            continue
        r_i = a * d / n
        s_i = b * c / n
        num += r_i
        den += s_i
        sum_a += a
        sum_ea += (a + b) * (a + c) / n
        sum_va += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
        p_sum += (a + d) * r_i / n
        q_sum += (b + c) * s_i / n
        r_sum += (a + d) * s_i / n
        s_sum += (b + c) * r_i / n

    if num > 0 and den > 0:
        or_cmh = num / den
        var_log = p_sum / (2.0 * num * num) + (r_sum + s_sum) / (2.0 * num * den) + q_sum / (2.0 * den * den)
        se = math.sqrt(max(0.0, var_log))
        ci_lo = math.exp(math.log(or_cmh) - 1.96 * se)
        ci_hi = math.exp(math.log(or_cmh) + 1.96 * se)
    else:
        or_cmh = ci_lo = ci_hi = float('nan')

    if sum_va > 0:
        z = (abs(sum_a - sum_ea) - 0.5) / math.sqrt(sum_va)
        p = float(scipy.stats.norm.sf(max(0.0, z)) * 2.0)
    else:
        p = 1.0
    return or_cmh, ci_lo, ci_hi, p


# =============================================================================
# PART A: LINE-WRAP RESET TEST
# =============================================================================
def run_line_wrap_analysis(lines, label: str, n_shuf: int, seed: int, has_eva: bool = True):
    """
    Compare Within-Line adjacent pairs vs Same-Paragraph Across-Line-Wrap pairs
    (last word of line i -> first word of line i+1, where para_id[i] == para_id[i+1]).
    """
    all_cores = [c for ln in lines for c in ln['cores']]
    core_counts = Counter(all_cores)
    top20 = [c for c, _ in core_counts.most_common(20)]
    c2id = {c: i for i, c in enumerate(top20)}
    K = 21

    # 1. Collect Within-Line pairs and Same-Paragraph Wrap pairs
    within_pairs = []  # (folio, w1, c1, w2, c2)
    wrap_pairs = []    # (folio, w1, c1, w2, c2)

    for i, ln in enumerate(lines):
        ws, cs, fol = ln['words'], ln['cores'], ln['folio']
        for j in range(len(ws) - 1):
            within_pairs.append((fol, ws[j], c2id.get(cs[j], 20), ws[j + 1], c2id.get(cs[j + 1], 20)))
        if i + 1 < len(lines):
            nxt = lines[i + 1]
            if nxt['para_id'] == ln['para_id'] and nxt['folio'] == fol:
                wrap_pairs.append((fol, ws[-1], c2id.get(cs[-1], 20), nxt['words'][0], c2id.get(nxt['cores'][0], 20)))

    # 2. Helper to evaluate pair list with folio-stratified marginal-preserving shuffle
    #    (left endpoints fixed, right endpoints permuted strictly within the same folio!)
    def eval_pair_set(pair_list, rng):
        n = len(pair_list)
        if n < 20:
            return None
        f2id = {}
        fids = np.empty(n, dtype=np.float64)
        c1 = np.empty(n, dtype=np.int32)
        c2 = np.empty(n, dtype=np.int32)
        w1_list, w2_list = [], []
        y1_bool, q2_bool = [], []
        folios = []

        for idx, (fol, w1, cid1, w2, cid2) in enumerate(pair_list):
            fids[idx] = f2id.setdefault(fol, len(f2id))
            c1[idx] = cid1
            c2[idx] = cid2
            w1_list.append(w1)
            w2_list.append(w2)
            y1_bool.append(w1.endswith('y'))
            q2_bool.append(w2.startswith('qo'))
            folios.append(fol)

        # CoreMI (Miller-Madow)
        _, r_mm, _ = mi_plugin_and_mm_fast(c1, c2, K)

        # Named core indices
        idx_ch = c2id.get('ch') if has_eva else None
        idx_sh = c2id.get('sh') if has_eva else None
        idx_k = c2id.get('k') if has_eva else None

        def count_named(a, b):
            chsh = 0
            k_chsh = 0
            if idx_ch is not None and idx_sh is not None:
                chsh = int(np.sum(((a == idx_ch) & (b == idx_sh)) | ((a == idx_sh) & (b == idx_ch))))
            if idx_k is not None and (idx_ch is not None or idx_sh is not None):
                mt = np.zeros(len(b), dtype=np.bool_)
                if idx_ch is not None:
                    mt |= (b == idx_ch)
                if idx_sh is not None:
                    mt |= (b == idx_sh)
                k_chsh = int(np.sum((a == idx_k) & mt))
            return chsh, k_chsh

        obs_chsh, obs_k_chsh = count_named(c1, c2)

        # Char-bigram Jaccard similarity & exact word repeat
        w2id = {}
        id2bg = []
        w1_ids = np.empty(n, dtype=np.int32)
        w2_ids = np.empty(n, dtype=np.int32)
        for i in range(n):
            for arr, w in ((w1_ids, w1_list[i]), (w2_ids, w2_list[i])):
                wid = w2id.get(w)
                if wid is None:
                    wid = len(id2bg)
                    w2id[w] = wid
                    id2bg.append(word_char_bigrams(w))
                arr[i] = wid

        sim_cache = {}
        def mean_sim(a_ids, b_ids):
            tot = 0.0
            for x, y in zip(a_ids.tolist(), b_ids.tolist()):
                if x == y:
                    tot += 1.0
                    continue
                key = (x, y) if x < y else (y, x)
                v = sim_cache.get(key)
                if v is None:
                    s1, s2 = id2bg[x], id2bg[y]
                    u = len(s1 | s2)
                    v = len(s1 & s2) / u if u else 0.0
                    sim_cache[key] = v
                tot += v
            return tot / len(a_ids)

        real_sim = mean_sim(w1_ids, w2_ids)
        real_rep = float(np.mean(w1_ids == w2_ids))

        # Shuffles: permute right endpoints within same folio!
        s_mm = np.empty(n_shuf)
        s_chsh = np.empty(n_shuf)
        s_k_chsh = np.empty(n_shuf)
        n_sim_shuf = min(n_shuf, 200)
        s_sim = np.empty(n_sim_shuf)
        s_rep = np.empty(n_shuf)

        for t in range(n_shuf):
            order = np.argsort(fids + rng.random(n))
            c2_s = c2[order]
            _, s_mm[t], _ = mi_plugin_and_mm_fast(c1, c2_s, K)
            s_chsh[t], s_k_chsh[t] = count_named(c1, c2_s)
            w2_s = w2_ids[order]
            s_rep[t] = float(np.mean(w1_ids == w2_s))
            if t < n_sim_shuf:
                s_sim[t] = mean_sim(w1_ids, w2_s)

        exc_mm = r_mm - float(np.mean(s_mm))
        sd_mm = float(np.std(s_mm, ddof=1))
        z_mm = exc_mm / sd_mm if sd_mm > 0 else 0.0
        p_mm = (int(np.sum(s_mm >= r_mm)) + 1) / (n_shuf + 1)

        exp_chsh = float(np.mean(s_chsh))
        chsh_r = obs_chsh / exp_chsh if exp_chsh > 0 else float('nan')
        exp_k = float(np.mean(s_k_chsh))
        k_r = obs_k_chsh / exp_k if exp_k > 0 else float('nan')

        sim_exc = real_sim - float(np.mean(s_sim))
        sim_sd = float(np.std(s_sim, ddof=1))
        sim_z = sim_exc / sim_sd if sim_sd > 0 else 0.0

        # -y -> qo- boundary rule
        if has_eva:
            a = sum(1 for y, q in zip(y1_bool, q2_bool) if y and q)
            b = sum(1 for y, q in zip(y1_bool, q2_bool) if y and not q)
            c = sum(1 for y, q in zip(y1_bool, q2_bool) if not y and q)
            d = sum(1 for y, q in zip(y1_bool, q2_bool) if not y and not q)
            if (a + c) > 0:
                or_f, ci_lo, ci_hi, p_f = fisher_or_ci(a, b, c, d)
                or_cmh, _, _, p_cmh = cmh_binary(list(zip(folios, y1_bool, q2_bool)))
            else:
                or_f = ci_lo = ci_hi = p_f = or_cmh = p_cmh = float('nan')
        else:
            a = b = c = d = 0
            or_f = ci_lo = ci_hi = p_f = or_cmh = p_cmh = float('nan')

        return {
            'n': n, 'r_mm': r_mm, 's_mm': float(np.mean(s_mm)), 'exc_mm': exc_mm,
            'z_mm': z_mm, 'p_mm': p_mm,
            'or_f': or_f, 'ci_lo': ci_lo, 'ci_hi': ci_hi, 'p_f': p_f,
            'or_cmh': or_cmh, 'p_cmh': p_cmh, 'qo_cnt': a + c,
            'chsh_r': chsh_r, 'k_r': k_r,
            'sim_exc': sim_exc, 'sim_z': sim_z,
            'rep_real': real_rep * 100.0, 'rep_shuf': float(np.mean(s_rep)) * 100.0,
        }

    rng = np.random.default_rng(seed)
    res_within = eval_pair_set(within_pairs, rng)
    res_wrap = eval_pair_set(wrap_pairs, rng)
    return {'label': label, 'within': res_within, 'wrap': res_wrap}


# =============================================================================
# PART B: DISTANCE-DECAY CURVE (TRUE TOPIC vs LOCAL SELF-CITATION)
# =============================================================================
DIST_BINS = [
    ('d=1', 1, 1),
    ('d=2-3', 2, 3),
    ('d=4-7', 4, 7),
    ('d=8-15', 8, 15),
    ('d=16-31', 16, 31),
    ('d=32-63', 32, 63),
    ('d=64-127', 64, 127),
    ('d=128-255', 128, 255),
]


def compute_distance_decay(lines, label: str, seed: int):
    """
    Compute token-repetition lift L(d) = P(w_t == w_{t+d}) / P_global_iid
    for ALL tokens and for RARE tokens (TF in [2, 10]), plus non-identical word
    character-bigram similarity S(d) across distances d.
    Also compute macro-scale lifts: Same-Folio (d >= 50), Adjacent-Folio (|df| == 1), Distant-Folio (|df| >= 20).
    """
    words = []
    fids = []
    f2id = {}
    for ln in lines:
        fid = f2id.setdefault(ln['folio'], len(f2id))
        for w in ln['words']:
            words.append(w)
            fids.append(fid)

    n = len(words)
    w_counts = Counter(words)
    w2id = {w: i for i, w in enumerate(w_counts.keys())}
    w_arr = np.array([w2id[w] for w in words], dtype=np.int32)
    f_arr = np.array(fids, dtype=np.int32)

    # Exact global i.i.d. collision probability (without replacement: sum c*(c-1) / (N*(N-1)))
    counts_arr = np.array(list(w_counts.values()), dtype=np.float64)
    p_iid_all = float(np.sum(counts_arr * (counts_arr - 1)) / (n * (n - 1)))

    # Rare words mask (TF in [2, 10])
    rare_ids = {w2id[w] for w, c in w_counts.items() if 2 <= c <= 10}
    is_rare = np.array([wid in rare_ids for wid in w_arr], dtype=np.bool_)
    rare_counts = np.array([c for c in w_counts.values() if 2 <= c <= 10], dtype=np.float64)
    # Probability that two random corpus tokens are BOTH the same rare word (out of all pairs)
    p_iid_rare_allpairs = float(np.sum(rare_counts * (rare_counts - 1)) / (n * (n - 1)))

    # Distance bins (restricted to pairs within the same folio OR across full linear stream;
    # we compute on the continuous manuscript stream so d=128-255 works cleanly even on short folios!)
    all_lifts = {}
    rare_lifts = {}

    for bname, d_lo, d_hi in DIST_BINS:
        tot_pairs = 0
        eq_all = 0
        eq_rare = 0
        for d in range(d_lo, d_hi + 1):
            if d >= n:
                break
            a = w_arr[:-d]
            b = w_arr[d:]
            eq = (a == b)
            tot_pairs += len(eq)
            eq_all += int(np.sum(eq))
            eq_rare += int(np.sum(eq & is_rare[:-d]))
        p_all = eq_all / tot_pairs if tot_pairs > 0 else 0.0
        p_rare = eq_rare / tot_pairs if tot_pairs > 0 else 0.0
        all_lifts[bname] = p_all / p_iid_all if p_iid_all > 0 else float('nan')
        rare_lifts[bname] = p_rare / p_iid_rare_allpairs if p_iid_rare_allpairs > 0 else float('nan')

    # Macro-scale folio comparisons via Monte Carlo sampling of 200,000 token pairs per regime
    rng = np.random.default_rng(seed)
    n_folios = len(f2id)
    folio_indices = [np.where(f_arr == fid)[0] for fid in range(n_folios)]

    # 1. Same-Folio (d >= 50)
    sf_eq_all = sf_eq_rare = sf_tot = 0
    for idx_arr in folio_indices:
        L = len(idx_arr)
        if L <= 50:
            continue
        # Sample up to 2,000 pairs with |i - j| >= 50 per folio
        n_samp = min(2000, (L - 50) * (L - 51) // 2)
        i1 = rng.integers(0, L - 50, size=n_samp)
        d_off = rng.integers(50, L - i1)
        p1 = idx_arr[i1]
        p2 = idx_arr[i1 + d_off]
        eq = (w_arr[p1] == w_arr[p2])
        sf_tot += n_samp
        sf_eq_all += int(np.sum(eq))
        sf_eq_rare += int(np.sum(eq & is_rare[p1]))
    sf_all_lift = (sf_eq_all / sf_tot) / p_iid_all if sf_tot > 0 else float('nan')
    sf_rare_lift = (sf_eq_rare / sf_tot) / p_iid_rare_allpairs if sf_tot > 0 else float('nan')

    # 2. Adjacent-Folio (|df| == 1)
    af_eq_all = af_eq_rare = af_tot = 0
    for fid in range(n_folios - 1):
        a_idx = folio_indices[fid]
        b_idx = folio_indices[fid + 1]
        if len(a_idx) == 0 or len(b_idx) == 0:
            continue
        n_samp = 1000
        p1 = rng.choice(a_idx, size=n_samp, replace=True)
        p2 = rng.choice(b_idx, size=n_samp, replace=True)
        eq = (w_arr[p1] == w_arr[p2])
        af_tot += n_samp
        af_eq_all += int(np.sum(eq))
        af_eq_rare += int(np.sum(eq & is_rare[p1]))
    af_all_lift = (af_eq_all / af_tot) / p_iid_all if af_tot > 0 else float('nan')
    af_rare_lift = (af_eq_rare / af_tot) / p_iid_rare_allpairs if af_tot > 0 else float('nan')

    # 3. Distant-Folio (|df| >= 20)
    df_eq_all = df_eq_rare = df_tot = 0
    if n_folios > 25:
        n_samp = 200000
        p1 = rng.integers(0, n, size=n_samp)
        p2 = rng.integers(0, n, size=n_samp)
        mask = np.abs(f_arr[p1] - f_arr[p2]) >= 20
        p1, p2 = p1[mask], p2[mask]
        eq = (w_arr[p1] == w_arr[p2])
        df_tot = len(p1)
        df_eq_all = int(np.sum(eq))
        df_eq_rare = int(np.sum(eq & is_rare[p1]))
    df_all_lift = (df_eq_all / df_tot) / p_iid_all if df_tot > 0 else float('nan')
    df_rare_lift = (df_eq_rare / df_tot) / p_iid_rare_allpairs if df_tot > 0 else float('nan')

    # 4. Non-identical word char-bigram Jaccard similarity at lags d = 1, 2, 5, 10, 25, 100
    bg_list = [word_char_bigrams(w) for w in w_counts.keys()]
    sim_cache = {}
    def non_ident_sim_at_lag(d, max_pairs=15000):
        a = w_arr[:-d]
        b = w_arr[d:]
        mask = (a != b)
        a, b = a[mask], b[mask]
        if len(a) > max_pairs:
            sel = rng.choice(len(a), size=max_pairs, replace=False)
            a, b = a[sel], b[sel]
        tot = 0.0
        for x, y in zip(a.tolist(), b.tolist()):
            key = (x, y) if x < y else (y, x)
            v = sim_cache.get(key)
            if v is None:
                s1, s2 = bg_list[x], bg_list[y]
                u = len(s1 | s2)
                v = len(s1 & s2) / u if u else 0.0
                sim_cache[key] = v
            tot += v
        return tot / len(a) if len(a) else 0.0

    lags = [1, 2, 5, 10, 25, 100]
    sim_by_lag = {d: non_ident_sim_at_lag(d) for d in lags}
    # Distant baseline (d=500 or random)
    sim_base = non_ident_sim_at_lag(min(500, n // 4))
    sim_exc_by_lag = {d: sim_by_lag[d] - sim_base for d in lags}

    return {
        'label': label, 'n': n, 'n_rare_types': len(rare_ids),
        'all_lifts': all_lifts, 'rare_lifts': rare_lifts,
        'sf_all': sf_all_lift, 'sf_rare': sf_rare_lift,
        'af_all': af_all_lift, 'af_rare': af_rare_lift,
        'df_all': df_all_lift, 'df_rare': df_rare_lift,
        'sim_base': sim_base, 'sim_exc': sim_exc_by_lag,
    }


def main():
    parser = argparse.ArgumentParser(description="Voynich v4.5 Line-Wrap Reset & Distance-Decay Anatomy")
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shuffles', type=int, default=1000)
    args = parser.parse_args()

    t0 = time.time()
    voy_lines = parse_corpus(args.filepath)
    n_voy = sum(len(ln['words']) for ln in voy_lines)
    voy_a = [ln for ln in voy_lines if ln['lang'] == 'A']
    voy_b = [ln for ln in voy_lines if ln['lang'] == 'B']

    # Load primary-source benchmarks mapped onto exact Voynich layout template
    with open('data/external/naibbe/divina_commedia.txt', 'r', encoding='utf-8', errors='ignore') as f:
        dante_toks = re.findall(r'[a-z]+', f.read().lower())
    dante_lines = map_tokens_to_template(dante_toks[:n_voy], voy_lines)

    with open('data/external/naibbe/nathist_book16.txt', 'r', encoding='utf-8', errors='ignore') as f:
        pliny_toks = re.findall(r'[a-z]+', f.read().lower())
    tpl_pliny = truncate_template(voy_lines, len(pliny_toks))
    pliny_lines = map_tokens_to_template(pliny_toks[:sum(len(l['words']) for l in tpl_pliny)], tpl_pliny)

    with open('data/external/naibbe/nathist_output_ciphertext.txt', 'r', encoding='utf-8', errors='ignore') as f:
        naibbe_toks = re.findall(r'[a-z]+', f.read().lower())
    naibbe_lines = map_tokens_to_template(naibbe_toks[:n_voy], voy_lines)

    with open('data/external/timm_schinner/generated_text.txt', 'r', encoding='utf-8', errors='ignore') as f:
        timm_toks = re.findall(r'[a-z]+', ' '.join(l for l in f if not l.startswith('#')).lower())
    tpl_timm = truncate_template(voy_lines, len(timm_toks))
    timm_lines = map_tokens_to_template(timm_toks[:sum(len(l['words']) for l in tpl_timm)], tpl_timm)

    print("================================================================================================")
    print("VOYNICH v4.5: LINE-WRAP RESET TEST & DISTANCE-DECAY ANATOMY LOG")
    print("================================================================================================")
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}")
    print(f"Random Seed : {args.seed} | Shuffles: {args.shuffles}")
    print(f"Corpus      : ZL3b-n.txt ({n_voy} tokens, {len(voy_lines)} lines, {len({l['para_id'] for l in voy_lines})} paragraphs)")
    print("================================================================================================", flush=True)

    # -------------------------------------------------------------------------
    # PART A: LINE-WRAP RESET TEST
    # -------------------------------------------------------------------------
    print("\n=== PART A: LINE-WRAP RESET TEST (Within-Line vs Same-Paragraph Across-Line-Wrap) ===")
    print("Null model: Folio-stratified marginal-preserving shuffle (right endpoints permuted within folio)\n")

    corpora_a = [
        ('Real Voynich (ALL)', voy_lines, True),
        ('Real Voynich (Lang A)', voy_a, True),
        ('Real Voynich (Lang B)', voy_b, True),
        ('Natural Italian (Dante)', dante_lines, False),
        ('Natural Latin (Pliny Bk16)', pliny_lines, False),
        ('Naibbe Official (Pliny)', naibbe_lines, True),
        ('Timm-Schinner Official Pub', timm_lines, True),
    ]

    hdr_a = (
        f"{'Corpus / Scope':<34} | {'n_pair':>6} | {'CoreMI_E':>8} | {'Z_MI':>6} | {'p_MI':>6} | "
        f"{'y->qo_OR':>8} | {'p_CMH':>8} | {'ch/sh_R':>7} | {'SimE':>7} | {'Rep%':>5}"
    )
    print(hdr_a)
    print("-" * len(hdr_a))

    def fval(v, w, sp):
        return f"{'N/A':>{w}}" if (v is None or math.isnan(v)) else f"{v:{sp}}"

    for cname, clines, is_eva in corpora_a:
        res = run_line_wrap_analysis(clines, cname, args.shuffles, args.seed, has_eva=is_eva)
        for scope_key, scope_tag in [('within', 'Within-Line'), ('wrap', 'Across-Wrap')]:
            r = res[scope_key]
            lbl = f"{cname[:21]} [{scope_tag}]"
            print(
                f"{lbl:<34} | {r['n']:6d} | {r['exc_mm']:+8.5f} | {r['z_mm']:+6.2f} | {r['p_mm']:6.4f} | "
                f"{fval(r['or_cmh'], 8, '8.2f')} | {fval(r['p_cmh'], 8, '8.2e')} | "
                f"{fval(r['chsh_r'], 7, '7.3f')} | {r['sim_exc']:+7.4f} | {r['rep_real']:5.2f}",
                flush=True
            )
        print("-" * len(hdr_a))

    # -------------------------------------------------------------------------
    # PART B: DISTANCE-DECAY CURVE
    # -------------------------------------------------------------------------
    print("\n=== PART B: DISTANCE-DECAY CURVE (Token Repetition Lift L(d) = P(eq)/P_iid) ===")
    corpora_b = [
        ('Real Voynich (ALL)', voy_lines),
        ('Real Voynich (Lang A)', voy_a),
        ('Real Voynich (Lang B)', voy_b),
        ('Natural Italian (Dante)', dante_lines),
        ('Natural Latin (Pliny Bk16)', pliny_lines),
        ('Naibbe Official (Pliny)', naibbe_lines),
        ('Timm-Schinner Official Pub', timm_lines),
    ]

    decay_res = [compute_distance_decay(clines, cname, args.seed) for cname, clines in corpora_b]

    # Table B1: ALL TOKENS repetition lift
    print("\n--- [B1] ALL TOKENS Repetition Lift L(d) across Distance Bins + Folio Scales ---")
    bnames = [b[0] for b in DIST_BINS]
    hdr_b1 = f"{'Corpus':<26} | " + " | ".join(f"{b:>9}" for b in bnames) + " |  SameF50+ |   AdjFol1 | DistF20+"
    print(hdr_b1)
    print("-" * len(hdr_b1))
    for r in decay_res:
        vals = " | ".join(f"{r['all_lifts'][b]:9.2f}" for b in bnames)
        print(f"{r['label']:<26} | {vals} | {fval(r['sf_all'], 9, '9.2f')} | {fval(r['af_all'], 9, '9.2f')} | {fval(r['df_all'], 8, '8.2f')}")

    # Table B2: RARE / CONTENT TOKENS (TF in [2, 10]) repetition lift
    print("\n--- [B2] RARE / CONTENT TOKENS (TF 2..10) Repetition Lift L(d) across Distance Bins + Folio Scales ---")
    print(hdr_b1)
    print("-" * len(hdr_b1))
    for r in decay_res:
        vals = " | ".join(f"{r['rare_lifts'][b]:9.2f}" for b in bnames)
        print(f"{r['label']:<26} | {vals} | {fval(r['sf_rare'], 9, '9.2f')} | {fval(r['af_rare'], 9, '9.2f')} | {fval(r['df_rare'], 8, '8.2f')}")

    # Table B3: NON-IDENTICAL WORD CHAR-BIGRAM SIMILARITY EXCESS S(d) - S_distant
    print("\n--- [B3] NON-IDENTICAL WORD Char-Bigram Jaccard Similarity Excess S(d) - S_distant ---")
    lags = [1, 2, 5, 10, 25, 100]
    hdr_b3 = f"{'Corpus':<26} | {'Base_S':>7} | " + " | ".join(f"{'d=' + str(d):>8}" for d in lags)
    print(hdr_b3)
    print("-" * len(hdr_b3))
    for r in decay_res:
        vals = " | ".join(f"{r['sim_exc'][d]:+8.4f}" for d in lags)
        print(f"{r['label']:<26} | {r['sim_base']:7.4f} | {vals}")

    # -------------------------------------------------------------------------
    # PART C: ACROSS-ILLUSTRATION (<->) CONTINUITY vs RESET TEST
    # -------------------------------------------------------------------------
    print("\n=== PART C: ACROSS-ILLUSTRATION (<->) CONTINUITY vs LINE-WRAP RESET TEST ===")
    print("Tests whether sequential rules survive across <-> (continuation + prefix swap) or reset like line wraps.")
    print("All scopes restricted to the exact 111 folios containing <->; null = folio-stratified marginal-preserving shuffle.\n")

    from analyze_core_mi_anatomy import FOLIO_RE, LOCUS_RE, clean_voynich_v4

    # Parse raw ZL3b-n.txt preserving <-> boundaries exactly as in verify_voynich_v4_3.py
    folio_meta = {}
    parsed_lines_img = []
    para_idx = -1
    with open(args.filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for raw_line in f:
            s = raw_line.strip()
            if not s or s.startswith('#'):
                continue
            mf = FOLIO_RE.match(s)
            if mf:
                fol, ms = mf.groups()
                ml = re.search(r'\$L=([A-Z])', ms)
                mh = re.search(r'\$H=([0-9A-Z])', ms)
                folio_meta[fol] = {
                    'lang': ml.group(1) if ml else None,
                    'hand': mh.group(1) if mh else None,
                }
                continue
            ml = LOCUS_RE.match(s)
            if not ml:
                continue
            fol, num, ltype, raw = ml.groups()
            if 'P' in ltype and 'Pb' not in ltype:
                if '<%>' in raw:
                    para_idx += 1
                parts = raw.split('<->')
                part_ws = [clean_voynich_v4(p) for p in parts]
                flat_ws = [w for seg in part_ws for w in seg]
                if flat_ws:
                    meta = folio_meta.get(fol, {'lang': None, 'hand': None})
                    parsed_lines_img.append({
                        'folio': fol,
                        'para_id': para_idx,
                        'lang': meta['lang'],
                        'part_ws': part_ws,
                        'words': flat_ws,
                    })

    # Identify exact folios having at least one valid <-> bridge pair (both left and right non-empty)
    img_folios = set()
    for ln in parsed_lines_img:
        pws = ln['part_ws']
        for pi in range(1, len(pws)):
            if pws[pi - 1] and pws[pi]:
                img_folios.add(ln['folio'])

    lines_111 = [ln for ln in parsed_lines_img if ln['folio'] in img_folios]

    # Build top-5 and top-20 core vocabularies from full ZL3b-n.txt (consistent with Part A)
    full_cores = Counter(c for ln in voy_lines for c in ln['cores'])
    top5 = [c for c, _ in full_cores.most_common(5)]
    top20 = [c for c, _ in full_cores.most_common(20)]
    c2id_5 = {c: i for i, c in enumerate(top5)}
    c2id_20 = {c: i for i, c in enumerate(top20)}

    def collect_img_scopes(sub_lines):
        scopes = {
            'Within-Line (non-<->)': [],
            'Before-Img (b2->b1)': [],
            'Across-Img (b1<->a1)': [],
            'After-Img (a1->a2)': [],
            'Across-Wrap (same-para)': [],
        }
        for i, ln in enumerate(sub_lines):
            fol = ln['folio']
            pws = ln['part_ws']
            for pi, seg in enumerate(pws):
                if not seg:
                    continue
                for wi in range(len(seg) - 1):
                    pair = (fol, seg[wi], seg[wi + 1])
                    scopes['Within-Line (non-<->)'].append(pair)
                    if pi < len(pws) - 1 and pws[pi + 1] and wi == len(seg) - 2:
                        scopes['Before-Img (b2->b1)'].append(pair)
                    if pi > 0 and pws[pi - 1] and wi == 0:
                        scopes['After-Img (a1->a2)'].append(pair)
                if pi > 0 and pws[pi - 1]:
                    scopes['Across-Img (b1<->a1)'].append((fol, pws[pi - 1][-1], seg[0]))
            if i + 1 < len(sub_lines):
                nxt = sub_lines[i + 1]
                if nxt['para_id'] == ln['para_id'] and nxt['folio'] == fol:
                    scopes['Across-Wrap (same-para)'].append((fol, ln['words'][-1], nxt['words'][0]))
        return scopes

    def eval_img_scope(pair_list, n_shuf, seed):
        n = len(pair_list)
        if n < 20:
            return None
        rng = np.random.default_rng(seed)
        f2id = {}
        fids = np.empty(n, dtype=np.float64)
        c1_5 = np.empty(n, dtype=np.int32)
        c2_5 = np.empty(n, dtype=np.int32)
        c1_20 = np.empty(n, dtype=np.int32)
        c2_20 = np.empty(n, dtype=np.int32)
        folios = []
        y1_b, q2_b, kt2_b, oy_kt2_b = [], [], [], []
        w1_ids = np.empty(n, dtype=np.int32)
        w2_ids = np.empty(n, dtype=np.int32)
        w2id = {}
        id2bg = []

        for idx, (fol, w1, w2) in enumerate(pair_list):
            fids[idx] = f2id.setdefault(fol, len(f2id))
            folios.append(fol)
            gc1, gc2 = get_core(w1), get_core(w2)
            c1_5[idx] = c2id_5.get(gc1, 5)
            c2_5[idx] = c2id_5.get(gc2, 5)
            c1_20[idx] = c2id_20.get(gc1, 20)
            c2_20[idx] = c2id_20.get(gc2, 20)

            y1_b.append(w1.endswith('y'))
            q2_b.append(w2.startswith('qo'))
            is_kt = (gc2 in ('k', 't'))
            kt2_b.append(is_kt)
            is_oy_kt = is_kt and (w2.startswith('ok') or w2.startswith('ot') or w2.startswith('yk') or w2.startswith('yt'))
            oy_kt2_b.append(is_oy_kt)

            for arr, w in ((w1_ids, w1), (w2_ids, w2)):
                wid = w2id.get(w)
                if wid is None:
                    wid = len(id2bg)
                    w2id[w] = wid
                    id2bg.append(word_char_bigrams(w))
                arr[idx] = wid

        _, r_mm5, _ = mi_plugin_and_mm_fast(c1_5, c2_5, 6)
        _, r_mm20, _ = mi_plugin_and_mm_fast(c1_20, c2_20, 21)

        idx_ch, idx_sh = c2id_20['ch'], c2id_20['sh']
        obs_chsh = int(np.sum(((c1_20 == idx_ch) & (c2_20 == idx_sh)) | ((c1_20 == idx_sh) & (c2_20 == idx_ch))))

        sim_cache = {}
        def mean_sim(a_ids, b_ids):
            tot = 0.0
            for x, y in zip(a_ids.tolist(), b_ids.tolist()):
                if x == y:
                    tot += 1.0
                    continue
                key = (x, y) if x < y else (y, x)
                v = sim_cache.get(key)
                if v is None:
                    s1, s2 = id2bg[x], id2bg[y]
                    u = len(s1 | s2)
                    v = len(s1 & s2) / u if u else 0.0
                    sim_cache[key] = v
                tot += v
            return tot / len(a_ids)

        real_sim = mean_sim(w1_ids, w2_ids)
        real_rep = float(np.mean(w1_ids == w2_ids)) * 100.0

        s_mm5 = np.empty(n_shuf)
        s_mm20 = np.empty(n_shuf)
        s_chsh = np.empty(n_shuf)
        n_sim_s = min(n_shuf, 200)
        s_sim = np.empty(n_sim_s)
        for t in range(n_shuf):
            order = np.argsort(fids + rng.random(n))
            _, s_mm5[t], _ = mi_plugin_and_mm_fast(c1_5, c2_5[order], 6)
            c2_20s = c2_20[order]
            _, s_mm20[t], _ = mi_plugin_and_mm_fast(c1_20, c2_20s, 21)
            s_chsh[t] = int(np.sum(((c1_20 == idx_ch) & (c2_20s == idx_sh)) | ((c1_20 == idx_sh) & (c2_20s == idx_ch))))
            if t < n_sim_s:
                s_sim[t] = mean_sim(w1_ids, w2_ids[order])

        exc5 = r_mm5 - float(np.mean(s_mm5))
        z5 = exc5 / float(np.std(s_mm5, ddof=1))
        p5 = (int(np.sum(s_mm5 >= r_mm5)) + 1) / (n_shuf + 1)

        exc20 = r_mm20 - float(np.mean(s_mm20))
        z20 = exc20 / float(np.std(s_mm20, ddof=1))
        p20 = (int(np.sum(s_mm20 >= r_mm20)) + 1) / (n_shuf + 1)

        chsh_r = obs_chsh / float(np.mean(s_chsh)) if np.mean(s_chsh) > 0 else float('nan')
        sim_exc = real_sim - float(np.mean(s_sim))

        or_qo, _, _, p_qo = cmh_binary(list(zip(folios, y1_b, q2_b)))
        or_kt, kt_lo, kt_hi, p_kt = cmh_binary(list(zip(folios, y1_b, kt2_b)))
        or_oy, _, _, p_oy = cmh_binary(list(zip(folios, y1_b, oy_kt2_b)))

        return {
            'n': n, 'exc5': exc5, 'z5': z5, 'p5': p5,
            'exc20': exc20, 'z20': z20, 'p20': p20,
            'or_qo': or_qo, 'p_qo': p_qo,
            'or_kt': or_kt, 'kt_lo': kt_lo, 'kt_hi': kt_hi, 'p_kt': p_kt,
            'or_oy': or_oy, 'p_oy': p_oy,
            'chsh_r': chsh_r, 'sim_exc': sim_exc, 'rep': real_rep,
        }

    for grp_lbl, grp_lines in [
        (f"ALL {len(img_folios)} <-> FOLIOS", lines_111),
        ("Lang A <-> FOLIOS ONLY", [ln for ln in lines_111 if ln['lang'] == 'A']),
        ("Lang B <-> FOLIOS ONLY", [ln for ln in lines_111 if ln['lang'] == 'B']),
    ]:
        print(f"--- [{grp_lbl}] ---")
        hdr_c = (
            f"  {'Scope':<24} | {'n':>5} | {'MI5_E':>8} | {'p5':>6} | {'MI20_E':>8} | {'p20':>6} | "
            f"{'y->qoOR':>7} | {'y->ktOR [95% CI]':>19} | {'p_kt':>8} | {'y->oyOR':>7} | {'ch/shR':>6} | {'SimE':>7} | {'Rep%':>5}"
        )
        print(hdr_c)
        print("  " + "-" * (len(hdr_c) - 2))
        scopes = collect_img_scopes(grp_lines)
        for sc_name, plist in scopes.items():
            r = eval_img_scope(plist, args.shuffles, args.seed)
            if r is None:
                continue
            kt_ci_str = (
                f"{r['or_kt']:5.2f} [{r['kt_lo']:4.2f}-{r['kt_hi']:4.2f}]"
                if not math.isnan(r['or_kt']) else f"{'N/A':>19}"
            )
            print(
                f"  {sc_name:<24} | {r['n']:5d} | {r['exc5']:+8.5f} | {r['p5']:6.4f} | {r['exc20']:+8.5f} | {r['p20']:6.4f} | "
                f"{fval(r['or_qo'], 7, '7.2f')} | {kt_ci_str:>19} | {fval(r['p_kt'], 8, '8.2e')} | "
                f"{fval(r['or_oy'], 7, '7.2f')} | "
                f"{fval(r['chsh_r'], 6, '6.3f')} | {r['sim_exc']:+7.4f} | {r['rep']:5.2f}",
                flush=True
            )
        print()

    print("\n------------------------------------------------------------------------------------------------")
    print(f"Elapsed: {time.time() - t0:.1f}s")
    print("================================================================================================")


if __name__ == '__main__':
    main()
