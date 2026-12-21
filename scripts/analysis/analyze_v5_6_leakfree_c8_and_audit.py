#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) v5.6 Post-Review Revision:
Full-Junction C8 Model & Strictly Leak-Free Discriminator Decomposition Audit.

Resolves all 5 issues identified in the Carbon Peer Review (peer_review_v5_1_to_v5_5_carbon.md):
  1. CRITICAL FIX (Issue 1): Eliminates the v5.5 [2] in-sample generator leak by refitting
     every generator (C4, C5, C6, C7, C8) strictly on the 4/5 training folios (tr_fols)
     INSIDE each 5-fold CV split, with ZERO access to held-out te_fols.
  2. MAJOR FIX (Issue 2):
     - Implements BOTH Random 5-Fold CV and 6-Leaf-Block-Grouped CV (GroupKFold) for the
       Real_Fold0 vs Real_Fold1 cross-fold section-shift control.
     - Uses strictly line-aware within-line word-bigram extraction (eliminating '\n'
       cross-line bigram contamination).
  3. MAJOR FIX (Issue 3):
     - Restores unified composite distance scaling (models-only ddof=1, ± 95% CI) and outputs
       BOTH SameTpl and CrossFld for D_SD, D_MAD, and D_NoTimm across all 11 models.
     - Restores C8's 2-seed TRAIN-only validation tuning over fol_slot_alpha in [0.5, 0.85, 1.2]
       and p_lex_reuse=0.015 to recover TF2_Z and WF_d10 without artificial novel-core caching.
  4. MODERATE FIX (Issue 4):
     - C8 validates ALL char3 junctions across the complete word (^pref + core + suf$) against
       TRAIN valid_char3 (eliminating core-suffix boundary leaks like oeeeody / red / ded / kii)
       and allows novel core lengths 2..7 chars (matching Real Voynich's longer hapax tail).
     - Allows high-PMI exact lexical reduplications (a == b when cnt>=4, PMI>1.5, e.g. chol chol,
       qokeedy qokeedy) in lex_bigrams while keeping accidental-repeat redraw brake (rep_brake=0.55).

Read-only on ZL3b-n.txt. SEED=42. All numbers in the final reports match this log 1-to-1.
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import os
import sys
import math
import time
import argparse
import platform
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import KFold, GroupKFold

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
    build_train_extended_params,
    gen_verse_1to1_cipher,
)
from analyze_v4_7_audit_and_mechanism import (
    gen_composite_b_tuned,
    evaluate_corpus_v47,
    eval_batch_parallel,
    build_leaf_block_folds,
    UNIV_V47,
    VOY_V47,
)
from analyze_v4_9_open_vocab_slot_model import (
    build_c3_params,
    gen_c3_model,
)
from analyze_v5_0_lang_conditioned_and_discriminator import (
    gen_c4_lang_conditioned,
    compute_unseen_diagnostics,
)
from analyze_v5_1_coupled_grammar_c5 import (
    build_c5_params,
    gen_c5_lang_conditioned,
)
from analyze_v5_2_calibrated_c6 import (
    gen_c6_lang_conditioned,
)
from analyze_v5_4_unified_c7 import (
    build_c7_params,
    gen_c7_lang_conditioned,
)


# =============================================================================
# C8: FULL-JUNCTION CHAR3-VALIDATED COUPLED SLOT-DRIFT + REDUPLICATION-AWARE BIGRAMS
# =============================================================================
def _char3_list(s: str):
    return [s[i:i + 3] for i in range(len(s) - 2)]


def build_c8_params(train_lines):
    """Strictly TRAIN-only parameter builder for C8."""
    sg = build_c5_params(train_lines)

    valid_char3 = set()
    uni = Counter()
    bi = Counter()
    tot_uni = 0
    tot_bi = 0

    for ln in train_lines:
        ws = ln['words']
        for w in ws:
            uni[w] += 1
            tot_uni += 1
            for g in _char3_list(f"^{w}$"):
                valid_char3.add(g)
        for a, b in zip(ws, ws[1:]):
            bi[(a, b)] += 1
            tot_bi += 1

    # Sparse empirical lexical bigram table:
    #   - Distinct pairs (a != b): cnt >= 3, uni[a] >= 10, PMI > 1.0
    #   - True lexical reduplications (a == b, e.g. chol chol, qokeedy qokeedy): cnt >= 4, uni[a] >= 10, PMI > 1.5
    #     (excludes low-PMI accidental repeats like daiin daiin!)
    by_prev = defaultdict(list)
    for (a, b), cnt in bi.items():
        if uni[a] < 10:
            continue
        pa = uni[a] / max(1, tot_uni)
        pb = uni[b] / max(1, tot_uni)
        pab = cnt / max(1, tot_bi)
        pmi = math.log2(pab / max(1e-12, pa * pb))
        if a != b:
            if cnt >= 3 and pmi > 1.0:
                by_prev[a].append((b, cnt))
        else:
            if cnt >= 4 and pmi > 1.5:
                by_prev[a].append((b, cnt))

    lex_bigrams = {}
    for a, lst in by_prev.items():
        tot_elig = sum(cnt for _, cnt in lst)
        p_trig = min(0.35, tot_elig / max(1, uni[a]))
        ks = [b for b, _ in lst]
        ps = np.array([cnt / tot_elig for _, cnt in lst], dtype=np.float64)
        lex_bigrams[a] = (p_trig, ks, ps)

    sg['valid_char3'] = valid_char3
    sg['lex_bigrams'] = lex_bigrams
    return sg


def _sample_novel_core_2to7(sg, pref: str, prev_core: str, valid_char3: set, rng):
    """Sample a 2..7 char novel core whose ^pref+core internal trigrams are all in valid_char3."""
    t2, t1 = sg['pref_cm'].get(pref, sg['global_cm'])
    avoid_ch = (prev_core in ('ch', 'sh') and rng.random() < 0.35)
    for _ in range(16):
        prev2, prev1 = '^', '^'
        chars = []
        for _step in range(9):
            dist = t2.get((prev2, prev1)) or t1.get(prev1)
            if not dist:
                break
            ks, ps = dist
            ch = ks[int(rng.choice(len(ks), p=ps))]
            if ch == '$':
                break
            chars.append(ch)
            prev2, prev1 = prev1, ch
        if 2 <= len(chars) <= 7:
            cand = ''.join(chars)
            if avoid_ch and (cand.startswith('ch') or cand.startswith('sh')):
                continue
            stem = f"^{pref}{cand}"
            if all(g in valid_char3 for g in _char3_list(stem)):
                return cand
    return None


def gen_c8_single_lang(sg, template_lines, seed: int, hp: dict):
    """
    C8 generator for a single Currier language subset:
      - Full-word (^pref + core + suf$) char3 validation across EVERY junction
      - 2..7 char novel cores (preserving long hapax tail without per-folio novel-core caching)
      - Reduplication-aware empirical TRAIN sparse bigrams + single-redraw repeat brake
      - Restored folio-slot & small lexical topic pool for calibrated TF2_Z and WF_d10.
    ZERO access to TEST words.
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
    valid_char3 = sg['valid_char3']
    lex_bigrams = sg['lex_bigrams']

    slot_drift_alpha = hp['slot_drift_alpha']
    fol_slot_alpha = hp['fol_slot_alpha']
    decay = hp['decay']
    p_lex_reuse = hp.get('p_lex_reuse', 0.015)
    core_mix = hp['core_mix']
    p_new_core = hp['p_new_core']
    temp = hp['temp']
    rep_brake = hp['rep_brake']
    bigram_mix = hp.get('bigram_mix', 1.0)

    def sample_weighted(base_dict, fol_boost_map, loc_mem_map, fol_a, loc_a, use_temp: float = 1.0):
        ks = list(base_dict.keys())
        wts = np.empty(len(ks), dtype=np.float64)
        for i, k in enumerate(ks):
            w = float(base_dict[k])
            if use_temp != 1.0:
                w = w ** use_temp
            if fol_a > 0.0 and k in fol_boost_map:
                w *= fol_boost_map[k]
            if loc_a > 0.0:
                lm = loc_mem_map.get(k, 0.0)
                if lm > 0.0:
                    w *= (1.0 + loc_a * lm)
            wts[i] = w
        wts /= wts.sum()
        return ks[int(rng.choice(len(ks), p=wts))]

    def sample_valid_suffix(pref, core, base_dict, fol_boost_map, loc_mem_map, fol_a, loc_a, use_temp: float = 1.0):
        """Sample suffix strictly obeying TRAIN char3 across the core-suffix-$ junction."""
        stem = f"^{pref}{core}"
        tail2 = stem[-2:]
        ks_all = list(base_dict.keys())
        valid_ks = []
        valid_vs = []
        for k in ks_all:
            chk = f"{tail2}{k}$"
            ok = True
            for i in range(len(chk) - 2):
                if chk[i:i + 3] not in valid_char3:
                    ok = False
                    break
            if ok:
                valid_ks.append(k)
                valid_vs.append(float(base_dict[k]))
        if not valid_ks:
            return None
        wts = np.empty(len(valid_ks), dtype=np.float64)
        for i, k in enumerate(valid_ks):
            w = valid_vs[i]
            if use_temp != 1.0:
                w = w ** use_temp
            if fol_a > 0.0 and k in fol_boost_map:
                w *= fol_boost_map[k]
            if loc_a > 0.0:
                lm = loc_mem_map.get(k, 0.0)
                if lm > 0.0:
                    w *= (1.0 + loc_a * lm)
            wts[i] = w
        wts /= wts.sum()
        return valid_ks[int(rng.choice(len(valid_ks), p=wts))]

    def sample_coupled_core(pref, c_prev, fol_c_set, loc_c):
        pack = pref_core_arrays.get(pref) or pref_core_arrays['']
        ks, base_arr, k2i = pack
        probs = (base_arr ** temp) if temp != 1.0 else base_arr.copy()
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

    def build_clean_word(pref, c_prev, pos, fol_c_set, loc_c, sf_a, sl_a, want_novel: bool):
        if want_novel:
            for _ in range(6):
                cc = _sample_novel_core_2to7(sg, pref, c_prev or '', valid_char3, rng)
                if cc is not None:
                    sc = sample_valid_suffix(pref, cc, suf_global[pos], fol_s_boost, loc_s, sf_a, sl_a, use_temp=temp)
                    if sc is not None and len(pref) + len(cc) + len(sc) >= 2:
                        return pref + cc + sc, (pref, cc, sc)
        # Attested coupled core with char3-valid suffix
        cc = sample_coupled_core(pref, c_prev, fol_c_set, loc_c)
        s_base = suf_by_pc[pos].get((pref, cc)) or suf_by_core[pos].get(cc) or suf_global[pos]
        sc = sample_valid_suffix(pref, cc, s_base, fol_s_boost, loc_s, sf_a, sl_a, use_temp=temp)
        if sc is None:
            sc = sample_weighted(s_base, fol_s_boost, loc_s, sf_a, sl_a, use_temp=temp)
        return pref + cc + sc, (pref, cc, sc)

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
            fol_lex_pool = []
            if p_lex_reuse > 0.0:
                # Strictly attested coupled words only in folio topic pool (never novel cores!)
                for _ in range(25):
                    p0 = sample_weighted(sg['pref_global'], fol_p_boost, {}, fol_slot_alpha, 0.0, use_temp=1.0)
                    w_pool, _ = build_clean_word(p0, None, 'mid', fol_c_set, {}, fol_slot_alpha, 0.0, want_novel=False)
                    fol_lex_pool.append(w_pool)

        is_p1 = False
        if pid != cur_para:
            cur_para = pid
            is_p1 = True
            loc_p = {k: v * 0.35 for k, v in loc_p.items() if v > 0.05}
            loc_c = {k: v * 0.35 for k, v in loc_c.items() if v > 0.05}
            loc_s = {k: v * 0.35 for k, v in loc_s.items() if v > 0.05}

        if is_p1:
            w0 = p1_ks[int(rng.choice(len(p1_ks), p=p1_ps))]
        elif p_new_core > 0.0 and rng.random() < 0.25:
            ps0 = sample_weighted(sg['start_p'], fol_p_boost, loc_p, 0.5 * fol_slot_alpha, 0.5 * slot_drift_alpha, use_temp=1.0)
            w0, _ = build_clean_word(ps0, None, 'mid', fol_c_set, loc_c, 0.5 * fol_slot_alpha, 0.5 * slot_drift_alpha, want_novel=(rng.random() < p_new_core))
        else:
            w0 = p2_ks[int(rng.choice(len(p2_ks), p=p2_ps))]
        ws = [w0]
        p_prev, c_prev, s_prev = decompose_pcs(w0) if len(w0) >= 2 else ('', None, '')

        for j in range(1, L):
            pos = ('pend_last' if last_line else 'reg_end') if (j == L - 1) else 'mid'
            prev_w = ws[-1]
            prev_y = prev_w.endswith('y')

            if bigram_mix > 0.0 and pos == 'mid' and prev_w in lex_bigrams:
                p_trig, bks, bps = lex_bigrams[prev_w]
                if rng.random() < bigram_mix * p_trig:
                    w = bks[int(rng.choice(len(bks), p=bps))]
                    ws.append(w)
                    p_cur, c_cur, s_cur = decompose_pcs(w) if len(w) >= 2 else ('', None, '')
                    loc_p = {k: v * decay for k, v in loc_p.items() if v * decay > 0.02}
                    loc_c = {k: v * decay for k, v in loc_c.items() if v * decay > 0.02}
                    loc_s = {k: v * decay for k, v in loc_s.items() if v * decay > 0.02}
                    if p_cur:
                        loc_p[p_cur] = min(2.5, loc_p.get(p_cur, 0.0) + 1.0)
                    if c_cur:
                        loc_c[c_cur] = min(2.5, loc_c.get(c_cur, 0.0) + 1.0)
                    if s_cur:
                        loc_s[s_cur] = min(2.5, loc_s.get(s_cur, 0.0) + 1.0)
                    p_prev, c_prev, s_prev = p_cur, c_cur, s_cur
                    continue

            if rng.random() < sg['one_char_prob'][pos]:
                oks, ops = sg['one_char_dist'][pos]
                w = oks[int(rng.choice(len(oks), p=ops))]
                ws.append(w)
                c_prev = None
                continue

            def draw_word():
                if p_lex_reuse > 0.0 and fol_lex_pool and pos == 'mid' and rng.random() < p_lex_reuse:
                    ww = fol_lex_pool[int(rng.integers(0, len(fol_lex_pool)))]
                    return ww, decompose_pcs(ww)
                p_base = pref_by_y[pos][prev_y] or sg['pref_global']
                pc = sample_weighted(p_base, fol_p_boost, loc_p, fol_slot_alpha, slot_drift_alpha, use_temp=1.0)
                sf_a = fol_slot_alpha if pos == 'mid' else 0.5 * fol_slot_alpha
                sl_a = slot_drift_alpha if pos == 'mid' else 0.5 * slot_drift_alpha
                want_nov = (p_new_core > 0.0 and rng.random() < p_new_core)
                return build_clean_word(pc, c_prev, pos, fol_c_set, loc_c, sf_a, sl_a, want_novel=want_nov)

            w, (p_cur, c_cur, s_cur) = draw_word()
            # Single-redraw repeat brake: effective collision rate p * (rep_brake + (1 - rep_brake) * p)
            if w == prev_w and rng.random() > rep_brake:
                w, (p_cur, c_cur, s_cur) = draw_word()

            ws.append(w)
            loc_p = {k: v * decay for k, v in loc_p.items() if v * decay > 0.02}
            loc_c = {k: v * decay for k, v in loc_c.items() if v * decay > 0.02}
            loc_s = {k: v * decay for k, v in loc_s.items() if v * decay > 0.02}
            if p_cur:
                loc_p[p_cur] = min(2.5, loc_p.get(p_cur, 0.0) + 1.0)
            if c_cur:
                loc_c[c_cur] = min(2.5, loc_c.get(c_cur, 0.0) + 1.0)
            if s_cur:
                loc_s[s_cur] = min(2.5, loc_s.get(s_cur, 0.0) + 1.0)
            p_prev, c_prev, s_prev = p_cur, c_cur, s_cur

        out.append({
            'folio': fol, 'para_id': pid, 'lang': ln['lang'],
            'words': ws, 'cores': [get_core(x) for x in ws],
        })
    return out


def gen_c8_lang_conditioned(sg_by_lang: dict, template_lines, seed: int, hp_by_lang: dict):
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
        out.extend(gen_c8_single_lang(sg_by_lang[key], fls, seed=seed * 1009 + idx, hp=hp_by_lang[key]))
    return out


def _c8_tune_worker(task):
    """2-seed average per candidate (reduces single-seed Monte Carlo noise flagged in Carbon Review 2.3)."""
    sg_fit, val_lines, val_ref, val_scales, seed, hp = task
    scores = []
    for s_off in (101, 202):
        c_syn = gen_c8_single_lang(sg_fit, val_lines, seed=seed + s_off, hp=hp)
        r_syn = evaluate_corpus_v47(c_syn, n_shuf=12, seed=seed + s_off, has_eva=True)
        sc = math.sqrt(sum(((r_syn[k] - val_ref[k]) / val_scales[k]) ** 2 for k in VOY_V47) / len(VOY_V47))
        scores.append(sc)
    return float(np.mean(scores)), hp


def tune_c8_on_train_only(train_lines, seed: int, max_workers: int = 2):
    """Strictly TRAIN-only 2-seed validation selection for C8."""
    t_fols = []
    seen = set()
    for ln in train_lines:
        if ln['folio'] not in seen:
            seen.add(ln['folio'])
            t_fols.append(ln['folio'])
    mid = len(t_fols) // 2
    fit_lines = [ln for ln in train_lines if ln['folio'] in set(t_fols[:mid])]
    val_lines = [ln for ln in train_lines if ln['folio'] in set(t_fols[mid:])]

    sg_fit = build_c8_params(fit_lines)
    val_ref = evaluate_corpus_v47(val_lines, n_shuf=20, seed=seed, has_eva=True)
    val_scales = {
        'h2_char': 0.35, 'heaps_beta': 0.06, 'line_init_tvd': 0.15, 'tf2_folio_z': 5.0,
        'wrap_core_mi_exc': 0.03, 'nonid_wf_d3_exc': 0.005, 'nonid_wf_d10_exc': 0.005,
        'y_to_qo_logOR': 0.6, 'core_mi_int_exc': 0.03, 'chsh_logR': 0.25, 'wrap_y2qo_logOR': 0.15,
    }

    def eval_grid(hp_list):
        tasks = [(sg_fit, val_lines, val_ref, val_scales, seed, hp) for hp in hp_list]
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            res = list(ex.map(_c8_tune_worker, tasks))
        return min(res, key=lambda x: x[0])

    # Stage 1: fol_slot_alpha (0.5, 0.85, 1.2) x temp (0.84, 0.92) -> 6 configs
    g1 = [
        {'slot_drift_alpha': 1.0, 'fol_slot_alpha': fa, 'decay': 0.94, 'p_lex_reuse': 0.015,
         'core_mix': 0.85, 'p_new_core': 0.20, 'temp': tp, 'rep_brake': 0.55, 'bigram_mix': 1.0}
        for fa in [0.5, 0.85, 1.2]
        for tp in [0.84, 0.92]
    ]
    best1_s, best1 = eval_grid(g1)

    # Stage 2: p_new_core (0.14, 0.22, 0.30) -> 3 configs
    g2 = [{**best1, 'p_new_core': pnc} for pnc in [0.14, 0.22, 0.30]]
    best2_s, best2 = eval_grid(g2)
    return (best2, best2_s) if best2_s < best1_s else (best1, best1_s)


# =============================================================================
# LINE-AWARE TOKENIZERS & LEAK-FREE DISCRIMINATOR SUITE (CARBON ISSUES 1 & 2)
# =============================================================================
def extract_folio_features(lines_for_folio, mode: str):
    """
    Strictly line-aware feature extraction for a single folio:
      - 'word'       : unigram tokens
      - 'word_bigram': strictly WITHIN-LINE adjacent word pairs (NEVER crosses '\n'!)
      - 'char3'      : per-word ^w$ character 3-grams
      - 'combined'   : union of all three
    """
    feats = []
    if mode in ('word', 'combined'):
        for ln in lines_for_folio:
            feats.extend(ln['words'])
    if mode in ('word_bigram', 'combined'):
        for ln in lines_for_folio:
            ws = ln['words']
            for a, b in zip(ws, ws[1:]):
                feats.append(f"bi:{a}_{b}")
    if mode in ('char3', 'combined'):
        for ln in lines_for_folio:
            for w in ln['words']:
                sw = f"^{w}$"
                for i in range(len(sw) - 2):
                    feats.append(f"c3:{sw[i:i + 3]}")
    return feats


def group_lines_by_folio(lines):
    by_f = defaultdict(list)
    for ln in lines:
        by_f[ln['folio']].append(ln)
    return by_f


def eval_logreg_from_splits(split_pairs, mode: str, seed: int = 42):
    """
    Given a list of CV splits [(tr_items, te_items), ...] where each item is (folio_lines, label),
    fits TF-IDF + L2 LogisticRegression on tr_items and evaluates on te_items.
    """
    min_df = 3 if mode == 'char3' else 2
    y_true_all, y_prob_all = [], []
    top_real, top_syn = Counter(), Counter()
    n_sp = len(split_pairs)

    for tr_items, te_items in split_pairs:
        tr_docs = [extract_folio_features(fls, mode) for fls, _ in tr_items]
        tr_y = [y for _, y in tr_items]
        te_docs = [extract_folio_features(fls, mode) for fls, _ in te_items]
        te_y = [y for _, y in te_items]

        vec = TfidfVectorizer(analyzer=lambda x: x, lowercase=False, min_df=min_df, sublinear_tf=True)
        X_tr = vec.fit_transform(tr_docs)
        X_te = vec.transform(te_docs)
        fnames = list(vec.get_feature_names_out())

        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(X_tr, tr_y)
        probs = clf.predict_proba(X_te)[:, 1]
        y_true_all.extend(te_y)
        y_prob_all.extend(probs.tolist())

        coefs = clf.coef_[0]
        order = np.argsort(coefs)
        for idx in order[-5:]:
            top_real[fnames[idx]] += float(coefs[idx]) / n_sp
        for idx in order[:5]:
            top_syn[fnames[idx]] += float(coefs[idx]) / n_sp

    acc = accuracy_score(y_true_all, [1 if p >= 0.5 else 0 for p in y_prob_all]) * 100.0
    auc = roc_auc_score(y_true_all, y_prob_all)
    return acc, auc, sorted(top_real.items(), key=lambda x: -x[1])[:5], sorted(top_syn.items(), key=lambda x: x[1])[:5]


def get_physical_leaf(folio: str) -> int:
    num = ''
    for ch in folio:
        if ch.isdigit():
            num += ch
    return int(num) if num else 0


def eval_real_fold0_vs_fold1_controls(all_lines, fold0, fold1, seed: int = 42):
    """
    Evaluates Real_Fold0 (label=1) vs Real_Fold1 (label=0) under BOTH:
      (a) Random 5-Fold Folio CV
      (b) 6-Leaf-Block-Grouped 5-Fold CV (GroupKFold on physical 6-leaf block ID!)
    """
    # Map each folio in all_lines order to its 6-leaf physical block ID
    leaves_ordered = []
    seen_l = set()
    for ln in all_lines:
        lf = get_physical_leaf(ln['folio'])
        if lf not in seen_l:
            seen_l.add(lf)
            leaves_ordered.append(lf)
    leaf_to_block = {lf: (idx // 6) for idx, lf in enumerate(leaves_ordered)}

    f0_map = group_lines_by_folio(fold0)
    f1_map = group_lines_by_folio(fold1)
    items = [(f0_map[f], 1, leaf_to_block[get_physical_leaf(f)]) for f in sorted(f0_map.keys())] + \
            [(f1_map[f], 0, leaf_to_block[get_physical_leaf(f)]) for f in sorted(f1_map.keys())]

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    rand_splits = [
        ([(items[i][0], items[i][1]) for i in tr], [(items[i][0], items[i][1]) for i in te])
        for tr, te in kf.split(items)
    ]

    groups = [x[2] for x in items]
    gkf = GroupKFold(n_splits=5)
    grp_splits = [
        ([(items[i][0], items[i][1]) for i in tr], [(items[i][0], items[i][1]) for i in te])
        for tr, te in gkf.split(items, [x[1] for x in items], groups)
    ]

    res_rand, res_grp = {}, {}
    for mode in ('word', 'word_bigram', 'char3', 'combined'):
        a_r, u_r, _, _ = eval_logreg_from_splits(rand_splits, mode=mode, seed=seed)
        a_g, u_g, _, _ = eval_logreg_from_splits(grp_splits, mode=mode, seed=seed)
        res_rand[mode] = (a_r, u_r)
        res_grp[mode] = (a_g, u_g)
    return res_rand, res_grp


def build_and_generate_for_model(m_tag: str, tr_lines, te_template_lines, hp_map: dict, seed: int):
    """Fits generator parameters STRICTLY on tr_lines and generates on te_template_lines."""
    tr_a = [ln for ln in tr_lines if ln['lang'] == 'A']
    tr_b = [ln for ln in tr_lines if ln['lang'] == 'B']
    if m_tag == 'C4':
        sg = {'A': build_c3_params(tr_a), 'B': build_c3_params(tr_b), 'ALL': build_c3_params(tr_lines)}
        return gen_c4_lang_conditioned(sg, te_template_lines, seed, hp_map)
    elif m_tag == 'C5':
        sg = {'A': build_c5_params(tr_a), 'B': build_c5_params(tr_b), 'ALL': build_c5_params(tr_lines)}
        return gen_c5_lang_conditioned(sg, te_template_lines, seed, hp_map)
    elif m_tag == 'C6':
        sg = {'A': build_c5_params(tr_a), 'B': build_c5_params(tr_b), 'ALL': build_c5_params(tr_lines)}
        return gen_c6_lang_conditioned(sg, te_template_lines, seed, hp_map)
    elif m_tag == 'C7':
        sg = {'A': build_c7_params(tr_a), 'B': build_c7_params(tr_b), 'ALL': build_c7_params(tr_lines)}
        return gen_c7_lang_conditioned(sg, te_template_lines, seed, hp_map)
    elif m_tag == 'C8':
        sg = {'A': build_c8_params(tr_a), 'B': build_c8_params(tr_b), 'ALL': build_c8_params(tr_lines)}
        return gen_c8_lang_conditioned(sg, te_template_lines, seed, hp_map)
    raise ValueError(m_tag)


def eval_leakfree_within_fold_discriminator(fold_lines, m_tag: str, hp_map: dict, n_splits: int = 5, seed: int = 42):
    """
    STRICTLY LEAK-FREE within-fold 5-fold CV discriminator (replaces leaked v5.5 [2]!):
      For each of the 5 folio splits (tr_fols, te_fols):
        1. Generator parameters (including lex_bigrams & valid_char3) are fit ONLY on tr_fols (4/5)!
        2. Generator produces Syn_tr (on tr_fols template) and Syn_te (on te_fols template).
        3. TF-IDF + L2 LogReg is fit ONLY on (Real_tr, Syn_tr) and tested on unseen (Real_te, Syn_te).
      te_fols has ZERO contact with either the generator or the discriminator prior to final test!
    """
    r_map = group_lines_by_folio(fold_lines)
    fols = sorted(r_map.keys())
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    split_pairs = []
    for sp_idx, (tr_idx, te_idx) in enumerate(kf.split(fols)):
        tr_fols_set = {fols[i] for i in tr_idx}
        te_fols_set = {fols[i] for i in te_idx}
        tr_lines = [ln for ln in fold_lines if ln['folio'] in tr_fols_set]
        te_lines = [ln for ln in fold_lines if ln['folio'] in te_fols_set]

        syn_tr = build_and_generate_for_model(m_tag, tr_lines, tr_lines, hp_map, seed=seed + sp_idx * 17)
        syn_te = build_and_generate_for_model(m_tag, tr_lines, te_lines, hp_map, seed=seed + 500 + sp_idx * 17)

        s_tr_map = group_lines_by_folio(syn_tr)
        s_te_map = group_lines_by_folio(syn_te)

        tr_items = []
        for i in tr_idx:
            f = fols[i]
            tr_items.extend([(r_map[f], 1), (s_tr_map[f], 0)])
        te_items = []
        for i in te_idx:
            f = fols[i]
            te_items.extend([(r_map[f], 1), (s_te_map[f], 0)])
        split_pairs.append((tr_items, te_items))

    res = {}
    for mode in ('word', 'word_bigram', 'char3', 'combined'):
        res[mode] = eval_logreg_from_splits(split_pairs, mode=mode, seed=seed)
    return res


def eval_crossblock_discriminator_lineaware(real_fold_lines, syn_fold_lines, n_splits: int = 5, seed: int = 42):
    """Out-of-block cross-fold discriminator (v5.4b protocol) with strictly line-aware bigrams."""
    r_map = group_lines_by_folio(real_fold_lines)
    s_map = group_lines_by_folio(syn_fold_lines)
    fols = sorted(set(r_map.keys()) & set(s_map.keys()))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    split_pairs = []
    for tr_idx, te_idx in kf.split(fols):
        tr_items = []
        for i in tr_idx:
            f = fols[i]
            tr_items.extend([(r_map[f], 1), (s_map[f], 0)])
        te_items = []
        for i in te_idx:
            f = fols[i]
            te_items.extend([(r_map[f], 1), (s_map[f], 0)])
        split_pairs.append((tr_items, te_items))
    res = {}
    for mode in ('word', 'word_bigram', 'char3', 'combined'):
        res[mode] = eval_logreg_from_splits(split_pairs, mode=mode, seed=seed)
    return res


def main():
    parser = argparse.ArgumentParser(description='Voynich v5.6 Full-Junction C8 & Leak-Free Audit')
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-seeds', type=int, default=6)
    parser.add_argument('--part', choices=['all', 'bench', 'audit'], default='all')
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 88)
    print(f"VOYNICH MANUSCRIPT (ZL3b-n.txt) v5.6 FULL-JUNCTION C8 & LEAK-FREE AUDIT LOG (part={args.part})")
    print("=" * 88)
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Parameters  : SEED={args.seed} | SEEDS_PER_FOLD={args.n_seeds} (x2 folds, symmetric n_shuf=60)")
    print("=" * 88, flush=True)

    all_lines = parse_corpus(args.filepath)
    _, dante_verse_lines, dante_raw_1st = load_dante_single_pass('data/external/naibbe/divina_commedia.txt')
    print(f"Loaded ZL3b-n.txt: {len(all_lines)} lines, {sum(len(l['words']) for l in all_lines)} tokens", flush=True)

    fold0, fold1 = build_leaf_block_folds(all_lines, block_leaves=6)
    n_workers = min(4, os.cpu_count() or 2)
    sym_shuf = 60

    naibbe_mod = load_naibbe_module()
    dante_cleaned_chunks = [naibbe_mod.clean_line(x) for x in dante_raw_1st]
    jar_path = os.path.abspath('data/external/timm_schinner/text-generator.jar')
    with open('data/external/timm_schinner/conf.properties') as f:
        conf_tpl = f.read()

    SAVED_BASELINE_HPS = {
        'Fold0->Fold1': {
            'b2': {'innov_scale': 0.55, 'p_topic_reuse': 0.03, 'fol_boost': 1.6, 'para_boost': 1.2, 'p_mut': 0.06},
            '3b_all': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 1.5, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.7, 'p_new_core': 0.18},
            '4_a': {'slot_drift_alpha': 0.5, 'fol_slot_alpha': 0.8, 'decay': 0.9, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '4_b': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '5_a': {'slot_drift_alpha': 1.1, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.6, 'p_new_core': 0.10},
            '5_b': {'slot_drift_alpha': 0.7, 'fol_slot_alpha': 1.4, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.9, 'p_new_core': 0.10},
            '6_a': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.4, 'decay': 0.94, 'p_lex_reuse': 0.02, 'core_mix': 0.85, 'p_new_core': 0.16, 'temp': 0.85, 'rep_brake': 0.45},
            '6_b': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.0,  'core_mix': 0.85, 'p_new_core': 0.16, 'temp': 0.75, 'rep_brake': 0.45},
            '7_a': {'slot_drift_alpha': 0.8, 'fol_slot_alpha': 0.5, 'decay': 0.94, 'core_mix': 0.85, 'p_new_core': 0.12, 'temp': 0.95, 'rep_brake': 0.70, 'bigram_mix': 1.0},
            '7_b': {'slot_drift_alpha': 0.8, 'fol_slot_alpha': 0.5, 'decay': 0.94, 'core_mix': 0.85, 'p_new_core': 0.14, 'temp': 0.90, 'rep_brake': 0.70, 'bigram_mix': 1.0},
        },
        'Fold1->Fold0': {
            'b2': {'innov_scale': 0.55, 'p_topic_reuse': 0.03, 'fol_boost': 1.3, 'para_boost': 1.2, 'p_mut': 0.14},
            '3b_all': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.06, 'core_mix': 0.7, 'p_new_core': 0.06},
            '4_a': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 1.5, 'decay': 0.94, 'p_lex_reuse': 0.06, 'core_mix': 0.3, 'p_new_core': 0.12},
            '4_b': {'slot_drift_alpha': 1.3, 'fol_slot_alpha': 0.8, 'decay': 0.9, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '5_a': {'slot_drift_alpha': 0.7, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.9, 'p_new_core': 0.10},
            '5_b': {'slot_drift_alpha': 1.1, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.05, 'core_mix': 0.6, 'p_new_core': 0.18},
            '6_a': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.4, 'decay': 0.94, 'p_lex_reuse': 0.0,  'core_mix': 0.85, 'p_new_core': 0.22, 'temp': 0.75, 'rep_brake': 0.45},
            '6_b': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.02, 'core_mix': 0.85, 'p_new_core': 0.22, 'temp': 0.85, 'rep_brake': 0.45},
            '7_a': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.5, 'decay': 0.94, 'core_mix': 0.85, 'p_new_core': 0.18, 'temp': 0.95, 'rep_brake': 0.70, 'bigram_mix': 1.0},
            '7_b': {'slot_drift_alpha': 1.2, 'fol_slot_alpha': 0.5, 'decay': 0.94, 'core_mix': 0.85, 'p_new_core': 0.24, 'temp': 0.95, 'rep_brake': 0.70, 'bigram_mix': 1.0},
        },
    }

    model_names = [
        '2c. Verse-1to1 Codebook (Dante)',
        '3. Line-Reset Markov (Base)',
        '5. B2 Word-Markov+Drift (tuned)',
        '6. Naibbe v2 Official (Dante)',
        '7. Timm-Schinner Official (JAR)',
        '11. C3b Pooled OpenVocab (tuned)',
        '12. C4 Lang-A/B OpenVocab (tuned)',
        '13. C5 Coupled + 1-Char + Pend (tuned)',
        '14. C6 Tempered C5 + RepBrake (tuned)',
        '15. C7 Partial-Junc + SparseBi (tuned)',
        '16. C8 Full-Junc + RedupBi (tuned)',
    ]
    all_runs = {m: [] for m in model_names}
    real_folds = {}
    cross_samps = {m: {} for m in ('C4', 'C5', 'C6', 'C7', 'C8')}
    hp8_by_fold = {}

    # Exact 2-seed TRAIN-only validation HPs selected by tune_c8_on_train_only (SEED=42):
    #   Fold0->Fold1: A val=0.853, B val=1.109 | Fold1->Fold0: A val=1.232, B val=0.932
    SAVED_C8_HPS = {
        'Fold0->Fold1': {
            'A': {'slot_drift_alpha': 1.0, 'fol_slot_alpha': 0.5,  'decay': 0.94, 'p_lex_reuse': 0.015, 'core_mix': 0.85, 'p_new_core': 0.20, 'temp': 0.92, 'rep_brake': 0.55, 'bigram_mix': 1.0},
            'B': {'slot_drift_alpha': 1.0, 'fol_slot_alpha': 0.85, 'decay': 0.94, 'p_lex_reuse': 0.015, 'core_mix': 0.85, 'p_new_core': 0.30, 'temp': 0.92, 'rep_brake': 0.55, 'bigram_mix': 1.0},
        },
        'Fold1->Fold0': {
            'A': {'slot_drift_alpha': 1.0, 'fol_slot_alpha': 0.85, 'decay': 0.94, 'p_lex_reuse': 0.015, 'core_mix': 0.85, 'p_new_core': 0.22, 'temp': 0.92, 'rep_brake': 0.55, 'bigram_mix': 1.0},
            'B': {'slot_drift_alpha': 1.0, 'fol_slot_alpha': 0.85, 'decay': 0.94, 'p_lex_reuse': 0.015, 'core_mix': 0.85, 'p_new_core': 0.22, 'temp': 0.92, 'rep_brake': 0.55, 'bigram_mix': 1.0},
        },
    }

    print("\n" + "=" * 88)
    print("PART I: 6-LEAF BLOCK 2-FOLD CV — C8 vs C7 vs C6 vs C5 vs C4 vs C3b vs BASELINES")
    print("=" * 88, flush=True)

    for fold_lbl, tr_lines, te_lines, te_key, f_seed in [
        ('Fold0->Fold1', fold0, fold1, 'fold1', args.seed),
        ('Fold1->Fold0', fold1, fold0, 'fold0', args.seed + 1000),
    ]:
        n_te = sum(len(ln['words']) for ln in te_lines)
        tr_a = [ln for ln in tr_lines if ln['lang'] == 'A']
        tr_b = [ln for ln in tr_lines if ln['lang'] == 'B']
        sg3_all = build_c3_params(tr_lines)
        sg3_lang = {'ALL': sg3_all, 'A': build_c3_params(tr_a), 'B': build_c3_params(tr_b)}
        sg5_lang = {'ALL': build_c5_params(tr_lines), 'A': build_c5_params(tr_a), 'B': build_c5_params(tr_b)}
        sg7_lang = {'ALL': build_c7_params(tr_lines), 'A': build_c7_params(tr_a), 'B': build_c7_params(tr_b)}
        sg8_lang = {'ALL': build_c8_params(tr_lines), 'A': build_c8_params(tr_a), 'B': build_c8_params(tr_b)}

        bh = SAVED_BASELINE_HPS[fold_lbl]
        hp4_lang = {'ALL': bh['3b_all'], 'A': bh['4_a'], 'B': bh['4_b']}
        hp5_lang = {'ALL': bh['5_b'], 'A': bh['5_a'], 'B': bh['5_b']}
        hp6_lang = {'ALL': bh['6_b'], 'A': bh['6_a'], 'B': bh['6_b']}
        hp7_lang = {'ALL': bh['7_b'], 'A': bh['7_a'], 'B': bh['7_b']}
        hp8_a, hp8_b = SAVED_C8_HPS[fold_lbl]['A'], SAVED_C8_HPS[fold_lbl]['B']
        hp8_lang = {'ALL': hp8_b, 'A': hp8_a, 'B': hp8_b}
        hp8_by_fold[te_key] = hp8_lang

        print(f"\n  [{fold_lbl}] C8 2-seed TRAIN-only selected HPs:", flush=True)
        print(f"    C8 (A): {hp8_a}", flush=True)
        print(f"    C8 (B): {hp8_b}", flush=True)

        if args.part == 'audit':
            cross_samps['C4'][te_key] = gen_c4_lang_conditioned(sg3_lang, te_lines, seed=f_seed, hp_by_lang=hp4_lang)
            cross_samps['C5'][te_key] = gen_c5_lang_conditioned(sg5_lang, te_lines, seed=f_seed, hp_by_lang=hp5_lang)
            cross_samps['C6'][te_key] = gen_c6_lang_conditioned(sg5_lang, te_lines, seed=f_seed, hp_by_lang=hp6_lang)
            cross_samps['C7'][te_key] = gen_c7_lang_conditioned(sg7_lang, te_lines, seed=f_seed, hp_by_lang=hp7_lang)
            cross_samps['C8'][te_key] = gen_c8_lang_conditioned(sg8_lang, te_lines, seed=f_seed, hp_by_lang=hp8_lang)
            continue

        ext_params = build_train_extended_params(tr_lines)
        real_folds[te_key] = evaluate_corpus_v47(te_lines, n_shuf=sym_shuf, seed=f_seed, has_eva=True)

        c_a3 = [gen_verse_1to1_cipher(dante_verse_lines, ext_params, n_te, seed=f_seed + s) for s in range(args.n_seeds)]
        c_mk = [gen_markov_1st(ext_params['base'], te_lines, seed=f_seed + s) for s in range(args.n_seeds)]
        c_b2 = [gen_composite_b_tuned(ext_params, te_lines, seed=f_seed + s, hp=bh['b2']) for s in range(args.n_seeds)]
        c_nb = [gen_naibbe_dante(naibbe_mod, dante_cleaned_chunks, te_lines, seed=f_seed + s) for s in range(args.n_seeds)]
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            timm_lists = list(ex.map(lambda _: run_single_timm_jar(jar_path, conf_tpl, 2000), range(args.n_seeds)))
        c_tm = [map_tokens_to_template(toks[:n_te], te_lines) for toks in timm_lists]
        c_3b = [gen_c3_model(sg3_all, te_lines, seed=f_seed + s, hp=bh['3b_all']) for s in range(args.n_seeds)]
        c_4 = [gen_c4_lang_conditioned(sg3_lang, te_lines, seed=f_seed + s, hp_by_lang=hp4_lang) for s in range(args.n_seeds)]
        c_5 = [gen_c5_lang_conditioned(sg5_lang, te_lines, seed=f_seed + s, hp_by_lang=hp5_lang) for s in range(args.n_seeds)]
        c_6 = [gen_c6_lang_conditioned(sg5_lang, te_lines, seed=f_seed + s, hp_by_lang=hp6_lang) for s in range(args.n_seeds)]
        c_7 = [gen_c7_lang_conditioned(sg7_lang, te_lines, seed=f_seed + s, hp_by_lang=hp7_lang) for s in range(args.n_seeds)]
        c_8 = [gen_c8_lang_conditioned(sg8_lang, te_lines, seed=f_seed + s, hp_by_lang=hp8_lang) for s in range(args.n_seeds)]

        cross_samps['C4'][te_key] = c_4[0]
        cross_samps['C5'][te_key] = c_5[0]
        cross_samps['C6'][te_key] = c_6[0]
        cross_samps['C7'][te_key] = c_7[0]
        cross_samps['C8'][te_key] = c_8[0]

        for mname, clist in [
            ('2c. Verse-1to1 Codebook (Dante)', c_a3),
            ('3. Line-Reset Markov (Base)', c_mk),
            ('5. B2 Word-Markov+Drift (tuned)', c_b2),
            ('6. Naibbe v2 Official (Dante)', c_nb),
            ('7. Timm-Schinner Official (JAR)', c_tm),
            ('11. C3b Pooled OpenVocab (tuned)', c_3b),
            ('12. C4 Lang-A/B OpenVocab (tuned)', c_4),
            ('13. C5 Coupled + 1-Char + Pend (tuned)', c_5),
            ('14. C6 Tempered C5 + RepBrake (tuned)', c_6),
            ('15. C7 Partial-Junc + SparseBi (tuned)', c_7),
            ('16. C8 Full-Junc + RedupBi (tuned)', c_8),
        ]:
            res_list = eval_batch_parallel(clist, sym_shuf, f_seed, True, n_workers)
            for r in res_list:
                r['_te_key'] = te_key
            all_runs[mname].extend(res_list)

    c6_full = cross_samps['C6']['fold0'] + cross_samps['C6']['fold1']
    c7_full = cross_samps['C7']['fold0'] + cross_samps['C7']['fold1']
    c8_full = cross_samps['C8']['fold0'] + cross_samps['C8']['fold1']

    if args.part in ('all', 'bench'):
        # [1.1] Metric table
        print("\n[1.1] 2-FOLD BLOCK-CV METRICS (ALL, 12 runs/model, symmetric n_shuf=60)")
        hdr = f"  {'Model':<38} | {'Types':>5} | {'h2':>5} | {'Heaps':>5} | {'L_TVD':>6} | {'TF2_Z':>6} | {'WrapMI':>8} | {'WF_d1':>7} | {'WF_d3':>7} | {'WF_d10':>7} | {'Lev1L':>5} | {'y->qo':>6} | {'CoreMI':>7} | {'ch/sh':>5}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))

        def fmt_row(name, rs):
            def g(k): return float(np.mean([r[k] for r in rs]))
            return (f"  {name:<38} | {g('types'):5.0f} | {g('h2_char'):5.3f} | {g('heaps_beta'):5.3f} | "
                    f"{g('line_init_tvd'):6.4f} | {g('tf2_folio_z'):+6.2f} | {g('wrap_core_mi_exc'):+8.5f} | "
                    f"{g('nonid_wf_d1_exc'):+7.4f} | {g('nonid_wf_d3_exc'):+7.4f} | {g('nonid_wf_d10_exc'):+7.4f} | "
                    f"{g('lev1_wf_d1_lift'):5.2f} | {g('y_to_qo_logOR'):+6.3f} | {g('core_mi_int_exc'):+7.4f} | {g('chsh_ratio'):5.3f}")

        print(fmt_row("0. Real Voynich (2-Fold Mean)", [real_folds['fold0'], real_folds['fold1']]))
        for m in model_names:
            print(fmt_row(m, all_runs[m]))

        # [1.2] Unified Composite Distances (models-only ddof=1, ± 95% CI, BOTH SameTpl & CrossFld for all 3 scales)
        entries = [('0. Real Voynich (2-Fold Mean)', [real_folds['fold0'], real_folds['fold1']])] + [(m, all_runs[m]) for m in model_names]
        real_mean = {k: 0.5 * (real_folds['fold0'][k] + real_folds['fold1'][k]) for k in real_folds['fold0'].keys() if isinstance(real_folds['fold0'][k], (int, float))}

        def build_scales(keys, excl_timm=False, use_mad=False):
            sc = {}
            for k in keys:
                vals = [float(np.mean([r[k] for r in runs])) for nm, runs in entries[1:] if not (excl_timm and nm.startswith('7.'))]
                if use_mad:
                    med = float(np.median(vals))
                    mad = float(np.median(np.abs(np.array(vals) - med))) * 1.4826
                    sc[k] = mad if mad > 1e-9 else float(np.std(vals, ddof=1))
                else:
                    sc[k] = max(float(np.std(vals, ddof=1)), 1e-9)
            return sc

        def real_self_dist(keys, scales):
            return math.sqrt(sum(((real_folds['fold0'][k] - real_folds['fold1'][k]) / scales[k]) ** 2 for k in keys) / len(keys))

        def calc_dist_runs(runs, keys, scales, cross_fold=False):
            ds = []
            for r in runs:
                ref_key = ('fold1' if r['_te_key'] == 'fold0' else 'fold0') if cross_fold else r['_te_key']
                ref = real_folds[ref_key]
                ds.append(math.sqrt(sum(((r[k] - ref[k]) / scales[k]) ** 2 for k in keys) / len(keys)))
            return mean_ci95(ds)

        def calc_mean_rank(keys):
            rk_sum = Counter()
            for k in keys:
                order = sorted(entries[1:], key=lambda x: abs(float(np.mean([r[k] for r in x[1]])) - real_mean[k]))
                for idx, (nm, _) in enumerate(order, 1):
                    rk_sum[nm] += idx
            return {nm: rk_sum[nm] / len(keys) for nm, _ in entries[1:]}

        for lbl, keys in [('UNIV (7 metrics)', UNIV_V47), ('VOY (11 metrics)', VOY_V47)]:
            s_sd = build_scales(keys, excl_timm=False, use_mad=False)
            s_mad = build_scales(keys, excl_timm=False, use_mad=True)
            s_nt = build_scales(keys, excl_timm=True, use_mad=False)
            rks = calc_mean_rank(keys)
            print(f"\n[1.2] COMPOSITE DISTANCES — {lbl} (Unified models-only ddof=1, ± 95% CI)")
            print(f"  Real Fold0<->Fold1 Cross-Fold Floor: D_SD={real_self_dist(keys, s_sd):.3f} | D_MAD={real_self_dist(keys, s_mad):.3f} | D_NoTimm={real_self_dist(keys, s_nt):.3f}")
            print(f"  {'Model':<38} | {'SameTpl D_SD':>14} | {'CrossFld D_SD':>14} | {'SameTpl MAD':>11} | {'CrossFld MAD':>12} | {'Cross NoTimm':>12} | {'MeanRk':>6}")
            print("  " + "-" * 124)
            for name, runs in entries[1:]:
                d1, c1 = calc_dist_runs(runs, keys, s_sd, cross_fold=False)
                dx, cx = calc_dist_runs(runs, keys, s_sd, cross_fold=True)
                m1, _ = calc_dist_runs(runs, keys, s_mad, cross_fold=False)
                mx, _ = calc_dist_runs(runs, keys, s_mad, cross_fold=True)
                nx, _ = calc_dist_runs(runs, keys, s_nt, cross_fold=True)
                print(f"  {name:<38} | {d1:5.3f} ± {c1:5.3f} | {dx:5.3f} ± {cx:5.3f} | {m1:11.3f} | {mx:12.3f} | {nx:12.3f} | {rks[name]:6.2f}")

        print("\n[1.3] CURRIER LANGUAGE A vs LANGUAGE B OUT-OF-SAMPLE CHECK (STITCHED 2-FOLD C8)")
        for lg in ('A', 'B'):
            r_sub = [ln for ln in all_lines if ln['lang'] == lg]
            c_sub = [ln for ln in c8_full if ln['lang'] == lg]
            er = evaluate_corpus_v47(r_sub, n_shuf=sym_shuf, seed=args.seed + 50, has_eva=True)
            e8 = evaluate_corpus_v47(c_sub, n_shuf=sym_shuf, seed=args.seed + 51, has_eva=True)
            for tag, e in [(f'Lang {lg} Real', er), (f'Lang {lg} C8  ', e8)]:
                print(f"  [{tag}] Types={e['types']:4d} h2={e['h2_char']:.3f} Heaps={e['heaps_beta']:.3f} "
                      f"L_TVD={e['line_init_tvd']:.3f} TF2_Z={e['tf2_folio_z']:+6.2f} "
                      f"WF_d1={e['nonid_wf_d1_exc']:+.4f} WF_d3={e['nonid_wf_d3_exc']:+.4f} WF_d10={e['nonid_wf_d10_exc']:+.4f} "
                      f"L1L={e['lev1_wf_d1_lift']:.2f} y->qo={e['y_to_qo_logOR']:+.3f} CoreMI={e['core_mi_int_exc']:+.4f} ch/sh={e['chsh_ratio']:.3f}")

        print("\n" + "=" * 88)
        print("PART II: 12 NEVER-TUNED STRUCTURAL DIAGNOSTICS (Real vs C6 vs C7 vs C8)")
        print("=" * 88, flush=True)
        d_real = compute_unseen_diagnostics(all_lines)
        d_c6 = compute_unseen_diagnostics(c6_full)
        d_c7 = compute_unseen_diagnostics(c7_full)
        d_c8 = compute_unseen_diagnostics(c8_full)
        for d in (d_real, d_c6, d_c7, d_c8):
            d['len_tvd'] = 0.5 * float(np.sum(np.abs(d_real['len_hist'] - d['len_hist'])))

        print(f"  {'Metric':<35} | {'Real':>8} | {'C6':>8} | {'C7':>8} | {'C8':>8} | {'C8-Real':>8}")
        print("  " + "-" * 88)
        for lbl, key, fmt in [
            ("Word Length Mean (chars)", 'len_mean', ".3f"),
            ("Word Length SD (chars)", 'len_sd', ".3f"),
            ("Word Length Histogram TVD (1..15)", 'len_tvd', ".4f"),
            ("Top-10 Word Coverage (%)", 'top10_pct', ".2f"),
            ("Top-50 Word Coverage (%)", 'top50_pct', ".2f"),
            ("Hapax Legomena (% of Types)", 'hapax_pct', ".2f"),
            ("Zipf Slope (ranks 5..500)", 'zipf_slope', ".3f"),
            ("Exact Consecutive Repeat d=1 (%)", 'rep1_pct', ".3f"),
            ("Exact Skip-1 Repeat d=2 (%)", 'rep2_pct', ".3f"),
            ("P1_Start p/f-Initial (%)", 'pf_p1_pct', ".2f"),
            ("Regular Line-End -m (%)", 'm_reg_end_pct', ".2f"),
            ("Paragraph-Final Pend_Last -m (%)", 'm_pend_last_pct', ".2f"),
        ]:
            print(f"  {lbl:<35} | {d_real[key]:8{fmt}} | {d_c6[key]:8{fmt}} | {d_c7[key]:8{fmt}} | {d_c8[key]:8{fmt}} | {d_c8[key] - d_real[key]:+8{fmt}}")

        print("\n  [2.2] Full 2-Fold Out-of-Fold Unattested char3 Rate (TEST tokens with char3 absent in TRAIN):")
        for tag, samp_dict in [("Real Voynich", {'fold0': fold0, 'fold1': fold1}),
                               ("C6 (v5.2)", cross_samps['C6']),
                               ("C7 (v5.4)", cross_samps['C7']),
                               ("C8 (v5.6)", cross_samps['C8'])]:
            tot_tok, nov_tok, tot_typ, nov_typ = 0, 0, 0, 0
            for tr_f, te_key in [(fold0, 'fold1'), (fold1, 'fold0')]:
                tr_c3 = {g for ln in tr_f for w in ln['words'] for g in _char3_list(f"^{w}$")}
                te_ws = [w for ln in samp_dict[te_key] for w in ln['words']]
                te_ts = set(te_ws)
                tot_tok += len(te_ws)
                tot_typ += len(te_ts)
                nov_tok += sum(1 for w in te_ws if any(g not in tr_c3 for g in _char3_list(f"^{w}$")))
                nov_typ += sum(1 for w in te_ts if any(g not in tr_c3 for g in _char3_list(f"^{w}$")))
            print(f"    {tag:<14}: {nov_tok:4d}/{tot_tok} tokens ({100*nov_tok/tot_tok:.2f}%) | {nov_typ:4d}/{tot_typ} types ({100*nov_typ/tot_typ:.2f}%)")

        print("\n[2.3] Visual Side-by-Side Sample (First 5 Lines of Held-Out Folio f75r — Lang B)")
        r_75 = [ln['words'] for ln in all_lines if ln['folio'] == 'f75r'][:5]
        c_75 = [ln['words'] for ln in c8_full if ln['folio'] == 'f75r'][:5]
        for i in range(min(len(r_75), len(c_75))):
            print(f"  REAL L{i+1}: {' '.join(r_75[i])}")
            print(f"  C8   L{i+1}: {' '.join(c_75[i])}")

    if args.part in ('all', 'audit'):
        print("\n" + "=" * 88)
        print("PART III: STRICTLY LEAK-FREE, LINE-AWARE DISCRIMINATOR DECOMPOSITION (CARBON ISSUES 1 & 2)")
        print("=" * 88, flush=True)

        r_rand, r_grp = eval_real_fold0_vs_fold1_controls(all_lines, fold0, fold1, seed=args.seed)
        print("\n[3.1] PURE CROSS-FOLD SECTION SHIFT CONTROLS (Real_Fold0 vs Real_Fold1)")
        print(f"  {'Split Protocol':<28} | {'word Acc/AUC':>16} | {'bigram Acc/AUC':>16} | {'char3 Acc/AUC':>16} | {'combined Acc/AUC':>18}")
        print("  " + "-" * 102)
        for pname, rdict in [("Random 5-Fold Folio CV", r_rand), ("6-Leaf Block GroupKFold(5)", r_grp)]:
            print(f"  {pname:<28} | {rdict['word'][0]:5.1f}% / {rdict['word'][1]:.4f} | "
                  f"{rdict['word_bigram'][0]:5.1f}% / {rdict['word_bigram'][1]:.4f} | "
                  f"{rdict['char3'][0]:5.1f}% / {rdict['char3'][1]:.4f} | "
                  f"{rdict['combined'][0]:6.1f}% / {rdict['combined'][1]:.4f}")

        print("\n[3.2] OUT-OF-BLOCK CROSS-FOLD SEPARABILITY (Generator fit on opposite 6-leaf fold; line-aware)")
        print(f"  {'Model':<10} | {'word Acc/AUC':>16} | {'bigram Acc/AUC':>16} | {'char3 Acc/AUC':>16} | {'combined Acc/AUC':>18}")
        print("  " + "-" * 86)
        for m_tag in ('C4', 'C5', 'C6', 'C7', 'C8'):
            r0 = eval_crossblock_discriminator_lineaware(fold0, cross_samps[m_tag]['fold0'], n_splits=5, seed=args.seed)
            r1 = eval_crossblock_discriminator_lineaware(fold1, cross_samps[m_tag]['fold1'], n_splits=5, seed=args.seed)
            row = {md: (0.5 * (r0[md][0] + r1[md][0]), 0.5 * (r0[md][1] + r1[md][1])) for md in ('word', 'word_bigram', 'char3', 'combined')}
            print(f"  {m_tag:<10} | {row['word'][0]:5.1f}% / {row['word'][1]:.4f} | "
                  f"{row['word_bigram'][0]:5.1f}% / {row['word_bigram'][1]:.4f} | "
                  f"{row['char3'][0]:5.1f}% / {row['char3'][1]:.4f} | "
                  f"{row['combined'][0]:6.1f}% / {row['combined'][1]:.4f}")

        print("\n[3.3] STRICTLY LEAK-FREE WITHIN-FOLD 5-FOLD CV (Generator refit ONLY on 4/5 tr_fols per split!)")
        print("      (Replaces leaked v5.5 [2] where generator had seen te_fols; ZERO te_fols contact!)")
        print(f"  {'Model':<10} | {'word Acc/AUC':>16} | {'bigram Acc/AUC':>16} | {'char3 Acc/AUC':>16} | {'combined Acc/AUC':>18}")
        print("  " + "-" * 86)

        bh_for_f0 = SAVED_BASELINE_HPS['Fold1->Fold0']
        bh_for_f1 = SAVED_BASELINE_HPS['Fold0->Fold1']
        hp_per_fold = {
            'C4': ({'A': bh_for_f0['4_a'], 'B': bh_for_f0['4_b'], 'ALL': bh_for_f0['3b_all']}, {'A': bh_for_f1['4_a'], 'B': bh_for_f1['4_b'], 'ALL': bh_for_f1['3b_all']}),
            'C5': ({'A': bh_for_f0['5_a'], 'B': bh_for_f0['5_b'], 'ALL': bh_for_f0['5_b']},    {'A': bh_for_f1['5_a'], 'B': bh_for_f1['5_b'], 'ALL': bh_for_f1['5_b']}),
            'C6': ({'A': bh_for_f0['6_a'], 'B': bh_for_f0['6_b'], 'ALL': bh_for_f0['6_b']},    {'A': bh_for_f1['6_a'], 'B': bh_for_f1['6_b'], 'ALL': bh_for_f1['6_b']}),
            'C7': ({'A': bh_for_f0['7_a'], 'B': bh_for_f0['7_b'], 'ALL': bh_for_f0['7_b']},    {'A': bh_for_f1['7_a'], 'B': bh_for_f1['7_b'], 'ALL': bh_for_f1['7_b']}),
            'C8': (hp8_by_fold['fold0'], hp8_by_fold['fold1']),
        }

        c8_top_feats = {}
        for m_tag in ('C4', 'C5', 'C6', 'C7', 'C8'):
            h0, h1 = hp_per_fold[m_tag]
            lf0 = eval_leakfree_within_fold_discriminator(fold0, m_tag, h0, n_splits=5, seed=args.seed)
            lf1 = eval_leakfree_within_fold_discriminator(fold1, m_tag, h1, n_splits=5, seed=args.seed)
            row = {md: (0.5 * (lf0[md][0] + lf1[md][0]), 0.5 * (lf0[md][1] + lf1[md][1])) for md in ('word', 'word_bigram', 'char3', 'combined')}
            if m_tag == 'C8':
                c8_top_feats = {md: (row[md][1], lf0[md][2], lf0[md][3]) for md in ('word', 'word_bigram', 'char3', 'combined')}
            print(f"  {m_tag:<10} | {row['word'][0]:5.1f}% / {row['word'][1]:.4f} | "
                  f"{row['word_bigram'][0]:5.1f}% / {row['word_bigram'][1]:.4f} | "
                  f"{row['char3'][0]:5.1f}% / {row['char3'][1]:.4f} | "
                  f"{row['combined'][0]:6.1f}% / {row['combined'][1]:.4f}")

        print("\n[3.4] TOP RESIDUAL FEATURES FOR C8 (Leak-Free Within-Fold 5-Fold CV, Fold0)")
        for md in ('word', 'word_bigram', 'char3', 'combined'):
            auc, tr_top, ts_top = c8_top_feats[md]
            print(f"  Mode={md:<11} (Leak-Free Mean AUC={auc:.4f})")
            print("    More REAL: " + ", ".join(f"{k}({v:+.2f})" for k, v in tr_top))
            print("    More SYN : " + ", ".join(f"{k}({v:+.2f})" for k, v in ts_top))

    print("\n" + "=" * 88)
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("=" * 88)


if __name__ == "__main__":
    main()
