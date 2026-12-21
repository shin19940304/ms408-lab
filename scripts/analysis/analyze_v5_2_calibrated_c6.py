#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) v5.2 Tempered Coupled Slot-Grammar (C6) Verification Script.
Single reproducible script (SEED=42) testing whether two minimal, principled fixes on top of C5:
  1. Probability tempering (probs ** temp, temp < 1.0) on P(core | prefix) and P(suffix | p, c)
     — flattens over-peaked top-10 words while strictly preserving 0**temp = 0 forbidden combos!
  2. Mild immediate-repeat brake (rep_brake) preventing artificial daiin-daiin / okaiin-okaiin loops
simultaneously achieve:
  - #1 composite distance on BOTH Same-Template AND Fair Cross-Fold Floor (UNIV 7 & VOY 11)
  - Calibration of Top-10%, Hapax%, Zipf slope, Consecutive Repeat d=1, Types, HeapsB, and TF2_Z
  - Minimal separability |AUC - 0.50| on held-out 2-fold adversarial discriminators
    (word, word_bigram, char3) compared to C4 and C5!

Read-only on ZL3b-n.txt. All numbers in the v5.2 report must match this script's log 1-to-1.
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
    folio_nb_discriminator,
)
from analyze_v5_1_coupled_grammar_c5 import (
    build_c5_params,
    sample_novel_core_for_prefix,
    gen_c5_lang_conditioned,
)


# =============================================================================
# C6: TEMPERED COUPLED SLOT-GRAMMAR + MILD REPEAT BRAKE
# =============================================================================
def gen_c6_single_lang(sg, template_lines, seed: int, hp: dict):
    """
    C6 generator for a single Currier language subset:
      - Exact C5 coupled grammar P(core | prefix), P(suffix | prefix, core), 1-char class,
        Regular_End vs Pend_Last separation, and ratio-preserving core transitions
      - PLUS probability tempering (p ** temp) preserving exact 0-probability forbidden combos
      - PLUS mild immediate exact-word repeat brake (rep_brake).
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

    slot_drift_alpha = hp['slot_drift_alpha']
    fol_slot_alpha = hp['fol_slot_alpha']
    decay = hp['decay']
    p_lex_reuse = hp['p_lex_reuse']
    core_mix = hp['core_mix']
    p_new_core = hp['p_new_core']
    temp = hp['temp']              # < 1.0 flattens over-peaked top combos while keeping 0**temp == 0
    rep_brake = hp['rep_brake']    # probability of accepting an exact immediate repeat w == prev_w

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
                for _ in range(30):
                    p0 = sample_weighted(sg['pref_global'], fol_p_boost, {}, fol_slot_alpha, 0.0, use_temp=temp)
                    c0 = sample_novel_core_for_prefix(sg, p0, '', rng) if rng.random() < p_new_core else sample_coupled_core(p0, None, fol_c_set, {})
                    sb = suf_by_pc['mid'].get((p0, c0)) or suf_by_core['mid'].get(c0) or suf_global['mid']
                    s0 = sample_weighted(sb, fol_s_boost, {}, fol_slot_alpha, 0.0, use_temp=temp)
                    fol_lex_pool.append(p0 + c0 + s0)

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
            ps0 = sample_weighted(sg['start_p'], fol_p_boost, loc_p, 0.5 * fol_slot_alpha, 0.5 * slot_drift_alpha, use_temp=temp)
            cs0 = sample_novel_core_for_prefix(sg, ps0, '', rng) if rng.random() < p_new_core else sample_coupled_core(ps0, None, fol_c_set, loc_c)
            sb0 = suf_by_pc['mid'].get((ps0, cs0)) or suf_by_core['mid'].get(cs0) or sg['start_s']
            ss0 = sample_weighted(sb0, fol_s_boost, loc_s, 0.5 * fol_slot_alpha, 0.5 * slot_drift_alpha, use_temp=temp)
            w0 = ps0 + cs0 + ss0
        else:
            w0 = p2_ks[int(rng.choice(len(p2_ks), p=p2_ps))]
        ws = [w0]
        p_prev, c_prev, s_prev = decompose_pcs(w0) if len(w0) >= 2 else ('', None, '')

        for j in range(1, L):
            pos = ('pend_last' if last_line else 'reg_end') if (j == L - 1) else 'mid'
            prev_w = ws[-1]
            prev_y = prev_w.endswith('y')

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
                if p_new_core > 0.0 and rng.random() < p_new_core:
                    if fol_novel_by_p[pc] and rng.random() < 0.25:
                        cc = fol_novel_by_p[pc][int(rng.integers(0, len(fol_novel_by_p[pc])))]
                    else:
                        cc = sample_novel_core_for_prefix(sg, pc, c_prev or '', rng)
                        if len(fol_novel_by_p[pc]) < 6:
                            fol_novel_by_p[pc].append(cc)
                else:
                    cc = sample_coupled_core(pc, c_prev, fol_c_set, loc_c)
                s_base = suf_by_pc[pos].get((pc, cc)) or suf_by_core[pos].get(cc) or suf_global[pos]
                sf_a = fol_slot_alpha if pos == 'mid' else 0.5 * fol_slot_alpha
                sl_a = slot_drift_alpha if pos == 'mid' else 0.5 * slot_drift_alpha
                sc = sample_weighted(s_base, fol_s_boost, loc_s, sf_a, sl_a, use_temp=temp)
                return pc + cc + sc, (pc, cc, sc)

            w, (p_cur, c_cur, s_cur) = draw_word()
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


def gen_c6_lang_conditioned(sg_by_lang: dict, template_lines, seed: int, hp_by_lang: dict):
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
        out.extend(gen_c6_single_lang(sg_by_lang[key], fls, seed=seed * 1009 + idx, hp=hp_by_lang[key]))
    return out


def _c6_tune_worker(task):
    sg_fit, val_lines, val_ref, val_scales, seed, hp = task
    c1 = gen_c6_single_lang(sg_fit, val_lines, seed=seed + 101, hp=hp)
    r1 = evaluate_corpus_v47(c1, n_shuf=15, seed=seed + 1, has_eva=True)
    score = math.sqrt(sum(((r1[k] - val_ref[k]) / val_scales[k]) ** 2 for k in VOY_V47) / len(VOY_V47))
    return score, hp


def tune_c6_on_train_only(train_lines, seed: int, max_workers: int = 4):
    """Strictly TRAIN-only internal validation split to select C6 hyperparameters (parallelized)."""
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
            res = [_c6_tune_worker(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                res = list(ex.map(_c6_tune_worker, tasks))
        return min(res, key=lambda x: x[0])

    # Stage 1: temp, fol_slot_alpha, slot_drift_alpha (8 configs in parallel)
    g1 = [
        {'slot_drift_alpha': sa, 'fol_slot_alpha': fa, 'decay': 0.94,
         'p_lex_reuse': 0.02, 'core_mix': 0.85, 'p_new_core': 0.14,
         'temp': tp, 'rep_brake': 0.45}
        for tp in [0.75, 0.85]
        for fa in [0.4, 0.8]
        for sa in [0.8, 1.2]
    ]
    best1_s, best1 = eval_grid(g1)

    # Stage 2: p_new_core & p_lex_reuse & rep_brake (6 configs in parallel)
    g2 = [
        {**best1, 'p_new_core': pnc, 'p_lex_reuse': pl}
        for pnc in [0.10, 0.16, 0.22]
        for pl in [0.00, 0.02]
    ]
    best2_s, best2 = eval_grid(g2)
    return (best2, best2_s) if best2_s < best1_s else (best1, best1_s)


def main():
    parser = argparse.ArgumentParser(description='Voynich v5.2 Tempered Coupled Slot-Grammar (C6)')
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-seeds', type=int, default=6, help='Seeds per fold (x2 folds)')
    args = parser.parse_args()

    t0 = time.time()
    print("========================================================================================")
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) v5.2 TEMPERED COUPLED GRAMMAR (C6) VERIFICATION LOG")
    print("========================================================================================")
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}")
    print(f"Parameters  : SEED={args.seed} | SEEDS_PER_FOLD={args.n_seeds} (x2 folds, symmetric n_shuf=60)")
    print("========================================================================================", flush=True)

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

    # Exact TRAIN-only selected HPs from v4.9/v5.0/v5.1 logs for baselines; C6 is tuned fresh below!
    SAVED_BASELINE_HPS = {
        'Fold0->Fold1': {
            'b2': {'innov_scale': 0.55, 'p_topic_reuse': 0.03, 'fol_boost': 1.6, 'para_boost': 1.2, 'p_mut': 0.06},
            '3b_all': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 1.5, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.7, 'p_new_core': 0.18},
            '4_a': {'slot_drift_alpha': 0.5, 'fol_slot_alpha': 0.8, 'decay': 0.9, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '4_b': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '5_a': {'slot_drift_alpha': 1.1, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.6, 'p_new_core': 0.10},
            '5_b': {'slot_drift_alpha': 0.7, 'fol_slot_alpha': 1.4, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.9, 'p_new_core': 0.10},
        },
        'Fold1->Fold0': {
            'b2': {'innov_scale': 0.55, 'p_topic_reuse': 0.03, 'fol_boost': 1.3, 'para_boost': 1.2, 'p_mut': 0.14},
            '3b_all': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.06, 'core_mix': 0.7, 'p_new_core': 0.06},
            '4_a': {'slot_drift_alpha': 0.9, 'fol_slot_alpha': 1.5, 'decay': 0.94, 'p_lex_reuse': 0.06, 'core_mix': 0.3, 'p_new_core': 0.12},
            '4_b': {'slot_drift_alpha': 1.3, 'fol_slot_alpha': 0.8, 'decay': 0.9, 'p_lex_reuse': 0.03, 'core_mix': 0.5, 'p_new_core': 0.18},
            '5_a': {'slot_drift_alpha': 0.7, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.03, 'core_mix': 0.9, 'p_new_core': 0.10},
            '5_b': {'slot_drift_alpha': 1.1, 'fol_slot_alpha': 0.8, 'decay': 0.94, 'p_lex_reuse': 0.05, 'core_mix': 0.6, 'p_new_core': 0.18},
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
        '14. C6 Tempered C5 + RepBrake (tuned)',
    ]
    all_runs = {m: [] for m in model_specs}
    real_folds = {}
    c5_samp, c6_samp = {}, {}

    print("\n========================================================================================")
    print("PART I: 6-LEAF BLOCK 2-FOLD CV — C6 vs C5 vs C4 vs C3b vs BASELINES (FAIR FLOOR)")
    print("========================================================================================", flush=True)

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
        hp4_lang = {'ALL': bh['3b_all'], 'A': bh['4_a'], 'B': bh['4_b']}
        hp5_lang = {'ALL': bh['5_b'], 'A': bh['5_a'], 'B': bh['5_b']}

        hp6_a, s6_a = tune_c6_on_train_only(tr_a, seed=f_seed + 41, max_workers=n_workers)
        hp6_b, s6_b = tune_c6_on_train_only(tr_b, seed=f_seed + 42, max_workers=n_workers)
        hp6_lang = {'ALL': hp6_b, 'A': hp6_a, 'B': hp6_b}

        print(f"\n  [{fold_lbl}] C6 fresh TRAIN-only validation selection:", flush=True)
        print(f"    C6 (A, val={s6_a:.3f}): {hp6_a}", flush=True)
        print(f"    C6 (B, val={s6_b:.3f}): {hp6_b}", flush=True)

        res_te = evaluate_corpus_v47(te_lines, n_shuf=sym_shuf, seed=f_seed, has_eva=True)
        real_folds[te_key] = res_te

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

        c5_samp[te_key] = c_5[0]
        c6_samp[te_key] = c_6[0]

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
        ]:
            res_list = eval_batch_parallel(clist, sym_shuf, f_seed, True, n_workers)
            for r in res_list:
                r['_te_key'] = te_key
            all_runs[mname].extend(res_list)

    real_mean = {k: 0.5 * (real_folds['fold0'][k] + real_folds['fold1'][k]) for k in real_folds['fold0'].keys()}
    entries = [('0. Real Voynich (2-Fold Mean)', [real_folds['fold0'], real_folds['fold1']])] + [
        (m, all_runs[m]) for m in model_specs
    ]

    print(f"\n[1.1] 2-FOLD BLOCK-CV METRICS (ALL, {2*args.n_seeds} runs/model, symmetric n_shuf=60)")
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
        print(f"\n[1.2] COMPOSITE DISTANCES — {lbl}")
        print(f"  Real Fold0<->Fold1 Cross-Fold Floor: D_SD={real_self_dist(keys, s_sd):.3f} | D_MAD={real_self_dist(keys, s_mad):.3f} | D_NoTimm={real_self_dist(keys, s_nt):.3f}")
        print(f"  {'Model':<38} | {'SameTpl D_SD':>15} | {'CrossFld D_SD':>15} | {'SameTpl D_MAD':>15} | {'D_NoTimm':>8} | {'MeanRk':>6}")
        print("  " + "-" * 112)
        for name, runs in entries[1:]:
            d1, c1 = calc_dist_runs(runs, keys, s_sd, cross_fold=False)
            dx, cx = calc_dist_runs(runs, keys, s_sd, cross_fold=True)
            d2, c2 = calc_dist_runs(runs, keys, s_mad, cross_fold=False)
            d3, _ = calc_dist_runs(runs, keys, s_nt, cross_fold=False)
            print(f"  {name:<38} | {d1:5.3f} ± {c1:5.3f}  | {dx:5.3f} ± {cx:5.3f}  | {d2:5.3f} ± {c2:5.3f}  | {d3:8.3f} | {rks[name]:6.2f}")

    # Currier A vs B check for C6
    print("\n[1.3] CURRIER LANGUAGE A vs LANGUAGE B OUT-OF-SAMPLE CHECK (STITCHED 2-FOLD C6)")
    c5_full = c5_samp['fold0'] + c5_samp['fold1']
    c6_full = c6_samp['fold0'] + c6_samp['fold1']
    for lang in ['A', 'B']:
        r_sub = [ln for ln in all_lines if ln['lang'] == lang]
        c6_sub = [ln for ln in c6_full if ln['lang'] == lang]
        er = evaluate_corpus_v47(r_sub, n_shuf=sym_shuf, seed=args.seed, has_eva=True)
        e6 = evaluate_corpus_v47(c6_sub, n_shuf=sym_shuf, seed=args.seed, has_eva=True)
        for lbl, e in [(f'Lang {lang} Real', er), (f'Lang {lang} C6  ', e6)]:
            print(
                f"  [{lbl}] Types={e['types']:4d} h2={e['h2_char']:.3f} Heaps={e['heaps_beta']:.3f} "
                f"L_TVD={e['line_init_tvd']:.3f} TF2_Z={e['tf2_folio_z']:+5.2f} "
                f"WF_d1={e['nonid_wf_d1_exc']:+.4f} WF_d3={e['nonid_wf_d3_exc']:+.4f} WF_d10={e['nonid_wf_d10_exc']:+.4f} "
                f"L1L={e['lev1_wf_d1_lift']:.2f} y->qo={e['y_to_qo_logOR']:+.3f} CoreMI={e['core_mi_int_exc']:+.4f} ch/sh={e['chsh_ratio']:.3f}"
            )

    # PART II: ADVERSARIAL FALSIFICATION RE-MATCH (REAL vs C5 vs C6)
    print("\n========================================================================================")
    print("PART II: ADVERSARIAL FALSIFICATION — NEVER-TUNED DIAGNOSTICS & DISCRIMINATOR (C5 -> C6)")
    print("========================================================================================", flush=True)
    d_real = compute_unseen_diagnostics(all_lines)
    d_c5 = compute_unseen_diagnostics(c5_full)
    d_c6 = compute_unseen_diagnostics(c6_full)
    tvd5 = 0.5 * float(np.sum(np.abs(d_real['len_hist'] - d_c5['len_hist'])))
    tvd6 = 0.5 * float(np.sum(np.abs(d_real['len_hist'] - d_c6['len_hist'])))

    print("\n[2.1] 12 Never-Tuned Structural Diagnostics (Real vs C5 vs C6)")
    print(f"  {'Metric':<35} | {'Real':>9} | {'C5':>9} | {'C6':>9} | {'C6-Real':>9}")
    print("  " + "-" * 83)
    for lbl, rv, v5, v6, sp in [
        ('Word Length Mean (chars)', d_real['len_mean'], d_c5['len_mean'], d_c6['len_mean'], '.3f'),
        ('Word Length SD (chars)', d_real['len_sd'], d_c5['len_sd'], d_c6['len_sd'], '.3f'),
        ('Word Length Histogram TVD (1..15)', 0.0, tvd5, tvd6, '.4f'),
        ('Top-10 Word Coverage (%)', d_real['top10_pct'], d_c5['top10_pct'], d_c6['top10_pct'], '.2f'),
        ('Top-50 Word Coverage (%)', d_real['top50_pct'], d_c5['top50_pct'], d_c6['top50_pct'], '.2f'),
        ('Hapax Legomena (% of Types)', d_real['hapax_pct'], d_c5['hapax_pct'], d_c6['hapax_pct'], '.2f'),
        ('Zipf Slope (ranks 5..500)', d_real['zipf_slope'], d_c5['zipf_slope'], d_c6['zipf_slope'], '.3f'),
        ('Exact Consecutive Repeat d=1 (%)', d_real['rep1_pct'], d_c5['rep1_pct'], d_c6['rep1_pct'], '.3f'),
        ('Exact Skip-1 Repeat d=2 (%)', d_real['rep2_pct'], d_c5['rep2_pct'], d_c6['rep2_pct'], '.3f'),
        ('P1_Start p/f-Initial (%)', d_real['pf_p1_pct'], d_c5['pf_p1_pct'], d_c6['pf_p1_pct'], '.2f'),
        ('Regular Line-End -m (%)', d_real['m_reg_end_pct'], d_c5['m_reg_end_pct'], d_c6['m_reg_end_pct'], '.2f'),
        ('Paragraph-Final Pend_Last -m (%)', d_real['m_pend_last_pct'], d_c5['m_pend_last_pct'], d_c6['m_pend_last_pct'], '.2f'),
    ]:
        print(f"  {lbl:<35} | {rv:9{sp}} | {v5:9{sp}} | {v6:9{sp}} | {v6 - rv:+9{sp}}")

    print("\n[2.2] Held-Out 2-Fold Folio-Level Discriminator (Reporting BOTH AUC and |AUC - 0.50|)")
    for mdl_lbl, s0, s1 in [('C5 (coupled, untempered)', c5_samp['fold0'], c5_samp['fold1']),
                            ('C6 (tempered + rep_brake)', c6_samp['fold0'], c6_samp['fold1'])]:
        print(f"\n  --- Target: {mdl_lbl} ---")
        for mode in ['word', 'word_bigram', 'char3']:
            acc, auc, top_r, top_s = folio_nb_discriminator(fold0, fold1, s0, s1, mode=mode)
            sep = abs(auc - 0.5)
            print(f"  Feature={mode:<11} | 2-Fold Acc={acc:5.1f}% | ROC-AUC={auc:.4f} | |AUC-0.5|={sep:.4f}")
            print(f"    More REAL-like: {', '.join(f'{k}({v:+.2f})' for k, v in top_r[:6])}")
            print(f"    More SYN-like : {', '.join(f'{k}({v:+.2f})' for k, v in top_s[:6])}")

    print("\n[2.3] Visual Side-by-Side Sample (First 5 Lines of Held-Out Folio f75r — Lang B)")
    r_75 = [ln['words'] for ln in all_lines if ln['folio'] == 'f75r'][:5]
    c_75 = [ln['words'] for ln in c6_full if ln['folio'] == 'f75r'][:5]
    for i in range(min(len(r_75), len(c_75))):
        print(f"  REAL L{i+1}: {' '.join(r_75[i])}")
        print(f"  C6   L{i+1}: {' '.join(c_75[i])}")

    print("\n========================================================================================")
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("========================================================================================")


if __name__ == '__main__':
    main()
