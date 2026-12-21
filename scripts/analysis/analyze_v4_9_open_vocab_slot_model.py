#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) v4.9 Open-Vocabulary Smoothed Slot-Drift Verification Script.
Single reproducible script (SEED=42) testing whether fixing C2's two explicit v4.8 residuals:
  1. CoreMI_E overshoot (+0.065 vs Real +0.0314) via smoothed core transitions (core_mix)
  2. HeapsB / Types under-prediction (0.668 / 3,711 vs Real 0.763 / 4,764) via TRAIN-only
     character-bigram open-vocabulary core generation (p_new_core)
brings the compositional slot-drift mechanism within Real Voynich's own fold-to-fold natural floor
on the exact leak-free 6-leaf block 2-fold CV benchmark (Fold0 <-> Fold1).

Includes:
  PART I  : Ablation Ladder on 6-Leaf Block 2-Fold CV (2c, Markov, B2, Naibbe, Timm, C1, C2,
            C3a [Smoothed Core Only], C3b [Smoothed Core + Open-Vocab Core Innovation])
            with strict TRAIN-only internal validation tuning, symmetric n_shuf=60,
            and 4-method distance robustness checks (D_SD, D_MAD, D_NoTimm, MeanRank).
  PART II : Direct Distance-Decay Curve Comparison (d=1, 2, 3, 5, 10, 20, 50)
            Real Voynich vs C3b vs B2 vs Timm-Schinner Official (100 shuffles).
  PART III: Separate Currier Language A & Language B Out-of-Sample Check for C3b.

Read-only on ZL3b-n.txt. All numbers in the v4.9 report must match this script's log 1-to-1.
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
from concurrent.futures import ThreadPoolExecutor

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
    build_slot_grammar_params,
    gen_slot_drift_model,
    tune_c_on_train_only,
)


# =============================================================================
# OPEN-VOCABULARY SMOOTHED SLOT-GRAMMAR PARAMETERS & GENERATOR (C3a / C3b)
# =============================================================================
def build_c3_params(train_lines):
    """
    Extends build_slot_grammar_params strictly on TRAIN (ZERO TEST access):
      - 2nd-order character Markov model trained ONLY on unique TRAIN cores (for open-vocab cores)
      - Line-initial slot distributions for P2_Start (to avoid memorizing fixed start words)
      - Precomputed normalized global core distribution for fast core_mix interpolation.
    """
    sg = build_slot_grammar_params(train_lines)

    # 2nd-order char Markov over unique TRAIN cores (for generating Voynich-legal novel cores)
    unique_cores = [c for c in sg['core_global'].keys() if len(c) >= 1]
    c_trans2 = defaultdict(Counter)
    c_trans1 = defaultdict(Counter)
    for core in unique_cores:
        seq = ['^', '^'] + list(core) + ['$']
        for i in range(2, len(seq)):
            c_trans2[(seq[i - 2], seq[i - 1])][seq[i]] += 1
            c_trans1[seq[i - 1]][seq[i]] += 1

    def to_dist_dict(nested):
        out = {}
        for k, cnt in nested.items():
            ks = list(cnt.keys())
            ps = np.array([cnt[x] for x in ks], dtype=np.float64)
            ps /= ps.sum()
            out[k] = (ks, ps)
        return out

    # Line-initial P2_Start slot distributions
    st_p, st_c, st_s = Counter(), Counter(), Counter()
    prev_p = None
    for ln in train_lines:
        ws = ln['words']
        if not ws:
            continue
        is_p1 = (ln['para_id'] != prev_p)
        prev_p = ln['para_id']
        if not is_p1:
            p, c, s = decompose_pcs(ws[0])
            st_p[p] += 1
            st_c[c] += 1
            st_s[s] += 1

    # Normalize core_global and core_by_prev for fast probability interpolation
    cg_tot = float(sum(sg['core_global'].values()))
    core_global_p = {k: v / cg_tot for k, v in sg['core_global'].items()}
    core_by_prev_p = {}
    for pc, cnt in sg['core_by_prev'].items():
        tot = float(sum(cnt.values()))
        if tot > 0:
            core_by_prev_p[pc] = {k: v / tot for k, v in cnt.items()}

    sg['core_char2'] = to_dist_dict(c_trans2)
    sg['core_char1'] = to_dist_dict(c_trans1)
    sg['start_p'] = dict(st_p)
    sg['start_c'] = dict(st_c)
    sg['start_s'] = dict(st_s)
    sg['core_global_p'] = core_global_p
    sg['core_by_prev_p'] = core_by_prev_p
    sg['core_keys'] = list(core_global_p.keys())
    sg['core_global_arr'] = np.array([core_global_p[k] for k in sg['core_keys']], dtype=np.float64)
    sg['core_idx'] = {k: i for i, k in enumerate(sg['core_keys'])}
    return sg


def sample_novel_core(sg, rng):
    """Sample a Voynich-legal novel core from TRAIN's 2nd-order character Markov over unique cores."""
    t2 = sg['core_char2']
    t1 = sg['core_char1']
    for _ in range(8):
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
            return ''.join(chars)
    return 'che'


def gen_c3_model(sg, template_lines, seed: int, hp: dict):
    """
    C3a (p_new_core=0.0): Smoothed Core-Transition Slot-Drift + FolioPool.
    C3b (p_new_core>0.0): Same + Open-Vocabulary Core Innovation (TRAIN char-Markov cores
                          composed with folio/local prefix & suffix preferences).
    ZERO access to TEST words.
    """
    rng = np.random.default_rng(seed)
    p1_ks, p1_ps = sg['p1_starts']
    p2_ks, p2_ps = sg['p2_starts']
    pref_by_y = sg['pref_by_y']
    pref_end_by_y = sg['pref_end_by_y']
    core_by_prev_p = sg['core_by_prev_p']
    core_keys = sg['core_keys']
    core_global_arr = sg['core_global_arr']
    core_idx = sg['core_idx']
    suf_by_core_mid = sg['suf_by_core_mid']
    suf_by_core_end = sg['suf_by_core_end']
    suf_mid_global = sg['suf_mid_global']
    suf_end_global = sg['suf_end_global']
    top_cores = sg['top_cores']
    top_prefs = sg['top_prefs']
    top_sufs_mid = sg['top_sufs_mid']

    slot_drift_alpha = hp['slot_drift_alpha']
    fol_slot_alpha = hp['fol_slot_alpha']
    decay = hp['decay']
    p_lex_reuse = hp['p_lex_reuse']
    core_mix = hp['core_mix']          # weight on P(core_t | core_{t-1}) vs P_global(core_t)
    p_new_core = hp['p_new_core']      # probability of composing a novel open-vocab core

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

    def sample_core_smoothed(c_prev, fol_c_idx, loc_c):
        # Interpolated core distribution: (1 - core_mix) * P_global + core_mix * P_trans(. | c_prev)
        probs = (1.0 - core_mix) * core_global_arr
        tr = core_by_prev_p.get(c_prev)
        if tr:
            probs = probs.copy()
            for ck, cp in tr.items():
                idx = core_idx.get(ck)
                if idx is not None:
                    probs[idx] += core_mix * cp
        else:
            probs = core_global_arr.copy()
        if fol_slot_alpha > 0.0 and len(fol_c_idx) > 0:
            probs[fol_c_idx] *= (1.0 + fol_slot_alpha)
        if slot_drift_alpha > 0.0 and loc_c:
            for ck, lv in loc_c.items():
                idx = core_idx.get(ck)
                if idx is not None:
                    probs[idx] *= (1.0 + slot_drift_alpha * lv)
        probs /= probs.sum()
        return core_keys[int(rng.choice(len(core_keys), p=probs))]

    out = []
    cur_fol = None
    cur_para = None
    fol_p_boost, fol_s_boost = {}, {}
    fol_c_idx = np.array([], dtype=np.int32)
    fol_lex_pool = []
    fol_novel_cores = []
    loc_p, loc_c, loc_s = {}, {}, {}

    for ln in template_lines:
        fol = ln['folio']
        pid = ln['para_id']
        L = len(ln['words'])

        if fol != cur_fol:
            cur_fol = fol
            fav_c = rng.choice(top_cores, size=min(12, len(top_cores)), replace=False)
            fav_p = rng.choice(top_prefs, size=min(8, len(top_prefs)), replace=False)
            fav_s = rng.choice(top_sufs_mid, size=min(8, len(top_sufs_mid)), replace=False)
            fol_c_idx = np.array([core_idx[k] for k in fav_c if k in core_idx], dtype=np.int32)
            fol_p_boost = {k: 1.0 + fol_slot_alpha for k in fav_p}
            fol_s_boost = {k: 1.0 + fol_slot_alpha for k in fav_s}
            loc_p, loc_c, loc_s = {}, {}, {}
            fol_novel_cores = [sample_novel_core(sg, rng) for _ in range(15)] if p_new_core > 0.0 else []
            fol_lex_pool = []
            if p_lex_reuse > 0.0:
                for _ in range(35):
                    p0 = sample_weighted(sg['pref_global'], fol_p_boost, {}, fol_slot_alpha, 0.0)
                    if fol_novel_cores and rng.random() < 0.35:
                        c0 = fol_novel_cores[int(rng.integers(0, len(fol_novel_cores)))]
                    else:
                        c0 = sample_core_smoothed(None, fol_c_idx, {})
                    sb = suf_by_core_mid.get(c0) or suf_mid_global
                    s0 = sample_weighted(sb, fol_s_boost, {}, fol_slot_alpha, 0.0)
                    w0 = p0 + c0 + s0
                    if len(w0) >= 2:
                        fol_lex_pool.append(w0)

        is_p1 = False
        if pid != cur_para:
            cur_para = pid
            is_p1 = True
            loc_p = {k: v * 0.35 for k, v in loc_p.items() if v > 0.05}
            loc_c = {k: v * 0.35 for k, v in loc_c.items() if v > 0.05}
            loc_s = {k: v * 0.35 for k, v in loc_s.items() if v > 0.05}

        # Line-initial word (resets inter-word transitions; slight compositional smoothing on P2_Start)
        if is_p1:
            w0 = p1_ks[int(rng.choice(len(p1_ks), p=p1_ps))]
        elif p_new_core > 0.0 and rng.random() < 0.25:
            ps0 = sample_weighted(sg['start_p'], fol_p_boost, loc_p, 0.5 * fol_slot_alpha, 0.5 * slot_drift_alpha)
            cs0 = sample_novel_core(sg, rng) if rng.random() < p_new_core else sample_weighted(sg['start_c'], {}, loc_c, 0.0, 0.5 * slot_drift_alpha)
            ss0 = sample_weighted(sg['start_s'], fol_s_boost, loc_s, 0.5 * fol_slot_alpha, 0.5 * slot_drift_alpha)
            w0 = ps0 + cs0 + ss0
            if len(w0) < 2:
                w0 = p2_ks[int(rng.choice(len(p2_ks), p=p2_ps))]
        else:
            w0 = p2_ks[int(rng.choice(len(p2_ks), p=p2_ps))]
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
                p_base = pref_end_by_y[prev_y] if is_end else pref_by_y[prev_y]
                p_cur = sample_weighted(p_base, fol_p_boost, loc_p, fol_slot_alpha, slot_drift_alpha)

                if p_new_core > 0.0 and rng.random() < p_new_core:
                    # Half brand-new hapax core, half drawn from folio's novel-core pool
                    if fol_novel_cores and rng.random() < 0.30:
                        c_cur = fol_novel_cores[int(rng.integers(0, len(fol_novel_cores)))]
                    else:
                        c_cur = sample_novel_core(sg, rng)
                else:
                    c_cur = sample_core_smoothed(c_prev, fol_c_idx, loc_c)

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


def tune_c3_on_train_only(train_lines, base_c2_hp: dict, seed: int):
    """Strictly TRAIN-only internal validation split to select core_mix (C3a) and p_new_core (C3b)."""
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

    sg_fit = build_c3_params(fit_lines)
    val_ref = evaluate_corpus_v47(val_lines, n_shuf=25, seed=seed, has_eva=True)
    val_scales = {
        'h2_char': 0.35, 'heaps_beta': 0.06, 'line_init_tvd': 0.15, 'tf2_folio_z': 5.0,
        'wrap_core_mi_exc': 0.03, 'nonid_wf_d3_exc': 0.005, 'nonid_wf_d10_exc': 0.005,
        'y_to_qo_logOR': 0.6, 'core_mi_int_exc': 0.03, 'chsh_logR': 0.25, 'wrap_y2qo_logOR': 0.15,
    }

    def score_hp(hp):
        c1 = gen_c3_model(sg_fit, val_lines, seed=seed + 101, hp=hp)
        r1 = evaluate_corpus_v47(c1, n_shuf=20, seed=seed + 1, has_eva=True)
        sq = sum(((r1[k] - val_ref[k]) / val_scales[k]) ** 2 for k in VOY_V47)
        return math.sqrt(sq / len(VOY_V47))

    # C3a: tune core_mix (with p_new_core=0.0)
    best_3a, best_3a_s = None, 1e9
    for cm in [0.30, 0.50, 0.70]:
        hp = dict(base_c2_hp)
        hp['core_mix'] = cm
        hp['p_new_core'] = 0.0
        s = score_hp(hp)
        if s < best_3a_s:
            best_3a_s, best_3a = s, hp

    # C3b: tune p_new_core on top of best C3a
    best_3b, best_3b_s = None, 1e9
    for pnc in [0.06, 0.12, 0.18]:
        hp = dict(best_3a)
        hp['p_new_core'] = pnc
        s = score_hp(hp)
        if s < best_3b_s:
            best_3b_s, best_3b = s, hp

    return best_3a, best_3a_s, best_3b, best_3b_s


def main():
    parser = argparse.ArgumentParser(description='Voynich v4.9 Open-Vocab Smoothed Slot-Drift Verification')
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-seeds', type=int, default=8, help='Seeds per fold (x2 folds)')
    args = parser.parse_args()

    t0 = time.time()
    print("========================================================================================")
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) v4.9 OPEN-VOCAB SMOOTHED SLOT-DRIFT VERIFICATION LOG")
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

    model_specs = [
        ('2c. Verse-1to1 Codebook (Dante)', True),
        ('3. Line-Reset Markov (Base)', True),
        ('5. B2 Word-Markov+Drift (tuned)', True),
        ('6. Naibbe v2 Official (Dante)', True),
        ('7. Timm-Schinner Official (JAR)', True),
        ('8. C1 Pure Slot-Drift (tuned)', True),
        ('9. C2 Slot-Drift+FolioPool (tuned)', True),
        ('10. C3a Smoothed Core-Mix (tuned)', True),
        ('11. C3b C3a + OpenVocab Core (tuned)', True),
    ]
    all_runs = {name: [] for name, _ in model_specs}
    real_folds = []
    saved_c3b_fold0 = None
    saved_c3b_fold1 = None
    saved_b2_fold0 = None
    saved_timm_fold0 = None

    print("\n========================================================================================")
    print("PART I: 6-LEAF BLOCK 2-FOLD CV ABLATION (C1 -> C2 -> C3a -> C3b vs ALL BASELINES)")
    print("========================================================================================", flush=True)

    for fold_lbl, tr_lines, te_lines, f_seed in [('Fold0->Fold1', fold0, fold1, args.seed), ('Fold1->Fold0', fold1, fold0, args.seed + 1000)]:
        n_te = sum(len(ln['words']) for ln in te_lines)
        ext_params = build_train_extended_params(tr_lines)
        sg_params = build_c3_params(tr_lines)
        _, _, hp_b2, s_b2 = tune_b_on_train_only(tr_lines, seed=f_seed)
        hp_c1, s_c1, hp_c2, s_c2 = tune_c_on_train_only(tr_lines, seed=f_seed)
        hp_c3a, s_3a, hp_c3b, s_3b = tune_c3_on_train_only(tr_lines, base_c2_hp=hp_c2, seed=f_seed)

        print(f"\n  [{fold_lbl}] TRAIN-only validation selection:", flush=True)
        print(f"    B2  (val={s_b2:.3f}): {hp_b2}", flush=True)
        print(f"    C1  (val={s_c1:.3f}): {hp_c1}", flush=True)
        print(f"    C2  (val={s_c2:.3f}): {hp_c2}", flush=True)
        print(f"    C3a (val={s_3a:.3f}): {hp_c3a}", flush=True)
        print(f"    C3b (val={s_3b:.3f}): {hp_c3b}", flush=True)

        res_te = evaluate_corpus_v47(te_lines, n_shuf=sym_shuf, seed=f_seed, has_eva=True)
        real_folds.append((fold_lbl, res_te))

        c_a3 = [gen_verse_1to1_cipher(dante_verse_lines, ext_params, n_te, seed=f_seed + s) for s in range(args.n_seeds)]
        c_mk = [gen_markov_1st(ext_params['base'], te_lines, seed=f_seed + s) for s in range(args.n_seeds)]
        c_b2 = [gen_composite_b_tuned(ext_params, te_lines, seed=f_seed + s, hp=hp_b2) for s in range(args.n_seeds)]
        c_nb = [gen_naibbe_dante(naibbe_mod, dante_cleaned_chunks, te_lines, seed=f_seed + s) for s in range(args.n_seeds)]
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            timm_lists = list(ex.map(lambda _: run_single_timm_jar(jar_path, conf_tpl, 2000), range(args.n_seeds)))
        c_tm = [map_tokens_to_template(toks[:n_te], te_lines) for toks in timm_lists]
        c_c1 = [gen_slot_drift_model(sg_params, te_lines, seed=f_seed + s, hp=hp_c1) for s in range(args.n_seeds)]
        c_c2 = [gen_slot_drift_model(sg_params, te_lines, seed=f_seed + s, hp=hp_c2) for s in range(args.n_seeds)]
        c_3a = [gen_c3_model(sg_params, te_lines, seed=f_seed + s, hp=hp_c3a) for s in range(args.n_seeds)]
        c_3b = [gen_c3_model(sg_params, te_lines, seed=f_seed + s, hp=hp_c3b) for s in range(args.n_seeds)]

        if fold_lbl == 'Fold0->Fold1':
            saved_c3b_fold1 = c_3b[0]
            saved_b2_fold0 = c_b2[0]
            saved_timm_fold0 = c_tm[0]
        else:
            saved_c3b_fold0 = c_3b[0]

        batches = [
            ('2c. Verse-1to1 Codebook (Dante)', c_a3),
            ('3. Line-Reset Markov (Base)', c_mk),
            ('5. B2 Word-Markov+Drift (tuned)', c_b2),
            ('6. Naibbe v2 Official (Dante)', c_nb),
            ('7. Timm-Schinner Official (JAR)', c_tm),
            ('8. C1 Pure Slot-Drift (tuned)', c_c1),
            ('9. C2 Slot-Drift+FolioPool (tuned)', c_c2),
            ('10. C3a Smoothed Core-Mix (tuned)', c_3a),
            ('11. C3b C3a + OpenVocab Core (tuned)', c_3b),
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

    print(f"\n[1.1] 2-FOLD BLOCK-CV METRICS ({2*args.n_seeds} runs/model, symmetric n_shuf=60)")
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

    print(f"\n[1.2] WITHIN-LINE & WRAP VOYNICH-SCRIPT RULES")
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
        print(f"\n[1.3] COMPOSITE DISTANCES — {lbl}")
        print(f"  Real Fold0<->Fold1 Natural Floor: D_SD={real_self_dist(keys, s_sd):.3f} | D_MAD={real_self_dist(keys, s_mad):.3f} | D_NoTimm={real_self_dist(keys, s_nt):.3f}")
        print(f"  {'Model':<38} | {'D_SD (±95%CI)':>16} | {'D_MAD (±95%CI)':>16} | {'D_NoTimm':>10} | {'MeanRank':>8}")
        print("  " + "-" * 100)
        for name, runs, _ in entries[1:]:
            d1, c1 = calc_dist_runs(runs, keys, s_sd)
            d2, c2 = calc_dist_runs(runs, keys, s_mad)
            d3, _ = calc_dist_runs(runs, keys, s_nt)
            print(f"  {name:<38} | {d1:6.3f} ± {c1:5.3f}   | {d2:6.3f} ± {c2:5.3f}   | {d3:10.3f} | {rks[name]:8.2f}")

    # PART II: Distance-Decay Curve Comparison (Real vs C3b vs B2 vs Timm on Fold1)
    print("\n========================================================================================")
    print("PART II: FULL DISTANCE-DECAY CURVE (d=1, 2, 3, 5, 10, 20, 50) — REAL vs C3b vs B2 vs TIMM")
    print("========================================================================================", flush=True)
    dists = [1, 2, 3, 5, 10, 20, 50]
    wf_r = compute_nonid_within_group_decay(fold1, 'folio', dists, n_shuf=100, seed=args.seed)
    wf_3b = compute_nonid_within_group_decay(saved_c3b_fold1, 'folio', dists, n_shuf=100, seed=args.seed)
    wf_b2 = compute_nonid_within_group_decay(saved_b2_fold0, 'folio', dists, n_shuf=100, seed=args.seed)
    wf_tm = compute_nonid_within_group_decay(saved_timm_fold0, 'folio', dists, n_shuf=100, seed=args.seed)
    print(f"  {'d':>3} | {'Real WF (L1L)':>15} | {'C3b WF (L1L)':>15} | {'B2 WF (L1L)':>15} | {'Timm WF (L1L)':>15}")
    print("  " + "-" * 74)
    for d in dists:
        print(
            f"  {d:3d} | {wf_r[d]['exc_bg']:+.4f} ({wf_r[d]['l1_lift']:4.2f}x) | "
            f"{wf_3b[d]['exc_bg']:+.4f} ({wf_3b[d]['l1_lift']:4.2f}x) | "
            f"{wf_b2[d]['exc_bg']:+.4f} ({wf_b2[d]['l1_lift']:4.2f}x) | "
            f"{wf_tm[d]['exc_bg']:+.4f} ({wf_tm[d]['l1_lift']:4.2f}x)"
        )

    # PART III: Separate Currier Language A & Language B Out-of-Sample Check (Full 2-Fold Stitched C3b)
    print("\n========================================================================================")
    print("PART III: CURRIER LANGUAGE A vs LANGUAGE B OUT-OF-SAMPLE CHECK (STITCHED 2-FOLD C3b)")
    print("========================================================================================", flush=True)
    c3b_full = saved_c3b_fold0 + saved_c3b_fold1
    for lang in ['A', 'B']:
        r_sub = [ln for ln in all_lines if ln['lang'] == lang]
        c_sub = [ln for ln in c3b_full if ln['lang'] == lang]
        er = evaluate_corpus_v47(r_sub, n_shuf=60, seed=args.seed, has_eva=True)
        ec = evaluate_corpus_v47(c_sub, n_shuf=60, seed=args.seed, has_eva=True)
        print(f"  [Lang {lang}] Real: Types={er['types']} h2={er['h2_char']:.3f} Heaps={er['heaps_beta']:.3f} L_TVD={er['line_init_tvd']:.3f} TF2_Z={er['tf2_folio_z']:+.2f} WF_d3={er['nonid_wf_d3_exc']:+.4f} WF_d10={er['nonid_wf_d10_exc']:+.4f} L1L={er['lev1_wf_d1_lift']:.2f} y->qo={er['y_to_qo_logOR']:+.3f} CoreMI={er['core_mi_int_exc']:+.4f} ch/sh={er['chsh_ratio']:.3f}")
        print(f"  [Lang {lang}] C3b : Types={ec['types']} h2={ec['h2_char']:.3f} Heaps={ec['heaps_beta']:.3f} L_TVD={ec['line_init_tvd']:.3f} TF2_Z={ec['tf2_folio_z']:+.2f} WF_d3={ec['nonid_wf_d3_exc']:+.4f} WF_d10={ec['nonid_wf_d10_exc']:+.4f} L1L={ec['lev1_wf_d1_lift']:.2f} y->qo={ec['y_to_qo_logOR']:+.3f} CoreMI={ec['core_mi_int_exc']:+.4f} ch/sh={ec['chsh_ratio']:.3f}")

    print("\n========================================================================================")
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("========================================================================================")


if __name__ == '__main__':
    main()
