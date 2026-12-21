#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Phase v8.1 Analysis Script:
Differential Residual Anatomy & Minimal Compound-Template Assembly (`C12v2-Tmpl`)
=================================================================================

Central Scientific Question (from Phase v8.0 residual wall):
  Phase v8.0 showed that compact 65-part assembly `C12-Chain(K=200, B=65)` (265 primitives,
  zero `char4`) matches `Memo-Top800 (+char4)` at 1/3 the memory (`combined = 64.1%`),
  yet leaves an `~8-11pp` residual gap in `char3` (`68.4%` vs `57.4%`) and `word_bigram`
  (`56.3%` vs `47.3%`) relative to full-lexicon `C11c-TrainRho` (`combined = 56.4%`).
  1. What is the EXACT empirical identity of this `char3` / `word_bigram` residual once
     shared quire-disjoint section effects are controlled?
  2. Without memorizing a single additional whole word (keeping `K` fixed at `50` or `200`),
     can minimal structural additions — rare part completion (`+10` parts: `B=65 -> 75`),
     productive compound core templates (`T=40..80` multi-atom stems), soft morphotactic
     boundary/echo guards, and part-level word-to-word transitions — close the gap toward
     full-lexicon coin-flip while preserving all physical/codicological signatures?

Strict Compliance with AGENTS.md & Peer-Review Standards:
  1. Read-only on `ZL3b-n.txt` (SHA-256 verified before and after execution).
  2. Zero hardcoded wave persistence: `(rho_sheet, rho_inter)` estimated strictly from `TRAIN`
     quires inside every fold (`aud73.estimate_disattenuated_bifolio_rhos_from_train`).
  3. Zero `char4` character-ngram fallback in `C12v2-Tmpl`.
  4. Active poison-canary zero-leakage verification (`100.000%` bit-identical token output
     when held-out test words/cores are overwritten with `"zzzzz"`).
  5. Multi-seed Quire-Disjoint `GroupKFold(5)` evaluation (`3` independent seeds from `SEED=42`).
  6. Simultaneous physical/structural audit (`Types`, `Hapax%`, `Heaps beta`, `k=1 Lev==1`
     `<%>` reset, `<->` drawing-edge collision mechanics, Strict 7-Frame non-center 4-page
     bifolio cohesion `Within-Quire Z` & `p`).

5-Part Verification Suite:
  [PART 0] Corpus Provenance, SHA-256 Check & Active Poison-Canary Zero-Leakage Proof
  [PART 1] Differential Residual Anatomy (`C11c-TrainRho` vs `C12-Chain(K=200, B=65)`, Seed 0)
           & Compound Core Template Out-of-Quire Coverage
  [PART 2] Stepwise Ablation of Minimal Extensions at Fixed `K=200` (Zero Extra Words, Seed 0)
  [PART 3] 3-Seed Quire-Disjoint `GKF(5)` Pareto Frontier (`C11c` vs `C12-Chain` vs `C12v2-Tmpl`)
  [PART 4] Simultaneous Structural/Physical Fidelity & Before/After Residual Closure Audit

Single reproducible script -> `logs/run_v8_1_residual_templates.log`
"""

from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.stats import binomtest
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from analyze_core_mi_anatomy import get_core
from analyze_v5_6_leakfree_c8_and_audit import (
    eval_logreg_from_splits,
    extract_folio_features,
    group_lines_by_folio,
)
import analyze_v6_3_route_b_closure as v63
import analyze_v7_0_residual_cluster_and_topic_gate as v70
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import audit_v7_3_carbon_review as aud73
from benchmark_route_b_v2 import compute_heaps_beta
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"

# Identical 3-seed schedule to Phases v7.3r and v8.0
THREE_SEEDS = v80.THREE_SEEDS

BUDGETS_V81 = {
    65: (7, 25, 33),
    75: (7, 32, 36),  # +7 rare core atoms (c, cfh, ii, m, oa, x, b) +3 suffix slots
}


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _char3_list(w: str) -> list[str]:
    sw = f"^{w}$"
    return [sw[i : i + 3] for i in range(len(sw) - 2)]


def _fine_prev_end(prev_w: str | None) -> str:
    if not prev_w:
        return "none"
    for suf in ("eedy", "edy", "eey", "aiin", "ain", "dy", "ey", "ol", "or", "al", "ar", "in", "y", "s", "r", "m"):
        if prev_w.endswith(suf):
            return suf
    return "oth"


def _has_glaring_collision(stem: str, s: str) -> bool:
    """Reject only glaring vowel-doubling morphotactic boundary collisions (e.g., a+aiin -> aaiin)."""
    if stem and s:
        if stem.endswith("a") and s.startswith("a"):
            return True
        if stem.endswith("i") and s.startswith("i"):
            return True
    return False


# =============================================================================
# `C12v2-Tmpl` COMPACT TEMPLATE-ENHANCED PART-ASSEMBLY MODEL (ZERO `char4`)
# =============================================================================
_C12V2_SG_CACHE: dict = {}


def build_c12v2_params(
    train_lines: list[dict],
    k_lex: int,
    b_parts: int,
    n_templates: int = 0,
    junc_mode: str = "none",  # "none", "soft_boundary", "hard_c3"
    use_part_bi: bool = False,
) -> dict:
    """
    Strictly TRAIN-only parameter builder for `C12v2-Tmpl`:
      - Memorizes at most `k_lex` staple words (unchanged from v8.0).
      - Keeps `b_parts` basic morphological slots (`7P + 32M + 36S` at `B=75`).
      - Optionally registers Top-`n_templates` productive compound core templates (multi-atom
        stems of length >= 2 composed strictly of allowed `M` atoms, e.g., `ch-k`, `p-ch`, `k-ch`)
        and conditions suffix selection directly on `(slot, P, CoreTemplate)`.
      - Optionally applies soft boundary collision prevention + echo `valid_c3` guard (`soft_boundary`)
        and part-level word-to-word transitions (`use_part_bi`) without memorizing extra words.
      - Uses ZERO `char4` character-ngram fallback and ZERO held-out test information.
    """
    if train_lines:
        ckey = (
            k_lex,
            b_parts,
            n_templates,
            junc_mode,
            use_part_bi,
            len(train_lines),
            tuple((ln["folio"], ln["locus_id"], ln["words"][0] if ln["words"] else "") for ln in train_lines),
        )
        cached = _C12V2_SG_CACHE.get(ckey)
        if cached is not None:
            return cached
    else:
        ckey = None

    nP, nM, nS = BUDGETS_V81[b_parts]
    all_words = [w for ln in train_lines for w in ln["words"]]
    wc_all = Counter(all_words)

    lex_set = {w for w, _ in wc_all.most_common(k_lex)} if k_lex > 0 else set()

    valid_c3 = set()
    if junc_mode in ("soft_boundary", "hard_c3"):
        for w in wc_all:
            for g in _char3_list(w):
                valid_c3.add(g)

    p_cnt, m_cnt, s_cnt = Counter(), Counter(), Counter()
    comp_core_cnt = Counter()
    for w, cnt in wc_all.items():
        p, ms, s = v80.decompose_chain(w)
        p_cnt[p] += cnt
        for a in ms:
            m_cnt[a] += cnt
        s_cnt[s] += cnt
        if len(ms) >= 2:
            comp_core_cnt[ms] += cnt

    allow_P = {k for k, _ in p_cnt.most_common(nP)} | {""}
    allow_M = {k for k, _ in m_cnt.most_common(nM)}
    allow_S = {k for k, _ in s_cnt.most_common(nS)} | {""}

    allow_T = set()
    if n_templates > 0:
        for ms, _ in comp_core_cnt.most_common():
            if all(a in allow_M for a in ms):
                allow_T.add(ms)
                if len(allow_T) >= n_templates:
                    break

    slot_lex_cnt = defaultdict(Counter)
    slot_tot_cnt = Counter()
    slot_pe_p_cnt = defaultdict(Counter)
    slot_p_cnt = defaultdict(Counter)

    tmpl_slot_p_cnt = defaultdict(Counter)
    tmpl_p_cnt = defaultdict(Counter)
    s_tmpl_sp_cnt = defaultdict(Counter)
    s_tmpl_p_cnt = defaultdict(Counter)

    m3_slot_cnt = defaultdict(Counter)
    m3_cnt = defaultdict(Counter)
    m2_cnt = defaultdict(Counter)
    m1_cnt = defaultdict(Counter)

    s_spml_cnt = defaultdict(Counter)
    s_spm_cnt = defaultdict(Counter)
    s_pml_cnt = defaultdict(Counter)
    s_pm_cnt = defaultdict(Counter)
    s_sm_cnt = defaultdict(Counter)
    s_sp_cnt = defaultdict(Counter)
    s_slot_cnt = defaultdict(Counter)

    m1_trans = defaultdict(Counter)
    m1_marg = Counter()

    pe_next_p = defaultdict(Counter)
    p_marg_bi = Counter()
    pe_next_s = defaultdict(Counter)
    s_marg_bi = Counter()
    pe_next_m0 = defaultdict(Counter)

    bi_cnt = defaultdict(lambda: defaultdict(Counter))
    bi_prev_tot = defaultdict(Counter)

    n_l = len(train_lines)
    is_para_last = [i == n_l - 1 or train_lines[i + 1]["para_id"] != train_lines[i]["para_id"] for i in range(n_l)]

    for idx_l, ln in enumerate(train_lines):
        ws = ln["words"]
        L = len(ws)
        if not L:
            continue
        aft_s = ln.get("after_fig_idx", set())
        bef_s = ln.get("before_fig_idx", set())
        is_p1 = ln.get("is_para_start", False)
        last_line = is_para_last[idx_l]

        prev_m0 = None
        for j, w in enumerate(ws):
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_s:
                slot = "after_fig"
            elif j in bef_s:
                slot = "before_fig"
            elif j == L - 1:
                slot = "pend_last" if last_line else ("reg_end_y" if ws[j - 1].endswith("y") else "reg_end_ny")
            else:
                slot = "mid_y" if ws[j - 1].endswith("y") else "mid_ny"

            prev_w = ws[j - 1] if (j > 0 and j not in aft_s) else None
            pe_cat = _fine_prev_end(prev_w) if use_part_bi else v80._prev_end_cat(prev_w)
            slot_tot_cnt[slot] += 1

            if w in lex_set:
                slot_lex_cnt[slot][w] += 1
                if j > 0 and j not in aft_s and ws[j - 1] in lex_set:
                    bpos = "after_start" if j == 1 else ("end" if j == L - 1 else "mid")
                    bi_cnt[bpos][ws[j - 1]][w] += 1
            if j > 0 and j not in aft_s and ws[j - 1] in lex_set:
                bpos = "after_start" if j == 1 else ("end" if j == L - 1 else "mid")
                bi_prev_tot[bpos][ws[j - 1]] += 1

            p, ms, s = v80.decompose_chain(w)
            m0 = ms[0] if ms else ""

            if use_part_bi and prev_w is not None:
                pe_next_p[pe_cat][p] += 1
                p_marg_bi[p] += 1
                pe_next_s[pe_cat][s] += 1
                s_marg_bi[s] += 1
                if m0 in allow_M:
                    pe_next_m0[pe_cat][m0] += 1

            if p in allow_P and s in allow_S and all(a in allow_M for a in ms):
                if k_lex == 0 or w not in lex_set:
                    slot_pe_p_cnt[(slot, pe_cat)][p] += 1
                    slot_p_cnt[slot][p] += 1

                    if n_templates > 0 and ms in allow_T:
                        tmpl_slot_p_cnt[(slot, p)][ms] += 1
                        tmpl_p_cnt[p][ms] += 1
                        s_tmpl_sp_cnt[(slot, p, ms)][s] += 1
                        s_tmpl_p_cnt[(p, ms)][s] += 1
                    else:
                        if n_templates > 0:
                            tmpl_slot_p_cnt[(slot, p)][None] += 1
                            tmpl_p_cnt[p][None] += 1
                        seq = list(ms) + ["<E>"]
                        prev2, prev1 = "^0", "^"
                        for idx_a, a in enumerate(seq):
                            if idx_a == 0:
                                m3_slot_cnt[(slot, p)][a] += 1
                            if slot == "before_fig" and idx_a == 1:
                                m3_slot_cnt[("before_fig_2", prev1)][a] += 1
                            m3_cnt[(p, prev2, prev1)][a] += 1
                            m2_cnt[(prev2, prev1)][a] += 1
                            m1_cnt[prev1][a] += 1
                            prev2, prev1 = prev1, a
                        last2 = ms[-2] if len(ms) >= 2 else "^"
                        last1 = ms[-1] if len(ms) >= 1 else "^"
                        s_spml_cnt[(slot, p, last2, last1)][s] += 1
                        s_spm_cnt[(slot, p, last1)][s] += 1
                        s_pml_cnt[(p, last2, last1)][s] += 1
                        s_pm_cnt[(p, last1)][s] += 1
                        s_sm_cnt[(slot, last1)][s] += 1
                        s_sp_cnt[(slot, p)][s] += 1
                        s_slot_cnt[slot][s] += 1

            if m0 in allow_M:
                m1_marg[m0] += 1
                if j > 0 and j not in aft_s and prev_m0 in allow_M:
                    m1_trans[prev_m0][m0] += 1
                prev_m0 = m0
            else:
                prev_m0 = None

    lex_tables = {}
    p_use_lex = {}
    for slot, tot in slot_tot_cnt.items():
        lc = slot_lex_cnt[slot]
        l_tot = sum(lc.values())
        p_use_lex[slot] = l_tot / tot if tot > 0 else 0.0
        if l_tot > 0:
            ws_l = sorted(lc.keys())
            ps_l = np.array([lc[w] / l_tot for w in ws_l], dtype=np.float64)
            decomps = [v80.decompose_chain(w) for w in ws_l]
            lex_tables[slot] = {
                "words": ws_l,
                "probs": ps_l,
                "m0s": [d[1][0] if d[1] else "" for d in decomps],
                "p_parts": [d[0] for d in decomps],
                "s_parts": [d[2] for d in decomps],
                "pf_tags": [v72._pref_tag(w) for w in ws_l],
                "sf_tags": [v72._suf_tag(w) for w in ws_l],
                "bn_tags": [v72._bench_tag(w) for w in ws_l],
            }

    fast_bi = {}
    if k_lex > 0:
        for bpos, pmap in bi_cnt.items():
            nb = {}
            for pw, nxt_c in pmap.items():
                tot_prev = bi_prev_tot[bpos][pw]
                min_tp = 5 if use_part_bi else 8
                min_c = 2 if use_part_bi else 3
                if tot_prev < min_tp:
                    continue
                kept = [(w2, c) for w2, c in nxt_c.items() if c >= min_c and (not use_part_bi or w2 != pw)]
                if not kept:
                    continue
                s_c = sum(c for _, c in kept)
                pt = min(0.45, 0.65 * (s_c / tot_prev)) if use_part_bi else min(0.38, 0.58 * (s_c / tot_prev))
                ks = [w2 for w2, _ in kept]
                cs = tuple(np.cumsum([c / s_c for _, c in kept]).tolist())
                nb[pw] = (pt, ks, cs)
            fast_bi[bpos] = nb

    def _build_ratio_map(trans_cnt, marg_cnt, n_cats, min_tot=10, cap=3.0):
        mtot = float(sum(marg_cnt.values())) or 1.0
        out_r = {}
        for k1, nxt_c in trans_cnt.items():
            tp = float(sum(nxt_c.values()))
            if tp < min_tot:
                continue
            rm = {}
            for k2, cnt in nxt_c.items():
                p_cond = (cnt + 0.5) / (tp + 0.5 * n_cats)
                p_base = marg_cnt[k2] / mtot
                if p_base > 0:
                    rm[k2] = min(cap, max(1.0 / cap, p_cond / p_base))
            out_r[k1] = rm
        return out_r

    m1_trans_ratio = _build_ratio_map(m1_trans, m1_marg, max(1, len(allow_M)), min_tot=10, cap=3.5)
    pe_p_ratio = _build_ratio_map(pe_next_p, p_marg_bi, max(1, len(allow_P)), min_tot=12, cap=2.5) if use_part_bi else {}
    pe_s_ratio = _build_ratio_map(pe_next_s, s_marg_bi, max(1, len(allow_S)), min_tot=12, cap=2.5) if use_part_bi else {}
    pe_m0_ratio = _build_ratio_map(pe_next_m0, m1_marg, max(1, len(allow_M)), min_tot=12, cap=2.5) if use_part_bi else {}

    res = {
        "k_lex": k_lex,
        "b_parts": b_parts,
        "n_templates": n_templates,
        "junc_mode": junc_mode,
        "use_part_bi": use_part_bi,
        "lex_set": lex_set,
        "valid_c3": valid_c3,
        "allow_P": allow_P,
        "allow_M": allow_M,
        "allow_S": allow_S,
        "allow_S_sorted": tuple(sorted(allow_S)),
        "allow_T": allow_T,
        "lex_tables": lex_tables,
        "p_use_lex": p_use_lex,
        "fast_bi": fast_bi,
        "m1_trans_ratio": m1_trans_ratio,
        "pe_p_ratio": pe_p_ratio,
        "pe_s_ratio": pe_s_ratio,
        "pe_m0_ratio": pe_m0_ratio,
        "d_tmpl_sp": {k: v80._norm_counter(v) for k, v in tmpl_slot_p_cnt.items() if sum(v.values()) >= 4},
        "d_tmpl_p": {k: v80._norm_counter(v) for k, v in tmpl_p_cnt.items() if sum(v.values()) >= 3},
        "d_s_tmpl_sp": {k: v80._norm_counter(v) for k, v in s_tmpl_sp_cnt.items() if sum(v.values()) >= 3},
        "d_s_tmpl_p": {k: v80._norm_counter(v) for k, v in s_tmpl_p_cnt.items() if sum(v.values()) >= 2},
        "d_slot_pe_p": {k: v80._norm_counter(v) for k, v in slot_pe_p_cnt.items() if sum(v.values()) >= 12},
        "d_slot_p": {k: v80._norm_counter(v) for k, v in slot_p_cnt.items()},
        "d_m3_slot": {k: v80._norm_counter(v) for k, v in m3_slot_cnt.items() if sum(v.values()) >= 4},
        "d_m3": {k: v80._norm_counter(v) for k, v in m3_cnt.items() if sum(v.values()) >= 3},
        "d_m2": {k: v80._norm_counter(v) for k, v in m2_cnt.items() if sum(v.values()) >= 2},
        "d_m1": {k: v80._norm_counter(v) for k, v in m1_cnt.items()},
        "d_s_spml": {k: v80._norm_counter(v) for k, v in s_spml_cnt.items() if sum(v.values()) >= 4},
        "d_s_spm": {k: v80._norm_counter(v) for k, v in s_spm_cnt.items() if sum(v.values()) >= 4},
        "d_s_pml": {k: v80._norm_counter(v) for k, v in s_pml_cnt.items() if sum(v.values()) >= 3},
        "d_s_pm": {k: v80._norm_counter(v) for k, v in s_pm_cnt.items() if sum(v.values()) >= 2},
        "d_s_sm": {k: v80._norm_counter(v) for k, v in s_sm_cnt.items() if sum(v.values()) >= 3},
        "d_s_sp": {k: v80._norm_counter(v) for k, v in s_sp_cnt.items() if sum(v.values()) >= 3},
        "d_s_slot": {k: v80._norm_counter(v) for k, v in s_slot_cnt.items()},
        "g_p": v80._norm_counter(Counter({k: v for k, v in p_cnt.items() if k in allow_P})),
        "g_m": v80._norm_counter(Counter({k: v for k, v in m_cnt.items() if k in allow_M})),
        "g_s": v80._norm_counter(Counter({k: v for k, v in s_cnt.items() if k in allow_S})),
        "wave_params": v72._estimate_train_wave_params(train_lines),
        "top_m0s": [c for c, _ in m1_marg.most_common(12)],
    }
    if ckey is not None:
        _C12V2_SG_CACHE[ckey] = res
    return res


def _part_echo_v2(bw: str, sg: dict, slot: str, rng) -> str | None:
    p, ms, s = v80.decompose_chain(bw)
    cands = []
    valid_c3 = sg["valid_c3"] if sg["junc_mode"] in ("soft_boundary", "hard_c3") else None
    if slot != "after_fig":
        for np_ in ("", "o", "d", "y", "l", "s"):
            if np_ != p and np_ in sg["allow_P"] and abs(len(np_) - len(p)) <= 1:
                w2 = np_ + "".join(ms) + s
                if w2 and w2 != bw and v70.is_lev1_cached(bw, w2):
                    if valid_c3 is None or all(g in valid_c3 for g in _char3_list(w2)):
                        cands.append(w2)
    swaps = [
        ("k", "t"), ("t", "k"), ("ch", "sh"), ("sh", "ch"),
        ("l", "r"), ("r", "l"), ("o", "a"), ("a", "o"), ("d", "s"), ("s", "d"),
    ]
    if ms:
        for a, b in swaps:
            if ms[0] == a and b in sg["allow_M"]:
                w2 = p + b + "".join(ms[1:]) + s
                if w2 and w2 != bw and v70.is_lev1_cached(bw, w2):
                    if valid_c3 is None or all(g in valid_c3 for g in _char3_list(w2)):
                        cands.append(w2)
    allow_m_end = slot in ("pend_last", "reg_end_y", "reg_end_ny")
    for ns_ in sg["allow_S_sorted"]:
        if ns_ != s and abs(len(ns_) - len(s)) <= 1:
            if not allow_m_end and ns_.endswith("m"):
                continue
            w2 = p + "".join(ms) + ns_
            if w2 and w2 != bw and v70.is_lev1_cached(bw, w2):
                if valid_c3 is None or all(g in valid_c3 for g in _char3_list(w2)):
                    cands.append(w2)
    if not cands:
        return None
    w_pick = cands[int(rng.integers(0, len(cands)))]
    if slot == "after_fig" and w_pick[0] in "tkpf":
        return None
    return w_pick


def gen_c12v2_folio(sg: dict, folio_lines: list[dict], seed: int, wave_mults: dict) -> list[dict]:
    rng = np.random.default_rng(seed)
    loc_m = {}
    para_rec = []
    W_REC = 10
    fol_a = 0.28
    loc_a = 0.48
    decay = 0.90
    core_mix = 0.58
    p_echo = 0.048
    rep_brake = 0.35

    tc = sg["top_m0s"]
    fav_m = set(rng.choice(tc, size=min(4, len(tc)), replace=False).tolist()) if tc else set()

    lex_base_probs = {}
    for sname, tbl in sg["lex_tables"].items():
        bp = tbl["probs"].copy()
        for i in range(len(bp)):
            m = wave_mults.get(tbl["pf_tags"][i], 1.0) * wave_mults.get(tbl["sf_tags"][i], 1.0)
            bt = tbl["bn_tags"][i]
            if bt is not None:
                m *= wave_mults.get(bt, 1.0)
            if tbl["m0s"][i] in fav_m:
                m *= (1.0 + fol_a)
            bp[i] *= m
        sb = float(bp.sum())
        if sb > 1e-12:
            bp /= sb
        lex_base_probs[sname] = bp

    junc_mode = sg["junc_mode"]
    valid_c3 = sg["valid_c3"] if junc_mode == "hard_c3" else None
    use_tmpl = sg["n_templates"] > 0
    use_part_bi = sg["use_part_bi"]

    def _assemble_once(slot: str, prev_m0: str | None, pe_cat: str) -> tuple[str, str]:
        ks_p, ps_p_t = sg["d_slot_pe_p"].get((slot, pe_cat)) or sg["d_slot_p"].get(slot) or sg["g_p"]
        pe_pr = sg["pe_p_ratio"].get(pe_cat) if (use_part_bi and (slot, pe_cat) not in sg["d_slot_pe_p"]) else None
        ps_p = []
        for i, pk in enumerate(ks_p):
            m = wave_mults.get(
                "pf:qo" if pk == "qo" else ("pf:o" if pk == "o" else ("pf:cor" if pk in ("d", "s", "l", "r", "y") else "pf:bare")),
                1.0,
            )
            if pe_pr and pk in pe_pr:
                m *= (0.5 + 0.5 * pe_pr[pk])
            ps_p.append(ps_p_t[i] * m)
        p = v80._sample_arr(ks_p, ps_p, rng)

        rmap = sg["m1_trans_ratio"].get(prev_m0) if prev_m0 else None
        pe_mr = sg["pe_m0_ratio"].get(pe_cat) if use_part_bi else None

        chosen_tmpl = None
        if use_tmpl:
            tdist = sg["d_tmpl_sp"].get((slot, p)) or sg["d_tmpl_p"].get(p)
            if tdist is not None:
                ks_t, ps_t_raw = tdist
                ps_t = list(ps_t_raw)
                for i, tk in enumerate(ks_t):
                    if tk is None:
                        continue
                    ak = tk[0]
                    m = 1.0
                    if ak in fav_m:
                        m *= (1.0 + fol_a)
                    if ak in loc_m:
                        m *= (1.0 + loc_a * loc_m[ak])
                    if rmap and ak in rmap:
                        m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                    if pe_mr and ak in pe_mr:
                        m *= (0.65 + 0.35 * pe_mr[ak])
                    if "ch" in ak:
                        m *= wave_mults.get("bn:ch", 1.0)
                    elif "sh" in ak:
                        m *= wave_mults.get("bn:sh", 1.0)
                    if p == "o" and ak in ("k", "t"):
                        m *= wave_mults.get("pf:okot", 1.0)
                    elif p == "" and ak in ("ch", "sh"):
                        m *= wave_mults.get("pf:chsh", 1.0)
                    ps_t[i] *= m
                chosen_tmpl = v80._sample_arr(ks_t, ps_t, rng)

        if chosen_tmpl is not None:
            ms = list(chosen_tmpl)
            used_slot_s = True
            dist_s = sg["d_s_tmpl_sp"].get((slot, p, chosen_tmpl))
            if dist_s is None:
                used_slot_s = False
                dist_s = sg["d_s_tmpl_p"].get((p, chosen_tmpl))
        else:
            ms = []
            prev2, prev1 = "^0", "^"
            max_steps = 3 if slot == "before_fig" else 5
            for step in range(max_steps):
                if step == 0:
                    dist = sg["d_m3_slot"].get((slot, p)) or sg["d_m3"].get((p, prev2, prev1)) or sg["d_m2"].get((prev2, prev1)) or sg["g_m"]
                elif step == 1 and slot == "before_fig" and ("before_fig_2", prev1) in sg["d_m3_slot"]:
                    dist = sg["d_m3_slot"][("before_fig_2", prev1)]
                else:
                    dist = sg["d_m3"].get((p, prev2, prev1)) or sg["d_m2"].get((prev2, prev1)) or sg["d_m1"].get(prev1)
                    if dist is None:
                        break
                ks_a, ps_a_t = dist
                if step == 0:
                    ps_a = list(ps_a_t)
                    for i, ak in enumerate(ks_a):
                        if ak == "<E>":
                            continue
                        m = 1.0
                        if ak in fav_m:
                            m *= (1.0 + fol_a)
                        if ak in loc_m:
                            m *= (1.0 + loc_a * loc_m[ak])
                        if rmap and ak in rmap:
                            m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                        if pe_mr and ak in pe_mr:
                            m *= (0.65 + 0.35 * pe_mr[ak])
                        if "ch" in ak:
                            m *= wave_mults.get("bn:ch", 1.0)
                        elif "sh" in ak:
                            m *= wave_mults.get("bn:sh", 1.0)
                        if p == "o" and ak in ("k", "t"):
                            m *= wave_mults.get("pf:okot", 1.0)
                        elif p == "" and ak in ("ch", "sh"):
                            m *= wave_mults.get("pf:chsh", 1.0)
                        ps_a[i] *= m
                    a = v80._sample_arr(ks_a, ps_a, rng)
                else:
                    a = v80._sample_norm(ks_a, ps_a_t, rng)
                if a == "<E>":
                    break
                ms.append(a)
                prev2, prev1 = prev1, a
                if len(p) + sum(len(x) for x in ms) >= 8:
                    break
            dist_s = None
            used_slot_s = True

        if dist_s is None:
            last2 = ms[-2] if len(ms) >= 2 else "^"
            last1 = ms[-1] if len(ms) >= 1 else "^"
            used_slot_s = True
            dist_s = sg["d_s_spml"].get((slot, p, last2, last1)) or sg["d_s_spm"].get((slot, p, last1))
            if dist_s is None:
                used_slot_s = False
                dist_s = (
                    sg["d_s_pml"].get((p, last2, last1))
                    or sg["d_s_pm"].get((p, last1))
                    or sg["d_s_sm"].get((slot, last1))
                    or sg["d_s_sp"].get((slot, p))
                    or sg["d_s_slot"].get(slot)
                    or sg["g_s"]
                )

        ks_s, ps_s_t = dist_s
        ps_s = list(ps_s_t)
        is_end_slot = slot in ("pend_last", "reg_end_y", "reg_end_ny")
        pe_sr = sg["pe_s_ratio"].get(pe_cat) if use_part_bi else None
        stem = p + "".join(ms)
        for i, sk in enumerate(ks_s):
            stag = v72._suf_tag("x" + sk) if sk else "sf:0"
            m_w = wave_mults.get(stag, 1.0)
            if pe_sr and sk in pe_sr:
                m_w *= (0.70 + 0.30 * pe_sr[sk])
            if not used_slot_s and sk.endswith("m"):
                m_w *= (2.0 if is_end_slot else 0.08)
            if junc_mode == "soft_boundary" and _has_glaring_collision(stem, sk):
                m_w *= 0.01
            elif junc_mode == "hard_c3" and valid_c3 is not None:
                w_cand = stem + sk
                if w_cand and not all(g in valid_c3 for g in _char3_list(w_cand)):
                    m_w *= 0.02
            ps_s[i] *= m_w
        s = v80._sample_arr(ks_s, ps_s, rng)

        w = stem + s
        if not w:
            w = "ol"
        if slot == "after_fig" and w[0] in "tkpf":
            w = "o" + w
        return w, (ms[0] if ms else "")

    def assemble_word(slot: str, prev_m0: str | None, pe_cat: str) -> tuple[str, str]:
        best_w, best_m0 = _assemble_once(slot, prev_m0, pe_cat)
        if valid_c3 is None:
            return best_w, best_m0
        for _ in range(4):
            if all(g in valid_c3 for g in _char3_list(best_w)):
                return best_w, best_m0
            best_w, best_m0 = _assemble_once(slot, prev_m0, pe_cat)
        return best_w, best_m0

    n_l = len(folio_lines)
    is_para_last = [i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"] for i in range(n_l)]
    out = []
    cur_para = None
    for idx_l, ln in enumerate(folio_lines):
        pid = ln["para_id"]
        L = len(ln["words"])
        aft_set = ln.get("after_fig_idx", set())
        bef_set = ln.get("before_fig_idx", set())
        is_p1 = ln.get("is_para_start", False)
        last_line = is_para_last[idx_l]
        if pid != cur_para:
            cur_para = pid
            loc_m = {k: v * 0.20 for k, v in loc_m.items() if v > 0.08}
            para_rec = []
        ws = []
        m0_prev = None
        for j in range(L):
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_set:
                slot = "after_fig"
            elif j in bef_set:
                slot = "before_fig"
            elif j == L - 1:
                slot = "pend_last" if last_line else ("reg_end_y" if ws[-1].endswith("y") else "reg_end_ny")
            else:
                slot = "mid_y" if ws[-1].endswith("y") else "mid_ny"

            prev_w = ws[-1] if j > 0 else None
            pe_cat = (
                _fine_prev_end(prev_w if (j > 0 and j not in aft_set) else None)
                if use_part_bi
                else v80._prev_end_cat(prev_w if (j > 0 and j not in aft_set) else None)
            )

            if sg["k_lex"] > 0 and j > 0 and j not in aft_set:
                bpos = "after_start" if j == 1 else ("end" if j == L - 1 else "mid")
                bm = sg["fast_bi"].get(bpos, {})
                if prev_w in bm:
                    pt, bks, bcs = bm[prev_w]
                    if rng.random() < pt:
                        w = bks[min(len(bks) - 1, bisect_right(bcs, rng.random()))]
                        ms0 = v80.decompose_chain(w)[1]
                        m0 = ms0[0] if ms0 else ""
                        ws.append(w)
                        loc_m = {k: v * decay for k, v in loc_m.items() if v * decay > 0.04}
                        if m0:
                            loc_m[m0] = min(2.0, loc_m.get(m0, 0.0) + 1.0)
                        if len(w) >= 3:
                            para_rec.append(w)
                        m0_prev = m0
                        continue

            def _draw_one():
                if j > 0 and j not in aft_set and para_rec and rng.random() < p_echo:
                    elig = [x for x in para_rec[-W_REC:] if x != prev_w and len(x) >= 4]
                    if elig:
                        bw = elig[max(int(rng.integers(0, len(elig))), int(rng.integers(0, len(elig))))]
                        cand = _part_echo_v2(bw, sg, slot, rng)
                        if cand is not None and cand != prev_w:
                            ms0 = v80.decompose_chain(cand)[1]
                            return cand, (ms0[0] if ms0 else "")
                if sg["k_lex"] > 0 and slot in lex_base_probs and rng.random() < sg["p_use_lex"].get(slot, 0.0):
                    tbl = sg["lex_tables"][slot]
                    probs = lex_base_probs[slot].copy()
                    rmap = sg["m1_trans_ratio"].get(m0_prev) if (m0_prev and j > 0 and j not in aft_set) else None
                    pe_pr = sg["pe_p_ratio"].get(pe_cat) if (use_part_bi and j > 0 and j not in aft_set) else None
                    pe_sr = sg["pe_s_ratio"].get(pe_cat) if (use_part_bi and j > 0 and j not in aft_set) else None
                    if loc_m or rmap or pe_pr or pe_sr:
                        for i_w, m0w in enumerate(tbl["m0s"]):
                            m_w = 1.0
                            if m0w in loc_m:
                                m_w *= (1.0 + loc_a * loc_m[m0w])
                            if rmap and m0w in rmap:
                                m_w *= ((1.0 - core_mix) + core_mix * rmap[m0w])
                            if pe_pr:
                                pp = tbl["p_parts"][i_w]
                                if pp in pe_pr:
                                    m_w *= (0.55 + 0.45 * pe_pr[pp])
                            if pe_sr:
                                sp = tbl["s_parts"][i_w]
                                if sp in pe_sr:
                                    m_w *= (0.75 + 0.25 * pe_sr[sp])
                            probs[i_w] *= m_w
                    w = v80._sample_arr(tbl["words"], probs, rng)
                    if slot == "after_fig" and w[0] in "tkpf":
                        w = "o" + w
                    ms0 = v80.decompose_chain(w)[1]
                    return w, (ms0[0] if ms0 else "")
                return assemble_word(slot, m0_prev if (j > 0 and j not in aft_set) else None, pe_cat)

            w, m0 = _draw_one()
            if j > 0 and w == ws[-1] and rng.random() > rep_brake:
                w, m0 = _draw_one()
            ws.append(w)
            loc_m = {k: v * decay for k, v in loc_m.items() if v * decay > 0.04}
            if m0:
                loc_m[m0] = min(2.0, loc_m.get(m0, 0.0) + 1.0)
            if len(w) >= 3:
                para_rec.append(w)
                if len(para_rec) > W_REC * 2:
                    del para_rec[: len(para_rec) - W_REC]
            m0_prev = m0

        d = dict(ln)
        d["words"] = ws
        d["cores"] = [get_core(x) for x in ws]
        out.append(d)
    return out


_RHO_CACHE: dict = {}


def _cached_train_rhos(tr_lines: list[dict], folios_meta: dict) -> tuple[float, float]:
    key = (len(tr_lines), tuple(sorted({ln["folio"] for ln in tr_lines})))
    hit = _RHO_CACHE.get(key)
    if hit is None:
        hit = aud73.estimate_disattenuated_bifolio_rhos_from_train(tr_lines, folios_meta)
        _RHO_CACHE[key] = hit
    return hit


def fit_and_gen_c12v2(
    tr_lines: list[dict],
    te_lines: list[dict],
    folios_meta: dict,
    cfg: dict,
    seed_te: int,
    min_lines: int = 40,
) -> tuple[list[dict], float, float]:
    rho_sheet, rho_inter = _cached_train_rhos(tr_lines, folios_meta)
    by_l, by_hl, by_pri = defaultdict(list), defaultdict(list), defaultdict(list)
    for ln in tr_lines:
        if ln["lang"]:
            by_l[ln["lang"]].append(ln)
        by_hl[(ln["hand"], ln["lang"])].append(ln)
        by_pri[v63._cond_key(ln, "HLI")].append(ln)
    c_all, c_l, c_hl, c_pri = {}, {}, {}, {}

    def _get_sg(ln0):
        pk = v63._cond_key(ln0, "HLI")
        hlk = (ln0["hand"], ln0["lang"])
        if len(by_pri.get(pk, ())) >= min_lines:
            if pk not in c_pri:
                c_pri[pk] = build_c12v2_params(by_pri[pk], **cfg)
            return c_pri[pk]
        if len(by_hl.get(hlk, ())) >= min_lines:
            if hlk not in c_hl:
                c_hl[hlk] = build_c12v2_params(by_hl[hlk], **cfg)
            return c_hl[hlk]
        lk = ln0["lang"]
        if lk and len(by_l.get(lk, ())) >= min_lines:
            if lk not in c_l:
                c_l[lk] = build_c12v2_params(by_l[lk], **cfg)
            return c_l[lk]
        if "ALL" not in c_all:
            c_all["ALL"] = build_c12v2_params(tr_lines, **cfg)
        return c_all["ALL"]

    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(
        by_f.keys(),
        key=lambda f: (folios_meta[f].get("quire") or "Z", folios_meta[f].get("bifolio") or f, v72._folio_sort_key(f)),
    )
    wave_rng = np.random.default_rng(seed_te * 1009 + 7919)
    z_state = {fk: float(wave_rng.normal()) for fk in v72.ALL_WAVE_KEYS}
    prev_q_st, prev_sheet = None, None
    gen_by_f = {}
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        sg = _get_sg(fls[0])
        wp = sg["wave_params"]
        q_st = (folios_meta[f].get("quire") or "", v63._cond_key(fls[0], "HLI"))
        sheet_id = (folios_meta[f].get("quire") or "", folios_meta[f].get("bifolio") or f, v63._cond_key(fls[0], "HLI"))
        if q_st != prev_q_st:
            z_state = {fk: float(wave_rng.normal()) for fk in v72.ALL_WAVE_KEYS}
            prev_q_st, prev_sheet = q_st, sheet_id
        elif sheet_id != prev_sheet:
            z_state = {
                fk: rho_inter * z_state[fk] + math.sqrt(max(0.0, 1.0 - rho_inter ** 2)) * float(wave_rng.normal())
                for fk in v72.ALL_WAVE_KEYS
            }
            prev_sheet = sheet_id
        else:
            z_state = {
                fk: rho_sheet * z_state[fk] + math.sqrt(max(0.0, 1.0 - rho_sheet ** 2)) * float(wave_rng.normal())
                for fk in v72.ALL_WAVE_KEYS
            }
        wave_mults = {
            fk: (math.exp(wp[fk][0] * z_state[fk] - 0.5 * wp[fk][0] ** 2) if wp[fk][0] > 1e-4 else 1.0)
            for fk in v72.ALL_WAVE_KEYS
        }
        gen_by_f[f] = gen_c12v2_folio(sg, fls, seed=seed_te * 1009 + idx_f, wave_mults=wave_mults)

    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return out, rho_sheet, rho_inter


def _worker_c12v2_fold(task):
    sp_i, tr_f, te_f, body_lines, folios, cfg, base_te, base_in, in_rs = task
    tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_f)]
    te_l = [ln for ln in body_lines if ln["folio"] in set(te_f)]
    syn_te, rs, ri = fit_and_gen_c12v2(tr_l, te_l, folios, cfg, seed_te=base_te + sp_i * 29)
    ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
    syn_tr = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
        s_in, _, _ = fit_and_gen_c12v2(itr_l, ival_l, folios, cfg, seed_te=base_in + sp_i * 97 + isp_i * 13)
        syn_tr.extend(s_in)
    return tr_f, te_f, syn_tr, syn_te, rs, ri


def _eval_top_features(split_pairs, mode: str, top_n: int = 12):
    min_df = 3 if mode == "char3" else 2
    y_true_all, y_prob_all = [], []
    coef_sum = Counter()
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
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
        clf.fit(X_tr, tr_y)
        probs = clf.predict_proba(X_te)[:, 1]
        y_true_all.extend(te_y)
        y_prob_all.extend(probs.tolist())
        for idx, c in enumerate(clf.coef_[0]):
            coef_sum[fnames[idx]] += float(c) / n_sp
    acc = accuracy_score(y_true_all, [1 if p >= 0.5 else 0 for p in y_prob_all]) * 100.0
    auc = roc_auc_score(y_true_all, y_prob_all)
    pos_top = sorted(coef_sum.items(), key=lambda x: -x[1])[:top_n]
    neg_top = sorted(coef_sum.items(), key=lambda x: x[1])[:top_n]
    return acc, auc, pos_top, neg_top


def _count_c3(lines: list[dict]) -> Counter:
    c3 = Counter()
    for ln in lines:
        for w in ln["words"]:
            for g in _char3_list(w):
                c3[g] += 1
    return c3


def _count_bi(lines: list[dict]) -> Counter:
    bi = Counter()
    for ln in lines:
        ws = ln["words"]
        for a, b in zip(ws, ws[1:]):
            bi[f"bi:{a}_{b}"] += 1
    return bi


def main() -> None:
    t0 = time.time()
    print("=" * 116)
    print("VOYNICH MANUSCRIPT PHASE v8.1: DIFFERENTIAL RESIDUAL ANATOMY & MINIMAL COMPOUND-TEMPLATE MODEL (`C12v2-Tmpl`)")
    print("=" * 116)
    print(f"Environment : Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Random Seed : SEED = {SEED} | 3-Seed GKF(5) Schedule = {THREE_SEEDS}")
    print()

    # -------------------------------------------------------------------------
    # [PART 0] CORPUS PROVENANCE, SHA-256 & ACTIVE POISON-CANARY LEAKAGE PROOF
    # -------------------------------------------------------------------------
    print("=" * 116)
    print("[PART 0] CORPUS PROVENANCE, SHA-256 READ-ONLY CHECK & ACTIVE POISON-CANARY ZERO-LEAKAGE PROOF")
    print("=" * 116)
    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256, f"ZL3b-n.txt pre-hash mismatch: {sha_pre}"
    folios, folio_order, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    r_map_b = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map_b.keys())
    fol_order_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in body_lines))}
    q_groups = [r_map_b[f][0]["quire"] or "UNK" for f in b_fols]
    gkf5 = GroupKFold(n_splits=5)
    quire_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(gkf5.split(b_fols, groups=q_groups))
    ]
    tot_toks = sum(len(x["words"]) for x in body_lines)
    tot_types = len({w for x in body_lines for w in x["words"]})
    print(f"  [0.1] ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")
    print(f"        Canonical P_body         : {len(body_lines)} lines, {tot_toks} tokens, {tot_types} types across {len(b_fols)} folios")

    _, tr0, te0 = quire_folds[0]
    te0_sub = set(te0[:6])
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr0)]
    te_l0 = [ln for ln in body_lines if ln["folio"] in te0_sub]
    te_l0_poison = [
        {**ln, "words": ["zzzzz"] * len(ln["words"]), "cores": ["zzzzz"] * len(ln["words"]), "raw": "POISON_CANARY"}
        for ln in te_l0
    ]
    canary_cfgs = [
        ("C12v2-Tmpl(K=50,B=75,T=80)", dict(k_lex=50, b_parts=75, n_templates=80, junc_mode="soft_boundary", use_part_bi=True)),
        ("C12v2-Tmpl(K=200,B=75,T=80)", dict(k_lex=200, b_parts=75, n_templates=80, junc_mode="soft_boundary", use_part_bi=True)),
    ]
    for cname, ccfg in canary_cfgs:
        g_clean, rs_c, ri_c = fit_and_gen_c12v2(tr_l0, te_l0, folios, ccfg, seed_te=SEED + 1400)
        g_pois, rs_p, ri_p = fit_and_gen_c12v2(tr_l0, te_l0_poison, folios, ccfg, seed_te=SEED + 1400)
        c_clean = [w for ln in g_clean for w in ln["words"]]
        c_pois = [w for ln in g_pois for w in ln["words"]]
        assert c_clean == c_pois and "zzzzz" not in c_pois and rs_c == rs_p and ri_c == ri_p
        print(
            f"  [0.2] Active Poison-Canary `{cname:28s}`: {len(c_clean)}/{len(c_clean)} tokens 100.000% bit-identical "
            f"(rho_s={rs_c:.3f}, rho_i={ri_c:.3f}, ZERO leakage)",
            flush=True,
        )

    def _pack_splits(fold_res):
        sp_all, oof_l = [], []
        for item in fold_res:
            tr_f, te_f, syn_tr, syn_te = item[:4]
            oof_l.extend(syn_te)
            s_tr = group_lines_by_folio(syn_tr)
            s_te = group_lines_by_folio(syn_te)
            sp_all.append((
                [(r_map_b[f], 1) for f in tr_f] + [(s_tr[f], 0) for f in tr_f],
                [(r_map_b[f], 1) for f in te_f] + [(s_te[f], 0) for f in te_f],
            ))
        oof_l.sort(key=lambda x: fol_order_idx[x["folio"]])
        return sp_all, oof_l

    # -------------------------------------------------------------------------
    # [PART 1] DIFFERENTIAL RESIDUAL ANATOMY & COMPOUND CORE TEMPLATE COVERAGE
    # -------------------------------------------------------------------------
    print("\n" + "=" * 116)
    print("[PART 1] DIFFERENTIAL RESIDUAL ANATOMY (`C11c-TrainRho` vs `C12-Chain(K=200, B=65)`, SEED 0 OOF)")
    print("=" * 116, flush=True)

    # 1.1 Out-of-Quire Compound Core Template Coverage (strictly TRAIN -> TEST)
    print("  [1.1] Out-of-Quire Coverage of Multi-Atom Cores (`len(ms) >= 2`) by Top-T Compound Templates (TRAIN -> TEST):")
    for t_val in (20, 40, 80, 120):
        mc_hit = mc_tot = all_cov_hit = all_cov_tot = 0
        for _, tr_f, te_f in quire_folds:
            tr_ws = [w for ln in body_lines if ln["folio"] in set(tr_f) for w in ln["words"]]
            te_ws = [w for ln in body_lines if ln["folio"] in set(te_f) for w in ln["words"]]
            cc = Counter()
            for w in tr_ws:
                _, ms, _ = v80.decompose_chain(w)
                if len(ms) >= 2:
                    cc[ms] += 1
            top_t = {ms for ms, _ in cc.most_common(t_val)}
            for w in te_ws:
                _, ms, _ = v80.decompose_chain(w)
                all_cov_tot += 1
                if len(ms) >= 2:
                    mc_tot += 1
                    if ms in top_t:
                        mc_hit += 1
                        all_cov_hit += 1
                else:
                    all_cov_hit += 1
        print(
            f"        Top-{t_val:3d} compound templates : covers {100.0*mc_hit/mc_tot:5.2f}% of multi-atom core tokens "
            f"({100.0*all_cov_hit/all_cov_tot:5.2f}% of ALL tokens with single-atom + templates)"
        )
    # Show top 15 compound core templates globally
    g_cc = Counter()
    for ln in body_lines:
        for w in ln["words"]:
            _, ms, _ = v80.decompose_chain(w)
            if len(ms) >= 2:
                g_cc[ms] += 1
    top15_str = ", ".join(f"{'-'.join(k)}({v})" for k, v in g_cc.most_common(15))
    print(f"        Global Top-15 compound cores: {top15_str}", flush=True)

    # Generate Seed 0 for C11c-TrainRho and Base C12-Chain(K=200, B=65) (reused in PART 2/3/4!)
    pool = ProcessPoolExecutor(max_workers=2)
    try:
        b_te0, b_in0, in_rs0 = THREE_SEEDS[0]
        res_c11_s0 = list(
            pool.map(
                aud73._worker_c11c_trainrho_fold,
                [(sp_i, tr_f, te_f, body_lines, folios, b_te0, b_in0, in_rs0) for sp_i, tr_f, te_f in quire_folds],
            )
        )
        res_base_s0 = list(
            pool.map(
                v80._worker_c12_fold,
                [(sp_i, tr_f, te_f, body_lines, folios, 200, 65, b_te0, b_in0, in_rs0) for sp_i, tr_f, te_f in quire_folds],
            )
        )

        sp_c11_s0, oof_c11_s0 = _pack_splits(res_c11_s0)
        sp_base_s0, oof_base_s0 = _pack_splits(res_base_s0)

        # Direct C11c vs C12-Base classifier splits
        sp_11vs12 = []
        for it11, it12 in zip(res_c11_s0, res_base_s0):
            tr_f, te_f = it11[0], it11[1]
            m11_tr, m11_te = group_lines_by_folio(it11[2]), group_lines_by_folio(it11[3])
            m12_tr, m12_te = group_lines_by_folio(it12[2]), group_lines_by_folio(it12[3])
            sp_11vs12.append((
                [(m11_tr[f], 1) for f in tr_f] + [(m12_tr[f], 0) for f in tr_f],
                [(m11_te[f], 1) for f in te_f] + [(m12_te[f], 0) for f in te_f],
            ))

        r_c3, c11_c3, b12_c3 = _count_c3(body_lines), _count_c3(oof_c11_s0), _count_c3(oof_base_s0)
        r_bi, c11_bi, b12_bi = _count_bi(body_lines), _count_bi(oof_c11_s0), _count_bi(oof_base_s0)

        acc_c3_d, auc_c3_d, pos_c3, neg_c3 = _eval_top_features(sp_11vs12, "char3", top_n=10)
        acc_bi_d, auc_bi_d, pos_bi, neg_bi = _eval_top_features(sp_11vs12, "word_bigram", top_n=8)
        print(f"\n  [1.2] Direct `C11c-TrainRho` vs `C12-Chain(K=200, B=65)` Differential Classifiers (Seed 0):")
        print(f"        char3 Acc={acc_c3_d:.1f}% (AUC={auc_c3_d:.3f}) | word_bigram Acc={acc_bi_d:.1f}% (AUC={auc_bi_d:.3f})")
        print("        Top-10 UNDER-generated char3 in C12 (missing rare parts / compound stems):")
        for f, coef in pos_c3:
            g = f[3:]
            print(f"          {g:5s} coef={coef:+.3f} | REAL={r_c3[g]:4d} | C11c={c11_c3[g]:4d} | C12-Base={b12_c3[g]:4d}")
        print("        Top-10 OVER-generated char3 in C12 (boundary collisions / echo leaks / simple-word excess):")
        for f, coef in neg_c3:
            g = f[3:]
            print(f"          {g:5s} coef={coef:+.3f} | REAL={r_c3[g]:4d} | C11c={c11_c3[g]:4d} | C12-Base={b12_c3[g]:4d}")
        print("        Top-6 Differential word_bigrams (UNDER vs OVER in C12-Base):")
        for f, coef in pos_bi[:4]:
            print(f"          UNDER {f:22s} coef={coef:+.3f} | REAL={r_bi[f]:3d} | C11c={c11_bi[f]:3d} | C12-Base={b12_bi[f]:3d}")
        for f, coef in neg_bi[:2]:
            print(f"          OVER  {f:22s} coef={coef:+.3f} | REAL={r_bi[f]:3d} | C11c={c11_bi[f]:3d} | C12-Base={b12_bi[f]:3d}", flush=True)

        # ---------------------------------------------------------------------
        # [PART 2] STEPWISE ABLATION AT FIXED K=200 (ZERO EXTRA MEMORIZED WORDS)
        # ---------------------------------------------------------------------
        print("\n" + "=" * 116)
        print("[PART 2] STEPWISE ABLATION OF MINIMAL EXTENSIONS AT FIXED `K=200` (ZERO EXTRA MEMORIZED WORDS, SEED 0)")
        print("=" * 116)
        print(
            f"  {'Ablation Stage':38s} | {'Primitives':>12s} | {'Types':>5s} | {'Hpx%':>5s} | "
            f"{'word':>6s} | {'bi':>6s} | {'char3':>6s} | {'(p,s)':>6s} | {'combined (AUC)':>16s}"
        )
        print("  " + "-" * 114)

        ablation_specs = [
            ("0. Base: C12-Chain (K=200, B=65)",         "reuse_base", "265 (200+65)", None),
            ("1. +M1: Rare Parts (B=75, +10p)",          "run",        "275 (200+75)", dict(k_lex=200, b_parts=75, n_templates=0,  junc_mode="none",          use_part_bi=False)),
            ("2. +M1+M2: +Core Templates (T=40)",        "run",        "315 (+40t)",   dict(k_lex=200, b_parts=75, n_templates=40, junc_mode="none",          use_part_bi=False)),
            ("3. +M1+M2+M3a: +Soft Bnd & Echo Guard",    "run",        "315 (+40t)",   dict(k_lex=200, b_parts=75, n_templates=40, junc_mode="soft_boundary", use_part_bi=False)),
            ("4. +M1+M2+M3a+M4: +Part Bigram (T=40)",    "run",        "315 (+40t)",   dict(k_lex=200, b_parts=75, n_templates=40, junc_mode="soft_boundary", use_part_bi=True)),
            ("5. +M1+M2(T=80)+M3a+M4 (C12v2-Tmpl)",      "run",        "355 (+80t)",   dict(k_lex=200, b_parts=75, n_templates=80, junc_mode="soft_boundary", use_part_bi=True)),
            ("NegCtrl: +M1+M2(T=40)+Hard valid_c3",      "run",        "315 (+40t)",   dict(k_lex=200, b_parts=75, n_templates=40, junc_mode="hard_c3",       use_part_bi=False)),
        ]

        s0_res_cache = {}
        for lbl, mode_s, prim_s, cfg in ablation_specs:
            if mode_s == "reuse_base":
                sp_cur, oof_cur = sp_base_s0, oof_base_s0
            else:
                tasks = [(sp_i, tr_f, te_f, body_lines, folios, cfg, b_te0, b_in0, in_rs0) for sp_i, tr_f, te_f in quire_folds]
                res_cur = list(pool.map(_worker_c12v2_fold, tasks))
                s0_res_cache[lbl] = res_cur
                sp_cur, oof_cur = _pack_splits(res_cur)
            m = v80._worker_eval_splits((sp_cur, oof_cur))
            print(
                f"  {lbl:38s} | {prim_s:>12s} | {m['types']:5d} | {m['hapax']:5.1f} | "
                f"{m['word']:5.1f}% | {m['bi']:5.1f}% | {m['char3']:5.1f}% | {m['ps']:5.1f}% | "
                f"{m['comb']:5.1f}% ({m['auc']:.3f})",
                flush=True,
            )

        # ---------------------------------------------------------------------
        # [PART 3] 3-SEED QUIRE-DISJOINT GKF(5) PARETO FRONTIER
        # ---------------------------------------------------------------------
        print("\n" + "=" * 116)
        print("[PART 3] 3-SEED QUIRE-DISJOINT GKF(5) PARETO FRONTIER: `C11c` vs `C12-Chain` (v8.0) vs `C12v2-Tmpl` (v8.1)")
        print("=" * 116)
        print(
            f"  {'Model':30s} | {'Primitives':>13s} | {'Types':>5s} | {'Hpx%':>5s} | "
            f"{'word (±SD)':>11s} | {'bi (±SD)':>11s} | {'char3 (±SD)':>11s} | "
            f"{'(p,s) (±SD)':>11s} | {'combined (±SD, AUC, p>.05)':>27s}"
        )
        print("  " + "-" * 148)

        pareto_specs = [
            ("C11c-TrainRho (Full ~2k)",     "full",  "~2000w",       None,                                                                                       res_c11_s0),
            ("C12-Chain (K=200, B=65) [v8]", "c12",   "265 (200+65)", (200, 65),                                                                                  res_base_s0),
            ("C12v2-Tmpl (K=50,B=75,T=80)",  "c12v2", "205 (50+155)", dict(k_lex=50,  b_parts=75, n_templates=80, junc_mode="soft_boundary", use_part_bi=True),   None),
            ("C12v2-Tmpl (K=200,B=75,T=80)", "c12v2", "355 (200+155)",dict(k_lex=200, b_parts=75, n_templates=80, junc_mode="soft_boundary", use_part_bi=True),   s0_res_cache["5. +M1+M2(T=80)+M3a+M4 (C12v2-Tmpl)"]),
        ]

        seed0_oof_store = {}
        for m_lbl, m_kind, prim_str, m_cfg, cached_s0 in pareto_specs:
            seed_fold_results = []
            pending_tasks = []
            for s_idx, (b_te, b_in, in_rs) in enumerate(THREE_SEEDS):
                if s_idx == 0 and cached_s0 is not None:
                    seed_fold_results.append((s_idx, cached_s0))
                else:
                    for sp_i, tr_f, te_f in quire_folds:
                        if m_kind == "full":
                            pending_tasks.append((s_idx, (sp_i, tr_f, te_f, body_lines, folios, b_te, b_in, in_rs)))
                        elif m_kind == "c12":
                            pending_tasks.append((s_idx, (sp_i, tr_f, te_f, body_lines, folios, m_cfg[0], m_cfg[1], b_te, b_in, in_rs)))
                        else:
                            pending_tasks.append((s_idx, (sp_i, tr_f, te_f, body_lines, folios, m_cfg, b_te, b_in, in_rs)))

            if pending_tasks:
                wfn = (
                    aud73._worker_c11c_trainrho_fold if m_kind == "full"
                    else (v80._worker_c12_fold if m_kind == "c12" else _worker_c12v2_fold)
                )
                raw_out = list(pool.map(wfn, [t for _, t in pending_tasks]))
                by_s = defaultdict(list)
                for (s_idx, _), r_item in zip(pending_tasks, raw_out):
                    by_s[s_idx].append(r_item)
                for s_idx, rlist in by_s.items():
                    seed_fold_results.append((s_idx, rlist))

            seed_fold_results.sort(key=lambda x: x[0])
            eval_tasks = []
            for s_idx, rlist in seed_fold_results:
                sp_all, oof_l = _pack_splits(rlist)
                if s_idx == 0:
                    seed0_oof_store[m_lbl] = oof_l
                eval_tasks.append((sp_all, oof_l))
            seed_ms = list(pool.map(v80._worker_eval_splits, eval_tasks))

            def _ms(key):
                arr = [x[key] for x in seed_ms]
                return float(np.mean(arr)), float(np.std(arr))

            t_m, _ = _ms("types")
            h_m, _ = _ms("hapax")
            w_m, w_s = _ms("word")
            bi_m, bi_s = _ms("bi")
            c3_m, c3_s = _ms("char3")
            ps_m, ps_s = _ms("ps")
            cm_m, cm_s = _ms("comb")
            au_m, _ = _ms("auc")
            n_pass = sum(1 for x in seed_ms if x["p_bin"] > 0.05)
            print(
                f"  {m_lbl:30s} | {prim_str:>13s} | {t_m:5.0f} | {h_m:5.1f} | "
                f"{w_m:5.1f}±{w_s:3.1f}% | {bi_m:5.1f}±{bi_s:3.1f}% | {c3_m:5.1f}±{c3_s:3.1f}% | "
                f"{ps_m:5.1f}±{ps_s:3.1f}% | {cm_m:5.1f}±{cm_s:4.1f}% ({au_m:.3f}, {n_pass}/3)",
                flush=True,
            )
    finally:
        pool.shutdown()

    # -------------------------------------------------------------------------
    # [PART 4] SIMULTANEOUS STRUCTURAL/PHYSICAL FIDELITY & BEFORE/AFTER AUDIT
    # -------------------------------------------------------------------------
    print("\n" + "=" * 116)
    print("[PART 4] SIMULTANEOUS STRUCTURAL & PHYSICAL FIDELITY AUDIT (SEED 0 OOF, STRICT 7-FRAME BIFOLIO)")
    print("=" * 116, flush=True)

    p4_targets = [
        ("REAL Voynich (P_body 204f)",     body_lines),
        ("C11c-TrainRho (Full ~2k)",       seed0_oof_store["C11c-TrainRho (Full ~2k)"]),
        ("C12-Chain (K=200, B=65) [v8]",   seed0_oof_store["C12-Chain (K=200, B=65) [v8]"]),
        ("C12v2-Tmpl (K=50,B=75,T=80)",    seed0_oof_store["C12v2-Tmpl (K=50,B=75,T=80)"]),
        ("C12v2-Tmpl (K=200,B=75,T=80)",   seed0_oof_store["C12v2-Tmpl (K=200,B=75,T=80)"]),
    ]

    print(
        f"  {'Model':30s} | {'Types':>5s} | {'Hpx%':>5s} | {'Heaps':>5s} | {'k=1 Lev1(Cr)':>13s} | "
        f"{'Aft 1stG':>8s} | {'Aft o+G':>7s} | {'Bef<=3':>6s} | {'7-Frame Same/Adj/Oth (Z, p)':>32s}"
    )
    print("  " + "-" * 134)
    for m_lbl, clines in p4_targets:
        aw = [w for ln in clines for w in ln["words"]]
        wc = Counter(aw)
        hpx = 100.0 * sum(1 for c in wc.values() if c == 1) / len(wc)
        h_beta = compute_heaps_beta(aw)
        r_pb = v70.eval_deconfounded_paragraph_boundary(clines, max_lag=1)[1]
        s_lv, c_lv = r_pb["nonid_lev1"][0], r_pb["nonid_lev1"][1]
        b_gal, o_gal, b_le3, _ = v80.eval_drawing_edges(clines)
        d_s, d_a, d_o, z_b, p_b, _ = v80.eval_strict7_bifolio_z(clines, folios, folio_order, n_perms=2000, seed=SEED)
        print(
            f"  {m_lbl:30s} | {len(wc):5d} | {hpx:5.1f} | {h_beta:5.3f} | {s_lv:4.2f}%({c_lv:4.2f}%) | "
            f"{b_gal:7.2f}% | {o_gal:6.2f}% | {b_le3:5.1f}% | {d_s:.3f}/{d_a:.3f}/{d_o:.3f} (Z={z_b:+5.2f}, p={p_b:.4f})",
            flush=True,
        )

    # [4.2] Before vs After Residual Feature Closure Audit
    v2_c3 = _count_c3(seed0_oof_store["C12v2-Tmpl (K=200,B=75,T=80)"])
    v2_bi = _count_bi(seed0_oof_store["C12v2-Tmpl (K=200,B=75,T=80)"])
    print("\n  [4.2] Before/After Residual Closure Audit (`REAL` vs `C11c` vs `C12-Base` vs `C12v2-Tmpl(K=200,B=75,T=80)`):")
    print(f"  {'Feature (Category)':30s} | {'REAL':>6s} | {'C11c':>6s} | {'C12-Base':>8s} | {'C12v2-Tmpl':>10s}")
    print("  " + "-" * 72)
    audit_c3 = [
        ("cfh   [M1 rare part]", "cfh"),
        ("eeb   [M1 rare part]", "eeb"),
        ("im$   [M1 rare part]", "im$"),
        ("iii   [M1 rare part]", "iii"),
        ("^op   [M2 compound stem]", "^op"),
        ("oee   [M2 compound stem]", "oee"),
        ("eeo   [M2 compound stem]", "eeo"),
        ("aai   [M3 boundary collision]", "aai"),
        ("^st   [M3 echo/junc leak]", "^st"),
        ("^dt   [M3 echo/junc leak]", "^dt"),
        ("hoy   [M3 suffix excess]", "hoy"),
    ]
    for lbl, g in audit_c3:
        print(f"  {lbl:30s} | {r_c3[g]:6d} | {c11_c3[g]:6d} | {b12_c3[g]:8d} | {v2_c3[g]:10d}")
    audit_bi = [
        ("bi:s_aiin       [M4 under]", "bi:s_aiin"),
        ("bi:daiin_cthy   [M4 under]", "bi:daiin_cthy"),
        ("bi:ol_chedy     [M4 under]", "bi:ol_chedy"),
        ("bi:daiin_daiin  [M4 over]", "bi:daiin_daiin"),
    ]
    for lbl, b in audit_bi:
        print(f"  {lbl:30s} | {r_bi[b]:6d} | {c11_bi[b]:6d} | {b12_bi[b]:8d} | {v2_bi[b]:10d}")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256, f"ZL3b-n.txt post-hash mismatch: {sha_post}"
    print("\n" + "=" * 116)
    print(f"ZL3b-n.txt SHA-256 (Post): {sha_post} (100% READ-ONLY VERIFIED)")
    print(f"Total Elapsed Time       : {time.time() - t0:.1f}s")
    print("=" * 116)


if __name__ == "__main__":
    main()
