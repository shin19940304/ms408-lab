#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Phase v8.0 Analysis Script:
Human Cognitive Memory Budget & Compact Part-Assembly Model (`C12-ChainParts`)
==============================================================================

Central Scientific Question (raised by Phase v7.3r Carbon Peer Review [AUDIT 3.3]):
  Conventional word-memorizing zero-meaning models (`C11b-Wave` / `C11c-TrainRho`) reach
  unseen-quire coin-flip (`~52.3%-52.7%` word accuracy), yet restricting their memorized
  word table to `Top-100 / Top-300` words per stratum degrades combined accuracy to
  `80.6% / 76.0%`. Did a 15th-century scribe really memorize 800-2,000 pseudo-words,
  or can a compact inventory of dozens of morphological parts (`Prefix + Core-Atom Chain + Suffix`)
  combined with paragraph-local 1-edit echo, drawing-first collision buffering, and
  TRAIN-estimated 4-page bifolio waves reproduce the manuscript's statistical and
  codicological signatures?

Strict Compliance with AGENTS.md & v7.3r Peer-Review Standards:
  1. Strictly read-only on `ZL3b-n.txt` (SHA-256 verified before and after execution).
  2. Zero hardcoded wave magic numbers: `(rho_sheet, rho_inter)` estimated strictly from
     `TRAIN` quires via binomial-noise disattenuation (`aud73.estimate_disattenuated_bifolio_rhos_from_train`).
  3. Strict 7-frame morphological vector (`vec7_strict_frames`: separating `-ey/-eey` from
     strict `pure -y`).
  4. Multi-seed Quire-Disjoint `GroupKFold(5)` evaluation (`3` independent seeds from `SEED=42`,
     reporting `mean +/- SD` across `word / bi / char3 / (pref,suf) / combined`).
  5. Active poison-canary zero-leakage verification (`100.000%` bit-identical token output
     when all held-out test words are overwritten with `"zzzzz"`).
  6. Zero reliance on any retracted hypothesis.

4-Part Verification Suite:
  [PART 0] Corpus Provenance, SHA-256 Check & Active Poison-Canary Zero-Leakage Proof
  [PART 1] Minimal Morphological Part Decomposition & Out-of-Quire Coverage Curve (3-Slot vs
           Atom-Chain, Overall & By Scribe 1/2/3, strictly fitted on TRAIN quires)
  [PART 2] Cognitive-Budget Pareto Frontier: Word-Memorization (`Memo-Top100/300/800/Full`) vs
           Compact Part-Assembly (`C12-Chain`, `K=0, 30, 50, 100, 200` staples x `B=30, 50, 65`
           parts, ZERO `char4` fallback) across 3-seed Quire-Disjoint `GKF(5)`
  [PART 3] Simultaneous Structural & Physical Fidelity Audit (`Types`, `Hapax%`, `Heaps beta`,
           `k=1 Lev==1` SAME vs CROSS `<%>` reset, `<->` bare-gallows avoidance & `<->` left
           shortening, Strict 7-Frame non-center bifolio cohesion `Within-Quire Z` & `p`)
  [PART 4] Scribe 1-5 Part-Inventory vs Recipe-Proportion Diagnostic

Single reproducible script -> `logs/run_v8_0_compact_part_assembly.log`
"""

from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.spatial.distance import jensenshannon
from scipy.stats import binomtest
import sklearn
from sklearn.model_selection import GroupKFold, KFold

from analyze_core_mi_anatomy import get_core
from analyze_v4_7_audit_and_mechanism import evaluate_corpus_v47
from analyze_v5_6_leakfree_c8_and_audit import eval_logreg_from_splits, group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_0_residual_cluster_and_topic_gate as v70
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v7_3_codicology_and_production_order as v73
import audit_v7_3_carbon_review as aud73
from benchmark_route_b_v2 import compute_heaps_beta, decompose_pcs
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"

# Identical 3-seed schedule to Phase v7.3r Carbon Peer Review (Seed 0 = v7.1/v7.2/v7.3 canonical)
THREE_SEEDS = [
    (SEED + 1400, SEED + 5000, 520),  # Seed 0 (canonical)
    (SEED + 1900, SEED + 5200, 820),  # Seed 1
    (SEED + 2400, SEED + 5400, 520),  # Seed 2
]

# Minimal Voynich core syllable/glyph atoms (greedy longest-match segmentation of canonical Core)
CORE_ATOMS = [
    "ckh", "cth", "cph", "cfh", "ch", "sh", "ee", "eo", "oa", "ai", "ii",
    "k", "t", "p", "f", "e", "o", "a", "d", "l", "r", "s", "i", "n", "m", "y",
    "q", "c", "h", "g", "x", "v", "u", "b", "z",
]

# Slot-entry budgets (nP + nM + nS == B_parts)
CHAIN_BUDGETS = {
    30: (7, 13, 10),
    50: (7, 18, 25),
    65: (7, 25, 33),
    70: (7, 30, 33),
}

# 3-slot fixed budgets (nP + nC + nS == B_parts) for PART 1 comparison
SLOT3_BUDGETS = {
    30: (7, 13, 10),
    50: (7, 23, 20),
    80: (7, 45, 28),
    120: (7, 80, 33),
}


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def seg_core_atoms(c: str) -> tuple[str, ...]:
    out = []
    i = 0
    lc = len(c)
    while i < lc:
        matched = False
        for a in CORE_ATOMS:
            if c.startswith(a, i):
                out.append(a)
                i += len(a)
                matched = True
                break
        if not matched:
            out.append(c[i])
            i += 1
    return tuple(out)


@lru_cache(maxsize=None)
def decompose_chain(w: str) -> tuple[str, tuple[str, ...], str]:
    p, c, s = decompose_pcs(w)
    return p, seg_core_atoms(c), s


def _prev_end_cat(prev_w: str | None) -> str:
    if not prev_w:
        return "none"
    if prev_w.endswith("y"):
        return "y"
    if prev_w.endswith("in"):
        return "in"
    if len(prev_w) >= 2 and prev_w[-2:] in ("ol", "or", "al", "ar"):
        return "lr"
    return "oth"


def _norm_counter(cnt: Counter):
    if not cnt:
        return (), ()
    ks = tuple(cnt.keys())
    tot = float(sum(cnt.values()))
    ps = tuple(cnt[k] / tot for k in ks)
    return ks, ps


def _sample_arr(ks, ps, rng):
    n = len(ks)
    if n == 1:
        return ks[0]
    r = rng.random() * sum(ps)
    acc = 0.0
    for i in range(n):
        acc += ps[i]
        if r <= acc:
            return ks[i]
    return ks[-1]


def _sample_norm(ks, ps, rng):
    """Fast sampling when `ps` is already normalized to sum to 1.0."""
    n = len(ks)
    if n == 1:
        return ks[0]
    r = rng.random()
    acc = 0.0
    for i in range(n):
        acc += ps[i]
        if r <= acc:
            return ks[i]
    return ks[-1]


# =============================================================================
# COMPACT PART-ASSEMBLY GENERATOR (`C12-ChainParts`, ZERO `char4` FALLBACK)
# =============================================================================
_C12_SG_CACHE: dict = {}


def build_c12_chain_params(train_lines: list[dict], k_lex: int, b_parts: int) -> dict:
    """
    Strictly TRAIN-only parameter builder for `C12-ChainParts(K=k_lex, B=b_parts)`.
    - Memorizes at most `k_lex` most frequent words of this TRAIN stratum (`k_lex=0` => ZERO words).
    - Keeps strictly at most `b_parts` slot entries `(nP + nM + nS)` for `Prefix + CoreAtom-Chain + Suffix`.
    - Uses ZERO `char4` character-ngram fallback and ZERO held-out test information.
    """
    if train_lines:
        ckey = (
            k_lex,
            b_parts,
            len(train_lines),
            tuple((ln["folio"], ln["locus_id"], ln["words"][0] if ln["words"] else "") for ln in train_lines),
        )
        cached = _C12_SG_CACHE.get(ckey)
        if cached is not None:
            return cached
    else:
        ckey = None
    nP, nM, nS = CHAIN_BUDGETS[b_parts]
    all_words = [w for ln in train_lines for w in ln["words"]]
    wc_all = Counter(all_words)

    lex_set = {w for w, _ in wc_all.most_common(k_lex)} if k_lex > 0 else set()

    p_cnt, m_cnt, s_cnt = Counter(), Counter(), Counter()
    for w, cnt in wc_all.items():
        p, ms, s = decompose_chain(w)
        p_cnt[p] += cnt
        for a in ms:
            m_cnt[a] += cnt
        s_cnt[s] += cnt

    allow_P = {k for k, _ in p_cnt.most_common(nP)}
    allow_M = {k for k, _ in m_cnt.most_common(nM)}
    allow_S = {k for k, _ in s_cnt.most_common(nS)}
    allow_P.add("")
    allow_S.add("")

    slot_lex_cnt = defaultdict(Counter)
    slot_tot_cnt = Counter()

    # Prefix conditioned on (slot, prev_end_cat) -> backoff (slot)
    slot_pe_p_cnt = defaultdict(Counter)
    slot_p_cnt = defaultdict(Counter)

    # Core-atom chain transitions
    m3_slot_cnt = defaultdict(Counter)
    m3_cnt = defaultdict(Counter)
    m2_cnt = defaultdict(Counter)
    m1_cnt = defaultdict(Counter)

    # Suffix transitions (preserving slot boundary constraints such as pend_last `-m` and before_fig)
    s_spml_cnt = defaultdict(Counter)
    s_spm_cnt = defaultdict(Counter)
    s_pml_cnt = defaultdict(Counter)
    s_pm_cnt = defaultdict(Counter)
    s_sm_cnt = defaultdict(Counter)
    s_sp_cnt = defaultdict(Counter)
    s_slot_cnt = defaultdict(Counter)

    # Core-to-core transitions among allowed M (first core atom -> next word's first core atom)
    m1_trans = defaultdict(Counter)
    m1_marg = Counter()

    # Staple-to-staple fast bigrams (strictly when BOTH words are inside `lex_set`)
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

            pe_cat = _prev_end_cat(ws[j - 1] if (j > 0 and j not in aft_s) else None)
            slot_tot_cnt[slot] += 1

            if w in lex_set:
                slot_lex_cnt[slot][w] += 1
                if j > 0 and j not in aft_s and ws[j - 1] in lex_set:
                    bpos = "after_start" if j == 1 else ("end" if j == L - 1 else "mid")
                    bi_cnt[bpos][ws[j - 1]][w] += 1
            if j > 0 and j not in aft_s and ws[j - 1] in lex_set:
                bpos = "after_start" if j == 1 else ("end" if j == L - 1 else "mid")
                bi_prev_tot[bpos][ws[j - 1]] += 1

            p, ms, s = decompose_chain(w)
            if p in allow_P and s in allow_S and all(a in allow_M for a in ms):
                if k_lex == 0 or w not in lex_set:
                    slot_pe_p_cnt[(slot, pe_cat)][p] += 1
                    slot_p_cnt[slot][p] += 1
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

            m0 = ms[0] if ms else ""
            if m0 in allow_M:
                m1_marg[m0] += 1
                if j > 0 and j not in aft_s and prev_m0 in allow_M:
                    m1_trans[prev_m0][m0] += 1
                prev_m0 = m0
            else:
                prev_m0 = None

    # Normalize staple tables
    lex_tables = {}
    p_use_lex = {}
    for slot, tot in slot_tot_cnt.items():
        lc = slot_lex_cnt[slot]
        l_tot = sum(lc.values())
        p_use_lex[slot] = l_tot / tot if tot > 0 else 0.0
        if l_tot > 0:
            ws_l = sorted(lc.keys())
            ps_l = np.array([lc[w] / l_tot for w in ws_l], dtype=np.float64)
            m0s_l = [decompose_chain(w)[1][0] if decompose_chain(w)[1] else "" for w in ws_l]
            lex_tables[slot] = {
                "words": ws_l,
                "probs": ps_l,
                "m0s": m0s_l,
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
                if tot_prev < 8:
                    continue
                kept = [(w2, c) for w2, c in nxt_c.items() if c >= 3]
                if not kept:
                    continue
                s_c = sum(c for _, c in kept)
                pt = min(0.38, 0.58 * (s_c / tot_prev))
                ks = [w2 for w2, _ in kept]
                cs = tuple(np.cumsum([c / s_c for _, c in kept]).tolist())
                nb[pw] = (pt, ks, cs)
            fast_bi[bpos] = nb

    m1_tot = float(sum(m1_marg.values())) or 1.0
    m1_trans_ratio = {}
    for mp, nxt_c in m1_trans.items():
        tot_p = float(sum(nxt_c.values()))
        if tot_p < 10:
            continue
        rmap = {}
        for mn, cnt in nxt_c.items():
            p_cond = (cnt + 0.5) / (tot_p + 0.5 * len(allow_M))
            p_base = m1_marg[mn] / m1_tot
            if p_base > 0:
                rmap[mn] = min(3.5, max(0.25, p_cond / p_base))
        m1_trans_ratio[mp] = rmap

    # Slot-level `-m` suffix ratio (preserves line/paragraph-final `-m` and forbids interior `-m` bleed)
    slot_m_rate = {}
    for slot, sc in s_slot_cnt.items():
        tot_s = float(sum(sc.values())) or 1.0
        slot_m_rate[slot] = sum(v for k, v in sc.items() if k.endswith("m")) / tot_s

    res = {
        "k_lex": k_lex,
        "b_parts": b_parts,
        "allow_P": allow_P,
        "allow_M": allow_M,
        "allow_S": allow_S,
        "lex_tables": lex_tables,
        "p_use_lex": p_use_lex,
        "fast_bi": fast_bi,
        "m1_trans_ratio": m1_trans_ratio,
        "slot_m_rate": slot_m_rate,
        "d_slot_pe_p": {k: _norm_counter(v) for k, v in slot_pe_p_cnt.items() if sum(v.values()) >= 12},
        "d_slot_p": {k: _norm_counter(v) for k, v in slot_p_cnt.items()},
        "d_m3_slot": {k: _norm_counter(v) for k, v in m3_slot_cnt.items() if sum(v.values()) >= 4},
        "d_m3": {k: _norm_counter(v) for k, v in m3_cnt.items() if sum(v.values()) >= 3},
        "d_m2": {k: _norm_counter(v) for k, v in m2_cnt.items() if sum(v.values()) >= 2},
        "d_m1": {k: _norm_counter(v) for k, v in m1_cnt.items()},
        "d_s_spml": {k: _norm_counter(v) for k, v in s_spml_cnt.items() if sum(v.values()) >= 4},
        "d_s_spm": {k: _norm_counter(v) for k, v in s_spm_cnt.items() if sum(v.values()) >= 4},
        "d_s_pml": {k: _norm_counter(v) for k, v in s_pml_cnt.items() if sum(v.values()) >= 3},
        "d_s_pm": {k: _norm_counter(v) for k, v in s_pm_cnt.items() if sum(v.values()) >= 2},
        "d_s_sm": {k: _norm_counter(v) for k, v in s_sm_cnt.items() if sum(v.values()) >= 3},
        "d_s_sp": {k: _norm_counter(v) for k, v in s_sp_cnt.items() if sum(v.values()) >= 3},
        "d_s_slot": {k: _norm_counter(v) for k, v in s_slot_cnt.items()},
        "g_p": _norm_counter(Counter({k: v for k, v in p_cnt.items() if k in allow_P})),
        "g_m": _norm_counter(Counter({k: v for k, v in m_cnt.items() if k in allow_M})),
        "g_s": _norm_counter(Counter({k: v for k, v in s_cnt.items() if k in allow_S})),
        "wave_params": v72._estimate_train_wave_params(train_lines),
        "top_m0s": [c for c, _ in m1_marg.most_common(12)],
    }
    if ckey is not None:
        _C12_SG_CACHE[ckey] = res
    return res


def _part_echo_chain(bw: str, sg: dict, slot: str, rng) -> str | None:
    """
    Pure part-level 1-edit echo within the same `<%>` paragraph (ZERO `char4`, ZERO full lexicon):
    swaps 1 single-char prefix, 1 similar core glyph, or 1 adjacent-length suffix inside the
    allowed compact part inventory so `Levenshtein(bw, cand) == 1`.
    """
    p, ms, s = decompose_chain(bw)
    cands = []
    if slot != "after_fig":
        for np_ in ("", "o", "d", "y", "l", "s"):
            if np_ != p and np_ in sg["allow_P"] and abs(len(np_) - len(p)) <= 1:
                w2 = np_ + "".join(ms) + s
                if w2 and w2 != bw and v70.is_lev1_cached(bw, w2):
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
                    cands.append(w2)
    allow_m_end = slot in ("pend_last", "reg_end_y", "reg_end_ny")
    for ns_ in sg["allow_S"]:
        if ns_ != s and abs(len(ns_) - len(s)) <= 1:
            if not allow_m_end and ns_.endswith("m"):
                continue
            w2 = p + "".join(ms) + ns_
            if w2 and w2 != bw and v70.is_lev1_cached(bw, w2):
                cands.append(w2)
    if not cands:
        return None
    w_pick = cands[int(rng.integers(0, len(cands)))]
    if slot == "after_fig" and w_pick[0] in "tkpf":
        return None
    return w_pick


def gen_c12_chain_folio(sg: dict, folio_lines: list[dict], seed: int, wave_mults: dict) -> list[dict]:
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

    def assemble_word(slot: str, prev_m0: str | None, pe_cat: str) -> tuple[str, str]:
        # 1. Prefix part
        ks_p, ps_p_t = sg["d_slot_pe_p"].get((slot, pe_cat)) or sg["d_slot_p"].get(slot) or sg["g_p"]
        ps_p = [
            ps_p_t[i] * wave_mults.get(
                "pf:qo" if pk == "qo" else ("pf:o" if pk == "o" else ("pf:cor" if pk in ("d", "s", "l", "r", "y") else "pf:bare")),
                1.0,
            )
            for i, pk in enumerate(ks_p)
        ]
        p = _sample_arr(ks_p, ps_p, rng)

        # 2. Core-atom chain
        ms = []
        prev2, prev1 = "^0", "^"
        rmap = sg["m1_trans_ratio"].get(prev_m0) if prev_m0 else None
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
                    if "ch" in ak:
                        m *= wave_mults.get("bn:ch", 1.0)
                    elif "sh" in ak:
                        m *= wave_mults.get("bn:sh", 1.0)
                    if p == "o" and ak in ("k", "t"):
                        m *= wave_mults.get("pf:okot", 1.0)
                    elif p == "" and ak in ("ch", "sh"):
                        m *= wave_mults.get("pf:chsh", 1.0)
                    ps_a[i] *= m
                a = _sample_arr(ks_a, ps_a, rng)
            else:
                a = _sample_norm(ks_a, ps_a_t, rng)
            if a == "<E>":
                break
            ms.append(a)
            prev2, prev1 = prev1, a
            if len(p) + sum(len(x) for x in ms) >= 8:
                break

        # 3. Suffix part (preserving slot `-m` discipline when backing off)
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
        for i, sk in enumerate(ks_s):
            stag = v72._suf_tag("x" + sk) if sk else "sf:0"
            m_w = wave_mults.get(stag, 1.0)
            if not used_slot_s and sk.endswith("m"):
                if not is_end_slot:
                    m_w *= 0.08
                else:
                    m_w *= 2.0
            ps_s[i] *= m_w
        s = _sample_arr(ks_s, ps_s, rng)

        w = p + "".join(ms) + s
        if not w:
            w = "ol"
        # Physical drawing-first bare-gallows avoidance right of `<->`
        if slot == "after_fig" and w[0] in "tkpf":
            w = "o" + w
        return w, (ms[0] if ms else "")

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
            pe_cat = _prev_end_cat(prev_w if (j > 0 and j not in aft_set) else None)

            if sg["k_lex"] > 0 and j > 0 and j not in aft_set:
                bpos = "after_start" if j == 1 else ("end" if j == L - 1 else "mid")
                bm = sg["fast_bi"].get(bpos, {})
                if prev_w in bm:
                    pt, bks, bcs = bm[prev_w]
                    if rng.random() < pt:
                        w = bks[min(len(bks) - 1, bisect_right(bcs, rng.random()))]
                        ms0 = decompose_chain(w)[1]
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
                        cand = _part_echo_chain(bw, sg, slot, rng)
                        if cand is not None and cand != prev_w:
                            ms0 = decompose_chain(cand)[1]
                            return cand, (ms0[0] if ms0 else "")
                if sg["k_lex"] > 0 and slot in lex_base_probs and rng.random() < sg["p_use_lex"].get(slot, 0.0):
                    tbl = sg["lex_tables"][slot]
                    probs = lex_base_probs[slot].copy()
                    if loc_m or (m0_prev and j > 0 and j not in aft_set):
                        rmap = sg["m1_trans_ratio"].get(m0_prev) if (m0_prev and j > 0 and j not in aft_set) else None
                        for i_w, m0w in enumerate(tbl["m0s"]):
                            if m0w in loc_m:
                                probs[i_w] *= (1.0 + loc_a * loc_m[m0w])
                            if rmap and m0w in rmap:
                                probs[i_w] *= ((1.0 - core_mix) + core_mix * rmap[m0w])
                    w = _sample_arr(tbl["words"], probs, rng)
                    if slot == "after_fig" and w[0] in "tkpf":
                        w = "o" + w
                    ms0 = decompose_chain(w)[1]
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


def fit_and_gen_c12_chain(
    tr_lines: list[dict],
    te_lines: list[dict],
    folios_meta: dict,
    k_lex: int,
    b_parts: int,
    seed_te: int,
    min_lines: int = 40,
) -> tuple[list[dict], float, float]:
    """Fit strictly on `tr_lines` (incl. disattenuated bifolio rhos) and generate `te_lines`."""
    rho_sheet, rho_inter = aud73.estimate_disattenuated_bifolio_rhos_from_train(tr_lines, folios_meta)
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
                c_pri[pk] = build_c12_chain_params(by_pri[pk], k_lex, b_parts)
            return c_pri[pk]
        if len(by_hl.get(hlk, ())) >= min_lines:
            if hlk not in c_hl:
                c_hl[hlk] = build_c12_chain_params(by_hl[hlk], k_lex, b_parts)
            return c_hl[hlk]
        lk = ln0["lang"]
        if lk and len(by_l.get(lk, ())) >= min_lines:
            if lk not in c_l:
                c_l[lk] = build_c12_chain_params(by_l[lk], k_lex, b_parts)
            return c_l[lk]
        if "ALL" not in c_all:
            c_all["ALL"] = build_c12_chain_params(tr_lines, k_lex, b_parts)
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
        gen_by_f[f] = gen_c12_chain_folio(sg, fls, seed=seed_te * 1009 + idx_f, wave_mults=wave_mults)

    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return out, rho_sheet, rho_inter


# =============================================================================
# PARALLEL FOLD WORKERS FOR PART 2 (3-SEED GKF(5))
# =============================================================================
def _worker_eval_splits(task):
    sp_all, oof_l = task
    aw = [w for ln in oof_l for w in ln["words"]]
    wc = Counter(aw)
    hpx = 100.0 * sum(1 for c in wc.values() if c == 1) / len(wc)
    dw = eval_logreg_from_splits(sp_all, "word", SEED)[0]
    db = eval_logreg_from_splits(sp_all, "word_bigram", SEED)[0]
    dc3 = eval_logreg_from_splits(sp_all, "char3", SEED)[0]
    dps = v70.eval_family_logreg(sp_all, "slot_morph", SEED)[0]
    dm, auc_m, _, _ = eval_logreg_from_splits(sp_all, "combined", SEED)
    n_tot = sum(len(te) for _, te in sp_all)
    n_ok = int(round(dm / 100.0 * n_tot))
    p_bin = binomtest(n_ok, n_tot, 0.5).pvalue
    return {
        "types": len(wc),
        "hapax": hpx,
        "word": dw,
        "bi": db,
        "char3": dc3,
        "ps": dps,
        "comb": dm,
        "auc": auc_m,
        "p_bin": p_bin,
    }


def _worker_c12_fold(task):
    sp_i, tr_fols, te_fols, body_lines, folios_meta, k_lex, b_parts, base_te, base_in, in_rs = task
    tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_fols)]
    te_l = [ln for ln in body_lines if ln["folio"] in set(te_fols)]
    syn_te, rs, ri = fit_and_gen_c12_chain(tr_l, te_l, folios_meta, k_lex, b_parts, seed_te=base_te + sp_i * 29)
    ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
    syn_tr_cf = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_fols)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_fols[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_fols[j] for j in ival_i}]
        s_in, _, _ = fit_and_gen_c12_chain(
            itr_l, ival_l, folios_meta, k_lex, b_parts, seed_te=base_in + sp_i * 97 + isp_i * 13
        )
        syn_tr_cf.extend(s_in)
    return tr_fols, te_fols, syn_tr_cf, syn_te, rs, ri


def _worker_memo_topk_fold(task):
    sp_i, tr_fols, te_fols, body_lines, top_k, base_te, base_in, in_rs = task
    tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_fols)]
    te_l = [ln for ln in body_lines if ln["folio"] in set(te_fols)]
    syn_te = aud73.fit_and_gen_c11b_topk(tr_l, te_l, top_k, seed_te=base_te + sp_i * 29)
    ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
    syn_tr_cf = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_fols)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_fols[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_fols[j] for j in ival_i}]
        syn_tr_cf.extend(
            aud73.fit_and_gen_c11b_topk(itr_l, ival_l, top_k, seed_te=base_in + sp_i * 97 + isp_i * 13)
        )
    return tr_fols, te_fols, syn_tr_cf, syn_te


# =============================================================================
# STRICT 7-FRAME NON-CENTER BIFOLIO COHESION TEST (PART 3)
# =============================================================================
def eval_strict7_bifolio_z(lines: list[dict], folios: dict, folio_order: list[str], n_perms: int = 5000, seed: int = SEED):
    """Exact within-quire, within-scribe non-center conjoint bifolio test using `vec7_strict_frames`."""
    f_words = defaultdict(list)
    for ln in lines:
        f_words[ln["folio"]].extend(ln["words"])

    by_q = defaultdict(list)
    for f in folio_order:
        by_q[folios[f]["quire"]].append(folios[f])

    q_leaves = defaultdict(list)
    all_vecs = []
    for q, ms in by_q.items():
        l_ws = defaultdict(list)
        l_meta = {}
        l_ord = []
        for m in ms:
            lb = v73.leaf_base(m["folio"])
            if lb not in l_ord:
                l_ord.append(lb)
            if m["hand"] in ("1", "2", "3"):
                if lb in l_meta and l_meta[lb] is not None:
                    if l_meta[lb]["hand"] != m["hand"] or l_meta[lb]["lang"] != m["lang"]:
                        l_meta[lb] = None
                elif lb not in l_meta:
                    l_meta[lb] = m
                l_ws[lb].extend(f_words[m["folio"]])
        pos_map = {lb: i for i, lb in enumerate(l_ord)}
        for lb in l_ord:
            if l_meta.get(lb) is not None and len(l_ws[lb]) >= 25:
                v = aud73.vec7_strict_frames(l_ws[lb])
                q_leaves[q].append([lb, pos_map[lb], l_meta[lb]["bifolio"], l_meta[lb]["hand"], v])
                all_vecs.append(v)

    sd = np.std(np.array(all_vecs), axis=0) + 1e-9
    for q in q_leaves:
        for item in q_leaves[q]:
            item[4] = item[4] / sd

    valid_blocks = []
    d_same, d_adj, d_oth = [], [], []
    for q, lvs in q_leaves.items():
        by_h = defaultdict(list)
        for item in lvs:
            by_h[item[3]].append(item)
        for h, hlvs in by_h.items():
            if len(hlvs) < 4:
                continue
            mat = np.array([x[4] for x in hlvs])
            n_lv = len(hlvs)
            dmat = np.zeros((n_lv, n_lv))
            for i in range(n_lv):
                for j in range(i + 1, n_lv):
                    d = float(np.linalg.norm(mat[i] - mat[j]))
                    dmat[i, j] = dmat[j, i] = d
            bifs = [x[2] for x in hlvs]
            poss = [x[1] for x in hlvs]
            nc_pairs = [
                (i, j) for i in range(n_lv) for j in range(i + 1, n_lv)
                if bifs[i] == bifs[j] and abs(poss[i] - poss[j]) > 1
            ]
            if not nc_pairs:
                continue
            valid_blocks.append((n_lv, dmat, nc_pairs))
            for i in range(n_lv):
                for j in range(i + 1, n_lv):
                    if bifs[i] == bifs[j] and abs(poss[i] - poss[j]) > 1:
                        d_same.append(dmat[i, j])
                    elif bifs[i] != bifs[j] and abs(poss[i] - poss[j]) == 1:
                        d_adj.append(dmat[i, j])
                    elif bifs[i] != bifs[j]:
                        d_oth.append(dmat[i, j])

    obs_same = float(np.mean(d_same))
    rng = np.random.default_rng(seed)
    null_vals = np.empty(n_perms, dtype=float)
    n_pairs_tot = len(d_same)
    for t in range(n_perms):
        acc = 0.0
        for n_lv, dmat, nc_pairs in valid_blocks:
            perm = rng.permutation(n_lv)
            for i, j in nc_pairs:
                acc += dmat[perm[i], perm[j]]
        null_vals[t] = acc / n_pairs_tot
    z_val = float((obs_same - np.mean(null_vals)) / (np.std(null_vals) + 1e-12))
    p_val = float((1 + np.sum(null_vals <= obs_same)) / (n_perms + 1))
    return obs_same, float(np.mean(d_adj)), float(np.mean(d_oth)), z_val, p_val, n_pairs_tot


def eval_drawing_edges(lines: list[dict]) -> tuple[float, float, float, int]:
    """Compute `<->` right-of-gap bare 1st-char `t/k/p/f`%, `o+tkpf`%, and left-of-gap `<=3ch`%."""
    aft_ws, bef_ws = [], []
    for ln in lines:
        ws = ln["words"]
        for j in ln.get("after_fig_idx", set()):
            if 0 <= j < len(ws):
                aft_ws.append(ws[j])
        for j in ln.get("before_fig_idx", set()):
            if 0 <= j < len(ws):
                bef_ws.append(ws[j])
    n_aft = len(aft_ws) or 1
    n_bef = len(bef_ws) or 1
    bare_gal = 100.0 * sum(1 for w in aft_ws if w and w[0] in "tkpf") / n_aft
    o_gal = 100.0 * sum(1 for w in aft_ws if len(w) >= 2 and w[0] == "o" and w[1] in "tkpf") / n_aft
    bef_le3 = 100.0 * sum(1 for w in bef_ws if len(w) <= 3) / n_bef
    return bare_gal, o_gal, bef_le3, len(aft_ws)


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main() -> None:
    t0 = time.time()
    print("=" * 112)
    print("VOYNICH MANUSCRIPT PHASE v8.0: HUMAN COGNITIVE MEMORY LIMIT & COMPACT PART-ASSEMBLY TEST (`C12-ChainParts`)")
    print("=" * 112)
    print(f"Environment : Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Random Seed : SEED = {SEED} | 3-Seed GKF(5) Schedule = {THREE_SEEDS}")
    print()

    # -------------------------------------------------------------------------
    # [PART 0] CORPUS PROVENANCE, SHA-256 & ACTIVE POISON-CANARY LEAKAGE PROOF
    # -------------------------------------------------------------------------
    print("=" * 112)
    print("[PART 0] CORPUS PROVENANCE, SHA-256 READ-ONLY CHECK & ACTIVE POISON-CANARY ZERO-LEAKAGE PROOF")
    print("=" * 112)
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

    # Active Poison-Canary test on Fold 0 (first 6 held-out test folios)
    _, tr0, te0 = quire_folds[0]
    te0_sub = set(te0[:6])
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr0)]
    te_l0 = [ln for ln in body_lines if ln["folio"] in te0_sub]
    te_l0_poison = [
        {**ln, "words": ["zzzzz"] * len(ln["words"]), "cores": ["zzzzz"] * len(ln["words"]), "raw": "POISON_CANARY"}
        for ln in te_l0
    ]
    for m_name, k_l, b_p in [("C12-Chain(K=0, B=65)", 0, 65), ("C12-Chain(K=50, B=65)", 50, 65)]:
        g_clean, rs_c, ri_c = fit_and_gen_c12_chain(tr_l0, te_l0, folios, k_l, b_p, seed_te=SEED + 1400)
        g_pois, rs_p, ri_p = fit_and_gen_c12_chain(tr_l0, te_l0_poison, folios, k_l, b_p, seed_te=SEED + 1400)
        c_clean = [w for ln in g_clean for w in ln["words"]]
        c_pois = [w for ln in g_pois for w in ln["words"]]
        assert c_clean == c_pois and "zzzzz" not in c_pois and rs_c == rs_p and ri_c == ri_p
        print(
            f"  [0.2] Active Poison-Canary `{m_name:22s}`: {len(c_clean)}/{len(c_clean)} tokens 100.000% bit-identical "
            f"(rho_s={rs_c:.3f}, rho_i={ri_c:.3f}, ZERO leakage)",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # [PART 1] MINIMAL PART DECOMPOSITION & OUT-OF-QUIRE COVERAGE CURVE
    # -------------------------------------------------------------------------
    print("\n" + "=" * 112)
    print("[PART 1] MINIMAL MORPHOLOGICAL PART DECOMPOSITION & OUT-OF-QUIRE COVERAGE CURVE (STRICT TRAIN -> TEST)")
    print("=" * 112)

    # 1.1 Compare 3-Slot Fixed (`P + C + S`) vs Core-Atom Chain (`P + M* + S`) on Quire-Disjoint OOF
    print("  [1.1] Quire-Disjoint OOF Coverage: 3-Slot Fixed (`P+C+S`) vs Atom-Chain (`P+M*+S`) [ALL 204 Folios]:")
    print(f"  {'Decomposition Scheme':34s} | {'SlotBudget':>10s} | {'UniqParts':>9s} | {'OOF TokCov%':>11s} | {'OOF TypeCov%':>12s} | {'+Top30 Tok%':>11s} | {'+Top50 Tok%':>11s}")
    print("  " + "-" * 110)

    for b_tot, (nP, nC, nS) in SLOT3_BUDGETS.items():
        tok_hit = tok_tot = tok_hit30 = tok_hit50 = 0
        typ_hit = typ_tot = 0
        uniq_counts = []
        for _, tr_f, te_f in quire_folds:
            tr_ws = [w for ln in body_lines if ln["folio"] in set(tr_f) for w in ln["words"]]
            te_ws = [w for ln in body_lines if ln["folio"] in set(te_f) for w in ln["words"]]
            wc_tr = Counter(tr_ws)
            top30 = {w for w, _ in wc_tr.most_common(30)}
            top50 = {w for w, _ in wc_tr.most_common(50)}
            pc, cc, sc = Counter(), Counter(), Counter()
            for w, c in wc_tr.items():
                p, core, s = decompose_pcs(w)
                pc[p] += c
                cc[core] += c
                sc[s] += c
            aP = {k for k, _ in pc.most_common(nP)} | {""}
            aC = {k for k, _ in cc.most_common(nC)}
            aS = {k for k, _ in sc.most_common(nS)} | {""}
            uniq_counts.append(len((aP | aC | aS) - {""}))
            for w in te_ws:
                p, core, s = decompose_pcs(w)
                ok = (p in aP and core in aC and s in aS)
                tok_tot += 1
                if ok:
                    tok_hit += 1
                if ok or w in top30:
                    tok_hit30 += 1
                if ok or w in top50:
                    tok_hit50 += 1
            for w in set(te_ws):
                p, core, s = decompose_pcs(w)
                typ_tot += 1
                if p in aP and core in aC and s in aS:
                    typ_hit += 1
        print(
            f"  {f'3-Slot Fixed ({nP}+{nC}+{nS})':34s} | {b_tot:10d} | {np.mean(uniq_counts):9.1f} | "
            f"{100.0*tok_hit/tok_tot:10.2f}% | {100.0*typ_hit/typ_tot:11.2f}% | "
            f"{100.0*tok_hit30/tok_tot:10.2f}% | {100.0*tok_hit50/tok_tot:10.2f}%"
        )

    for b_tot, (nP, nM, nS) in CHAIN_BUDGETS.items():
        tok_hit = tok_tot = tok_hit30 = tok_hit50 = 0
        typ_hit = typ_tot = 0
        uniq_counts = []
        for _, tr_f, te_f in quire_folds:
            tr_ws = [w for ln in body_lines if ln["folio"] in set(tr_f) for w in ln["words"]]
            te_ws = [w for ln in body_lines if ln["folio"] in set(te_f) for w in ln["words"]]
            wc_tr = Counter(tr_ws)
            top30 = {w for w, _ in wc_tr.most_common(30)}
            top50 = {w for w, _ in wc_tr.most_common(50)}
            pc, mc, sc = Counter(), Counter(), Counter()
            for w, c in wc_tr.items():
                p, ms, s = decompose_chain(w)
                pc[p] += c
                for a in ms:
                    mc[a] += c
                sc[s] += c
            aP = {k for k, _ in pc.most_common(nP)} | {""}
            aM = {k for k, _ in mc.most_common(nM)}
            aS = {k for k, _ in sc.most_common(nS)} | {""}
            uniq_counts.append(len((aP | aM | aS) - {""}))
            for w in te_ws:
                p, ms, s = decompose_chain(w)
                ok = (p in aP and s in aS and all(a in aM for a in ms))
                tok_tot += 1
                if ok:
                    tok_hit += 1
                if ok or w in top30:
                    tok_hit30 += 1
                if ok or w in top50:
                    tok_hit50 += 1
            for w in set(te_ws):
                p, ms, s = decompose_chain(w)
                typ_tot += 1
                if p in aP and s in aS and all(a in aM for a in ms):
                    typ_hit += 1
        print(
            f"  {f'Atom-Chain ({nP}+{nM}+{nS})':34s} | {b_tot:10d} | {np.mean(uniq_counts):9.1f} | "
            f"{100.0*tok_hit/tok_tot:10.2f}% | {100.0*typ_hit/typ_tot:11.2f}% | "
            f"{100.0*tok_hit30/tok_tot:10.2f}% | {100.0*tok_hit50/tok_tot:10.2f}%"
        )

    # 1.2 By-Scribe (Scribe 1/2/3) OOF Coverage for Atom-Chain budgets
    print("\n  [1.2] By-Scribe Out-of-Quire Atom-Chain Coverage (Trained on TRAIN quires of SAME scribe):")
    print(f"  {'Scribe Stratum':24s} | {'Tokens':>6s} | {'B=30 Tok(Typ)':>15s} | {'B=50 Tok(Typ)':>15s} | {'B=65 Tok(Typ)':>15s} | {'B=70 Tok(Typ)':>15s}")
    print("  " + "-" * 102)
    for s_lbl, h_code in [("Scribe 1 (Herbal/Ph-A)", "1"), ("Scribe 2 (Balneo/H-B)", "2"), ("Scribe 3 (Recipes-B)", "3")]:
        res_cells = []
        s_toks_cnt = sum(len(ln["words"]) for ln in body_lines if ln["hand"] == h_code)
        for b_tot in (30, 50, 65, 70):
            nP, nM, nS = CHAIN_BUDGETS[b_tot]
            th = tt = yh = yt = 0
            for _, tr_f, te_f in quire_folds:
                tr_ws = [w for ln in body_lines if ln["folio"] in set(tr_f) and ln["hand"] == h_code for w in ln["words"]]
                te_ws = [w for ln in body_lines if ln["folio"] in set(te_f) and ln["hand"] == h_code for w in ln["words"]]
                if not te_ws:
                    continue
                if len(tr_ws) < 100:
                    tr_ws = [w for ln in body_lines if ln["folio"] in set(tr_f) for w in ln["words"]]
                pc, mc, sc = Counter(), Counter(), Counter()
                for w, c in Counter(tr_ws).items():
                    p, ms, s = decompose_chain(w)
                    pc[p] += c
                    for a in ms:
                        mc[a] += c
                    sc[s] += c
                aP = {k for k, _ in pc.most_common(nP)} | {""}
                aM = {k for k, _ in mc.most_common(nM)}
                aS = {k for k, _ in sc.most_common(nS)} | {""}
                for w in te_ws:
                    p, ms, s = decompose_chain(w)
                    tt += 1
                    if p in aP and s in aS and all(a in aM for a in ms):
                        th += 1
                for w in set(te_ws):
                    p, ms, s = decompose_chain(w)
                    yt += 1
                    if p in aP and s in aS and all(a in aM for a in ms):
                        yh += 1
            res_cells.append(f"{100.0*th/tt:5.1f}%({100.0*yh/yt:5.1f}%)")
        print(f"  {s_lbl:24s} | {s_toks_cnt:6d} | {res_cells[0]:>15s} | {res_cells[1]:>15s} | {res_cells[2]:>15s} | {res_cells[3]:>15s}")

    # -------------------------------------------------------------------------
    # [PART 2] 3-SEED QUIRE-DISJOINT GKF(5) PARETO FRONTIER (COGNITIVE BUDGET)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 112)
    print("[PART 2] COGNITIVE-BUDGET PARETO FRONTIER: WORD MEMORIZATION vs COMPACT PART ASSEMBLY (3-SEED GKF(5))")
    print("=" * 112, flush=True)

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

    def _eval_splits_metrics(sp_all, oof_l):
        aw = [w for ln in oof_l for w in ln["words"]]
        wc = Counter(aw)
        hpx = 100.0 * sum(1 for c in wc.values() if c == 1) / len(wc)
        dw = eval_logreg_from_splits(sp_all, "word", SEED)[0]
        db = eval_logreg_from_splits(sp_all, "word_bigram", SEED)[0]
        dc3 = eval_logreg_from_splits(sp_all, "char3", SEED)[0]
        dps = v70.eval_family_logreg(sp_all, "slot_morph", SEED)[0]
        dm, auc_m, _, _ = eval_logreg_from_splits(sp_all, "combined", SEED)
        n_tot = sum(len(te) for _, te in sp_all)
        n_ok = int(round(dm / 100.0 * n_tot))
        p_bin = binomtest(n_ok, n_tot, 0.5).pvalue
        return {
            "types": len(wc),
            "hapax": hpx,
            "word": dw,
            "bi": db,
            "char3": dc3,
            "ps": dps,
            "comb": dm,
            "auc": auc_m,
            "p_bin": p_bin,
        }

    # Model roster covering Memo-TopK baselines, C11c-TrainRho (Full), and C12-ChainParts sweep (6 core models)
    model_specs = [
        ("Memo-Top100 (+char4)", "memo", 100, 0, "100w+c4"),
        ("Memo-Top800 (+char4)", "memo", 800, 0, "800w+c4"),
        ("C11c-TrainRho (Full ~2k)", "full", 2000, 0, "~2000w"),
        ("C12-Chain (K=0, B=65)", "c12", 0, 65, "65 (0+65)"),
        ("C12-Chain (K=50, B=65)", "c12", 50, 65, "115 (50+65)"),
        ("C12-Chain (K=200, B=65)", "c12", 200, 65, "265 (200+65)"),
    ]

    print(
        f"  {'Model':26s} | {'Primitives':>12s} | {'Types':>5s} | {'Hpx%':>5s} | "
        f"{'word (±SD)':>12s} | {'bi (±SD)':>12s} | {'char3 (±SD)':>12s} | "
        f"{'(p,s) (±SD)':>12s} | {'combined (±SD, AUC, p>.05)':>27s}"
    )
    print("  " + "-" * 144)

    seed0_oof_store = {}
    pool = ProcessPoolExecutor(max_workers=2)
    try:
        for m_lbl, m_kind, k_val, b_val, prim_str in model_specs:
            all_tasks = []
            for b_te, b_in, in_rs in THREE_SEEDS:
                for sp_i, tr_f, te_f in quire_folds:
                    if m_kind == "memo":
                        all_tasks.append((sp_i, tr_f, te_f, body_lines, k_val, b_te, b_in, in_rs))
                    elif m_kind == "full":
                        all_tasks.append((sp_i, tr_f, te_f, body_lines, folios, b_te, b_in, in_rs))
                    else:
                        all_tasks.append((sp_i, tr_f, te_f, body_lines, folios, k_val, b_val, b_te, b_in, in_rs))
            worker_fn = (
                _worker_memo_topk_fold if m_kind == "memo"
                else (aud73._worker_c11c_trainrho_fold if m_kind == "full" else _worker_c12_fold)
            )
            all_res = list(pool.map(worker_fn, all_tasks))
            eval_tasks = []
            for s_idx in range(len(THREE_SEEDS)):
                res = all_res[s_idx * 5 : (s_idx + 1) * 5]
                sp_all, oof_l = _pack_splits(res)
                if s_idx == 0:
                    seed0_oof_store[m_lbl] = oof_l
                eval_tasks.append((sp_all, oof_l))
            seed_ms = list(pool.map(_worker_eval_splits, eval_tasks))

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
                f"  {m_lbl:26s} | {prim_str:>12s} | {t_m:5.0f} | {h_m:5.1f} | "
                f"{w_m:5.1f}±{w_s:4.1f}% | {bi_m:5.1f}±{bi_s:4.1f}% | {c3_m:5.1f}±{c3_s:4.1f}% | "
                f"{ps_m:5.1f}±{ps_s:4.1f}% | {cm_m:5.1f}±{cm_s:4.1f}% ({au_m:.3f}, {n_pass}/3)",
                flush=True,
            )
    finally:
        pool.shutdown()

    # -------------------------------------------------------------------------
    # [PART 3] SIMULTANEOUS STRUCTURAL & PHYSICAL FIDELITY AUDIT (SEED 0 OOF)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 112)
    print("[PART 3] SIMULTANEOUS STRUCTURAL & PHYSICAL FIDELITY CHECK (CANONICAL SEED 0 OOF, STRICT 7-FRAME BIFOLIO)")
    print("=" * 112, flush=True)

    p3_targets = [
        ("REAL Voynich (P_body 204f)", body_lines),
        ("C11c-TrainRho (Full ~2k)", seed0_oof_store["C11c-TrainRho (Full ~2k)"]),
        ("Memo-Top100 (+char4)", seed0_oof_store["Memo-Top100 (+char4)"]),
        ("C12-Chain (K=0, B=65)", seed0_oof_store["C12-Chain (K=0, B=65)"]),
        ("C12-Chain (K=50, B=65)", seed0_oof_store["C12-Chain (K=50, B=65)"]),
        ("C12-Chain (K=200, B=65)", seed0_oof_store["C12-Chain (K=200, B=65)"]),
    ]

    print(
        f"  {'Model':26s} | {'Types':>5s} | {'Hpx%':>5s} | {'Heaps':>5s} | {'k=1 Lev1(Cr)':>13s} | "
        f"{'Aft 1stG':>8s} | {'Aft o+G':>7s} | {'Bef<=3':>6s} | {'7-Frame Same/Adj/Oth (Z, p)':>32s}"
    )
    print("  " + "-" * 130)
    for m_lbl, clines in p3_targets:
        aw = [w for ln in clines for w in ln["words"]]
        wc = Counter(aw)
        hpx = 100.0 * sum(1 for c in wc.values() if c == 1) / len(wc)
        h_beta = compute_heaps_beta(aw)
        r_pb = v70.eval_deconfounded_paragraph_boundary(clines, max_lag=1)[1]
        s_lv, c_lv = r_pb["nonid_lev1"][0], r_pb["nonid_lev1"][1]
        b_gal, o_gal, b_le3, _ = eval_drawing_edges(clines)
        d_s, d_a, d_o, z_b, p_b, _ = eval_strict7_bifolio_z(clines, folios, folio_order, n_perms=2000, seed=SEED)
        print(
            f"  {m_lbl:26s} | {len(wc):5d} | {hpx:5.1f} | {h_beta:5.3f} | {s_lv:4.2f}%({c_lv:4.2f}%) | "
            f"{b_gal:7.2f}% | {o_gal:6.2f}% | {b_le3:5.1f}% | {d_s:.3f}/{d_a:.3f}/{d_o:.3f} (Z={z_b:+5.2f}, p={p_b:.4f})",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # [PART 4] SCRIBE 1-5 PART INVENTORY vs RECIPE PROPORTION DIAGNOSTIC
    # -------------------------------------------------------------------------
    print("\n" + "=" * 112)
    print("[PART 4] SCRIBE 1-5 PART INVENTORY vs RECIPE PROPORTION DIAGNOSTIC (SHARED CORE TABLE OR SEPARATE TABLES?)")
    print("=" * 112)

    # Build global shared 65-part core table (`7P + 25M + 33S`) across all P_body
    gp_c, gm_c, gs_c = Counter(), Counter(), Counter()
    for ln in body_lines:
        for w in ln["words"]:
            p, ms, s = decompose_chain(w)
            gp_c[p] += 1
            for a in ms:
                gm_c[a] += 1
            gs_c[s] += 1
    shared_P = [k for k, _ in gp_c.most_common(7)]
    shared_M = [k for k, _ in gm_c.most_common(25)]
    shared_S = [k for k, _ in gs_c.most_common(33)]
    shared_P_set, shared_M_set, shared_S_set = set(shared_P), set(shared_M), set(shared_S)

    all_keys_65 = [("P", k) for k in shared_P] + [("M", k) for k in shared_M] + [("S", k) for k in shared_S]
    scribe_vecs = {}
    scribe_top40 = {}

    print("  [4.1] Coverage of Each Scribe (Hands 1-5) by the SINGLE Shared 65-Part Core Table:")
    print(f"  {'Scribe':10s} | {'Tokens':>6s} | {'Types':>5s} | {'Shared65 Tok%':>13s} | {'Shared65 Typ%':>13s} | {'Top-5 Signature Parts (vs MS Mean Lift)':45s}")
    print("  " + "-" * 108)

    # Global part frequency vector for lift calculation
    g_tot_parts = Counter()
    for ln in body_lines:
        for w in ln["words"]:
            p, ms, s = decompose_chain(w)
            g_tot_parts[("P", p)] += 1
            for a in ms:
                g_tot_parts[("M", a)] += 1
            g_tot_parts[("S", s)] += 1
    g_vec = np.array([g_tot_parts[k] for k in all_keys_65], dtype=float)
    g_vec /= g_vec.sum()

    for h in ("1", "2", "3", "4", "5"):
        ws_h = [w for ln in body_lines if ln["hand"] == h for w in ln["words"]]
        tok_ok = sum(
            1 for w in ws_h
            for p, ms, s in [decompose_chain(w)]
            if p in shared_P_set and s in shared_S_set and all(a in shared_M_set for a in ms)
        )
        uniq_h = set(ws_h)
        typ_ok = sum(
            1 for w in uniq_h
            for p, ms, s in [decompose_chain(w)]
            if p in shared_P_set and s in shared_S_set and all(a in shared_M_set for a in ms)
        )
        cnt_h = Counter()
        for w in ws_h:
            p, ms, s = decompose_chain(w)
            cnt_h[("P", p)] += 1
            for a in ms:
                cnt_h[("M", a)] += 1
            cnt_h[("S", s)] += 1
        vec_h = np.array([cnt_h[k] for k in all_keys_65], dtype=float)
        vec_h /= max(1.0, vec_h.sum())
        scribe_vecs[h] = vec_h
        scribe_top40[h] = {k for k, _ in cnt_h.most_common(40)}

        # Signature lifted parts (min rate >= 0.5% inside scribe)
        lifts = []
        for idx_k, key in enumerate(all_keys_65):
            if vec_h[idx_k] >= 0.005 and g_vec[idx_k] > 1e-6:
                lbl = f"{key[0]}:{key[1] or '0'}"
                lifts.append((vec_h[idx_k] / g_vec[idx_k], lbl, vec_h[idx_k] * 100.0))
        lifts.sort(reverse=True)
        top5_str = ", ".join(f"{lb}({lf:.2f}x)" for lf, lb, _ in lifts[:5])
        print(
            f"  Scribe {h:3s} | {len(ws_h):6d} | {len(uniq_h):5d} | {100.0*tok_ok/len(ws_h):12.2f}% | "
            f"{100.0*typ_ok/len(uniq_h):12.2f}% | {top5_str}"
        )

    print("\n  [4.2] Pairwise Scribe 1-5 Comparison: Inventory Overlap (Top-40 Jaccard) vs Recipe Distance (Cosine / JSD):")
    print(f"  {'Scribe Pair':14s} | {'Top-40 Jaccard':>14s} | {'Cosine Sim':>10s} | {'JSD (bits)':>10s}")
    print("  " + "-" * 58)
    hs_list = ["1", "2", "3", "4", "5"]
    for i in range(len(hs_list)):
        for j in range(i + 1, len(hs_list)):
            h1, h2 = hs_list[i], hs_list[j]
            s1, s2 = scribe_top40[h1], scribe_top40[h2]
            jacc = len(s1 & s2) / len(s1 | s2)
            v1, v2 = scribe_vecs[h1], scribe_vecs[h2]
            cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
            jsd = float(jensenshannon(v1, v2, base=2.0) ** 2)
            print(f"  Scribe {h1} vs {h2:2s} | {jacc:14.3f} | {cos:10.4f} | {jsd:10.4f}")

    # Final SHA-256 read-only verification
    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256, f"ZL3b-n.txt post-hash mismatch: {sha_post}"
    print("\n" + "=" * 112)
    print(f"ZL3b-n.txt SHA-256 (Post): {sha_post} (100% READ-ONLY VERIFIED)")
    print(f"Total Elapsed Time       : {time.time() - t0:.1f}s")
    print("=" * 112)


if __name__ == "__main__":
    main()
