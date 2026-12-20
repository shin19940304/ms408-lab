#!/usr/bin/env python3
"""
Phase v7.0: Residual Local-Cluster Anatomy vs Non-Local Topical Co-Occurrence Gate
(`ZL3b-n.txt`, strictly read-only, SEED = 42).

Addresses the primary open scientific question following Phase v6.3 / v6.3r Carbon Review:
  Why does non-semantic C9 still leave:
    (a) weaker short-range non-identical similarity (`WF_d3 = +0.0023` vs Real `+0.0080`,
        `WF_d10 = +0.0016` vs Real `+0.0073`, `Lev1% = 16.24%` vs Real `18.36%`),
    (b) weaker `<%>` paragraph-boundary lag-1 similarity drop (`+0.0042` vs Real `+0.0087`), and
    (c) `~17–19pp` residual `P_body` discriminability under symmetric `5x3` cross-fitting?

Tests two competing hypotheses head-to-head with explicit positive controls (Dante 1-to-1
cipher + Pliny Naturalis Historia Book 16 encrypted with Naibbe v2 homophonic cipher) and
an empirical Topic-Pack Injection Power Curve:

  [PART 0] Provenance, SHA-256 read-only check on `ZL3b-n.txt`, & `<%>` paragraph inventory.
  [PART 1] Deconfounded `<%>` Paragraph-Boundary Reset Test (`pos0` & line-final stripped,
           strictly interior tokens `1 <= j <= L-2`, within-folio paired Wilcoxon at exact
           line lags `k = 1, 2, 3`, eliminating `P1` gallows & Simpson's paradox confounds).
  [PART 2] Out-of-Quire Cross-Page Topical Co-Occurrence Set Gate (`Quire-Disjoint GKF(5)`):
           Selects Top-M pairs `{u, v}` strictly on 4/5 training quires via Stratum-Adjusted
           PMI (non-adjacent `|pos_u - pos_v| >= 2`), and tests them on unseen 1/5 test quires
           across a 3-Level Fixed-Marginals Bipartite Curveball Lock Hierarchy:
             - Lock 1 (`stratum`): Swaps paragraphs within `(H, L, I)` across test quires.
             - Lock 2 (`quire`)  : Swaps paragraphs strictly within `(Q, H, L, I)` single quire.
             - Lock 3 (`folio`)  : Swaps paragraphs strictly within the SAME multi-paragraph page.
           Evaluated across All Content Words, Strictly Distinct-Root Content Words
           (`Core(u) != Core(v)`, `NarrowStem(u) != NarrowStem(v)`, `Lev(u, v) >= 2`), and
           Distinct Cores, plus a Synthetic Topic-Pack Injection Power Curve (`0%..20%`).
  [PART 3] Procedural Closure Upgrade (`C9c-Unified -> C10a-HLI -> C10b-Unified`):
           - `C10a`: Smooth interpolated `char4 + char3` slot-conditioned novel-word LM +
                     TRAIN `valid_c4` orthographic variant filter.
           - `C10b`: Adds calibrated Paragraph-Reset Recency-Window (`W = 12` words, `<%>`-flushed)
                     single-factor stem drift (`loc_a = 0.72`, `<%>` reset `0.05`) + within-paragraph
                     local `v6.1` variant echo (`p_rec_edit = 0.045`, unbiased marginal spectrum).
           Evaluated under symmetric `5x3` Nested Cross-Fitting (Unified Full-MS & `P_body`),
           Quire-Disjoint `GKF(5)`, Homogeneous `H=1, I=H, L=A` (`95` folios), and 13-metric OOF profile.
  [PART 4] Exact Feature-Family Decomposition of `P_body` Separability (`5x3` Cross-Fit):
           Isolates `(pref, suf)` slot morphology, `core` sequences, `Top-100` frequent words,
           `Rank 101..1000` medium words, `Rank > 1000` rare tail, `char3`, `char4`, `combined`.

Single reproducible script -> logs/run_v7_0_residual_and_topic_gate.log (1-to-1 with report).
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
import platform
import random
import time

import numpy as np
import scipy
from scipy.stats import wilcoxon
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from analyze_core_mi_anatomy import get_core as _raw_get_core
from analyze_v4_6_mechanisms import (
    build_word_pair_cache,
    is_lev1 as _raw_is_lev1,
    load_dante_single_pass,
    sim_bg,
)
from analyze_v4_7_audit_and_mechanism import evaluate_corpus_v47
import analyze_v5_6_leakfree_c8_and_audit as v56
from analyze_v5_6_leakfree_c8_and_audit import (
    eval_logreg_from_splits,
    group_lines_by_folio,
)
import analyze_v6_3_route_b_closure as v63
from audit_v6_2_carbon_review import strip_slot_prefix_narrow as _raw_strip_narrow
from benchmark_route_b_v2 import decompose_pcs as _raw_decompose_pcs
from voynich_parser_v6 import ILLUS_NAMES, verify_backward_compatibility

SEED = 42

decompose_pcs = lru_cache(maxsize=None)(_raw_decompose_pcs)
get_core = lru_cache(maxsize=None)(_raw_get_core)
strip_narrow = lru_cache(maxsize=None)(_raw_strip_narrow)
is_lev1_cached = lru_cache(maxsize=250_000)(_raw_is_lev1)

v63.decompose_pcs = decompose_pcs
v63.get_core = get_core
v56.decompose_pcs = decompose_pcs

FUNC10_WORDS = v63.FUNC10_WORDS
FUNC10_CORES = {get_core(w) for w in FUNC10_WORDS}


# =============================================================================
# 0. POSITIVE CONTROL CORPORA BUILDERS (DANTE 1-TO-1 & PLINY + NAIBBE v2)
# =============================================================================
def build_dante_1to1_on_template(body_lines: list, seed: int = SEED) -> list:
    """
    Map Dante Divina Commedia onto Voynich's exact 204-folio, 3,996-line, 31,893-token
    `<%>` paragraph template, mapping Dante word types 1-to-1 onto Voynich vocabulary
    shuffled within 64-word frequency bands (avoiding accidental rank-adjacent core ties).
    """
    dante_path = "data/external/naibbe/divina_commedia.txt"
    flat_tokens, _, _ = load_dante_single_pass(dante_path)
    n_need = sum(len(ln["words"]) for ln in body_lines)

    d_toks = [w.lower() for w in flat_tokens if w.isalpha()]
    d_toks = (d_toks * ((n_need // max(1, len(d_toks))) + 2))[:n_need] if len(d_toks) < n_need else d_toks[:n_need]

    rng = np.random.default_rng(seed + 77)
    v_cnt = Counter(w for ln in body_lines for w in ln["words"])
    d_cnt = Counter(d_toks)
    v_ranked = [w for w, _ in v_cnt.most_common()]
    d_ranked = [w for w, _ in d_cnt.most_common()]

    if len(v_ranked) < len(d_ranked):
        extra = [f"ot{w}" for w in v_ranked[: (len(d_ranked) - len(v_ranked) + 10)]]
        v_ranked = v_ranked + extra

    v_perm = list(v_ranked[: len(d_ranked)])
    for start in range(10, len(v_perm), 64):
        sub = v_perm[start : start + 64]
        rng.shuffle(sub)
        v_perm[start : start + 64] = sub

    f10_list = sorted(FUNC10_WORDS, key=lambda x: -v_cnt[x])
    for i in range(min(len(f10_list), len(v_perm))):
        if v_perm[i] not in FUNC10_WORDS and f10_list[i] in v_perm:
            j = v_perm.index(f10_list[i])
            v_perm[i], v_perm[j] = v_perm[j], v_perm[i]

    codebook = {dw: vw for dw, vw in zip(d_ranked, v_perm)}
    mapped_toks = [codebook[w] for w in d_toks]

    out, cur = [], 0
    for ln in body_lines:
        L = len(ln["words"])
        ws = mapped_toks[cur : cur + L]
        cur += L
        d = dict(ln)
        d["words"] = ws
        d["cores"] = [get_core(w) for w in ws]
        out.append(d)
    return out


def build_naibbe_pliny_on_template(body_lines: list) -> list:
    """
    Map official published Naibbe v2 homophonic ciphertext of Pliny's Naturalis Historia
    Book 16 (`data/external/naibbe/nathist_output_ciphertext.txt`, 34,764 EVA tokens)
    onto Voynich's exact 31,893-token `<%>` paragraph template.
    """
    path = "data/external/naibbe/nathist_output_ciphertext.txt"
    toks = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            for w in line.strip().split():
                w_cl = "".join(ch for ch in w.lower() if "a" <= ch <= "z")
                if w_cl:
                    toks.append(w_cl)
    n_need = sum(len(ln["words"]) for ln in body_lines)
    toks = (toks * ((n_need // max(1, len(toks))) + 2))[:n_need] if len(toks) < n_need else toks[:n_need]

    out, cur = [], 0
    for ln in body_lines:
        L = len(ln["words"])
        ws = toks[cur : cur + L]
        cur += L
        d = dict(ln)
        d["words"] = ws
        d["cores"] = [get_core(w) for w in ws]
        out.append(d)
    return out


# =============================================================================
# 1. C10 PROCEDURAL MODEL: INTERPOLATED CHAR4 LM + CALIBRATED PARAGRAPH RECENCY
# =============================================================================
def _build_char4_interp_lm(words_list: list) -> dict:
    """
    Strictly TRAIN-only interpolated char4/char3 word character Markov model
    (`0.68 * P_c4 + 0.32 * P_c3`), aggregated over unique word types for 4x speed.
    """
    c4_counts = defaultdict(Counter)
    c3_counts = defaultdict(Counter)
    c2_counts = defaultdict(Counter)
    valid_c4 = set()
    valid_c3 = set()

    for w, cnt_w in Counter(words_list).items():
        if len(w) < 2:
            continue
        s = f"^{w}$"
        ls = len(s)
        for i in range(ls - 1):
            c2_counts[s[i]][s[i + 1]] += cnt_w
        for i in range(ls - 2):
            g3 = s[i : i + 3]
            valid_c3.add(g3)
            c3_counts[(s[i], s[i + 1])][s[i + 2]] += cnt_w
        for i in range(ls - 3):
            g4 = s[i : i + 4]
            valid_c4.add(g4)
            c4_counts[(s[i], s[i + 1], s[i + 2])][s[i + 3]] += cnt_w

    p3_map, ft3 = {}, {}
    for k, cnt in c3_counts.items():
        tot = sum(cnt.values())
        pm = {ch: v / tot for ch, v in cnt.items()}
        p3_map[k] = pm
        ks = list(pm.keys())
        ft3[k] = (ks, tuple(np.cumsum([pm[x] for x in ks]).tolist()))

    ft2 = {}
    for k, cnt in c2_counts.items():
        tot = sum(cnt.values())
        ks = list(cnt.keys())
        ft2[k] = (ks, tuple(np.cumsum([cnt[x] / tot for x in ks]).tolist()))

    ft4 = {}
    lam4 = 0.68
    for (p3, p2, p1), cnt4 in c4_counts.items():
        tot4 = sum(cnt4.values())
        if tot4 < 4:
            continue
        base3 = p3_map.get((p2, p1), {})
        all_ch = sorted(set(cnt4.keys()) | set(base3.keys()))
        wts = [lam4 * (cnt4.get(ch, 0) / tot4) + (1.0 - lam4) * base3.get(ch, 0.0) for ch in all_ch]
        s_w = sum(wts)
        if s_w > 0:
            ft4[(p3, p2, p1)] = (all_ch, tuple(np.cumsum([x / s_w for x in wts]).tolist()))

    return {"ft4": ft4, "ft3": ft3, "ft2": ft2, "valid_c4": valid_c4, "valid_c3": valid_c3}


def _sample_char4_interp_word(lm: dict, rng, min_len: int = 3, max_len: int = 11, avoid_vocab: set | None = None) -> str:
    ft4, ft3, ft2 = lm["ft4"], lm["ft3"], lm["ft2"]
    d0 = ft2.get("^")
    if not d0:
        return "otaiin"
    ks0, cs0 = d0
    n0 = len(ks0) - 1
    w = "otaiin"

    for _ in range(30):
        ch0 = ks0[min(n0, bisect_right(cs0, rng.random()))]
        if ch0 == "$":
            continue
        chars = [ch0]
        p3, p2, p1 = None, "^", ch0
        for _s in range(max_len + 2):
            dist = (ft4.get((p3, p2, p1)) if p3 is not None else None) or ft3.get((p2, p1)) or ft2.get(p1)
            if not dist:
                break
            ks, cs = dist
            ch = ks[min(len(ks) - 1, bisect_right(cs, rng.random()))]
            if ch == "$":
                break
            chars.append(ch)
            p3, p2, p1 = p2, p1, ch
            if len(chars) > max_len:
                break
        w = "".join(chars)
        if min_len <= len(w) <= max_len:
            if avoid_vocab is None or w not in avoid_vocab:
                return w
    return w if (min_len <= len(w) <= max_len) else "otaiin"


def _apply_c10_ortho_variant_unbiased(w: str, valid_c4: set, valid_c3: set, rng) -> str | None:
    """
    Unbiased v6.1 single-edit orthographic variant operator verified against TRAIN
    `valid_c4` (eliminating synthetic boundary artifacts like `c3:^oc`, `c3:iny`, `c3:rs$`
    without skewing unigram weights toward frequent words).
    """
    if len(w) < 3:
        return None
    cands = []
    if "ii" in w:
        cands.append(w.replace("ii", "i", 1))
    elif "i" in w:
        cands.append(w.replace("i", "ii", 1))
    if "ee" in w:
        cands.append(w.replace("ee", "e", 1))
    elif "e" in w:
        cands.append(w.replace("e", "ee", 1))
    if w.endswith("y"):
        cands.append(w[:-1] + "s")
        if len(w) >= 4:
            cands.append(w[:-1])
    elif w.endswith("s"):
        cands.append(w[:-1] + "y")
    elif w.endswith("ol"):
        cands.append(w[:-2] + "or")
    elif w.endswith("or"):
        cands.append(w[:-2] + "ol")
    else:
        cands.append(w + "y")
    if w.startswith("o") and len(w) >= 4:
        cands.append(w[1:])
    elif w.startswith("qo") and len(w) >= 5:
        cands.append("o" + w[2:])
    elif not w.startswith(("o", "q")):
        cands.append("o" + w)

    valid_cands = []
    for c in cands:
        if c == w or len(c) < 2 or len(c) > 11:
            continue
        sw = f"^{c}$"
        ok = (
            all(sw[i : i + 4] in valid_c4 for i in range(len(sw) - 3))
            if len(sw) >= 4
            else all(sw[i : i + 3] in valid_c3 for i in range(len(sw) - 2))
        )
        if ok:
            valid_cands.append(c)
    if not valid_cands:
        return None
    return valid_cands[int(rng.integers(0, len(valid_cands)))]


def build_c10_body_params(train_lines: list) -> dict:
    """Strictly TRAIN-only parameter builder for C10a/C10b."""
    sg = v63.build_c9_body_params(train_lines, use_visual_init=True)
    all_words = [w for ln in train_lines for w in ln["words"]]
    p1_words, aft_words = [], []
    for ln in train_lines:
        ws = ln["words"]
        if not ws:
            continue
        if ln.get("is_para_start", False):
            p1_words.append(ws[0])
        for j in ln.get("after_fig_idx", set()):
            if 0 < j < len(ws):
                aft_words.append(ws[j])

    sg["lm4_general"] = _build_char4_interp_lm(all_words)
    sg["lm4_p1"] = _build_char4_interp_lm(p1_words) if len(p1_words) >= 40 else sg["lm4_general"]
    sg["lm4_aft"] = _build_char4_interp_lm(aft_words) if len(aft_words) >= 30 else sg["lm4_general"]

    fast_bi = {}
    for bpos, bmap in sg["lex_bigrams"].items():
        fb = {}
        for a, (pt, bks, bps) in bmap.items():
            fb[a] = (pt, bks, tuple(np.cumsum(bps).tolist()))
        fast_bi[bpos] = fb
    sg["fast_lex_bigrams"] = fast_bi
    return sg


def gen_c10_body_folio(
    sg: dict,
    folio_lines: list,
    seed: int,
    use_recency_window: bool = True,
) -> list:
    """
    Generate synthetic body lines for a single folio using strictly TRAIN-only `sg`:
      - `use_recency_window=False` -> `C10a` (interpolated char4 LM + valid_c4 variants)
      - `use_recency_window=True`  -> `C10b` (C10a + Independent Random Paragraph-Scoped
                                       Stem Focus `para_fav_c` redrawn at `<%>` + `W=12`
                                       within-paragraph recency variant & core decay)
    """
    rng = np.random.default_rng(seed)
    slot_tables = sg["slot_tables"]
    core_trans_ratio = sg["core_trans_ratio"]
    fast_bi = sg["fast_lex_bigrams"]
    lm4_gen = sg["lm4_general"]
    lm4_p1 = sg["lm4_p1"]
    lm4_aft = sg["lm4_aft"]
    valid_c4 = lm4_gen["valid_c4"]
    valid_c3 = lm4_gen["valid_c3"]
    train_vocab = sg["train_vocab"]

    fol_a = 0.25 if use_recency_window else 0.45
    para_a = 0.42 if use_recency_window else 0.0
    loc_a = 0.68 if use_recency_window else 0.55
    decay = 0.91
    core_mix = 0.70
    p_novel = min(0.24, max(0.05, sg["est_oov_rate"] * 0.58))
    p_rec_edit = 0.044 if use_recency_window else 0.032
    p_fol_reuse = 0.004 if use_recency_window else 0.002
    rep_brake = 0.35
    W_REC = 12

    tc = sg["top_cores"]
    fav_c = set(rng.choice(tc, size=min(8, len(tc)), replace=False).tolist()) if tc else set()

    fol_base_probs = {}
    for sname, tbl in slot_tables.items():
        bp = tbl["probs"].copy()
        if fol_a > 0.0:
            c_idx = tbl["c_idx"]
            for c in fav_c:
                arr = c_idx.get(c)
                if arr is not None:
                    bp[arr] *= (1.0 + fol_a)
        fol_base_probs[sname] = bp

    para_base_probs = dict(fol_base_probs)
    loc_c = {}
    folio_seen_words = []
    para_rec_words = []

    n_l = len(folio_lines)
    is_para_last = [
        i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"]
        for i in range(n_l)
    ]

    def sample_from_slot(slot_name: str, prev_c: str | None):
        sname = slot_name if slot_name in slot_tables else "mid_ny"
        tbl = slot_tables[sname]
        probs = para_base_probs[sname].copy()
        c_idx = tbl["c_idx"]

        if loc_a > 0.0 and loc_c:
            for c, lv in loc_c.items():
                arr = c_idx.get(c)
                if arr is not None:
                    probs[arr] *= (1.0 + loc_a * lv)

        if core_mix > 0.0 and prev_c:
            rmap = core_trans_ratio.get(prev_c)
            if rmap:
                for cn, r in rmap.items():
                    arr = c_idx.get(cn)
                    if arr is not None:
                        probs[arr] *= ((1.0 - core_mix) + core_mix * r)

        csum = np.cumsum(probs)
        tot = float(csum[-1])
        idx = int(np.searchsorted(csum, rng.random() * tot)) if tot > 0 else 0
        idx = min(idx, len(tbl["words"]) - 1)
        return tbl["words"][idx], tbl["pcs"][idx]

    def _pick_para_recent(prev_word: str | None) -> str | None:
        if not para_rec_words:
            return None
        elig = [w for w in para_rec_words[-W_REC:] if w != prev_word]
        if not elig:
            return None
        m = len(elig)
        return elig[max(int(rng.integers(0, m)), int(rng.integers(0, m)))]

    def update_state(c_cur: str, w_cur: str):
        nonlocal loc_c
        loc_c = {k: v * decay for k, v in loc_c.items() if v * decay > 0.04}
        if c_cur:
            loc_c[c_cur] = min(2.2, loc_c.get(c_cur, 0.0) + 1.0)
        if len(w_cur) >= 3:
            if w_cur in train_vocab:
                folio_seen_words.append(w_cur)
            para_rec_words.append(w_cur)
            if len(para_rec_words) > W_REC * 2:
                del para_rec_words[: len(para_rec_words) - W_REC]

    out = []
    cur_para = None
    for idx_l, ln in enumerate(folio_lines):
        pid = ln["para_id"]
        L = len(ln["words"])
        aft_set = ln.get("after_fig_idx", set())
        last_line = is_para_last[idx_l]
        is_p1 = ln.get("is_para_start", False)

        if pid != cur_para:
            cur_para = pid
            if use_recency_window:
                # Redraw independent random paragraph-local stem focus at `<%>` (zero cross-page topics!)
                loc_c = {}
                para_rec_words = []
                p_fav = set(rng.choice(tc, size=min(6, len(tc)), replace=False).tolist()) if tc else set()
                para_base_probs = {}
                for sname, tbl in slot_tables.items():
                    bp = fol_base_probs[sname].copy()
                    c_idx = tbl["c_idx"]
                    for c in p_fav:
                        arr = c_idx.get(c)
                        if arr is not None:
                            bp[arr] *= (1.0 + para_a)
                    para_base_probs[sname] = bp
            else:
                loc_c = {k: v * 0.35 for k, v in loc_c.items() if v > 0.05}

        ws = []
        c_prev = None
        for j in range(L):
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_set:
                slot = "after_fig"
            elif j == L - 1:
                slot = "pend_last" if last_line else ("reg_end_y" if ws[-1].endswith("y") else "reg_end_ny")
            else:
                slot = "mid_y" if ws[-1].endswith("y") else "mid_ny"

            prev_w = ws[-1] if j > 0 else None

            if j > 0 and j not in aft_set:
                bpos = "after_start" if j == 1 else ("end" if j == L - 1 else "mid")
                bm = fast_bi.get(bpos, {})
                if prev_w in bm:
                    pt, bks, bcs = bm[prev_w]
                    if rng.random() < pt:
                        w = bks[min(len(bks) - 1, bisect_right(bcs, rng.random()))]
                        ws.append(w)
                        pc = decompose_pcs(w) if len(w) >= 2 else ("", w, "")
                        update_state(pc[1], w)
                        c_prev = pc[1]
                        continue

            def _draw_one():
                r = rng.random()
                if p_rec_edit > 0.0 and j > 0 and j not in aft_set and r < p_rec_edit:
                    bw = (
                        _pick_para_recent(prev_w)
                        if use_recency_window
                        else (
                            folio_seen_words[int(rng.integers(0, len(folio_seen_words)))]
                            if folio_seen_words
                            else None
                        )
                    )
                    if bw is not None:
                        cand = _apply_c10_ortho_variant_unbiased(bw, valid_c4, valid_c3, rng)
                        if cand is not None and cand != prev_w:
                            return cand, (decompose_pcs(cand) if len(cand) >= 2 else ("", cand, ""))

                if r < p_rec_edit + p_novel:
                    use_lm = lm4_p1 if slot == "p1_start" else (lm4_aft if slot == "after_fig" else lm4_gen)
                    nw = _sample_char4_interp_word(use_lm, rng, min_len=3, max_len=11, avoid_vocab=train_vocab)
                    return nw, (decompose_pcs(nw) if len(nw) >= 2 else ("", nw, ""))

                if (
                    p_fol_reuse > 0.0
                    and slot in ("mid_y", "mid_ny")
                    and r < p_rec_edit + p_novel + p_fol_reuse
                ):
                    pool = para_rec_words if (use_recency_window and len(para_rec_words) >= 3) else folio_seen_words
                    if len(pool) >= 3:
                        rw = pool[int(rng.integers(0, len(pool)))]
                        if rw != prev_w:
                            return rw, (decompose_pcs(rw) if len(rw) >= 2 else ("", rw, ""))

                return sample_from_slot(slot, c_prev if (j > 0 and j not in aft_set) else None)

            w, pc = _draw_one()
            if j > 0 and w == ws[-1] and rng.random() > rep_brake:
                w, pc = _draw_one()

            ws.append(w)
            update_state(pc[1], w)
            c_prev = pc[1]

        d = dict(ln)
        d["words"] = ws
        d["cores"] = [get_core(x) for x in ws]
        out.append(d)
    return out


def _fast_sample_c3(lm: dict, rng, min_len: int = 2, max_len: int = 12, avoid_vocab=None, pref_bias=None) -> str:
    ft3, ft2 = lm.get("fast_t3"), lm.get("fast_t2")
    if ft3 is None or ft2 is None:
        ft3 = {k: (ks, tuple(np.cumsum(ps).tolist())) for k, (ks, ps) in lm["t3"].items()}
        ft2 = {k: (ks, tuple(np.cumsum(ps).tolist())) for k, (ks, ps) in lm["t2"].items()}
        lm["fast_t3"], lm["fast_t2"] = ft3, ft2
    d0 = ft2.get("^")
    if not d0:
        return "daiin"
    ks0, cs0 = d0
    n0 = len(ks0) - 1
    w = "otaiin"
    for _ in range(30):
        if pref_bias:
            chars = list(pref_bias)
            p2, p1 = ("^", chars[0]) if len(chars) == 1 else (chars[-2], chars[-1])
        else:
            ch0 = ks0[min(n0, bisect_right(cs0, rng.random()))]
            if ch0 == "$":
                continue
            chars = [ch0]
            p2, p1 = "^", ch0
        for _s in range(max_len + 2):
            dist = ft3.get((p2, p1)) or ft2.get(p1)
            if not dist:
                break
            ks, cs = dist
            ch = ks[min(len(ks) - 1, bisect_right(cs, rng.random()))]
            if ch == "$":
                break
            chars.append(ch)
            p2, p1 = p1, ch
            if len(chars) > max_len:
                break
        w = "".join(chars)
        if min_len <= len(w) <= max_len:
            if avoid_vocab is None or w not in avoid_vocab:
                return w
    return w if (min_len <= len(w) <= max_len) else "otaiin"


v63._sample_char3_novel_word = _fast_sample_c3


def fit_and_generate_lazy(
    tr_lines: list,
    te_lines: list,
    model_kind: str,
    cond_mode: str,
    seed_te: int,
    min_lines: int = 40,
) -> list:
    is_c9 = model_kind.startswith("C9")
    use_rec = model_kind == "C10b"

    def _fit(lns):
        if is_c9:
            sg = v63.build_c9_body_params(lns, use_visual_init=True)
            for k_lm in ("lm_general", "lm_p1", "lm_aft"):
                lm = sg[k_lm]
                if "fast_t3" not in lm:
                    lm["fast_t3"] = {k: (ks, tuple(np.cumsum(ps).tolist())) for k, (ks, ps) in lm["t3"].items()}
                    lm["fast_t2"] = {k: (ks, tuple(np.cumsum(ps).tolist())) for k, (ks, ps) in lm["t2"].items()}
            return sg
        return build_c10_body_params(lns)

    by_l, by_hl, by_pri = defaultdict(list), defaultdict(list), defaultdict(list)
    for ln in tr_lines:
        if ln["lang"]:
            by_l[ln["lang"]].append(ln)
        by_hl[(ln["hand"], ln["lang"])].append(ln)
        if cond_mode != "HL":
            by_pri[v63._cond_key(ln, cond_mode)].append(ln)

    c_all, c_l, c_hl = {}, {}, {}
    c_pri = c_hl if cond_mode == "HL" else {}

    def _get_sg(ln0):
        pk = v63._cond_key(ln0, cond_mode)
        hlk = (ln0["hand"], ln0["lang"])
        if cond_mode != "HL" and len(by_pri.get(pk, ())) >= min_lines:
            if pk not in c_pri:
                c_pri[pk] = _fit(by_pri[pk])
            return c_pri[pk]
        if len(by_hl.get(hlk, ())) >= min_lines:
            if hlk not in c_hl:
                c_hl[hlk] = _fit(by_hl[hlk])
            return c_hl[hlk]
        lk = ln0["lang"]
        if lk and len(by_l.get(lk, ())) >= min_lines:
            if lk not in c_l:
                c_l[lk] = _fit(by_l[lk])
            return c_l[lk]
        if "ALL" not in c_all:
            c_all["ALL"] = _fit(tr_lines)
        return c_all["ALL"]

    f_ord, by_f = [], defaultdict(list)
    for ln in te_lines:
        if ln["folio"] not in by_f:
            f_ord.append(ln["folio"])
        by_f[ln["folio"]].append(ln)
    out_g = []
    for idx, f in enumerate(f_ord):
        fls = by_f[f]
        sg_u = _get_sg(fls[0])
        if is_c9:
            gfls = v63.gen_c9_body_folio(
                sg_u, fls, seed=seed_te * 1009 + idx, use_visual_init=True, use_local_var=True, use_pos_bigrams=True
            )
        else:
            gfls = gen_c10_body_folio(sg_u, fls, seed=seed_te * 1009 + idx, use_recency_window=use_rec)
        out_g.extend(gfls)
    return out_g


# =============================================================================
# 2. [PART 1] DECONFOUNDED `<%>` PARAGRAPH-BOUNDARY RESET TEST (INTERIOR ONLY)
# =============================================================================
def eval_deconfounded_paragraph_boundary(lines: list, max_lag: int = 3) -> dict:
    all_w = [w for ln in lines for w in ln["words"]]
    w2id, id2w, id2bg, _ = build_word_pair_cache(all_w)
    w_lens = [len(w) for w in id2w]
    is_f10 = [w in FUNC10_WORDS for w in id2w]
    pair_cache = {}

    def _pair_metrics(i1: int, i2: int):
        key = (i1, i2) if i1 < i2 else (i2, i1)
        v = pair_cache.get(key)
        if v is None:
            lv = 1 if (abs(w_lens[i1] - w_lens[i2]) <= 1 and is_lev1_cached(id2w[i1], id2w[i2])) else 0
            v = (sim_bg(id2bg[i1], id2bg[i2]), lv)
            pair_cache[key] = v
        return v

    by_fol = defaultdict(list)
    for ln in lines:
        by_fol[ln["folio"]].append(ln)

    fol_lag = {
        k: defaultdict(lambda: {True: [0, 0, 0.0, 0, 0], False: [0, 0, 0.0, 0, 0]})
        for k in range(1, max_lag + 1)
    }

    for fol, fl in by_fol.items():
        if len({x["para_id"] for x in fl}) < 2:
            continue
        int_ids = [[w2id[w] for w in x["words"][1:-1]] for x in fl]
        pids = [x["para_id"] for x in fl]
        n_l = len(fl)
        for i in range(n_l):
            wi = int_ids[i]
            if not wi:
                continue
            for k in range(1, max_lag + 1):
                j = i + k
                if j >= n_l:
                    break
                wj = int_ids[j]
                if not wj:
                    continue
                same = pids[i] == pids[j]
                acc = fol_lag[k][fol][same]
                for a in wi:
                    fa = is_f10[a]
                    for b in wj:
                        if not fa and not is_f10[b]:
                            acc[1] += 1
                            if a == b:
                                acc[0] += 1
                        if a != b:
                            bv, lv = _pair_metrics(a, b)
                            acc[2] += bv
                            acc[3] += lv
                            acc[4] += 1

    res = {}
    for k in range(1, max_lag + 1):
        s_ce, c_ce, s_bg, c_bg, s_lv, c_lv = [], [], [], [], [], []
        for fol, d in sorted(fol_lag[k].items()):
            st, ct = d[True], d[False]
            if st[4] >= 10 and ct[4] >= 10 and st[1] >= 5 and ct[1] >= 5:
                s_ce.append(100.0 * st[0] / st[1])
                c_ce.append(100.0 * ct[0] / ct[1])
                s_bg.append(st[2] / st[4])
                c_bg.append(ct[2] / ct[4])
                s_lv.append(100.0 * st[3] / st[4])
                c_lv.append(100.0 * ct[3] / ct[4])
        if len(s_bg) < 6:
            res[k] = None
            continue

        def _wtest(sv, cv):
            sa, ca = np.array(sv, dtype=np.float64), np.array(cv, dtype=np.float64)
            df = sa - ca
            nz = df[np.abs(df) > 1e-12]
            p = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
            return float(sa.mean()), float(ca.mean()), float(df.mean()), 100.0 * float(np.mean(df > 0)), p

        res[k] = {
            "n_fols": len(s_bg),
            "content_eq": _wtest(s_ce, c_ce),
            "nonid_bg": _wtest(s_bg, c_bg),
            "nonid_lev1": _wtest(s_lv, c_lv),
        }
    return res


# =============================================================================
# 3. [PART 2] FAST 3-LEVEL LOCK OUT-OF-QUIRE TOPICAL CO-OCCURRENCE SET GATE
# =============================================================================
def _extract_paragraphs(lines: list) -> list[dict]:
    paras = []
    cur_key, cur_toks, cur_meta = None, [], None
    for ln in lines:
        key = (ln["folio"], ln["para_id"])
        ws = ln["words"]
        if key != cur_key:
            if cur_toks and cur_meta is not None:
                paras.append({**cur_meta, "tokens": cur_toks})
            cur_key = key
            q = ln.get("quire") or "UNK"
            h = ln.get("hand") or "?"
            l_code = ln.get("lang") or "?"
            il = ln.get("illus") or "?"
            cur_meta = {
                "folio": ln["folio"],
                "para_id": ln["para_id"],
                "quire": q,
                "stratum": (h, l_code, il),
                "quire_stratum": (q, h, l_code, il),
            }
            cur_toks = list(ws[1:]) if len(ws) > 1 else []
        else:
            cur_toks.extend(ws)
    if cur_toks and cur_meta is not None:
        paras.append({**cur_meta, "tokens": cur_toks})
    return paras


def _is_distinct_root(u: str, v: str) -> bool:
    if u == v:
        return False
    if get_core(u) == get_core(v):
        return False
    if strip_narrow(u) == strip_narrow(v):
        return False
    if abs(len(u) - len(v)) <= 1 and is_lev1_cached(u, v):
        return False
    return True


def _select_train_top_pairs_stratified(
    tr_paras: list[dict],
    mode: str,
    top_m: int = 250,
    min_df: int = 5,
    max_df_frac: float = 0.35,
) -> tuple[set[tuple[str, str]], list]:
    n_p = len(tr_paras)
    max_df = max(min_df + 2, int(n_p * max_df_frac))

    df_tot = Counter()
    para_raw = []
    for p in tr_paras:
        toks = p["tokens"]
        if mode in ("all_words", "distinct_root_words"):
            seq = [w for w in toks if len(w) >= 3 and w not in FUNC10_WORDS]
        elif mode == "distinct_cores":
            seq = [get_core(w) for w in toks if len(w) >= 3 and w not in FUNC10_WORDS]
            seq = [c for c in seq if len(c) >= 2 and c not in FUNC10_CORES]
        else:
            raise ValueError(mode)
        for it in set(seq):
            df_tot[it] += 1
        para_raw.append((p["stratum"], seq))

    elig_list = sorted(it for it, c in df_tot.items() if min_df <= c <= max_df)
    V = len(elig_list)
    if V < 2:
        return set(), []
    it2i = {it: idx for idx, it in enumerate(elig_list)}

    strata_keys = sorted({st for st, _ in para_raw})
    st2i = {st: idx for idx, st in enumerate(strata_keys)}
    S = len(strata_keys)
    n_by_s = np.zeros(S, dtype=np.float64)
    df_mat = np.zeros((S, V), dtype=np.float64)
    cooc_mat = np.zeros((V, V), dtype=np.int32)

    for st, seq in para_raw:
        si = st2i[st]
        n_by_s[si] += 1.0
        min_pos, max_pos = {}, {}
        for pos, it in enumerate(seq):
             ui = it2i.get(it)
             if ui is not None:
                 if ui not in min_pos:
                     min_pos[ui] = pos
                 max_pos[ui] = pos
        if len(min_pos) < 1:
            continue
        present = sorted(min_pos.keys())
        for ui in present:
            df_mat[si, ui] += 1.0
        m = len(present)
        for a in range(m):
            u = present[a]
            umin, umax = min_pos[u], max_pos[u]
            row = cooc_mat[u]
            for b in range(a + 1, m):
                v = present[b]
                if (umax - min_pos[v] >= 2) or (max_pos[v] - umin >= 2):
                    row[v] += 1

    # Vectorized stratum-adjusted expected co-occurrence matrix: sum_s (df_s[u] * df_s[v] / N_s)
    valid_s = n_by_s >= 1.0
    weighted_df = df_mat[valid_s] / np.sqrt(n_by_s[valid_s])[:, None]
    exp_mat = weighted_df.T @ weighted_df

    us, vs = np.where(np.triu(cooc_mat, k=1) >= 3)
    scored = []
    for ui, vi in zip(us.tolist(), vs.tolist()):
        c_uv = int(cooc_mat[ui, vi])
        pmi_adj = math.log2((c_uv + 0.5) / (float(exp_mat[ui, vi]) + 0.5))
        if pmi_adj <= 0.45:
            continue
        u_str, v_str = elig_list[ui], elig_list[vi]
        if mode == "distinct_root_words" and not _is_distinct_root(u_str, v_str):
            continue
        scored.append((pmi_adj * math.sqrt(c_uv), pmi_adj, c_uv, (u_str, v_str)))

    scored.sort(key=lambda x: -x[0])
    chosen = {pair for _, _, _, pair in scored[:top_m]}
    examples = [(pair[0], pair[1], round(pmi, 2), cnt) for _, pmi, cnt, pair in scored[:4]]
    return chosen, examples


def _eval_test_pairs_curveball_fast(
    te_paras: list[dict],
    selected_pairs: set[tuple[str, str]],
    mode: str,
    lock_regime: str,
    n_samples: int = 250,
    seed: int = SEED,
) -> tuple[float, np.ndarray, int]:
    """
    Ultra-fast exact Fixed-Marginals Bipartite Curveball using Python stdlib C
    `random.Random(seed).shuffle` and O(|s|) adjacency intersection scoring.
    """
    py_rng = random.Random(seed)
    if not selected_pairs or not te_paras:
        return 0.0, np.zeros(n_samples, dtype=np.float64), 0

    groups = defaultdict(list)
    for p in te_paras:
        toks = p["tokens"]
        if mode in ("all_words", "distinct_root_words"):
            iset = {w for w in toks if len(w) >= 3 and w not in FUNC10_WORDS}
        else:
            iset = {get_core(w) for w in toks if len(w) >= 3 and w not in FUNC10_WORDS}
            iset = {c for c in iset if len(c) >= 2 and c not in FUNC10_CORES}
        if len(iset) < 2:
            continue
        gkey = p["stratum"] if lock_regime == "stratum" else (p["quire_stratum"] if lock_regime == "quire" else p["folio"])
        groups[gkey].append(iset)

    min_k = 2 if lock_regime == "folio" else 3
    tot_obs = 0.0
    tot_null = np.zeros(n_samples, dtype=np.float64)
    n_used = 0

    for gkey in sorted(groups.keys()):
        psets_str = groups[gkey]
        K = len(psets_str)
        if K < min_k:
            continue

        vocab = sorted({it for s in psets_str for it in s})
        it2id = {it: idx for idx, it in enumerate(vocab)}

        adj = defaultdict(set)
        has_pair = False
        for u, v in selected_pairs:
            iu, iv = it2id.get(u), it2id.get(v)
            if iu is not None and iv is not None:
                if iu < iv:
                    adj[iu].add(iv)
                else:
                    adj[iv].add(iu)
                has_pair = True

        n_used += K
        if not has_pair:
            continue

        psets = [{it2id[it] for it in s} for s in psets_str]
        adj_dict = dict(adj)
        adj_get = adj_dict.get

        def _score(csets):
            h = 0
            for s in csets:
                for u_id in s:
                    nbrs = adj_get(u_id)
                    if nbrs is not None:
                        h += len(s & nbrs)
            return float(h)

        tot_obs += _score(psets)

        cur = [set(s) for s in psets]
        idx_list = list(range(K))
        shuf = py_rng.shuffle

        def _sweep():
            shuf(idx_list)
            for a_i in range(0, K - 1, 2):
                i, j = idx_list[a_i], idx_list[a_i + 1]
                si, sj = cur[i], cur[j]
                oi = list(si - sj)
                if not oi:
                    continue
                oj = list(sj - si)
                if not oj:
                    continue
                ni = len(oi)
                pool = oi + oj
                shuf(pool)
                inter = si & sj
                cur[i] = inter | set(pool[:ni])
                cur[j] = inter | set(pool[ni:])

        for _ in range(12):
            _sweep()

        for s_idx in range(n_samples):
            _sweep()
            tot_null[s_idx] += _score(cur)

    return tot_obs, tot_null, n_used


def run_out_of_quire_cooc_3locks(
    lines: list,
    mode: str = "distinct_root_words",
    top_m: int = 250,
    n_samples: int = 160,
    seed: int = SEED,
) -> dict:
    paras = _extract_paragraphs(lines)
    by_fol, fol_q = defaultdict(list), {}
    for idx, p in enumerate(paras):
        by_fol[p["folio"]].append(idx)
        fol_q[p["folio"]] = p["quire"]
    fols = sorted(by_fol.keys())
    groups = [fol_q[f] for f in fols]
    n_sp = min(5, len(set(groups)))
    gkf = GroupKFold(n_splits=n_sp)

    locks = ("stratum", "quire", "folio")
    p_obs = {lk: 0.0 for lk in locks}
    p_null = {lk: np.zeros(n_samples, dtype=np.float64) for lk in locks}
    p_cnt = {lk: 0 for lk in locks}
    ex_fold0 = []

    for sp_i, (tr_fi, te_fi) in enumerate(gkf.split(fols, fols, groups)):
        tr_fset = {fols[i] for i in tr_fi}
        te_fset = {fols[i] for i in te_fi}
        tr_p = [p for p in paras if p["folio"] in tr_fset]
        te_p = [p for p in paras if p["folio"] in te_fset]

        sel_pairs, exs = _select_train_top_pairs_stratified(tr_p, mode=mode, top_m=top_m)
        if sp_i == 0:
            ex_fold0 = exs
        for lk_i, lk in enumerate(locks):
            ob, nu, np_u = _eval_test_pairs_curveball_fast(
                te_p, sel_pairs, mode=mode, lock_regime=lk, n_samples=n_samples, seed=seed + 101 * sp_i + 17 * lk_i
            )
            p_obs[lk] += ob
            p_null[lk] += nu
            p_cnt[lk] += np_u

    out = {"examples": ex_fold0}
    for lk in locks:
        ob = p_obs[lk]
        arr = p_null[lk]
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1))
        z = (ob - mu) / sd if sd > 1e-12 else 0.0
        p = float((np.sum(arr >= ob - 1e-12) + 1) / (n_samples + 1))
        out[lk] = {"obs": ob, "null": mu, "lift": ob / mu if mu > 1e-9 else 1.0, "z": z, "p": p, "n_paras": p_cnt[lk]}
    return out


def _worker_cooc_task(task):
    lines, mode, top_m, n_samples, seed = task
    return run_out_of_quire_cooc_3locks(lines, mode=mode, top_m=top_m, n_samples=n_samples, seed=seed)


def _worker_outer_fold(task):
    sp_i, tr_fols, te_fols, body_lines, m_kind, c_mode, n_inner, base_te, base_in, in_rs = task
    tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_fols)]
    te_l = [ln for ln in body_lines if ln["folio"] in set(te_fols)]
    syn_te = fit_and_generate_lazy(tr_l, te_l, m_kind, c_mode, seed_te=base_te + sp_i * 29)
    ikf = KFold(n_splits=n_inner, shuffle=True, random_state=in_rs + sp_i)
    syn_tr_cf = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_fols)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_fols[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_fols[j] for j in ival_i}]
        syn_tr_cf.extend(
            fit_and_generate_lazy(itr_l, ival_l, m_kind, c_mode, seed_te=base_in + sp_i * 97 + isp_i * 13)
        )
    return tr_fols, te_fols, syn_tr_cf, syn_te


def inject_synthetic_topic_packs(
    base_lines: list,
    alpha: float,
    seed: int,
    n_topics: int = 12,
    pack_size: int = 8,
) -> list:
    if alpha <= 0.0:
        return [dict(ln, words=list(ln["words"]), cores=list(ln["cores"])) for ln in base_lines]

    rng = np.random.default_rng(seed)
    wc = Counter(w for ln in base_lines for w in ln["words"] if len(w) >= 4 and w not in FUNC10_WORDS)
    cands = [w for w, c in wc.most_common(900) if 12 <= c <= 95]
    rng.shuffle(cands)

    distinct_pool = []
    used_cores, used_stems = set(), set()
    for w in cands:
        c = get_core(w)
        ns = strip_narrow(w)
        if len(c) < 1 or c in used_cores or ns in used_stems:
            continue
        if any(abs(len(w) - len(u)) <= 1 and is_lev1_cached(w, u) for u in distinct_pool):
            continue
        distinct_pool.append(w)
        used_cores.add(c)
        used_stems.add(ns)
        if len(distinct_pool) >= n_topics * pack_size:
            break

    n_act = max(2, len(distinct_pool) // pack_size)
    packs = [distinct_pool[t * pack_size : (t + 1) * pack_size] for t in range(n_act)]

    out, cur_key, cur_topic = [], None, 0
    for ln in base_lines:
        key = (ln["folio"], ln["para_id"])
        if key != cur_key:
            cur_key = key
            cur_topic = int(rng.integers(0, n_act))
        ws = list(ln["words"])
        pack = packs[cur_topic]
        for j in range(1, len(ws)):
            if ws[j] not in FUNC10_WORDS and rng.random() < alpha:
                ws[j] = pack[int(rng.integers(0, len(pack)))]
        d = dict(ln)
        d["words"] = ws
        d["cores"] = [get_core(x) for x in ws]
        out.append(d)
    return out


# =============================================================================
# 4. [PART 4] FEATURE-FAMILY DECOMPOSITION HELPERS
# =============================================================================
def extract_folio_feature_family(folio_lines: list, family: str, rank_map: dict[str, int]) -> list[str]:
    feats = []
    for ln in folio_lines:
        ws = ln["words"]
        if family == "slot_morph":
            prev_tag = None
            for j, w in enumerate(ws):
                p, _, s = decompose_pcs(w) if len(w) >= 2 else ("", w, "")
                pos = "I" if j == 0 else ("F" if j == len(ws) - 1 else "M")
                feats.append(f"sm:{pos}:{p}+{s}")
                if prev_tag is not None:
                    feats.append(f"smb:{prev_tag}>{p}+{s}")
                prev_tag = f"{p}+{s}"
        elif family == "core_seq":
            cs = [get_core(w) for w in ws]
            for c in cs:
                feats.append(f"cr:{c}")
            for a, b in zip(cs, cs[1:]):
                feats.append(f"crb:{a}_{b}")
        elif family == "top100_w":
            for w in ws:
                if rank_map.get(w, 999999) <= 100:
                    feats.append(f"w:{w}")
        elif family == "mid900_w":
            for w in ws:
                rk = rank_map.get(w, 999999)
                if 101 <= rk <= 1000:
                    feats.append(f"w:{w}")
        elif family == "rare_w":
            for w in ws:
                if rank_map.get(w, 999999) > 1000:
                    feats.append(f"w:{w}")
        elif family == "char3":
            for w in ws:
                sw = f"^{w}$"
                for i in range(len(sw) - 2):
                    feats.append(f"c3:{sw[i : i + 3]}")
        elif family == "char4":
            for w in ws:
                sw = f"^{w}$"
                for i in range(len(sw) - 3):
                    feats.append(f"c4:{sw[i : i + 4]}")
        elif family == "word":
            for w in ws:
                feats.append(f"w:{w}")
        elif family == "word_bigram":
            for a, b in zip(ws, ws[1:]):
                feats.append(f"bi:{a}_{b}")
        elif family == "combined":
            for w in ws:
                feats.append(f"w:{w}")
                sw = f"^{w}$"
                for i in range(len(sw) - 2):
                    feats.append(f"c3:{sw[i : i + 3]}")
            for a, b in zip(ws, ws[1:]):
                feats.append(f"bi:{a}_{b}")
        else:
            raise ValueError(family)
    return feats


def eval_family_logreg(split_pairs: list, family: str, seed: int = SEED):
    min_df = 3 if family in ("char3", "char4", "slot_morph") else 2
    y_true, y_prob = [], []
    top_real, top_syn = Counter(), Counter()
    n_sp = len(split_pairs)

    for tr_items, te_items in split_pairs:
        wc_tr = Counter(w for fls, y in tr_items if y == 1 for ln in fls for w in ln["words"])
        rank_map = {w: idx + 1 for idx, (w, _) in enumerate(wc_tr.most_common())}

        tr_docs = [extract_folio_feature_family(fls, family, rank_map) for fls, _ in tr_items]
        tr_y = [y for _, y in tr_items]
        te_docs = [extract_folio_feature_family(fls, family, rank_map) for fls, _ in te_items]
        te_y = [y for _, y in te_items]

        vec = TfidfVectorizer(analyzer=lambda x: x, lowercase=False, min_df=min_df, sublinear_tf=True)
        try:
            X_tr = vec.fit_transform(tr_docs)
            X_te = vec.transform(te_docs)
        except ValueError:
            return 50.0, 0.5000, [], []
        fnames = list(vec.get_feature_names_out())

        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(X_tr, tr_y)
        probs = clf.predict_proba(X_te)[:, 1]
        y_true.extend(te_y)
        y_prob.extend(probs.tolist())

        coefs = clf.coef_[0]
        order = np.argsort(coefs)
        for idx in order[-5:]:
            top_real[fnames[idx]] += float(coefs[idx]) / n_sp
        for idx in order[:5]:
            top_syn[fnames[idx]] += float(coefs[idx]) / n_sp

    acc = accuracy_score(y_true, [1 if p >= 0.5 else 0 for p in y_prob]) * 100.0
    auc = roc_auc_score(y_true, y_prob)
    return (
        acc,
        auc,
        sorted(top_real.items(), key=lambda x: -x[1])[:5],
        sorted(top_syn.items(), key=lambda x: x[1])[:5],
    )


def compute_lev1_within50_rate(lines: list) -> float:
    by_fol = defaultdict(list)
    for ln in lines:
        by_fol[ln["folio"]].extend(ln["words"])
    hits, tot = 0, 0
    for _, toks in by_fol.items():
        for i, w in enumerate(toks):
            tot += 1
            lw = len(w)
            win = set(toks[max(0, i - 50) : i])
            win.discard(w)
            if any(abs(lw - len(u)) <= 1 and is_lev1_cached(w, u) for u in win):
                hits += 1
    return 100.0 * hits / max(1, tot)


def compute_same_folio_lev1_type_share(lines: list) -> float:
    by_f = defaultdict(set)
    all_t = set()
    for ln in lines:
        f = ln["folio"]
        for w in ln["words"]:
            by_f[f].add(w)
            all_t.add(w)
    has_l1 = set()
    for _, ws in by_f.items():
        wl = sorted(ws)
        m = len(wl)
        for i in range(m):
            wi = wl[i]
            li = len(wi)
            for j in range(i + 1, m):
                wj = wl[j]
                if abs(li - len(wj)) <= 1 and is_lev1_cached(wi, wj):
                    has_l1.add(wi)
                    has_l1.add(wj)
    return 100.0 * len(has_l1) / max(1, len(all_t))


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    t0 = time.time()
    print("=" * 100)
    print("PHASE v7.0: RESIDUAL LOCAL-CLUSTER ANATOMY vs NON-LOCAL TOPICAL CO-OCCURRENCE GATE")
    print("=" * 100)
    print(f"Environment: Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries  : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"SEED = {SEED} | ZL3b-n.txt strictly read-only | Zero test-folio contact")
    print()

    # -------------------------------------------------------------------------
    # [PART 0] PROVENANCE & PARAGRAPH INVENTORY
    # -------------------------------------------------------------------------
    with open("ZL3b-n.txt", "rb") as f:
        sha256_zl = hashlib.sha256(f.read()).hexdigest()
    folios, folio_order, all_loci, stats = verify_backward_compatibility("ZL3b-n.txt")
    v63.annotate_after_fig(all_loci)

    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    ms_loci = [ln for ln in all_loci if ln["subtype"] in v63.ALL_MANUSCRIPT_SUBTYPES]

    print("[PART 0] PROVENANCE & P_body `<%>` PARAGRAPH INVENTORY")
    print(f"  ZL3b-n.txt SHA-256 : {sha256_zl}")
    print(f"  P_body canonical   : {len(body_lines)} lines, {sum(len(x['words']) for x in body_lines)} tokens, "
          f"{len({w for x in body_lines for w in x['words']})} types, {len({x['folio'] for x in body_lines})} folios")
    print(f"  Full-MS non-key    : {len(ms_loci)} lines, {sum(len(x['words']) for x in ms_loci)} tokens")

    sec_fols, sec_paras, fol_pcount = defaultdict(set), defaultdict(set), defaultdict(set)
    sec_lines, sec_toks = Counter(), Counter()
    for ln in body_lines:
        il = ln["illus"] or "?"
        f = ln["folio"]
        sec_fols[il].add(f)
        sec_paras[il].add((f, ln["para_id"]))
        fol_pcount[f].add(ln["para_id"])
        sec_lines[il] += 1
        sec_toks[il] += len(ln["words"])

    print(f"\n  {'Section ($I)':<20s} | {'Folios':>6s} | {'MultiParaF':>10s} | {'Paras':>6s} | {'Lines':>6s} | {'Tokens':>7s} | {'Tok/Para':>8s}")
    print("  " + "-" * 78)
    tot_mpf = sum(1 for _, ps in fol_pcount.items() if len(ps) >= 2)
    tot_paras = sum(len(ps) for ps in sec_paras.values())
    for il in ("H", "S", "B", "P", "C", "T", "A"):
        if il not in sec_fols:
            continue
        mpf = sum(1 for f in sec_fols[il] if len(fol_pcount[f]) >= 2)
        np_il = len(sec_paras[il])
        lbl = f"{il} ({ILLUS_NAMES.get(il, il)})"
        print(f"  {lbl:<20s} | {len(sec_fols[il]):6d} | {mpf:10d} | {np_il:6d} | {sec_lines[il]:6d} | "
              f"{sec_toks[il]:7d} | {sec_toks[il]/max(1,np_il):8.1f}")
    print(f"  {'TOTAL P_body':<20s} | {len(fol_pcount):6d} | {tot_mpf:10d} | {tot_paras:6d} | {len(body_lines):6d} | "
          f"{sum(sec_toks.values()):7d} | {sum(sec_toks.values())/max(1,tot_paras):8.1f}")

    dante_1to1 = build_dante_1to1_on_template(body_lines, seed=SEED)
    naibbe_pliny = build_naibbe_pliny_on_template(body_lines)

    # -------------------------------------------------------------------------
    # [STAGE A] LEAK-FREE 5x3 CROSS-FITTED & QUIRE-DISJOINT GKF(5) PROCEDURAL LADDER
    # -------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("[STAGE A] LEAK-FREE 5x3 NESTED CROSS-FITTED & QUIRE-DISJOINT GKF(5) PROCEDURAL LADDER")
    print("=" * 100, flush=True)

    r_map_b = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map_b.keys())
    fol_order_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in body_lines))}
    kf5 = KFold(n_splits=5, shuffle=True, random_state=SEED)

    cf_splits = {}
    oof_kf5 = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for m_tag, m_kind, c_mode in [
            ("C9c-HLI (v6.3 Base)", "C9c", "HLI"),
            ("C10a-HLI (+char4 LM)", "C10a", "HLI"),
            ("C10b-HLI (+W=12 ParaRec)", "C10b", "HLI"),
        ]:
            tm0 = time.time()
            tasks = [
                (
                    sp_i,
                    [b_fols[i] for i in tr_idx],
                    [b_fols[i] for i in te_idx],
                    body_lines,
                    m_kind,
                    c_mode,
                    3,
                    SEED + 900,
                    SEED + 4000,
                    420,
                )
                for sp_i, (tr_idx, te_idx) in enumerate(kf5.split(b_fols))
            ]
            sp_list, oof_l = [], []
            for tr_fols, te_fols, syn_tr_cf, syn_te in pool.map(_worker_outer_fold, tasks):
                oof_l.extend(syn_te)
                s_tr_m = group_lines_by_folio(syn_tr_cf)
                s_te_m = group_lines_by_folio(syn_te)
                sp_list.append((
                    [(r_map_b[f], 1) for f in tr_fols] + [(s_tr_m[f], 0) for f in tr_fols],
                    [(r_map_b[f], 1) for f in te_fols] + [(s_te_m[f], 0) for f in te_fols],
                ))

            oof_l.sort(key=lambda x: fol_order_idx[x["folio"]])
            cf_splits[m_tag] = sp_list
            oof_kf5[m_tag] = oof_l
            dw = eval_logreg_from_splits(sp_list, "word", SEED)
            db = eval_logreg_from_splits(sp_list, "word_bigram", SEED)
            dc = eval_logreg_from_splits(sp_list, "char3", SEED)
            dm = eval_logreg_from_splits(sp_list, "combined", SEED)
            print(
                f"  [5x3 Cross-Fit]  {m_tag:25s} ({time.time()-tm0:5.1f}s) | "
                f"word={dw[0]:5.1f}%/{dw[1]:.4f} | bi={db[0]:5.1f}%/{db[1]:.4f} | "
                f"c3={dc[0]:5.1f}%/{dc[1]:.4f} | comb={dm[0]:5.1f}%/{dm[1]:.4f}",
                flush=True,
            )

        # Strict Physical Quire-Disjoint GroupKFold(5) (Out-of-Sample Cross-Fitted Syn_tr)
        q_groups = [r_map_b[f][0]["quire"] or "UNK" for f in b_fols]
        gkf_q = GroupKFold(n_splits=5)
        oof_quire = {}
        for m_tag, m_kind, c_mode in [
            ("C9c-HLI (v6.3 Base)", "C9c", "HLI"),
            ("C10b-HLI (+W=12 ParaRec)", "C10b", "HLI"),
        ]:
            tm0 = time.time()
            tasks_q = [
                (
                    sp_i,
                    [b_fols[i] for i in tr_idx],
                    [b_fols[i] for i in te_idx],
                    body_lines,
                    m_kind,
                    c_mode,
                    2,
                    SEED + 1900,
                    SEED + 5200,
                    820,
                )
                for sp_i, (tr_idx, te_idx) in enumerate(gkf_q.split(b_fols, b_fols, q_groups))
            ]
            sp_q, oof_ql = [], []
            for tr_fols, te_fols, syn_tr_cf, syn_te in pool.map(_worker_outer_fold, tasks_q):
                oof_ql.extend(syn_te)
                s_tr_m = group_lines_by_folio(syn_tr_cf)
                s_te_m = group_lines_by_folio(syn_te)
                sp_q.append((
                    [(r_map_b[f], 1) for f in tr_fols] + [(s_tr_m[f], 0) for f in tr_fols],
                    [(r_map_b[f], 1) for f in te_fols] + [(s_te_m[f], 0) for f in te_fols],
                ))

            oof_ql.sort(key=lambda x: fol_order_idx[x["folio"]])
            oof_quire[m_tag] = oof_ql
            dw = eval_logreg_from_splits(sp_q, "word", SEED)
            db = eval_logreg_from_splits(sp_q, "word_bigram", SEED)
            dc = eval_logreg_from_splits(sp_q, "char3", SEED)
            dm = eval_logreg_from_splits(sp_q, "combined", SEED)
            print(
                f"  [Quire-Disjoint] {m_tag:25s} ({time.time()-tm0:5.1f}s) | "
                f"word={dw[0]:5.1f}%/{dw[1]:.4f} | bi={db[0]:5.1f}%/{db[1]:.4f} | "
                f"c3={dc[0]:5.1f}%/{dc[1]:.4f} | comb={dm[0]:5.1f}%/{dm[1]:.4f}",
                flush=True,
            )

        # ---------------------------------------------------------------------
        # [PART 1] DECONFOUNDED `<%>` PARAGRAPH-BOUNDARY RESET TEST
        # ---------------------------------------------------------------------
        print("\n" + "=" * 100)
        print("[PART 1] DECONFOUNDED `<%>` PARAGRAPH-BOUNDARY RESET TEST (Strictly Interior 1 <= j <= L-2)")
        print("  Unit = Folio (Paired Wilcoxon on Multi-Paragraph Folios; Zero P1-Gallows or Simpson Confound)")
        print("=" * 100)

        p1_suites = [
            ("REAL P_body (ALL)", body_lines),
            ("REAL $I=S (Star Recipes)", [ln for ln in body_lines if ln["illus"] == "S"]),
            ("REAL $I=H (Herbal)", [ln for ln in body_lines if ln["illus"] == "H"]),
            ("REAL $I=B+P (Baln+Pharm)", [ln for ln in body_lines if ln["illus"] in ("B", "P")]),
            ("C9c-HLI (OOF)", oof_kf5["C9c-HLI (v6.3 Base)"]),
            ("C10b-HLI (OOF, +W=12)", oof_kf5["C10b-HLI (+W=12 ParaRec)"]),
            ("Dante 1-to-1 (Ctrl+)", dante_1to1),
            ("Pliny+Naibbe v2 (Ctrl+)", naibbe_pliny),
        ]

        print(
            f"  {'Corpus / Subset':24s} | {'Lag':>3s} | {'Fols':>4s} | "
            f"{'SAME_BG vs CROSS_BG (Diff, %F+, Wilc p)':>43s} | "
            f"{'SAME_Lev1% vs CROSS_Lev1% (Wilc p)':>35s} | {'ContEq Diff (p)':>18s}"
        )
        print("  " + "-" * 138)
        for cname, clines in p1_suites:
            r_pb = eval_deconfounded_paragraph_boundary(clines, max_lag=3)
            for k in (1, 2, 3):
                rk = r_pb.get(k)
                if rk is None:
                    continue
                s_bg, c_bg, d_bg, pct_bg, p_bg = rk["nonid_bg"]
                s_lv, c_lv, _, _, p_lv = rk["nonid_lev1"]
                _, _, d_ce, _, p_ce = rk["content_eq"]
                print(
                    f"  {cname:24s} | k={k:1d} | {rk['n_fols']:4d} | "
                    f"{s_bg:.4f} vs {c_bg:.4f} ({d_bg:+.4f}, {pct_bg:4.1f}%, p={p_bg:.4f}) | "
                    f"{s_lv:5.2f}% vs {c_lv:5.2f}% (p={p_lv:.4f})   | "
                    f"{d_ce:+6.3f}% (p={p_ce:.4f})",
                    flush=True,
                )

        # ---------------------------------------------------------------------
        # [PART 2] 3-LEVEL CURVEBALL LOCK OUT-OF-QUIRE TOPICAL CO-OCCURRENCE GATE
        # ---------------------------------------------------------------------
        print("\n" + "=" * 100)
        print("[PART 2] 3-LEVEL CURVEBALL LOCK OUT-OF-QUIRE TOPICAL CO-OCCURRENCE GATE (Quire-Disjoint GKF(5))")
        print("  Pairs selected ONLY on 4/5 Train Quires via Stratum-Adjusted PMI (non-adjacent d>=2).")
        print("  Evaluated on unseen 1/5 Test Quires across 3 Fixed-Marginals Curveball Lock Levels:")
        print("    * Lock-1 (Stratum H,L,I) : Swaps paragraphs across test quires within (H,L,I)")
        print("    * Lock-2 (Quire Q,H,L,I) : Swaps paragraphs strictly inside each SINGLE test quire")
        print("    * Lock-3 (Folio)         : Swaps paragraphs strictly inside each SINGLE multi-para page")
        print("=" * 100, flush=True)

        cooc_corpora = [
            ("REAL Voynich (ALL P_body)", body_lines),
            ("C9c-HLI (Quire-OOF)", oof_quire["C9c-HLI (v6.3 Base)"]),
            ("C10b-HLI (Quire-OOF)", oof_quire["C10b-HLI (+W=12 ParaRec)"]),
            ("Dante 1-to-1 Cipher (Ctrl+)", dante_1to1),
            ("Pliny+Naibbe v2 Homoph.(Ctrl+)", naibbe_pliny),
        ]

        print(
            f"  {'Corpus':30s} | {'Pair Mode':19s} | "
            f"{'Lock-1 Stratum Z (p)':>23s} | {'Lock-2 Quire Z (p)':>23s} | {'Lock-3 Folio Z (p)':>23s}"
        )
        print("  " + "-" * 126)
        tasks_21 = [
            (clines, pmode, 250, 200, SEED)
            for _, clines in cooc_corpora
            for pmode in ("all_words", "distinct_root_words", "distinct_cores")
        ]
        labels_21 = [
            (cname, pmode)
            for cname, _ in cooc_corpora
            for pmode in ("all_words", "distinct_root_words", "distinct_cores")
        ]
        real_ex_map = {}
        for (cname, pmode), r3 in zip(labels_21, pool.map(_worker_cooc_task, tasks_21)):
            if cname.startswith("REAL"):
                real_ex_map[pmode] = r3
            s1, s2, s3 = r3["stratum"], r3["quire"], r3["folio"]
            print(
                f"  {cname:30s} | {pmode:19s} | "
                f"{s1['z']:+6.2f} (p={s1['p']:.4f},{s1['lift']:5.2f}x) | "
                f"{s2['z']:+6.2f} (p={s2['p']:.4f},{s2['lift']:5.2f}x) | "
                f"{s3['z']:+6.2f} (p={s3['p']:.4f},{s3['lift']:5.2f}x)",
                flush=True,
            )

        print("\n  [2.1b] REAL VOYNICH EXACT HIT COUNTS & TOP TRAIN-SELECTED EXAMPLES (Fold 0):")
        for pmode in ("all_words", "distinct_root_words", "distinct_cores"):
            r3 = real_ex_map[pmode]
            ex_s = ", ".join(f"({u},{v}: PMI={pm}, n={c})" for u, v, pm, c in r3["examples"])
            print(
                f"    {pmode:19s}: Stratum {r3['stratum']['obs']:.0f}/{r3['stratum']['null']:.1f} (n={r3['stratum']['n_paras']}p) | "
                f"Quire {r3['quire']['obs']:.0f}/{r3['quire']['null']:.1f} (n={r3['quire']['n_paras']}p) | "
                f"Folio {r3['folio']['obs']:.0f}/{r3['folio']['null']:.1f} (n={r3['folio']['n_paras']}p)"
            )
            print(f"      Fold0 Train Top Pairs: {ex_s}")

        # [2.2] Homogeneous Sub-Domain Checks
        print("\n  [2.2] HOMOGENEOUS SUB-DOMAIN OUT-OF-QUIRE DISTINCT-ROOT CHECKS ($I=S Recipes & H1-Herbal-A)")
        sub_suites = [
            ("REAL $I=S Starred Recipes", [ln for ln in body_lines if ln["illus"] == "S"]),
            ("C10b $I=S Starred Recipes", [ln for ln in oof_quire["C10b-HLI (+W=12 ParaRec)"] if ln["illus"] == "S"]),
            ("Dante $I=S Template (Ctrl+)", [ln for ln in dante_1to1 if ln["illus"] == "S"]),
            ("Naibbe-Pliny $I=S (Ctrl+)", [ln for ln in naibbe_pliny if ln["illus"] == "S"]),
            ("REAL H=1,I=H,L=A (95f Herbal)", [ln for ln in body_lines if (ln["hand"], ln["illus"], ln["lang"]) == ("1", "H", "A")]),
            ("C10b H=1,I=H,L=A (95f Herbal)", [ln for ln in oof_quire["C10b-HLI (+W=12 ParaRec)"] if (ln["hand"], ln["illus"], ln["lang"]) == ("1", "H", "A")]),
            ("Dante H=1,I=H,L=A (Ctrl+)", [ln for ln in dante_1to1 if (ln["hand"], ln["illus"], ln["lang"]) == ("1", "H", "A")]),
            ("Naibbe-Pliny H=1,I=H,L=A(Ctrl+)", [ln for ln in naibbe_pliny if (ln["hand"], ln["illus"], ln["lang"]) == ("1", "H", "A")]),
        ]
        print(
            f"  {'Sub-Domain Corpus':31s} | {'Lock-1 Stratum Z (p)':>23s} | "
            f"{'Lock-2 Quire Z (p)':>23s} | {'Lock-3 Folio Z (p)':>23s}"
        )
        print("  " + "-" * 108)
        tasks_22 = [(slines, "distinct_root_words", 150, 200, SEED + 17) for _, slines in sub_suites]
        for (sname, _), r3 in zip(sub_suites, pool.map(_worker_cooc_task, tasks_22)):
            s1, s2, s3 = r3["stratum"], r3["quire"], r3["folio"]
            print(
                f"  {sname:31s} | "
                f"{s1['z']:+6.2f} (p={s1['p']:.4f},{s1['lift']:5.2f}x) | "
                f"{s2['z']:+6.2f} (p={s2['p']:.4f},{s2['lift']:5.2f}x) | "
                f"{s3['z']:+6.2f} (p={s3['p']:.4f},{s3['lift']:5.2f}x)",
                flush=True,
            )

        # [2.3] Synthetic Topic-Pack Injection Power Curve across all 3 locks
        print("\n  [2.3] SYNTHETIC DISTINCT-ROOT TOPIC-PACK INJECTION POWER CURVE (12 Recipe Packs x 8 Words)")
        print("        Injected into C9c-HLI Quire-OOF across 8 Monte Carlo trials per rate alpha:")
        print(
            f"  {'Injected Topic %':18s} | {'Lock-1 Stratum Z (Pow .05/.01)':>31s} | "
            f"{'Lock-2 Quire Z (Pow .05/.01)':>30s} | {'Lock-3 Folio Z (Pow .05/.01)':>30s}"
        )
        print("  " + "-" * 118)
        base_c9_q = oof_quire["C9c-HLI (v6.3 Base)"]
        n_mc_pow = 8
        for alpha in (0.00, 0.03, 0.05, 0.08, 0.12, 0.20):
            pow_tasks = [
                (
                    inject_synthetic_topic_packs(
                        base_c9_q, alpha=alpha, seed=SEED + 7000 + tr_mc * 31 + int(alpha * 1000)
                    ),
                    "distinct_root_words",
                    250,
                    99,
                    SEED + tr_mc,
                )
                for tr_mc in range(n_mc_pow)
            ]
            acc_z = {lk: [] for lk in ("stratum", "quire", "folio")}
            acc_05, acc_01 = Counter(), Counter()
            for r3 in pool.map(_worker_cooc_task, pow_tasks):
                for lk in ("stratum", "quire", "folio"):
                    acc_z[lk].append(r3[lk]["z"])
                    if r3[lk]["p"] <= 0.05:
                        acc_05[lk] += 1
                    if r3[lk]["p"] <= 0.01:
                        acc_01[lk] += 1
            cols = [
                f"Z={np.mean(acc_z[lk]):+6.2f} ({100*acc_05[lk]/n_mc_pow:4.0f}%/{100*acc_01[lk]/n_mc_pow:4.0f}%)"
                for lk in ("stratum", "quire", "folio")
            ]
            print(f"  alpha = {100*alpha:5.1f}% tok | {cols[0]:>31s} | {cols[1]:>30s} | {cols[2]:>30s}", flush=True)

    # -------------------------------------------------------------------------
    # [PART 3] PROCEDURAL CLOSURE METRICS & HOMOGENEOUS H1-HERBAL + FULL-MS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("[PART 3] PROCEDURAL CLOSURE EVALUATION (OOF Structural Metrics, Homogeneous H1-Herbal & Full-MS)")
    print("=" * 100, flush=True)

    print("  [3.1] OOF STRUCTURAL, SHORT-RANGE SIMILARITY & SELF-CITATION METRICS (vs REAL P_body)")
    print(
        f"  {'Corpus / Model':25s} | {'Types':>5s} | {'Hpx%':>5s} | {'Heaps':>5s} | {'TF2_Z':>6s} | "
        f"{'WF_d1':>7s} | {'WF_d3':>7s} | {'WF_d10':>7s} | {'CoreMI':>7s} | {'ch/sh':>5s} | "
        f"{'d1%':>4s} | {'Len':>5s} | {'Lev1T%':>6s} | {'Lev1_50%':>8s}"
    )
    print("  " + "-" * 138)

    eval_corpora = [("REAL (P_body)", body_lines)] + [
        (k, oof_kf5[k])
        for k in ("C9c-HLI (v6.3 Base)", "C10a-HLI (+char4 LM)", "C10b-HLI (+W=12 ParaRec)")
    ]
    for m_lbl, m_lines in eval_corpora:
        ev = evaluate_corpus_v47(m_lines, n_shuf=40, seed=SEED)
        all_w = [w for ln in m_lines for w in ln["words"]]
        wc = Counter(all_w)
        hpx = 100.0 * sum(1 for c in wc.values() if c == 1) / max(1, len(wc))
        d1_eq = 100.0 * sum(
            1 for ln in m_lines for a, b in zip(ln["words"], ln["words"][1:]) if a == b
        ) / max(1, sum(max(0, len(ln["words"]) - 1) for ln in m_lines))
        mean_l = sum(len(w) for w in all_w) / max(1, len(all_w))
        l1_typ = compute_same_folio_lev1_type_share(m_lines)
        l1_w50 = compute_lev1_within50_rate(m_lines)
        print(
            f"  {m_lbl:25s} | {len(wc):5d} | {hpx:5.2f} | {ev['heaps_beta']:5.3f} | {ev['tf2_folio_z']:+6.2f} | "
            f"{ev['nonid_wf_d1_exc']:+7.4f} | {ev['nonid_wf_d3_exc']:+7.4f} | {ev['nonid_wf_d10_exc']:+7.4f} | "
            f"{ev['core_mi_int_exc']:+7.4f} | {ev['chsh_ratio']:5.3f} | "
            f"{d1_eq:4.2f} | {mean_l:5.3f} | {l1_typ:6.2f} | {l1_w50:7.2f}%",
            flush=True,
        )

    # [3.2] Homogeneous Single-Stratum Check (H=1, I=H, L=A, 95 Folios, Symmetric Cross-Fit)
    print("\n  [3.2] HOMOGENEOUS SINGLE-STRATUM BENCHMARK (H=1, I=H, L=A: 95 Folios, Symmetric Cross-Fit)")
    h1_lines = [ln for ln in body_lines if (ln["hand"], ln["illus"], ln["lang"]) == ("1", "H", "A")]
    h1_map = group_lines_by_folio(h1_lines)
    h1_fols = sorted(h1_map.keys())
    for m_lbl, m_kind in [
        ("C9b-HL (v6.3r Base)", "C9c"),
        ("C10a-HL (+char4 LM)", "C10a"),
        ("C10b-HL (+W=12 ParaRec)", "C10b"),
    ]:
        sp_h1 = []
        for sp_i, (tr_i, te_i) in enumerate(kf5.split(h1_fols)):
            tr_f = [h1_fols[i] for i in tr_i]
            te_f = [h1_fols[i] for i in te_i]
            tr_l = [ln for ln in h1_lines if ln["folio"] in set(tr_f)]
            te_l = [ln for ln in h1_lines if ln["folio"] in set(te_f)]
            syn_te = fit_and_generate_lazy(tr_l, te_l, m_kind, "HL", SEED + 3100 + sp_i * 19)
            ikf = KFold(n_splits=2, shuffle=True, random_state=610 + sp_i)
            syn_tr_cf = []
            for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
                itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
                ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
                syn_tr_cf.extend(fit_and_generate_lazy(itr_l, ival_l, m_kind, "HL", SEED + 6100 + sp_i * 41 + isp_i * 7))
            s_tr_m = group_lines_by_folio(syn_tr_cf)
            s_te_m = group_lines_by_folio(syn_te)
            sp_h1.append((
                [(h1_map[f], 1) for f in tr_f] + [(s_tr_m[f], 0) for f in tr_f],
                [(h1_map[f], 1) for f in te_f] + [(s_te_m[f], 0) for f in te_f],
            ))
        dw = eval_logreg_from_splits(sp_h1, "word", SEED)
        db = eval_logreg_from_splits(sp_h1, "word_bigram", SEED)
        dc = eval_logreg_from_splits(sp_h1, "char3", SEED)
        dm = eval_logreg_from_splits(sp_h1, "combined", SEED)
        print(
            f"  {m_lbl:25s} | word={dw[0]:5.1f}%/{dw[1]:.4f} | bi={db[0]:5.1f}%/{db[1]:.4f} | "
            f"c3={dc[0]:5.1f}%/{dc[1]:.4f} | comb={dm[0]:5.1f}%/{dm[1]:.4f}",
            flush=True,
        )

    # [3.3] Full-Manuscript C10-Unified (35,830 tokens, Symmetric Cross-Fit)
    print("\n  [3.3] FULL-MANUSCRIPT C10-UNIFIED (35,830 TOKENS, SYMMETRIC CROSS-FIT BY DOMAIN)")
    r_map_ms = group_lines_by_folio(ms_loci)
    ms_fols = sorted(r_map_ms.keys())
    sp_ms_dom = defaultdict(list)

    def _gen_nb(tl, sd, bundle):
        rng = np.random.default_rng(sd)
        out = []
        for ln in tl:
            if ln["subtype"] == "P_body":
                continue
            d = dict(ln)
            d["words"] = v63.gen_nonbody_line(bundle, ln, rng, bundle["tr_body_vocab"])
            d["cores"] = [get_core(x) for x in d["words"]]
            out.append(d)
        return out

    for sp_i, (tr_idx, te_idx) in enumerate(kf5.split(ms_fols)):
        tr_fols = [ms_fols[i] for i in tr_idx]
        te_fols = [ms_fols[i] for i in te_idx]
        tr_loci = [ln for ln in ms_loci if ln["folio"] in set(tr_fols)]
        te_loci = [ln for ln in ms_loci if ln["folio"] in set(te_fols)]

        sb_te = fit_and_generate_lazy(
            [ln for ln in tr_loci if ln["subtype"] == "P_body"],
            [ln for ln in te_loci if ln["subtype"] == "P_body"],
            "C10b",
            "HLI",
            SEED + 7300 + sp_i * 29,
        )
        rb_outer = v63.build_register_params(tr_loci)
        syn_te = sb_te + _gen_nb(te_loci, SEED + 7400 + sp_i * 31, rb_outer)

        ikf = KFold(n_splits=2, shuffle=True, random_state=920 + sp_i)
        syn_tr_cf = []
        for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_fols)):
            itr_l = [ln for ln in tr_loci if ln["folio"] in {tr_fols[j] for j in itr_i}]
            ival_l = [ln for ln in tr_loci if ln["folio"] in {tr_fols[j] for j in ival_i}]
            ib_val = fit_and_generate_lazy(
                [ln for ln in itr_l if ln["subtype"] == "P_body"],
                [ln for ln in ival_l if ln["subtype"] == "P_body"],
                "C10b",
                "HLI",
                SEED + 7600 + sp_i * 53 + isp_i * 11,
            )
            rb_in = v63.build_register_params(itr_l)
            syn_tr_cf.extend(ib_val + _gen_nb(ival_l, SEED + 7800 + sp_i * 59 + isp_i * 13, rb_in))

        for dname, dfilt in [
            ("All_MS (35,830 tok)", lambda x: True),
            ("P_body (31,893 tok)", lambda x: x["subtype"] == "P_body"),
            ("Cc_R (2,375 tok)", lambda x: x["subtype"] in ("Cc_circular_prose", "R_radial")),
            ("Labels (1,034 tok)", lambda x: x["subtype"] in v63.CLEAN_OBJECT_LABEL_SUBTYPES),
        ]:
            rm_d = group_lines_by_folio([x for x in ms_loci if dfilt(x)])
            sm_tr = group_lines_by_folio([x for x in syn_tr_cf if dfilt(x)])
            sm_te = group_lines_by_folio([x for x in syn_te if dfilt(x)])
            tr_fd = [f for f in tr_fols if f in rm_d and f in sm_tr]
            te_fd = [f for f in te_fols if f in rm_d and f in sm_te]
            sp_ms_dom[dname].append((
                [(rm_d[f], 1) for f in tr_fd] + [(sm_tr[f], 0) for f in tr_fd],
                [(rm_d[f], 1) for f in te_fd] + [(sm_te[f], 0) for f in te_fd],
            ))

    print(f"  {'Domain':22s} | {'word Acc/AUC':>16s} | {'bi Acc/AUC':>16s} | {'c3 Acc/AUC':>16s} | {'comb Acc/AUC':>16s}")
    print("  " + "-" * 96)
    for dname in ("All_MS (35,830 tok)", "P_body (31,893 tok)", "Cc_R (2,375 tok)", "Labels (1,034 tok)"):
        sps = sp_ms_dom[dname]
        dw = eval_logreg_from_splits(sps, "word", SEED)
        try:
            db = eval_logreg_from_splits(sps, "word_bigram", SEED)
            bi_s = f"{db[0]:5.1f}% / {db[1]:.4f}"
        except ValueError:
            bi_s = "  n/a (1-word)"
        dc = eval_logreg_from_splits(sps, "char3", SEED)
        dm = eval_logreg_from_splits(sps, "combined", SEED)
        print(
            f"  {dname:22s} | {dw[0]:5.1f}% / {dw[1]:.4f} | {bi_s:>16s} | "
            f"{dc[0]:5.1f}% / {dc[1]:.4f} | {dm[0]:5.1f}% / {dm[1]:.4f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # [PART 4] EXACT FEATURE-FAMILY ANATOMY OF P_body SEPARABILITY (5x3 CROSS-FIT)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("[PART 4] FEATURE-FAMILY DECOMPOSITION OF P_body SEPARABILITY (Symmetric 5x3 Cross-Fit)")
    print("=" * 100)

    families = [
        ("slot_morph", "Slot Morphology `(pref,suf)` Only"),
        ("core_seq", "Core Sequence (`core` 1g+2g) Only"),
        ("top100_w", "Top-100 Frequent Words Only"),
        ("mid900_w", "Medium Words (`Rank 101..1000`)"),
        ("rare_w", "Rare Tail Words (`Rank > 1000`)"),
        ("word_bigram", "Within-Line Word Bigrams (`bi`)"),
        ("char3", "Character 3-grams (`char3`)"),
        ("char4", "Character 4-grams (`char4`)"),
        ("word", "All Surface Words (`word`)"),
        ("combined", "Combined (`word + bi + char3`)"),
    ]

    print(
        f"  {'Feature Family':35s} | {'C9c-HLI Acc / AUC':>18s} | {'C10a-HLI Acc / AUC':>18s} | "
        f"{'C10b-HLI Acc / AUC':>18s} | {'Delta AUC (C9->C10b)':>20s}"
    )
    print("  " + "-" * 120)
    top_feats_c10b = {}
    for fkey, flbl in families:
        r9 = eval_family_logreg(cf_splits["C9c-HLI (v6.3 Base)"], fkey, SEED)
        r10a = eval_family_logreg(cf_splits["C10a-HLI (+char4 LM)"], fkey, SEED)
        r10b = eval_family_logreg(cf_splits["C10b-HLI (+W=12 ParaRec)"], fkey, SEED)
        top_feats_c10b[fkey] = (r10b[2], r10b[3])
        d_auc = r10b[1] - r9[1]
        print(
            f"  {flbl:35s} | {r9[0]:5.1f}% / {r9[1]:.4f}  | {r10a[0]:5.1f}% / {r10a[1]:.4f}  | "
            f"{r10b[0]:5.1f}% / {r10b[1]:.4f}  | {d_auc:+19.4f}",
            flush=True,
        )

    print("\n  [4.2] TOP RESIDUAL FEATURES AFTER C10b-HLI (+More REAL / -More C10b):")
    for fkey in ("combined", "char3", "word"):
        tr_f, ts_f = top_feats_c10b[fkey]
        r_str = ", ".join(f"{k}({v:+.2f})" for k, v in tr_f)
        s_str = ", ".join(f"{k}({v:+.2f})" for k, v in ts_f)
        print(f"    Mode `{fkey}`:")
        print(f"      More REAL : {r_str}")
        print(f"      More C10b : {s_str}")

    with open("ZL3b-n.txt", "rb") as f:
        sha256_end = hashlib.sha256(f.read()).hexdigest()
    assert sha256_end == sha256_zl, "ZL3b-n.txt SHA-256 mismatch!"

    print("\n" + "=" * 100)
    print(f"DONE in {time.time() - t0:.1f}s (SEED={SEED}, ZL3b-n.txt SHA-256 verified unchanged, exit=0)")
    print("=" * 100)


if __name__ == "__main__":
    main()
