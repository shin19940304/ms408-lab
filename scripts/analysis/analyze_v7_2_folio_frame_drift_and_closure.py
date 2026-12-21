#!/usr/bin/env python3
"""
Voynich Manuscript (`ZL3b-n.txt`) Phase v7.2 Analysis Script:
Empirical Anatomy of Multi-Page Morphological Frame Waves & Full-204-Folio Zero-Meaning Closure (`C11b-Wave`).

Executes a 4-part zero-leakage empirical verification suite (`SEED = 42`, strictly read-only on `ZL3b-n.txt`):
  [PART 0] Corpus Provenance, SHA-256 Read-Only Verification (`ZL3b-n.txt`), and Symmetric Cross-Fitted
           Model Suite (`C9c-HLI`, `C10c-HLI`, `C11a-CleanPos`, `C11b-Wave`) under Quire-Disjoint `GKF(5)`
           and `5x2` Folio Cross-Fitting.
  [PART 1] Empirical Discovery of Multi-Page Scribal Frame Waves vs Page-Topic Hypothesis:
           - [1.1] Single-Scribe, Single-Genre Binomial Over-Dispersion (`D = Var_obs / Var_binom`,
                   `2,000`-permutation exact p-values) across `Scribe-1 Herbal-A (95f)`,
                   `Scribe-2 Balneological-B (19f)`, `Scribe-3 Starred-Recipe-B (22f)`, `Currier A`, `Currier B`.
           - [1.2] 4-Scale Physical Continuity Staircase: Same-Page Top vs Bottom Half Paragraphs ->
                   Same-Leaf Front vs Back (`r <-> v`, depicting DIFFERENT plants!) ->
                   Next Physical Leaf (`v -> next_r`) -> Distant Quires, plus verbatim leaf-pair profiles.
           - [1.3] Direct Wave Reproduction Audit (`REAL` vs `C10c-HLI` vs `C11a-CleanPos` vs `C11b-Wave`).
  [PART 2] Stepwise Non-Semantic Closure & 10-Family Residual Decomposition (`ALL 204 P_body Folios`):
           - [2.1] Physical Layout & `<->` Drawing-Edge Profile (`<%>` gallows, `before-<->` length squeeze,
                   `after-<->` `qo-` suppression).
           - [2.2] Quire-Disjoint `GKF(5)` Stepwise Ablation (`C9c -> C10c -> C11a -> C11b-Wave`) with
                   exact two-sided binomial test against `50.0%` coin-flip (`2N = 408` folio documents),
                   verified across both `v7.1` and `v7.0r` Quire-Disjoint random seeds.
           - [2.3] 10-Family Feature Decomposition (`slot_morph`, `core_seq`, `top100_w`, `mid900_w`,
                   `rare_w`, `word_bigram`, `char3`, `char4`, `word`, `combined`) & Top Residual Weights.
  [PART 3] Homogeneous Sub-Domains (`Scribe-1 Herbal-A 95f`, `Currier A 114f`, `Currier B 81f`),
           Global Structural & Topic-Null Fidelity, and Full-Manuscript `35,830`-Token `C11b-Unified` Closure.

Single reproducible script -> logs/run_v7_2_folio_frame_drift_and_closure.log (1-to-1 with v7.2 reports).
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
import time

import numpy as np
import scipy
from scipy.stats import binomtest, pearsonr
import sklearn
from sklearn.model_selection import GroupKFold, KFold

from analyze_v4_7_audit_and_mechanism import evaluate_corpus_v47
from analyze_v5_6_leakfree_c8_and_audit import eval_logreg_from_splits, group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_0_residual_cluster_and_topic_gate as v70
import audit_v7_0_carbon_review as aud70
from voynich_parser_v6 import CLEAN_OBJECT_LABEL_SUBTYPES, verify_backward_compatibility

SEED = 42
GALLOWS_CHARS = {"k", "t", "p", "f"}

decompose_pcs = aud70.decompose_pcs
get_core = aud70.get_core
FUNC10_WORDS = aud70.FUNC10_WORDS

PREF_KEYS = ("pf:qo", "pf:okot", "pf:o", "pf:chsh", "pf:cor", "pf:bare")
SUF_KEYS = ("sf:in", "sf:dy", "sf:ey", "sf:y", "sf:lr", "sf:0")
BENCH_KEYS = ("bn:ch", "bn:sh")
ALL_WAVE_KEYS = PREF_KEYS + SUF_KEYS + BENCH_KEYS


# =============================================================================
# 0. MORPHOLOGICAL FRAME PARTITION & FOLIO ORDER HELPERS
# =============================================================================
def _pref_tag(w: str) -> str:
    if w.startswith("qo"):
        return "pf:qo"
    if w.startswith(("ok", "ot")):
        return "pf:okot"
    if w.startswith("o"):
        return "pf:o"
    if w.startswith(("ch", "sh")):
        return "pf:chsh"
    if w.startswith(("d", "s", "l", "r", "y")):
        return "pf:cor"
    return "pf:bare"


def _suf_tag(w: str) -> str:
    if w.endswith("m"):
        return "sf:m"
    if w.endswith(("aiin", "iin", "ain", "in")):
        return "sf:in"
    if w.endswith(("edy", "eedy", "dy")):
        return "sf:dy"
    if w.endswith(("ey", "eey")):
        return "sf:ey"
    if w.endswith("y"):
        return "sf:y"
    if w.endswith(("ol", "al", "or", "ar")):
        return "sf:lr"
    return "sf:0"


def _bench_tag(w: str) -> str | None:
    has_ch = "ch" in w
    has_sh = "sh" in w
    if has_ch and not has_sh:
        return "bn:ch"
    if has_sh and not has_ch:
        return "bn:sh"
    return None


def _folio_sort_key(fol: str) -> tuple[int, int, str]:
    num = ""
    for ch in fol[1:]:
        if ch.isdigit():
            num += ch
        else:
            break
    n = int(num) if num else 0
    side = 0 if "r" in fol[1 + len(num) :] else 1
    return (n, side, fol)


def annotate_before_and_after_fig(loci: list[dict]) -> None:
    """Annotate purely physical `<->` drawing-break left (`before_fig_idx`) and right (`after_fig_idx`) token indices."""
    v63.annotate_after_fig(loci)
    for ln in loci:
        aft = ln.get("after_fig_idx", set())
        ln["before_fig_idx"] = {j - 1 for j in aft if j - 1 >= 0}


# =============================================================================
# 1. C11 ZERO-MEANING PROCEDURAL GENERATOR (`C11a-CleanPos` & `C11b-Wave`)
# =============================================================================
def _build_pos_sqrt_char4_lm(words_list: list[str]) -> dict:
    """
    Strictly TRAIN-only sublinear (`sqrt(cnt_w)`) char4/char3 LM (`lam4 = 0.90`).
    Trained separately per positional slot (`p1_start`, `p2_start`, `mid`, `line_end`,
    `before_fig`, `after_fig`) so line-final `-am/-om` codas never leak into line-interior
    novel words while dampening ultra-frequent tokens (`daiin x 750` -> `27.4`).
    """
    c4_counts = defaultdict(Counter)
    c3_counts = defaultdict(Counter)
    c2_counts = defaultdict(Counter)
    valid_c4 = set()
    valid_c3 = set()

    for w, cnt_w in Counter(words_list).items():
        if len(w) < 2:
            continue
        wt = math.sqrt(float(cnt_w))
        s = f"^{w}$"
        ls = len(s)
        for i in range(ls - 1):
            c2_counts[s[i]][s[i + 1]] += wt
        for i in range(ls - 2):
            g3 = s[i : i + 3]
            valid_c3.add(g3)
            c3_counts[(s[i], s[i + 1])][s[i + 2]] += wt
        for i in range(ls - 3):
            g4 = s[i : i + 4]
            valid_c4.add(g4)
            c4_counts[(s[i], s[i + 1], s[i + 2])][s[i + 3]] += wt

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
    lam4 = 0.90
    for (p3, p2, p1), cnt4 in c4_counts.items():
        tot4 = sum(cnt4.values())
        if tot4 < 2.0:
            continue
        base3 = p3_map.get((p2, p1), {})
        all_ch = sorted(set(cnt4.keys()) | set(base3.keys()))
        wts = [lam4 * (cnt4.get(ch, 0.0) / tot4) + (1.0 - lam4) * base3.get(ch, 0.0) for ch in all_ch]
        s_w = sum(wts)
        if s_w > 0:
            ft4[(p3, p2, p1)] = (all_ch, tuple(np.cumsum([x / s_w for x in wts]).tolist()))

    return {"ft4": ft4, "ft3": ft3, "ft2": ft2, "valid_c4": valid_c4, "valid_c3": valid_c3}


def _estimate_train_wave_params(train_lines: list[dict]) -> dict:
    """
    Strictly TRAIN-only empirical estimator of folio-to-folio excess binomial dispersion `sigma_k`
    and within-quire lag-1 folio wave autocorrelation `rho_k` across prefix, suffix, and `ch/sh` frames.
    Zero test-folio contact.
    """
    by_f = defaultdict(list)
    f_quire = {}
    for ln in train_lines:
        f = ln["folio"]
        f_quire[f] = ln.get("quire", "")
        by_f[f].extend(ln["words"])

    fols = [f for f in sorted(by_f.keys(), key=_folio_sort_key) if len(by_f[f]) >= 25]
    if len(fols) < 8:
        return {k: (0.0, 0.38) for k in ALL_WAVE_KEYS}

    n_arr = np.array([len(by_f[f]) for f in fols], dtype=np.float64)
    wave_params = {}

    for fk in ALL_WAVE_KEYS:
        if fk.startswith("pf:"):
            c_arr = np.array([sum(1 for w in by_f[f] if _pref_tag(w) == fk) for f in fols], dtype=np.float64)
            denom_arr = n_arr
        elif fk.startswith("sf:"):
            c_arr = np.array([sum(1 for w in by_f[f] if _suf_tag(w) == fk) for f in fols], dtype=np.float64)
            denom_arr = n_arr
        else:
            c_arr = np.array([sum(1 for w in by_f[f] if _bench_tag(w) == fk) for f in fols], dtype=np.float64)
            denom_arr = np.maximum(
                1.0,
                np.array([sum(1 for w in by_f[f] if _bench_tag(w) is not None) for f in fols], dtype=np.float64),
            )

        p_bar = float(c_arr.sum()) / max(1.0, float(denom_arr.sum()))
        if p_bar < 0.025 or p_bar > 0.95:
            wave_params[fk] = (0.0, 0.38)
            continue
        rates = c_arr / denom_arr
        obs_var = float(np.var(rates, ddof=1))
        binom_var = float(np.mean(p_bar * (1.0 - p_bar) / denom_arr))
        excess_var = max(0.0, obs_var - binom_var)
        denom_scale = max(0.055, p_bar * (1.0 - p_bar))
        sigma = min(0.42, math.sqrt(excess_var) / denom_scale * 1.05)

        z_rates = (rates - p_bar) / max(1e-6, math.sqrt(obs_var))
        xs, ys = [], []
        for i in range(len(fols) - 1):
            if f_quire[fols[i]] == f_quire[fols[i + 1]]:
                xs.append(z_rates[i])
                ys.append(z_rates[i + 1])
        if len(xs) >= 6:
            xa, ya = np.array(xs), np.array(ys)
            rho = float(np.corrcoef(xa, ya)[0, 1]) if (np.std(xa) > 1e-6 and np.std(ya) > 1e-6) else 0.38
            rho = max(0.15, min(0.72, rho))
        else:
            rho = 0.38
        wave_params[fk] = (sigma, rho)
    return wave_params


def build_c11_body_params(train_lines: list[dict], global_c4: Counter | None = None) -> dict:
    """Strictly TRAIN-only parameter builder for `C11a-CleanPos` and `C11b-Wave`."""
    sg = aud70.build_c10c_body_params(train_lines)
    all_words = [w for ln in train_lines for w in ln["words"]]
    p1_words, p2_words, mid_words, end_words, aft_words, bef_words = [], [], [], [], [], []

    for ln in train_lines:
        ws = ln["words"]
        L = len(ws)
        if not L:
            continue
        aft_s = ln.get("after_fig_idx", set())
        bef_s = ln.get("before_fig_idx", set())
        if ln.get("is_para_start", False):
            p1_words.append(ws[0])
        else:
            p2_words.append(ws[0])
        for j in range(1, L):
            if j in aft_s:
                aft_words.append(ws[j])
            elif j in bef_s:
                bef_words.append(ws[j])
            elif j == L - 1:
                end_words.append(ws[j])
            else:
                mid_words.append(ws[j])
        if 0 in bef_s:
            bef_words.append(ws[0])

    # Add purely layout-conditioned `before_fig` (`before-<->`) slot table strictly from TRAIN
    if len(bef_words) >= 25:
        wc_b = Counter(bef_words)
        tot_b = float(sum(wc_b.values()))
        ws_b = sorted(wc_b.keys())
        probs_b = np.array([wc_b[w] / tot_b for w in ws_b], dtype=np.float64)
        pcs_b = [decompose_pcs(w) if len(w) >= 2 else ("", w, "") for w in ws_b]
        c_idx_b = defaultdict(list)
        for idx_w, pc in enumerate(pcs_b):
            if pc[1]:
                c_idx_b[pc[1]].append(idx_w)
        c_idx_b = {c: np.array(ix, dtype=np.int32) for c, ix in c_idx_b.items()}
        wc_all = Counter(all_words)
        top_short = {w for w, _ in wc_all.most_common(90) if len(w) <= 4}
        prot_b = np.array(
            [
                (len(w) <= 3) or (pcs_b[i][1] == "") or (w in top_short) or (w in FUNC10_WORDS)
                for i, w in enumerate(ws_b)
            ],
            dtype=np.bool_,
        )
        p_prot_b = float(probs_b[prot_b].sum())
        dm_b = ~prot_b
        sg["slot_tables"]["before_fig"] = {
            "words": ws_b,
            "probs": probs_b,
            "pcs": pcs_b,
            "c_idx": c_idx_b,
            "prot_mask": prot_b,
            "drift_mask": dm_b,
            "p_prot_mass": p_prot_b,
            "p_drift_mass": max(0.0, 1.0 - p_prot_b),
            "has_drift": bool(max(0.0, 1.0 - p_prot_b) > 1e-9 and np.any(dm_b)),
            "c_idx_drift": {c: arr[dm_b[arr]] for c, arr in c_idx_b.items() if len(arr[dm_b[arr]]) > 0},
        }

    sg["lm4_general"] = _build_pos_sqrt_char4_lm(all_words)
    sg["lm4_mid"] = _build_pos_sqrt_char4_lm(mid_words) if len(mid_words) >= 60 else sg["lm4_general"]
    sg["lm4_end"] = _build_pos_sqrt_char4_lm(end_words) if len(end_words) >= 40 else sg["lm4_general"]
    sg["lm4_p1"] = _build_pos_sqrt_char4_lm(p1_words) if len(p1_words) >= 40 else sg["lm4_general"]
    sg["lm4_p2"] = _build_pos_sqrt_char4_lm(p2_words) if len(p2_words) >= 40 else sg["lm4_mid"]
    sg["lm4_aft"] = _build_pos_sqrt_char4_lm(aft_words) if len(aft_words) >= 30 else sg["lm4_general"]
    sg["lm4_bef"] = _build_pos_sqrt_char4_lm(bef_words) if len(bef_words) >= 30 else sg["lm4_mid"]
    sg["global_c4"] = global_c4 if global_c4 is not None else sg["c4_cnt"]

    for sname, tbl in sg["slot_tables"].items():
        pf_idx, sf_idx, bn_idx = defaultdict(list), defaultdict(list), defaultdict(list)
        for i, w in enumerate(tbl["words"]):
            pf_idx[_pref_tag(w)].append(i)
            sf_idx[_suf_tag(w)].append(i)
            bt = _bench_tag(w)
            if bt is not None:
                bn_idx[bt].append(i)
        tbl["pf_idx"] = {k: np.array(v, dtype=np.int32) for k, v in pf_idx.items()}
        tbl["sf_idx"] = {k: np.array(v, dtype=np.int32) for k, v in sf_idx.items()}
        tbl["bn_idx"] = {k: np.array(v, dtype=np.int32) for k, v in bn_idx.items()}
        tbl["bn_union"] = np.array(sorted(bn_idx.get("bn:ch", []) + bn_idx.get("bn:sh", [])), dtype=np.int32)

    sg["wave_params"] = _estimate_train_wave_params(train_lines)
    return sg


def gen_c11_body_folio(sg: dict, folio_lines: list[dict], seed: int, wave_mults: dict | None = None) -> list[dict]:
    """
    Generate synthetic `P_body` lines for a single folio using strictly TRAIN-fitted `sg`:
      - `wave_mults=None` -> `C11a-CleanPos`
      - `wave_mults=dict` -> `C11b-Wave` (modulated by unbiased Quire-Continuous AR(1) page wave)
    """
    rng = np.random.default_rng(seed)
    slot_tables = sg["slot_tables"]
    core_trans_ratio = sg["core_trans_ratio"]
    fast_bi = sg["fast_lex_bigrams"]
    lm_map = {
        "p1_start": sg["lm4_p1"],
        "p2_start": sg["lm4_p2"],
        "after_fig": sg["lm4_aft"],
        "before_fig": sg["lm4_bef"],
        "pend_last": sg["lm4_end"],
        "reg_end_y": sg["lm4_end"],
        "reg_end_ny": sg["lm4_end"],
        "mid_y": sg["lm4_mid"],
        "mid_ny": sg["lm4_mid"],
    }
    lm4_gen = sg["lm4_general"]
    c4_cnt = sg["c4_cnt"]
    global_c4 = sg["global_c4"]
    valid_c3 = lm4_gen["valid_c3"]
    train_vocab = sg["train_vocab"]

    fol_a = 0.36
    loc_a = 0.58
    decay = 0.91
    core_mix = 0.68
    p_novel = min(0.22, max(0.05, sg["est_oov_rate"] * 0.54))
    p_rec_edit = 0.036
    p_fol_reuse = 0.002
    rep_brake = 0.35
    W_REC = 12

    tc = sg["top_cores"]
    fav_c = set(rng.choice(tc, size=min(9, len(tc)), replace=False).tolist()) if tc else set()
    slot_reach_rate = max(0.65, 1.0 - (p_novel + p_rec_edit * 0.70))

    fol_base_probs = {}
    fol_drift_target = {}
    for sname, tbl in slot_tables.items():
        bp = tbl["probs"].copy()

        if wave_mults:
            # 1) Bench `ch/sh` wave renormalized strictly inside `bn_union` (non-bench words keep 100% mass)
            bn_u = tbl["bn_union"]
            if len(bn_u) > 0:
                m_before = float(bp[bn_u].sum())
                if m_before > 1e-12:
                    for bk in BENCH_KEYS:
                        ix = tbl["bn_idx"].get(bk)
                        if ix is not None and len(ix) > 0:
                            bp[ix] *= wave_mults.get(bk, 1.0)
                    m_after = float(bp[bn_u].sum())
                    if m_after > 1e-12:
                        bp[bn_u] *= m_before / m_after
            # 2) Prefix & Suffix partition waves (`sf:m` kept neutral at 1.0)
            for pk in PREF_KEYS:
                ix = tbl["pf_idx"].get(pk)
                if ix is not None and len(ix) > 0:
                    bp[ix] *= wave_mults.get(pk, 1.0)
            for sk in SUF_KEYS:
                ix = tbl["sf_idx"].get(sk)
                if ix is not None and len(ix) > 0:
                    bp[ix] *= wave_mults.get(sk, 1.0)
            s_bp = float(bp.sum())
            if s_bp > 1e-12:
                bp /= s_bp

        pm = tbl["prot_mask"]
        dm = tbl["drift_mask"]
        p_prot_raw = float(bp[pm].sum())
        p_prot_target = (
            min(0.92, p_prot_raw * (1.0 + 0.50 * (1.0 / slot_reach_rate - 1.0))) if np.any(dm) else p_prot_raw
        )
        if p_prot_raw > 1e-12 and np.any(pm):
            bp[pm] *= p_prot_target / p_prot_raw
        p_drift_t = max(0.0, 1.0 - float(bp[pm].sum()))
        fol_drift_target[sname] = p_drift_t

        c_idx_d = tbl["c_idx_drift"]
        for c in fav_c:
            va = c_idx_d.get(c)
            if va is not None:
                bp[va] *= (1.0 + fol_a)
        if tbl["has_drift"] and p_drift_t > 1e-12:
            sd = float(bp[dm].sum())
            if sd > 1e-12:
                bp[dm] *= p_drift_t / sd
        fol_base_probs[sname] = bp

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
        probs = fol_base_probs[sname].copy()
        c_idx_d = tbl["c_idx_drift"]
        changed = False

        if loc_a > 0.0 and loc_c:
            for c, lv in loc_c.items():
                va = c_idx_d.get(c)
                if va is not None:
                    probs[va] *= (1.0 + loc_a * lv)
                    changed = True

        if core_mix > 0.0 and prev_c:
            rmap = core_trans_ratio.get(prev_c)
            if rmap:
                for cn, r in rmap.items():
                    va = c_idx_d.get(cn)
                    if va is not None:
                        probs[va] *= ((1.0 - core_mix) + core_mix * r)
                        changed = True

        if changed and tbl["has_drift"]:
            dm = tbl["drift_mask"]
            sd = float(probs[dm].sum())
            if sd > 1e-12:
                probs[dm] *= fol_drift_target[sname] / sd

        csum = np.cumsum(probs)
        tot = float(csum[-1])
        idx = int(np.searchsorted(csum, rng.random() * tot)) if tot > 0 else 0
        idx = min(idx, len(tbl["words"]) - 1)
        return tbl["words"][idx], tbl["pcs"][idx]

    def _draw_wave_novel(slot_name: str) -> str:
        use_lm = lm_map.get(slot_name, lm4_gen)
        best_w = "otaiin"
        best_sc = -1.0
        n_cands = 3 if wave_mults else 1
        for _c in range(n_cands):
            cand_w = "otaiin"
            for _try in range(10):
                cw = v70._sample_char4_interp_word(use_lm, rng, min_len=3, max_len=10, avoid_vocab=train_vocab)
                sw = f"^{cw}$"
                if len(sw) >= 5 and global_c4.get(sw[:4], 0) >= 2 and global_c4.get(sw[-4:], 0) >= 2:
                    if all(global_c4.get(sw[k : k + 4], 0) >= 1 for k in range(len(sw) - 3)):
                        cand_w = cw
                        break
                if _try == 9:
                    cand_w = cw
            if not wave_mults:
                return cand_w
            # Exact Gumbel-max / inverse-exponential race proportional to folio `wave_mults`
            w_m = wave_mults.get(_pref_tag(cand_w), 1.0) * wave_mults.get(_suf_tag(cand_w), 1.0)
            bt = _bench_tag(cand_w)
            if bt is not None:
                w_m *= wave_mults.get(bt, 1.0)
            sc = max(1e-6, w_m) / (-math.log(max(1e-9, min(1.0 - 1e-12, rng.random()))))
            if sc > best_sc:
                best_sc = sc
                best_w = cand_w
        return best_w

    def _pick_para_recent(prev_word: str | None) -> str | None:
        if not para_rec_words:
            return None
        elig = [w for w in para_rec_words[-W_REC:] if w != prev_word and len(w) >= 4]
        if not elig:
            return None
        m = len(elig)
        return elig[max(int(rng.integers(0, m)), int(rng.integers(0, m)))]

    def update_state(c_cur: str, w_cur: str):
        nonlocal loc_c
        loc_c = {k: v * decay for k, v in loc_c.items() if v * decay > 0.04}
        if c_cur:
            loc_c[c_cur] = min(2.0, loc_c.get(c_cur, 0.0) + 1.0)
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
        bef_set = ln.get("before_fig_idx", set())
        last_line = is_para_last[idx_l]
        is_p1 = ln.get("is_para_start", False)

        if pid != cur_para:
            cur_para = pid
            loc_c = {k: v * 0.20 for k, v in loc_c.items() if v > 0.08}
            para_rec_words = []

        ws = []
        c_prev = None
        for j in range(L):
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_set:
                slot = "after_fig"
            elif j in bef_set and "before_fig" in slot_tables:
                slot = "before_fig"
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
                    bw = _pick_para_recent(prev_w)
                    if bw is not None:
                        cand = aud70._apply_c10c_safe_variant(bw, c4_cnt, valid_c3, rng)
                        if cand is not None and cand != prev_w:
                            return cand, (decompose_pcs(cand) if len(cand) >= 2 else ("", cand, ""))

                if r < p_rec_edit + p_novel:
                    nw = _draw_wave_novel(slot)
                    return nw, (decompose_pcs(nw) if len(nw) >= 2 else ("", nw, ""))

                if (
                    p_fol_reuse > 0.0
                    and len(folio_seen_words) >= 5
                    and slot in ("mid_y", "mid_ny")
                    and r < p_rec_edit + p_novel + p_fol_reuse
                ):
                    rw = folio_seen_words[int(rng.integers(0, len(folio_seen_words)))]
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


def fit_and_gen_v72(
    tr_lines: list[dict],
    te_lines: list[dict],
    model_kind: str,
    cond_mode: str,
    seed_te: int,
    min_lines: int = 40,
) -> list[dict]:
    """Unified zero-leakage dispatcher for `C9c`, `C10c`, `C11a`, and `C11b`."""
    if model_kind in ("C9c", "C10c"):
        return aud70.fit_and_gen_audit(tr_lines, te_lines, model_kind, cond_mode, seed_te=seed_te, min_lines=min_lines)

    use_wave = model_kind == "C11b"
    global_c4 = Counter()
    for ln in tr_lines:
        for w in ln["words"]:
            sw = f"^{w}$"
            for i in range(max(0, len(sw) - 3)):
                global_c4[sw[i : i + 4]] += 1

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
                c_pri[pk] = build_c11_body_params(by_pri[pk], global_c4=global_c4)
            return c_pri[pk]
        if len(by_hl.get(hlk, ())) >= min_lines:
            if hlk not in c_hl:
                c_hl[hlk] = build_c11_body_params(by_hl[hlk], global_c4=global_c4)
            return c_hl[hlk]
        lk = ln0["lang"]
        if lk and len(by_l.get(lk, ())) >= min_lines:
            if lk not in c_l:
                c_l[lk] = build_c11_body_params(by_l[lk], global_c4=global_c4)
            return c_l[lk]
        if "ALL" not in c_all:
            c_all["ALL"] = build_c11_body_params(tr_lines, global_c4=global_c4)
        return c_all["ALL"]

    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(by_f.keys(), key=_folio_sort_key)

    wave_rng = np.random.default_rng(seed_te * 1009 + 7919)
    z_state = {fk: float(wave_rng.normal()) for fk in ALL_WAVE_KEYS}
    prev_q_st = None

    out = []
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        sg = _get_sg(fls[0])
        wave_mults = None
        if use_wave:
            q_st = (fls[0].get("quire", ""), v63._cond_key(fls[0], cond_mode))
            wp = sg["wave_params"]
            if q_st != prev_q_st:
                z_state = {fk: float(wave_rng.normal()) for fk in ALL_WAVE_KEYS}
                prev_q_st = q_st
            else:
                z_state = {
                    fk: wp[fk][1] * z_state[fk] + math.sqrt(max(0.0, 1.0 - wp[fk][1] ** 2)) * float(wave_rng.normal())
                    for fk in ALL_WAVE_KEYS
                }
            wave_mults = {
                fk: (math.exp(wp[fk][0] * z_state[fk] - 0.5 * wp[fk][0] ** 2) if wp[fk][0] > 1e-4 else 1.0)
                for fk in ALL_WAVE_KEYS
            }
        out.extend(gen_c11_body_folio(sg, fls, seed=seed_te * 1009 + idx_f, wave_mults=wave_mults))
    return out


def _worker_v72_fold(task):
    sp_i, tr_fols, te_fols, body_lines, m_kind, c_mode, n_inner, base_te, base_in, in_rs = task
    tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_fols)]
    te_l = [ln for ln in body_lines if ln["folio"] in set(te_fols)]
    syn_te = fit_and_gen_v72(tr_l, te_l, m_kind, c_mode, seed_te=base_te + sp_i * 29)
    ikf = KFold(n_splits=n_inner, shuffle=True, random_state=in_rs + sp_i)
    syn_tr_cf = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_fols)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_fols[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_fols[j] for j in ival_i}]
        syn_tr_cf.extend(
            fit_and_gen_v72(itr_l, ival_l, m_kind, c_mode, seed_te=base_in + sp_i * 97 + isp_i * 13)
        )
    return tr_fols, te_fols, syn_tr_cf, syn_te


def _worker_fullms_v72_fold(task):
    sp_i, tr_fols, te_fols, ms_loci, m_kind = task
    tr_set, te_set = set(tr_fols), set(te_fols)
    tr_loci = [ln for ln in ms_loci if ln["folio"] in tr_set]
    te_loci = [ln for ln in ms_loci if ln["folio"] in te_set]

    sb_te = fit_and_gen_v72(
        [x for x in tr_loci if x["subtype"] == "P_body"],
        [x for x in te_loci if x["subtype"] == "P_body"],
        m_kind,
        "HLI",
        SEED + 7300 + sp_i * 29,
    )
    rb_out = v63.build_register_params(tr_loci)
    syn_te = sb_te + aud70._gen_nb_audit(te_loci, SEED + 7400 + sp_i * 31, rb_out)

    ikf = KFold(n_splits=2, shuffle=True, random_state=920 + sp_i)
    syn_tr_cf = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_fols)):
        itr_f = {tr_fols[j] for j in itr_i}
        ival_f = {tr_fols[j] for j in ival_i}
        itr_l = [ln for ln in tr_loci if ln["folio"] in itr_f]
        ival_l = [ln for ln in tr_loci if ln["folio"] in ival_f]
        ib_val = fit_and_gen_v72(
            [x for x in itr_l if x["subtype"] == "P_body"],
            [x for x in ival_l if x["subtype"] == "P_body"],
            m_kind,
            "HLI",
            SEED + 7600 + sp_i * 53 + isp_i * 11,
        )
        rb_in = v63.build_register_params(itr_l)
        syn_tr_cf.extend(ib_val + aud70._gen_nb_audit(ival_l, SEED + 7800 + sp_i * 59 + isp_i * 13, rb_in))
    return tr_fols, te_fols, syn_tr_cf, syn_te


# =============================================================================
# 2. EMPIRICAL PAGE-WAVE DISPERSION, 4-SCALE CONTINUITY & LAYOUT METRICS
# =============================================================================
EMPIRICAL_FRAMES = [
    ("pure -y", lambda w: w.endswith("y") and not w.endswith(("dy", "ey"))),
    ("-dy/-edy", lambda w: w.endswith("dy")),
    ("-aiin/-in", lambda w: w.endswith("in")),
    ("-ol/-or/-al/-ar", lambda w: w.endswith(("ol", "or", "al", "ar"))),
    ("o- prefix", lambda w: w.startswith("o") and not w.startswith("qo")),
    ("qo- prefix", lambda w: w.startswith("qo")),
    ("ch/(ch+sh)", None),
]


def eval_frame_dispersion_and_continuity(lines: list[dict], n_perm: int = 2000, seed: int = SEED) -> dict:
    """
    Computes folio-to-folio binomial dispersion `D = Var_obs / Var_binom` (with exact
    token-permutation p-values) AND 4-scale spatial correlation:
      1. `same_page` : Top half paragraphs vs bottom half paragraphs on the same folio (`>= 2` paras, `>= 15` tok/half)
      2. `front_back`: Front (`r`) vs Back (`v`) of the exact same physical parchment leaf (`fXr` vs `fXv`)
      3. `next_leaf` : Back (`fXv`) -> Front of the next sequential leaf (`f(X+1)r`) within the same quire
      4. `diff_quire`: Pages separated by `lag = 4` folios in different physical quires
    """
    rng = np.random.default_rng(seed)
    by_f = defaultdict(list)
    by_fp = defaultdict(lambda: defaultdict(list))
    f_quire = {}
    for ln in lines:
        f = ln["folio"]
        by_f[f].extend(ln["words"])
        by_fp[f][ln["para_id"]].extend(ln["words"])
        f_quire[f] = ln.get("quire", "")

    fols = [f for f in sorted(by_f.keys(), key=_folio_sort_key) if len(by_f[f]) >= 20]
    out = {}

    for fname, pred in EMPIRICAL_FRAMES:
        f_rates = {}
        ns, cs, flat_flags = [], [], []
        for f in fols:
            ws = by_f[f]
            if pred is None:
                flags_f = [1.0 if ("ch" in w and "sh" not in w) else 0.0 for w in ws if ("ch" in w) ^ ("sh" in w)]
            else:
                flags_f = [1.0 if pred(w) else 0.0 for w in ws]
            if len(flags_f) >= 10:
                c_f = float(sum(flags_f))
                n_f = len(flags_f)
                f_rates[f] = c_f / n_f
                ns.append(n_f)
                cs.append(c_f)
                flat_flags.extend(flags_f)

        na = np.array(ns, dtype=np.float64)
        ca = np.array(cs, dtype=np.float64)
        pbar = float(ca.sum() / max(1.0, na.sum()))
        ra = ca / np.maximum(1.0, na)
        v_obs = float(np.var(ra, ddof=1)) if len(ra) >= 2 else 0.0
        v_bin = float(np.mean(pbar * (1.0 - pbar) / np.maximum(1.0, na))) if len(na) else 1e-12
        disp = v_obs / max(1e-12, v_bin)

        perm_p = 1.0
        if n_perm > 0 and len(flat_flags) >= 40 and len(ns) >= 5:
            n_tot_fl = len(flat_flags)
            k_ones = int(round(float(ca.sum())))
            # Exact fixed-marginal hypergeometric folio counts via multivariate hypergeometric permutation!
            # Batch 250 permutations at a time in NumPy for 30x speed with exact fixed total k_ones.
            seg_starts = np.concatenate(([0], np.cumsum(np.array(ns, dtype=np.int64))))
            na_row = na[None, :]
            ge = 0
            rem = n_perm
            while rem > 0:
                b_sz = min(250, rem)
                rem -= b_sz
                # Draw b_sz random permutations of length n_tot_fl; first k_ones positions are 1s
                rnd = rng.random((b_sz, n_tot_fl))
                thresh = np.partition(rnd, n_tot_fl - k_ones, axis=1)[:, n_tot_fl - k_ones : n_tot_fl - k_ones + 1]
                mat = (rnd >= thresh).astype(np.float64) if k_ones > 0 else np.zeros_like(rnd)
                cs_m = np.concatenate((np.zeros((b_sz, 1)), np.cumsum(mat, axis=1)), axis=1)
                seg_cnts = cs_m[:, seg_starts[1:]] - cs_m[:, seg_starts[:-1]]
                seg_rates = seg_cnts / na_row
                p_vars = np.var(seg_rates, axis=1, ddof=1)
                ge += int(np.sum(p_vars >= v_obs - 1e-15))
            perm_p = (ge + 1.0) / (n_perm + 1.0)

        # Scale 1: Within-page top half vs bottom half paragraphs
        wp_x, wp_y = [], []
        for f in fols:
            pmap = by_fp[f]
            pids = sorted(pmap.keys())
            if len(pids) >= 2:
                mid = max(1, len(pids) // 2)
                w1 = [w for pid in pids[:mid] for w in pmap[pid]]
                w2 = [w for pid in pids[mid:] for w in pmap[pid]]
                if pred is None:
                    f1 = [1.0 if "ch" in w else 0.0 for w in w1 if ("ch" in w) ^ ("sh" in w)]
                    f2 = [1.0 if "ch" in w else 0.0 for w in w2 if ("ch" in w) ^ ("sh" in w)]
                else:
                    f1 = [1.0 if pred(w) else 0.0 for w in w1]
                    f2 = [1.0 if pred(w) else 0.0 for w in w2]
                if len(f1) >= 12 and len(f2) >= 12:
                    wp_x.append(sum(f1) / len(f1))
                    wp_y.append(sum(f2) / len(f2))

        # Scale 2 & 3: Front/Back same leaf (r <-> v) & Next leaf (v -> next_r)
        by_num = defaultdict(dict)
        for f in fols:
            if f in f_rates:
                num_k, side_k, _ = _folio_sort_key(f)
                by_num[num_k][side_k] = f

        rv_x, rv_y, nl_x, nl_y, dq_x, dq_y = [], [], [], [], [], []
        for num_k in sorted(by_num.keys()):
            if 0 in by_num[num_k] and 1 in by_num[num_k]:
                rv_x.append(f_rates[by_num[num_k][0]])
                rv_y.append(f_rates[by_num[num_k][1]])
            if 1 in by_num[num_k] and (num_k + 1) in by_num and 0 in by_num[num_k + 1]:
                f_v = by_num[num_k][1]
                f_nr = by_num[num_k + 1][0]
                if f_quire[f_v] == f_quire[f_nr]:
                    nl_x.append(f_rates[f_v])
                    nl_y.append(f_rates[f_nr])

        v_fols = [f for f in fols if f in f_rates]
        for i in range(len(v_fols) - 4):
            if f_quire[v_fols[i]] != f_quire[v_fols[i + 4]]:
                dq_x.append(f_rates[v_fols[i]])
                dq_y.append(f_rates[v_fols[i + 4]])

        def _corr(xs, ys):
            if len(xs) >= 6 and np.std(xs) > 1e-8 and np.std(ys) > 1e-8:
                r_v, p_v = pearsonr(xs, ys)
                return float(r_v), float(p_v), len(xs)
            return 0.0, 1.0, len(xs)

        out[fname] = {
            "mean_pct": 100.0 * pbar,
            "min_pct": 100.0 * float(ra.min()) if len(ra) else 0.0,
            "max_pct": 100.0 * float(ra.max()) if len(ra) else 0.0,
            "disp": disp,
            "perm_p": perm_p,
            "same_page": _corr(wp_x, wp_y),
            "front_back": _corr(rv_x, rv_y),
            "next_leaf": _corr(nl_x, nl_y),
            "diff_quire": _corr(dq_x, dq_y),
        }
    return out


def compute_layout_edge_profile(lines: list[dict]) -> dict:
    """Measures `<%>` start gallows %, `before-<->` word length squeeze, and `after-<->` `qo-` drop."""
    p1_gal, p1_n = 0, 0
    mid_gal, mid_n = 0, 0

    fig_fols = {ln["folio"] for ln in lines if ln.get("after_fig_idx")}
    int_qo, int_o, int_len_s, int_n = 0, 0, 0, 0
    bef_len_s, bef_n = 0, 0
    aft_qo, aft_o, aft_n = 0, 0, 0

    for ln in lines:
        ws = ln["words"]
        L = len(ws)
        if not L:
            continue
        aft_s = ln.get("after_fig_idx", set())
        bef_s = ln.get("before_fig_idx", set())
        if ln.get("is_para_start", False):
            p1_n += 1
            if ws[0][0] in GALLOWS_CHARS:
                p1_gal += 1
        for j in range(1, L - 1):
            if j not in aft_s:
                mid_n += 1
                if ws[j][0] in GALLOWS_CHARS:
                    mid_gal += 1

        if ln["folio"] in fig_fols:
            for j in range(1, L):
                w = ws[j]
                if j in aft_s:
                    aft_n += 1
                    if w.startswith("qo"):
                        aft_qo += 1
                    elif w.startswith("o"):
                        aft_o += 1
                else:
                    if j < L - 1 and j not in bef_s:
                        int_n += 1
                        int_len_s += len(w)
                        if w.startswith("qo"):
                            int_qo += 1
                        elif w.startswith("o"):
                            int_o += 1
            for j in bef_s:
                if 0 <= j < L:
                    bef_n += 1
                    bef_len_s += len(ws[j])

    return {
        "p1_gal_pct": 100.0 * p1_gal / max(1, p1_n),
        "mid_gal_pct": 100.0 * mid_gal / max(1, mid_n),
        "int_qo_pct": 100.0 * int_qo / max(1, int_n),
        "aft_qo_pct": 100.0 * aft_qo / max(1, aft_n),
        "int_o_pct": 100.0 * int_o / max(1, int_n),
        "aft_o_pct": 100.0 * aft_o / max(1, aft_n),
        "int_len": int_len_s / max(1, int_n),
        "bef_len": bef_len_s / max(1, bef_n),
    }


def coinflip_binom_p(acc_pct: float, n_docs: int) -> float:
    k = int(round((acc_pct / 100.0) * n_docs))
    return float(binomtest(k, n_docs, p=0.5, alternative="two-sided").pvalue)


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main() -> None:
    t0 = time.time()
    print("=" * 108)
    print("VOYNICH MANUSCRIPT PHASE v7.2: MULTI-PAGE MORPHOLOGICAL FRAME WAVES & FULL-204-FOLIO CLOSURE (`C11b-Wave`)")
    print("=" * 108)
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Random Seed : SEED = {SEED} | Corpus ZL3b-n.txt strictly read-only")
    print()

    # -------------------------------------------------------------------------
    # [PART 0] PROVENANCE, SHA-256 & SYMMETRIC CROSS-FITTED MODEL SUITE
    # -------------------------------------------------------------------------
    sha_before = hashlib.sha256(Path("ZL3b-n.txt").read_bytes()).hexdigest()
    assert sha_before == "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"

    folios_meta, _, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    annotate_before_and_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    ms_loci = [ln for ln in all_loci if ln["subtype"] in v63.ALL_MANUSCRIPT_SUBTYPES]

    r_map_b = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map_b.keys())
    fol_order_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in body_lines))}
    q_groups = [r_map_b[f][0]["quire"] or "UNK" for f in b_fols]
    gkf5 = GroupKFold(n_splits=5)
    kf5 = KFold(n_splits=5, shuffle=True, random_state=SEED)

    print("[PART 0] CORPUS PROVENANCE & SYMMETRIC OUT-OF-QUIRE / 5x2 MODEL GENERATION")
    print(f"  ZL3b-n.txt SHA-256 (Pre) : {sha_before}")
    print(
        f"  REAL P_body              : {len(body_lines)} lines, {sum(len(x['words']) for x in body_lines)} tokens, "
        f"{len({w for x in body_lines for w in x['words']})} types ({len(b_fols)} folios across {len(set(q_groups))} quires)"
    )
    print(
        f"  REAL Full-MS Non-Key     : {len(ms_loci)} lines, {sum(len(x['words']) for x in ms_loci)} tokens "
        f"({len({x['folio'] for x in ms_loci})} folios)"
    )

    model_specs = [
        ("C9c-HLI (v6.3 Base)", "C9c"),
        ("C10c-HLI (v7.0r/7.1 Base)", "C10c"),
        ("C11a-CleanPos (+PosLM+Bef)", "C11a"),
        ("C11b-Wave (+AR1PageWave)", "C11b"),
    ]

    quire_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(gkf5.split(b_fols, groups=q_groups))
    ]
    kf5_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(kf5.split(b_fols))
    ]

    quire_splits_v71 = {}
    quire_oof_v71 = {}
    quire_splits_v70r = {}
    kf5_splits = {}
    kf5_oof = {}

    with ProcessPoolExecutor(max_workers=2) as pool:
        # 1) Canonical Quire-Disjoint GKF(5) (v7.1 seed suite: SEED+1400 / SEED+5000 / 520)
        for m_lbl, m_kind in model_specs:
            tm = time.time()
            tasks = [
                (sp_i, tr_f, te_f, body_lines, m_kind, "HLI", 2, SEED + 1400, SEED + 5000, 520)
                for sp_i, tr_f, te_f in quire_folds
            ]
            sp_l, oof_l = [], []
            for tr_fols, te_fols, syn_tr_cf, syn_te in pool.map(_worker_v72_fold, tasks):
                oof_l.extend(syn_te)
                s_tr_m = group_lines_by_folio(syn_tr_cf)
                s_te_m = group_lines_by_folio(syn_te)
                sp_l.append((
                    [(r_map_b[f], 1) for f in tr_fols] + [(s_tr_m[f], 0) for f in tr_fols],
                    [(r_map_b[f], 1) for f in te_fols] + [(s_te_m[f], 0) for f in te_fols],
                ))
            oof_l.sort(key=lambda x: fol_order_idx[x["folio"]])
            quire_splits_v71[m_lbl] = sp_l
            quire_oof_v71[m_lbl] = oof_l
            print(f"  Built Quire-Disjoint OOF `{m_lbl:26s}` in {time.time() - tm:5.1f}s", flush=True)

        # 2) Replication Quire-Disjoint GKF(5) (v7.0r seed suite: SEED+1900 / SEED+5200 / 820) for C10c vs C11b
        for m_lbl, m_kind in [("C10c-HLI (v7.0r/7.1 Base)", "C10c"), ("C11b-Wave (+AR1PageWave)", "C11b")]:
            tasks_r = [
                (sp_i, tr_f, te_f, body_lines, m_kind, "HLI", 2, SEED + 1900, SEED + 5200, 820)
                for sp_i, tr_f, te_f in quire_folds
            ]
            sp_r = []
            for tr_fols, te_fols, syn_tr_cf, syn_te in pool.map(_worker_v72_fold, tasks_r):
                s_tr_m = group_lines_by_folio(syn_tr_cf)
                s_te_m = group_lines_by_folio(syn_te)
                sp_r.append((
                    [(r_map_b[f], 1) for f in tr_fols] + [(s_tr_m[f], 0) for f in tr_fols],
                    [(r_map_b[f], 1) for f in te_fols] + [(s_te_m[f], 0) for f in te_fols],
                ))
            quire_splits_v70r[m_lbl] = sp_r

        # 3) Symmetric 5x2 Folio Cross-Fit (v7.0r [AUDIT 3] protocol: SEED+900 / SEED+4000 / 420) for C10c vs C11b
        for m_lbl, m_kind in [("C10c-HLI (v7.0r/7.1 Base)", "C10c"), ("C11b-Wave (+AR1PageWave)", "C11b")]:
            tm = time.time()
            tasks_k = [
                (sp_i, tr_f, te_f, body_lines, m_kind, "HLI", 2, SEED + 900, SEED + 4000, 420)
                for sp_i, tr_f, te_f in kf5_folds
            ]
            sp_k, oof_k = [], []
            for tr_fols, te_fols, syn_tr_cf, syn_te in pool.map(_worker_v72_fold, tasks_k):
                oof_k.extend(syn_te)
                s_tr_m = group_lines_by_folio(syn_tr_cf)
                s_te_m = group_lines_by_folio(syn_te)
                sp_k.append((
                    [(r_map_b[f], 1) for f in tr_fols] + [(s_tr_m[f], 0) for f in tr_fols],
                    [(r_map_b[f], 1) for f in te_fols] + [(s_te_m[f], 0) for f in te_fols],
                ))
            oof_k.sort(key=lambda x: fol_order_idx[x["folio"]])
            kf5_splits[m_lbl] = sp_k
            kf5_oof[m_lbl] = oof_k
            print(f"  Built 5x2 Folio Cross-Fit `{m_lbl:26s}` in {time.time() - tm:5.1f}s", flush=True)

        # ---------------------------------------------------------------------
        # [PART 1] EMPIRICAL MULTI-PAGE SCRIBAL FRAME WAVES vs PAGE-TOPIC TEST
        # ---------------------------------------------------------------------
        print("\n" + "=" * 108)
        print("[PART 1] EMPIRICAL ANATOMY OF THE FINAL ~8-9% RESIDUAL: MULTI-PAGE SCRIBAL FRAME WAVES")
        print("  Tests whether page-to-page prefix/suffix swings reflect per-page topics (e.g. individual plants)")
        print("  or continuous multi-page scribal habit waves persisting across front/back (`r <-> v`) of a sheet.")
        print("=" * 108, flush=True)

        strata_defs = [
            ("Scribe-1 Herbal-A (H=1,L=A,I=H: 95f)", [x for x in body_lines if (x["hand"], x["lang"], x["illus"]) == ("1", "A", "H")]),
            ("Scribe-2 Balneo-B (H=2,L=B,I=B: 19f)", [x for x in body_lines if (x["hand"], x["lang"], x["illus"]) == ("2", "B", "B")]),
            ("Scribe-3 Recipe-B (H=3,L=B,I=S: 22f)", [x for x in body_lines if (x["hand"], x["lang"], x["illus"]) == ("3", "B", "S")]),
            ("Currier A All (L=A: 114f)", [x for x in body_lines if x["lang"] == "A"]),
            ("Currier B All (L=B: 81f)", [x for x in body_lines if x["lang"] == "B"]),
        ]

        print("  [1.1] SINGLE-SCRIBE / SINGLE-GENRE PAGE-TO-PAGE BINOMIAL OVER-DISPERSION (`2,000` Permutations):")
        print(
            f"  {'Stratum':38s} | {'Frame':15s} | {'Mean% (Min..Max)':>20s} | "
            f"{'Disp D':>7s} | {'Perm p':>7s}"
        )
        print("  " + "-" * 100)
        strata_wave_stats = {}
        for s_lbl, s_lines in strata_defs:
            st_w = eval_frame_dispersion_and_continuity(s_lines, n_perm=2000, seed=SEED)
            strata_wave_stats[s_lbl] = st_w
            for fname, _ in EMPIRICAL_FRAMES:
                d = st_w[fname]
                rng_s = f"{d['mean_pct']:4.1f}% ({d['min_pct']:4.1f}..{d['max_pct']:4.1f}%)"
                print(
                    f"  {s_lbl:38s} | {fname:15s} | {rng_s:>20s} | "
                    f"{d['disp']:6.2f}x | {d['perm_p']:7.4f}",
                    flush=True,
                )

        print("\n  [1.2] 4-SCALE PHYSICAL CONTINUITY STAIRCASE (Same-Page Paras -> Same-Leaf `r<->v` -> Next Leaf -> Diff Quire):")
        print(
            f"  {'Stratum':26s} | {'Frame':15s} | {'SamePage Top/Bot r(p)':>22s} | "
            f"{'SameLeaf r<->v r(p)':>22s} | {'NextLeaf v->r':>13s} | {'DiffQuire':>9s}"
        )
        print("  " + "-" * 120)
        for s_lbl in ("Scribe-1 Herbal-A (H=1,L=A,I=H: 95f)", "Currier B All (L=B: 81f)"):
            st_w = strata_wave_stats[s_lbl]
            short_s = "Scribe-1 Herbal-A (95f)" if "Scribe-1" in s_lbl else "Currier B All (81f)"
            for fname, _ in EMPIRICAL_FRAMES:
                d = st_w[fname]
                sp_r, sp_p, _ = d["same_page"]
                rv_r, rv_p, _ = d["front_back"]
                nl_r, _, _ = d["next_leaf"]
                dq_r, _, _ = d["diff_quire"]
                print(
                    f"  {short_s:26s} | {fname:15s} | {sp_r:+6.3f} (p={sp_p:.4f})     | "
                    f"{rv_r:+6.3f} (p={rv_p:.4f})     | {nl_r:+7.3f}       | {dq_r:+8.3f}",
                    flush=True,
                )

        print("\n  [1.2b] VERBATIM SAME-LEAF FRONT/BACK (`r <-> v`, DIFFERENT PLANTS!) SHOWCASE IN SCRIBE-1 HERBAL-A:")
        h1_by_f = defaultdict(list)
        for ln in strata_defs[0][1]:
            h1_by_f[ln["folio"]].extend(ln["words"])
        for num_leaf, note in [
            (3, "Low `-aiin/-in` wave on BOTH front & back"),
            (38, "High `-aiin/-in` wave on BOTH front & back (3.8x Leaf 3!)"),
            (24, "Low `pure -y` wave on BOTH front & back"),
            (16, "High `pure -y` wave on BOTH front & back (3.9x Leaf 24!)"),
        ]:
            fr, fv = f"f{num_leaf}r", f"f{num_leaf}v"
            wr, wv = h1_by_f[fr], h1_by_f[fv]
            in_r = 100.0 * sum(1 for w in wr if w.endswith("in")) / len(wr)
            in_v = 100.0 * sum(1 for w in wv if w.endswith("in")) / len(wv)
            y_r = 100.0 * sum(1 for w in wr if w.endswith("y") and not w.endswith(("dy", "ey"))) / len(wr)
            y_v = 100.0 * sum(1 for w in wv if w.endswith("y") and not w.endswith(("dy", "ey"))) / len(wv)
            print(
                f"    Leaf {num_leaf:2d} ({fr}/{fv}): `-aiin/-in` = {in_r:4.1f}% (front) / {in_v:4.1f}% (back) | "
                f"`pure -y` = {y_r:4.1f}% (front) / {y_v:4.1f}% (back)  [{note}]"
            )

        print("\n  [1.3] DIRECT WAVE & LEAF-CONTINUITY REPRODUCTION CHECK (Scribe-1 Herbal-A 95f & Currier B 81f, Quire-OOF):")
        print(
            f"  {'Subset':23s} | {'Corpus':26s} | "
            f"{'-y Disp / r<->v':>17s} | {'-in Disp / r<->v':>17s} | "
            f"{'-dy Disp / r<->v':>17s} | {'o- Disp / r<->v':>17s} | {'qo- Disp / r<->v':>17s}"
        )
        print("  " + "-" * 144)
        for sub_tag, sub_fn in [
            ("Scribe-1 Herbal-A (95f)", lambda x: (x["hand"], x["lang"], x["illus"]) == ("1", "A", "H")),
            ("Currier B All (81f)", lambda x: x["lang"] == "B"),
        ]:
            for c_lbl, c_src in [
                ("REAL Voynich", body_lines),
                ("C10c-HLI (No Frame Wave)", quire_oof_v71["C10c-HLI (v7.0r/7.1 Base)"]),
                ("C11a-CleanPos (No Wave)", quire_oof_v71["C11a-CleanPos (+PosLM+Bef)"]),
                ("C11b-Wave (+TRAIN AR1)", quire_oof_v71["C11b-Wave (+AR1PageWave)"]),
            ]:
                st_c = eval_frame_dispersion_and_continuity([x for x in c_src if sub_fn(x)], n_perm=0)
                cells = []
                for fk in ("pure -y", "-aiin/-in", "-dy/-edy", "o- prefix", "qo- prefix"):
                    cells.append(f"{st_c[fk]['disp']:4.2f}x/{st_c[fk]['front_back'][0]:+.2f}")
                print(
                    f"  {sub_tag:23s} | {c_lbl:26s} | " + " | ".join(f"{cl:>17s}" for cl in cells),
                    flush=True,
                )

        # ---------------------------------------------------------------------
        # [PART 2] LAYOUT PROFILE, STEPWISE QUIRE-DISJOINT CLOSURE & 10-FAMILY ANATOMY
        # ---------------------------------------------------------------------
        print("\n" + "=" * 108)
        print("[PART 2] STEPWISE NON-SEMANTIC CLOSURE & 10-FAMILY RESIDUAL DECOMPOSITION (`ALL 204 P_body Folios`)")
        print("=" * 108, flush=True)

        print("  [2.1] PHYSICAL LAYOUT & `<->` DRAWING-BOUNDARY PROFILE (111 `<->` Folios, Zero Word Leakage):")
        print(
            f"  {'Corpus / Model':28s} | {'<%> Gal%':>8s} | {'Mid Gal%':>8s} | "
            f"{'Int->Aft<-> qo-% (Delta)':>26s} | {'Int->Aft<-> o-%':>18s} | {'Int->Bef<-> Len':>17s}"
        )
        print("  " + "-" * 116)
        for c_lbl, c_src in [("REAL Voynich (P_body)", body_lines)] + [(k, quire_oof_v71[k]) for k, _ in model_specs]:
            lp = compute_layout_edge_profile(c_src)
            dq = lp["aft_qo_pct"] - lp["int_qo_pct"]
            print(
                f"  {c_lbl:28s} | {lp['p1_gal_pct']:7.2f}% | {lp['mid_gal_pct']:7.2f}% | "
                f"{lp['int_qo_pct']:5.2f}% -> {lp['aft_qo_pct']:5.2f}% ({dq:+6.2f}) | "
                f"{lp['int_o_pct']:5.2f}% -> {lp['aft_o_pct']:5.2f}%   | "
                f"{lp['int_len']:5.2f} -> {lp['bef_len']:5.2f}",
                flush=True,
            )

        print("\n  [2.2] LEAK-FREE QUIRE-DISJOINT `GKF(5)` AI DETECTIVE STEPWISE CLOSURE (`ALL 204 Folios`, `2N = 408` Docs):")
        print("        (95% two-sided binomial coin-flip band around 50.0% for 408 docs = [45.15%, 54.85%])")
        print(
            f"  {'Model (Quire-Disjoint OOF)':28s} | {'Types':>5s} | {'word Acc/AUC':>14s} | "
            f"{'bigram Acc/AUC':>14s} | {'char3 Acc/AUC':>14s} | {'(p,s) Acc/AUC':>14s} | "
            f"{'comb Acc/AUC (Binom p)':>24s}"
        )
        print("  " + "-" * 128)
        for m_lbl, _ in model_specs:
            sps = quire_splits_v71[m_lbl]
            oof_l = quire_oof_v71[m_lbl]
            n_typ = len({w for ln in oof_l for w in ln["words"]})
            dw = eval_logreg_from_splits(sps, "word", SEED)
            db = eval_logreg_from_splits(sps, "word_bigram", SEED)
            dc = eval_logreg_from_splits(sps, "char3", SEED)
            dps = v70.eval_family_logreg(sps, "slot_morph", SEED)
            dm = eval_logreg_from_splits(sps, "combined", SEED)
            bp_c = coinflip_binom_p(dm[0], 408)
            print(
                f"  {m_lbl:28s} | {n_typ:5d} | {dw[0]:5.1f}%/{dw[1]:.4f}  | "
                f"{db[0]:5.1f}%/{db[1]:.4f}  | {dc[0]:5.1f}%/{dc[1]:.4f}  | "
                f"{dps[0]:5.1f}%/{dps[1]:.4f}  | {dm[0]:5.1f}%/{dm[1]:.4f} (p={bp_c:.4f})",
                flush=True,
            )

        print("\n  [2.2b] REPLICATION CHECK ON `v7.0r` QUIRE-DISJOINT SEED SUITE (`SEED+1900 / SEED+5200 / 820`):")
        for m_lbl in ("C10c-HLI (v7.0r/7.1 Base)", "C11b-Wave (+AR1PageWave)"):
            sps = quire_splits_v70r[m_lbl]
            dw = eval_logreg_from_splits(sps, "word", SEED)
            db = eval_logreg_from_splits(sps, "word_bigram", SEED)
            dc = eval_logreg_from_splits(sps, "char3", SEED)
            dps = v70.eval_family_logreg(sps, "slot_morph", SEED)
            dm = eval_logreg_from_splits(sps, "combined", SEED)
            bp_c = coinflip_binom_p(dm[0], 408)
            print(
                f"    {m_lbl:28s} | word={dw[0]:5.1f}%/{dw[1]:.4f} | bi={db[0]:5.1f}%/{db[1]:.4f} | "
                f"c3={dc[0]:5.1f}%/{dc[1]:.4f} | (p,s)={dps[0]:5.1f}%/{dps[1]:.4f} | "
                f"comb={dm[0]:5.1f}%/{dm[1]:.4f} (binom_p={bp_c:.4f})",
                flush=True,
            )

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

        print("\n  [2.3] 10-FAMILY FEATURE DECOMPOSITION ON QUIRE-DISJOINT `GKF(5)` (`C10c-HLI` -> `C11a` -> `C11b-Wave`):")
        print(
            f"  {'Feature Family':35s} | {'C10c-HLI Acc/AUC':>17s} | {'C11a Acc/AUC':>17s} | "
            f"{'C11b-Wave Acc/AUC':>17s} | {'Delta Acc':>10s} | {'Delta AUC':>10s}"
        )
        print("  " + "-" * 118)
        top_res_c11b = {}
        for fk, flbl in families:
            r10 = v70.eval_family_logreg(quire_splits_v71["C10c-HLI (v7.0r/7.1 Base)"], fk, SEED)
            r11a = v70.eval_family_logreg(quire_splits_v71["C11a-CleanPos (+PosLM+Bef)"], fk, SEED)
            r11b = v70.eval_family_logreg(quire_splits_v71["C11b-Wave (+AR1PageWave)"], fk, SEED)
            top_res_c11b[fk] = (r11b[2][:6], r11b[3][:6])
            print(
                f"  {flbl:35s} | {r10[0]:5.1f}% / {r10[1]:.4f} | {r11a[0]:5.1f}% / {r11a[1]:.4f} | "
                f"{r11b[0]:5.1f}% / {r11b[1]:.4f} | {r11b[0]-r10[0]:+9.1f}% | {r11b[1]-r10[1]:+10.4f}",
                flush=True,
            )

        print("\n  [2.3b] SYMMETRIC `5x2` FOLIO CROSS-FIT 10-FAMILY CHECK (`C10c-HLI` -> `C11b-Wave`):")
        for fk, flbl in families:
            r10 = v70.eval_family_logreg(kf5_splits["C10c-HLI (v7.0r/7.1 Base)"], fk, SEED)
            r11b = v70.eval_family_logreg(kf5_splits["C11b-Wave (+AR1PageWave)"], fk, SEED)
            print(
                f"    {flbl:35s} | C10c={r10[0]:5.1f}%/{r10[1]:.4f} | "
                f"C11b={r11b[0]:5.1f}%/{r11b[1]:.4f} (dAcc={r11b[0]-r10[0]:+5.1f}%, dAUC={r11b[1]-r10[1]:+.4f})",
                flush=True,
            )

        print("\n  [2.4] TOP REMAINING WEIGHTS AFTER `C11b-Wave` (Quire-Disjoint `GKF(5)`):")
        for fk in ("combined", "char3", "word", "slot_morph"):
            tr_w, ts_w = top_res_c11b[fk]
            print(
                f"    Mode `{fk:10s}` -> +REAL: {', '.join(f'{k}({v:+.3f})' for k, v in tr_w)} | "
                f"-C11b: {', '.join(f'{k}({v:+.3f})' for k, v in ts_w)}"
            )

        # ---------------------------------------------------------------------
        # [PART 3] SUB-DOMAINS, STRUCTURAL & TOPIC-NULL FIDELITY, & FULL-MS 35,830 TOKENS
        # ---------------------------------------------------------------------
        print("\n" + "=" * 108)
        print("[PART 3] SUB-DOMAIN BENCHMARKS, STRUCTURAL & TOPIC-NULL FIDELITY, & FULL-MS `35,830`-TOKEN CLOSURE")
        print("=" * 108, flush=True)

        print("  [3.1] SUB-DOMAIN QUIRE-DISJOINT `GKF(5)` BENCHMARKS (`Scribe-1 Herbal-A 95f`, `Currier A 114f`, `Currier B 81f`):")
        sub_sets = [
            ("Scribe-1 Herbal-A (95f)", {x["folio"] for x in body_lines if (x["hand"], x["lang"], x["illus"]) == ("1", "A", "H")}),
            ("Currier A All (114f)", {x["folio"] for x in body_lines if x["lang"] == "A"}),
            ("Currier B All (81f)", {x["folio"] for x in body_lines if x["lang"] == "B"}),
        ]
        print(
            f"  {'Sub-Domain':25s} | {'Model':16s} | {'word Acc/AUC':>14s} | {'bi Acc/AUC':>14s} | "
            f"{'c3 Acc/AUC':>14s} | {'(p,s) Acc/AUC':>14s} | {'comb Acc/AUC (Binom p)':>24s}"
        )
        print("  " + "-" * 134)
        for sd_lbl, sd_fset in sub_sets:
            for m_short, m_key in [("C10c-HLI", "C10c-HLI (v7.0r/7.1 Base)"), ("C11b-Wave", "C11b-Wave (+AR1PageWave)")]:
                sp_sd = []
                for tr_p, te_p in quire_splits_v71[m_key]:
                    tr_sub = [(fls, lb) for fls, lb in tr_p if fls[0]["folio"] in sd_fset]
                    te_sub = [(fls, lb) for fls, lb in te_p if fls[0]["folio"] in sd_fset]
                    if len(tr_sub) >= 10 and len(te_sub) >= 4:
                        sp_sd.append((tr_sub, te_sub))
                n_docs_sd = sum(len(te_p) for _, te_p in sp_sd)
                dw = eval_logreg_from_splits(sp_sd, "word", SEED)
                db = eval_logreg_from_splits(sp_sd, "word_bigram", SEED)
                dc = eval_logreg_from_splits(sp_sd, "char3", SEED)
                dps = v70.eval_family_logreg(sp_sd, "slot_morph", SEED)
                dm = eval_logreg_from_splits(sp_sd, "combined", SEED)
                bp_sd = coinflip_binom_p(dm[0], n_docs_sd)
                print(
                    f"  {sd_lbl:25s} | {m_short:16s} | {dw[0]:5.1f}%/{dw[1]:.4f}  | {db[0]:5.1f}%/{db[1]:.4f}  | "
                    f"{dc[0]:5.1f}%/{dc[1]:.4f}  | {dps[0]:5.1f}%/{dps[1]:.4f}  | "
                    f"{dm[0]:5.1f}%/{dm[1]:.4f} (p={bp_sd:.4f})",
                    flush=True,
                )

        print("\n  [3.2] OOF STRUCTURAL METRICS & OUT-OF-QUIRE TOPIC-NULL VERIFICATION:")
        print(
            f"  {'Corpus':28s} | {'Types':>5s} | {'Hpx%':>5s} | {'Heaps':>5s} | {'TF2_Z':>6s} | "
            f"{'WFd3':>7s} | {'CoreMI':>7s} | {'ch/sh':>5s} | {'Len':>5s} | {'Lev1T%':>6s} | {'Lev1_50%':>8s}"
        )
        print("  " + "-" * 116)
        struct_suites = [
            ("REAL Voynich (P_body)", body_lines),
            ("C10c-HLI (5x2 Folio-OOF)", kf5_oof["C10c-HLI (v7.0r/7.1 Base)"]),
            ("C11b-Wave (5x2 Folio-OOF)", kf5_oof["C11b-Wave (+AR1PageWave)"]),
            ("C11a-CleanPos (Quire-OOF)", quire_oof_v71["C11a-CleanPos (+PosLM+Bef)"]),
            ("C11b-Wave (Quire-OOF)", quire_oof_v71["C11b-Wave (+AR1PageWave)"]),
        ]
        for s_lbl, s_ls in struct_suites:
            ev = evaluate_corpus_v47(s_ls, n_shuf=12, seed=SEED)
            aw = [w for ln in s_ls for w in ln["words"]]
            wc = Counter(aw)
            hpx = 100.0 * sum(1 for c in wc.values() if c == 1) / max(1, len(wc))
            l1_t = v70.compute_same_folio_lev1_type_share(s_ls)
            l1_50 = v70.compute_lev1_within50_rate(s_ls)
            print(
                f"  {s_lbl:28s} | {len(wc):5d} | {hpx:5.2f} | {ev['heaps_beta']:5.3f} | {ev['tf2_folio_z']:+6.2f} | "
                f"{ev['nonid_wf_d3_exc']:+7.4f} | {ev['core_mi_int_exc']:+7.4f} | {ev['chsh_ratio']:5.3f} | "
                f"{sum(len(w) for w in aw)/len(aw):5.3f} | {l1_t:6.2f} | {l1_50:7.2f}%",
                flush=True,
            )

        # Verify `C11b-Wave` still has ZERO out-of-quire semantic topic pairs (`distinct_root_words` & `eva_glyph_distinct_cores`)
        def _slim_cooc(ls):
            return [
                {
                    "folio": x["folio"],
                    "para_id": x["para_id"],
                    "words": x["words"],
                    "hand": x.get("hand"),
                    "lang": x.get("lang"),
                    "illus": x.get("illus"),
                    "quire": x.get("quire"),
                }
                for x in ls
            ]

        bifolio_meta = {f: {"bifolio": fm.get("bifolio")} for f, fm in folios_meta.items()}
        cooc_check_tasks = [
            (_slim_cooc(body_lines), bifolio_meta, "distinct_root_words", "quire", 250, 5, 149, 16, 2, ("stratum", "quire", "folio"), SEED),
            (_slim_cooc(quire_oof_v71["C11b-Wave (+AR1PageWave)"]), bifolio_meta, "distinct_root_words", "quire", 250, 5, 149, 16, 2, ("stratum", "quire", "folio"), SEED + 1),
        ]
        cooc_lbls = [
            ("REAL Voynich (P_body)", "distinct_root_words"),
            ("C11b-Wave (Quire-OOF)", "distinct_root_words"),
        ]
        print("\n  [3.2b] OUT-OF-QUIRE TOPIC CO-OCCURRENCE SANITY CHECK ON `C11b-Wave` (`149` Thinned Curveball Draws):")
        for (cl, md), r_c in zip(cooc_lbls, pool.map(aud70.run_cooc_audit_task, cooc_check_tasks)):
            s1, s2, s3 = r_c["stratum"], r_c["quire"], r_c["folio"]
            print(
                f"    {cl:24s} | {md:24s} | Lock-1 Z={s1['z']:+5.2f} (p={s1['p']:.4f}) | "
                f"Lock-2 Z={s2['z']:+5.2f} (p={s2['p']:.4f}) | Lock-3 Z={s3['z']:+5.2f} (p={s3['p']:.4f})",
                flush=True,
            )

        # [3.3] Full-Manuscript 35,830-Token Unified Benchmark (`C10c-Unified` vs `C11b-Unified`, Quire-Disjoint GKF(5))
        # Assigns every quire to the exact same Quire-Disjoint fold 0..4 as [PART 0/2.2] (putting the 1 non-body-only
        # quire into the smallest fold) so P_body (204f) aligns 1-to-1 with [2.2] while non-body registers are fitted
        # strictly on held-in train quires with symmetric 2-fold inner cross-fitting!
        print("\n  [3.3] FULL-MANUSCRIPT `35,830`-TOKEN UNIFIED BENCHMARK (Quire-Disjoint `GKF(5)`, `226` Folios):")
        r_map_ms = group_lines_by_folio(ms_loci)
        ms_fols = sorted(r_map_ms.keys())
        quire_to_fold = {}
        fold_sizes = Counter()
        for sp_i, _, te_f in quire_folds:
            for f in te_f:
                q_k = r_map_b[f][0]["quire"] or "UNK"
                quire_to_fold[q_k] = sp_i
                fold_sizes[sp_i] += 1
        for f in ms_fols:
            q_k = r_map_ms[f][0]["quire"] or "UNK"
            if q_k not in quire_to_fold:
                smallest_f = min(range(5), key=lambda k: fold_sizes[k])
                quire_to_fold[q_k] = smallest_f
            fold_sizes[quire_to_fold[q_k]] += 1

        ms_q_folds = [
            (
                sp_i,
                [f for f in ms_fols if quire_to_fold[r_map_ms[f][0]["quire"] or "UNK"] != sp_i],
                [f for f in ms_fols if quire_to_fold[r_map_ms[f][0]["quire"] or "UNK"] == sp_i],
            )
            for sp_i in range(5)
        ]
        dom_defs = [
            ("All_MS (35,830 tok)", lambda x: True),
            ("P_body (31,893 tok)", lambda x: x["subtype"] == "P_body"),
            ("Cc_R (2,375 tok)", lambda x: x["subtype"] in ("Cc_circular_prose", "R_radial")),
            ("Labels (1,034 tok)", lambda x: x["subtype"] in CLEAN_OBJECT_LABEL_SUBTYPES),
        ]

        print(
            f"  {'Domain':21s} | {'Model':14s} | {'word Acc/AUC':>14s} | {'bi Acc/AUC':>14s} | "
            f"{'c3 Acc/AUC':>14s} | {'comb Acc/AUC (Binom p)':>24s}"
        )
        print("  " + "-" * 114)
        for m_short, m_key in [("C10c-Unified", "C10c-HLI (v7.0r/7.1 Base)"), ("C11b-Unified", "C11b-Wave (+AR1PageWave)")]:
            sp_ms_dom = defaultdict(list)
            for (sp_i, tr_fols, te_fols), (b_tr_pairs, b_te_pairs) in zip(ms_q_folds, quire_splits_v71[m_key]):
                tr_set, te_set = set(tr_fols), set(te_fols)
                tr_loci = [ln for ln in ms_loci if ln["folio"] in tr_set]
                te_loci = [ln for ln in ms_loci if ln["folio"] in te_set]

                sb_tr = [ln for fls, lb in b_tr_pairs if lb == 0 for ln in fls]
                sb_te = [ln for fls, lb in b_te_pairs if lb == 0 for ln in fls]

                rb_out = v63.build_register_params(tr_loci)
                syn_te = sb_te + aud70._gen_nb_audit(te_loci, SEED + 7400 + sp_i * 31, rb_out)

                ikf = KFold(n_splits=2, shuffle=True, random_state=920 + sp_i)
                nb_tr_cf = []
                for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_fols)):
                    itr_f = {tr_fols[j] for j in itr_i}
                    ival_f = {tr_fols[j] for j in ival_i}
                    itr_l = [ln for ln in tr_loci if ln["folio"] in itr_f]
                    ival_l = [ln for ln in tr_loci if ln["folio"] in ival_f]
                    rb_in = v63.build_register_params(itr_l)
                    nb_tr_cf.extend(aud70._gen_nb_audit(ival_l, SEED + 7800 + sp_i * 59 + isp_i * 13, rb_in))
                syn_tr_cf = sb_tr + nb_tr_cf

                for dname, dfilt in dom_defs:
                    rm_d = group_lines_by_folio([x for x in ms_loci if dfilt(x)])
                    sm_tr = group_lines_by_folio([x for x in syn_tr_cf if dfilt(x)])
                    sm_te = group_lines_by_folio([x for x in syn_te if dfilt(x)])
                    tr_fd = [f for f in tr_fols if f in rm_d and f in sm_tr]
                    te_fd = [f for f in te_fols if f in rm_d and f in sm_te]
                    if tr_fd and te_fd:
                        sp_ms_dom[dname].append((
                            [(rm_d[f], 1) for f in tr_fd] + [(sm_tr[f], 0) for f in tr_fd],
                            [(rm_d[f], 1) for f in te_fd] + [(sm_te[f], 0) for f in te_fd],
                        ))
            for dname, _ in dom_defs:
                sps = sp_ms_dom[dname]
                n_te_docs = sum(len(te_p) for _, te_p in sps)
                dw = eval_logreg_from_splits(sps, "word", SEED)
                try:
                    db = eval_logreg_from_splits(sps, "word_bigram", SEED)
                    bi_s = f"{db[0]:5.1f}%/{db[1]:.4f}"
                except ValueError:
                    bi_s = "  n/a (1-word)"
                dc = eval_logreg_from_splits(sps, "char3", SEED)
                dm = eval_logreg_from_splits(sps, "combined", SEED)
                bp_m = coinflip_binom_p(dm[0], n_te_docs)
                print(
                    f"  {dname:21s} | {m_short:14s} | {dw[0]:5.1f}%/{dw[1]:.4f}  | {bi_s:>14s} | "
                    f"{dc[0]:5.1f}%/{dc[1]:.4f}  | {dm[0]:5.1f}%/{dm[1]:.4f} (p={bp_m:.4f})",
                    flush=True,
                )

    sha_after = hashlib.sha256(Path("ZL3b-n.txt").read_bytes()).hexdigest()
    assert sha_after == sha_before, "ZL3b-n.txt SHA-256 mismatch!"
    print("\n" + "=" * 108)
    print(f"ZL3b-n.txt SHA-256 (Post): {sha_after} (VERIFIED UNCHANGED)")
    print(f"DONE in {time.time() - t0:.1f}s (SEED={SEED}, exit=0)")
    print("=" * 108)


if __name__ == "__main__":
    main()
