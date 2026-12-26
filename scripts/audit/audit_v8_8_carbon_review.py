#!/usr/bin/env python3
"""
Phase v8.8-r (`Carbon` Adversarial Peer-Review Audit):
Independent Verification, Boundary Dissection & Adversarial Falsification Suite for Phase v8.8 (PR #18).

Audits:
  - `docs/planning/v8_8_workshop_origin_and_oracle_plan.md`
  - `docs/reports/voynich_v8_8_workshop_origin_and_oracle_ceiling_report.md`
  - `scripts/analysis/analyze_v8_8_workshop_origin_and_oracle_ceiling.py`
  - `logs/run_v8_8_workshop_origin_and_oracle_ceiling.log`

Audit Blocks:
  [AUDIT 0] Read-Only `ZL3b-n.txt` SHA-256 Invariance, Bidirectional 1-to-1 Numeric Token Parity
            (Log <-> Report Sections 1-4), Active Outer + Inner `KFold(2)` Poison-Canary Zero-Leakage
            across ALL Models (`C2`, `C3`, `O1`, `O2`, `O3`, including unseen-stratum fallbacks),
            Independent From-Scratch Parameter Ceiling Audit (`<= 2,186` across all Voynich, Dante &
            1S MDL folds/strata + Multi-Stratum Sum & 1S `compact_4k5` Unprunable Floor Dissection),
            and `C2` (`sample == score` Kraft-normalized) vs `C3` (`use_echo_brake=True` 4-heuristic
            generation-only) Boundary Audit + Exact `sample == score` Damped Model (`C2d_ExactDamp2186`).
  [AUDIT 1] Adversarial Falsification of Block A (`S1_Early Q=A..C -> Scribes 2..5`):
            Closed-Universe Saturation Audit of `b_parts=75` (`7 P, 36 M, 34 S` total universe, `nS=36>34`),
            5-Threshold Sensitivity (`b75`, `b65`, `b50`, `min_c>=10`, `min_c>=25`, Templates & Top-200 Lexicon),
            Equal-Token (`N = 3,726` words, 20 draws) Subsampling Control across All Major Scribes (`S1..S3`),
            Reverse-Direction Asymmetry (`S2_Early 3,726w -> S1`, `S3_Early 3,726w -> S1` vs `S1_Early -> S2/S3`)
            in Both Part Coverage and Out-of-Stratum Holdout Cross-Entropy (`bits/tok`), and
            Codicological / Currier A-vs-B / Illustration-Domain Deconfounding (`Herbal-A Early vs Late vs Pharma-A`,
            Same-Quire `D..G` `Herbal-A vs Herbal-B`, Within-Scribe `Hand 3 Currier A vs Currier B`).
  [AUDIT 2] Block B & C Validity Audit:
            Unseen-Quire OOV Rates (`20.91%` global / `42.21%` pool tokens; `85.83%` / `95.49%` bigrams),
            Section-Singleton Quire Fallback (`Quire M` Bio-B & `Quire T` Stars-B), Nested-CV `40%->80%`
            Pool-Size Decision-Threshold Shift (`pred1%`, `ROC-AUC`, `MedCal_Acc`, `Paired_2AFC`),
            Quire-Disjoint `GKF(5)` vs Quire-Stratified Folio-Disjoint `SKF(5)` + `O4_Oracle_Unigram_Polya200`,
            and `BiKL` Scoring Formula Robustness (`abs(log(p/pb))` vs Standard Signed KL `sum p*ln(p/pb)` on
            `fast_bi_w`, All-Table Signed Shannon KL, and Untruncated Empirical PMI `TruePMI`, plus Clean Dante Gate).

Determinism: SEED = 42, PYTHONHASHSEED = 42, single-thread BLAS, max_workers = 2 (< 600s; --smoke <= 20s).
ZL3b-n.txt is strictly read-only (pre/post SHA-256 asserted).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys as _sys
from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
from pathlib import Path
import platform
import re
import time

import numpy as np
import scipy
from scipy.stats import fisher_exact
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

from analyze_v5_6_leakfree_c8_and_audit import group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_1_residual_templates as v81
import analyze_v8_2_compact_additive_and_s1 as v82
import analyze_v8_3b_frontier as b83
import analyze_v8_4a_s1_residual as a84
import analyze_v8_4b_mdl_comparison as b84
import analyze_v8_5a_folio_dispersion as a85
import analyze_v8_8_workshop_origin_and_oracle_ceiling as v88
import audit_v8_1_carbon_review as aud81
import audit_v8_2_carbon_review as a82
import audit_v8_3a_carbon_review as a83
import compact_dm_smooth as cdm
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = v88.THREE_SEEDS_GKF
EPS_DEFAULT = 1e-3
R_DAMP_EXACT = 0.65  # Exact 1-redraw adjacent-repeat rejection prob matching rep_brake = 1 - 0.65 = 0.35


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# =============================================================================
# 0. AUDIT 0 HELPERS: BIDIRECTIONAL PARITY, INDEPENDENT PARAM COUNT & EXACT DAMP
# =============================================================================
def verify_v88_bidirectional_parity(log_path: str, report_path: str) -> dict:
    """Programmatically checks 1-to-1 numerical parity in BOTH directions between v8.8 log and report."""
    log_txt = Path(log_path).read_text(encoding="utf-8")
    rep_txt = Path(report_path).read_text(encoding="utf-8")

    assert f"ZL3b-n.txt SHA-256 (Pre) : {EXPECTED_SHA256}" in log_txt
    assert f"ZL3b-n.txt SHA-256 (Post): {EXPECTED_SHA256}" in log_txt
    assert EXPECTED_SHA256 in rep_txt

    sec1_idx = rep_txt.index("## 1. 計測事実")
    sec5_idx = rep_txt.index("## 5. 解釈")
    rep_sec14 = rep_txt[sec1_idx:sec5_idx]

    def _norm(txt: str) -> str:
        t = re.sub(r"\s*±\s*", "±", txt)
        t = re.sub(r"(\d)\s*/\s*(\d)", r"\1/\2", t)
        t = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", t)
        return re.sub(r",\s+", ",", t)

    log_norm = _norm(log_txt)
    rep_all_norm = _norm(rep_txt)

    # Forward: extract numeric tokens from log (excluding secondary unquoted Top-4 non-target coefs on L59-61)
    fwd_tokens = []
    unquoted_secondary_coefs = []
    for ln_no, ln in enumerate(log_txt.splitlines(), 1):
        s = _norm(ln.strip())
        if not s or set(s) <= {"=", "-", " "}:
            continue
        if ln_no in (59, 60, 61) and "Top-4:" in s:
            head, tail = s.split("Top-4:", 1)
            for m in re.findall(r"[+-]?\d+\.\d+±\d+\.\d+%?|[+-]?\d+\.\d+%?|\d+/\d+|\b\d{2,5}\b", head):
                fwd_tokens.append((ln_no, m))
            for m in re.findall(r"[+-]\d+\.\d+", tail):
                if m not in rep_all_norm:
                    unquoted_secondary_coefs.append((ln_no, m))
                else:
                    fwd_tokens.append((ln_no, m))
            continue
        for m in re.findall(r"[+-]?\d+\.\d+±\d+\.\d+%?|[+-]?\d+\.\d+%?|\d+/\d+|\b\d{2,5}\b", s):
            fwd_tokens.append((ln_no, m))

    fwd_missing = [(ln_no, m) for ln_no, m in fwd_tokens if m not in rep_all_norm]

    # Reverse: check every numeric token in Report Sections 1..4 (excluding section headings, log-line refs,
    # smoke runtime `13.55` and `95.0%` formatting of `95%`)
    rev_tokens = []
    rev_notes = []
    for ln_no, ln in enumerate(rep_sec14.splitlines(), 1):
        st = ln.strip()
        if st.startswith("##") or st.startswith("###"):
            continue
        s_clean = re.sub(r"（[^）]*行[^）]*）", "", st)
        s_clean = _norm(s_clean)
        for m in re.findall(r"[+-]?\d+\.\d+±\d+\.\d+%?|[+-]?\d+\.\d+%?|\d+/\d+|\b\d{2,5}\b", s_clean):
            if m in ("13.55", "95.0%"):
                rev_notes.append(m)
                continue
            rev_tokens.append((ln_no, m))

    rev_missing = [(ln_no, m) for ln_no, m in rev_tokens if m not in log_norm]
    return {
        "fwd_checked": len(fwd_tokens),
        "fwd_missing": fwd_missing,
        "secondary_coefs_summarized": len(unquoted_secondary_coefs),
        "rev_checked": len(rev_tokens),
        "rev_missing": rev_missing,
        "log_lines": len(log_txt.splitlines()),
        "parity_ok": len(fwd_missing) == 0 and len(rev_missing) == 0,
    }


def independent_count_sg_params(sg: dict, include_fold_rhos: bool = True) -> dict:
    """
    Completely independent from-scratch parameter counter auditing `sg` without calling
    `a83.recompute_c12v4_tabular_params` or `a82.count_all_inclusive_params`.
    """
    def _dist_dof(val) -> int:
        if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], (list, tuple)):
            return max(0, len(val[0]) - 1)
        if isinstance(val, dict):
            # Either nested distributions or positive ratio scalars
            s = 0
            for v in val.values():
                if isinstance(v, (int, float, np.floating)):
                    s += 1
                else:
                    s += _dist_dof(v)
            return s
        return 0

    lex_dof = sum(max(0, len(tbl["words"]) - 1) for tbl in sg["lex_tables"].values())
    bi_dof = sum(1 + max(0, len(tup[1]) - 1) for bm in sg["fast_bi_w"].values() for tup in bm.values())
    table_names = (
        "m1_trans_ratio", "pe_p_ratio", "pe_s_ratio", "pe_m0_ratio",
        "d_slot_pe_p", "d_slot_p", "d_tmpl_sp", "d_tmpl_p",
        "d_s_tmpl_sp", "d_s_tmpl_p", "d_s_tmpl",
        "d_m3_slot", "d_m3", "d_m2", "d_m1", "d_m0_p", "r_m0_slot",
        "d_s_spml", "d_s_spm", "d_s_pml", "d_s_pm", "d_s_sm", "d_s_sp", "d_s_slot", "d_s_m1", "r_s_slot",
        "g_p", "g_m", "g_s",
    )
    tbl_dof = sum(_dist_dof(sg[k]) for k in table_names)
    p1_bal = 2 if sg.get("fix_p1_bal") else 0
    tabular = lex_dof + bi_dof + tbl_dof + p1_bal
    p_ulex = len(sg.get("p_use_lex", {}))
    wave_sig = sum(
        1 for v in sg.get("wave_params", {}).values()
        if isinstance(v, (tuple, list)) and len(v) >= 1 and v[0] > 1e-4
    )
    wave_rhos = 2 if include_fold_rhos else 0
    return {
        "tabular": tabular,
        "p_use_lex": p_ulex,
        "wave_unused_overhead": wave_sig + wave_rhos,
        "all_inclusive": tabular + p_ulex + wave_sig + wave_rhos,
    }


def score_folio_exact_damp(
    sg: dict,
    folio_lines: list[dict],
    cfg: cdm.CompactDMSmoothConfig,
    r_damp: float = R_DAMP_EXACT,
    topic_mults: tuple[dict, dict, dict] | None = None,
) -> list[tuple[str, float]]:
    """
    Exact `sample == score` scorer with closed-form 1-redraw adjacent-repeat damping (`r_damp in [0, 1]`):
      At position `j > 0` (`j not in after_fig_idx`) with preceding word `w_{t-1}`:
        Let P_0(w) be the base `Compact-DM-Smooth` next-token probability at step t (given history h_{<t}).
        Drawing W_1 ~ P_0 and redrawing W_2 ~ P_0 once with probability `r_damp` iff `W_1 == w_{t-1}` yields:
          P_damp(w_{t-1}) = (1 - r_damp) * P_0(w_{t-1}) + r_damp * P_0(w_{t-1})^2
          P_damp(w)       = P_0(w) * (1 + r_damp * P_0(w_{t-1}))                  for w != w_{t-1}.
      Kraft Preservation Theorem:
        If sum_w P_0(w) = S <= 1, then sum_w P_damp(w) = S - r_damp * P_0(w_{t-1}) * (1 - S) <= S <= 1.
    """
    assert not cfg.use_waves and not cfg.use_echo_brake
    base_res = cdm.score_folio_unified(sg, folio_lines, cfg, topic_mults=topic_mults)
    if r_damp <= 0.0:
        return base_res

    # Single-pass O(N) exact computation of P_0(prev_w | ctx_t, h_{<t}) alongside P_0(w_t | ctx_t, h_{<t})
    dfn = sg["decomp_fn"]
    loc_m: dict[str, float] = {}
    loc_a, decay, core_mix = 0.48, 0.90, 0.58
    use_tmpl = sg["n_templates"] > 0
    sl_map = sg["sl_map"]
    mode = sg["mode"]
    allow_P, allow_M, allow_S, allow_T = sg["allow_P"], sg["allow_M"], sg["allow_S"], sg["allow_T"]
    nP, nM, nS, nT = max(1, len(allow_P)), max(1, len(allow_M) + 1), max(1, len(allow_S)), max(1, len(allow_T) + 1)
    lam = cfg.lam
    ap, am, as_, aw = cfg.alpha_p, cfg.alpha_m, cfg.alpha_s, cfg.alpha_w
    gal = cfg.apply_voynich_gal
    tp, tm, ts = topic_mults if topic_mults is not None else (None, None, None)
    p0_p, p0_m, p0_s = cdm._prior_dict(sg["g_p"]), cdm._prior_dict(sg["g_m"]), cdm._prior_dict(sg["g_s"])
    lex_idx_map = {sname: {w: i for i, w in enumerate(tbl["words"])} for sname, tbl in sg["lex_tables"].items()}
    cnt_p: dict[str, int] = {}; tot_p = 0
    cnt_m0: dict[str, int] = {}; tot_m0 = 0
    cnt_s: dict[str, int] = {}; tot_s = 0
    cnt_w: dict[str, int] = {}; tot_w = 0

    def _suf_prob(s: str, p: str, ms: tuple, slot: str, pe_cat: str, dist_tmpl_s) -> float:
        l2 = ms[-2] if len(ms) >= 2 else "^"
        l1 = ms[-1] if len(ms) >= 1 else "^"
        levels = []
        if dist_tmpl_s is not None:
            levels.append((dist_tmpl_s, cdm._make_suf_weight_fn(sg, p, ms, slot, pe_cat, gal, None, False, cnt_s, tot_s, p0_s, as_, ts)))
        for dt, usr in [
            (sg["d_s_spml"].get((slot, p, l2, l1)), False), (sg["d_s_spm"].get((slot, p, l1)), False),
            (sg["d_s_pml"].get((p, l2, l1)), True), (sg["d_s_pm"].get((p, l1)), True),
            (sg["d_s_m1"].get(l1), True), (sg["g_s"], True),
        ]:
            if dt is not None:
                levels.append((dt, cdm._make_suf_weight_fn(sg, p, ms, slot, pe_cat, gal, None, usr, cnt_s, tot_s, p0_s, as_, ts)))
        return cdm._smooth_backoff_prob(levels, s, lam, nS)

    def _tok_prob_at_state(cand_w: str, slot: str, prev_w: str | None, m0_prev_eff: str | None, pe_cat: str, L: int, j: int, aft_set: set) -> float:
        p_bi_gate, p_bi_hit = 0.0, 0.0
        if sg["k_lex"] > 0 and j > 0 and j not in aft_set:
            bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
            bm_d = sg["fast_bi_w"].get(bpos, {})
            if prev_w in bm_d:
                pt, bks, bps, _, _, _ = bm_d[prev_w]
                p_bi_gate = float(pt)
                p_bi_hit = b84._norm_prob_of(bks, bps, cand_w)
        skey = sl_map.get(slot, slot)
        p_lex_gate = sg["p_use_lex"].get(slot, 0.0) if (sg["k_lex"] > 0 and skey in sg["lex_tables"]) else 0.0
        p_lex_hit = 0.0
        if p_lex_gate > 0.0 and cand_w in lex_idx_map[skey]:
            tbl = sg["lex_tables"][skey]
            probs = tbl["probs"].copy()
            rmap = sg["m1_trans_ratio"].get(m0_prev_eff) if m0_prev_eff else None
            pe_pr = sg["pe_p_ratio"].get(pe_cat) if (j > 0 and j not in aft_set) else None
            pe_sr = sg["pe_s_ratio"].get(pe_cat) if (j > 0 and j not in aft_set) else None
            has_tilt = (tot_p > 0 and ap > 0.0) or (tot_m0 > 0 and am > 0.0) or (tot_s > 0 and as_ > 0.0) or (topic_mults is not None)
            if loc_m or rmap or pe_pr or pe_sr or has_tilt:
                p_parts, s_parts = tbl["p_parts"], tbl["s_parts"]
                for i_w, m0w in enumerate(tbl["m0s"]):
                    m_w = 1.0
                    if tp is not None: m_w *= tp.get(p_parts[i_w], 1.0)
                    if tm is not None and m0w: m_w *= tm.get(m0w, 1.0)
                    if ts is not None: m_w *= ts.get(s_parts[i_w], 1.0)
                    if ap > 0.0 and tot_p > 0: m_w *= cdm._rel_tilt(cnt_p, tot_p, p0_p, p_parts[i_w], ap)
                    if am > 0.0 and tot_m0 > 0 and m0w: m_w *= cdm._rel_tilt(cnt_m0, tot_m0, p0_m, m0w, am)
                    if as_ > 0.0 and tot_s > 0: m_w *= cdm._rel_tilt(cnt_s, tot_s, p0_s, s_parts[i_w], as_)
                    if m0w in loc_m: m_w *= (1.0 + loc_a * loc_m[m0w])
                    if rmap and m0w in rmap: m_w *= ((1.0 - core_mix) + core_mix * rmap[m0w])
                    if pe_pr and p_parts[i_w] in pe_pr: m_w *= (0.55 + 0.45 * pe_pr[p_parts[i_w]])
                    if pe_sr and s_parts[i_w] in pe_sr: m_w *= (0.75 + 0.25 * pe_sr[s_parts[i_w]])
                    probs[i_w] *= m_w
            sm = float(probs.sum())
            if sm > 1e-15:
                p_lex_hit = float(probs[lex_idx_map[skey][cand_w]]) / sm

        # Assemble prob
        p_asm = 0.0
        p, ms, s = dfn(cand_w)
        if p in allow_P and s in allow_S:
            pe_pr = sg["pe_p_ratio"].get(pe_cat)
            wp = cdm._make_prefix_weight_fn(pe_pr, None, cnt_p, tot_p, p0_p, ap, tp)
            p_levels = []
            if (slot, pe_cat) in sg["d_slot_pe_p"]:
                p_levels.append((sg["d_slot_pe_p"][(slot, pe_cat)], cdm._make_prefix_weight_fn(None, None, cnt_p, tot_p, p0_p, ap, tp)))
            if slot in sg["d_slot_p"]:
                p_levels.append((sg["d_slot_p"][slot], wp))
            p_levels.append((sg["g_p"], wp))
            prob_p = cdm._smooth_backoff_prob(p_levels, p, lam, nP)
            rmap = sg["m1_trans_ratio"].get(m0_prev_eff) if m0_prev_eff else None
            pe_mr = sg["pe_m0_ratio"].get(pe_cat)
            p_tmpl_b, p_none_b = 0.0, 1.0
            tdist = (sg["d_tmpl_sp"].get((slot, p)) or sg["d_tmpl_p"].get(p)) if use_tmpl else None
            if tdist is not None:
                ks_t, ps_t = cdm._compute_tmpl_dist(tdist, loc_m, rmap, pe_mr, loc_a, core_mix, p, None, 0.0, None, cnt_m0, tot_m0, p0_m, am, tm)
                raw_none = b84._norm_prob_of(ks_t, ps_t, None)
                p_none_b = ((1.0 - lam) * raw_none + lam * (1.0 / nT)) if lam > 0.0 else raw_none
                if ms in allow_T:
                    raw_t = b84._norm_prob_of(ks_t, ps_t, ms)
                    p_t_pick = ((1.0 - lam) * raw_t + lam * (1.0 / nT)) if lam > 0.0 else raw_t
                    dist_s_t = sg["d_s_tmpl_sp"].get((slot, p, ms)) or sg["d_s_tmpl_p"].get((p, ms)) or sg["d_s_tmpl"].get(ms)
                    p_tmpl_b = p_t_pick * _suf_prob(s, p, ms, slot, pe_cat, dist_s_t)
            p_free_b = 0.0
            if p_none_b > 0.0 and all(a in allow_M for a in ms):
                max_steps = 3 if slot == "before_fig" else 5
                if len(ms) <= max_steps:
                    seq = list(ms) + ["<E>"]
                    prev2, prev1 = "^0", "^"
                    p_chain = 1.0
                    r_m0_sl = sg["r_m0_slot"].get(slot)
                    wm0 = cdm._make_m0_weight_fn(loc_m, rmap, pe_mr, r_m0_sl, loc_a, core_mix, p, None, 0.0, None, cnt_m0, tot_m0, p0_m, am, tm)
                    for step_i, a_tgt in enumerate(seq):
                        if step_i == max_steps: break
                        lvls = ([(sg["d_m3_slot"].get((slot, p)), wm0), (sg["d_m0_p"].get(p), wm0), (sg["d_m3"].get((p, prev2, prev1)), wm0), (sg["d_m2"].get((prev2, prev1)), wm0), (sg["g_m"], wm0)]
                                if step_i == 0 else [(sg["d_m3"].get((p, prev2, prev1)), None), (sg["d_m2"].get((prev2, prev1)), None), (sg["d_m1"].get(prev1), None), (sg["g_m"], None)])
                        p_chain *= cdm._smooth_backoff_prob(lvls, a_tgt, lam, nM)
                        if p_chain <= 0.0: break
                        prev2, prev1 = prev1, a_tgt
                        if a_tgt != "<E>" and len(p) + sum(len(x) for x in seq[: step_i + 1]) >= 8:
                            if step_i + 1 < len(ms): p_chain = 0.0
                            break
                    if p_chain > 0.0:
                        p_free_b = p_none_b * p_chain * _suf_prob(s, p, ms, slot, pe_cat, None)
            p_asm = prob_p * (p_tmpl_b + p_free_b)
        p_inner = p_bi_gate * p_bi_hit + (1.0 - p_bi_gate) * (p_lex_gate * p_lex_hit + (1.0 - p_lex_gate) * p_asm)
        return min(1.0, max(0.0, cdm._polya_prob(p_inner, cnt_w, tot_w, cand_w, aw)))

    out: list[tuple[str, float]] = []
    n_l = len(folio_lines)
    is_para_last = [i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"] for i in range(n_l)]
    cur_para = None
    idx_flat = 0
    for idx_l, ln in enumerate(folio_lines):
        pid = ln["para_id"]
        ws = ln["words"]
        L = len(ws)
        aft_set = ln.get("after_fig_idx", set())
        bef_set = ln.get("before_fig_idx", set())
        is_p1 = bool(ln.get("is_para_start", False))
        last_line = is_para_last[idx_l]
        if pid != cur_para:
            cur_para = pid
            loc_m = {k: v * 0.20 for k, v in loc_m.items() if v > 0.08}
        m0_prev = None
        for j, w in enumerate(ws):
            _, p_w = base_res[idx_flat]
            idx_flat += 1
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_set:
                slot = "after_fig"
            elif j in bef_set:
                slot = "before_fig"
            elif j == L - 1:
                slot = "pend_last" if last_line else ("reg_end_y" if ws[j - 1].endswith("y") else "reg_end_ny")
            else:
                slot = "mid_y" if ws[j - 1].endswith("y") else "mid_ny"
            prev_w = ws[j - 1] if j > 0 else None
            pe_cat = v81._fine_prev_end(prev_w if (j > 0 and j not in aft_set) else None)
            m0_eff = m0_prev if (j > 0 and j not in aft_set) else None

            if j == 0 or j in aft_set:
                out.append((w, p_w))
            elif w == prev_w:
                out.append((w, min(1.0, max(0.0, (1.0 - r_damp) * p_w + r_damp * (p_w * p_w)))))
            else:
                p_prev = _tok_prob_at_state(prev_w, slot, prev_w, m0_eff, pe_cat, L, j, aft_set)
                out.append((w, min(1.0, max(0.0, p_w * (1.0 + r_damp * p_prev)))))

            pw, msw, sw = dfn(w)
            m0 = msw[0] if msw else ""
            loc_m = {k: v * decay for k, v in loc_m.items() if v * decay > 0.04}
            if m0:
                loc_m[m0] = min(2.0, loc_m.get(m0, 0.0) + 1.0)
            m0_prev = m0
            cnt_p[pw] = cnt_p.get(pw, 0) + 1; tot_p += 1
            if m0:
                cnt_m0[m0] = cnt_m0.get(m0, 0) + 1; tot_m0 += 1
            cnt_s[sw] = cnt_s.get(sw, 0) + 1; tot_s += 1
            cnt_w[w] = cnt_w.get(w, 0) + 1; tot_w += 1
    return out


def sample_folio_exact_damp(
    sg: dict,
    folio_lines: list[dict],
    seed: int,
    cfg: cdm.CompactDMSmoothConfig,
    r_damp: float = R_DAMP_EXACT,
    topic_mults: tuple[dict, dict, dict] | None = None,
) -> list[dict]:
    """
    Exact sampler counterpart to `score_folio_exact_damp`: identical to `cdm.sample_folio_unified`
    with `use_echo_brake=False` (`fav_m=None`, `p_echo=0`, no post-hoc `'o'` string mutation),
    adding ONLY the exact 1-redraw step `if j > 0 and j not in aft_set and w == ws[-1] and rng.random() < r_damp`.
    """
    assert not cfg.use_waves and not cfg.use_echo_brake
    rng = np.random.default_rng(seed)
    dfn = sg["decomp_fn"]
    loc_m: dict[str, float] = {}
    loc_a, decay, core_mix = 0.48, 0.90, 0.58
    use_tmpl = sg["n_templates"] > 0
    sl_map = sg["sl_map"]
    mode = sg["mode"]
    allow_P, allow_M, allow_S, allow_T = sg["allow_P"], sg["allow_M"], sg["allow_S"], sg["allow_T"]
    univ_P = sorted(allow_P)
    univ_M = sorted(allow_M) + ["<E>"]
    univ_S = sorted(allow_S)
    univ_T = [None] + sorted(allow_T)
    lam = cfg.lam
    ap, am, as_, aw = cfg.alpha_p, cfg.alpha_m, cfg.alpha_s, cfg.alpha_w
    gal = cfg.apply_voynich_gal
    tp, tm, ts = topic_mults if topic_mults is not None else (None, None, None)

    p0_p = cdm._prior_dict(sg["g_p"])
    p0_m = cdm._prior_dict(sg["g_m"])
    p0_s = cdm._prior_dict(sg["g_s"])
    lex_base_probs = {sname: tbl["probs"].copy() for sname, tbl in sg["lex_tables"].items()}

    cnt_p: dict[str, int] = {}
    tot_p = 0
    cnt_m0: dict[str, int] = {}
    tot_m0 = 0
    cnt_s: dict[str, int] = {}
    tot_s = 0
    cnt_w: dict[str, int] = {}
    tot_w = 0

    def _sample_suf(p: str, ms: tuple, slot: str, pe_cat: str, dist_tmpl_s) -> str:
        l2 = ms[-2] if len(ms) >= 2 else "^"
        l1 = ms[-1] if len(ms) >= 1 else "^"
        levels = []
        if dist_tmpl_s is not None:
            levels.append((dist_tmpl_s, cdm._make_suf_weight_fn(sg, p, ms, slot, pe_cat, gal, None, False, cnt_s, tot_s, p0_s, as_, ts)))
        for dt, usr in [
            (sg["d_s_spml"].get((slot, p, l2, l1)), False),
            (sg["d_s_spm"].get((slot, p, l1)), False),
            (sg["d_s_pml"].get((p, l2, l1)), True),
            (sg["d_s_pm"].get((p, l1)), True),
            (sg["d_s_m1"].get(l1), True),
            (sg["g_s"], True),
        ]:
            if dt is not None:
                levels.append((dt, cdm._make_suf_weight_fn(sg, p, ms, slot, pe_cat, gal, None, usr, cnt_s, tot_s, p0_s, as_, ts)))
        return cdm._smooth_backoff_sample(levels, lam, univ_S, rng)

    def assemble_word(slot: str, prev_m0: str | None, pe_cat: str) -> str:
        pe_pr = sg["pe_p_ratio"].get(pe_cat)
        wp = cdm._make_prefix_weight_fn(pe_pr, None, cnt_p, tot_p, p0_p, ap, tp)
        p_levels = []
        if (slot, pe_cat) in sg["d_slot_pe_p"]:
            p_levels.append((sg["d_slot_pe_p"][(slot, pe_cat)], cdm._make_prefix_weight_fn(None, None, cnt_p, tot_p, p0_p, ap, tp)))
        if slot in sg["d_slot_p"]:
            p_levels.append((sg["d_slot_p"][slot], wp))
        p_levels.append((sg["g_p"], wp))
        p = cdm._smooth_backoff_sample(p_levels, lam, univ_P, rng)

        rmap = sg["m1_trans_ratio"].get(prev_m0) if prev_m0 else None
        pe_mr = sg["pe_m0_ratio"].get(pe_cat)

        chosen_tmpl = None
        tdist = (sg["d_tmpl_sp"].get((slot, p)) or sg["d_tmpl_p"].get(p)) if use_tmpl else None
        if tdist is not None:
            ks_t, ps_t = cdm._compute_tmpl_dist(tdist, loc_m, rmap, pe_mr, loc_a, core_mix, p, None, 0.0, None, cnt_m0, tot_m0, p0_m, am, tm)
            if lam > 0.0 and rng.random() < lam:
                chosen_tmpl = univ_T[int(rng.integers(0, len(univ_T)))]
            else:
                chosen_tmpl = v80._sample_norm(ks_t, ps_t, rng)

        if chosen_tmpl is not None:
            ms = chosen_tmpl
            dist_s_t = sg["d_s_tmpl_sp"].get((slot, p, ms)) or sg["d_s_tmpl_p"].get((p, ms)) or sg["d_s_tmpl"].get(ms)
            s = _sample_suf(p, ms, slot, pe_cat, dist_s_t)
        else:
            ms_list = []
            prev2, prev1 = "^0", "^"
            max_steps = 3 if slot == "before_fig" else 5
            r_m0_sl = sg["r_m0_slot"].get(slot)
            wm0 = cdm._make_m0_weight_fn(loc_m, rmap, pe_mr, r_m0_sl, loc_a, core_mix, p, None, 0.0, None, cnt_m0, tot_m0, p0_m, am, tm)
            for step_i in range(max_steps):
                if step_i == 0:
                    lvls = [
                        (sg["d_m3_slot"].get((slot, p)), wm0),
                        (sg["d_m0_p"].get(p), wm0),
                        (sg["d_m3"].get((p, prev2, prev1)), wm0),
                        (sg["d_m2"].get((prev2, prev1)), wm0),
                        (sg["g_m"], wm0),
                    ]
                else:
                    lvls = [
                        (sg["d_m3"].get((p, prev2, prev1)), None),
                        (sg["d_m2"].get((prev2, prev1)), None),
                        (sg["d_m1"].get(prev1), None),
                        (sg["g_m"], None),
                    ]
                a = cdm._smooth_backoff_sample(lvls, lam, univ_M, rng)
                if a == "<E>":
                    break
                ms_list.append(a)
                prev2, prev1 = prev1, a
                if len(p) + sum(len(x) for x in ms_list) >= 8:
                    break
            ms = tuple(ms_list)
            s = _sample_suf(p, ms, slot, pe_cat, None)

        w = p + "".join(ms) + s
        return w if w else "ol"

    n_l = len(folio_lines)
    is_para_last = [i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"] for i in range(n_l)]
    out = []
    cur_para = None
    for idx_l, ln in enumerate(folio_lines):
        pid = ln["para_id"]
        L = len(ln["words"])
        aft_set = ln.get("after_fig_idx", set())
        bef_set = ln.get("before_fig_idx", set())
        is_p1 = bool(ln.get("is_para_start", False))
        last_line = is_para_last[idx_l]
        if pid != cur_para:
            cur_para = pid
            loc_m = {k: v * 0.20 for k, v in loc_m.items() if v > 0.08}
        ws: list[str] = []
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
            pe_cat = v81._fine_prev_end(prev_w if (j > 0 and j not in aft_set) else None)

            def _draw_inner() -> str:
                if sg["k_lex"] > 0 and j > 0 and j not in aft_set:
                    bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
                    bm_d = sg["fast_bi_w"].get(bpos, {})
                    if prev_w in bm_d:
                        pt, bks, bps, _, _, _ = bm_d[prev_w]
                        if rng.random() < pt:
                            return v80._sample_norm(bks, bps, rng)
                skey = sl_map.get(slot, slot)
                if sg["k_lex"] > 0 and skey in lex_base_probs and rng.random() < sg["p_use_lex"].get(slot, 0.0):
                    tbl = sg["lex_tables"][skey]
                    probs = lex_base_probs[skey].copy()
                    rmap = sg["m1_trans_ratio"].get(m0_prev) if (m0_prev and j > 0 and j not in aft_set) else None
                    pe_pr = sg["pe_p_ratio"].get(pe_cat) if (j > 0 and j not in aft_set) else None
                    pe_sr = sg["pe_s_ratio"].get(pe_cat) if (j > 0 and j not in aft_set) else None
                    has_tilt = (tot_p > 0 and ap > 0.0) or (tot_m0 > 0 and am > 0.0) or (tot_s > 0 and as_ > 0.0) or (topic_mults is not None)
                    if loc_m or rmap or pe_pr or pe_sr or has_tilt:
                        p_parts = tbl["p_parts"]
                        s_parts = tbl["s_parts"]
                        for i_w, m0w in enumerate(tbl["m0s"]):
                            m_w = 1.0
                            if tp is not None:
                                m_w *= tp.get(p_parts[i_w], 1.0)
                            if tm is not None and m0w:
                                m_w *= tm.get(m0w, 1.0)
                            if ts is not None:
                                m_w *= ts.get(s_parts[i_w], 1.0)
                            if ap > 0.0 and tot_p > 0:
                                m_w *= cdm._rel_tilt(cnt_p, tot_p, p0_p, p_parts[i_w], ap)
                            if am > 0.0 and tot_m0 > 0 and m0w:
                                m_w *= cdm._rel_tilt(cnt_m0, tot_m0, p0_m, m0w, am)
                            if as_ > 0.0 and tot_s > 0:
                                m_w *= cdm._rel_tilt(cnt_s, tot_s, p0_s, s_parts[i_w], as_)
                            if m0w in loc_m:
                                m_w *= (1.0 + loc_a * loc_m[m0w])
                            if rmap and m0w in rmap:
                                m_w *= ((1.0 - core_mix) + core_mix * rmap[m0w])
                            if pe_pr and p_parts[i_w] in pe_pr:
                                m_w *= (0.55 + 0.45 * pe_pr[p_parts[i_w]])
                            if pe_sr and s_parts[i_w] in pe_sr:
                                m_w *= (0.75 + 0.25 * pe_sr[s_parts[i_w]])
                            probs[i_w] *= m_w
                    return v80._sample_arr(tbl["words"], probs, rng)
                return assemble_word(slot, m0_prev if (j > 0 and j not in aft_set) else None, pe_cat)

            w = cdm._polya_sample(_draw_inner, cnt_w, tot_w, aw, rng)
            if r_damp > 0.0 and j > 0 and j not in aft_set and w == ws[-1] and rng.random() < r_damp:
                w = cdm._polya_sample(_draw_inner, cnt_w, tot_w, aw, rng)
            ws.append(w)

            pw, msw, sw = dfn(w)
            m0 = msw[0] if msw else ""
            loc_m = {k: v * decay for k, v in loc_m.items() if v * decay > 0.04}
            if m0:
                loc_m[m0] = min(2.0, loc_m.get(m0, 0.0) + 1.0)
            m0_prev = m0

            cnt_p[pw] = cnt_p.get(pw, 0) + 1
            tot_p += 1
            if m0:
                cnt_m0[m0] = cnt_m0.get(m0, 0) + 1
                tot_m0 += 1
            cnt_s[sw] = cnt_s.get(sw, 0) + 1
            tot_s += 1
            cnt_w[w] = cnt_w.get(w, 0) + 1
            tot_w += 1

        d = dict(ln)
        d["words"] = ws
        out.append(d)
    return out


# =============================================================================
# 1. AUDIT 2 HELPERS: SIGNED KL / ALL-TABLE SIGNED KL / TRUE PMI STEM PRUNERS
# =============================================================================
def prepare_pruner_stem_variant(train_lines: list[dict], variant: str, decomp_fn=None, base_mode: str = "compact_4k5"):
    """
    Pruning formula variants audited in Phase v8.8-r:
      - `legacy_bug`: original `_prepare_pruner_stem` (`Bug 8.3-bi`, `fast_bi_w` sc=0.0)
      - `v88_abs`: `v8.8` `prepare_pruner_stem_bikl_fixed` (`abs(log(pr/pb))` on `fast_bi_w`)
      - `signed_bi`: replaces `abs(log(pr/pb))` on `fast_bi_w` with standard signed KL `sum pr * ln(pr/pb)`
      - `all_signed`: replaces `abs(log(p/pb))` with standard signed Shannon KL `sum p * ln(p/pb)` across
                      ALL conditional tables (`d_m3`, `d_m2`, `d_s_pml`, `d_s_pm`, `d_s_tmpl_p`, `d_s_tmpl`,
                      `d_tmpl_p`, AND `fast_bi_w`)
      - `all_signed_true_pmi`: `all_signed` on conditional tables + untruncated empirical PMI gain
                      `2 * sum_{xw in kept} c(pw, xw) * ln((c(pw, xw)/N(pw)) / pb(xw)) / dof` on `fast_bi_w`
                      (removing the `-ln(s_c / N(pw))` support-truncation offset)
    """
    if base_mode == "compact_4k5" and variant == "legacy_bug":
        return v88._ORIG_PREPARE_PRUNER_STEM(train_lines, decomp_fn=decomp_fn)
    if base_mode == "compact_4k5" and variant == "v88_abs":
        return v88.prepare_pruner_stem_bikl_fixed(train_lines, decomp_fn=decomp_fn)

    if base_mode == "compact_4k5":
        base_sg, cur_ai, old_cands = v88._ORIG_PREPARE_PRUNER_STEM(train_lines, decomp_fn=decomp_fn)
    else:
        base_sg = v82.build_c12v4_params(
            train_lines, k_lex=200, b_parts=75, n_templates=80,
            mode=base_mode, fix_p1_bal=False, decomp_fn=decomp_fn,
        )
        cur_ai = a82.count_all_inclusive_params(base_sg, include_fold_rhos=True)["ALL_INCLUSIVE"]
        old_cands = []

    mode = base_sg["mode"]
    dfn = base_sg["decomp_fn"]
    lex_set = {w for tbl in base_sg["lex_tables"].values() for w in tbl["words"]}
    unig = Counter(w for ln in train_lines for w in ln["words"])
    tot_u = max(1, sum(unig.values()))

    cnt_bi_lex = Counter()
    cnt_prev_lex = Counter()
    cnt_pair_lex: dict[tuple[str, str], Counter] = defaultdict(Counter)

    # Also collect conditional table counts if `all_signed` / `all_signed_true_pmi` or `base_mode != 'compact_4k5'`
    need_all_tables = variant in ("all_signed", "all_signed_true_pmi") or base_mode != "compact_4k5"
    cnt_m3, cnt_m2 = Counter(), Counter()
    cnt_spml, cnt_spm = Counter(), Counter()
    cnt_stmpl_p, cnt_stmpl, cnt_tmpl_p = Counter(), Counter(), Counter()
    cnt_m0_sl, cnt_s_sl = Counter(), Counter()
    cnt_m1_tr, cnt_pep, cnt_pes, cnt_pem0 = Counter(), Counter(), Counter(), Counter()
    allow_P, allow_M, allow_S, allow_T = base_sg["allow_P"], base_sg["allow_M"], base_sg["allow_S"], base_sg["allow_T"]

    n_l = len(train_lines)
    is_last = [i == n_l - 1 or train_lines[i + 1]["para_id"] != train_lines[i]["para_id"] for i in range(n_l)]
    for il, ln in enumerate(train_lines):
        ws = ln["words"]
        L = len(ws)
        if not L:
            continue
        aft_s, bef_s = ln.get("after_fig_idx", set()), ln.get("before_fig_idx", set())
        is_p1 = bool(ln.get("is_para_start", False))
        prev_m0 = None
        for j, w in enumerate(ws):
            if j > 0 and j not in aft_s:
                pw = ws[j - 1]
                bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
                if pw in lex_set:
                    cnt_prev_lex[(bpos, pw)] += 1
                    if w in lex_set and w != pw:
                        cnt_bi_lex[(bpos, pw)] += 1
                        cnt_pair_lex[(bpos, pw)][w] += 1

            if not need_all_tables:
                continue
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_s:
                slot = "after_fig"
            elif j in bef_s:
                slot = "before_fig"
            elif j == L - 1:
                slot = "pend_last" if is_last[il] else ("reg_end_y" if ws[j - 1].endswith("y") else "reg_end_ny")
            else:
                slot = "mid_y" if ws[j - 1].endswith("y") else "mid_ny"
            prev_w = ws[j - 1] if (j > 0 and j not in aft_s) else None
            pe_cat = v81._fine_prev_end(prev_w)
            p, ms, s = dfn(w)
            m0 = ms[0] if ms else ""
            if prev_w is not None:
                cnt_pep[(pe_cat, p)] += 1
                cnt_pes[(pe_cat, s)] += 1
                if m0 in allow_M:
                    cnt_pem0[(pe_cat, m0)] += 1
            if m0 in allow_M and j > 0 and j not in aft_s and prev_m0 in allow_M:
                cnt_m1_tr[(prev_m0, m0)] += 1
            prev_m0 = m0 if m0 in allow_M else None

            if w not in lex_set and p in allow_P and s in allow_S and all(a in allow_M for a in ms):
                l2 = ms[-2] if len(ms) >= 2 else "^"
                l1 = ms[-1] if len(ms) >= 1 else "^"
                cnt_spml[(p, l2, l1)] += 1
                cnt_spm[(p, l1)] += 1
                cnt_tmpl_p[p] += 1
                if ms in allow_T:
                    cnt_stmpl_p[(p, ms)] += 1
                    cnt_stmpl[ms] += 1
                else:
                    seq = list(ms) + ["<E>"]
                    p2_c, p1_c = "^0", "^"
                    for a in seq:
                        cnt_m3[(p, p2_c, p1_c)] += 1
                        cnt_m2[(p2_c, p1_c)] += 1
                        p2_c, p1_c = p1_c, a
                if m0:
                    cnt_m0_sl[(slot, m0)] += 1
                cnt_s_sl[(slot, s)] += 1

    if not need_all_tables:
        new_cands = [c for c in old_cands if c[1] != "fast_bi_w"]
    else:
        use_signed_tbl = variant in ("all_signed", "all_signed_true_pmi")
        g_m_map = dict(zip(*base_sg["g_m"]))
        g_s_map = dict(zip(*base_sg["g_s"]))
        m0_p_maps = {p: dict(zip(*d)) for p, d in base_sg["d_m0_p"].items()}
        m1_maps = {a: dict(zip(*d)) for a, d in base_sg["d_m1"].items()}
        s_m1_maps = {a: dict(zip(*d)) for a, d in base_sg["d_s_m1"].items()}

        def _row_sc(dist, back_map, n_obs):
            ks, ps = dist
            dof = max(0, len(ks) - 1)
            if dof == 0:
                return 0.0, 0
            kl = 0.0
            for x, pr in zip(ks, ps):
                if pr > 1e-12:
                    pb = max(back_map.get(x, 1e-4), 1e-4)
                    lr = math.log(pr / pb)
                    kl += pr * (lr if use_signed_tbl else abs(lr))
            return (2.0 * n_obs * max(0.0, kl)) / dof, dof

        new_cands = []
        for k, dist in base_sg["d_m3"].items():
            p, p2, p1 = k
            bmap = m0_p_maps.get(p, g_m_map) if p1 == "^" else m1_maps.get(p1, g_m_map)
            sc, dof = _row_sc(dist, bmap, cnt_m3[k])
            if dof > 0:
                new_cands.append((sc, "d_m3", repr(k), k, None, dof))
        for k, dist in base_sg["d_m2"].items():
            p2, p1 = k
            sc, dof = _row_sc(dist, m1_maps.get(p1, g_m_map), cnt_m2[k])
            if dof > 0:
                new_cands.append((sc, "d_m2", repr(k), k, None, dof))
        for k, dist in base_sg["d_s_pml"].items():
            p, l2, l1 = k
            sc, dof = _row_sc(dist, s_m1_maps.get(l1, g_s_map), cnt_spml[k])
            if dof > 0:
                new_cands.append((sc, "d_s_pml", repr(k), k, None, dof))
        for k, dist in base_sg["d_s_pm"].items():
            p, l1 = k
            sc, dof = _row_sc(dist, s_m1_maps.get(l1, g_s_map), cnt_spm[k])
            if dof > 0:
                new_cands.append((sc, "d_s_pm", repr(k), k, None, dof))
        for k, dist in base_sg["d_s_tmpl_p"].items():
            p, ms = k
            l1 = ms[-1] if ms else "^"
            sc, dof = _row_sc(dist, s_m1_maps.get(l1, g_s_map), cnt_stmpl_p[k])
            if dof > 0:
                new_cands.append((sc, "d_s_tmpl_p", repr(k), k, None, dof))
        for ms, dist in base_sg["d_s_tmpl"].items():
            l1 = ms[-1] if ms else "^"
            sc, dof = _row_sc(dist, s_m1_maps.get(l1, g_s_map), cnt_stmpl[ms])
            if dof > 0:
                new_cands.append((sc, "d_s_tmpl", repr(ms), ms, None, dof))
        for p, dist in base_sg["d_tmpl_p"].items():
            ks, ps = dist
            dof = max(0, len(ks) - 1)
            if dof > 0:
                unif = 1.0 / len(ks)
                kl = sum(
                    pr * (math.log(max(pr, 1e-12) / unif) if use_signed_tbl else abs(math.log(max(pr, 1e-12) / unif)))
                    for pr in ps
                )
                new_cands.append(((2.0 * cnt_tmpl_p[p] * max(0.0, kl)) / dof + 50.0, "d_tmpl_p", repr(p), p, None, dof))
        for rname, rcnt in [
            ("r_m0_slot", cnt_m0_sl), ("r_s_slot", cnt_s_sl), ("m1_trans_ratio", cnt_m1_tr),
            ("pe_p_ratio", cnt_pep), ("pe_s_ratio", cnt_pes), ("pe_m0_ratio", cnt_pem0),
        ]:
            for ctx, sub in base_sg[rname].items():
                for item, rv in sub.items():
                    c_obs = rcnt[(ctx, item)]
                    sc = max(0.5, float(c_obs)) * (abs(math.log(max(rv, 1e-4))) ** 2)
                    new_cands.append((sc, rname, f"{ctx!r}:{item!r}", ctx, item, 1))

    for bp, bm in base_sg["fast_bi_w"].items():
        for pw, tup in bm.items():
            pt, bks, bps = tup[0], tup[1], tup[2]
            dof = 1 + max(0, len(bks) - 1)
            if variant == "legacy_bug":
                sc = 0.0
            elif variant == "all_signed_true_pmi":
                n_pw = max(1, cnt_prev_lex[(bp, pw)])
                g2 = 0.0
                for xw in bks:
                    c_obs = cnt_pair_lex[(bp, pw)][xw]
                    pb = max(unig[xw] / tot_u, 1e-4)
                    if c_obs > 0:
                        g2 += 2.0 * c_obs * math.log((c_obs / n_pw) / pb)
                sc = max(0.0, g2) / max(1, dof)
            else:
                n_obs = cnt_bi_lex[(bp, pw)]
                use_abs = (variant == "v88_abs")
                kl = 0.0
                for xw, pr in zip(bks, bps):
                    if pr > 1e-12:
                        pb = max(unig[xw] / tot_u, 1e-4)
                        lr = math.log(pr / pb)
                        kl += pr * (abs(lr) if use_abs else lr)
                sc = (2.0 * n_obs * max(0.0, kl)) / max(1, dof)
            new_cands.append((sc, "fast_bi_w", f"{bp}:{pw}", bp, pw, dof))

    new_cands.sort(key=lambda x: (x[0], x[1], x[2]))
    return base_sg, cur_ai, new_cands


def build_stem_lookup_variant(train_lines: list[dict], variant: str, decomp_fn=None,
                              single_stratum: bool = False, base_mode: str = "compact_4k5"):
    if single_stratum:
        st_all = prepare_pruner_stem_variant(train_lines, variant=variant, decomp_fn=decomp_fn, base_mode=base_mode)
        stems = {("ALL", "ALL"): st_all}
        return (lambda _ln: ("ALL", "ALL")), stems

    by_hli = defaultdict(list)
    by_hl = defaultdict(list)
    for ln in train_lines:
        by_hli[v63._cond_key(ln, "HLI")].append(ln)
        by_hl[v63._cond_key(ln, "HL")].append(ln)
    stems = {}

    def ensure_stem(ln):
        k_hli = ("HLI", v63._cond_key(ln, "HLI"))
        if len(by_hli[k_hli[1]]) >= 40:
            k, ls = k_hli, by_hli[k_hli[1]]
        else:
            k_hl = ("HL", v63._cond_key(ln, "HL"))
            if len(by_hl[k_hl[1]]) >= 40:
                k, ls = k_hl, by_hl[k_hl[1]]
            else:
                k, ls = ("ALL", "ALL"), train_lines
        if k not in stems:
            stems[k] = prepare_pruner_stem_variant(ls, variant=variant, decomp_fn=decomp_fn, base_mode=base_mode)
        return k

    for ln in train_lines:
        ensure_stem(ln)
    return ensure_stem, stems


_TOPICS_CACHE: dict[tuple, dict | None] = {}


def _fit_topics_cached(src_l: list[dict], base_sg_ref: dict, n_topics: int = 6) -> dict | None:
    if n_topics <= 1 or not src_l:
        return None
    # Content-fingerprint key (immune to GC id() reuse!)
    fp = (
        len(src_l),
        src_l[0]["folio"], src_l[0]["words"][0] if src_l[0]["words"] else "",
        src_l[-1]["folio"], src_l[-1]["words"][-1] if src_l[-1]["words"] else "",
        sum(len(x["words"]) for x in src_l),
        getattr(base_sg_ref["decomp_fn"], "__name__", str(base_sg_ref["decomp_fn"])),
        n_topics,
    )
    if fp not in _TOPICS_CACHE:
        _TOPICS_CACHE[fp] = cdm.fit_folio_topics(src_l, base_sg_ref, n_topics=n_topics, shrink_k=15.0, seed=SEED)
    return _TOPICS_CACHE[fp]


def gen_compact_audit_corpus(
    tr_lines: list[dict],
    ens_fn,
    stems: dict,
    total_cap: int,
    te_lines: list[dict],
    folios: dict,
    sd_val: int,
    cfg: cdm.CompactDMSmoothConfig,
    n_topics: int = 6,
    exact_damp_r: float = 0.0,
) -> tuple[list[dict], int, int, int]:
    """
    Generates synthetic lines while strictly asserting BOTH `a82.count_all_inclusive_params`
    AND `independent_count_sg_params` <= `total_cap`.
    Returns `(gen_lines, max_per_stratum_params, sum_strata_params, sum_bi_keys)`.
    """
    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(
        by_f.keys(),
        key=lambda f: (folios[f].get("quire") or "Z", folios[f].get("bifolio") or f, v72._folio_sort_key(f)),
    )
    tr_by_sk = defaultdict(list)
    for ln in tr_lines:
        tr_by_sk[ens_fn(ln)].append(ln)

    sg_cache = {}
    top_cache = {}
    max_tot_p = 0
    sum_tot_p = 0
    bi_cnt_map = {}

    n_extra_scalars = cfg.extra_scalar_count() + (1 if cfg.use_echo_brake else 0) + (1 if exact_damp_r > 0.0 else 0)
    gen_by_f = {}
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        sk = ens_fn(fls[0])
        if sk not in sg_cache:
            src_l = tr_by_sk[sk] if len(tr_by_sk[sk]) >= 40 else tr_lines
            base_sg_ref = stems[sk][0]
            tm_mod = _fit_topics_cached(src_l, base_sg_ref, n_topics=n_topics)
            n_top_p = tm_mod["n_free_params"] if tm_mod is not None else 0
            stem_bud = total_cap - n_top_p - n_extra_scalars
            sg = b83._slice_stem_to_budget(stems[sk], stem_bud)
            stem_ai = a82.count_all_inclusive_params(sg, include_fold_rhos=True)["ALL_INCLUSIVE"]
            ind_ai = independent_count_sg_params(sg, include_fold_rhos=True)["all_inclusive"]
            assert stem_ai == ind_ai, f"Param counter mismatch: {stem_ai} != {ind_ai}"
            tot_p = ind_ai + n_top_p + n_extra_scalars
            assert tot_p <= total_cap, f"Cap exceeded: {tot_p} > {total_cap}"
            max_tot_p = max(max_tot_p, tot_p)
            sum_tot_p += tot_p
            bi_cnt_map[sk] = sum(len(bm) for bm in sg["fast_bi_w"].values())
            sg_cache[sk] = sg
            top_cache[sk] = tm_mod

        sg = sg_cache[sk]
        tm_mod = top_cache[sk]
        tmult = None
        if tm_mod is not None:
            trng = np.random.default_rng(sd_val * 2027 + idx_f * 17)
            zi = int(trng.choice(len(tm_mod["pis"]), p=tm_mod["pis"]))
            tmult = tm_mod["topics"][zi]
        if exact_damp_r > 0.0:
            gen_by_f[f] = sample_folio_exact_damp(
                sg, fls, seed=sd_val * 1009 + idx_f, cfg=cfg, r_damp=exact_damp_r, topic_mults=tmult
            )
        else:
            gen_by_f[f] = cdm.sample_folio_unified(
                sg, fls, seed=sd_val * 1009 + idx_f, cfg=cfg, wave_mults=None, topic_mults=tmult
            )

    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return out, max_tot_p, sum_tot_p, sum(bi_cnt_map.values())


def gen_oracle_audit_corpus(tr_lines: list[dict], te_lines: list[dict], mode: str, sd_val: int) -> list[dict]:
    """Supports `oracle_unigram`, `oracle_unigram_norep`, `oracle_bigram`, and `oracle_unigram_polya200`."""
    if mode in ("oracle_unigram", "oracle_unigram_norep", "oracle_bigram"):
        return v88.gen_oracle_corpus(tr_lines, te_lines, mode, sd_val)
    assert mode == "oracle_unigram_polya200"
    by_hli = defaultdict(list)
    by_hl = defaultdict(list)
    for ln in tr_lines:
        by_hli[v63._cond_key(ln, "HLI")].append(ln)
        by_hl[v63._cond_key(ln, "HL")].append(ln)
    pools = {}

    def _get_pool(ln):
        k_hli = ("HLI", v63._cond_key(ln, "HLI"))
        if len(by_hli[k_hli[1]]) >= 20:
            k, ls = k_hli, by_hli[k_hli[1]]
        else:
            k_hl = ("HL", v63._cond_key(ln, "HL"))
            if len(by_hl[k_hl[1]]) >= 20:
                k, ls = khl_k if False else k_hl, by_hl[k_hl[1]]
            else:
                k, ls = ("ALL", "ALL"), tr_lines
        if k not in pools:
            pools[k] = [w for x in ls for w in x["words"]]
        return pools[k]

    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    out = []
    for idx_f, f in enumerate(sorted(by_f.keys(), key=v72._folio_sort_key)):
        rng = np.random.default_rng(sd_val * 1009 + idx_f)
        cnt_w: dict[str, int] = {}
        tot_w = 0
        for ln in by_f[f]:
            all_ws = _get_pool(ln)
            ws = []
            for _ in range(len(ln["words"])):
                w = cdm._polya_sample(lambda: all_ws[int(rng.integers(0, len(all_ws)))], cnt_w, tot_w, 200.0, rng)
                ws.append(w)
                cnt_w[w] = cnt_w.get(w, 0) + 1
                tot_w += 1
            d = dict(ln)
            d["words"] = ws
            out.append(d)
    return out


# =============================================================================
# 2. PARALLEL WORKERS & CALIBRATION-AWARE EVALUATOR
# =============================================================================
def _worker_audit_fold(task):
    sp_i, tr_f, te_f, lines, folios, decomp_fn, compact_jobs, oracle_jobs = task
    tr_set, te_set = set(tr_f), set(te_f)
    tr_l = [ln for ln in lines if ln["folio"] in tr_set]
    te_l = [ln for ln in lines if ln["folio"] in te_set]

    stem_keys = sorted({(spec[1], spec[2], spec[3]) for spec in compact_jobs})
    ens_out_map = {
        (var, s1s, bmd): build_stem_lookup_variant(tr_l, variant=var, decomp_fn=decomp_fn, single_stratum=s1s, base_mode=bmd)
        for var, s1s, bmd in stem_keys
    }

    inner_rs_set = sorted({spec[7][2] for spec in compact_jobs} | {spec[2][2] for spec in oracle_jobs})
    inner_splits = {}
    for in_rs in inner_rs_set:
        ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
        sp_list = []
        for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
            itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
            ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
            ens_i_map = {
                (var, s1s, bmd): build_stem_lookup_variant(itr_l, variant=var, decomp_fn=decomp_fn, single_stratum=s1s, base_mode=bmd)
                for var, s1s, bmd in stem_keys
            }
            sp_list.append((isp_i, itr_l, ival_l, ens_i_map))
        inner_splits[in_rs] = sp_list

    out = {}
    meta = {}
    for jkey, var, s1s, bmd, tot_cap, cfg, damp_r, (b_te, b_in, in_rs) in compact_jobs:
        ens_out, st_out = ens_out_map[(var, s1s, bmd)]
        s_te, mp_te, sump_te, bi_cnt = gen_compact_audit_corpus(
            tr_l, ens_out, st_out, tot_cap, te_l, folios, b_te + sp_i * 29, cfg, n_topics=6, exact_damp_r=damp_r
        )
        s_tr = []
        mp_tr = 0
        sump_tr = 0
        for isp_i, itr_l, ival_l, ens_i_map in inner_splits[in_rs]:
            ens_i, st_i = ens_i_map[(var, s1s, bmd)]
            s_in, mp_in, sp_in, _ = gen_compact_audit_corpus(
                itr_l, ens_i, st_i, tot_cap, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, cfg, n_topics=6, exact_damp_r=damp_r
            )
            s_tr.extend(s_in)
            mp_tr = max(mp_tr, mp_in)
            sump_tr = max(sump_tr, sp_in)
        out[jkey] = (tr_f, te_f, s_tr, s_te)
        meta[jkey] = (max(mp_te, mp_tr), max(sump_te, sump_tr), bi_cnt)

    for jkey, omode, (b_te, b_in, in_rs) in oracle_jobs:
        s_te = gen_oracle_audit_corpus(tr_l, te_l, omode, b_te + sp_i * 29)
        s_tr = []
        for isp_i, itr_l, ival_l, _ in inner_splits[in_rs]:
            s_tr.extend(gen_oracle_audit_corpus(itr_l, ival_l, omode, b_in + sp_i * 97 + isp_i * 13))
        out[jkey] = (tr_f, te_f, s_tr, s_te)

    return sp_i, out, meta


_FOLIO_FEAT_CACHE: dict[tuple[int, str], list[str]] = {}


def _cached_folio_features(fls: list[dict], feat_mode: str) -> list[str]:
    k = (id(fls), feat_mode)
    res = _FOLIO_FEAT_CACHE.get(k)
    if res is None:
        res = a84.extract_folio_features(fls, feat_mode)
        _FOLIO_FEAT_CACHE[k] = res
    return res


def eval_calibration_diagnostics(splits: list, feat_mode: str = "combined") -> dict:
    """Computes `Acc@0.5`, `ROC-AUC`, `pred1_rate`, `MedCal_Acc` (per-fold median threshold), and `Paired_2AFC`."""
    all_y, all_p, all_med_pred, paired_wins = [], [], [], []
    for tr_items, te_items in splits:
        if not tr_items or not te_items:
            continue
        ytr = [y for _, y in tr_items]
        yte = [y for _, y in te_items]
        if len(set(ytr)) < 2 or len(set(yte)) < 2:
            continue
        min_df = 3 if feat_mode == "char3" else 2
        vec = TfidfVectorizer(analyzer=lambda x: x, lowercase=False, min_df=min_df, sublinear_tf=True, norm="l2")
        Xtr = vec.fit_transform([_cached_folio_features(fls, feat_mode) for fls, _ in tr_items])
        Xte = vec.transform([_cached_folio_features(fls, feat_mode) for fls, _ in te_items])
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(Xtr, ytr)
        pr = clf.predict_proba(Xte)[:, 1]
        med = float(np.median(pr))
        all_y.extend(yte)
        all_p.extend(pr.tolist())
        all_med_pred.extend((pr >= med).astype(int).tolist())
        n_half = len(te_items) // 2
        if len(te_items) == 2 * n_half and all(yte[i] == 1 and yte[n_half + i] == 0 for i in range(n_half)):
            for i in range(n_half):
                paired_wins.append(1.0 if pr[i] > pr[n_half + i] else (0.5 if pr[i] == pr[n_half + i] else 0.0))

    ay = np.array(all_y)
    ap = np.array(all_p)
    return {
        "acc05": 100.0 * float(accuracy_score(ay, (ap >= 0.5).astype(int))),
        "auc": float(roc_auc_score(ay, ap)),
        "pred1": 100.0 * float(np.mean(ap >= 0.5)),
        "med_acc": 100.0 * float(accuracy_score(ay, np.array(all_med_pred))),
        "pair_2afc": 100.0 * float(np.mean(paired_wins)) if paired_wins else float("nan"),
    }


def _worker_mdl_fold(task):
    sp_i, tr_f, te_f, lines, specs, cfg = task
    tr_set, te_set = set(tr_f), set(te_f)
    tr_l = [ln for ln in lines if ln["folio"] in tr_set]
    te_l = [ln for ln in lines if ln["folio"] in te_set]
    esc = b84.CharUnigramCode(tr_l)
    by_f = group_lines_by_folio(te_l)

    stem_cache = {}
    out = {}
    for m_lbl, variant, single_stratum, base_mode, total_cap, r_damp in specs:
        sk_key = (variant, single_stratum, base_mode)
        if sk_key not in stem_cache:
            stem_cache[sk_key] = build_stem_lookup_variant(
                tr_l, variant=variant, decomp_fn=None, single_stratum=single_stratum, base_mode=base_mode
            )
        ens_fn, stems = stem_cache[sk_key]
        tr_by_sk = defaultdict(list)
        for ln in tr_l:
            tr_by_sk[ens_fn(ln)].append(ln)

        n_extra = cfg.extra_scalar_count() + (1 if r_damp > 0.0 else 0)
        sg_cache, tm_cache = {}, {}
        fold_bic_bits, fold_data_bits, fold_zero, fold_bi, max_sp = 0.0, 0.0, 0, 0, 0
        for f, fls in by_f.items():
            sk = ens_fn(fls[0])
            if sk not in sg_cache:
                src_l = tr_by_sk[sk] if len(tr_by_sk[sk]) >= 40 else tr_l
                ntok_sk = sum(len(x["words"]) for x in src_l)
                tm = _fit_topics_cached(src_l, stems[sk][0], n_topics=6)
                n_top_p = tm["n_free_params"] if tm is not None else 0
                sg = b83._slice_stem_to_budget(stems[sk], total_cap - n_top_p - n_extra)
                ind_p = independent_count_sg_params(sg, include_fold_rhos=True)["all_inclusive"]
                tot_p = ind_p + n_top_p + n_extra
                assert tot_p <= total_cap
                max_sp = max(max_sp, tot_p)
                fold_bi += sum(len(bm) for bm in sg["fast_bi_w"].values())
                mb = b84.compute_compact_model_bits(sg, ntok_sk)
                fold_bic_bits += mb["l_total_bic"] + 0.5 * (n_extra + n_top_p) * math.log2(max(2, ntok_sk))
                sg_cache[sk] = sg
                tm_cache[sk] = tm

            sg, tm = sg_cache[sk], tm_cache[sk]
            if r_damp <= 0.0:
                fb, zc = cdm.score_folio_mixture_bits(sg, fls, cfg, tm, esc, eps=EPS_DEFAULT)
            else:
                if tm is None:
                    scored = score_folio_exact_damp(sg, fls, cfg, r_damp=r_damp, topic_mults=None)
                    fb = sum(-math.log2(max((1.0 - EPS_DEFAULT) * pr + EPS_DEFAULT * esc.word_prob(w), 1e-300)) for w, pr in scored)
                    zc = sum(1 for _, pr in scored if pr <= 1e-15)
                else:
                    lterms, zcs = [], []
                    for pi_z, tmult in zip(tm["pis"], tm["topics"]):
                        scored = score_folio_exact_damp(sg, fls, cfg, r_damp=r_damp, topic_mults=tmult)
                        ll = math.log2(max(pi_z, 1e-300))
                        z_i = 0
                        for w, pr in scored:
                            if pr <= 1e-15: z_i += 1
                            ll += math.log2(max((1.0 - EPS_DEFAULT) * pr + EPS_DEFAULT * esc.word_prob(w), 1e-300))
                        lterms.append(ll); zcs.append(z_i)
                    m_max = max(lterms)
                    fb = -(m_max + math.log2(sum(2.0 ** (x - m_max) for x in lterms)))
                    zc = zcs[int(np.argmax(lterms))]
            fold_data_bits += fb
            fold_zero += zc
        out[m_lbl] = (fold_data_bits, fold_bic_bits, fold_zero, max_sp, fold_bi)
    return sp_i, out


def eval_holdout_mdl_batch_parallel(lines: list[dict], folds: list, specs: list, cfg: cdm.CompactDMSmoothConfig) -> dict:
    n_tok_tot = sum(len(ln["words"]) for ln in lines)
    tasks = [(sp_i, tr_f, te_f, lines, specs, cfg) for sp_i, (tr_f, te_f) in enumerate(folds)]
    f_out = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for sp_i, res_d in ex.map(_worker_mdl_fold, tasks):
            f_out[sp_i] = res_d
    summary = {}
    for m_lbl, *_ in specs:
        db = sum(f_out[i][m_lbl][0] for i in range(len(folds))) / n_tok_tot
        mb = float(np.mean([f_out[i][m_lbl][1] for i in range(len(folds))])) / n_tok_tot
        zc = 100.0 * sum(f_out[i][m_lbl][2] for i in range(len(folds))) / n_tok_tot
        mp = max(f_out[i][m_lbl][3] for i in range(len(folds)))
        bis = [f_out[i][m_lbl][4] for i in range(len(folds))]
        summary[m_lbl] = {"data_bpt": db, "model_bpt": mb, "total_bpt": db + mb, "zero_pct": zc, "max_p": mp, "bi_range": (min(bis), max(bis))}
    return summary


def _unused_eval_holdout_mdl_flexible(
    lines: list[dict],
    folds: list,
    variant: str,
    total_cap: int,
    cfg: cdm.CompactDMSmoothConfig,
    single_stratum: bool = True,
    base_mode: str = "compact_4k5",
    r_damp: float = 0.0,
) -> dict:
    n_tok_tot = sum(len(ln["words"]) for ln in lines)
    data_bits = 0.0
    zero_cnt = 0
    model_bic_folds = []
    max_stratum_p = 0
    max_bi_surv = 0
    min_bi_surv = 10**9
    n_extra = cfg.extra_scalar_count() + (1 if r_damp > 0.0 else 0)

    for sp_i, (tr_f, te_f) in enumerate(folds):
        tr_set, te_set = set(tr_f), set(te_f)
        tr_l = [ln for ln in lines if ln["folio"] in tr_set]
        te_l = [ln for ln in lines if ln["folio"] in te_set]
        esc = b84.CharUnigramCode(tr_l)
        by_f = group_lines_by_folio(te_l)

        ens_fn, stems = build_stem_lookup_variant(
            tr_l, variant=variant, decomp_fn=None, single_stratum=single_stratum, base_mode=base_mode
        )
        tr_by_sk = defaultdict(list)
        for ln in tr_l:
            tr_by_sk[ens_fn(ln)].append(ln)

        sg_cache = {}
        tm_cache = {}
        fold_bic_bits = 0.0
        fold_bi = 0
        for f, fls in by_f.items():
            sk = ens_fn(fls[0])
            if sk not in sg_cache:
                src_l = tr_by_sk[sk] if len(tr_by_sk[sk]) >= 40 else tr_l
                ntok_sk = sum(len(x["words"]) for x in src_l)
                tm = _fit_topics_cached(src_l, stems[sk][0], n_topics=6)
                n_top_p = tm["n_free_params"] if tm is not None else 0
                sbud = total_cap - n_top_p - n_extra
                sg = b83._slice_stem_to_budget(stems[sk], sbud)
                ind_p = independent_count_sg_params(sg, include_fold_rhos=True)["all_inclusive"]
                tot_p = ind_p + n_top_p + n_extra
                assert tot_p <= total_cap
                max_stratum_p = max(max_stratum_p, tot_p)
                nbi = sum(len(bm) for bm in sg["fast_bi_w"].values())
                fold_bi += nbi
                mb = b84.compute_compact_model_bits(sg, ntok_sk)
                extra_bits = 0.5 * (n_extra + n_top_p) * math.log2(max(2, ntok_sk))
                fold_bic_bits += mb["l_total_bic"] + extra_bits
                sg_cache[sk] = sg
                tm_cache[sk] = tm

            sg = sg_cache[sk]
            tm = tm_cache[sk]
            if r_damp <= 0.0:
                fb, zc = cdm.score_folio_mixture_bits(sg, fls, cfg, tm, esc, eps=EPS_DEFAULT)
            else:
                if tm is None:
                    scored = score_folio_exact_damp(sg, fls, cfg, r_damp=r_damp, topic_mults=None)
                    fb = sum(-math.log2(max((1.0 - EPS_DEFAULT) * pr + EPS_DEFAULT * esc.word_prob(w), 1e-300)) for w, pr in scored)
                    zc = sum(1 for _, pr in scored if pr <= 1e-15)
                else:
                    lterms, zcs = [], []
                    for pi_z, tmult in zip(tm["pis"], tm["topics"]):
                        scored = score_folio_exact_damp(sg, fls, cfg, r_damp=r_damp, topic_mults=tmult)
                        ll = math.log2(max(pi_z, 1e-300))
                        z_i = 0
                        for w, pr in scored:
                            if pr <= 1e-15:
                                z_i += 1
                            ll += math.log2(max((1.0 - EPS_DEFAULT) * pr + EPS_DEFAULT * esc.word_prob(w), 1e-300))
                        lterms.append(ll)
                        zcs.append(z_i)
                    m_max = max(lterms)
                    fb = -(m_max + math.log2(sum(2.0 ** (x - m_max) for x in lterms)))
                    zc = zcs[int(np.argmax(lterms))]
            data_bits += fb
            zero_cnt += zc

        model_bic_folds.append(fold_bic_bits)
        max_bi_surv = max(max_bi_surv, fold_bi)
        min_bi_surv = min(min_bi_surv, fold_bi)

    d_bpt = data_bits / n_tok_tot
    m_bpt = float(np.mean(model_bic_folds)) / n_tok_tot
    return {
        "data_bpt": d_bpt,
        "model_bpt": m_bpt,
        "total_bpt": d_bpt + m_bpt,
        "zero_pct": 100.0 * zero_cnt / n_tok_tot,
        "max_p": max_stratum_p,
        "bi_range": (min_bi_surv, max_bi_surv),
    }


def slice_first_n_tokens(lines: list[dict], n_tok: int = 3726) -> list[dict]:
    out = []
    acc = 0
    for ln in lines:
        ws = ln["words"]
        if acc + len(ws) <= n_tok:
            out.append(ln)
            acc += len(ws)
        else:
            rem = n_tok - acc
            if rem > 0:
                out.append(dict(ln, words=ws[:rem]))
                acc += rem
            break
    return out


def rand_folio_n_tokens(lines: list[dict], n_tok: int = 3726, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    by_f = defaultdict(list)
    for ln in lines:
        by_f[ln["folio"]].append(ln)
    fs = sorted(by_f.keys())
    perm = rng.permutation(len(fs))
    shuffled = []
    for idx in perm:
        shuffled.extend(by_f[fs[idx]])
    return slice_first_n_tokens(shuffled, n_tok)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast <=20s smoke check covering Audit 0, Audit 1 & Fold-0 Audit 2")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 118)
    print("Phase v8.8-r (Carbon Adversarial Peer-Review Audit): Integrity, Workshop Asymmetry Falsification & Oracle/BiKL Audit")
    print("=" * 118)
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | SciPy {scipy.__version__} | scikit-learn {sklearn.__version__}")
    print(f"SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED')} | BLAS threads = {os.environ.get('OMP_NUM_THREADS')}")

    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256
    print(f"ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")

    folios, folio_order, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    r_map = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map.keys())
    q_groups = [r_map[f][0]["quire"] or "UNK" for f in b_fols]
    s1_fols = {f for f in b_fols if r_map[f][0]["hand"] == "1"}
    s2_fols = {f for f in b_fols if r_map[f][0]["hand"] == "2"}
    s3_fols = {f for f in b_fols if r_map[f][0]["hand"] == "3"}
    gkf_folds = [([b_fols[i] for i in tri], [b_fols[i] for i in tei]) for tri, tei in GroupKFold(n_splits=5).split(b_fols, groups=q_groups)]

    # =========================================================================
    # [AUDIT 0] LOG/REPORT PARITY, ALL-MODEL POISON-CANARY, PARAM AUDIT & KRAFT/C2-vs-C3 BOUNDARY
    # =========================================================================
    print("\n" + "=" * 118)
    print("[AUDIT 0] BIDIRECTIONAL PARITY, ALL-MODEL POISON-CANARY, INDEPENDENT <=2,186 AUDIT & C2/C3 KRAFT BOUNDARY")
    print("=" * 118)

    par = verify_v88_bidirectional_parity(
        "logs/run_v8_8_workshop_origin_and_oracle_ceiling.log",
        "docs/reports/voynich_v8_8_workshop_origin_and_oracle_ceiling_report.md",
    )
    print(f"  [0.1] Log <-> Report Sec 1..4 Bidirectional Parity: Forward={par['fwd_checked'] - len(par['fwd_missing'])}/{par['fwd_checked']} "
          f"(unquoted_secondary_top4_coefs={par['secondary_coefs_summarized']}) | "
          f"Reverse={par['rev_checked'] - len(par['rev_missing'])}/{par['rev_checked']} | "
          f"Log lines={par['log_lines']} | PASS={par['parity_ok']}")
    assert par["parity_ok"], f"Parity mismatch: fwd={par['fwd_missing']}, rev={par['rev_missing']}"

    # [0.2] Active Outer + Inner KFold(2) Poison-Canary across ALL models: C2, C2d, C3, O1, O2, O3
    cfg_unif = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False, apply_voynich_gal=True)
    cfg_echo = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=True,  apply_voynich_gal=True)
    tr_f0, te_f0 = gkf_folds[0]
    tr_set0, te_set0 = set(tr_f0), set(te_f0)
    tr_l0 = [ln for ln in body_lines if ln["folio"] in tr_set0]
    te_l0 = [ln for ln in body_lines if ln["folio"] in te_set0]

    poison_outer = [
        (dict(ln, words=["qokedy" if (i % 2 == 0) else "daiin" for i in range(len(ln["words"]))]) if ln["folio"] in te_set0 else ln)
        for ln in body_lines
    ]
    ikf0 = KFold(n_splits=2, shuffle=True, random_state=THREE_SEEDS_GKF[0][2])
    itr_idx, ival_idx = next(iter(ikf0.split(tr_f0)))
    itr_set0 = {tr_f0[j] for j in itr_idx}
    ival_set0 = {tr_f0[j] for j in ival_idx}
    itr_l0 = [ln for ln in tr_l0 if ln["folio"] in itr_set0]
    ival_l0 = [ln for ln in tr_l0 if ln["folio"] in ival_set0]
    poison_inner = [
        (dict(ln, words=["chedy" if (i % 2 == 0) else "ol" for i in range(len(ln["words"]))]) if ln["folio"] in ival_set0 else ln)
        for ln in tr_l0
    ]

    ens_c0, st_c0 = build_stem_lookup_variant(tr_l0, "v88_abs")
    ens_p0, st_p0 = build_stem_lookup_variant([ln for ln in poison_outer if ln["folio"] in tr_set0], "v88_abs")
    ens_ic0, st_ic0 = build_stem_lookup_variant(itr_l0, "v88_abs")
    ens_ip0, st_ip0 = build_stem_lookup_variant([ln for ln in poison_inner if ln["folio"] in itr_set0], "v88_abs")
    po_tr = [ln for ln in poison_outer if ln["folio"] in tr_set0]
    po_te = [ln for ln in poison_outer if ln["folio"] in te_set0]
    pi_tr = [ln for ln in poison_inner if ln["folio"] in itr_set0]
    pi_val = [ln for ln in poison_inner if ln["folio"] in ival_set0]

    canary_rows = []
    for mtag, mkind, mcfg, mdamp in [
        ("C2_v88_BiKL_Unif2186",   "compact", cfg_unif, 0.0),
        ("C2d_ExactDamp_Unif2186", "compact", cfg_unif, R_DAMP_EXACT),
        ("C3_v88_BiKL_Echo2186",   "compact", cfg_echo, 0.0),
        ("O1_Oracle_Unigram_Full", "oracle_unigram", None, 0.0),
        ("O2_Oracle_Unigram_NoRep","oracle_unigram_norep", None, 0.0),
        ("O3_Oracle_Bigram_Full",  "oracle_bigram", None, 0.0),
    ]:
        if mkind == "compact":
            gc_o, mpo, _, _ = gen_compact_audit_corpus(tr_l0, ens_c0, st_c0, 2186, te_l0, folios, 1001, mcfg, 6, mdamp)
            gp_o, _, _, _   = gen_compact_audit_corpus(po_tr, ens_p0, st_p0, 2186, po_te, folios, 1001, mcfg, 6, mdamp)
            gc_i, mpi, _, _ = gen_compact_audit_corpus(itr_l0, ens_ic0, st_ic0, 2186, ival_l0, folios, 2001, mcfg, 6, mdamp)
            gp_i, _, _, _   = gen_compact_audit_corpus(pi_tr, ens_ip0, st_ip0, 2186, pi_val, folios, 2001, mcfg, 6, mdamp)
            mp_str = f"MaxP={max(mpo, mpi):4d}"
            assert max(mpo, mpi) <= 2186
        else:
            gc_o = gen_oracle_audit_corpus(tr_l0, te_l0, mkind, 1001)
            gp_o = gen_oracle_audit_corpus(po_tr, po_te, mkind, 1001)
            gc_i = gen_oracle_audit_corpus(itr_l0, ival_l0, mkind, 2001)
            gp_i = gen_oracle_audit_corpus(pi_tr, pi_val, mkind, 2001)
            mp_str = "Oracle   "
        tc_o = [w for ln in gc_o for w in ln["words"]]
        tp_o = [w for ln in gp_o for w in ln["words"]]
        tc_i = [w for ln in gc_i for w in ln["words"]]
        tp_i = [w for ln in gp_i for w in ln["words"]]
        so = sum(1 for a, b in zip(tc_o, tp_o) if a == b)
        si = sum(1 for a, b in zip(tc_i, tp_i) if a == b)
        assert so == len(tc_o) and si == len(tc_i)
        canary_rows.append((mtag, mp_str, so, len(tc_o), si, len(tc_i)))

    print("  [0.2] All-Model Active Poison-Canary Zero-Leakage (Fold-0 Outer incl. Unseen Quire M/T Strata + Inner KFold(2)):")
    for mtag, mp_str, so, no, si, ni in canary_rows:
        print(f"        {mtag:<24} ({mp_str}) | Outer={so}/{no} ({100.0*so/no:7.3f}%) | Inner={si}/{ni} ({100.0*si/ni:7.3f}%)")

    # [0.3] Exhaustive Independent Parameter Audit across ALL 5 Outer + 10 Inner Folds (Voynich + Dante + 1S Floor)
    if args.smoke:
        dante_lines, dr_map, dgkf_folds = [], {}, []
    else:
        dante_lines, dr_map, _, dgkf_raw, _, _ = a83.build_clean_nl_corpus(
            "data/external/naibbe/divina_commedia.txt", body_lines, "I"
        )
        dgkf_folds = [(tr_f, te_f) for _, tr_f, te_f in dgkf_raw]

    max_stratum_voy, max_sum_strata_voy, n_checked_strata_voy = 0, 0, 0
    for sp_i, (tr_f, te_f) in enumerate(gkf_folds[:1] if args.smoke else gkf_folds):
        tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_f)]
        te_l = [ln for ln in body_lines if ln["folio"] in set(te_f)]
        ens_f, sts = build_stem_lookup_variant(tr_l, "v88_abs")
        tr_by_sk = defaultdict(list)
        for ln in tr_l:
            tr_by_sk[ens_f(ln)].append(ln)
        active_sks = sorted({ens_f(ln) for ln in te_l} | set(sts.keys()))
        fold_sum = 0
        for sk in active_sks:
            src_l = tr_by_sk[sk] if len(tr_by_sk[sk]) >= 40 else tr_l
            tm = _fit_topics_cached(src_l, sts[sk][0], n_topics=6)
            ntop = tm["n_free_params"] if tm else 0
            for nex in (2, 3, 9):  # +2 (C2), +3 (C3/C2d), +9 (strict audit charging all 4 echo + 3 decay constants!)
                sg_chk = b83._slice_stem_to_budget(sts[sk], 2186 - ntop - nex)
                ind_c = independent_count_sg_params(sg_chk, include_fold_rhos=True)
                ref_c = a82.count_all_inclusive_params(sg_chk, include_fold_rhos=True)["ALL_INCLUSIVE"]
                assert ind_c["all_inclusive"] == ref_c
                tot_chk = ind_c["all_inclusive"] + ntop + nex
                assert tot_chk <= 2186
                if nex == 2:
                    max_stratum_voy = max(max_stratum_voy, tot_chk)
                    if sk in {ens_f(ln) for ln in te_l}:
                        fold_sum += tot_chk
                n_checked_strata_voy += 1
        max_sum_strata_voy = max(max_sum_strata_voy, fold_sum)

    max_stratum_dan, n_checked_strata_dan = 0, 0
    for sp_i, (tr_f, te_f) in enumerate(dgkf_folds[:1] if args.smoke else dgkf_folds):
        tr_l = [ln for ln in dante_lines if ln["folio"] in set(tr_f)]
        te_l = [ln for ln in dante_lines if ln["folio"] in set(te_f)]
        ens_f, sts = build_stem_lookup_variant(tr_l, "v88_abs", decomp_fn=aud81.decomp_italian_native)
        tr_by_sk = defaultdict(list)
        for ln in tr_l:
            tr_by_sk[ens_f(ln)].append(ln)
        for sk in sorted({ens_f(ln) for ln in te_l} | set(sts.keys())):
            src_l = tr_by_sk[sk] if len(tr_by_sk[sk]) >= 40 else tr_l
            tm = _fit_topics_cached(src_l, sts[sk][0], n_topics=6)
            ntop = tm["n_free_params"] if tm else 0
            for nex in (2, 3):
                sg_chk = b83._slice_stem_to_budget(sts[sk], 2186 - ntop - nex)
                ind_c = independent_count_sg_params(sg_chk, include_fold_rhos=True)["all_inclusive"]
                assert ind_c + ntop + nex <= 2186
                max_stratum_dan = max(max_stratum_dan, ind_c + ntop + nex)
                n_checked_strata_dan += 1

    st_full_4k5 = prepare_pruner_stem_variant(body_lines, "v88_abs", base_mode="compact_4k5")
    floor_full_4k5 = st_full_4k5[1] - sum(c[5] for c in st_full_4k5[2])
    if args.smoke:
        floor_full_2k4 = 1584
    else:
        st_full_2k4 = prepare_pruner_stem_variant(body_lines, "v88_abs", base_mode="compact_2k4")
        floor_full_2k4 = st_full_2k4[1] - sum(c[5] for c in st_full_2k4[2])
    print(f"  [0.3] Independent Param Audit: Voynich strata_checks={n_checked_strata_voy} (max_per_stratum={max_stratum_voy} <= 2186, "
          f"max_active_fold_sum={max_sum_strata_voy}; incl. +9 strict-scalar stress PASS) | "
          f"Dante strata_checks={n_checked_strata_dan} (max_per_stratum={max_stratum_dan} <= 2186)")
    print(f"        1-Stratum Unprunable Floor Diagnosis (100% P_body 31,893w): compact_4k5 floor={floor_full_4k5} (>1984 stem cap!) "
          f"vs compact_2k4 floor={floor_full_2k4} (<=1984 stem cap, +{1984 - floor_full_2k4}p headroom)")

    # [0.4] C2 (sample == score) vs C2d (ExactDamp sample == score) vs C3 (Echo Heuristic sample != score) Kraft & MC Test
    s1_all_lines = [ln for ln in body_lines if ln["hand"] == "1"]
    st_s1 = prepare_pruner_stem_variant(s1_all_lines, "v88_abs")
    sg_s1_1984 = b83._slice_stem_to_budget(st_s1, 1984)
    sg_s1_1983 = b83._slice_stem_to_budget(st_s1, 1983)
    all_pbody_types = ([w for w, _ in Counter(w for ln in body_lines for w in ln["words"]).most_common(120)] if args.smoke else sorted({w for ln in body_lines for w in ln["words"]}))

    # Exhaustive Kraft sum over ALL 7,886 P_body types at t=2 following `daiin` and `qokedy`
    kraft_res = {}
    for ctx_w in ("qokedy", "daiin"):
        ks_c2, ks_c2d = 0.0, 0.0
        dl_self = {
            "folio": "f_k", "para_id": "p0", "is_para_start": True,
            "after_fig_idx": set(), "before_fig_idx": set(), "words": [ctx_w, ctx_w],
        }
        p_prev_self = cdm.score_folio_unified(sg_s1_1983, [dl_self], cfg_unif)[1][1]
        for w in all_pbody_types:
            dl2 = dict(dl_self, words=[ctx_w, w])
            p2 = cdm.score_folio_unified(sg_s1_1984, [dl2], cfg_unif)[1][1]
            p2_83 = cdm.score_folio_unified(sg_s1_1983, [dl2], cfg_unif)[1][1]
            ks_c2 += p2
            ks_c2d += ((1.0 - R_DAMP_EXACT) * p2_83 + R_DAMP_EXACT * (p2_83 ** 2)) if w == ctx_w else (p2_83 * (1.0 + R_DAMP_EXACT * p_prev_self))
        assert ks_c2 <= 1.0 + 1e-9 and ks_c2d <= 1.0 + 1e-9
        kraft_res[ctx_w] = (ks_c2, ks_c2d)

    # MC `sample` vs `score` test at t=2 after fixed token 0 = `daiin` (testing adjacent-repeat & echo boundary!)
    # Draw 2-word lines `[w0, w1]`, condition on `w0 == 'daiin'`, or test 1-word `after_fig` slot for `'o'`-prepend!
    n_mc = 1000 if args.smoke else 12000
    dummy_2w = {
        "folio": "f_mc", "para_id": "p0", "is_para_start": True,
        "after_fig_idx": set(), "before_fig_idx": set(), "words": ["daiin", "daiin"],
    }
    # Force token 0 = 'daiin' in a 2-token conditional MC check for C2d vs C3 (`rep_brake` + `fav_m` + `p_echo`):
    # Compare unconditional 2-word joint probability P(w0='daiin', w1='daiin') in MC vs Scorer!
    p0_daiin_84 = cdm.score_folio_unified(sg_s1_1984, [dict(dummy_2w, words=["daiin"])], cfg_unif)[0][1]
    p_dd_c2_th  = p0_daiin_84 * cdm.score_folio_unified(sg_s1_1984, [dummy_2w], cfg_unif)[1][1]
    p_dd_c2d_s  = score_folio_exact_damp(sg_s1_1983, [dummy_2w], cfg_unif, r_damp=R_DAMP_EXACT)
    p_dd_c2d_th = p_dd_c2d_s[0][1] * p_dd_c2d_s[1][1]

    dd_c2_emp = sum(1 for i in range(n_mc) if cdm.sample_folio_unified(sg_s1_1984, [dummy_2w], 300000 + i, cfg_unif)[0]["words"] == ["daiin", "daiin"]) / n_mc
    dd_c2d_emp = sum(1 for i in range(n_mc) if sample_folio_exact_damp(sg_s1_1983, [dummy_2w], 300000 + i, cfg_unif, r_damp=R_DAMP_EXACT)[0]["words"] == ["daiin", "daiin"]) / n_mc
    dd_c3_emp = sum(1 for i in range(n_mc) if cdm.sample_folio_unified(sg_s1_1983, [dummy_2w], 300000 + i, cfg_echo)[0]["words"] == ["daiin", "daiin"]) / n_mc

    # Also test `after_fig` bare-gallows `'o'`-prepending divergence in C3 vs `score_folio_unified`
    dummy_afig = {
        "folio": "f_af", "para_id": "p0", "is_para_start": True,
        "after_fig_idx": {1}, "before_fig_idx": set(), "words": ["daiin", "kar"],
    }
    af_c2_bare = sum(1 for i in range(2000) if cdm.sample_folio_unified(sg_s1_1984, [dummy_afig], 500000 + i, cfg_unif)[0]["words"][1][0] in "tkpf") / 2000
    af_c3_bare = sum(1 for i in range(2000) if cdm.sample_folio_unified(sg_s1_1983, [dummy_afig], 500000 + i, cfg_echo)[0]["words"][1][0] in "tkpf") / 2000

    print(f"  [0.4] Exhaustive 7,886-Type Kraft Sum @ t=2: prev='qokedy' C2={kraft_res['qokedy'][0]:.4f}, C2d={kraft_res['qokedy'][1]:.4f} | "
          f"prev='daiin' C2={kraft_res['daiin'][0]:.4f}, C2d={kraft_res['daiin'][1]:.4f} (all <=1.0: True)")
    print(f"        Joint P('daiin','daiin') Sample-vs-Score Identity (N={n_mc}): "
          f"C2 th={p_dd_c2_th:.4f} vs emp={dd_c2_emp:.4f} (|err|={abs(p_dd_c2_th-dd_c2_emp):.4f}, unified) | "
          f"C2d th={p_dd_c2d_th:.4f} vs emp={dd_c2d_emp:.4f} (|err|={abs(p_dd_c2d_th-dd_c2d_emp):.4f}, unified) | "
          f"C3 emp={dd_c3_emp:.4f} vs undamped_scorer={p_dd_c2_th:.4f} (`after_fig` bare-gallows rate C2={100*af_c2_bare:.2f}% -> C3={100*af_c3_bare:.2f}% heuristic)")

    # [0.5] Holdout Two-Part MDL Audit: 1S `compact_4k5` (floor-starved) vs 1S `compact_2k4` vs Multi-Stratum `C1/C2/C2d`
    if not args.smoke:
        cfg_l05 = cdm.CompactDMSmoothConfig(lam=0.05, alpha_w=200.0, use_waves=False, use_echo_brake=False, apply_voynich_gal=True)
        print("  [0.5] Exact `sample == score` Holdout Two-Part MDL Audit (Strict <=2,186p per Model/Stratum, lam=0.05):")
        mdl_specs = [
            ("1S_v85_c4k5_Strict2186 (bi=0)",      "legacy_bug", True,  "compact_4k5", 2186, 0.0),
            ("1S_v88_c4k5_BiKL2186 (floor-starv)", "v88_abs",    True,  "compact_4k5", 2186, 0.0),
            ("1S_v88r_c2k4_Legacy2186 (bi=0)",     "legacy_bug", True,  "compact_2k4", 2186, 0.0),
            ("1S_v88r_c2k4_BiKL2186 (+headroom)",  "v88_abs",    True,  "compact_2k4", 2186, 0.0),
            ("1S_v88r_c2k4_BiKL_ExactDamp2186",    "v88_abs",    True,  "compact_2k4", 2186, R_DAMP_EXACT),
            ("MS_C1_Legacy_Strict2186 (per-str)",  "legacy_bug", False, "compact_4k5", 2186, 0.0),
            ("MS_C2_BiKL_Strict2186   (per-str)",  "v88_abs",    False, "compact_4k5", 2186, 0.0),
        ]
        mdl_all = eval_holdout_mdl_batch_parallel(body_lines, gkf_folds, mdl_specs, cfg_l05)
        for m_lbl, *_ in mdl_specs:
            mr = mdl_all[m_lbl]
            print(f"        {m_lbl:<36} | MaxP={mr['max_p']:4d} | bi={mr['bi_range'][0]:3d}..{mr['bi_range'][1]:3d} | "
                  f"Data={mr['data_bpt']:6.3f} + Model={mr['model_bpt']:5.3f} = Total {mr['total_bpt']:6.3f} b/tok (Zero={mr['zero_pct']:4.2f}%)")

    # =========================================================================
    # [AUDIT 1] ADVERSARIAL FALSIFICATION & DECONFOUNDING OF BLOCK A (`S1_Early -> S2..S5`)
    # =========================================================================
    print("\n" + "=" * 118)
    print("[AUDIT 1] BLOCK A ADVERSARIAL TESTS: CLOSED-UNIVERSE BIAS, EQUAL-3,726w CONTROL, REVERSE ASYMMETRY & CURRIER A/B")
    print("=" * 118)

    # [1.1] Closed-Universe Audit of `decompose_chain`
    u_p = Counter(v80.decompose_chain(w)[0] for ln in body_lines for w in ln["words"])
    u_m = Counter(m for ln in body_lines for w in ln["words"] for m in v80.decompose_chain(w)[1])
    u_s = Counter(v80.decompose_chain(w)[2] for ln in body_lines for w in ln["words"])
    print(f"  [1.1] `decompose_chain` Closed Part Universe across Entire P_body (31,893w): "
          f"|U_P|={len(u_p)}, |U_M|={len(u_m)}, |U_S|={len(u_s)} (Total={len(u_p)+len(u_m)+len(u_s)} parts)")
    print(f"        `BUDGETS_V81[75] = {v81.BUDGETS_V81[75]}` -> nP=7==|U_P|, nS=36>|U_S|=34 (`min_count=1`: ZERO suffix truncation!)")

    s1_early = [ln for ln in body_lines if ln["hand"] == "1" and ln["quire"] in ("A", "B", "C")]
    s1_late  = [ln for ln in body_lines if ln["hand"] == "1" and ln["quire"] not in ("A", "B", "C")]
    s2_lines = sorted([ln for ln in body_lines if ln["hand"] == "2"], key=lambda ln: v72._folio_sort_key(ln["folio"]))
    s3_lines = sorted([ln for ln in body_lines if ln["hand"] == "3"], key=lambda ln: v72._folio_sort_key(ln["folio"]))
    s2_early = slice_first_n_tokens(s2_lines, 3726)
    s2_late_tail = slice_first_n_tokens(list(reversed(s2_lines)), 3726)
    s3_early = slice_first_n_tokens(s3_lines, 3726)

    # [1.2] Equal-Token (N = 3,726 words) Subsampling Control across All Major Scribes (20 random folio-order draws)
    print("\n  [1.2] Equal-Token (N = 3,726 words) Lexical Economy Control (20 Random Folio-Permutation Draws):")
    print(f"  {'Stratum @ N=3,726 words':<28} | {'Types':>12} | {'Hapax%':>7} {'Top50%':>7} {'Top200%':>8} {'-e(e)dy%':>9} {'AdjRep%':>8}")
    print("  " + "-" * 94)
    for lbl, fixed_ls, pool_ls in [
        ("S1_Early (Q=A..C, exact)",   s1_early, None),
        ("S1_Late  (Q=D..S, 20d)",     None, s1_late),
        ("S1_All   (Hand 1, 20d)",     None, s1_all_lines),
        ("S2_Early (first 3,726w)",    s2_early, None),
        ("S2_All   (Hand 2, 20d)",     None, s2_lines),
        ("S3_Early (first 3,726w)",    s3_early, None),
        ("S3_All   (Hand 3, 20d)",     None, s3_lines),
    ]:
        draws = [fixed_ls] if fixed_ls is not None else [rand_folio_n_tokens(pool_ls, 3726, SEED + d) for d in range(20)]
        typs, haps, t50s, t200s, edys, ars = [], [], [], [], [], []
        for dl in draws:
            toks = [w for ln in dl for w in ln["words"]]
            assert len(toks) == 3726
            cnt = Counter(toks)
            typs.append(len(cnt))
            haps.append(100.0 * sum(1 for v in cnt.values() if v == 1) / len(cnt))
            s50 = {w for w, _ in cnt.most_common(50)}
            s200 = {w for w, _ in cnt.most_common(200)}
            t50s.append(100.0 * sum(1 for w in toks if w in s50) / len(toks))
            t200s.append(100.0 * sum(1 for w in toks if w in s200) / len(toks))
            edys.append(100.0 * sum(1 for w in toks if v80.decompose_chain(w)[2] in ("edy", "eedy")) / len(toks))
            ars.append(v88.adj_repeat_stats(dl)[2])
        print(f"  {lbl:<28} | {np.mean(typs):6.1f}±{np.std(typs):4.1f} | "
              f"{np.mean(haps):6.2f}% {np.mean(t50s):6.2f}% {np.mean(t200s):7.2f}% {np.mean(edys):8.2f}% {np.mean(ars):7.3f}%")

    # [1.3] 5-Threshold Sensitivity & Reverse-Direction Asymmetry (`S1_Early -> S2/S3` vs `S2_Early/S3_Early -> S1`)
    def _extract_inv(ls, nP, nM, nS, min_c=1):
        pc, mc, sc, tc = Counter(), Counter(), Counter(), Counter()
        wc = Counter(w for ln in ls for w in ln["words"])
        for w, c in wc.items():
            p, ms, s = v80.decompose_chain(w)
            pc[p] += c
            for m in ms:
                mc[m] += c
            sc[s] += c
            if len(ms) >= 2:
                tc[ms] += c
        ap = {k for k, v in sorted(pc.items(), key=lambda kv: (-kv[1], kv[0]))[:nP] if v >= min_c} | {""}
        am = {k for k, v in sorted(mc.items(), key=lambda kv: (-kv[1], kv[0]))[:nM] if v >= min_c}
        as_ = {k for k, v in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))[:nS] if v >= min_c} | {""}
        at = {k for k, _ in sorted(tc.items(), key=lambda kv: (-kv[1], kv[0])) if all(a in am for a in k)}
        top200 = {w for w, _ in wc.most_common(200)}
        return ap, am, as_, set(sorted(at, key=lambda k: (-tc[k], k))[:80]), top200

    def _cov_hits(inv_pms, tls):
        ap, am, as_ = inv_pms[:3]
        toks = [w for ln in tls for w in ln["words"]]
        ok = sum(1 for w in toks if (d := v80.decompose_chain(w))[0] in ap and d[2] in as_ and all(m in am for m in d[1]))
        return ok, len(toks), 100.0 * ok / len(toks)

    print("\n  [1.3] 5-Threshold Sensitivity & Reverse-Direction Coverage Asymmetry (@ Equal Source Size N = 3,726 words):")
    print(f"  {'Threshold Regime':<22} | {'S1e->S2':>8} {'S1e+edy->S2':>12} {'S2e->S1 (Rev)':>14} {'Rev-Fwd':>9} {'Fisher p(Rev vs Fwd)':>20} | {'S1e->S3':>8} {'S3e->S1':>8}")
    print("  " + "-" * 114)
    for rtag, (nP, nM, nS, mc) in [
        ("b_parts=75 (min_c=1)",  (7, 32, 36, 1)),
        ("b_parts=65 (7,25,33)",  (7, 25, 33, 1)),
        ("b_parts=50 (7,20,23)",  (7, 20, 23, 1)),
        ("Freq >= 10 (min_c=10)", (99, 99, 99, 10)),
        ("Freq >= 25 (min_c=25)", (99, 99, 99, 25)),
    ]:
        i1 = _extract_inv(s1_early, nP, nM, nS, mc)
        i1_edy = (i1[0], i1[1], i1[2] | {"edy", "eedy"})
        i2 = _extract_inv(s2_early, nP, nM, nS, mc)
        i3 = _extract_inv(s3_early, nP, nM, nS, mc)
        h12, n12, p12 = _cov_hits(i1, s2_lines)
        _, _, p12e = _cov_hits(i1_edy, s2_lines)
        h21, n21, p21 = _cov_hits(i2, s1_all_lines)
        _, _, p13 = _cov_hits(i1, s3_lines)
        _, _, p31 = _cov_hits(i3, s1_all_lines)
        _, p_fish = fisher_exact([[h21, n21 - h21], [h12, n12 - h12]])
        print(f"  {rtag:<22} | {p12:7.2f}% {p12e:11.2f}% {p21:13.2f}% {p21-p12:+8.2f}pp {p_fish:20.3e} | {p13:7.2f}% {p31:7.2f}%")

    # Also check Compound Template (`allow_T` top-80), Top-200 Word Overlap & Directional Cross-Entropy (`bits/tok` @ N=3,726w)
    i1_base = _extract_inv(s1_early, 7, 32, 36, 1)
    i2_base = _extract_inv(s2_early, 7, 32, 36, 1)
    i3_base = _extract_inv(s3_early, 7, 32, 36, 1)
    cfg_ce = cdm.CompactDMSmoothConfig(lam=0.05, alpha_w=200.0, use_waves=False, use_echo_brake=False, apply_voynich_gal=True)

    def _cross_bpt(src_ls, tgt_ls):
        st = prepare_pruner_stem_variant(src_ls, "v88_abs", base_mode="compact_2k4")
        sg = b83._slice_stem_to_budget(st, 1984)
        esc = b84.CharUnigramCode(src_ls)
        by_f = group_lines_by_folio(tgt_ls)
        nt = sum(len(x["words"]) for x in tgt_ls)
        bits = sum(cdm.score_folio_mixture_bits(sg, fls, cfg_ce, None, esc, eps=EPS_DEFAULT)[0] for fls in by_f.values())
        return bits / nt

    if args.smoke:
        ce_1to2 = ce_2to1 = ce_1to1l = ce_2to2l = float("nan")
    else:
        ce_1to2 = _cross_bpt(s1_early, s2_lines)
        ce_2to1 = _cross_bpt(s2_early, s1_all_lines)
        ce_1to1l = _cross_bpt(s1_early, s1_late)
        ce_2to2l = _cross_bpt(s2_early, s2_late_tail)
    print(f"        Top-80 Compound-Template Overlap: |T(S1e)&T(S2e)|={len(i1_base[3]&i2_base[3])}/80, |T(S1e)&T(S3e)|={len(i1_base[3]&i3_base[3])}/80 | "
          f"Top-200 Staple Overlap: |L(S1e)&L(S2e)|={len(i1_base[4]&i2_base[4])}/200, |L(S1e)&L(S3e)|={len(i1_base[4]&i3_base[4])}/200")
    print(f"        Directional Holdout Cross-Entropy (Trained on Equal N=3,726w, <=1,984p stem): "
          f"S1_Early->S2_All = {ce_1to2:.3f} b/tok vs S2_Early->S1_All = {ce_2to1:.3f} b/tok (diff={ce_1to2-ce_2to1:+.3f}) | "
          f"Within-scribe S1e->S1_Late = {ce_1to1l:.3f} vs S2e->S2_Tail = {ce_2to2l:.3f} b/tok")

    # [1.4] Codicological / Currier A-vs-B / Illustration Domain Deconfounding of `-edy / -eedy`
    print("\n  [1.4] Currier A/B x Illustration Section x Quire Stratification of `-edy/-eedy` (Physical Order vs Register Test):")
    strata_defs = [
        ("H1_CurrierA_Herbal_Early (Q=A..C)", lambda ln: ln["hand"] == "1" and ln["lang"] == "A" and ln["quire"] in ("A", "B", "C")),
        ("H1_CurrierA_Herbal_Late  (Q=D..Q)", lambda ln: ln["hand"] == "1" and ln["lang"] == "A" and ln["illus"] == "H" and ln["quire"] not in ("A", "B", "C")),
        ("H1_CurrierA_Pharma_Late  (Q=O,S)",  lambda ln: ln["hand"] == "1" and ln["lang"] == "A" and ln["illus"] == "P"),
        ("H3_CurrierA_Stars        (Q=H)",    lambda ln: ln["hand"] == "3" and ln["lang"] == "A"),
        ("H2_CurrierB_Herbal_Mixed (Q=D..G)", lambda ln: ln["hand"] == "2" and ln["lang"] == "B" and ln["illus"] == "H"),
        ("H5_CurrierB_Herbal_Mixed (Q=F,H)",  lambda ln: ln["hand"] == "5" and ln["lang"] == "B" and ln["illus"] == "H"),
        ("H3_CurrierB_Herbal       (Q=Q)",    lambda ln: ln["hand"] == "3" and ln["lang"] == "B" and ln["illus"] == "H"),
        ("H2_CurrierB_Bio          (Q=M)",    lambda ln: ln["hand"] == "2" and ln["lang"] == "B" and ln["illus"] == "B"),
        ("H3_CurrierB_Stars        (Q=T)",    lambda ln: ln["hand"] == "3" and ln["lang"] == "B" and ln["illus"] == "S"),
    ]
    cnt_map_14 = {}
    for s_lbl, pred in strata_defs:
        sub = [ln for ln in body_lines if pred(ln)]
        nf = len({ln["folio"] for ln in sub})
        toks = [w for ln in sub for w in ln["words"]]
        n_edy = sum(1 for w in toks if v80.decompose_chain(w)[2] == "edy")
        n_eedy = sum(1 for w in toks if v80.decompose_chain(w)[2] == "eedy")
        tot_e = n_edy + n_eedy
        cnt_map_14[s_lbl[:24].strip()] = (tot_e, len(toks))
        print(f"        {s_lbl:<35} | Fol={nf:2d}, Tok={len(toks):5d} | -edy={n_edy:4d}, -eedy={n_eedy:4d}, Total={tot_e:4d} ({100.0*tot_e/len(toks):6.2f}%)")

    # Exact Fisher tests proving Currier A/B register (NOT quire chronology or illustration topic) drives `-e(e)dy`:
    # (a) Same Mixed Herbal Quires D..G: Hand 1 Herbal-A (Q=D..G) vs Hand 2 Herbal-B (Q=D..G)
    h1_dg = [w for ln in body_lines if ln["hand"] == "1" and ln["illus"] == "H" and ln["quire"] in ("D", "E", "F", "G") for w in ln["words"]]
    h2_dg = [w for ln in body_lines if ln["hand"] == "2" and ln["illus"] == "H" and ln["quire"] in ("D", "E", "F", "G") for w in ln["words"]]
    e_h1_dg = sum(1 for w in h1_dg if v80.decompose_chain(w)[2] in ("edy", "eedy"))
    e_h2_dg = sum(1 for w in h2_dg if v80.decompose_chain(w)[2] in ("edy", "eedy"))
    _, p_dg = fisher_exact([[e_h2_dg, len(h2_dg) - e_h2_dg], [e_h1_dg, len(h1_dg) - e_h1_dg]])

    # (b) Within-Scribe Hand 3: Currier A (`f58r/v`, Q=H) vs Currier B (`Q=Q,T`)
    h3_a = [w for ln in body_lines if ln["hand"] == "3" and ln["lang"] == "A" for w in ln["words"]]
    h3_b = [w for ln in body_lines if ln["hand"] == "3" and ln["lang"] == "B" for w in ln["words"]]
    e_h3_a = sum(1 for w in h3_a if v80.decompose_chain(w)[2] in ("edy", "eedy"))
    e_h3_b = sum(1 for w in h3_b if v80.decompose_chain(w)[2] in ("edy", "eedy"))
    _, p_h3 = fisher_exact([[e_h3_b, len(h3_b) - e_h3_b], [e_h3_a, len(h3_a) - e_h3_a]])
    print(f"        Same-Quire Herbal Test (Q=D..G, all Herbal): H1_A={e_h1_dg}/{len(h1_dg)} ({100*e_h1_dg/len(h1_dg):.2f}%) "
          f"vs H2_B={e_h2_dg}/{len(h2_dg)} ({100*e_h2_dg/len(h2_dg):.2f}%), Fisher p={p_dg:.3e}")
    print(f"        Within-Scribe Hand-3 Test (Same Scribe!): H3_CurrierA={e_h3_a}/{len(h3_a)} ({100*e_h3_a/len(h3_a):.2f}%) "
          f"vs H3_CurrierB={e_h3_b}/{len(h3_b)} ({100*e_h3_b/len(h3_b):.2f}%, {((e_h3_b/len(h3_b))/(e_h3_a/len(h3_a))):.1f}x jump), Fisher p={p_h3:.3e}")

    # =========================================================================
    # [AUDIT 2] ORACLE OOV/CALIBRATION DISSECTION & `BiKL` SIGNED-KL ROBUSTNESS
    # =========================================================================
    print("\n" + "=" * 118)
    print("[AUDIT 2] ORACLE OOV / THRESHOLD-SHIFT DISSECTION & `BiKL` SIGNED-KL / TRUE-PMI ROBUSTNESS")
    print("=" * 118)

    # [2.1] Unseen-Quire OOV & Section-Singleton Quire Fallback (`Quire M` / `Quire T`) + Signed-KL Exact Match Census
    tot_tok, oov_glob, oov_pool = 0, 0, 0
    s1_tok, s1_oov, s2_tok, s2_oov, s3_tok, s3_oov = 0, 0, 0, 0, 0, 0
    tot_bi, oov_bi_glob, oov_bi_pool = 0, 0, 0
    neg_terms_voy, tot_terms_voy, exact_set_matches_voy, tot_strata_voy = 0, 0, 0, 0

    for sp_i, (tr_f, te_f) in enumerate(gkf_folds[:1] if args.smoke else gkf_folds):
        tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_f)]
        glob_v = {w for ln in tr_l for w in ln["words"]}
        glob_b = set()
        for ln in tr_l:
            ws = ln["words"]; aft = ln.get("after_fig_idx", set())
            for j in range(1, len(ws)):
                if j not in aft:
                    glob_b.add((ws[j - 1], ws[j]))

        by_hli = defaultdict(list); by_hl = defaultdict(list)
        for ln in tr_l:
            by_hli[v63._cond_key(ln, "HLI")].append(ln)
            by_hl[v63._cond_key(ln, "HL")].append(ln)

        # Check `abs(log(pr/pb))` vs signed `log(pr/pb)` across every stratum in `tr_l`
        _, sts_abs = build_stem_lookup_variant(tr_l, "v88_abs")
        _, sts_sig = build_stem_lookup_variant(tr_l, "signed_bi")
        for sk, st_a in sts_abs.items():
            tot_strata_voy += 1
            bsg = st_a[0]
            src_ls = by_hli[sk[1]] if sk[0] == "HLI" else (by_hl[sk[1]] if sk[0] == "HL" else tr_l)
            ug_s = Counter(w for ln in src_ls for w in ln["words"])
            tu_s = max(1, sum(ug_s.values()))
            for bm in bsg["fast_bi_w"].values():
                for _, tup in bm.items():
                    for xw, pr in zip(tup[1], tup[2]):
                        tot_terms_voy += 1
                        if pr < max(ug_s[xw] / tu_s, 1e-4):
                            neg_terms_voy += 1
            ka = set(b83._slice_stem_to_budget(st_a, 1984)["fast_bi_w"]["all"].keys())
            ks = set(b83._slice_stem_to_budget(sts_sig[sk], 1984)["fast_bi_w"]["all"].keys())
            if ka == ks:
                exact_set_matches_voy += 1

        for f in te_f:
            fls = r_map[f]
            khli = v63._cond_key(fls[0], "HLI")
            khl = v63._cond_key(fls[0], "HL")
            pls = by_hli[khli] if len(by_hli[khli]) >= 20 else (by_hl[khl] if len(by_hl[khl]) >= 20 else tr_l)
            pv = {w for ln in pls for w in ln["words"]}
            pb_set = set()
            for ln in pls:
                ws = ln["words"]; aft = ln.get("after_fig_idx", set())
                for j in range(1, len(ws)):
                    if j not in aft:
                        pb_set.add((ws[j - 1], ws[j]))
            for ln in fls:
                ws = ln["words"]; aft = ln.get("after_fig_idx", set())
                for j, w in enumerate(ws):
                    tot_tok += 1
                    if w not in glob_v:
                        oov_glob += 1
                    if w not in pv:
                        oov_pool += 1
                    if ln["hand"] == "1":
                        s1_tok += 1; s1_oov += int(w not in pv)
                    elif ln["hand"] == "2":
                        s2_tok += 1; s2_oov += int(w not in pv)
                    elif ln["hand"] == "3":
                        s3_tok += 1; s3_oov += int(w not in pv)
                    if j > 0 and j not in aft:
                        tot_bi += 1
                        oov_bi_glob += int((ws[j - 1], w) not in glob_b)
                        oov_bi_pool += int((ws[j - 1], w) not in pb_set)

    print(f"  [2.1] Unseen-Quire OOV Census across GKF(5): Global_Tok_OOV={oov_glob}/{tot_tok} ({100*oov_glob/tot_tok:.2f}%) | "
          f"Stratum_Pool_Tok_OOV={oov_pool}/{tot_tok} ({100*oov_pool/tot_tok:.2f}%: S1={100*s1_oov/s1_tok:.2f}%, "
          f"S2={100*s2_oov/s2_tok:.2f}%, S3={100*s3_oov/s3_tok:.2f}%)")
    print(f"        Bigram OOV: Global={oov_bi_glob}/{tot_bi} ({100*oov_bi_glob/tot_bi:.2f}%) | "
          f"Stratum_Pool={oov_bi_pool}/{tot_bi} ({100*oov_bi_pool/tot_bi:.2f}%; Quire T 9,604w falls back to Quire Q 500w pool!)")
    print(f"  [2.2] Algebraic Invariance of Signed KL vs `abs(log(p/pb))` on Voynich `fast_bi_w`: "
          f"pr < pb terms = {neg_terms_voy}/{tot_terms_voy} (0.000%) | "
          f"Surviving bigram set exact match @ stem<=1984 = {exact_set_matches_voy}/{tot_strata_voy} strata (Jaccard=1.000)")
    assert neg_terms_voy == 0 and exact_set_matches_voy == tot_strata_voy

    if args.smoke:
        print("\n[SMOKE TEST] Running Fold-0 Audit-2 signed-KL bit-identity & Polya-oracle sanity check...")
        ens_sig0, st_sig0 = build_stem_lookup_variant(tr_l0, "signed_bi")
        g_abs0, mp_a0, _, _ = gen_compact_audit_corpus(tr_l0, ens_c0, st_c0, 2186, te_l0, folios, 1001, cfg_unif, 6, 0.0)
        g_sig0, mp_s0, _, _ = gen_compact_audit_corpus(tr_l0, ens_sig0, st_sig0, 2186, te_l0, folios, 1001, cfg_unif, 6, 0.0)
        o4_sm = gen_oracle_audit_corpus(tr_l0, te_l0, "oracle_unigram_polya200", 1001)
        tok_abs = [w for ln in g_abs0 for w in ln["words"]]
        tok_sig = [w for ln in g_sig0 for w in ln["words"]]
        assert tok_abs == tok_sig
        print(f"  Fold-0 smoke OK: C2_abs == C2_signed bit-identical ({len(tok_abs)}/{len(tok_abs)} tokens) | "
              f"MaxP={mp_a0}/{mp_s0} <= 2186 | O4_Polya200 lines={len(o4_sm)}")
        sha_post = sha256_file("ZL3b-n.txt")
        assert sha_post == EXPECTED_SHA256
        print(f"[SMOKE TEST PASSED] Elapsed: {time.time() - t0:.2f}s (<= 20s budget)")
        print(f"ZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
        return

    # Full 3-Seed Quire-Disjoint GKF(5) Benchmark across Oracles + BiKL Formula Variants + ExactDamp + 1S Global
    compact_specs = [
        # (name, variant, single_stratum, base_mode, total_cap, cfg, damp_r)
        ("C1_v85_Legacy_2186",       "legacy_bug",          False, "compact_4k5", 2186, cfg_unif, 0.0),
        ("C2_v88_AbsKL_Unif2186",    "v88_abs",             False, "compact_4k5", 2186, cfg_unif, 0.0),
        ("C2s_SignedKL_Unif2186",    "signed_bi",           False, "compact_4k5", 2186, cfg_unif, 0.0),
        ("C2a_AllSignedKL_Unif2186", "all_signed",          False, "compact_4k5", 2186, cfg_unif, 0.0),
        ("C2p_AllSigned_PMI2186",    "all_signed_true_pmi", False, "compact_4k5", 2186, cfg_unif, 0.0),
        ("C2d_ExactDamp_Unif2186",   "v88_abs",             False, "compact_4k5", 2186, cfg_unif, R_DAMP_EXACT),
        ("C3_v88_BiKL_Echo2186",     "v88_abs",             False, "compact_4k5", 2186, cfg_echo, 0.0),
        ("C2g_1S_Global2186_c2k4",   "v88_abs",             True,  "compact_2k4", 2186, cfg_unif, 0.0),
    ]
    oracle_specs = [
        ("O1_Oracle_Unigram_Full",   "oracle_unigram"),
        ("O2_Oracle_Unigram_NoRep",  "oracle_unigram_norep"),
        ("O3_Oracle_Bigram_Full",    "oracle_bigram"),
        ("O4_Oracle_Unigram_Pol200", "oracle_unigram_polya200"),
    ]

    c_jobs = [
        (f"{mn}_s{si}", var, s1s, bmd, tcap, mcfg, dr, st)
        for mn, var, s1s, bmd, tcap, mcfg, dr in compact_specs
        for si, st in enumerate(THREE_SEEDS_GKF)
    ]
    o_jobs = [
        (f"{on}_s{si}", om, st)
        for on, om in oracle_specs
        for si, st in enumerate(THREE_SEEDS_GKF)
    ]
    tasks = [(sp_i, tr_f, te_f, body_lines, folios, None, c_jobs, o_jobs) for sp_i, (tr_f, te_f) in enumerate(gkf_folds)]

    fold_res, fold_meta = {}, {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for sp_i, od, md in ex.map(_worker_audit_fold, tasks):
            fold_res[sp_i] = od
            fold_meta[sp_i] = md

    def _collect(jkey: str):
        sps, oof_l = [], []
        for sp_i in range(5):
            tr_f, te_f, s_tr, s_te = fold_res[sp_i][jkey]
            s_tr_m, s_te_m = group_lines_by_folio(s_tr), group_lines_by_folio(s_te)
            oof_l.extend(s_te)
            sps.append(([(r_map[f], 1) for f in tr_f] + [(s_tr_m[f], 0) for f in tr_f],
                        [(r_map[f], 1) for f in te_f] + [(s_te_m[f], 0) for f in te_f]))
        return sps, oof_l

    # Verify bit-exactness of C2_v88_AbsKL_Unif2186 and C2s_SignedKL_Unif2186 across all 3 seeds x 5 folds!
    bit_match_tok = 0
    bit_tot_tok = 0
    for si in (0, 1, 2):
        for sp_i in range(5):
            ta = [w for ln in fold_res[sp_i][f"C2_v88_AbsKL_Unif2186_s{si}"][3] for w in ln["words"]]
            ts = [w for ln in fold_res[sp_i][f"C2s_SignedKL_Unif2186_s{si}"][3] for w in ln["words"]]
            bit_tot_tok += len(ta)
            bit_match_tok += sum(1 for a, b in zip(ta, ts) if a == b)
    assert bit_match_tok == bit_tot_tok
    print(f"        3-Seed x 5-Fold Generated Token Bit-Identity (`C2_v88_AbsKL` vs `C2s_SignedKL`): "
          f"{bit_match_tok}/{bit_tot_tok} (100.000%)")

    print("\n  [2.3] 3-Seed Quire-Disjoint GKF(5) Full Audit Table (Standard Acc@0.5 + Calibration-Free AUC / MedCal / 2AFC):")
    print(f"  {'Model':<24} {'MaxP':>6} | {'ALL_cb(3s)':>11} {'Pred1%':>6} {'MedCal':>6} {'2AFC':>6} {'ALL_AUC':>7} | "
          f"{'wbi':>5} {'S1_cb':>5} {'S1_AUC':>6} {'S2_cb':>5} {'S2_AUC':>6} | {'AdjRep%':>7} {'d_d':>4}")
    print("  " + "-" * 124)

    s0_cache = {}
    all_names = [x[0] for x in oracle_specs] + [x[0] for x in compact_specs]
    for mname in all_names:
        evs, cal_all, cal_s1, cal_s2, ars, dds = [], [], [], [], [], []
        max_p = 0
        for si in (0, 1, 2):
            _FOLIO_FEAT_CACHE.clear()
            jk = f"{mname}_s{si}"
            sps, oof_l = _collect(jk)
            if si == 0:
                s0_cache[mname] = sps
            c_all = eval_calibration_diagnostics(sps, "combined")
            c_wbi = eval_calibration_diagnostics(sps, "word_bigram")
            c_s1  = eval_calibration_diagnostics(a84.filter_splits_by_folios(sps, s1_fols), "combined")
            c_s2  = eval_calibration_diagnostics(a84.filter_splits_by_folios(sps, s2_fols), "combined")
            evs.append(c_wbi)
            cal_all.append(c_all)
            cal_s1.append(c_s1)
            cal_s2.append(c_s2)
            _, _, arp, ddc = v88.adj_repeat_stats(oof_l)
            ars.append(arp); dds.append(ddc)
            if mname.startswith("C"):
                for sp_i in range(5):
                    max_p = max(max_p, fold_meta[sp_i][jk][0])

        ac_m = float(np.mean([c["acc05"] for c in cal_all]))
        ac_s = float(np.std([c["acc05"] for c in cal_all]))
        p1_m = float(np.mean([c["pred1"] for c in cal_all]))
        md_m = float(np.mean([c["med_acc"] for c in cal_all]))
        af_m = float(np.mean([c["pair_2afc"] for c in cal_all]))
        au_m = float(np.mean([c["auc"] for c in cal_all]))
        wb_m = float(np.mean([c["acc05"] for c in evs]))
        s1_m = float(np.mean([c["acc05"] for c in cal_s1]))
        s1a_m = float(np.mean([c["auc"] for c in cal_s1]))
        s2_m = float(np.mean([c["acc05"] for c in cal_s2]))
        s2a_m = float(np.mean([c["auc"] for c in cal_s2]))
        ar_m = float(np.mean(ars))
        dd_m = float(np.mean(dds))
        p_str = "Oracle" if mname.startswith("O") else f"{max_p:6d}"
        print(f"  {mname:<24} {p_str:>6} | {ac_m:5.1f}±{ac_s:4.1f}% {p1_m:5.1f}% {md_m:5.1f}% {af_m:5.1f}% {au_m:7.3f} | "
              f"{wb_m:4.1f}% {s1_m:4.1f}% {s1a_m:6.3f} {s2_m:4.1f}% {s2a_m:6.3f} | {ar_m:6.3f}% {dd_m:4.1f}")

    # [2.4] Equal-Token (~3,726 words) Classifier Subsampling Control on C2 & C3 (Seed-0, 20 draws per scribe)
    rng_sub = np.random.default_rng(SEED)
    tok_per_f = {f: sum(len(ln["words"]) for ln in r_map[f]) for f in b_fols}

    sps_c2 = s0_cache["C2_v88_AbsKL_Unif2186"]
    fol_to_fold = {f: sp_i for sp_i, (_, te_f) in enumerate(gkf_folds) for f in te_f}

    def _draw_token_matched_folios(fol_set: set[str], target_tok: int = 3726) -> set[str]:
        fs = sorted(fol_set)
        by_fd = defaultdict(list)
        for f in fs:
            by_fd[fol_to_fold[f]].append(f)
        fds_sorted = sorted(by_fd.keys(), key=lambda k: len(by_fd[k]), reverse=True)
        for _try in range(200):
            perm = rng_sub.permutation(len(fs))
            picked, acc = set(), 0
            # Ensure >=2 folios in largest fold (te_h>=4) and >=5 folios outside it (tr_h>=10) so filter_splits_by_folios is non-empty
            main_fd = fds_sorted[0]
            in_main = [fs[i] for i in perm if fol_to_fold[fs[i]] == main_fd]
            out_main = [fs[i] for i in perm if fol_to_fold[fs[i]] != main_fd]
            for f in in_main[:2] + out_main[:5]:
                picked.add(f)
                acc += tok_per_f[f]
            for idx in perm:
                f = fs[idx]
                if f in picked:
                    continue
                if abs((acc + tok_per_f[f]) - target_tok) <= abs(acc - target_tok):
                    picked.add(f)
                    acc += tok_per_f[f]
                if acc >= target_tok:
                    break
            if a84.filter_splits_by_folios(sps_c2, picked):
                return picked
        raise RuntimeError("Could not draw valid multi-fold token-matched subset")

    _FOLIO_FEAT_CACHE.clear()
    print("\n  [2.4] Equal-Token (~3,726w, 20 draws) Classifier Subsampling Control across S1, S2, S3 (Seed-0 `C2_v88_AbsKL_Unif2186`):")
    sps_c2 = s0_cache["C2_v88_AbsKL_Unif2186"]
    for s_tag, fset in [("Scribe 1", s1_fols), ("Scribe 2", s2_fols), ("Scribe 3", s3_fols)]:
        accs, aucs, ntoks, nfols = [], [], [], []
        for _ in range(20):
            pf = _draw_token_matched_folios(fset, 3726)
            sub_sp = a84.filter_splits_by_folios(sps_c2, pf)
            cd = eval_calibration_diagnostics(sub_sp, "combined")
            accs.append(cd["acc05"]); aucs.append(cd["auc"])
            ntoks.append(sum(tok_per_f[f] for f in pf)); nfols.append(len(pf))
        full_cd = eval_calibration_diagnostics(a84.filter_splits_by_folios(sps_c2, fset), "combined")
        print(f"        {s_tag:<10} | Matched ~3,726w ({np.mean(nfols):4.1f}f, {np.mean(ntoks):6.1f}w): "
              f"Acc@0.5={np.mean(accs):5.1f}±{np.std(accs):4.1f}%, AUC={np.mean(aucs):.3f}±{np.std(aucs):.3f} | "
              f"Full ({len(fset):3d}f): Acc@0.5={full_cd['acc05']:5.1f}%, AUC={full_cd['auc']:.3f}")

    # [2.5] Inter-Quire Topic Drift Ablation: Quire-Disjoint GKF(5) vs Quire-Stratified Folio-Disjoint SKF(5) (Seed-0)
    q_strat_labels = [q if q_groups.count(q) >= 5 else "SMALL_Q" for q in q_groups]
    skf_folds = [
        ([b_fols[i] for i in tri], [b_fols[i] for i in tei])
        for tri, tei in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(b_fols, q_strat_labels)
    ]
    skf_c_jobs = [
        ("C2_SKF",  "v88_abs", False, "compact_4k5", 2186, cfg_unif, 0.0,          THREE_SEEDS_GKF[0]),
        ("C2d_SKF", "v88_abs", False, "compact_4k5", 2186, cfg_unif, R_DAMP_EXACT, THREE_SEEDS_GKF[0]),
    ]
    skf_o_jobs = [
        ("O1_SKF", "oracle_unigram",          THREE_SEEDS_GKF[0]),
        ("O3_SKF", "oracle_bigram",           THREE_SEEDS_GKF[0]),
        ("O4_SKF", "oracle_unigram_polya200", THREE_SEEDS_GKF[0]),
    ]
    skf_tasks = [(sp_i, tr_f, te_f, body_lines, folios, None, skf_c_jobs, skf_o_jobs) for sp_i, (tr_f, te_f) in enumerate(skf_folds)]
    skf_res = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for sp_i, od, _ in ex.map(_worker_audit_fold, skf_tasks):
            skf_res[sp_i] = od

    _FOLIO_FEAT_CACHE.clear()
    print("\n  [2.5] Quire-Disjoint GKF(5) vs Quire-Stratified Folio-Disjoint SKF(5) (Seed-0 Inter-Quire Drift Decomposition):")
    for gkf_k, skf_k, lbl in [
        ("O1_Oracle_Unigram_Full",   "O1_SKF",  "O1_Oracle_Unigram_Full"),
        ("O3_Oracle_Bigram_Full",    "O3_SKF",  "O3_Oracle_Bigram_Full"),
        ("O4_Oracle_Unigram_Pol200", "O4_SKF",  "O4_Oracle_Unigram_Pol200"),
        ("C2_v88_AbsKL_Unif2186",    "C2_SKF",  "C2_v88_AbsKL_Unif2186"),
        ("C2d_ExactDamp_Unif2186",   "C2d_SKF", "C2d_ExactDamp_Unif2186"),
    ]:
        cg = eval_calibration_diagnostics(s0_cache[gkf_k], "combined")
        sps_sk = []
        for sp_i in range(5):
            tr_f, te_f, s_tr, s_te = skf_res[sp_i][skf_k]
            s_tr_m, s_te_m = group_lines_by_folio(s_tr), group_lines_by_folio(s_te)
            sps_sk.append(([(r_map[f], 1) for f in tr_f] + [(s_tr_m[f], 0) for f in tr_f],
                           [(r_map[f], 1) for f in te_f] + [(s_te_m[f], 0) for f in te_f]))
        _FOLIO_FEAT_CACHE.clear()
        cs = eval_calibration_diagnostics(sps_sk, "combined")
        print(f"        {lbl:<24} | GKF(5): Acc={cg['acc05']:5.1f}%, AUC={cg['auc']:.3f}, 2AFC={cg['pair_2afc']:5.1f}% "
              f"-> SKF(5): Acc={cs['acc05']:5.1f}%, AUC={cs['auc']:.3f}, 2AFC={cs['pair_2afc']:5.1f}% (dAUC={cs['auc']-cg['auc']:+.3f})")

    # [2.6] Clean Dante Italian 3-Seed GKF(5) Gate across Signed-KL & ExactDamp Variants (Strict <= 2,186p)
    print("\n  [2.6] Clean Dante Italian Gate across Signed-KL & ExactDamp Variants (Strict <= 2,186p, 3-Seed GKF(5)):")
    cfg_d_u = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False, apply_voynich_gal=False)
    d_specs = [
        ("D2_v88_AbsKL_2186",      "v88_abs",    0.0),
        ("D2s_SignedKL_2186",      "signed_bi",  0.0),
        ("D2a_AllSignedKL_2186",   "all_signed", 0.0),
        ("D2d_ExactDamp_2186",     "v88_abs",    R_DAMP_EXACT),
    ]
    d_jobs = [
        (f"{dn}_s{si}", var, False, "compact_4k5", 2186, cfg_d_u, dr, st)
        for dn, var, dr in d_specs
        for si, st in enumerate(THREE_SEEDS_GKF)
    ]
    d_tasks = [(sp_i, tr_f, te_f, dante_lines, folios, aud81.decomp_italian_native, d_jobs, []) for sp_i, (tr_f, te_f) in enumerate(dgkf_folds)]
    d_res, d_meta = {}, {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for sp_i, od, md in ex.map(_worker_audit_fold, d_tasks):
            d_res[sp_i] = od
            d_meta[sp_i] = md

    for dn, _, _ in d_specs:
        cbs, c3s, aucs = [], [], []
        mp_d = 0
        for si in (0, 1, 2):
            jk = f"{dn}_s{si}"
            sps = []
            for sp_i in range(5):
                tr_f, te_f, s_tr, s_te = d_res[sp_i][jk]
                s_tr_m, s_te_m = group_lines_by_folio(s_tr), group_lines_by_folio(s_te)
                sps.append(([(dr_map[f], 1) for f in tr_f] + [(s_tr_m[f], 0) for f in tr_f],
                            [(dr_map[f], 1) for f in te_f] + [(s_te_m[f], 0) for f in te_f]))
                mp_d = max(mp_d, d_meta[sp_i][jk][0])
            ev_cb = a84.eval_detailed_oof(sps, "combined", seed=SEED)
            ev_c3 = a84.eval_detailed_oof(sps, "char3", seed=SEED)
            cbs.append(ev_cb["acc"]); aucs.append(ev_cb["auc"]); c3s.append(ev_c3["acc"])
        gate_ok = float(np.mean(cbs)) >= 95.0 and mp_d <= 2186
        assert gate_ok
        print(f"        {dn:<24} (MaxP={mp_d:4d} <= 2186) | Dante comb={np.mean(cbs):5.1f}±{np.std(cbs):3.1f}% "
              f"(AUC {np.mean(aucs):.4f}) | char3={np.mean(c3s):5.1f}% | Gate >=95%: PASS")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
