#!/usr/bin/env python3
"""
Phase v8.5 Shared Core Module: Unified `Compact-DM-Smooth` Model.

Provides a single, strictly normalized next-token probability model combining:
  1. 1-parameter interpolated hierarchical backoff (`lam in [0, 1)`)
  2. Context-preserving, MEAN-PRESERVING relative folio-level overdispersion (Relative Polya Tilt):
       m_f(x; alpha) = min(4.0, (c_f(x) / max(p_0(x), 0.015) + alpha) / (N_f + alpha))
     where p_0(x) is the train-only global part prior (`g_p`, `g_m`, `g_s`).
     Properties:
       - E[m_f(x)] == 1.0 across all parts regardless of base frequency (zero rich-get-richer distortion!)
       - Strictly preserves P_base(x | ctx) == 0 constraints (zero illegal char3 artifacts!)
       - Strictly causal in folio history h_{<t} -> zero extra per-folio latent bits in MDL!
  3. Exact word-level sequential Polya Urn (`alpha_w > 0`) for folio-level word burstiness.

When `use_waves=False` and `use_echo_brake=False`, `sample_folio_unified()` and
`score_folio_unified()` execute the EXACT SAME next-token probability distribution
P(w_t | ctx_t, h_{<t}) with guaranteed Kraft normalization (sum_w P <= 1.0).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from collections import Counter
from dataclasses import dataclass
import numpy as np

import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_1_residual_templates as v81
import analyze_v8_2_compact_additive_and_s1 as v82
import analyze_v8_4b_mdl_comparison as b84


@dataclass(frozen=True)
class CompactDMSmoothConfig:
    lam: float = 0.05
    alpha_p: float = 0.0   # <= 0 disables prefix relative Polya tilt (smaller = stronger dispersion)
    alpha_m: float = 0.0   # <= 0 disables core m0/template relative Polya tilt
    alpha_s: float = 0.0   # <= 0 disables suffix relative Polya tilt
    alpha_w: float = 0.0   # <= 0 disables word-level Polya Urn
    use_waves: bool = False
    use_echo_brake: bool = False
    apply_voynich_gal: bool = True

    def extra_scalar_count(self) -> int:
        n = 0
        if self.lam > 0.0:
            n += 1
        if self.alpha_p > 0.0:
            n += 1
        if self.alpha_m > 0.0:
            n += 1
        if self.alpha_s > 0.0:
            n += 1
        if self.alpha_w > 0.0:
            n += 1
        return n


# =============================================================================
# 1. EXACT INTERPOLATED HIERARCHICAL BACKOFF & MEAN-PRESERVING RELATIVE TILT
# =============================================================================
def _rel_tilt(cnt_map: dict, tot: int, p0_map: dict, key, alpha: float, cap: float = 4.0) -> float:
    if alpha <= 0.0 or tot <= 0:
        return 1.0
    p0 = max(p0_map.get(key, 0.015), 0.015)
    c = cnt_map.get(key, 0)
    val = (c / p0 + alpha) / (tot + alpha)
    return cap if val > cap else val


def _dist_lookup_prob(dist_tup, target, weights_fn=None) -> float:
    if dist_tup is None or len(dist_tup[0]) == 0:
        return 0.0
    ks, ps = dist_tup
    if weights_fn is None:
        for k, p in zip(ks, ps):
            if k == target:
                return float(p)
        return 0.0
    ws = weights_fn(ks, ps)
    tot = sum(w for w in ws if w > 0.0)
    if tot <= 1e-15:
        return 0.0
    hit = sum(w for k, w in zip(ks, ws) if k == target and w > 0.0)
    return hit / tot


def _dist_sample(dist_tup, rng: np.random.Generator, weights_fn=None):
    ks, ps = dist_tup
    if weights_fn is None:
        return v80._sample_norm(ks, ps, rng)
    ws = weights_fn(ks, ps)
    return v80._sample_arr(ks, ws, rng)


def _smooth_backoff_prob(levels: list[tuple[tuple | None, object]], target, lam: float, u_size: int) -> float:
    active = [(dt, wfn) for dt, wfn in levels if dt is not None and len(dt[0]) > 0]
    if not active:
        return 1.0 / max(1, u_size)
    if lam <= 0.0:
        dt, wfn = active[0]
        return _dist_lookup_prob(dt, target, wfn)
    p = 1.0 / max(1, u_size)
    for dt, wfn in reversed(active):
        p_cur = _dist_lookup_prob(dt, target, wfn)
        p = (1.0 - lam) * p_cur + lam * p
    return p


def _smooth_backoff_sample(levels: list[tuple[tuple | None, object]], lam: float, universe: list, rng: np.random.Generator):
    active = [(dt, wfn) for dt, wfn in levels if dt is not None and len(dt[0]) > 0]
    if not active:
        return universe[int(rng.integers(0, len(universe)))]
    if lam <= 0.0:
        dt, wfn = active[0]
        return _dist_sample(dt, rng, wfn)
    for dt, wfn in active:
        if rng.random() >= lam:
            return _dist_sample(dt, rng, wfn)
    return universe[int(rng.integers(0, len(universe)))]


def _polya_prob(p_base: float, cnt_map: dict, tot: int, target, alpha: float) -> float:
    if alpha <= 0.0:
        return p_base
    return (alpha * p_base + float(cnt_map.get(target, 0))) / (alpha + float(tot))


def _polya_draw_from_cnt(cnt_map: dict, tot: int, rng: np.random.Generator):
    r = rng.random() * tot
    acc = 0.0
    last_k = None
    for k, c in cnt_map.items():
        last_k = k
        acc += c
        if r < acc:
            return k
    return last_k


def _polya_sample(sample_base_fn, cnt_map: dict, tot: int, alpha: float, rng: np.random.Generator):
    if alpha > 0.0 and tot > 0:
        if rng.random() < (float(tot) / (alpha + float(tot))):
            return _polya_draw_from_cnt(cnt_map, tot, rng)
    return sample_base_fn()


# =============================================================================
# 2. SHARED MODIFIER HELPERS (IDENTICAL IN SAMPLE & SCORE)
# =============================================================================
def _make_suf_weight_fn(sg: dict, p: str, ms: tuple, slot: str, pe_cat: str, apply_voynich_gal: bool,
                        wave_mults: dict | None, use_sl_r: bool, cnt_s: dict, tot_s: int, p0_s: dict, alpha_s: float,
                        topic_s: dict | None = None):
    is_end_slot = slot in ("pend_last", "reg_end_y", "reg_end_ny")
    pe_sr = sg["pe_s_ratio"].get(pe_cat)
    r_s_sl = sg["r_s_slot"].get(slot) if use_sl_r else None
    stem = p + "".join(ms)

    def _w_suf(ks, ps):
        out = []
        for sk, pr in zip(ks, ps):
            m = _rel_tilt(cnt_s, tot_s, p0_s, sk, alpha_s)
            if topic_s is not None:
                m *= topic_s.get(sk, 1.0)
            if wave_mults is not None:
                stag = v72._suf_tag("x" + sk) if sk else "sf:0"
                m *= wave_mults.get(stag, 1.0)
            if r_s_sl and sk in r_s_sl:
                m *= (0.35 + 0.65 * r_s_sl[sk])
            if pe_sr and sk in pe_sr:
                m *= (0.70 + 0.30 * pe_sr[sk])
            if apply_voynich_gal and use_sl_r and sk.endswith("m"):
                m *= (2.0 if is_end_slot else 0.08)
            if apply_voynich_gal and v82.aud._has_collision_v3(stem, sk):
                m *= 0.01
            out.append(pr * m)
        return out

    return _w_suf


def _make_prefix_weight_fn(pe_pr: dict | None, wave_mults: dict | None, cnt_p: dict, tot_p: int, p0_p: dict, alpha_p: float,
                           topic_p: dict | None = None):
    if pe_pr is None and wave_mults is None and topic_p is None and (alpha_p <= 0.0 or tot_p <= 0):
        return None

    def _wp(ks, ps):
        out = []
        for pk, pr in zip(ks, ps):
            m = _rel_tilt(cnt_p, tot_p, p0_p, pk, alpha_p)
            if topic_p is not None:
                m *= topic_p.get(pk, 1.0)
            if wave_mults is not None:
                tag = "pf:qo" if pk == "qo" else ("pf:o" if pk == "o" else ("pf:cor" if pk in ("d", "s", "l", "r", "y") else "pf:bare"))
                m *= wave_mults.get(tag, 1.0)
            if pe_pr and pk in pe_pr:
                m *= (0.5 + 0.5 * pe_pr[pk])
            out.append(pr * m)
        return out

    return _wp


def _make_m0_weight_fn(loc_m: dict, rmap: dict | None, pe_mr: dict | None, r_m0_sl: dict | None,
                       loc_a: float, core_mix: float, p: str, fav_m: set | None, fol_a: float,
                       wave_mults: dict | None, cnt_m0: dict, tot_m0: int, p0_m: dict, alpha_m: float,
                       topic_m: dict | None = None):
    def _wm0(ks, ps):
        out = []
        for ak, pr in zip(ks, ps):
            if ak == "<E>":
                out.append(pr)
                continue
            m = _rel_tilt(cnt_m0, tot_m0, p0_m, ak, alpha_m)
            if topic_m is not None:
                m *= topic_m.get(ak, 1.0)
            if fav_m and ak in fav_m:
                m *= (1.0 + fol_a)
            if ak in loc_m:
                m *= (1.0 + loc_a * loc_m[ak])
            if rmap and ak in rmap:
                m *= ((1.0 - core_mix) + core_mix * rmap[ak])
            if pe_mr and ak in pe_mr:
                m *= (0.65 + 0.35 * pe_mr[ak])
            if r_m0_sl and ak in r_m0_sl:
                m *= (0.45 + 0.55 * r_m0_sl[ak])
            if wave_mults is not None:
                if "ch" in ak:
                    m *= wave_mults.get("bn:ch", 1.0)
                elif "sh" in ak:
                    m *= wave_mults.get("bn:sh", 1.0)
                if p == "o" and ak in ("k", "t"):
                    m *= wave_mults.get("pf:okot", 1.0)
                elif p == "" and ak in ("ch", "sh"):
                    m *= wave_mults.get("pf:chsh", 1.0)
            out.append(pr * m)
        return out

    return _wm0


def _compute_tmpl_dist(tdist, loc_m: dict, rmap: dict | None, pe_mr: dict | None,
                       loc_a: float, core_mix: float, p: str, fav_m: set | None, fol_a: float,
                       wave_mults: dict | None, cnt_m0: dict, tot_m0: int, p0_m: dict, alpha_m: float,
                       topic_m: dict | None = None):
    ks_t, ps_t_raw = tdist
    none_idx = None
    ps_t = list(ps_t_raw)
    t_before, t_after = 0.0, 0.0
    for i, tk in enumerate(ks_t):
        if tk is None:
            none_idx = i
            continue
        t_before += ps_t_raw[i]
        ak = tk[0]
        m = _rel_tilt(cnt_m0, tot_m0, p0_m, ak, alpha_m)
        if topic_m is not None:
            m *= topic_m.get(ak, 1.0)
        if fav_m and ak in fav_m:
            m *= (1.0 + fol_a)
        if ak in loc_m:
            m *= (1.0 + loc_a * loc_m[ak])
        if rmap and ak in rmap:
            m *= ((1.0 - core_mix) + core_mix * rmap[ak])
        if pe_mr and ak in pe_mr:
            m *= (0.65 + 0.35 * pe_mr[ak])
        if wave_mults is not None:
            if any("ch" in x for x in tk):
                m *= wave_mults.get("bn:ch", 1.0)
            elif any("sh" in x for x in tk):
                m *= wave_mults.get("bn:sh", 1.0)
            if p == "o" and ak in ("k", "t"):
                m *= wave_mults.get("pf:okot", 1.0)
            elif p == "" and ak in ("ch", "sh"):
                m *= wave_mults.get("pf:chsh", 1.0)
        ps_t[i] = ps_t_raw[i] * m
        t_after += ps_t[i]
    if none_idx is not None and t_after > 1e-12 and t_before > 1e-12:
        sc = t_before / t_after
        for i in range(len(ps_t)):
            if i != none_idx:
                ps_t[i] *= sc
    s_tot = sum(ps_t)
    if s_tot > 1e-15:
        ps_t = [x / s_tot for x in ps_t]
    return ks_t, ps_t


def _prior_dict(dist_tup) -> dict:
    return dict(zip(dist_tup[0], dist_tup[1])) if dist_tup else {}


# =============================================================================
# 3. UNIFIED SCORER: EXACT P(w_t | ctx_t, h_{<t})
# =============================================================================
def score_folio_unified(
    sg: dict,
    folio_lines: list[dict],
    cfg: CompactDMSmoothConfig,
    topic_mults: tuple[dict, dict, dict] | None = None,
) -> list[tuple[str, float]]:
    dfn = sg["decomp_fn"]
    loc_m = {}
    loc_a, decay, core_mix = 0.48, 0.90, 0.58
    use_tmpl = sg["n_templates"] > 0
    sl_map = sg["sl_map"]
    mode = sg["mode"]
    allow_P, allow_M, allow_S, allow_T = sg["allow_P"], sg["allow_M"], sg["allow_S"], sg["allow_T"]
    nP = max(1, len(allow_P))
    nM = max(1, len(allow_M) + 1)
    nS = max(1, len(allow_S))
    nT = max(1, len(allow_T) + 1)
    lam = cfg.lam
    ap, am, as_, aw = cfg.alpha_p, cfg.alpha_m, cfg.alpha_s, cfg.alpha_w
    gal = cfg.apply_voynich_gal
    tp, tm, ts = topic_mults if topic_mults is not None else (None, None, None)

    p0_p = _prior_dict(sg["g_p"])
    p0_m = _prior_dict(sg["g_m"])
    p0_s = _prior_dict(sg["g_s"])
    lex_idx_map = {sname: {w: i for i, w in enumerate(tbl["words"])} for sname, tbl in sg["lex_tables"].items()}

    cnt_p: dict[str, int] = {}
    tot_p = 0
    cnt_m0: dict[str, int] = {}
    tot_m0 = 0
    cnt_s: dict[str, int] = {}
    tot_s = 0
    cnt_w: dict[str, int] = {}
    tot_w = 0

    def _suf_prob(s: str, p: str, ms: tuple, slot: str, pe_cat: str, dist_tmpl_s) -> float:
        l2 = ms[-2] if len(ms) >= 2 else "^"
        l1 = ms[-1] if len(ms) >= 1 else "^"
        levels = []
        if dist_tmpl_s is not None:
            levels.append((dist_tmpl_s, _make_suf_weight_fn(sg, p, ms, slot, pe_cat, gal, None, False, cnt_s, tot_s, p0_s, as_, ts)))
        for dt, usr in [
            (sg["d_s_spml"].get((slot, p, l2, l1)), False),
            (sg["d_s_spm"].get((slot, p, l1)), False),
            (sg["d_s_pml"].get((p, l2, l1)), True),
            (sg["d_s_pm"].get((p, l1)), True),
            (sg["d_s_m1"].get(l1), True),
            (sg["g_s"], True),
        ]:
            if dt is not None:
                levels.append((dt, _make_suf_weight_fn(sg, p, ms, slot, pe_cat, gal, None, usr, cnt_s, tot_s, p0_s, as_, ts)))
        return _smooth_backoff_prob(levels, s, lam, nS)

    def assemble_prob(w: str, slot: str, prev_m0: str | None, pe_cat: str) -> float:
        p, ms, s = dfn(w)
        if p not in allow_P or s not in allow_S:
            return 0.0

        pe_pr = sg["pe_p_ratio"].get(pe_cat)
        wp = _make_prefix_weight_fn(pe_pr, None, cnt_p, tot_p, p0_p, ap, tp)
        p_levels = []
        if (slot, pe_cat) in sg["d_slot_pe_p"]:
            p_levels.append((sg["d_slot_pe_p"][(slot, pe_cat)], _make_prefix_weight_fn(None, None, cnt_p, tot_p, p0_p, ap, tp)))
        if slot in sg["d_slot_p"]:
            p_levels.append((sg["d_slot_p"][slot], wp))
        p_levels.append((sg["g_p"], wp))
        prob_p = _smooth_backoff_prob(p_levels, p, lam, nP)

        rmap = sg["m1_trans_ratio"].get(prev_m0) if prev_m0 else None
        pe_mr = sg["pe_m0_ratio"].get(pe_cat)

        p_tmpl_branch = 0.0
        p_none_branch = 1.0
        tdist = (sg["d_tmpl_sp"].get((slot, p)) or sg["d_tmpl_p"].get(p)) if use_tmpl else None
        if tdist is not None:
            ks_t, ps_t = _compute_tmpl_dist(tdist, loc_m, rmap, pe_mr, loc_a, core_mix, p, None, 0.0, None, cnt_m0, tot_m0, p0_m, am, tm)
            raw_none = b84._norm_prob_of(ks_t, ps_t, None)
            p_none_branch = ((1.0 - lam) * raw_none + lam * (1.0 / nT)) if lam > 0.0 else raw_none
            if ms in allow_T:
                raw_t = b84._norm_prob_of(ks_t, ps_t, ms)
                p_t_pick = ((1.0 - lam) * raw_t + lam * (1.0 / nT)) if lam > 0.0 else raw_t
                dist_s_t = sg["d_s_tmpl_sp"].get((slot, p, ms)) or sg["d_s_tmpl_p"].get((p, ms)) or sg["d_s_tmpl"].get(ms)
                p_tmpl_branch = p_t_pick * _suf_prob(s, p, ms, slot, pe_cat, dist_s_t)

        p_free_branch = 0.0
        if p_none_branch > 0.0 and all(a in allow_M for a in ms):
            max_steps = 3 if slot == "before_fig" else 5
            if len(ms) <= max_steps:
                seq = list(ms) + ["<E>"]
                prev2, prev1 = "^0", "^"
                p_chain = 1.0
                r_m0_sl = sg["r_m0_slot"].get(slot)
                wm0 = _make_m0_weight_fn(loc_m, rmap, pe_mr, r_m0_sl, loc_a, core_mix, p, None, 0.0, None, cnt_m0, tot_m0, p0_m, am, tm)
                for step_i, a_tgt in enumerate(seq):
                    if step_i == max_steps:
                        break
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
                    pa = _smooth_backoff_prob(lvls, a_tgt, lam, nM)
                    p_chain *= pa
                    if p_chain <= 0.0:
                        break
                    prev2, prev1 = prev1, a_tgt
                    if a_tgt != "<E>" and len(p) + sum(len(x) for x in seq[: step_i + 1]) >= 8:
                        if step_i + 1 < len(ms):
                            p_chain = 0.0
                        break
                if p_chain > 0.0:
                    p_free_branch = p_none_branch * p_chain * _suf_prob(s, p, ms, slot, pe_cat, None)

        return prob_p * (p_tmpl_branch + p_free_branch)

    results = []
    n_l = len(folio_lines)
    is_para_last = [i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"] for i in range(n_l)]
    cur_para = None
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

            p_bi_gate, p_bi_hit = 0.0, 0.0
            if sg["k_lex"] > 0 and j > 0 and j not in aft_set:
                bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
                bm_d = sg["fast_bi_w"].get(bpos, {})
                if prev_w in bm_d:
                    pt, bks, bps, _, _, _ = bm_d[prev_w]
                    p_bi_gate = float(pt)
                    p_bi_hit = b84._norm_prob_of(bks, bps, w)

            skey = sl_map.get(slot, slot)
            p_lex_gate = sg["p_use_lex"].get(slot, 0.0) if (sg["k_lex"] > 0 and skey in sg["lex_tables"]) else 0.0
            p_lex_hit = 0.0
            if p_lex_gate > 0.0 and w in lex_idx_map[skey]:
                tbl = sg["lex_tables"][skey]
                probs = tbl["probs"].copy()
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
                            m_w *= _rel_tilt(cnt_p, tot_p, p0_p, p_parts[i_w], ap)
                        if am > 0.0 and tot_m0 > 0 and m0w:
                            m_w *= _rel_tilt(cnt_m0, tot_m0, p0_m, m0w, am)
                        if as_ > 0.0 and tot_s > 0:
                            m_w *= _rel_tilt(cnt_s, tot_s, p0_s, s_parts[i_w], as_)
                        if m0w in loc_m:
                            m_w *= (1.0 + loc_a * loc_m[m0w])
                        if rmap and m0w in rmap:
                            m_w *= ((1.0 - core_mix) + core_mix * rmap[m0w])
                        if pe_pr and p_parts[i_w] in pe_pr:
                            m_w *= (0.55 + 0.45 * pe_pr[p_parts[i_w]])
                        if pe_sr and s_parts[i_w] in pe_sr:
                            m_w *= (0.75 + 0.25 * pe_sr[s_parts[i_w]])
                        probs[i_w] *= m_w
                sm = float(probs.sum())
                if sm > 1e-15:
                    p_lex_hit = float(probs[lex_idx_map[skey][w]]) / sm

            p_asm = assemble_prob(w, slot, m0_prev if (j > 0 and j not in aft_set) else None, pe_cat)
            p_inner = p_bi_gate * p_bi_hit + (1.0 - p_bi_gate) * (p_lex_gate * p_lex_hit + (1.0 - p_lex_gate) * p_asm)
            p_tok = _polya_prob(p_inner, cnt_w, tot_w, w, aw)
            results.append((w, min(1.0, max(0.0, p_tok))))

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
    return results


# =============================================================================
# 4. UNIFIED SAMPLER: EXACT SAME PROBABILITY DISTRIBUTION AS SCORER
# =============================================================================
def sample_folio_unified(
    sg: dict,
    folio_lines: list[dict],
    seed: int,
    cfg: CompactDMSmoothConfig,
    wave_mults: dict | None = None,
    topic_mults: tuple[dict, dict, dict] | None = None,
) -> list[dict]:
    if isinstance(seed, np.random.RandomState):
        rng = np.random.Generator(seed._bit_generator)
    else:
        rng = np.random.default_rng(seed)
    dfn = sg["decomp_fn"]
    loc_m = {}
    para_rec = []
    W_REC, fol_a, loc_a, decay, core_mix, p_echo, rep_brake = 10, 0.28, 0.48, 0.90, 0.58, 0.048, 0.35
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
    wm = wave_mults if cfg.use_waves else None
    tp, tm, ts = topic_mults if topic_mults is not None else (None, None, None)
    fav_m = None
    if cfg.use_echo_brake:
        tc = sg["top_m0s"]
        fav_m = set(rng.choice(tc, size=min(4, len(tc)), replace=False).tolist()) if tc else set()

    p0_p = _prior_dict(sg["g_p"])
    p0_m = _prior_dict(sg["g_m"])
    p0_s = _prior_dict(sg["g_s"])

    lex_base_probs = {}
    for sname, tbl in sg["lex_tables"].items():
        pr_b = tbl["probs"].copy()
        if wm is not None or fav_m is not None:
            for i in range(len(pr_b)):
                m = 1.0
                if wm is not None:
                    m *= wm.get(tbl["pf_tags"][i], 1.0) * wm.get(tbl["sf_tags"][i], 1.0)
                    bt = tbl["bn_tags"][i]
                    if bt is not None:
                        m *= wm.get(bt, 1.0)
                if fav_m is not None and tbl["m0s"][i] in fav_m:
                    m *= (1.0 + fol_a)
                pr_b[i] *= m
            sb = float(pr_b.sum())
            if sb > 1e-12:
                pr_b /= sb
        lex_base_probs[sname] = pr_b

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
            levels.append((dist_tmpl_s, _make_suf_weight_fn(sg, p, ms, slot, pe_cat, gal, wm, False, cnt_s, tot_s, p0_s, as_, ts)))
        for dt, usr in [
            (sg["d_s_spml"].get((slot, p, l2, l1)), False),
            (sg["d_s_spm"].get((slot, p, l1)), False),
            (sg["d_s_pml"].get((p, l2, l1)), True),
            (sg["d_s_pm"].get((p, l1)), True),
            (sg["d_s_m1"].get(l1), True),
            (sg["g_s"], True),
        ]:
            if dt is not None:
                levels.append((dt, _make_suf_weight_fn(sg, p, ms, slot, pe_cat, gal, wm, usr, cnt_s, tot_s, p0_s, as_, ts)))
        return _smooth_backoff_sample(levels, lam, univ_S, rng)

    def assemble_word(slot: str, prev_m0: str | None, pe_cat: str) -> str:
        pe_pr = sg["pe_p_ratio"].get(pe_cat)
        wp = _make_prefix_weight_fn(pe_pr, wm, cnt_p, tot_p, p0_p, ap, tp)
        p_levels = []
        if (slot, pe_cat) in sg["d_slot_pe_p"]:
            p_levels.append((sg["d_slot_pe_p"][(slot, pe_cat)], _make_prefix_weight_fn(None, wm, cnt_p, tot_p, p0_p, ap, tp)))
        if slot in sg["d_slot_p"]:
            p_levels.append((sg["d_slot_p"][slot], wp))
        p_levels.append((sg["g_p"], wp))
        p = _smooth_backoff_sample(p_levels, lam, univ_P, rng)

        rmap = sg["m1_trans_ratio"].get(prev_m0) if prev_m0 else None
        pe_mr = sg["pe_m0_ratio"].get(pe_cat)

        chosen_tmpl = None
        tdist = (sg["d_tmpl_sp"].get((slot, p)) or sg["d_tmpl_p"].get(p)) if use_tmpl else None
        if tdist is not None:
            ks_t, ps_t = _compute_tmpl_dist(tdist, loc_m, rmap, pe_mr, loc_a, core_mix, p, fav_m, fol_a, wm, cnt_m0, tot_m0, p0_m, am, tm)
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
            wm0 = _make_m0_weight_fn(loc_m, rmap, pe_mr, r_m0_sl, loc_a, core_mix, p, fav_m, fol_a, wm, cnt_m0, tot_m0, p0_m, am, tm)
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
                a = _smooth_backoff_sample(lvls, lam, univ_M, rng)
                if a == "<E>":
                    break
                ms_list.append(a)
                prev2, prev1 = prev1, a
                if len(p) + sum(len(x) for x in ms_list) >= 8:
                    break
            ms = tuple(ms_list)
            s = _sample_suf(p, ms, slot, pe_cat, None)

        w = p + "".join(ms) + s
        if not w:
            w = "ol"
        if cfg.use_echo_brake and gal and slot == "after_fig" and w[0] in "tkpf":
            w = "o" + w
        return w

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
            pe_cat = v81._fine_prev_end(prev_w if (j > 0 and j not in aft_set) else None)

            def _draw_inner() -> str:
                if sg["k_lex"] > 0 and j > 0 and j not in aft_set:
                    bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
                    bm_d = sg["fast_bi_w"].get(bpos, {})
                    if prev_w in bm_d:
                        pt, bks, bps, bpfs, bsfs, bbns = bm_d[prev_w]
                        if rng.random() < pt:
                            if wm is not None:
                                w_ps = [
                                    bps[i] * wm.get(bpfs[i], 1.0) * wm.get(bsfs[i], 1.0) * (wm.get(bbns[i], 1.0) if bbns[i] else 1.0)
                                    for i in range(len(bks))
                                ]
                                return v80._sample_arr(bks, w_ps, rng)
                            return v80._sample_norm(bks, bps, rng)

                if cfg.use_echo_brake and gal and j > 0 and j not in aft_set and para_rec and rng.random() < p_echo:
                    elig = [x for x in para_rec[-W_REC:] if x != prev_w and len(x) >= 4]
                    if elig:
                        bw = elig[max(int(rng.integers(0, len(elig))), int(rng.integers(0, len(elig))))]
                        cand = v82.aud._part_echo_v3_clean(bw, sg, slot, rng)
                        if cand is not None and cand != prev_w:
                            return cand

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
                                m_w *= _rel_tilt(cnt_p, tot_p, p0_p, p_parts[i_w], ap)
                            if am > 0.0 and tot_m0 > 0 and m0w:
                                m_w *= _rel_tilt(cnt_m0, tot_m0, p0_m, m0w, am)
                            if as_ > 0.0 and tot_s > 0:
                                m_w *= _rel_tilt(cnt_s, tot_s, p0_s, s_parts[i_w], as_)
                            if m0w in loc_m:
                                m_w *= (1.0 + loc_a * loc_m[m0w])
                            if rmap and m0w in rmap:
                                m_w *= ((1.0 - core_mix) + core_mix * rmap[m0w])
                            if pe_pr and p_parts[i_w] in pe_pr:
                                m_w *= (0.55 + 0.45 * pe_pr[p_parts[i_w]])
                            if pe_sr and s_parts[i_w] in pe_sr:
                                m_w *= (0.75 + 0.25 * pe_sr[s_parts[i_w]])
                            probs[i_w] *= m_w
                    w_l = v80._sample_arr(tbl["words"], probs, rng)
                    if cfg.use_echo_brake and gal and slot == "after_fig" and w_l[0] in "tkpf":
                        w_l = "o" + w_l
                    return w_l

                return assemble_word(slot, m0_prev if (j > 0 and j not in aft_set) else None, pe_cat)

            w = _polya_sample(_draw_inner, cnt_w, tot_w, aw, rng)
            if cfg.use_echo_brake and j > 0 and w == ws[-1] and rng.random() > rep_brake:
                w = _polya_sample(_draw_inner, cnt_w, tot_w, aw, rng)
            ws.append(w)

            pw, msw, sw = dfn(w)
            m0 = msw[0] if msw else ""
            loc_m = {k: v * decay for k, v in loc_m.items() if v * decay > 0.04}
            if m0:
                loc_m[m0] = min(2.0, loc_m.get(m0, 0.0) + 1.0)
            if len(w) >= 3:
                para_rec.append(w)
                if len(para_rec) > W_REC * 2:
                    del para_rec[: len(para_rec) - W_REC]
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
# 4B. TRAIN-ONLY LATENT FOLIO TOPIC MIXTURE (CORRELATED PART DISPERSION)
# =============================================================================
def fit_folio_topics(tr_lines: list[dict], sg: dict, n_topics: int = 4, shrink_k: float = 15.0,
                     max_parts: tuple[int, int, int] = (10, 16, 16), seed: int = 42) -> dict | None:
    """
    Fits K correlated folio-level part-multiplier topics STRICTLY on `tr_lines`.
    Each topic z has mean-preserving relative multipliers (tp_z, tm_z, ts_z) over the
    top (max_p, max_m, max_s) parts, normalized so sum_z pi_z * r_z(x) == 1.0.
    Returns dict with `pis`, `topics` (list of (tp, tm, ts)), and `n_free_params`.
    """
    from collections import defaultdict as _dd
    from sklearn.cluster import KMeans

    if n_topics <= 1:
        return None
    dfn = sg["decomp_fn"]
    by_f = _dd(list)
    for ln in tr_lines:
        by_f[ln["folio"]].append(ln)
    f_list = sorted(by_f.keys())
    if len(f_list) < max(8, n_topics * 2):
        return None

    # Count parts globally and per folio
    gp, gm, gs = Counter(), Counter(), Counter()
    fp, fm, fs_c = {}, {}, {}
    ftot = {}
    for f in f_list:
        cp, cm, cs = Counter(), Counter(), Counter()
        nt = 0
        for ln in by_f[f]:
            for w in ln["words"]:
                p, ms, s = dfn(w)
                m0 = ms[0] if ms else ""
                cp[p] += 1; gp[p] += 1
                if m0:
                    cm[m0] += 1; gm[m0] += 1
                cs[s] += 1; gs[s] += 1
                nt += 1
        fp[f], fm[f], fs_c[f], ftot[f] = cp, cm, cs, max(1, nt)

    top_p = [k for k, _ in gp.most_common(max_parts[0])]
    top_m = [k for k, _ in gm.most_common(max_parts[1])]
    top_s = [k for k, _ in gs.most_common(max_parts[2])]
    tot_all = max(1, sum(gp.values()))
    tot_m_all = max(1, sum(gm.values()))

    # Build folio feature matrix (relative frequencies)
    X = np.zeros((len(f_list), len(top_p) + len(top_m) + len(top_s)), dtype=float)
    for i, f in enumerate(f_list):
        nt = float(ftot[f])
        off = 0
        for j, k in enumerate(top_p):
            X[i, off + j] = fp[f][k] / nt
        off += len(top_p)
        for j, k in enumerate(top_m):
            X[i, off + j] = fm[f][k] / nt
        off += len(top_m)
        for j, k in enumerate(top_s):
            X[i, off + j] = fs_c[f][k] / nt

    # Standardize columns before clustering so medium-frequency parts (eod/eol/oke) matter
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    Xn = (X - X.mean(axis=0)) / std
    km = KMeans(n_clusters=n_topics, random_state=seed, n_init=10)
    labels = km.fit_predict(Xn)

    pis = []
    raw_tp, raw_tm, raw_ts = [], [], []
    for z in range(n_topics):
        zf = [f_list[i] for i in range(len(f_list)) if labels[i] == z]
        if not zf:
            pis.append(1e-6)
            raw_tp.append({k: 1.0 for k in top_p})
            raw_tm.append({k: 1.0 for k in top_m})
            raw_ts.append({k: 1.0 for k in top_s})
            continue
        pis.append(len(zf) / len(f_list))
        nt_z = sum(ftot[f] for f in zf)
        nm_z = max(1, sum(sum(fm[f].values()) for f in zf))
        dp, dm, ds = {}, {}, {}
        for k in top_p:
            p0 = max(gp[k] / tot_all, 1e-6)
            cz = sum(fp[f][k] for f in zf)
            pz = (cz + shrink_k * p0) / (nt_z + shrink_k)
            dp[k] = min(3.5, max(0.15, pz / p0))
        for k in top_m:
            p0 = max(gm[k] / tot_m_all, 1e-6)
            cz = sum(fm[f][k] for f in zf)
            pz = (cz + shrink_k * p0) / (nm_z + shrink_k)
            dm[k] = min(3.5, max(0.15, pz / p0))
        for k in top_s:
            p0 = max(gs[k] / tot_all, 1e-6)
            cz = sum(fs_c[f][k] for f in zf)
            pz = (cz + shrink_k * p0) / (nt_z + shrink_k)
            ds[k] = min(3.5, max(0.15, pz / p0))
        raw_tp.append(dp); raw_tm.append(dm); raw_ts.append(ds)

    s_pi = sum(pis)
    pis = [x / s_pi for x in pis]
    # Mean-preserve: sum_z pi_z * r_z(k) == 1.0
    for key_list, arr in [(top_p, raw_tp), (top_m, raw_tm), (top_s, raw_ts)]:
        for k in key_list:
            mval = sum(pis[z] * arr[z][k] for z in range(n_topics))
            if mval > 1e-9:
                for z in range(n_topics):
                    arr[z][k] /= mval

    topics = [(raw_tp[z], raw_tm[z], raw_ts[z]) for z in range(n_topics)]
    # Free parameters: (K - 1) mixture weights + (K - 1) * (|top_p| + |top_m| + |top_s|) mean-constrained multipliers
    n_free = (n_topics - 1) * (1 + len(top_p) + len(top_m) + len(top_s))
    return {"pis": pis, "topics": topics, "n_topics": n_topics, "n_free_params": n_free}


def score_folio_mixture_bits(
    sg: dict,
    folio_lines: list[dict],
    cfg: CompactDMSmoothConfig,
    topics_model: dict | None,
    esc_code,
    eps: float = 1e-3,
) -> tuple[float, int]:
    """
    Exact marginalized folio codelength in bits (valid Kraft prefix code):
      -log2( sum_z pi_z * prod_t ((1-eps)*P(w_t | ctx_t, h_{<t}, z) + eps*P_esc(w_t)) )
    Returns (bits, zero_count_at_best_topic).
    """
    import math
    if topics_model is None:
        scored = score_folio_unified(sg, folio_lines, cfg, topic_mults=None)
        bits = 0.0
        zc = 0
        for w, pr in scored:
            if pr <= 1e-15:
                zc += 1
            p_mix = (1.0 - eps) * pr + eps * esc_code.word_prob(w)
            bits += -math.log2(max(p_mix, 1e-300))
        return bits, zc

    pis = topics_model["pis"]
    log2_terms = []
    z_zeros = []
    for pi_z, tmult in zip(pis, topics_model["topics"]):
        scored = score_folio_unified(sg, folio_lines, cfg, topic_mults=tmult)
        ll = math.log2(max(pi_z, 1e-300))
        zc = 0
        for w, pr in scored:
            if pr <= 1e-15:
                zc += 1
            p_mix = (1.0 - eps) * pr + eps * esc_code.word_prob(w)
            ll += math.log2(max(p_mix, 1e-300))
        log2_terms.append(ll)
        z_zeros.append(zc)
    m_max = max(log2_terms)
    lse = m_max + math.log2(sum(2.0 ** (x - m_max) for x in log2_terms))
    best_z = int(np.argmax(log2_terms))
    return -lse, z_zeros[best_z]


# =============================================================================
# 5. KRAFT NORMALIZATION & SAMPLE-SCORE IDENTITY SELF-TEST
# =============================================================================
def verify_kraft_and_identity(sg: dict, sample_vocab: list[str], cfg: CompactDMSmoothConfig, n_draws: int = 8000) -> dict:
    assert not cfg.use_waves and not cfg.use_echo_brake, "Identity check requires unified mode"
    prefix_w = "qokedy"
    kraft_sum = 0.0
    for w in sample_vocab:
        dl = {
            "folio": "f_test", "para_id": "p0", "is_para_start": True,
            "after_fig_idx": set(), "before_fig_idx": set(), "words": [prefix_w, w],
        }
        pr = score_folio_unified(sg, [dl], cfg)[1][1]
        kraft_sum += pr

    dummy1 = {
        "folio": "f_test", "para_id": "p0", "is_para_start": True,
        "after_fig_idx": set(), "before_fig_idx": set(), "words": ["daiin"],
    }
    emp = Counter()
    for i in range(n_draws):
        gen_l = sample_folio_unified(sg, [dummy1], seed=100000 + i, cfg=cfg)
        emp[gen_l[0]["words"][0]] += 1
    top15 = [w for w, _ in emp.most_common(15)]
    max_abs_err = 0.0
    for w in top15:
        p_emp = emp[w] / n_draws
        dl1 = dict(dummy1, words=[w])
        p_th = score_folio_unified(sg, [dl1], cfg)[0][1]
        max_abs_err = max(max_abs_err, abs(p_emp - p_th))
    return {
        "kraft_sum_t2": kraft_sum,
        "kraft_ok": kraft_sum <= 1.0 + 1e-9,
        "mc_max_abs_err_top15": max_abs_err,
        "mc_ok": max_abs_err < 0.015,
    }
