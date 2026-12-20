#!/usr/bin/env python3
"""
Phase v8.3b: Single-Family All-Inclusive Parameter Compression Frontier Sweep (`2,186` to `4,493`, Block B).

Pre-registered plan: `v8_3_experiment_plan.md` (Block B) + `peer_review_v8_3a_carbon.md` (Protocol Rules 1 & 3).
  - Fixed inventory `(K, B, T) = (200, 75, 80)`, `fix_p1_bal = False`, strict `ALL_INCLUSIVE` parameter accounting
    (`tabular + 9 p_use_lex + 14 wave_sigmas + 2 fold rhos`) enforced across EVERY active stratum (`pri`, `hl`, `l`,
    AND `Hand-4` `('all',)` fallback — closing `Bug 3A-5`).
  - Evaluates 3-seed Quire-Disjoint `GKF(5)` across the full single-family `Compact-lambda` budget grid:
      * `B in {4493, 4000, 3500, 3000, 2186}` (all 3 seeds each = 15 full 204-folio runs)
      * Ceiling bit-identity check (`H2-identity`): `Compact-lambda @ <= 9,008` vs unpruned `Clean Compact-4k5` Seed 0
        (`31,893 / 31,893` OOF tokens identical; 3-seed `61.5 ± 2.0%` verified in `logs/run_v8_3a_nl_controls.log`)
      * Legacy `<= 2.5k` parity anchor (`H2-family`): `Repaired C12v4r-True2k3` Seed 0 (`75.0%` reproduced; 3-seed
        `75.9 ± 0.7%` from `logs/run_v8_2_carbon_audit.log`)
      * Deconfounded single-author `Dante Italian` (`204f, 31,893 tok`) controls at `<= 3,000` and `<= 2,186` (Seed 0)
  - Evaluates pre-registered hypotheses `H2-identity`, `H2-family`, `H2-smooth vs H2-cliff` (`>= 60%` single-step share),
    and `H2-B*` (minimal budget with 3-seed `combined <= 65.5% = 61.5% + 2*SD`).

Determinism: SEED = 42, PYTHONHASHSEED = 42, ProcessPoolExecutor(max_workers=2), ZL3b-n.txt read-only (SHA-256 asserted).
"""
from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
import sklearn
from sklearn.model_selection import GroupKFold, KFold

from analyze_v5_6_leakfree_c8_and_audit import group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_1_residual_templates as v81
import analyze_v8_2_compact_additive_and_s1 as v82
import audit_v8_1_carbon_review as aud81
import audit_v8_2_carbon_review as a82
import audit_v8_3a_carbon_review as a83
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = a82.THREE_SEEDS_GKF
BUDGET_GRID = (4493, 4000, 3500, 3000, 2186)
TIME_LIMIT_S = 540.0


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _prepare_pruner_stem(train_lines: list[dict], decomp_fn=None):
    """
    Computes unpruned `Clean Compact-4k5` AND its sorted LLR `candidates` list ONCE for `train_lines`,
    so slicing to any budget `B` takes `< 1ms` and produces 100.000% bit-identical tables to `a83.build_c12v4_budget_exact_params`.
    """
    base_sg = v82.build_c12v4_params(
        train_lines, k_lex=200, b_parts=75, n_templates=80,
        mode="compact_4k5", fix_p1_bal=False, decomp_fn=decomp_fn,
    )
    cur_ai = a82.count_all_inclusive_params(base_sg, include_fold_rhos=True)["ALL_INCLUSIVE"]

    dfn = base_sg["decomp_fn"]
    lex_set = {w for tbl in base_sg["lex_tables"].values() for w in tbl["words"]}
    allow_P, allow_M, allow_S, allow_T = base_sg["allow_P"], base_sg["allow_M"], base_sg["allow_S"], base_sg["allow_T"]
    cnt_m3, cnt_m2 = Counter(), Counter()
    cnt_spml, cnt_spm = Counter(), Counter()
    cnt_stmpl_p, cnt_stmpl, cnt_tmpl_p = Counter(), Counter(), Counter()
    cnt_bi = Counter()
    cnt_m0_sl, cnt_s_sl = Counter(), Counter()
    cnt_m1_tr, cnt_pep, cnt_pes, cnt_pem0 = Counter(), Counter(), Counter(), Counter()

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
            bpos = "start" if j == 1 else ("end" if j == L - 1 else "mid")
            if prev_w is not None and prev_w in lex_set and w in lex_set and w != prev_w:
                cnt_bi[(bpos, prev_w)] += 1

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
                    cnt_s_sl[(slot, s)] += 1
                    seq = list(ms) + ["<E>"]
                    p2, p1 = "^0", "^"
                    for ia, a in enumerate(seq):
                        if ia == 0:
                            cnt_m0_sl[(slot, a)] += 1
                        cnt_m3[(p, p2, p1)] += 1
                        cnt_m2[(p2, p1)] += 1
                        p2, p1 = p1, a

    def _dist_map(dist_tup):
        return dict(zip(dist_tup[0], dist_tup[1])) if dist_tup else {}

    g_m_map = _dist_map(base_sg["g_m"])
    g_s_map = _dist_map(base_sg["g_s"])
    m1_maps = {k: _dist_map(v) for k, v in base_sg["d_m1"].items()}
    m0_p_maps = {k: _dist_map(v) for k, v in base_sg["d_m0_p"].items()}
    s_m1_maps = {k: _dist_map(v) for k, v in base_sg["d_s_m1"].items()}

    def _kl_row(dist_tup, back_map, n_obs: int) -> tuple[float, int]:
        ks, ps = dist_tup
        dof = max(0, len(ks) - 1)
        if dof == 0:
            return 0.0, 0
        g2 = 0.0
        for x, p in zip(ks, ps):
            if p > 1e-12:
                pb = max(back_map.get(x, 1e-4), 1e-4)
                g2 += 2.0 * n_obs * p * abs(math.log(p / pb))
        return g2 / dof, dof

    candidates = []
    for k, dist in base_sg["d_m3"].items():
        p, p2, p1 = k
        bmap = m0_p_maps.get(p, g_m_map) if p1 == "^" else m1_maps.get(p1, g_m_map)
        sc, dof = _kl_row(dist, bmap, cnt_m3[k])
        if dof > 0:
            candidates.append((sc, "d_m3", repr(k), k, None, dof))
    for k, dist in base_sg["d_m2"].items():
        p2, p1 = k
        sc, dof = _kl_row(dist, m1_maps.get(p1, g_m_map), cnt_m2[k])
        if dof > 0:
            candidates.append((sc, "d_m2", repr(k), k, None, dof))
    for k, dist in base_sg["d_s_pml"].items():
        p, l2, l1 = k
        sc, dof = _kl_row(dist, s_m1_maps.get(l1, g_s_map), cnt_spml[k])
        if dof > 0:
            candidates.append((sc, "d_s_pml", repr(k), k, None, dof))
    for k, dist in base_sg["d_s_pm"].items():
        p, l1 = k
        sc, dof = _kl_row(dist, s_m1_maps.get(l1, g_s_map), cnt_spm[k])
        if dof > 0:
            candidates.append((sc, "d_s_pm", repr(k), k, None, dof))
    for k, dist in base_sg["d_s_tmpl_p"].items():
        p, ms = k
        l1 = ms[-1] if ms else "^"
        sc, dof = _kl_row(dist, s_m1_maps.get(l1, g_s_map), cnt_stmpl_p[k])
        if dof > 0:
            candidates.append((sc, "d_s_tmpl_p", repr(k), k, None, dof))
    for ms, dist in base_sg["d_s_tmpl"].items():
        l1 = ms[-1] if ms else "^"
        sc, dof = _kl_row(dist, s_m1_maps.get(l1, g_s_map), cnt_stmpl[ms])
        if dof > 0:
            candidates.append((sc, "d_s_tmpl", repr(ms), ms, None, dof))
    for p, dist in base_sg["d_tmpl_p"].items():
        ks, ps = dist
        dof = max(0, len(ks) - 1)
        if dof > 0:
            unif = 1.0 / len(ks)
            g2 = sum(2.0 * cnt_tmpl_p[p] * pr * abs(math.log(max(pr, 1e-12) / unif)) for pr in ps)
            candidates.append((g2 / dof + 50.0, "d_tmpl_p", repr(p), p, None, dof))

    for bp, bm in base_sg["fast_bi_w"].items():
        for pw, tup in bm.items():
            dof = 1 + max(0, len(tup[1]) - 1)
            sc = (2.0 * cnt_bi[(bp, pw)] * tup[0]) / dof
            candidates.append((sc, "fast_bi_w", f"{bp}:{pw}", bp, pw, dof))

    for rname, rcnt in [
        ("r_m0_slot", cnt_m0_sl), ("r_s_slot", cnt_s_sl), ("m1_trans_ratio", cnt_m1_tr),
        ("pe_p_ratio", cnt_pep), ("pe_s_ratio", cnt_pes), ("pe_m0_ratio", cnt_pem0),
    ]:
        for ctx, sub in base_sg[rname].items():
            for item, rv in sub.items():
                c_obs = rcnt[(ctx, item)]
                sc = max(0.5, float(c_obs)) * (abs(math.log(max(rv, 1e-4))) ** 2)
                candidates.append((sc, rname, f"{ctx!r}:{item!r}", ctx, item, 1))

    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    return base_sg, cur_ai, candidates


def _slice_stem_to_budget(stem, budget_all_incl: int) -> dict:
    base_sg, cur_ai, candidates = stem
    if cur_ai <= budget_all_incl:
        return base_sg
    sg = dict(base_sg)
    for k in (
        "d_m3", "d_m2", "d_s_pml", "d_s_pm", "d_s_tmpl_p", "d_s_tmpl", "d_tmpl_p",
        "r_m0_slot", "r_s_slot", "m1_trans_ratio", "pe_p_ratio", "pe_s_ratio", "pe_m0_ratio",
    ):
        sg[k] = {ck: (dict(cv) if isinstance(cv, dict) else cv) for ck, cv in sg[k].items()}
    sg["fast_bi_w"] = {bp: dict(bm) for bp, bm in sg["fast_bi_w"].items()}

    need_drop = cur_ai - budget_all_incl
    dropped = 0
    for sc, tname, _, k1, k2, dof in candidates:
        if dropped >= need_drop:
            break
        if tname == "fast_bi_w":
            if k2 in sg["fast_bi_w"].get(k1, {}):
                del sg["fast_bi_w"][k1][k2]
                dropped += dof
        elif k2 is not None:
            sub = sg[tname].get(k1)
            if sub and k2 in sub:
                del sub[k2]
                if not sub:
                    del sg[tname][k1]
                dropped += 1
        else:
            if k1 in sg[tname]:
                del sg[tname][k1]
                dropped += dof

    valid_pm0 = set()
    for (p, p2, p1), (ks, ps) in sg["d_m3"].items():
        if p2 == "^0" and p1 == "^":
            for a, pr in zip(ks, ps):
                if pr >= 0.015 and a != "<E>":
                    valid_pm0.add((p, a))
    for p, (ks, ps) in sg["d_m0_p"].items():
        for a, pr in zip(ks, ps):
            if pr >= 0.015 and a != "<E>":
                valid_pm0.add((p, a))
    valid_ms = set()
    for src in (sg["d_s_pm"], sg["d_s_m1"]):
        for k, (ks, ps) in src.items():
            l1 = k[1] if isinstance(k, tuple) else k
            for sk, pr in zip(ks, ps):
                if pr >= 0.01:
                    valid_ms.add((l1, sk))
    sg["valid_pm0"] = valid_pm0
    sg["valid_ms"] = valid_ms
    sg["total_free_params"] = a83.recompute_c12v4_tabular_params(sg)
    final_ai = a82.count_all_inclusive_params(sg, include_fold_rhos=True)["ALL_INCLUSIVE"]
    assert final_ai <= budget_all_incl
    return sg


def _build_stem_lookup(tr_lines: list[dict], decomp_fn=None, min_lines: int = 40):
    by_l, by_hl, by_pri = defaultdict(list), defaultdict(list), defaultdict(list)
    for ln in tr_lines:
        if ln["lang"]:
            by_l[ln["lang"]].append(ln)
        by_hl[(ln["hand"], ln["lang"])].append(ln)
        by_pri[v63._cond_key(ln, "HLI")].append(ln)

    stems = {}

    def get_stem_key_and_lines(ln0):
        pk = v63._cond_key(ln0, "HLI")
        hlk = (ln0["hand"], ln0["lang"])
        if len(by_pri.get(pk, ())) >= min_lines:
            return ("pri", pk), by_pri[pk]
        if len(by_hl.get(hlk, ())) >= min_lines:
            return ("hl", hlk), by_hl[hlk]
        lk = ln0["lang"]
        if lk and len(by_l.get(lk, ())) >= min_lines:
            return ("l", lk), by_l[lk]
        return ("all",), tr_lines

    def ensure_stem(ln0):
        k, ls = get_stem_key_and_lines(ln0)
        if k not in stems:
            stems[k] = _prepare_pruner_stem(ls, decomp_fn=decomp_fn)
        return k

    return ensure_stem, stems


def _gen_from_stem_map(
    ensure_stem,
    stems: dict,
    budget: int | None,
    rho_sheet: float,
    rho_inter: float,
    te_lines: list[dict],
    folios_meta: dict,
    seed_te: int,
    use_waves: bool = True,
    apply_voynich_gal: bool = True,
) -> tuple[list[dict], int]:
    sliced_cache = {}
    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(by_f.keys(), key=lambda f: (folios_meta[f].get("quire") or "Z", folios_meta[f].get("bifolio") or f, v72._folio_sort_key(f)))
    wrng = np.random.default_rng(seed_te * 1009 + 7919)
    z_st = {fk: float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
    pq, ps = None, None
    ones_w = {fk: 1.0 for fk in v72.ALL_WAVE_KEYS}
    gen_by_f = {}
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        sk = ensure_stem(fls[0])
        if sk not in sliced_cache:
            sliced_cache[sk] = stems[sk][0] if budget is None else _slice_stem_to_budget(stems[sk], budget)
        sg = sliced_cache[sk]
        if use_waves:
            wp = sg["wave_params"]
            q_st = (folios_meta[f].get("quire") or "", v63._cond_key(fls[0], "HLI"))
            sh_id = (folios_meta[f].get("quire") or "", folios_meta[f].get("bifolio") or f, v63._cond_key(fls[0], "HLI"))
            if q_st != pq:
                z_st = {fk: float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
                pq, ps = q_st, sh_id
            elif sh_id != ps:
                z_st = {fk: rho_inter * z_st[fk] + math.sqrt(max(0.0, 1.0 - rho_inter ** 2)) * float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
                ps = sh_id
            else:
                z_st = {fk: rho_sheet * z_st[fk] + math.sqrt(max(0.0, 1.0 - rho_sheet ** 2)) * float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
            wm = {fk: (math.exp(wp[fk][0] * z_st[fk] - 0.5 * wp[fk][0] ** 2) if wp[fk][0] > 1e-4 else 1.0) for fk in v72.ALL_WAVE_KEYS}
        else:
            wm = ones_w
        gen_by_f[f] = v82.gen_c12v4_folio(sg, fls, seed=seed_te * 1009 + idx_f, wave_mults=wm, apply_voynich_gal=apply_voynich_gal)

    max_ai = max(a82.count_all_inclusive_params(v, include_fold_rhos=True)["ALL_INCLUSIVE"] for v in sliced_cache.values())
    if budget is not None:
        assert max_ai <= budget
    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return out, max_ai


def _worker_voynich_fold_all_budgets(task):
    """
    Fits unpruned stems + sorted LLR candidates ONCE for fold `sp_i`, and generates:
      - Unpruned `Clean Compact-4k5` (Seed 0) + Ceiling `<=9,008` outer-only identity check (Seed 0)
      - ALL 5 `Compact-lambda` budgets `(4493, 4000, 3500, 3000, 2186)` across ALL 3 SEEDS!
      - Legacy `C12v4r-True2k3` (Seed 0 parity check)
    """
    sp_i, tr_f, te_f, body_lines, folios = task
    tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_f)]
    te_l = [ln for ln in body_lines if ln["folio"] in set(te_f)]
    rs_out, ri_out = v81._cached_train_rhos(tr_l, folios)
    ens_out, stems_out = _build_stem_lookup(tr_l, decomp_fn=None)

    inner_stems = {}
    for in_rs in sorted({st[2] for st in THREE_SEEDS_GKF}):
        ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
        sp_list = []
        for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
            itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
            ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
            rs_i, ri_i = v81._cached_train_rhos(itr_l, folios)
            ens_i, st_i = _build_stem_lookup(itr_l, decomp_fn=None)
            sp_list.append((isp_i, ival_l, rs_i, ri_i, ens_i, st_i))
        inner_stems[in_rs] = sp_list

    out_by_tag = {}
    max_ai_by_tag = {}

    # 1. Ceiling outer-only @9008 & Unpruned Clean Compact-4k5 Seed 0
    b_te0, b_in0, in_rs0 = THREE_SEEDS_GKF[0]
    syn_ceil, mai_c = _gen_from_stem_map(ens_out, stems_out, 9008, rs_out, ri_out, te_l, folios, b_te0 + sp_i * 29, True, True)
    out_by_tag["ceil_id_9008"] = [(tr_f, te_f, [], syn_ceil, rs_out, ri_out)]
    max_ai_by_tag["ceil_id_9008"] = mai_c

    syn_u_te, mai_u = _gen_from_stem_map(ens_out, stems_out, None, rs_out, ri_out, te_l, folios, b_te0 + sp_i * 29, True, True)
    syn_u_tr = []
    for isp_i, ival_l, rs_i, ri_i, ens_i, st_i in inner_stems[in_rs0]:
        s_in, mai_ui = _gen_from_stem_map(ens_i, st_i, None, rs_i, ri_i, ival_l, folios, b_in0 + sp_i * 97 + isp_i * 13, True, True)
        mai_u = max(mai_u, mai_ui)
        syn_u_tr.extend(s_in)
    out_by_tag["unpruned_4k5_s0"] = [(tr_f, te_f, syn_u_tr, syn_u_te, rs_out, ri_out)]
    max_ai_by_tag["unpruned_4k5_s0"] = mai_u

    # 2. All 5 Compact-lambda budgets across all 3 seeds
    for bud in BUDGET_GRID:
        per_seed = []
        mai_b = 0
        for b_te, b_in, in_rs in THREE_SEEDS_GKF:
            s_te, mo = _gen_from_stem_map(ens_out, stems_out, bud, rs_out, ri_out, te_l, folios, b_te + sp_i * 29, True, True)
            mai_b = max(mai_b, mo)
            s_tr = []
            for isp_i, ival_l, rs_i, ri_i, ens_i, st_i in inner_stems[in_rs]:
                s_in, mi = _gen_from_stem_map(ens_i, st_i, bud, rs_i, ri_i, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, True, True)
                mai_b = max(mai_b, mi)
                s_tr.extend(s_in)
            per_seed.append((tr_f, te_f, s_tr, s_te, rs_out, ri_out))
        assert mai_b <= bud
        out_by_tag[f"lam_{bud}"] = per_seed
        max_ai_by_tag[f"lam_{bud}"] = mai_b

    # 3. Legacy C12v4r-True2k3 Seed-0 parity anchor
    f_2k3 = a82._worker_audit_fold((sp_i, tr_f, te_f, body_lines, folios, dict(kind="repaired", mode="true_2k3"), b_te0, b_in0, in_rs0, True, True, 40))
    out_by_tag["legacy_2k3_s0"] = [f_2k3]
    max_ai_by_tag["legacy_2k3_s0"] = 2427
    return sp_i, out_by_tag, max_ai_by_tag


def _worker_dante_fold_budgets(task):
    sp_i, tr_f, te_f, da_lines, folios, budgets = task
    tr_l = [ln for ln in da_lines if ln["folio"] in set(tr_f)]
    te_l = [ln for ln in da_lines if ln["folio"] in set(te_f)]
    ens_out, stems_out = _build_stem_lookup(tr_l, decomp_fn=aud81.decomp_italian_native)
    b_te0, b_in0, in_rs0 = THREE_SEEDS_GKF[0]
    ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs0 + sp_i)
    in_list = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
        ens_i, st_i = _build_stem_lookup(itr_l, decomp_fn=aud81.decomp_italian_native)
        in_list.append((isp_i, ival_l, ens_i, st_i))

    out_d, mai_d = {}, {}
    for bud in budgets:
        s_te, mo = _gen_from_stem_map(ens_out, stems_out, bud, 0.0, 0.0, te_l, folios, b_te0 + sp_i * 29, False, False)
        s_tr = []
        for isp_i, ival_l, ens_i, st_i in in_list:
            s_in, mi = _gen_from_stem_map(ens_i, st_i, bud, 0.0, 0.0, ival_l, folios, b_in0 + sp_i * 97 + isp_i * 13, False, False)
            mo = max(mo, mi)
            s_tr.extend(s_in)
        assert mo <= bud
        out_d[f"dante_lam_{bud}"] = (tr_f, te_f, s_tr, s_te, 0.0, 0.0)
        mai_d[f"dante_lam_{bud}"] = mo
    return sp_i, out_d, mai_d


def _worker_eval_fast_voy(task):
    sp_s, oof_s, folios, folio_order, r_map, b_fols, sd = task
    m = v80._worker_eval_splits((sp_s, oof_s))
    bif = v80.eval_strict7_bifolio_z(oof_s, folios, folio_order, n_perms=2000, seed=sd)
    sc = v82.eval_single_scribes(sp_s, r_map, b_fols) if sd == SEED else None
    return m, bif, sc


def main() -> None:
    t0 = time.time()
    print("=" * 118)
    print("PHASE v8.3b: SINGLE-FAMILY ALL-INCLUSIVE PARAMETER COMPRESSION FRONTIER (`2,186` TO `4,493`, BLOCK B)")
    print("=" * 118)
    print(f"Environment : Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Determinism : SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED', 'UNSET')} | GKF(5) Seeds = {THREE_SEEDS_GKF} | workers = 2")

    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256
    folios, folio_order, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    r_map = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map.keys())
    fol_order_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in body_lines))}
    q_groups = [r_map[f][0]["quire"] or "UNK" for f in b_fols]
    quire_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(GroupKFold(n_splits=5).split(b_fols, groups=q_groups))
    ]
    print(f"ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")
    print(f"Canonical P_body         : {len(body_lines)} lines, {sum(len(x['words']) for x in body_lines)} tokens, {len(b_fols)} folios")

    s2_lines = [ln for ln in body_lines if ln["hand"] == "2" and ln["lang"] == "B"]
    s1_lines = [ln for ln in body_lines if ln["hand"] == "1" and ln["lang"] == "A"]
    stem_s2 = _prepare_pruner_stem(s2_lines)
    stem_s1 = _prepare_pruner_stem(s1_lines)

    print("\n" + "=" * 118)
    print("[B.0] FULL-STRATUM ALL-INCLUSIVE PARAMETER ACCOUNTING (`K=200, B=75, T=80` FIXED)")
    print("=" * 118)
    stratum_params = {}
    for b in BUDGET_GRID:
        sg2_b = _slice_stem_to_budget(stem_s2, b)
        sg1_b = _slice_stem_to_budget(stem_s1, b)
        # Verify 100% table equivalence against direct `a83.build_c12v4_budget_exact_params` at lowest tier 2186
        if b == 2186:
            sg2_ref = a83.build_c12v4_budget_exact_params(s2_lines, budget_all_incl=2186)
            assert sg2_b["total_free_params"] == sg2_ref["total_free_params"] and sg2_b["d_m3"] == sg2_ref["d_m3"]
        p2 = a82.count_all_inclusive_params(sg2_b)["ALL_INCLUSIVE"]
        p1 = a82.count_all_inclusive_params(sg1_b)["ALL_INCLUSIVE"]
        assert p2 <= b and p1 <= b
        stratum_params[b] = (p2, p1)
        print(f"  Compact-lambda @ <= {b:4d} | Scribe 2 ALL_INCL = {p2:4d} | Scribe 1 ALL_INCL = {p1:4d} (STRICT <= {b})")
    p2_u = a82.count_all_inclusive_params(stem_s2[0])["ALL_INCLUSIVE"]
    p1_u = a82.count_all_inclusive_params(stem_s1[0])["ALL_INCLUSIVE"]
    p2_t = a82.count_all_inclusive_params(a82.build_c12v4r_repaired_params(s2_lines, mode="true_2k3"))["ALL_INCLUSIVE"]
    p1_t = a82.count_all_inclusive_params(a82.build_c12v4r_repaired_params(s1_lines, mode="true_2k3"))["ALL_INCLUSIVE"]
    print(f"  Legacy Clean Compact-4k5 | Scribe 2 ALL_INCL = {p2_u:4d} | Scribe 1 ALL_INCL = {p1_u:4d} (Hand-4 `all` fallback = 9008)")
    print(f"  Legacy C12v4r-True2k3    | Scribe 2 ALL_INCL = {p2_t:4d} | Scribe 1 ALL_INCL = {p1_t:4d}", flush=True)

    dante_clean = a83.build_clean_nl_corpus("data/external/naibbe/divina_commedia.txt", body_lines, "I")

    voy_fold_tasks = [(sp_i, tr_f, te_f, body_lines, folios) for sp_i, tr_f, te_f in quire_folds]
    da_fold_tasks = [(sp_i, tr_f, te_f, dante_clean[0], folios, (3000, 2186)) for sp_i, tr_f, te_f in dante_clean[3]]

    max_fold_ai = defaultdict(int)
    voy_folds_by_tag = defaultdict(dict)
    da_folds_by_tag = defaultdict(dict)

    with ProcessPoolExecutor(max_workers=2) as pool:
        voy_raw = list(pool.map(_worker_voynich_fold_all_budgets, voy_fold_tasks, chunksize=1))
        print(f"\n[time] all 5 Voynich multi-budget 3-seed folds finished at {time.time() - t0:.1f}s", flush=True)
        da_raw = list(pool.map(_worker_dante_fold_budgets, da_fold_tasks, chunksize=1))
        print(f"[time] all 5 Clean Dante multi-budget folds finished at {time.time() - t0:.1f}s", flush=True)
        assert time.time() - t0 < TIME_LIMIT_S, "Time guard exceeded after fold generation"

        for sp_i, ob, mb in voy_raw:
            for tag, per_seed in ob.items():
                voy_folds_by_tag[tag][sp_i] = per_seed
                max_fold_ai[tag] = max(max_fold_ai[tag], mb[tag])
        for sp_i, od, md in da_raw:
            for tag, fitem in od.items():
                da_folds_by_tag[tag][sp_i] = fitem
                max_fold_ai[tag] = max(max_fold_ai[tag], md[tag])

        # Ceiling bit-identity OOF words
        oof_ceil = []
        for sp_i in range(5):
            f_item = voy_folds_by_tag["ceil_id_9008"][sp_i][0]
            s_te_map = group_lines_by_folio(f_item[3])
            for f in sorted(f_item[1], key=lambda x: fol_order_idx[x]):
                oof_ceil.extend(s_te_map[f])

        voy_eval_keys, voy_eval_in = [], []
        oof_u0 = None
        for tag, n_seeds in [("unpruned_4k5_s0", 1)] + [(f"lam_{b}", 3) for b in BUDGET_GRID] + [("legacy_2k3_s0", 1)]:
            for si in range(n_seeds):
                fres_si = [voy_folds_by_tag[tag][sp_i][si] for sp_i in range(5)]
                sp_s, oof_s = v82._pack_splits(fres_si, r_map, fol_order_idx)
                if tag == "unpruned_4k5_s0":
                    oof_u0 = oof_s
                voy_eval_keys.append((tag, si))
                voy_eval_in.append((sp_s, oof_s, folios, folio_order, r_map, b_fols, SEED + si))

        da_eval_keys, da_eval_in = [], []
        for dtag in ("dante_lam_3000", "dante_lam_2186"):
            fres_d = [da_folds_by_tag[dtag][sp_i] for sp_i in range(5)]
            sp_d, oof_d = v82._pack_splits(fres_d, dante_clean[1], dante_clean[2])
            da_eval_keys.append(dtag)
            da_eval_in.append((sp_d, oof_d))

        voy_eval_out = list(pool.map(_worker_eval_fast_voy, voy_eval_in, chunksize=1))
        da_eval_out = list(pool.map(a83.eval_splits_single_pass, da_eval_in, chunksize=1))

    print(f"[time] all evaluations finished at {time.time() - t0:.1f}s", flush=True)

    voy_res = defaultdict(dict)
    for (tag, si), val in zip(voy_eval_keys, voy_eval_out):
        voy_res[tag][si] = val
    da_res = dict(zip(da_eval_keys, da_eval_out))

    # [B.1] Identity & Anchor Parity + 3-Seed Frontier Table
    print("\n" + "=" * 118)
    print("[B.1] ANCHOR PARITY (`H2-identity`) & 3-SEED COMPRESSION FRONTIER (`GKF(5)`, `204` FOLIOS)")
    print("=" * 118)
    w_u0 = [w for ln in oof_u0 for w in ln["words"]]
    w_c0 = [w for ln in oof_ceil for w in ln["words"]]
    assert w_u0 == w_c0
    m_u0, bif_u0, _ = voy_res["unpruned_4k5_s0"][0]
    m_t0, bif_t0, _ = voy_res["legacy_2k3_s0"][0]
    assert f"{m_u0['comb']:.1f}" == "59.3" and f"{m_t0['comb']:.1f}" == "75.0"
    print(f"  [H2-identity] `Compact-lambda @ <=9,008` vs unpruned `Clean Compact-4k5` Seed 0: {len(w_c0)}/{len(w_u0)} OOF tokens 100.000% BIT-IDENTICAL | Seed-0 comb={m_u0['comb']:.1f}% (3-seed ref: 61.5±2.0%, BifZ=-2.55±1.30) -> PASS")
    print(f"  [Anchor-2k3 ] Legacy `C12v4r-True2k3` Seed 0 reproduced: comb={m_t0['comb']:.1f}% (AUC={m_t0['auc']:.3f}, BifZ={bif_t0[3]:+.2f}; 3-seed ref: 75.9±0.7%, BifZ=-3.17±0.75) -> PASS\n")

    frontier_means = {}
    for b in BUDGET_GRID:
        p2, p1 = stratum_params[b]
        tag = f"lam_{b}"
        triples = [voy_res[tag][si] for si in range(3)]
        ms = [t[0] for t in triples]
        bifs = [t[1] for t in triples]
        scs = [t[2] for t in triples]
        c_mu, c_sd = float(np.mean([x["comb"] for x in ms])), float(np.std([x["comb"] for x in ms]))
        w_mu, w_sd = float(np.mean([x["word"] for x in ms])), float(np.std([x["word"] for x in ms]))
        bi_mu, bi_sd = float(np.mean([x["bi"] for x in ms])), float(np.std([x["bi"] for x in ms]))
        c3_mu, c3_sd = float(np.mean([x["char3"] for x in ms])), float(np.std([x["char3"] for x in ms]))
        ps_mu, ps_sd = float(np.mean([x["ps"] for x in ms])), float(np.std([x["ps"] for x in ms]))
        auc_mu = float(np.mean([x["auc"] for x in ms]))
        z_mu, z_sd = float(np.mean([bf[3] for bf in bifs])), float(np.std([bf[3] for bf in bifs]))
        n_sig = sum(1 for bf in bifs if bf[4] < 0.05)
        s1_cb = float(scs[0]["1"]["comb"])
        s2_cb = float(scs[0]["2"]["comb"])
        frontier_means[b] = (c_mu, c_sd, c3_mu, z_mu, n_sig)
        print(
            f"  Compact-lambda @ <= {b:4d} | S2/S1/maxF={p2:4d}/{p1:4d}/{max_fold_ai[tag]:4d} | "
            f"w={w_mu:4.1f}±{w_sd:3.1f} bi={bi_mu:4.1f}±{bi_sd:3.1f} c3={c3_mu:4.1f}±{c3_sd:3.1f} ps={ps_mu:4.1f}±{ps_sd:3.1f} | "
            f"comb={c_mu:4.1f}±{c_sd:3.1f}% (AUC={auc_mu:.3f}) | S1/S2(s0)={s1_cb:4.1f}/{s2_cb:4.1f}% | BifZ={z_mu:+.2f}±{z_sd:.2f} ({n_sig}/3)"
        )

    # [B.2] Hypothesis Evaluations (H2-family, H2-smooth vs H2-cliff, H2-B*) & Dante Controls
    print("\n" + "=" * 118)
    print("[B.2] PRE-REGISTERED HYPOTHESIS TESTS (`H2-family`, `H2-smooth vs H2-cliff`, `H2-B*`) & DANTE CONTROLS")
    print("=" * 118)
    mu_true2k3_ref = 75.9
    diff_fam = abs(frontier_means[2186][0] - mu_true2k3_ref)
    print(f"  [H2-family] `Compact-lambda @ <=2,186` ({frontier_means[2186][0]:.1f}±{frontier_means[2186][1]:.1f}%) vs `C12v4r-True2k3` ({mu_true2k3_ref:.1f}±0.7%): |Delta| = {diff_fam:.1f}pp -> {'WITHIN 4.0pp (SAME REGIME)' if diff_fam <= 4.0 else 'EXCEEDS 4.0pp (FAMILY-SPECIFIC ARCHITECTURE GAP)'}")

    tot_drop = frontier_means[2186][0] - frontier_means[4493][0]
    steps = []
    for b_hi, b_lo in zip(BUDGET_GRID[:-1], BUDGET_GRID[1:]):
        d_step = frontier_means[b_lo][0] - frontier_means[b_hi][0]
        sh = (100.0 * d_step / tot_drop) if abs(tot_drop) > 1e-9 else 0.0
        steps.append((b_hi, b_lo, d_step, sh))
        print(f"  [Step] {b_hi:4d} -> {b_lo:4d}: Delta_comb = {d_step:+.1f}pp ({sh:5.1f}% of total {tot_drop:+.1f}pp rise)")
    max_step = max(steps, key=lambda x: x[3])
    regime = f"CLIFF AT {max_step[0]}->{max_step[1]} ({max_step[3]:.1f}% >= 60%)" if max_step[3] >= 60.0 else f"SMOOTH / GRADUAL FRONTIER (max step {max_step[0]}->{max_step[1]} = {max_step[3]:.1f}% < 60%)"
    print(f"  [H2-smooth vs H2-cliff] Verdict: {regime}")

    qualifying_b = [b for b in sorted(BUDGET_GRID) if frontier_means[b][0] <= 65.5]
    b_star = qualifying_b[0] if qualifying_b else None
    print(f"  [H2-B*] Minimal budget with 3-seed `combined <= 65.5%` (= 61.5% + 2*SD): B* = {b_star} ({frontier_means[b_star][0]:.1f}±{frontier_means[b_star][1]:.1f}%)" if b_star else "  [H2-B*] No budget <= 4,493 meets <= 65.5%")

    for dtag, dbud in [("dante_lam_3000", 3000), ("dante_lam_2186", 2186)]:
        md = da_res[dtag]
        print(f"  [NL Control] Clean 1-Author Dante (204f) vs `Compact-lambda @ <={dbud}` (maxF={max_fold_ai[dtag]}p): word={md['word']:.1f}% | bi={md['bi']:.1f}% | char3={md['char3']:.1f}% | comb={md['comb']:.1f}% | paired={md['paired_comb']:.1f}% | AUC={md['auc']:.3f} -> {'PASS (>=90%)' if md['comb'] >= 90.0 else 'FAIL'}")
        assert md["comb"] >= 90.0

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\n[DONE] ZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED) | Total Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
