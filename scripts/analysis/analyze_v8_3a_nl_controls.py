#!/usr/bin/env python3
"""
Phase v8.3a: Symmetric Natural-Language Controls on `Clean C12v4r-Compact-4k5` (Step 0 + Block A).

Pre-registered plan: `v8_3_experiment_plan.md` (Block A).
  [STEP 0] Anchor reproduction:
           - 3-seed GKF(5) Voynich `Clean C12v4r-Compact-4k5` (fix_p1_bal=False, 4,493 all-incl) must reproduce
             v8.2r `combined = 61.5 ± 2.0%`, `BifZ = -2.55 ± 1.30` (logs/run_v8_2_carbon_audit.log [3.1]).
           - [A0] Seed-0 Dante / Pliny vs `C12v4r-True2k3` must reproduce 90.4% / 92.5% ([5.1]).
  [A1/A2]  3-seed GKF(5) Dante Italian / Pliny Latin vs `Clean Compact-4k5` (Italian-native decomposition,
           identical protocol to v8.2r [AUDIT 5]: `use_waves=False`, `apply_voynich_gal=False`).
  [A3]     Sensitivity (seed 0): Pliny with a Latin-native decomposition (lists fixed below, before execution)
           for both `Compact-4k5` and `True2k3`.

Decision rule (pre-registered, on 3-seed mean `combined`, Italian-decomp primary protocol):
  PASS  : Dante >= 90.0 and Pliny >= 90.0
  GRAY  : min(Dante, Pliny) in [85.0, 90.0)
  FAIL  : min(Dante, Pliny) < 85.0
  Flag  : Pliny PASS under Italian decomposition but < 90.0 under Latin-native decomposition (A3).

Determinism: SEED = 42, PYTHONHASHSEED = 42, ProcessPoolExecutor(max_workers=2), ZL3b-n.txt read-only (SHA-256 asserted).
"""
from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
import platform
import re
import sys
import time

import numpy as np
import scipy
import sklearn
from sklearn.model_selection import GroupKFold

from analyze_v5_6_leakfree_c8_and_audit import group_lines_by_folio
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_2_compact_additive_and_s1 as v82
import audit_v8_1_carbon_review as aud81
import audit_v8_2_carbon_review as a82
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = a82.THREE_SEEDS_GKF
TIME_LIMIT_S = 540.0

# -----------------------------------------------------------------------------
# Latin-native decomposition (A3). Lists fixed BEFORE execution (plan §A.1).
# Mirrors the structure of `aud81.decomp_italian_native` (prefix -> suffix -> atom chain).
# -----------------------------------------------------------------------------
LA_PREFS = ("prae", "per", "con", "sub", "de", "ex", "re", "in", "")
LA_SUFS = (
    "orum", "arum", "ibus", "ntur", "ius", "ium", "tur", "unt", "que", "bus",
    "us", "um", "is", "ae", "am", "em", "es", "os", "as", "it", "nt", "ur",
    "a", "e", "i", "o", "u", "m", "s", "",
)
LA_ATOMS = (
    "qu", "ph", "th", "ch", "ae", "oe", "tr", "pr", "st", "cr", "fr", "br", "gr",
    "ll", "ss", "tt", "mm", "nn", "rr",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
)


def decomp_latin_native(w: str) -> tuple[str, tuple[str, ...], str]:
    p = ""
    rem = w
    for pf in LA_PREFS[:-1]:
        if len(rem) >= len(pf) + 3 and rem.startswith(pf):
            p = pf
            rem = rem[len(pf):]
            break
    s = ""
    for sf in sorted(LA_SUFS[:-1], key=len, reverse=True):
        if len(rem) >= len(sf) + 1 and rem.endswith(sf):
            s = sf
            rem = rem[:-len(sf)]
            break
    ms = []
    i = 0
    lr = len(rem)
    while i < lr:
        hit = False
        for a in LA_ATOMS:
            if rem.startswith(a, i):
                ms.append(a)
                i += len(a)
                hit = True
                break
        if not hit:
            ms.append(rem[i])
            i += 1
    return p, tuple(ms), s


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cfg_compact_4k5(decomp_fn=None) -> dict:
    inner = dict(kind="v4", mode="compact_4k5", fix_p1_bal=False)
    if decomp_fn is not None:
        inner["decomp_fn"] = decomp_fn
    return dict(kind="v82_orig", inner=inner)


def cfg_true_2k3(decomp_fn=None) -> dict:
    c = dict(kind="repaired", mode="true_2k3")
    if decomp_fn is not None:
        c["decomp_fn"] = decomp_fn
    return c


def build_nl_corpus(cpath: str, body_lines: list[dict]):
    """Identical to v8.2r [AUDIT 5]: NL words poured into the Voynich P_body line/folio/quire skeleton (untiled)."""
    raw_w = re.findall(r"[a-z]+", Path(cpath).read_text(encoding="utf-8", errors="ignore").lower())
    nl_lines, ptr = [], 0
    for ln in body_lines:
        L = len(ln["words"])
        if ptr + L > len(raw_w):
            break
        d = dict(ln)
        d["words"] = raw_w[ptr : ptr + L]
        d["cores"] = d["words"]
        ptr += L
        nl_lines.append(d)
    r_map_nl = group_lines_by_folio(nl_lines)
    nl_fols = sorted(r_map_nl.keys())
    nl_fol_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in nl_lines))}
    nl_qg = [r_map_nl[f][0]["quire"] or "UNK" for f in nl_fols]
    nl_folds = [
        (sp_i, [nl_fols[i] for i in tr_i], [nl_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(GroupKFold(n_splits=5).split(nl_fols, groups=nl_qg))
    ]
    return nl_lines, r_map_nl, nl_fol_idx, nl_folds, len(nl_fols), ptr


def fmt_m(m: dict) -> str:
    return f"word={m['word']:4.1f}% | bi={m['bi']:4.1f}% | char3={m['char3']:4.1f}% | comb={m['comb']:4.1f}% (AUC={m['auc']:.3f})"


def main() -> None:
    t0 = time.time()
    print("=" * 118)
    print("PHASE v8.3a: SYMMETRIC NATURAL-LANGUAGE CONTROLS ON `Clean C12v4r-Compact-4k5` (STEP 0 + BLOCK A)")
    print("=" * 118)
    print(f"Environment : Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Determinism : SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED', 'UNSET')} | GKF(5) Seeds = {THREE_SEEDS_GKF} | workers = 2")

    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256, f"ZL3b-n.txt SHA mismatch: {sha_pre}"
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

    s1_lines = [ln for ln in body_lines if ln["hand"] == "1" and ln["lang"] == "A"]
    s2_lines = [ln for ln in body_lines if ln["hand"] == "2" and ln["lang"] == "B"]
    p4_s2 = a82.count_all_inclusive_params(v82.build_c12v4_params(s2_lines, mode="compact_4k5", fix_p1_bal=False))
    p4_s1 = a82.count_all_inclusive_params(v82.build_c12v4_params(s1_lines, mode="compact_4k5", fix_p1_bal=False))
    p2_s2 = a82.count_all_inclusive_params(a82.build_c12v4r_repaired_params(s2_lines, mode="true_2k3"))
    p2_s1 = a82.count_all_inclusive_params(a82.build_c12v4r_repaired_params(s1_lines, mode="true_2k3"))
    print(f"All-inclusive params     : Clean Compact-4k5 S2={p4_s2['ALL_INCLUSIVE']} / S1={p4_s1['ALL_INCLUSIVE']} | True2k3 S2={p2_s2['ALL_INCLUSIVE']} / S1={p2_s1['ALL_INCLUSIVE']}")

    corpora = {}
    for key, cpath in [("dante", "data/external/naibbe/divina_commedia.txt"), ("pliny", "data/external/naibbe/nathist_book16.txt")]:
        corpora[key] = build_nl_corpus(cpath, body_lines)
    print(f"NL corpora               : Dante {corpora['dante'][4]}f / {corpora['dante'][5]} tok (untiled) | Pliny {corpora['pliny'][4]}f / {corpora['pliny'][5]} tok (untiled)")

    # Job list: (tag, lines, folds, cfg, seed_triple, use_waves, apply_gal)
    jobs = []
    for si, st in enumerate(THREE_SEEDS_GKF):
        jobs.append((f"S0_voy_4k5_s{si}", "voy", cfg_compact_4k5(), st, True, True))
    jobs.append(("A0_dante_2k3_s0", "dante", cfg_true_2k3(aud81.decomp_italian_native), THREE_SEEDS_GKF[0], False, False))
    jobs.append(("A0_pliny_2k3_s0", "pliny", cfg_true_2k3(aud81.decomp_italian_native), THREE_SEEDS_GKF[0], False, False))
    for si, st in enumerate(THREE_SEEDS_GKF):
        jobs.append((f"A1_dante_4k5_s{si}", "dante", cfg_compact_4k5(aud81.decomp_italian_native), st, False, False))
        jobs.append((f"A2_pliny_4k5_s{si}", "pliny", cfg_compact_4k5(aud81.decomp_italian_native), st, False, False))
    jobs.append(("A3_pliny_4k5_lat_s0", "pliny", cfg_compact_4k5(decomp_latin_native), THREE_SEEDS_GKF[0], False, False))
    jobs.append(("A3_pliny_2k3_lat_s0", "pliny", cfg_true_2k3(decomp_latin_native), THREE_SEEDS_GKF[0], False, False))

    def _src(key):
        if key == "voy":
            return body_lines, quire_folds, r_map, fol_order_idx
        nl_lines, r_map_nl, nl_fol_idx, nl_folds, _, _ = corpora[key]
        return nl_lines, nl_folds, r_map_nl, nl_fol_idx

    fold_tasks, fold_index = [], []
    for ji, (tag, key, cfg, (bt, bi, ir), uw, ag) in enumerate(jobs):
        lines, folds, _, _ = _src(key)
        for sp_i, tr_f, te_f in folds:
            fold_tasks.append((sp_i, tr_f, te_f, lines, folios, cfg, bt, bi, ir, uw, ag, 40))
            fold_index.append(ji)

    res = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        fold_out = list(pool.map(a82._worker_audit_fold, fold_tasks, chunksize=1))
        print(f"\n[time] generation of {len(jobs)} jobs x 5 folds done at {time.time() - t0:.1f}s", flush=True)
        assert time.time() - t0 < TIME_LIMIT_S, "time guard exceeded after generation"

        eval_voy, eval_nl = [], []
        for ji, (tag, key, cfg, st, uw, ag) in enumerate(jobs):
            fres = [fo for fo, j in zip(fold_out, fold_index) if j == ji]
            _, _, r_m, f_idx = _src(key)
            sp_s, oof_s = v82._pack_splits(fres, r_m, f_idx)
            if key == "voy":
                si = int(tag[-1])
                eval_voy.append((ji, (sp_s, oof_s, folios, folio_order, r_map, b_fols, SEED + si)))
            else:
                eval_nl.append((ji, (sp_s, oof_s)))
        out_voy = list(pool.map(a82._worker_full_eval, [t for _, t in eval_voy]))
        out_nl = list(pool.map(v80._worker_eval_splits, [t for _, t in eval_nl]))
        for (ji, _), o in zip(eval_voy, out_voy):
            res[jobs[ji][0]] = o
        for (ji, _), o in zip(eval_nl, out_nl):
            res[jobs[ji][0]] = o
    print(f"[time] evaluation done at {time.time() - t0:.1f}s", flush=True)

    # ------------------------------------------------------------------ STEP 0
    print("\n" + "=" * 118)
    print("[STEP 0] ANCHOR REPRODUCTION")
    print("=" * 118)
    ms = [res[f"S0_voy_4k5_s{si}"][0] for si in range(3)]
    bifs = [res[f"S0_voy_4k5_s{si}"][1] for si in range(3)]
    for si in range(3):
        print(f"  [0.1] Voynich vs Clean Compact-4k5 seed {si}: {fmt_m(ms[si])} | BifZ={bifs[si][3]:+.2f} (p={bifs[si][4]:.4f})")
    comb_mu, comb_sd = float(np.mean([m["comb"] for m in ms])), float(np.std([m["comb"] for m in ms]))
    z_mu, z_sd = float(np.mean([b[3] for b in bifs])), float(np.std([b[3] for b in bifs]))
    n_sig = sum(1 for b in bifs if b[4] < 0.05)
    print(f"  [0.1] 3-seed: comb={comb_mu:.1f}±{comb_sd:.1f}% (AUC={np.mean([m['auc'] for m in ms]):.3f}) | char3={np.mean([m['char3'] for m in ms]):.1f}±{np.std([m['char3'] for m in ms]):.1f}% | BifZ={z_mu:+.2f}±{z_sd:.2f} (p<.05:{n_sig}/3)")
    anchor_voy = (f"{comb_mu:.1f}±{comb_sd:.1f}" == "61.5±2.0") and (f"{z_mu:+.2f}±{z_sd:.2f}" == "-2.55±1.30")
    print(f"  [0.1] v8.2r anchor (61.5±2.0%, BifZ -2.55±1.30) reproduced: {'YES' if anchor_voy else 'NO'}")
    md, mp = res["A0_dante_2k3_s0"], res["A0_pliny_2k3_s0"]
    print(f"  [0.2] A0 Dante vs True2k3 seed 0 : {fmt_m(md)}")
    print(f"  [0.2] A0 Pliny vs True2k3 seed 0 : {fmt_m(mp)}")
    anchor_nl = f"{md['comb']:.1f}" == "90.4" and f"{mp['comb']:.1f}" == "92.5"
    print(f"  [0.2] v8.2r anchor (90.4% / 92.5%) reproduced: {'YES' if anchor_nl else 'NO'}")
    assert anchor_voy and anchor_nl, "Anchor reproduction failed: aborting before reporting Block A."

    # ------------------------------------------------------------------ BLOCK A
    print("\n" + "=" * 118)
    print("[BLOCK A] DANTE / PLINY vs `Clean C12v4r-Compact-4k5` (Italian-native decomposition, 3 seeds)")
    print("=" * 118)
    summ = {}
    for key, lbl, pre in [("dante", "Dante Italian", "A1_dante_4k5"), ("pliny", "Pliny Latin", "A2_pliny_4k5")]:
        mm = [res[f"{pre}_s{si}"] for si in range(3)]
        for si in range(3):
            print(f"  [{pre[:2]}] {lbl:13s} seed {si}: {fmt_m(mm[si])}")
        mu = float(np.mean([m["comb"] for m in mm]))
        sd = float(np.std([m["comb"] for m in mm]))
        mn = float(min(m["comb"] for m in mm))
        summ[key] = (mu, sd, mn)
        print(f"  [{pre[:2]}] {lbl:13s} 3-seed: word={np.mean([m['word'] for m in mm]):.1f}% | bi={np.mean([m['bi'] for m in mm]):.1f}% | "
              f"char3={np.mean([m['char3'] for m in mm]):.1f}±{np.std([m['char3'] for m in mm]):.1f}% | comb={mu:.1f}±{sd:.1f}% (min {mn:.1f}%, AUC={np.mean([m['auc'] for m in mm]):.3f}) | "
              f"Delta_NL = {mu - comb_mu:+.1f}pp vs Voynich {comb_mu:.1f}%")

    print("\n  [A3] Sensitivity: Pliny with Latin-native decomposition (seed 0)")
    m_l4, m_l2 = res["A3_pliny_4k5_lat_s0"], res["A3_pliny_2k3_lat_s0"]
    m_i4 = res["A2_pliny_4k5_s0"]
    print(f"  [A3] Pliny vs Compact-4k5 (Latin-native) : {fmt_m(m_l4)} | vs Italian-decomp seed 0 {m_i4['comb']:.1f}% ({m_l4['comb'] - m_i4['comb']:+.1f}pp)")
    print(f"  [A3] Pliny vs True2k3     (Latin-native) : {fmt_m(m_l2)} | vs Italian-decomp seed 0 {mp['comb']:.1f}% ({m_l2['comb'] - mp['comb']:+.1f}pp)")

    lo = min(summ["dante"][0], summ["pliny"][0])
    verdict = "PASS" if (summ["dante"][0] >= 90.0 and summ["pliny"][0] >= 90.0) else ("GRAY" if lo >= 85.0 else "FAIL")
    flag = summ["pliny"][0] >= 90.0 and m_l4["comb"] < 90.0
    print("\n  [GATE] Pre-registered decision (3-seed mean comb, Italian-decomp primary):")
    print(f"         Dante = {summ['dante'][0]:.1f}±{summ['dante'][1]:.1f}% | Pliny = {summ['pliny'][0]:.1f}±{summ['pliny'][1]:.1f}% | min = {lo:.1f}% -> VERDICT = {verdict}")
    print(f"         Decomposition-artifact flag (Pliny PASS under Italian but <90 under Latin-native): {'RAISED' if flag else 'not raised'}")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\n[DONE] ZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED) | Total Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
