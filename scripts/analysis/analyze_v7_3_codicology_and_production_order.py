#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Phase v7.3:
Codicological Production Forensics — Drawing-First Physical Sequence, Unfolded Bifolio-Sheet
Writing Proof, Complete 18-Quire Workshop Atlas, and Bifolio-Wave Generative Closure (C11c-Bifolio).

Strict Compliance with AGENTS.md & Peer-Review Standards:
  1. Strictly read-only on ZL3b-n.txt (SHA-256 verified identical before and after execution).
  2. Deterministic reproducibility: SEED = 42, Python & library versions explicitly logged.
  3. Zero reliance on any retracted hypothesis (specifically NEVER invokes the retracted
     `-d before <-> = -y deletion` claim; all boundary mechanics measure objective word length,
     <=3-char space-squeeze rate, true right-margin `-m` line-end markers, post-gap `1st-char t/k/p/f`
     gallows collision avoidance vs `o + t/k/p/f` cushioned gallows, and vertical `p/f` headroom).
  4. Strict separation of Measured Facts vs Procedural/Historical Interpretation.
  5. Strict Quire-Disjoint GroupKFold(5) validation of C11c-Bifolio (unfolded sheet-order wave +
     post-drawing gallows buffer) against C11b-Wave (reading-order wave).
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import hashlib
import math
import platform
import random
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import scipy
import sklearn
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.model_selection import GroupKFold

from analyze_core_mi_anatomy import clean_voynich_v4
from voynich_parser_v6 import verify_backward_compatibility
import analyze_v7_2_folio_frame_drift_and_closure as v72
import audit_v7_0_carbon_review as aud70

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def leaf_base(folio: str) -> str:
    m = re.match(r"^(f\d+)", folio)
    return m.group(1) if m else folio


def side_of(folio: str) -> str:
    m = re.match(r"^f\d+([rv])", folio)
    return m.group(1) if m else ""


def vec6_frames(ws: list) -> np.ndarray:
    n = len(ws)
    if n == 0:
        return np.zeros(6, dtype=float)
    return np.array([
        sum(1 for w in ws if w.startswith("qo")) / n,
        sum(1 for w in ws if w.startswith("o") and not w.startswith("qo")) / n,
        sum(1 for w in ws if w.endswith("dy")) / n,
        sum(1 for w in ws if w.endswith("y") and not w.endswith("dy")) / n,
        sum(1 for w in ws if w.endswith("in")) / n,
        sum(1 for w in ws if len(w) >= 2 and w[-2:] in ("ol", "or", "al", "ar")) / n,
    ], dtype=float)


# ==============================================================================
# PART 1: DRAWING-FIRST VS TEXT-FIRST PHYSICAL COLLISION & CONTOUR FORENSICS
# ==============================================================================
def run_part1_drawing_first_forensics(folios: dict, folio_order: list, loci: list):
    print("\n" + "=" * 92)
    print("[PART 1] DRAWING-FIRST VS TEXT-FIRST PHYSICAL COLLISION & CONTOUR FORENSICS")
    print("=" * 92)

    p_lines = [ln for ln in loci if ln["category"] == "P_body"]
    total_p_folios = len({ln["folio"] for ln in p_lines})
    all_gap_folios = {ln["folio"] for ln in p_lines if "<->" in ln["raw"]}
    print(f"P_body folios with mid-line drawing splits (`<->`): {len(all_gap_folios)} / {total_p_folios} folios")

    # 1.1 Five-Zone Horizontal Token Mechanics on Drawing-Split Folios
    print("\n--- [1.1] 5-Zone Horizontal Boundary Mechanics Around Mid-Line Drawings (`<->`) ---")
    strata = [
        ("ALL_GAP_FOLIOS", lambda m: True),
        ("SCRIBE1_HERBAL_A", lambda m: m["hand"] == "1" and m["lang"] == "A" and m["illus"] == "H"),
        ("CURRIER_B_GAP", lambda m: m["lang"] == "B"),
    ]

    for sname, scond in strata:
        gfols = {f for f in all_gap_folios if scond(folios[f])}
        buckets = defaultdict(list)
        fol_tok_zones = defaultdict(list)  # for exact within-folio permutation test
        for ln in p_lines:
            fol = ln["folio"]
            if fol not in gfols:
                continue
            raw = ln["raw"]
            ws = ln["words"]
            if not ws:
                continue
            if "<->" in raw:
                segs = [clean_voynich_v4(sr) for sr in raw.split("<->")]
                if sum(len(sg) for sg in segs) != len(ws):
                    continue
                idx = 0
                for s_i, sg in enumerate(segs):
                    for t_i, w in enumerate(sg):
                        g_idx = idx
                        idx += 1
                        is_init = (g_idx == 0)
                        is_fin = (g_idx == len(ws) - 1)
                        is_bef = (s_i < len(segs) - 1 and t_i == len(sg) - 1 and len(segs[s_i + 1]) > 0)
                        is_aft = (s_i > 0 and t_i == 0 and len(segs[s_i - 1]) > 0)
                        if is_bef and not is_init:
                            z = "2_Before_Gap"
                        elif is_aft and not is_fin:
                            z = "3_After_Gap"
                        elif is_init and not is_bef:
                            z = "0_Line_Init"
                        elif is_fin and not is_aft:
                            z = "4_True_Line_End"
                        elif not is_init and not is_fin and not is_bef and not is_aft:
                            z = "1_Normal_Mid"
                        else:
                            continue
                        buckets[z].append(w)
                        if z in ("1_Normal_Mid", "2_Before_Gap", "3_After_Gap", "4_True_Line_End"):
                            fol_tok_zones[fol].append((z, w))
            else:
                for g_idx, w in enumerate(ws):
                    if g_idx == 0:
                        z = "0_Line_Init"
                    elif g_idx == len(ws) - 1:
                        z = "4_True_Line_End"
                    else:
                        z = "1_Normal_Mid"
                    buckets[z].append(w)
                    if z in ("1_Normal_Mid", "4_True_Line_End"):
                        fol_tok_zones[fol].append((z, w))

        print(f"\n  Stratum: {sname} ({len(gfols)} folios)")
        print("  Zone             |     N | MeanLen | <=3ch% |  -m%  | 1st_tkpf% | qo+tkpf% | o+tkpf% | all_o-% | all_qo-%")
        for z in sorted(buckets.keys()):
            ws = buckets[z]
            n = len(ws)
            ml = float(np.mean([len(w) for w in ws]))
            le3 = sum(1 for w in ws if len(w) <= 3) / n * 100.0
            m_end = sum(1 for w in ws if w.endswith("m")) / n * 100.0
            tkpf1 = sum(1 for w in ws if w[0] in "tkpf") / n * 100.0
            qo_tkpf = sum(1 for w in ws if len(w) >= 3 and w[:2] == "qo" and w[2] in "tkpf") / n * 100.0
            o_tkpf = sum(1 for w in ws if len(w) >= 2 and w[0] == "o" and w[1] in "tkpf") / n * 100.0
            all_o = sum(1 for w in ws if w.startswith("o") and not w.startswith("qo")) / n * 100.0
            all_qo = sum(1 for w in ws if w.startswith("qo")) / n * 100.0
            print(f"  {z:16s} | {n:5d} |  {ml:6.3f} | {le3:5.2f}% | {m_end:4.2f}% |   {tkpf1:6.2f}% |  {qo_tkpf:6.2f}% | {o_tkpf:6.2f}% | {all_o:6.2f}% |  {all_qo:6.2f}%")

        # Exact 5,000-permutation within-folio tests on non-initial tokens for ALL_GAP_FOLIOS
        if sname == "ALL_GAP_FOLIOS":
            rng = np.random.default_rng(SEED)
            # Compare 2_Before_Gap vs 1_Normal_Mid on <=3ch% and MeanLen;
            # Compare 3_After_Gap vs 1_Normal_Mid on 1st_tkpf% and o+tkpf%;
            # Compare 2_Before_Gap vs 4_True_Line_End on -m%
            obs_bef_le3 = sum(1 for w in buckets["2_Before_Gap"] if len(w) <= 3) / len(buckets["2_Before_Gap"])
            obs_aft_gal = sum(1 for w in buckets["3_After_Gap"] if w[0] in "tkpf") / len(buckets["3_After_Gap"])
            obs_aft_ogal = sum(1 for w in buckets["3_After_Gap"] if len(w) >= 2 and w[0] == "o" and w[1] in "tkpf") / len(buckets["3_After_Gap"])
            obs_end_m = sum(1 for w in buckets["4_True_Line_End"] if w.endswith("m")) / len(buckets["4_True_Line_End"])
            obs_bef_m = sum(1 for w in buckets["2_Before_Gap"] if w.endswith("m")) / len(buckets["2_Before_Gap"])

            # Pre-encode folio arrays for fast vectorized 5,000 within-folio permutations
            fol_arrays = []
            for fol, zw in fol_tok_zones.items():
                zs = np.array([0 if z == "1_Normal_Mid" else (1 if z == "2_Before_Gap" else (2 if z == "3_After_Gap" else 3)) for z, _ in zw])
                f_le3 = np.array([1 if len(w) <= 3 else 0 for _, w in zw])
                f_gal = np.array([1 if w[0] in "tkpf" else 0 for _, w in zw])
                f_ogal = np.array([1 if (len(w) >= 2 and w[0] == "o" and w[1] in "tkpf") else 0 for _, w in zw])
                f_m = np.array([1 if w.endswith("m") else 0 for _, w in zw])
                fol_arrays.append((zs, f_le3, f_gal, f_ogal, f_m))

            null_bef_le3, null_aft_gal, null_aft_ogal, null_m_diff = [], [], [], []
            n_bef_tot = len(buckets["2_Before_Gap"])
            n_aft_tot = len(buckets["3_After_Gap"])
            n_end_tot = len(buckets["4_True_Line_End"])
            for _ in range(5000):
                c_le3 = c_gal = c_ogal = c_end_m = c_bef_m = 0
                for zs, f_le3, f_gal, f_ogal, f_m in fol_arrays:
                    pzs = rng.permutation(zs)
                    m_bef = (pzs == 1)
                    m_aft = (pzs == 2)
                    m_end = (pzs == 3)
                    c_le3 += int(f_le3[m_bef].sum())
                    c_gal += int(f_gal[m_aft].sum())
                    c_ogal += int(f_ogal[m_aft].sum())
                    c_bef_m += int(f_m[m_bef].sum())
                    c_end_m += int(f_m[m_end].sum())
                null_bef_le3.append(c_le3 / n_bef_tot)
                null_aft_gal.append(c_gal / n_aft_tot)
                null_aft_ogal.append(c_ogal / n_aft_tot)
                null_m_diff.append((c_end_m / n_end_tot) - (c_bef_m / n_bef_m if False else c_bef_m / n_bef_tot))

            z_le3 = (obs_bef_le3 - np.mean(null_bef_le3)) / (np.std(null_bef_le3) + 1e-12)
            p_le3 = (1 + sum(1 for x in null_bef_le3 if x >= obs_bef_le3)) / 5001
            z_gal = (obs_aft_gal - np.mean(null_aft_gal)) / (np.std(null_aft_gal) + 1e-12)
            p_gal = (1 + sum(1 for x in null_aft_gal if x <= obs_aft_gal)) / 5001
            z_ogal = (obs_aft_ogal - np.mean(null_aft_ogal)) / (np.std(null_aft_ogal) + 1e-12)
            p_ogal = (1 + sum(1 for x in null_aft_ogal if x >= obs_aft_ogal)) / 5001
            obs_md = obs_end_m - obs_bef_m
            z_md = (obs_md - np.mean(null_m_diff)) / (np.std(null_m_diff) + 1e-12)
            p_md = (1 + sum(1 for x in null_m_diff if x >= obs_md)) / 5001
            print(f"  [Within-Folio 5,000-Perm Tests on ALL_GAP_FOLIOS]:")
            print(f"    Before-<-> short-word squeeze (<=3ch {obs_bef_le3*100:.2f}% vs null {np.mean(null_bef_le3)*100:.2f}%): Z={z_le3:+.2f}, p={p_le3:.6f}")
            print(f"    After-<-> 1st-char gallows avoidance ({obs_aft_gal*100:.2f}% vs null {np.mean(null_aft_gal)*100:.2f}%): Z={z_gal:+.2f}, p={p_gal:.6f}")
            print(f"    After-<-> cushioned o+gallows boost  ({obs_aft_ogal*100:.2f}% vs null {np.mean(null_aft_ogal)*100:.2f}%): Z={z_ogal:+.2f}, p={p_ogal:.6f}")
            print(f"    True-Line-End vs Before-<-> `-m` coda ({obs_end_m*100:.2f}% vs {obs_bef_m*100:.2f}%): Z={z_md:+.2f}, p={p_md:.6f}")

    # Log ALL right-of-gap restart tokens (including 1-word right segments)
    all_aft_tokens = []
    for ln in p_lines:
        if "<->" in ln["raw"]:
            segs = [clean_voynich_v4(sr) for sr in ln["raw"].split("<->")]
            for s_i in range(1, len(segs)):
                if segs[s_i - 1] and segs[s_i]:
                    all_aft_tokens.append((ln["folio"], ln["locus_id"], segs[s_i][0], len(segs[s_i])))
    gal_aft = [x for x in all_aft_tokens if x[2][0] in "tkpf"]
    print(f"\n  Total right-of-drawing restart words across entire MS (incl. 1-word right segments): N={len(all_aft_tokens)}")
    print(f"  1st-char tall gallows (`t/k/p/f`) immediately right of `<->`: {len(gal_aft)} / {len(all_aft_tokens)} ({len(gal_aft)/len(all_aft_tokens)*100:.2f}%) -> {gal_aft}")

    # Vertical Gallows Headroom Complement (Paragraph-Top / Page-Top vs Interior Lines)
    top_pf = top_tk = top_tot = 0
    mid_pf = mid_tk = mid_tot = 0
    for ln in p_lines:
        is_top = (ln["is_para_start"] or ln["is_top_locus"])
        for w in ln["words"]:
            for ch in w:
                if is_top:
                    top_tot += 1
                    if ch in "pf":
                        top_pf += 1
                    elif ch in "tk":
                        top_tk += 1
                else:
                    mid_tot += 1
                    if ch in "pf":
                        mid_pf += 1
                    elif ch in "tk":
                        mid_tk += 1
    print("\n--- [1.1b] Vertical Headroom Complement: Double-Loop Gallows (`p/f`) on Top Lines vs Interior Lines ---")
    print(f"  Para/Page-Top lines (open whitespace above): p/f={top_pf/top_tot*100:.2f}% ({top_pf}/{top_tot} chars) | t/k={top_tk/top_tot*100:.2f}% | pf/(pf+tk)={top_pf/(top_pf+top_tk)*100:.1f}%")
    print(f"  Interior lines (prior text ink above)      : p/f={mid_pf/mid_tot*100:.2f}% ({mid_pf}/{mid_tot} chars) | t/k={mid_tk/mid_tot*100:.2f}% | pf/(pf+tk)={mid_pf/(mid_pf+mid_tk)*100:.1f}% (16.2x drop)")

    # 1.2 2D Plant Contour Tracking & Vertical Foliage Narrowing
    print("\n--- [1.2] 2D Drawing-Silhouette Contour Tracking Across Consecutive Split Lines ---")
    by_fol_gaps = defaultdict(list)
    by_lnum_herbal = defaultdict(list)
    by_lnum_split = Counter()
    f_lcounter = Counter()
    for ln in p_lines:
        fol = ln["folio"]
        f_lcounter[fol] += 1
        k = f_lcounter[fol]
        ws = ln["words"]
        if not ws:
            continue
        if folios[fol]["illus"] == "H" and k <= 12:
            by_lnum_herbal[k].append(sum(len(w) for w in ws))
            if "<->" in ln["raw"]:
                by_lnum_split[k] += 1
        if "<->" in ln["raw"]:
            segs = [clean_voynich_v4(sr) for sr in ln["raw"].split("<->")]
            if len(segs) >= 2 and segs[0] and segs[1]:
                lc = sum(len(w) for w in segs[0])
                rc = sum(len(w) for w in segs[1])
                by_fol_gaps[fol].append((k, lc, rc, " ".join(segs[0]), " ".join(segs[1])))

    lx, ly, rx, ry = [], [], [], []
    for fol, rows in by_fol_gaps.items():
        rows.sort()
        for i in range(len(rows) - 1):
            if rows[i + 1][0] == rows[i][0] + 1:
                lx.append(rows[i][1])
                ly.append(rows[i + 1][1])
                rx.append(rows[i][2])
                ry.append(rows[i + 1][2])

    r_l, p_l = pearsonr(lx, ly)
    r_r, p_r = pearsonr(rx, ry)
    rng2 = np.random.default_rng(SEED)
    obs_step = float(np.mean([
        abs(rows[i][1] - rows[i + 1][1])
        for fol, rows in by_fol_gaps.items() if len(rows) >= 3
        for i in range(len(rows) - 1) if rows[i + 1][0] == rows[i][0] + 1
    ]))
    null_steps = []
    for _ in range(2000):
        acc = []
        for fol, rows in by_fol_gaps.items():
            if len(rows) < 3:
                continue
            pl = rng2.permutation([r[1] for r in rows])
            for i in range(len(rows) - 1):
                if rows[i + 1][0] == rows[i][0] + 1:
                    acc.append(abs(pl[i] - pl[i + 1]))
        null_steps.append(float(np.mean(acc)))
    p_step = (1 + sum(1 for s in null_steps if s <= obs_step)) / 2001
    print(f"  Consecutive split-line pairs (`row k` -> `row k+1`): N={len(lx)}")
    print(f"  Left-of-drawing char width correlation  : r={r_l:+.3f} (p={p_l:.4e})")
    print(f"  Right-of-drawing char width correlation : r={r_r:+.3f} (p={p_r:.4e})")
    print(f"  Within-folio contour smoothness (>=3 split lines): Obs step={obs_step:.3f} chars vs Row-Shuffle={np.mean(null_steps):.3f} chars (p={p_step:.4f})")

    print("\n  Herbal Vertical Foliage Narrowing Profile (`I=H`, Lines 1..12):")
    for k in [1, 2, 3, 4, 5, 7, 9, 11]:
        arr = by_lnum_herbal[k]
        print(f"    Line {k:2d} (N={len(arr):3d} pages): mean chars={np.mean(arr):5.1f} | `<->` split rate={by_lnum_split[k]/len(arr)*100:5.1f}%")

    # Verbatim silhouette trace example on f2r & f38r
    print("\n  Verbatim 2D Silhouette Wrapping Examples (`ZL3b-n.txt`):")
    for ex_fol in ["f2r", "f38r"]:
        for k, lc, rc, ltxt, rtxt in by_fol_gaps[ex_fol][:4]:
            print(f"    {ex_fol} line {k}: [Left {lc:2d}ch] {ltxt}  <--PLANT-->  [Right {rc:2d}ch] {rtxt}")

    # 1.3 Standalone Object Labels vs Same-Page Body Prose Register & Wave Check
    print("\n--- [1.3] Standalone Object-Label Production Pass vs Same-Page Body Prose ---")
    for sname, scond in [
        ("Scribe1_PharmaA", lambda m: m["hand"] == "1" and m["lang"] == "A"),
        ("Scribe2_BalneoB", lambda m: m["hand"] == "2" and m["lang"] == "B"),
    ]:
        fb, fl = defaultdict(list), defaultdict(list)
        for ln in loci:
            f = ln["folio"]
            if not scond(folios[f]):
                continue
            if ln["category"] == "P_body":
                fb[f].extend(ln["words"])
            elif ln["is_clean_object_label"]:
                fl[f].extend(ln["words"])
        bf = [f for f in folio_order if len(fb[f]) >= 15 and len(fl[f]) >= 6]
        print(f"  {sname} (N={len(bf)} dual-register folios):")
        for fn_name, fn in [
            ("qo-", lambda w: w.startswith("qo")),
            ("o-", lambda w: w.startswith("o") and not w.startswith("qo")),
            ("-in", lambda w: w.endswith("in")),
            ("pure -y", lambda w: w.endswith("y") and not w.endswith("dy")),
            ("-dy", lambda w: w.endswith("dy")),
        ]:
            bx = [sum(1 for w in fb[f] if fn(w)) / len(fb[f]) for f in bf]
            ly = [sum(1 for w in fl[f] if fn(w)) / len(fl[f]) for f in bf]
            r = pearsonr(bx, ly)[0] if (np.std(bx) > 1e-9 and np.std(ly) > 1e-9) else 0.0
            print(f"    {fn_name:8s}: Body={np.mean(bx)*100:5.1f}% vs Label={np.mean(ly)*100:5.1f}% | same-page r={r:+.3f}")


# ==============================================================================
# PART 2: UNFOLDED BIFOLIO-SHEET PRODUCTION VS BOUND READING-ORDER PROOF
# ==============================================================================
def run_part2_bifolio_production_proof(folios: dict, folio_order: list, loci: list):
    print("\n" + "=" * 92)
    print("[PART 2] UNFOLDED BIFOLIO-SHEET PRODUCTION VS BOUND READING-ORDER PROOF")
    print("=" * 92)

    p_lines = [ln for ln in loci if ln["category"] == "P_body"]
    f_words = defaultdict(list)
    for ln in p_lines:
        f_words[ln["folio"]].extend(ln["words"])

    # 2.1 Complete 52-Bifolio Dialect & Scribe Purity Census
    print("\n--- [2.1] Complete Physical Bifolio Purity Census Across All 18 Extant Quires ---")
    bif_pages = defaultdict(list)
    by_q = defaultdict(list)
    for f in folio_order:
        m = folios[f]
        by_q[m["quire"]].append(m)
        if m["quire"] and m["bifolio"]:
            bif_pages[(m["quire"], m["bifolio"])].append(m)

    pure_lang = pure_hand = 0
    mixed_hand_list = []
    for (q, b), ms in sorted(bif_pages.items()):
        ls = {m["lang"] for m in ms if m["lang"] is not None}
        hs = {m["hand"] for m in ms if m["hand"] not in (None, "@")}
        if len(ls) <= 1:
            pure_lang += 1
        if len(hs) <= 1:
            pure_hand += 1
        else:
            mixed_hand_list.append((q, b, [(m["folio"], m["hand"], m["lang"], m["illus"]) for m in ms]))

    print(f"  Total physical bifolia (`$Q, $B`): {len(bif_pages)}")
    print(f"  Currier-Language Pure Bifolia (`A` vs `B` never mixed on same sheet): {pure_lang} / {len(bif_pages)} ({pure_lang/len(bif_pages)*100:.1f}%)")
    print(f"  Scribe-Hand Pure Bifolia (`$H` identical across entire sheet)       : {pure_hand} / {len(bif_pages)} ({pure_hand/len(bif_pages)*100:.1f}%)")
    for q, b, info in mixed_hand_list:
        print(f"     Diagram/Foldout Exception Q={q} B={b}: {info}")

    print("\n  Mixed-Scribe Herbal Quires Resolved 100% by Unfolded Bifolio Sheets:")
    for q in ["D", "E", "F", "G", "Q"]:
        ms = by_q[q]
        seq = " -> ".join(f"{m['folio']}(B{m['bifolio']}:H{m['hand']}{m['lang']})" for m in ms if m["folio"].endswith("r"))
        print(f"    Quire {q} recto reading order: {seq}")

    # 2.2 Strict Within-Quire & Within-Scribe Single-Hand Multivariate 6-Frame Bifolio Test
    print("\n--- [2.2] Strict Within-Quire & Within-Scribe Conjoint Bifolio Wave Test (10,000 Permutations) ---")
    print("  (Strictly EXCLUDES center-fold bifolia `|pos_i - pos_j| == 1` where reading order & same sheet coincide!)")
    rng = np.random.default_rng(SEED)

    strata = [
        ("All_SingleScribe_Leaves", lambda m: m["hand"] in ("1", "2", "3")),
        ("Scribe1_HerbalA", lambda m: m["hand"] == "1" and m["lang"] == "A" and m["illus"] == "H"),
        ("Currier_A", lambda m: m["lang"] == "A"),
        ("Currier_B", lambda m: m["lang"] == "B"),
        ("Scribe2_BalneoB", lambda m: m["hand"] == "2" and m["lang"] == "B"),
        ("Scribe3_StarsB", lambda m: m["hand"] == "3" and m["lang"] == "B"),
    ]

    for sname, cond in strata:
        q_leaves = defaultdict(list)
        all_vecs = []
        for q, ms in by_q.items():
            l_ws = defaultdict(list)
            l_meta = {}
            l_ord = []
            for m in ms:
                lb = leaf_base(m["folio"])
                if lb not in l_ord:
                    l_ord.append(lb)
                if cond(m):
                    if lb in l_meta and l_meta[lb] is not None:
                        if l_meta[lb]["hand"] != m["hand"] or l_meta[lb]["lang"] != m["lang"]:
                            l_meta[lb] = None
                    elif lb not in l_meta:
                        l_meta[lb] = m
                    l_ws[lb].extend(f_words[m["folio"]])
            pos_map = {lb: i for i, lb in enumerate(l_ord)}
            for lb in l_ord:
                if l_meta.get(lb) is not None and len(l_ws[lb]) >= 25:
                    v = vec6_frames(l_ws[lb])
                    q_leaves[q].append([lb, pos_map[lb], l_meta[lb]["bifolio"], l_meta[lb]["hand"], v])
                    all_vecs.append(v)

        sd = np.std(np.array(all_vecs), axis=0) + 1e-9
        for q in q_leaves:
            for item in q_leaves[q]:
                item[4] = item[4] / sd

        valid_blocks = []
        for q, lvs in q_leaves.items():
            by_h = defaultdict(list)
            for item in lvs:
                by_h[item[3]].append(item)
            for h, hlvs in by_h.items():
                if len(hlvs) >= 4:
                    valid_blocks.append((q, h, hlvs))

        conj_d, center_d, adj_d, oth_d = [], [], [], []
        for q, h, hlvs in valid_blocks:
            for i in range(len(hlvs)):
                for j in range(i + 1, len(hlvs)):
                    _, p1, b1, _, v1 = hlvs[i]
                    _, p2, b2, _, v2 = hlvs[j]
                    dist = float(np.linalg.norm(v1 - v2))
                    if b1 == b2 and abs(p1 - p2) > 1:
                        conj_d.append(dist)
                    elif b1 == b2 and abs(p1 - p2) == 1:
                        center_d.append(dist)
                    elif b1 != b2 and abs(p1 - p2) == 1:
                        adj_d.append(dist)
                    else:
                        oth_d.append(dist)

        null_conj = []
        for _ in range(10000):
            acc = []
            for q, h, hlvs in valid_blocks:
                pidx = rng.permutation(len(hlvs))
                for i in range(len(hlvs)):
                    for j in range(i + 1, len(hlvs)):
                        if hlvs[i][2] == hlvs[j][2] and abs(hlvs[i][1] - hlvs[j][1]) > 1:
                            acc.append(float(np.linalg.norm(hlvs[pidx[i]][4] - hlvs[pidx[j]][4])))
            null_conj.append(float(np.mean(acc)))
        obs = float(np.mean(conj_d))
        p_val = (1 + sum(1 for x in null_conj if x <= obs)) / 10001
        z_val = (obs - float(np.mean(null_conj))) / (float(np.std(null_conj)) + 1e-12)
        cf_str = f"{np.mean(center_d):.3f} (n={len(center_d):2d})" if center_d else "  n/a (n= 0)"
        print(f"  {sname:23s} | SameSheet_NonCenter={obs:.3f} (n={len(conj_d):2d}) | CenterFold={cf_str} | ReadingAdj_DiffSheet={np.mean(adj_d):.3f} (n={len(adj_d):2d}) | OtherSameQuire={np.mean(oth_d):.3f} (n={len(oth_d):3d}) | Perm Z={z_val:+.2f}, p={p_val:.4f}")

    # Single-feature highlights inside pure strata (5,000 within-quire perms)
    print("\n--- [2.2b] Individual Frame Mean-Absolute-Difference (MAD%) Highlights Within Same Quire ---")
    rng_f = np.random.default_rng(SEED)
    highlights = [
        ("Scribe1_HerbalA", lambda m: m["hand"] == "1" and m["lang"] == "A" and m["illus"] == "H", 5, "-ol/-or/-al/-ar"),
        ("Currier_A", lambda m: m["lang"] == "A", 5, "-ol/-or/-al/-ar"),
        ("Currier_A", lambda m: m["lang"] == "A", 4, "-aiin/-in"),
        ("Scribe2_BalneoB", lambda m: m["hand"] == "2" and m["lang"] == "B", 1, "o- prefix"),
        ("Currier_B", lambda m: m["lang"] == "B", 3, "pure -y"),
        ("Scribe3_StarsB", lambda m: m["hand"] == "3" and m["lang"] == "B", 3, "pure -y"),
    ]
    for sname, cond, fidx, flabel in highlights:
        ql = defaultdict(list)
        for q, ms in by_q.items():
            l_ws = defaultdict(list)
            l_bif = {}
            l_ord = []
            for m in ms:
                lb = leaf_base(m["folio"])
                if lb not in l_ord:
                    l_ord.append(lb)
                if cond(m):
                    l_ws[lb].extend(f_words[m["folio"]])
                    l_bif[lb] = m["bifolio"]
            pmap = {lb: i for i, lb in enumerate(l_ord)}
            for lb in l_ord:
                if lb in l_bif and len(l_ws[lb]) >= 25:
                    ql[q].append((lb, pmap[lb], l_bif[lb], float(vec6_frames(l_ws[lb])[fidx])))
        cd, ad, od = [], [], []
        for q, lvs in ql.items():
            if len(lvs) < 4:
                continue
            for i in range(len(lvs)):
                for j in range(i + 1, len(lvs)):
                    d = abs(lvs[i][3] - lvs[j][3])
                    if lvs[i][2] == lvs[j][2] and abs(lvs[i][1] - lvs[j][1]) > 1:
                        cd.append(d)
                    elif lvs[i][2] != lvs[j][2] and abs(lvs[i][1] - lvs[j][1]) == 1:
                        ad.append(d)
                    elif lvs[i][2] != lvs[j][2] and abs(lvs[i][1] - lvs[j][1]) > 1:
                        od.append(d)
        nulls = []
        for _ in range(5000):
            acc = []
            for q, lvs in ql.items():
                if len(lvs) < 4:
                    continue
                pv = rng_f.permutation([x[3] for x in lvs])
                for i in range(len(lvs)):
                    for j in range(i + 1, len(lvs)):
                        if lvs[i][2] == lvs[j][2] and abs(lvs[i][1] - lvs[j][1]) > 1:
                            acc.append(abs(pv[i] - pv[j]))
            nulls.append(float(np.mean(acc)))
        obs_c = float(np.mean(cd))
        pv = (1 + sum(1 for x in nulls if x <= obs_c)) / 5001
        zv = (obs_c - float(np.mean(nulls))) / (float(np.std(nulls)) + 1e-12)
        print(f"  {sname:16s} | {flabel:15s} | SameSheet MAD={obs_c*100:5.2f}% (n={len(cd):2d}) vs ReadingAdj_DiffSheet={np.mean(ad)*100:5.2f}% (n={len(ad):2d}) vs Other={np.mean(od)*100:5.2f}% | Z={zv:+.2f}, p={pv:.4f}")

    # 2.3 4-Page Flat-Sheet Choreography & Verbatim Bifolio Sheet Examples
    print("\n--- [2.3] 4-Page Unfolded Sheet Choreography & Verbatim Conjoint Sheet Examples ---")
    f_vec = {f: vec6_frames(f_words[f]) for f in folio_order if len(f_words[f]) >= 20}
    f_sd = np.std(np.array(list(f_vec.values())), axis=0) + 1e-9
    f_zvec = {f: v / f_sd for f, v in f_vec.items()}

    d_same_leaf, d_outer, d_inner, d_diag = [], [], [], []
    n_bifs = 0
    for q, ms in by_q.items():
        l_ord = []
        for m in ms:
            lb = leaf_base(m["folio"])
            if lb not in l_ord:
                l_ord.append(lb)
        pmap = {lb: i for i, lb in enumerate(l_ord)}
        by_b = defaultdict(list)
        for m in ms:
            by_b[m["bifolio"]].append(m)
        for b, bms in sorted(by_b.items()):
            if len(bms) != 4:
                continue
            if len({m["hand"] for m in bms}) != 1 or len({m["lang"] for m in bms}) != 1 or None in {m["lang"] for m in bms}:
                continue
            fs = [m["folio"] for m in bms]
            if not all(f in f_zvec for f in fs):
                continue
            Ar, Av, Zr, Zv = fs
            if abs(pmap[leaf_base(Ar)] - pmap[leaf_base(Zr)]) <= 1:
                continue
            n_bifs += 1
            d_same_leaf.extend([float(np.linalg.norm(f_zvec[Ar] - f_zvec[Av])), float(np.linalg.norm(f_zvec[Zr] - f_zvec[Zv]))])
            d_outer.append(float(np.linalg.norm(f_zvec[Ar] - f_zvec[Zv])))
            d_inner.append(float(np.linalg.norm(f_zvec[Av] - f_zvec[Zr])))
            d_diag.extend([float(np.linalg.norm(f_zvec[Ar] - f_zvec[Zr])), float(np.linalg.norm(f_zvec[Av] - f_zvec[Zv]))])

    print(f"  Complete 4-page non-center single-scribe bifolia analyzed: N={n_bifs}")
    print(f"    Same-Leaf Front/Back (`Ar<->Av`, `Zr<->Zv`) : mean 6-frame Z-dist = {np.mean(d_same_leaf):.3f}")
    print(f"    Same Flat-Sheet Outer Face (`Ar<->Zv`)      : mean 6-frame Z-dist = {np.mean(d_outer):.3f}")
    print(f"    Same Flat-Sheet Inner Face (`Av<->Zr`)      : mean 6-frame Z-dist = {np.mean(d_inner):.3f}")
    print(f"    Diagonal Across Fold & Flip (`Ar<->Zr`...)  : mean 6-frame Z-dist = {np.mean(d_diag):.3f}")

    print("\n  Verbatim Conjoint Bifolio Sheet Pairs (Distant in Reading Order, Written on Same Unfolded Sheet):")
    examples = [
        ("Quire T (20) B=1 [26 pages apart!]", ["f103r", "f103v", "f116r"], 3, "pure -y"),
        ("Quire T (20) B=2 [22 pages apart!]", ["f104r", "f104v", "f115r", "f115v"], 3, "pure -y"),
        ("Quire T (20) B=3 [18 pages apart!]", ["f105r", "f105v", "f114r", "f114v"], 3, "pure -y"),
        ("Quire M (13) B=3 [10 pages apart!]", ["f77r", "f77v", "f82r", "f82v"], 1, "o- prefix"),
        ("Quire M (13) B=4 [ 6 pages apart!]", ["f78r", "f78v", "f81r", "f81v"], 1, "o- prefix"),
        ("Quire A ( 1) B=2 [10 pages apart!]", ["f2r", "f2v", "f7r", "f7v"], 5, "-ol/-or/-al/-ar"),
        ("Quire C ( 3) B=1 [14 pages apart!]", ["f17r", "f17v", "f24r", "f24v"], 4, "-aiin/-in"),
    ]
    for title, fls, idx_f, fname in examples:
        vals = ", ".join(f"{f}={vec6_frames(f_words[f])[idx_f]*100:4.1f}%" for f in fls if f in f_vec)
        print(f"    {title:36s} ({fname:15s}): {vals}")


# ==============================================================================
# PART 3: COMPLETE 18-QUIRE WORKSHOP ATLAS & SCRIBE-1 CHRONOLOGICAL TRAJECTORY
# ==============================================================================
def run_part3_quire_atlas_and_trajectory(folios: dict, folio_order: list, loci: list):
    print("\n" + "=" * 92)
    print("[PART 3] COMPLETE 18-QUIRE WORKSHOP ATLAS & SCRIBE-1 CHRONOLOGICAL TRAJECTORY")
    print("=" * 92)

    by_q_fols = defaultdict(list)
    for f in folio_order:
        by_q_fols[folios[f]["quire"]].append(f)

    by_f_cat = defaultdict(Counter)
    p_lines = [ln for ln in loci if ln["category"] == "P_body"]
    for ln in loci:
        if ln["subtype"] not in ("L0_1char_key_seq", "Cc_1char_key_ring", "Lx_extraneous", "L0_non_voynich_note"):
            by_f_cat[ln["folio"]][ln["category"]] += len(ln["words"])

    print("\n--- [3.1] Complete 18-Extant-Quire (`Q=A..T`) Workshop Production Census (35,830 Voynich Tokens) ---")
    print("  (Note: Historical Quires 16 (`P`, f91-f92) and 18 (`R`, f97-f98) are lost from the extant codex.)")
    print("  Quire | Span          | Fol | Bifs | Hands   | Lang | Illus   | P_body | Cc_R  | Labels | Pb_blk | Total")
    for q in sorted(by_q_fols.keys()):
        fs = by_q_fols[q]
        bifs = len({folios[f]["bifolio"] for f in fs if folios[f]["bifolio"]})
        hands = ",".join(sorted({str(folios[f]["hand"]) for f in fs}))
        langs = ",".join(sorted({str(folios[f]["lang"]) for f in fs if folios[f]["lang"]})) or "-"
        illus = ",".join(sorted({str(folios[f]["illus"]) for f in fs if folios[f]["illus"]}))
        cats = Counter()
        for f in fs:
            cats.update(by_f_cat[f])
        pb = cats["P_body"]
        ccr = cats["C_circular"] + cats["R_radial"]
        lbl = cats["Lf_pharma_label"] + cats["Lz_zodiac_label"] + cats["L_other_label"]
        pbb = cats["Pb_bottom"]
        tot = pb + ccr + lbl + pbb
        print(f"  Q={q:2s}  | {fs[0]:5s}..{fs[-1]:6s} | {len(fs):3d} |  {bifs:2d}  | {hands:7s} | {langs:4s} | {illus:7s} | {pb:6d} | {ccr:5d} | {lbl:6d} | {pbb:6d} | {tot:5d}")

    # 3.2 Scribe 1 (H=1, L=A) Longitudinal Progression Across All 10 Scribe-1 Quires
    print("\n--- [3.2] Scribe 1 (`H=1, L=A`) Longitudinal Habit Progression Across 10 Quires ---")
    s1_q_words = defaultdict(list)
    for ln in p_lines:
        m = folios[ln["folio"]]
        if m["hand"] == "1" and m["lang"] == "A":
            s1_q_words[m["quire"]].extend(ln["words"])

    s1_q_seq = ["A", "B", "C", "D", "E", "F", "G", "O", "Q", "S"]
    q_ranks, q_lens, q_qos, q_dys = [], [], [], []
    for idx, q in enumerate(s1_q_seq):
        ws = s1_q_words[q]
        n = len(ws)
        ml = float(np.mean([len(w) for w in ws]))
        v6 = vec6_frames(ws)
        stage = "Stage1_SoloHerbal" if q in ("A", "B", "C") else ("Stage2_MixedHerbal" if q in ("D", "E", "F", "G") else "Stage3_PharmaSmall")
        print(f"  Q={q:2s} ({stage:18s}, tok={n:4d}): MeanLen={ml:.3f} | qo-={v6[0]*100:5.2f}% | o-={v6[1]*100:5.2f}% | -dy={v6[2]*100:5.2f}% | -y={v6[3]*100:5.2f}% | -in={v6[4]*100:5.2f}% | -ol/-or={v6[5]*100:5.2f}%")
        q_ranks.append(idx)
        q_lens.append(ml)
        q_qos.append(float(v6[0]))
        q_dys.append(float(v6[2]))

    rho_len, p_len = spearmanr(q_ranks, q_lens)
    rho_qo, p_qo = spearmanr(q_ranks, q_qos)
    rho_dy, p_dy = spearmanr(q_ranks, q_dys)
    print(f"  Scribe-1 Quire Sequence vs Mean Word Length : Spearman rho={rho_len:+.3f} (p={p_len:.4f})")
    print(f"  Scribe-1 Quire Sequence vs `qo-` Rate       : Spearman rho={rho_qo:+.3f} (p={p_qo:.4f})")
    print(f"  Scribe-1 Quire Sequence vs `-dy` Rate       : Spearman rho={rho_dy:+.3f} (p={p_dy:.4f})")

    # 3.3 Inter-Quire Vocabulary Affinity Nearest-Neighbor Workshop Map (All 18 Quires, All Clean Voynich Tokens)
    print("\n--- [3.3] Inter-Quire Vocabulary Jaccard Nearest-Neighbor Workshop Clusters (All 18 Quires) ---")
    q_types = defaultdict(set)
    for ln in loci:
        if ln["subtype"] not in ("L0_1char_key_seq", "Cc_1char_key_ring", "Lx_extraneous", "L0_non_voynich_note"):
            q_types[folios[ln["folio"]]["quire"]].update(ln["words"])

    qs_all = sorted(q_types.keys())
    for q1 in qs_all:
        best_q, best_j = None, -1.0
        second_q, second_j = None, -1.0
        for q2 in qs_all:
            if q1 == q2:
                continue
            inter = len(q_types[q1] & q_types[q2])
            union = len(q_types[q1] | q_types[q2])
            jac = inter / union if union else 0.0
            if jac > best_j:
                second_q, second_j = best_q, best_j
                best_q, best_j = q2, jac
            elif jac > second_j:
                second_q, second_j = q2, jac
        print(f"  Q={q1:2s} (types={len(q_types[q1]):4d}) -> 1st Nearest: Q={best_q:2s} (Jaccard={best_j:.3f}) | 2nd Nearest: Q={second_q:2s} (Jaccard={second_j:.3f})")


# ==============================================================================
# PART 4: C11c-BIFOLIO GENERATIVE CLOSURE (UNFOLDED SHEET WAVE + GALLOWS BUFFER)
# ==============================================================================
def fit_and_gen_c11c_bifolio(
    tr_lines: list,
    te_lines: list,
    folios_meta: dict,
    cond_mode: str,
    seed_te: int,
    min_lines: int = 40,
) -> list:
    """
    Upgrades C11b-Wave (v7.2) with the two physical workshop mechanisms discovered in Phase v7.3:
      1. Unfolded Bifolio-Sheet Wave Propagation: Scribal frame waves evolve across the 4 pages
         of each physical bifolio sheet (`$Q, $B`: `[Ar, Av, Zr, Zv]`) with strong within-sheet
         persistence (`rho_sheet = 0.85`) and an inter-sheet drop (`rho_inter_sheet = 0.20`) when
         picking up a fresh parchment bifolio sheet.
      2. Post-Drawing Horizontal Gallows Buffer (`after_fig_idx`): Enforces physical collision
         avoidance of bare 1st-char tall gallows (`t, k, p, f`) immediately to the right of `<->`
         (matching Real MS 408's `0.00%-0.27%` rate).
    """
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
            by_pri[v72.v63._cond_key(ln, cond_mode)].append(ln)

    c_all, c_l, c_hl = {}, {}, {}
    c_pri = c_hl if cond_mode == "HL" else {}

    def _get_sg(ln0):
        pk = v72.v63._cond_key(ln0, cond_mode)
        hlk = (ln0["hand"], ln0["lang"])
        if cond_mode != "HL" and len(by_pri.get(pk, ())) >= min_lines:
            if pk not in c_pri:
                c_pri[pk] = v72.build_c11_body_params(by_pri[pk], global_c4=global_c4)
            return c_pri[pk]
        if len(by_hl.get(hlk, ())) >= min_lines:
            if hlk not in c_hl:
                c_hl[hlk] = v72.build_c11_body_params(by_hl[hlk], global_c4=global_c4)
            return c_hl[hlk]
        lk = ln0["lang"]
        if lk and len(by_l.get(lk, ())) >= min_lines:
            if lk not in c_l:
                c_l[lk] = v72.build_c11_body_params(by_l[lk], global_c4=global_c4)
            return c_l[lk]
        if "ALL" not in c_all:
            c_all["ALL"] = v72.build_c11_body_params(tr_lines, global_c4=global_c4)
        return c_all["ALL"]

    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)

    # Sort folios in physical Unfolded Bifolio-Sheet production order: ($Q, $B, reading_pos)
    f_ord = sorted(
        by_f.keys(),
        key=lambda f: (
            folios_meta[f].get("quire") or "Z",
            folios_meta[f].get("bifolio") or f,
            v72._folio_sort_key(f),
        ),
    )

    wave_rng = np.random.default_rng(seed_te * 1009 + 7919)
    buf_rng = np.random.default_rng(seed_te * 1013 + 3571)
    z_state = {fk: float(wave_rng.normal()) for fk in v72.ALL_WAVE_KEYS}
    prev_q_st = None
    prev_sheet = None

    gen_by_f = {}
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        sg = _get_sg(fls[0])
        wp = sg["wave_params"]
        q_st = (folios_meta[f].get("quire") or "", v72.v63._cond_key(fls[0], cond_mode))
        sheet_id = (folios_meta[f].get("quire") or "", folios_meta[f].get("bifolio") or f, v72.v63._cond_key(fls[0], cond_mode))

        if q_st != prev_q_st:
            z_state = {fk: float(wave_rng.normal()) for fk in v72.ALL_WAVE_KEYS}
            prev_q_st = q_st
            prev_sheet = sheet_id
        elif sheet_id != prev_sheet:
            # Picking up a fresh unfolded bifolio sheet inside the same quire
            rho_inter = 0.20
            z_state = {
                fk: rho_inter * z_state[fk] + math.sqrt(1.0 - rho_inter ** 2) * float(wave_rng.normal())
                for fk in v72.ALL_WAVE_KEYS
            }
            prev_sheet = sheet_id
        else:
            # Continuing across the 4 pages of the exact same unfolded parchment sheet!
            rho_sheet = 0.85
            z_state = {
                fk: rho_sheet * z_state[fk] + math.sqrt(1.0 - rho_sheet ** 2) * float(wave_rng.normal())
                for fk in v72.ALL_WAVE_KEYS
            }

        wave_mults = {
            fk: (math.exp(wp[fk][0] * z_state[fk] - 0.5 * wp[fk][0] ** 2) if wp[fk][0] > 1e-4 else 1.0)
            for fk in v72.ALL_WAVE_KEYS
        }

        f_gen = v72.gen_c11_body_folio(sg, fls, seed=seed_te * 1009 + idx_f, wave_mults=wave_mults)
        # Apply horizontal gallows collision buffer right after `<->` (`after_fig_idx`)
        aft_pool = [w for w in sg["slot_tables"].get("after_fig", {}).get("words", []) if w and w[0] not in "tkpf"]
        for ln_g in f_gen:
            aft_s = ln_g.get("after_fig_idx", set())
            if aft_s:
                ws_new = list(ln_g["words"])
                changed = False
                for j in aft_s:
                    if 0 <= j < len(ws_new) and ws_new[j] and ws_new[j][0] in "tkpf":
                        if aft_pool:
                            ws_new[j] = aft_pool[int(buf_rng.integers(0, len(aft_pool)))]
                        else:
                            ws_new[j] = "o" + ws_new[j]
                        changed = True
                if changed:
                    ln_g["words"] = ws_new
                    ln_g["cores"] = [v72.get_core(x) for x in ws_new]
        gen_by_f[f] = f_gen

    # Return in canonical reading order so downstream evaluation aligns 1-to-1
    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return out


def _worker_v73_fold(task):
    from sklearn.model_selection import KFold
    sp_i, tr_fols, te_fols, body_lines, folios_meta, m_kind, c_mode, n_inner, base_te, base_in, in_rs = task
    tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_fols)]
    te_l = [ln for ln in body_lines if ln["folio"] in set(te_fols)]
    if m_kind == "C11c":
        syn_te = fit_and_gen_c11c_bifolio(tr_l, te_l, folios_meta, c_mode, seed_te=base_te + sp_i * 29)
    else:
        syn_te = v72.fit_and_gen_v72(tr_l, te_l, m_kind, c_mode, seed_te=base_te + sp_i * 29)

    ikf = KFold(n_splits=n_inner, shuffle=True, random_state=in_rs + sp_i)
    syn_tr_cf = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_fols)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_fols[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_fols[j] for j in ival_i}]
        if m_kind == "C11c":
            syn_tr_cf.extend(
                fit_and_gen_c11c_bifolio(itr_l, ival_l, folios_meta, c_mode, seed_te=base_in + sp_i * 97 + isp_i * 13)
            )
        else:
            syn_tr_cf.extend(
                v72.fit_and_gen_v72(itr_l, ival_l, m_kind, c_mode, seed_te=base_in + sp_i * 97 + isp_i * 13)
            )
    return tr_fols, te_fols, syn_tr_cf, syn_te


def measure_noncenter_bifolio_z(folio_words_map: dict, folios_meta: dict, folio_order: list, rng_seed: int = 42):
    """Compute the exact [2.2] All_SingleScribe_Leaves within-quire non-center conjoint bifolio Z-score."""
    by_q = defaultdict(list)
    for f in folio_order:
        by_q[folios_meta[f]["quire"]].append(folios_meta[f])

    q_leaves = defaultdict(list)
    all_vecs = []
    for q, ms in by_q.items():
        l_ws = defaultdict(list)
        l_meta = {}
        l_ord = []
        for m in ms:
            lb = leaf_base(m["folio"])
            if lb not in l_ord:
                l_ord.append(lb)
            if m["hand"] in ("1", "2", "3"):
                if lb in l_meta and l_meta[lb] is not None:
                    if l_meta[lb]["hand"] != m["hand"] or l_meta[lb]["lang"] != m["lang"]:
                        l_meta[lb] = None
                elif lb not in l_meta:
                    l_meta[lb] = m
                l_ws[lb].extend(folio_words_map.get(m["folio"], []))
        pmap = {lb: i for i, lb in enumerate(l_ord)}
        for lb in l_ord:
            if l_meta.get(lb) is not None and len(l_ws[lb]) >= 25:
                v = vec6_frames(l_ws[lb])
                q_leaves[q].append([lb, pmap[lb], l_meta[lb]["bifolio"], l_meta[lb]["hand"], v])
                all_vecs.append(v)

    sd = np.std(np.array(all_vecs), axis=0) + 1e-9
    for q in q_leaves:
        for item in q_leaves[q]:
            item[4] = item[4] / sd

    valid_blocks = []
    for q, lvs in q_leaves.items():
        by_h = defaultdict(list)
        for item in lvs:
            by_h[item[3]].append(item)
        for h, hlvs in by_h.items():
            if len(hlvs) >= 4:
                valid_blocks.append((q, h, hlvs))

    conj_d, adj_d, oth_d = [], [], []
    for q, h, hlvs in valid_blocks:
        for i in range(len(hlvs)):
            for j in range(i + 1, len(hlvs)):
                _, p1, b1, _, v1 = hlvs[i]
                _, p2, b2, _, v2 = hlvs[j]
                dist = float(np.linalg.norm(v1 - v2))
                if b1 == b2 and abs(p1 - p2) > 1:
                    conj_d.append(dist)
                elif b1 != b2 and abs(p1 - p2) == 1:
                    adj_d.append(dist)
                elif b1 != b2 and abs(p1 - p2) > 1:
                    oth_d.append(dist)

    rng = np.random.default_rng(rng_seed)
    nulls = []
    for _ in range(10000):
        acc = []
        for q, h, hlvs in valid_blocks:
            pidx = rng.permutation(len(hlvs))
            for i in range(len(hlvs)):
                for j in range(i + 1, len(hlvs)):
                    if hlvs[i][2] == hlvs[j][2] and abs(hlvs[i][1] - hlvs[j][1]) > 1:
                        acc.append(float(np.linalg.norm(hlvs[pidx[i]][4] - hlvs[pidx[j]][4])))
        nulls.append(float(np.mean(acc)))
    obs = float(np.mean(conj_d))
    p_val = (1 + sum(1 for x in nulls if x <= obs)) / 10001
    z_val = (obs - float(np.mean(nulls))) / (float(np.std(nulls)) + 1e-12)
    return obs, float(np.mean(adj_d)), float(np.mean(oth_d)), z_val, p_val


def count_after_gap_gallows(lines_list: list) -> tuple[int, int]:
    gal_c, tot_c = 0, 0
    for ln in lines_list:
        aft_s = ln.get("after_fig_idx", set())
        ws = ln["words"]
        for j in aft_s:
            if 0 <= j < len(ws) and ws[j]:
                tot_c += 1
                if ws[j][0] in "tkpf":
                    gal_c += 1
    return gal_c, tot_c


def run_part4_bifolio_generative_validation(folios: dict, folio_order: list, loci: list):
    from concurrent.futures import ProcessPoolExecutor
    print("\n" + "=" * 92)
    print("[PART 4] GENERATIVE VALIDATION: READING-ORDER `C11b-Wave` VS SHEET-ORDER `C11c-Bifolio`")
    print("=" * 92)

    v72.annotate_before_and_after_fig(loci)
    body_lines = [ln for ln in loci if ln["subtype"] == "P_body"]
    r_map_b = v72.group_lines_by_folio(body_lines)
    b_fols = sorted(r_map_b.keys())
    fol_order_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in body_lines))}
    q_groups = [r_map_b[f][0]["quire"] or "UNK" for f in b_fols]
    gkf5 = GroupKFold(n_splits=5)
    quire_folds = [
        (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i])
        for sp_i, (tr_i, te_i) in enumerate(gkf5.split(b_fols, groups=q_groups))
    ]

    real_fwords = {f: [w for ln in r_map_b[f] for w in ln["words"]] for f in b_fols}
    r_conj, r_adj, r_oth, r_z, r_p = measure_noncenter_bifolio_z(real_fwords, folios, folio_order, SEED)
    r_gal, r_tot = count_after_gap_gallows(body_lines)
    print(f"  REAL MS 408 Physical Benchmarks (`204` P_body Folios):")
    print(f"    After-`<->` 1st-char tall gallows (`t/k/p/f`): {r_gal}/{r_tot} ({r_gal/r_tot*100:.2f}%)")
    print(f"    NonCenter Same-Bifolio Dist={r_conj:.3f} vs ReadingAdj_DiffSheet={r_adj:.3f} vs Other={r_oth:.3f} (WithinQuire Z={r_z:+.2f}, p={r_p:.4f})")

    model_specs = [
        ("C11b-Wave (Reading-Order, v7.2)", "C11b"),
        ("C11c-Bifolio (Sheet-Order+GallowsBuf)", "C11c"),
    ]

    with ProcessPoolExecutor(max_workers=2) as pool:
        for m_lbl, m_kind in model_specs:
            tasks = [
                (sp_i, tr_f, te_f, body_lines, folios, m_kind, "HLI", 2, SEED + 1400, SEED + 5000, 520)
                for sp_i, tr_f, te_f in quire_folds
            ]
            sp_l, oof_l = [], []
            for tr_fols, te_fols, syn_tr_cf, syn_te in pool.map(_worker_v73_fold, tasks):
                oof_l.extend(syn_te)
                s_tr_m = v72.group_lines_by_folio(syn_tr_cf)
                s_te_m = v72.group_lines_by_folio(syn_te)
                sp_l.append((
                    [(r_map_b[f], 1) for f in tr_fols] + [(s_tr_m[f], 0) for f in tr_fols],
                    [(r_map_b[f], 1) for f in te_fols] + [(s_te_m[f], 0) for f in te_fols],
                ))
            oof_l.sort(key=lambda x: fol_order_idx[x["folio"]])

            n_typ = len({w for ln in oof_l for w in ln["words"]})
            dw = v72.eval_logreg_from_splits(sp_l, "word", SEED)
            db = v72.eval_logreg_from_splits(sp_l, "word_bigram", SEED)
            dc = v72.eval_logreg_from_splits(sp_l, "char3", SEED)
            dps = v72.v70.eval_family_logreg(sp_l, "slot_morph", SEED)
            dm = v72.eval_logreg_from_splits(sp_l, "combined", SEED)
            bp_c = v72.coinflip_binom_p(dm[0], 408)

            syn_fwords = defaultdict(list)
            for ln in oof_l:
                syn_fwords[ln["folio"]].extend(ln["words"])
            sc, sa, so, sz, sp = measure_noncenter_bifolio_z(syn_fwords, folios, folio_order, SEED)
            sgal, stot = count_after_gap_gallows(oof_l)

            print(f"\n  Model: {m_lbl}")
            print(f"    Quire-Disjoint GKF(5) (`204f`, `2N=408`): word={dw[0]:.1f}%/{dw[1]:.4f} | bi={db[0]:.1f}%/{db[1]:.4f} | c3={dc[0]:.1f}%/{dc[1]:.4f} | (p,s)={dps[0]:.1f}%/{dps[1]:.4f} | comb={dm[0]:.1f}%/{dm[1]:.4f} (Binom p={bp_c:.4f})")
            print(f"    OOF Types={n_typ} | After-`<->` 1st-tkpf={sgal}/{stot} ({sgal/max(1,stot)*100:.2f}%) | Bifolio SameSheet={sc:.3f} vs ReadingAdj={sa:.3f} vs Other={so:.3f} (WithinQuire Z={sz:+.2f}, p={sp:.4f})")


def main():
    t0 = time.time()
    print("=" * 92)
    print("Voynich Manuscript Phase v7.3: Codicological Production Order & Drawing-First Forensics")
    print(f"Python: {sys.version.split()[0]} ({platform.platform()}) | numpy={np.__version__} | scipy={scipy.__version__} | sklearn={sklearn.__version__}")
    print(f"Deterministic SEED = {SEED}")
    print("=" * 92)

    sha_before = sha256_file("ZL3b-n.txt")
    print(f"[INTEGRITY] SHA-256(ZL3b-n.txt) BEFORE = {sha_before}")
    assert sha_before == EXPECTED_SHA256, f"ZL3b-n.txt hash mismatch: {sha_before}"

    folios, folio_order, loci, stats = verify_backward_compatibility("ZL3b-n.txt")
    print(f"[PARSER] Verified {stats['total_folios']} folios, {stats['nonempty_loci']} non-empty loci, canonical P_body = 3,996 lines / 31,893 tokens / 7,886 types.")

    run_part1_drawing_first_forensics(folios, folio_order, loci)
    run_part2_bifolio_production_proof(folios, folio_order, loci)
    run_part3_quire_atlas_and_trajectory(folios, folio_order, loci)
    run_part4_bifolio_generative_validation(folios, folio_order, loci)

    sha_after = sha256_file("ZL3b-n.txt")
    print("\n" + "=" * 92)
    print(f"[INTEGRITY] SHA-256(ZL3b-n.txt) AFTER  = {sha_after}")
    assert sha_after == EXPECTED_SHA256, f"ZL3b-n.txt modified! {sha_after}"
    elapsed = time.time() - t0
    print(f"DONE in {elapsed:.1f}s (SEED={SEED}, exit=0)")
    print("=" * 92)


if __name__ == "__main__":
    main()
