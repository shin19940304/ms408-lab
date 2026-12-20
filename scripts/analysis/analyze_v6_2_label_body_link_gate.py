#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Phase v6.2 Decision Gate:
Label-vs-Body Referential Link & Part-of-Speech Differentiation Gate
(Tests A, B, and C benchmarked against leak-free C8-H OOF & stratified controls).

Implements Stage 3 (v6.2) of roadmap_v6_content_identification.md, incorporating all
methodological requirements from Carbon Peer Review (v6.0r) and v6.1 Section 4:
  - Uses voynich_parser_v6.py (`is_clean_object_label`, separated `@Lf` vs `@Lc`,
    `words_lenient`, plus full single-word lenient locus recovery sensitivity check).
  - Evaluates all matching tests on the 3 v6.1-approved representations:
      1. Raw (exact string)
      2. Tier1A (`ii+ -> i`)
      3. Tier1B (`ii+ -> i` + `ee+ -> e`)
    Explicitly avoids prohibited over-normalizations (`a->o`, `k->t`, `qo->o`, `-y->""`).
  - Uses 5 independent seeds of leak-free 5-fold OOF `C8-H` corpora as negative controls.

Strictly read-only on ZL3b-n.txt. SEED = 42.
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import argparse
import math
import platform
import re
import time
from collections import Counter, defaultdict

import numpy as np
import scipy
from scipy import stats
import sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from voynich_parser_v6 import (
    FOLIO_HEADER_RE,
    ILLUS_NAMES,
    LOCUS_LINE_RE,
    META_KV_RE,
    classify_locus_subtype,
    classify_locus_type,
    clean_voynich_lenient,
    clean_voynich_v4,
    verify_backward_compatibility,
)
from analyze_core_mi_anatomy import get_core
from analyze_v6_0_hand_vs_section import C8_FIXED_HP
from analyze_v6_1_orthographic_variants import (
    benjamini_hochberg,
    generate_c8h_oof_corpus,
    jsd_bits_from_counters,
    lev1_edit_detail,
)


# =============================================================================
# REPRESENTATIONS & FULL LENIENT LOCUS RECOVERY
# =============================================================================
REPS = ("Raw", "Tier1A", "Tier1B")

FUNC10_SET = {
    "daiin", "chedy", "shedy", "ol", "or",
    "qokedy", "qokeedy", "chol", "ar", "al",
}

CLEAN_SUBTYPES_ORDERED = [
    "Lf_pharma_plant",
    "Lc_pharma_jar",
    "Lz_zodiac",
    "Ln_balneo_nymph",
    "Lt_balneo_tube",
    "Lsa_astro_star",
    "Lp_herbal_plant",
    "L0_diagram_or_margin",
]


def norm_word(w: str, rep: str) -> str:
    if rep == "Raw":
        return w
    if rep == "Tier1A":
        return re.sub(r"i{2,}", "i", w)
    if rep == "Tier1B":
        return re.sub(r"e{2,}", "e", re.sub(r"i{2,}", "i", w))
    raise ValueError(f"Unknown rep: {rep}")


def parse_rescued_lenient_loci(filepath: str = "ZL3b-n.txt"):
    """
    Parse ZL3b-n.txt using clean_voynich_lenient so that single-word label loci
    dropped by clean_voynich_v4 (e.g. `otold[:y]`, `<!10:30>otar?`, `dararda[?:]`)
    are recovered cleanly for full lenient sensitivity checks.
    """
    folios = {}
    out = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            mf = FOLIO_HEADER_RE.match(s)
            if mf:
                kv = dict(META_KV_RE.findall(mf.group(2)))
                folios[mf.group(1)] = kv
                continue
            ml = LOCUS_LINE_RE.match(s)
            if not ml:
                continue
            folio, lid, ltype, raw = ml.groups()
            ws = clean_voynich_v4(raw)
            wl = clean_voynich_lenient(raw)
            if not wl:
                continue
            cat = classify_locus_type(ltype)
            # Determine subtype using wl when ws is empty
            st = classify_locus_subtype(folio, ltype, ws if ws else wl)
            meta = folios.get(folio, {})
            out.append({
                "folio": folio,
                "locus_id": lid,
                "ltype": ltype,
                "category": cat,
                "subtype": st,
                "is_clean_object_label": st in set(CLEAN_SUBTYPES_ORDERED),
                "quire": meta.get("Q"),
                "illus": meta.get("I"),
                "lang": meta.get("L"),
                "hand": meta.get("H"),
                "words_rescued_len": wl,
                "was_dropped_canonical": (len(ws) == 0),
            })
    return out


# =============================================================================
# PART 0: COMPLETE DATA INVENTORY
# =============================================================================
def run_part0_inventory(folios, folio_order, all_loci, rescued_loci):
    print("\n" + "=" * 100)
    print("PART 0: COMPLETE v6.2 DATA INVENTORY (v6.0r CANONICAL vs LENIENT & CLEAN LABEL STRATA)")
    print("=" * 100)

    by_sub = defaultdict(list)
    for ln in all_loci:
        by_sub[ln["subtype"]].append(ln)
    by_sub_res = defaultdict(list)
    for ln in rescued_loci:
        by_sub_res[ln["subtype"]].append(ln)

    print("\n[0.1] SUBTYPE INVENTORY (Canonical vs Parser words_lenient vs Full Rescued Lenient)")
    print(f"  {'Subtype':<22s} | {'CleanLbl':>8s} | {'Fols':>4s} | {'CanTok':>7s} | {'CanTyp':>6s} | "
          f"{'ParLenTok':>9s} | {'ResLenTok':>9s} | {'Rescued':>7s}")
    print("  " + "-" * 92)
    all_subs = CLEAN_SUBTYPES_ORDERED + sorted(
        st for st in by_sub if st not in CLEAN_SUBTYPES_ORDERED
    )
    tot_can_lbl = tot_par_lbl = tot_res_lbl = 0
    for st in all_subs:
        lns = by_sub[st]
        rlns = by_sub_res[st]
        is_cl = st in CLEAN_SUBTYPES_ORDERED
        fols = len({ln["folio"] for ln in rlns})
        can_ws = [w for ln in lns for w in ln["words"]]
        par_ws = [w for ln in lns for w in ln["words_lenient"]]
        res_ws = [w for ln in rlns for w in ln["words_rescued_len"]]
        rescued_extra = sum(len(ln["words_rescued_len"]) for ln in rlns if ln["was_dropped_canonical"])
        if is_cl:
            tot_can_lbl += len(can_ws)
            tot_par_lbl += len(par_ws)
            tot_res_lbl += len(res_ws)
        print(f"  {st:<22s} | {'YES' if is_cl else 'no':>8s} | {fols:4d} | {len(can_ws):7d} | {len(set(can_ws)):6d} | "
              f"{len(par_ws):9d} | {len(res_ws):9d} | {rescued_extra:7d}")
    print("  " + "-" * 92)
    print(f"  TOTAL CLEAN OBJECT LABELS: Canonical={tot_can_lbl:,} | ParserLenient={tot_par_lbl:,} | "
          f"FullRescuedLenient={tot_res_lbl:,} (+{tot_res_lbl - tot_par_lbl} dropped 1-word label loci recovered)")

    # [0.2] Stratum inventory for Test B
    print("\n[0.2] CLEAN OBJECT-LABEL FOLIOS BY ($I, $H, $L) & QUIRE ($Q) — TEST B ELIGIBILITY")
    strata = defaultdict(list)
    by_fol_cat = defaultdict(lambda: defaultdict(int))
    for ln in all_loci:
        f = ln["folio"]
        if ln["is_clean_object_label"]:
            by_fol_cat[f]["clean_lbl"] += len(ln["words"])
        if ln["category"] == "P_body":
            by_fol_cat[f]["P_body"] += len(ln["words"])
        elif ln["subtype"] == "Cc_circular_prose":
            by_fol_cat[f]["Cc"] += len(ln["words"])
        elif ln["subtype"] == "Pb_diagram_block":
            by_fol_cat[f]["Pb"] += len(ln["words"])
        elif ln["subtype"] == "R_radial":
            by_fol_cat[f]["R"] += len(ln["words"])

    for f in folio_order:
        if by_fol_cat[f]["clean_lbl"] > 0:
            m = folios[f]
            key = (m["illus"] or "None", m["hand"] or "None", m["lang"] or "None")
            strata[key].append((f, m["quire"] or "None", by_fol_cat[f]))

    print(f"  {'($I,$H,$L)':<18s} | {'LblFols':>7s} | {'LblTok':>6s} | {'w/Pbody':>7s} | {'w/AnyProse':>10s} | {'Quires':<10s} | Test B Role")
    print("  " + "-" * 98)
    for key in sorted(strata, key=lambda k: -sum(x[2]["clean_lbl"] for x in strata[k])):
        items = strata[key]
        ltok = sum(x[2]["clean_lbl"] for x in items)
        n_pb = sum(1 for x in items if x[2]["P_body"] > 0)
        n_any = sum(1 for x in items if (x[2]["P_body"] + x[2]["Cc"] + x[2]["Pb"] + x[2]["R"]) > 0)
        qs = ",".join(sorted({x[1] for x in items}))
        il, h, lg = key
        if il == "Z" and len(items) == 12:
            role = "INCLUDED: B3_Zodiac_Cc (12 folios)"
        elif il == "P" and len(items) == 15:
            role = "INCLUDED: B1_Pharma_Pbody (15 folios)"
        elif il == "B" and len(items) == 11:
            role = "INCLUDED: B2_Balneo_Pbody (11 folios)"
        elif il == "A" and len(items) == 5:
            role = "INCLUDED: B4_Astro (3 Pbody / 5 AllProse)"
        elif il == "C" and len(items) == 3:
            role = "INCLUDED: B5_Cosmo (2 Pbody / 3 AllProse)"
        elif len(items) == 1:
            role = f"EXCLUDED (1-folio stratum: {items[0][0]})"
        else:
            role = f"TINY/NOTE ({items[0][0]},{items[1][0]}: 1 tok/fol)"
        print(f"  I={il:<2s} H={h:<2s} L={lg:<4s} | {len(items):7d} | {ltok:6d} | {n_pb:7d} | {n_any:10d} | {qs:<10s} | {role}")


# =============================================================================
# PART 1 — TEST A: PART-OF-SPEECH & FUNCTIONAL DIFFERENTIATION
# =============================================================================
def _token_morph_features(tokens, body_vocab, top20_stratum):
    n = len(tokens)
    if n == 0:
        return {}
    c = Counter()
    lens = []
    for w in tokens:
        lens.append(len(w))
        if w.startswith("qo"):
            c["qo"] += 1
        if w.startswith("ok"):
            c["ok"] += 1
        elif w.startswith("ot"):
            c["ot"] += 1
        elif w.startswith("o"):
            c["other_o"] += 1
        if w.startswith("o"):
            c["all_o"] += 1
        if w.startswith("ch") or w.startswith("sh"):
            c["ch_sh"] += 1
        if w.startswith("d"):
            c["d_init"] += 1
        if w.startswith("y"):
            c["y_init"] += 1
        if w.startswith("s"):
            c["s_init"] += 1
        if w.startswith("p") or w.startswith("f"):
            c["pf_init"] += 1

        if w.endswith("dy"):
            c["suf_dy"] += 1
        if w.endswith("y"):
            c["suf_y"] += 1
        if w.endswith("aiin"):
            c["suf_aiin"] += 1
        if w.endswith("ol") or w.endswith("al"):
            c["suf_ol_al"] += 1
        if w.endswith("ar") or w.endswith("or"):
            c["suf_ar_or"] += 1
        if w.endswith("s"):
            c["suf_s"] += 1
        if w.endswith("m"):
            c["suf_m"] += 1

        if w in FUNC10_SET:
            c["func10"] += 1
        if w in top20_stratum:
            c["top20_stratum"] += 1
        if w not in body_vocab:
            c["body_oov"] += 1

    res = {k: 100.0 * c[k] / n for k in [
        "qo", "ok", "ot", "other_o", "all_o", "ch_sh", "d_init", "y_init",
        "s_init", "pf_init", "suf_dy", "suf_y", "suf_aiin", "suf_ol_al",
        "suf_ar_or", "suf_s", "suf_m", "func10", "top20_stratum", "body_oov",
    ]}
    res["counts"] = c
    res["n"] = n
    res["types"] = len(set(tokens))
    res["mean_len"] = float(np.mean(lens))
    res["med_len"] = float(np.median(lens))
    res["lens"] = lens
    return res


def _equalized_ttr(tokens, k: int, rng, n_draws: int = 1000):
    if len(tokens) < k:
        return float("nan")
    arr = np.array(tokens)
    ttrs = np.empty(n_draws)
    for i in range(n_draws):
        sub = rng.choice(arr, size=k, replace=False)
        ttrs[i] = len(set(sub.tolist())) / k
    return float(ttrs.mean())


def _split_body_slots(lines):
    slots = defaultdict(list)
    for ln in lines:
        ws = ln["words"]
        L = len(ws)
        if L <= 4:
            slots["short_<=4"].extend(ws)
        if ln["is_para_start"]:
            slots["P1_first"].append(ws[0])
            slots["P1_line1_rest"].extend(ws[1:])
        else:
            slots["P2+_init"].append(ws[0])
            if L > 1:
                slots["P2+_fin"].append(ws[-1])
            if L > 2:
                slots["P2+_int"].extend(ws[1:-1])
        # Also generic line-init / line-int / line-fin across all lines
        slots["ALL_init"].append(ws[0])
        if L > 1:
            slots["ALL_fin"].append(ws[-1])
        if L > 2:
            slots["ALL_int"].extend(ws[1:-1])
    return slots


def _fisher_pct(c_a, n_a, c_b, n_b):
    _, p = stats.fisher_exact([[c_a, n_a - c_a], [c_b, n_b - c_b]])
    return float(p)


def run_part1_test_a(all_loci, rescued_loci, body_lines, c8h_oof_list, seed=42):
    print("\n" + "=" * 100)
    print("PART 1 — TEST A: PART-OF-SPEECH & FUNCTIONAL DIFFERENTIATION (POSITION & SCRIBE CONTROLLED)")
    print("=" * 100)
    rng = np.random.default_rng(seed)
    body_vocab = {w for ln in body_lines for w in ln["words"]}

    # [A.1] Within-Scribe & Within-Section Position-Controlled Comparison
    print("\n[A.1] WITHIN-SCRIBE & WITHIN-SECTION POSITION-CONTROLLED PROFILES (Clean Labels vs Body Slots)")
    domains = [
        (
            "H=1, I=P, L=A (Pharmaceutical)",
            lambda ln: ln["hand"] == "1" and ln["illus"] == "P" and ln["lang"] == "A",
            [("@Lf_plant_root", "Lf_pharma_plant"), ("@Lc_jar", "Lc_pharma_jar")],
            False,
        ),
        (
            "H=2, I=B, L=B (Balneological Q=M)",
            lambda ln: ln["hand"] == "2" and ln["illus"] == "B" and ln["lang"] == "B",
            [("@Ln_nymph", "Ln_balneo_nymph"), ("@Lt_tube", "Lt_balneo_tube")],
            False,
        ),
        (
            "H=4 Diagrams (I=Z, A, C)",
            lambda ln: ln["hand"] == "4",
            [
                ("@Lz_zodiac", "Lz_zodiac"),
                ("@Lsa_astro_star", "Lsa_astro_star"),
                ("L0_diag_H4", "L0_diagram_or_margin"),
            ],
            True,
        ),
    ]

    domain_summary = {}
    for dname, pred, lbl_specs, is_h4 in domains:
        d_loci = [ln for ln in all_loci if pred(ln)]
        d_body = [ln for ln in d_loci if ln["category"] == "P_body"]
        body_tf = Counter(w for ln in d_body for w in ln["words"])
        top20_str = {w for w, _ in body_tf.most_common(20)}

        slots = _split_body_slots(d_body)
        rows = []
        for lname, st in lbl_specs:
            toks = [w for ln in d_loci if ln["subtype"] == st for w in ln["words"]]
            rows.append((lname, toks, True))

        if is_h4:
            cc_toks = [w for ln in d_loci if ln["subtype"] == "Cc_circular_prose" for w in ln["words"]]
            pb_toks = [w for ln in d_loci if ln["subtype"] == "Pb_diagram_block" for w in ln["words"]]
            rows.append(("H4_Cc_circ", cc_toks, False))
            rows.append(("H4_Pb_diag", pb_toks, False))
            rows.append(("H4_P_init", slots["ALL_init"], False))
            rows.append(("H4_P_int", slots["ALL_int"], False))
            rows.append(("H4_P_fin", slots["ALL_fin"], False))
        else:
            for sk in ("P1_first", "P2+_init", "P2+_int", "P2+_fin", "short_<=4"):
                rows.append((sk, slots[sk], False))

        print(f"\n  --- {dname} ---")
        hdr = (
            f"  {'Stratum':<16s} | {'Tok':>4s} {'Typ':>4s} {'Len':>5s} {'TTR30':>5s} | "
            f"{'qo-':>5s} {'ok-':>5s} {'ot-':>5s} {'othO':>5s} {'allO':>5s} {'ch/sh':>5s} | "
            f"{'-dy':>5s} {'-aiin':>5s} {'-ol/al':>6s} | {'F10':>5s} {'Top20':>5s} {'OOV':>5s}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        feats_map = {}
        for rname, toks, _is_lbl in rows:
            ft = _token_morph_features(toks, body_vocab, top20_str)
            ttr30 = _equalized_ttr(toks, 30, rng, n_draws=1000)
            ft["ttr30"] = ttr30
            ft["ttr50"] = _equalized_ttr(toks, 50, rng, n_draws=1000)
            feats_map[rname] = ft
            tstr = f"{ttr30:.3f}" if not math.isnan(ttr30) else "  n/a"
            print(
                f"  {rname:<16s} | {ft['n']:4d} {ft['types']:4d} {ft['mean_len']:5.2f} {tstr:>5s} | "
                f"{ft['qo']:4.1f}% {ft['ok']:4.1f}% {ft['ot']:4.1f}% {ft['other_o']:4.1f}% {ft['all_o']:4.1f}% {ft['ch_sh']:4.1f}% | "
                f"{ft['suf_dy']:4.1f}% {ft['suf_aiin']:4.1f}% {ft['suf_ol_al']:5.1f}% | "
                f"{ft['func10']:4.1f}% {ft['top20_stratum']:4.1f}% {ft['body_oov']:4.1f}%"
            )

        # Statistical tests (Label vs P2+_init AND Label vs P2+_fin) with BH-FDR
        ref_init_key = "H4_P_init" if is_h4 else "P2+_init"
        ref_fin_key = "H4_P_fin" if is_h4 else "P2+_fin"
        test_markers = ["qo", "ok", "ot", "all_o", "func10", "top20_stratum", "suf_aiin", "suf_dy"]
        p_records = []
        for lname, _st in lbl_specs:
            fl = feats_map[lname]
            for rkey in (ref_init_key, ref_fin_key):
                fr = feats_map[rkey]
                for mk in test_markers:
                    p = _fisher_pct(fl["counts"][mk], fl["n"], fr["counts"][mk], fr["n"])
                    p_records.append((lname, rkey, mk, fl[mk], fr[mk], p))
                # Length MWU
                _, pu = stats.mannwhitneyu(fl["lens"], fr["lens"], alternative="two-sided")
                p_records.append((lname, rkey, "len_MWU", fl["mean_len"], fr["mean_len"], float(pu)))
        qvals = benjamini_hochberg([x[5] for x in p_records])
        print(f"\n  Fisher / MWU vs Same-Stratum {ref_init_key} & {ref_fin_key} (BH-FDR q):")
        for (lname, rkey, mk, vl, vr, p), q in zip(p_records, qvals):
            if q < 0.05 or mk in ("qo", "ok", "ot", "all_o", "func10", "top20_stratum"):
                sig = "***" if q < 0.001 else ("**" if q < 0.01 else ("*" if q < 0.05 else "ns"))
                print(f"    {lname:<16s} vs {rkey:<9s} [{mk:<13s}]: {vl:5.1f} vs {vr:5.1f} | p={p:.3g}, q={q:.3g} ({sig})")

        # Direct subtype-vs-subtype tests within I=P and I=B
        if len(lbl_specs) == 2:
            k1, k2 = lbl_specs[0][0], lbl_specs[1][0]
            f1, f2 = feats_map[k1], feats_map[k2]
            _, pu = stats.mannwhitneyu(f1["lens"], f2["lens"], alternative="two-sided")
            p_oov = _fisher_pct(f1["counts"]["body_oov"], f1["n"], f2["counts"]["body_oov"], f2["n"])
            p_dy = _fisher_pct(f1["counts"]["suf_dy"], f1["n"], f2["counts"]["suf_dy"], f2["n"])
            p_ok = _fisher_pct(f1["counts"]["ok"], f1["n"], f2["counts"]["ok"], f2["n"])
            p_ot = _fisher_pct(f1["counts"]["ot"], f1["n"], f2["counts"]["ot"], f2["n"])
            print(
                f"  Direct Subtype Contrast ({k1} vs {k2}): "
                f"Len {f1['mean_len']:.2f} vs {f2['mean_len']:.2f} (MWU p={pu:.4g}) | "
                f"BodyOOV {f1['body_oov']:.1f}% vs {f2['body_oov']:.1f}% (p={p_oov:.4g}) | "
                f"ok- {f1['ok']:.1f}% vs {f2['ok']:.1f}% (p={p_ok:.4g}) | "
                f"ot- {f1['ot']:.1f}% vs {f2['ot']:.1f}% (p={p_ot:.4g}) | "
                f"-dy {f1['suf_dy']:.1f}% vs {f2['suf_dy']:.1f}% (p={p_dy:.4g})"
            )
        domain_summary[dname] = feats_map

    # [A.2] Labels vs P1 Paragraph-Opening (pos 0) Signature
    print("\n[A.2] CLEAN LABELS (1,034 tok) vs P1 PARAGRAPH-OPENING (pos 0) & BODY POSITIONS (Corpus-Wide & Within-Strata)")
    clean_lbl_toks = [w for ln in all_loci if ln["is_clean_object_label"] for w in ln["words"]]
    all_body_slots = _split_body_slots(body_lines)

    def _p1_profile(name, toks):
        n = len(toks)
        c_pf = sum(1 for w in toks if w[0] in ("p", "f", "t", "k"))
        c_gal = sum(1 for w in toks if w[0] in ("p", "f"))
        c_qo = sum(1 for w in toks if w.startswith("qo"))
        c_ok = sum(1 for w in toks if w.startswith("ok"))
        c_ot = sum(1 for w in toks if w.startswith("ot"))
        c_allo = sum(1 for w in toks if w.startswith("o"))
        c_dy = sum(1 for w in toks if w.endswith("dy"))
        c_f10 = sum(1 for w in toks if w in FUNC10_SET)
        mlen = float(np.mean([len(w) for w in toks]))
        return {
            "name": name, "n": n, "len": mlen,
            "pf": 100.0 * c_pf / n, "p_or_f": 100.0 * c_gal / n,
            "qo": 100.0 * c_qo / n, "ok": 100.0 * c_ok / n, "ot": 100.0 * c_ot / n,
            "all_o": 100.0 * c_allo / n, "dy": 100.0 * c_dy / n, "f10": 100.0 * c_f10 / n,
            "toks": toks,
        }

    p1_groups = [
        _p1_profile("Clean_Labels_ALL", clean_lbl_toks),
        _p1_profile("P1_first (pos 0)", all_body_slots["P1_first"]),
        _p1_profile("P1_line1_rest", all_body_slots["P1_line1_rest"]),
        _p1_profile("P2+_init", all_body_slots["P2+_init"]),
        _p1_profile("P2+_int", all_body_slots["P2+_int"]),
        _p1_profile("P2+_fin", all_body_slots["P2+_fin"]),
    ]
    lbl_counter = Counter(clean_lbl_toks)
    lbl_pref = Counter(w[:2] for w in clean_lbl_toks)
    print(f"  {'Group':<18s} | {'Tok':>5s} {'Len':>5s} | {'p/f/t/k':>7s} {'p/f-':>5s} | {'qo-':>5s} {'ok-':>5s} {'ot-':>5s} {'allO':>5s} | {'-dy':>5s} {'F10':>5s} | {'WordJSD':>7s} {'Pref2JSD':>8s}")
    print("  " + "-" * 106)
    for g in p1_groups:
        wjsd = jsd_bits_from_counters(lbl_counter, Counter(g["toks"]))
        pjsd = jsd_bits_from_counters(lbl_pref, Counter(w[:2] for w in g["toks"]))
        print(
            f"  {g['name']:<18s} | {g['n']:5d} {g['len']:5.2f} | {g['pf']:6.1f}% {g['p_or_f']:4.1f}% | "
            f"{g['qo']:4.1f}% {g['ok']:4.1f}% {g['ot']:4.1f}% {g['all_o']:4.1f}% | "
            f"{g['dy']:4.1f}% {g['f10']:4.1f}% | {wjsd:7.4f} {pjsd:8.4f}"
        )

    # [A.3] Syntactic Placement of Label-Vocabulary Words Inside P_body
    print("\n[A.3] BEHAVIOR OF LABEL-VOCABULARY WORDS INSIDE P_body vs TF-MATCHED NON-LABEL WORDS & C8-H OOF")
    lbl_type_set = set(clean_lbl_toks)
    lbl_in_body_types = lbl_type_set & body_vocab
    non_lbl_body_types = body_vocab - lbl_type_set

    # Collect per-word positions in Real P_body
    def _word_pos_stats(lines):
        pos_c = defaultdict(Counter)
        prev_c = defaultdict(Counter)
        next_c = defaultdict(Counter)
        tf_c = Counter()
        for ln in lines:
            ws = ln["words"]
            L = len(ws)
            has_fig = "<->" in ln.get("raw", "")
            for i, w in enumerate(ws):
                tf_c[w] += 1
                if ln.get("is_para_start") and i == 0:
                    pos_c[w]["P1_pos0"] += 1
                if L == 1:
                    pos_c[w]["solo_line"] += 1
                if i == 0:
                    pos_c[w]["line_init"] += 1
                elif i == L - 1:
                    pos_c[w]["line_fin"] += 1
                else:
                    pos_c[w]["line_int"] += 1
                if has_fig:
                    pos_c[w]["fig_line"] += 1
                prev_c[w][ws[i - 1] if i > 0 else "<BOS>"] += 1
                next_c[w][ws[i + 1] if i + 1 < L else "<EOS>"] += 1
        return tf_c, pos_c, prev_c, next_c

    r_tf, r_pos, r_prev, r_next = _word_pos_stats(body_lines)

    def _agg_pos(word_set, tf_c, pos_c):
        tot = sum(tf_c[w] for w in word_set)
        agg = Counter()
        for w in word_set:
            agg.update(pos_c[w])
        return {
            "types": len(word_set),
            "tokens": tot,
            "P1_pos0": 100.0 * agg["P1_pos0"] / max(1, tot),
            "line_init": 100.0 * agg["line_init"] / max(1, tot),
            "line_int": 100.0 * agg["line_int"] / max(1, tot),
            "line_fin": 100.0 * agg["line_fin"] / max(1, tot),
        }

    lbl_pos_real = _agg_pos(lbl_in_body_types, r_tf, r_pos)

    # TF-matched non-label P_body words (exact TF bin matching, 200 draws)
    non_lbl_by_tf = defaultdict(list)
    for w in non_lbl_body_types:
        # Bin TF for exact/tight matching: exact for TF<=10, log2 bin for TF>10
        t = r_tf[w]
        b = t if t <= 10 else 10 + int(math.log2(t))
        non_lbl_by_tf[b].append(w)

    tf_matched_draws = []
    for _ in range(200):
        sampled = []
        for w in lbl_in_body_types:
            t = r_tf[w]
            b = t if t <= 10 else 10 + int(math.log2(t))
            pool = non_lbl_by_tf.get(b)
            if not pool:
                # nearest bin fallback
                best_b = min(non_lbl_by_tf.keys(), key=lambda kb: abs(kb - b))
                pool = non_lbl_by_tf[best_b]
            sampled.append(pool[int(rng.integers(0, len(pool)))])
        tf_matched_draws.append(_agg_pos(sampled, r_tf, r_pos))

    # C8-H OOF occurrences of those exact same label types
    c8_pos_list = []
    for syn in c8h_oof_list:
        s_tf, s_pos, _, _ = _word_pos_stats(syn)
        c8_pos_list.append(_agg_pos(lbl_in_body_types & set(s_tf.keys()), s_tf, s_pos))

    print(f"  Label types in P_body: {len(lbl_in_body_types)} / {len(lbl_type_set)} ({100*len(lbl_in_body_types)/len(lbl_type_set):.1f}%), "
          f"accounting for {lbl_pos_real['tokens']:,} / {sum(r_tf.values()):,} body tokens ({100*lbl_pos_real['tokens']/sum(r_tf.values()):.1f}%).")
    print(f"  {'Cohort inside P_body':<34s} | {'Tok':>6s} | {'P1_pos0':>7s} | {'LineInit':>8s} | {'LineInt':>8s} | {'LineFin':>8s}")
    print("  " + "-" * 86)
    print(f"  {'Label-Vocab Words (Real P_body)':<34s} | {lbl_pos_real['tokens']:6d} | {lbl_pos_real['P1_pos0']:6.2f}% | "
          f"{lbl_pos_real['line_init']:7.2f}% | {lbl_pos_real['line_int']:7.2f}% | {lbl_pos_real['line_fin']:7.2f}%")
    for m_name, arr in [
        ("TF-Matched Non-Label (200x mean)", tf_matched_draws),
        ("Label-Vocab Words in C8-H OOF (5x)", c8_pos_list),
    ]:
        toks_m = float(np.mean([x["tokens"] for x in arr]))
        p1_m = float(np.mean([x["P1_pos0"] for x in arr]))
        li_m = float(np.mean([x["line_init"] for x in arr]))
        ln_m = float(np.mean([x["line_int"] for x in arr]))
        lf_m = float(np.mean([x["line_fin"] for x in arr]))
        print(f"  {m_name:<34s} | {toks_m:6.0f} | {p1_m:6.2f}% | {li_m:7.2f}% | {ln_m:7.2f}% | {lf_m:7.2f}%")

    # Top preceding & following words for Label-Vocab words in P_body
    agg_prev, agg_next = Counter(), Counter()
    for w in lbl_in_body_types:
        agg_prev.update(r_prev[w])
        agg_next.update(r_next[w])
    print("  Top-8 Preceding tokens before Label-Vocab words in P_body:", ", ".join(f"{w}({c})" for w, c in agg_prev.most_common(8)))
    print("  Top-8 Following tokens after  Label-Vocab words in P_body:", ", ".join(f"{w}({c})" for w, c in agg_next.most_common(8)))

    # Top-15 Label-Enriched & Body-Exclusive words (total TF >= 10)
    tot_lbl_n = len(clean_lbl_toks)
    tot_body_n = sum(r_tf.values())
    vocab_10 = [w for w in (lbl_type_set | body_vocab) if lbl_counter[w] + r_tf[w] >= 10]
    enrich_rows = []
    for w in vocab_10:
        lc = lbl_counter[w]
        bc = r_tf[w]
        _, p = stats.fisher_exact([[lc, tot_lbl_n - lc], [bc, tot_body_n - bc]])
        lor = math.log2(((lc + 0.5) / (tot_lbl_n + 1.0)) / ((bc + 0.5) / (tot_body_n + 1.0)))
        enrich_rows.append((w, lc, bc, lor, float(p)))
    q_enr = benjamini_hochberg([r[4] for r in enrich_rows])
    enrich_rows = [(*r, q) for r, q in zip(enrich_rows, q_enr)]

    print("\n  Top-12 MOST LABEL-ENRICHED Words (TF>=10, BH-FDR):")
    for w, lc, bc, lor, p, q in sorted(enrich_rows, key=lambda x: -x[3])[:12]:
        print(f"    {w:<14s} | Lbl={lc:3d} ({100*lc/tot_lbl_n:4.2f}%) vs Body={bc:4d} ({100*bc/tot_body_n:4.2f}%) | log2OR={lor:+5.2f} | q={q:.3g}")
    print("  Top-12 MOST LABEL-AVOIDED (BODY-EXCLUSIVE) Words (TF>=10, BH-FDR):")
    for w, lc, bc, lor, p, q in sorted(enrich_rows, key=lambda x: x[3])[:12]:
        print(f"    {w:<14s} | Lbl={lc:3d} ({100*lc/tot_lbl_n:4.2f}%) vs Body={bc:4d} ({100*bc/tot_body_n:4.2f}%) | log2OR={lor:+5.2f} | q={q:.3g}")

    # [A.4] Out-of-Sample Balanced Classifier: Labels vs Same-Stratum P2+ Line-Init & Line-Fin Body
    print("\n[A.4] OUT-OF-SAMPLE BALANCED CLASSIFIER (Char 1-3 grams: Labels vs Same-Stratum P2+ Init/Fin Body)")
    print("  Evaluated under BOTH 5-Fold Stratified Token CV AND 5-Fold Type-Disjoint GroupKFold (unseen words!)")

    def _run_clf(pos_words, neg_words):
        docs = [f"^{w}$" for w in pos_words] + [f"^{w}$" for w in neg_words]
        y = np.array([1] * len(pos_words) + [0] * len(neg_words))
        groups = np.array(pos_words + neg_words)

        def _cv_eval(cv_iter):
            probs = np.zeros(len(y))
            preds = np.zeros(len(y), dtype=int)
            for tr, te in cv_iter:
                vec = CountVectorizer(analyzer="char", ngram_range=(1, 3), lowercase=False, min_df=2)
                Xtr = vec.fit_transform([docs[i] for i in tr])
                Xte = vec.transform([docs[i] for i in te])
                clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed)
                clf.fit(Xtr, y[tr])
                probs[te] = clf.predict_proba(Xte)[:, 1]
                preds[te] = clf.predict(Xte)
            return 100.0 * balanced_accuracy_score(y, preds), float(roc_auc_score(y, probs))

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        gkf = GroupKFold(n_splits=5)
        bacc_t, auc_t = _cv_eval(skf.split(docs, y))
        bacc_g, auc_g = _cv_eval(gkf.split(docs, y, groups))
        return (bacc_t, auc_t), (bacc_g, auc_g)

    clf_tasks = [
        (
            "H=1, I=P (@Lf+@Lc vs P2+ Init/Fin)",
            [w for ln in all_loci if ln["is_clean_object_label"] and ln["hand"] == "1" and ln["illus"] == "P" for w in ln["words"]],
            [w for ln in body_lines if ln["hand"] == "1" and ln["illus"] == "P" and not ln["is_para_start"] for w in ([ln["words"][0]] + ([ln["words"][-1]] if len(ln["words"]) > 1 else []))],
        ),
        (
            "H=2, I=B (@Ln+@Lt vs P2+ Init/Fin)",
            [w for ln in all_loci if ln["is_clean_object_label"] and ln["hand"] == "2" and ln["illus"] == "B" for w in ln["words"]],
            [w for ln in body_lines if ln["hand"] == "2" and ln["illus"] == "B" and not ln["is_para_start"] for w in ([ln["words"][0]] + ([ln["words"][-1]] if len(ln["words"]) > 1 else []))],
        ),
        (
            "H=4 Diagrams (Clean Lbl vs H4 P_body Init/Fin)",
            [w for ln in all_loci if ln["is_clean_object_label"] and ln["hand"] == "4" for w in ln["words"]],
            [w for ln in body_lines if ln["hand"] == "4" for w in ([ln["words"][0]] + ([ln["words"][-1]] if len(ln["words"]) > 1 else []))],
        ),
    ]
    pooled_pos = [w for _, pw, _ in clf_tasks for w in pw]
    pooled_neg = [w for _, _, nw in clf_tasks for w in nw]
    clf_tasks.append(("POOLED (H=1 P + H=2 B + H=4 Diag)", pooled_pos, pooled_neg))

    # Plus Full-Rescued-Lenient check for Pooled
    res_pos_len = [
        w for ln in rescued_loci
        if ln["is_clean_object_label"] and (
            (ln["hand"] == "1" and ln["illus"] == "P") or
            (ln["hand"] == "2" and ln["illus"] == "B") or
            (ln["hand"] == "4")
        )
        for w in ln["words_rescued_len"]
    ]
    res_neg_len = [
        w for ln in body_lines
        if ((ln["hand"] == "1" and ln["illus"] == "P") or (ln["hand"] == "2" and ln["illus"] == "B") or (ln["hand"] == "4"))
        and not ln["is_para_start"]
        for w in ([ln["words_lenient"][0]] + ([ln["words_lenient"][-1]] if len(ln["words_lenient"]) > 1 else []))
    ]
    clf_tasks.append(("POOLED (Full Rescued Lenient Sensitivity)", res_pos_len, res_neg_len))

    print(f"  {'Stratum':<42s} | {'N_lbl / N_body':>14s} | {'TokenCV BalAcc / AUC':>20s} | {'TypeDisjoint BalAcc / AUC':>25s}")
    print("  " + "-" * 108)
    clf_res = {}
    for tname, pw, nw in clf_tasks:
        (bt, at), (bg, ag) = _run_clf(pw, nw)
        clf_res[tname] = {"tok_bacc": bt, "tok_auc": at, "grp_bacc": bg, "grp_auc": ag}
        print(f"  {tname:<42s} | {len(pw):5d} / {len(nw):<6d} | {bt:5.1f}% / {at:.4f}      | {bg:5.1f}% / {ag:.4f}")

    return {"domain_summary": domain_summary, "clf_res": clf_res, "lbl_pos_real": lbl_pos_real}


# =============================================================================
# PART 2 — TEST B: SAME-FOLIO REFERENTIAL LINK TEST
# =============================================================================
def _build_stratum_entries(folios, folio_order, loci, illus_code, hand_code=None, lang_code=None,
                           label_subtypes=None, target_subtypes=("P_body",),
                           lbl_word_key="words", prose_word_key="words",
                           quire_filter=None, syn_body_by_fol=None):
    """Build ordered list of (folio, quire, label_tokens, prose_tokens) for a stratum."""
    lbl_by_f = defaultdict(list)
    prose_by_f = defaultdict(list)
    for ln in loci:
        f = ln["folio"]
        m = folios[f]
        if m["illus"] != illus_code:
            continue
        if hand_code is not None and m["hand"] != hand_code:
            continue
        if lang_code == "__NONE__":
            if m["lang"] is not None:
                continue
        elif lang_code is not None and m["lang"] != lang_code:
            continue
        if quire_filter is not None and m["quire"] != quire_filter:
            continue
        if ln["is_clean_object_label"]:
            if label_subtypes is None or ln["subtype"] in label_subtypes:
                lbl_by_f[f].extend(ln[lbl_word_key])
        if ln["subtype"] in target_subtypes:
            if syn_body_by_fol is not None and ln["subtype"] == "P_body":
                continue
            prose_by_f[f].extend(ln[prose_word_key])

    if syn_body_by_fol is not None and "P_body" in target_subtypes:
        for f in lbl_by_f:
            if f in syn_body_by_fol:
                prose_by_f[f].extend(syn_body_by_fol[f])

    entries = []
    for f in folio_order:
        if lbl_by_f[f] and prose_by_f[f]:
            entries.append((f, folios[f]["quire"] or "?", lbl_by_f[f], prose_by_f[f]))
    return entries


def _compute_stratum_matrices(entries, rep="Raw", match_mode="exact"):
    """
    Precompute K x K match numerator matrices and K-length denominators.
    match_mode:
      - 'exact': w in U_B(f_j)
      - 'core':  get_core(w) (len>=2) in Core(U_B(f_j))
      - 'lev1_nonexact': w (len>=4) not exact in U_B(f_j), has Lev==1 neighbor in U_B(f_j)
      - 'prefix_swap_oqo': w starts with o(len>=4) -> qo+w[1:] in U_B(f_j), or qo+X -> o+X
    """
    K = len(entries)
    if K < 2:
        return None

    lbl_toks_norm = [[norm_word(w, rep) for w in e[2]] for e in entries]
    prose_sets = [{norm_word(w, rep) for w in e[3]} for e in entries]

    if match_mode == "exact":
        lbl_units = lbl_toks_norm
        lbl_sets = [set(ts) for ts in lbl_toks_norm]
        target_sets = prose_sets
    elif match_mode == "core":
        lbl_units = [[get_core(w) for w in ts if len(get_core(w)) >= 2] for ts in lbl_toks_norm]
        lbl_sets = [set(ts) for ts in lbl_units]
        target_sets = [{get_core(w) for w in ps if len(get_core(w)) >= 2} for ps in prose_sets]
    elif match_mode in ("lev1_nonexact", "prefix_swap_oqo"):
        lbl_sets = [set(ts) for ts in lbl_toks_norm]
        target_sets = prose_sets
    else:
        raise ValueError(match_mode)

    # Stratum DF across prose target sets (permutation-invariant!)
    df_stratum = Counter()
    for ts in target_sets:
        for w in ts:
            df_stratum[w] += 1
    idf_map = {w: math.log((K + 1.0) / (df + 1.0)) for w, df in df_stratum.items()}

    num_tok = np.zeros((K, K), dtype=np.float64)
    den_tok = np.zeros(K, dtype=np.float64)
    num_typ = np.zeros((K, K), dtype=np.float64)
    den_typ = np.zeros(K, dtype=np.float64)
    num_idf = np.zeros((K, K), dtype=np.float64)

    if match_mode in ("exact", "core"):
        for i in range(K):
            lt = lbl_units[i]
            ls = lbl_sets[i]
            den_tok[i] = len(lt)
            den_typ[i] = len(ls)
            for j in range(K):
                ts = target_sets[j]
                num_tok[i, j] = sum(1 for w in lt if w in ts)
                inter = ls & ts
                num_typ[i, j] = len(inter)
                num_idf[i, j] = sum(idf_map[w] for w in inter)
    elif match_mode == "lev1_nonexact":
        # Pre-index prose_sets by word length for fast Lev==1 check
        prose_by_len = []
        for ps in target_sets:
            d = defaultdict(list)
            for pw in ps:
                d[len(pw)].append(pw)
            prose_by_len.append(d)
        for i in range(K):
            ls = {w for w in lbl_sets[i] if len(w) >= 4}
            den_typ[i] = len(ls)
            den_tok[i] = len(ls)
            for j in range(K):
                ps = target_sets[j]
                pbl = prose_by_len[j]
                cnt = 0
                for w in ls:
                    if w in ps:
                        continue  # strictly non-exact only
                    lw = len(w)
                    hit = False
                    for cl in (lw - 1, lw, lw + 1):
                        for pw in pbl.get(cl, ()):
                            if lev1_edit_detail(w, pw) is not None:
                                hit = True
                                break
                        if hit:
                            break
                    if hit:
                        cnt += 1
                num_typ[i, j] = cnt
                num_tok[i, j] = cnt
                num_idf[i, j] = cnt
    elif match_mode == "prefix_swap_oqo":
        for i in range(K):
            cands = {}
            for w in lbl_sets[i]:
                if w.startswith("qo") and len(w) >= 5:
                    cands[w] = w[1:]  # qoX -> oX
                elif w.startswith("o") and len(w) >= 4:
                    cands[w] = "q" + w  # oX -> qoX
            den_typ[i] = len(cands)
            den_tok[i] = len(cands)
            for j in range(K):
                ps = target_sets[j]
                cnt = sum(1 for w, sw in cands.items() if sw in ps)
                num_typ[i, j] = cnt
                num_tok[i, j] = cnt
                num_idf[i, j] = cnt

    return {
        "K": K,
        "num_tok": num_tok, "den_tok": den_tok,
        "num_typ": num_typ, "den_typ": den_typ,
        "num_idf": num_idf,
    }


def run_stratified_matrix_perm(stratum_mats, n_perm=10000, seed=42):
    """
    Exact vectorized stratified folio-permutation test over >=1 strata.
    For each trial, permutes columns strictly WITHIN each stratum.
    """
    valid = [m for m in stratum_mats if m is not None and m["K"] >= 2 and m["den_typ"].sum() > 0]
    if not valid:
        return None

    rng = np.random.default_rng(seed)
    tot_den_tok = sum(m["den_tok"].sum() for m in valid)
    tot_den_typ = sum(m["den_typ"].sum() for m in valid)

    obs_tok = sum(np.trace(m["num_tok"]) for m in valid) / max(1.0, tot_den_tok)
    obs_typ = sum(np.trace(m["num_typ"]) for m in valid) / max(1.0, tot_den_typ)
    obs_idf = sum(np.trace(m["num_idf"]) for m in valid) / max(1.0, tot_den_typ)

    null_tok = np.zeros(n_perm, dtype=np.float64)
    null_typ = np.zeros(n_perm, dtype=np.float64)
    null_idf = np.zeros(n_perm, dtype=np.float64)

    for m in valid:
        K = m["K"]
        rows = np.arange(K)
        # Generate n_perm permutations of 0..K-1 via argsort of uniform random matrix
        perms = np.argsort(rng.random((n_perm, K)), axis=1)
        null_tok += m["num_tok"][rows[None, :], perms].sum(axis=1)
        null_typ += m["num_typ"][rows[None, :], perms].sum(axis=1)
        null_idf += m["num_idf"][rows[None, :], perms].sum(axis=1)

    null_tok /= max(1.0, tot_den_tok)
    null_typ /= max(1.0, tot_den_typ)
    null_idf /= max(1.0, tot_den_typ)

    def _summarize(obs, null_arr, scale=100.0):
        mu = float(null_arr.mean())
        sd = float(null_arr.std(ddof=1))
        z = (obs - mu) / sd if sd > 1e-12 else 0.0
        p = float((np.sum(null_arr >= obs - 1e-12) + 1) / (n_perm + 1))
        return {
            "obs": obs * scale, "null_mu": mu * scale, "null_sd": sd * scale,
            "excess": (obs - mu) * scale, "z": z, "p": p,
        }

    return {
        "n_fol": sum(m["K"] for m in valid),
        "n_lbl_tok": int(tot_den_tok),
        "n_lbl_typ": int(tot_den_typ),
        "tok": _summarize(obs_tok, null_tok, scale=100.0),
        "typ": _summarize(obs_typ, null_typ, scale=100.0),
        "idf": _summarize(obs_idf, null_idf, scale=1.0),
    }


def run_part2_test_b(folios, folio_order, all_loci, rescued_loci, c8h_oof_list, n_perm=10000, seed=42):
    print("\n" + "=" * 100)
    print(f"PART 2 — TEST B: SAME-FOLIO REFERENTIAL LINK TEST (STRATIFIED {n_perm:,}-PERM vs C8-H OOF & POWER CURVE)")
    print("=" * 100)

    def _get_strata(lbl_key="words", prose_key="words", use_rescued=False, syn_body_by_fol=None):
        src = rescued_loci if use_rescued else all_loci
        b1 = _build_stratum_entries(folios, folio_order, src, "P", "1", "A", None, ("P_body",), lbl_key, prose_key, None, syn_body_by_fol)
        b1_qo = _build_stratum_entries(folios, folio_order, src, "P", "1", "A", None, ("P_body",), lbl_key, prose_key, "O", syn_body_by_fol)
        b1_qs = _build_stratum_entries(folios, folio_order, src, "P", "1", "A", None, ("P_body",), lbl_key, prose_key, "S", syn_body_by_fol)
        b1_lf = _build_stratum_entries(folios, folio_order, src, "P", "1", "A", {"Lf_pharma_plant"}, ("P_body",), lbl_key, prose_key, None, syn_body_by_fol)
        b1_lc = _build_stratum_entries(folios, folio_order, src, "P", "1", "A", {"Lc_pharma_jar"}, ("P_body",), lbl_key, prose_key, None, syn_body_by_fol)

        b2 = _build_stratum_entries(folios, folio_order, src, "B", "2", "B", None, ("P_body",), lbl_key, prose_key, None, syn_body_by_fol)
        b2_ln = _build_stratum_entries(folios, folio_order, src, "B", "2", "B", {"Ln_balneo_nymph"}, ("P_body",), lbl_key, prose_key, None, syn_body_by_fol)
        b2_lt = _build_stratum_entries(folios, folio_order, src, "B", "2", "B", {"Lt_balneo_tube"}, ("P_body",), lbl_key, prose_key, None, syn_body_by_fol)

        b3 = _build_stratum_entries(folios, folio_order, src, "Z", "4", "__NONE__", {"Lz_zodiac"}, ("Cc_circular_prose",), lbl_key, prose_key, None, None)
        b3_qj = _build_stratum_entries(folios, folio_order, src, "Z", "4", "__NONE__", {"Lz_zodiac"}, ("Cc_circular_prose",), lbl_key, prose_key, "J", None)
        b3_qk = _build_stratum_entries(folios, folio_order, src, "Z", "4", "__NONE__", {"Lz_zodiac"}, ("Cc_circular_prose",), lbl_key, prose_key, "K", None)
        b3_ql = _build_stratum_entries(folios, folio_order, src, "Z", "4", "__NONE__", {"Lz_zodiac"}, ("Cc_circular_prose",), lbl_key, prose_key, "L", None)

        all_prose_subs = ("P_body", "Pb_diagram_block", "Cc_circular_prose", "R_radial")
        b4_pb = _build_stratum_entries(folios, folio_order, src, "A", "4", "__NONE__", None, ("P_body",), lbl_key, prose_key, None, syn_body_by_fol)
        b4_all = _build_stratum_entries(folios, folio_order, src, "A", "4", "__NONE__", None, all_prose_subs, lbl_key, prose_key, None, syn_body_by_fol)

        b5_pb = _build_stratum_entries(folios, folio_order, src, "C", "4", "__NONE__", None, ("P_body",), lbl_key, prose_key, None, syn_body_by_fol)
        b5_all = _build_stratum_entries(folios, folio_order, src, "C", "4", "__NONE__", None, all_prose_subs, lbl_key, prose_key, None, syn_body_by_fol)
        b5_all_qi = _build_stratum_entries(folios, folio_order, src, "C", "4", "__NONE__", None, all_prose_subs, lbl_key, prose_key, "I", syn_body_by_fol)

        return {
            "B1_Pharma_Pbody": [b1],
            "B1_Pharma_QuireLocked": [b1_qo, b1_qs],
            "B1a_Pharma_Lf": [b1_lf],
            "B1b_Pharma_Lc": [b1_lc],
            "B2_Balneo_Pbody": [b2],
            "B2a_Balneo_Ln": [b2_ln],
            "B2b_Balneo_Lt": [b2_lt],
            "B3_Zodiac_Cc": [b3],
            "B3_Zodiac_QuireLocked": [b3_qj, b3_qk, b3_ql],
            "B4_Astro_Pbody": [b4_pb],
            "B4_Astro_AllProse": [b4_all],
            "B5_Cosmo_Pbody": [b5_pb],
            "B5_Cosmo_AllProse": [b5_all],
            "COMBINED_PBODY": [b1, b2, b4_pb, b5_pb],
            "COMBINED_PBODY_QLOCK": [b1_qo, b1_qs, b2, b4_pb],
            "COMBINED_ALL_PROSE": [b1, b2, b3, b4_all, b5_all],
            "COMBINED_ALL_PROSE_QLOCK": [b1_qo, b1_qs, b2, b3_qj, b3_qk, b3_ql, b4_all, b5_all_qi],
        }

    strata_can = _get_strata("words", "words", use_rescued=False)
    strata_parlen = _get_strata("words_lenient", "words_lenient", use_rescued=False)
    strata_reslen = _get_strata("words_rescued_len", "words_rescued_len", use_rescued=True)

    # [B.1] Primary Exact-Match Stratified Permutation Tests across Raw / Tier1A / Tier1B
    print(f"\n[B.1] PRIMARY SAME-FOLIO EXACT-MATCH TEST ({n_perm:,} Stratified Permutations)")
    key_strata = [
        "B1_Pharma_Pbody", "B1_Pharma_QuireLocked", "B1a_Pharma_Lf", "B1b_Pharma_Lc",
        "B2_Balneo_Pbody", "B2a_Balneo_Ln", "B2b_Balneo_Lt",
        "B3_Zodiac_Cc", "B3_Zodiac_QuireLocked",
        "B4_Astro_Pbody", "B4_Astro_AllProse",
        "B5_Cosmo_Pbody", "B5_Cosmo_AllProse",
        "COMBINED_PBODY", "COMBINED_PBODY_QLOCK",
        "COMBINED_ALL_PROSE", "COMBINED_ALL_PROSE_QLOCK",
    ]

    b1_results = {}
    for rep in REPS:
        print(f"\n  === Representation: {rep} (Canonical) ===")
        print(f"  {'Stratum':<26s} | {'Fol':>3s} {'Typ':>4s} | {'TokHit Obs / Null (Z, p)':<26s} | "
              f"{'TypHit Obs / Null (Z, p)':<26s} | {'IDF Obs / Null (Z, p)':<24s}")
        print("  " + "-" * 124)
        pvals_collect = []
        rows_tmp = []
        for sname in key_strata:
            mats = [_compute_stratum_matrices(e, rep=rep, match_mode="exact") for e in strata_can[sname]]
            res = run_stratified_matrix_perm(mats, n_perm=n_perm, seed=seed)
            b1_results[(rep, sname)] = res
            rows_tmp.append((sname, res))
            if sname in ("B1_Pharma_Pbody", "B2_Balneo_Pbody", "B3_Zodiac_Cc", "B4_Astro_AllProse", "B5_Cosmo_AllProse"):
                pvals_collect.append((sname, res["idf"]["p"]))

        for sname, res in rows_tmp:
            tk, tp, idf = res["tok"], res["typ"], res["idf"]
            print(
                f"  {sname:<26s} | {res['n_fol']:3d} {res['n_lbl_typ']:4d} | "
                f"{tk['obs']:5.2f}% / {tk['null_mu']:5.2f}% ({tk['z']:+5.2f}, {tk['p']:.4f}) | "
                f"{tp['obs']:5.2f}% / {tp['null_mu']:5.2f}% ({tp['z']:+5.2f}, {tp['p']:.4f}) | "
                f"{idf['obs']:.3f} / {idf['null_mu']:.3f} ({idf['z']:+5.2f}, {idf['p']:.4f})"
            )
        qs = benjamini_hochberg([p for _, p in pvals_collect])
        print("  BH-FDR across 5 independent strata (IDF_Score):",
              ", ".join(f"{s}: p={p:.4f} -> q={q:.4f}" for (s, p), q in zip(pvals_collect, qs)))

    # Sensitivity check with words_lenient & full_rescued_lenient on core targets
    print("\n  === Lenient Recovery Sensitivity Check (Raw & Tier1B on Core Strata) ===")
    print(f"  {'Stratum':<24s} | {'Mode & Rep':<22s} | {'Fol':>3s} {'Typ':>4s} | {'TypHit Obs / Null (Z, p)':<26s} | {'IDF Obs / Null (Z, p)'}")
    print("  " + "-" * 110)
    for sname in ("B1_Pharma_Pbody", "B2_Balneo_Pbody", "B3_Zodiac_Cc", "COMBINED_PBODY", "COMBINED_ALL_PROSE"):
        for mname, st_dict in [("ParserLenient", strata_parlen), ("FullRescuedLen", strata_reslen)]:
            for rep in ("Raw", "Tier1B"):
                mats = [_compute_stratum_matrices(e, rep=rep, match_mode="exact") for e in st_dict[sname]]
                res = run_stratified_matrix_perm(mats, n_perm=n_perm, seed=seed)
                tp, idf = res["typ"], res["idf"]
                print(
                    f"  {sname:<24s} | {mname + ' ' + rep:<22s} | {res['n_fol']:3d} {res['n_lbl_typ']:4d} | "
                    f"{tp['obs']:5.2f}% / {tp['null_mu']:5.2f}% ({tp['z']:+5.2f}, {tp['p']:.4f}) | "
                    f"{idf['obs']:.3f} / {idf['null_mu']:.3f} ({idf['z']:+5.2f}, {idf['p']:.4f})"
                )

    # Note tiny f2r/f11v I=H H=1 L=A
    ih_h1 = _build_stratum_entries(folios, folio_order, all_loci, "H", "1", "A", None, ("P_body",))
    print(f"\n  Note on I=H H=1 L=A folios with clean labels ({len(ih_h1)} folios): "
          + ", ".join(f"{e[0]}({e[2][0]} in_body={e[2][0] in set(e[3])})" for e in ih_h1))

    # [B.2] Secondary / Morphological Link Check (Core, Non-Exact Lev==1, o- <-> qo-)
    print(f"\n[B.2] SECONDARY MORPHOLOGICAL SAME-FOLIO LINK CHECK (Core, Non-Exact Lev==1, o- <-> qo- | {n_perm:,} Perm)")
    print(f"  {'Stratum':<22s} | {'MatchMode (Rep)':<24s} | {'Obs / Null (Excess)':<24s} | {'Z':>6s} {'p':>8s}")
    print("  " + "-" * 94)
    for sname in ("B1_Pharma_Pbody", "B2_Balneo_Pbody", "B3_Zodiac_Cc", "COMBINED_PBODY", "COMBINED_ALL_PROSE"):
        for mm, rep in [("core", "Raw"), ("core", "Tier1B"), ("lev1_nonexact", "Raw"), ("lev1_nonexact", "Tier1B"), ("prefix_swap_oqo", "Raw")]:
            mats = [_compute_stratum_matrices(e, rep=rep, match_mode=mm) for e in strata_can[sname]]
            res = run_stratified_matrix_perm(mats, n_perm=n_perm, seed=seed)
            metric = res["idf"] if mm == "core" else res["typ"]
            unit = "IDF" if mm == "core" else "%"
            print(
                f"  {sname:<22s} | {mm + ' (' + rep + ')':<24s} | "
                f"{metric['obs']:6.3f} / {metric['null_mu']:6.3f} ({metric['excess']:+6.3f}{unit}) | "
                f"{metric['z']:+6.2f} {metric['p']:8.4f}"
            )

    # [B.3] C8-H OOF Negative Control (5 seeds)
    print("\n[B.3] C8-H OOF NEGATIVE CONTROL (5 Independent Seeds Replacing Real P_body)")
    print(f"  {'Stratum':<18s} | {'Mode (Rep)':<18s} | {'Real Obs / Null (Z)':<24s} | {'C8-H 5x Obs / Null (Excess, mean Z)'}")
    print("  " + "-" * 108)
    for sname in ("B1_Pharma_Pbody", "B2_Balneo_Pbody", "COMBINED_PBODY"):
        for mm, rep in [("exact", "Raw"), ("exact", "Tier1A"), ("exact", "Tier1B"), ("core", "Raw"), ("lev1_nonexact", "Raw")]:
            rmats = [_compute_stratum_matrices(e, rep=rep, match_mode=mm) for e in strata_can[sname]]
            rres = run_stratified_matrix_perm(rmats, n_perm=n_perm, seed=seed)
            mkey = "idf" if mm in ("exact", "core") else "typ"
            rm = rres[mkey]

            c8_obs, c8_nul, c8_exc, c8_z = [], [], [], []
            for rep_i, syn_lines in enumerate(c8h_oof_list):
                syn_by_fol = defaultdict(list)
                for ln in syn_lines:
                    syn_by_fol[ln["folio"]].extend(ln["words"])
                st_syn = _get_strata("words", "words", use_rescued=False, syn_body_by_fol=syn_by_fol)
                smats = [_compute_stratum_matrices(e, rep=rep, match_mode=mm) for e in st_syn[sname]]
                sres = run_stratified_matrix_perm(smats, n_perm=2000, seed=seed + rep_i)
                sm = sres[mkey]
                c8_obs.append(sm["obs"])
                c8_nul.append(sm["null_mu"])
                c8_exc.append(sm["excess"])
                c8_z.append(sm["z"])
            print(
                f"  {sname:<18s} | {mm + ' (' + rep + ')':<18s} | "
                f"{rm['obs']:.3f} / {rm['null_mu']:.3f} ({rm['z']:+5.2f})   | "
                f"{np.mean(c8_obs):.3f}±{np.std(c8_obs,ddof=1):.3f} / {np.mean(c8_nul):.3f} "
                f"(exc={np.mean(c8_exc):+.4f}, Z={np.mean(c8_z):+.2f})"
            )
    print("  Folio-size correlation Pearson r(|U_L(f)|, |U_B(f)|): " + ", ".join(
        f"{sn}={stats.pearsonr([len(set(e[2])) for e in strata_can[sn][0]], [len(set(e[3])) for e in strata_can[sn][0]])[0]:+.3f}"
        for sn in ("B1_Pharma_Pbody", "B2_Balneo_Pbody", "B3_Zodiac_Cc")
    ))

    # [B.4] Physical Distance Decay Check (d=0 vs d=1 adjacent vs d>=2 distant)
    print("\n[B.4] PHYSICAL FOLIO DISTANCE CHECK (d=0 Same Folio vs d=1 Adjacent/Facing vs d>=2 Distant, Raw & Tier1B)")
    for sname in ("B1_Pharma_Pbody", "B2_Balneo_Pbody", "B3_Zodiac_Cc"):
        entries = strata_can[sname][0]
        for rep in ("Raw", "Tier1B"):
            m = _compute_stratum_matrices(entries, rep=rep, match_mode="exact")
            K = m["K"]
            d_tok = defaultdict(lambda: [0.0, 0.0])
            d_typ = defaultdict(lambda: [0.0, 0.0])
            d_idf = defaultdict(lambda: [0.0, 0.0])
            for i in range(K):
                for j in range(K):
                    dist = abs(i - j)
                    b = "d=0" if dist == 0 else ("d=1" if dist == 1 else "d>=2")
                    d_tok[b][0] += m["num_tok"][i, j]
                    d_tok[b][1] += m["den_tok"][i]
                    d_typ[b][0] += m["num_typ"][i, j]
                    d_typ[b][1] += m["den_typ"][i]
                    d_idf[b][0] += m["num_idf"][i, j]
                    d_idf[b][1] += m["den_typ"][i]
            print(f"  {sname:<16s} [{rep:<6s}]: " + " | ".join(
                f"{b}: Tok={100*d_tok[b][0]/d_tok[b][1]:.2f}%, Typ={100*d_typ[b][0]/d_typ[b][1]:.2f}%, IDF={d_idf[b][0]/d_idf[b][1]:.3f}"
                for b in ("d=0", "d=1", "d>=2")
            ))

    # [B.5] Statistical Power Curve (Planted-Signal Simulation, 200 trials x 1,000 perms)
    print("\n[B.5] STATISTICAL POWER CURVE (Planted Same-Folio Signal Rate rho in {2%, 5%, 10%, 15%, 20%}, 200 Trials x 1,000 Perms)")
    rng_pw = np.random.default_rng(seed + 777)
    rates = (0.02, 0.05, 0.10, 0.15, 0.20)
    power_summary = {}

    for sname in ("B1_Pharma_Pbody", "B2_Balneo_Pbody", "B3_Zodiac_Cc", "COMBINED_ALL_PROSE"):
        strata_list = strata_can[sname]
        for rep in ("Raw", "Tier1B"):
            # Prepare base structures for each stratum
            prep = []
            for entries in strata_list:
                K = len(entries)
                lbl_sets = [{norm_word(w, rep) for w in e[2]} for e in entries]
                prose_sets = [{norm_word(w, rep) for w in e[3]} for e in entries]
                # Global DF of prose words across stratum to find removable df==1 words
                df_c = Counter(w for ps in prose_sets for w in ps)
                rem_pools = [[w for w in ps if df_c[w] == 1] for ps in prose_sets]
                nonmatch_pools = [sorted(lbl_sets[i] - prose_sets[i]) for i in range(K)]
                prep.append((K, lbl_sets, prose_sets, rem_pools, nonmatch_pools))

            n_trials = 200
            n_p_pw = 1000
            mdlr_80_typ = ">20%"
            mdlr_80_idf = ">20%"
            row_strs = []
            for rho in rates:
                hits_typ_05 = hits_typ_01 = hits_idf_05 = hits_idf_01 = 0
                for tr in range(n_trials):
                    obs_typ_num = obs_idf_num = tot_den = 0.0
                    null_typ = np.zeros(n_p_pw)
                    null_idf = np.zeros(n_p_pw)
                    for K, lbl_sets, prose_sets, rem_pools, nonmatch_pools in prep:
                        # Clone prose_sets and plant k_i non-matching label words
                        p_mod = [set(ps) for ps in prose_sets]
                        for i in range(K):
                            pool = nonmatch_pools[i]
                            if not pool:
                                continue
                            exp_k = rho * len(lbl_sets[i])
                            k_plant = int(exp_k) + (1 if rng_pw.random() < (exp_k - int(exp_k)) else 0)
                            k_plant = min(k_plant, len(pool))
                            if k_plant > 0:
                                chosen = rng_pw.choice(pool, size=k_plant, replace=False).tolist()
                                rpool = rem_pools[i]
                                if len(rpool) >= k_plant:
                                    rem = rng_pw.choice(rpool, size=k_plant, replace=False).tolist()
                                    for rw in rem:
                                        p_mod[i].discard(rw)
                                for cw in chosen:
                                    p_mod[i].add(cw)
                        # Build KxK matrices for this trial
                        df_mod = Counter(w for ps in p_mod for w in ps)
                        idf_mod = {w: math.log((K + 1.0) / (df + 1.0)) for w, df in df_mod.items()}
                        m_typ = np.zeros((K, K))
                        m_idf = np.zeros((K, K))
                        for i in range(K):
                            ls = lbl_sets[i]
                            tot_den += len(ls)
                            for j in range(K):
                                inter = ls & p_mod[j]
                                m_typ[i, j] = len(inter)
                                m_idf[i, j] = sum(idf_mod[w] for w in inter)
                        obs_typ_num += np.trace(m_typ)
                        obs_idf_num += np.trace(m_idf)
                        rows = np.arange(K)
                        perms = np.argsort(rng_pw.random((n_p_pw, K)), axis=1)
                        null_typ += m_typ[rows[None, :], perms].sum(axis=1)
                        null_idf += m_idf[rows[None, :], perms].sum(axis=1)

                    p_typ = (np.sum(null_typ >= obs_typ_num - 1e-12) + 1) / (n_p_pw + 1)
                    p_idf = (np.sum(null_idf >= obs_idf_num - 1e-12) + 1) / (n_p_pw + 1)
                    if p_typ <= 0.05:
                        hits_typ_05 += 1
                    if p_typ <= 0.01:
                        hits_typ_01 += 1
                    if p_idf <= 0.05:
                        hits_idf_05 += 1
                    if p_idf <= 0.01:
                        hits_idf_01 += 1

                pw_t05 = 100.0 * hits_typ_05 / n_trials
                pw_i05 = 100.0 * hits_idf_05 / n_trials
                pw_i01 = 100.0 * hits_idf_01 / n_trials
                if mdlr_80_typ == ">20%" and pw_t05 >= 80.0:
                    mdlr_80_typ = f"<={int(rho*100)}%"
                if mdlr_80_idf == ">20%" and pw_i05 >= 80.0:
                    mdlr_80_idf = f"<={int(rho*100)}%"
                row_strs.append(f"r={int(rho*100):2d}%: Typ80={pw_t05:4.0f}% IDF(a=.05/.01)={pw_i05:4.0f}%/{pw_i01:4.0f}%")
            power_summary[(sname, rep)] = (mdlr_80_typ, mdlr_80_idf, row_strs)
            print(f"  {sname:<20s} [{rep:<6s}] | MDLR80(Typ/IDF)={mdlr_80_typ:>5s}/{mdlr_80_idf:<5s} | " + " | ".join(row_strs))

    # [B.6] Concrete Spotlight of Actual Same-Folio Matched Words
    print("\n[B.6] SPOTLIGHT OF TOP HIGH-IDF SAME-FOLIO LABEL <-> PROSE MATCHES (Raw Exact Match)")
    global_pbody_df = Counter()
    for ln in all_loci:
        if ln["category"] == "P_body":
            pass
    pbody_fol_sets = defaultdict(set)
    for ln in all_loci:
        if ln["category"] == "P_body":
            pbody_fol_sets[ln["folio"]].update(ln["words"])
    for f, s in pbody_fol_sets.items():
        for w in s:
            global_pbody_df[w] += 1

    target_sub_map = {
        "B1_Pharma_Pbody": {"P_body"},
        "B2_Balneo_Pbody": {"P_body"},
        "B3_Zodiac_Cc": {"Cc_circular_prose"},
        "B4_Astro_AllProse": {"P_body", "Pb_diagram_block", "Cc_circular_prose", "R_radial"},
    }
    for sname in ("B1_Pharma_Pbody", "B2_Balneo_Pbody", "B3_Zodiac_Cc", "B4_Astro_AllProse"):
        tsubs = target_sub_map[sname]
        entries = strata_can[sname][0]
        K = len(entries)
        prose_df = Counter()
        for _, _, _, pt in entries:
            for w in set(pt):
                prose_df[w] += 1
        matches = []
        for f, q, lt, pt in entries:
            pt_c = Counter(pt)
            sub_map = defaultdict(set)
            for ln in all_loci:
                if ln["folio"] == f and ln["is_clean_object_label"]:
                    for w in ln["words"]:
                        sub_map[w].add(ln["subtype"])
            for w in set(lt):
                if w in pt_c:
                    idf = math.log((K + 1.0) / (prose_df[w] + 1.0))
                    snip = ""
                    for ln in all_loci:
                        if ln["folio"] == f and ln["subtype"] in tsubs and w in ln["words"]:
                            snip = f"<{ln['folio']}.{ln['locus_id']},{ln['ltype']}> {' '.join(ln['words'][:9])}"
                            break
                    matches.append((idf, f, ",".join(sorted(sub_map[w])), w, lt.count(w), pt_c[w], prose_df[w], global_pbody_df[w], snip))
        matches.sort(key=lambda x: (-x[0], -x[5], x[1], x[3]))
        print(f"  -- {sname} (Top 8 by Stratum IDF) --")
        for idf, f, st, w, lc, pc, sdf, gdf, snip in matches[:8]:
            print(f"    {f:6s} [{st:<16s}] word={w:<12s} | lbl={lc} prose={pc} strDF={sdf}/{K} globBodyDF={gdf:3d} IDF={idf:.2f} | {snip}")

    return b1_results, power_summary


# =============================================================================
# PART 3 — TEST C: CROSS-SECTION REFERENTIAL LINK (@Lf/@Lc <-> Herbal & Recipes)
# =============================================================================
def _length_bin(w: str) -> str:
    L = len(w)
    if L <= 4:
        return "<=4"
    if L >= 8:
        return ">=8"
    return str(L)


def _match_rate_rep(src_types, target_vocab_set, rep="Raw"):
    if not src_types:
        return 0.0, 0
    ts = {norm_word(w, rep) for w in target_vocab_set}
    ss = {norm_word(w, rep) for w in src_types}
    hits = sum(1 for w in ss if w in ts)
    return 100.0 * hits / len(ss), hits


def run_part3_test_c(folios, folio_order, all_loci, rescued_loci, body_lines, c8h_oof_list, seed=42):
    print("\n" + "=" * 100)
    print("PART 3 — TEST C: CROSS-SECTION REFERENTIAL LINK (@Lf/@Lc <-> HERBAL $I=H & STAR-RECIPES $I=S)")
    print("=" * 100)
    rng = np.random.default_rng(seed + 303)

    # [C.1] Full Label-Subtype x Target-Section Affinity Matrix (Real vs C8-H OOF)
    print("\n[C.1] LABEL-SUBTYPE x TARGET-SECTION VOCABULARY HIT MATRIX (Raw TypeHit% & Real - C8-H OOF Gap)")
    lbl_groups = [
        ("@Lf_pharma", lambda ln: ln["subtype"] == "Lf_pharma_plant"),
        ("@Lc_jar", lambda ln: ln["subtype"] == "Lc_pharma_jar"),
        ("@Lz_zodiac", lambda ln: ln["subtype"] == "Lz_zodiac"),
        ("@Ln_nymph", lambda ln: ln["subtype"] == "Ln_balneo_nymph"),
        ("@Lt_tube", lambda ln: ln["subtype"] == "Lt_balneo_tube"),
        ("@Lsa_star", lambda ln: ln["subtype"] == "Lsa_astro_star"),
        ("L0_diag_all", lambda ln: ln["subtype"] == "L0_diagram_or_margin"),
    ]
    target_sections = [
        ("I=P[H1,A]", lambda ln: ln["category"] == "P_body" and ln["illus"] == "P", True),
        ("I=H[H1,A]", lambda ln: ln["category"] == "P_body" and ln["illus"] == "H" and ln["lang"] == "A", True),
        ("I=H[B]", lambda ln: ln["category"] == "P_body" and ln["illus"] == "H" and ln["lang"] != "A", True),
        ("I=B[H2,B]", lambda ln: ln["category"] == "P_body" and ln["illus"] == "B", True),
        ("I=S[L=A]", lambda ln: ln["category"] == "P_body" and ln["illus"] == "S" and ln["lang"] == "A", True),
        ("I=S[L=B]", lambda ln: ln["category"] == "P_body" and ln["illus"] == "S" and ln["lang"] == "B", True),
        ("I=Z[Cc]", lambda ln: ln["subtype"] == "Cc_circular_prose" and ln["illus"] == "Z", False),
    ]

    for rep in ("Raw", "Tier1B"):
        print(f"\n  === {rep} TypeHit% (Real / Real-C8H_OOF) ===")
        hdr = f"  {'Subtype (Typ)':<18s} | " + " | ".join(f"{t[0]:<13s}" for t in target_sections)
        print(hdr)
        print("  " + "-" * len(hdr))
        for lname, lpred in lbl_groups:
            ltypes = {norm_word(w, rep) for ln in all_loci if lpred(ln) for w in ln["words"]}
            cells = []
            for tname, tpred, is_pbody in target_sections:
                tset = {norm_word(w, rep) for ln in all_loci if tpred(ln) for w in ln["words"]}
                rhit = 100.0 * sum(1 for w in ltypes if w in tset) / max(1, len(ltypes))
                if is_pbody:
                    c8_hits = []
                    for syn in c8h_oof_list:
                        sset = {norm_word(w, rep) for ln in syn if tpred(ln) for w in ln["words"]}
                        c8_hits.append(100.0 * sum(1 for w in ltypes if w in sset) / max(1, len(ltypes)))
                    gap = rhit - float(np.mean(c8_hits))
                    cells.append(f"{rhit:4.1f}% ({gap:+4.1f})")
                else:
                    cells.append(f"{rhit:4.1f}% ( n/a)")
            print(f"  {lname + f' ({len(ltypes)})':<18s} | " + " | ".join(f"{c:<13s}" for c in cells))

    # Helper to build Control C1a (length-matched I=P body types) and C1b (length + I=P-TF-matched I=P body types)
    ip_body_tf = Counter(w for ln in body_lines if ln["illus"] == "P" for w in ln["words"])
    ip_body_types_all = sorted(ip_body_tf.keys())

    def _sample_c1_controls(src_types, src_tf_counter, n_draws=1000):
        # Match each label word to I=P P_body types in the same length bin AND same
        # domain-rarity bin (TF==1, TF==2, TF>=3) so rare labels are compared strictly
        # against rare I=P body words of the exact same scribe ($H=1).
        by_len = defaultdict(list)
        by_len_tf = defaultdict(list)
        for bw in ip_body_types_all:
            lb = _length_bin(bw)
            tfb = 1 if ip_body_tf[bw] == 1 else (2 if ip_body_tf[bw] == 2 else 3)
            by_len[lb].append(bw)
            by_len_tf[(lb, tfb)].append(bw)

        draws_c1a = []
        draws_c1b = []
        src_list = sorted(src_types)
        for _ in range(n_draws):
            s_a, s_b = set(), set()
            for w in src_list:
                lb = _length_bin(w)
                tfb = 1 if src_tf_counter.get(w, 1) == 1 else (2 if src_tf_counter.get(w, 1) == 2 else 3)
                pool_a = by_len[lb]
                cand_a = pool_a[int(rng.integers(0, len(pool_a)))]
                for _ in range(10):
                    if cand_a not in s_a:
                        break
                    cand_a = pool_a[int(rng.integers(0, len(pool_a)))]
                s_a.add(cand_a)

                pool_b = by_len_tf.get((lb, tfb)) or pool_a
                cand_b = pool_b[int(rng.integers(0, len(pool_b)))]
                for _ in range(10):
                    if cand_b not in s_b:
                        break
                    cand_b = pool_b[int(rng.integers(0, len(pool_b)))]
                s_b.add(cand_b)
            draws_c1a.append(s_a)
            draws_c1b.append(s_b)
        return draws_c1a, draws_c1b

    # Pre-extract @Lf and @Lc sets (canonical, full rescued lenient)
    lf_tf_can = Counter(w for ln in all_loci if ln["subtype"] == "Lf_pharma_plant" for w in ln["words"])
    lc_tf_can = Counter(w for ln in all_loci if ln["subtype"] == "Lc_pharma_jar" for w in ln["words"])
    lf_types_can = set(lf_tf_can.keys())
    lc_types_can = set(lc_tf_can.keys())
    lf_types_res = {w for ln in rescued_loci if ln["subtype"] == "Lf_pharma_plant" for w in ln["words_rescued_len"]}
    lc_types_res = {w for ln in rescued_loci if ln["subtype"] == "Lc_pharma_jar" for w in ln["words_rescued_len"]}

    c1a_lf, c1b_lf = _sample_c1_controls(lf_types_can, lf_tf_can, n_draws=1000)
    c1a_lc, c1b_lc = _sample_c1_controls(lc_types_can, lc_tf_can, n_draws=1000)

    def _eval_target_suite(label_name, src_can, src_res, c1a_draws, c1b_draws, target_builder, slot_defs):
        """
        Evaluate src_can -> target slots across Raw, Tier1A, Tier1B, RescuedLenient, Core,
        and compare directly against Controls C1a, C1b, and C3 (C8-H OOF 5x).
        """
        real_slots = target_builder(body_lines)
        c8_slots_list = [target_builder(syn) for syn in c8h_oof_list]

        print(f"\n  === {label_name} ({len(src_can)} can types / {len(src_res)} res-len types) ===")
        for sname, _ in slot_defs:
            tv = real_slots[sname]
            print(f"\n  -- Target Slot: {sname} (Target types Raw={len(tv)}) --")
            print(f"    {'Rep':<14s} | {'Real% (hits)':<14s} | {'C1a LenCtrl (p)':<18s} | {'C1b Len+TF (p)':<18s} | {'C3 C8-H 5x (Gap)'}")
            print("    " + "-" * 86)
            for rep in ("Raw", "Tier1A", "Tier1B"):
                r_pct, r_h = _match_rate_rep(src_can, tv, rep)
                ts_norm = {norm_word(w, rep) for w in tv}
                # C1a
                c1a_pcts = np.array([100.0 * sum(1 for w in {norm_word(x, rep) for x in d} if w in ts_norm) / max(1, len({norm_word(x, rep) for x in d})) for d in c1a_draws])
                c1a_p = float((np.sum(c1a_pcts >= r_pct - 1e-12) + 1) / (len(c1a_pcts) + 1))
                # C1b
                c1b_pcts = np.array([100.0 * sum(1 for w in {norm_word(x, rep) for x in d} if w in ts_norm) / max(1, len({norm_word(x, rep) for x in d})) for d in c1b_draws])
                c1b_p = float((np.sum(c1b_pcts >= r_pct - 1e-12) + 1) / (len(c1b_pcts) + 1))
                # C3 (C8-H 5x)
                c3_pcts = [_match_rate_rep(src_can, sl[sname], rep)[0] for sl in c8_slots_list]
                c3_mu, c3_sd = float(np.mean(c3_pcts)), float(np.std(c3_pcts, ddof=1))
                print(
                    f"    {rep:<14s} | {r_pct:5.2f}% ({r_h:3d})  | "
                    f"{c1a_pcts.mean():5.2f}±{c1a_pcts.std(ddof=1):4.2f}% ({c1a_p:.3f}) | "
                    f"{c1b_pcts.mean():5.2f}±{c1b_pcts.std(ddof=1):4.2f}% ({c1b_p:.3f}) | "
                    f"{c3_mu:5.2f}±{c3_sd:4.2f}% ({r_pct - c3_mu:+5.2f}pp)"
                )
            # Rescued Lenient check (Raw & Tier1B)
            for rep in ("Raw", "Tier1B"):
                rl_pct, rl_h = _match_rate_rep(src_res, tv, rep)
                c3_rl = [_match_rate_rep(src_res, sl[sname], rep)[0] for sl in c8_slots_list]
                c3_mu = float(np.mean(c3_rl))
                print(f"    {'ResLen '+rep:<14s} | {rl_pct:5.2f}% ({rl_h:3d})  | {'(lenient check)':<18s} | {'(lenient check)':<18s} | {c3_mu:5.2f}% ({rl_pct - c3_mu:+5.2f}pp)")
            # Core check
            src_cores = {get_core(w) for w in src_can if len(get_core(w)) >= 2}
            tv_cores = {get_core(w) for w in tv if len(get_core(w)) >= 2}
            rc_pct = 100.0 * sum(1 for c in src_cores if c in tv_cores) / max(1, len(src_cores))
            c3_c = []
            for sl in c8_slots_list:
                sc = {get_core(w) for w in sl[sname] if len(get_core(w)) >= 2}
                c3_c.append(100.0 * sum(1 for c in src_cores if c in sc) / max(1, len(src_cores)))
            print(f"    {'Core(len>=2)':<14s} | {rc_pct:5.2f}% ({len(src_cores&tv_cores):3d})  | {'--':<18s} | {'--':<18s} | {np.mean(c3_c):5.2f}% ({rc_pct - np.mean(c3_c):+5.2f}pp)")

    # [C.2] Pharma @Lf / @Lc -> Herbal ($I=H)
    print("\n[C.2] PHARMA @Lf & @Lc -> HERBAL ($I=H) LINK & SLOT SPECIFICITY TESTS")

    def _build_herbal_slots(lines):
        h_all_fol = defaultdict(set)
        h_h1_fol = defaultdict(set)
        h_all_toks = set()
        h_h1_toks = set()
        h_p1_first = set()
        h_h1_p1_first = set()
        h_p1_line1 = set()
        for ln in lines:
            if ln["illus"] != "H":
                continue
            f = ln["folio"]
            ws = ln["words"]
            h_all_toks.update(ws)
            h_all_fol[f].update(ws)
            if ln["is_para_start"]:
                h_p1_first.add(ws[0])
                h_p1_line1.update(ws)
            if ln["hand"] == "1" and ln["lang"] == "A":
                h_h1_toks.update(ws)
                h_h1_fol[f].update(ws)
                if ln["is_para_start"]:
                    h_h1_p1_first.add(ws[0])

        df_all = Counter(w for s in h_all_fol.values() for w in s)
        df_h1 = Counter(w for s in h_h1_fol.values() for w in s)
        return {
            "H_ALL_Vocab": h_all_toks,
            "H_H1_LA_Vocab": h_h1_toks,
            "H_ALL_DF==1": {w for w, d in df_all.items() if d == 1},
            "H_ALL_DF<=2": {w for w, d in df_all.items() if d <= 2},
            "H_H1_DF<=2": {w for w, d in df_h1.items() if d <= 2},
            "H_ALL_P1_pos0": h_p1_first,
            "H_H1_P1_pos0": h_h1_p1_first,
            "H_ALL_P1_line1": h_p1_line1,
        }

    h_slot_defs = [
        ("H_H1_LA_Vocab", "Herbal H=1 L=A All"),
        ("H_ALL_Vocab", "Herbal All (128f)"),
        ("H_H1_DF<=2", "Herbal H=1 Rare DF<=2"),
        ("H_ALL_DF<=2", "Herbal All Rare DF<=2"),
        ("H_ALL_DF==1", "Herbal All PageUnique DF==1"),
        ("H_ALL_P1_pos0", "Herbal P1 Opening Word"),
        ("H_H1_P1_pos0", "Herbal H=1 P1 Opening Word"),
    ]
    _eval_target_suite("@Lf (Pharma Plant/Root Labels) -> Herbal", lf_types_can, lf_types_res, c1a_lf, c1b_lf, _build_herbal_slots, h_slot_defs)
    _eval_target_suite("@Lc (Pharma Jar Labels) -> Herbal", lc_types_can, lc_types_res, c1a_lc, c1b_lc, _build_herbal_slots, h_slot_defs[:4])

    # Control C2 (Internal Herbal Slot Enrichment among @Lf words that hit Herbal)
    print("\n  [C.2b] CONTROL C2 (Internal Herbal Slot Preference among @Lf Words That Hit Herbal H=1)")
    h1_lines = [ln for ln in body_lines if ln["illus"] == "H" and ln["hand"] == "1" and ln["lang"] == "A"]
    h1_fol_vocab = defaultdict(set)
    h1_p1_pos0 = set()
    h1_tf = Counter()
    for ln in h1_lines:
        h1_fol_vocab[ln["folio"]].update(ln["words"])
        if ln["is_para_start"]:
            h1_p1_pos0.add(ln["words"][0])
        for w in ln["words"]:
            h1_tf[w] += 1
    h1_df = Counter(w for s in h1_fol_vocab.values() for w in s)
    lf_h1_hits = sorted(lf_types_can & set(h1_tf.keys()))
    obs_df2_rate = 100.0 * sum(1 for w in lf_h1_hits if h1_df[w] <= 2) / max(1, len(lf_h1_hits))
    obs_p1_rate = 100.0 * sum(1 for w in lf_h1_hits if w in h1_p1_pos0) / max(1, len(lf_h1_hits))

    # Compare vs 10,000 draws of length-matched H=1 Herbal words (and TF-matched Herbal words)
    h1_by_len = defaultdict(list)
    h1_by_tfbin = defaultdict(list)
    for w, t in h1_tf.items():
        h1_by_len[_length_bin(w)].append(w)
        tb = 1 if t == 1 else (2 if t <= 4 else (3 if t <= 15 else 4))
        h1_by_tfbin[tb].append(w)

    null_df2, null_p1_len, null_p1_tf = np.empty(10000), np.empty(10000), np.empty(10000)
    for k in range(10000):
        d_len = []
        d_tf = []
        for w in lf_h1_hits:
            pl = h1_by_len[_length_bin(w)]
            d_len.append(pl[int(rng.integers(0, len(pl)))])
            t = h1_tf[w]
            tb = 1 if t == 1 else (2 if t <= 4 else (3 if t <= 15 else 4))
            pt = h1_by_tfbin[tb]
            d_tf.append(pt[int(rng.integers(0, len(pt)))])
        null_df2[k] = 100.0 * sum(1 for x in d_len if h1_df[x] <= 2) / len(lf_h1_hits)
        null_p1_len[k] = 100.0 * sum(1 for x in d_len if x in h1_p1_pos0) / len(lf_h1_hits)
        null_p1_tf[k] = 100.0 * sum(1 for x in d_tf if x in h1_p1_pos0) / len(lf_h1_hits)

    p_c2_df2 = float((np.sum(null_df2 >= obs_df2_rate - 1e-12) + 1) / 10001)
    p_c2_p1_len = float((np.sum(null_p1_len >= obs_p1_rate - 1e-12) + 1) / 10001)
    p_c2_p1_tf = float((np.sum(null_p1_tf >= obs_p1_rate - 1e-12) + 1) / 10001)
    print(f"    @Lf hits in H=1 Herbal (N={len(lf_h1_hits)} types):")
    print(f"      DF_H1<=2 rate : {obs_df2_rate:5.1f}% vs Len-Matched Herbal Words {null_df2.mean():5.1f}±{null_df2.std(ddof=1):4.1f}% (p={p_c2_df2:.4f})")
    print(f"      P1_pos0  rate : {obs_p1_rate:5.1f}% vs Len-Matched {null_p1_len.mean():5.1f}% (p={p_c2_p1_len:.4f}) | TF-Matched {null_p1_tf.mean():5.1f}% (p={p_c2_p1_tf:.4f})")

    # Folio Concentration test: do @Lf labels from the SAME I=P folio co-hit the SAME Herbal H=1 folio?
    print("\n  [C.2c] @Lf SAME-PHARMA-FOLIO CO-CONCENTRATION ON HERBAL H=1 FOLIOS (10,000 Label-Assignment Permutations)")
    lf_occ = []
    for ln in all_loci:
        if ln["subtype"] == "Lf_pharma_plant":
            for w in ln["words"]:
                if w in h1_df:
                    lf_occ.append((ln["folio"], w))
    h1_fols_list = sorted(h1_fol_vocab.keys())
    # Map each word to bitmask/set of Herbal H=1 folios it appears in
    w_to_hfols = {w: {i for i, hf in enumerate(h1_fols_list) if w in h1_fol_vocab[hf]} for _, w in lf_occ}
    # Pairwise co-hit fraction among pairs of @Lf tokens from the SAME I=P folio (excluding identical words)
    by_pf = defaultdict(list)
    for pf, w in lf_occ:
        by_pf[pf].append(w)

    def _calc_cohit(groups):
        tot_pairs = cohit_pairs = 0
        for pf, ws in groups.items():
            for i in range(len(ws)):
                for j in range(i + 1, len(ws)):
                    if ws[i] == ws[j]:
                        continue
                    tot_pairs += 1
                    if w_to_hfols[ws[i]] & w_to_hfols[ws[j]]:
                        cohit_pairs += 1
        return 100.0 * cohit_pairs / max(1, tot_pairs), cohit_pairs, tot_pairs

    obs_co, n_co, n_pr = _calc_cohit(by_pf)
    # Permute the words across the exact same folio group sizes
    all_occ_ws = [w for _, w in lf_occ]
    group_sizes = [len(v) for v in by_pf.values()]
    null_co = np.empty(10000)
    for t in range(10000):
        perm_ws = rng.permutation(all_occ_ws).tolist()
        idx = 0
        g_tmp = {}
        for gi, sz in enumerate(group_sizes):
            g_tmp[gi] = perm_ws[idx:idx + sz]
            idx += sz
        null_co[t] = _calc_cohit(g_tmp)[0]
    p_co = float((np.sum(null_co >= obs_co - 1e-12) + 1) / 10001)
    print(f"    Same-Pharma-Folio @Lf distinct-word pairs co-hitting same Herbal H=1 folio (all hits): "
          f"{obs_co:.2f}% ({n_co}/{n_pr}) vs Shuffled {null_co.mean():.2f}±{null_co.std(ddof=1):.2f}% (p={p_co:.4f})")

    # Repeat strictly on Herbal-rare hits (DF_H1 <= 10) so ubiquitous words don't dilute signal
    lf_occ_rare = [(pf, w) for pf, w in lf_occ if h1_df[w] <= 10]
    by_pf_rare = defaultdict(list)
    for pf, w in lf_occ_rare:
        by_pf_rare[pf].append(w)
    obs_cor, n_cor, n_prr = _calc_cohit(by_pf_rare)
    all_rare_ws = [w for _, w in lf_occ_rare]
    gsizes_r = [len(v) for v in by_pf_rare.values()]
    null_cor = np.empty(10000)
    for t in range(10000):
        perm_ws = rng.permutation(all_rare_ws).tolist()
        idx = 0
        g_tmp = {}
        for gi, sz in enumerate(gsizes_r):
            g_tmp[gi] = perm_ws[idx:idx + sz]
            idx += sz
        null_cor[t] = _calc_cohit(g_tmp)[0]
    p_cor = float((np.sum(null_cor >= obs_cor - 1e-12) + 1) / 10001)
    print(f"    Same-Pharma-Folio @Lf distinct-word pairs co-hitting same Herbal H=1 folio (DF_H1<=10): "
          f"{obs_cor:.2f}% ({n_cor}/{n_prr}) vs Shuffled {null_cor.mean():.2f}±{null_cor.std(ddof=1):.2f}% (p={p_cor:.4f})")

    # [C.3] Pharma @Lf & @Lc -> Star-Recipes ($I=S, 292 paragraphs)
    print("\n[C.3] PHARMA @Lf & @Lc -> STAR-RECIPES ($I=S, 292 STAR PARAGRAPHS) LINK & RECIPE-SLOT TEST")

    def _build_recipe_slots(lines):
        s_all = set()
        s_la = set()
        s_lb = set()
        s_open0 = set()
        s_open02 = set()
        s_line1 = set()
        s_inter = set()
        s_fols = defaultdict(set)
        for ln in lines:
            if ln["illus"] != "S":
                continue
            ws = ln["words"]
            s_all.update(ws)
            s_fols[ln["folio"]].update(ws)
            if ln["lang"] == "A":
                s_la.update(ws)
            elif ln["lang"] == "B":
                s_lb.update(ws)
            if ln["is_para_start"]:
                s_open0.add(ws[0])
                s_open02.update(ws[:3])
                s_line1.update(ws)
                if len(ws) > 3:
                    s_inter.update(ws[3:])
            else:
                s_inter.update(ws)
        df_s = Counter(w for s in s_fols.values() for w in s)
        return {
            "S_ALL_Vocab": s_all,
            "S_LA_Vocab(2f)": s_la,
            "S_LB_Vocab(23f)": s_lb,
            "S_Open_pos0": s_open0,
            "S_Open_pos0..2": s_open02,
            "S_FirstLine": s_line1,
            "S_Interior_3+": s_inter,
            "S_Rare_DF<=3": {w for w, d in df_s.items() if d <= 3},
        }

    s_slot_defs = [
        ("S_ALL_Vocab", "Recipes All (25f)"),
        ("S_LA_Vocab(2f)", "Recipes Lang A (2f)"),
        ("S_LB_Vocab(23f)", "Recipes Lang B (23f)"),
        ("S_Open_pos0", "Recipe Start pos 0"),
        ("S_Open_pos0..2", "Recipe Opening pos 0..2"),
        ("S_FirstLine", "Recipe First Line"),
        ("S_Interior_3+", "Recipe Interior/Cont"),
        ("S_Rare_DF<=3", "Recipes Rare DF<=3"),
    ]
    _eval_target_suite("@Lf (Pharma Plant/Root Labels) -> Star-Recipes", lf_types_can, lf_types_res, c1a_lf, c1b_lf, _build_recipe_slots, s_slot_defs)
    _eval_target_suite("@Lc (Pharma Jar Labels) -> Star-Recipes", lc_types_can, lc_types_res, c1a_lc, c1b_lc, _build_recipe_slots, s_slot_defs[:6])

    # Control C2 (Internal Recipe Slot Enrichment among @Lf words that hit $I=S)
    print("\n  [C.3b] CONTROL C2 (Internal Recipe Opening Slot pos 0..2 Preference among @Lf Words Hitting $I=S)")
    s_lines = [ln for ln in body_lines if ln["illus"] == "S"]
    s_tf = Counter(w for ln in s_lines for w in ln["words"])
    s_open02_set = set()
    s_open0_set = set()
    for ln in s_lines:
        if ln["is_para_start"]:
            s_open0_set.add(ln["words"][0])
            s_open02_set.update(ln["words"][:3])
    lf_s_hits = sorted(lf_types_can & set(s_tf.keys()))
    obs_s02 = 100.0 * sum(1 for w in lf_s_hits if w in s_open02_set) / max(1, len(lf_s_hits))
    obs_s0 = 100.0 * sum(1 for w in lf_s_hits if w in s_open0_set) / max(1, len(lf_s_hits))

    s_by_tfbin = defaultdict(list)
    for w, t in s_tf.items():
        tb = 1 if t == 1 else (2 if t <= 4 else (3 if t <= 15 else 4))
        s_by_tfbin[tb].append(w)
    null_s02, null_s0 = np.empty(10000), np.empty(10000)
    for k in range(10000):
        draw = []
        for w in lf_s_hits:
            t = s_tf[w]
            tb = 1 if t == 1 else (2 if t <= 4 else (3 if t <= 15 else 4))
            pt = s_by_tfbin[tb]
            draw.append(pt[int(rng.integers(0, len(pt)))])
        null_s02[k] = 100.0 * sum(1 for x in draw if x in s_open02_set) / len(lf_s_hits)
        null_s0[k] = 100.0 * sum(1 for x in draw if x in s_open0_set) / len(lf_s_hits)
    print(f"    @Lf hits in $I=S (N={len(lf_s_hits)} types):")
    print(f"      pos 0..2 rate: {obs_s02:5.1f}% vs TF-Matched Recipe Words {null_s02.mean():5.1f}±{null_s02.std(ddof=1):4.1f}% (p={(np.sum(null_s02>=obs_s02-1e-12)+1)/10001:.4f})")
    print(f"      pos 0    rate: {obs_s0:5.1f}% vs TF-Matched Recipe Words {null_s0.mean():5.1f}±{null_s0.std(ddof=1):4.1f}% (p={(np.sum(null_s0>=obs_s0-1e-12)+1)/10001:.4f})")

    # [C.4] Reverse Check: Herbal P1 First Words -> @Lf Pharma Labels
    print("\n[C.4] REVERSE CHECK: HERBAL P1 FIRST WORDS -> @Lf PHARMA LABELS (vs Length-Matched Herbal Interior Words)")
    for sub_name, filt in [
        ("All Herbal ($I=H, 128f)", lambda ln: ln["illus"] == "H"),
        ("Herbal H=1 L=A (95f)", lambda ln: ln["illus"] == "H" and ln["hand"] == "1" and ln["lang"] == "A"),
    ]:
        sub_lns = [ln for ln in body_lines if filt(ln)]
        p1_w = {ln["words"][0] for ln in sub_lns if ln["is_para_start"]}
        int_w = {w for ln in sub_lns if not ln["is_para_start"] for w in ln["words"][1:-1]} - p1_w
        int_by_len = defaultdict(list)
        for w in int_w:
            int_by_len[_length_bin(w)].append(w)
        all_int_pool = sorted(int_w)
        for rep in ("Raw", "Tier1B"):
            lf_n = {norm_word(w, rep) for w in lf_types_can}
            p1_n = {norm_word(w, rep) for w in p1_w}
            obs_rev = 100.0 * sum(1 for w in p1_n if w in lf_n) / max(1, len(p1_n))
            null_rev = np.empty(1000)
            for k in range(1000):
                dr = set()
                for w in p1_w:
                    pl = int_by_len.get(_length_bin(w)) or all_int_pool
                    dr.add(norm_word(pl[int(rng.integers(0, len(pl)))], rep))
                null_rev[k] = 100.0 * sum(1 for x in dr if x in lf_n) / len(dr)
            p_rev = float((np.sum(null_rev >= obs_rev - 1e-12) + 1) / 1001)
            print(f"  {sub_name:<25s} [{rep:<6s}]: P1_pos0({len(p1_n)})->{len(p1_n&lf_n)} ({obs_rev:5.2f}%) vs Len-Matched Interior {null_rev.mean():5.2f}±{null_rev.std(ddof=1):4.2f}% (p={p_rev:.4f})")

    # [C.5] Spotlight of Concrete Cross-Section Matches
    print("\n[C.5] SPOTLIGHT OF TOP CROSS-SECTION MATCHES (@Lf & @Lc <-> HERBAL DF<=2 / P1 & STAR-RECIPES)")
    lf_folios = defaultdict(list)
    lc_folios = defaultdict(list)
    for ln in all_loci:
        if ln["subtype"] == "Lf_pharma_plant":
            for w in ln["words"]:
                lf_folios[w].append(ln["folio"])
        elif ln["subtype"] == "Lc_pharma_jar":
            for w in ln["words"]:
                lc_folios[w].append(ln["folio"])
    h_all_fols = defaultdict(set)
    for ln in body_lines:
        if ln["illus"] == "H":
            for w in ln["words"]:
                h_all_fols[w].add(ln["folio"])
    print("  -- @Lf words hitting Herbal Page-Rare (DF_H <= 2) --")
    rare_hits = [(w, lf_folios[w], sorted(h_all_fols[w]), w in h1_p1_pos0) for w in sorted(lf_types_can) if 1 <= len(h_all_fols[w]) <= 2]
    for w, pf, hf, isp1 in rare_hits[:18]:
        print(f"    {w:<14s} | Pharma@Lf={','.join(pf):<14s} -> Herbal={','.join(hf):<14s} | H_P1_pos0={isp1}")
    print("  -- @Lf words hitting Star-Recipes Opening (pos 0..2) --")
    s_fols_w = defaultdict(set)
    for ln in s_lines:
        for w in ln["words"]:
            s_fols_w[w].add(ln["folio"])
    open_hits = [(w, lf_folios[w], len(s_fols_w[w]), sorted(s_fols_w[w])[:4]) for w in sorted(lf_types_can) if w in s_open02_set]
    for w, pf, sdf, ex_f in sorted(open_hits, key=lambda x: x[2])[:15]:
        print(f"    {w:<14s} | Pharma@Lf={','.join(pf):<14s} -> Recipe DF={sdf:2d} ({','.join(ex_f)}) | pos0={w in s_open0_set}")


# =============================================================================
# PART 4 — AUTOMATED PRE-REGISTERED GATE VERDICT
# =============================================================================
def run_part4_gate_summary(test_a_res, test_b_res, power_summary):
    print("\n" + "=" * 100)
    print("PART 4 — PRE-REGISTERED PHASE v6.2 DECISION GATE SUMMARY")
    print("=" * 100)

    comb_all_raw = test_b_res[("Raw", "COMBINED_ALL_PROSE")]
    comb_all_t1b = test_b_res[("Tier1B", "COMBINED_ALL_PROSE")]
    comb_all_ql_raw = test_b_res[("Raw", "COMBINED_ALL_PROSE_QLOCK")]
    comb_all_ql_t1b = test_b_res[("Tier1B", "COMBINED_ALL_PROSE_QLOCK")]
    comb_pb_raw = test_b_res[("Raw", "COMBINED_PBODY")]
    b1_raw = test_b_res[("Raw", "B1_Pharma_Pbody")]
    b2_raw = test_b_res[("Raw", "B2_Balneo_Pbody")]
    b3_raw = test_b_res[("Raw", "B3_Zodiac_Cc")]

    print(f"  [Test A: PoS & Morph Differentiation] POOLED Type-Disjoint GroupKFold: "
          f"BalAcc={test_a_res['clf_res']['POOLED (H=1 P + H=2 B + H=4 Diag)']['grp_bacc']:.1f}%, "
          f"AUC={test_a_res['clf_res']['POOLED (H=1 P + H=2 B + H=4 Diag)']['grp_auc']:.4f}")
    print(f"  [Test B: Same-Folio Referential Link]")
    print(f"    COMBINED_ALL_PROSE ({comb_all_raw['n_fol']}f) Raw    : TypHit={comb_all_raw['typ']['obs']:.2f}% vs {comb_all_raw['typ']['null_mu']:.2f}% "
          f"(Z={comb_all_raw['typ']['z']:+.2f}, p={comb_all_raw['typ']['p']:.4f}) | "
          f"IDF={comb_all_raw['idf']['obs']:.3f} vs {comb_all_raw['idf']['null_mu']:.3f} "
          f"(Z={comb_all_raw['idf']['z']:+.2f}, p={comb_all_raw['idf']['p']:.4f})")
    print(f"    COMBINED_ALL_PROSE ({comb_all_t1b['n_fol']}f) Tier1B : TypHit={comb_all_t1b['typ']['obs']:.2f}% vs {comb_all_t1b['typ']['null_mu']:.2f}% "
          f"(Z={comb_all_t1b['typ']['z']:+.2f}, p={comb_all_t1b['typ']['p']:.4f}) | "
          f"IDF={comb_all_t1b['idf']['obs']:.3f} vs {comb_all_t1b['idf']['null_mu']:.3f} "
          f"(Z={comb_all_t1b['idf']['z']:+.2f}, p={comb_all_t1b['idf']['p']:.4f})")
    print(f"    COMBINED_ALL_QLOCK ({comb_all_ql_raw['n_fol']}f) Raw    : TypHit={comb_all_ql_raw['typ']['obs']:.2f}% vs {comb_all_ql_raw['typ']['null_mu']:.2f}% "
          f"(Z={comb_all_ql_raw['typ']['z']:+.2f}, p={comb_all_ql_raw['typ']['p']:.4f}) | "
          f"IDF={comb_all_ql_raw['idf']['obs']:.3f} vs {comb_all_ql_raw['idf']['null_mu']:.3f} "
          f"(Z={comb_all_ql_raw['idf']['z']:+.2f}, p={comb_all_ql_raw['idf']['p']:.4f})")
    print(f"    COMBINED_ALL_QLOCK ({comb_all_ql_t1b['n_fol']}f) Tier1B : TypHit={comb_all_ql_t1b['typ']['obs']:.2f}% vs {comb_all_ql_t1b['typ']['null_mu']:.2f}% "
          f"(Z={comb_all_ql_t1b['typ']['z']:+.2f}, p={comb_all_ql_t1b['typ']['p']:.4f}) | "
          f"IDF={comb_all_ql_t1b['idf']['obs']:.3f} vs {comb_all_ql_t1b['idf']['null_mu']:.3f} "
          f"(Z={comb_all_ql_t1b['idf']['z']:+.2f}, p={comb_all_ql_t1b['idf']['p']:.4f})")
    print(f"    COMBINED_PBODY     ({comb_pb_raw['n_fol']}f) Raw    : TypHit={comb_pb_raw['typ']['obs']:.2f}% vs {comb_pb_raw['typ']['null_mu']:.2f}% "
          f"(Z={comb_pb_raw['typ']['z']:+.2f}, p={comb_pb_raw['typ']['p']:.4f})")
    print(f"    Individual Raw IDF p-values     : B1_Pharma={b1_raw['idf']['p']:.4f}, B2_Balneo={b2_raw['idf']['p']:.4f}, B3_Zodiac={b3_raw['idf']['p']:.4f}")
    mdlr_comb = power_summary[("COMBINED_ALL_PROSE", "Raw")]
    print(f"    Power Check (COMBINED_ALL Raw)  : MDLR@80% Typ={mdlr_comb[0]}, IDF={mdlr_comb[1]}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Voynich Phase v6.2: Label-vs-Body Link & PoS Gate")
    parser.add_argument("filepath", nargs="?", default="ZL3b-n.txt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--n-c8-seeds", type=int, default=5)
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 100)
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) PHASE v6.2: LABEL-VS-BODY REFERENTIAL LINK & POS GATE")
    print("=" * 100)
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Parameters  : SEED={args.seed} | N_PERM={args.n_perm:,} | C8_H_OOF_REPS={args.n_c8_seeds} | C8_HP={C8_FIXED_HP}")
    print("=" * 100, flush=True)

    folios, folio_order, all_loci, stats_p = verify_backward_compatibility(args.filepath)
    rescued_loci = parse_rescued_lenient_loci(args.filepath)
    body_lines = [ln for ln in all_loci if ln["category"] == "P_body"]

    # Generate 5 leak-free 5-fold OOF C8-H synthetic corpora
    t_gen = time.time()
    c8h_oof_list = []
    for rep in range(args.n_c8_seeds):
        syn = generate_c8h_oof_corpus(body_lines, seed=args.seed + rep * 101, n_splits=5)
        assert len(syn) == len(body_lines), f"C8-H line count mismatch: {len(syn)} vs {len(body_lines)}"
        for sln, oln in zip(syn, body_lines):
            assert sln["folio"] == oln["folio"] and len(sln["words"]) == len(oln["words"])
            sln["category"] = "P_body"
            sln["is_para_start"] = oln["is_para_start"]
        c8h_oof_list.append(syn)
    print(f"Generated {args.n_c8_seeds} leak-free 5-fold OOF C8-H corpora in {time.time() - t_gen:.1f}s.", flush=True)

    run_part0_inventory(folios, folio_order, all_loci, rescued_loci)
    test_a_res = run_part1_test_a(all_loci, rescued_loci, body_lines, c8h_oof_list, seed=args.seed)
    test_b_res, power_summary = run_part2_test_b(folios, folio_order, all_loci, rescued_loci, c8h_oof_list, n_perm=args.n_perm, seed=args.seed)
    run_part3_test_c(folios, folio_order, all_loci, rescued_loci, body_lines, c8h_oof_list, seed=args.seed)
    run_part4_gate_summary(test_a_res, test_b_res, power_summary)

    print("\n" + "=" * 100)
    print(f"DONE: Phase v6.2 completed cleanly in {time.time() - t0:.1f}s (SEED={args.seed}).")
    print("=" * 100)


if __name__ == "__main__":
    main()
