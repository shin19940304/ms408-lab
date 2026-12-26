#!/usr/bin/env python3
"""
Phase v8.7-r (`Carbon` Adversarial Peer-Review Audit):
Independent Verification, Bug Dissection & Exhaustive Falsification Suite for Phase v8.7 (Issue #14 / PR #17).

Audits:
  - `docs/planning/v8_7_eva_sensitivity_and_2d_audit_plan.md`
  - `docs/reports/voynich_v8_7_eva_sensitivity_and_2d_audit_report.md`
  - `scripts/analysis/analyze_v8_7_eva_sensitivity_and_2d_audit.py`
  - `logs/run_v8_7_eva_sensitivity_and_2d_audit.log`

Audit Scope:
  [AUDIT 0] Corpus Read-Only SHA-256, Automated 1-to-1 Report/Log Parity, 5-Variant Bijectivity &
            Substitution-Order Collision Tests, `T0c` `<->` Sentinel Index Verification, `make_variant_decomp_fn`
            43-Type (`1,100`-Token) 2-Char Prefix Shift & `_fine_prev_end` Unicode Suffix Mismatch Dissection,
            Symmetric Positional `<->` Gallows Test, Direct Bit-Identity Proof of `Bug A4-1` (`K=6` Topics
            Silently Dropped via Positional `wave_mults` Argument Mismatch), and Repaired `K=6` Outer+Inner
            `KFold(2)` Active Poison-Canary Zero-Leakage across ALL 5 Variants (`T0, T0c, T1, T2, T3`).
  [AUDIT 1] (1A) Deconfounding Block A4 (`70.7%` vs `v8.5` `60.8-61.4%`): Full 3-Seed Quire-Disjoint `GKF(5)`
                 Re-Evaluation (`@ <= 2,186` & `@ <= 4,493`) across All 5 Variants with Active `K=6` Topics
                 (`A3_unif_K6_l02`) under THREE Case-Sensitive Unicode-Safe Evaluators:
                   - `Eval_v85_Canon` (exact `v8.5` `a84.eval_detailed_oof` `min_df=2/3`, line-aware, within-subset OOF)
                   - `Eval_BlockL2_df2` (explicit per-block L2-normalized `[L2(W)|L2(B)|L2(C)]/sqrt(3)`, `min_df=2/3`)
                   - `Eval_v87_Flat_df1` (`v8.7` flattened cross-word/cross-line `min_df=1` global-slice)
                 Plus `T2_iso_fix` Seed-0 GKF(5) control repairing the 43-type prefix rule & Unicode `_fine_prev_end`.
            (1B) Same-Definition Character Conditional Entropy (`H1`, `H2_int`, `H2_bnd [^w$]`, `H2_str`) Comparison
                 against Existing Natural-Language Controls (`Clean Dante Italian` 204f/31,893w & 107f/8,994w,
                 `Clean Pliny Latin` 107f/8,994w) under Raw, Analogous Ligature-Merged (`NL_T2`), and
                 Geminate-Collapsed (`NL_T3`) Orthographies.
  [AUDIT 2] Exhaustive Physical-Line Scan of `ZL3b-n.txt` (`8,510` lines = `2,898` comment/blank + `227` folio
            headers + `5,385` loci; explaining the `5,612` banner sum), Recovery of `4` In-Comment `@NNN;` Codes
            (`<!@252;>..<!@254;>`, `<!funny o, @246;?>`), Proof of `0` Unpaired/Multi-Pair Split-Gallows Loci,
            Audit of All `11` Non-Overhang Multi-`@NNN;` Lines, `27` `@NNN;` Braces & Inline Stroke Comments
            (`f54v.1 <!bar interrupted>`, `f1v.7 <!bar over o>`), Complete Census of `143` Extended/Plumed
            Multi-Stem Gallows Braces (`+18` omitted by `v8.7`) with Disjoint Line-Level Fisher Tests, and
            High-Resolution Scan Verification Summary (`f42r.1`, `f68r1.30`, `f68r2.7`, `fRos.33`, `f54v.1`).

Determinism: SEED = 42, PYTHONHASHSEED = 42, single-thread BLAS, 2 CPUs (< 600s).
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
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import platform
import re
import time

import numpy as np
import scipy
from scipy.sparse import hstack
from scipy.stats import fisher_exact
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from analyze_v5_6_leakfree_c8_and_audit import extract_folio_features, group_lines_by_folio
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_1_residual_templates as v81
import analyze_v8_2_compact_additive_and_s1 as v82
import analyze_v8_3b_frontier as b83
import analyze_v8_4a_s1_residual as a84
import analyze_v8_7_eva_sensitivity_and_2d_audit as v87
import audit_v8_3a_carbon_review as a83
from benchmark_route_b_v2 import PREFIXES, SUFFIXES, compute_h2_char
import compact_dm_smooth as cdm
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = v87.THREE_SEEDS_GKF


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ms(vals: list[float]) -> tuple[float, float]:
    return float(np.mean(vals)), float(np.std(vals, ddof=0))


# =============================================================================
# AUDIT 0 HELPERS: LOG/REPORT PARITY, BIJECTIVITY, DECOMP & HELPER EDGE CASES
# =============================================================================
def verify_v87_log_and_report_parity(log_path: str, report_path: str) -> dict:
    """Programmatically verify 1-to-1 numerical parity between v8.7 log and v8.7 report."""
    log_txt = Path(log_path).read_text(encoding="utf-8")
    rep_txt = Path(report_path).read_text(encoding="utf-8")

    assert f"ZL3b-n.txt SHA-256 (Pre) : {EXPECTED_SHA256}" in log_txt
    assert f"ZL3b-n.txt SHA-256 (Post): {EXPECTED_SHA256}" in log_txt
    assert EXPECTED_SHA256 in rep_txt

    # Extract key tokens from log tables (Part 0, A1, A2, A3, Block B, A4) and assert presence in report
    must_match_tokens = []
    for ln in log_txt.splitlines():
        s = ln.strip()
        if any(s.startswith(vn) for vn, _ in v87.VARIANTS):
            if "Outer=" in s:
                for m in re.findall(r"\d+/\d+", s):
                    must_match_tokens.append(m)
            elif "±" in s:
                # Block A4 table
                parts = [x.strip() for x in s.replace("|", " ").split()]
                # Bud, ALL_cb, ALL_AUC, ALL_c3, word, CB_cb, S1_c3, S2_cb, S3_cb, SynHap, RealHap
                # Note log formats `70.7± 1.5%` with space after ± while report removes space `70.7±1.5%`
                norm_s = re.sub(r"±\s+", "±", s)
                for tok in re.findall(r"\d+\.\d+±\d+\.\d+%?|\d+\.\d+%", norm_s):
                    must_match_tokens.append(tok)
            else:
                for tok in re.findall(r"\d+\.\d+%|\d+\.\d+x|\d+\.\d+e[+-]\d+|\d\.\d{3}", s):
                    must_match_tokens.append(tok)
        elif s.startswith("{") and "|" in s:
            for tok in re.findall(r"\d+\.\d+%|\d+\.\d+e[+-]\d+|\d+\.\d{2}", s):
                must_match_tokens.append(tok)

    rep_norm = rep_txt.replace(",", "")
    missing = [tok for tok in must_match_tokens if tok not in rep_norm]
    return {
        "checked_tokens": len(must_match_tokens),
        "missing_tokens": missing,
        "parity_ok": len(missing) == 0,
    }


def invert_t1_t2_word(w: str, variant: str) -> str:
    """Exact inverse decoder proving T1 and T2 are lossless bijections on EVA strings."""
    s = w
    if variant == "T2_v101_Style":
        for src, dst in reversed(v87.V101_EXTRA_RULES_T2):
            s = s.replace(dst, src)
    for src, dst in reversed(v87.LIGATURE_RULES_T1):
        s = s.replace(dst, src)
    return s


def audit_transliteration_edge_cases(base_body_lines: list[dict], variant_corpora: dict[str, list[dict]]) -> dict:
    """Exhaustive boundary-case audit of T0, T0c, T1, T2, T3, `<->` indices, and `make_variant_decomp_fn`."""
    t0_words = [w for ln in variant_corpora["T0_Base_EVA"] for w in ln["words"]]
    t0_types = sorted(set(t0_words))
    t0_cnt = Counter(t0_words)

    # 1. Bijectivity & collision check on T1 and T2 (corpus + adversarial synthetic cases)
    synth_edge = [
        "ccth", "cthh", "ckhh", "cphh", "cfhh", "chh", "shh", "ssh", "cch",
        "qo", "qoqo", "qokedy", "qoeeeii", "cthqoeeeii",
        "e", "ee", "eee", "eeee", "eeeee", "eeeeee",
        "i", "ii", "iii", "iiii", "iiiii", "iiiiii",
        "sh", "she", "cth", "ch", "o", "ol", "or", "dy", "qol", "och", "qoch", "qocth",
    ]
    t1_map = {w: v87.transform_word(w, "T1_Ligature_Merged") for w in t0_types}
    t2_map = {w: v87.transform_word(w, "T2_v101_Style") for w in t0_types}
    t1_inv_ok = all(invert_t1_t2_word(tw, "T1_Ligature_Merged") == w for w, tw in t1_map.items())
    t2_inv_ok = all(invert_t1_t2_word(tw, "T2_v101_Style") == w for w, tw in t2_map.items())
    synth_t1_ok = all(invert_t1_t2_word(v87.transform_word(w, "T1_Ligature_Merged"), "T1_Ligature_Merged") == w for w in synth_edge)
    synth_t2_ok = all(invert_t1_t2_word(v87.transform_word(w, "T2_v101_Style"), "T2_v101_Style") == w for w in synth_edge)

    # 2. T3 sequential .replace("eee","e").replace("ee","e") vs full regex re.sub(r"e+", "e", ...)
    # Note: for 5 consecutive 'eeeee', .replace("eee","e")->"eee", .replace("ee","e")->"ee" (leaves 2!).
    # Check whether ZL3b-n.txt P_body has any 5+ run vs max 4 run ('eeee', 'iiii').
    words_e4 = sorted(w for w in t0_types if "eeee" in w)
    words_e5 = sorted(w for w in t0_types if "eeeee" in w)
    words_i4 = sorted(w for w in t0_types if "iiii" in w)
    words_i5 = sorted(w for w in t0_types if "iiiii" in w)
    t3_regex_mismatch_corpus = []
    for w in t0_types:
        t3_rep = v87.transform_word(w, "T3_Allograph_Collapsed")
        t1_w = v87.transform_word(w, "T1_Ligature_Merged").replace("qo", "ψ")
        t3_reg = re.sub(r"e+", "e", re.sub(r"i+", "i", t1_w))
        if t3_rep != t3_reg:
            t3_regex_mismatch_corpus.append((w, t3_rep, t3_reg))
    t3_5minim_demo = (
        v87.transform_word("keeeeey", "T3_Allograph_Collapsed"),
        re.sub(r"e+", "e", "keeeeey"),
    )

    # 3. Independent sentinel verification of T0c `<->` before_fig_idx and after_fig_idx
    t0c_fig_mismatches = 0
    t0c_lines_checked = 0
    for ln_base in base_body_lines:
        raw = ln_base["raw"]
        ws_c = v87.clean_voynich_v4_comma_split(raw)
        if not ws_c:
            continue
        t0c_lines_checked += 1
        aft_v87, bef_v87 = v87.extract_after_before_fig_comma(raw)
        # Independent sentinel tokenization: replace <-> with unique alphabetic-safe marker token
        t = re.sub(r"<!.*?>", "", raw)
        t = t.replace("<->", " . __FIG__ . ")
        t = re.sub(r"<[^>]+>", " ", t)
        t = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", t)
        t = t.replace("{", "").replace("}", "")
        t = re.sub(r"@\d+;", "", t)
        t = t.replace(",", ".")
        stream = [tok for tok in re.split(r"[\.\s]+", t) if tok and (tok == "__FIG__" or re.match(r"^[a-z]+$", tok))]
        ws_ind = []
        aft_ind, bef_ind = set(), set()
        saw_fig = False
        for tok in stream:
            if tok == "__FIG__":
                if ws_ind:
                    bef_ind.add(len(ws_ind) - 1)
                saw_fig = True
            else:
                if saw_fig:
                    aft_ind.add(len(ws_ind))
                    saw_fig = False
                ws_ind.append(tok)
        # Note: v72.annotate_before_and_after_fig defines before_fig_idx = {j - 1 for j in aft if j - 1 >= 0},
        # whereas extract_after_before_fig_comma ALSO marks trailing word before line-final <-> (if seg after <-> is empty).
        if ws_ind != ws_c or aft_ind != aft_v87 or bef_ind != bef_v87:
            t0c_fig_mismatches += 1

    # Also compare T0 v72 before_fig_idx vs trailing-<-> definition
    t0_bef_trailing_diff = 0
    for ln_base in base_body_lines:
        aft0, bef0 = v87.extract_after_before_fig_comma(ln_base["raw"].replace(",", ""))
        if aft0 != ln_base.get("after_fig_idx", set()) or bef0 != ln_base.get("before_fig_idx", set()):
            t0_bef_trailing_diff += 1

    # 4. Dissect `make_variant_decomp_fn` vs EVA-isomorphic `v80.decompose_chain`
    decomp_shifts = {}
    for vn in ("T1_Ligature_Merged", "T2_v101_Style", "T3_Allograph_Collapsed"):
        dfn = v87.make_variant_decomp_fn(vn)
        shifted_types = []
        shifted_tokens = 0
        for w in t0_types:
            p0, m0, s0 = v80.decompose_chain(w)
            iso = (
                v87.transform_word(p0, vn),
                tuple(v87.transform_word(a, vn) for a in m0),
                v87.transform_word(s0, vn),
            )
            tw = v87.transform_word(w, vn)
            got = dfn(tw)
            if got != iso:
                shifted_types.append((w, tw, iso, got, t0_cnt[w]))
                shifted_tokens += t0_cnt[w]
        shifted_types.sort(key=lambda x: -x[4])
        decomp_shifts[vn] = {
            "n_types": len(shifted_types),
            "n_tokens": shifted_tokens,
            "pct_tokens": 100.0 * shifted_tokens / len(t0_words),
            "top5": shifted_types[:5],
        }

    # 5. Dissect downstream `v81._fine_prev_end` Unicode suffix mismatch across T1, T2, T3
    pe_mismatches = {}
    for vn in ("T1_Ligature_Merged", "T2_v101_Style", "T3_Allograph_Collapsed"):
        n_mis_tok = 0
        examples = Counter()
        for w, cnt in t0_cnt.items():
            pe0 = v81._fine_prev_end(w)
            tw = v87.transform_word(w, vn)
            pe_v = v81._fine_prev_end(tw)
            pe_exp = v87.transform_word(pe0, vn) if pe0 not in ("none", "oth") else pe0
            # Check if distinctness from T0's category bucket is altered
            if pe0 != pe_v and v87.transform_word(pe0, vn) != pe_v:
                n_mis_tok += cnt
                examples[(pe0, pe_v)] += cnt
        pe_mismatches[vn] = {
            "n_tokens": n_mis_tok,
            "pct_tokens": 100.0 * n_mis_tok / len(t0_words),
            "top_buckets": examples.most_common(5),
        }

    # 6. Symmetric positional `<->` gallows test (Initial-vs-Initial AND Anywhere-vs-Anywhere)
    # In v8.7 Block A3, bare gallows was tested word-INITIAL (`w[0] in ktpf`), whereas benched gallows
    # was tested ANYWHERE in word (`cth/ckh/cph/cfh in w`). Verify under strictly matched positions!
    sym_a3 = {}
    for vn in ("T0_Base_EVA", "T0c_CommaSplit_EVA", "T2_v101_Style"):
        lines_v = variant_corpora[vn]
        is_m = vn not in ("T0_Base_EVA", "T0c_CommaSplit_EVA")
        aft_n = base_n = 0
        aft_bare_ini = base_bare_ini = 0
        aft_bench_ini = base_bench_ini = 0
        aft_bare_any = base_bare_any = 0
        aft_bench_any = base_bench_any = 0
        for ln in lines_v:
            ws = ln["words"]
            aft_s = ln.get("after_fig_idx", set())
            for i, w in enumerate(ws):
                if i == 0:
                    continue
                b_ini = bool(w) and (w[0] in v87.BARE_GALLOWS)
                if is_m:
                    bn_ini = bool(w) and (w[0] in v87.BENCHED_GLYPHS)
                    bn_any = any(g in w for g in v87.BENCHED_GLYPHS)
                    b_any = any(g in w for g in v87.BARE_GALLOWS)
                else:
                    bn_ini = w.startswith(v87.BENCHED_EVA)
                    bn_any = any(g in w for g in v87.BENCHED_EVA)
                    # Strip benched ligatures first so 'cth' doesn't count as bare 't'
                    w_nob = w
                    for bg in v87.BENCHED_EVA:
                        w_nob = w_nob.replace(bg, "_")
                    b_any = any(g in w_nob for g in v87.BARE_GALLOWS)
                if i in aft_s:
                    aft_n += 1
                    aft_bare_ini += int(b_ini)
                    aft_bench_ini += int(bn_ini)
                    aft_bare_any += int(b_any)
                    aft_bench_any += int(bn_any)
                else:
                    base_n += 1
                    base_bare_ini += int(b_ini)
                    base_bench_ini += int(bn_ini)
                    base_bare_any += int(b_any)
                    base_bench_any += int(bn_any)
        or_bi, p_bi = fisher_exact([[aft_bare_ini, aft_n - aft_bare_ini], [base_bare_ini, base_n - base_bare_ini]])
        or_bni, p_bni = fisher_exact([[aft_bench_ini, aft_n - aft_bench_ini], [base_bench_ini, base_n - base_bench_ini]])
        or_ba, p_ba = fisher_exact([[aft_bare_any, aft_n - aft_bare_any], [base_bare_any, base_n - base_bare_any]])
        or_bna, p_bna = fisher_exact([[aft_bench_any, aft_n - aft_bench_any], [base_bench_any, base_n - base_bench_any]])
        sym_a3[vn] = {
            "aft_n": aft_n,
            "base_n": base_n,
            "bare_ini": (100.0 * aft_bare_ini / aft_n, 100.0 * base_bare_ini / base_n, or_bi, p_bi),
            "bench_ini": (100.0 * aft_bench_ini / aft_n, 100.0 * base_bench_ini / base_n, or_bni, p_bni),
            "bare_any": (100.0 * aft_bare_any / aft_n, 100.0 * base_bare_any / base_n, or_ba, p_ba),
            "bench_any": (100.0 * aft_bench_any / aft_n, 100.0 * base_bench_any / base_n, or_bna, p_bna),
        }

    # 7. Block A2 supplement: k=1 Lev <= 1 (including exact repeats Lev == 0, promised in Plan L38)
    lev_le1 = {}
    for vn, _ in v87.VARIANTS:
        lines_v = variant_corpora[vn]
        wl_hit = wl_tot = cp_hit = cp_tot = 0
        by_f = defaultdict(list)
        for ln in lines_v:
            by_f[ln["folio"]].append(ln)
        for fls in by_f.values():
            for idx_l, ln in enumerate(fls):
                ws = ln["words"]
                for i in range(len(ws) - 1):
                    wl_tot += 1
                    if ws[i] == ws[i + 1] or v87.levenshtein_is_1(ws[i], ws[i + 1]):
                        wl_hit += 1
                if idx_l > 0 and fls[idx_l - 1]["words"] and ws and ln.get("is_para_start"):
                    cp_tot += 1
                    w_prev, w_curr = fls[idx_l - 1]["words"][-1], ws[0]
                    if w_prev == w_curr or v87.levenshtein_is_1(w_prev, w_curr):
                        cp_hit += 1
        _, p_le1 = fisher_exact([[wl_hit, wl_tot - wl_hit], [cp_hit, cp_tot - cp_hit]])
        lev_le1[vn] = (100.0 * wl_hit / wl_tot, 100.0 * cp_hit / cp_tot, p_le1)

    return {
        "t1_types": len(set(t1_map.values())),
        "t2_types": len(set(t2_map.values())),
        "t1_inv_ok": t1_inv_ok and synth_t1_ok,
        "t2_inv_ok": t2_inv_ok and synth_t2_ok,
        "words_e4": words_e4,
        "words_e5": words_e5,
        "words_i4": words_i4,
        "words_i5": words_i5,
        "t3_regex_mismatch_corpus": t3_regex_mismatch_corpus,
        "t3_5minim_demo": t3_5minim_demo,
        "t0c_lines_checked": t0c_lines_checked,
        "t0c_fig_mismatches": t0c_fig_mismatches,
        "t0_bef_trailing_diff": t0_bef_trailing_diff,
        "decomp_shifts": decomp_shifts,
        "pe_mismatches": pe_mismatches,
        "sym_a3": sym_a3,
        "lev_le1": lev_le1,
    }


# =============================================================================
# AUDIT 0/1 GENERATOR: REPAIRED K=6 COMPACT-DM-SMOOTH & EVA-ISOMORPHIC T2 FIX
# =============================================================================
def make_eva_isomorphic_t2_decomp_fn():
    """
    Exact EVA-isomorphic decomposition for `T2_v101_Style`:
    inverts `T2` token back to canonical EVA, runs `v80.decompose_chain` (`len(rem)-len(p) >= 2`
    and `s` vs `sh` guard), and maps `(p, ms, s)` to `T2` glyphs (0 shifted types out of 7,886!).
    """
    @lru_cache(maxsize=None)
    def _decomp_iso(tw: str) -> tuple[str, tuple[str, ...], str]:
        w_eva = invert_t1_t2_word(tw, "T2_v101_Style")
        p0, ms0, s0 = v80.decompose_chain(w_eva)
        tp = v87.transform_word(p0, "T2_v101_Style")
        tms = tuple(v87.transform_word(a, "T2_v101_Style") for a in ms0)
        ts = v87.transform_word(s0, "T2_v101_Style")
        # Guarantee exact round-trip even if an atom boundary ever straddled `eee`/`iii`
        if tp + "".join(tms) + ts != tw:
            rem = tw[len(tp): len(tw) - len(ts)] if ts else tw[len(tp):]
            return tp, (rem,) if rem else (), ts
        return tp, tms, ts

    return _decomp_iso


def _fine_prev_end_unicode_aware(prev_w: str | None) -> str:
    """Unicode-aware `_fine_prev_end` preserving exact EVA suffix categories in `T2_v101_Style`."""
    if not prev_w:
        return "none"
    for suf_eva, suf_t2 in (
        ("eedy", "εdy"), ("edy", "edy"), ("eey", "εy"),
        ("aiin", "aιn"), ("ain", "ain"), ("dy", "dy"), ("ey", "ey"),
        ("ol", "ol"), ("or", "or"), ("al", "al"), ("ar", "ar"),
        ("in", "in"), ("in", "ιn"), ("y", "y"), ("s", "s"), ("r", "r"), ("m", "m"),
    ):
        if prev_w.endswith(suf_eva) or prev_w.endswith(suf_t2):
            return suf_eva
    return "oth"


def _has_collision_v3_unicode_aware(stem: str, s: str) -> bool:
    if stem and s:
        if stem.endswith("a") and s.startswith("a"):
            return True
        if stem.endswith(("i", "ι", "υ")) and s.startswith(("ai", "aι", "aυ")):
            return True
    return False


def gen_repaired_k6_corpus(
    tr_lines: list[dict],
    ens_fn,
    stems_map: dict,
    budget: int,
    te_lines: list[dict],
    folios: dict,
    sd_val: int,
    cfg: cdm.CompactDMSmoothConfig,
    n_topics: int,
    shared_caches: tuple[dict, dict],
) -> list[dict]:
    """
    Repairs Bug A4-1 in `v8.7`: uses the exact canonical `v8.5` (`analyze_v8_5a_folio_dispersion.py`)
    folio ordering, integer `default_rng` seeding, and `Categorical(pis)` per-folio topic sampling
    passed explicitly via `topic_mults=tmult` (instead of positional `wave_mults`!).
    """
    sg_cache, top_cache = shared_caches
    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(
        by_f.keys(),
        key=lambda f: (folios[f].get("quire") or "Z", folios[f].get("bifolio") or f, v72._folio_sort_key(f)),
    )
    tr_by_sk = None
    gen_by_f = {}
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        sk = ens_fn(fls[0])
        if sk not in sg_cache:
            sg_cache[sk] = b83._slice_stem_to_budget(stems_map[sk], budget)
            if n_topics > 1:
                if tr_by_sk is None:
                    tr_by_sk = defaultdict(list)
                    for ln in tr_lines:
                        tr_by_sk[ens_fn(ln)].append(ln)
                src_l = tr_by_sk[sk] if len(tr_by_sk[sk]) >= 40 else tr_lines
                top_cache[sk] = cdm.fit_folio_topics(src_l, sg_cache[sk], n_topics=n_topics, shrink_k=15.0, seed=SEED)
            else:
                top_cache[sk] = None
        sg = sg_cache[sk]
        tm_mod = top_cache[sk]
        tmult = None
        if tm_mod is not None:
            trng = np.random.default_rng(sd_val * 2027 + idx_f * 17)
            zi = int(trng.choice(len(tm_mod["pis"]), p=tm_mod["pis"]))
            tmult = tm_mod["topics"][zi]
        gen_by_f[f] = cdm.sample_folio_unified(
            sg, fls, seed=sd_val * 1009 + idx_f, cfg=cfg, wave_mults=None, topic_mults=tmult
        )
    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return out


def _worker_repaired_variant_fold(task):
    """
    Worker generating repaired `K=6` (`A3_unif_K6_l02`) 5-fold OOF corpora for a `(variant, sp_i)` pair.
    When `run_canary` is True (`sp_i == 0`), also executes the Outer + Inner `KFold(2)` Active Poison-Canary
    WITH active `K=6` topic sampling (comparing fresh-cache poisoned draws directly against `si=0, b=2186`
    clean draws), plus `Bug A4-1` (`v8.7 n_topics=6 == n_topics=1`) proof on `T0_Base_EVA` reusing Fold-0 stems!
    """
    variant, sp_i, tr_f, te_f, v_lines, folios, budgets, seeds_list, run_canary, iso_t2_fix = task
    t0 = time.time()

    orig_pe = v81._fine_prev_end
    orig_col = v82.aud._has_collision_v3
    if iso_t2_fix:
        v81._fine_prev_end = _fine_prev_end_unicode_aware
        v82.aud._has_collision_v3 = _has_collision_v3_unicode_aware
        dfn = make_eva_isomorphic_t2_decomp_fn()
        base_v = "T2_v101_Style"
    else:
        dfn = v87.make_variant_decomp_fn(variant)
        base_v = variant

    try:
        tr_set, te_set = set(tr_f), set(te_f)
        tr_l = [ln for ln in v_lines if ln["folio"] in tr_set]
        te_l = [ln for ln in v_lines if ln["folio"] in te_set]
        cfg = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False)

        ens_out, stems_out = b83._build_stem_lookup(tr_l, decomp_fn=dfn)
        inner_rs_set = sorted({s[2] for s in seeds_list})
        inner_map = {}
        for in_rs in inner_rs_set:
            ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
            sp_list = []
            for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
                itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
                ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
                ens_i, st_i = b83._build_stem_lookup(itr_l, decomp_fn=dfn)
                sp_list.append((isp_i, itr_l, ival_l, ens_i, st_i))
            inner_map[in_rs] = sp_list

        bug_a41_res = None
        if run_canary and variant == "T0_Base_EVA" and not iso_t2_fix:
            g_k6_buggy = v87._gen_unified_corpus_variant(tr_l, ens_out, stems_out, 2186, te_l, 1442, cfg, 6, ({}, {}))
            g_k1_exact = v87._gen_unified_corpus_variant(tr_l, ens_out, stems_out, 2186, te_l, 1442, cfg, 1, ({}, {}))
            tk6 = [w for ln in g_k6_buggy for w in ln["words"]]
            tk1 = [w for ln in g_k1_exact for w in ln["words"]]
            assert tk6 == tk1, "Unexpected difference between v8.7 n_topics=6 and n_topics=1!"
            bug_a41_res = {"n_tok": len(tk6), "n_same": len(tk6)}

        out_caches = {b: ({}, {}) for b in budgets}
        in_caches = {(in_rs, isp_i, b): ({}, {}) for in_rs in inner_rs_set for isp_i in (0, 1) for b in budgets}

        res = {}
        clean_outer_2186_s0 = None
        clean_inner0_2186_s0 = None
        for b in budgets:
            seeds_for_b = seeds_list if b == 2186 else seeds_list[:1]
            for si, (b_te, b_in, in_rs) in enumerate(seeds_for_b):
                syn_te = gen_repaired_k6_corpus(
                    tr_l, ens_out, stems_out, b, te_l, folios, b_te + sp_i * 29, cfg, 6, out_caches[b]
                )
                if b == 2186 and si == 0:
                    clean_outer_2186_s0 = [w for ln in syn_te for w in ln["words"]]
                syn_tr = []
                for isp_i, itr_l, ival_l, ens_i, st_i in inner_map[in_rs]:
                    s_in = gen_repaired_k6_corpus(
                        itr_l, ens_i, st_i, b, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, cfg, 6,
                        in_caches[(in_rs, isp_i, b)],
                    )
                    if b == 2186 and si == 0 and isp_i == 0:
                        clean_inner0_2186_s0 = [w for ln in s_in for w in ln["words"]]
                    syn_tr.extend({"folio": ln["folio"], "words": ln["words"]} for ln in s_in)
                syn_te_min = [{"folio": ln["folio"], "words": ln["words"]} for ln in syn_te]
                res[(variant, b, si)] = (tr_f, te_f, syn_tr, syn_te_min)

        canary_res = None
        if run_canary:
            p_tok_a = v87.transform_word("qokedy", base_v)
            p_tok_b = v87.transform_word("daiin", base_v)
            pois_te = [
                dict(ln, words=[p_tok_a if i % 2 == 0 else p_tok_b for i in range(len(ln["words"]))])
                for ln in te_l
            ]
            # Fresh caches `({}, {})` ensure `fit_folio_topics` & stem slicing run cleanly against poisoned te_l
            gp_o = gen_repaired_k6_corpus(tr_l, ens_out, stems_out, 2186, pois_te, folios, 1442, cfg, 6, ({}, {}))
            tp_o = [w for ln in gp_o for w in ln["words"]]
            assert clean_outer_2186_s0 == tp_o, f"Repaired K=6 Outer Poison-Canary FAILED on {variant}!"

            _, itr0_l, ival0_l, ens0_i, st0_i = inner_map[520][0]
            pois_iv = [
                dict(ln, words=[p_tok_b if i % 2 == 0 else p_tok_a for i in range(len(ln["words"]))])
                for ln in ival0_l
            ]
            gp_i = gen_repaired_k6_corpus(itr0_l, ens0_i, st0_i, 2186, pois_iv, folios, 5042, cfg, 6, ({}, {}))
            tp_i = [w for ln in gp_i for w in ln["words"]]
            assert clean_inner0_2186_s0 == tp_i, f"Repaired K=6 Inner KFold(2) Poison-Canary FAILED on {variant}!"
            canary_res = (len(clean_outer_2186_s0), len(tp_o), len(clean_inner0_2186_s0), len(tp_i), bug_a41_res)

        return variant, sp_i, res, canary_res, time.time() - t0
    finally:
        v81._fine_prev_end = orig_pe
        v82.aud._has_collision_v3 = orig_col


# =============================================================================
# AUDIT 1A EVALUATORS: FAST CSR-SLICED EXACT CANONICAL v8.5 & BLOCK-L2 (`min_df=2/3`)
# =============================================================================
@lru_cache(maxsize=65536)
def _word_c3_tuple(w: str) -> tuple[str, ...]:
    sw = f"^{w}$"
    return tuple("c3:" + sw[i : i + 3] for i in range(len(sw) - 2))


def _line_aware_v85_feat_dict(lines_for_folio: list[dict]) -> dict[str, float]:
    """Exact dictionary representation of `extract_folio_features(..., 'combined')` (`W:`, `bi:`, `c3:`)."""
    d: dict[str, float] = {}
    w_cnt = Counter()
    for ln in lines_for_folio:
        ws = ln["words"]
        w_cnt.update(ws)
        for a, b in zip(ws, ws[1:]):
            kb = f"bi:{a}_{b}"
            d[kb] = d.get(kb, 0.0) + 1.0
    for w, cnt in w_cnt.items():
        fc = float(cnt)
        d["W:" + w] = fc
        for kc in _word_c3_tuple(w):
            d[kc] = d.get(kc, 0.0) + fc
    return d


def _transform_dicts_to_csr(docs: list[dict[str, float]], vocab: dict[str, int]) -> scipy.sparse.csr_matrix:
    data: list[float] = []
    indices: list[int] = []
    indptr: list[int] = [0]
    get_id = vocab.get
    for d in docs:
        for k, v in d.items():
            cid = get_id(k)
            if cid is not None:
                indices.append(cid)
                data.append(v)
        indptr.append(len(indices))
    return scipy.sparse.csr_matrix(
        (np.array(data, dtype=np.float64), np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int32)),
        shape=(len(docs), len(vocab)),
    )


def eval_v85_and_block_l2_fast(
    r_map: dict[str, list[dict]],
    folds_data: list,
    subset_fols: dict[str, set[str]],
    real_d_pre: dict[str, dict[str, float]] | None = None,
) -> tuple[dict, dict]:
    """
    Fast direct-CSR document-frequency filtering (`min_df=2/3`) + `TfidfTransformer(sublinear_tf=True, norm='l2')`,
    producing 100% exact predictions matching `a84.eval_detailed_oof` (`Eval_v85_Canon`) AND `Eval_BlockL2_df2`.
    """
    from sklearn.feature_extraction.text import TfidfTransformer

    real_d = real_d_pre if real_d_pre is not None else {f: _line_aware_v85_feat_dict(fls) for f, fls in r_map.items()}
    scale = 1.0 / math.sqrt(3.0)

    v85_preds = defaultdict(lambda: ([], []))
    bl2_preds = defaultdict(lambda: ([], []))

    for tr_f, te_f, syn_tr_l, syn_te_l in folds_data:
        s_tr_m = group_lines_by_folio(syn_tr_l)
        s_te_m = group_lines_by_folio(syn_te_l)

        tr_docs = [real_d[f] for f in tr_f] + [_line_aware_v85_feat_dict(s_tr_m.get(f, [])) for f in tr_f]
        te_docs = [real_d[f] for f in te_f] + [_line_aware_v85_feat_dict(s_te_m.get(f, [])) for f in te_f]
        tr_fols_doc = list(tr_f) + list(tr_f)
        te_fols_doc = list(te_f) + list(te_f)
        y_tr = np.array([1] * len(tr_f) + [0] * len(tr_f), dtype=np.int32)
        y_te = np.array([1] * len(te_f) + [0] * len(te_f), dtype=np.int32)

        vocab_keys = sorted({k for d in tr_docs for k in d})
        vocab_map = {k: i for i, k in enumerate(vocab_keys)}
        X_tr_all = _transform_dicts_to_csr(tr_docs, vocab_map)
        X_te_all = _transform_dicts_to_csr(te_docs, vocab_map)
        is_w = np.fromiter((fn.startswith("W:") for fn in vocab_keys), dtype=bool, count=len(vocab_keys))
        is_b = np.fromiter((fn.startswith("bi:") for fn in vocab_keys), dtype=bool, count=len(vocab_keys))
        is_c = np.fromiter((fn.startswith("c3:") for fn in vocab_keys), dtype=bool, count=len(vocab_keys))

        def _fit_lr(Xtr, ytr, Xte):
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED, solver="lbfgs")
            clf.fit(Xtr, ytr)
            return clf.predict_proba(Xte)[:, 1]

        def _run_subset(tag_prefix: str, tr_mask: np.ndarray | None, te_mask: np.ndarray | None, do_modes: tuple[str, ...]):
            Xtr_s = X_tr_all if tr_mask is None else X_tr_all[tr_mask]
            Xte_s = X_te_all if te_mask is None else X_te_all[te_mask]
            if Xte_s.shape[0] < 4 or Xtr_s.shape[0] < 10:
                return
            ytr_s = y_tr if tr_mask is None else y_tr[tr_mask]
            yte_s = y_te if te_mask is None else y_te[te_mask]
            df_s = np.bincount(Xtr_s.indices, minlength=Xtr_s.shape[1])

            for m_name, col_mask in do_modes:
                idx = np.flatnonzero(col_mask & (df_s >= (3 if m_name.endswith("c3") else 2)))
                tf = TfidfTransformer(sublinear_tf=True, norm="l2")
                probs = _fit_lr(tf.fit_transform(Xtr_s[:, idx]), ytr_s, tf.transform(Xte_s[:, idx]))
                v85_preds[m_name][0].extend(yte_s.tolist())
                v85_preds[m_name][1].extend(probs.tolist())

            b_tr_list, b_te_list = [], []
            for b_mask, mdf in ((is_w, 2), (is_b, 2), (is_c, 3)):
                idx_b = np.flatnonzero(b_mask & (df_s >= mdf))
                if len(idx_b) > 0:
                    tf_b = TfidfTransformer(sublinear_tf=True, norm="l2")
                    b_tr_list.append(tf_b.fit_transform(Xtr_s[:, idx_b]) * scale)
                    b_te_list.append(tf_b.transform(Xte_s[:, idx_b]) * scale)
            probs_bl = _fit_lr(hstack(b_tr_list, format="csr"), ytr_s, hstack(b_te_list, format="csr"))
            bl2_preds[f"{tag_prefix}_cb"][0].extend(yte_s.tolist())
            bl2_preds[f"{tag_prefix}_cb"][1].extend(probs_bl.tolist())

        all_mask = np.ones(len(vocab_keys), dtype=bool)
        _run_subset("ALL", None, None, (("ALL_cb", all_mask), ("ALL_c3", is_c), ("ALL_word", is_w)))
        for stag in ("CB", "S1", "S2", "S3"):
            fset = subset_fols[stag]
            tr_m = np.array([f in fset for f in tr_fols_doc], dtype=bool)
            te_m = np.array([f in fset for f in te_fols_doc], dtype=bool)
            modes = ((f"{stag}_cb", all_mask), ("S1_c3", is_c)) if stag == "S1" else ((f"{stag}_cb", all_mask),)
            _run_subset(stag, tr_m, te_m, modes)

    def _finalize(pred_map: dict) -> dict:
        out = {}
        for k, (yt, yp) in pred_map.items():
            yt_a = np.array(yt)
            yp_a = np.array(yp)
            out[k] = (100.0 * accuracy_score(yt_a, (yp_a >= 0.5).astype(int)), float(roc_auc_score(yt_a, yp_a)))
        return out

    out_v85 = _finalize(v85_preds)
    out_bl2 = _finalize(bl2_preds)
    syn_te_all = [ln for _, _, _, ste in folds_data for ln in ste]
    wc_s = Counter(w for ln in syn_te_all for w in ln["words"])
    out_v85["hapax"] = 100.0 * sum(1 for c in wc_s.values() if c == 1) / max(1, len(wc_s))
    return out_v85, out_bl2


def _eval_v87_flat_fast(
    r_map: dict[str, list[dict]],
    folds_data: list,
    subset_fols: dict[str, set[str]],
    real_d87_pre: dict[str, dict[str, float]] | None = None,
) -> dict:
    """Fast direct-CSR exact replica of `v87._eval_oof_case_sensitive` (`combined` & `char3`)."""
    from sklearn.feature_extraction.text import TfidfTransformer

    real_d = (
        real_d87_pre
        if real_d87_pre is not None
        else {f: v87._folio_feat_dict([w for ln in fls for w in ln["words"]]) for f, fls in r_map.items()}
    )
    y_true_map = {"char3": [], "combined": []}
    y_prob_map = {"char3": [], "combined": []}
    f_all_ord = []

    for tr_f, te_f, syn_tr_l, syn_te_l in folds_data:
        s_tr_map = group_lines_by_folio(syn_tr_l)
        s_te_map = group_lines_by_folio(syn_te_l)
        docs = []
        y_tr = []
        for f in tr_f:
            docs.append(real_d[f]); y_tr.append(1)
            docs.append(v87._folio_feat_dict([w for ln in s_tr_map.get(f, []) for w in ln["words"]])); y_tr.append(0)
        n_tr = len(docs)
        y_te = []
        for f in te_f:
            docs.append(real_d[f]); y_te.append(1); f_all_ord.append(f)
            docs.append(v87._folio_feat_dict([w for ln in s_te_map.get(f, []) for w in ln["words"]])); y_te.append(0); f_all_ord.append(f)

        vocab_keys = sorted({k for d in docs for k in d})
        vocab_map = {k: i for i, k in enumerate(vocab_keys)}
        X_all = _transform_dicts_to_csr(docs, vocab_map)
        idx_c = np.fromiter((i for i, fn in enumerate(vocab_keys) if fn.startswith("C:")), dtype=np.int32)
        for feat_tag, X_sub in (("char3", X_all[:, idx_c]), ("combined", X_all)):
            tf = TfidfTransformer(sublinear_tf=True, norm="l2")
            X_tr = tf.fit_transform(X_sub[:n_tr])
            X_te = tf.transform(X_sub[n_tr:])
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED, solver="lbfgs")
            clf.fit(X_tr, y_tr)
            y_true_map[feat_tag].extend(y_te)
            y_prob_map[feat_tag].extend(clf.predict_proba(X_te)[:, 1].tolist())

    all_preds = {k: (np.array(y_true_map[k]), np.array(y_prob_map[k]), f_all_ord) for k in ("char3", "combined")}

    def _score_sub(feat_tag: str, fset: set[str] | None = None) -> tuple[float, float]:
        yt, yp, fls = all_preds[feat_tag]
        if fset is not None:
            mask = np.array([f in fset for f in fls], dtype=bool)
            yt, yp = yt[mask], yp[mask]
        return 100.0 * accuracy_score(yt, (yp >= 0.5).astype(int)), float(roc_auc_score(yt, yp))

    return {
        "ALL_cb": _score_sub("combined"),
        "S1_c3": _score_sub("char3", subset_fols["S1"]),
    }


def _eval_single_cv_job(args):
    tag_v, b, si, r_map_v, real_d85, real_d87, folds_d, subset_fols = args
    ev_v85, ev_bl2 = eval_v85_and_block_l2_fast(r_map_v, folds_d, subset_fols, real_d_pre=real_d85)
    ev_v87 = _eval_v87_flat_fast(r_map_v, folds_d, subset_fols, real_d87_pre=real_d87)
    return tag_v, b, si, ev_v85, ev_bl2, ev_v87


# =============================================================================
# AUDIT 1B: SAME-DEFINITION CHARACTER ENTROPY (H1, H2_int, H2_bnd, H2_str) ON NL CONTROLS
# =============================================================================
ITALIAN_T2_RULES = [
    ("gli", "λ"), ("sch", "ξ"), ("ch", "χ"), ("gh", "γ"), ("qu", "ψ"), ("sc", "σ"), ("gn", "ν"),
    ("ll", "Ł"), ("ss", "Ś"), ("tt", "Ť"), ("nn", "Ń"), ("rr", "Ř"), ("pp", "Ƥ"), ("cc", "Ć"),
    ("mm", "Μ"), ("ff", "Ƒ"), ("ee", "ε"), ("ii", "ι"), ("oo", "ω"),
]
LATIN_T2_RULES = [
    ("qu", "ψ"), ("ch", "χ"), ("ph", "φ"), ("th", "θ"), ("ae", "æ"), ("oe", "œ"),
    ("ll", "Ł"), ("ss", "Ś"), ("tt", "Ť"), ("nn", "Ń"), ("rr", "Ř"), ("pp", "Ƥ"), ("cc", "Ć"),
    ("mm", "Μ"), ("ff", "Ƒ"), ("ee", "ε"), ("ii", "ι"), ("uu", "υ"),
]


def transform_nl_words(words: list[str], lang: str, mode: str) -> list[str]:
    if mode == "raw":
        return words
    rules = ITALIAN_T2_RULES if lang == "it" else LATIN_T2_RULES
    if mode == "T2_lig":
        out = []
        for w in words:
            s = w
            for src, dst in rules:
                if src in s:
                    s = s.replace(src, dst)
            out.append(s)
        return out
    if mode == "T3_gem":
        dig_rules = rules[:7] if lang == "it" else rules[:6]
        out = []
        for w in words:
            s = w
            for src, dst in dig_rules:
                if src in s:
                    s = s.replace(src, dst)
            # Collapse all consecutive geminate/double letters (cc->c, ll->l, ee->e, ii->i, etc.)
            s = re.sub(r"(.)\1+", r"\1", s)
            out.append(s)
        return out
    raise ValueError(mode)


def compute_unified_entropy_metrics(words: list[str]) -> dict:
    """Computes Tokens, Types, Glyphs, Hapax%, MeanLen, H1, H2_int (v8.7), H2_bnd (^w$), and H2_str."""
    n_tok = len(words)
    wc = Counter(words)
    n_typ = len(wc)
    hapax_pct = 100.0 * sum(1 for c in wc.values() if c == 1) / max(1, n_typ)
    mean_len = float(np.mean([len(w) for w in words])) if words else 0.0

    c1 = Counter()
    bg_int, ctx_int = Counter(), Counter()
    for w in words:
        for ch in w:
            c1[ch] += 1
        for i in range(len(w) - 1):
            a, b = w[i], w[i + 1]
            bg_int[(a, b)] += 1
            ctx_int[a] += 1
    stream = " ".join(words)
    bg_str, ctx_str = Counter(), Counter()
    for i in range(len(stream) - 1):
        a, b = stream[i], stream[i + 1]
        bg_str[(a, b)] += 1
        ctx_str[a] += 1

    tot_c1 = sum(c1.values())
    h1 = -sum((v / tot_c1) * math.log2(v / tot_c1) for v in c1.values())
    tot_i = sum(bg_int.values())
    h2_int = -sum((v / tot_i) * math.log2(v / ctx_int[a]) for (a, _), v in bg_int.items())
    h2_bnd = float(compute_h2_char(words))
    tot_s = sum(bg_str.values())
    h2_str = -sum((v / tot_s) * math.log2(v / ctx_str[a]) for (a, _), v in bg_str.items())
    return {
        "n_tok": n_tok,
        "n_typ": n_typ,
        "n_glyphs": len(c1),
        "hapax_pct": hapax_pct,
        "mean_len": mean_len,
        "h1": h1,
        "h2_int": h2_int,
        "h2_bnd": h2_bnd,
        "h2_str": h2_str,
    }


def run_nl_h2_comparison(base_body_lines: list[dict], variant_corpora: dict[str, list[dict]]) -> list[tuple[str, dict]]:
    dante_204, _, _, _, _, _ = a83.build_clean_nl_corpus(
        "data/external/naibbe/divina_commedia.txt", base_body_lines, "I"
    )
    pliny_107, _, _, _, _, _ = a83.build_clean_nl_corpus(
        "data/external/naibbe/nathist_book16.txt", base_body_lines, "A"
    )
    dante_ws_204 = [w for ln in dante_204 for w in ln["words"]]
    pliny_ws_107 = [w for ln in pliny_107 for w in ln["words"]]
    dante_ws_107 = dante_ws_204[: len(pliny_ws_107)]

    rows = []
    for vn, _ in v87.VARIANTS:
        ws_v = [w for ln in variant_corpora[vn] for w in ln["words"]]
        rows.append((f"Voynich:{vn}", compute_unified_entropy_metrics(ws_v)))

    rows.append(("NL:Dante_Italian_204f_Raw", compute_unified_entropy_metrics(dante_ws_204)))
    rows.append(("NL:Dante_Italian_204f_T2Lig", compute_unified_entropy_metrics(transform_nl_words(dante_ws_204, "it", "T2_lig"))))
    rows.append(("NL:Dante_Italian_204f_T3Gem", compute_unified_entropy_metrics(transform_nl_words(dante_ws_204, "it", "T3_gem"))))
    rows.append(("NL:Dante_Italian_107f_Raw", compute_unified_entropy_metrics(dante_ws_107)))
    rows.append(("NL:Pliny_Latin_107f_Raw", compute_unified_entropy_metrics(pliny_ws_107)))
    rows.append(("NL:Pliny_Latin_107f_T2Lig", compute_unified_entropy_metrics(transform_nl_words(pliny_ws_107, "la", "T2_lig"))))
    rows.append(("NL:Pliny_Latin_107f_T3Gem", compute_unified_entropy_metrics(transform_nl_words(pliny_ws_107, "la", "T3_gem"))))
    return rows


# =============================================================================
# AUDIT 2: EXHAUSTIVE PHYSICAL-LINE & MISSED-CASE AUDIT OF ZL3b-n.txt (BLOCK B)
# =============================================================================
def run_exhaustive_block_b_audit(filepath: str) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()

    OPEN_LEG = {"@132;", "@155;", "@167;", "@181;", "@183;", "@213;", "@216;"}
    CLOSE_LEG = {"@133;", "@168;", "@196;"}
    V87_EXT_BRACES = {"{ckhh}", "{cthh}", "{cphh}", "{cfhh}", "{ikh}", "{ith}", "{iph}", "{ifh}"}

    n_phys = len(raw_lines)
    n_blank_or_hash = 0
    n_folio_headers = 0
    n_loci = 0
    n_unmatched = 0

    in_comment_at = []
    inline_stroke_notes = []
    unpaired_or_multipair = []
    non_overhang_multi_at = []
    p1_tok0_single_at = []
    at_braces_non_split = Counter()

    pbody_lines = 0
    pbody_p1_lines = 0
    ext_all_occ = defaultdict(Counter)     # brace -> {is_p1: occ_count}
    ext_all_lines = defaultdict(Counter)   # brace -> {is_p1: line_count}
    tok_idx_discrepancies = []

    for lno, ln in enumerate(raw_lines, 1):
        s = ln.strip()
        if not s or s.startswith("#"):
            n_blank_or_hash += 1
            continue
        if re.match(r"^<([^>\.]+)>\s+<!", s):
            n_folio_headers += 1
            continue
        m = re.match(r"^<([^>\.]+)\.([^,>]+),([^>]+)>\s+(.*)$", s)
        if not m:
            n_unmatched += 1
            continue
        n_loci += 1
        fol, lnum, ltype, raw = m.groups()
        loc = f"{fol}.{lnum},{ltype}"
        base_t = ltype[1:] if ltype and ltype[0] in "@+=*&~/" else ltype
        is_pbody = base_t.startswith("P") and not base_t.startswith("Pb")

        # 1. Inspect inline <! ... > comments BEFORE stripping
        for cm in re.findall(r"<!.*?>", raw):
            if re.search(r"@\d+;", cm):
                in_comment_at.append((loc, cm, raw))
            if any(k in cm.lower() for k in ("bar", "over", "split", "gallows", "arch", "span", "plume", "bridge")):
                inline_stroke_notes.append((loc, cm, raw))

        txt_nc = re.sub(r"<!.*?>", "", raw)
        is_p1 = "<%>" in txt_nc
        if is_pbody:
            pbody_lines += 1
            if is_p1:
                pbody_p1_lines += 1

        codes = re.findall(r"@\d+;", txt_nc)
        n_op = sum(1 for c in codes if c in OPEN_LEG)
        n_cl = sum(1 for c in codes if c in CLOSE_LEG)

        # 2. Check unpaired or >=2 pairs on a single line (`re.finditer` vs `re.search`)
        all_open_matches = list(re.finditer(
            r"(?:\{[^}]*(?:@132;|@155;|@167;|@181;|@183;|@213;|@216;)[^}]*\}|(?:@132;|@155;|@167;|@181;|@183;|@213;|@216;))",
            txt_nc,
        ))
        all_close_matches = list(re.finditer(
            r"(?:\{[^}]*(?:@133;|@168;|@196;)[^}]*\}|(?:@133;|@168;|@196;))",
            txt_nc,
        ))
        if n_op != n_cl or len(all_open_matches) > 1 or len(all_close_matches) > 1:
            unpaired_or_multipair.append((loc, n_op, n_cl, codes, raw))

        # Verify tok_idx under strict word-boundary splitting ('.'/'<->' vs '.'/','/'<->') vs v8.7's `.count('.')`
        if len(all_open_matches) == 1 and len(all_close_matches) == 1:
            m_op = all_open_matches[0]
            pref_clean = re.sub(r"<[^>]+>", " ", txt_nc[: m_op.start()]).lstrip()
            tok_dot = pref_clean.strip().count(".")
            # Split preserving trailing empty string if separator immediately precedes m_op; last element is current word prefix
            tok_ws_dot = len([x for x in re.split(r"[\.\s]+", pref_clean)[:-1] if x]) if pref_clean else 0
            tok_ws_comma = len([x for x in re.split(r"[\.,\s]+", pref_clean)[:-1] if x]) if pref_clean else 0
            if tok_dot != tok_ws_dot or tok_dot != tok_ws_comma:
                tok_idx_discrepancies.append((loc, tok_dot, tok_ws_dot, tok_ws_comma, txt_nc[: m_op.end() + 10]))

        # 3. Inspect all OTHER lines with >=2 @NNN; codes
        if len(codes) >= 2 and not (n_op == 1 and n_cl == 1):
            non_overhang_multi_at.append((loc, codes, txt_nc))

        # 4. Inspect paragraph-initial Token-0 single @NNN; occurrences (not in paired split gallows)
        if is_pbody and is_p1 and codes and not (n_op == 1 and n_cl == 1):
            first_tok = [x for x in re.split(r"[\.\s]+", re.sub(r"<[^>]+>", " ", txt_nc)) if x][0]
            if re.search(r"@\d+;", first_tok):
                p1_tok0_single_at.append((loc, first_tok, txt_nc[:72]))

        # 5. Inspect all `{...}` braces in P_body: @NNN;-bearing non-split braces & ALL multi-gallows/plumed braces
        for br in re.findall(r"\{[^}]+\}", txt_nc):
            if re.search(r"@\d+;", br) and not any(c in br for c in (OPEN_LEG | CLOSE_LEG)):
                at_braces_non_split[br] += 1
        if is_pbody:
            line_braces = re.findall(r"\{[^}]+\}", txt_nc)
            seen_on_line = set()
            for br in line_braces:
                # Any extended/compound/plumed gallows brace (`hh`, `i/y/a`-benched gallows, or plumed gallows `'`)
                is_ext_gal = (
                    br in V87_EXT_BRACES
                    or ("h" in br and any(g in br for g in ("k", "t", "p", "f")) and (
                        "hh" in br or "'" in br or br.startswith(("{i", "{y", "{ai", "{ch", "{@"))
                    ))
                )
                if is_ext_gal and not any(c in br for c in (OPEN_LEG | CLOSE_LEG)):
                    ext_all_occ[br][is_p1] += 1
                    seen_on_line.add(br)
            for br in seen_on_line:
                ext_all_lines[br][is_p1] += 1

    # Disjoint line-level Fisher exact test vs v8.7 unsubtracted occurrence-level Fisher test
    v87_8_audit = []
    omitted_ext_audit = []
    tot_omitted_occ = 0
    tot_omitted_p1_occ = 0
    for br, occ_c in sorted(ext_all_occ.items(), key=lambda kv: (-sum(kv[1].values()), kv[0])):
        o_p1, o_np = occ_c[True], occ_c[False]
        l_p1, l_np = ext_all_lines[br][True], ext_all_lines[br][False]
        or_disj, p_disj = fisher_exact([
            [l_p1, l_np],
            [pbody_p1_lines - l_p1, (pbody_lines - pbody_p1_lines) - l_np],
        ])
        if br in V87_EXT_BRACES:
            or_v87, p_v87 = fisher_exact([[o_p1, o_np], [pbody_p1_lines, pbody_lines - pbody_p1_lines]])
            v87_8_audit.append((br, o_p1 + o_np, o_p1, l_p1 + l_np, l_p1, or_v87, p_v87, or_disj, p_disj))
        else:
            omitted_ext_audit.append((br, o_p1 + o_np, o_p1, or_disj, p_disj))
            tot_omitted_occ += (o_p1 + o_np)
            tot_omitted_p1_occ += o_p1

    return {
        "n_phys": n_phys,
        "n_blank_or_hash": n_blank_or_hash,
        "n_folio_headers": n_folio_headers,
        "n_loci": n_loci,
        "n_ivtff_noncomment": n_folio_headers + n_loci,
        "n_unmatched": n_unmatched,
        "in_comment_at": in_comment_at,
        "inline_stroke_notes": inline_stroke_notes,
        "unpaired_or_multipair": unpaired_or_multipair,
        "non_overhang_multi_at": non_overhang_multi_at,
        "p1_tok0_single_at": p1_tok0_single_at,
        "at_braces_non_split": at_braces_non_split,
        "tok_idx_discrepancies": tok_idx_discrepancies,
        "v87_8_audit": v87_8_audit,
        "omitted_ext_audit": omitted_ext_audit,
        "tot_omitted_occ": tot_omitted_occ,
        "tot_omitted_p1_occ": tot_omitted_p1_occ,
    }


# =============================================================================
# MAIN ENTRYPOINT (`--smoke` <= 15s & FULL PRODUCTION AUDIT < 600s)
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast verification smoke test (<=15s)")
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 118)
    print("Phase v8.7-r (Carbon Adversarial Peer-Review Audit): EVA Sensitivity (Block A) & 2D Split-Gallows Audit (Block B)")
    print("=" * 118)
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | SciPy {scipy.__version__} | scikit-learn {sklearn.__version__}")
    print(f"SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED')} | BLAS threads = {os.environ.get('OMP_NUM_THREADS')}")

    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256, f"ZL3b-n.txt SHA-256 mismatch: {sha_pre}"
    print(f"ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")

    folios, folio_order, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    base_body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    variant_corpora = {vn: v87.build_variant_corpus(base_body_lines, vn) for vn, _ in v87.VARIANTS}

    r_map = group_lines_by_folio(base_body_lines)
    b_fols = sorted(r_map.keys())
    q_groups = [r_map[f][0]["quire"] or "UNK" for f in b_fols]
    subset_fols = {
        "CB": {f for f in b_fols if r_map[f][0]["lang"] == "B"},
        "S1": {f for f in b_fols if r_map[f][0]["hand"] == "1"},
        "S2": {f for f in b_fols if r_map[f][0]["hand"] == "2"},
        "S3": {f for f in b_fols if r_map[f][0]["hand"] == "3"},
    }
    gkf_folds = [
        ([b_fols[i] for i in tri], [b_fols[i] for i in tei])
        for tri, tei in GroupKFold(n_splits=5).split(b_fols, groups=q_groups)
    ]

    # -------------------------------------------------------------------------
    # [AUDIT 0] PARITY, BOUNDARY CASES, BUG A4-1 PROOF & ZERO-LEAKAGE
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("[AUDIT 0] LOG-TO-REPORT 1:1 PARITY, TRANSLITERATION BOUNDARY CASES & BUG A4-1 DISSECTION")
    print("=" * 118)
    par = verify_v87_log_and_report_parity(
        "logs/run_v8_7_eva_sensitivity_and_2d_audit.log",
        "docs/reports/voynich_v8_7_eva_sensitivity_and_2d_audit_report.md",
    )
    assert par["parity_ok"], f"Report/Log mismatch tokens: {par['missing_tokens']}"
    print(f"  [0.1] v8.7 Report <-> Log 1-to-1 Numerical Parity: {par['checked_tokens']}/{par['checked_tokens']} tokens VERIFIED (0 mismatches)")

    ec = audit_transliteration_edge_cases(base_body_lines, variant_corpora)
    assert ec["t1_inv_ok"] and ec["t2_inv_ok"] and ec["t0c_fig_mismatches"] == 0
    print(f"  [0.2] Bijectivity & Inverse-Decode Audit: T1 types={ec['t1_types']}/7886 (inv_ok={ec['t1_inv_ok']}) | "
          f"T2 types={ec['t2_types']}/7886 (inv_ok={ec['t2_inv_ok']})")
    print(f"  [0.3] 4+/5+ Minim Runs in P_body: eeee={len(ec['words_e4'])} types {ec['words_e4']}, eeeee={len(ec['words_e5'])} | "
          f"iiii={len(ec['words_i4'])} {ec['words_i4']}, iiiii={len(ec['words_i5'])}")
    print(f"        T3 `.replace('eee','e').replace('ee','e')` vs `re.sub(r'e+','e')`: corpus_mismatches={len(ec['t3_regex_mismatch_corpus'])}/7886 "
          f"(hypothetical 5-minim 'keeeeey': replace='{ec['t3_5minim_demo'][0]}' vs regex='{ec['t3_5minim_demo'][1]}')")
    print(f"  [0.4] T0c `<->` Sentinel Index Audit: {ec['t0c_lines_checked']}/{ec['t0c_lines_checked']} lines exact match "
          f"(0 mismatches; line-final `<->` before_fig extra count vs v72 = {ec['t0_bef_trailing_diff']} lines)")
    for vn in ("T1_Ligature_Merged", "T2_v101_Style", "T3_Allograph_Collapsed"):
        ds = ec["decomp_shifts"][vn]
        pm = ec["pe_mismatches"][vn]
        top_str = ", ".join(f"{w}({c}):{iso}->{got}" for w, _, iso, got, c in ds["top5"][:3])
        print(f"  [0.5] {vn:<22} | decomp_shift (>=2 -> >=1 rule): {ds['n_types']} types / {ds['n_tokens']} tok ({ds['pct_tokens']:.2f}%) [{top_str}]")
        print(f"        {'':<22} | `_fine_prev_end` ASCII-suffix drift: {pm['n_tokens']} tok ({pm['pct_tokens']:.2f}%) {pm['top_buckets'][:3]}")

    print("\n  [0.6] Block A2 Supplement — Within-Line vs Cross-<%> `k=1 Lev <= 1` (Exact Repeats Included, Plan L38):")
    for vn, _ in v87.VARIANTS:
        wl_r, cp_r, p_v = ec["lev_le1"][vn]
        print(f"        {vn:<23} | WithinLine(Lev<=1)={wl_r:5.2f}% vs Cross<%>(Lev<=1)={cp_r:5.2f}% | Fisher p={p_v:.3e}")

    print("\n  [0.7] Block A3 Symmetric Position Control — Word-Initial vs Word-Initial & Anywhere vs Anywhere (`<->` Interior):")
    for vn, d in ec["sym_a3"].items():
        bi, bni, ba, bna = d["bare_ini"], d["bench_ini"], d["bare_any"], d["bench_any"]
        print(f"        {vn:<22} (N={d['aft_n']}) | INIT Bare={bi[0]:.1f}%/{bi[1]:.1f}% (OR={bi[2]:.2f}, p={bi[3]:.2e}) vs "
              f"INIT Bench={bni[0]:.1f}%/{bni[1]:.1f}% (OR={bni[2]:.2f}, p={bni[3]:.2e})")
        print(f"        {'':<30} | ANYW Bare={ba[0]:.1f}%/{ba[1]:.1f}% (OR={ba[2]:.2f}, p={ba[3]:.2e}) vs "
              f"ANYW Bench={bna[0]:.1f}%/{bna[1]:.1f}% (OR={bna[2]:.2f}, p={bna[3]:.2e})")

    # -------------------------------------------------------------------------
    # [AUDIT 1B] NATURAL-LANGUAGE CONTROLS SAME-DEFINITION H2 COMPARISON
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("[AUDIT 1B] SAME-DEFINITION CHARACTER CONDITIONAL ENTROPY (H1, H2_int, H2_bnd [^w$], H2_str) vs NL CONTROLS")
    print("=" * 118)
    nl_rows = run_nl_h2_comparison(base_body_lines, variant_corpora)
    print(f"{'Corpus / Variant':<32} | {'Tokens':>6} {'Types':>5} {'Glyphs':>6} {'Hapax%':>7} {'MeanLen':>7} | "
          f"{'H1(b)':>6} {'H2_int':>7} {'H2_bnd':>7} {'H2_str':>7}")
    print("-" * 110)
    for label, m in nl_rows:
        print(f"{label:<32} | {m['n_tok']:6d} {m['n_typ']:5d} {m['n_glyphs']:6d} {m['hapax_pct']:6.2f}% {m['mean_len']:7.3f} | "
              f"{m['h1']:6.3f} {m['h2_int']:7.3f} {m['h2_bnd']:7.3f} {m['h2_str']:7.3f}")

    nl_map = dict(nl_rows)
    d_h2_t2_it = nl_map["NL:Dante_Italian_204f_T2Lig"]["h2_int"] - nl_map["Voynich:T2_v101_Style"]["h2_int"]
    d_h2_t3_it = nl_map["NL:Dante_Italian_204f_T3Gem"]["h2_int"] - nl_map["Voynich:T3_Allograph_Collapsed"]["h2_int"]
    d_h2_t2_la = nl_map["NL:Pliny_Latin_107f_T2Lig"]["h2_int"] - nl_map["Voynich:T2_v101_Style"]["h2_int"]
    d_h2_t3_la = nl_map["NL:Pliny_Latin_107f_T3Gem"]["h2_int"] - nl_map["Voynich:T3_Allograph_Collapsed"]["h2_int"]
    print(f"\n  [H2 Gap Summary (Matched Orthography Reduction)]:")
    print(f"    Dante Italian (T2Lig) - Voynich T2 : dH2_int = +{d_h2_t2_it:.3f} bits | Pliny Latin (T2Lig) - Voynich T2 : dH2_int = +{d_h2_t2_la:.3f} bits")
    print(f"    Dante Italian (T3Gem) - Voynich T3 : dH2_int = +{d_h2_t3_it:.3f} bits | Pliny Latin (T3Gem) - Voynich T3 : dH2_int = +{d_h2_t3_la:.3f} bits")

    # -------------------------------------------------------------------------
    # [AUDIT 2] EXHAUSTIVE PHYSICAL-LINE & MISSED-CASE AUDIT OF ZL3b-n.txt (BLOCK B)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("[AUDIT 2] EXHAUSTIVE ZL3b-n.txt LINE/COMMENT/@NNN;/BRACE AUDIT (BLOCK B COMPLETENESS CHECK)")
    print("=" * 118)
    b2 = run_exhaustive_block_b_audit("ZL3b-n.txt")
    assert b2["n_unmatched"] == 0 and len(b2["unpaired_or_multipair"]) == 0 and len(b2["tok_idx_discrepancies"]) == 0
    print(f"  [2.1] Exact Physical Line Accounting: {b2['n_phys']:,} lines = {b2['n_blank_or_hash']:,} comment/blank + "
          f"{b2['n_folio_headers']} folio headers (all 227 non-empty) + {b2['n_loci']:,} loci (unmatched={b2['n_unmatched']})")
    print(f"        (Clarifies v8.7 banner/plan '5,612 loci / 226 folios': 227 folio headers + 5,385 loci = {b2['n_ivtff_noncomment']:,} non-comment lines)")
    print(f"  [2.2] In-Comment `@NNN;` Codes Stripped Before v8.7 Scan: {len(b2['in_comment_at'])} occurrences (0 split gallows):")
    for loc, cm, _ in b2["in_comment_at"]:
        print(f"        - {loc:<16} {cm}")
    print(f"  [2.3] Unpaired or Multi-Pair Split-Gallows Loci (`re.finditer` check): {len(b2['unpaired_or_multipair'])} (0 missed pairs beyond the 18!)")
    print(f"  [2.4] Other Multi-`@NNN;` Lines in ZL3b-n.txt: {len(b2['non_overhang_multi_at'])} lines (all single-glyph weirdos / f57v key rings; 0 overhangs)")
    print(f"  [2.5] `<%>` Token-0 Single `@NNN;` Initials (non-split): {len(b2['p1_tok0_single_at'])} loci "
          f"({[x[0] + ':' + x[1] for x in b2['p1_tok0_single_at']]})")
    print(f"  [2.6] Non-Split `@NNN;` Ligature Braces: {sum(b2['at_braces_non_split'].values())} occurrences across {len(b2['at_braces_non_split'])} brace types")
    print(f"  [2.7] Inline Physical-Stroke Comments Audited: {len(b2['inline_stroke_notes'])} "
          f"({[(loc, cm) for loc, cm, _ in b2['inline_stroke_notes']]})")
    print(f"        -> f54v.1 `ckhey<!bar interrupted>` visually verified on Beinecke high-res scan: internal gap in `ckh` bench bar (NOT an overhang)")
    print(f"  [2.8] Overhang `tok_idx` Strict Separator Check ('.' vs '.'+','+'<->'): {len(b2['tok_idx_discrepancies'])} discrepancies across all 18 loci")

    print("\n  [2.9] Disjoint Line-Level Fisher Exact Audit of v8.7's 8 Extended Braces + 18 Omitted Multi-Stem/Plumed Gallows Braces:")
    print(f"        {'Brace':<18} | {'Occ':>3} {'Occ<%>':>6} | {'Lines':>5} {'Ln<%>':>5} | {'v8.7 OR / p (unsub)':>21} | {'Disjoint Line OR / p':>21}")
    print("        " + "-" * 90)
    for br, occ, op1, lns, lp1, or_old, p_old, or_new, p_new in b2["v87_8_audit"]:
        print(f"        {br:<18} | {occ:3d} {op1:6d} | {lns:5d} {lp1:5d} | {or_old:7.2f} / {p_old:10.3e} | {or_new:7.2f} / {p_new:10.3e}")
    print(f"        Omitted Extended/Plumed Multi-Stem Gallows Braces in P_body: {b2['tot_omitted_occ']} occurrences "
          f"({b2['tot_omitted_p1_occ']} in `<%>` = {100.0 * b2['tot_omitted_p1_occ'] / max(1, b2['tot_omitted_occ']):.1f}%):")
    om_str = ", ".join(f"{br}:{tot}({p1}<%>)" for br, tot, p1, _, _ in b2["omitted_ext_audit"])
    print(f"        -> {om_str}")

    # -------------------------------------------------------------------------
    # SMOKE EXIT OR FULL 3-SEED QUIRE-DISJOINT GKF(5) REPAIRED K=6 EVALUATION
    # -------------------------------------------------------------------------
    if args.smoke:
        print("\n[SMOKE TEST] Running Repaired K=6 Fold-0 Seed-0 Bug A4-1 Proof + Poison-Canary + CSR Evaluator Parity...")
        tr_f0, te_f0 = gkf_folds[0]
        _, _, res_f, can_f, el = _worker_repaired_variant_fold(
            ("T0_Base_EVA", 0, tr_f0, te_f0, variant_corpora["T0_Base_EVA"], folios, [2186], [THREE_SEEDS_GKF[0]], True, False)
        )
        f_tup = res_f[("T0_Base_EVA", 2186, 0)]
        bug_d = can_f[4]
        # Verify CSR fast evaluator matches canonical `a84.eval_detailed_oof` to 1e-12 on Fold-0
        ev_fast_85, _ = eval_v85_and_block_l2_fast(r_map, [f_tup], subset_fols)
        s_tr_m = group_lines_by_folio(f_tup[2])
        s_te_m = group_lines_by_folio(f_tup[3])
        sp1 = [([(r_map[f], 1) for f in tr_f0] + [(s_tr_m[f], 0) for f in tr_f0],
                [(r_map[f], 1) for f in te_f0] + [(s_te_m[f], 0) for f in te_f0])]
        ev_ref = a84.eval_detailed_oof(sp1, "combined", seed=SEED)
        assert abs(ev_fast_85["ALL_cb"][0] - ev_ref["acc"]) < 1e-12
        assert abs(ev_fast_85["ALL_cb"][1] - ev_ref["auc"]) < 1e-12
        print(f"  Bug A4-1 No-Op Proof : v8.7(K=6) == v8.7(K=1) on {bug_d['n_same']}/{bug_d['n_tok']} tokens (100.000% identical)")
        print(f"  Repaired K=6 Canary  : Outer={can_f[0]}/{can_f[1]} (100.000%) | Inner={can_f[2]}/{can_f[3]} (100.000%) ({el:.1f}s)")
        print(f"  CSR vs v8.5 Ref Eval : acc_diff={abs(ev_fast_85['ALL_cb'][0] - ev_ref['acc']):.2e}, auc_diff={abs(ev_fast_85['ALL_cb'][1] - ev_ref['auc']):.2e}")
        sha_post = sha256_file("ZL3b-n.txt")
        assert sha_post == EXPECTED_SHA256
        print(f"\n[SMOKE TEST PASSED] Elapsed: {time.time() - t0:.2f}s")
        print(f"ZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
        return

    print("\n" + "=" * 118)
    print("[AUDIT 0.8, 0.9 & AUDIT 1A] BUG A4-1 PROOF, REPAIRED K=6 ALL-5-VARIANT CANARY & 3-SEED GKF(5) RE-EVALUATION")
    print("=" * 118)
    budgets = [2186, 4493]
    gen_tasks = []
    # Longest-job-first scheduling (`sp_i == 0` canary folds first, `T0c` 34k-token folds first, short `T2_iso_fix` last)
    v_order = ["T0c_CommaSplit_EVA", "T0_Base_EVA", "T1_Ligature_Merged", "T2_v101_Style", "T3_Allograph_Collapsed"]
    for sp_i in (0, 1, 2, 3, 4):
        tr_f, te_f = gkf_folds[sp_i]
        for vname in v_order:
            gen_tasks.append((vname, sp_i, tr_f, te_f, variant_corpora[vname], folios, budgets, THREE_SEEDS_GKF, sp_i == 0, False))
    for sp_i in (0, 1, 2, 3, 4):
        tr_f, te_f = gkf_folds[sp_i]
        gen_tasks.append(("T2_iso_fix", sp_i, tr_f, te_f, variant_corpora["T2_v101_Style"], folios, [2186], [THREE_SEEDS_GKF[0]], False, True))

    t_gen0 = time.time()
    collected = defaultdict(dict)
    canaries = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for vname, sp_i, res_map, can_res, _ in ex.map(_worker_repaired_variant_fold, gen_tasks):
            for k, v in res_map.items():
                collected[k][sp_i] = v
            if can_res is not None:
                canaries[vname] = can_res
    gen_el = time.time() - t_gen0

    bug_d = canaries["T0_Base_EVA"][4]
    print(f"  [0.8] CRITICAL FINDING (Bug A4-1 Proof): v8.7 L596 passed `top_c[sk]` to 5th positional arg (`wave_mults`) instead of `topic_mults`!")
    print(f"        Fold-0 `v8.7(n_topics=6)` vs `v8.7(n_topics=1)`: {bug_d['n_same']}/{bug_d['n_tok']} tokens (100.000% BIT-IDENTICAL -> K=6 was inactive!)")
    print("\n  [0.9] Repaired K=6 Active Poison-Canary Zero-Leakage Audit across ALL 5 Variants (Fold-0 Outer & Inner KFold(2)):")
    for vname, _ in v87.VARIANTS:
        c = canaries[vname]
        print(f"    {vname:<23} | Outer={c[0]}/{c[1]} (100.000% identical) | Inner KFold(2)={c[2]}/{c[3]} (100.000% identical)")
    print(f"  [Generated 21 full 5-fold CVs (5 variants x 3 seeds @2186 + 5 variants x Seed-0 @4493 + T2_iso_fix @2186) in {gen_el:.1f}s]", flush=True)

    t_ev0 = time.time()
    single_jobs = []
    for vname, _ in v87.VARIANTS:
        r_map_v = group_lines_by_folio(variant_corpora[vname])
        rd85 = {f: _line_aware_v85_feat_dict(fls) for f, fls in r_map_v.items()}
        rd87 = {f: v87._folio_feat_dict([w for ln in fls for w in ln["words"]]) for f, fls in r_map_v.items()}
        for b in budgets:
            s_idxs = (0, 1, 2) if b == 2186 else (0,)
            for si in s_idxs:
                single_jobs.append((vname, b, si, r_map_v, rd85, rd87, [collected[(vname, b, si)][sp_i] for sp_i in range(5)], subset_fols))
        if vname == "T2_v101_Style":
            single_jobs.append(("T2_iso_fix", 2186, 0, r_map_v, rd85, rd87, [collected[("T2_iso_fix", 2186, 0)][sp_i] for sp_i in range(5)], subset_fols))

    res_v85 = defaultdict(dict)
    res_bl2 = defaultdict(dict)
    res_v87 = defaultdict(dict)
    with ProcessPoolExecutor(max_workers=2) as ex:
        for tag_v, b, si, ev85, ebl2, ev87 in ex.map(_eval_single_cv_job, single_jobs):
            res_v85[(tag_v, b)][si] = ev85
            res_bl2[(tag_v, b)][si] = ebl2
            res_v87[(tag_v, b)][si] = ev87
    print(f"  [Completed 21 x 3 = 63 full OOF TF-IDF/LR evaluations across 3 discriminators in {time.time() - t_ev0:.1f}s]\n", flush=True)

    print("  [Table 1A-1] Canonical v8.5 Evaluator (`min_df=2/3`, line-aware, within-subset OOF, lowercase=False) with Repaired K=6 Topics:")
    print(f"  {'Variant':<23} {'Bud':>5} {'Seeds':>5} | {'ALL_cb':>12} {'ALL_AUC':>13} {'ALL_c3':>12} {'word':>6} | "
          f"{'CB_cb':>6} {'S1_c3':>6} {'S1_cb':>6} {'S2_cb':>6} {'S3_cb':>6} | {'SynHap':>6}")
    print("  " + "-" * 130)
    for b in budgets:
        s_idxs = (0, 1, 2) if b == 2186 else (0,)
        stag = "3s" if b == 2186 else "s0"
        for vname, _ in v87.VARIANTS:
            evs = [res_v85[(vname, b)][si] for si in s_idxs]
            ac_m, ac_s = _ms([e["ALL_cb"][0] for e in evs])
            au_m, au_s = _ms([e["ALL_cb"][1] for e in evs])
            c3_m, c3_s = _ms([e["ALL_c3"][0] for e in evs])
            wd_m = float(np.mean([e["ALL_word"][0] for e in evs]))
            cb_m = float(np.mean([e["CB_cb"][0] for e in evs]))
            s13_m = float(np.mean([e["S1_c3"][0] for e in evs]))
            s1c_m = float(np.mean([e["S1_cb"][0] for e in evs]))
            s2_m = float(np.mean([e["S2_cb"][0] for e in evs]))
            s3_m = float(np.mean([e["S3_cb"][0] for e in evs]))
            hp_m = float(np.mean([e["hapax"] for e in evs]))
            print(f"  {vname:<23} {b:5d} {stag:>5} | {ac_m:5.1f}±{ac_s:4.1f}%   {au_m:.3f}±{au_s:.3f}  {c3_m:5.1f}±{c3_s:4.1f}% {wd_m:5.1f}% | "
                  f"{cb_m:5.1f}% {s13_m:5.1f}% {s1c_m:5.1f}% {s2_m:5.1f}% {s3_m:5.1f}% | {hp_m:5.1f}%")
        if b == budgets[0]:
            print("  " + "-" * 130)

    print("\n  [Table 1A-2] Explicit Per-Block L2-Normalized `[L2(W)|L2(B)|L2(C)]/sqrt(3)` (`min_df=2/3`) vs v8.7 Flat `min_df=1` (on Repaired K=6):")
    print(f"  {'Variant':<23} {'Bud':>5} {'Seeds':>5} | {'BlockL2 ALL_cb':>14} {'BlockL2 AUC':>13} {'BL2 CB':>7} {'BL2 S1':>7} {'BL2 S2':>7} {'BL2 S3':>7} | "
          f"{'Flat_df1 ALL_cb':>15} {'Flat_df1 S1_c3':>14}")
    print("  " + "-" * 130)
    for b in budgets:
        s_idxs = (0, 1, 2) if b == 2186 else (0,)
        stag = "3s" if b == 2186 else "s0"
        for vname, _ in v87.VARIANTS:
            eb = [res_bl2[(vname, b)][si] for si in s_idxs]
            ef = [res_v87[(vname, b)][si] for si in s_idxs]
            bm, bs = _ms([e["ALL_cb"][0] for e in eb])
            ba_m, ba_s = _ms([e["ALL_cb"][1] for e in eb])
            bcb = float(np.mean([e["CB_cb"][0] for e in eb]))
            bs1 = float(np.mean([e["S1_cb"][0] for e in eb]))
            bs2 = float(np.mean([e["S2_cb"][0] for e in eb]))
            bs3 = float(np.mean([e["S3_cb"][0] for e in eb]))
            fm, fs = _ms([e["ALL_cb"][0] for e in ef])
            fs13 = float(np.mean([e["S1_c3"][0] for e in ef]))
            print(f"  {vname:<23} {b:5d} {stag:>5} |  {bm:5.1f}±{bs:4.1f}%   {ba_m:.3f}±{ba_s:.3f}  {bcb:6.1f}% {bs1:6.1f}% {bs2:6.1f}% {bs3:6.1f}% | "
                  f"  {fm:5.1f}±{fs:4.1f}%        {fs13:6.1f}%")
        if b == budgets[0]:
            print("  " + "-" * 130)

    # Compare T2_v101_Style Seed-0 vs T2_iso_fix Seed-0 @ <= 2,186
    t2_s0_85 = res_v85[("T2_v101_Style", 2186)][0]
    t2_iso_85 = res_v85[("T2_iso_fix", 2186)][0]
    t2_s0_bl = res_bl2[("T2_v101_Style", 2186)][0]
    t2_iso_bl = res_bl2[("T2_iso_fix", 2186)][0]
    print("\n  [Table 1A-3] Boundary-Case Control (`T2_v101_Style` vs `T2_iso_fix` Repairing 43-Type Decomp + Unicode `_fine_prev_end`, Seed-0 @ 2186):")
    print(f"    T2_v101_Style (Seed-0) : v85_ALL_cb={t2_s0_85['ALL_cb'][0]:5.1f}% (AUC {t2_s0_85['ALL_cb'][1]:.3f}), "
          f"S2_cb={t2_s0_85['S2_cb'][0]:5.1f}% | BlockL2_ALL_cb={t2_s0_bl['ALL_cb'][0]:5.1f}% (S2_cb={t2_s0_bl['S2_cb'][0]:5.1f}%)")
    print(f"    T2_iso_fix    (Seed-0) : v85_ALL_cb={t2_iso_85['ALL_cb'][0]:5.1f}% (AUC {t2_iso_85['ALL_cb'][1]:.3f}), "
          f"S2_cb={t2_iso_85['S2_cb'][0]:5.1f}% | BlockL2_ALL_cb={t2_iso_bl['ALL_cb'][0]:5.1f}% (S2_cb={t2_iso_bl['S2_cb'][0]:5.1f}%)")
    print(f"    Delta (iso_fix - v8.7) : dv85_ALL_cb={t2_iso_85['ALL_cb'][0] - t2_s0_85['ALL_cb'][0]:+5.2f}pp, "
          f"dAUC={t2_iso_85['ALL_cb'][1] - t2_s0_85['ALL_cb'][1]:+6.4f}, dBlockL2_ALL_cb={t2_iso_bl['ALL_cb'][0] - t2_s0_bl['ALL_cb'][0]:+5.2f}pp")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256, f"ZL3b-n.txt SHA-256 modified! {sha_post}"
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
