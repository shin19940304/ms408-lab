#!/usr/bin/env python3
"""
Phase v8.7 (GitHub Issue #14): EVA Transcription Sensitivity Audit (Block A)
& Original Manuscript 2D Overhanging/Special Gallows Audit (Block B).

Pre-registered plan: `docs/planning/v8_7_eva_sensitivity_and_2d_audit_plan.md`.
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
import platform
import re
import time

import numpy as np
import scipy
from scipy.stats import fisher_exact
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from analyze_v5_6_leakfree_c8_and_audit import group_lines_by_folio
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_3b_frontier as b83
from benchmark_route_b_v2 import PREFIXES, SUFFIXES
import compact_dm_smooth as cdm
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = [
    (1442, 5042, 520),
    (1942, 5242, 820),
    (2442, 5442, 520),
]

# Disjoint single-codepoint lowercase Unicode symbols for merged EVA glyphs
# (never collide with ASCII a-z even under case folding; len(sym) == 1)
#   cth -> θ, ckh -> κ, cph -> π, cfh -> φ, ch -> χ, sh -> σ
#   qo  -> ψ, eee -> η, ee  -> ε, iii -> υ, ii -> ι
LIGATURE_RULES_T1 = [
    ("cth", "θ"),
    ("ckh", "κ"),
    ("cph", "π"),
    ("cfh", "φ"),
    ("ch", "χ"),
    ("sh", "σ"),
]
V101_EXTRA_RULES_T2 = [
    ("qo", "ψ"),
    ("eee", "η"),
    ("ee", "ε"),
    ("iii", "υ"),
    ("ii", "ι"),
]
ALLOGRAPH_RULES_T3 = [
    ("qo", "ψ"),
    ("eee", "e"),
    ("ee", "e"),
    ("iii", "i"),
    ("ii", "i"),
]

VARIANTS = [
    ("T0_Base_EVA", "Standard EVA (clean_voynich_v4, comma removed)"),
    ("T0c_CommaSplit_EVA", "Standard EVA with uncertain comma ',' as word separator"),
    ("T1_Ligature_Merged", "T0 + merge cth/ckh/cph/cfh/ch/sh -> 1 glyph each"),
    ("T2_v101_Style", "T1 + merge qo/ee/eee/ii/iii -> distinct 1 glyphs"),
    ("T3_Allograph_Collapsed", "T1 + merge qo->ψ, collapse ee/eee->e & ii/iii->i"),
]

BENCHED_GLYPHS = ("θ", "κ", "π", "φ")
BARE_GALLOWS = ("k", "t", "p", "f")
BENCHED_EVA = ("cth", "ckh", "cph", "cfh")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 1. TRANSCRIPTION TRANSFORMATIONS & CONSISTENT DECOMPOSITION FUNCTIONS
# =============================================================================
def clean_voynich_v4_comma_split(raw: str) -> list[str]:
    """Identical to clean_voynich_v4 except uncertain ',' is treated as a word separator."""
    t = re.sub(r"<!.*?>", "", raw)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", t)
    t = t.replace("{", "").replace("}", "")
    t = re.sub(r"@\d+;", "", t)
    t = t.replace(",", ".")
    return [w for w in re.split(r"[\.\s]+", t) if w and re.match(r"^[a-z]+$", w)]


def extract_after_before_fig_comma(raw: str) -> tuple[set[int], set[int]]:
    """Compute exact after_fig_idx and before_fig_idx under comma-split tokenization."""
    if "<->" not in raw:
        return set(), set()
    parts = raw.split("<->")
    after_idx = set()
    before_idx = set()
    pos = 0
    for i, seg in enumerate(parts):
        ws = clean_voynich_v4_comma_split(seg)
        if i > 0 and ws:
            after_idx.add(pos)
        if i < len(parts) - 1 and ws:
            before_idx.add(pos + len(ws) - 1)
        pos += len(ws)
    return after_idx, before_idx


def transform_word(w: str, variant: str) -> str:
    if variant in ("T0_Base_EVA", "T0c_CommaSplit_EVA"):
        return w
    s = w
    for src, dst in LIGATURE_RULES_T1:
        if src in s:
            s = s.replace(src, dst)
    if variant == "T1_Ligature_Merged":
        return s
    if variant == "T2_v101_Style":
        for src, dst in V101_EXTRA_RULES_T2:
            if src in s:
                s = s.replace(src, dst)
        return s
    if variant == "T3_Allograph_Collapsed":
        for src, dst in ALLOGRAPH_RULES_T3:
            if src in s:
                s = s.replace(src, dst)
        return s
    raise ValueError(f"Unknown variant: {variant}")


def build_variant_corpus(base_body_lines: list[dict], variant: str) -> list[dict]:
    """Deterministically derive variant P_body lines from base_body_lines (read-only)."""
    out = []
    for ln in base_body_lines:
        d = dict(ln)
        if variant == "T0_Base_EVA":
            d["words"] = list(ln["words"])
            d["after_fig_idx"] = set(ln.get("after_fig_idx", set()))
            d["before_fig_idx"] = set(ln.get("before_fig_idx", set()))
        elif variant == "T0c_CommaSplit_EVA":
            raw = ln["raw"]
            ws = clean_voynich_v4_comma_split(raw)
            if not ws:
                continue
            aft, bef = extract_after_before_fig_comma(raw)
            d["words"] = ws
            d["after_fig_idx"] = aft
            d["before_fig_idx"] = bef
        else:
            d["words"] = [transform_word(w, variant) for w in ln["words"]]
            d["after_fig_idx"] = set(ln.get("after_fig_idx", set()))
            d["before_fig_idx"] = set(ln.get("before_fig_idx", set()))
        out.append(d)
    return out


def make_variant_decomp_fn(variant: str):
    """Return transcription-consistent (prefix, core_atoms, suffix) decomposition."""
    if variant in ("T0_Base_EVA", "T0c_CommaSplit_EVA"):
        return None  # Uses canonical v80.decompose_chain

    # Transform canonical EVA prefix/suffix/core-atom inventories into variant alphabet
    t_prefs = []
    seen = set()
    for p in PREFIXES:
        tp = transform_word(p, variant)
        if tp and tp not in seen:
            seen.add(tp)
            t_prefs.append(tp)
    t_prefs.sort(key=len, reverse=True)

    t_sufs = []
    seen = set()
    for s in SUFFIXES:
        ts = transform_word(s, variant)
        if ts and ts not in seen:
            seen.add(ts)
            t_sufs.append(ts)
    t_sufs.sort(key=len, reverse=True)

    t_atoms = []
    seen = set()
    for a in v80.CORE_ATOMS:
        ta = transform_word(a, variant)
        if ta and ta not in seen:
            seen.add(ta)
            t_atoms.append(ta)
    t_atoms.sort(key=len, reverse=True)

    prefs_t = tuple(t_prefs)
    sufs_t = tuple(t_sufs)
    atoms_t = tuple(t_atoms)

    @lru_cache(maxsize=None)
    def _decomp(w: str) -> tuple[str, tuple[str, ...], str]:
        pref = ""
        rem = w
        for p in prefs_t:
            if rem.startswith(p) and len(rem) - len(p) >= 1:
                pref = p
                rem = rem[len(p):]
                break
        suff = ""
        for s in sufs_t:
            if rem.endswith(s) and len(rem) - len(s) >= 1:
                suff = s
                rem = rem[:-len(s)]
                break
        ms = []
        i = 0
        lr = len(rem)
        while i < lr:
            hit = False
            for a in atoms_t:
                if rem.startswith(a, i):
                    ms.append(a)
                    i += len(a)
                    hit = True
                    break
            if not hit:
                ms.append(rem[i])
                i += 1
        return pref, tuple(ms), suff

    return _decomp


# =============================================================================
# 2. BLOCK A1/A2/A3: BASIC STATS, H2, K=1 LEV==1 RESET, <-> GALLOWS ASYMMETRY
# =============================================================================
def levenshtein_is_1(a: str, b: str) -> bool:
    """Fast exact check whether Levenshtein edit distance(a, b) == 1."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                diff += 1
                if diff > 1:
                    return False
        return diff == 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    # la + 1 == lb
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def compute_block_a1_a2_a3(lines: list[dict], variant: str) -> dict:
    words = [w for ln in lines for w in ln["words"]]
    n_tok = len(words)
    wc = Counter(words)
    n_typ = len(wc)
    hapax_pct = 100.0 * sum(1 for c in wc.values() if c == 1) / max(1, n_typ)
    mean_len = float(np.mean([len(w) for w in words])) if words else 0.0

    # Character unigram entropy H1 and conditional bigram entropy H2 = H(c_t | c_{t-1})
    # (1) Within-word with boundary markers '^' and '$' (excluding '^'->'$')
    # (2) Raw stream with space separator ' ' (standard Voynich Bennett/Rugg/Zandbergen H2)
    c1 = Counter()
    bg_int = Counter()
    ctx_int = Counter()
    bg_stream = Counter()
    ctx_stream = Counter()
    for w in words:
        for ch in w:
            c1[ch] += 1
        for i in range(len(w) - 1):
            a, b = w[i], w[i + 1]
            bg_int[(a, b)] += 1
            ctx_int[a] += 1
    stream = " ".join(words)
    for i in range(len(stream) - 1):
        a, b = stream[i], stream[i + 1]
        bg_stream[(a, b)] += 1
        ctx_stream[a] += 1

    tot_c1 = sum(c1.values())
    h1 = -sum((v / tot_c1) * math.log2(v / tot_c1) for v in c1.values())
    tot_bg_i = sum(bg_int.values())
    h2_word = -sum((v / tot_bg_i) * math.log2(v / ctx_int[a]) for (a, _), v in bg_int.items())
    tot_bg_s = sum(bg_stream.values())
    h2_stream = -sum((v / tot_bg_s) * math.log2(v / ctx_stream[a]) for (a, _), v in bg_stream.items())

    # A2: k=1 Lev==1 repetition:
    #   - within-line adjacent pairs
    #   - cross-line within same paragraph (line-end -> next-line-start, non-<%> next line)
    #   - across-<%> paragraph boundary (prev-line-end -> <%> line-start, same folio)
    wl_lev1 = wl_tot = wl_exact = 0
    same_p_lev1 = same_p_tot = 0
    cross_p_lev1 = cross_p_tot = 0
    by_f = defaultdict(list)
    for ln in lines:
        by_f[ln["folio"]].append(ln)
    for f, fls in by_f.items():
        for idx_l, ln in enumerate(fls):
            ws = ln["words"]
            for i in range(len(ws) - 1):
                wl_tot += 1
                if ws[i] == ws[i + 1]:
                    wl_exact += 1
                elif levenshtein_is_1(ws[i], ws[i + 1]):
                    wl_lev1 += 1
            if idx_l > 0 and fls[idx_l - 1]["words"] and ws:
                w_prev = fls[idx_l - 1]["words"][-1]
                w_curr = ws[0]
                is_new_p = bool(ln.get("is_para_start"))
                hit = 1 if levenshtein_is_1(w_prev, w_curr) else 0
                if is_new_p:
                    cross_p_tot += 1
                    cross_p_lev1 += hit
                else:
                    same_p_tot += 1
                    same_p_lev1 += hit

    # Also compare within-line k=1 Lev==1 against random shuffled within-folio baseline (100 perms? No, exact Fisher vs cross-paragraph + folio-shuffled)
    # Fisher exact: within-line vs across-paragraph boundary; and same-para wrap vs cross-para wrap
    _, p_wl_vs_cp = fisher_exact([[wl_lev1, wl_tot - wl_lev1], [cross_p_lev1, cross_p_tot - cross_p_lev1]])
    _, p_sp_vs_cp = fisher_exact([[same_p_lev1, same_p_tot - same_p_lev1], [cross_p_lev1, cross_p_tot - cross_p_lev1]])

    # Shuffled-folio null baseline for within-line k=1 Lev==1 (exact deterministic 20 draws)
    rng = np.random.RandomState(SEED)
    null_lev1 = 0
    null_tot = 0
    for _ in range(20):
        for f, fls in by_f.items():
            f_ws = [w for ln in fls for w in ln["words"]]
            if len(f_ws) < 2:
                continue
            perm = rng.permutation(len(f_ws))
            for i in range(len(perm) - 1):
                null_tot += 1
                if levenshtein_is_1(f_ws[perm[i]], f_ws[perm[i + 1]]):
                    null_lev1 += 1
    null_wl_rate = 100.0 * null_lev1 / max(1, null_tot)

    # A3: <-> drawing-break bare gallows suppression vs benched gallows & qo- drop
    is_merged = variant not in ("T0_Base_EVA", "T0c_CommaSplit_EVA")

    def _is_bare_gallows_init(w: str) -> bool:
        return bool(w) and (w[0] in BARE_GALLOWS)

    def _has_benched_gallows(w: str) -> bool:
        if is_merged:
            return any(g in w for g in BENCHED_GLYPHS)
        return any(g in w for g in BENCHED_EVA)

    def _is_qo_init(w: str) -> bool:
        if variant in ("T2_v101_Style", "T3_Allograph_Collapsed"):
            return w.startswith("ψ")
        return w.startswith("qo")

    aft_n = base_n = 0
    aft_bare = base_bare = 0
    aft_bench = base_bench = 0
    aft_qo = base_qo = 0
    for ln in lines:
        ws = ln["words"]
        aft_s = ln.get("after_fig_idx", set())
        for i, w in enumerate(ws):
            if i == 0:
                continue  # Exclude line-initial to compare interior <-> vs normal interior
            if i in aft_s:
                aft_n += 1
                aft_bare += int(_is_bare_gallows_init(w))
                aft_bench += int(_has_benched_gallows(w))
                aft_qo += int(_is_qo_init(w))
            else:
                base_n += 1
                base_bare += int(_is_bare_gallows_init(w))
                base_bench += int(_has_benched_gallows(w))
                base_qo += int(_is_qo_init(w))

    or_bare, p_bare = fisher_exact([[aft_bare, aft_n - aft_bare], [base_bare, base_n - base_bare]])
    or_bench, p_bench = fisher_exact([[aft_bench, aft_n - aft_bench], [base_bench, base_n - base_bench]])
    or_qo, p_qo = fisher_exact([[aft_qo, aft_n - aft_qo], [base_qo, base_n - base_qo]])

    return {
        "n_tok": n_tok,
        "n_typ": n_typ,
        "n_chars": len(c1),
        "hapax_pct": hapax_pct,
        "mean_len": mean_len,
        "h1": h1,
        "h2_word": h2_word,
        "h2_stream": h2_stream,
        "wl_lev1": wl_lev1,
        "wl_tot": wl_tot,
        "wl_rate": 100.0 * wl_lev1 / max(1, wl_tot),
        "null_wl_rate": null_wl_rate,
        "same_p_lev1": same_p_lev1,
        "same_p_tot": same_p_tot,
        "same_p_rate": 100.0 * same_p_lev1 / max(1, same_p_tot),
        "cross_p_lev1": cross_p_lev1,
        "cross_p_tot": cross_p_tot,
        "cross_p_rate": 100.0 * cross_p_lev1 / max(1, cross_p_tot),
        "p_wl_vs_cp": p_wl_vs_cp,
        "p_sp_vs_cp": p_sp_vs_cp,
        "aft_n": aft_n,
        "base_n": base_n,
        "aft_bare_pct": 100.0 * aft_bare / max(1, aft_n),
        "base_bare_pct": 100.0 * base_bare / max(1, base_n),
        "or_bare": or_bare,
        "p_bare": p_bare,
        "aft_bench_pct": 100.0 * aft_bench / max(1, aft_n),
        "base_bench_pct": 100.0 * base_bench / max(1, base_n),
        "or_bench": or_bench,
        "p_bench": p_bench,
        "aft_qo_pct": 100.0 * aft_qo / max(1, aft_n),
        "base_qo_pct": 100.0 * base_qo / max(1, base_n),
        "or_qo": or_qo,
        "p_qo": p_qo,
    }


# =============================================================================
# 3. BLOCK A4: ZERO-LEAK QUIRE-DISJOINT GKF(5) COMPACT-LAMBDA RE-EVALUATION
# =============================================================================
def _folio_feat_dict(ws: list[str]) -> dict[str, float]:
    """Case-sensitive, Unicode-safe word + bigram + char3 feature dictionary."""
    d: dict[str, float] = {}
    for w in ws:
        k = "W:" + w
        d[k] = d.get(k, 0.0) + 1.0
    for i in range(len(ws) - 1):
        k = "B:" + ws[i] + " " + ws[i + 1]
        d[k] = d.get(k, 0.0) + 1.0
    txt = " " + " ".join(ws) + " "
    for i in range(len(txt) - 2):
        k = "C:" + txt[i:i + 3]
        d[k] = d.get(k, 0.0) + 1.0
    return d


def _eval_oof_case_sensitive(
    real_by_f: dict[str, list[dict]],
    folds_data: list[tuple[list[str], list[str], list[dict], list[dict]]],
    subset_fols: dict[str, set[str]],
) -> dict:
    """Fast exact OOF TF-IDF + L2-LR evaluation with zero case folding (Unicode-safe, single-CSR slicing)."""
    from sklearn.feature_extraction.text import TfidfTransformer

    all_fols = sorted(real_by_f.keys())
    real_d = {f: _folio_feat_dict([w for ln in real_by_f[f] for w in ln["words"]]) for f in all_fols}

    y_true_map = {"char3": [], "word": [], "combined": []}
    y_prob_map = {"char3": [], "word": [], "combined": []}
    f_all_ord = []

    for tr_f, te_f, syn_tr_l, syn_te_l in folds_data:
        s_tr_map = group_lines_by_folio(syn_tr_l)
        s_te_map = group_lines_by_folio(syn_te_l)

        docs = []
        y_tr = []
        for f in tr_f:
            docs.append(real_d[f])
            y_tr.append(1)
            sws = [w for ln in s_tr_map.get(f, []) for w in ln["words"]]
            docs.append(_folio_feat_dict(sws))
            y_tr.append(0)
        n_tr = len(docs)
        y_te = []
        for f in te_f:
            docs.append(real_d[f])
            y_te.append(1)
            f_all_ord.append(f)
            sws = [w for ln in s_te_map.get(f, []) for w in ln["words"]]
            docs.append(_folio_feat_dict(sws))
            y_te.append(0)
            f_all_ord.append(f)

        dv = DictVectorizer(sparse=True, dtype=np.float64)
        X_all = dv.fit_transform(docs)
        fnames = dv.get_feature_names_out()
        idx_c = np.fromiter((i for i, fn in enumerate(fnames) if fn.startswith("C:")), dtype=np.int32)
        idx_w = np.fromiter((i for i, fn in enumerate(fnames) if fn.startswith("W:")), dtype=np.int32)

        for feat_tag, X_sub in (("char3", X_all[:, idx_c]), ("word", X_all[:, idx_w]), ("combined", X_all)):
            tf = TfidfTransformer(sublinear_tf=True, norm="l2")
            X_tr = tf.fit_transform(X_sub[:n_tr])
            X_te = tf.transform(X_sub[n_tr:])
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED, solver="lbfgs")
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_te)[:, 1]
            y_true_map[feat_tag].extend(y_te)
            y_prob_map[feat_tag].extend(probs.tolist())

    all_preds = {k: (np.array(y_true_map[k]), np.array(y_prob_map[k]), f_all_ord) for k in ("char3", "word", "combined")}

    def _score_sub(feat_tag: str, fset: set[str] | None = None) -> tuple[float, float]:
        yt, yp, fls = all_preds[feat_tag]
        if fset is not None:
            mask = np.array([f in fset for f in fls], dtype=bool)
            yt, yp = yt[mask], yp[mask]
        acc = 100.0 * accuracy_score(yt, (yp >= 0.5).astype(int))
        auc = float(roc_auc_score(yt, yp))
        return acc, auc

    syn_te_all = [ln for _, _, _, ste in folds_data for ln in ste]
    wc_s = Counter(w for ln in syn_te_all for w in ln["words"])
    hapax_s = 100.0 * sum(1 for c in wc_s.values() if c == 1) / max(1, len(wc_s))

    return {
        "ALL_cb": _score_sub("combined"),
        "ALL_c3": _score_sub("char3"),
        "ALL_word": _score_sub("word"),
        "CB_cb": _score_sub("combined", subset_fols["CB"]),
        "S1_c3": _score_sub("char3", subset_fols["S1"]),
        "S1_cb": _score_sub("combined", subset_fols["S1"]),
        "S2_cb": _score_sub("combined", subset_fols["S2"]),
        "S3_cb": _score_sub("combined", subset_fols["S3"]),
        "hapax": hapax_s,
    }


def _eval_worker_job(args):
    vname, b, si, r_map_v, folds_d, subset_fols = args
    return vname, b, si, _eval_oof_case_sensitive(r_map_v, folds_d, subset_fols)


def _gen_unified_corpus_variant(
    tr_l: list[dict],
    ens_fn,
    stems_map: dict,
    budget: int,
    te_l: list[dict],
    seed_base: int,
    cfg: cdm.CompactDMSmoothConfig,
    n_topics: int,
    shared_caches: tuple[dict, dict],
) -> list[dict]:
    sg_c, top_c = shared_caches
    by_f = defaultdict(list)
    for ln in te_l:
        by_f[ln["folio"]].append(ln)
    tr_by_sk = None
    out = []
    for idx_f, f in enumerate(sorted(by_f.keys(), key=v72._folio_sort_key)):
        fls = by_f[f]
        sk = ens_fn(fls[0])
        if sk not in sg_c:
            if tr_by_sk is None:
                tr_by_sk = defaultdict(list)
                for ln in tr_l:
                    tr_by_sk[ens_fn(ln)].append(ln)
            sg_c[sk] = b83._slice_stem_to_budget(stems_map[sk], budget)
            src_l = tr_by_sk[sk] if len(tr_by_sk[sk]) >= 40 else tr_l
            top_c[sk] = cdm.fit_folio_topics(src_l, sg_c[sk], n_topics=n_topics, shrink_k=15.0, seed=SEED)
        rng = np.random.RandomState(seed_base + idx_f * 131 + 7)
        gen_ls = cdm.sample_folio_unified(sg_c[sk], fls, rng, cfg, top_c[sk])
        out.extend(gen_ls)
    return out


def _worker_variant_fold(task):
    variant, sp_i, tr_f, te_f, v_lines, budgets, seeds_list = task
    t0 = time.time()
    tr_set, te_set = set(tr_f), set(te_f)
    tr_l = [ln for ln in v_lines if ln["folio"] in tr_set]
    te_l = [ln for ln in v_lines if ln["folio"] in te_set]
    dfn = make_variant_decomp_fn(variant)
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

    out_caches = {b: ({}, {}) for b in budgets}
    in_caches = {(in_rs, isp_i, b): ({}, {}) for in_rs in inner_rs_set for isp_i in (0, 1) for b in budgets}

    res = {}
    for b in budgets:
        for si, (b_te, b_in, in_rs) in enumerate(seeds_list):
            syn_te = _gen_unified_corpus_variant(
                tr_l, ens_out, stems_out, b, te_l, b_te + sp_i * 29, cfg, 6, out_caches[b]
            )
            syn_tr = []
            for isp_i, itr_l, ival_l, ens_i, st_i in inner_map[in_rs]:
                s_in = _gen_unified_corpus_variant(
                    itr_l, ens_i, st_i, b, ival_l, b_in + sp_i * 97 + isp_i * 13, cfg, 6,
                    in_caches[(in_rs, isp_i, b)]
                )
                syn_tr.extend({"folio": ln["folio"], "words": ln["words"]} for ln in s_in)
            syn_te_min = [{"folio": ln["folio"], "words": ln["words"]} for ln in syn_te]
            res[(variant, b, si)] = (tr_f, te_f, syn_tr, syn_te_min)

    return variant, sp_i, res, time.time() - t0


def run_poison_canary(variant: str, v_lines: list[dict], tr_f0: list[str], te_f0: list[str]) -> tuple[int, int, int, int]:
    """Outer + Inner KFold(2) Active Poison-Canary zero-leakage test."""
    tr_l0 = [ln for ln in v_lines if ln["folio"] in set(tr_f0)]
    te_l0 = [ln for ln in v_lines if ln["folio"] in set(te_f0)]
    dfn = make_variant_decomp_fn(variant)
    cfg = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False)

    # Outer test poison
    p_tok_a = transform_word("qokedy", variant)
    p_tok_b = transform_word("daiin", variant)
    pois_te = [dict(ln, words=[p_tok_a if i % 2 == 0 else p_tok_b for i in range(len(ln["words"]))]) for ln in te_l0]
    ens_o, st_o = b83._build_stem_lookup(tr_l0, decomp_fn=dfn)
    c1 = ({}, {})
    c2 = ({}, {})
    g_clean = _gen_unified_corpus_variant(tr_l0, ens_o, st_o, 2186, te_l0, 1442, cfg, 6, c1)
    g_pois = _gen_unified_corpus_variant(tr_l0, ens_o, st_o, 2186, pois_te, 1442, cfg, 6, c2)
    t_c = [w for ln in g_clean for w in ln["words"]]
    t_p = [w for ln in g_pois for w in ln["words"]]
    assert t_c == t_p, f"Outer Poison-Canary FAILED on {variant}!"

    # Inner KFold(2) split-0 validation poison
    ikf = KFold(n_splits=2, shuffle=True, random_state=520)
    itr_i, ival_i = next(ikf.split(tr_f0))
    itr_l = [ln for ln in tr_l0 if ln["folio"] in {tr_f0[j] for j in itr_i}]
    ival_l = [ln for ln in tr_l0 if ln["folio"] in {tr_f0[j] for j in ival_i}]
    pois_iv = [dict(ln, words=[p_tok_b if i % 2 == 0 else p_tok_a for i in range(len(ln["words"]))]) for ln in ival_l]
    ens_i, st_i = b83._build_stem_lookup(itr_l, decomp_fn=dfn)
    ic1 = ({}, {})
    ic2 = ({}, {})
    ig_c = _gen_unified_corpus_variant(itr_l, ens_i, st_i, 2186, ival_l, 5042, cfg, 6, ic1)
    ig_p = _gen_unified_corpus_variant(itr_l, ens_i, st_i, 2186, pois_iv, 5042, cfg, 6, ic2)
    it_c = [w for ln in ig_c for w in ln["words"]]
    it_p = [w for ln in ig_p for w in ln["words"]]
    assert it_c == it_p, f"Inner Poison-Canary FAILED on {variant}!"
    return len(t_c), len(t_p), len(it_c), len(it_p)


# =============================================================================
# 4. BLOCK B: 2D OVERHANGING / SPECIAL GALLOWS EXHAUSTIVE AUDIT
# =============================================================================
def run_block_b_2d_audit(filepath: str, folios: dict) -> dict:
    """Exhaustive quantitative extraction of @NNN; codes, paired overhanging gallows, and extended gallows."""
    with open(filepath, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()

    # Known IVTFF paired overhanging/split-gallows left-leg & right-leg @NNN; codes
    OPEN_LEG_CODES = {"@132;", "@155;", "@167;", "@181;", "@183;", "@213;", "@216;"}
    CLOSE_LEG_CODES = {"@133;", "@168;", "@196;"}

    total_loci = 0
    pbody_lines = 0
    pbody_p1_lines = 0
    pbody_f1_lines = 0
    pbody_tokens = 0
    pbody_p1_tok0 = 0

    at_all = Counter()
    at_by_ctx = Counter()
    paired_overhangs = []
    ext_lig_stats = defaultdict(Counter)
    ext_lig_pats = ("{ckhh}", "{cthh}", "{cphh}", "{cfhh}", "{ikh}", "{ith}", "{iph}", "{ifh}")

    folio_seen_pbody = set()

    for ln in raw_lines:
        if not ln.startswith("<f"):
            continue
        m = re.match(r"^<([^>\.]+)\.([^,>]+),([^>]+)>\s+(.*)$", ln.strip())
        if not m:
            continue
        total_loci += 1
        fol, lnum, ltype, raw = m.group(1), m.group(2), m.group(3), m.group(4)
        base_t = ltype[1:] if ltype and ltype[0] in "@+=*&~/" else ltype
        is_pbody = base_t.startswith("P") and not base_t.startswith("Pb")
        txt_nc = re.sub(r"<!.*?>", "", raw)
        is_p1 = "<%>" in txt_nc
        is_folio_first = False
        if is_pbody:
            pbody_lines += 1
            if is_p1:
                pbody_p1_lines += 1
            if fol not in folio_seen_pbody:
                folio_seen_pbody.add(fol)
                is_folio_first = True
                pbody_f1_lines += 1
            # approximate raw token count on P_body line
            toks_raw = [x for x in re.split(r"[\.\s]+", re.sub(r"<[^>]+>", " ", txt_nc)) if x]
            pbody_tokens += len(toks_raw)
            if is_p1 and toks_raw:
                pbody_p1_tok0 += 1

        # Count all @NNN; codes
        codes = re.findall(r"@\d+;", txt_nc)
        for c in codes:
            at_all[c] += 1
            ctx = ("P_body:<%>" if is_p1 else "P_body:non-p1") if is_pbody else ("Label/Diag:" + base_t[:2])
            at_by_ctx[ctx] += 1

        # Extended multi-leg gallows braces in P_body
        if is_pbody:
            for pat in ext_lig_pats:
                cnt = txt_nc.count(pat)
                if cnt:
                    ext_lig_stats[pat][is_p1] += cnt

        # Detect paired overhanging / split-gallows spans (open leg followed by close leg)
        if any(c in OPEN_LEG_CODES for c in codes) and any(c in CLOSE_LEG_CODES for c in codes):
            # Find first open-leg token and matching close-leg token position
            m_open = re.search(r"(?:\{[^}]*(?:@132;|@155;|@167;|@181;|@183;|@213;|@216;)[^}]*\}|(?:@132;|@155;|@167;|@181;|@183;|@213;|@216;))", txt_nc)
            m_close = re.search(r"(?:\{[^}]*(?:@133;|@168;|@196;)[^}]*\}|(?:@133;|@168;|@196;))", txt_nc[m_open.end():] if m_open else "")
            if m_open and m_close:
                inner_raw = txt_nc[m_open.end(): m_open.end() + m_close.start()]
                full_span = txt_nc[m_open.start(): m_open.end() + m_close.end()]
                # Determine word index of open leg (strip tags before m_open.start())
                prefix_before = re.sub(r"<[^>]+>", " ", txt_nc[:m_open.start()]).strip()
                # Count '.' separators before open leg
                tok_idx = prefix_before.count(".") if prefix_before else 0
                crosses_dot = "." in inner_raw
                crosses_comma = "," in inner_raw
                inner_clean = re.sub(r"[^a-z\.,]", "", inner_raw)
                fmeta = folios.get(fol, {})
                paired_overhangs.append({
                    "locus": f"{fol}.{lnum},{ltype}",
                    "folio": fol,
                    "lnum": lnum,
                    "is_pbody": is_pbody,
                    "is_p1": is_p1,
                    "is_folio_first": is_folio_first,
                    "hand": fmeta.get("hand") or "?",
                    "section": fmeta.get("illus") or "?",
                    "lang": fmeta.get("lang") or "?",
                    "tok_idx": tok_idx,
                    "open_sym": m_open.group(0),
                    "close_sym": m_close.group(0),
                    "crosses_dot": crosses_dot,
                    "crosses_comma": crosses_comma,
                    "inner_clean": inner_clean,
                    "inner_len": len(re.sub(r"[^a-z]", "", inner_clean)),
                    "full_span": full_span,
                })

    # Statistical tests on P_body paired overhangs
    pb_ov = [x for x in paired_overhangs if x["is_pbody"]]
    n_pb_ov = len(pb_ov)
    n_pb_p1 = sum(1 for x in pb_ov if x["is_p1"])
    n_pb_tok0 = sum(1 for x in pb_ov if x["is_p1"] and x["tok_idx"] == 0)
    n_pb_f1 = sum(1 for x in pb_ov if x["is_folio_first"])
    n_pb_cross_dot = sum(1 for x in pb_ov if x["crosses_dot"])
    n_pb_cross_any = sum(1 for x in pb_ov if x["crosses_dot"] or x["crosses_comma"])

    or_p1, p_p1 = fisher_exact([
        [n_pb_p1, n_pb_ov - n_pb_p1],
        [pbody_p1_lines - n_pb_p1, (pbody_lines - pbody_p1_lines) - (n_pb_ov - n_pb_p1)],
    ])
    or_tok0, p_tok0 = fisher_exact([
        [n_pb_tok0, n_pb_ov - n_pb_tok0],
        [pbody_p1_tok0 - n_pb_tok0, (pbody_tokens - pbody_p1_tok0) - (n_pb_ov - n_pb_tok0)],
    ])
    or_f1, p_f1 = fisher_exact([
        [n_pb_f1, n_pb_ov - n_pb_f1],
        [pbody_f1_lines - n_pb_f1, (pbody_lines - pbody_f1_lines) - (n_pb_ov - n_pb_f1)],
    ])

    inner_strings = [x["inner_clean"] for x in paired_overhangs]
    inner_counts = Counter(inner_strings)

    # Fisher test for extended ligatures on P_body <%> vs baseline P_body <%> rate
    ext_lig_summary = []
    for pat in ext_lig_pats:
        c_p1 = ext_lig_stats[pat][True]
        c_np = ext_lig_stats[pat][False]
        tot = c_p1 + c_np
        if tot == 0:
            continue
        or_e, p_e = fisher_exact([[c_p1, c_np], [pbody_p1_lines, pbody_lines - pbody_p1_lines]])
        ext_lig_summary.append((pat, tot, c_p1, 100.0 * c_p1 / tot, or_e, p_e))
    ext_lig_summary.sort(key=lambda x: -x[1])

    return {
        "total_loci": total_loci,
        "pbody_lines": pbody_lines,
        "pbody_p1_lines": pbody_p1_lines,
        "pbody_f1_lines": pbody_f1_lines,
        "pbody_tokens": pbody_tokens,
        "pbody_p1_tok0": pbody_p1_tok0,
        "at_unique": len(at_all),
        "at_total": sum(at_all.values()),
        "at_by_ctx": dict(at_by_ctx),
        "paired_overhangs": paired_overhangs,
        "n_pb_ov": n_pb_ov,
        "n_pb_p1": n_pb_p1,
        "n_pb_tok0": n_pb_tok0,
        "n_pb_f1": n_pb_f1,
        "n_pb_cross_dot": n_pb_cross_dot,
        "n_pb_cross_any": n_pb_cross_any,
        "or_p1": or_p1,
        "p_p1": p_p1,
        "or_tok0": or_tok0,
        "p_tok0": p_tok0,
        "or_f1": or_f1,
        "p_f1": p_f1,
        "inner_unique": len(inner_counts),
        "inner_total": len(inner_strings),
        "inner_top": inner_counts.most_common(5),
        "ext_lig_summary": ext_lig_summary,
    }


# =============================================================================
# 5. MAIN ENTRYPOINT (SMOKE & FULL RUN)
# =============================================================================
def _ms(vals: list[float]) -> tuple[float, float]:
    return float(np.mean(vals)), float(np.std(vals, ddof=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast Fold-0 Seed-0 audit (<=15s)")
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 116)
    print("Phase v8.7 (Issue #14): EVA Transcription Sensitivity Audit (Block A) & 2D Overhanging Gallows Audit (Block B)")
    print("=" * 116)
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | SciPy {scipy.__version__} | scikit-learn {sklearn.__version__}")
    print(f"SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED')} | BLAS threads = {os.environ.get('OMP_NUM_THREADS')}")

    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256, f"ZL3b-n.txt SHA-256 mismatch: {sha_pre}"
    print(f"ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")

    folios, folio_order, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    base_body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]

    # Build all 5 transcription variants
    variant_corpora = {}
    for vname, _ in VARIANTS:
        variant_corpora[vname] = build_variant_corpus(base_body_lines, vname)

    # Verify round-trip invariant of variant decomp_fn on 100% of types
    for vname, _ in VARIANTS:
        dfn = make_variant_decomp_fn(vname)
        if dfn is not None:
            for w in {w for ln in variant_corpora[vname] for w in ln["words"]}:
                p, ms, s = dfn(w)
                assert p + "".join(ms) + s == w, f"Round-trip failed on {vname}: {w} -> {(p, ms, s)}"

    # Folio metadata & Quire-Disjoint GKF(5)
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
    # [PART 0] ACTIVE POISON-CANARY ZERO-LEAKAGE AUDIT (OUTER + INNER KFOLD(2))
    # -------------------------------------------------------------------------
    print("\n" + "=" * 116)
    print("[PART 0] ACTIVE POISON-CANARY ZERO-LEAKAGE AUDIT (FOLD-0 OUTER TEST & INNER KFOLD(2))")
    print("=" * 116)
    tr_f0, te_f0 = gkf_folds[0]
    for vname in ("T0_Base_EVA", "T0c_CommaSplit_EVA", "T2_v101_Style"):
        no1, no2, ni1, ni2 = run_poison_canary(vname, variant_corpora[vname], tr_f0, te_f0)
        print(f"  {vname:<22} | Outer={no1}/{no2} (100.000% identical) | Inner KFold(2)={ni1}/{ni2} (100.000% identical)")

    # -------------------------------------------------------------------------
    # [BLOCK A1/A2/A3] TRANSCRIPTION SENSITIVITY STRUCTURAL INVARIANTS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 116)
    print("[BLOCK A1] CORPUS VOCABULARY, HAPAX%, MEAN LENGTH & CHARACTER ENTROPY (H1, H2)")
    print("=" * 116)
    a_stats = {vname: compute_block_a1_a2_a3(variant_corpora[vname], vname) for vname, _ in VARIANTS}
    print(f"{'Variant':<23} | {'Tokens':>6} {'Types':>5} {'Glyphs':>6} {'Hapax%':>7} {'MeanLen':>7} | {'H1 (b)':>6} {'H2_int(b)':>9} {'H2_str (b)':>10}")
    print("-" * 96)
    for vname, _ in VARIANTS:
        s = a_stats[vname]
        print(f"{vname:<23} | {s['n_tok']:6d} {s['n_typ']:5d} {s['n_chars']:6d} {s['hapax_pct']:6.2f}% {s['mean_len']:7.3f} | "
              f"{s['h1']:6.3f} {s['h2_word']:8.3f} {s['h2_stream']:10.3f}")

    print("\n" + "=" * 116)
    print("[BLOCK A2] PARAGRAPH k=1 LEV==1 REPETITION & <%> PARAGRAPH-BOUNDARY RESET")
    print("=" * 116)
    print(f"{'Variant':<23} | {'WithinLine':>10} {'NullShuf':>9} {'Ratio':>6} | {'SameParaWrap':>12} {'Cross<%>Wrap':>12} | {'p(WL vs <%>)':>12} {'p(SP vs <%>)':>12}")
    print("-" * 112)
    for vname, _ in VARIANTS:
        s = a_stats[vname]
        ratio = s["wl_rate"] / max(1e-9, s["null_wl_rate"])
        print(f"{vname:<23} | {s['wl_rate']:9.2f}% {s['null_wl_rate']:8.2f}% {ratio:5.2f}x | "
              f"{s['same_p_rate']:11.2f}% {s['cross_p_rate']:11.2f}% | {s['p_wl_vs_cp']:12.3e} {s['p_sp_vs_cp']:12.3e}")

    print("\n" + "=" * 116)
    print("[BLOCK A3] <-> DRAWING-BREAK ASYMMETRY: BARE GALLOWS vs BENCHED GALLOWS vs qo- (INTERIOR TOKENS)")
    print("=" * 116)
    print(f"{'Variant':<23} {'N_aft':>5} | {'Bare(aft/base)':>15} {'OR_b':>5} {'p_bare':>9} | {'Bench(aft/base)':>15} {'OR_bn':>5} {'p_bench':>9} | {'qo-(aft/base)':>14} {'OR_qo':>5} {'p_qo':>9}")
    print("-" * 124)
    for vname, _ in VARIANTS:
        s = a_stats[vname]
        print(f"{vname:<23} {s['aft_n']:5d} | {s['aft_bare_pct']:5.1f}%/{s['base_bare_pct']:5.1f}%   {s['or_bare']:5.2f} {s['p_bare']:9.2e} | "
              f"{s['aft_bench_pct']:5.1f}%/{s['base_bench_pct']:5.1f}%   {s['or_bench']:5.2f} {s['p_bench']:9.2e} | "
              f"{s['aft_qo_pct']:5.1f}%/{s['base_qo_pct']:5.1f}%  {s['or_qo']:5.2f} {s['p_qo']:9.2e}")

    # -------------------------------------------------------------------------
    # [BLOCK B] 2D OVERHANGING / SPECIAL GALLOWS EXHAUSTIVE AUDIT
    # -------------------------------------------------------------------------
    b_res = run_block_b_2d_audit("ZL3b-n.txt", folios)
    print("\n" + "=" * 116)
    print("[BLOCK B] 2D OVERHANGING / SPECIAL GALLOWS EXHAUSTIVE AUDIT (ALL 5,612 LOCI IN ZL3b-n.txt)")
    print("=" * 116)
    print(f"  Total loci scanned: {b_res['total_loci']:,} | P_body lines: {b_res['pbody_lines']:,} "
          f"(<%> para-start: {b_res['pbody_p1_lines']} [{100*b_res['pbody_p1_lines']/b_res['pbody_lines']:.1f}%], "
          f"folio-1st-line: {b_res['pbody_f1_lines']} [{100*b_res['pbody_f1_lines']/b_res['pbody_lines']:.1f}%])")
    print(f"  All @NNN; weirdo codes: {b_res['at_total']} occurrences across {b_res['at_unique']} unique codes | ctx = {b_res['at_by_ctx']}")
    print(f"  Paired overhanging/split-gallows total: {len(b_res['paired_overhangs'])} "
          f"(P_body: {b_res['n_pb_ov']}, Non-P_body labels: {len(b_res['paired_overhangs']) - b_res['n_pb_ov']})")
    print(f"    P_body <%> para-start enrichment : {b_res['n_pb_p1']}/{b_res['n_pb_ov']} ({100*b_res['n_pb_p1']/max(1,b_res['n_pb_ov']):.1f}%) "
          f"vs baseline {100*b_res['pbody_p1_lines']/b_res['pbody_lines']:.1f}% | OR = {b_res['or_p1']:.2f}, Fisher p = {b_res['p_p1']:.3e}")
    print(f"    P_body Token-0 of <%> enrichment : {b_res['n_pb_tok0']}/{b_res['n_pb_ov']} ({100*b_res['n_pb_tok0']/max(1,b_res['n_pb_ov']):.1f}%) "
          f"vs baseline {100*b_res['pbody_p1_tok0']/b_res['pbody_tokens']:.2f}% | OR = {b_res['or_tok0']:.1f}, Fisher p = {b_res['p_tok0']:.3e}")
    print(f"    P_body Folio-1st-line enrichment : {b_res['n_pb_f1']}/{b_res['n_pb_ov']} ({100*b_res['n_pb_f1']/max(1,b_res['n_pb_ov']):.1f}%) "
          f"vs baseline {100*b_res['pbody_f1_lines']/b_res['pbody_lines']:.1f}% | OR = {b_res['or_f1']:.2f}, Fisher p = {b_res['p_f1']:.3e}")
    print(f"    P_body word-boundary crossing    : crosses '.' = {b_res['n_pb_cross_dot']}/{b_res['n_pb_ov']} | "
          f"crosses '.' or ',' = {b_res['n_pb_cross_any']}/{b_res['n_pb_ov']}")
    print(f"    Enclosed substring diversity     : {b_res['inner_unique']} unique / {b_res['inner_total']} total "
          f"(top enclosed: {b_res['inner_top']})")

    print(f"\n  {'Locus':<16} {'H':>2} {'I':>2} {'L':>2} {'P_b':>3} {'<%>':>3} {'F1':>2} {'Tok':>3} {'Dot':>3} {'Com':>3} {'Len':>3} | {'Enclosed':<16} | {'Raw Span'}")
    print("  " + "-" * 108)
    for row in b_res["paired_overhangs"]:
        print(f"  {row['locus']:<16} {row['hand']:>2} {row['section']:>2} {row['lang']:>2} "
              f"{'Y' if row['is_pbody'] else 'N':>3} {'Y' if row['is_p1'] else 'N':>3} "
              f"{'Y' if row['is_folio_first'] else 'N':>2} {row['tok_idx']:>3d} "
              f"{'Y' if row['crosses_dot'] else 'N':>3} {'Y' if row['crosses_comma'] else 'N':>3} {row['inner_len']:>3d} | "
              f"{row['inner_clean']:<16} | {row['full_span']}")

    print("\n  [Extended / Double-Legged Gallows Braces in P_body (<%> vs Baseline)]")
    print(f"  {'Brace':<10} | {'Total':>5} {'In <%>':>6} {'<%> %':>7} | {'OR vs P_body':>12} {'Fisher p':>11}")
    print("  " + "-" * 62)
    for pat, tot, cp1, pct, ore, pe in b_res["ext_lig_summary"]:
        print(f"  {pat:<10} | {tot:5d} {cp1:6d} {pct:6.1f}% | {ore:12.2f} {pe:11.3e}")

    # -------------------------------------------------------------------------
    # [BLOCK A4] COMPACT-LAMBDA (<=2,186 & <=4,493) QUIRE-DISJOINT GKF(5)
    # -------------------------------------------------------------------------
    if args.smoke:
        print("\n[SMOKE TEST] Running 1-fold (Fold-0, Seed-0) Compact-DM-Smooth check on T0 & T2...")
        for vn in ("T0_Base_EVA", "T2_v101_Style"):
            _, _, res_f, el = _worker_variant_fold((vn, 0, tr_f0, te_f0, variant_corpora[vn], [2186], [THREE_SEEDS_GKF[0]]))
            tr_f, te_f, s_tr, s_te = res_f[(vn, 2186, 0)]
            print(f"  {vn:<20} Fold-0 @<=2186: train_syn={len(s_tr)} lines, test_syn={len(s_te)} lines ({el:.1f}s)")
        sha_post = sha256_file("ZL3b-n.txt")
        assert sha_post == EXPECTED_SHA256
        print(f"\n[SMOKE TEST PASSED] Elapsed: {time.time() - t0:.2f}s")
        print(f"ZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
        return

    print("\n" + "=" * 116)
    print("[BLOCK A4] COMPACT-DM-SMOOTH (K6+w200+l02) ZERO-LEAK 3-SEED QUIRE-DISJOINT GKF(5) ACROSS ALL 5 VARIANTS")
    print("=" * 116)
    budgets = [2186, 4493]
    tasks = []
    for vname, _ in VARIANTS:
        for sp_i in (1, 0, 2, 3, 4):
            tr_f, te_f = gkf_folds[sp_i]
            tasks.append((vname, sp_i, tr_f, te_f, variant_corpora[vname], budgets, THREE_SEEDS_GKF))

    t_gen0 = time.time()
    collected = defaultdict(dict)  # (variant, budget, si) -> {sp_i: fold_tuple}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for vname, sp_i, res_map, el in ex.map(_worker_variant_fold, tasks):
            for k, v in res_map.items():
                collected[k][sp_i] = v
    print(f"  [All 25 variant-fold blocks (5 variants x 2 budgets x 3 seeds = 30 full 5-fold CVs) generated in {time.time() - t_gen0:.1f}s]", flush=True)

    t_ev0 = time.time()
    eval_jobs = []
    for vname, _ in VARIANTS:
        r_map_v = group_lines_by_folio(variant_corpora[vname])
        for b in budgets:
            for si in (0, 1, 2):
                folds_d = [collected[(vname, b, si)][sp_i] for sp_i in range(5)]
                eval_jobs.append((vname, b, si, r_map_v, folds_d, subset_fols))
    eval_tmp = defaultdict(dict)
    with ProcessPoolExecutor(max_workers=2) as ex:
        for vname, b, si, ev in ex.map(_eval_worker_job, eval_jobs):
            eval_tmp[(vname, b)][si] = ev
    eval_results = {k: [v[0], v[1], v[2]] for k, v in eval_tmp.items()}
    print(f"  [All 30 OOF Unicode-safe TF-IDF/LR evaluations completed in {time.time() - t_ev0:.1f}s]\n", flush=True)

    print(f"{'Variant':<23} {'Bud':>5} | {'ALL_cb (3s)':>12} {'ALL_AUC (3s)':>12} {'ALL_c3 (3s)':>12} {'word':>6} | "
          f"{'CB_cb':>6} {'S1_c3':>6} {'S2_cb':>6} {'S3_cb':>6} | {'SynHap':>6} {'RealHap':>7}")
    print("-" * 124)
    for b in budgets:
        for vname, _ in VARIANTS:
            evs = eval_results[(vname, b)]
            ac_m, ac_s = _ms([e["ALL_cb"][0] for e in evs])
            au_m, au_s = _ms([e["ALL_cb"][1] for e in evs])
            c3_m, c3_s = _ms([e["ALL_c3"][0] for e in evs])
            wd_m = float(np.mean([e["ALL_word"][0] for e in evs]))
            cb_m = float(np.mean([e["CB_cb"][0] for e in evs]))
            s1_m = float(np.mean([e["S1_c3"][0] for e in evs]))
            s2_m = float(np.mean([e["S2_cb"][0] for e in evs]))
            s3_m = float(np.mean([e["S3_cb"][0] for e in evs]))
            hp_m = float(np.mean([e["hapax"] for e in evs]))
            rh_m = a_stats[vname]["hapax_pct"]
            print(f"{vname:<23} {b:5d} | {ac_m:5.1f}±{ac_s:4.1f}%  {au_m:.3f}±{au_s:.3f}  {c3_m:5.1f}±{c3_s:4.1f}% {wd_m:5.1f}% | "
                  f"{cb_m:5.1f}% {s1_m:5.1f}% {s2_m:5.1f}% {s3_m:5.1f}% | {hp_m:5.1f}% {rh_m:6.1f}%")
        if b == budgets[0]:
            print("-" * 124)

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
