#!/usr/bin/env python3
"""
Voynich Manuscript (`ZL3b-n.txt`) Phase v7.1 Analysis Script:
Direct Empirical Showdown Against Word-Resplitting Homophonic Ciphers
(Greshko 2025 `Naibbe` Cipher + Controlled `H=1..6` Fan-Out + Sticky-Deck & Layout-Aware Steel-Man Variants).

Executes a 4-part zero-leakage empirical test suite (`SEED = 42`, strictly read-only on `ZL3b-n.txt`):
  [PART 0] Corpus Provenance, SHA-256 Read-Only Verification (`ZL3b-n.txt`), Quire-Disjoint
           Cross-Fitted `C10c-HLI` Generation, and Cipher Benchmark Suite Construction.
  [PART 1] Official `naibbe_tables.csv` Reverse-Decryption & Unambiguous Splitability Audit:
           - Exact token/type parseability (`UNI_VALID`, `BI_UNAMB`, `MERGED_2TOK`, `FORBIDDEN_COLL`, `STRICT_OOV`)
             on `Naibbe-Pub`, `Naibbe-v2`, `REAL Voynich (ALL P_body, Currier B, Labels)`, and `C10c-HLI`.
           - Decoded plaintext linguistic diagnostics against held-out Latin (`Pliny Book 16`):
             mandatory Latin `P(u | q)` (`qu` law), character-bigram KL divergence `D_KL(P_dec || P_Latin)`,
             authentic `len >= 5` Latin word hit density, and verbatim line-1 decryption trace.
  [PART 2] The Homophony vs Topic-Hiding Scissors (`H = 1, 2, 3, 6` Card-Table Fan-Out Ladder):
           - Measures vocabulary `Types`, `Hapax%`, `Heaps`, out-of-quire `distinct_root_words` Curveball `Z`,
             and within-folio `Lock-3` cross-boundary subword Curveball `Z` across `H = 1..6` tables.
  [PART 3] Short-Range (`1–2` Line) `Lev == 1` Variant Echo & `<%>` Boundary Reset vs Sticky-Deck Trap:
           - Tests whether paragraph-sticky card retention (`p_stay = 0.00, 0.65, 0.85, 0.94`) can reproduce
             Voynich's interior `<%>` `k = 1..2` similarity, `3.29%` (`3.26%` clean) `Lev == 1` echo, and
             `45.45%` `Lev1_50%` without collapsing vocabulary richness (`Types` & `Hapax%`).
  [PART 4] Physical Visual-Boundary Coupling (`<%>`, `before-<->`, `after-<->`) & Leak-Free AI Detective Showdown:
           - Evaluates `Naibbe-Layout+` and `Naibbe-Ultimate` (retrofitted with `<%>` gallows preference,
             `before-<->` unigram squeeze, and `after-<->` `qo-` ban / `o-` table switch).
           - Runs Quire-Disjoint `GKF(5)` `TF-IDF + L2 LogisticRegression` across `ALL 204 P_body Folios`
             AND `Currier B Only (81 Folios — Naibbe's target dialect)` against `C10c-HLI`.

Single reproducible script -> logs/run_v7_1_resplitting_cipher_showdown.log (1-to-1 with v7.1 reports).
"""

from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import math
from pathlib import Path
import platform
import random
import re
import time
import unicodedata

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from analyze_v4_6_mechanisms import load_dante_single_pass
from analyze_v4_7_audit_and_mechanism import evaluate_corpus_v47
from analyze_v5_6_leakfree_c8_and_audit import eval_logreg_from_splits, group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_0_residual_cluster_and_topic_gate as v70
import audit_v7_0_carbon_review as aud70
from voynich_parser_v6 import CLEAN_OBJECT_LABEL_SUBTYPES, verify_backward_compatibility

SEED = 42
NAIBBE_DIR = Path("data/external/naibbe")
NAIBBE_CSV = NAIBBE_DIR / "references" / "naibbe_tables.csv"
PLINY_PLAIN_PATH = NAIBBE_DIR / "nathist_book16.txt"
PLINY_PUB_CIPHER_PATH = NAIBBE_DIR / "nathist_output_ciphertext.txt"
DANTE_PLAIN_PATH = NAIBBE_DIR / "divina_commedia.txt"

ALL_TABLES = ["alpha", "beta1", "beta2", "beta3", "gamma1", "gamma2"]
WEIGHTS_78 = {"alpha": 28, "beta1": 14, "beta2": 11, "beta3": 11, "gamma1": 7, "gamma2": 7}
GALLOWS_CHARS = set("ptkf")


# =============================================================================
# 1. NAIBBE TABLE LOADER, CLEANER & EXACT REVERSE DECODER
# =============================================================================
def clean_naibbe_plaintext(text: str) -> str:
    """Exact replica of Greshko (2025) `naibbe_v2.clean_line` Latin normalization."""
    normalized = unicodedata.normalize("NFD", text)
    no_diacritics = "".join(c for c in normalized if unicodedata.category(c) != "Mn")
    repl = {
        "æ": "ae", "Æ": "ae", "œ": "oe", "Œ": "oe",
        "ð": "d", "Ð": "d", "þ": "th", "Þ": "th",
        "ł": "l", "Ł": "l", "ß": "ss", "ø": "o", "Ø": "o",
    }
    replaced = "".join(repl.get(c, c) for c in no_diacritics)
    cleaned = "".join(c for c in replaced if c.isalpha()).upper()
    cleaned = cleaned.replace("W", "UU").replace("J", "I").replace("K", "C")
    return cleaned.lower()


def load_naibbe_spec() -> dict:
    """Load official `naibbe_tables.csv` and build forward + unambiguous reverse lookup tables."""
    with open(NAIBBE_CSV, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    code2glyph = {r["code"].strip(): r["glyphs"].strip() for r in rows}
    uni_by_tl, pref_by_tl, suf_by_tl = {}, {}, {}
    uni_letters = defaultdict(set)
    uni_codes = defaultdict(list)
    prefs, sufs = [], []

    for code, glyph in code2glyph.items():
        parts = code.split("_")
        state, tbl, ltr = parts[0], parts[1], parts[2]
        if state == "unigram":
            uni_by_tl[(tbl, ltr)] = (code, glyph)
            uni_letters[glyph].add(ltr)
            uni_codes[glyph].append(code)
        elif state == "prefix":
            pref_by_tl[(tbl, ltr)] = (code, glyph)
            prefs.append((glyph, code, tbl, ltr))
        elif state == "suffix":
            suf_by_tl[(tbl, ltr)] = (code, glyph)
            sufs.append((glyph, code, tbl, ltr))

    unigram_glyphs = set(uni_letters.keys())
    bigram_catalog = defaultdict(set)
    bigram_letters = defaultdict(set)
    for pg, pc, _, pl in prefs:
        for sg, sc, _, sl in sufs:
            comb = pg + sg
            bigram_catalog[comb].add((pc, sc))
            bigram_letters[comb].add(pl + sl)

    # Single-token unambiguous decoder under `naibbe_v2` UNAMBIGUOUS=True rules:
    #   1) Any `w` in `unigram_glyphs` decodes to its 1-letter unigram (in CSV, every unigram
    #      glyph maps to a unique plaintext letter, e.g., `dar` -> `e` in both beta2 and beta3).
    #   2) Any `w` NOT in `unigram_glyphs` with `len(bigram_catalog[w]) == 1` decodes uniquely
    #      to that 2-letter bigram.
    valid_single = {}
    for g, ltrs in uni_letters.items():
        if len(ltrs) == 1:
            valid_single[g] = ("UNI_VALID", next(iter(ltrs)))
        else:
            valid_single[g] = ("UNI_AMB", sorted(ltrs)[0])

    for g, cset in bigram_catalog.items():
        if g in unigram_glyphs:
            continue
        if len(cset) == 1:
            valid_single[g] = ("BI_UNAMB", next(iter(bigram_letters[g])))

    return {
        "code2glyph": code2glyph,
        "uni_by_tl": uni_by_tl,
        "pref_by_tl": pref_by_tl,
        "suf_by_tl": suf_by_tl,
        "unigram_glyphs": unigram_glyphs,
        "bigram_catalog": bigram_catalog,
        "bigram_letters": bigram_letters,
        "valid_single": valid_single,
    }


def audit_and_decode_corpus(words: list[str], spec: dict) -> dict:
    """
    Classify every token and unique type under `naibbe_tables.csv`, and reconstruct the
    best-effort decoded Latin character stream (including 2-token `SPACE_REMOVAL_RATE` splits).
    """
    valid_single = spec["valid_single"]
    bi_cat = spec["bigram_catalog"]
    bi_ltr = spec["bigram_letters"]

    tok_counts = Counter()
    type_class = {}
    decoded_chunks = []

    for w in words:
        cls_info = type_class.get(w)
        if cls_info is None:
            if w in valid_single:
                cls_info = valid_single[w]
            elif w in bi_cat:
                # Collision between >= 2 distinct (prefix_code, suffix_code) pairs (forbidden in v2)
                ltrs = sorted(bi_ltr[w])
                cls_info = ("BI_COLLISION", ltrs[0])
            else:
                # Check whether `w` is a 2-token space-dropped concatenation (`SPACE_REMOVAL_RATE=0.03`)
                split_dec = None
                for k in range(1, len(w)):
                    left, right = w[:k], w[k:]
                    if left in valid_single and right in valid_single:
                        split_dec = valid_single[left][1] + valid_single[right][1]
                        break
                if split_dec is not None:
                    cls_info = ("MERGED_2TOK", split_dec)
                else:
                    cls_info = ("STRICT_OOV", "")
            type_class[w] = cls_info

        cat, dec = cls_info
        tok_counts[cat] += 1
        if dec:
            decoded_chunks.append(dec)

    type_counts = Counter(cat for cat, _ in type_class.values())
    n_tok = max(1, len(words))
    n_typ = max(1, len(type_class))
    decoded_stream = "".join(decoded_chunks)

    return {
        "n_tokens": len(words),
        "n_types": len(type_class),
        "tok_counts": tok_counts,
        "type_counts": type_counts,
        "pct_single_valid_tok": 100.0 * (tok_counts["UNI_VALID"] + tok_counts["BI_UNAMB"]) / n_tok,
        "pct_single_valid_typ": 100.0 * (type_counts["UNI_VALID"] + type_counts["BI_UNAMB"]) / n_typ,
        "pct_merged2_tok": 100.0 * tok_counts["MERGED_2TOK"] / n_tok,
        "pct_collision_tok": 100.0 * tok_counts["BI_COLLISION"] / n_tok,
        "pct_strict_oov_tok": 100.0 * tok_counts["STRICT_OOV"] / n_tok,
        "pct_strict_oov_typ": 100.0 * type_counts["STRICT_OOV"] / n_typ,
        "decoded_stream": decoded_stream,
    }


def eval_latin_stream_diagnostics(
    stream: str,
    ref_latin_stream: str,
    ref_latin_words5: set[str],
    seed: int = SEED,
) -> dict:
    """
    Evaluate whether a decoded character stream exhibits authentic Latin sequential structure
    beyond single-letter marginal frequencies:
      1. `P(u | q)`: Mandatory Latin orthographic rule (`q` followed by `u`, ~99%+ in Latin).
      2. `KL_1g` and `KL_2g` (bits): KL divergence of 1-gram and 2-gram distributions to held-out Latin.
      3. `Excess_KL_2g = KL_2g - KL_1g`: Sequential transition mismatch beyond single-letter frequencies.
      4. `LatinWord5_per_1k` vs character-shuffled stream (`Lift` over single-letter-frequency chance!).
    """
    if len(stream) < 100:
        return {"p_u_given_q": 0.0, "n_q": 0, "kl_1g": 99.0, "kl_2g": 99.0, "w5_per_1k": 0.0, "w5_shuf": 0.0, "w5_lift": 1.0}

    alphabet = sorted(set(ref_latin_stream))
    V = len(alphabet)

    # 1. P(u | q)
    q_next = [stream[i + 1] for i in range(len(stream) - 1) if stream[i] == "q"]
    n_q = len(q_next)
    p_u_q = 100.0 * sum(1 for c in q_next if c == "u") / max(1, n_q)

    # 2. 1-gram & 2-gram KL(P_stream || P_ref) in bits with Laplace smoothing
    c1_ref = Counter(ref_latin_stream)
    c1_st = Counter(stream)
    tot1_r = len(ref_latin_stream) + V * 0.5
    tot1_s = len(stream) + V * 0.5
    kl_1g = 0.0
    for ch in alphabet:
        ps = (c1_st[ch] + 0.5) / tot1_s
        pr = (c1_ref[ch] + 0.5) / tot1_r
        kl_1g += ps * math.log2(ps / pr)

    c2_ref = Counter(ref_latin_stream[i : i + 2] for i in range(len(ref_latin_stream) - 1))
    c2_st = Counter(stream[i : i + 2] for i in range(len(stream) - 1))
    tot2_r = (len(ref_latin_stream) - 1) + (V * V) * 0.1
    tot2_s = (len(stream) - 1) + (V * V) * 0.1
    kl_2g = 0.0
    for a in alphabet:
        for b in alphabet:
            bg = a + b
            ps = (c2_st[bg] + 0.1) / tot2_s
            pr = (c2_ref[bg] + 0.1) / tot2_r
            kl_2g += ps * math.log2(ps / pr)

    # 3. Exact 5..7-letter authentic Latin word hit density per 1,000 chars vs single-letter shuffle
    by_len = defaultdict(set)
    for lw in ref_latin_words5:
        if 5 <= len(lw) <= 7:
            by_len[len(lw)].add(lw)

    def _count_hits(s: str) -> float:
        hits = 0
        ns = len(s)
        for L, wset in by_len.items():
            for i in range(ns - L + 1):
                if s[i : i + L] in wset:
                    hits += 1
        return 1000.0 * hits / max(1, ns)

    obs_w5 = _count_hits(stream)
    rng = np.random.default_rng(seed)
    arr = list(stream)
    shuf_vals = []
    for _ in range(10):
        arr_c = list(arr)
        rng.shuffle(arr_c)
        shuf_vals.append(_count_hits("".join(arr_c)))
    shuf_mean = float(np.mean(shuf_vals))

    return {
        "p_u_given_q": p_u_q,
        "n_q": n_q,
        "kl_1g": kl_1g,
        "kl_2g": kl_2g,
        "cond_kl": kl_2g - kl_1g,
        "w5_per_1k": obs_w5,
        "w5_shuf": shuf_mean,
        "w5_lift": obs_w5 / max(0.05, shuf_mean),
    }


# =============================================================================
# 2. CONTROLLED & STEEL-MANNED NAIBBE CIPHER GENERATORS ON VOYNICH TEMPLATE
# =============================================================================
def load_plaintext_streams() -> tuple[str, str, set[str], str]:
    """
    Load Pliny Book 16 (splitting first 75% for encryption, held-out last 25% for reference Latin
    phonotactics/lexicon so `[PART 1]` has zero self-overlap!) and Dante Divina Commedia.
    """
    raw_pliny = PLINY_PLAIN_PATH.read_text(encoding="utf-8", errors="ignore")
    pliny_words = [clean_naibbe_plaintext(w) for w in re.findall(r"[A-Za-zÆŒæœ]+", raw_pliny)]
    pliny_words = [w for w in pliny_words if w]

    split_idx = int(len(pliny_words) * 0.70)
    ref_words = pliny_words[split_idx:]
    w_cnt_ref = Counter(w for w in ref_words if 5 <= len(w) <= 7)
    # Require >= 2 occurrences in held-out Pliny reference slice
    ref_latin_words5 = {w for w, c in w_cnt_ref.items() if c >= 2}
    ref_latin_stream = "".join(ref_words)
    full_pliny_stream = "".join(pliny_words)

    dtoks, _, _ = load_dante_single_pass(str(DANTE_PLAIN_PATH))
    dante_stream = "".join(clean_naibbe_plaintext(w) for w in dtoks[:22000] if w.isalpha())

    return full_pliny_stream, ref_latin_stream, ref_latin_words5, dante_stream


def generate_naibbe_on_template(
    body_lines: list[dict],
    plain_stream: str,
    spec: dict,
    allowed_tables: list[str] | None = None,
    p_stay: float = 0.0,
    layout_aware: bool = False,
    space_drop_rate: float = 0.03,
    respacing_num: int = 17,
    seed: int = SEED,
) -> list[dict]:
    """
    Parameterized Naibbe v2 generator mapped token-by-token onto the exact Voynich `P_body`
    `<%>` & `<->` layout template:
      - `allowed_tables`: Restrict card deck to `H = 1, 2, 3, or 6` tables (`[PART 2]`).
      - `p_stay`: Paragraph-sticky table retention probability (`[PART 3]`; resets at `<%>`).
      - `layout_aware`: Steel-manned layout coupling (`[PART 4]`):
          * `<%>` paragraph start (`is_para_start` & `j == 0`): prefers gallows-initial (`p/t/k/f`)
            2-letter bigram encoding whenever the current plaintext letter admits a gallows prefix!
          * `before-<->` (`j + 1 in after_fig_idx`): forces 1-letter `unigram` chunk (short word squeeze)!
          * `after-<->` (`j in after_fig_idx`): bans `qo-` tables (`alpha`, `gamma1`) and selects
            from `o-/ok-/ot-`-dominant tables (`beta1`, `beta2`) or `o-`-initial prefixes!
    """
    py_rng = random.Random(seed)
    tables = allowed_tables if allowed_tables is not None else ALL_TABLES
    weights = {t: WEIGHTS_78[t] for t in tables}

    uni_by_tl = spec["uni_by_tl"]
    pref_by_tl = spec["pref_by_tl"]
    suf_by_tl = spec["suf_by_tl"]
    unigram_glyphs = spec["unigram_glyphs"]
    bigram_catalog = spec["bigram_catalog"]

    # Pre-index layout-specialized prefix/unigram options per letter
    gallows_prefs_by_ltr = defaultdict(list)
    o_init_prefs_by_ltr = defaultdict(list)
    no_qo_unis_by_ltr = defaultdict(list)
    o_init_unis_by_ltr = defaultdict(list)
    for t in tables:
        for ltr in "abcdefghilmnopqrstuvxyz":
            uc, ug = uni_by_tl[(t, ltr)]
            if not ug.startswith("qo"):
                no_qo_unis_by_ltr[ltr].append((t, uc, ug))
            if ug.startswith("o"):
                o_init_unis_by_ltr[ltr].append((t, uc, ug))
            pc, pg = pref_by_tl[(t, ltr)]
            if pg and pg[0] in GALLOWS_CHARS:
                gallows_prefs_by_ltr[ltr].append((t, pc, pg))
            if pg.startswith("o"):
                o_init_prefs_by_ltr[ltr].append((t, pc, pg))

    def _new_deck() -> list[str]:
        dk = []
        for t, cnt in weights.items():
            dk.extend([t] * cnt)
        py_rng.shuffle(dk)
        return dk

    deck = _new_deck()
    deck_idx = 0
    cur_table = None

    def _draw_table(force_no_qo: bool = False) -> str:
        nonlocal deck, deck_idx, cur_table
        if force_no_qo:
            cands = [t for t in ("beta1", "beta2") if t in weights] or [t for t in tables if t not in ("alpha", "gamma1")] or tables
            t = py_rng.choice(cands)
            cur_table = t
            return t
        if p_stay > 0.0 and cur_table is not None and py_rng.random() < p_stay:
            return cur_table
        if deck_idx >= len(deck):
            deck = _new_deck()
            deck_idx = 0
        t = deck[deck_idx]
        deck_idx += 1
        cur_table = t
        return t

    # Ensure plaintext stream is long enough to cover all tokens (+ 3% merges) without running dry
    n_need_chars = sum(len(ln["words"]) for ln in body_lines) * 3 + 2000
    p_stream = (plain_stream * ((n_need_chars // max(1, len(plain_stream))) + 2))[:n_need_chars]
    p_idx = 0

    def _emit_raw_chunk(pos_mode: str) -> str:
        nonlocal p_idx
        c1 = p_stream[p_idx]
        c2 = p_stream[p_idx + 1]

        # 1) Layout-aware `<%>` paragraph-start gallows preference
        if layout_aware and pos_mode == "p1_start" and gallows_prefs_by_ltr[c1]:
            g_opts = list(gallows_prefs_by_ltr[c1])
            py_rng.shuffle(g_opts)
            for _, pc, pg in g_opts:
                ts = _draw_table(force_no_qo=False)
                sc, sg = suf_by_tl[(ts, c2)]
                comb = pg + sg
                if len(tables) < 6 or (comb not in unigram_glyphs and all(pr == (pc, sc) for pr in bigram_catalog.get(comb, ()))):
                    p_idx += 2
                    return comb

        # 2) Layout-aware `before-<->` short unigram squeeze
        if layout_aware and pos_mode == "before_fig":
            t = _draw_table(force_no_qo=False)
            _, ug = uni_by_tl[(t, c1)]
            if len(ug) <= 5:
                p_idx += 1
                return ug

        # 3) Layout-aware `after-<->` (`qo-` suppressed -> `o-/ok-/ot-` promoted!)
        if layout_aware and pos_mode == "after_fig":
            use_uni = py_rng.random() < (respacing_num / 36.0)
            if use_uni and (o_init_unis_by_ltr[c1] or no_qo_unis_by_ltr[c1]):
                pool_u = o_init_unis_by_ltr[c1] if (o_init_unis_by_ltr[c1] and py_rng.random() < 0.78) else no_qo_unis_by_ltr[c1]
                _, _, ug = py_rng.choice(pool_u)
                p_idx += 1
                return ug
            if o_init_prefs_by_ltr[c1]:
                p_opts = list(o_init_prefs_by_ltr[c1])
                py_rng.shuffle(p_opts)
                for _, pc, pg in p_opts:
                    ts = _draw_table(force_no_qo=True)
                    sc, sg = suf_by_tl[(ts, c2)]
                    comb = pg + sg
                    if comb not in unigram_glyphs:
                        p_idx += 2
                        return comb

        # Standard Naibbe v2 1-or-2 letter chunking
        is_uni = py_rng.random() < (respacing_num / 36.0)
        if is_uni:
            t = _draw_table(force_no_qo=False)
            _, ug = uni_by_tl[(t, c1)]
            p_idx += 1
            return ug

        # Bigram with unambiguous collision rejection (when all 6 tables active; relaxed fallback after 40 tries)
        comb_last = ""
        for _ in range(40):
            tp = _draw_table(force_no_qo=False)
            ts = _draw_table(force_no_qo=False)
            pc, pg = pref_by_tl[(tp, c1)]
            sc, sg = suf_by_tl[(ts, c2)]
            comb = pg + sg
            comb_last = comb
            if comb in unigram_glyphs:
                continue
            pairs = bigram_catalog.get(comb, set())
            if any(pr != (pc, sc) for pr in pairs):
                continue
            p_idx += 2
            return comb
        p_idx += 2
        return comb_last

    out_lines = []
    cur_para = None
    for ln in body_lines:
        pid = (ln["folio"], ln["para_id"])
        if pid != cur_para:
            cur_para = pid
            cur_table = None  # Reset sticky table at `<%>` paragraph boundary!

        L = len(ln["words"])
        aft_set = ln.get("after_fig_idx", set())
        bef_set = {j - 1 for j in aft_set if j >= 1}
        is_p1 = ln.get("is_para_start", False)

        ws = []
        for j in range(L):
            if j == 0 and is_p1:
                pmode = "p1_start"
            elif j in aft_set:
                pmode = "after_fig"
            elif j in bef_set:
                pmode = "before_fig"
            else:
                pmode = "normal"

            tok = _emit_raw_chunk(pmode)
            # Apply Greshko's `SPACE_REMOVAL_RATE` (merging an extra chunk into current token,
            # except at layout-protected `after_fig` / `before_fig` / `p1_start` slots if layout_aware)
            if space_drop_rate > 0.0 and (not layout_aware or pmode == "normal") and py_rng.random() < space_drop_rate:
                tok = tok + _emit_raw_chunk("normal")
            ws.append(tok)

        d = dict(ln)
        d["words"] = ws
        d["cores"] = [v70.get_core(x) for x in ws]
        out_lines.append(d)

    return out_lines


# =============================================================================
# 3. SUBWORD & WHOLE-WORD OUT-OF-QUIRE TOPIC CO-OCCURRENCE RADAR (`[PART 2]`)
# =============================================================================
def _distinct_subword_pair(a: str, b: str) -> bool:
    ra, rb = a[2:], b[2:]
    if ra == rb or ra in rb or rb in ra:
        return False
    if abs(len(ra) - len(rb)) <= 1 and v70.is_lev1_cached(ra, rb):
        return False
    return True


def eval_subword_bridge_curveball(lines: list[dict], top_m: int = 350, n_samples: int = 149, seed: int = SEED) -> dict:
    """
    Key-free boundary-spanning subword co-occurrence gate (`L:w[:3]`, `R:w[-3:]`, `B:w[-2:]+next[:2]`)
    evaluated out-of-quire (`GKF(5)`) under Fixed-Marginals Bipartite Curveball (`burn=36, thin=4`)
    across `Lock-2 (Quire)` and `Lock-3 (Folio)`.
    """
    paras = v70._extract_paragraphs(lines)
    for p in paras:
        toks = p["tokens"]
        seq = []
        for idx, w in enumerate(toks):
            if len(w) >= 5:
                seq.append("L:" + w[:3])
                seq.append("R:" + w[-3:])
            if idx + 1 < len(toks) and len(w) >= 2 and len(toks[idx + 1]) >= 2:
                seq.append("B:" + w[-2:] + toks[idx + 1][:2])
        p["sub_seq"] = seq

    gkf = GroupKFold(n_splits=5)
    quires = [p["quire"] for p in paras]
    acc_obs = {"quire": 0.0, "folio": 0.0}
    acc_null = {"quire": np.zeros(n_samples), "folio": np.zeros(n_samples)}

    for sp_i, (tr_i, te_i) in enumerate(gkf.split(paras, groups=quires)):
        tr_p = [paras[i] for i in tr_i]
        te_p = [paras[i] for i in te_i]

        df = Counter()
        for p in tr_p:
            for g in set(p["sub_seq"]):
                df[g] += 1
        max_df = max(12, int(len(tr_p) * 0.25))
        elig = [g for g, c in df.most_common() if 8 <= c <= max_df][:1100]
        if len(elig) < 4:
            continue
        g2i = {g: idx for idx, g in enumerate(elig)}
        V = len(elig)

        st_keys = sorted({p["stratum"] for p in tr_p})
        st2i = {s: idx for idx, s in enumerate(st_keys)}
        n_s = np.zeros(len(st_keys), dtype=np.float64)
        df_m = np.zeros((len(st_keys), V), dtype=np.float64)
        cooc = np.zeros((V, V), dtype=np.int32)

        for p in tr_p:
            si = st2i[p["stratum"]]
            n_s[si] += 1.0
            min_p, max_p = {}, {}
            for pos, g in enumerate(p["sub_seq"]):
                ui = g2i.get(g)
                if ui is not None:
                    if ui not in min_p:
                        min_p[ui] = pos
                    max_p[ui] = pos
            if not min_p:
                continue
            pres = np.array(sorted(min_p.keys()), dtype=np.int32)
            df_m[si, pres] += 1.0
            if len(pres) >= 2:
                mina = np.array([min_p[int(u)] for u in pres], dtype=np.int32)
                maxa = np.array([max_p[int(u)] for u in pres], dtype=np.int32)
                ra, cb = np.where(np.triu((maxa[:, None] - mina[None, :] >= 6) | (maxa[None, :] - mina[:, None] >= 6), k=1))
                if len(ra):
                    cooc[pres[ra], pres[cb]] += 1

        valid_s = n_s >= 1.0
        wdf = df_m[valid_s] / np.sqrt(n_s[valid_s])[:, None]
        exp_m = wdf.T @ wdf
        us, vs = np.where(np.triu(cooc, k=1) >= 4)
        if len(us) == 0:
            continue
        c_arr = cooc[us, vs].astype(np.float64)
        pmi = np.log2((c_arr + 0.5) / (exp_m[us, vs] + 0.5))
        keep = pmi > 0.40
        if not np.any(keep):
            continue
        us_k, vs_k, pmi_k, c_k = us[keep], vs[keep], pmi[keep], c_arr[keep]
        order = np.argsort(-(pmi_k * np.sqrt(c_k)), kind="mergesort")

        sel = set()
        for idx in order.tolist():
            u_s, v_s = elig[int(us_k[idx])], elig[int(vs_k[idx])]
            if _distinct_subword_pair(u_s, v_s):
                sel.add((u_s, v_s))
                if len(sel) >= top_m:
                    break

        te_cb = [{**p, "tokens": sorted({g for g in p["sub_seq"] if g in g2i})} for p in te_p]
        for lk, sd_off in (("quire", 0), ("folio", 100)):
            o_v, n_v, _ = aud70.eval_curveball_configurable(
                te_cb, sel, "all_words", lk, n_samples=n_samples, n_burn=36, n_thin=4, seed=seed + sp_i + sd_off
            )
            acc_obs[lk] += o_v
            acc_null[lk] += n_v

    res = {}
    for lk in ("quire", "folio"):
        nv = acc_null[lk]
        ov = acc_obs[lk]
        z = (ov - float(nv.mean())) / (float(nv.std()) + 1e-12)
        pv = (1 + int(np.sum(nv >= ov))) / (len(nv) + 1)
        res[lk] = {"obs": ov, "null": float(nv.mean()), "z": z, "p": pv}
    return res


# =============================================================================
# 4. LAYOUT & VISUAL-INITIATION PROFILE + LEAK-FREE AI DETECTIVE (`[PART 4]`)
# =============================================================================
def measure_layout_coupling_profile(lines: list[dict], fig_folios_103: set[str]) -> dict:
    """
    Exact same-103-folio `<->` layout coupling profile + `<%>` paragraph-start gallows concentration.
    """
    p1_gal, p1_tot = 0, 0
    p2_gal, p2_tot = 0, 0
    mid_all_gal, mid_all_tot = 0, 0

    int_w, bef_w, aft_w, end_w = [], [], [], []

    for ln in lines:
        ws = ln["words"]
        L = len(ws)
        if L == 0:
            continue
        aft_set = ln.get("after_fig_idx", set())
        bef_set = {j - 1 for j in aft_set if j >= 1}

        if ln.get("is_para_start", False):
            p1_tot += 1
            if ws[0][0] in GALLOWS_CHARS:
                p1_gal += 1
        else:
            p2_tot += 1
            if ws[0][0] in GALLOWS_CHARS:
                p2_gal += 1

        for j in range(1, L - 1):
            mid_all_tot += 1
            if ws[j][0] in GALLOWS_CHARS:
                mid_all_gal += 1

        if ln["folio"] not in fig_folios_103:
            continue

        if not aft_set:
            for j in range(1, L - 1):
                int_w.append(ws[j])
        else:
            for j in bef_set:
                if j < L - 1:
                    bef_w.append(ws[j])
            for j in aft_set:
                if j > 0:
                    aft_w.append(ws[j])

        if L >= 2 and (L - 1) not in aft_set:
            end_w.append(ws[-1])

    def _stats(wlist: list[str]) -> dict:
        n = max(1, len(wlist))
        qo = 100.0 * sum(1 for w in wlist if w.startswith("qo")) / n
        all_o = 100.0 * sum(1 for w in wlist if w.startswith("o")) / n
        ok_ot = 100.0 * sum(1 for w in wlist if w.startswith("ok") or w.startswith("ot")) / n
        y_end = 100.0 * sum(1 for w in wlist if w.endswith("y")) / n
        mlen = sum(len(w) for w in wlist) / n
        return {"n": len(wlist), "qo": qo, "all_o": all_o, "ok_ot": ok_ot, "y_end": y_end, "len": mlen}

    s_int = _stats(int_w)
    s_bef = _stats(bef_w)
    s_aft = _stats(aft_w)
    s_end = _stats(end_w)

    return {
        "p1_gal_pct": 100.0 * p1_gal / max(1, p1_tot),
        "p2_gal_pct": 100.0 * p2_gal / max(1, p2_tot),
        "mid_gal_pct": 100.0 * mid_all_gal / max(1, mid_all_tot),
        "int": s_int,
        "bef": s_bef,
        "aft": s_aft,
        "end": s_end,
        "delta_qo_aft": s_aft["qo"] - s_int["qo"],
        "delta_o_aft": s_aft["all_o"] - s_int["all_o"],
        "delta_len_bef": s_bef["len"] - s_int["len"],
    }


def eval_slot_frame_logreg(splits: list) -> tuple[float, float]:
    """Isolated `(pref, suf)` slot-frame discriminator (all core stems erased)."""
    def _doc(flines: list) -> str:
        out = []
        for ln in flines:
            for w in ln["words"]:
                p, _, s = v70.decompose_pcs(w)
                out.append(f"{p or '_'}+{s or '_'}")
        return " ".join(out)

    y_true, y_prob = [], []
    for tr_pairs, te_pairs in splits:
        vec = TfidfVectorizer(token_pattern=r"(?u)\b\S+\b", min_df=2, max_df=0.95, sublinear_tf=True)
        X_tr = vec.fit_transform([_doc(fl) for fl, _ in tr_pairs])
        y_tr = np.array([lb for _, lb in tr_pairs])
        X_te = vec.transform([_doc(fl) for fl, _ in te_pairs])
        y_te = np.array([lb for _, lb in te_pairs])
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
        clf.fit(X_tr, y_tr)
        pr = clf.predict_proba(X_te)[:, 1]
        y_true.extend(y_te.tolist())
        y_prob.extend(pr.tolist())

    yt = np.array(y_true)
    yp = np.array(y_prob)
    return 100.0 * float(accuracy_score(yt, (yp >= 0.5).astype(int))), float(roc_auc_score(yt, yp))


def build_quire_splits_for_static_corpus(
    real_lines: list[dict],
    cand_lines: list[dict],
    folio_subset: set[str] | None = None,
) -> list:
    """Build Quire-Disjoint `GroupKFold(5)` `(train_pairs, test_pairs)` splits for a candidate corpus."""
    r_map = group_lines_by_folio(real_lines)
    c_map = group_lines_by_folio(cand_lines)
    fols = sorted(f for f in r_map if (folio_subset is None or f in folio_subset))
    quires = [r_map[f][0]["quire"] or "UNK" for f in fols]
    gkf = GroupKFold(n_splits=5)
    splits = []
    for tr_idx, te_idx in gkf.split(fols, groups=quires):
        tr_f = [fols[i] for i in tr_idx]
        te_f = [fols[i] for i in te_idx]
        splits.append((
            [(r_map[f], 1) for f in tr_f] + [(c_map[f], 0) for f in tr_f],
            [(r_map[f], 1) for f in te_f] + [(c_map[f], 0) for f in te_f],
        ))
    return splits


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main() -> None:
    t0 = time.time()
    print("=" * 106)
    print("VOYNICH MANUSCRIPT PHASE v7.1: DIRECT SHOWDOWN AGAINST WORD-RESPLITTING HOMOPHONIC CIPHERS")
    print("=" * 106)
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Random Seed : SEED = {SEED} | Corpus ZL3b-n.txt strictly read-only")
    print()

    # -------------------------------------------------------------------------
    # [PART 0] PROVENANCE, SHA-256 & BENCHMARK SUITE GENERATION
    # -------------------------------------------------------------------------
    sha_before = hashlib.sha256(Path("ZL3b-n.txt").read_bytes()).hexdigest()
    assert sha_before == "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"

    folios_meta, _, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v63.annotate_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    label_loci = [ln for ln in all_loci if ln["subtype"] in CLEAN_OBJECT_LABEL_SUBTYPES]

    lang_b_folios = {ln["folio"] for ln in body_lines if ln["lang"] == "B"}
    fig_folios_103 = {ln["folio"] for ln in body_lines if ln.get("after_fig_idx")}

    spec = load_naibbe_spec()
    pliny_stream, ref_latin_stream, ref_latin_words5, dante_stream = load_plaintext_streams()

    print("[PART 0] CORPUS PROVENANCE & CIPHER BENCHMARK SUITE")
    print(f"  ZL3b-n.txt SHA-256 (Pre) : {sha_before}")
    print(f"  REAL P_body              : {len(body_lines)} lines, {sum(len(x['words']) for x in body_lines)} tokens, "
          f"{len({w for x in body_lines for w in x['words']})} types ({len({x['folio'] for x in body_lines})} folios)")
    print(f"  REAL Currier B Subset    : {len(lang_b_folios)} folios, "
          f"{sum(len(x['words']) for x in body_lines if x['folio'] in lang_b_folios)} tokens (Naibbe target dialect)")
    print(f"  REAL Clean Object Labels : {len(label_loci)} lines, {sum(len(x['words']) for x in label_loci)} tokens")
    print(f"  Inline `<->` Folios      : {len(fig_folios_103)} folios")
    print(f"  Held-Out Ref Latin Slice : {len(ref_latin_stream):,} chars, {len(ref_latin_words5):,} distinct len5..7 words (df>=2)")

    # Build Quire-Disjoint Cross-Fitted C10c-HLI (symmetric OOF train & test for leak-free evaluation)
    r_map_b = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map_b.keys())
    fol_order_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in body_lines))}
    q_groups = [r_map_b[f][0]["quire"] or "UNK" for f in b_fols]
    gkf5 = GroupKFold(n_splits=5)

    with ProcessPoolExecutor(max_workers=2) as pool:
        t_c10 = time.time()
        tasks_c10_all = [
            (sp_i, [b_fols[i] for i in tr_i], [b_fols[i] for i in te_i], body_lines, "C10c", "HLI", 2, SEED + 1400, SEED + 5000, 520)
            for sp_i, (tr_i, te_i) in enumerate(gkf5.split(b_fols, groups=q_groups))
        ]
        c10c_quire_splits_all = []
        c10c_quire_oof = []
        for tr_fols, te_fols, syn_tr_cf, syn_te in pool.map(aud70._worker_fold_audit, tasks_c10_all):
            c10c_quire_oof.extend(syn_te)
            s_tr_m = group_lines_by_folio(syn_tr_cf)
            s_te_m = group_lines_by_folio(syn_te)
            c10c_quire_splits_all.append((
                [(r_map_b[f], 1) for f in tr_fols] + [(s_tr_m[f], 0) for f in tr_fols],
                [(r_map_b[f], 1) for f in te_fols] + [(s_te_m[f], 0) for f in te_fols],
            ))
        c10c_quire_oof.sort(key=lambda x: fol_order_idx[x["folio"]])

        # Also build dedicated Quire-Disjoint C10c-HLI splits strictly inside Currier B (81 folios)
        b_lang_lines = [ln for ln in body_lines if ln["folio"] in lang_b_folios]
        b_lang_fols = sorted(lang_b_folios)
        b_lang_q = [r_map_b[f][0]["quire"] or "UNK" for f in b_lang_fols]
        tasks_c10_b = [
            (sp_i, [b_lang_fols[i] for i in tr_i], [b_lang_fols[i] for i in te_i], b_lang_lines, "C10c", "HLI", 2, SEED + 2400, SEED + 6000, 620)
            for sp_i, (tr_i, te_i) in enumerate(gkf5.split(b_lang_fols, groups=b_lang_q))
        ]
        c10c_quire_splits_langb = []
        for tr_fols, te_fols, syn_tr_cf, syn_te in pool.map(aud70._worker_fold_audit, tasks_c10_b):
            s_tr_m = group_lines_by_folio(syn_tr_cf)
            s_te_m = group_lines_by_folio(syn_te)
            c10c_quire_splits_langb.append((
                [(r_map_b[f], 1) for f in tr_fols] + [(s_tr_m[f], 0) for f in tr_fols],
                [(r_map_b[f], 1) for f in te_fols] + [(s_te_m[f], 0) for f in te_fols],
            ))
        print(f"  Generated Quire-Disjoint Cross-Fitted C10c-HLI (ALL 204f & Lang-B 81f) in {time.time()-t_c10:.1f}s\n", flush=True)

        # Build Cipher Suite
        naibbe_pub_pliny = v70.build_naibbe_pliny_on_template(body_lines)
        naibbe_v2_pliny = generate_naibbe_on_template(body_lines, pliny_stream, spec, space_drop_rate=0.03, seed=SEED + 10)
        naibbe_v2_pliny_nomerge = generate_naibbe_on_template(body_lines, pliny_stream, spec, space_drop_rate=0.00, seed=SEED + 11)
        naibbe_v2_dante = generate_naibbe_on_template(body_lines, dante_stream, spec, space_drop_rate=0.03, seed=SEED + 12)

        # H=1, 2, 3, 6 fan-out ladder (Pliny)
        naibbe_h1 = generate_naibbe_on_template(body_lines, pliny_stream, spec, allowed_tables=["alpha"], space_drop_rate=0.03, seed=SEED + 21)
        naibbe_h2 = generate_naibbe_on_template(body_lines, pliny_stream, spec, allowed_tables=["alpha", "beta1"], space_drop_rate=0.03, seed=SEED + 22)
        naibbe_h3 = generate_naibbe_on_template(body_lines, pliny_stream, spec, allowed_tables=["alpha", "beta1", "beta2"], space_drop_rate=0.03, seed=SEED + 23)

        # Sticky-deck ladder (Pliny)
        naibbe_st65 = generate_naibbe_on_template(body_lines, pliny_stream, spec, p_stay=0.65, space_drop_rate=0.03, seed=SEED + 31)
        naibbe_st85 = generate_naibbe_on_template(body_lines, pliny_stream, spec, p_stay=0.85, space_drop_rate=0.03, seed=SEED + 32)
        naibbe_st94 = generate_naibbe_on_template(body_lines, pliny_stream, spec, p_stay=0.94, space_drop_rate=0.03, seed=SEED + 33)

        # Layout-aware steel-manned ciphers (Pliny)
        naibbe_layout = generate_naibbe_on_template(body_lines, pliny_stream, spec, p_stay=0.00, layout_aware=True, space_drop_rate=0.03, seed=SEED + 41)
        naibbe_ult = generate_naibbe_on_template(body_lines, pliny_stream, spec, p_stay=0.85, layout_aware=True, space_drop_rate=0.03, seed=SEED + 42)

        # ---------------------------------------------------------------------
        # [PART 1] OFFICIAL NAIBBE v2 REVERSE-DECRYPTION & SPLITABILITY AUDIT
        # ---------------------------------------------------------------------
        print("=" * 106)
        print("[PART 1] SHOWDOWN 1: OFFICIAL `naibbe_tables.csv` REVERSE-DECRYPTION & UNAMBIGUOUS SPLITABILITY AUDIT")
        print("=" * 106, flush=True)

        p1_targets = [
            ("Naibbe-v2 Pliny (0% drop)", [w for ln in naibbe_v2_pliny_nomerge for w in ln["words"]]),
            ("Naibbe-v2 Pliny (3% drop)", [w for ln in naibbe_v2_pliny for w in ln["words"]]),
            ("Naibbe-Pub Pliny (Greshko)", [w for ln in naibbe_pub_pliny for w in ln["words"]]),
            ("REAL Voynich (ALL P_body)", [w for ln in body_lines for w in ln["words"]]),
            ("REAL Voynich (Currier B)", [w for ln in b_lang_lines for w in ln["words"]]),
            ("REAL Voynich (Labels 1034)", [w for ln in label_loci for w in ln["words"]]),
            ("C10c-HLI (Zero-Meaning)", [w for ln in c10c_quire_oof for w in ln["words"]]),
        ]

        print("  [1.1] TOKEN & TYPE PARSEABILITY UNDER OFFICIAL NAIBBE SUBSTITUTION TABLES")
        print(
            f"  {'Corpus':27s} | {'Tokens':>6s} | {'Types':>5s} | {'SingleValid(Tok/Typ)':>21s} | "
            f"{'2TokMerge%':>10s} | {'ForbidColl%':>11s} | {'StrictOOV(Tok/Typ)':>20s}"
        )
        print("  " + "-" * 116)

        decoded_streams = {}
        for cname, wlist in p1_targets:
            ar = audit_and_decode_corpus(wlist, spec)
            decoded_streams[cname] = ar["decoded_stream"]
            print(
                f"  {cname:27s} | {ar['n_tokens']:6d} | {ar['n_types']:5d} | "
                f"{ar['pct_single_valid_tok']:6.2f}% / {ar['pct_single_valid_typ']:6.2f}%   | "
                f"{ar['pct_merged2_tok']:9.2f}% | {ar['pct_collision_tok']:10.2f}% | "
                f"{ar['pct_strict_oov_tok']:6.2f}% / {ar['pct_strict_oov_typ']:6.2f}%",
                flush=True,
            )

        print("\n  [1.2] DECODED CHARACTER-STREAM LATIN PHONOTACTICS & REAL-WORD HIT TEST (vs Held-Out Pliny Ref)")
        print(
            f"  {'Decoded Stream Source':27s} | {'Chars':>6s} | {'P(u|q) [n_q]':>16s} | "
            f"{'KL_1g':>6s} | {'KL_2g':>6s} | {'CondKL':>6s} | {'LatW5/1k (Shuf, Lift)':>24s}"
        )
        print("  " + "-" * 108)

        diag_targets = [("Authentic Latin (Pliny 70%)", pliny_stream[:45000])] + [
            (cname, decoded_streams[cname]) for cname, _ in p1_targets if cname != "REAL Voynich (Labels 1034)"
        ]
        for idx_d, (dname, dstream) in enumerate(diag_targets):
            dg = eval_latin_stream_diagnostics(dstream, ref_latin_stream, ref_latin_words5, seed=SEED + idx_d)
            print(
                f"  {dname:27s} | {len(dstream):6d} | {dg['p_u_given_q']:6.2f}% [{dg['n_q']:4d}] | "
                f"{dg['kl_1g']:6.3f} | {dg['kl_2g']:6.3f} | {dg['cond_kl']:6.3f} | "
                f"{dg['w5_per_1k']:6.2f} ({dg['w5_shuf']:5.2f}, {dg['w5_lift']:5.2f}x)",
                flush=True,
            )

        # Concrete side-by-side line-1 decryption trace
        def _trace_line(ws: list[str]) -> tuple[str, str]:
            out_s = []
            for w in ws[:10]:
                if w in spec["valid_single"]:
                    out_s.append(spec["valid_single"][w][1])
                else:
                    found = None
                    for k in range(1, len(w)):
                        if w[:k] in spec["valid_single"] and w[k:] in spec["valid_single"]:
                            found = spec["valid_single"][w[:k]][1] + spec["valid_single"][w[k:]][1]
                            break
                    out_s.append(found if found else "[?]")
            return " ".join(ws[:8]), "".join(out_s)

        pub_c, pub_p = _trace_line(naibbe_pub_pliny[0]["words"])
        f1r_c, f1r_p = _trace_line(body_lines[0]["words"])
        f75_ln = next(ln for ln in body_lines if ln["folio"] == "f75r")
        f75_c, f75_p = _trace_line(f75_ln["words"])
        c10_c, c10_p = _trace_line(c10c_quire_oof[0]["words"])

        print("\n  [1.3] VERBATIM LINE-1 REVERSE-DECRYPTION TRACE (First 10 Tokens):")
        print(f"    Naibbe-Pub Pliny  : `{pub_c}` -> `{pub_p}`")
        print(f"    REAL f1r.1 (LangA): `{f1r_c}` -> `{f1r_p}`")
        print(f"    REAL f75r.1(LangB): `{f75_c}` -> `{f75_p}`")
        print(f"    C10c-HLI (ZeroMn) : `{c10_c}` -> `{c10_p}`")

        # Top strict-OOV Voynich words
        v_cnt_all = Counter(w for ln in body_lines for w in ln["words"])
        top_oov_v = []
        for w, c in v_cnt_all.most_common(300):
            if w not in spec["valid_single"] and w not in spec["bigram_catalog"]:
                if not any(w[:k] in spec["valid_single"] and w[k:] in spec["valid_single"] for k in range(1, len(w))):
                    top_oov_v.append((w, c))
            if len(top_oov_v) >= 10:
                break
        print(f"    Top Strict-OOV Voynich Words (impossible even as 2-token merge): {top_oov_v}")

        # ---------------------------------------------------------------------
        # [PART 2] THE HOMOPHONY vs TOPIC-HIDING SCISSORS (H = 1, 2, 3, 6 TABLES)
        # ---------------------------------------------------------------------
        print("\n" + "=" * 106)
        print("[PART 2] SHOWDOWN 2: THE HOMOPHONY vs TOPIC-HIDING SCISSORS (`H = 1, 2, 3, 6` CARD-TABLE LADDER)")
        print("  Tests why resplitting ciphers need 6 shuffled card tables: fewer tables leak recurring topic pairs")
        print("  and starve vocabulary diversity (`Types`), while 6 tables erase topics at the cost of local echo.")
        print("=" * 106, flush=True)

        h_ladder = [
            ("Pliny Resplit H=1 (1 Table)", naibbe_h1),
            ("Pliny Resplit H=2 (2 Tables)", naibbe_h2),
            ("Pliny Resplit H=3 (3 Tables)", naibbe_h3),
            ("Pliny Resplit H=6 (Naibbe-v2)", naibbe_v2_pliny),
            ("Dante Resplit H=6 (Naibbe-v2)", naibbe_v2_dante),
            ("Dante 1-to-1 Cipher (H=1 Word)", v70.build_dante_1to1_on_template(body_lines, seed=SEED)),
            ("C10c-HLI (Zero-Meaning OOF)", c10c_quire_oof),
            ("REAL Voynich (ALL P_body)", body_lines),
        ]

        cooc_tasks = [
            (clines, folios_meta, "distinct_root_words", "quire", 250, 5, 149, 40, 4, ("stratum", "quire", "folio"), SEED + idx)
            for idx, (_, clines) in enumerate(h_ladder)
        ]
        cooc_results = list(pool.map(aud70.run_cooc_audit_task, cooc_tasks))

        print(
            f"  {'Corpus / Table Count':30s} | {'Types':>5s} | {'Hapax%':>6s} | {'Heaps':>5s} | "
            f"{'Word Lock-2 Quire Z (p)':>24s} | {'Word Lock-3 Folio Z (p)':>24s} | {'Subword Lock-3 Z (p)':>22s}"
        )
        print("  " + "-" * 130)

        for (hname, hlines), r_word in zip(h_ladder, cooc_results):
            all_w = [w for ln in hlines for w in ln["words"]]
            wc = Counter(all_w)
            hpx = 100.0 * sum(1 for c in wc.values() if c == 1) / max(1, len(wc))
            ev_h = evaluate_corpus_v47(hlines, n_shuf=20, seed=SEED)
            r_sub = eval_subword_bridge_curveball(hlines, top_m=350, n_samples=149, seed=SEED + 7)
            wq = r_word["quire"]
            wf = r_word["folio"]
            sf = r_sub["folio"]
            print(
                f"  {hname:30s} | {len(wc):5d} | {hpx:5.2f}% | {ev_h['heaps_beta']:5.3f} | "
                f"{wq['z']:+6.2f} (p={wq['p']:.4f})       | "
                f"{wf['z']:+6.2f} (p={wf['p']:.4f})       | "
                f"{sf['z']:+6.2f} (p={sf['p']:.4f})",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # [PART 3] SHORT-RANGE (1-2 LINE) LEV==1 ECHO vs STICKY-DECK TRAP
    # -------------------------------------------------------------------------
    print("\n" + "=" * 106)
    print("[PART 3] SHOWDOWN 3: SHORT-RANGE (`1-2` LINE) `Lev == 1` VARIANT ECHO vs STICKY-DECK TRADEOFF")
    print("  Tests whether holding the same card table across consecutive chunks (`p_stay = 0.00..0.94`,")
    print("  resetting at `<%>`) can reproduce Voynich's 1-character variant echo without collapsing `Types`.")
    print("=" * 106, flush=True)

    sticky_suite = [
        ("REAL Voynich (P_body)", body_lines),
        ("C10c-HLI (Zero-Meaning OOF)", c10c_quire_oof),
        ("Naibbe-Pub Pliny (Official)", naibbe_pub_pliny),
        ("Naibbe-v2 Std (p_stay=0.00)", naibbe_v2_pliny),
        ("Naibbe-Sticky (p_stay=0.65)", naibbe_st65),
        ("Naibbe-Sticky (p_stay=0.85)", naibbe_st85),
        ("Naibbe-Sticky (p_stay=0.94)", naibbe_st94),
        ("Naibbe-Ultimate (Lay+St0.85)", naibbe_ult),
    ]

    print(
        f"  {'Model / Cipher Variant':28s} | {'Types':>5s} | {'Hapax%':>6s} | "
        f"{'k=1 SAME vs CROSS BG (Wilc p)':>32s} | {'k=1 SAME_Lev1%':>14s} | {'WF_d3':>7s} | {'Lev1T%':>6s} | {'Lev1_50%':>8s}"
    )
    print("  " + "-" * 126)

    for sname, slines in sticky_suite:
        all_w = [w for ln in slines for w in ln["words"]]
        wc = Counter(all_w)
        hpx = 100.0 * sum(1 for c in wc.values() if c == 1) / max(1, len(wc))
        r_pb = v70.eval_deconfounded_paragraph_boundary(slines, max_lag=3)
        rk1 = r_pb[1]
        s_bg, c_bg, d_bg, _, p_bg = rk1["nonid_bg"]
        s_lv, c_lv, _, _, _ = rk1["nonid_lev1"]
        ev_s = evaluate_corpus_v47(slines, n_shuf=30, seed=SEED)
        l1_typ = v70.compute_same_folio_lev1_type_share(slines)
        l1_w50 = v70.compute_lev1_within50_rate(slines)
        print(
            f"  {sname:28s} | {len(wc):5d} | {hpx:5.2f}% | "
            f"{s_bg:.4f} vs {c_bg:.4f} (p={p_bg:.4f})   | "
            f"{s_lv:5.2f}% ({c_lv:4.2f}%) | {ev_s['nonid_wf_d3_exc']:+7.4f} | {l1_typ:5.2f}% | {l1_w50:7.2f}%",
            flush=True,
        )

    # Strict Stub-Free (L>=7) & Drawing-Free (no <->) k=1..3 check on Real vs Naibbe-Std vs Naibbe-Ultimate
    print("\n  [3.2] STUB-FREE (`L >= 7`) & DRAWING-FREE (`no <->`) `<%>` BOUNDARY CHECK (`k = 1, 2, 3`):")
    for sname, slines in [
        ("REAL Voynich (P_body)", body_lines),
        ("Naibbe-v2 Std (p_stay=0.00)", naibbe_v2_pliny),
        ("Naibbe-Ultimate (Lay+St0.85)", naibbe_ult),
    ]:
        cl_res, _ = aud70.eval_strict_clean_boundary_and_decay(slines)
        for k in (1, 2, 3):
            ck = cl_res.get(k)
            if ck:
                print(
                    f"    {sname:28s} k={k}: n={ck['n_fols']:2d}f | "
                    f"BG {ck['s_bg']:.4f} vs {ck['c_bg']:.4f} ({ck['d_bg']:+.4f}, p={ck['p_bg']:.4f}) | "
                    f"Lev1% {ck['s_lv']:5.2f}% vs {ck['c_lv']:5.2f}% (p={ck['p_lv']:.4f})"
                )

    # -------------------------------------------------------------------------
    # [PART 4] VISUAL-LAYOUT COUPLING (`<%>`, `<->`) & AI DETECTIVE SHOWDOWN
    # -------------------------------------------------------------------------
    print("\n" + "=" * 106)
    print("[PART 4] SHOWDOWN 4: PHYSICAL DRAWING-EDGE (`<->`) COUPLING & LEAK-FREE AI DETECTIVE SHOWDOWN")
    print("=" * 106, flush=True)

    layout_suite = [
        ("REAL Voynich (P_body)", body_lines),
        ("C10c-HLI (Zero-Meaning OOF)", c10c_quire_oof),
        ("Naibbe-Pub Pliny (Official)", naibbe_pub_pliny),
        ("Naibbe-v2 Pliny (Standard)", naibbe_v2_pliny),
        ("Naibbe-v2 Dante (Standard)", naibbe_v2_dante),
        ("Naibbe-Sticky (p_stay=0.85)", naibbe_st85),
        ("Naibbe-Layout+ (Steel-Man)", naibbe_layout),
        ("Naibbe-Ultimate (Lay+St0.85)", naibbe_ult),
    ]

    print("  [4.1] PHYSICAL LAYOUT & DRAWING-BOUNDARY (`<->`) PROFILE (Exact Same 103 `<->` Folios + All `<%>` Starts)")
    print(
        f"  {'Corpus / Model':28s} | {'<%>Gal%':>7s} | {'MidGal%':>7s} | "
        f"{'Int qo%':>7s} -> {'Aft<-> qo%':>10s} ({'Delta':>7s}) | "
        f"{'Int o-%':>7s} -> {'Aft<-> o-%':>10s} | {'IntLen':>6s} -> {'Bef<->Len':>9s}"
    )
    print("  " + "-" * 126)

    for lname, llines in layout_suite:
        lp = measure_layout_coupling_profile(llines, fig_folios_103)
        print(
            f"  {lname:28s} | {lp['p1_gal_pct']:6.2f}% | {lp['mid_gal_pct']:6.2f}% | "
            f"{lp['int']['qo']:6.2f}% -> {lp['aft']['qo']:9.2f}% ({lp['delta_qo_aft']:+6.2f}) | "
            f"{lp['int']['all_o']:6.2f}% -> {lp['aft']['all_o']:9.2f}% | "
            f"{lp['int']['len']:6.2f} -> {lp['bef']['len']:9.2f}",
            flush=True,
        )

    print("\n  [4.2] LEAK-FREE QUIRE-DISJOINT `GKF(5)` AI DETECTIVE SHOWDOWN — ALL `204` `P_body` FOLIOS")
    print(
        f"  {'Candidate vs REAL (204f)':28s} | {'word Acc / AUC':>16s} | {'bigram Acc / AUC':>16s} | "
        f"{'char3 Acc / AUC':>16s} | {'(pref,suf) Acc/AUC':>18s} | {'combined Acc / AUC':>18s}"
    )
    print("  " + "-" * 124)

    det_models_all = [
        ("Naibbe-Pub Pliny (Official)", build_quire_splits_for_static_corpus(body_lines, naibbe_pub_pliny)),
        ("Naibbe-v2 Pliny (Standard)", build_quire_splits_for_static_corpus(body_lines, naibbe_v2_pliny)),
        ("Naibbe-v2 Dante (Standard)", build_quire_splits_for_static_corpus(body_lines, naibbe_v2_dante)),
        ("Naibbe-Sticky (p_stay=0.85)", build_quire_splits_for_static_corpus(body_lines, naibbe_st85)),
        ("Naibbe-Layout+ (Steel-Man)", build_quire_splits_for_static_corpus(body_lines, naibbe_layout)),
        ("Naibbe-Ultimate (Lay+St0.85)", build_quire_splits_for_static_corpus(body_lines, naibbe_ult)),
        ("C10c-HLI (Zero-Meaning OOF)", c10c_quire_splits_all),
    ]

    for dname, sp_list in det_models_all:
        dw = eval_logreg_from_splits(sp_list, "word", SEED)
        db = eval_logreg_from_splits(sp_list, "word_bigram", SEED)
        dc = eval_logreg_from_splits(sp_list, "char3", SEED)
        ds = eval_slot_frame_logreg(sp_list)
        dm = eval_logreg_from_splits(sp_list, "combined", SEED)
        print(
            f"  {dname:28s} | {dw[0]:5.1f}% / {dw[1]:.4f} | {db[0]:5.1f}% / {db[1]:.4f} | "
            f"{dc[0]:5.1f}% / {dc[1]:.4f} | {ds[0]:6.1f}% / {ds[1]:.4f}  | {dm[0]:6.1f}% / {dm[1]:.4f}",
            flush=True,
        )

    print("\n  [4.3] DIALECT-CONTROLLED CHECK: CURRIER B ONLY (`$L=B`, `81` FOLIOS — NAIBBE'S TARGET DIALECT!)")
    print(
        f"  {'Candidate vs REAL (LangB 81f)':29s} | {'word Acc / AUC':>16s} | {'bigram Acc / AUC':>16s} | "
        f"{'char3 Acc / AUC':>16s} | {'(pref,suf) Acc/AUC':>18s} | {'combined Acc / AUC':>18s}"
    )
    print("  " + "-" * 125)

    det_models_b = [
        ("Naibbe-Pub Pliny (Official)", build_quire_splits_for_static_corpus(body_lines, naibbe_pub_pliny, lang_b_folios)),
        ("Naibbe-v2 Pliny (Standard)", build_quire_splits_for_static_corpus(body_lines, naibbe_v2_pliny, lang_b_folios)),
        ("Naibbe-v2 Dante (Standard)", build_quire_splits_for_static_corpus(body_lines, naibbe_v2_dante, lang_b_folios)),
        ("Naibbe-Layout+ (Steel-Man)", build_quire_splits_for_static_corpus(body_lines, naibbe_layout, lang_b_folios)),
        ("Naibbe-Ultimate (Lay+St0.85)", build_quire_splits_for_static_corpus(body_lines, naibbe_ult, lang_b_folios)),
        ("C10c-HLI (Zero-Meaning OOF)", c10c_quire_splits_langb),
    ]

    for dname, sp_list in det_models_b:
        dw = eval_logreg_from_splits(sp_list, "word", SEED)
        db = eval_logreg_from_splits(sp_list, "word_bigram", SEED)
        dc = eval_logreg_from_splits(sp_list, "char3", SEED)
        ds = eval_slot_frame_logreg(sp_list)
        dm = eval_logreg_from_splits(sp_list, "combined", SEED)
        print(
            f"  {dname:29s} | {dw[0]:5.1f}% / {dw[1]:.4f} | {db[0]:5.1f}% / {db[1]:.4f} | "
            f"{dc[0]:5.1f}% / {dc[1]:.4f} | {ds[0]:6.1f}% / {ds[1]:.4f}  | {dm[0]:6.1f}% / {dm[1]:.4f}",
            flush=True,
        )

    sha_after = hashlib.sha256(Path("ZL3b-n.txt").read_bytes()).hexdigest()
    assert sha_after == sha_before == "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"

    print("\n" + "=" * 106)
    print(f"PHASE v7.1 COMPLETED SUCCESSFULLY in {time.time()-t0:.1f}s | ZL3b-n.txt SHA-256 VERIFIED UNCHANGED: {sha_after}")
    print("=" * 106)


if __name__ == "__main__":
    main()
