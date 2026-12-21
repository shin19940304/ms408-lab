#!/usr/bin/env python3
"""
Phase v6.3 (Route B v2): Non-Semantic Procedural Generative Closure &
Full-Manuscript Verification (`ZL3b-n.txt`, strictly read-only, SEED = 42).

Strictly adheres to all AGENTS.md and Carbon Peer Review (v5.6 / v6.0 / v6.2)
constraints:
  - ZERO circular per-page vocabulary memorization (retracted Route B v1 avoided).
  - STRICT leak-free 5-fold Folio CV: every generator is fit ONLY on 4/5 TRAIN
    folios inside each split, generating synthetic text for held-out 1/5 TEST
    folios using ONLY structural layout templates (folio metadata, locus subtype,
    line word-counts, paragraph boundaries, and `<->` inline-figure break slots).
  - Type-count, Heaps beta, and Hapax% explicitly monitored and controlled.
  - Covers BOTH P_body (31,893 tokens) AND full manuscript non-key Voynich text:
    Pb_diagram_block (528) + Cc_circular_prose (2,047) + R_radial (328) +
    Clean Object Labels (1,034; Standard 999 + @Lc Jar 35) = 35,830 tokens.

Single reproducible script -> logs/run_v6_3_route_b.log (1-to-1 with report).
"""

from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import math
import os
import platform
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from analyze_core_mi_anatomy import clean_voynich_v4, get_core
from analyze_v4_7_audit_and_mechanism import evaluate_corpus_v47
from analyze_v5_6_leakfree_c8_and_audit import (
    _char3_list,
    build_c8_params,
    eval_logreg_from_splits,
    gen_c8_single_lang,
    group_lines_by_folio,
)
from benchmark_route_b_v2 import decompose_pcs
from voynich_parser_v6 import (
    CLEAN_OBJECT_LABEL_SUBTYPES,
    verify_backward_compatibility,
)

SEED = 42

C8_FIXED_HP = {
    "slot_drift_alpha": 1.0,
    "fol_slot_alpha": 0.85,
    "decay": 0.94,
    "p_lex_reuse": 0.015,
    "core_mix": 0.85,
    "p_new_core": 0.22,
    "temp": 0.92,
    "rep_brake": 0.55,
    "bigram_mix": 1.0,
}

FUNC10_WORDS = {
    "daiin", "chedy", "shedy", "ol", "or",
    "qokedy", "qokeedy", "chol", "ar", "al",
}

ALL_MANUSCRIPT_SUBTYPES = {
    "P_body",
    "Pb_diagram_block",
    "Cc_circular_prose",
    "R_radial",
} | CLEAN_OBJECT_LABEL_SUBTYPES


# =============================================================================
# 0. LAYOUT & STRUCTURAL EXTRACTION (ZERO WORD LEAKAGE)
# =============================================================================
def extract_after_fig_positions(ln: dict) -> set:
    """
    Return set of token indices j (0-based) in ln['words'] that appear
    immediately after an inline illustration break `<->`.
    """
    raw = ln.get("raw", "")
    if "<->" not in raw:
        return set()
    parts = raw.split("<->")
    segs = [clean_voynich_v4(p) for p in parts]
    tot = sum(len(s) for s in segs)
    if tot != len(ln["words"]):
        # Fallback alignment if a token was split across <->
        return set()
    aft_idx = set()
    cur = 0
    for seg_i, s in enumerate(segs):
        if seg_i > 0 and len(s) > 0:
            aft_idx.add(cur)
        cur += len(s)
    return aft_idx


def annotate_after_fig(loci: list) -> None:
    for ln in loci:
        ln["after_fig_idx"] = extract_after_fig_positions(ln)


def get_register_tag(ln: dict) -> str:
    st = ln["subtype"]
    if st == "P_body":
        return "P_body"
    if st == "Pb_diagram_block":
        return "Pb_block"
    if st == "Cc_circular_prose":
        return "Cc_circ"
    if st == "R_radial":
        return "R_radial"
    if st == "Lc_pharma_jar":
        return "Lbl_Jar"
    if st in CLEAN_OBJECT_LABEL_SUBTYPES:
        return "Lbl_Std"
    return "OTHER"


# =============================================================================
# 1. C9 PROCEDURAL GENERATIVE MODEL (STRICTLY TRAIN-ONLY, NON-CIRCULAR)
# =============================================================================
def _build_char3_lm(words_list: list):
    """
    Strictly TRAIN-only word-level char3 Markov language model for open-vocabulary
    novel word generation (matching word-length distribution & exact char3
    transition probabilities without memorizing test folios).
    """
    c3_counts = defaultdict(Counter)
    c2_counts = defaultdict(Counter)
    valid_c3 = set()
    len_counts = Counter()

    for w in words_list:
        if len(w) < 2:
            continue
        len_counts[len(w)] += 1
        s = f"^{w}$"
        for i in range(len(s) - 2):
            g = s[i:i + 3]
            valid_c3.add(g)
            c3_counts[(s[i], s[i + 1])][s[i + 2]] += 1
        for i in range(len(s) - 1):
            c2_counts[s[i]][s[i + 1]] += 1

    t3 = {}
    for k, cnt in c3_counts.items():
        ks = list(cnt.keys())
        vs = np.array([cnt[x] for x in ks], dtype=np.float64)
        vs /= vs.sum()
        t3[k] = (ks, vs)

    t2 = {}
    for k, cnt in c2_counts.items():
        ks = list(cnt.keys())
        vs = np.array([cnt[x] for x in ks], dtype=np.float64)
        vs /= vs.sum()
        t2[k] = (ks, vs)

    tot_l = sum(len_counts.values())
    len_probs = {k: v / max(1, tot_l) for k, v in len_counts.items()}
    return {
        "t3": t3,
        "t2": t2,
        "valid_c3": valid_c3,
        "len_probs": len_probs,
    }


def _sample_char3_novel_word(lm: dict, rng, min_len: int = 2, max_len: int = 12,
                             avoid_vocab: set | None = None,
                             pref_bias: str | None = None) -> str:
    """Sample a novel word from TRAIN char3 Markov model."""
    t3 = lm["t3"]
    t2 = lm["t2"]
    for _ in range(30):
        if pref_bias and len(pref_bias) >= 1:
            chars = list(pref_bias)
            if len(chars) == 1:
                p2, p1 = "^", chars[0]
            else:
                p2, p1 = chars[-2], chars[-1]
        else:
            chars = []
            # First char after '^'
            dist0 = t2.get("^")
            if not dist0:
                return "daiin"
            ks0, ps0 = dist0
            ch0 = ks0[int(rng.choice(len(ks0), p=ps0))]
            if ch0 == "$":
                continue
            chars.append(ch0)
            p2, p1 = "^", ch0

        for _step in range(max_len + 2):
            dist = t3.get((p2, p1)) or t2.get(p1)
            if not dist:
                break
            ks, ps = dist
            ch = ks[int(rng.choice(len(ks), p=ps))]
            if ch == "$":
                break
            chars.append(ch)
            p2, p1 = p1, ch
            if len(chars) > max_len:
                break

        w = "".join(chars)
        if min_len <= len(w) <= max_len:
            if avoid_vocab is None or w not in avoid_vocab:
                return w
    # Fallback without avoid_vocab
    return w if (min_len <= len(w) <= max_len) else "otaiin"


def _apply_local_ortho_variant(w: str, valid_c3: set, rng) -> str | None:
    """
    v6.1 empirically validated local orthographic variation operators:
      - i <-> ii (3.48x over C8-H, q=0.0044)
      - e <-> ee (1.67x over C8-H, local enrichment 1.85x)
      - final s <-> y (3.25x over C8-H, q=8.3e-7)
      - final +/-y (1.98x over C8-H)
      - initial +/-o (2.15x over C8-H)
    Strictly verified against TRAIN valid_c3 so no illegal trigrams are emitted.
    """
    if len(w) < 3:
        return None
    cands = []
    # 1. i <-> ii
    if "ii" in w:
        cands.append(w.replace("ii", "i", 1))
    elif "i" in w:
        cands.append(w.replace("i", "ii", 1))
    # 2. e <-> ee
    if "ee" in w:
        cands.append(w.replace("ee", "e", 1))
    elif "e" in w:
        cands.append(w.replace("e", "ee", 1))
    # 3. final s <-> y
    if w.endswith("y"):
        cands.append(w[:-1] + "s")
        if len(w) >= 4:
            cands.append(w[:-1])
    elif w.endswith("s"):
        cands.append(w[:-1] + "y")
    else:
        cands.append(w + "y")
        cands.append(w + "s")
    # 4. initial +/-o
    if w.startswith("o") and len(w) >= 4:
        cands.append(w[1:])
    elif not w.startswith(("o", "q")):
        cands.append("o" + w)

    valid_cands = []
    for c in cands:
        if c == w or len(c) < 2:
            continue
        s = f"^{c}$"
        if all(s[i:i + 3] in valid_c3 for i in range(len(s) - 2)):
            valid_cands.append(c)
    if not valid_cands:
        return None
    return valid_cands[int(rng.integers(0, len(valid_cands)))]


def build_c9_body_params(train_lines: list, use_visual_init: bool = True) -> dict:
    """
    Strictly TRAIN-only parameter builder for C9 procedural body generator.
    Zero access to test folios.
    """
    n_tot = len(train_lines)
    is_para_last = [False] * n_tot
    for i in range(n_tot):
        if i == n_tot - 1 or train_lines[i + 1]["para_id"] != train_lines[i]["para_id"]:
            is_para_last[i] = True

    # Slot-conditioned word frequency tables:
    #   slots: p1_start, p2_start, after_fig, mid_y, mid_ny, reg_end_y, reg_end_ny, pend_last
    slot_words = defaultdict(Counter)
    all_words = []
    word_counts = Counter()
    core_counts = Counter()
    pref_counts = Counter()
    suf_counts = Counter()
    core_bigrams = defaultdict(Counter)
    core_prev_tot = Counter()

    # Position-aware lexical bigrams (including X aiin rules!)
    pos_bigrams = defaultdict(lambda: defaultdict(Counter))
    pos_prev_tot = defaultdict(Counter)

    # Track internal OOV rate on TRAIN (leave-one-folio-style estimate using hapax rate)
    # Specifically, fraction of tokens that are corpus-unique in TRAIN scales naturally
    # to out-of-fold novel word rate without peeking at TEST.
    fol_word_sets = defaultdict(set)

    for idx_l, ln in enumerate(train_lines):
        ws = ln["words"]
        if not ws:
            continue
        fol = ln["folio"]
        aft_set = ln.get("after_fig_idx", set()) if use_visual_init else set()
        last_line = is_para_last[idx_l]
        is_p1 = ln.get("is_para_start", False)

        prev_c = None
        for j, w in enumerate(ws):
            all_words.append(w)
            word_counts[w] += 1
            fol_word_sets[fol].add(w)
            p, c, s = decompose_pcs(w) if len(w) >= 2 else ("", w, "")
            if p:
                pref_counts[p] += 1
            if c:
                core_counts[c] += 1
            if s:
                suf_counts[s] += 1

            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_set:
                slot = "after_fig"
            elif j == len(ws) - 1:
                if last_line:
                    slot = "pend_last"
                else:
                    slot = "reg_end_y" if ws[j - 1].endswith("y") else "reg_end_ny"
            else:
                slot = "mid_y" if ws[j - 1].endswith("y") else "mid_ny"

            slot_words[slot][w] += 1

            if j > 0:
                if prev_c and c:
                    core_bigrams[prev_c][c] += 1
                    core_prev_tot[prev_c] += 1
                bpos = "after_start" if j == 1 else ("end" if j == len(ws) - 1 else "mid")
                pos_bigrams[bpos][ws[j - 1]][w] += 1
                pos_prev_tot[bpos][ws[j - 1]] += 1
            prev_c = c

    # Estimate natural OOV token rate strictly within TRAIN via folio-level leave-one-out
    # (fraction of tokens on folio f whose surface word appears ONLY on folio f in TRAIN)
    word_df = Counter()
    for f, wset in fol_word_sets.items():
        for w in wset:
            word_df[w] += 1
    single_fol_toks = sum(cnt for w, cnt in word_counts.items() if word_df[w] == 1)
    est_oov_rate = single_fol_toks / max(1, len(all_words))

    # Build fast array representations for each slot with PCS metadata
    slot_tables = {}
    for slot, cnt in slot_words.items():
        ws_list = list(cnt.keys())
        wts = np.array([cnt[w] for w in ws_list], dtype=np.float64)
        wts /= wts.sum()
        pcs_list = [decompose_pcs(w) if len(w) >= 2 else ("", w, "") for w in ws_list]
        p_idx = defaultdict(list)
        c_idx = defaultdict(list)
        s_idx = defaultdict(list)
        for i, (p, c, s) in enumerate(pcs_list):
            if p:
                p_idx[p].append(i)
            if c:
                c_idx[c].append(i)
            if s:
                s_idx[s].append(i)
        slot_tables[slot] = {
            "words": ws_list,
            "probs": wts,
            "pcs": pcs_list,
            "p_idx": {k: np.array(v, dtype=np.int32) for k, v in p_idx.items()},
            "c_idx": {k: np.array(v, dtype=np.int32) for k, v in c_idx.items()},
            "s_idx": {k: np.array(v, dtype=np.int32) for k, v in s_idx.items()},
        }

    # Core transition lift ratios (for CoreMI)
    tot_cores = sum(core_counts.values())
    core_marg = {c: v / max(1, tot_cores) for c, v in core_counts.items()}
    core_trans_ratio = {}
    for cp, nxt_cnt in core_bigrams.items():
        tot_cp = core_prev_tot[cp]
        if tot_cp < 10:
            continue
        rmap = {}
        for cn, v in nxt_cnt.items():
            if v >= 2:
                r = (v / tot_cp) / max(1e-9, core_marg.get(cn, 1e-6))
                rmap[cn] = min(3.5, max(0.35, r))
        if rmap:
            core_trans_ratio[cp] = rmap

    # Position-aware empirical lexical bigrams (captures X aiin position rules,
    # e.g., `s aiin` forbidden at line-initial / allowed mid-line, `or aiin`,
    # high-PMI reduplications `chol chol`, etc.)
    lex_bigrams = {}
    tot_all = max(1, len(all_words))
    for bpos, by_a in pos_bigrams.items():
        bp_map = {}
        for a, nxt in by_a.items():
            ua = pos_prev_tot[bpos][a]
            if ua < 6:
                continue
            elig = []
            for b, cnt in nxt.items():
                pa = word_counts[a] / tot_all
                pb = word_counts[b] / tot_all
                pab = cnt / max(1, sum(pos_prev_tot[bpos].values()))
                pmi = math.log2(pab / max(1e-12, pa * pb))
                if a != b:
                    if cnt >= 2 and pmi > 0.8:
                        elig.append((b, cnt))
                else:
                    if cnt >= 3 and pmi > 1.2:
                        elig.append((b, cnt))
            if elig:
                tot_e = sum(c for _, c in elig)
                p_trig = min(0.45, tot_e / max(1, ua))
                ks = [b for b, _ in elig]
                ps = np.array([c / tot_e for _, c in elig], dtype=np.float64)
                bp_map[a] = (p_trig, ks, ps)
        lex_bigrams[bpos] = bp_map

    # Build char3 LM per major slot (general + p1_start + after_fig)
    lm_general = _build_char3_lm(all_words)
    lm_p1 = _build_char3_lm([w for w, c in slot_words["p1_start"].items() for _ in range(c)])
    lm_aft = _build_char3_lm([w for w, c in slot_words["after_fig"].items() for _ in range(c)]) \
        if len(slot_words["after_fig"]) >= 20 else lm_general

    top_cores = [c for c, _ in core_counts.most_common(45)]
    top_prefs = [p for p, _ in pref_counts.most_common(22)]
    top_sufs = [s for s, _ in suf_counts.most_common(22)]

    return {
        "slot_tables": slot_tables,
        "core_trans_ratio": core_trans_ratio,
        "lex_bigrams": lex_bigrams,
        "lm_general": lm_general,
        "lm_p1": lm_p1,
        "lm_aft": lm_aft,
        "train_vocab": set(word_counts.keys()),
        "est_oov_rate": est_oov_rate,
        "top_cores": top_cores,
        "top_prefs": top_prefs,
        "top_sufs": top_sufs,
    }


def gen_c9_body_folio(sg: dict, folio_lines: list, seed: int,
                      use_visual_init: bool = True,
                      use_local_var: bool = True,
                      use_pos_bigrams: bool = True,
                      hp: dict | None = None) -> list:
    """
    Generate synthetic body lines for a single folio using strictly TRAIN-only sg.
    """
    if hp is None:
        hp = {
            "fol_slot_alpha": 0.45,
            "loc_slot_alpha": 0.55,
            "decay": 0.92,
            "core_mix": 0.70,
            "novel_scale": 0.58,   # scales TRAIN folio-unique OOV rate to match OOF Types/Hapax%
            "p_local_var": 0.032,  # local ii/ee/s<->y/final-y orthographic variation rate
            "p_fol_reuse": 0.002,  # tiny folio-level reuse (prevents TF2_Z overshoot & preserves Hapax%)
            "rep_brake": 0.35,
            "bigram_mix": 1.0,
        }

    rng = np.random.default_rng(seed)
    slot_tables = sg["slot_tables"]
    core_trans_ratio = sg["core_trans_ratio"]
    lex_bigrams = sg["lex_bigrams"]
    lm_gen = sg["lm_general"]
    lm_p1 = sg["lm_p1"]
    lm_aft = sg["lm_aft"]
    valid_c3 = lm_gen["valid_c3"]
    train_vocab = sg["train_vocab"]

    p_novel = min(0.24, max(0.05, sg["est_oov_rate"] * hp["novel_scale"]))
    p_local_var = hp["p_local_var"] if use_local_var else 0.0
    fol_a = hp["fol_slot_alpha"]
    loc_a = hp["loc_slot_alpha"]
    decay = hp["decay"]
    core_mix = hp["core_mix"]
    p_fol_reuse = hp["p_fol_reuse"]
    rep_brake = hp["rep_brake"]
    bigram_mix = hp["bigram_mix"] if use_pos_bigrams else 0.0

    # Folio-level slot preference (non-circular random draw from TRAIN top slots)
    tc = sg["top_cores"]
    fav_c = set(rng.choice(tc, size=min(10, len(tc)), replace=False).tolist()) if tc else set()

    # Precompute folio-boosted base probabilities once per folio for speed
    fol_base_probs = {}
    for sname, tbl in slot_tables.items():
        bp = tbl["probs"].copy()
        if fol_a > 0.0:
            c_idx = tbl["c_idx"]
            for c in fav_c:
                arr = c_idx.get(c)
                if arr is not None:
                    bp[arr] *= (1.0 + fol_a)
        fol_base_probs[sname] = bp

    loc_c = {}
    folio_seen_words = []  # attested words emitted so far on this folio

    n_l = len(folio_lines)
    is_para_last = [False] * n_l
    for i in range(n_l):
        if i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"]:
            is_para_last[i] = True

    def sample_from_slot(slot_name: str, prev_c: str | None) -> tuple[str, tuple]:
        sname = slot_name if slot_name in slot_tables else ("mid_ny" if "mid_ny" in slot_tables else next(iter(slot_tables)))
        tbl = slot_tables[sname]
        probs = fol_base_probs[sname].copy()
        c_idx = tbl["c_idx"]

        if loc_a > 0.0 and loc_c:
            for c, lv in loc_c.items():
                arr = c_idx.get(c)
                if arr is not None:
                    probs[arr] *= (1.0 + loc_a * lv)

        # Apply core transition lift
        if core_mix > 0.0 and prev_c:
            rmap = core_trans_ratio.get(prev_c)
            if rmap:
                for cn, r in rmap.items():
                    arr = c_idx.get(cn)
                    if arr is not None:
                        probs[arr] *= ((1.0 - core_mix) + core_mix * r)

        csum = np.cumsum(probs)
        tot = float(csum[-1])
        if tot <= 0.0:
            csum = np.cumsum(tbl["probs"])
            tot = float(csum[-1])
        idx = int(np.searchsorted(csum, rng.random() * tot))
        if idx >= len(tbl["words"]):
            idx = len(tbl["words"]) - 1
        return tbl["words"][idx], tbl["pcs"][idx]

    def update_loc(p_cur, c_cur, s_cur, w_cur):
        nonlocal loc_c
        loc_c = {k: v * decay for k, v in loc_c.items() if v * decay > 0.03}
        if c_cur:
            loc_c[c_cur] = min(2.0, loc_c.get(c_cur, 0.0) + 1.0)
        if len(w_cur) >= 3 and w_cur in train_vocab:
            folio_seen_words.append(w_cur)

    out = []
    cur_para = None
    for idx_l, ln in enumerate(folio_lines):
        pid = ln["para_id"]
        L = len(ln["words"])
        aft_set = ln.get("after_fig_idx", set()) if use_visual_init else set()
        last_line = is_para_last[idx_l]
        is_p1 = ln.get("is_para_start", False)

        if pid != cur_para:
            cur_para = pid
            loc_c = {k: v * 0.35 for k, v in loc_c.items() if v > 0.05}

        ws = []
        c_prev = None
        for j in range(L):
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_set:
                slot = "after_fig"
            elif j == L - 1:
                if last_line:
                    slot = "pend_last"
                else:
                    slot = "reg_end_y" if ws[-1].endswith("y") else "reg_end_ny"
            else:
                slot = "mid_y" if ws[-1].endswith("y") else "mid_ny"

            # 1. Position-aware lexical bigram (disabled at j==0 or after_fig)
            if bigram_mix > 0.0 and j > 0 and j not in aft_set:
                bpos = "after_start" if j == 1 else ("end" if j == L - 1 else "mid")
                prev_w = ws[-1]
                bm = lex_bigrams.get(bpos, {})
                if prev_w in bm:
                    p_trig, bks, bps = bm[prev_w]
                    if rng.random() < bigram_mix * p_trig:
                        w = bks[int(rng.choice(len(bks), p=bps))]
                        ws.append(w)
                        pc = decompose_pcs(w) if len(w) >= 2 else ("", w, "")
                        update_loc(pc[0], pc[1], pc[2], w)
                        c_prev = pc[1]
                        continue

            def _draw_one():
                r = rng.random()
                # 2a. Local orthographic variant (ii<->i, ee<->e, s<->y, +/-y, +/-o)
                if p_local_var > 0.0 and folio_seen_words and j > 0 and j not in aft_set and r < p_local_var:
                    # Pick from recent or folio words
                    base_w = folio_seen_words[int(rng.integers(0, len(folio_seen_words)))]
                    cand = _apply_local_ortho_variant(base_w, valid_c3, rng)
                    if cand is not None:
                        return cand, (decompose_pcs(cand) if len(cand) >= 2 else ("", cand, ""))

                # 2b. Open-vocabulary novel word via TRAIN char3 Markov LM
                if r < p_local_var + p_novel:
                    use_lm = lm_p1 if slot == "p1_start" else (lm_aft if slot == "after_fig" else lm_gen)
                    nw = _sample_char3_novel_word(use_lm, rng, min_len=3, max_len=11, avoid_vocab=train_vocab)
                    return nw, (decompose_pcs(nw) if len(nw) >= 2 else ("", nw, ""))

                # 2c. Folio-level lexical reuse (attested words already used on this folio)
                if p_fol_reuse > 0.0 and len(folio_seen_words) >= 5 and slot in ("mid_y", "mid_ny") \
                        and r < p_local_var + p_novel + p_fol_reuse:
                    rw = folio_seen_words[int(rng.integers(0, len(folio_seen_words)))]
                    return rw, (decompose_pcs(rw) if len(rw) >= 2 else ("", rw, ""))

                # 2d. Slot-conditioned TRAIN lexical table with folio & local slot drift
                return sample_from_slot(slot, c_prev if j > 0 and j not in aft_set else None)

            w, pc = _draw_one()
            if j > 0 and w == ws[-1] and rng.random() > rep_brake:
                w, pc = _draw_one()

            ws.append(w)
            update_loc(pc[0], pc[1], pc[2], w)
            c_prev = pc[1]

        out.append({
            "folio": ln["folio"],
            "para_id": pid,
            "lang": ln["lang"],
            "hand": ln["hand"],
            "illus": ln["illus"],
            "quire": ln["quire"],
            "category": ln["category"],
            "subtype": ln["subtype"],
            "is_para_start": is_p1,
            "is_para_end": ln.get("is_para_end", False),
            "pos_flag": ln.get("pos_flag", ""),
            "after_fig_idx": ln.get("after_fig_idx", set()),
            "words": ws,
            "cores": [get_core(x) for x in ws],
        })
    return out


def _cond_key(ln: dict, cond_mode: str):
    if cond_mode == "HL":
        return (ln["hand"], ln["lang"])
    if cond_mode == "HLI":
        return (ln["hand"], ln["lang"], ln["illus"])
    if cond_mode == "HLQ":
        return (ln["hand"], ln["lang"], ln["quire"])
    raise ValueError(cond_mode)


def build_and_gen_conditioned(tr_lines: list, te_template_lines: list,
                              model_kind: str, cond_mode: str,
                              seed: int, min_lines: int = 40):
    """
    Strictly TRAIN-only hierarchical conditioned generator for C8 or C9 variants.
    Backoff hierarchy:
      HLI / HLQ -> HL -> L -> ALL
      HL -> L -> ALL
    """
    is_c8 = (model_kind == "C8")
    use_vis = (model_kind in ("C9b", "C9c", "C9d"))
    use_var = (model_kind in ("C9a", "C9b", "C9c", "C9d"))
    use_pbi = (model_kind in ("C9a", "C9b", "C9c", "C9d"))

    def _fit(lns):
        if is_c8:
            return build_c8_params(lns)
        return build_c9_body_params(lns, use_visual_init=use_vis)

    sg_all = _fit(tr_lines)
    by_l = defaultdict(list)
    by_hl = defaultdict(list)
    by_pri = defaultdict(list)
    for ln in tr_lines:
        if ln["lang"]:
            by_l[ln["lang"]].append(ln)
        by_hl[(ln["hand"], ln["lang"])].append(ln)
        by_pri[_cond_key(ln, cond_mode)].append(ln)

    sg_l = {k: _fit(v) for k, v in by_l.items() if len(v) >= min_lines}
    sg_hl = {k: _fit(v) for k, v in by_hl.items() if len(v) >= min_lines}
    sg_pri = sg_hl if cond_mode == "HL" else {
        k: _fit(v) for k, v in by_pri.items() if len(v) >= min_lines
    }

    fol_order = []
    by_fol = defaultdict(list)
    for ln in te_template_lines:
        f = ln["folio"]
        if f not in by_fol:
            fol_order.append(f)
        by_fol[f].append(ln)

    out = []
    for idx, f in enumerate(fol_order):
        fls = by_fol[f]
        ln0 = fls[0]
        pk = _cond_key(ln0, cond_mode)
        hlk = (ln0["hand"], ln0["lang"])
        if pk in sg_pri:
            sg_use = sg_pri[pk]
        elif hlk in sg_hl:
            sg_use = sg_hl[hlk]
        elif ln0["lang"] in sg_l:
            sg_use = sg_l[ln0["lang"]]
        else:
            sg_use = sg_all

        if is_c8:
            gen_fls = gen_c8_single_lang(sg_use, fls, seed=seed * 1009 + idx, hp=C8_FIXED_HP)
            for gln, orig in zip(gen_fls, fls):
                gln["hand"] = orig["hand"]
                gln["illus"] = orig["illus"]
                gln["quire"] = orig["quire"]
                gln["category"] = orig["category"]
                gln["subtype"] = orig["subtype"]
                gln["is_para_start"] = orig["is_para_start"]
                gln["after_fig_idx"] = orig.get("after_fig_idx", set())
        else:
            gen_fls = gen_c9_body_folio(
                sg_use, fls, seed=seed * 1009 + idx,
                use_visual_init=use_vis,
                use_local_var=use_var,
                use_pos_bigrams=use_pbi,
            )
        out.extend(gen_fls)

    return out, len(sg_pri)


# =============================================================================
# 2. FULL-MANUSCRIPT UNIFIED VISUAL-INITIATION REGISTER MODEL (C9-UNIFIED)
# =============================================================================
def build_register_params(train_loci: list) -> dict:
    """
    Build strictly TRAIN-only non-body register models:
      - Pb_block (diagram blocks)
      - Cc_circ  (circular prose)
      - R_radial (radial text)
      - Lbl_Std  (standard object labels: @Lf, @Lz, @Ln, @Lt, @Lsa, @Lp, @L0)
      - Lbl_Jar  (@Lc apothecary jar labels: long high-OOV register)
    Hierarchical backoff: (subtype, hand) -> (subtype,) -> (reg_tag, hand) -> (reg_tag,).
    """
    groups = defaultdict(list)
    for ln in train_loci:
        reg = get_register_tag(ln)
        if reg in ("P_body", "OTHER"):
            continue
        st = ln["subtype"]
        h = ln["hand"]
        groups[("st_h", st, h)].append(ln)
        groups[("st", st)].append(ln)
        groups[("reg_h", reg, h)].append(ln)
        groups[("reg", reg)].append(ln)

    # Also compute TRAIN P_body vocab to calibrate register Body-OOV rates strictly on TRAIN
    tr_body_vocab = {w for ln in train_loci if ln["subtype"] == "P_body" for w in ln["words"]}

    models = {}
    for gkey, lns in groups.items():
        ws_all = [w for ln in lns for w in ln["words"]]
        if len(ws_all) < 15:
            continue
        wc = Counter(ws_all)
        ks = list(wc.keys())
        ps = np.array([wc[w] for w in ks], dtype=np.float64)
        ps /= ps.sum()
        lm = _build_char3_lm(ws_all)

        # Estimate folio-unique rate strictly inside TRAIN
        f_sets = defaultdict(set)
        for ln in lns:
            for w in ln["words"]:
                f_sets[ln["folio"]].add(w)
        df = Counter()
        for s in f_sets.values():
            for w in s:
                df[w] += 1
        # Fraction of tokens unique to a single folio in TRAIN
        if len(f_sets) >= 2:
            oov_fol = sum(wc[w] for w in wc if df[w] == 1) / max(1, len(ws_all))
        else:
            oov_fol = 0.50

        body_oov = sum(1 for w in ws_all if w not in tr_body_vocab) / max(1, len(ws_all))
        # Length bounds from TRAIN
        lens = [len(w) for w in ws_all]
        min_l = max(2, int(np.percentile(lens, 5)))
        max_l = min(13, int(np.percentile(lens, 98)) + 1)

        # Simple within-line bigram for multi-word circular/radial/Pb lines
        bi = defaultdict(Counter)
        for ln in lns:
            for a, b in zip(ln["words"], ln["words"][1:]):
                bi[a][b] += 1
        bi_map = {}
        for a, nxt in bi.items():
            tot_a = sum(nxt.values())
            if tot_a >= 4:
                bks = list(nxt.keys())
                bps = np.array([nxt[b] for b in bks], dtype=np.float64)
                bps /= bps.sum()
                bi_map[a] = (min(0.25, tot_a / max(1, wc[a])), bks, bps)

        models[gkey] = {
            "words": ks,
            "probs": ps,
            "lm": lm,
            "oov_fol": oov_fol,
            "body_oov": body_oov,
            "min_l": min_l,
            "max_l": max_l,
            "bi_map": bi_map,
            "vocab": set(ks),
        }

    return {"models": models, "tr_body_vocab": tr_body_vocab}


def gen_nonbody_line(reg_bundle: dict, ln: dict, rng, body_vocab_avoid: set) -> list:
    models = reg_bundle["models"]
    st = ln["subtype"]
    h = ln["hand"]
    reg = get_register_tag(ln)

    m = (
        models.get(("st_h", st, h))
        or models.get(("st", st))
        or models.get(("reg_h", reg, h))
        or models.get(("reg", reg))
    )
    if m is None:
        return ["otaiin"] * len(ln["words"])

    L = len(ln["words"])
    # For jar labels (@Lc) and standard labels, novel generation reproduces the
    # high Body-OOV & folio-unique rate without memorizing test labels.
    if reg == "Lbl_Jar":
        p_nov = min(0.95, max(0.75, m["body_oov"]))
        avoid_set = body_vocab_avoid
    elif reg == "Lbl_Std":
        p_nov = min(0.65, max(0.25, 0.78 * m["oov_fol"]))
        avoid_set = None
    elif reg in ("Cc_circ", "R_radial"):
        p_nov = min(0.45, max(0.15, 0.65 * m["oov_fol"]))
        avoid_set = None
    else:  # Pb_block
        p_nov = min(0.35, max(0.12, 0.60 * m["oov_fol"]))
        avoid_set = None

    ws = []
    for j in range(L):
        if j > 0 and ws[-1] in m["bi_map"] and rng.random() < m["bi_map"][ws[-1]][0]:
            _, bks, bps = m["bi_map"][ws[-1]]
            ws.append(bks[int(rng.choice(len(bks), p=bps))])
            continue
        if rng.random() < p_nov:
            w = _sample_char3_novel_word(
                m["lm"], rng, min_len=m["min_l"], max_len=m["max_l"],
                avoid_vocab=avoid_set,
            )
            ws.append(w)
        else:
            ws.append(m["words"][int(rng.choice(len(m["words"]), p=m["probs"]))])
    return ws


# =============================================================================
# 3. DIAGNOSTICS & METRICS (v5.6 / v6.0 / v6.1 / v6.2 UNIFIED SUITE)
# =============================================================================
def _lev1(a: str, b: str) -> bool:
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
    i = j = diff = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diff += 1
            if diff > 1:
                return False
            j += 1
    return True


def compute_same_folio_lev1_hapax_rate(lines: list) -> float:
    """v6.1 metric: % of corpus-wide hapax (TF==1) having a TF>=2 Lev==1 neighbor on same folio."""
    wc = Counter(w for ln in lines for w in ln["words"])
    by_fol = defaultdict(set)
    for ln in lines:
        for w in ln["words"]:
            by_fol[ln["folio"]].add(w)

    hapax_tot = 0
    hapax_hit = 0
    for f, wset in by_fol.items():
        freq_words = [w for w in wset if wc[w] >= 2]
        by_len = defaultdict(list)
        for fw in freq_words:
            by_len[len(fw)].append(fw)
        for w in wset:
            if wc[w] != 1:
                continue
            hapax_tot += 1
            lw = len(w)
            found = False
            for cand_len in (lw - 1, lw, lw + 1):
                for fw in by_len.get(cand_len, ()):
                    if _lev1(w, fw):
                        found = True
                        break
                if found:
                    break
            if found:
                hapax_hit += 1
    return 100.0 * hapax_hit / max(1, hapax_tot)


def compute_x_aiin_stats(lines: list) -> dict:
    """v6.1 metric: split rates for {ar, or, s, r} aiin and line-initial share of saiin vs s aiin."""
    res = {}
    for pref in ("ar", "or", "s", "r"):
        sp = jn = sp_init = jn_init = 0
        joined_w = pref + "aiin"
        for ln in lines:
            ws = ln["words"]
            for i, w in enumerate(ws):
                if w == joined_w:
                    jn += 1
                    if i == 0:
                        jn_init += 1
                elif w == pref and i + 1 < len(ws) and ws[i + 1] == "aiin":
                    sp += 1
                    if i == 0:
                        sp_init += 1
        res[pref] = {
            "split": sp,
            "joined": jn,
            "split_pct": 100.0 * sp / max(1, sp + jn),
            "sp_init_pct": 100.0 * sp_init / max(1, sp),
            "jn_init_pct": 100.0 * jn_init / max(1, jn),
        }
    return res


def compute_after_fig_profile(lines: list) -> dict:
    aft_toks = []
    for ln in lines:
        for idx in ln.get("after_fig_idx", set()):
            if idx < len(ln["words"]):
                aft_toks.append(ln["words"][idx])
    n = max(1, len(aft_toks))
    return {
        "n": len(aft_toks),
        "qo_pct": 100.0 * sum(1 for w in aft_toks if w.startswith("qo")) / n,
        "all_o_pct": 100.0 * sum(1 for w in aft_toks if w.startswith("o")) / n,
        "func10_pct": 100.0 * sum(1 for w in aft_toks if w in FUNC10_WORDS) / n,
    }


def compute_morph_profile(tokens: list, body_vocab: set | None = None) -> dict:
    n = max(1, len(tokens))
    return {
        "n": len(tokens),
        "types": len(set(tokens)),
        "qo_pct": 100.0 * sum(1 for w in tokens if w.startswith("qo")) / n,
        "all_o_pct": 100.0 * sum(1 for w in tokens if w.startswith("o")) / n,
        "y_pct": 100.0 * sum(1 for w in tokens if w.startswith("y")) / n,
        "dy_pct": 100.0 * sum(1 for w in tokens if w.endswith("dy")) / n,
        "aiin_pct": 100.0 * sum(1 for w in tokens if w.endswith("aiin")) / n,
        "func10_pct": 100.0 * sum(1 for w in tokens if w in FUNC10_WORDS) / n,
        "mean_len": float(np.mean([len(w) for w in tokens])) if tokens else 0.0,
        "body_oov_pct": (100.0 * sum(1 for w in tokens if w not in body_vocab) / n) if body_vocab is not None else 0.0,
    }


def compute_unattested_char3(real_lines: list, test_lines: list) -> tuple[float, float]:
    """2-fold / OOF unattested char3 % (token-level & type-level)."""
    real_c3 = set()
    for ln in real_lines:
        for w in ln["words"]:
            for g in _char3_list(f"^{w}$"):
                real_c3.add(g)
    tok_tot = tok_bad = 0
    bad_types = set()
    all_types = set()
    for ln in test_lines:
        for w in ln["words"]:
            tok_tot += 1
            all_types.add(w)
            if any(g not in real_c3 for g in _char3_list(f"^{w}$")):
                tok_bad += 1
                bad_types.add(w)
    return 100.0 * tok_bad / max(1, tok_tot), 100.0 * len(bad_types) / max(1, len(all_types))


def compute_extra_metrics(lines: list) -> dict:
    ws = [w for ln in lines for w in ln["words"]]
    wc = Counter(ws)
    n_tok = len(ws)
    n_typ = len(wc)
    hapax_pct = 100.0 * sum(1 for v in wc.values() if v == 1) / max(1, n_typ)
    d1_rep = 0
    d1_tot = 0
    for ln in lines:
        lws = ln["words"]
        for a, b in zip(lws, lws[1:]):
            d1_tot += 1
            if a == b:
                d1_rep += 1
    mean_len = float(np.mean([len(w) for w in ws])) if ws else 0.0
    return {
        "n_tok": n_tok,
        "n_types": n_typ,
        "hapax_pct": hapax_pct,
        "d1_rep_pct": 100.0 * d1_rep / max(1, d1_tot),
        "mean_len": mean_len,
    }


# =============================================================================
# 4. LEAK-FREE 5-FOLD FOLIO CV EVALUATOR (PART 1)
# =============================================================================
def eval_model_leakfree_5fold(body_lines: list, model_kind: str, cond_mode: str,
                              n_splits: int = 5, seed: int = 42):
    r_map = group_lines_by_folio(body_lines)
    fols = sorted(r_map.keys())
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    split_pairs = []
    syn_oof_lines = []
    strata_cnts = []
    unatt_tok_list = []
    unatt_typ_list = []

    for sp_idx, (tr_idx, te_idx) in enumerate(kf.split(fols)):
        tr_set = {fols[i] for i in tr_idx}
        te_set = {fols[i] for i in te_idx}
        tr_lines = [ln for ln in body_lines if ln["folio"] in tr_set]
        te_lines = [ln for ln in body_lines if ln["folio"] in te_set]

        syn_tr, n_st = build_and_gen_conditioned(tr_lines, tr_lines, model_kind, cond_mode, seed=seed + sp_idx * 19)
        syn_te, _ = build_and_gen_conditioned(tr_lines, te_lines, model_kind, cond_mode, seed=seed + 600 + sp_idx * 19)
        strata_cnts.append(n_st)
        syn_oof_lines.extend(syn_te)

        utok, utyp = compute_unattested_char3(tr_lines, syn_te)
        unatt_tok_list.append(utok)
        unatt_typ_list.append(utyp)

        s_tr_map = group_lines_by_folio(syn_tr)
        s_te_map = group_lines_by_folio(syn_te)

        tr_items = []
        for i in tr_idx:
            f = fols[i]
            tr_items.extend([(r_map[f], 1), (s_tr_map[f], 0)])
        te_items = []
        for i in te_idx:
            f = fols[i]
            te_items.extend([(r_map[f], 1), (s_te_map[f], 0)])
        split_pairs.append((tr_items, te_items))

    disc = {}
    for mode in ("word", "word_bigram", "char3", "combined"):
        disc[mode] = eval_logreg_from_splits(split_pairs, mode=mode, seed=seed)

    # Restore manuscript order on syn_oof_lines
    order_map = {f: i for i, f in enumerate(dict.fromkeys(ln["folio"] for ln in body_lines))}
    syn_oof = sorted(syn_oof_lines, key=lambda ln: order_map[ln["folio"]])

    struct = evaluate_corpus_v47(syn_oof, n_shuf=20, seed=seed, has_eva=True)
    extra = compute_extra_metrics(syn_oof)
    struct.update(extra)
    struct["mean_strata"] = float(np.mean(strata_cnts))
    struct["lev1_hapax_pct"] = compute_same_folio_lev1_hapax_rate(syn_oof)
    struct["x_aiin"] = compute_x_aiin_stats(syn_oof)
    struct["after_fig"] = compute_after_fig_profile(syn_oof)
    struct["unatt_c3_tok"] = float(np.mean(unatt_tok_list))
    struct["unatt_c3_typ"] = float(np.mean(unatt_typ_list))
    return disc, struct, syn_oof


# =============================================================================
# 5. FULL-MANUSCRIPT 5-FOLD LEAK-FREE EVALUATION + v6.2 GATE REPLAY (PART 3)
# =============================================================================
def eval_full_manuscript_unified(all_loci: list, cond_mode: str = "HLI",
                                 n_splits: int = 5, seed: int = 42):
    ms_loci = [ln for ln in all_loci if ln["subtype"] in ALL_MANUSCRIPT_SUBTYPES]
    r_map_all = group_lines_by_folio(ms_loci)
    fols = sorted(r_map_all.keys())
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    syn_oof_all = []
    split_pairs_by_domain = defaultdict(list)

    for sp_idx, (tr_idx, te_idx) in enumerate(kf.split(fols)):
        tr_set = {fols[i] for i in tr_idx}
        te_set = {fols[i] for i in te_idx}
        tr_loci = [ln for ln in ms_loci if ln["folio"] in tr_set]
        te_loci = [ln for ln in ms_loci if ln["folio"] in te_set]

        tr_body = [ln for ln in tr_loci if ln["subtype"] == "P_body"]
        te_body = [ln for ln in te_loci if ln["subtype"] == "P_body"]

        # Fit body generator strictly on TRAIN
        syn_body_tr, _ = build_and_gen_conditioned(tr_body, tr_body, "C9c" if cond_mode == "HLI" else "C9b",
                                                   cond_mode, seed=seed + 100 + sp_idx * 29)
        syn_body_te, _ = build_and_gen_conditioned(tr_body, te_body, "C9c" if cond_mode == "HLI" else "C9b",
                                                   cond_mode, seed=seed + 900 + sp_idx * 29)

        # Fit non-body register generator strictly on TRAIN
        reg_bundle = build_register_params(tr_loci)
        tr_body_vocab = reg_bundle["tr_body_vocab"]

        def _gen_nonbody_subset(target_loci, sub_seed):
            rng = np.random.default_rng(sub_seed)
            out_nb = []
            for ln in target_loci:
                if ln["subtype"] == "P_body":
                    continue
                ws = gen_nonbody_line(reg_bundle, ln, rng, tr_body_vocab)
                out_nb.append({
                    "folio": ln["folio"],
                    "para_id": ln["para_id"],
                    "lang": ln["lang"],
                    "hand": ln["hand"],
                    "illus": ln["illus"],
                    "quire": ln["quire"],
                    "category": ln["category"],
                    "subtype": ln["subtype"],
                    "is_clean_object_label": ln["is_clean_object_label"],
                    "is_para_start": ln["is_para_start"],
                    "is_para_end": ln["is_para_end"],
                    "pos_flag": ln["pos_flag"],
                    "after_fig_idx": ln.get("after_fig_idx", set()),
                    "words": ws,
                    "cores": [get_core(x) for x in ws],
                })
            return out_nb

        syn_nb_tr = _gen_nonbody_subset(tr_loci, seed + 2000 + sp_idx * 31)
        syn_nb_te = _gen_nonbody_subset(te_loci, seed + 3000 + sp_idx * 31)

        # Mark body lines with is_clean_object_label=False
        for ln in syn_body_tr + syn_body_te:
            ln["is_clean_object_label"] = False

        syn_tr_all = syn_body_tr + syn_nb_tr
        syn_te_all = syn_body_te + syn_nb_te
        syn_oof_all.extend(syn_te_all)

        # Build domain-specific discriminator splits
        domain_filters = {
            "All_MS": lambda ln: True,
            "P_body": lambda ln: ln["subtype"] == "P_body",
            "Cc_R": lambda ln: ln["subtype"] in ("Cc_circular_prose", "R_radial"),
            "Labels": lambda ln: ln["is_clean_object_label"],
        }
        for dname, pred in domain_filters.items():
            r_tr_d = group_lines_by_folio([ln for ln in tr_loci if pred(ln)])
            s_tr_d = group_lines_by_folio([ln for ln in syn_tr_all if pred(ln)])
            r_te_d = group_lines_by_folio([ln for ln in te_loci if pred(ln)])
            s_te_d = group_lines_by_folio([ln for ln in syn_te_all if pred(ln)])

            tr_items = []
            for f in sorted(r_tr_d.keys()):
                if f in s_tr_d:
                    tr_items.extend([(r_tr_d[f], 1), (s_tr_d[f], 0)])
            te_items = []
            for f in sorted(r_te_d.keys()):
                if f in s_te_d:
                    te_items.extend([(r_te_d[f], 1), (s_te_d[f], 0)])
            split_pairs_by_domain[dname].append((tr_items, te_items))

    domain_disc = {}
    for dname, sp_pairs in split_pairs_by_domain.items():
        domain_disc[dname] = {}
        for mode in ("word", "word_bigram", "char3", "combined"):
            try:
                domain_disc[dname][mode] = eval_logreg_from_splits(sp_pairs, mode=mode, seed=seed)
            except ValueError:
                domain_disc[dname][mode] = (float("nan"), float("nan"), [], [])

    return syn_oof_all, domain_disc


def replay_v62_gate_on_corpus(loci: list, tag: str, seed: int = 42):
    """
    Replay v6.2 Carbon Audit's two decisive gate tests on either REAL or C9-Unified (OOF):
      - Test A (Core-Disjoint Label vs P2+ Body classifier across H=1 I=P, H=2 I=B, H=4)
      - Test B (Same-Folio Label -> Body Type-Hit Rate vs 2,000 stratified folio permutations)
    """
    body = [ln for ln in loci if ln["subtype"] == "P_body"]
    lbls = [ln for ln in loci if ln.get("is_clean_object_label", False)]

    # --- Test A: Core-Disjoint Label vs P2+ Init/Fin Body ---
    strata_defs = [
        ("H=1,I=P", lambda ln: ln["hand"] == "1" and ln["illus"] == "P"),
        ("H=2,I=B", lambda ln: ln["hand"] == "2" and ln["illus"] == "B"),
        ("H=4",     lambda ln: ln["hand"] == "4"),
    ]
    test_a_res = {}
    for sname, pred in strata_defs:
        l_types = {w for ln in lbls if pred(ln) for w in ln["words"]}
        b_types = set()
        for ln in body:
            if pred(ln) and not ln.get("is_para_start", False) and ln["words"]:
                b_types.add(ln["words"][0])
                b_types.add(ln["words"][-1])
        shared = l_types & b_types
        pos_t = sorted(l_types - shared)
        neg_t = sorted(b_types - shared)
        if len(pos_t) < 10 or len(neg_t) < 10:
            test_a_res[sname] = (float("nan"), float("nan"))
            continue
        X_txt = pos_t + neg_t
        y = np.array([1] * len(pos_t) + [0] * len(neg_t))
        groups = np.array([get_core(w) or w for w in X_txt])
        gkf = GroupKFold(n_splits=5)
        y_true_all, y_pred_all, y_prob_all = [], [], []
        for tr_i, te_i in gkf.split(X_txt, y, groups):
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), sublinear_tf=True)
            Xtr = vec.fit_transform([X_txt[i] for i in tr_i])
            Xte = vec.transform([X_txt[i] for i in te_i])
            clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=seed)
            clf.fit(Xtr, y[tr_i])
            y_true_all.extend(y[te_i])
            y_pred_all.extend(clf.predict(Xte))
            y_prob_all.extend(clf.predict_proba(Xte)[:, 1])
        bal = balanced_accuracy_score(y_true_all, y_pred_all)
        auc = roc_auc_score(y_true_all, y_prob_all)
        test_a_res[sname] = (bal, auc)

    # --- Test B: Same-Folio Label -> Body Type-Hit Rate (Stratified Perm, 2000 perms) ---
    # Use all prose (P_body + Cc_circular_prose + R_radial + Pb_diagram_block) per folio
    prose_by_f = defaultdict(set)
    lbl_by_f = defaultdict(set)
    meta_by_f = {}
    for ln in loci:
        f = ln["folio"]
        meta_by_f[f] = (ln["illus"], ln["hand"], ln["lang"])
        if ln.get("is_clean_object_label", False):
            lbl_by_f[f].update(ln["words"])
        elif ln["subtype"] in ("P_body", "Cc_circular_prose", "R_radial", "Pb_diagram_block"):
            prose_by_f[f].update(ln["words"])

    # Group eligible folios (having both labels and prose) by stratum (illus, hand, lang)
    strata_fols = defaultdict(list)
    for f in sorted(lbl_by_f.keys()):
        if lbl_by_f[f] and prose_by_f[f]:
            strata_fols[meta_by_f[f]].append(f)

    active_strata = {k: fs for k, fs in strata_fols.items() if len(fs) >= 2}
    rng = np.random.default_rng(seed)

    def _hit_rate(pairs):
        tot_l = sum(len(lset) for lset, _ in pairs)
        hits = sum(len(lset & pset) for lset, pset in pairs)
        return 100.0 * hits / max(1, tot_l)

    obs_pairs = [(lbl_by_f[f], prose_by_f[f]) for fs in active_strata.values() for f in fs]
    obs_hit = _hit_rate(obs_pairs)

    n_perm = 2000
    null_hits = np.empty(n_perm, dtype=np.float64)
    for p_i in range(n_perm):
        perm_pairs = []
        for fs in active_strata.values():
            p_fs = rng.permutation(fs)
            for f_l, f_p in zip(fs, p_fs):
                perm_pairs.append((lbl_by_f[f_l], prose_by_f[f_p]))
        null_hits[p_i] = _hit_rate(perm_pairs)

    null_mu = float(np.mean(null_hits))
    null_sd = float(np.std(null_hits, ddof=1))
    z_b = (obs_hit - null_mu) / max(1e-9, null_sd)
    p_b = float((1 + np.sum(null_hits >= obs_hit)) / (n_perm + 1))

    return {
        "tag": tag,
        "test_a": test_a_res,
        "test_a_macro_auc": float(np.nanmean([v[1] for v in test_a_res.values()])),
        "test_b_n_folios": len(obs_pairs),
        "test_b_obs_pct": obs_hit,
        "test_b_null_pct": null_mu,
        "test_b_z": z_b,
        "test_b_p": p_b,
    }


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    t0 = time.time()
    print("=" * 92)
    print("PHASE v6.3 (ROUTE B v2): NON-SEMANTIC PROCEDURAL GENERATIVE CLOSURE & FULL-MS VERIFICATION")
    print("=" * 92)
    print(f"Environment: Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries  : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"SEED = {SEED} | ZL3b-n.txt strictly read-only | Zero test-folio contact")
    print()

    folios, folio_order, all_loci, stats = verify_backward_compatibility("ZL3b-n.txt")
    annotate_after_fig(all_loci)

    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    ms_loci = [ln for ln in all_loci if ln["subtype"] in ALL_MANUSCRIPT_SUBTYPES]

    # Part 0: Corpus inventory
    print("[PART 0] CORPUS INVENTORY & LAYOUT ANNOTATIONS")
    reg_cnt_l = Counter(get_register_tag(ln) for ln in ms_loci)
    reg_cnt_w = defaultdict(int)
    for ln in ms_loci:
        reg_cnt_w[get_register_tag(ln)] += len(ln["words"])
    for r in ("P_body", "Pb_block", "Cc_circ", "R_radial", "Lbl_Std", "Lbl_Jar"):
        print(f"  {r:10s}: {reg_cnt_l[r]:5d} lines, {reg_cnt_w[r]:6d} tokens")
    tot_ms_tok = sum(reg_cnt_w.values())
    print(f"  TOTAL FULL-MS (non-key Voynich): {len(ms_loci):5d} lines, {tot_ms_tok:6d} tokens")
    real_aft = compute_after_fig_profile(body_lines)
    print(f"  P_body after-<-> tokens annotated: {real_aft['n']} "
          f"(qo-={real_aft['qo_pct']:.2f}%, all_o-={real_aft['all_o_pct']:.2f}%, Func10={real_aft['func10_pct']:.2f}%)")
    print()

    # Evaluate REAL body baseline
    real_struct = evaluate_corpus_v47(body_lines, n_shuf=20, seed=SEED, has_eva=True)
    real_struct.update(compute_extra_metrics(body_lines))
    real_struct["lev1_hapax_pct"] = compute_same_folio_lev1_hapax_rate(body_lines)
    real_struct["x_aiin"] = compute_x_aiin_stats(body_lines)
    real_struct["after_fig"] = real_aft

    # Real OOF unattested char3 baseline (5-fold)
    r_map_b = group_lines_by_folio(body_lines)
    b_fols = sorted(r_map_b.keys())
    kf_r = KFold(n_splits=5, shuffle=True, random_state=SEED)
    r_utok, r_utyp = [], []
    for tr_i, te_i in kf_r.split(b_fols):
        tr_s = {b_fols[i] for i in tr_i}
        te_s = {b_fols[i] for i in te_i}
        ut, uy = compute_unattested_char3(
            [ln for ln in body_lines if ln["folio"] in tr_s],
            [ln for ln in body_lines if ln["folio"] in te_s],
        )
        r_utok.append(ut)
        r_utyp.append(uy)
    real_struct["unatt_c3_tok"] = float(np.mean(r_utok))
    real_struct["unatt_c3_typ"] = float(np.mean(r_utyp))

    # =========================================================================
    # PART 1: P_body (31,893 tok) LEAK-FREE 5-FOLD ABLATION LADDER
    # =========================================================================
    print("=" * 92)
    print("[PART 1] P_body (31,893 tok, 204 folios) LEAK-FREE 5-FOLD CV ABLATION LADDER")
    print("=" * 92)

    ablation_specs = [
        ("C8-HL  (Baseline)",        "C8",  "HL"),
        ("C8-HLI (Baseline+$I)",     "C8",  "HLI"),
        ("C9a-HL (Ortho+Var+Xaiin)", "C9a", "HL"),
        ("C9b-HL (+VisualInit <->)", "C9b", "HL"),
        ("C9c-HLI (+Section $I)",    "C9c", "HLI"),
        ("C9d-HLQ (+Quire $Q)",      "C9d", "HLQ"),
    ]

    part1_results = {}
    for label, mkind, cmode in ablation_specs:
        ts_m = time.time()
        disc, st, syn_oof = eval_model_leakfree_5fold(body_lines, mkind, cmode, n_splits=5, seed=SEED)
        part1_results[label] = (disc, st, syn_oof)
        print(f"  Completed {label:26s} in {time.time() - ts_m:5.1f}s | "
              f"word={disc['word'][0]:5.1f}%/{disc['word'][1]:.4f} | "
              f"bi={disc['word_bigram'][0]:5.1f}%/{disc['word_bigram'][1]:.4f} | "
              f"c3={disc['char3'][0]:5.1f}%/{disc['char3'][1]:.4f} | "
              f"comb={disc['combined'][0]:5.1f}%/{disc['combined'][1]:.4f}")

    print("\n  [1.1] LEAK-FREE 5-FOLD DISCRIMINATOR SUMMARY (Acc% / ROC AUC; lower -> closer to Real)")
    print(f"  {'Model':26s} | {'Strata':>6s} | {'word Acc/AUC':>15s} | {'bi Acc/AUC':>15s} | {'c3 Acc/AUC':>15s} | {'comb Acc/AUC':>15s}")
    print("  " + "-" * 105)
    for label, _, _ in ablation_specs:
        disc, st, _ = part1_results[label]
        print(f"  {label:26s} | {st['mean_strata']:6.1f} | "
              f"{disc['word'][0]:5.1f}% / {disc['word'][1]:.4f} | "
              f"{disc['word_bigram'][0]:5.1f}% / {disc['word_bigram'][1]:.4f} | "
              f"{disc['char3'][0]:5.1f}% / {disc['char3'][1]:.4f} | "
              f"{disc['combined'][0]:5.1f}% / {disc['combined'][1]:.4f}")

    print("\n  [1.2] OOF STRUCTURAL & ORTHOGRAPHIC METRICS (1-to-1 vs REAL P_body)")
    print(f"  {'Model':26s} | {'Types':>5s} | {'Hpx%':>5s} | {'Heaps':>5s} | {'TF2_Z':>6s} | {'WFd3':>6s} | {'WFd10':>6s} | "
          f"{'CoreMI':>6s} | {'ch/sh':>5s} | {'d1%':>5s} | {'Len':>5s} | {'Lev1%':>5s} | {'uC3t%':>5s}")
    print("  " + "-" * 116)

    def _print_struct_row(name, st):
        print(f"  {name:26s} | {st['n_types']:5d} | {st['hapax_pct']:5.2f} | {st['heaps_beta']:5.3f} | "
              f"{st['tf2_folio_z']:+6.2f} | {st['nonid_wf_d3_exc']:+6.4f} | {st['nonid_wf_d10_exc']:+6.4f} | "
              f"{st['core_mi_int_exc']:+6.4f} | {st['chsh_ratio']:5.3f} | {st['d1_rep_pct']:5.2f} | "
              f"{st['mean_len']:5.3f} | {st['lev1_hapax_pct']:5.2f} | {st['unatt_c3_tok']:5.2f}")

    _print_struct_row("REAL (P_body)", real_struct)
    for label, _, _ in ablation_specs:
        _print_struct_row(label, part1_results[label][1])

    print("\n  [1.3] FINE-GRAINED RESIDUAL VERIFICATION (after-<-> Visual-Init & X aiin Positional Rules)")
    print(f"  {'Model':26s} | {'aft qo-%':>8s} | {'aft o-%':>8s} | {'or_aiin%':>8s} | {'s_aiin%':>7s} | {'s_aiin Init%':>12s} | {'saiin Init%':>11s}")
    print("  " + "-" * 96)

    def _print_fine_row(name, st):
        af = st["after_fig"]
        xa = st["x_aiin"]
        print(f"  {name:26s} | {af['qo_pct']:7.2f}% | {af['all_o_pct']:7.2f}% | "
              f"{xa['or']['split_pct']:7.2f}% | {xa['s']['split_pct']:6.2f}% | "
              f"{xa['s']['sp_init_pct']:11.2f}% | {xa['s']['jn_init_pct']:10.2f}%")

    _print_fine_row("REAL (P_body)", real_struct)
    for label, _, _ in ablation_specs:
        _print_fine_row(label, part1_results[label][1])

    # Top residual features for C8-HL vs C9b-HL vs C9c-HLI
    print("\n  [1.4] TOP RESIDUAL DISCRIMINATOR FEATURES (combined mode: +More REAL / -More SYN)")
    for label in ("C8-HL  (Baseline)", "C9b-HL (+VisualInit <->)", "C9c-HLI (+Section $I)"):
        disc = part1_results[label][0]
        top_r, top_s = disc["combined"][2], disc["combined"][3]
        r_str = ", ".join(f"{k}({v:+.2f})" for k, v in top_r[:6])
        s_str = ", ".join(f"{k}({v:+.2f})" for k, v in top_s[:6])
        print(f"  {label}:")
        print(f"    More REAL: {r_str}")
        print(f"    More SYN : {s_str}")

    # =========================================================================
    # PART 2: COMPOSITE DISTANCE TO REAL (NORMALIZED ACROSS 11 KEY METRICS)
    # =========================================================================
    print("\n" + "=" * 92)
    print("[PART 2] UNIFIED 11-METRIC STRUCTURAL DISTANCE TO REAL P_body (z-scaled across models)")
    print("=" * 92)
    metric_keys = [
        "n_types", "hapax_pct", "heaps_beta", "tf2_folio_z", "nonid_wf_d3_exc", "nonid_wf_d10_exc",
        "core_mi_int_exc", "chsh_ratio", "d1_rep_pct", "mean_len", "lev1_hapax_pct",
    ]
    all_st_list = [part1_results[lbl][1] for lbl, _, _ in ablation_specs]
    scales = {}
    for k in metric_keys:
        vals = np.array([st[k] for st in all_st_list] + [real_struct[k]], dtype=np.float64)
        scales[k] = max(1e-9, float(np.std(vals, ddof=1)))

    print(f"  {'Model':26s} | {'D_L2 (11m)':>10s} | {'D_L1 (11m)':>10s} | {'Comb Acc%':>9s} | {'Comb AUC':>8s}")
    print("  " + "-" * 74)
    for label, _, _ in ablation_specs:
        disc, st, _ = part1_results[label]
        diffs = [abs(st[k] - real_struct[k]) / scales[k] for k in metric_keys]
        d_l2 = float(np.sqrt(np.mean([d * d for d in diffs])))
        d_l1 = float(np.mean(diffs))
        print(f"  {label:26s} | {d_l2:10.4f} | {d_l1:10.4f} | {disc['combined'][0]:8.2f}% | {disc['combined'][1]:8.4f}")

    # =========================================================================
    # PART 3: FULL-MANUSCRIPT UNIFIED MODEL (35,830 TOKENS, 5-FOLD OOF)
    # =========================================================================
    print("\n" + "=" * 92)
    print("[PART 3] FULL-MANUSCRIPT UNIFIED MODEL C9-Unified (35,830 TOKENS, LEAK-FREE 5-FOLD OOF)")
    print("=" * 92)

    ts_u = time.time()
    syn_ms_oof, domain_disc = eval_full_manuscript_unified(all_loci, cond_mode="HLI", n_splits=5, seed=SEED)
    print(f"  Generated full-manuscript OOF corpus ({sum(len(ln['words']) for ln in syn_ms_oof)} tokens) in {time.time() - ts_u:.1f}s")

    print("\n  [3.1] FULL-MANUSCRIPT LEAK-FREE 5-FOLD DISCRIMINATOR BY DOMAIN (Real vs C9-Unified)")
    print(f"  {'Domain':14s} | {'word Acc/AUC':>15s} | {'bi Acc/AUC':>15s} | {'c3 Acc/AUC':>15s} | {'comb Acc/AUC':>15s}")
    print("  " + "-" * 85)
    def _fmt_d(tup):
        if math.isnan(tup[0]):
            return f"{'n/a (1-word)':>15s}"
        return f"{tup[0]:5.1f}% / {tup[1]:.4f}"

    for dname in ("All_MS", "P_body", "Cc_R", "Labels"):
        dd = domain_disc[dname]
        print(f"  {dname:14s} | {_fmt_d(dd['word'])} | {_fmt_d(dd['word_bigram'])} | "
              f"{_fmt_d(dd['char3'])} | {_fmt_d(dd['combined'])}")

    # Register-by-register morphological continuum comparison
    print("\n  [3.2] VISUAL-INITIATION REGISTER CONTINUUM (REAL vs C9-Unified OOF)")
    real_body_vocab = {w for ln in ms_loci if ln["subtype"] == "P_body" for w in ln["words"]}
    syn_body_vocab = {w for ln in syn_ms_oof if ln["subtype"] == "P_body" for w in ln["words"]}

    reg_checks = [
        ("P_body (ALL)",      lambda ln: ln["subtype"] == "P_body"),
        ("Pb_diagram_block",  lambda ln: ln["subtype"] == "Pb_diagram_block"),
        ("Cc_circular_prose", lambda ln: ln["subtype"] == "Cc_circular_prose"),
        ("R_radial",          lambda ln: ln["subtype"] == "R_radial"),
        ("@Lf Pharma Plant",  lambda ln: ln["subtype"] == "Lf_pharma_plant"),
        ("@Lz Zodiac",        lambda ln: ln["subtype"] == "Lz_zodiac"),
        ("@Ln Balneo Nymph",  lambda ln: ln["subtype"] == "Ln_balneo_nymph"),
        ("@Lt Balneo Tube",   lambda ln: ln["subtype"] == "Lt_balneo_tube"),
        ("@Lsa Astro Star",   lambda ln: ln["subtype"] == "Lsa_astro_star"),
        ("@Lc Pharma Jar",    lambda ln: ln["subtype"] == "Lc_pharma_jar"),
        ("Clean Labels ALL",  lambda ln: ln["is_clean_object_label"]),
    ]

    print(f"  {'Register':18s} | {'Src':4s} | {'Tok':>5s} | {'qo-%':>5s} | {'o-%':>5s} | {'y-%':>5s} | {'-dy%':>5s} | {'-aiin':>5s} | {'F10%':>5s} | {'Len':>4s} | {'OOV%':>5s}")
    print("  " + "-" * 96)
    for rname, pred in reg_checks:
        r_toks = [w for ln in ms_loci if pred(ln) for w in ln["words"]]
        s_toks = [w for ln in syn_ms_oof if pred(ln) for w in ln["words"]]
        rp = compute_morph_profile(r_toks, real_body_vocab)
        sp = compute_morph_profile(s_toks, syn_body_vocab)
        print(f"  {rname:18s} | REAL | {rp['n']:5d} | {rp['qo_pct']:5.1f} | {rp['all_o_pct']:5.1f} | "
              f"{rp['y_pct']:5.1f} | {rp['dy_pct']:5.1f} | {rp['aiin_pct']:5.1f} | "
              f"{rp['func10_pct']:5.1f} | {rp['mean_len']:4.2f} | {rp['body_oov_pct']:5.1f}")
        print(f"  {'':18s} | C9-U | {sp['n']:5d} | {sp['qo_pct']:5.1f} | {sp['all_o_pct']:5.1f} | "
              f"{sp['y_pct']:5.1f} | {sp['dy_pct']:5.1f} | {sp['aiin_pct']:5.1f} | "
              f"{sp['func10_pct']:5.1f} | {sp['mean_len']:4.2f} | {sp['body_oov_pct']:5.1f}")

    # v6.2 Gate Replay on REAL vs C9-Unified (OOF)
    print("\n  [3.3] v6.2 DECISIVE GATE REPLAY ON REAL vs C9-Unified (OOF) [Zero Meaning Proof]")
    gate_real = replay_v62_gate_on_corpus(ms_loci, "REAL", seed=SEED)
    gate_syn = replay_v62_gate_on_corpus(syn_ms_oof, "C9-Unified (OOF)", seed=SEED)
    for g in (gate_real, gate_syn):
        ta = g["test_a"]
        print(f"  {g['tag']:18s}:")
        print(f"    Test A (Core-Disjoint Label vs P2+ Body): "
              f"H=1,I=P {ta['H=1,I=P'][0]*100:.1f}%/{ta['H=1,I=P'][1]:.4f} | "
              f"H=2,I=B {ta['H=2,I=B'][0]*100:.1f}%/{ta['H=2,I=B'][1]:.4f} | "
              f"H=4 {ta['H=4'][0]*100:.1f}%/{ta['H=4'][1]:.4f} | "
              f"Macro-AUC = {g['test_a_macro_auc']:.4f}")
        print(f"    Test B (Same-Folio Label->Prose, {g['test_b_n_folios']}f): "
              f"Obs = {g['test_b_obs_pct']:.2f}% vs Null = {g['test_b_null_pct']:.2f}% "
              f"(Z = {g['test_b_z']:+.2f}, p = {g['test_b_p']:.4f})")

    print("\n" + "=" * 92)
    print(f"DONE in {time.time() - t0:.1f}s (SEED={SEED}, exit=0)")
    print("=" * 92)


if __name__ == "__main__":
    main()
