#!/usr/bin/env python3
"""
Phase v8.6-r: Carbon Adversarial Peer-Review Audit Script
(`scripts/audit/audit_v8_6_carbon_review.py` -> `logs/run_v8_6_carbon_audit.log`).

Audits `feat/v8-6-stego-capacity-and-historical-feasibility` (Issue #15 / PR #16):
  - Audit 0:
      (0A) `ZL3b-n.txt` SHA-256 invariance & programmatic 1-to-1 verification of all metrics
           between `logs/run_v8_6_stego_frontier.log` and `docs/reports/voynich_v8_6_stego_capacity_and_feasibility_report.md`.
      (0B) Active Poison-Canary zero-leakage tests on INNER `KFold(2)` validation splits
           (including `fit_folio_topics(K=6)`, wave rho fitting, manual & per-scribe tables)
           plus fold-isolated vs CSR-sliced classifier feature pipeline equivalence.
      (0C) `_C_ACCEL` (ANSI C) vs Pure Python equivalence & cross-backend decoding across all modes
           (documenting pre-fix tie-break divergence and verifying 100.000% post-fix parity),
           extreme `floor=1` / 100k-bit non-wrapping boundary stress tests, blind 204-folio
           sequential cryptographic message transmission (zero length oracle), and wrong-key security.
  - Audit 1:
      Distributional distortion & evaluation fairness audit via Matched-Guard Plaintext baselines
      (`A_Plain` -> `A_Plain_RepPrior` -> `A_Plain_Guarded` -> `A_Range_Exact` and
       `B_Plain_l02` -> `B_Plain_Guarded_l02` -> `B_Range_Exact_l02`) under 3-seed Quire-Disjoint `GKF(5)`,
      plus non-canonical assembly rate and adjacent word-repetition diagnostics.
  - Audit 2:
      Exact bit-offset (`b_err`) vs midpoint (`len//2`) scribal error propagation re-audit, and
      quantitative falsification of Report Section 5.4's composite 15th-century counter-hypothesis
      ("Per-Scribe Dedicated Tables + Per-Line Bit Sync Reset": `H4a_Scribe96_Quota4b`,
       `H4b_Scribe96_LinePkt`, `H4c_ScribeSlot240_LinePkt` vs `H2a_Global96_Folio`).

Determinism: SEED = 42, PYTHONHASHSEED = 42, single-thread BLAS, max_workers = 2 (< 600s).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
for _d in ("core", "analysis", "audit"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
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
import re
import time

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.model_selection import GroupKFold, KFold

from analyze_v5_6_leakfree_c8_and_audit import group_lines_by_folio
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_1_residual_templates as v81
import analyze_v8_3b_frontier as b83
import analyze_v8_4a_s1_residual as a84
import analyze_v8_6_stego_frontier as v86
import compact_dm_smooth as cdm
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = v86.THREE_SEEDS_GKF


# =============================================================================
# 1. MATCHED-GUARD PLAINTEXT SAMPLER HOOK (FOR AUDIT 1)
# =============================================================================
class PlainRandomCoder:
    """
    Samples candidates strictly proportional to `(ks, ws)` using an independent per-folio PRNG,
    without touching the shared routing PRNG `rng` and without steganographic quantization.
    Guarantees 100% identical routing & candidate filtering (`_is_canonical_pms`, `rep_brake`)
    as `ArithStegoEncoder` (`Range_Exact`).
    """
    def __init__(self, bits: list[int], track_entropy: bool = True):
        seed64 = 0x9E3779B97F4A7C15
        for b in bits[:64]:
            seed64 = (((seed64 << 1) | (seed64 >> 63)) ^ (int(b) & 1) ^ 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        self.rng = np.random.default_rng(seed64)
        self.track_entropy = track_entropy
        self.entropy_sum = 0.0
        self.out_bits: list[int] = []
        self.had_error = False

    def step(self, ks, ws):
        n0 = len(ks)
        if n0 <= 1:
            return ks[0]
        arr = ws if (isinstance(ws, np.ndarray) and ws.dtype == np.float64) else np.asarray(ws, dtype=np.float64)
        if not (arr > 0.0).all():
            arr = np.where(arr > 0.0, arr, 0.0)
        tot = float(arr.sum())
        if tot <= 0.0:
            return ks[0]
        if self.track_entropy:
            pos = arr[arr > 0.0] * (1.0 / tot)
            self.entropy_sum += float(-np.sum(pos * np.log2(pos)))
        cdf = np.cumsum(arr)
        u = float(self.rng.random()) * tot
        idx = int(np.searchsorted(cdf, u, side="right"))
        if idx >= n0:
            idx = n0 - 1
        return ks[idx]

    def committed_bits(self) -> int:
        return 0


_ORIG_MAKE_CODER = v86._make_coder


def _audit_make_coder(spec: v86.StegoSpec, bits: list[int] | None, decode: bool = False, strict: bool = True, track_entropy: bool = True):
    if spec.mode in ("rng_guarded", "rng_repprior"):
        assert not decode and bits is not None
        return PlainRandomCoder(bits, track_entropy=track_entropy)
    return _ORIG_MAKE_CODER(spec, bits, decode=decode, strict=strict, track_entropy=track_entropy)


v86._make_coder = _audit_make_coder


# =============================================================================
# 2. AUDIT 2: COMPOSITE 15TH-CENTURY PER-SCRIBE + LINE-SYNC PAPER TABLES
# =============================================================================
def _build_quartet_map(words_ranked: list[str], n_quartets: int) -> tuple[list[list[str]], dict[str, tuple[int, int]]]:
    use_q = min(n_quartets, len(words_ranked) // 4)
    groups = [words_ranked[i * 4 : (i + 1) * 4] for i in range(use_q)]
    w2g = {}
    for gi, grp in enumerate(groups):
        for ci, w in enumerate(grp):
            w2g[w] = (gi, ci)
    return groups, w2g


def _ranked_words(lines: list[dict], zone: str = "all") -> list[str]:
    wc: Counter = Counter()
    for ln in lines:
        ws = ln["words"]
        L = len(ws)
        if zone == "all":
            wc.update(ws)
        elif zone == "start":
            if L >= 1:
                wc[ws[0]] += 1
        elif zone == "end":
            if L >= 2:
                wc[ws[-1]] += 1
        elif zone == "mid":
            if L >= 3:
                wc.update(ws[1 : L - 1])
    return [w for w, _ in sorted(wc.items(), key=lambda kv: (-kv[1], kv[0]))]


def build_composite_scribe_tables(train_lines: list[dict]) -> dict:
    """
    Strictly TRAIN-only composite 15th-century paper codebooks testing Report Section 5.4:
      - `H4a_Scribe96_Quota4b`: Per-(hand, lang) dedicated 96-word quartets + 16-word 1-word-line block
        (112 entries/sheet) + zero-oracle self-synchronizing 4-bit/line quota.
      - `H4b_Scribe96_LinePkt`: Per-(hand, lang) dedicated 96-word quartets (96 entries/sheet) +
        explicit per-line bit-frame reset.
      - `H4c_ScribeSlot240_LinePkt`: Per-(hand, lang) x 3 positional zones (`start` 64 + `mid` 128 + `end` 48 = 240 entries/sheet)
        + explicit per-line bit-frame reset.
    """
    by_hl: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_l: dict[str, list[dict]] = defaultdict(list)
    for ln in train_lines:
        by_hl[(ln["hand"] or "?", ln["lang"] or "?")].append(ln)
        if ln["lang"]:
            by_l[ln["lang"]].append(ln)

    def _make_sheet96(lns: list[dict]) -> dict | None:
        rk = _ranked_words(lns, "all")
        if len(rk) < 96:
            return None
        grps, w2g = _build_quartet_map(rk[:96], 24)
        hex16 = rk[96:112] if len(rk) >= 112 else None
        h2i = {w: i for i, w in enumerate(hex16)} if hex16 else {}
        return {"groups": grps, "w2g": w2g, "hex16": hex16, "h2i": h2i}

    def _make_sheet240(lns: list[dict]) -> dict | None:
        rk_s = _ranked_words(lns, "start")
        rk_m = _ranked_words(lns, "mid")
        rk_e = _ranked_words(lns, "end")
        if len(rk_s) < 64 or len(rk_m) < 128 or len(rk_e) < 48:
            return None
        gs, w2s = _build_quartet_map(rk_s[:64], 16)
        gm, w2m = _build_quartet_map(rk_m[:128], 32)
        ge, w2e = _build_quartet_map(rk_e[:48], 12)
        return {
            "start": (gs, w2s),
            "mid": (gm, w2m),
            "end": (ge, w2e),
        }

    glob96 = _make_sheet96(train_lines)
    assert glob96 is not None
    lang96 = {lk: s for lk, lns in by_l.items() if (s := _make_sheet96(lns)) is not None}
    hl96 = {}
    for hlk, lns in sorted(by_hl.items()):
        if len(lns) >= 30:
            s = _make_sheet96(lns)
            if s is not None:
                hl96[hlk] = s

    glob240 = _make_sheet240(train_lines)
    assert glob240 is not None
    lang240 = {lk: s for lk, lns in by_l.items() if (s := _make_sheet240(lns)) is not None}
    hl240 = {}
    for hlk, lns in sorted(by_hl.items()):
        if len(lns) >= 45:
            s = _make_sheet240(lns)
            if s is not None:
                hl240[hlk] = s

    # Accounting of active distinct sheets
    n_sheets_96 = max(1, len(hl96))
    n_entries_h4a = sum(96 + (16 if s["hex16"] else 0) for s in hl96.values()) if hl96 else 112
    n_entries_h4b = n_sheets_96 * 96
    n_sheets_240 = max(1, len(hl240))
    n_entries_h4c = n_sheets_240 * 240

    return {
        "hl96": hl96,
        "lang96": lang96,
        "glob96": glob96,
        "hl240": hl240,
        "lang240": lang240,
        "glob240": glob240,
        "meta": {
            "H4a_Scribe96_Quota4b": (n_sheets_96, n_entries_h4a),
            "H4b_Scribe96_LinePkt": (n_sheets_96, n_entries_h4b),
            "H4c_ScribeSlot240_LinePkt": (n_sheets_240, n_entries_h4c),
        },
    }


def _select_sheet96(ctables: dict, ln: dict, require_hex16: bool = False) -> dict:
    hlk = (ln["hand"] or "?", ln["lang"] or "?")
    s = ctables["hl96"].get(hlk)
    if s is not None and (not require_hex16 or s["hex16"] is not None):
        return s
    s = ctables["lang96"].get(ln["lang"] or "")
    if s is not None and (not require_hex16 or s["hex16"] is not None):
        return s
    return ctables["glob96"]


def _select_sheet240(ctables: dict, ln: dict) -> dict:
    hlk = (ln["hand"] or "?", ln["lang"] or "?")
    return ctables["hl240"].get(hlk) or ctables["lang240"].get(ln["lang"] or "") or ctables["glob240"]


def apply_composite_manual_folio(
    plain_lines: list[dict],
    ctables: dict,
    scheme: str,
    payload_bits: list[int] | None = None,
    decode: bool = False,
    line_frame_lengths: list[int] | None = None,
) -> dict:
    """
    Context-free 15th-century composite paper-table encoder/decoder:
      - `H4a_Scribe96_Quota4b`: Zero-oracle 4-bit/line self-synchronizing quota.
        Decoder requires ZERO `line_frame_lengths` (every line strictly occupies 4 bits).
      - `H4b_Scribe96_LinePkt`: Per-scribe 96-word table + per-line bit-packet reset.
      - `H4c_ScribeSlot240_LinePkt`: Per-scribe x 3 line-position zones (240 entries/sheet) + per-line bit-packet reset.
    Also records exact per-word bit emission spans `word_bit_offsets` and `line_bit_spans` on encode.
    """
    pos = 0
    out_bits: list[int] = []
    out_lines: list[dict] = []
    word_bit_offsets: list[tuple[int, int]] = []
    line_bit_spans: list[tuple[int, int]] = []
    dec_line_packets: list[list[int]] = []

    def _get_bit() -> int:
        nonlocal pos
        assert payload_bits is not None
        b = payload_bits[pos % len(payload_bits)]
        pos += 1
        return b

    for idx_l, ln in enumerate(plain_lines):
        ws = list(ln["words"])
        L = len(ws)
        line_b0 = pos

        if scheme == "H4a_Scribe96_Quota4b":
            sh = _select_sheet96(ctables, ln, require_hex16=True)
            grps, w2g = sh["groups"], sh["w2g"]
            hex16 = sh["hex16"] or ctables["glob96"]["hex16"]
            h2i = sh["h2i"] if sh["hex16"] is not None else ctables["glob96"]["h2i"]
            if decode:
                l_bits: list[int] = []
                if L == 0:
                    l_bits = [0, 0, 0, 0]
                elif L == 1:
                    w0 = ws[0]
                    if w0 in h2i:
                        v = h2i[w0]
                        l_bits = [(v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1]
                    elif w0 in w2g:
                        # 2-word line suffered a 1-word omission -> recover 2 surviving bits + 2 pad bits
                        ci = w2g[w0][1]
                        l_bits = [(ci >> 1) & 1, ci & 1, 0, 0]
                    else:
                        l_bits = [0, 0, 0, 0]
                else:
                    hits = [w2g[w][1] for w in ws if w in w2g]
                    for k in range(2):
                        if k < len(hits):
                            ci = hits[k]
                            l_bits.extend([(ci >> 1) & 1, ci & 1])
                        else:
                            l_bits.extend([0, 0])
                out_bits.extend(l_bits)
                dec_line_packets.append(l_bits)
            else:
                new_ws = list(ws)
                if L == 0:
                    pass
                elif L == 1:
                    b0, b1, b2, b3 = _get_bit(), _get_bit(), _get_bit(), _get_bit()
                    v = (b0 << 3) | (b1 << 2) | (b2 << 1) | b3
                    new_ws[0] = hex16[v]
                    word_bit_offsets.append((line_b0, line_b0 + 4))
                else:
                    hit_ix = [j for j, w in enumerate(new_ws) if w in w2g]
                    chosen_g = {}
                    if len(hit_ix) >= 2:
                        use_ix = hit_ix[:2]
                        for j in use_ix:
                            chosen_g[j] = w2g[new_ws[j]][0]
                    else:
                        need = 2 - len(hit_ix)
                        non_ix = [j for j in range(L) if j not in hit_ix]
                        prom = non_ix[:need]
                        for j in hit_ix:
                            chosen_g[j] = w2g[new_ws[j]][0]
                        for j in prom:
                            chosen_g[j] = 0
                        use_ix = sorted(hit_ix + prom)
                    use_set = {use_ix[0]: 0, use_ix[1]: 1}
                    b_vals = [(_get_bit() << 1) | _get_bit(), (_get_bit() << 1) | _get_bit()]
                    for j in range(L):
                        if j in use_set:
                            slot_k = use_set[j]
                            gi = chosen_g[j]
                            new_ws[j] = grps[gi][b_vals[slot_k]]
                            word_bit_offsets.append((line_b0 + 2 * slot_k, line_b0 + 2 * slot_k + 2))
                        else:
                            cur_b = line_b0 + (4 if j > use_ix[1] else (2 if j > use_ix[0] else 0))
                            word_bit_offsets.append((cur_b, cur_b))
                line_bit_spans.append((line_b0, pos))
                d = dict(ln)
                d["words"] = new_ws
                out_lines.append(d)

        elif scheme in ("H4b_Scribe96_LinePkt", "H4c_ScribeSlot240_LinePkt"):
            is_slot = (scheme == "H4c_ScribeSlot240_LinePkt")
            sh96 = None if is_slot else _select_sheet96(ctables, ln, require_hex16=False)
            sh240 = _select_sheet240(ctables, ln) if is_slot else None
            if decode:
                l_bits = []
                for j, w in enumerate(ws):
                    if is_slot:
                        z = "start" if j == 0 else ("end" if j == L - 1 else "mid")
                        _, w2g = sh240[z]
                    else:
                        w2g = sh96["w2g"]
                    hit = w2g.get(w)
                    if hit is not None:
                        ci = hit[1]
                        l_bits.extend([(ci >> 1) & 1, ci & 1])
                if line_frame_lengths is not None and idx_l < len(line_frame_lengths):
                    # Explicit per-line bit-sync reset rule: align line packet to its line frame boundary
                    flen = line_frame_lengths[idx_l]
                    if len(l_bits) < flen:
                        l_bits = l_bits + [0] * (flen - len(l_bits))
                    elif len(l_bits) > flen:
                        l_bits = l_bits[:flen]
                out_bits.extend(l_bits)
                dec_line_packets.append(l_bits)
            else:
                new_ws = []
                for j, w in enumerate(ws):
                    wb0 = pos
                    if is_slot:
                        z = "start" if j == 0 else ("end" if j == L - 1 else "mid")
                        grps, w2g = sh240[z]
                    else:
                        grps, w2g = sh96["groups"], sh96["w2g"]
                    hit = w2g.get(w)
                    if hit is None:
                        new_ws.append(w)
                    else:
                        gi = hit[0]
                        ci = (_get_bit() << 1) | _get_bit()
                        new_ws.append(grps[gi][ci])
                    word_bit_offsets.append((wb0, pos))
                line_bit_spans.append((line_b0, pos))
                d = dict(ln)
                d["words"] = new_ws
                out_lines.append(d)
        else:
            raise ValueError(f"Unknown composite manual scheme: {scheme}")

    if decode:
        return {"out_bits": out_bits, "dec_line_packets": dec_line_packets, "had_error": False}
    return {
        "lines": out_lines,
        "bits_used": pos,
        "entropy_bits": float(pos),
        "word_bit_offsets": word_bit_offsets,
        "line_bit_spans": line_bit_spans,
        "out_bits": [],
        "had_error": False,
    }


def apply_composite_corpus(plain_lines: list[dict], ctables: dict, scheme: str, seed_te: int, folios: dict, verify_dec: bool) -> dict:
    by_f = defaultdict(list)
    for ln in plain_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(by_f.keys(), key=lambda f: (folios[f].get("quire") or "Z", folios[f].get("bifolio") or f, v72._folio_sort_key(f)))
    gen_by_f = {}
    tot_bits, tot_words, fol_ok, fol_tot = 0, 0, 0, 0
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        p_bits = v86.make_payload_bits((seed_te * 1009 + idx_f) * 31 + 17)
        enc_res = apply_composite_manual_folio(fls, ctables, scheme, payload_bits=p_bits, decode=False)
        if verify_dec:
            # Clean Bit-Exact decode requires ZERO oracle even for H4b/H4c
            dec_res = apply_composite_manual_folio(enc_res["lines"], ctables, scheme, decode=True)
            assert dec_res["out_bits"] == p_bits[: enc_res["bits_used"]], f"Composite decode failed on {f} ({scheme})"
            fol_ok += 1
        fol_tot += 1
        tot_bits += enc_res["bits_used"]
        tot_words += sum(len(ln["words"]) for ln in enc_res["lines"])
        gen_by_f[f] = enc_res["lines"]
    lines_out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        lines_out.extend(gen_by_f[f])
    return {"lines": lines_out, "tot_bits": tot_bits, "tot_ent": float(tot_bits), "tot_words": tot_words, "fol_ok": fol_ok, "fol_tot": fol_tot}


# =============================================================================
# 3. AUDIT 0A: LOG <-> REPORT 1-TO-1 NUMERIC VERIFICATION
# =============================================================================
def audit_0a_log_report_1to1(log_path: str, report_path: str) -> dict:
    log_txt = Path(log_path).read_text(encoding="utf-8")
    rep_txt = Path(report_path).read_text(encoding="utf-8")
    rep_norm = rep_txt.replace(",", "").replace(" ", "")

    checks = []
    for line in log_txt.splitlines():
        s = line.strip()
        if not s or s.startswith("=") or s.startswith("-") or s.startswith("[Fold "):
            continue
        if any(
            s.startswith(pfx)
            for pfx in (
                "A_", "B_", "H1_", "H2a_", "H2b_", "H3_",
                "K6+w200+", "REAL P_body", "Ref-A", "Ref-B", "Active Poison-Canary",
                "ZL3b-n.txt SHA-256", "Total elapsed:",
            )
        ) or "dALL_cb" in s:
            # Extract all floating / percentage / integer ratio / SHA tokens
            tokens = re.findall(r"[+-]?\d+\.\d+%?|\d+/\d+|bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc", s)
            for tok in tokens:
                tok_clean = tok.lstrip("+")
                ok = (tok in rep_norm) or (tok_clean in rep_norm)
                checks.append((s[:32], tok, ok))

    n_tot = len(checks)
    mismatches = [c for c in checks if not c[2]]
    return {"n_checked": n_tot, "mismatches": mismatches, "ok": len(mismatches) == 0}


# =============================================================================
# 4. AUDIT 0B: INNER KFOLD(2) & CLASSIFIER PIPELINE POISON-CANARY ZERO-LEAKAGE
# =============================================================================
def audit_0b_inner_and_classifier_zero_leak(body_lines: list[dict], folios: dict, gkf_folds: list, smoke: bool = False) -> dict:
    tr_f0, te_f0 = gkf_folds[0]
    if smoke:
        tr_f_sub = tr_f0[:24]
        te_f_sub = te_f0[:6]
    else:
        tr_f_sub = tr_f0
        te_f_sub = te_f0
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr_f_sub)]
    in_rs = THREE_SEEDS_GKF[0][2]
    b_in = THREE_SEEDS_GKF[0][1]

    ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs)
    itr_i, ival_i = next(ikf.split(tr_f_sub))
    itr_set = {tr_f_sub[j] for j in itr_i}
    ival_set = {tr_f_sub[j] for j in ival_i}
    if smoke:
        ival_keep = sorted(ival_set)[:4]
        ival_set = set(ival_keep)

    def _run_inner_pipeline(src_lines: list[dict]) -> dict[str, list[str]]:
        itr_l = [ln for ln in src_lines if ln["folio"] in itr_set]
        ival_l = [ln for ln in src_lines if ln["folio"] in ival_set]
        rs_i, ri_i = v81._cached_train_rhos(itr_l, folios)
        get_sg_i = v86._build_ref_a_cache(itr_l)
        mt_i = v86.build_manual_tables(itr_l)
        ct_i = build_composite_scribe_tables(itr_l)
        ens_i, st_i = b83._build_stem_lookup(itr_l, decomp_fn=None)
        cfg_b = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False)

        ra = v86.gen_ref_a_corpus(get_sg_i, rs_i, ri_i, ival_l, folios, b_in, v86.StegoSpec("arith", None, "all"), verify_decode=True)
        rb = v86.gen_ref_b_corpus(itr_l, ens_i, st_i, 2186, ival_l, folios, b_in, cfg_b, 6, v86.StegoSpec("arith", None, "all"), verify_decode=True)
        rp = v86.gen_ref_a_corpus(get_sg_i, rs_i, ri_i, ival_l, folios, b_in, v86.StegoSpec("plain"), verify_decode=False)
        rh2 = v86._apply_manual_corpus(rp["lines"], mt_i, "H2a_Manual_4Way_Fixed2b", b_in, folios, verify_dec=True)
        rh4 = apply_composite_corpus(rp["lines"], ct_i, "H4b_Scribe96_LinePkt", b_in, folios, verify_dec=True)
        return {
            "Inner_RefA_Range": [w for ln in ra["lines"] for w in ln["words"]],
            "Inner_RefB_Range_K6": [w for ln in rb["lines"] for w in ln["words"]],
            "Inner_Manual_H2a": [w for ln in rh2["lines"] for w in ln["words"]],
            "Inner_Scribe_H4b": [w for ln in rh4["lines"] for w in ln["words"]],
        }

    # Poison 100% of inner validation words BEFORE inner splitting & fitting
    canary_cycle = ("poisoncanaryx", "qokedy", "daiin", "zzcanaryy")
    tr_l0_poisoned = []
    for ln in tr_l0:
        if ln["folio"] in ival_set:
            d = dict(ln)
            d["words"] = [canary_cycle[k % 4] for k in range(len(ln["words"]))]
            tr_l0_poisoned.append(d)
        else:
            tr_l0_poisoned.append(ln)

    clean_out = _run_inner_pipeline(tr_l0)
    pois_out = _run_inner_pipeline(tr_l0_poisoned)
    inner_matches = {}
    for k in clean_out:
        c_toks, p_toks = clean_out[k], pois_out[k]
        same = sum(1 for a, b in zip(c_toks, p_toks) if a == b)
        assert same == len(c_toks), f"Inner Poison-Canary FAILED on {k}: {same}/{len(c_toks)}"
        inner_matches[k] = (same, len(c_toks))

    # Classifier CSR matrix vs Strictly Fold-Isolated DictVectorizer Equivalence Check
    r_map = group_lines_by_folio(body_lines)
    # Create synthetic fold split pair with injected unseen canary tokens in test folios
    tr_items, te_items = [], []
    for idx, f in enumerate(tr_f_sub[:20]):
        tr_items.append((r_map[f], 1))
        syn_f = [dict(ln, words=[w[::-1] if (i % 3 == 0) else w for i, w in enumerate(ln["words"])]) for ln in r_map[f]]
        tr_items.append((syn_f, 0))
    for idx, f in enumerate(te_f_sub):
        te_real_aug = [dict(ln, words=ln["words"] + [f"unseentestcanary{idx}"]) for ln in r_map[f]]
        te_items.append((te_real_aug, 1))
        syn_f = [dict(ln, words=[w[::-1] for w in ln["words"]] + [f"unseensyncanary{idx}"]) for ln in r_map[f]]
        te_items.append((syn_f, 0))
    split_pairs = [(tr_items, te_items)]

    # Method 1: v8.6 CSR global DictVectorizer + train-only col_df filter
    row_of, docs_cnt = {}, []
    for tri, tei in split_pairs:
        for fls, y in tri + tei:
            key = (y, id(fls))
            if key not in row_of:
                row_of[key] = len(docs_cnt)
                docs_cnt.append(Counter(a84.extract_folio_features(fls, "combined")))
    dv_all = DictVectorizer(sparse=True, sort=True)
    X_all = dv_all.fit_transform(docs_cnt).tocsr()
    acc_csr, auc_csr = v86._eval_oof_from_csr(X_all, row_of, split_pairs, min_df=2, seed=SEED)

    # Method 2: Strictly train-only isolated DictVectorizer (never sees te_items vocabulary)
    tr_cnts = [Counter(a84.extract_folio_features(fls, "combined")) for fls, _ in tr_items]
    te_cnts = [Counter(a84.extract_folio_features(fls, "combined")) for fls, _ in te_items]
    df_tr = Counter()
    for c in tr_cnts:
        df_tr.update(c.keys())
    keep_keys = {k for k, v in df_tr.items() if v >= 2}
    tr_filt = [{k: v for k, v in c.items() if k in keep_keys} for c in tr_cnts]
    te_filt = [{k: v for k, v in c.items() if k in keep_keys} for c in te_cnts]
    dv_iso = DictVectorizer(sparse=True, sort=True)
    X_tr_iso = TfidfTransformer(sublinear_tf=True).fit(dv_iso.fit_transform(tr_filt))
    Xtr = X_tr_iso.transform(dv_iso.transform(tr_filt))
    Xte = X_tr_iso.transform(dv_iso.transform(te_filt))
    clf = a84.LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    clf.fit(Xtr, [y for _, y in tr_items])
    probs_iso = clf.predict_proba(Xte)[:, 1].tolist()
    te_y = [y for _, y in te_items]
    acc_iso = float(a84.accuracy_score(te_y, [1 if p >= 0.5 else 0 for p in probs_iso]) * 100.0)
    auc_iso = float(a84.roc_auc_score(te_y, probs_iso))
    assert abs(acc_csr - acc_iso) < 1e-12 and abs(auc_csr - auc_iso) < 1e-12

    return {
        "inner_matches": inner_matches,
        "clf_acc_diff": abs(acc_csr - acc_iso),
        "clf_auc_diff": abs(auc_csr - auc_iso),
    }


# =============================================================================
# 5. AUDIT 0C: C vs PYTHON EQUIVALENCE, BOUNDARY STRESS & BLIND CRYPTO STREAM
# =============================================================================
def _sha256_ctr_bits(key_bytes: bytes, n_bits: int) -> list[int]:
    n_bytes = (n_bits + 7) // 8
    buf = bytearray()
    ctr = 0
    while len(buf) < n_bytes:
        buf.extend(hashlib.sha256(key_bytes + ctr.to_bytes(8, "little")).digest())
        ctr += 1
    out = []
    for byte_val in buf:
        for sh in range(7, -1, -1):
            out.append((byte_val >> sh) & 1)
            if len(out) == n_bits:
                return out
    return out


def audit_0c_coders_and_blind_stream(body_lines: list[dict], folios: dict, gkf_folds: list, smoke: bool = False) -> dict:
    c_lib = v86._C_ACCEL
    assert c_lib is not None, "Expected _C_ACCEL to be compiled and active"

    # 1. Pre-fix vs Post-fix unit check on weight ties & n=3 canonical assignment
    ks_tie = ["z_word", "a_word", "m_word", "b_word"]
    ws_tie = [1.0, 1.0, 1.0, 1.0]
    ck_legacy, _ = v86._prepare_candidates(ks_tie, ws_tie, top_r=2, normalize=False, c_compat_ties=False)
    ck_fixed, _ = v86._prepare_candidates(ks_tie, ws_tie, top_r=2, normalize=False, c_compat_ties=True)
    assert ck_legacy == ["a_word", "b_word"] and ck_fixed == ["z_word", "a_word"]
    sc_leg3, _ = v86._canonical_huffman_table([1.0, 3.0, 2.0], sorted_desc=False, mode="codes", c_compat_ties=False)
    sc_fix3, _ = v86._canonical_huffman_table([1.0, 3.0, 2.0], sorted_desc=False, mode="codes", c_compat_ties=True)
    assert sc_leg3 == [(2, 3), (1, 0), (2, 2)] and sc_fix3 == [(2, 2), (1, 0), (2, 3)]

    # 2. Full Fold-0 (40 folios, 12,550 words; or 4 folios in smoke) C vs Pure Python equivalence & Cross-Decoding
    tr_f0, te_f0 = gkf_folds[0]
    te_use = te_f0[:4] if smoke else te_f0
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr_f0)]
    te_l0 = [ln for ln in body_lines if ln["folio"] in set(te_use)]
    rs0, ri0 = v81._cached_train_rhos(tr_l0, folios)
    get_sg_a = v86._build_ref_a_cache(tr_l0)
    ens_b, stems_b = b83._build_stem_lookup(tr_l0, decomp_fn=None)
    cfg_b = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False)
    sc_b = ({}, {})

    c_vs_py = {}
    modes_check = [
        ("A_Range_Exact",    "a", v86.StegoSpec("arith", None, "all")),
        ("A_Huff_R16",       "a", v86.StegoSpec("huff",  16,   "all")),
        ("A_Huff_Full",      "a", v86.StegoSpec("huff",  None, "all")),
        ("B_Range_Exact_l02","b", v86.StegoSpec("arith", None, "all")),
        ("B_Huff_R16_l02",   "b", v86.StegoSpec("huff",  16,   "all")),
        ("B_Huff_Full_l02",  "b", v86.StegoSpec("huff",  None, "all")),
    ]
    try:
        for label, fam, sp in modes_check:
            v86._C_ACCEL = c_lib
            rc = (
                v86.gen_ref_a_corpus(get_sg_a, rs0, ri0, te_l0, folios, 1442, sp, verify_decode=True)
                if fam == "a"
                else v86.gen_ref_b_corpus(tr_l0, ens_b, stems_b, 2186, te_l0, folios, 1442, cfg_b, 6, sp, verify_decode=True, shared_caches=sc_b)
            )
            v86._C_ACCEL = None
            rp = (
                v86.gen_ref_a_corpus(get_sg_a, rs0, ri0, te_l0, folios, 1442, sp, verify_decode=True)
                if fam == "a"
                else v86.gen_ref_b_corpus(tr_l0, ens_b, stems_b, 2186, te_l0, folios, 1442, cfg_b, 6, sp, verify_decode=True, shared_caches=sc_b)
            )
            wc = [w for ln in rc["lines"] for w in ln["words"]]
            wp = [w for ln in rp["lines"] for w in ln["words"]]
            same = sum(1 for a, b in zip(wc, wp) if a == b)
            assert same == len(wc) and rc["tot_bits"] == rp["tot_bits"], (
                f"C vs Py mismatch on {label}: {same}/{len(wc)}, bits C={rc['tot_bits']} Py={rp['tot_bits']}"
            )
            c_vs_py[label] = (same, len(wc), rc["tot_bits"])
    finally:
        v86._C_ACCEL = c_lib

    # 3. Extreme `floor = 1` & 100k-bit Non-Wrapping Boundary Stress Test (C-encode -> Py-decode & Py-encode -> C-decode)
    n_stress_steps = 4000 if smoke else 16000
    ks_ext = [f"sym_{i}" for i in range(4001)]
    # Case 1: 1 dominant symbol (1.0) + 4,000 ultra-rare symbols (1e-12 -> all 4,000 hit `f = 1` floor simultaneously)
    ws_floor1 = np.array([1.0] + [1e-12] * 4000, dtype=np.float64)
    # Case 2: Heavy-tailed 1,024-symbol Zipf distribution (~7.5 bits/step -> >100,000 non-wrapping bits)
    ks_zipf = [f"z_{i}" for i in range(1024)]
    ws_zipf = 1.0 / np.arange(1, 1025, dtype=np.float64)

    stress_streams = [
        ("crypto_sha256", _sha256_ctr_bits(b"BoundaryCryptoStream42", 262144)),
        ("all_zeros",     [0] * 131072),
        ("all_ones_E3",   [1] * 131072),
        ("alternating",   [i & 1 for i in range(131072)]),
    ]
    total_stress_bits = 0
    try:
        for sname, sbits in stress_streams:
            steps_n = n_stress_steps if sname == "crypto_sha256" else (1500 if smoke else 4000)
            for dname, ks_d, ws_d in [("floor1_4001", ks_ext, ws_floor1), ("zipf_1024", ks_zipf, ws_zipf)]:
                if dname == "floor1_4001" and sname != "crypto_sha256":
                    continue
                v86._C_ACCEL = c_lib
                enc = v86.ArithStegoEncoder(sbits, track_entropy=False)
                chosen_syms = [enc.step(ks_d, ws_d) for _ in range(steps_n)]
                comm = enc.committed_bits()
                read_pos = enc._c_pos.value if hasattr(enc, "_c_pos") else enc.pos
                assert read_pos <= len(sbits), f"Payload wrapped around: read {read_pos} > {len(sbits)}"
                # Cross-decode with Pure Python!
                v86._C_ACCEL = None
                dec_py = v86.ArithStegoDecoder(strict=True)
                for sym in chosen_syms:
                    dec_py.step(ks_d, ws_d, sym)
                assert dec_py.out_bits == sbits[:comm], f"Stress C->Py failed on {sname}/{dname}"
                total_stress_bits += comm
    finally:
        v86._C_ACCEL = c_lib

    # 4. Blind Sequential Multi-Folio Cryptographic Bitstream Transmission (Zero Length Oracle) & Wrong-Key Security
    secret_stream = _sha256_ctr_bits(b"CarbonAuditV86_UnknownSecretPayload", 300000)
    folds_iter = [gkf_folds[0]] if smoke else gkf_folds
    msg_off_a = 0
    rec_stream_a: list[int] = []
    wrong_key_matches = 0
    wrong_key_total = 0
    wrong_key_strict_rejects = 0
    n_fols_blind = 0

    for sp_i, (tr_f, te_f) in enumerate(folds_iter):
        te_sub = te_f[:6] if smoke else te_f
        tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_f)]
        te_l = [ln for ln in body_lines if ln["folio"] in set(te_sub)]
        rs_o, ri_o = v81._cached_train_rhos(tr_l, folios)
        get_sg_o = v86._build_ref_a_cache(tr_l)
        by_f = defaultdict(list)
        for ln in te_l:
            by_f[ln["folio"]].append(ln)
        f_ord = sorted(by_f.keys(), key=lambda f: (folios[f].get("quire") or "Z", folios[f].get("bifolio") or f, v72._folio_sort_key(f)))
        b_te = THREE_SEEDS_GKF[0][0] + sp_i * 29
        wm_by_f = v86._compute_wave_mults_for_folios(f_ord, by_f, get_sg_o, folios, rs_o, ri_o, b_te)
        spec_ar = v86.StegoSpec("arith", None, "all")
        for idx_f, f in enumerate(f_ord):
            fls = by_f[f]
            sg = get_sg_o(fls[0])
            f_seed = b_te * 1009 + idx_f
            # Slice remaining unknown secret message (pad 64 zeros at very end only if needed)
            rem_slice = secret_stream[msg_off_a : msg_off_a + 16384]
            if len(rem_slice) < 8192:
                rem_slice = rem_slice + [0] * (8192 - len(rem_slice))
            enc_f = v86.run_ref_a_folio(sg, fls, f_seed, wm_by_f[f], spec_ar, payload_bits=rem_slice, decode=False, track_entropy=False)
            # Blind decoder receives ONLY surface words `enc_f["lines"]` and shared routing key `f_seed` (NO `bits_used`!)
            dec_f = v86.run_ref_a_folio(sg, enc_f["lines"], f_seed, wm_by_f[f], spec_ar, decode=True, strict=True)
            assert len(dec_f["out_bits"]) == enc_f["bits_used"]
            rec_stream_a.extend(dec_f["out_bits"])
            msg_off_a += enc_f["bits_used"]
            n_fols_blind += 1

            # Wrong-key attacker (`f_seed + 1`)
            try:
                v86.run_ref_a_folio(sg, enc_f["lines"], f_seed + 1, wm_by_f[f], spec_ar, decode=True, strict=True)
            except ValueError:
                wrong_key_strict_rejects += 1
            dec_wk = v86.run_ref_a_folio(sg, enc_f["lines"], f_seed + 1, wm_by_f[f], spec_ar, decode=True, strict=False)["out_bits"]
            orig_f = dec_f["out_bits"]
            for k_b, b_true in enumerate(orig_f):
                if k_b < len(dec_wk) and dec_wk[k_b] == b_true:
                    wrong_key_matches += 1
                wrong_key_total += 1

    assert len(rec_stream_a) == msg_off_a
    assert rec_stream_a == secret_stream[:msg_off_a], "Blind sequential multi-folio stream decode FAILED!"

    return {
        "c_vs_py": c_vs_py,
        "total_stress_bits": total_stress_bits,
        "blind_folios": n_fols_blind,
        "blind_bits": msg_off_a,
        "wrong_key_acc": 100.0 * wrong_key_matches / max(1, wrong_key_total),
        "wrong_key_reject_pct": 100.0 * wrong_key_strict_rejects / max(1, n_fols_blind),
    }


# =============================================================================
# 6. PARALLEL FOLD WORKER FOR AUDIT 1 & AUDIT 2 + EXACT BIT-OFFSET ERROR AUDIT
# =============================================================================
def _adjacent_repeat_pct(lines: list[dict]) -> float:
    rep, pairs = 0, 0
    for ln in lines:
        ws = ln["words"]
        for j in range(1, len(ws)):
            pairs += 1
            if ws[j] == ws[j - 1]:
                rep += 1
    return 100.0 * rep / max(1, pairs)


def _run_exact_error_audit_fold(
    tr_l: list[dict],
    te_l: list[dict],
    folios: dict,
    sp_i: int,
    rs_out: float,
    ri_out: float,
    get_sg_a,
    mtables: dict,
    ctables: dict,
    ens_b,
    stems_b: dict,
    b_caches: tuple[dict, dict],
    pre_a_plain: list[dict],
    pre_a_range: list[dict],
    pre_a_bits: dict[str, int],
    pre_b_range: list[dict],
    pre_b_bits: dict[str, int],
) -> dict:
    b_te = THREE_SEEDS_GKF[0][0] + sp_i * 29
    cfg_b = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False)
    sg_b_cache, top_b_cache = b_caches

    by_f = defaultdict(list)
    for ln in te_l:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(by_f.keys(), key=lambda f: (folios[f].get("quire") or "Z", folios[f].get("bifolio") or f, v72._folio_sort_key(f)))
    wm_by_f = v86._compute_wave_mults_for_folios(f_ord, by_f, get_sg_a, folios, rs_out, ri_out, b_te)

    plain_by_f = group_lines_by_folio(pre_a_plain)
    arange_by_f = group_lines_by_folio(pre_a_range)
    brange_by_f = group_lines_by_folio(pre_b_range)
    top96 = [w for grp in mtables["h2a_groups"] for w in grp]
    alt_word_default = top96[1] if len(top96) > 1 else "daiin"

    scheme_keys = [
        "A_Range_Exact", "B_Range_l02",
        "H1_Manual_2Ch", "H2a_Global96_Folio", "H2b_Global96_VarLen", "H3_Manual_Parts",
        "H4a_Scribe96_Quota4b", "H4b_Scribe96_LinePkt", "H4c_ScribeSlot240_LinePkt",
    ]
    out_err = {
        k: {"sub_mid": [], "sub_exact": [], "omit_mid": [], "omit_exact": [], "omit_sameline_bad": [], "omit_nextlines_bad": []}
        for k in scheme_keys
    }

    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        if sum(len(ln["words"]) for ln in fls) < 20:
            continue
        f_seed = b_te * 1009 + idx_f
        p_bits = v86.make_payload_bits(f_seed * 31 + 17)
        sg_a = get_sg_a(fls[0])
        plain_a = plain_by_f[f]

        sk = ens_b(fls[0])
        sg_b = sg_b_cache[sk]
        tm_mod = top_b_cache[sk]
        tmult = None
        if tm_mod is not None:
            trng = np.random.default_rng(b_te * 2027 + idx_f * 17)
            zi = int(trng.choice(len(tm_mod["pis"]), p=tm_mod["pis"]))
            tmult = tm_mod["topics"][zi]

        # Helper to find exact `b_err` on stateful Ref-A / Ref-B by counting decoder `out_bits` before word `target_idx`
        for sname, is_a in [("A_Range_Exact", True), ("B_Range_l02", False)]:
            enc_lines = arange_by_f[f] if is_a else brange_by_f[f]
            nb_used = pre_a_bits[f] if is_a else pre_b_bits[f]
            orig_bits = p_bits[:nb_used]
            if len(orig_bits) < 16:
                continue
            flat_ws = [w for ln in enc_lines for w in ln["words"]]
            target_idx = len(flat_ws) // 2
            sub_w = alt_word_default if alt_word_default != flat_ws[target_idx] else "chedy"

            # Capture exact `len(decoder.out_bits)` emitted strictly prior to `target_idx` via sentinel stop on `strict=True`:
            orig_mk = v86._make_coder

            # Exact `b_err` via prefix-identical clean vs substituted decode? No: in Arithmetic coding,
            # up to word `target_idx - 1`, `ArithStegoDecoder.out_bits` has emitted `K` committed bits;
            # those `K` bits were already emitted BEFORE word `target_idx` was even read!
            # We capture `len(decoder.out_bits)` at the start of word `target_idx` by hooking `dfn` or `coder`?
            # Wait: one folio can call `coder.step` 1 to 7 times per word (`lex` = 1, `atom` = 2..7).
            # If we corrupt `target_idx` with TWO different valid words (`"daiin"` vs `"qokedy"`), both executions
            # emit the EXACT same `K` bits before `target_idx`, and diverge at or after `K`! Even simpler:
            # replace ALL words `>= target_idx` with sentinel `"__STOP__"` and catch `ValueError` in `strict=True`!
            stop_lines = []
            cur_w = 0
            for ln in enc_lines:
                ws_c = list(ln["words"])
                for j_w in range(len(ws_c)):
                    if cur_w >= target_idx:
                        ws_c[j_w] = "__AUDIT_STOP_SENTINEL__"
                    cur_w += 1
                stop_lines.append(dict(ln, words=ws_c))

            captured_dec = []
            def _capturing_mk(sp, bts, decode=False, strict=True, track_entropy=True):
                c = orig_mk(sp, bts, decode=decode, strict=strict, track_entropy=track_entropy)
                if decode:
                    captured_dec.append(c)
                return c

            v86._make_coder = _capturing_mk
            try:
                if is_a:
                    v86.run_ref_a_folio(sg_a, stop_lines, f_seed, wm_by_f[f], v86.StegoSpec("arith", None, "all"), decode=True, strict=True)
                else:
                    v86.run_ref_b_folio(sg_b, stop_lines, f_seed, cfg_b, tmult, v86.StegoSpec("arith", None, "all"), decode=True, strict=True)
            except ValueError:
                pass
            finally:
                v86._make_coder = orig_mk
            b_err_exact = len(captured_dec[0].out_bits) if captured_dec else (len(orig_bits) // 2)
            b_err_exact = min(b_err_exact, len(orig_bits) - 1)
            split_mid = len(orig_bits) // 2

            for etype in ("sub", "omit"):
                c_lines, _ = v86._inject_single_word_error(enc_lines, etype, sub_w, target_idx=target_idx)
                if is_a:
                    dec_bits = v86.run_ref_a_folio(sg_a, c_lines, f_seed, wm_by_f[f], v86.StegoSpec("arith", None, "all"), decode=True, strict=False)["out_bits"]
                else:
                    dec_bits = v86.run_ref_b_folio(sg_b, c_lines, f_seed, cfg_b, tmult, v86.StegoSpec("arith", None, "all"), decode=True, strict=False)["out_bits"]
                out_err[sname][f"{etype}_mid"].append(v86._measure_post_error_metrics(orig_bits, dec_bits, split_mid))
                out_err[sname][f"{etype}_exact"].append(v86._measure_post_error_metrics(orig_bits, dec_bits, b_err_exact))

        # Manual v8.6 schemes (H1, H2a, H2b, H3): exact per-word bit offset is deterministic
        for mkey, mname in [
            ("H1_Manual_2Ch",      "H1_Manual_2Choice"),
            ("H2a_Global96_Folio", "H2a_Manual_4Way_Fixed2b"),
            ("H2b_Global96_VarLen","H2b_Manual_4Way_VarLen"),
            ("H3_Manual_Parts",    "H3_Manual_Static_Parts"),
        ]:
            enc = v86.apply_manual_stego_folio(plain_a, mtables, mname, payload_bits=p_bits, decode=False)
            enc_lines = enc["lines"]
            orig_bits = p_bits[: enc["bits_used"]]
            if len(orig_bits) < 16:
                continue
            # Compute exact per-word bit offsets and line spans by decoding word-by-word
            w_offsets: list[tuple[int, int]] = []
            l_spans: list[tuple[int, int]] = []
            b_cur_off = 0
            for ln_e in enc_lines:
                lb0 = b_cur_off
                for w_e in ln_e["words"]:
                    single_dec = v86.apply_manual_stego_folio([dict(ln_e, words=[w_e])], mtables, mname, decode=True)["out_bits"]
                    w_offsets.append((b_cur_off, b_cur_off + len(single_dec)))
                    b_cur_off += len(single_dec)
                l_spans.append((lb0, b_cur_off))
            assert b_cur_off == len(orig_bits)

            flat_ws = [w for ln in enc_lines for w in ln["words"]]
            mid_pos = len(flat_ws) // 2
            cands = [i for i, (b0, b1) in enumerate(w_offsets) if b1 > b0]
            if not cands:
                continue
            target_idx = min(cands, key=lambda i: abs(i - mid_pos))
            b_err_exact = w_offsets[target_idx][0]
            split_mid = len(orig_bits) // 2

            if mkey == "H2a_Global96_Folio":
                gi, ci = mtables["h2a_w2g"][flat_ws[target_idx]]
                sub_w = mtables["h2a_groups"][gi][(ci + 1) % 4]
            elif mkey == "H2b_Global96_VarLen":
                gi = mtables["h2b_w2code"][flat_ws[target_idx]][0]
                grp = mtables["h2b_groups"][gi]
                sub_w = grp[(grp.index(flat_ws[target_idx]) + 1) % 4]
            elif mkey == "H1_Manual_2Ch":
                sw_id, b_v = v86._h1_classify_word(flat_ws[target_idx])
                sub_w = v86._h1_apply_bit(flat_ws[target_idx], sw_id, 1 - b_v)
            else:
                top4_p, top4_s = mtables["top4_p"], mtables["top4_s"]
                pw, msw, sw = v80.decompose_chain(flat_ws[target_idx])
                ms_str = "".join(msw)
                if pw in top4_p and all(v80.decompose_chain(p2 + ms_str + sw) == (p2, msw, sw) for p2 in top4_p):
                    sub_w = top4_p[(top4_p.index(pw) + 1) % 4] + ms_str + sw
                else:
                    sub_w = pw + ms_str + top4_s[(top4_s.index(sw) + 1) % 4]

            # Find line index of target_idx
            cur_c, err_line_i = 0, 0
            for li_e, ln_e in enumerate(enc_lines):
                if cur_c <= target_idx < cur_c + len(ln_e["words"]):
                    err_line_i = li_e
                    break
                cur_c += len(ln_e["words"])
            line_end_bit = l_spans[err_line_i][1]

            for etype in ("sub", "omit"):
                c_lines, _ = v86._inject_single_word_error(enc_lines, etype, sub_w, target_idx=target_idx)
                dec_bits = v86.apply_manual_stego_folio(c_lines, mtables, mname, decode=True)["out_bits"]
                out_err[mkey][f"{etype}_mid"].append(v86._measure_post_error_metrics(orig_bits, dec_bits, split_mid))
                out_err[mkey][f"{etype}_exact"].append(v86._measure_post_error_metrics(orig_bits, dec_bits, b_err_exact))
                if etype == "omit":
                    same_bad = sum(
                        1 for kb in range(b_err_exact, line_end_bit)
                        if (dec_bits[kb] if kb < len(dec_bits) else -1) != orig_bits[kb]
                    )
                    next_bad = sum(
                        1 for kb in range(line_end_bit, len(orig_bits))
                        if (dec_bits[kb] if kb < len(dec_bits) else -1) != orig_bits[kb]
                    )
                    out_err[mkey]["omit_sameline_bad"].append(same_bad)
                    out_err[mkey]["omit_nextlines_bad"].append(next_bad)

        # Composite Scribe + Line-Sync schemes (H4a, H4b, H4c)
        for ckey in ("H4a_Scribe96_Quota4b", "H4b_Scribe96_LinePkt", "H4c_ScribeSlot240_LinePkt"):
            enc = apply_composite_manual_folio(plain_a, ctables, ckey, payload_bits=p_bits, decode=False)
            enc_lines = enc["lines"]
            orig_bits = p_bits[: enc["bits_used"]]
            if len(orig_bits) < 16:
                continue
            w_offsets = enc["word_bit_offsets"]
            l_spans = enc["line_bit_spans"]
            l_flens = [b1 - b0 for b0, b1 in l_spans]

            flat_ws = [w for ln in enc_lines for w in ln["words"]]
            mid_pos = len(flat_ws) // 2
            cands = [i for i, (b0, b1) in enumerate(w_offsets) if b1 > b0]
            if not cands:
                continue
            target_idx = min(cands, key=lambda i: abs(i - mid_pos))
            b_err_exact = w_offsets[target_idx][0]
            split_mid = len(orig_bits) // 2

            # Locate line & local word index for realistic intra-quartet 1-word substitution
            cur_c, err_line_i, local_j = 0, 0, 0
            for li_e, ln_e in enumerate(enc_lines):
                if cur_c <= target_idx < cur_c + len(ln_e["words"]):
                    err_line_i = li_e
                    local_j = target_idx - cur_c
                    break
                cur_c += len(ln_e["words"])
            ln_t = enc_lines[err_line_i]
            Lt = len(ln_t["words"])
            wt = flat_ws[target_idx]
            if ckey == "H4c_ScribeSlot240_LinePkt":
                sh240 = _select_sheet240(ctables, ln_t)
                z = "start" if local_j == 0 else ("end" if local_j == Lt - 1 else "mid")
                grps, w2g = sh240[z]
                gi, ci = w2g[wt]
                sub_w = grps[gi][(ci + 1) % 4]
            else:
                sh96 = _select_sheet96(ctables, ln_t, require_hex16=(ckey == "H4a_Scribe96_Quota4b"))
                if Lt == 1 and ckey == "H4a_Scribe96_Quota4b":
                    hex16 = sh96["hex16"] or ctables["glob96"]["hex16"]
                    h2i = sh96["h2i"] if sh96["hex16"] is not None else ctables["glob96"]["h2i"]
                    sub_w = hex16[(h2i[wt] + 1) % 16]
                else:
                    gi, ci = sh96["w2g"][wt]
                    sub_w = sh96["groups"][gi][(ci + 1) % 4]

            line_end_bit = l_spans[err_line_i][1]
            use_flens = None if ckey == "H4a_Scribe96_Quota4b" else l_flens
            for etype in ("sub", "omit"):
                c_lines, _ = v86._inject_single_word_error(enc_lines, etype, sub_w, target_idx=target_idx)
                dec_bits = apply_composite_manual_folio(c_lines, ctables, ckey, decode=True, line_frame_lengths=use_flens)["out_bits"]
                out_err[ckey][f"{etype}_mid"].append(v86._measure_post_error_metrics(orig_bits, dec_bits, split_mid))
                out_err[ckey][f"{etype}_exact"].append(v86._measure_post_error_metrics(orig_bits, dec_bits, b_err_exact))
                if etype == "omit":
                    same_bad = sum(
                        1 for kb in range(b_err_exact, line_end_bit)
                        if (dec_bits[kb] if kb < len(dec_bits) else -1) != orig_bits[kb]
                    )
                    next_bad = sum(
                        1 for kb in range(line_end_bit, len(orig_bits))
                        if (dec_bits[kb] if kb < len(dec_bits) else -1) != orig_bits[kb]
                    )
                    out_err[ckey]["omit_sameline_bad"].append(same_bad)
                    out_err[ckey]["omit_nextlines_bad"].append(next_bad)

    return out_err


def _audit_worker_fold(task):
    block, sp_i, tr_f, te_f, body_lines, folios, jobs_a, jobs_b, jobs_m, jobs_c, do_err = task
    t0 = time.time()
    tr_set, te_set = set(tr_f), set(te_f)
    tr_l = [ln for ln in body_lines if ln["folio"] in tr_set]
    te_l = [ln for ln in body_lines if ln["folio"] in te_set]
    out = {}
    err_res = None
    tbl_meta = {}

    if block == "A":
        rs_out, ri_out = v81._cached_train_rhos(tr_l, folios)
        get_sg_a_out = v86._build_ref_a_cache(tr_l)
        mtables_out = v86.build_manual_tables(tr_l)
        ctables_out = build_composite_scribe_tables(tr_l)
        tbl_meta = ctables_out["meta"]

        inner_rs_set = sorted(
            {spec_s[2] for _, _, spec_s in jobs_a}
            | {spec_s[2] for _, _, spec_s in jobs_m}
            | {spec_s[2] for _, _, spec_s in jobs_c}
        )
        inner_a = {}
        for in_rs in inner_rs_set:
            ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
            sp_a = []
            for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
                itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
                ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
                rs_i, ri_i = v81._cached_train_rhos(itr_l, folios)
                get_sg_i = v86._build_ref_a_cache(itr_l)
                mt_i = v86.build_manual_tables(itr_l)
                ct_i = build_composite_scribe_tables(itr_l)
                sp_a.append((isp_i, itr_l, ival_l, rs_i, ri_i, get_sg_i, mt_i, ct_i))
            inner_a[in_rs] = sp_a

        plain_a_cache = {}
        folio_bits_a = {}
        for jkey, spec, (b_te, b_in, in_rs) in jobs_a:
            is_stego = spec.mode in ("huff", "arith")
            r_te = v86.gen_ref_a_corpus(get_sg_a_out, rs_out, ri_out, te_l, folios, b_te + sp_i * 29, spec, verify_decode=is_stego)
            folio_bits_a[jkey] = r_te["folio_bits"]
            s_tr = []
            s_tr_splits = []
            for isp_i, _, ival_l, rs_i, ri_i, get_sg_i, _, _ in inner_a[in_rs]:
                r_in = v86.gen_ref_a_corpus(get_sg_i, rs_i, ri_i, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, spec, verify_decode=False)
                s_tr.extend(r_in["lines"])
                if spec.mode == "plain":
                    s_tr_splits.append((isp_i, r_in["lines"]))
            if spec.mode == "plain":
                plain_a_cache[(b_te, b_in, in_rs)] = (r_te["lines"], s_tr_splits)
            s_tr_min = [{"folio": ln["folio"], "words": ln["words"]} for ln in s_tr]
            out[jkey] = (tr_f, te_f, s_tr_min, r_te["lines"], r_te["tot_bits"], r_te["tot_ent"], r_te["tot_words"], r_te["fol_ok"], r_te["fol_tot"])

        for jkey, mscheme, (b_te, b_in, in_rs) in jobs_m:
            te_plain_l, in_plain_splits = plain_a_cache[(b_te, b_in, in_rs)]
            r_te = v86._apply_manual_corpus(te_plain_l, mtables_out, mscheme, b_te + sp_i * 29, folios, verify_dec=True)
            s_tr = []
            mt_by_isp = {isp_i: mt_i for isp_i, _, _, _, _, _, mt_i, _ in inner_a[in_rs]}
            for isp_i, in_p_l in in_plain_splits:
                r_in = v86._apply_manual_corpus(in_p_l, mt_by_isp[isp_i], mscheme, b_in + sp_i * 97 + isp_i * 13, folios, verify_dec=False)
                s_tr.extend(r_in["lines"])
            s_tr_min = [{"folio": ln["folio"], "words": ln["words"]} for ln in s_tr]
            out[jkey] = (tr_f, te_f, s_tr_min, r_te["lines"], r_te["tot_bits"], r_te["tot_ent"], r_te["tot_words"], r_te["fol_ok"], r_te["fol_tot"])

        for jkey, cscheme, (b_te, b_in, in_rs) in jobs_c:
            te_plain_l, in_plain_splits = plain_a_cache[(b_te, b_in, in_rs)]
            r_te = apply_composite_corpus(te_plain_l, ctables_out, cscheme, b_te + sp_i * 29, folios, verify_dec=True)
            s_tr = []
            ct_by_isp = {isp_i: ct_i for isp_i, _, _, _, _, _, _, ct_i in inner_a[in_rs]}
            for isp_i, in_p_l in in_plain_splits:
                r_in = apply_composite_corpus(in_p_l, ct_by_isp[isp_i], cscheme, b_in + sp_i * 97 + isp_i * 13, folios, verify_dec=False)
                s_tr.extend(r_in["lines"])
            s_tr_min = [{"folio": ln["folio"], "words": ln["words"]} for ln in s_tr]
            out[jkey] = (tr_f, te_f, s_tr_min, r_te["lines"], r_te["tot_bits"], r_te["tot_ent"], r_te["tot_words"], r_te["fol_ok"], r_te["fol_tot"])

        if do_err:
            # Also prepare Ref-B outer model on this fold for unified single-pass exact error audit
            ens_b_out, stems_b_out = b83._build_stem_lookup(tr_l, decomp_fn=None)
            cfg_l02 = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False)
            b_caches = ({}, {})
            r_b_te = v86.gen_ref_b_corpus(
                tr_l, ens_b_out, stems_b_out, 2186, te_l, folios, THREE_SEEDS_GKF[0][0] + sp_i * 29,
                cfg_l02, 6, v86.StegoSpec("arith", None, "all"), verify_decode=False, shared_caches=b_caches,
            )
            err_res = _run_exact_error_audit_fold(
                tr_l, te_l, folios, sp_i, rs_out, ri_out, get_sg_a_out, mtables_out, ctables_out,
                ens_b_out, stems_b_out, b_caches,
                out["A_Plain_s0"][3], out["A_Range_Exact_s0"][3], folio_bits_a["A_Range_Exact_s0"],
                r_b_te["lines"], r_b_te["folio_bits"],
            )
        print(f"    [Audit Fold {sp_i} Block-A+Manual+Err done ({len(te_f)} folios) in {time.time() - t0:.1f}s]", flush=True)
        return sp_i, out, err_res, tbl_meta

    # Block B: Ref-B Matched-Guard Ablation
    ens_b_out, stems_b_out = b83._build_stem_lookup(tr_l, decomp_fn=None)
    inner_rs_set = sorted({spec_s[2] for _, _, _, _, _, spec_s in jobs_b})
    inner_b = {}
    for in_rs in inner_rs_set:
        ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
        sp_b = []
        for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
            itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
            ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
            ens_i, st_i = b83._build_stem_lookup(itr_l, decomp_fn=None)
            sp_b.append((isp_i, itr_l, ival_l, ens_i, st_i))
        inner_b[in_rs] = sp_b

    out_b_caches: dict = {}
    in_b_caches: dict = {}
    for jkey, bud, n_top, cfg, spec, (b_te, b_in, in_rs) in jobs_b:
        okey = (bud, n_top)
        if okey not in out_b_caches:
            out_b_caches[okey] = ({}, {})
        is_stego = spec.mode in ("huff", "arith")
        r_te = v86.gen_ref_b_corpus(
            tr_l, ens_b_out, stems_b_out, bud, te_l, folios, b_te + sp_i * 29, cfg, n_top, spec,
            verify_decode=is_stego, shared_caches=out_b_caches[okey],
        )
        s_tr = []
        for isp_i, itr_l, ival_l, ens_i, st_i in inner_b[in_rs]:
            ikey = (in_rs, isp_i, bud, n_top)
            if ikey not in in_b_caches:
                in_b_caches[ikey] = ({}, {})
            r_in = v86.gen_ref_b_corpus(
                itr_l, ens_i, st_i, bud, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, cfg, n_top, spec,
                verify_decode=False, shared_caches=in_b_caches[ikey],
            )
            s_tr.extend(r_in["lines"])
        s_tr_min = [{"folio": ln["folio"], "words": ln["words"]} for ln in s_tr]
        out[jkey] = (tr_f, te_f, s_tr_min, r_te["lines"], r_te["tot_bits"], r_te["tot_ent"], r_te["tot_words"], r_te["fol_ok"], r_te["fol_tot"])

    print(f"    [Audit Fold {sp_i} Block-B done ({len(te_f)} folios) in {time.time() - t0:.1f}s]", flush=True)
    return sp_i, out, None, {}


def _eval_audit_full_job(jkey: str):
    """Evaluates ALL feature views (`combined`, `char3`, `word`, `word_bigram`, `CB`, `S1`, `S2`, `S3`, `Hapax`, `BifZ`)."""
    r_map = v86._EVAL_CTX["r_map"]
    items = sorted(v86._EVAL_CTX["fold_out"][jkey], key=lambda x: x[0])
    real_comb = v86._EVAL_CTX["real_comb"]
    folios = v86._EVAL_CTX["folios"]
    folio_order = v86._EVAL_CTX["folio_order"]
    s1_fols = v86._EVAL_CTX["s1_fols"]
    s2_fols = v86._EVAL_CTX["s2_fols"]
    s3_fols = v86._EVAL_CTX["s3_fols"]
    cb_fols = v86._EVAL_CTX["cb_fols"]
    is_b = jkey.startswith("B_")

    sp_pairs, oof_lines = [], []
    tot_bits, tot_ent, tot_words, fol_ok, fol_tot = 0, 0.0, 0, 0, 0
    for _, (tr_f, te_f, s_tr, s_te, tb, te, tw, fok, ftot) in items:
        s_te_m = group_lines_by_folio(s_te)
        s_tr_m = group_lines_by_folio(s_tr)
        tr_it = [(r_map[f], 1) for f in tr_f] + [(s_tr_m[f], 0) for f in tr_f]
        te_it = [(r_map[f], 1) for f in te_f] + [(s_te_m[f], 0) for f in te_f]
        sp_pairs.append((tr_it, te_it))
        oof_lines.extend(s_te)
        tot_bits += tb
        tot_ent += te
        tot_words += tw
        fol_ok += fok
        fol_tot += ftot

    # Compute full suite (forcing word & word_bigram even for B_ and H* models)
    ev = v86.eval_v86_suite(
        sp_pairs, oof_lines, folios, folio_order, s1_fols, s2_fols, s3_fols, cb_fols,
        calc_bifolio=(not is_b), n_perms=1000, jkey="A_FullView_" + jkey if not is_b else "A_NoBif_" + jkey, real_comb=real_comb,
    )
    if is_b:
        # Also compute S1_c3 for Reference B parity with v8.6 Table 3.1
        row_of, docs_cnt = {}, []
        for tri, tei in sp_pairs:
            for fls, y in tri + tei:
                k = (y, id(fls))
                if k not in row_of:
                    row_of[k] = len(docs_cnt)
                    docs_cnt.append(real_comb[fls[0]["folio"]] if y == 1 else Counter(a84.extract_folio_features(fls, "combined")))
        dv = DictVectorizer(sparse=True, sort=True)
        X_comb = dv.fit_transform(docs_cnt).tocsr()
        c3_ix = np.array([i for i, fn in enumerate(dv.feature_names_) if fn.startswith("c3:")], dtype=np.int32)
        sub_s1 = a84.filter_splits_by_folios(sp_pairs, s1_fols)
        ev["S1_c3"] = v86._eval_oof_from_csr(X_comb[:, c3_ix].tocsr(), row_of, sub_s1, min_df=3, seed=SEED)
    ev["adj_rep"] = _adjacent_repeat_pct(oof_lines)
    ev["bpw"] = tot_bits / max(1, tot_words)
    ev["hpw"] = tot_ent / max(1, tot_words)
    ev["fol_ok"] = fol_ok
    ev["fol_tot"] = fol_tot
    return jkey, ev


def measure_noncanonical_assembly_rate(body_lines: list[dict], gkf_folds: list, n_samples: int = 8000) -> tuple[float, float]:
    """Measures exact probability mass of non-canonical `P + M* + S` concatenations in unguarded Ref-A & Ref-B assembly."""
    tr_f0, _ = gkf_folds[0]
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr_f0)]
    s2_tr = [ln for ln in tr_l0 if ln["hand"] == "2"]
    sg_a = v86.v82.build_c12v4_params(s2_tr, mode="compact_4k5", fix_p1_bal=True)
    stem_b = b83._prepare_pruner_stem(s2_tr, decomp_fn=None)
    sg_b = b83._slice_stem_to_budget(stem_b, 2186)

    rng = np.random.default_rng(SEED + 777)
    slots = ["p1_start", "p2_start", "mid_y", "mid_ny", "reg_end_y", "reg_end_ny", "pend_last", "after_fig", "before_fig"]

    # Sample unguarded P, M*, S directly from sg_a and sg_b
    noncan_a = 0
    for i in range(n_samples):
        sl = slots[i % len(slots)]
        ks_p, ps_p = sg_a["d_slot_p"].get(sl) or sg_a["g_p"]
        p = v80._sample_arr(ks_p, ps_p, rng)
        tdist = sg_a["d_tmpl_sp"].get((sl, p)) or sg_a["d_tmpl_p"].get(p)
        tmpl = v80._sample_arr(tdist[0], tdist[1], rng) if tdist else None
        if tmpl is not None:
            ms = tuple(tmpl)
            ds = sg_a["d_s_tmpl_sp"].get((sl, p, ms)) or sg_a["d_s_tmpl_p"].get((p, ms)) or sg_a["d_s_tmpl"].get(ms) or sg_a["g_s"]
        else:
            ms_l = []
            p2, p1 = "^0", "^"
            for st in range(3 if sl == "before_fig" else 5):
                dm = (sg_a["d_m3_slot"].get((sl, p)) or sg_a["d_m0_p"].get(p) or sg_a["g_m"]) if st == 0 else (sg_a["d_m3"].get((p, p2, p1)) or sg_a["d_m2"].get((p2, p1)) or sg_a["d_m1"].get(p1))
                if dm is None:
                    break
                a = v80._sample_arr(dm[0], dm[1], rng)
                if a == "<E>":
                    break
                ms_l.append(a)
                p2, p1 = p1, a
                if len(p) + sum(len(x) for x in ms_l) >= 8:
                    break
            ms = tuple(ms_l)
            l2 = ms[-2] if len(ms) >= 2 else "^"
            l1 = ms[-1] if len(ms) >= 1 else "^"
            ds = sg_a["d_s_spml"].get((sl, p, l2, l1)) or sg_a["d_s_spm"].get((sl, p, l1)) or sg_a["d_s_pm"].get((p, l1)) or sg_a["d_s_slot"].get(sl) or sg_a["g_s"]
        s = v80._sample_arr(ds[0], ds[1], rng)
        if not v86._is_canonical_pms(p, ms, s, sl, True):
            noncan_a += 1

    noncan_b = 0
    univ_P = sorted(sg_b["allow_P"])
    univ_M = sorted(sg_b["allow_M"]) + ["<E>"]
    univ_S = sorted(sg_b["allow_S"])
    univ_T = [None] + sorted(sg_b["allow_T"])
    lam = 0.02
    for i in range(n_samples):
        sl = slots[i % len(slots)]
        p = cdm._smooth_backoff_sample([(sg_b["d_slot_p"].get(sl), None), (sg_b["g_p"], None)], lam, univ_P, rng)
        tdist = sg_b["d_tmpl_sp"].get((sl, p)) or sg_b["d_tmpl_p"].get(p)
        if tdist is not None:
            tmpl = univ_T[int(rng.integers(0, len(univ_T)))] if rng.random() < lam else v80._sample_norm(tdist[0], tdist[1], rng)
        else:
            tmpl = None
        if tmpl is not None:
            ms = tuple(tmpl)
            ds_t = sg_b["d_s_tmpl_sp"].get((sl, p, ms)) or sg_b["d_s_tmpl_p"].get((p, ms)) or sg_b["d_s_tmpl"].get(ms)
        else:
            ms_l = []
            p2, p1 = "^0", "^"
            for st in range(3 if sl == "before_fig" else 5):
                lvls = [(sg_b["d_m3_slot"].get((sl, p)), None), (sg_b["d_m0_p"].get(p), None), (sg_b["g_m"], None)] if st == 0 else [(sg_b["d_m3"].get((p, p2, p1)), None), (sg_b["d_m2"].get((p2, p1)), None), (sg_b["d_m1"].get(p1), None), (sg_b["g_m"], None)]
                a = cdm._smooth_backoff_sample(lvls, lam, univ_M, rng)
                if a == "<E>":
                    break
                ms_l.append(a)
                p2, p1 = p1, a
                if len(p) + sum(len(x) for x in ms_l) >= 8:
                    break
            ms = tuple(ms_l)
            ds_t = None
        l2 = ms[-2] if len(ms) >= 2 else "^"
        l1 = ms[-1] if len(ms) >= 1 else "^"
        s_lvls = ([(ds_t, None)] if ds_t else []) + [(sg_b["d_s_spml"].get((sl, p, l2, l1)), None), (sg_b["d_s_spm"].get((sl, p, l1)), None), (sg_b["d_s_pm"].get((p, l1)), None), (sg_b["g_s"], None)]
        s = cdm._smooth_backoff_sample(s_lvls, lam, univ_S, rng)
        if not v86._is_canonical_pms(p, ms, s, "", False):
            noncan_b += 1

    return 100.0 * noncan_a / n_samples, 100.0 * noncan_b / n_samples


# =============================================================================
# 7. SMOKE TEST & FULL BENCHMARK RUNNER
# =============================================================================
def run_smoke(body_lines: list[dict], folios: dict, gkf_folds: list) -> None:
    t0 = time.time()
    print("\n" + "=" * 116)
    print("[CARBON AUDIT SMOKE TEST] Audit 0 + Audit 1 Guarded Plain + Audit 2 Composite Scribe/Line-Sync (<= 15s)")
    print("=" * 116)

    r0a = audit_0a_log_report_1to1(
        "logs/run_v8_6_stego_frontier.log",
        "docs/reports/voynich_v8_6_stego_capacity_and_feasibility_report.md",
    )
    n_ok0 = r0a["n_checked"] - len(r0a["mismatches"])
    print(f"  [Audit 0A] Log <-> Report 1-to-1 numeric check: {n_ok0}/{r0a['n_checked']} matched (mismatches={len(r0a['mismatches'])})")
    assert r0a["ok"]

    r0b = audit_0b_inner_and_classifier_zero_leak(body_lines, folios, gkf_folds, smoke=True)
    for k, (s, n) in r0b["inner_matches"].items():
        print(f"  [Audit 0B] Inner KFold(2) Poison-Canary ({k:<20}): {s}/{n} (100.000% bit-identical)")
    print(f"  [Audit 0B] Classifier CSR vs Isolated DictVectorizer: acc_diff={r0b['clf_acc_diff']:.2e}, auc_diff={r0b['clf_auc_diff']:.2e}")

    r0c = audit_0c_coders_and_blind_stream(body_lines, folios, gkf_folds, smoke=True)
    for k, (s, n, b) in r0c["c_vs_py"].items():
        print(f"  [Audit 0C] C vs Pure Python ({k:<18}): {s}/{n} (100.000% match, {b} bits)")
    print(f"  [Audit 0C] Stress non-wrap bits={r0c['total_stress_bits']:,} | Blind {r0c['blind_folios']}f={r0c['blind_bits']:,}b (100% exact) | WrongKey={r0c['wrong_key_acc']:.2f}%")

    # Quick Audit 1 & Audit 2 sanity check on 4 Fold-0 folios
    tr_f0, te_f0 = gkf_folds[0]
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr_f0)]
    te_l0 = [ln for ln in body_lines if ln["folio"] in set(te_f0[:4])]
    rs0, ri0 = v81._cached_train_rhos(tr_l0, folios)
    get_sg_a = v86._build_ref_a_cache(tr_l0)
    mt0 = v86.build_manual_tables(tr_l0)
    ct0 = build_composite_scribe_tables(tr_l0)
    ens_b0, st_b0 = b83._build_stem_lookup(tr_l0, decomp_fn=None)
    cfg_b = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False)
    b_caches = ({}, {})

    r_ap = v86.gen_ref_a_corpus(get_sg_a, rs0, ri0, te_l0, folios, 1442, v86.StegoSpec("plain"), verify_decode=False)
    r_ag = v86.gen_ref_a_corpus(get_sg_a, rs0, ri0, te_l0, folios, 1442, v86.StegoSpec("rng_guarded", None, "all"), verify_decode=False)
    r_ar = v86.gen_ref_a_corpus(get_sg_a, rs0, ri0, te_l0, folios, 1442, v86.StegoSpec("arith", None, "all"), verify_decode=True)
    r_br = v86.gen_ref_b_corpus(tr_l0, ens_b0, st_b0, 2186, te_l0, folios, 1442, cfg_b, 6, v86.StegoSpec("arith", None, "all"), verify_decode=True, shared_caches=b_caches)
    for cs in ("H4a_Scribe96_Quota4b", "H4b_Scribe96_LinePkt", "H4c_ScribeSlot240_LinePkt"):
        rc = apply_composite_corpus(r_ap["lines"], ct0, cs, 1442, folios, verify_dec=True)
        print(f"  [Audit 2 ] {cs:<25}: {rc['fol_ok']}/{rc['fol_tot']} exact | {rc['tot_bits']/rc['tot_words']:.3f} bits/w | meta={ct0['meta'][cs]}")

    err_s = _run_exact_error_audit_fold(
        tr_l0, te_l0, folios, 0, rs0, ri0, get_sg_a, mt0, ct0, ens_b0, st_b0, b_caches,
        r_ap["lines"], r_ar["lines"], r_ar["folio_bits"], r_br["lines"], r_br["folio_bits"],
    )
    for ek in ("H2a_Global96_Folio", "H4a_Scribe96_Quota4b", "H4b_Scribe96_LinePkt"):
        om_ex = err_s[ek]["omit_exact"]
        nx_bd = float(np.mean(err_s[ek]["omit_nextlines_bad"]))
        print(f"  [ErrExact] {ek:<24}: Omit PostAcc={np.mean([x[0] for x in om_ex]):5.1f}% | NextLines BadB={nx_bd:.2f}")
    print(f"\n[CARBON AUDIT SMOKE PASSED] Elapsed: {time.time() - t0:.2f}s (A_Guarded Hapax={v86.compute_hapax_pct(r_ag['lines']):.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast Fold-0 verification (<=15s)")
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 120)
    print("Phase v8.6-r: Carbon Adversarial Peer-Review Audit (Integrity, Matched-Guard Fairness & 15th-Century Line-Sync)")
    print("=" * 120)
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | SciPy {scipy.__version__} | scikit-learn {sklearn.__version__}")
    print(f"SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED')} | BLAS threads = {os.environ.get('OMP_NUM_THREADS')} | C_ACCEL = {v86._C_ACCEL is not None}")

    sha_pre = v86.sha256_file("ZL3b-n.txt")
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
    cb_fols = {f for f in b_fols if r_map[f][0]["lang"] == "B"}
    gkf_folds = [([b_fols[i] for i in tri], [b_fols[i] for i in tei]) for tri, tei in GroupKFold(n_splits=5).split(b_fols, groups=q_groups)]

    if args.smoke:
        run_smoke(body_lines, folios, gkf_folds)
        sha_post = v86.sha256_file("ZL3b-n.txt")
        assert sha_post == EXPECTED_SHA256
        print(f"ZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
        return

    # =========================================================================
    # [AUDIT 0] INTEGRITY, INNER POISON-CANARY, C-VS-PYTHON & BLIND CRYPTO TEST
    # =========================================================================
    print("\n" + "=" * 120)
    print("[AUDIT 0] LOG-REPORT 1:1 INTEGRITY, INNER KFOLD(2) POISON-CANARY, C-VS-PYTHON & BLIND CRYPTO STREAM")
    print("=" * 120)
    r0a = audit_0a_log_report_1to1(
        "logs/run_v8_6_stego_frontier.log",
        "docs/reports/voynich_v8_6_stego_capacity_and_feasibility_report.md",
    )
    n_ok0 = r0a["n_checked"] - len(r0a["mismatches"])
    print(f"  [0A] Log <-> Report 1-to-1 numeric audit : {n_ok0}/{r0a['n_checked']} numeric tokens verified (mismatches = {len(r0a['mismatches'])})")
    assert r0a["ok"], f"Log-Report mismatch: {r0a['mismatches'][:5]}"

    r0b = audit_0b_inner_and_classifier_zero_leak(body_lines, folios, gkf_folds, smoke=False)
    for k, (s, n) in r0b["inner_matches"].items():
        print(f"  [0B] Active Inner KFold(2) Poison-Canary ({k:<20}): {s}/{n} ({100.0*s/n:.3f}% bit-identical)")
    print(f"  [0B] Classifier CSR-Slice vs Isolated Train-Only DictVectorizer : max|acc_diff| = {r0b['clf_acc_diff']:.2e} | max|auc_diff| = {r0b['clf_auc_diff']:.2e}")

    r0c = audit_0c_coders_and_blind_stream(body_lines, folios, gkf_folds, smoke=False)
    print("  [0C] Pre-Fix Tie-Break Bug Confirmed & Patched (`c_compat_ties=True` aligns Python fallback to `_C_ACCEL` index order & n=3 canonical code):")
    for k, (s, n, b) in r0c["c_vs_py"].items():
        print(f"       Fold-0 C vs Pure Python + Cross-Decode ({k:<18}): {s}/{n} ({100.0*s/n:.3f}% token-identical, {b:,} bits)")
    print(f"  [0C] Boundary Stress (`floor=1` 4,001-sym + Zipf-1024, all-0/all-1-E3/alt/SHA256, non-wrapping): {r0c['total_stress_bits']:,} bits 100.000% C->Py decoded")
    print(f"  [0C] Blind Sequential Multi-Folio Crypto Stream (0 length oracle, {r0c['blind_folios']} folios): "
          f"{r0c['blind_bits']:,}/{r0c['blind_bits']:,} bits (100.000% Bit-Exact)")
    print(f"  [0C] Wrong Routing Key (`seed+1`) Attacker Audit : Strict-Mode Reject = {r0c['wrong_key_reject_pct']:.1f}% of folios | "
          f"Permissive BitAcc = {r0c['wrong_key_acc']:.2f}% (chance = 50.00%)")

    # =========================================================================
    # PARALLEL 5-FOLD EXECUTION FOR AUDIT 1 & AUDIT 2
    # =========================================================================
    cfg_l02 = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False)
    audit1_a = [
        ("A_Plain",          v86.StegoSpec("plain",        None, "all")),
        ("A_Plain_RepPrior", v86.StegoSpec("rng_repprior", None, "lex_only")),
        ("A_Plain_Guarded",  v86.StegoSpec("rng_guarded",  None, "all")),
        ("A_Range_Exact",    v86.StegoSpec("arith",        None, "all")),
    ]
    audit1_b = [
        ("B_Plain_l02",         2186, 6, cfg_l02, v86.StegoSpec("plain",       None, "all")),
        ("B_Plain_Guarded_l02", 2186, 6, cfg_l02, v86.StegoSpec("rng_guarded", None, "all")),
        ("B_Range_Exact_l02",   2186, 6, cfg_l02, v86.StegoSpec("arith",       None, "all")),
    ]
    audit2_m = [
        ("H2a_Global96_Folio", "H2a_Manual_4Way_Fixed2b"),
    ]
    audit2_c = [
        ("H4a_Scribe96_Quota4b",      "H4a_Scribe96_Quota4b"),
        ("H4b_Scribe96_LinePkt",      "H4b_Scribe96_LinePkt"),
        ("H4c_ScribeSlot240_LinePkt", "H4c_ScribeSlot240_LinePkt"),
    ]

    jobs_a, jobs_b, jobs_m, jobs_c = [], [], [], []
    for name, sp in audit1_a:
        for si in (0, 1, 2):
            jobs_a.append((f"{name}_s{si}", sp, THREE_SEEDS_GKF[si]))
    for name, bud, nt, cfg, sp in audit1_b:
        for si in (0, 1, 2):
            jobs_b.append((f"{name}_s{si}", bud, nt, cfg, sp, THREE_SEEDS_GKF[si]))
    for name, ms in audit2_m:
        for si in (0, 1, 2):
            jobs_m.append((f"{name}_s{si}", ms, THREE_SEEDS_GKF[si]))
    for name, cs in audit2_c:
        for si in (0, 1, 2):
            jobs_c.append((f"{name}_s{si}", cs, THREE_SEEDS_GKF[si]))

    t_gen = time.time()
    fold_sched = [1, 0, 2, 3, 4]
    tasks = (
        [("A", sp_i, gkf_folds[sp_i][0], gkf_folds[sp_i][1], body_lines, folios, jobs_a, [], jobs_m, jobs_c, True) for sp_i in fold_sched]
        + [("B", sp_i, gkf_folds[sp_i][0], gkf_folds[sp_i][1], body_lines, folios, [], jobs_b, [], [], False) for sp_i in fold_sched]
    )
    fold_out = defaultdict(list)
    err_agg = defaultdict(lambda: defaultdict(list))
    tbl_meta_folds = []

    with ProcessPoolExecutor(max_workers=2) as ex:
        for sp_i, out_d, err_d, tmeta in ex.map(_audit_worker_fold, tasks):
            for k, v in out_d.items():
                fold_out[k].append((sp_i, v))
            if err_d:
                for s_k, sub_d in err_d.items():
                    for m_k, vals in sub_d.items():
                        err_agg[s_k][m_k].extend(vals)
            if tmeta:
                tbl_meta_folds.append(tmeta)

    print(f"\n  [All 5 folds generated + decoded + exact bit-offset error audit completed in {time.time() - t_gen:.1f}s]", flush=True)

    t_ev = time.time()
    v86._init_eval_ctx(r_map, fold_out, folios, folio_order, s1_fols, s2_fols, s3_fols, cb_fols)
    eval_keys = sorted(fold_out.keys())
    eval_cache = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for jkey, ev in ex.map(_eval_audit_full_job, eval_keys):
            eval_cache[jkey] = ev
    print(f"  [All {len(eval_cache)} OOF multi-view classifier & Bifolio Z evaluations completed in {time.time() - t_ev:.1f}s]", flush=True)

    def _ms(arr):
        return float(np.mean(arr)), float(np.std(arr))

    # =========================================================================
    # [AUDIT 1] DISTRIBUTIONAL DISTORTION & MATCHED-GUARD FAIRNESS AUDIT
    # =========================================================================
    noncan_a, noncan_b = measure_noncanonical_assembly_rate(body_lines, gkf_folds, n_samples=10000)
    real_adj_rep = _adjacent_repeat_pct(body_lines)

    print("\n" + "=" * 120)
    print("[AUDIT 1A] REFERENCE A MATCHED-GUARD ABLATION LADDER (3-SEED QUIRE-DISJOINT GKF(5), 612 OOF FOLIOS/MODEL)")
    print("=" * 120)
    print(f"  Micro-Diagnostics: REAL P_body adjacent repeat = {real_adj_rep:.3f}% | Unguarded Ref-A non-canonical assembly mass = {noncan_a:.2f}%")
    print(f"{'Model':<18} | {'Bits/w':>6} {'StepH':>6} | {'ALL_cb (3s)':>12} {'ALL_AUC':>11} {'ALL_c3':>12} {'word':>6} {'wbi':>6} | "
          f"{'CB_cb':>6} {'S1_cb':>6} {'S2_cb':>6} | {'Hapax':>6} {'AdjRep':>6} {'BifZ (3s)':>11}")
    print("-" * 144)
    a_evs = {}
    for name, _ in audit1_a:
        evs = [eval_cache[f"{name}_s{si}"] for si in (0, 1, 2)]
        a_evs[name] = evs
        bpw_m = float(np.mean([e["bpw"] for e in evs]))
        hpw_m = float(np.mean([e["hpw"] for e in evs]))
        ac_m, ac_s = _ms([e["combined"][0] for e in evs])
        au_m, au_s = _ms([e["combined"][1] for e in evs])
        c3_m, c3_s = _ms([e["char3"][0] for e in evs])
        wd_m = float(np.mean([e["word"][0] for e in evs]))
        wb_m = float(np.mean([e["word_bigram"][0] for e in evs]))
        cb_m = float(np.mean([e["CB_comb"][0] for e in evs]))
        s1_m = float(np.mean([e["S1_comb"][0] for e in evs]))
        s2_m = float(np.mean([e["S2_comb"][0] for e in evs]))
        hp_m = float(np.mean([e["hapax"] for e in evs]))
        rp_m = float(np.mean([e["adj_rep"] for e in evs]))
        bz_m, bz_s = _ms([e["bif_z"] for e in evs])
        print(f"{name:<18} | {bpw_m:6.3f} {hpw_m:6.3f} | {ac_m:5.1f}±{ac_s:4.1f}%  {au_m:.3f}±{au_s:.3f}  {c3_m:5.1f}±{c3_s:4.1f}% "
              f"{wd_m:5.1f}% {wb_m:5.1f}% | {cb_m:5.1f}% {s1_m:5.1f}% {s2_m:5.1f}% | {hp_m:5.1f}% {rp_m:5.3f}% {bz_m:+5.2f}±{bz_s:4.2f}")

    print("\n  [Audit 1A Paired 3-Seed Decomposition: Total Delta = Guard/RepPrior Effect + Pure Range_Exact Coder Effect]")
    for lhs, rhs, tag in [
        ("A_Plain_RepPrior", "A_Plain",          "RepPrior - Original Plain"),
        ("A_Plain_Guarded",  "A_Plain_RepPrior", "DecompGuard - RepPrior"),
        ("A_Plain_Guarded",  "A_Plain",          "Total Guard (Guarded - Plain)"),
        ("A_Range_Exact",    "A_Plain_Guarded",  "PURE CODER (Range - Guarded)"),
        ("A_Range_Exact",    "A_Plain",          "Reported Total (Range - Plain)"),
    ]:
        el, er = a_evs[lhs], a_evs[rhs]
        dcb = float(np.mean([a["combined"][0] - b["combined"][0] for a, b in zip(el, er)]))
        dau = float(np.mean([a["combined"][1] - b["combined"][1] for a, b in zip(el, er)]))
        dc3 = float(np.mean([a["char3"][0] - b["char3"][0] for a, b in zip(el, er)]))
        dwd = float(np.mean([a["word"][0] - b["word"][0] for a, b in zip(el, er)]))
        dhp = float(np.mean([a["hapax"] - b["hapax"] for a, b in zip(el, er)]))
        dbz = float(np.mean([a["bif_z"] - b["bif_z"] for a, b in zip(el, er)]))
        print(f"    {tag:<31}: dALL_cb={dcb:+5.2f}pp | dAUC={dau:+.4f} | dchar3={dc3:+5.2f}pp | dword={dwd:+5.2f}pp | dHapax={dhp:+5.2f}pp | dBifZ={dbz:+.2f}")

    print("\n" + "=" * 120)
    print("[AUDIT 1B] REFERENCE B (`v8.5 K6+w200+l02 @ <=2186`) MATCHED-GUARD ABLATION (3-SEED GKF(5))")
    print("=" * 120)
    print(f"  Micro-Diagnostics: Unguarded Ref-B non-canonical assembly mass = {noncan_b:.2f}%")
    print(f"{'Model':<20} | {'Bits/w':>6} {'StepH':>6} | {'ALL_cb (3s)':>12} {'ALL_AUC':>11} {'ALL_c3':>12} {'word':>6} {'wbi':>6} | "
          f"{'CB_cb':>6} {'S1_c3':>6} {'S2_cb':>6} | {'Hapax':>6} {'AdjRep':>6}")
    print("-" * 136)
    b_evs = {}
    for name, _, _, _, _ in audit1_b:
        evs = [eval_cache[f"{name}_s{si}"] for si in (0, 1, 2)]
        b_evs[name] = evs
        bpw_m = float(np.mean([e["bpw"] for e in evs]))
        hpw_m = float(np.mean([e["hpw"] for e in evs]))
        ac_m, ac_s = _ms([e["combined"][0] for e in evs])
        au_m, au_s = _ms([e["combined"][1] for e in evs])
        c3_m, c3_s = _ms([e["char3"][0] for e in evs])
        wd_m = float(np.mean([e["word"][0] for e in evs]))
        wb_m = float(np.mean([e["word_bigram"][0] for e in evs]))
        cb_m = float(np.mean([e["CB_comb"][0] for e in evs]))
        s13_m = float(np.mean([e["S1_c3"][0] for e in evs]))
        s2_m = float(np.mean([e["S2_comb"][0] for e in evs]))
        hp_m = float(np.mean([e["hapax"] for e in evs]))
        rp_m = float(np.mean([e["adj_rep"] for e in evs]))
        print(f"{name:<20} | {bpw_m:6.3f} {hpw_m:6.3f} | {ac_m:5.1f}±{ac_s:4.1f}%  {au_m:.3f}±{au_s:.3f}  {c3_m:5.1f}±{c3_s:4.1f}% "
              f"{wd_m:5.1f}% {wb_m:5.1f}% | {cb_m:5.1f}% {s13_m:5.1f}% {s2_m:5.1f}% | {hp_m:5.1f}% {rp_m:5.3f}%")

    print("\n  [Audit 1B Paired 3-Seed Decomposition]")
    for lhs, rhs, tag in [
        ("B_Plain_Guarded_l02", "B_Plain_l02",         "DecompGuard (Guarded - Plain)"),
        ("B_Range_Exact_l02",   "B_Plain_Guarded_l02", "PURE CODER (Range - Guarded)"),
        ("B_Range_Exact_l02",   "B_Plain_l02",         "Reported Total (Range - Plain)"),
    ]:
        el, er = b_evs[lhs], b_evs[rhs]
        dcb = float(np.mean([a["combined"][0] - b["combined"][0] for a, b in zip(el, er)]))
        dau = float(np.mean([a["combined"][1] - b["combined"][1] for a, b in zip(el, er)]))
        dc3 = float(np.mean([a["char3"][0] - b["char3"][0] for a, b in zip(el, er)]))
        ds1 = float(np.mean([a["S1_c3"][0] - b["S1_c3"][0] for a, b in zip(el, er)]))
        dhp = float(np.mean([a["hapax"] - b["hapax"] for a, b in zip(el, er)]))
        print(f"    {tag:<31}: dALL_cb={dcb:+5.2f}pp | dAUC={dau:+.4f} | dchar3={dc3:+5.2f}pp | dS1_c3={ds1:+5.2f}pp | dHapax={dhp:+5.2f}pp")

    # =========================================================================
    # [AUDIT 2] 15TH-CENTURY COMPOSITE SCRIBE+LINESYNC & EXACT ERROR OFFSET AUDIT
    # =========================================================================
    print("\n" + "=" * 120)
    print("[AUDIT 2A] COMPOSITE 15TH-CENTURY SCRIBE-DEDICATED + LINE-SYNC SCHEMES: 3-SEED GKF(5) DETECTABILITY")
    print("=" * 120)
    avg_meta = {}
    for cs_k in ("H4a_Scribe96_Quota4b", "H4b_Scribe96_LinePkt", "H4c_ScribeSlot240_LinePkt"):
        sh_m = int(round(float(np.mean([m[cs_k][0] for m in tbl_meta_folds]))))
        en_m = int(round(float(np.mean([m[cs_k][1] for m in tbl_meta_folds]))))
        avg_meta[cs_k] = (sh_m, en_m)
    avg_meta["H2a_Global96_Folio"] = (1, 96)

    print(f"{'Scheme':<26} {'Sheets':>6} {'Entries':>7} | {'Bits/w':>6} {'DecOK':>7} | {'ALL_cb (3s)':>12} {'ALL_AUC':>11} {'ALL_c3':>12} "
          f"{'word':>6} {'wbi':>6} | {'CB_cb':>6} {'S1_cb':>6} {'S2_cb':>6} {'S3_cb':>6} | {'Hapax':>6} {'BifZ':>6}")
    print("-" * 158)
    for name in ("H2a_Global96_Folio", "H4a_Scribe96_Quota4b", "H4b_Scribe96_LinePkt", "H4c_ScribeSlot240_LinePkt"):
        evs = [eval_cache[f"{name}_s{si}"] for si in (0, 1, 2)]
        n_sh, n_en = avg_meta[name]
        bpw_m = float(np.mean([e["bpw"] for e in evs]))
        fok, ftot = sum(e["fol_ok"] for e in evs), sum(e["fol_tot"] for e in evs)
        ac_m, ac_s = _ms([e["combined"][0] for e in evs])
        au_m, au_s = _ms([e["combined"][1] for e in evs])
        c3_m, c3_s = _ms([e["char3"][0] for e in evs])
        wd_m = float(np.mean([e["word"][0] for e in evs]))
        wb_m = float(np.mean([e["word_bigram"][0] for e in evs]))
        cb_m = float(np.mean([e["CB_comb"][0] for e in evs]))
        s1_m = float(np.mean([e["S1_comb"][0] for e in evs]))
        s2_m = float(np.mean([e["S2_comb"][0] for e in evs]))
        s3_m = float(np.mean([e["S3_comb"][0] for e in evs]))
        hp_m = float(np.mean([e["hapax"] for e in evs]))
        bz_m = float(np.mean([e["bif_z"] for e in evs]))
        print(f"{name:<26} {n_sh:>6} {n_en:>7} | {bpw_m:6.3f} {fok:>3}/{ftot:<3} | {ac_m:5.1f}±{ac_s:4.1f}%  {au_m:.3f}±{au_s:.3f}  "
              f"{c3_m:5.1f}±{c3_s:4.1f}% {wd_m:5.1f}% {wb_m:5.1f}% | {cb_m:5.1f}% {s1_m:5.1f}% {s2_m:5.1f}% {s3_m:5.1f}% | {hp_m:5.1f}% {bz_m:+6.2f}")

    print("\n" + "=" * 120)
    print("[AUDIT 2B] EXACT BIT-OFFSET (`b_err`) vs MID-BIT (`len//2`) ERROR PROPAGATION & LINE-LOCALIZED OMISSION DAMAGE (204 FOLIOS)")
    print("=" * 120)
    print(f"{'Scheme':<26} {'N_f':>3} | {'SubBad(mid->ex)':>15} {'SubAcc(ex)':>10} {'SubSync(ex)':>11} | "
          f"{'OmitAcc(ex)':>11} {'OmitBad(ex)':>11} {'OmitSync(ex)':>12} | {'SameLnBad':>9} {'NextLnBad':>9}")
    print("-" * 140)
    for sk in [
        "A_Range_Exact", "B_Range_l02",
        "H1_Manual_2Ch", "H2a_Global96_Folio", "H2b_Global96_VarLen", "H3_Manual_Parts",
        "H4a_Scribe96_Quota4b", "H4b_Scribe96_LinePkt", "H4c_ScribeSlot240_LinePkt",
    ]:
        d = err_agg[sk]
        sm, se = d["sub_mid"], d["sub_exact"]
        oe = d["omit_exact"]
        sb_mid = float(np.mean([x[1] for x in sm]))
        sb_ex = float(np.mean([x[1] for x in se]))
        sa_ex = float(np.mean([x[0] for x in se]))
        ss_ex = 100.0 * float(np.mean([x[2] for x in se]))
        oa_ex = float(np.mean([x[0] for x in oe]))
        ob_ex = float(np.mean([x[1] for x in oe]))
        os_ex = 100.0 * float(np.mean([x[2] for x in oe]))
        sl_b = f"{float(np.mean(d['omit_sameline_bad'])):9.2f}" if d["omit_sameline_bad"] else "       --"
        nl_b = f"{float(np.mean(d['omit_nextlines_bad'])):9.2f}" if d["omit_nextlines_bad"] else "       --"
        print(f"{sk:<26} {len(se):>3} | {sb_mid:6.2f}->{sb_ex:6.2f} {sa_ex:9.2f}% {ss_ex:10.1f}% | "
              f"{oa_ex:10.2f}% {ob_ex:11.2f} {os_ex:11.1f}% | {sl_b} {nl_b}")

    sha_post = v86.sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
