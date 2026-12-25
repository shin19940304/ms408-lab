#!/usr/bin/env python3
"""
Phase v8.6: Constructive Steganography Capacity Frontier & 15th-Century Historical Feasibility
(`C12v4-Stego` on Reference A `Clean Compact-4k5` & Reference B `v8.5 Compact-DM-Smooth`).

Pre-registered plan: `docs/planning/v8_6_stego_experiment_plan.md`.
GitHub Issue #15 formal verification protocol:
  - Reference A: `Clean Compact-4k5` (`v8.2`/`v8.3`), 3-seed Quire-Disjoint `GKF(5)`,
    Active Poison-Canary zero-leakage, Strict 7-Frame `Bifolio Z`, 100.000% Bit-Exact decoding.
  - Reference B: `v8.5` Unified Core (`compact_dm_smooth.py`, `K6+w200+l02` / `l05` @ `<= 2,186`),
    explicit Held-out MDL (bits/token) vs. Steganographic Capacity (bits/word) correspondence.
  - Frontier sweep: truncation `R in {2, 4, 8, 16, 32, Full-Huff, Exact-Range}` and scope
    (`lex_only`, `atom_only`, `all`) isolating `R=16` truncation effects.
  - 15th-Century Historical Feasibility: low-complexity paper-table rules (`0.5–1.5 bits/word`),
    AI classifier detectability, single-word scribal error propagation (self-sync vs. collapse),
    and physical table size / cognitive load accounting.

Determinism: SEED = 42, PYTHONHASHSEED = 42, single-thread BLAS, 2 CPUs (< 600s).
ZL3b-n.txt is strictly read-only (pre/post SHA-256 asserted).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import heapq
from itertools import accumulate
import math
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np
import scipy
import scipy.sparse
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.model_selection import GroupKFold, KFold

from analyze_v5_6_leakfree_c8_and_audit import group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_0_compact_part_assembly as v80
import analyze_v8_1_residual_templates as v81
import analyze_v8_2_compact_additive_and_s1 as v82
import analyze_v8_3b_frontier as b83
import analyze_v8_4a_s1_residual as a84
import analyze_v8_4b_mdl_comparison as b84
import audit_v8_2_carbon_review as a82
import compact_dm_smooth as cdm
from voynich_parser_v6 import verify_backward_compatibility

# Pure-function memoization (mathematically identical, eliminates millions of repeated str.endswith/startswith calls)
v72._suf_tag = lru_cache(maxsize=65536)(v72._suf_tag)
v72._pref_tag = lru_cache(maxsize=65536)(v72._pref_tag)
v81._fine_prev_end = lru_cache(maxsize=65536)(v81._fine_prev_end)
v82.aud._has_collision_v3 = lru_cache(maxsize=131072)(v82.aud._has_collision_v3)

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = a82.THREE_SEEDS_GKF
REF_A_CFG = dict(kind="v4", mode="compact_4k5", fix_p1_bal=True)


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_payload_bits(seed: int, n_bits: int = 32768) -> list[int]:
    """Deterministic uniform payload bit-stream (simulating encrypted/compressed secret bits)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=n_bits, dtype=np.int8).tolist()


# =============================================================================
# 1. EXACT REVERSIBLE CODERS: CANONICAL HUFFMAN (TOP-R / FULL) & 32-BIT RANGE
# =============================================================================
def _prepare_candidates(
    ks,
    ws,
    top_r: int | None = None,
    normalize: bool = True,
    c_compat_ties: bool = False,
) -> tuple[list, list[float]]:
    if c_compat_ties and top_r is not None:
        items = [(-float(w), i) for i, w in enumerate(ws) if w > 0.0]
        if not items:
            return [ks[0]], [1.0]
        if len(items) > top_r:
            items = heapq.nsmallest(top_r, items)
        else:
            items.sort()
        ck = [ks[i] for _, i in items]
        cw = [-nw for nw, _ in items]
        if not normalize:
            return ck, cw
        inv = 1.0 / sum(cw)
        return ck, [w * inv for w in cw]

    if isinstance(ws, np.ndarray):
        if top_r is None:
            if (ws > 0.0).all():
                if not normalize:
                    return ks, ws.tolist()
                tot = float(ws.sum())
                if tot <= 0.0:
                    return [ks[0]], [1.0]
                return ks, (ws * (1.0 / tot)).tolist()
            idx_p = np.flatnonzero(ws > 0.0)
            if idx_p.size == 0:
                return [ks[0]], [1.0]
            sub = ws[idx_p]
            if not normalize:
                return [ks[i] for i in idx_p], sub.tolist()
            tot = float(sub.sum())
            return [ks[i] for i in idx_p], (sub * (1.0 / tot)).tolist()
        n = ws.size
        if n > top_r * 2:
            kth = n - top_r
            part = np.argpartition(ws, kth)
            thresh = float(ws[part[kth]])
            if thresh > 0.0:
                cands_ix = np.flatnonzero(ws >= thresh)
                items = [(-float(ws[i]), ks[i]) for i in cands_ix]
                items.sort()
                if len(items) > top_r:
                    items = items[:top_r]
            else:
                cands_ix = np.flatnonzero(ws > 0.0)
                if cands_ix.size == 0:
                    return [ks[0]], [1.0]
                items = [(-float(ws[i]), ks[i]) for i in cands_ix]
                items.sort()
            if not normalize:
                return [k for _, k in items], [-nw for nw, _ in items]
            tot = -sum(nw for nw, _ in items)
            inv = 1.0 / tot
            return [k for _, k in items], [-nw * inv for nw, _ in items]

    if top_r is None:
        ck, cw = [], []
        tot = 0.0
        for k, w in zip(ks, ws):
            if w > 0.0:
                wf = float(w)
                ck.append(k)
                cw.append(wf)
                tot += wf
        if not ck:
            return [ks[0]], [1.0]
        if not normalize:
            return ck, cw
        inv = 1.0 / tot
        return ck, [w * inv for w in cw]
    # All candidate keys in a single step have homogeneous type (str or tuple[str, ...]);
    # storing (-w, k) directly enables C-level tuple comparisons with zero Python key callbacks.
    items = [(-float(w), k) for k, w in zip(ks, ws) if w > 0.0]
    if not items:
        return [ks[0]], [1.0]
    if len(items) > top_r:
        items = heapq.nsmallest(top_r, items)
    else:
        items.sort()
    if not normalize:
        return [k for _, k in items], [-nw for nw, _ in items]
    tot = -sum(nw for nw, _ in items)
    inv = 1.0 / tot
    return [k for _, k in items], [-nw * inv for nw, _ in items]


def _canonical_huffman_table(
    probs: list[float],
    sorted_desc: bool = False,
    mode: str = "both",
    c_compat_ties: bool = False,
) -> tuple[list[tuple[int, int]] | None, dict[tuple[int, int], int] | None]:
    """
    Deterministic O(n) Canonical Huffman table (2-queue algorithm, zero heapq/recursion).
    When `sorted_desc=True`, leaves are already ordered by descending weight, yielding
    monotonically non-decreasing code lengths with zero sorting calls.
    """
    n = len(probs)
    if n <= 1:
        return (None, {}) if mode == "dmap" else ([(0, 0)] * n, None if mode == "codes" else {})
    if n == 2:
        if mode == "dmap":
            return None, {(1, 0): 0, (1, 1): 1}
        if mode == "codes":
            return [(1, 0), (1, 1)], None
        return [(1, 0), (1, 1)], {(1, 0): 0, (1, 1): 1}
    if n == 3 and not c_compat_ties:
        if sorted_desc:
            i0, i1, i2 = 0, 1, 2
        else:
            p0, p1, p2 = probs[0], probs[1], probs[2]
            if p0 >= p1 and p0 >= p2:
                i0, i1, i2 = (0, 1, 2) if p1 >= p2 else (0, 2, 1)
            elif p1 >= p0 and p1 >= p2:
                i0, i1, i2 = (1, 0, 2) if p0 >= p2 else (1, 2, 0)
            else:
                i0, i1, i2 = (2, 0, 1) if p0 >= p1 else (2, 1, 0)
        if mode == "dmap":
            return None, {(1, 0): i0, (2, 2): i1, (2, 3): i2}
        sc = [(0, 0), (0, 0), (0, 0)]
        sc[i0] = (1, 0)
        sc[i1] = (2, 2)
        sc[i2] = (2, 3)
        if mode == "codes":
            return sc, None
        return sc, {(1, 0): i0, (2, 2): i1, (2, 3): i2}

    if sorted_desc:
        leaf_w = probs[::-1]
    elif c_compat_ties:
        asc_idx = sorted(range(n), key=lambda i: (probs[i], -i))
        leaf_w = [probs[i] for i in asc_idx]
    else:
        asc_idx = sorted(range(n), key=probs.__getitem__)
        leaf_w = [probs[i] for i in asc_idx]

    int_w: list[float] = []
    parent = [0] * (2 * n - 1)
    il = 0
    ii = 0
    ni = 0
    for m in range(n, 2 * n - 1):
        if il < n and (ii >= ni or leaf_w[il] <= int_w[ii]):
            c1 = il
            w1 = leaf_w[il]
            il += 1
        else:
            c1 = n + ii
            w1 = int_w[ii]
            ii += 1
        if il < n and (ii >= ni or leaf_w[il] <= int_w[ii]):
            c2 = il
            w2 = leaf_w[il]
            il += 1
        else:
            c2 = n + ii
            w2 = int_w[ii]
            ii += 1
        parent[c1] = m
        parent[c2] = m
        int_w.append(w1 + w2)
        ni += 1

    depth = [0] * (2 * n - 1)
    for k in range(2 * n - 3, -1, -1):
        depth[k] = depth[parent[k]] + 1

    if sorted_desc:
        lens = depth[n - 1 :: -1]
        # 2-queue merge on ascending leaf_w gives monotonically non-increasing depth[pos],
        # so lens[0..n-1] is already monotonically non-decreasing (order = range(n)).
        order = range(n)
    else:
        lens = [0] * n
        for pos, orig_i in enumerate(asc_idx):
            lens[orig_i] = depth[pos]
        order = sorted(range(n), key=lens.__getitem__)

    code = 0
    prev_len = 0
    if mode == "dmap":
        decode_map = {}
        for idx in order:
            L = lens[idx]
            if prev_len:
                code <<= (L - prev_len)
            decode_map[(L, code)] = idx
            code += 1
            prev_len = L
        return None, decode_map
    if mode == "codes":
        sym_codes = [(0, 0)] * n
        for idx in order:
            L = lens[idx]
            if prev_len:
                code <<= (L - prev_len)
            sym_codes[idx] = (L, code)
            code += 1
            prev_len = L
        return sym_codes, None
    sym_codes = [(0, 0)] * n
    decode_map = {}
    for idx in order:
        L = lens[idx]
        if prev_len:
            code <<= (L - prev_len)
        sym_codes[idx] = (L, code)
        decode_map[(L, code)] = idx
        code += 1
        prev_len = L
    return sym_codes, decode_map


_STEGO_C_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define ARITH_PREC 32
#define ARITH_FULL (1ULL << ARITH_PREC)
#define ARITH_HALF (1ULL << (ARITH_PREC - 1))
#define ARITH_Q1   (1ULL << (ARITH_PREC - 2))
#define ARITH_Q3   (3ULL << (ARITH_PREC - 2))
#define ARITH_SCALE 16777216.0

typedef struct {
    double w;
    int idx;
} Pair;

static int cmp_pair_desc(const void *a, const void *b) {
    const Pair *pa = (const Pair *)a;
    const Pair *pb = (const Pair *)b;
    if (pa->w > pb->w) return -1;
    if (pa->w < pb->w) return 1;
    return (pa->idx < pb->idx) ? -1 : ((pa->idx > pb->idx) ? 1 : 0);
}

static int cmp_pair_asc(const void *a, const void *b) {
    const Pair *pa = (const Pair *)a;
    const Pair *pb = (const Pair *)b;
    if (pa->w < pb->w) return -1;
    if (pa->w > pb->w) return 1;
    return (pa->idx > pb->idx) ? -1 : ((pa->idx < pb->idx) ? 1 : 0);
}

typedef struct {
    int len;
    int pos;
} LenPos;

static int cmp_lenpos(const void *a, const void *b) {
    const LenPos *la = (const LenPos *)a;
    const LenPos *lb = (const LenPos *)b;
    if (la->len != lb->len) return la->len - lb->len;
    return la->pos - lb->pos;
}

static inline int build_huff_canon(
    const double *w, int n, int top_r,
    int *sel_idx, double *sel_w,
    int *order_out, int *lens_out,
    int *m_out, double *ent_out, int track_ent
) {
    int m = 0;
    Pair *pairs = NULL;
    Pair stack_pairs[4096];
    if (n <= 4096) pairs = stack_pairs;
    else pairs = (Pair *)malloc((size_t)n * sizeof(Pair));

    if (top_r > 0 && top_r <= 32 && n > top_r * 2) {
        /* O(n * top_r) insertion selection for small top_r without sorting all n */
        int k = 0;
        double min_w = -1.0;
        int min_idx = 0;
        for (int i = 0; i < n; i++) {
            double wi = w[i];
            if (!(wi > 0.0)) continue;
            if (k < top_r) {
                int j = k++;
                while (j > 0 && (pairs[j - 1].w < wi || (pairs[j - 1].w == wi && pairs[j - 1].idx > i))) {
                    pairs[j] = pairs[j - 1];
                    j--;
                }
                pairs[j].w = wi;
                pairs[j].idx = i;
                min_w = pairs[k - 1].w;
                min_idx = pairs[k - 1].idx;
            } else if (wi > min_w || (wi == min_w && i < min_idx)) {
                int j = top_r - 1;
                while (j > 0 && (pairs[j - 1].w < wi || (pairs[j - 1].w == wi && pairs[j - 1].idx > i))) {
                    pairs[j] = pairs[j - 1];
                    j--;
                }
                pairs[j].w = wi;
                pairs[j].idx = i;
                min_w = pairs[top_r - 1].w;
                min_idx = pairs[top_r - 1].idx;
            }
        }
        m = k;
        for (int i = 0; i < m; i++) {
            sel_idx[i] = pairs[i].idx;
            sel_w[i] = pairs[i].w;
        }
    } else {
        for (int i = 0; i < n; i++) {
            double wi = w[i];
            if (wi > 0.0) {
                pairs[m].w = wi;
                pairs[m].idx = i;
                m++;
            }
        }
        if (top_r > 0) {
            qsort(pairs, (size_t)m, sizeof(Pair), cmp_pair_desc);
            if (m > top_r) m = top_r;
        }
        for (int i = 0; i < m; i++) {
            sel_idx[i] = pairs[i].idx;
            sel_w[i] = pairs[i].w;
        }
    }
    if (n > 4096) free(pairs);

    *m_out = m;
    if (m <= 1) return 0;

    if (track_ent) {
        double tot = 0.0;
        for (int i = 0; i < m; i++) tot += sel_w[i];
        double inv = 1.0 / tot;
        double h = 0.0;
        for (int i = 0; i < m; i++) {
            double p = sel_w[i] * inv;
            if (p > 0.0) h -= p * log2(p);
        }
        *ent_out += h;
    }

    if (m == 2) {
        lens_out[0] = 1;
        lens_out[1] = 1;
        order_out[0] = 0;
        order_out[1] = 1;
        return 1;
    }

    int sorted_desc = (top_r > 0);
    double stack_lw[4096], stack_iw[4096];
    int stack_par[8192], stack_dep[8192];
    Pair stack_asc[4096];
    LenPos stack_lp[4096];

    double *leaf_w = (m <= 4096) ? stack_lw : (double *)malloc((size_t)m * sizeof(double));
    double *int_w  = (m <= 4096) ? stack_iw : (double *)malloc((size_t)m * sizeof(double));
    int *parent    = (m <= 4096) ? stack_par : (int *)malloc((size_t)(2 * m) * sizeof(int));
    int *depth     = (m <= 4096) ? stack_dep : (int *)malloc((size_t)(2 * m) * sizeof(int));
    Pair *asc      = NULL;

    if (sorted_desc) {
        for (int i = 0; i < m; i++) leaf_w[i] = sel_w[m - 1 - i];
    } else {
        asc = (m <= 4096) ? stack_asc : (Pair *)malloc((size_t)m * sizeof(Pair));
        for (int i = 0; i < m; i++) { asc[i].w = sel_w[i]; asc[i].idx = i; }
        qsort(asc, (size_t)m, sizeof(Pair), cmp_pair_asc);
        for (int i = 0; i < m; i++) leaf_w[i] = asc[i].w;
    }

    int il = 0, ii = 0, ni = 0;
    for (int node = m; node < 2 * m - 1; node++) {
        int c1, c2;
        double w1, w2;
        if (il < m && (ii >= ni || leaf_w[il] <= int_w[ii])) {
            c1 = il; w1 = leaf_w[il++];
        } else {
            c1 = m + ii; w1 = int_w[ii++];
        }
        if (il < m && (ii >= ni || leaf_w[il] <= int_w[ii])) {
            c2 = il; w2 = leaf_w[il++];
        } else {
            c2 = m + ii; w2 = int_w[ii++];
        }
        parent[c1] = node;
        parent[c2] = node;
        int_w[ni++] = w1 + w2;
    }

    depth[2 * m - 2] = 0;
    for (int k = 2 * m - 3; k >= 0; k--) depth[k] = depth[parent[k]] + 1;

    int max_len = 0;
    if (sorted_desc) {
        for (int i = 0; i < m; i++) {
            int L = depth[m - 1 - i];
            lens_out[i] = L;
            order_out[i] = i;
            if (L > max_len) max_len = L;
        }
    } else {
        LenPos *lp = (m <= 4096) ? stack_lp : (LenPos *)malloc((size_t)m * sizeof(LenPos));
        for (int pos = 0; pos < m; pos++) {
            int orig_i = asc[pos].idx;
            int L = depth[pos];
            lens_out[orig_i] = L;
            if (L > max_len) max_len = L;
        }
        for (int i = 0; i < m; i++) { lp[i].len = lens_out[i]; lp[i].pos = i; }
        qsort(lp, (size_t)m, sizeof(LenPos), cmp_lenpos);
        for (int i = 0; i < m; i++) order_out[i] = lp[i].pos;
        if (m > 4096) free(lp);
    }

    if (m > 4096) {
        free(leaf_w); free(int_w); free(parent); free(depth);
        if (asc) free(asc);
    }
    return max_len;
}

int c_huff_encode_step(
    const double *w, int n, int top_r,
    const uint8_t *bits, int nbits, int *pos_p,
    double *ent_p, int track_ent
) {
    int stack_si[4096], stack_ord[4096], stack_len[4096];
    double stack_sw[4096];
    int *sel_idx = (n <= 4096) ? stack_si : (int *)malloc((size_t)n * sizeof(int));
    double *sel_w = (n <= 4096) ? stack_sw : (double *)malloc((size_t)n * sizeof(double));
    int *order = (n <= 4096) ? stack_ord : (int *)malloc((size_t)n * sizeof(int));
    int *lens = (n <= 4096) ? stack_len : (int *)malloc((size_t)n * sizeof(int));

    int m = 0;
    int max_len = build_huff_canon(w, n, top_r, sel_idx, sel_w, order, lens, &m, ent_p, track_ent);
    int ret = 0;
    if (m <= 1) {
        ret = (m == 1) ? sel_idx[0] : 0;
    } else if (max_len > 62) {
        ret = -2; /* fallback signal */
    } else if (m == 2) {
        int b = bits[(*pos_p) % nbits];
        (*pos_p)++;
        ret = sel_idx[b];
    } else {
        uint64_t first_code[64];
        int count[64];
        int first_sym[64];
        memset(count, 0, sizeof(count));
        for (int i = 0; i < m; i++) count[lens[order[i]]]++;
        uint64_t code = 0;
        int sym_off = 0;
        for (int L = 1; L <= max_len; L++) {
            first_code[L] = code;
            first_sym[L] = sym_off;
            sym_off += count[L];
            code = (code + (uint64_t)count[L]) << 1;
        }
        uint64_t cur = 0;
        int pos = *pos_p;
        for (int L = 1; L <= max_len; L++) {
            cur = (cur << 1) | (uint64_t)bits[pos % nbits];
            pos++;
            if (count[L] > 0 && cur >= first_code[L] && cur < first_code[L] + (uint64_t)count[L]) {
                int sp = order[first_sym[L] + (int)(cur - first_code[L])];
                ret = sel_idx[sp];
                break;
            }
        }
        *pos_p = pos;
    }

    if (n > 4096) { free(sel_idx); free(sel_w); free(order); free(lens); }
    return ret;
}

int c_huff_decode_step(
    const double *w, int n, int top_r, int obs_idx,
    uint8_t *out_buf, int *out_n
) {
    int stack_si[4096], stack_ord[4096], stack_len[4096];
    double stack_sw[4096];
    int *sel_idx = (n <= 4096) ? stack_si : (int *)malloc((size_t)n * sizeof(int));
    double *sel_w = (n <= 4096) ? stack_sw : (double *)malloc((size_t)n * sizeof(double));
    int *order = (n <= 4096) ? stack_ord : (int *)malloc((size_t)n * sizeof(int));
    int *lens = (n <= 4096) ? stack_len : (int *)malloc((size_t)n * sizeof(int));

    int m = 0;
    double dummy_e = 0.0;
    int max_len = build_huff_canon(w, n, top_r, sel_idx, sel_w, order, lens, &m, &dummy_e, 0);
    int found = 1;
    *out_n = 0;
    if (m <= 1) {
        found = 1;
    } else if (max_len > 62) {
        found = -2;
    } else {
        int tpos = -1;
        for (int i = 0; i < m; i++) {
            if (sel_idx[i] == obs_idx) { tpos = i; break; }
        }
        if (tpos < 0) {
            found = 0;
            tpos = 0;
        }
        if (m == 2) {
            out_buf[0] = (uint8_t)tpos;
            *out_n = 1;
        } else {
            uint64_t code = 0;
            int prev_L = 0;
            int L_hit = 0;
            uint64_t code_hit = 0;
            for (int i = 0; i < m; i++) {
                int sp = order[i];
                int L = lens[sp];
                if (prev_L) code <<= (L - prev_L);
                if (sp == tpos) { L_hit = L; code_hit = code; break; }
                code++;
                prev_L = L;
            }
            for (int sh = L_hit - 1; sh >= 0; sh--) {
                out_buf[(*out_n)++] = (uint8_t)((code_hit >> sh) & 1ULL);
            }
        }
    }

    if (n > 4096) { free(sel_idx); free(sel_w); free(order); free(lens); }
    return found;
}

int c_arith_encode_step(
    const double *w, int n,
    uint64_t *low_p, uint64_t *high_p, uint64_t *code_p,
    int *pend_p, int *comm_p,
    const uint8_t *bits, int nbits, int *pos_p,
    double *ent_p, int track_ent
) {
    int stack_idx[4096];
    uint64_t stack_cdf[4097];
    int *orig_idx = (n <= 4096) ? stack_idx : (int *)malloc((size_t)n * sizeof(int));
    uint64_t *cdf = (n <= 4096) ? stack_cdf : (uint64_t *)malloc((size_t)(n + 1) * sizeof(uint64_t));

    int m = 0;
    double tot = 0.0;
    for (int i = 0; i < n; i++) {
        double wi = w[i];
        if (wi > 0.0) {
            orig_idx[m++] = i;
            tot += wi;
        }
    }
    if (m <= 1) {
        int r = (m == 1) ? orig_idx[0] : 0;
        if (n > 4096) { free(orig_idx); free(cdf); }
        return r;
    }
    if (track_ent) {
        double inv = 1.0 / tot;
        double h = 0.0;
        for (int j = 0; j < m; j++) {
            double p = w[orig_idx[j]] * inv;
            h -= p * log2(p);
        }
        *ent_p += h;
    }

    double scale = ARITH_SCALE / tot;
    cdf[0] = 0;
    for (int j = 0; j < m; j++) {
        uint64_t f = (uint64_t)(w[orig_idx[j]] * scale + 0.5);
        if (f == 0) f = 1;
        cdf[j + 1] = cdf[j] + f;
    }
    uint64_t total = cdf[m];

    uint64_t low = *low_p, high = *high_p, code = *code_p;
    int pend = *pend_p, comm = *comm_p, pos = *pos_p;
    uint64_t span = high - low + 1ULL;
    uint64_t scaled = ((code - low + 1ULL) * total - 1ULL) / span;

    /* bisect_right(cdf, scaled) - 1 */
    int lo = 0, hi = m + 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cdf[mid] <= scaled) lo = mid + 1;
        else hi = mid;
    }
    int j = lo - 1;
    if (j < 0) j = 0;
    else if (j >= m) j = m - 1;

    high = low + (span * cdf[j + 1]) / total - 1ULL;
    low  = low + (span * cdf[j]) / total;
    for (;;) {
        if (high < ARITH_HALF) {
            comm += 1 + pend; pend = 0;
            low <<= 1;
            high = (high << 1) | 1ULL;
            code = ((code << 1) & (ARITH_FULL - 1ULL)) | (uint64_t)bits[pos % nbits];
            pos++;
        } else if (low >= ARITH_HALF) {
            comm += 1 + pend; pend = 0;
            low = (low - ARITH_HALF) << 1;
            high = ((high - ARITH_HALF) << 1) | 1ULL;
            code = (((code - ARITH_HALF) << 1) & (ARITH_FULL - 1ULL)) | (uint64_t)bits[pos % nbits];
            pos++;
        } else if (low >= ARITH_Q1 && high < ARITH_Q3) {
            pend++;
            low = (low - ARITH_Q1) << 1;
            high = ((high - ARITH_Q1) << 1) | 1ULL;
            code = (((code - ARITH_Q1) << 1) & (ARITH_FULL - 1ULL)) | (uint64_t)bits[pos % nbits];
            pos++;
        } else {
            break;
        }
    }
    *low_p = low; *high_p = high; *code_p = code;
    *pend_p = pend; *comm_p = comm; *pos_p = pos;
    int ret = orig_idx[j];
    if (n > 4096) { free(orig_idx); free(cdf); }
    return ret;
}

int c_arith_decode_step(
    const double *w, int n, int obs_idx,
    uint64_t *low_p, uint64_t *high_p, int *pend_p,
    uint8_t *out_buf, int out_cap, int *out_n
) {
    int stack_idx[4096];
    uint64_t stack_cdf[4097];
    int *orig_idx = (n <= 4096) ? stack_idx : (int *)malloc((size_t)n * sizeof(int));
    uint64_t *cdf = (n <= 4096) ? stack_cdf : (uint64_t *)malloc((size_t)(n + 1) * sizeof(uint64_t));

    int m = 0, target_j = -1;
    double tot = 0.0;
    for (int i = 0; i < n; i++) {
        double wi = w[i];
        if (wi > 0.0) {
            if (i == obs_idx) target_j = m;
            orig_idx[m++] = i;
            tot += wi;
        }
    }
    *out_n = 0;
    if (m <= 1) {
        if (n > 4096) { free(orig_idx); free(cdf); }
        return 1;
    }
    int found = 1;
    if (target_j < 0) {
        found = 0;
        target_j = 0;
    }

    double scale = ARITH_SCALE / tot;
    cdf[0] = 0;
    for (int j = 0; j < m; j++) {
        uint64_t f = (uint64_t)(w[orig_idx[j]] * scale + 0.5);
        if (f == 0) f = 1;
        cdf[j + 1] = cdf[j] + f;
    }
    uint64_t total = cdf[m];

    uint64_t low = *low_p, high = *high_p;
    int pend = *pend_p;
    int on = 0;
    uint64_t span = high - low + 1ULL;
    high = low + (span * cdf[target_j + 1]) / total - 1ULL;
    low  = low + (span * cdf[target_j]) / total;
    for (;;) {
        if (high < ARITH_HALF) {
            if (on < out_cap) out_buf[on++] = 0;
            while (pend > 0) { if (on < out_cap) out_buf[on++] = 1; pend--; }
            low <<= 1;
            high = (high << 1) | 1ULL;
        } else if (low >= ARITH_HALF) {
            if (on < out_cap) out_buf[on++] = 1;
            while (pend > 0) { if (on < out_cap) out_buf[on++] = 0; pend--; }
            low = (low - ARITH_HALF) << 1;
            high = ((high - ARITH_HALF) << 1) | 1ULL;
        } else if (low >= ARITH_Q1 && high < ARITH_Q3) {
            pend++;
            low = (low - ARITH_Q1) << 1;
            high = ((high - ARITH_Q1) << 1) | 1ULL;
        } else {
            break;
        }
    }
    *low_p = low; *high_p = high; *pend_p = pend; *out_n = on;
    if (n > 4096) { free(orig_idx); free(cdf); }
    return found;
}
"""


def _load_stego_c_accel():
    try:
        src_hash = hashlib.sha256(_STEGO_C_SRC.encode("utf-8")).hexdigest()[:16]
        so_path = os.path.join(tempfile.gettempdir(), f"ms408_stego_v86_{src_hash}.so")
        if not os.path.exists(so_path):
            c_path = os.path.join(tempfile.gettempdir(), f"ms408_stego_v86_{src_hash}_{os.getpid()}.c")
            tmp_so = f"{so_path}.{os.getpid()}.tmp"
            with open(c_path, "w", encoding="utf-8") as f:
                f.write(_STEGO_C_SRC)
            r = subprocess.run(
                ["gcc", "-O3", "-shared", "-fPIC", c_path, "-o", tmp_so, "-lm"],
                capture_output=True, text=True, timeout=30,
            )
            try:
                os.remove(c_path)
            except OSError:
                pass
            if r.returncode != 0:
                return None
            os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(so_path)
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_u64p = ctypes.POINTER(ctypes.c_uint64)
        c_ip = ctypes.POINTER(ctypes.c_int)
        lib.c_huff_encode_step.argtypes = [c_dp, ctypes.c_int, ctypes.c_int, c_u8p, ctypes.c_int, c_ip, c_dp, ctypes.c_int]
        lib.c_huff_encode_step.restype = ctypes.c_int
        lib.c_huff_decode_step.argtypes = [c_dp, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u8p, c_ip]
        lib.c_huff_decode_step.restype = ctypes.c_int
        lib.c_arith_encode_step.argtypes = [c_dp, ctypes.c_int, c_u64p, c_u64p, c_u64p, c_ip, c_ip, c_u8p, ctypes.c_int, c_ip, c_dp, ctypes.c_int]
        lib.c_arith_encode_step.restype = ctypes.c_int
        lib.c_arith_decode_step.argtypes = [c_dp, ctypes.c_int, ctypes.c_int, c_u64p, c_u64p, c_ip, c_u8p, ctypes.c_int, c_ip]
        lib.c_arith_decode_step.restype = ctypes.c_int
        return lib
    except Exception:
        return None


_C_ACCEL = _load_stego_c_accel()
_C_DP = ctypes.POINTER(ctypes.c_double)
_C_U8P = ctypes.POINTER(ctypes.c_uint8)


class HuffmanStegoEncoder:
    def __init__(self, bits: list[int], top_r: int | None, track_entropy: bool = True):
        self.bits = bits
        self.nbits = len(bits)
        self.pos = 0
        self.top_r = top_r
        self.top_r_c = top_r if top_r is not None else 0
        self.sorted_desc = top_r is not None
        self.track_entropy = track_entropy
        self.entropy_sum = 0.0
        if _C_ACCEL is not None:
            self._bits_arr = np.asarray(bits, dtype=np.uint8)
            self._bits_ptr = self._bits_arr.ctypes.data_as(_C_U8P)
            self._c_pos = ctypes.c_int(0)
            self._c_ent = ctypes.c_double(0.0)

    def _next_bit(self) -> int:
        b = self.bits[self.pos % self.nbits]
        self.pos += 1
        return b

    def step(self, ks, ws):
        n0 = len(ks)
        if n0 <= 1:
            return ks[0]
        if _C_ACCEL is not None:
            arr = ws if (isinstance(ws, np.ndarray) and ws.dtype == np.float64 and ws.flags.c_contiguous) else np.asarray(ws, dtype=np.float64)
            self._c_pos.value = self.pos
            self._c_ent.value = self.entropy_sum
            idx = _C_ACCEL.c_huff_encode_step(
                arr.ctypes.data_as(_C_DP), n0, self.top_r_c,
                self._bits_ptr, self.nbits, ctypes.byref(self._c_pos),
                ctypes.byref(self._c_ent), 1 if self.track_entropy else 0,
            )
            if idx >= 0:
                self.pos = self._c_pos.value
                self.entropy_sum = self._c_ent.value
                return ks[idx]
        ck, cw = _prepare_candidates(ks, ws, self.top_r, normalize=False, c_compat_ties=True)
        n = len(ck)
        if n <= 1:
            return ck[0]
        if self.track_entropy:
            inv = 1.0 / sum(cw)
            self.entropy_sum += -sum((w * inv) * math.log2(w * inv) for w in cw if w > 0.0)
        if n == 2:
            return ck[self._next_bit()]
        _, dmap = _canonical_huffman_table(cw, sorted_desc=self.sorted_desc, mode="dmap", c_compat_ties=True)
        code = 0
        L = 0
        while True:
            code = (code << 1) | self._next_bit()
            L += 1
            idx = dmap.get((L, code))
            if idx is not None:
                return ck[idx]

    def committed_bits(self) -> int:
        return self.pos


class HuffmanStegoDecoder:
    def __init__(self, top_r: int | None, strict: bool = True):
        self.top_r = top_r
        self.top_r_c = top_r if top_r is not None else 0
        self.sorted_desc = top_r is not None
        self.strict = strict
        self.out_bits: list[int] = []
        self.had_error = False
        if _C_ACCEL is not None:
            self._out_buf = (ctypes.c_uint8 * 4096)()
            self._out_n = ctypes.c_int(0)

    def step(self, ks, ws, obs_key) -> None:
        n0 = len(ks)
        if n0 <= 1:
            return
        if _C_ACCEL is not None:
            arr = ws if (isinstance(ws, np.ndarray) and ws.dtype == np.float64 and ws.flags.c_contiguous) else np.asarray(ws, dtype=np.float64)
            try:
                obs_idx = ks.index(obs_key)
            except ValueError:
                obs_idx = -1
            found = _C_ACCEL.c_huff_decode_step(
                arr.ctypes.data_as(_C_DP), n0, self.top_r_c, obs_idx,
                self._out_buf, ctypes.byref(self._out_n),
            )
            if found != -2:
                if found == 0:
                    if self.strict:
                        raise ValueError(f"Huffman decode mismatch: obs_key={obs_key!r} not in top-{self.top_r}")
                    self.had_error = True
                on = self._out_n.value
                if on > 0:
                    self.out_bits.extend(self._out_buf[:on])
                return
        ck, cw = _prepare_candidates(ks, ws, self.top_r, normalize=False, c_compat_ties=True)
        n = len(ck)
        if n <= 1:
            return
        try:
            idx = ck.index(obs_key)
        except ValueError:
            if self.strict:
                raise ValueError(f"Huffman decode mismatch: obs_key={obs_key!r} not in candidates[:5]={ck[:5]!r}")
            self.had_error = True
            idx = 0
        if n == 2:
            self.out_bits.append(idx)
            return
        sym_codes, _ = _canonical_huffman_table(cw, sorted_desc=self.sorted_desc, mode="codes", c_compat_ties=True)
        L, code = sym_codes[idx]
        for shift in range(L - 1, -1, -1):
            self.out_bits.append((code >> shift) & 1)


# 32-bit exact integer Arithmetic / Range Steganography (zero truncation, exact distribution)
_ARITH_PREC = 32
_ARITH_FULL = 1 << _ARITH_PREC
_ARITH_HALF = 1 << (_ARITH_PREC - 1)
_ARITH_Q1 = 1 << (_ARITH_PREC - 2)
_ARITH_Q3 = 3 << (_ARITH_PREC - 2)
_ARITH_SCALE = 1 << 24


def _build_arith_direct(ks, ws):
    """Single-pass filter + integer CDF construction (identical for encoder and decoder)."""
    if (isinstance(ws, np.ndarray) and ws.size >= 32) or len(ws) >= 48:
        arr0 = ws if isinstance(ws, np.ndarray) else np.asarray(ws, dtype=np.float64)
        pos = arr0 > 0.0
        if pos.all():
            arr = arr0
            ck = ks
        else:
            idx_p = np.flatnonzero(pos)
            if idx_p.size <= 1:
                return (ks[int(idx_p[0])] if idx_p.size == 1 else ks[0]), None, None, 0, 0.0
            arr = arr0[idx_p]
            ck = [ks[i] for i in idx_p]
        tot = float(arr.sum())
        scale = _ARITH_SCALE / tot
        freqs = np.maximum(1, (arr * scale + 0.5).astype(np.int64))
        cdf = np.empty(freqs.size + 1, dtype=np.int64)
        cdf[0] = 0
        np.cumsum(freqs, out=cdf[1:])
        return ck, arr, cdf, int(cdf[-1]), tot

    ck = []
    cw = []
    tot = 0.0
    for k, w in zip(ks, ws):
        if w > 0.0:
            wf = float(w)
            ck.append(k)
            cw.append(wf)
            tot += wf
    n = len(ck)
    if n <= 1:
        return (ck[0] if n == 1 else ks[0]), None, None, 0, 0.0
    scale = _ARITH_SCALE / tot
    freqs = [(int(w * scale + 0.5) or 1) for w in cw]
    cdf = [0]
    cdf.extend(accumulate(freqs))
    return ck, cw, cdf, cdf[-1], tot


class ArithStegoEncoder:
    def __init__(self, bits: list[int], track_entropy: bool = True):
        self.bits = bits
        self.nbits = len(bits)
        self.pos = 0
        self.low = 0
        self.high = _ARITH_FULL - 1
        self.pending = 0
        self.committed = 0
        self.track_entropy = track_entropy
        self.entropy_sum = 0.0
        code = 0
        for _ in range(_ARITH_PREC):
            code = (code << 1) | self._next_bit()
        self.code = code
        if _C_ACCEL is not None:
            self._bits_arr = np.asarray(bits, dtype=np.uint8)
            self._bits_ptr = self._bits_arr.ctypes.data_as(_C_U8P)
            self._c_low = ctypes.c_uint64(self.low)
            self._c_high = ctypes.c_uint64(self.high)
            self._c_code = ctypes.c_uint64(self.code)
            self._c_pend = ctypes.c_int(0)
            self._c_comm = ctypes.c_int(0)
            self._c_pos = ctypes.c_int(self.pos)
            self._c_ent = ctypes.c_double(0.0)

    def _next_bit(self) -> int:
        b = self.bits[self.pos % self.nbits]
        self.pos += 1
        return b

    def step(self, ks, ws):
        n0 = len(ks)
        if n0 <= 1:
            return ks[0]
        if _C_ACCEL is not None:
            arr = ws if (isinstance(ws, np.ndarray) and ws.dtype == np.float64 and ws.flags.c_contiguous) else np.asarray(ws, dtype=np.float64)
            idx = _C_ACCEL.c_arith_encode_step(
                arr.ctypes.data_as(_C_DP), n0,
                ctypes.byref(self._c_low), ctypes.byref(self._c_high), ctypes.byref(self._c_code),
                ctypes.byref(self._c_pend), ctypes.byref(self._c_comm),
                self._bits_ptr, self.nbits, ctypes.byref(self._c_pos),
                ctypes.byref(self._c_ent), 1 if self.track_entropy else 0,
            )
            self.committed = self._c_comm.value
            self.entropy_sum = self._c_ent.value
            return ks[idx]
        ck, cw, cdf, total, tot_w = _build_arith_direct(ks, ws)
        if cdf is None:
            return ck
        is_np = isinstance(cdf, np.ndarray)
        if self.track_entropy:
            inv = 1.0 / tot_w
            if is_np:
                p = cw * inv
                self.entropy_sum += float(-np.sum(p * np.log2(p)))
            else:
                self.entropy_sum += -sum((w * inv) * math.log2(w * inv) for w in cw)
        span = self.high - self.low + 1
        scaled = ((self.code - self.low + 1) * total - 1) // span
        idx = (int(np.searchsorted(cdf, scaled, side="right")) - 1) if is_np else (bisect_right(cdf, scaled) - 1)
        if idx < 0:
            idx = 0
        elif idx >= len(ck):
            idx = len(ck) - 1
        c_hi = int(cdf[idx + 1]) if is_np else cdf[idx + 1]
        c_lo = int(cdf[idx]) if is_np else cdf[idx]
        self.high = self.low + (span * c_hi) // total - 1
        self.low = self.low + (span * c_lo) // total
        while True:
            if self.high < _ARITH_HALF:
                self.committed += 1 + self.pending
                self.pending = 0
                self.low <<= 1
                self.high = (self.high << 1) | 1
                self.code = ((self.code << 1) & (_ARITH_FULL - 1)) | self._next_bit()
            elif self.low >= _ARITH_HALF:
                self.committed += 1 + self.pending
                self.pending = 0
                self.low = (self.low - _ARITH_HALF) << 1
                self.high = ((self.high - _ARITH_HALF) << 1) | 1
                self.code = (((self.code - _ARITH_HALF) << 1) & (_ARITH_FULL - 1)) | self._next_bit()
            elif self.low >= _ARITH_Q1 and self.high < _ARITH_Q3:
                self.pending += 1
                self.low = (self.low - _ARITH_Q1) << 1
                self.high = ((self.high - _ARITH_Q1) << 1) | 1
                self.code = (((self.code - _ARITH_Q1) << 1) & (_ARITH_FULL - 1)) | self._next_bit()
            else:
                break
        return ck[idx]

    def committed_bits(self) -> int:
        return self.committed


class ArithStegoDecoder:
    def __init__(self, strict: bool = True):
        self.strict = strict
        self.low = 0
        self.high = _ARITH_FULL - 1
        self.pending = 0
        self.out_bits: list[int] = []
        self.had_error = False
        if _C_ACCEL is not None:
            self._c_low = ctypes.c_uint64(self.low)
            self._c_high = ctypes.c_uint64(self.high)
            self._c_pend = ctypes.c_int(0)
            self._out_buf = (ctypes.c_uint8 * 4096)()
            self._out_n = ctypes.c_int(0)

    def _emit(self, bit: int) -> None:
        self.out_bits.append(bit)
        if self.pending:
            inv = 1 - bit
            self.out_bits.extend([inv] * self.pending)
            self.pending = 0

    def step(self, ks, ws, obs_key) -> None:
        n0 = len(ks)
        if n0 <= 1:
            return
        if _C_ACCEL is not None:
            arr = ws if (isinstance(ws, np.ndarray) and ws.dtype == np.float64 and ws.flags.c_contiguous) else np.asarray(ws, dtype=np.float64)
            try:
                obs_idx = ks.index(obs_key)
            except ValueError:
                obs_idx = -1
            found = _C_ACCEL.c_arith_decode_step(
                arr.ctypes.data_as(_C_DP), n0, obs_idx,
                ctypes.byref(self._c_low), ctypes.byref(self._c_high), ctypes.byref(self._c_pend),
                self._out_buf, 4096, ctypes.byref(self._out_n),
            )
            if found == 0:
                if self.strict:
                    raise ValueError(f"Arith decode mismatch: obs_key={obs_key!r} not in candidates")
                self.had_error = True
            on = self._out_n.value
            if on > 0:
                self.out_bits.extend(self._out_buf[:on])
            return
        ck, _, cdf, total, _ = _build_arith_direct(ks, ws)
        if cdf is None:
            return
        try:
            idx = ck.index(obs_key)
        except ValueError:
            if self.strict:
                raise ValueError(f"Arith decode mismatch: obs_key={obs_key!r} not in candidates[:5]={ck[:5]!r}")
            self.had_error = True
            idx = 0
        is_np = isinstance(cdf, np.ndarray)
        c_hi = int(cdf[idx + 1]) if is_np else cdf[idx + 1]
        c_lo = int(cdf[idx]) if is_np else cdf[idx]
        span = self.high - self.low + 1
        self.high = self.low + (span * c_hi) // total - 1
        self.low = self.low + (span * c_lo) // total
        while True:
            if self.high < _ARITH_HALF:
                self._emit(0)
                self.low <<= 1
                self.high = (self.high << 1) | 1
            elif self.low >= _ARITH_HALF:
                self._emit(1)
                self.low = (self.low - _ARITH_HALF) << 1
                self.high = ((self.high - _ARITH_HALF) << 1) | 1
            elif self.low >= _ARITH_Q1 and self.high < _ARITH_Q3:
                self.pending += 1
                self.low = (self.low - _ARITH_Q1) << 1
                self.high = ((self.high - _ARITH_Q1) << 1) | 1
            else:
                break


@dataclass(frozen=True)
class StegoSpec:
    mode: str = "plain"       # "plain", "huff", "arith"
    top_r: int | None = None  # for huff: 2,4,8,16,32,None(Full)
    scope: str = "all"        # "all", "lex_only", "atom_only"

    def encode_lex(self) -> bool:
        return self.mode != "plain" and self.scope in ("all", "lex_only")

    def encode_atom(self) -> bool:
        return self.mode != "plain" and self.scope in ("all", "atom_only")


def _make_coder(spec: StegoSpec, bits: list[int] | None, decode: bool = False, strict: bool = True, track_entropy: bool = True):
    if spec.mode == "plain":
        return None
    if decode:
        return ArithStegoDecoder(strict=strict) if spec.mode == "arith" else HuffmanStegoDecoder(spec.top_r, strict=strict)
    assert bits is not None
    return ArithStegoEncoder(bits, track_entropy=track_entropy) if spec.mode == "arith" else HuffmanStegoEncoder(bits, spec.top_r, track_entropy=track_entropy)


def _fast_sample_arr(ks, ws, rng):
    if isinstance(ws, np.ndarray):
        cdf = np.cumsum(ws)
        tot = float(cdf[-1])
        if tot <= 0.0:
            return ks[0]
        idx = int(np.searchsorted(cdf, rng.random() * tot, side="right"))
        return ks[idx if idx < len(ks) else len(ks) - 1]
    return v80._sample_arr(ks, ws, rng)


# =============================================================================
# 2. CANONICAL ROUND-TRIP GUARD FOR `P + M* + S` ASSEMBLY (100% EXACT DECODE)
# =============================================================================
def _finalize_assembled_word(p: str, ms: tuple[str, ...], s: str, slot: str, apply_gal: bool) -> str:
    w = p + "".join(ms) + s
    if not w:
        w = "ol"
    if apply_gal and slot == "after_fig" and w[0] in "tkpf":
        w = "o" + w
    return w


@lru_cache(maxsize=200000)
def _is_canonical_pms(p: str, ms: tuple[str, ...], s: str, slot: str, apply_gal: bool) -> bool:
    w = _finalize_assembled_word(p, ms, s, slot, apply_gal)
    return v80.decompose_chain(w) == (p, ms, s)


def _filter_valid_suffix_dist(ks_s, ps_s, p: str, ms: tuple[str, ...], slot: str, apply_gal: bool):
    fk, fp = [], []
    for sk, pr in zip(ks_s, ps_s):
        if pr > 0.0 and _is_canonical_pms(p, ms, sk, slot, apply_gal):
            fk.append(sk)
            fp.append(pr)
    return fk, fp


@lru_cache(maxsize=200000)
def _has_valid_suffix_for_pms(p: str, ms: tuple[str, ...], ks_s: tuple[str, ...], slot: str, apply_gal: bool) -> bool:
    for sk in ks_s:
        if _is_canonical_pms(p, ms, sk, slot, apply_gal):
            return True
    return False


def _merge_word_probs(words, probs, slot: str, apply_gal: bool, prev_w: str | None = None, rep_brake: float = 1.0, w2i: dict | None = None):
    if not (apply_gal and slot == "after_fig"):
        if rep_brake < 1.0 and prev_w is not None:
            idx = w2i.get(prev_w) if w2i is not None else None
            if idx is None and w2i is None:
                try:
                    idx = words.index(prev_w)
                except ValueError:
                    idx = None
            if idx is not None:
                probs[idx] *= rep_brake
        return words, probs
    acc: dict[str, float] = {}
    for w, pr in zip(words, probs):
        pr_f = float(pr)
        if pr_f <= 0.0:
            continue
        we = ("o" + w) if (w and w[0] in "tkpf") else w
        if rep_brake < 1.0 and prev_w is not None and we == prev_w:
            pr_f *= rep_brake
        acc[we] = acc.get(we, 0.0) + pr_f
    if not acc:
        w0 = words[0]
        we0 = ("o" + w0) if (w0 and w0[0] in "tkpf") else w0
        return [we0], [1.0]
    ks = sorted(acc.keys())
    return ks, [acc[k] for k in ks]


# =============================================================================
# 3. REFERENCE A (`Clean Compact-4k5`) UNIFIED ENCODE / DECODE ENGINE
# =============================================================================
def run_ref_a_folio(
    sg: dict,
    folio_lines: list[dict],
    seed: int,
    wave_mults: dict,
    spec: StegoSpec,
    payload_bits: list[int] | None = None,
    decode: bool = False,
    strict: bool = True,
    track_entropy: bool = True,
) -> dict:
    """
    Executes Reference A (`Clean Compact-4k5`) in plain, encode, or decode mode.
    When `spec.mode == "plain"`, executes exact standard generation (no stego).
    When `spec.mode in ("huff", "arith")`, encoder and decoder follow bit-identical
    synchronized routing and candidate sets -> 100.000% Bit-Exact reversibility.
    """
    if spec.mode == "plain" and not decode:
        gen = v82.gen_c12v4_folio(sg, folio_lines, seed=seed, wave_mults=wave_mults, apply_voynich_gal=True)
        return {"lines": gen, "bits_used": 0, "entropy_bits": 0.0, "out_bits": [], "had_error": False}

    rng = np.random.default_rng(seed)
    coder = _make_coder(spec, payload_bits, decode=decode, strict=strict, track_entropy=track_entropy)
    enc_lex = spec.encode_lex()
    enc_atom = spec.encode_atom()
    dfn = sg["decomp_fn"]
    loc_m: dict[str, float] = {}
    para_rec: list[str] = []
    W_REC, fol_a, loc_a, decay, core_mix, p_echo, rep_brake = 10, 0.28, 0.48, 0.90, 0.58, 0.048, 0.35
    tc = sg["top_m0s"]
    fav_m = set(rng.choice(tc, size=min(4, len(tc)), replace=False).tolist()) if tc else set()

    lex_base_probs = {}
    for sname, tbl in sg["lex_tables"].items():
        bp = tbl["probs"].copy()
        for i in range(len(bp)):
            m = wave_mults.get(tbl["pf_tags"][i], 1.0) * wave_mults.get(tbl["sf_tags"][i], 1.0)
            bt = tbl["bn_tags"][i]
            if bt is not None:
                m *= wave_mults.get(bt, 1.0)
            if tbl["m0s"][i] in fav_m:
                m *= (1.0 + fol_a)
            bp[i] *= m
        sb = float(bp.sum())
        if sb > 1e-12:
            bp /= sb
        lex_base_probs[sname] = bp

    use_tmpl = sg["n_templates"] > 0
    fix_p1_bal = sg["fix_p1_bal"]
    p1m_up, p1m_dn = sg["p1m_up"], sg["p1m_dn"]
    sl_map = sg["sl_map"]
    mode = sg["mode"]
    apply_gal = True

    def _suf_keys_for(p: str, ms: tuple[str, ...], slot: str, chosen_tmpl) -> tuple[str, ...]:
        dist_s = None
        if chosen_tmpl is not None:
            dist_s = sg["d_s_tmpl_sp"].get((slot, p, chosen_tmpl)) or sg["d_s_tmpl_p"].get((p, chosen_tmpl)) or sg["d_s_tmpl"].get(chosen_tmpl)
        if dist_s is None:
            last2 = ms[-2] if len(ms) >= 2 else "^"
            last1 = ms[-1] if len(ms) >= 1 else "^"
            dist_s = (
                sg["d_s_spml"].get((slot, p, last2, last1))
                or sg["d_s_spm"].get((slot, p, last1))
                or sg["d_s_pml"].get((p, last2, last1))
                or sg["d_s_pm"].get((p, last1))
                or sg["d_s_m1"].get(last1)
                or sg["d_s_sm"].get((slot, last1))
                or sg["d_s_sp"].get((slot, p))
                or sg["d_s_slot"].get(slot)
                or sg["g_s"]
            )
        return dist_s[0]

    def _suf_dist_for(p: str, ms: tuple[str, ...], slot: str, pe_cat: str, chosen_tmpl):
        dist_s = None
        used_slot_s = True
        if chosen_tmpl is not None:
            dist_s = sg["d_s_tmpl_sp"].get((slot, p, chosen_tmpl))
            if dist_s is None:
                used_slot_s = False
                dist_s = sg["d_s_tmpl_p"].get((p, chosen_tmpl)) or sg["d_s_tmpl"].get(chosen_tmpl)
        if dist_s is None:
            last2 = ms[-2] if len(ms) >= 2 else "^"
            last1 = ms[-1] if len(ms) >= 1 else "^"
            used_slot_s = True
            dist_s = sg["d_s_spml"].get((slot, p, last2, last1)) or sg["d_s_spm"].get((slot, p, last1))
            if dist_s is None:
                used_slot_s = False
                dist_s = (
                    sg["d_s_pml"].get((p, last2, last1))
                    or sg["d_s_pm"].get((p, last1))
                    or sg["d_s_m1"].get(last1)
                    or sg["d_s_sm"].get((slot, last1))
                    or sg["d_s_sp"].get((slot, p))
                    or sg["d_s_slot"].get(slot)
                    or sg["g_s"]
                )
        ks_s, ps_s_t = dist_s
        ps_s = list(ps_s_t)
        is_end_slot = slot in ("pend_last", "reg_end_y", "reg_end_ny")
        pe_sr = sg["pe_s_ratio"].get(pe_cat)
        r_s_sl = sg["r_s_slot"].get(slot) if not used_slot_s else None
        stem = p + "".join(ms)
        for i, sk in enumerate(ks_s):
            stag = v72._suf_tag("x" + sk) if sk else "sf:0"
            m_w = wave_mults.get(stag, 1.0)
            if r_s_sl and sk in r_s_sl:
                m_w *= (0.35 + 0.65 * r_s_sl[sk])
            if pe_sr and sk in pe_sr:
                m_w *= (0.70 + 0.30 * pe_sr[sk])
            if apply_gal and not used_slot_s and sk.endswith("m"):
                m_w *= (2.0 if is_end_slot else 0.08)
            if apply_gal and v82.aud._has_collision_v3(stem, sk):
                m_w *= 0.01
            ps_s[i] *= m_w
        return ks_s, ps_s

    def _assemble_step(slot: str, pf_mult: float, prev_m0: str | None, pe_cat: str, obs_w: str | None):
        obs_p, obs_ms, obs_s = dfn(obs_w) if obs_w is not None else ("", (), "")

        # 1. Prefix P
        ks_p, ps_p_t = sg["d_slot_pe_p"].get((slot, pe_cat)) or sg["d_slot_p"].get(slot) or sg["g_p"]
        pe_pr = sg["pe_p_ratio"].get(pe_cat) if (slot, pe_cat) not in sg["d_slot_pe_p"] else None
        ps_p = []
        for i, pk in enumerate(ks_p):
            m = wave_mults.get(
                "pf:qo" if pk == "qo" else ("pf:o" if pk == "o" else ("pf:cor" if pk in ("d", "s", "l", "r", "y") else "pf:bare")),
                1.0,
            )
            if pe_pr and pk in pe_pr:
                m *= (0.5 + 0.5 * pe_pr[pk])
            ps_p.append(ps_p_t[i] * m)

        if enc_atom:
            if decode:
                coder.step(ks_p, ps_p, obs_p)
                p = obs_p
            else:
                p = coder.step(ks_p, ps_p)
        else:
            p = v80._sample_arr(ks_p, ps_p, rng)

        rmap = sg["m1_trans_ratio"].get(prev_m0) if prev_m0 else None
        pe_mr = sg["pe_m0_ratio"].get(pe_cat)

        # 2. Template gate (synchronized via rng) + Template or Free M*
        chosen_tmpl = None
        if use_tmpl:
            tdist = sg["d_tmpl_sp"].get((slot, p)) or sg["d_tmpl_p"].get(p)
            if tdist is not None:
                ks_t, ps_t_raw = tdist
                if enc_atom:
                    vt_cache = sg.get("_valid_tmpl_cache")
                    if vt_cache is None:
                        vt_cache = {}
                        sg["_valid_tmpl_cache"] = vt_cache
                    ckey = (slot, p, apply_gal)
                    cached = vt_cache.get(ckey)
                    if cached is None:
                        p_none_c = 0.0
                        v_items = []
                        for i, tk in enumerate(ks_t):
                            if tk is None:
                                p_none_c = ps_t_raw[i]
                                continue
                            pr0 = ps_t_raw[i]
                            if pr0 <= 0.0:
                                continue
                            ks_s_chk = _suf_keys_for(p, tk, slot, tk)
                            if not _has_valid_suffix_for_pms(p, tk, ks_s_chk, slot, apply_gal):
                                continue
                            has_pf = any(("p" in x or "f" in x) for x in tk)
                            has_ch = any("ch" in x for x in tk)
                            has_sh = (not has_ch) and any("sh" in x for x in tk)
                            v_items.append((tk, tk[0], pr0, has_pf, has_ch, has_sh))
                        cached = (p_none_c, v_items)
                        vt_cache[ckey] = cached
                    p_none, v_items = cached
                    if v_items and rng.random() >= p_none:
                        w_ch = wave_mults.get("bn:ch", 1.0)
                        w_sh = wave_mults.get("bn:sh", 1.0)
                        w_okot = wave_mults.get("pf:okot", 1.0)
                        w_chsh = wave_mults.get("pf:chsh", 1.0)
                        valid_tk, valid_tp = [], []
                        for tk, ak, pr0, has_pf, has_ch, has_sh in v_items:
                            m = 1.0
                            if apply_gal and pf_mult != 1.0 and has_pf:
                                m *= pf_mult
                            if ak in fav_m:
                                m *= (1.0 + fol_a)
                            if ak in loc_m:
                                m *= (1.0 + loc_a * loc_m[ak])
                            if rmap and ak in rmap:
                                m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                            if pe_mr and ak in pe_mr:
                                m *= (0.65 + 0.35 * pe_mr[ak])
                            if has_ch:
                                m *= w_ch
                            elif has_sh:
                                m *= w_sh
                            if p == "o" and ak in ("k", "t"):
                                m *= w_okot
                            elif p == "" and ak in ("ch", "sh"):
                                m *= w_chsh
                            valid_tk.append(tk)
                            valid_tp.append(pr0 * m)
                        if decode:
                            coder.step(valid_tk, valid_tp, obs_ms)
                            chosen_tmpl = obs_ms
                        else:
                            chosen_tmpl = coder.step(valid_tk, valid_tp)
                else:
                    none_idx = None
                    for i, tk in enumerate(ks_t):
                        if tk is None:
                            none_idx = i
                            break
                    ps_t = list(ps_t_raw)
                    t_before, t_after = 0.0, 0.0
                    for i, tk in enumerate(ks_t):
                        if tk is None:
                            continue
                        t_before += ps_t_raw[i]
                        ak = tk[0]
                        m = 1.0
                        if apply_gal and pf_mult != 1.0 and any(("p" in x or "f" in x) for x in tk):
                            m *= pf_mult
                        if ak in fav_m:
                            m *= (1.0 + fol_a)
                        if ak in loc_m:
                            m *= (1.0 + loc_a * loc_m[ak])
                        if rmap and ak in rmap:
                            m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                        if pe_mr and ak in pe_mr:
                            m *= (0.65 + 0.35 * pe_mr[ak])
                        if any("ch" in x for x in tk):
                            m *= wave_mults.get("bn:ch", 1.0)
                        elif any("sh" in x for x in tk):
                            m *= wave_mults.get("bn:sh", 1.0)
                        if p == "o" and ak in ("k", "t"):
                            m *= wave_mults.get("pf:okot", 1.0)
                        elif p == "" and ak in ("ch", "sh"):
                            m *= wave_mults.get("pf:chsh", 1.0)
                        ps_t[i] *= m
                        t_after += ps_t[i]
                    if none_idx is not None and t_after > 1e-12 and t_before > 1e-12:
                        sc = t_before / t_after
                        for i, tk in enumerate(ks_t):
                            if tk is not None:
                                ps_t[i] *= sc
                    chosen_tmpl = v80._sample_arr(ks_t, ps_t, rng)

        if chosen_tmpl is not None:
            ms = tuple(chosen_tmpl)
        else:
            ms_list: list[str] = []
            prev2, prev1 = "^0", "^"
            max_steps = 3 if slot == "before_fig" else 5
            r_m0_sl = sg["r_m0_slot"].get(slot)
            for step_i in range(max_steps):
                if step_i == 0:
                    dist = sg["d_m3_slot"].get((slot, p)) or sg["d_m0_p"].get(p) or sg["d_m3"].get((p, prev2, prev1)) or sg["d_m2"].get((prev2, prev1)) or sg["g_m"]
                elif step_i == 1 and slot == "before_fig" and ("before_fig_2", prev1) in sg["d_m3_slot"]:
                    dist = sg["d_m3_slot"][("before_fig_2", prev1)]
                else:
                    dist = sg["d_m3"].get((p, prev2, prev1)) or sg["d_m2"].get((prev2, prev1)) or sg["d_m1"].get(prev1)
                    if dist is None:
                        break
                ks_a, ps_a_t = dist
                if step_i == 0:
                    ps_a = list(ps_a_t)
                    for i, ak in enumerate(ks_a):
                        if ak == "<E>":
                            continue
                        m = 1.0
                        if r_m0_sl and ak in r_m0_sl:
                            m *= r_m0_sl[ak]
                        if apply_gal and pf_mult != 1.0 and ("p" in ak or "f" in ak):
                            m *= pf_mult
                        if ak in fav_m:
                            m *= (1.0 + fol_a)
                        if ak in loc_m:
                            m *= (1.0 + loc_a * loc_m[ak])
                        if rmap and ak in rmap:
                            m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                        if pe_mr and ak in pe_mr:
                            m *= (0.65 + 0.35 * pe_mr[ak])
                        if "ch" in ak:
                            m *= wave_mults.get("bn:ch", 1.0)
                        elif "sh" in ak:
                            m *= wave_mults.get("bn:sh", 1.0)
                        if p == "o" and ak in ("k", "t"):
                            m *= wave_mults.get("pf:okot", 1.0)
                        elif p == "" and ak in ("ch", "sh"):
                            m *= wave_mults.get("pf:chsh", 1.0)
                        ps_a[i] *= m
                else:
                    ps_a = list(ps_a_t)

                if enc_atom:
                    # Filter candidates to guarantee canonical round-trip at final suffix step
                    f_ka, f_pa = [], []
                    for ak, pr in zip(ks_a, ps_a):
                        if pr <= 0.0:
                            continue
                        cand_ms = tuple(ms_list) if ak == "<E>" else tuple(ms_list + [ak])
                        ks_s_chk = _suf_keys_for(p, cand_ms, slot, None)
                        if _has_valid_suffix_for_pms(p, cand_ms, ks_s_chk, slot, apply_gal):
                            f_ka.append(ak)
                            f_pa.append(pr)
                    if not f_ka:
                        break
                    if decode:
                        a_obs = obs_ms[step_i] if step_i < len(obs_ms) else "<E>"
                        coder.step(f_ka, f_pa, a_obs)
                        a = a_obs
                    else:
                        a = coder.step(f_ka, f_pa)
                else:
                    a = v80._sample_arr(ks_a, ps_a, rng)
                if a == "<E>":
                    break
                ms_list.append(a)
                prev2, prev1 = prev1, a
                if len(p) + sum(len(x) for x in ms_list) >= 8:
                    break
            ms = tuple(ms_list)

        # 3. Suffix S
        ks_s, ps_s = _suf_dist_for(p, ms, slot, pe_cat, chosen_tmpl)
        if enc_atom:
            fk_s, fp_s = _filter_valid_suffix_dist(ks_s, ps_s, p, ms, slot, apply_gal)
            if not fk_s:
                fk_s, fp_s = list(ks_s), list(ps_s)
            if decode:
                coder.step(fk_s, fp_s, obs_s)
                s = obs_s
            else:
                s = coder.step(fk_s, fp_s)
        else:
            s = v80._sample_arr(ks_s, ps_s, rng)

        if decode:
            return obs_w, (obs_ms[0] if obs_ms else "")
        w = _finalize_assembled_word(p, ms, s, slot, apply_gal)
        ms_dec = dfn(w)[1]
        return w, (ms_dec[0] if ms_dec else "")

    n_l = len(folio_lines)
    is_para_last = [i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"] for i in range(n_l)]
    out_lines = []
    cur_para = None
    for idx_l, ln in enumerate(folio_lines):
        pid = ln["para_id"]
        orig_ws = ln["words"]
        L = len(orig_ws)
        aft_set = ln.get("after_fig_idx", set())
        bef_set = ln.get("before_fig_idx", set())
        is_p1 = bool(ln.get("is_para_start", False))
        last_line = is_para_last[idx_l]
        if pid != cur_para:
            cur_para = pid
            loc_m = {k: v * 0.20 for k, v in loc_m.items() if v > 0.08}
            para_rec = []
        ws: list[str] = []
        m0_prev: str | None = None
        for j in range(L):
            obs_w = orig_ws[j] if decode else None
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

            pf_mult = (p1m_up if is_p1 else p1m_dn) if (apply_gal and fix_p1_bal and j >= 1) else 1.0
            prev_w = ws[-1] if j > 0 else None
            pe_cat = v81._fine_prev_end(prev_w if (j > 0 and j not in aft_set) else None)

            # Route 1: Bigram gate
            bi_hit = False
            if sg["k_lex"] > 0 and j > 0 and j not in aft_set:
                bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
                bm = sg["fast_bi_w"].get(bpos, {})
                if prev_w in bm:
                    pt, bks, bps, bpfs, bsfs, bbns = bm[prev_w]
                    if rng.random() < pt:
                        bi_hit = True
                        w_ps = [
                            bps[i] * wave_mults.get(bpfs[i], 1.0) * wave_mults.get(bsfs[i], 1.0) * (wave_mults.get(bbns[i], 1.0) if bbns[i] else 1.0)
                            for i in range(len(bks))
                        ]
                        if enc_lex:
                            if decode:
                                coder.step(bks, w_ps, obs_w)
                                w = obs_w
                            else:
                                w = coder.step(bks, w_ps)
                        else:
                            w = v80._sample_arr(bks, w_ps, rng)
                            if decode:
                                w = obs_w
                        ms0 = dfn(w)[1]
                        m0 = ms0[0] if ms0 else ""

            if not bi_hit:
                # Route 2: Echo gate (synchronized rng, 0 stego bits)
                echo_hit = False
                if apply_gal and j > 0 and j not in aft_set and para_rec and rng.random() < p_echo:
                    elig = [x for x in para_rec[-W_REC:] if x != prev_w and len(x) >= 4]
                    if elig:
                        bw = elig[max(int(rng.integers(0, len(elig))), int(rng.integers(0, len(elig))))]
                        cand = v82.aud._part_echo_v3_clean(bw, sg, slot, rng)
                        if cand is not None and cand != prev_w:
                            echo_hit = True
                            w = obs_w if decode else cand
                            ms0 = dfn(w)[1]
                            m0 = ms0[0] if ms0 else ""

                if not echo_hit:
                    # Route 3: Lexicon table gate
                    skey = sl_map.get(slot, slot)
                    if sg["k_lex"] > 0 and skey in lex_base_probs and rng.random() < sg["p_use_lex"].get(slot, 0.0):
                        tbl = sg["lex_tables"][skey]
                        if "_grp_idx" not in tbl:
                            m0_g, p_g, s_g = defaultdict(list), defaultdict(list), defaultdict(list)
                            pf_ix = []
                            w2i = {}
                            n_w = len(tbl["words"])
                            for ii, ww in enumerate(tbl["words"]):
                                w2i[ww] = ii
                                m0_g[tbl["m0s"][ii]].append(ii)
                                p_g[tbl["p_parts"][ii]].append(ii)
                                s_g[tbl["s_parts"][ii]].append(ii)
                                if tbl["has_pf"][ii]:
                                    pf_ix.append(ii)
                            m0_arrs = {k: np.array(v, dtype=np.intp) for k, v in m0_g.items()}
                            p_arrs = {k: np.array(v, dtype=np.intp) for k, v in p_g.items()}
                            s_arrs = {k: np.array(v, dtype=np.intp) for k, v in s_g.items()}
                            m1_mult_c = {}
                            for mprev_k, rm in sg["m1_trans_ratio"].items():
                                vec = np.ones(n_w, dtype=np.float64)
                                touched = False
                                for mk, rv in rm.items():
                                    ix = m0_arrs.get(mk)
                                    if ix is not None:
                                        vec[ix] *= ((1.0 - core_mix) + core_mix * rv)
                                        touched = True
                                if touched:
                                    m1_mult_c[mprev_k] = vec
                            pe_mult_c = {}
                            pe_keys = set(sg["pe_p_ratio"].keys()) | set(sg["pe_s_ratio"].keys())
                            for pek in pe_keys:
                                vec = np.ones(n_w, dtype=np.float64)
                                touched = False
                                pr_d = sg["pe_p_ratio"].get(pek)
                                if pr_d:
                                    for pk, rv in pr_d.items():
                                        ix = p_arrs.get(pk)
                                        if ix is not None:
                                            vec[ix] *= (0.55 + 0.45 * rv)
                                            touched = True
                                sr_d = sg["pe_s_ratio"].get(pek)
                                if sr_d:
                                    for sk, rv in sr_d.items():
                                        ix = s_arrs.get(sk)
                                        if ix is not None:
                                            vec[ix] *= (0.75 + 0.25 * rv)
                                            touched = True
                                if touched:
                                    pe_mult_c[pek] = vec
                            tbl["_grp_idx"] = (m0_arrs, np.array(pf_ix, dtype=np.intp), w2i, m1_mult_c, pe_mult_c)
                        m0_g, pf_ix, w2i, m1_mult_c, pe_mult_c = tbl["_grp_idx"]
                        probs = lex_base_probs[skey].copy()
                        if apply_gal and pf_mult != 1.0 and len(pf_ix):
                            probs[pf_ix] *= pf_mult
                        if loc_m:
                            for mk, lv in loc_m.items():
                                ix = m0_g.get(mk)
                                if ix is not None:
                                    probs[ix] *= (1.0 + loc_a * lv)
                        if j > 0 and j not in aft_set:
                            if m0_prev:
                                mm = m1_mult_c.get(m0_prev)
                                if mm is not None:
                                    probs *= mm
                            pm = pe_mult_c.get(pe_cat)
                            if pm is not None:
                                probs *= pm
                        # Apply repeat-brake explicitly to candidate prior (1-pass exact reversibility)
                        eff_ks, eff_ps = _merge_word_probs(
                            tbl["words"], probs, slot, apply_gal,
                            prev_w=prev_w if j > 0 else None, rep_brake=rep_brake, w2i=w2i,
                        )
                        if enc_lex:
                            if decode:
                                coder.step(eff_ks, eff_ps, obs_w)
                                w = obs_w
                            else:
                                w = coder.step(eff_ks, eff_ps)
                        else:
                            w = _fast_sample_arr(eff_ks, eff_ps, rng)
                            if decode:
                                w = obs_w
                        ms0 = dfn(w)[1]
                        m0 = ms0[0] if ms0 else ""
                    else:
                        # Route 4: P + M* + S Assembly
                        w, m0 = _assemble_step(slot, pf_mult, m0_prev if (j > 0 and j not in aft_set) else None, pe_cat, obs_w)

            ws.append(w)
            loc_m = {k: v * decay for k, v in loc_m.items() if v * decay > 0.04}
            if m0:
                loc_m[m0] = min(2.0, loc_m.get(m0, 0.0) + 1.0)
            if len(w) >= 3:
                para_rec.append(w)
                if len(para_rec) > W_REC * 2:
                    del para_rec[: len(para_rec) - W_REC]
            m0_prev = m0

        if not decode:
            d = dict(ln)
            d["words"] = ws
            out_lines.append(d)

    if decode:
        return {"out_bits": coder.out_bits, "had_error": coder.had_error}
    return {
        "lines": out_lines,
        "bits_used": coder.committed_bits(),
        "entropy_bits": coder.entropy_sum,
        "out_bits": [],
        "had_error": False,
    }


# =============================================================================
# 4. REFERENCE B (`v8.5` UNIFIED CORE `Compact-DM-Smooth`) ENCODE / DECODE
# =============================================================================
def _smooth_backoff_dist(levels: list[tuple[tuple | None, object]], lam: float, universe: list) -> tuple[list, list[float]]:
    """Exact marginal distribution of `_smooth_backoff_sample` (identical to `_smooth_backoff_prob`)."""
    active = [(dt, wfn) for dt, wfn in levels if dt is not None and len(dt[0]) > 0]
    if not active:
        u = 1.0 / max(1, len(universe))
        return list(universe), [u] * len(universe)
    if lam <= 0.0:
        dt, wfn = active[0]
        ks, ps = dt
        ws = ps if wfn is None else wfn(ks, ps)
        tot = sum(float(w) for w in ws if float(w) > 0.0)
        if tot <= 1e-15:
            u = 1.0 / max(1, len(universe))
            return list(universe), [u] * len(universe)
        out_k, out_p = [], []
        for k, w in zip(ks, ws):
            wf = float(w)
            if wf > 0.0:
                out_k.append(k)
                out_p.append(wf / tot)
        return out_k, out_p

    # Exact mixture: sum_{r=0}^{R-1} (1-lam)*lam^r * P_r(x) + lam^R * Unif(universe)
    acc: dict = {}
    u_mass = (lam ** len(active)) / max(1, len(universe))
    for k in universe:
        acc[k] = u_mass
    w_lvl = 1.0 - lam
    for dt, wfn in active:
        ks, ps = dt
        ws = ps if wfn is None else wfn(ks, ps)
        tot = sum(float(w) for w in ws if float(w) > 0.0)
        if tot > 1e-15:
            scale = w_lvl / tot
            for k, w in zip(ks, ws):
                wf = float(w)
                if wf > 0.0:
                    acc[k] = acc.get(k, 0.0) + wf * scale
        else:
            add_u = w_lvl / max(1, len(universe))
            for k in universe:
                acc[k] += add_u
        w_lvl *= lam
    ks_out = [k for k, v in acc.items() if v > 0.0]
    ps_out = [acc[k] for k in ks_out]
    return ks_out, ps_out


def run_ref_b_folio(
    sg: dict,
    folio_lines: list[dict],
    seed: int,
    cfg: cdm.CompactDMSmoothConfig,
    topic_mults: tuple[dict, dict, dict] | None,
    spec: StegoSpec,
    payload_bits: list[int] | None = None,
    decode: bool = False,
    strict: bool = True,
    track_entropy: bool = True,
) -> dict:
    """
    Executes Reference B (`v8.5 Compact-DM-Smooth`, unified `sample == score` mode)
    in plain, encode, or decode mode with 100.000% Bit-Exact reversibility.
    """
    rng = np.random.default_rng(seed)
    coder = _make_coder(spec, payload_bits, decode=decode, strict=strict, track_entropy=track_entropy)
    enc_lex = spec.encode_lex()
    enc_atom = spec.encode_atom()
    dfn = sg["decomp_fn"]
    loc_m: dict[str, float] = {}
    loc_a, decay, core_mix = 0.48, 0.90, 0.58
    use_tmpl = sg["n_templates"] > 0
    sl_map = sg["sl_map"]
    mode = sg["mode"]
    allow_P, allow_M, allow_S, allow_T = sg["allow_P"], sg["allow_M"], sg["allow_S"], sg["allow_T"]
    univ_P = sorted(allow_P)
    univ_M = sorted(allow_M) + ["<E>"]
    univ_S = sorted(allow_S)
    univ_T_nonempty = sorted(allow_T)
    nT = max(1, len(allow_T) + 1)
    lam = cfg.lam
    ap, am, as_, aw = cfg.alpha_p, cfg.alpha_m, cfg.alpha_s, cfg.alpha_w
    gal = cfg.apply_voynich_gal
    tp, tm, ts = topic_mults if topic_mults is not None else (None, None, None)

    p0_p = cdm._prior_dict(sg["g_p"])
    p0_m = cdm._prior_dict(sg["g_m"])
    p0_s = cdm._prior_dict(sg["g_s"])

    cnt_p: dict[str, int] = {}
    tot_p = 0
    cnt_m0: dict[str, int] = {}
    tot_m0 = 0
    cnt_s: dict[str, int] = {}
    tot_s = 0
    polya_ks: list[str] = []
    polya_idx: dict[str, int] = {}
    polya_buf = np.empty(max(64, sum(len(ln["words"]) for ln in folio_lines) + 8), dtype=np.float64)
    tot_w = 0

    univ_S_tup = tuple(univ_S)
    lex_base_b: dict[str, np.ndarray] = {}

    def _suf_keys_b(p: str, ms: tuple[str, ...], slot: str, dist_tmpl_s) -> tuple[str, ...]:
        if lam > 0.0:
            return univ_S_tup
        if dist_tmpl_s is not None:
            return dist_tmpl_s[0]
        l2 = ms[-2] if len(ms) >= 2 else "^"
        l1 = ms[-1] if len(ms) >= 1 else "^"
        for dt in (
            sg["d_s_spml"].get((slot, p, l2, l1)),
            sg["d_s_spm"].get((slot, p, l1)),
            sg["d_s_pml"].get((p, l2, l1)),
            sg["d_s_pm"].get((p, l1)),
            sg["d_s_m1"].get(l1),
            sg["g_s"],
        ):
            if dt is not None and len(dt[0]) > 0:
                return dt[0]
        return univ_S_tup

    def _pick_backoff_dist(levels, universe):
        """
        PRNG-synchronized level selection matching `cdm._smooth_backoff_sample` 1-to-1.
        Marginal output distribution is mathematically identical to full mixture `_smooth_backoff_prob`,
        while evaluating only 1 level in (1 - lam) = 98% of tokens (5x speedup).
        """
        active = [(dt, wfn) for dt, wfn in levels if dt is not None and len(dt[0]) > 0]
        if not active:
            return universe, [1.0] * len(universe)
        if lam <= 0.0:
            dt, wfn = active[0]
            ks, ps = dt
            ws = ps if wfn is None else wfn(ks, ps)
            return ks, ws
        for dt, wfn in active:
            if rng.random() >= lam:
                ks, ps = dt
                ws = ps if wfn is None else wfn(ks, ps)
                return ks, ws
        return universe, [1.0] * len(universe)

    def _suf_dist_b(p: str, ms: tuple[str, ...], slot: str, pe_cat: str, dist_tmpl_s):
        l2 = ms[-2] if len(ms) >= 2 else "^"
        l1 = ms[-1] if len(ms) >= 1 else "^"
        levels = []
        if dist_tmpl_s is not None:
            levels.append((dist_tmpl_s, False))
        for dt, usr in (
            (sg["d_s_spml"].get((slot, p, l2, l1)), False),
            (sg["d_s_spm"].get((slot, p, l1)), False),
            (sg["d_s_pml"].get((p, l2, l1)), True),
            (sg["d_s_pm"].get((p, l1)), True),
            (sg["d_s_m1"].get(l1), True),
            (sg["g_s"], True),
        ):
            if dt is not None and len(dt[0]) > 0:
                levels.append((dt, usr))
        if not levels:
            return univ_S, [1.0] * len(univ_S)
        chosen = None
        if lam <= 0.0:
            chosen = levels[0]
        else:
            for item in levels:
                if rng.random() >= lam:
                    chosen = item
                    break
        if chosen is None:
            return univ_S, [1.0] * len(univ_S)
        dt, usr = chosen
        ks, ps = dt
        if as_ <= 0.0:
            is_end_slot = slot in ("pend_last", "reg_end_y", "reg_end_ny")
            pe_sr = sg["pe_s_ratio"].get(pe_cat)
            r_s_sl = sg["r_s_slot"].get(slot) if usr else None
            stem = p + "".join(ms)
            out = []
            for sk, pr in zip(ks, ps):
                m = ts.get(sk, 1.0) if ts is not None else 1.0
                if r_s_sl and sk in r_s_sl:
                    m *= (0.35 + 0.65 * r_s_sl[sk])
                if pe_sr and sk in pe_sr:
                    m *= (0.70 + 0.30 * pe_sr[sk])
                if gal and usr and sk.endswith("m"):
                    m *= (2.0 if is_end_slot else 0.08)
                if gal and v82.aud._has_collision_v3(stem, sk):
                    m *= 0.01
                out.append(pr * m)
            return ks, out
        wfn = cdm._make_suf_weight_fn(sg, p, ms, slot, pe_cat, gal, None, usr, cnt_s, tot_s, p0_s, as_, ts)
        return ks, wfn(ks, ps)

    def _assemble_b(slot: str, prev_m0: str | None, pe_cat: str, obs_w: str | None) -> str:
        obs_p, obs_ms, obs_s = dfn(obs_w) if obs_w is not None else ("", (), "")
        # 1. Prefix P (synchronized level selection)
        pe_pr = sg["pe_p_ratio"].get(pe_cat)
        if ap <= 0.0:
            if pe_pr is None and tp is None:
                wp = None
            else:
                def wp(ks, ps):
                    return [
                        pr * (tp.get(pk, 1.0) if tp is not None else 1.0) * ((0.5 + 0.5 * pe_pr[pk]) if (pe_pr and pk in pe_pr) else 1.0)
                        for pk, pr in zip(ks, ps)
                    ]
            wp_no_pe = (lambda ks, ps: [pr * tp.get(pk, 1.0) for pk, pr in zip(ks, ps)]) if tp is not None else None
        else:
            wp = cdm._make_prefix_weight_fn(pe_pr, None, cnt_p, tot_p, p0_p, ap, tp)
            wp_no_pe = cdm._make_prefix_weight_fn(None, None, cnt_p, tot_p, p0_p, ap, tp)
        p_levels = []
        if (slot, pe_cat) in sg["d_slot_pe_p"]:
            p_levels.append((sg["d_slot_pe_p"][(slot, pe_cat)], wp_no_pe))
        if slot in sg["d_slot_p"]:
            p_levels.append((sg["d_slot_p"][slot], wp))
        p_levels.append((sg["g_p"], wp))
        ks_p, ps_p = _pick_backoff_dist(p_levels, univ_P)
        if enc_atom:
            if decode:
                coder.step(ks_p, ps_p, obs_p)
                p = obs_p
            else:
                p = coder.step(ks_p, ps_p)
        else:
            p = v80._sample_arr(ks_p, ps_p, rng)

        rmap = sg["m1_trans_ratio"].get(prev_m0) if prev_m0 else None
        pe_mr = sg["pe_m0_ratio"].get(pe_cat)

        # 2. Template gate (synchronized rng) + Template or Free M*
        chosen_tmpl = None
        tdist = (sg["d_tmpl_sp"].get((slot, p)) or sg["d_tmpl_p"].get(p)) if use_tmpl else None
        if tdist is not None:
            if lam > 0.0 and rng.random() < lam:
                # Uniform backoff over [None] + univ_T_nonempty
                if enc_atom:
                    if rng.random() >= (1.0 / nT):
                        valid_tk = [tk for tk in univ_T_nonempty if _has_valid_suffix_for_pms(p, tk, univ_S_tup, "", False)]
                        if valid_tk:
                            if decode:
                                coder.step(valid_tk, [1.0] * len(valid_tk), obs_ms)
                                chosen_tmpl = obs_ms
                            else:
                                chosen_tmpl = coder.step(valid_tk, [1.0] * len(valid_tk))
                else:
                    idx_u = int(rng.integers(0, nT))
                    chosen_tmpl = None if idx_u == 0 else univ_T_nonempty[idx_u - 1]
            else:
                ks_t, ps_t = cdm._compute_tmpl_dist(tdist, loc_m, rmap, pe_mr, loc_a, core_mix, p, None, 0.0, None, cnt_m0, tot_m0, p0_m, am, tm)
                if enc_atom:
                    p_none = 0.0
                    for tk, pr in zip(ks_t, ps_t):
                        if tk is None:
                            p_none = pr
                            break
                    if rng.random() >= p_none:
                        valid_tk, valid_tp = [], []
                        for tk, pr in zip(ks_t, ps_t):
                            if tk is None or pr <= 0.0:
                                continue
                            if _has_valid_suffix_for_pms(p, tk, univ_S_tup, "", False):
                                valid_tk.append(tk)
                                valid_tp.append(pr)
                        if valid_tk:
                            if decode:
                                coder.step(valid_tk, valid_tp, obs_ms)
                                chosen_tmpl = obs_ms
                            else:
                                chosen_tmpl = coder.step(valid_tk, valid_tp)
                else:
                    chosen_tmpl = v80._sample_norm(ks_t, ps_t, rng)

        if chosen_tmpl is not None:
            ms = tuple(chosen_tmpl)
            dist_s_t = sg["d_s_tmpl_sp"].get((slot, p, ms)) or sg["d_s_tmpl_p"].get((p, ms)) or sg["d_s_tmpl"].get(ms)
        else:
            ms_list: list[str] = []
            prev2, prev1 = "^0", "^"
            max_steps = 3 if slot == "before_fig" else 5
            r_m0_sl = sg["r_m0_slot"].get(slot)
            if am <= 0.0:
                def wm0(ks, ps):
                    out = []
                    for ak, pr in zip(ks, ps):
                        if ak == "<E>":
                            out.append(pr)
                            continue
                        m = tm.get(ak, 1.0) if tm is not None else 1.0
                        if ak in loc_m:
                            m *= (1.0 + loc_a * loc_m[ak])
                        if rmap and ak in rmap:
                            m *= ((1.0 - core_mix) + core_mix * rmap[ak])
                        if pe_mr and ak in pe_mr:
                            m *= (0.65 + 0.35 * pe_mr[ak])
                        if r_m0_sl and ak in r_m0_sl:
                            m *= (0.45 + 0.55 * r_m0_sl[ak])
                        out.append(pr * m)
                    return out
            else:
                wm0 = cdm._make_m0_weight_fn(loc_m, rmap, pe_mr, r_m0_sl, loc_a, core_mix, p, None, 0.0, None, cnt_m0, tot_m0, p0_m, am, tm)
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
                ks_a, ps_a = _pick_backoff_dist(lvls, univ_M)
                if enc_atom:
                    f_ka, f_pa = [], []
                    for ak, pr in zip(ks_a, ps_a):
                        if pr <= 0.0:
                            continue
                        cand_ms = tuple(ms_list) if ak == "<E>" else tuple(ms_list + [ak])
                        if _has_valid_suffix_for_pms(p, cand_ms, univ_S_tup, "", False):
                            f_ka.append(ak)
                            f_pa.append(pr)
                    if not f_ka:
                        break
                    if decode:
                        a_obs = obs_ms[step_i] if step_i < len(obs_ms) else "<E>"
                        coder.step(f_ka, f_pa, a_obs)
                        a = a_obs
                    else:
                        a = coder.step(f_ka, f_pa)
                else:
                    a = v80._sample_arr(ks_a, ps_a, rng)
                if a == "<E>":
                    break
                ms_list.append(a)
                prev2, prev1 = prev1, a
                if len(p) + sum(len(x) for x in ms_list) >= 8:
                    break
            ms = tuple(ms_list)
            dist_s_t = None

        # 3. Suffix S (synchronized level selection, canonical round-trip guaranteed)
        ks_s, ps_s = _suf_dist_b(p, ms, slot, pe_cat, dist_s_t)
        if enc_atom:
            fk_s, fp_s = _filter_valid_suffix_dist(ks_s, ps_s, p, ms, "", False)
            if not fk_s:
                fk_s, fp_s = _filter_valid_suffix_dist(univ_S, [1.0] * len(univ_S), p, ms, "", False)
            if not fk_s:
                fk_s, fp_s = list(ks_s), list(ps_s)
            if decode:
                coder.step(fk_s, fp_s, obs_s)
                s = obs_s
            else:
                s = coder.step(fk_s, fp_s)
        else:
            s = v80._sample_arr(ks_s, ps_s, rng)

        if decode:
            return obs_w
        w = p + "".join(ms) + s
        return w if w else "ol"

    n_l = len(folio_lines)
    is_para_last = [i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"] for i in range(n_l)]
    out_lines = []
    cur_para = None
    for idx_l, ln in enumerate(folio_lines):
        pid = ln["para_id"]
        orig_ws = ln["words"]
        L = len(orig_ws)
        aft_set = ln.get("after_fig_idx", set())
        bef_set = ln.get("before_fig_idx", set())
        is_p1 = bool(ln.get("is_para_start", False))
        last_line = is_para_last[idx_l]
        if pid != cur_para:
            cur_para = pid
            loc_m = {k: v * 0.20 for k, v in loc_m.items() if v > 0.08}
        ws: list[str] = []
        m0_prev: str | None = None
        for j in range(L):
            obs_w = orig_ws[j] if decode else None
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

            # Route 0: Word-level Polya Urn reuse gate (synchronized rng)
            if aw > 0.0 and tot_w > 0 and rng.random() < (float(tot_w) / (aw + float(tot_w))):
                p_ws_v = polya_buf[: len(polya_ks)]
                if enc_lex:
                    if decode:
                        coder.step(polya_ks, p_ws_v, obs_w)
                        w = obs_w
                    else:
                        w = coder.step(polya_ks, p_ws_v)
                else:
                    w = _fast_sample_arr(polya_ks, p_ws_v, rng)
                    if decode:
                        w = obs_w
            else:
                # Route 1: Bigram gate
                bi_hit = False
                if sg["k_lex"] > 0 and j > 0 and j not in aft_set:
                    bpos = "all" if mode != "full" else ("after_start" if j == 1 else ("end" if j == L - 1 else "mid"))
                    bm_d = sg["fast_bi_w"].get(bpos, {})
                    if prev_w in bm_d:
                        pt, bks, bps, _, _, _ = bm_d[prev_w]
                        if rng.random() < pt:
                            bi_hit = True
                            if enc_lex:
                                if decode:
                                    coder.step(bks, bps, obs_w)
                                    w = obs_w
                                else:
                                    w = coder.step(bks, bps)
                            else:
                                w = v80._sample_norm(bks, bps, rng)
                                if decode:
                                    w = obs_w
                if not bi_hit:
                    # Route 2: Lexicon gate
                    skey = sl_map.get(slot, slot)
                    if sg["k_lex"] > 0 and skey in sg["lex_tables"] and rng.random() < sg["p_use_lex"].get(slot, 0.0):
                        tbl = sg["lex_tables"][skey]
                        if skey not in lex_base_b:
                            if "_grp_idx_b" not in tbl:
                                m0_g, p_g, s_g = defaultdict(list), defaultdict(list), defaultdict(list)
                                n_w = len(tbl["words"])
                                for ii in range(n_w):
                                    m0_g[tbl["m0s"][ii]].append(ii)
                                    p_g[tbl["p_parts"][ii]].append(ii)
                                    s_g[tbl["s_parts"][ii]].append(ii)
                                m0_arrs = {k: np.array(v, dtype=np.intp) for k, v in m0_g.items()}
                                p_arrs = {k: np.array(v, dtype=np.intp) for k, v in p_g.items()}
                                s_arrs = {k: np.array(v, dtype=np.intp) for k, v in s_g.items()}
                                m1_mult_c = {}
                                for mprev_k, rm in sg["m1_trans_ratio"].items():
                                    vec = np.ones(n_w, dtype=np.float64)
                                    touched = False
                                    for mk, rv in rm.items():
                                        ix = m0_arrs.get(mk)
                                        if ix is not None:
                                            vec[ix] *= ((1.0 - core_mix) + core_mix * rv)
                                            touched = True
                                    if touched:
                                        m1_mult_c[mprev_k] = vec
                                pe_mult_c = {}
                                pe_keys = set(sg["pe_p_ratio"].keys()) | set(sg["pe_s_ratio"].keys())
                                for pek in pe_keys:
                                    vec = np.ones(n_w, dtype=np.float64)
                                    touched = False
                                    pr_d = sg["pe_p_ratio"].get(pek)
                                    if pr_d:
                                        for pk, rv in pr_d.items():
                                            ix = p_arrs.get(pk)
                                            if ix is not None:
                                                vec[ix] *= (0.55 + 0.45 * rv)
                                                touched = True
                                    sr_d = sg["pe_s_ratio"].get(pek)
                                    if sr_d:
                                        for sk, rv in sr_d.items():
                                            ix = s_arrs.get(sk)
                                            if ix is not None:
                                                vec[ix] *= (0.75 + 0.25 * rv)
                                                touched = True
                                    if touched:
                                        pe_mult_c[pek] = vec
                                tbl["_grp_idx_b"] = (m0_arrs, p_arrs, s_arrs, m1_mult_c, pe_mult_c)
                            m0_g, p_g, s_g, _, _ = tbl["_grp_idx_b"]
                            bp = tbl["probs"].copy()
                            if ap <= 0.0 and am <= 0.0 and as_ <= 0.0:
                                if tp is not None:
                                    for pk, rv in tp.items():
                                        ix = p_g.get(pk)
                                        if ix is not None:
                                            bp[ix] *= rv
                                if tm is not None:
                                    for mk, rv in tm.items():
                                        if mk:
                                            ix = m0_g.get(mk)
                                            if ix is not None:
                                                bp[ix] *= rv
                                if ts is not None:
                                    for sk, rv in ts.items():
                                        ix = s_g.get(sk)
                                        if ix is not None:
                                            bp[ix] *= rv
                            lex_base_b[skey] = bp
                        m0_g, _, _, m1_mult_c, pe_mult_c = tbl["_grp_idx_b"]
                        probs = lex_base_b[skey].copy()
                        if ap <= 0.0 and am <= 0.0 and as_ <= 0.0:
                            if loc_m:
                                for mk, lv in loc_m.items():
                                    ix = m0_g.get(mk)
                                    if ix is not None:
                                        probs[ix] *= (1.0 + loc_a * lv)
                            if j > 0 and j not in aft_set:
                                if m0_prev:
                                    mm = m1_mult_c.get(m0_prev)
                                    if mm is not None:
                                        probs *= mm
                                pm = pe_mult_c.get(pe_cat)
                                if pm is not None:
                                    probs *= pm
                        else:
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
                                        m_w *= cdm._rel_tilt(cnt_p, tot_p, p0_p, p_parts[i_w], ap)
                                    if am > 0.0 and tot_m0 > 0 and m0w:
                                        m_w *= cdm._rel_tilt(cnt_m0, tot_m0, p0_m, m0w, am)
                                    if as_ > 0.0 and tot_s > 0:
                                        m_w *= cdm._rel_tilt(cnt_s, tot_s, p0_s, s_parts[i_w], as_)
                                    if m0w in loc_m:
                                        m_w *= (1.0 + loc_a * loc_m[m0w])
                                    if rmap and m0w in rmap:
                                        m_w *= ((1.0 - core_mix) + core_mix * rmap[m0w])
                                    if pe_pr and p_parts[i_w] in pe_pr:
                                        m_w *= (0.55 + 0.45 * pe_pr[p_parts[i_w]])
                                    if pe_sr and s_parts[i_w] in pe_sr:
                                        m_w *= (0.75 + 0.25 * pe_sr[s_parts[i_w]])
                                    probs[i_w] *= m_w
                        if enc_lex:
                            if decode:
                                coder.step(tbl["words"], probs, obs_w)
                                w = obs_w
                            else:
                                w = coder.step(tbl["words"], probs)
                        else:
                            w = _fast_sample_arr(tbl["words"], probs, rng)
                            if decode:
                                w = obs_w
                    else:
                        w = _assemble_b(slot, m0_prev if (j > 0 and j not in aft_set) else None, pe_cat, obs_w)

            ws.append(w)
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
            pi = polya_idx.get(w)
            if pi is None:
                pi = len(polya_ks)
                polya_idx[w] = pi
                polya_ks.append(w)
                polya_buf[pi] = 1.0
            else:
                polya_buf[pi] += 1.0
            tot_w += 1

        if not decode:
            d = dict(ln)
            d["words"] = ws
            out_lines.append(d)

    if decode:
        return {"out_bits": coder.out_bits if coder else [], "had_error": coder.had_error if coder else False}
    return {
        "lines": out_lines,
        "bits_used": coder.committed_bits() if coder else 0,
        "entropy_bits": coder.entropy_sum if coder else 0.0,
        "out_bits": [],
        "had_error": False,
    }


# =============================================================================
# 5. 15TH-CENTURY MANUAL PAPER-TABLE STEGANOGRAPHY (CONTEXT-FREE, TRAIN-ONLY)
# =============================================================================
def build_manual_tables(train_lines: list[dict]) -> dict:
    """Builds strictly TRAIN-only low-complexity paper tables for 15th-century feasibility tests."""
    wc = Counter(w for ln in train_lines for w in ln["words"])
    top96 = [w for w, _ in sorted(wc.items(), key=lambda kv: (-kv[1], kv[0]))[:96]]

    # H2a: 24 frequency-matched quartets (adjacent ranks -> near-equal frequency, fixed 2-bit)
    h2a_groups = [top96[i * 4 : (i + 1) * 4] for i in range(24)]
    h2a_w2g = {}
    for gi, grp in enumerate(h2a_groups):
        for ci, w in enumerate(grp):
            h2a_w2g[w] = (gi, ci)

    # H2b: 24 frequency-skewed quartets (ranks g, 24+g, 48+g, 72+g -> static Huffman 1-3 bits on paper)
    h2b_groups = []
    h2b_w2code = {}
    h2b_g2dmap = []
    for gi in range(24):
        grp = [top96[gi], top96[24 + gi], top96[48 + gi], top96[72 + gi]]
        probs = [wc[w] for w in grp]
        tot = float(sum(probs))
        sym_codes, dmap = _canonical_huffman_table([p / tot for p in probs])
        h2b_groups.append(grp)
        h2b_g2dmap.append(dmap)
        for ci, w in enumerate(grp):
            h2b_w2code[w] = (gi, sym_codes[ci])

    # H3: Static 4-prefix + 4-suffix table (8 entries total)
    p_cnt, s_cnt = Counter(), Counter()
    for w, c in wc.items():
        p, _, s = v80.decompose_chain(w)
        p_cnt[p] += c
        s_cnt[s] += c
    top4_p = tuple(k for k, _ in sorted(p_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:4])
    top4_s = tuple(k for k, _ in sorted(s_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:4])

    return {
        "h2a_groups": h2a_groups,
        "h2a_w2g": h2a_w2g,
        "h2b_groups": h2b_groups,
        "h2b_w2code": h2b_w2code,
        "h2b_g2dmap": h2b_g2dmap,
        "top4_p": top4_p,
        "top4_s": top4_s,
    }


def _h1_classify_word(w: str) -> tuple[int, int] | None:
    """
    Returns `(switch_id, bit_val)` for H1_Manual_2Choice (6 entries, 3 exact bijections):
      1. `ch <-> sh` (exclusively one of ch/sh)
      2. `-dy <-> -ey` (len >= 3, not switch 1)
      3. `o- <-> qo-` (len >= 3, not switch 1/2, stem after o/qo non-empty and not starting with 'q')
    """
    has_ch = "ch" in w
    has_sh = "sh" in w
    if has_ch ^ has_sh:
        return (1, 0 if has_ch else 1)
    if len(w) >= 3 and (w.endswith("dy") or w.endswith("ey")):
        return (2, 0 if w.endswith("dy") else 1)
    if w.startswith("qo") and len(w) >= 4:
        return (3, 1)
    if w.startswith("o") and not w.startswith("qo") and len(w) >= 3 and not w[1:].startswith("q"):
        return (3, 0)
    return None


def _h1_apply_bit(w: str, sw_id: int, bit: int) -> str:
    if sw_id == 1:
        return w.replace("sh", "ch") if bit == 0 else w.replace("ch", "sh")
    if sw_id == 2:
        return w[:-2] + ("dy" if bit == 0 else "ey")
    # sw_id == 3: o- (0) <-> qo- (1)
    stem = w[2:] if w.startswith("qo") else w[1:]
    return ("o" if bit == 0 else "qo") + stem


def apply_manual_stego_folio(
    plain_lines: list[dict],
    tables: dict,
    scheme: str,
    payload_bits: list[int] | None = None,
    decode: bool = False,
) -> dict:
    """
    Context-free 15th-century paper-table stego encode/decode.
    Decoder inspects ONLY the surface words (zero dynamic state, zero PRNG).
    """
    pos = 0
    out_bits: list[int] = []

    def _get_bit() -> int:
        nonlocal pos
        b = payload_bits[pos % len(payload_bits)]
        pos += 1
        return b

    out_lines = []
    h2a_groups, h2a_w2g = tables["h2a_groups"], tables["h2a_w2g"]
    h2b_groups, h2b_w2code, h2b_g2dmap = tables["h2b_groups"], tables["h2b_w2code"], tables["h2b_g2dmap"]
    top4_p, top4_s = tables["top4_p"], tables["top4_s"]
    top4_p_idx = {p: i for i, p in enumerate(top4_p)}
    top4_s_idx = {s: i for i, s in enumerate(top4_s)}

    for ln in plain_lines:
        new_ws = []
        for w in ln["words"]:
            if scheme == "H1_Manual_2Choice":
                cl = _h1_classify_word(w)
                if cl is None:
                    new_ws.append(w)
                elif decode:
                    out_bits.append(cl[1])
                else:
                    new_ws.append(_h1_apply_bit(w, cl[0], _get_bit()))

            elif scheme == "H2a_Manual_4Way_Fixed2b":
                hit = h2a_w2g.get(w)
                if hit is None:
                    new_ws.append(w)
                elif decode:
                    ci = hit[1]
                    out_bits.append((ci >> 1) & 1)
                    out_bits.append(ci & 1)
                else:
                    gi = hit[0]
                    ci = (_get_bit() << 1) | _get_bit()
                    new_ws.append(h2a_groups[gi][ci])

            elif scheme == "H2b_Manual_4Way_VarLen":
                hit = h2b_w2code.get(w)
                if hit is None:
                    new_ws.append(w)
                elif decode:
                    L, code = hit[1]
                    for sh in range(L - 1, -1, -1):
                        out_bits.append((code >> sh) & 1)
                else:
                    gi = hit[0]
                    dmap = h2b_g2dmap[gi]
                    code = 0
                    L = 0
                    while True:
                        code = (code << 1) | _get_bit()
                        L += 1
                        ci = dmap.get((L, code))
                        if ci is not None:
                            new_ws.append(h2b_groups[gi][ci])
                            break

            elif scheme == "H3_Manual_Static_Parts":
                p, ms, s = v80.decompose_chain(w)
                ms_str = "".join(ms)
                in_p = p in top4_p_idx
                in_s = s in top4_s_idx
                if in_p and in_s:
                    ok16 = all(v80.decompose_chain(p2 + ms_str + s2) == (p2, ms, s2) for p2 in top4_p for s2 in top4_s)
                    if ok16:
                        if decode:
                            cp, cs = top4_p_idx[p], top4_s_idx[s]
                            out_bits.extend([(cp >> 1) & 1, cp & 1, (cs >> 1) & 1, cs & 1])
                        else:
                            cp = (_get_bit() << 1) | _get_bit()
                            cs = (_get_bit() << 1) | _get_bit()
                            p, s = top4_p[cp], top4_s[cs]
                elif in_p:
                    if all(v80.decompose_chain(p2 + ms_str + s) == (p2, ms, s) for p2 in top4_p):
                        if decode:
                            cp = top4_p_idx[p]
                            out_bits.extend([(cp >> 1) & 1, cp & 1])
                        else:
                            cp = (_get_bit() << 1) | _get_bit()
                            p = top4_p[cp]
                elif in_s:
                    if all(v80.decompose_chain(p + ms_str + s2) == (p, ms, s2) for s2 in top4_s):
                        if decode:
                            cs = top4_s_idx[s]
                            out_bits.extend([(cs >> 1) & 1, cs & 1])
                        else:
                            cs = (_get_bit() << 1) | _get_bit()
                            s = top4_s[cs]
                if not decode:
                    new_ws.append(p + ms_str + s)
            else:
                raise ValueError(f"Unknown manual scheme: {scheme}")

        if not decode:
            d = dict(ln)
            d["words"] = new_ws
            out_lines.append(d)

    if decode:
        return {"out_bits": out_bits, "had_error": False}
    return {"lines": out_lines, "bits_used": pos, "entropy_bits": float(pos), "out_bits": [], "had_error": False}


# =============================================================================
# 6. FOLIO-LEVEL CORPUS RUNNERS & WORKER FUNCTIONS (ZERO-LEAKAGE)
# =============================================================================
def _build_ref_a_cache(tr_lines: list[dict], min_lines: int = 40):
    by_l, by_hl, by_pri = defaultdict(list), defaultdict(list), defaultdict(list)
    for ln in tr_lines:
        if ln["lang"]:
            by_l[ln["lang"]].append(ln)
        by_hl[(ln["hand"], ln["lang"])].append(ln)
        by_pri[v63._cond_key(ln, "HLI")].append(ln)
    b_args = {k: v for k, v in REF_A_CFG.items() if k not in ("kind", "lang_tag")}
    cache = {}

    def _get_sg(ln0):
        pk = v63._cond_key(ln0, "HLI")
        hlk = (ln0["hand"], ln0["lang"])
        if len(by_pri.get(pk, ())) >= min_lines:
            key = ("pri", pk)
            if key not in cache:
                cache[key] = v82.build_c12v4_params(by_pri[pk], **b_args)
            return cache[key]
        if len(by_hl.get(hlk, ())) >= min_lines:
            key = ("hl", hlk)
            if key not in cache:
                cache[key] = v82.build_c12v4_params(by_hl[hlk], **b_args)
            return cache[key]
        lk = ln0["lang"]
        if lk and len(by_l.get(lk, ())) >= min_lines:
            key = ("l", lk)
            if key not in cache:
                cache[key] = v82.build_c12v4_params(by_l[lk], **b_args)
            return cache[key]
        if ("all",) not in cache:
            cache[("all",)] = v82.build_c12v4_params(tr_lines, **b_args)
        return cache[("all",)]

    return _get_sg


def _compute_wave_mults_for_folios(f_ord, by_f, get_sg, folios_meta, rho_sheet, rho_inter, seed_te):
    wrng = np.random.default_rng(seed_te * 1009 + 7919)
    z_st = {fk: float(wrng.normal()) for fk in v72.ALL_WAVE_KEYS}
    pq, ps = None, None
    wm_by_f = {}
    for f in f_ord:
        fls = by_f[f]
        sg = get_sg(fls[0])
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
        wm_by_f[f] = {fk: (math.exp(wp[fk][0] * z_st[fk] - 0.5 * wp[fk][0] ** 2) if wp[fk][0] > 1e-4 else 1.0) for fk in v72.ALL_WAVE_KEYS}
    return wm_by_f


def gen_ref_a_corpus(
    get_sg,
    rho_sheet: float,
    rho_inter: float,
    te_lines: list[dict],
    folios_meta: dict,
    seed_te: int,
    spec: StegoSpec,
    verify_decode: bool = True,
    manual_tables: dict | None = None,
    manual_scheme: str | None = None,
) -> dict:
    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(by_f.keys(), key=lambda f: (folios_meta[f].get("quire") or "Z", folios_meta[f].get("bifolio") or f, v72._folio_sort_key(f)))
    wm_by_f = _compute_wave_mults_for_folios(f_ord, by_f, get_sg, folios_meta, rho_sheet, rho_inter, seed_te)

    gen_by_f = {}
    folio_bits = {}
    tot_bits, tot_ent, tot_words, fol_ok, fol_tot = 0, 0.0, 0, 0, 0
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        sg = get_sg(fls[0])
        f_seed = seed_te * 1009 + idx_f
        p_bits = make_payload_bits(f_seed * 31 + 17)
        if manual_scheme is not None:
            plain_res = run_ref_a_folio(sg, fls, f_seed, wm_by_f[f], StegoSpec("plain"))
            enc_res = apply_manual_stego_folio(plain_res["lines"], manual_tables, manual_scheme, payload_bits=p_bits, decode=False)
            if verify_decode:
                dec_res = apply_manual_stego_folio(enc_res["lines"], manual_tables, manual_scheme, decode=True)
                ok = (dec_res["out_bits"] == p_bits[: enc_res["bits_used"]])
                assert ok, f"Manual decode failed on {f} ({manual_scheme})"
                fol_ok += 1
        else:
            enc_res = run_ref_a_folio(sg, fls, f_seed, wm_by_f[f], spec, payload_bits=p_bits, decode=False, track_entropy=verify_decode)
            if verify_decode and spec.mode != "plain":
                dec_res = run_ref_a_folio(sg, enc_res["lines"], f_seed, wm_by_f[f], spec, decode=True, strict=True)
                ok = (dec_res["out_bits"] == p_bits[: enc_res["bits_used"]])
                assert ok, f"Ref-A decode failed on {f} ({spec}): dec={len(dec_res['out_bits'])} vs enc={enc_res['bits_used']}"
                fol_ok += 1
            elif spec.mode == "plain":
                fol_ok += 1
        fol_tot += 1
        tot_bits += enc_res["bits_used"]
        folio_bits[f] = enc_res["bits_used"]
        tot_ent += enc_res["entropy_bits"]
        tot_words += sum(len(ln["words"]) for ln in enc_res["lines"])
        gen_by_f[f] = enc_res["lines"]

    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return {
        "lines": out,
        "tot_bits": tot_bits,
        "folio_bits": folio_bits,
        "tot_ent": tot_ent,
        "tot_words": tot_words,
        "fol_ok": fol_ok,
        "fol_tot": fol_tot,
    }


def gen_ref_b_corpus(
    tr_lines: list[dict],
    ens_fn,
    stems: dict,
    budget: int,
    te_lines: list[dict],
    folios_meta: dict,
    sd_val: int,
    cfg: cdm.CompactDMSmoothConfig,
    n_topics: int,
    spec: StegoSpec,
    verify_decode: bool = True,
    shared_caches: tuple[dict, dict] | None = None,
) -> dict:
    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(by_f.keys(), key=lambda f: (folios_meta[f].get("quire") or "Z", folios_meta[f].get("bifolio") or f, v72._folio_sort_key(f)))
    if shared_caches is not None:
        sg_cache, top_cache = shared_caches
        tr_by_sk = None
    else:
        sg_cache, top_cache = {}, {}
        tr_by_sk = defaultdict(list)
        if n_topics > 1:
            for ln in tr_lines:
                tr_by_sk[ens_fn(ln)].append(ln)

    gen_by_f = {}
    folio_bits = {}
    tot_bits, tot_ent, tot_words, fol_ok, fol_tot = 0, 0.0, 0, 0, 0
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        sk = ens_fn(fls[0])
        if sk not in sg_cache:
            sg_cache[sk] = b83._slice_stem_to_budget(stems[sk], budget)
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
        f_seed = sd_val * 1009 + idx_f
        p_bits = make_payload_bits(f_seed * 31 + 17)
        enc_res = run_ref_b_folio(sg, fls, f_seed, cfg, tmult, spec, payload_bits=p_bits, decode=False, track_entropy=verify_decode)
        if verify_decode and spec.mode != "plain":
            dec_res = run_ref_b_folio(sg, enc_res["lines"], f_seed, cfg, tmult, spec, decode=True, strict=True)
            ok = (dec_res["out_bits"] == p_bits[: enc_res["bits_used"]])
            assert ok, f"Ref-B decode failed on {f} ({spec}): dec={len(dec_res['out_bits'])} vs enc={enc_res['bits_used']}"
            fol_ok += 1
        else:
            fol_ok += 1
        fol_tot += 1
        tot_bits += enc_res["bits_used"]
        folio_bits[f] = enc_res["bits_used"]
        tot_ent += enc_res["entropy_bits"]
        tot_words += sum(len(ln["words"]) for ln in enc_res["lines"])
        gen_by_f[f] = enc_res["lines"]

    out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        out.extend(gen_by_f[f])
    return {
        "lines": out,
        "tot_bits": tot_bits,
        "folio_bits": folio_bits,
        "tot_ent": tot_ent,
        "tot_words": tot_words,
        "fol_ok": fol_ok,
        "fol_tot": fol_tot,
    }


# =============================================================================
# 7. SINGLE-WORD SCRIBAL ERROR PROPAGATION AUDIT
# =============================================================================
def _inject_single_word_error(
    lines: list[dict],
    err_type: str,
    alt_word: str,
    target_idx: int | None = None,
) -> tuple[list[dict], int]:
    """
    Injects a single-word scribal error near folio midpoint (or at `target_idx`).
      - `sub`: replaces target word with `alt_word` (different from original).
      - `omit`: deletes target word (and shifts remaining line words).
    Returns `(corrupted_lines, word_index_corrupted)`.
    """
    tot_w = sum(len(ln["words"]) for ln in lines)
    if target_idx is None:
        target_idx = tot_w // 2
    out = []
    cur = 0
    for ln in lines:
        ws = list(ln["words"])
        L = len(ws)
        if cur <= target_idx < cur + L:
            local_j = target_idx - cur
            if err_type == "sub":
                orig = ws[local_j]
                ws[local_j] = alt_word if alt_word != orig else ("qokedy" if orig != "qokedy" else "daiin")
            elif err_type == "omit":
                if L > 1:
                    ws.pop(local_j)
                else:
                    ws[0] = alt_word if alt_word != ws[0] else "daiin"
        cur += L
        d = dict(ln)
        d["words"] = ws
        out.append(d)
    return out, target_idx


def _measure_post_error_metrics(orig_bits: list[int], dec_bits: list[int], split_bit: int) -> tuple[float, int, bool]:
    """
    Compares decoded bits after the error position (`split_bit`) against original payload bits.
    Returns `(post_acc_pct, corrupted_bits_count, is_self_synced)`.
    Self-synced means <= 4 bits differ across the entire remainder of the folio after the single-word typo.
    """
    n_orig = len(orig_bits)
    rem = max(1, n_orig - split_bit)
    matches = 0
    for k in range(split_bit, n_orig):
        b_dec = dec_bits[k] if k < len(dec_bits) else -1
        if b_dec == orig_bits[k]:
            matches += 1
    corrupted = rem - matches
    acc = 100.0 * matches / rem
    return acc, corrupted, (corrupted <= 4)


def run_error_propagation_audit_fold(
    tr_lines: list[dict],
    te_lines: list[dict],
    folios_meta: dict,
    sp_i: int,
    prebuilt: dict | None = None,
    kinds: tuple[str, ...] = ("ref_a", "ref_b", "manual"),
    stateful_stride: int = 1,
) -> dict:
    """
    Evaluates single-word scribal error propagation (substitution & omission) on test folios
    across modern stateful stego and 15th-century manual paper-table schemes.
    """
    b_te = THREE_SEEDS_GKF[0][0] + sp_i * 29
    need_a = ("ref_a" in kinds) or ("manual" in kinds)
    need_b = "ref_b" in kinds
    pre_lines = prebuilt.get("pre_lines", {}) if prebuilt is not None else {}
    pre_bits = prebuilt.get("pre_bits", {}) if prebuilt is not None else {}

    if need_a:
        if prebuilt is not None and "get_sg_a" in prebuilt:
            rs_out, ri_out = prebuilt["rs_out"], prebuilt["ri_out"]
            get_sg_a = prebuilt["get_sg_a"]
            mtables = prebuilt["mtables"]
        else:
            rs_out, ri_out = v81._cached_train_rhos(tr_lines, folios_meta)
            get_sg_a = _build_ref_a_cache(tr_lines)
            mtables = build_manual_tables(tr_lines)
    else:
        rs_out = ri_out = get_sg_a = mtables = None

    if need_b:
        if prebuilt is not None and "ens_b" in prebuilt:
            ens_b, stems_b = prebuilt["ens_b"], prebuilt["stems_b"]
            sg_b_cache, top_b_cache = prebuilt["b_caches"]
        else:
            ens_b, stems_b = b83._build_stem_lookup(tr_lines, decomp_fn=None)
            sg_b_cache, top_b_cache = {}, {}
    else:
        ens_b = stems_b = sg_b_cache = top_b_cache = None

    cfg_b = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False)
    tr_by_sk = None

    by_f = defaultdict(list)
    for ln in te_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(by_f.keys(), key=lambda f: (folios_meta[f].get("quire") or "Z", folios_meta[f].get("bifolio") or f, v72._folio_sort_key(f)))
    wm_by_f = _compute_wave_mults_for_folios(f_ord, by_f, get_sg_a, folios_meta, rs_out, ri_out, b_te) if need_a else {}

    # Index pre-encoded lines by folio if available
    pre_by_scheme_f = {}
    for sname, lines_all in pre_lines.items():
        d_f = defaultdict(list)
        for ln in lines_all:
            d_f[ln["folio"]].append(ln)
        pre_by_scheme_f[sname] = d_f

    if mtables is not None:
        top96 = [w for grp in mtables["h2a_groups"] for w in grp]
        alt_in_table = top96[1] if len(top96) > 1 else "daiin"
    else:
        alt_in_table = "daiin"

    all_schemes = [
        ("A_Huff_R16",     "ref_a", StegoSpec("huff", 16, "all")),
        ("A_Huff_Full",    "ref_a", StegoSpec("huff", None, "all")),
        ("A_Range_Exact",  "ref_a", StegoSpec("arith", None, "all")),
        ("B_Range_l02",    "ref_b", StegoSpec("arith", None, "all")),
        ("H1_Manual_2Ch",  "manual", "H1_Manual_2Choice"),
        ("H2a_Manual_4F2", "manual", "H2a_Manual_4Way_Fixed2b"),
        ("H2b_Manual_4VL", "manual", "H2b_Manual_4Way_VarLen"),
        ("H3_Manual_Parts","manual", "H3_Manual_Static_Parts"),
    ]
    schemes = [s for s in all_schemes if s[1] in kinds]

    res = {name: {"sub": [], "omit": []} for name, _, _ in schemes}
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        if sum(len(ln["words"]) for ln in fls) < 20:
            continue
        f_seed = b_te * 1009 + idx_f
        p_bits = make_payload_bits(f_seed * 31 + 17)
        if need_a:
            sg_a = get_sg_a(fls[0])
            plain_a = pre_by_scheme_f["A_Plain"][f] if ("A_Plain" in pre_by_scheme_f and f in pre_by_scheme_f["A_Plain"]) else run_ref_a_folio(sg_a, fls, f_seed, wm_by_f[f], StegoSpec("plain"))["lines"]
        else:
            sg_a = plain_a = None

        if need_b:
            sk = ens_b(fls[0])
            if sk not in sg_b_cache:
                if tr_by_sk is None:
                    tr_by_sk = defaultdict(list)
                    for ln in tr_lines:
                        tr_by_sk[ens_b(ln)].append(ln)
                sg_b_cache[sk] = b83._slice_stem_to_budget(stems_b[sk], 2186)
                src_l = tr_by_sk[sk] if len(tr_by_sk[sk]) >= 40 else tr_lines
                top_b_cache[sk] = cdm.fit_folio_topics(src_l, sg_b_cache[sk], n_topics=6, shrink_k=15.0, seed=SEED)
            sg_b = sg_b_cache[sk]
            tm_mod = top_b_cache[sk]
            tmult = None
            if tm_mod is not None:
                trng = np.random.default_rng(b_te * 2027 + idx_f * 17)
                zi = int(trng.choice(len(tm_mod["pis"]), p=tm_mod["pis"]))
                tmult = tm_mod["topics"][zi]
        else:
            sg_b = tmult = None

        for name, kind, obj in schemes:
            if kind in ("ref_a", "ref_b") and stateful_stride > 1 and (idx_f % stateful_stride != 0):
                continue
            if kind == "ref_a":
                dec_fn = lambda c_lines, _obj=obj: run_ref_a_folio(sg_a, c_lines, f_seed, wm_by_f[f], _obj, decode=True, strict=False)["out_bits"]
                if name in pre_by_scheme_f and f in pre_by_scheme_f[name]:
                    enc_lines = pre_by_scheme_f[name][f]
                    if name in pre_bits and f in pre_bits[name]:
                        orig_bits = p_bits[: pre_bits[name][f]]
                    else:
                        orig_bits = dec_fn(enc_lines)
                else:
                    enc = run_ref_a_folio(sg_a, fls, f_seed, wm_by_f[f], obj, payload_bits=p_bits, decode=False, track_entropy=False)
                    enc_lines = enc["lines"]
                    orig_bits = p_bits[: enc["bits_used"]]
            elif kind == "ref_b":
                dec_fn = lambda c_lines, _obj=obj: run_ref_b_folio(sg_b, c_lines, f_seed, cfg_b, tmult, _obj, decode=True, strict=False)["out_bits"]
                if name in pre_by_scheme_f and f in pre_by_scheme_f[name]:
                    enc_lines = pre_by_scheme_f[name][f]
                    if name in pre_bits and f in pre_bits[name]:
                        orig_bits = p_bits[: pre_bits[name][f]]
                    else:
                        orig_bits = dec_fn(enc_lines)
                else:
                    enc = run_ref_b_folio(sg_b, fls, f_seed, cfg_b, tmult, obj, payload_bits=p_bits, decode=False, track_entropy=False)
                    enc_lines = enc["lines"]
                    orig_bits = p_bits[: enc["bits_used"]]
            else:
                enc = apply_manual_stego_folio(plain_a, mtables, obj, payload_bits=p_bits, decode=False)
                enc_lines = enc["lines"]
                orig_bits = p_bits[: enc["bits_used"]]
                dec_fn = lambda c_lines, _obj=obj: apply_manual_stego_folio(c_lines, mtables, _obj, decode=True)["out_bits"]

            if len(orig_bits) < 16:
                continue
            split_bit = len(orig_bits) // 2

            mid_pos = sum(len(ln["words"]) for ln in enc_lines) // 2
            flat_ws = [w for ln in enc_lines for w in ln["words"]]
            target_idx = mid_pos
            if name == "H2a_Manual_4F2":
                cands = [i for i, w in enumerate(flat_ws) if w in mtables["h2a_w2g"]]
                if cands:
                    target_idx = min(cands, key=lambda i: abs(i - mid_pos))
                    gi, ci = mtables["h2a_w2g"][flat_ws[target_idx]]
                    sub_w = mtables["h2a_groups"][gi][(ci + 1) % 4]
                else:
                    sub_w = alt_in_table if alt_in_table != flat_ws[mid_pos] else "chedy"
            elif name == "H2b_Manual_4VL":
                cands = [i for i, w in enumerate(flat_ws) if w in mtables["h2b_w2code"]]
                if cands:
                    target_idx = min(cands, key=lambda i: abs(i - mid_pos))
                    gi = mtables["h2b_w2code"][flat_ws[target_idx]][0]
                    grp = mtables["h2b_groups"][gi]
                    sub_w = grp[(grp.index(flat_ws[target_idx]) + 1) % 4]
                else:
                    sub_w = alt_in_table if alt_in_table != flat_ws[mid_pos] else "chedy"
            elif name == "H1_Manual_2Ch":
                cands = [i for i, w in enumerate(flat_ws) if _h1_classify_word(w) is not None]
                if cands:
                    target_idx = min(cands, key=lambda i: abs(i - mid_pos))
                    sw_id, b_cur = _h1_classify_word(flat_ws[target_idx])
                    sub_w = _h1_apply_bit(flat_ws[target_idx], sw_id, 1 - b_cur)
                else:
                    sub_w = alt_in_table if alt_in_table != flat_ws[mid_pos] else "chedy"
            elif name == "H3_Manual_Parts":
                top4_p, top4_s = mtables["top4_p"], mtables["top4_s"]
                top4_p_s, top4_s_s = set(top4_p), set(top4_s)
                cands = []
                for i, w in enumerate(flat_ws):
                    p, ms, s = v80.decompose_chain(w)
                    ms_str = "".join(ms)
                    in_p, in_s = p in top4_p_s, s in top4_s_s
                    if in_p and in_s and all(v80.decompose_chain(p2 + ms_str + s2) == (p2, ms, s2) for p2 in top4_p for s2 in top4_s):
                        p_alt = top4_p[(top4_p.index(p) + 1) % 4]
                        cands.append((i, p_alt + ms_str + s))
                    elif in_p and all(v80.decompose_chain(p2 + ms_str + s) == (p2, ms, s) for p2 in top4_p):
                        p_alt = top4_p[(top4_p.index(p) + 1) % 4]
                        cands.append((i, p_alt + ms_str + s))
                    elif in_s and all(v80.decompose_chain(p + ms_str + s2) == (p, ms, s2) for s2 in top4_s):
                        s_alt = top4_s[(top4_s.index(s) + 1) % 4]
                        cands.append((i, p + ms_str + s_alt))
                if cands:
                    target_idx, sub_w = min(cands, key=lambda pair: abs(pair[0] - mid_pos))
                else:
                    sub_w = alt_in_table if alt_in_table != flat_ws[mid_pos] else "chedy"
            else:
                sub_w = alt_in_table if alt_in_table != flat_ws[mid_pos] else "chedy"

            for etype in ("sub", "omit"):
                c_lines, _ = _inject_single_word_error(enc_lines, etype, sub_w, target_idx=target_idx)
                dec_bits = dec_fn(c_lines)
                res[name][etype].append(_measure_post_error_metrics(orig_bits, dec_bits, split_bit))
    return res


# =============================================================================
# 8. PARALLEL FOLD WORKERS FOR PARTS 1, 2, 3 (SPLIT INTO BLOCK-A & BLOCK-B)
# =============================================================================
def _apply_manual_corpus(plain_lines: list[dict], mtables: dict, mscheme: str, seed_te: int, folios: dict, verify_dec: bool) -> dict:
    by_f = defaultdict(list)
    for ln in plain_lines:
        by_f[ln["folio"]].append(ln)
    f_ord = sorted(by_f.keys(), key=lambda f: (folios[f].get("quire") or "Z", folios[f].get("bifolio") or f, v72._folio_sort_key(f)))
    gen_by_f = {}
    tot_bits, tot_words, fol_ok, fol_tot = 0, 0, 0, 0
    for idx_f, f in enumerate(f_ord):
        fls = by_f[f]
        p_bits = make_payload_bits((seed_te * 1009 + idx_f) * 31 + 17)
        enc_res = apply_manual_stego_folio(fls, mtables, mscheme, payload_bits=p_bits, decode=False)
        if verify_dec:
            dec_res = apply_manual_stego_folio(enc_res["lines"], mtables, mscheme, decode=True)
            assert dec_res["out_bits"] == p_bits[: enc_res["bits_used"]], f"Manual decode failed on {f} ({mscheme})"
            fol_ok += 1
        fol_tot += 1
        tot_bits += enc_res["bits_used"]
        tot_words += sum(len(ln["words"]) for ln in enc_res["lines"])
        gen_by_f[f] = enc_res["lines"]
    lines_out = []
    for f in sorted(by_f.keys(), key=v72._folio_sort_key):
        lines_out.extend(gen_by_f[f])
    return {"lines": lines_out, "tot_bits": tot_bits, "tot_ent": float(tot_bits), "tot_words": tot_words, "fol_ok": fol_ok, "fol_tot": fol_tot}


def _worker_fold_block(task):
    block, sp_i, tr_f, te_f, body_lines, folios, jobs_a, jobs_b, jobs_m, do_mdl, do_err = task
    t_b0 = time.time()
    tr_set, te_set = set(tr_f), set(te_f)
    tr_l = [ln for ln in body_lines if ln["folio"] in tr_set]
    te_l = [ln for ln in body_lines if ln["folio"] in te_set]
    out = {}
    mdl_res = {}
    err_res = None

    if block == "A":
        rs_out, ri_out = v81._cached_train_rhos(tr_l, folios)
        get_sg_a_out = _build_ref_a_cache(tr_l)
        mtables_out = build_manual_tables(tr_l) if (jobs_m or do_err) else None
        inner_rs_set = sorted(
            {spec_s[2] for _, _, spec_s, oof_o in jobs_a if not oof_o}
            | {spec_s[2] for _, _, spec_s in jobs_m}
        )
        inner_a = {}
        for in_rs in inner_rs_set:
            ikf = KFold(n_splits=2, shuffle=True, random_state=in_rs + sp_i)
            sp_a = []
            for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_f)):
                itr_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in itr_i}]
                ival_l = [ln for ln in tr_l if ln["folio"] in {tr_f[j] for j in ival_i}]
                rs_i, ri_i = v81._cached_train_rhos(itr_l, folios)
                get_sg_i = _build_ref_a_cache(itr_l)
                mt_i = build_manual_tables(itr_l) if jobs_m else None
                sp_a.append((isp_i, itr_l, ival_l, rs_i, ri_i, get_sg_i, mt_i))
            inner_a[in_rs] = sp_a

        plain_a_cache = {}
        folio_bits_a = {}
        for jkey, spec, (b_te, b_in, in_rs), oof_only in jobs_a:
            r_te = gen_ref_a_corpus(get_sg_a_out, rs_out, ri_out, te_l, folios, b_te + sp_i * 29, spec, verify_decode=True)
            folio_bits_a[jkey] = r_te["folio_bits"]
            s_tr = []
            s_tr_splits = []
            if not oof_only:
                for isp_i, _, ival_l, rs_i, ri_i, get_sg_i, _ in inner_a[in_rs]:
                    r_in = gen_ref_a_corpus(get_sg_i, rs_i, ri_i, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, spec, verify_decode=False)
                    s_tr.extend(r_in["lines"])
                    if spec.mode == "plain":
                        s_tr_splits.append((isp_i, r_in["lines"]))
                if spec.mode == "plain":
                    plain_a_cache[(b_te, b_in, in_rs)] = (r_te["lines"], s_tr_splits)
            s_tr_min = [{"folio": ln["folio"], "words": ln["words"]} for ln in s_tr]
            out[jkey] = (tr_f, te_f, s_tr_min, r_te["lines"], r_te["tot_bits"], r_te["tot_ent"], r_te["tot_words"], r_te["fol_ok"], r_te["fol_tot"])

        for jkey, mscheme, (b_te, b_in, in_rs) in jobs_m:
            te_plain_l, in_plain_splits = plain_a_cache[(b_te, b_in, in_rs)]
            r_te = _apply_manual_corpus(te_plain_l, mtables_out, mscheme, b_te + sp_i * 29, folios, verify_dec=True)
            s_tr = []
            mt_by_isp = {isp_i: mt_i for isp_i, _, _, _, _, _, mt_i in inner_a[in_rs]}
            for isp_i, in_p_l in in_plain_splits:
                r_in = _apply_manual_corpus(in_p_l, mt_by_isp[isp_i], mscheme, b_in + sp_i * 97 + isp_i * 13, folios, verify_dec=False)
                s_tr.extend(r_in["lines"])
            s_tr_min = [{"folio": ln["folio"], "words": ln["words"]} for ln in s_tr]
            out[jkey] = (tr_f, te_f, s_tr_min, r_te["lines"], r_te["tot_bits"], r_te["tot_ent"], r_te["tot_words"], r_te["fol_ok"], r_te["fol_tot"])

        if do_err:
            prebuilt_a = {
                "rs_out": rs_out,
                "ri_out": ri_out,
                "get_sg_a": get_sg_a_out,
                "mtables": mtables_out,
                "pre_lines": {
                    k_dst: out[k_src][3]
                    for k_dst, k_src in (
                        ("A_Plain", "A_Plain_s0"),
                        ("A_Huff_R16", "A_Huff_R16_s0"),
                        ("A_Huff_Full", "A_Huff_Full_s0"),
                        ("A_Range_Exact", "A_Range_Exact_s0"),
                    )
                    if k_src in out
                },
                "pre_bits": {
                    k_dst: folio_bits_a[k_src]
                    for k_dst, k_src in (
                        ("A_Huff_R16", "A_Huff_R16_s0"),
                        ("A_Huff_Full", "A_Huff_Full_s0"),
                        ("A_Range_Exact", "A_Range_Exact_s0"),
                    )
                    if k_src in folio_bits_a
                },
            }
            err_res = run_error_propagation_audit_fold(tr_l, te_l, folios, sp_i, prebuilt=prebuilt_a, kinds=("ref_a", "manual"), stateful_stride=1)
        print(f"    [Fold {sp_i} Block-A done ({len(te_f)} folios) in {time.time() - t_b0:.1f}s]", flush=True)
        return sp_i, out, mdl_res, err_res

    # Block B: Ref-B + MDL + Ref-B Error-Prop
    ens_b_out, stems_b_out = b83._build_stem_lookup(tr_l, decomp_fn=None)
    inner_rs_set = sorted({spec_s[2] for _, _, _, _, _, spec_s, oof_o in jobs_b if not oof_o})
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

    out_b_caches: dict[tuple[int, int], tuple[dict, dict]] = {}
    in_b_caches: dict[tuple[int, int, int, int], tuple[dict, dict]] = {}
    folio_bits_b = {}
    for jkey, bud, n_top, cfg, spec, (b_te, b_in, in_rs), oof_only in jobs_b:
        okey = (bud, n_top)
        if okey not in out_b_caches:
            out_b_caches[okey] = ({}, {})
        r_te = gen_ref_b_corpus(
            tr_l, ens_b_out, stems_b_out, bud, te_l, folios, b_te + sp_i * 29, cfg, n_top, spec,
            verify_decode=True, shared_caches=out_b_caches[okey],
        )
        folio_bits_b[jkey] = r_te["folio_bits"]
        s_tr = []
        if not oof_only:
            for isp_i, itr_l, ival_l, ens_i, st_i in inner_b[in_rs]:
                ikey = (in_rs, isp_i, bud, n_top)
                if ikey not in in_b_caches:
                    in_b_caches[ikey] = ({}, {})
                r_in = gen_ref_b_corpus(
                    itr_l, ens_i, st_i, bud, ival_l, folios, b_in + sp_i * 97 + isp_i * 13, cfg, n_top, spec,
                    verify_decode=False, shared_caches=in_b_caches[ikey],
                )
                s_tr.extend(r_in["lines"])
        s_tr_min = [{"folio": ln["folio"], "words": ln["words"]} for ln in s_tr]
        out[jkey] = (tr_f, te_f, s_tr_min, r_te["lines"], r_te["tot_bits"], r_te["tot_ent"], r_te["tot_words"], r_te["fol_ok"], r_te["fol_tot"])

    if do_mdl:
        esc = b84.CharUnigramCode(tr_l)
        by_f = defaultdict(list)
        for ln in te_l:
            by_f[ln["folio"]].append(ln)
        sg_c, top_c = out_b_caches.get((2186, 6), ({}, {}))
        tr_by_sk = None
        for f in by_f:
            sk = ens_b_out(by_f[f][0])
            if sk not in sg_c:
                if tr_by_sk is None:
                    tr_by_sk = defaultdict(list)
                    for ln in tr_l:
                        tr_by_sk[ens_b_out(ln)].append(ln)
                sg_c[sk] = b83._slice_stem_to_budget(stems_b_out[sk], 2186)
                src_l = tr_by_sk[sk] if len(tr_by_sk[sk]) >= 40 else tr_l
                top_c[sk] = cdm.fit_folio_topics(src_l, sg_c[sk], n_topics=6, shrink_k=15.0, seed=SEED)
        for tag, lam_v in (("l02", 0.02), ("l05", 0.05)):
            cfg_m = cdm.CompactDMSmoothConfig(lam=lam_v, alpha_w=200.0, use_waves=False, use_echo_brake=False)
            bits_sum, tok_sum, z_sum = 0.0, 0, 0
            for f, fls in by_f.items():
                sk = ens_b_out(fls[0])
                b_f, z_f = cdm.score_folio_mixture_bits(sg_c[sk], fls, cfg_m, top_c[sk], esc, eps=1e-3)
                bits_sum += b_f
                z_sum += z_f
                tok_sum += sum(len(ln["words"]) for ln in fls)
            mdl_res[tag] = (bits_sum, tok_sum, z_sum)

    if do_err:
        prebuilt_b = {
            "ens_b": ens_b_out,
            "stems_b": stems_b_out,
            "b_caches": out_b_caches.get((2186, 6), ({}, {})),
            "pre_lines": {
                k_dst: out[k_src][3]
                for k_dst, k_src in (("B_Range_l02", "B_Range_Exact_l02_s0"),)
                if k_src in out
            },
            "pre_bits": {
                k_dst: folio_bits_b[k_src]
                for k_dst, k_src in (("B_Range_l02", "B_Range_Exact_l02_s0"),)
                if k_src in folio_bits_b
            },
        }
        err_res = run_error_propagation_audit_fold(tr_l, te_l, folios, sp_i, prebuilt=prebuilt_b, kinds=("ref_b",), stateful_stride=1)
    print(f"    [Fold {sp_i} Block-B done ({len(te_f)} folios) in {time.time() - t_b0:.1f}s]", flush=True)
    return sp_i, out, mdl_res, err_res


# =============================================================================
# 9. EVALUATION SUITE
# =============================================================================
def compute_hapax_pct(lines: list[dict]) -> float:
    wc = Counter(w for ln in lines for w in ln["words"])
    if not wc:
        return 0.0
    hap = sum(1 for c in wc.values() if c == 1)
    return 100.0 * hap / len(wc)


_EVAL_CTX: dict = {}


def _init_eval_ctx(r_map, fold_out, folios, folio_order, s1_fols, s2_fols, s3_fols, cb_fols):
    # Pre-extract C-level combined Counter for real folios ONCE in main process before fork
    real_comb = {f: Counter(a84.extract_folio_features(fls, "combined")) for f, fls in r_map.items()}
    _EVAL_CTX["r_map"] = r_map
    _EVAL_CTX["fold_out"] = fold_out
    _EVAL_CTX["real_comb"] = real_comb
    _EVAL_CTX["folios"] = folios
    _EVAL_CTX["folio_order"] = folio_order
    _EVAL_CTX["s1_fols"] = s1_fols
    _EVAL_CTX["s2_fols"] = s2_fols
    _EVAL_CTX["s3_fols"] = s3_fols
    _EVAL_CTX["cb_fols"] = cb_fols


def _eval_oof_from_csr(X_mode, row_of: dict, split_pairs, min_df: int, seed: int = SEED) -> tuple[float, float]:
    """
    Bit-identical to `a84.eval_detailed_oof` (`acc`, `auc`), using C-level CSR row/column slicing.
    """
    y_true_all, y_prob_all = [], []
    n_cols = X_mode.shape[1]
    for tr_items, te_items in split_pairs:
        tr_rows = [row_of[(y, id(fls))] for fls, y in tr_items]
        te_rows = [row_of[(y, id(fls))] for fls, y in te_items]
        tr_y = [y for _, y in tr_items]
        te_y = [y for _, y in te_items]

        X_tr_raw = X_mode[tr_rows]
        X_te_raw = X_mode[te_rows]
        if min_df > 1:
            col_df = np.bincount(X_tr_raw.indices, minlength=n_cols)
            keep = col_df >= min_df
            X_tr_raw = X_tr_raw[:, keep]
            X_te_raw = X_te_raw[:, keep]
        tfidf = TfidfTransformer(sublinear_tf=True)
        X_tr = tfidf.fit_transform(X_tr_raw)
        X_te = tfidf.transform(X_te_raw)

        clf = a84.LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(X_tr, tr_y)
        probs = clf.predict_proba(X_te)[:, 1]
        y_true_all.extend(te_y)
        y_prob_all.extend(probs.tolist())

    acc = a84.accuracy_score(y_true_all, [1 if p >= 0.5 else 0 for p in y_prob_all]) * 100.0
    auc = a84.roc_auc_score(y_true_all, y_prob_all)
    return float(acc), float(auc)


def eval_v86_suite(
    split_pairs,
    oof_lines,
    folios,
    folio_order,
    s1_fols,
    s2_fols,
    s3_fols,
    cb_fols,
    calc_bifolio: bool = True,
    n_perms: int = 1000,
    jkey: str = "",
    real_comb: dict | None = None,
) -> dict:
    # Build ONE Cython DictVectorizer CSR matrix over all unique folio docs in split_pairs
    row_of: dict[tuple[int, int], int] = {}
    docs_cnt: list[Counter] = []
    for tr_items, te_items in split_pairs:
        for fls, y in tr_items:
            k = (y, id(fls))
            if k not in row_of:
                row_of[k] = len(docs_cnt)
                if y == 1 and real_comb is not None:
                    docs_cnt.append(real_comb[fls[0]["folio"]])
                else:
                    docs_cnt.append(Counter(a84.extract_folio_features(fls, "combined")))
        for fls, y in te_items:
            k = (y, id(fls))
            if k not in row_of:
                row_of[k] = len(docs_cnt)
                if y == 1 and real_comb is not None:
                    docs_cnt.append(real_comb[fls[0]["folio"]])
                else:
                    docs_cnt.append(Counter(a84.extract_folio_features(fls, "combined")))

    dv = DictVectorizer(sparse=True, sort=True)
    X_comb = dv.fit_transform(docs_cnt).tocsr()
    fnames = dv.feature_names_
    c3_ix = np.array([i for i, fn in enumerate(fnames) if fn.startswith("c3:")], dtype=np.int32)
    X_c3 = X_comb[:, c3_ix].tocsr()

    is_b = jkey.startswith("B_")
    is_h = jkey.startswith("H")
    res = {
        "combined": _eval_oof_from_csr(X_comb, row_of, split_pairs, min_df=2, seed=SEED),
        "char3": _eval_oof_from_csr(X_c3, row_of, split_pairs, min_df=3, seed=SEED),
    }
    if not (is_b or is_h):
        bi_ix = np.array([i for i, fn in enumerate(fnames) if fn.startswith("bi:")], dtype=np.int32)
        wd_ix = np.array([i for i, fn in enumerate(fnames) if not (fn.startswith("c3:") or fn.startswith("bi:"))], dtype=np.int32)
        res["word"] = _eval_oof_from_csr(X_comb[:, wd_ix].tocsr(), row_of, split_pairs, min_df=2, seed=SEED)
        res["word_bigram"] = _eval_oof_from_csr(X_comb[:, bi_ix].tocsr(), row_of, split_pairs, min_df=2, seed=SEED)
    else:
        res["word"] = (float("nan"), float("nan"))
        res["word_bigram"] = (float("nan"), float("nan"))

    for tag, fset in [("CB", cb_fols), ("S1", s1_fols), ("S2", s2_fols), ("S3", s3_fols)]:
        sub = a84.filter_splits_by_folios(split_pairs, fset)
        if not sub:
            res[f"{tag}_comb"] = (float("nan"), float("nan"))
            if tag == "S1":
                res["S1_c3"] = (float("nan"), float("nan"))
            continue
        if not (is_b and tag == "S1"):
            res[f"{tag}_comb"] = _eval_oof_from_csr(X_comb, row_of, sub, min_df=2, seed=SEED)
        else:
            res["S1_comb"] = (float("nan"), float("nan"))
        if tag == "S1" and is_b:
            res["S1_c3"] = _eval_oof_from_csr(X_c3, row_of, sub, min_df=3, seed=SEED)

    res["hapax"] = compute_hapax_pct(oof_lines)
    if calc_bifolio:
        bif = v80.eval_strict7_bifolio_z(oof_lines, folios, folio_order, n_perms=n_perms, seed=SEED)
        res["bif_z"] = float(bif[3])
        res["bif_p"] = float(bif[4])
    else:
        res["bif_z"] = float("nan")
        res["bif_p"] = float("nan")
    return res


def _worker_eval_job(jkey: str):
    r_map = _EVAL_CTX["r_map"]
    items = _EVAL_CTX["fold_out"][jkey]
    real_comb = _EVAL_CTX["real_comb"]
    folios = _EVAL_CTX["folios"]
    folio_order = _EVAL_CTX["folio_order"]
    s1_fols = _EVAL_CTX["s1_fols"]
    s2_fols = _EVAL_CTX["s2_fols"]
    s3_fols = _EVAL_CTX["s3_fols"]
    cb_fols = _EVAL_CTX["cb_fols"]
    calc_bif = not jkey.startswith("B_")

    items = sorted(items, key=lambda x: x[0])
    sp_pairs, oof_lines = [], []
    tot_bits, tot_ent, tot_words, fol_ok, fol_tot = 0, 0.0, 0, 0, 0
    has_tr = bool(items[0][1][2])
    for _, (tr_f, te_f, s_tr, s_te, tb, te, tw, fok, ftot) in items:
        s_te_m = group_lines_by_folio(s_te)
        if has_tr:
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
    if has_tr:
        ev = eval_v86_suite(
            sp_pairs, oof_lines, folios, folio_order, s1_fols, s2_fols, s3_fols, cb_fols,
            calc_bifolio=calc_bif, n_perms=1000, jkey=jkey, real_comb=real_comb,
        )
    else:
        ev = {
            "combined": (float("nan"), float("nan")),
            "char3": (float("nan"), float("nan")),
            "word": (float("nan"), float("nan")),
            "word_bigram": (float("nan"), float("nan")),
            "CB_comb": (float("nan"), float("nan")),
            "S1_comb": (float("nan"), float("nan")),
            "S2_comb": (float("nan"), float("nan")),
            "S3_comb": (float("nan"), float("nan")),
            "hapax": compute_hapax_pct(oof_lines),
            "bif_z": float("nan"),
            "bif_p": float("nan"),
        }
        if calc_bif:
            bif = v80.eval_strict7_bifolio_z(oof_lines, folios, folio_order, n_perms=1000, seed=SEED)
            ev["bif_z"], ev["bif_p"] = float(bif[3]), float(bif[4])
    ev["bpw"] = tot_bits / max(1, tot_words)
    ev["hpw"] = tot_ent / max(1, tot_words)
    ev["tot_bits"] = tot_bits
    ev["tot_words"] = tot_words
    ev["fol_ok"] = fol_ok
    ev["fol_tot"] = fol_tot
    return jkey, ev


def run_smoke_test(body_lines, folios, gkf_folds) -> None:
    t0 = time.time()
    print("\n" + "=" * 108)
    print("[SMOKE TEST] Fold-0, Seed-0: 100.000% Bit-Exact Decode, Poison-Canary Zero-Leakage & Error Propagation")
    print("=" * 108)
    tr_f0, te_f0 = gkf_folds[0]
    smoke_te_f = set(te_f0[:4])
    tr_set0 = set(tr_f0)
    tr_l0 = [ln for ln in body_lines if ln["folio"] in tr_set0]
    te_l0 = [ln for ln in body_lines if ln["folio"] in smoke_te_f]
    rs0, ri0 = v81._cached_train_rhos(tr_l0, folios)
    get_sg_a = _build_ref_a_cache(tr_l0)
    mtables = build_manual_tables(tr_l0)
    ens_b, stems_b = b83._build_stem_lookup(tr_l0, decomp_fn=None)
    cfg_b = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False)

    # 1. Active Poison-Canary on Ref-A Stego & Ref-B Stego
    poison_te = []
    for ln in te_l0:
        d = dict(ln)
        d["words"] = ["qokedy" if (i % 2 == 0) else "daiin" for i in range(len(ln["words"]))]
        poison_te.append(d)
    r_a_clean = gen_ref_a_corpus(get_sg_a, rs0, ri0, te_l0, folios, 1442, StegoSpec("arith", None, "all"), verify_decode=True)
    r_a_pois = gen_ref_a_corpus(get_sg_a, rs0, ri0, poison_te, folios, 1442, StegoSpec("arith", None, "all"), verify_decode=True)
    tok_ac = [w for ln in r_a_clean["lines"] for w in ln["words"]]
    tok_ap = [w for ln in r_a_pois["lines"] for w in ln["words"]]
    assert tok_ac == tok_ap, "Ref-A Poison-Canary FAILED!"
    print(f"  Poison-Canary Ref-A (Range_Exact): {len(tok_ac)}/{len(tok_ac)} (100.000% bit-identical)")

    r_b_clean = gen_ref_b_corpus(tr_l0, ens_b, stems_b, 2186, te_l0, folios, 1442, cfg_b, 6, StegoSpec("arith", None, "all"), verify_decode=True)
    r_b_pois = gen_ref_b_corpus(tr_l0, ens_b, stems_b, 2186, poison_te, folios, 1442, cfg_b, 6, StegoSpec("arith", None, "all"), verify_decode=True)
    tok_bc = [w for ln in r_b_clean["lines"] for w in ln["words"]]
    tok_bp = [w for ln in r_b_pois["lines"] for w in ln["words"]]
    assert tok_bc == tok_bp, "Ref-B Poison-Canary FAILED!"
    print(f"  Poison-Canary Ref-B (Range_Exact): {len(tok_bc)}/{len(tok_bc)} (100.000% bit-identical)")

    # 2. All coder modes 100.000% Bit-Exact Decode Check on Fold-0
    print(f"\n  {'Scheme':<24} | {'Folios OK':>10} | {'Words':>6} | {'Bits/Word':>9} | {'Step H':>7} | {'Hapax%':>6}")
    print("  " + "-" * 78)
    for label, sp in [
        ("A_Huff_R16_all",   StegoSpec("huff", 16, "all")),
        ("A_Huff_Full_all",  StegoSpec("huff", None, "all")),
        ("A_Range_all",      StegoSpec("arith", None, "all")),
        ("A_Range_lex",      StegoSpec("arith", None, "lex_only")),
        ("A_Range_atom",     StegoSpec("arith", None, "atom_only")),
    ]:
        r = gen_ref_a_corpus(get_sg_a, rs0, ri0, te_l0, folios, 1442, sp, verify_decode=True)
        bpw = r["tot_bits"] / max(1, r["tot_words"])
        hpw = r["tot_ent"] / max(1, r["tot_words"])
        print(f"  {label:<24} | {r['fol_ok']:>4}/{r['fol_tot']:<4} | {r['tot_words']:>6} | {bpw:9.3f} | {hpw:7.3f} | {compute_hapax_pct(r['lines']):5.1f}%")
    for label, sp in [
        ("B_Huff_R16_l02",   StegoSpec("huff", 16, "all")),
        ("B_Range_l02",      StegoSpec("arith", None, "all")),
    ]:
        r = gen_ref_b_corpus(tr_l0, ens_b, stems_b, 2186, te_l0, folios, 1442, cfg_b, 6, sp, verify_decode=True)
        bpw = r["tot_bits"] / max(1, r["tot_words"])
        hpw = r["tot_ent"] / max(1, r["tot_words"])
        print(f"  {label:<24} | {r['fol_ok']:>4}/{r['fol_tot']:<4} | {r['tot_words']:>6} | {bpw:9.3f} | {hpw:7.3f} | {compute_hapax_pct(r['lines']):5.1f}%")
    for mscheme in ("H1_Manual_2Choice", "H2a_Manual_4Way_Fixed2b", "H2b_Manual_4Way_VarLen", "H3_Manual_Static_Parts"):
        r = gen_ref_a_corpus(get_sg_a, rs0, ri0, te_l0, folios, 1442, StegoSpec("plain"), verify_decode=True, manual_tables=mtables, manual_scheme=mscheme)
        bpw = r["tot_bits"] / max(1, r["tot_words"])
        print(f"  {mscheme:<24} | {r['fol_ok']:>4}/{r['fol_tot']:<4} | {r['tot_words']:>6} | {bpw:9.3f} | {'--':>7} | {compute_hapax_pct(r['lines']):5.1f}%")

    # 3. Quick error-propagation sanity check on Fold-0
    err0 = run_error_propagation_audit_fold(tr_l0, te_l0, folios, 0)
    print("\n  [Smoke Error Propagation Fold-0 (1-Word Substitution)]")
    for k, d in err0.items():
        arr = d["sub"]
        acc_m = float(np.mean([x[0] for x in arr]))
        sync_m = 100.0 * float(np.mean([x[2] for x in arr]))
        print(f"    {k:<16}: Post-Err BitAcc = {acc_m:5.1f}% | Self-Sync = {sync_m:5.1f}%")
    print(f"\n[SMOKE TEST PASSED] Elapsed: {time.time() - t0:.2f}s")


# =============================================================================
# 10. MAIN FULL BENCHMARK
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run fast Fold-0 Seed-0 verification (<=15s)")
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 116)
    print("Phase v8.6: Constructive Steganography Capacity Frontier & 15th-Century Historical Feasibility")
    print("=" * 116)
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | SciPy {scipy.__version__} | scikit-learn {sklearn.__version__}")
    print(f"SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED')} | BLAS threads = {os.environ.get('OMP_NUM_THREADS')} | C_ACCEL = {_C_ACCEL is not None}")

    sha_pre = sha256_file("ZL3b-n.txt")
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
        run_smoke_test(body_lines, folios, gkf_folds)
        sha_post = sha256_file("ZL3b-n.txt")
        assert sha_post == EXPECTED_SHA256
        print(f"ZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
        return

    # -------------------------------------------------------------------------
    # [PART 0] INTEGRITY, KRAFT/IDENTITY, REAL BASELINE & POISON-CANARY CHECK
    # -------------------------------------------------------------------------
    print("\n" + "=" * 116)
    print("[PART 0] REAL CORPUS REFERENCE METRICS, KRAFT/IDENTITY & ACTIVE POISON-CANARY AUDIT")
    print("=" * 116)
    real_hapax = compute_hapax_pct(body_lines)
    real_bif = v80.eval_strict7_bifolio_z(body_lines, folios, folio_order, n_perms=2000, seed=SEED)
    print(f"  REAL P_body (204f, {sum(len(ln['words']) for ln in body_lines):,} tok): "
          f"Hapax = {real_hapax:.2f}% | Strict 7-Frame Bifolio Z = {real_bif[3]:+.2f} (p = {real_bif[4]:.4f})")

    s2_lines = [ln for ln in body_lines if ln["hand"] == "2"]
    sg_chk_a = v82.build_c12v4_params(s2_lines, mode="compact_4k5", fix_p1_bal=True)
    stem_chk_b = b83._prepare_pruner_stem(s2_lines, decomp_fn=None)
    sg_chk_b = b83._slice_stem_to_budget(stem_chk_b, 2186)
    vocab_chk = [w for w, _ in Counter(w for ln in s2_lines for w in ln["words"]).most_common(400)]
    cfg_l02 = cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False)
    cfg_l05 = cdm.CompactDMSmoothConfig(lam=0.05, alpha_w=200.0, use_waves=False, use_echo_brake=False)
    id_res = cdm.verify_kraft_and_identity(sg_chk_b, vocab_chk, cfg_l02, n_draws=6000)
    print(f"  Ref-A (Clean Compact-4k5) S2 free params = {sg_chk_a['total_free_params']:,}")
    print(f"  Ref-B (v8.5 Unified K6+w200+l02 @ <=2186): Kraft sum t=2 = {id_res['kraft_sum_t2']:.4f} (ok: {id_res['kraft_ok']}) | "
          f"MC max|err| top-15 = {id_res['mc_max_abs_err_top15']:.4f} (ok: {id_res['mc_ok']})")
    assert id_res["kraft_ok"] and id_res["mc_ok"]

    # Active Poison-Canary on Fold 0 for BOTH Ref-A Range Stego & Ref-B Range Stego & Manual H2a
    tr_f0, te_f0 = gkf_folds[0]
    tr_l0 = [ln for ln in body_lines if ln["folio"] in set(tr_f0)]
    te_l0 = [ln for ln in body_lines if ln["folio"] in set(te_f0)]
    poison_te = [dict(ln, words=["qokedy" if (i % 2 == 0) else "daiin" for i in range(len(ln["words"]))]) for ln in te_l0]
    rs0, ri0 = v81._cached_train_rhos(tr_l0, folios)
    get_sg_a0 = _build_ref_a_cache(tr_l0)
    mt0 = build_manual_tables(tr_l0)
    ens_b0, st_b0 = b83._build_stem_lookup(tr_l0, decomp_fn=None)

    sc_b0 = ({}, {})
    for pname, fn in [
        ("Ref-A Range_Exact", lambda tl: gen_ref_a_corpus(get_sg_a0, rs0, ri0, tl, folios, 1442, StegoSpec("arith", None, "all"), verify_decode=False)),
        ("Ref-B Range_l02",   lambda tl: gen_ref_b_corpus(tr_l0, ens_b0, st_b0, 2186, tl, folios, 1442, cfg_l02, 6, StegoSpec("arith", None, "all"), verify_decode=False, shared_caches=sc_b0)),
        ("Manual H2a_4Way",   lambda tl: gen_ref_a_corpus(get_sg_a0, rs0, ri0, tl, folios, 1442, StegoSpec("plain"), verify_decode=False, manual_tables=mt0, manual_scheme="H2a_Manual_4Way_Fixed2b")),
    ]:
        rc, rp = fn(te_l0), fn(poison_te)
        tc = [w for ln in rc["lines"] for w in ln["words"]]
        tp = [w for ln in rp["lines"] for w in ln["words"]]
        same = sum(1 for a, b in zip(tc, tp) if a == b)
        print(f"  Active Poison-Canary Fold-0 ({pname:<18}): {same}/{len(tc)} ({100.0 * same / len(tc):.3f}% bit-identical)")
        assert same == len(tc)

    # -------------------------------------------------------------------------
    # DEFINE ALL JOBS ACROSS 5 QUIRE-DISJOINT FOLDS (SINGLE PARALLEL PASS)
    # -------------------------------------------------------------------------
    ref_a_3seed = [
        ("A_Plain",       StegoSpec("plain", None, "all")),
        ("A_Huff_R16",    StegoSpec("huff",  16,   "all")),
        ("A_Range_Exact", StegoSpec("arith", None, "all")),
    ]
    ref_a_s0_extra = [
        ("A_Huff_R2",       StegoSpec("huff",  2,    "all"),       False),
        ("A_Huff_R4",       StegoSpec("huff",  4,    "all"),       False),
        ("A_Huff_R8",       StegoSpec("huff",  8,    "all"),       False),
        ("A_Huff_R32",      StegoSpec("huff",  32,   "all"),       False),
        ("A_Huff_Full",     StegoSpec("huff",  None, "all"),       False),
        ("A_Huff_R16_lex",  StegoSpec("huff",  16,   "lex_only"),  False),
        ("A_Huff_R16_atom", StegoSpec("huff",  16,   "atom_only"), False),
        ("A_Range_lex",     StegoSpec("arith", None, "lex_only"),  True),
        ("A_Range_atom",    StegoSpec("arith", None, "atom_only"), True),
    ]
    ref_b_3seed = [
        ("B_Plain_l02",       2186, 6, cfg_l02, StegoSpec("plain", None, "all")),
        ("B_Huff_R16_l02",    2186, 6, cfg_l02, StegoSpec("huff",  16,   "all")),
        ("B_Range_Exact_l02", 2186, 6, cfg_l02, StegoSpec("arith", None, "all")),
    ]
    ref_b_s0_extra = [
        ("B_Huff_Full_l02",   2186, 6, cfg_l02, StegoSpec("huff",  None, "all"), True),
        ("B_Huff_R16_l05",    2186, 6, cfg_l05, StegoSpec("huff",  16,   "all"), True),
        ("B_Range_Exact_l05", 2186, 6, cfg_l05, StegoSpec("arith", None, "all"), True),
    ]
    manual_3seed = [
        ("H1_Manual_2Choice",      "H1_Manual_2Choice"),
        ("H2a_Manual_4Way_Fixed2b","H2a_Manual_4Way_Fixed2b"),
        ("H2b_Manual_4Way_VarLen", "H2b_Manual_4Way_VarLen"),
        ("H3_Manual_Static_Parts", "H3_Manual_Static_Parts"),
    ]

    jobs_a, jobs_b, jobs_m = [], [], []
    for name, sp in ref_a_3seed:
        for si in (0, 1, 2):
            jobs_a.append((f"{name}_s{si}", sp, THREE_SEEDS_GKF[si], False))
    for name, sp, oof_o in ref_a_s0_extra:
        jobs_a.append((f"{name}_s0", sp, THREE_SEEDS_GKF[0], oof_o))
    for name, bud, nt, cfg, sp in ref_b_3seed:
        for si in (0, 1, 2):
            jobs_b.append((f"{name}_s{si}", bud, nt, cfg, sp, THREE_SEEDS_GKF[si], False))
    for name, bud, nt, cfg, sp, oof_o in ref_b_s0_extra:
        jobs_b.append((f"{name}_s0", bud, nt, cfg, sp, THREE_SEEDS_GKF[0], oof_o))
    for name, ms in manual_3seed:
        for si in (0, 1, 2):
            jobs_m.append((f"{name}_s{si}", ms, THREE_SEEDS_GKF[si]))

    t_gen = time.time()
    fold_ord_sched = [1, 0, 2, 3, 4]
    tasks = (
        [("A", sp_i, gkf_folds[sp_i][0], gkf_folds[sp_i][1], body_lines, folios, jobs_a, [], jobs_m, False, True) for sp_i in fold_ord_sched]
        + [("B", sp_i, gkf_folds[sp_i][0], gkf_folds[sp_i][1], body_lines, folios, [], jobs_b, [], True, True) for sp_i in fold_ord_sched]
    )
    fold_out = defaultdict(list)
    mdl_agg = {"l02": [0.0, 0, 0], "l05": [0.0, 0, 0]}
    err_agg = defaultdict(lambda: {"sub": [], "omit": []})

    with ProcessPoolExecutor(max_workers=2) as ex:
        for sp_i, out_d, mdl_d, err_d in ex.map(_worker_fold_block, tasks):
            for k, v in out_d.items():
                fold_out[k].append((sp_i, v))
            for tag, (bs, ts, zs) in mdl_d.items():
                mdl_agg[tag][0] += bs
                mdl_agg[tag][1] += ts
                mdl_agg[tag][2] += zs
            if err_d:
                for k, dd in err_d.items():
                    err_agg[k]["sub"].extend(dd["sub"])
                    err_agg[k]["omit"].extend(dd["omit"])

    print(f"\n  [All 5 folds (10 balanced blocks) generated + 100% Bit-Exact decoded + MDL + Error-Prop completed in {time.time() - t_gen:.1f}s]", flush=True)

    t_ev = time.time()
    _init_eval_ctx(r_map, fold_out, folios, folio_order, s1_fols, s2_fols, s3_fols, cb_fols)
    eval_keys = sorted(fold_out.keys())
    eval_cache = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for jkey, ev in ex.map(_worker_eval_job, eval_keys):
            eval_cache[jkey] = ev
    print(f"  [All {len(eval_cache)} OOF classifier & Bifolio Z evaluations completed in {time.time() - t_ev:.1f}s]", flush=True)

    def _get_ev(jkey: str, calc_bif: bool = True):
        return eval_cache[jkey]

    def _ms(arr):
        return float(np.mean(arr)), float(np.std(arr))

    # -------------------------------------------------------------------------
    # [PART 1] REFERENCE A (`Clean Compact-4k5`): 3-SEED & CAPACITY FRONTIER
    # -------------------------------------------------------------------------
    print("\n" + "=" * 116)
    print("[PART 1A] REFERENCE A (`Clean Compact-4k5`): 3-SEED QUIRE-DISJOINT GKF(5) COMPARISON")
    print("=" * 116)
    print(f"{'Model':<15} | {'Bits/w':>6} {'DecOK':>7} | {'ALL_cb (3s)':>12} {'ALL_AUC':>11} {'ALL_c3':>12} {'word':>6} {'wbi':>6} | "
          f"{'CB_cb':>6} {'S1_cb':>6} {'S2_cb':>6} {'S3_cb':>6} | {'Hapax':>6} {'BifZ (3s)':>11}")
    print("-" * 132)
    a3_store = {}
    for name, _ in ref_a_3seed:
        evs = [_get_ev(f"{name}_s{si}", calc_bif=True) for si in (0, 1, 2)]
        a3_store[name] = evs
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
        bz_m, bz_s = _ms([e["bif_z"] for e in evs])
        print(f"{name:<15} | {bpw_m:6.3f} {fok:>3}/{ftot:<3} | {ac_m:5.1f}±{ac_s:4.1f}%  {au_m:.3f}±{au_s:.3f}  {c3_m:5.1f}±{c3_s:4.1f}% "
              f"{wd_m:5.1f}% {wb_m:5.1f}% | {cb_m:5.1f}% {s1_m:5.1f}% {s2_m:5.1f}% {s3_m:5.1f}% | {hp_m:5.1f}% {bz_m:+5.2f}±{bz_s:4.2f}")

    # Delta vs A_Plain (3-seed paired)
    print("\n  [Paired Delta vs A_Plain (3-seed mean)]")
    base_evs = a3_store["A_Plain"]
    for name in ("A_Huff_R16", "A_Range_Exact"):
        evs = a3_store[name]
        d_cb = float(np.mean([e["combined"][0] - b["combined"][0] for e, b in zip(evs, base_evs)]))
        d_au = float(np.mean([e["combined"][1] - b["combined"][1] for e, b in zip(evs, base_evs)]))
        d_c3 = float(np.mean([e["char3"][0] - b["char3"][0] for e, b in zip(evs, base_evs)]))
        d_hp = float(np.mean([e["hapax"] - b["hapax"] for e, b in zip(evs, base_evs)]))
        d_bz = float(np.mean([e["bif_z"] - b["bif_z"] for e, b in zip(evs, base_evs)]))
        print(f"    {name:<15} - A_Plain: dALL_cb = {d_cb:+5.2f}pp | dAUC = {d_au:+.4f} | dchar3 = {d_c3:+5.2f}pp | "
              f"dHapax = {d_hp:+5.2f}pp | dBifZ = {d_bz:+.2f}")

    print("\n" + "=" * 116)
    print("[PART 1B] REFERENCE A CAPACITY vs DETECTABILITY FRONTIER (SEED-0: R TRUNCATION & TARGET SCOPE SWEEP)")
    print("=" * 116)
    frontier_order = [
        "A_Plain", "A_Huff_R2", "A_Huff_R4", "A_Huff_R8", "A_Huff_R16", "A_Huff_R32", "A_Huff_Full", "A_Range_Exact",
        "A_Huff_R16_lex", "A_Huff_R16_atom", "A_Range_lex", "A_Range_atom",
    ]
    print(f"{'Config':<17} | {'Bits/w':>6} {'StepH':>6} {'DecOK':>7} | {'ALL_cb':>6} {'AUC':>6} {'ALL_c3':>6} {'word':>6} {'wbi':>6} | "
          f"{'CB_cb':>6} {'S1_cb':>6} {'S2_cb':>6} | {'Hapax':>6} {'BifZ':>6} {'Bif_p':>6}")
    print("-" * 124)
    def _fmt_p(v, suf="%"):
        return "   -- " if math.isnan(v) else f"{v:5.1f}{suf}"
    def _fmt_a(v):
        return "  --  " if math.isnan(v) else f"{v:6.3f}"
    for name in frontier_order:
        e = _get_ev(f"{name}_s0", calc_bif=True)
        print(f"{name:<17} | {e['bpw']:6.3f} {e['hpw']:6.3f} {e['fol_ok']:>3}/{e['fol_tot']:<3} | "
              f"{_fmt_p(e['combined'][0])} {_fmt_a(e['combined'][1])} {_fmt_p(e['char3'][0])} {_fmt_p(e['word'][0])} {_fmt_p(e['word_bigram'][0])} | "
              f"{_fmt_p(e['CB_comb'][0])} {_fmt_p(e['S1_comb'][0])} {_fmt_p(e['S2_comb'][0])} | "
              f"{e['hapax']:5.1f}% {e['bif_z']:+6.2f} {e['bif_p']:6.4f}")

    # -------------------------------------------------------------------------
    # [PART 2] REFERENCE B (`v8.5` UNIFIED CORE @ <= 2,186) & MDL-CAPACITY LINK
    # -------------------------------------------------------------------------
    print("\n" + "=" * 116)
    print("[PART 2A] REFERENCE B (`v8.5` UNIFIED CORE `K6+w200+l02` @ <= 2,186): 3-SEED GKF(5) COMPARISON")
    print("=" * 116)
    print(f"{'Model':<18} | {'Bits/w':>6} {'StepH':>6} {'DecOK':>7} | {'ALL_cb (3s)':>12} {'ALL_AUC':>11} {'ALL_c3':>12} | "
          f"{'CB_cb':>6} {'S1_c3':>6} {'S2_cb':>6} {'S3_cb':>6} | {'Hapax':>6}")
    print("-" * 126)
    b3_store = {}
    for name, _, _, _, _ in ref_b_3seed:
        evs = [_get_ev(f"{name}_s{si}", calc_bif=False) for si in (0, 1, 2)]
        b3_store[name] = evs
        bpw_m = float(np.mean([e["bpw"] for e in evs]))
        hpw_m = float(np.mean([e["hpw"] for e in evs]))
        fok, ftot = sum(e["fol_ok"] for e in evs), sum(e["fol_tot"] for e in evs)
        ac_m, ac_s = _ms([e["combined"][0] for e in evs])
        au_m, au_s = _ms([e["combined"][1] for e in evs])
        c3_m, c3_s = _ms([e["char3"][0] for e in evs])
        cb_m = float(np.mean([e["CB_comb"][0] for e in evs]))
        s13_m = float(np.mean([e["S1_c3"][0] for e in evs]))
        s2_m = float(np.mean([e["S2_comb"][0] for e in evs]))
        s3_m = float(np.mean([e["S3_comb"][0] for e in evs]))
        hp_m = float(np.mean([e["hapax"] for e in evs]))
        print(f"{name:<18} | {bpw_m:6.3f} {hpw_m:6.3f} {fok:>3}/{ftot:<3} | {ac_m:5.1f}±{ac_s:4.1f}%  {au_m:.3f}±{au_s:.3f}  {c3_m:5.1f}±{c3_s:4.1f}% | "
              f"{cb_m:5.1f}% {s13_m:5.1f}% {s2_m:5.1f}% {s3_m:5.1f}% | {hp_m:5.1f}%")

    print("\n  [PART 2B] REFERENCE B `l02/l05` SUPPLEMENTARY CAPACITY AUDIT (ALL 204 OOF FOLIOS) & MDL-CAPACITY LINK")
    for name, _, _, _, _, _ in ref_b_s0_extra:
        e = _get_ev(f"{name}_s0", calc_bif=False)
        print(f"    {name:<18} | Bits/w={e['bpw']:6.3f} | StepH={e['hpw']:6.3f} | DecOK={e['fol_ok']}/{e['fol_tot']} | Hapax={e['hapax']:5.1f}%")

    print("\n  [Unified `sample == score` Held-Out MDL (bits/tok) vs Realized Stego Capacity (bits/word)]")
    for tag, r16_k, rng_k in [("l02", "B_Huff_R16_l02_s0", "B_Range_Exact_l02_s0"), ("l05", "B_Huff_R16_l05_s0", "B_Range_Exact_l05_s0")]:
        bs, ts, zs = mdl_agg[tag]
        mdl_bpt = bs / max(1, ts)
        e_r16 = _get_ev(r16_k, calc_bif=False)
        e_rng = _get_ev(rng_k, calc_bif=False)
        print(f"    K6+w200+{tag} (@ <=2186): Held-out MDL = {mdl_bpt:.4f} bits/tok (zeros={zs}/{ts}) | "
              f"Exact-Range Cap = {e_rng['bpw']:.3f} bits/w (StepH = {e_rng['hpw']:.3f}, {100.0*e_rng['bpw']/mdl_bpt:.1f}% of MDL) | "
              f"Huff-R16 Cap = {e_r16['bpw']:.3f} bits/w")

    # -------------------------------------------------------------------------
    # [PART 3] 15TH-CENTURY HISTORICAL FEASIBILITY & 1-WORD ERROR PROPAGATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 116)
    print("[PART 3A] 15TH-CENTURY MANUAL PAPER-TABLE SCHEMES: 3-SEED QUIRE-DISJOINT GKF(5) DETECTABILITY")
    print("=" * 116)
    table_meta = {
        "H1_Manual_2Choice":       (6,  "3 binary switches (ch/sh, -dy/-ey, o-/qo-)"),
        "H2a_Manual_4Way_Fixed2b": (96, "24 freq-matched 4-word quartets (fixed 2b)"),
        "H2b_Manual_4Way_VarLen":  (96, "24 skewed 4-word quartets (static 1-3b)"),
        "H3_Manual_Static_Parts":  (8,  "Top-4 prefix (2b) + Top-4 suffix (2b)"),
    }
    print(f"{'Manual Scheme':<23} {'Tbl':>4} | {'Bits/w':>6} {'DecOK':>7} | {'ALL_cb (3s)':>12} {'ALL_AUC':>11} {'ALL_c3':>12} | "
          f"{'CB_cb':>6} {'S1_cb':>6} {'S2_cb':>6} {'S3_cb':>6} | {'Hapax':>6} {'BifZ (3s)':>11}")
    print("-" * 132)
    for name, _ in manual_3seed:
        evs = [_get_ev(f"{name}_s{si}", calc_bif=True) for si in (0, 1, 2)]
        tbl_sz = table_meta[name][0]
        bpw_m = float(np.mean([e["bpw"] for e in evs]))
        fok, ftot = sum(e["fol_ok"] for e in evs), sum(e["fol_tot"] for e in evs)
        ac_m, ac_s = _ms([e["combined"][0] for e in evs])
        au_m, au_s = _ms([e["combined"][1] for e in evs])
        c3_m, c3_s = _ms([e["char3"][0] for e in evs])
        cb_m = float(np.mean([e["CB_comb"][0] for e in evs]))
        s1_m = float(np.mean([e["S1_comb"][0] for e in evs]))
        s2_m = float(np.mean([e["S2_comb"][0] for e in evs]))
        s3_m = float(np.mean([e["S3_comb"][0] for e in evs]))
        hp_m = float(np.mean([e["hapax"] for e in evs]))
        bz_m, bz_s = _ms([e["bif_z"] for e in evs])
        print(f"{name:<23} {tbl_sz:>4} | {bpw_m:6.3f} {fok:>3}/{ftot:<3} | {ac_m:5.1f}±{ac_s:4.1f}%  {au_m:.3f}±{au_s:.3f}  {c3_m:5.1f}±{c3_s:4.1f}% | "
              f"{cb_m:5.1f}% {s1_m:5.1f}% {s2_m:5.1f}% {s3_m:5.1f}% | {hp_m:5.1f}% {bz_m:+5.2f}±{bz_s:4.2f}")

    print("\n" + "=" * 116)
    print("[PART 3B] SINGLE-WORD SCRIBAL ERROR PROPAGATION AUDIT (OOF FOLIOS, N_f PER SCHEME, MIDPOINT 1-WORD ERROR)")
    print("=" * 116)
    err_order = [
        ("A_Huff_R16",     "~4,470p + dynamic Huffman tree/word"),
        ("A_Huff_Full",    "~4,470p + full dynamic Huffman/word"),
        ("A_Range_Exact",  "~4,470p + 32-bit range state/word"),
        ("B_Range_l02",    "<=2,186p + Polya + 32-bit range/word"),
        ("H1_Manual_2Ch",  "6 entries (memorizable, 0 dynamic state)"),
        ("H2a_Manual_4F2", "96 entries (1 parchment spread, 0 state)"),
        ("H2b_Manual_4VL", "96 entries (1 spread, var-len bits, 0 state)"),
        ("H3_Manual_Parts","8 entries (memorizable, 0 dynamic state)"),
    ]
    print(f"{'Scheme':<16} {'N_f':>3} | {'Sub PostAcc':>11} {'Sub BadB':>9} {'Sub Sync%':>9} | "
          f"{'Omit PostAcc':>12} {'Omit BadB':>9} {'Omit Sync%':>10} | {'Operational Requirement'}")
    print("-" * 124)
    for key, req in err_order:
        s_arr = err_agg[key]["sub"]
        o_arr = err_agg[key]["omit"]
        s_acc = float(np.mean([x[0] for x in s_arr]))
        s_bad = float(np.mean([x[1] for x in s_arr]))
        s_syn = 100.0 * float(np.mean([x[2] for x in s_arr]))
        o_acc = float(np.mean([x[0] for x in o_arr]))
        o_bad = float(np.mean([x[1] for x in o_arr]))
        o_syn = 100.0 * float(np.mean([x[2] for x in o_arr]))
        print(f"{key:<16} {len(s_arr):>3} | {s_acc:10.2f}% {s_bad:9.1f} {s_syn:8.1f}% | "
              f"{o_acc:11.2f}% {o_bad:9.1f} {o_syn:9.1f}% | {req}")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
