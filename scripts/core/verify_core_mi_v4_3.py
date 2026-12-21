#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Core-Core MI Bias-Correction & Coarse-Graining Verification Script
Reproduces Section 2.5 item 4 (retraction of negative CoreMI) of voynich_structural_analysis_report_v4_3.md.

Usage:
    python3 verify_core_mi.py ZL3b-n.txt [--seed 42]
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import re
import math
import time
import argparse
import platform
from collections import Counter, defaultdict

import numpy as np

FOLIO_RE = re.compile(r'^<([^>\.]+)>\s+<!(.*?)>')
LOCUS_RE = re.compile(r'^<([^>\.]+)\.(\d+),([^>]+)>\s+(.*)$')

PREFIXES = ['qo', 'o', 'y', 'd', 's', 'l']
SUFFIXES = [
    'eeody', 'eody', 'eedy', 'edy', 'ody', 'idy', 'dy',
    'aiin', 'aiir', 'oiin', 'ain', 'iin', 'in',
    'eeey', 'eey', 'ey', 'oy', 'y',
    'eol', 'eor', 'eal', 'ear', 'eam', 'eom',
    'am', 'om', 'm', 'al', 'ol', 'ar', 'or', 's', 'd'
]


def clean_voynich_v4(raw):
    t = re.sub(r'<!.*?>', '', raw)
    t = re.sub(r'<[^>]+>', ' ', t)
    t = re.sub(r'\[([^:\]]+):[^\]]*\]', r'\1', t)
    t = t.replace('{', '').replace('}', '')
    t = re.sub(r'@\d+;', '', t)
    t = t.replace(',', '')
    return [w for w in re.split(r'[\.\s]+', t) if w and re.match(r'^[a-z]+$', w)]


def get_core(w):
    for p in PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 2:
            if p == 's' and w.startswith('sh'):
                continue
            w = w[len(p):]
            break
    for s in SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 1:
            w = w[:-len(s)]
            break
    return w


def main():
    parser = argparse.ArgumentParser(description="Voynich CoreMI coarse-graining & Miller-Madow verification")
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    print("========================================================================")
    print("VOYNICH CORE-TO-CORE MI VERIFICATION LOG (verify_core_mi.py)")
    print("========================================================================")
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}")
    print(f"Random Seed : {args.seed}")

    folio_rows = defaultdict(list)
    with open(args.filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            if FOLIO_RE.match(s):
                continue
            ml = LOCUS_RE.match(s)
            if not ml:
                continue
            folio, num, ltype, raw = ml.groups()
            if 'P' in ltype and 'Pb' not in ltype:
                ws = clean_voynich_v4(raw)
                if ws:
                    folio_rows[folio].append([get_core(w) for w in ws])

    all_cores = [c for rows in folio_rows.values() for r in rows for c in r]
    core_counts = Counter(all_cores)
    print(f"Corpus      : {len(all_cores)} tokens, {len(core_counts)} unique cores (v4 canonical)")
    print("Baseline    : Within-folio shuffle only (within-paragraph / within-line unverified)")
    print("------------------------------------------------------------------------")

    t0 = time.time()
    for top_n, n_shuf in [(5, 1000), (10, 1000), (20, 1000), (30, 1000), (50, 1000), (None, 200)]:
        if top_n is None:
            vocab = list(core_counts.keys())
            c2id = {c: i for i, c in enumerate(vocab)}
            K = len(vocab)
            label = f"All cores (K={K})"
        else:
            top_set = [c for c, _ in core_counts.most_common(top_n)]
            c2id = {c: i for i, c in enumerate(top_set)}
            K = top_n + 1
            label = f"Top {top_n:2d} + Other (K={K})"

        f_flat, f_lens = [], []
        for rows in folio_rows.values():
            if sum(len(r) for r in rows) < 2:
                continue
            flat = [c2id.get(c, top_n) if top_n is not None else c2id[c] for r in rows for c in r]
            f_flat.append(np.array(flat, dtype=np.int32))
            f_lens.append([len(r) for r in rows])

        def extract_pairs(arrs):
            a_list, b_list = [], []
            for arr, lens in zip(arrs, f_lens):
                idx = 0
                for ln in lens:
                    if ln >= 2:
                        a_list.append(arr[idx:idx + ln - 1])
                        b_list.append(arr[idx + 1:idx + ln])
                    idx += ln
            return np.concatenate(a_list), np.concatenate(b_list)

        def mi_plugin_and_mm(a, b):
            n = len(a)
            _, ca = np.unique(a, return_counts=True)
            _, cb = np.unique(b, return_counts=True)
            pa, pb = ca / n, cb / n
            ha = -np.sum(pa * np.log2(pa))
            hb = -np.sum(pb * np.log2(pb))
            keys = a.astype(np.int64) * (K + 1) + b.astype(np.int64)
            _, cab = np.unique(keys, return_counts=True)
            pab = cab / n
            hab = -np.sum(pab * np.log2(pab))
            mi_plug = float(ha + hb - hab)
            mm_corr = (len(cab) - len(ca) - len(cb) + 1) / (2.0 * n * math.log(2.0))
            mi_mm = float(mi_plug - mm_corr)
            return mi_plug, mi_mm, len(cab)

        a_real, b_real = extract_pairs(f_flat)
        n_pairs = len(a_real)
        r_plug, r_mm, r_mab = mi_plugin_and_mm(a_real, b_real)

        rng = np.random.default_rng(args.seed)
        s_plugs = np.empty(n_shuf)
        s_mms = np.empty(n_shuf)
        s_mabs = np.empty(n_shuf)
        for t in range(n_shuf):
            shuf_arrs = [rng.permutation(arr) for arr in f_flat]
            sa, sb = extract_pairs(shuf_arrs)
            s_plugs[t], s_mms[t], s_mabs[t] = mi_plugin_and_mm(sa, sb)

        exc_plug = r_plug - float(np.mean(s_plugs))
        exc_mm = r_mm - float(np.mean(s_mms))
        p_plug_high = (int(np.sum(s_plugs >= r_plug)) + 1) / (n_shuf + 1)
        p_plug_low = (int(np.sum(s_plugs <= r_plug)) + 1) / (n_shuf + 1)
        p_mm_high = (int(np.sum(s_mms >= r_mm)) + 1) / (n_shuf + 1)
        p_mm_low = (int(np.sum(s_mms <= r_mm)) + 1) / (n_shuf + 1)

        print(f"[{label:<22}] n_pairs={n_pairs}, shuffles={n_shuf} | unique_pairs: real={r_mab:5d} vs shuf={np.mean(s_mabs):7.1f}")
        print(f"  Plugin MI      : real={r_plug:.5f}b vs shuf={np.mean(s_plugs):.5f}b | exc={exc_plug:+.5f}b | p_high={p_plug_high:.4f}, p_low={p_plug_low:.4f}")
        print(f"  Miller-Madow MI: real={r_mm:.5f}b vs shuf={np.mean(s_mms):.5f}b | exc={exc_mm:+.5f}b | p_high={p_mm_high:.4f}, p_low={p_mm_low:.4f}")

    print("------------------------------------------------------------------------")
    print(f"Elapsed: {time.time() - t0:.1f}s")
    print("========================================================================")


if __name__ == '__main__':
    main()