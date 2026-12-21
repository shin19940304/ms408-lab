#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Generative & Verbose-Cipher Benchmark Simulation (Route B / v1)
Compares real Voynich paragraph text (exact v4 canonical: 31,893 words, 204 folios)
against natural-language prose and 7 zero-leak generative / verbose-cipher models
mapped onto the exact same folio and line-length template.

Models compared:
  0.  Real Voynich (ZL3b-n.txt, v4 canonical strict alpha)
  0b. Real English Prose (natural-language baseline, 31,893 words)
  1+. Multi-Table Cardan Grille (Rugg 2004-style, 4 large tables + random jumps)
  2+. Self-Citation Copy & Mutate (Timm & Schinner 2020-style, recency window + slot/char mutation)
  3+. Phonological-Switch Slot Model (3-slot + folio suffix mode + prev-y -> qo- boundary switch)
  4A. Deterministic 1-to-1 Verbose Positional Cipher (English -> 3-slot Voynich-like word)
  4B+. Frequency-Proportional Homophonic Verbose Cipher + Boundary Switch (English -> Voynich)
  4C. Syllabic-Chunk Verbose Cipher (English CV/CVC chunks -> 3-slot Voynich-like word)
  5.  Hybrid (Self-Citation + Phonological Boundary Switch + Folio Suffix Mode)

Usage:
    python3 simulate_voynich_models.py ZL3b-n.txt [--english-text path/to/english.txt] [--seed 42]
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import os
import sys
import re
import math
import time
import random
import argparse
import platform
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import scipy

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

# Fixed compact Voynich-like phonological building blocks (NO sampling from real Voynich word list)
V_PREFS = ['', 'qo', 'o', 'y', 'd', 's', 'l']
V_CORES_RICH = [
    'k', 'ch', 't', 'sh', 'a', 'ckh', 'cth', 'cph', 'cfh', 'kch', 'tch', 'pch', 'fch',
    'ol', 'or', 'ar', 'al', 'ke', 'te', 'che', 'she', 'lk', 'lt', 'lch', 'lsh',
    'chckh', 'shckh', 'chcth', 'shcth', 'olk', 'olt', 'olch', 'olsh', 'dch', 'dsh',
    'chot', 'shot', 'chok', 'shok', 'ched', 'shed', 'ked', 'ted', 'pched', 'fched',
    'ckhe', 'cthe', 'cphe', 'cfhe', 'kche', 'tche', 'pche', 'fche', 'chp', 'shp',
    'kee', 'tee', 'chee', 'shee', 'keed', 'teed', 'cheed', 'sheed', 'kal', 'kar', 'tal', 'tar'
]
V_SUFFS = [
    'edy', 'eedy', 'dy', 'y', 'ey', 'eey', 'aiin', 'ain', 'ol', 'or', 'al', 'ar',
    'am', 'om', 's', 'd', 'eol', 'eor', 'ody', 'aldy', 'ardy', 'oly', 'ory', 'ainy', ''
]


def clean_voynich_v4(raw):
    """Exact v4 canonical cleaning matching run_v4.log (31,893 words)."""
    t = re.sub(r'<!.*?>', '', raw)
    t = re.sub(r'<[^>]+>', ' ', t)
    t = re.sub(r'\[([^:\]]+):[^\]]*\]', r'\1', t)
    t = t.replace('{', '').replace('}', '')
    t = re.sub(r'@\d+;', '', t)
    t = t.replace(',', '')
    return [w for w in re.split(r'[\.\s]+', t) if w and re.match(r'^[a-z]+$', w)]


def load_voynich(filepath):
    folio_lines = defaultdict(list)
    folio_order = []
    cur_folio = None
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            mf = FOLIO_RE.match(s)
            if mf:
                cur_folio = mf.group(1)
                folio_order.append(cur_folio)
                continue
            ml = LOCUS_RE.match(s)
            if not ml:
                continue
            folio, num, ltype, raw = ml.groups()
            if 'P' in ltype and 'Pb' not in ltype:
                ws = clean_voynich_v4(raw)
                if ws:
                    folio_lines[folio].append(ws)
    active = [f for f in folio_order if folio_lines[f]]
    template = [(f, [len(r) for r in folio_lines[f]]) for f in active]
    total = sum(ln for _, ls in template for ln in ls)
    return {f: folio_lines[f] for f in active}, template, total


def load_english_prose(total_words, custom_path=None):
    """Load English prose from user-specified file or local system docs."""
    words = []
    sources_used = 0
    if custom_path:
        with open(custom_path, 'r', encoding='utf-8', errors='ignore') as f:
            txt = f.read()
        words = re.findall(r'\b[a-z]{2,14}\b', txt.lower())
        sources_used = 1
        source_desc = f"custom file ({custom_path})"
    else:
        seen_h = set()
        search_roots = ['/usr/share/common-licenses', '/usr/share/doc', '/usr/local/lib/python3.10/site-packages']
        for root_dir in search_roots:
            if not os.path.exists(root_dir):
                continue
            for dirpath, _, filenames in os.walk(root_dir):
                for fn in sorted(filenames):
                    fl = fn.lower()
                    if fl.endswith(('.txt', '.md', '.rst')) or root_dir == '/usr/share/common-licenses':
                        if any(b in fl for b in ('changelog', 'manifest', 'test_data', 'lexicon', 'spelling', 'pdist', 'subtag', 'latin-modern', 'tex-gyre')):
                            continue
                        fp = os.path.join(dirpath, fn)
                        try:
                            sz = os.path.getsize(fp)
                            if sz < 1000 or sz > 300000:
                                continue
                            txt = open(fp, 'r', encoding='utf-8', errors='ignore').read()
                        except Exception:
                            continue
                        h = hash(txt[:400])
                        if h in seen_h:
                            continue
                        seen_h.add(h)
                        txt = re.sub(r'```.*?```', ' ', txt, flags=re.S)
                        txt = re.sub(r'https?://\S+', ' ', txt)
                        doc_ws = []
                        for line in txt.splitlines():
                            s = line.strip()
                            if len(s) < 35 or s.startswith(('#', '>', '|', '-', '*', '..', '::', '//', '/*', 'Copyright')):
                                continue
                            if sum(c in '{}[]()=<>_;\\/' for c in s) > 3:
                                continue
                            toks = re.findall(r'\b[a-z]{2,14}\b', s.lower())
                            if len(toks) >= 6:
                                doc_ws.extend(toks)
                        if len(doc_ws) >= 150:
                            words.extend(doc_ws)
                            sources_used += 1
                            if len(words) >= total_words + 5000:
                                break
                if len(words) >= total_words + 5000:
                    break
            if len(words) >= total_words + 5000:
                break
        source_desc = f"local system/package prose docs ({sources_used} files)"

    if len(words) < total_words:
        return None, f"insufficient English words ({len(words)} < {total_words}); supply --english-text"
    return words[:total_words], source_desc


def pack_into_template(word_stream, template):
    out = {}
    idx = 0
    for f, lens in template:
        rows = []
        for ln in lens:
            rows.append(word_stream[idx:idx + ln])
            idx += ln
        out[f] = rows
    return out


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


def calc_mi(pairs):
    n = len(pairs)
    if n == 0:
        return 0.0
    c1 = Counter(a for a, _ in pairs)
    c2 = Counter(b for _, b in pairs)
    c12 = Counter(pairs)
    h1 = -sum((v / n) * math.log2(v / n) for v in c1.values())
    h2 = -sum((v / n) * math.log2(v / n) for v in c2.values())
    h12 = -sum((v / n) * math.log2(v / n) for v in c12.values())
    return h1 + h2 - h12


def evaluate_corpus(folio_lines_dict, name, n_shuf_mi=20, n_shuf_df=60):
    all_ws = [w for rows in folio_lines_dict.values() for row in rows for w in row]
    n_tot = len(all_ws)
    wc = Counter(all_ws)
    n_typ = len(wc)

    # 1. Zipf slope (ranks 6-500) & R2
    freqs = np.array(sorted(wc.values(), reverse=True), dtype=float)
    hi = min(len(freqs), 500)
    lo = min(5, hi - 2)
    ranks = np.arange(1, len(freqs) + 1, dtype=float)
    zipf_slope, _ = np.polyfit(np.log10(ranks[lo:hi]), np.log10(freqs[lo:hi]), 1)
    zipf_r2 = float(np.corrcoef(np.log10(ranks[lo:hi]), np.log10(freqs[lo:hi]))[0, 1] ** 2)

    # 2. Heaps beta
    seen = set()
    ns, vs = [], []
    step = max(1, n_tot // 50)
    for i, w in enumerate(all_ws, 1):
        seen.add(w)
        if i % step == 0:
            ns.append(i)
            vs.append(len(seen))
    heaps_beta, _ = np.polyfit(np.log10(ns), np.log10(vs), 1)

    # 3. Intra-word vs Boundary bigram cosine similarity
    intra, bound = Counter(), Counter()
    b_pairs_all, c_pairs_all = [], []
    for rows in folio_lines_dict.values():
        for row in rows:
            for w in row:
                for i in range(len(w) - 1):
                    intra[(w[i], w[i + 1])] += 1
            for i in range(len(row) - 1):
                p = (row[i][-1], row[i + 1][0])
                bound[p] += 1
                b_pairs_all.append(p)
                c_pairs_all.append((get_core(row[i]), get_core(row[i + 1])))
    keys = set(intra.keys()) | set(bound.keys())
    vi = np.array([intra[k] for k in keys], dtype=float)
    vb = np.array([bound[k] for k in keys], dtype=float)
    io_cos = float(np.dot(vi, vb) / (np.linalg.norm(vi) * np.linalg.norm(vb))) if np.linalg.norm(vi) > 0 and np.linalg.norm(vb) > 0 else 0.0

    # 4. Boundary MI excess & Core-Core MI excess vs within-folio shuffle
    real_bmi = calc_mi(b_pairs_all)
    real_cmi = calc_mi(c_pairs_all)
    shuf_bmis, shuf_cmis = [], []
    folio_core_rows = {f: [[(w[-1], w[0], get_core(w)) for w in r] for r in rows] for f, rows in folio_lines_dict.items()}
    for _ in range(n_shuf_mi):
        sp_b, sp_c = [], []
        for crows in folio_core_rows.values():
            flat = [x for r in crows for x in r]
            random.shuffle(flat)
            idx = 0
            for r in crows:
                seg = flat[idx:idx + len(r)]
                idx += len(r)
                for i in range(len(seg) - 1):
                    sp_b.append((seg[i][0], seg[i + 1][1]))
                    sp_c.append((seg[i][2], seg[i + 1][2]))
        shuf_bmis.append(calc_mi(sp_b))
        shuf_cmis.append(calc_mi(sp_c))
    bmi_exc = real_bmi - float(np.mean(shuf_bmis))
    bmi_z = bmi_exc / (float(np.std(shuf_bmis)) + 1e-9)
    cmi_exc = real_cmi - float(np.mean(shuf_cmis))
    cmi_z = cmi_exc / (float(np.std(shuf_cmis)) + 1e-9)

    # 5 & 6. 560-word chunk collocation excess & intra-line rhyme excess (20 evenly spaced chunks)
    all_rows = [r for rows in folio_lines_dict.values() for r in rows if len(r) >= 2]
    chunks, cur, ctot = [], [], 0
    for r in all_rows:
        cur.append(r)
        ctot += len(r)
        if ctot >= 560:
            chunks.append(cur)
            cur, ctot = [], 0
    if len(chunks) > 20:
        idxs = np.linspace(0, len(chunks) - 1, 20, dtype=int)
        chunks = [chunks[i] for i in idxs]

    col_excs, rhy_excs = [], []
    for ch in chunks:
        cws = [w for r in ch for w in r]
        lens = [len(r) for r in ch]
        def ch_stats(ll):
            wp = []
            rhy = 0
            tot_p = 0
            for r in ll:
                for i in range(len(r) - 1):
                    tot_p += 1
                    w1, w2 = r[i], r[i + 1]
                    wp.append((w1, w2))
                    if len(w1) > 2 and len(w2) > 2 and w1[-2:] == w2[-2:]:
                        rhy += 1
            wpc = Counter(wp)
            col = sum(v for v in wpc.values() if v >= 2) / len(wp) * 100
            return col, rhy / tot_p * 100
        rc, rr = ch_stats(ch)
        scs, srs = [], []
        for _ in range(15):
            wc_c = cws[:]
            random.shuffle(wc_c)
            sl, idx = [], 0
            for ln in lens:
                sl.append(wc_c[idx:idx + ln])
                idx += ln
            sc, sr = ch_stats(sl)
            scs.append(sc)
            srs.append(sr)
        col_excs.append(rc - float(np.mean(scs)))
        rhy_excs.append(rr - float(np.mean(srs)))

    # 7. TF==2 single-folio concentration Z-score & TF>=3 exclusive count
    f_keys = list(folio_lines_dict.keys())
    f_lens = [sum(len(r) for r in folio_lines_dict[f]) for f in f_keys]
    def excl_stats(f_ws_map):
        tc, dfc = Counter(), Counter()
        for f, ws in f_ws_map.items():
            for w in ws:
                tc[w] += 1
            for w in set(ws):
                dfc[w] += 1
        e2 = sum(1 for w, c in tc.items() if c == 2 and dfc[w] == 1)
        e3 = sum(1 for w, c in tc.items() if c >= 3 and dfc[w] == 1)
        return e2, e3
    f_ws_real = {f: [w for r in folio_lines_dict[f] for w in r] for f in f_keys}
    re2, re3 = excl_stats(f_ws_real)
    se2 = []
    for _ in range(n_shuf_df):
        wc_all = all_ws[:]
        random.shuffle(wc_all)
        fm, idx = {}, 0
        for f, ln in zip(f_keys, f_lens):
            fm[f] = wc_all[idx:idx + ln]
            idx += ln
        a, _ = excl_stats(fm)
        se2.append(a)
    tf2_z = (re2 - float(np.mean(se2))) / (float(np.std(se2)) + 1e-9)

    return {
        'Model': name, 'Words': n_tot, 'Types': n_typ,
        'Zipf': zipf_slope, 'Zipf_R2': zipf_r2, 'Heaps': heaps_beta,
        'InOut_Cos': io_cos,
        'BoundMI_exc': bmi_exc, 'BoundMI_Z': bmi_z,
        'CoreMI_exc': cmi_exc, 'CoreMI_Z': cmi_z,
        'Colloc_exc': float(np.mean(col_excs)),
        'Rhyme_exc': float(np.mean(rhy_excs)),
        'TF2_real': re2, 'TF2_exp': float(np.mean(se2)), 'TF2_Z': tf2_z, 'TF3_excl': re3
    }


# =====================================================================
# Generative & Verbose-Cipher Models
# =====================================================================

def gen_cardan_grille_strong(template):
    tables = []
    core_w = np.array([1.0 / ((i + 1.0) ** 1.25) for i in range(len(V_CORES_RICH))])
    core_w /= core_w.sum()
    for _ in range(4):
        h_col = list(np.random.choice(V_PREFS, size=120, p=[0.30, 0.18, 0.20, 0.08, 0.10, 0.07, 0.07]))
        c_col = list(np.random.choice(V_CORES_RICH, size=120, p=core_w))
        s_w = np.random.dirichlet(np.ones(len(V_SUFFS)) * 0.6)
        s_col = list(np.random.choice(V_SUFFS, size=120, p=s_w))
        tables.append((h_col, c_col, s_col))
    grilles = [(0, random.randint(0, 119), random.randint(0, 119)) for _ in range(18)]

    out = {}
    for f_i, (f, lens) in enumerate(template):
        h_col, c_col, s_col = tables[(f_i * 4) // len(template)]
        fg = random.sample(grilles, 4)
        rows = []
        for ln in lens:
            r_ws = []
            r_ptr = random.randint(0, 119)
            g = random.choice(fg)
            for w_idx in range(ln):
                r_ptr = (r_ptr + random.randint(1, 7)) % 120
                if random.random() < 0.25:
                    g = random.choice(fg)
                p = h_col[(r_ptr + g[0]) % 120]
                c = c_col[(r_ptr + g[1]) % 120]
                s = s_col[(r_ptr + g[2]) % 120]
                if p == 's' and c.startswith('sh'):
                    p = ''
                if w_idx == ln - 1 and random.random() < 0.14:
                    s = 'am'
                w = p + c + s
                r_ws.append(w if w else 'daiin')
            rows.append(r_ws)
        out[f] = rows
    return out


def gen_self_citation_strong(template):
    seeds = [
        ('qo','k','edy'), ('','ch','edy'), ('','sh','edy'), ('d','a','iin'), ('o','t','edy'),
        ('','ch','ol'), ('','ch','or'), ('o','k','aiin'), ('qo','k','ain'), ('','sh','ol'),
        ('y','k','eey'), ('o','k','ar'), ('o','t','ar'), ('','ch','ey'), ('','sh','ey'),
        ('l','ch','edy'), ('qo','t','ol'), ('o','k','al'), ('d','ar',''), ('s','a','iin'),
        ('','ckh','y'), ('','cth','y'), ('o','t','aiin'), ('qo','k','eedy'), ('','ch','am')
    ]
    core_w = np.array([1.0 / ((i + 1.0) ** 1.15) for i in range(len(V_CORES_RICH))])
    core_w /= core_w.sum()
    history = list(seeds)
    out = {}
    for f, lens in template:
        rows = []
        for ln in lens:
            r_ws = []
            for w_idx in range(ln):
                if random.random() < 0.70:
                    win = history[-120:]
                    if random.random() < 0.45 and len(win) > 25:
                        p, c, s = random.choice(win[-25:])
                    else:
                        p, c, s = random.choice(win)
                else:
                    p, c, s = random.choice(history)
                r = random.random()
                if r < 0.30:
                    pass
                elif r < 0.50:
                    p = random.choice(V_PREFS)
                elif r < 0.75:
                    s = random.choice(V_SUFFS)
                elif r < 0.90:
                    c = str(np.random.choice(V_CORES_RICH, p=core_w))
                else:
                    c = c[:3] + random.choice(['k', 't', 'ch', 'sh', 'e', 'o', 'd', 'l'])
                if p == 's' and c.startswith('sh'):
                    p = ''
                if w_idx == ln - 1 and random.random() < 0.14:
                    s = 'am'
                w = p + c + s
                if not w:
                    w = 'ol'
                history.append((p, c, s))
                r_ws.append(w)
            rows.append(r_ws)
        out[f] = rows
    return out


def gen_switch_slot_strong(template):
    core_w = np.array([1.0 / ((i + 1.0) ** 1.12) for i in range(len(V_CORES_RICH))])
    core_w /= core_w.sum()
    base_suff_alpha = np.array([3.5, 2.2, 2.0, 3.5, 2.5, 2.0, 3.2, 2.2, 2.5, 2.0, 1.8, 1.8, 0.3, 0.2, 0.8, 0.4, 1.0, 0.8, 1.0, 0.4, 0.4, 0.5, 0.5, 0.3, 1.0])
    out = {}
    for f, lens in template:
        page_suff_p = np.random.dirichlet(base_suff_alpha * 0.6)
        rows = []
        for ln in lens:
            r_ws = []
            prev_w, prev_s = '', ''
            for w_idx in range(ln):
                c = str(np.random.choice(V_CORES_RICH, p=core_w))
                if random.random() < 0.12:
                    c = c + random.choice(['o', 'e', 'ch', 'k', 't', 'l'])
                if c[0] in ('k', 't'):
                    p = str(np.random.choice(['qo', 'o', 'y', ''], p=[0.74, 0.16, 0.03, 0.07] if prev_w.endswith('y') else [0.16, 0.60, 0.09, 0.15]))
                elif c.startswith(('ch', 'sh')):
                    p = str(np.random.choice(['', 'd', 'y', 's', 'l'], p=[0.40, 0.25, 0.20, 0.08, 0.07] if w_idx == 0 else [0.84, 0.05, 0.03, 0.03, 0.05]))
                else:
                    p = str(np.random.choice(['', 'd', 'o', 's', 'y', 'l'], p=[0.45, 0.20, 0.15, 0.10, 0.05, 0.05]))
                if p == 's' and c.startswith('sh'):
                    p = ''
                if w_idx == ln - 1 and random.random() < 0.14:
                    s = random.choice(['am', 'om'])
                elif w_idx > 0 and random.random() < 0.05 and prev_s:
                    s = prev_s
                else:
                    s = str(np.random.choice(V_SUFFS, p=page_suff_p))
                w = p + c + s
                r_ws.append(w if w else 'daiin')
                prev_w, prev_s = w, s
            rows.append(r_ws)
        out[f] = rows
    return out


def gen_verbose_deterministic(eng_ws, template):
    alpha = 'abcdefghijklmnopqrstuvwxyz'
    h_map = {ch: ['qo', 'o', 'y', 'd', 's', 'l', ''][i % 7] for i, ch in enumerate(alpha)}
    c_map = {ch: V_CORES_RICH[i % 25] for i, ch in enumerate(alpha)}
    t_map = {ch: V_SUFFS[i % 16] for i, ch in enumerate(alpha)}
    enc = []
    for w in eng_ws:
        if len(w) == 1:
            ew = c_map[w[0]] + 'y'
        elif len(w) == 2:
            ew = h_map[w[0]] + c_map[w[0]] + t_map[w[1]]
        else:
            mid = w[1:-1]
            core_str = c_map[mid[0]] + (c_map[mid[1]] if len(mid) > 3 else '')
            ew = h_map[w[0]] + core_str + t_map[w[-1]]
        enc.append(ew if ew else 'ol')
    return pack_into_template(enc, template)


def gen_verbose_homophonic_strong(eng_ws, template):
    wc_eng = Counter(eng_ws)
    core_w = np.array([1.0 / ((i + 1.0) ** 1.1) for i in range(len(V_CORES_RICH))])
    core_w /= core_w.sum()
    word_pools = {}
    for ew, cnt in wc_eng.items():
        if cnt >= 200:
            n_hom = 6
        elif cnt >= 30:
            n_hom = 3
        elif cnt >= 5:
            n_hom = 2
        else:
            n_hom = 1
        word_pools[ew] = [(str(np.random.choice(V_CORES_RICH, p=core_w)), random.choice(V_SUFFS[:18])) for _ in range(n_hom)]

    out = {}
    idx = 0
    for f, lens in template:
        rows = []
        for ln in lens:
            r_ws = []
            prev_w = ''
            for w_idx in range(ln):
                ew = eng_ws[idx]
                idx += 1
                c, s = random.choice(word_pools[ew])
                if c[0] in ('k', 't'):
                    p = str(np.random.choice(['qo', 'o', 'y', ''], p=[0.74, 0.16, 0.03, 0.07] if prev_w.endswith('y') else [0.16, 0.60, 0.09, 0.15]))
                else:
                    p = random.choice(['', '', 'd', 'o', 'y', 'l'])
                if p == 's' and c.startswith('sh'):
                    p = ''
                if w_idx == ln - 1 and random.random() < 0.14:
                    s = 'am'
                w = p + c + s
                r_ws.append(w if w else 'ol')
                prev_w = w
            rows.append(r_ws)
        out[f] = rows
    return out


def gen_verbose_syllabic(eng_ws, template, total_words):
    chunks = []
    vowels = set('aeiouy')
    for w in eng_ws:
        cur = ''
        for ch in w:
            cur += ch
            if len(cur) >= 2 and (ch in vowels or len(cur) >= 3):
                chunks.append(cur)
                cur = ''
        if cur:
            if chunks and len(cur) == 1:
                chunks[-1] += cur
            else:
                chunks.append(cur)
        if len(chunks) >= total_words + 100:
            break
    chunks = chunks[:total_words]
    alpha = 'abcdefghijklmnopqrstuvwxyz'
    h_map = {ch: ['qo', 'o', 'y', 'd', 's', 'l', ''][i % 7] for i, ch in enumerate(alpha)}
    c_map = {ch: V_CORES_RICH[i % 15] for i, ch in enumerate(alpha)}
    t_map = {ch: V_SUFFS[i % 14] for i, ch in enumerate(alpha)}
    enc = []
    for ch in chunks:
        if len(ch) == 1:
            ew = c_map[ch[0]] + 'y'
        elif len(ch) == 2:
            ew = h_map[ch[0]] + c_map[ch[0]] + t_map[ch[1]]
        else:
            ew = h_map[ch[0]] + c_map[ch[1]] + t_map[ch[-1]]
        enc.append(ew if ew else 'ol')
    return pack_into_template(enc, template)


def gen_hybrid_selfcit_switch(template):
    seeds = [
        ('qo','k','edy'), ('','ch','edy'), ('','sh','edy'), ('d','a','iin'), ('o','t','edy'),
        ('','ch','ol'), ('','ch','or'), ('o','k','aiin'), ('qo','k','ain'), ('','sh','ol'),
        ('y','k','eey'), ('o','k','ar'), ('o','t','ar'), ('','ch','ey'), ('','sh','ey'),
        ('l','ch','edy'), ('qo','t','ol'), ('o','k','al'), ('d','ar',''), ('s','a','iin'),
        ('','ckh','y'), ('','cth','y'), ('o','t','aiin'), ('qo','k','eedy'), ('','ch','am')
    ]
    core_w = np.array([1.0 / ((i + 1.0) ** 1.15) for i in range(len(V_CORES_RICH))])
    core_w /= core_w.sum()
    base_suff_alpha = np.array([3.5, 2.2, 2.0, 3.5, 2.5, 2.0, 3.2, 2.2, 2.5, 2.0, 1.8, 1.8, 0.3, 0.2, 0.8, 0.4, 1.0, 0.8, 1.0, 0.4, 0.4, 0.5, 0.5, 0.3, 1.0])
    history = list(seeds)
    out = {}
    for f, lens in template:
        page_suff_p = np.random.dirichlet(base_suff_alpha * 0.7)
        page_history = []
        rows = []
        for ln in lens:
            r_ws = []
            prev_w = ''
            for w_idx in range(ln):
                src_r = random.random()
                if page_history and src_r < 0.45:
                    p, c, s = random.choice(page_history[-15:]) if (random.random() < 0.40 and len(page_history) > 15) else random.choice(page_history)
                elif src_r < 0.85:
                    p, c, s = random.choice(history[-400:]) if random.random() < 0.6 else random.choice(history)
                else:
                    p, c, s = '', str(np.random.choice(V_CORES_RICH, p=core_w)), str(np.random.choice(V_SUFFS, p=page_suff_p))
                mr = random.random()
                if mr < 0.25:
                    pass
                elif mr < 0.55:
                    s = str(np.random.choice(V_SUFFS, p=page_suff_p))
                elif mr < 0.78:
                    c = str(np.random.choice(V_CORES_RICH, p=core_w))
                else:
                    c = (c + random.choice(['o', 'e', 'ch', 'k', 't', 'l', 'd'])) if len(c) < 5 else (c[:3] + random.choice(['k', 't', 'ch', 'sh']))
                if c[0] in ('k', 't'):
                    p = str(np.random.choice(['qo', 'o', 'y', ''], p=[0.74, 0.16, 0.03, 0.07] if prev_w.endswith('y') else [0.16, 0.60, 0.09, 0.15]))
                elif c.startswith(('ch', 'sh')):
                    p = str(np.random.choice(['', 'd', 'y', 's', 'l'], p=[0.40, 0.25, 0.20, 0.08, 0.07] if w_idx == 0 else [0.84, 0.05, 0.03, 0.03, 0.05]))
                elif mr >= 0.25:
                    p = str(np.random.choice(['', 'd', 'o', 's', 'y', 'l'], p=[0.45, 0.20, 0.15, 0.10, 0.05, 0.05]))
                if p == 's' and c.startswith('sh'):
                    p = ''
                if w_idx == ln - 1 and random.random() < 0.14:
                    s = random.choice(['am', 'om'])
                w = p + c + s
                if not w:
                    w = 'daiin'
                history.append((p, c, s))
                page_history.append((p, c, s))
                r_ws.append(w)
                prev_w = w
            rows.append(r_ws)
        out[f] = rows
    return out


def main():
    parser = argparse.ArgumentParser(description="Voynich Route B Generative & Verbose-Cipher Benchmark")
    parser.add_argument('voynich_path', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--english-text', default=None, help='Optional plain-text English corpus (>= 31,893 words)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    t0 = time.time()
    print("================================================================================")
    print("VOYNICH ROUTE B: GENERATIVE & VERBOSE-CIPHER SIMULATION LOG")
    print("================================================================================")
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, pandas={pd.__version__}, scipy={scipy.__version__}")
    print(f"Random Seed : {args.seed}")

    v_corp, template, total_words = load_voynich(args.voynich_path)
    print(f"Voynich Base: {len(template)} folios, {total_words} words (exact v4 canonical strict alpha)")

    eng_ws, eng_desc = load_english_prose(total_words, args.english_text)
    print(f"English Base: {eng_desc}")
    print("--------------------------------------------------------------------------------")

    models = [
        ("0.  Real Voynich (v4)", v_corp),
    ]
    if eng_ws is not None:
        models.append(("0b. English Prose (raw)", pack_into_template(eng_ws, template)))

    models.extend([
        ("1+. Cardan Grille (multi-tbl)", gen_cardan_grille_strong(template)),
        ("2+. Self-Citation (Timm)", gen_self_citation_strong(template)),
        ("3+. Switch-Slot Chant", gen_switch_slot_strong(template)),
    ])
    if eng_ws is not None:
        models.extend([
            ("4A. Verbose Cipher (det 1:1)", gen_verbose_deterministic(eng_ws, template)),
            ("4B+. Verbose Cipher (hom+SW)", gen_verbose_homophonic_strong(eng_ws, template)),
            ("4C. Verbose Cipher (syllab)", gen_verbose_syllabic(eng_ws, template, total_words)),
        ])
    models.append(("5.  Hybrid (SelfCit+SW)", gen_hybrid_selfcit_switch(template)))

    rows_out = [evaluate_corpus(corp, name) for name, corp in models]
    df = pd.DataFrame(rows_out)

    print(f"\nCompleted {len(models)} models in {time.time() - t0:.1f}s\n")
    hdr = f"{'Model':<29} | {'Types':>5} | {'Zipf (R2)':>13} | {'Heaps':>5} | {'InOut':>5} | {'BoundMI exc (Z)':>16} | {'CoreMI exc (Z)':>15} | {'Colloc':>7} | {'Rhyme':>7} | {'TF2_Z':>7} | {'TF3':>3}"
    print(hdr)
    print("-" * len(hdr))
    for _, r in df.iterrows():
        print(
            f"{r['Model']:<29} | {int(r['Types']):5d} | {r['Zipf']:+6.3f}({r['Zipf_R2']:.3f}) | "
            f"{r['Heaps']:5.3f} | {r['InOut_Cos']:5.3f} | "
            f"{r['BoundMI_exc']:+6.3f}({r['BoundMI_Z']:+6.1f}s) | "
            f"{r['CoreMI_exc']:+6.3f}({r['CoreMI_Z']:+5.1f}s) | "
            f"{r['Colloc_exc']:+6.2f}p | {r['Rhyme_exc']:+6.2f}p | "
            f"{r['TF2_Z']:+6.1f}s | {int(r['TF3_excl']):3d}"
        )
    print("================================================================================")


if __name__ == '__main__':
    main()