#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Phase v6.1 Analysis:
Orthographic Variants (X aiin Space-Splits & Same-Folio Lev<=1 Hapax Pairs)
and Normalization Rule Audit for v6.2.

Strictly read-only on ZL3b-n.txt.
Uses voynich_parser_v6.py (v6.0r: subtype, is_clean_object_label, words_lenient).
Primary negative control: Leak-free 5-fold OOF C8-H (scribe-conditioned) generator.
Single reproducible script (SEED = 42).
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
from sklearn.model_selection import KFold, StratifiedKFold

from voynich_parser_v6 import (
    ILLUS_NAMES,
    parse_zl3b_complete,
    verify_backward_compatibility,
)
from analyze_v6_0_hand_vs_section import (
    C8_FIXED_HP,
    build_and_gen_c8_conditioned,
    group_lines_by_folio,
)
from benchmark_route_b_v2 import decompose_pcs


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def jsd_bits_from_counters(ca: Counter, cb: Counter) -> float:
    na = sum(ca.values())
    nb = sum(cb.values())
    if na == 0 or nb == 0:
        return 0.0
    keys = set(ca.keys()) | set(cb.keys())
    jsd = 0.0
    for k in keys:
        pa = ca[k] / na
        pb = cb[k] / nb
        m = 0.5 * (pa + pb)
        if pa > 0:
            jsd += 0.5 * pa * math.log2(pa / m)
        if pb > 0:
            jsd += 0.5 * pb * math.log2(pb / m)
    return jsd


def cosine_sim_counters(ca: Counter, cb: Counter) -> float:
    if not ca or not cb:
        return 0.0
    common = set(ca.keys()) & set(cb.keys())
    num = sum(ca[k] * cb[k] for k in common)
    da = math.sqrt(sum(v * v for v in ca.values()))
    db = math.sqrt(sum(v * v for v in cb.values()))
    if da == 0 or db == 0:
        return 0.0
    return num / (da * db)


def benjamini_hochberg(pvals):
    """Return BH-FDR adjusted q-values in original order."""
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    qvals = np.empty(n, dtype=float)
    prev = 1.0
    for rank_rev in range(n - 1, -1, -1):
        idx = order[rank_rev]
        rank = rank_rev + 1
        q = min(prev, pvals[idx] * n / rank)
        qvals[idx] = q
        prev = q
    return qvals.tolist()


def lev1_edit_detail(a: str, b: str):
    """
    If Levenshtein distance(a, b) == 1, return dict describing the exact edit
    (canonicalized so substitution pair is sorted and indel is shorter -> longer).
    Otherwise return None.
    """
    if a == b:
        return None
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return None

    if la == lb:
        diff_pos = -1
        for i in range(la):
            if a[i] != b[i]:
                if diff_pos != -1:
                    return None
                diff_pos = i
        c1, c2 = a[diff_pos], b[diff_pos]
        pair = tuple(sorted((c1, c2)))
        if diff_pos == 0:
            pos_cat = 'initial'
        elif diff_pos == la - 1:
            pos_cat = 'final'
        else:
            pos_cat = 'interior'

        # Check EVA digraph substitution (e.g. ch <-> sh)
        digraph_tag = None
        if pair == ('c', 's') and diff_pos + 1 < la and a[diff_pos + 1] == 'h':
            digraph_tag = 'ch<->sh'
        elif pair == ('k', 't'):
            digraph_tag = 'k<->t'
        elif pair == ('o', 'a') or pair == ('a', 'o'):
            digraph_tag = 'a<->o'
        elif pair == ('d', 'l'):
            digraph_tag = 'd<->l'
        elif pair == ('e', 'o'):
            digraph_tag = 'e<->o'
        elif pair == ('l', 'r'):
            digraph_tag = 'l<->r'
        elif pair == ('n', 'r'):
            digraph_tag = 'n<->r'
        elif pair == ('p', 'f') or pair == ('f', 'p'):
            digraph_tag = 'f<->p'

        return {
            'op': 'SUB',
            'pos_cat': pos_cat,
            'pos_idx': diff_pos,
            'key': f"SUB:{pair[0]}<->{pair[1]}",
            'pos_key': f"SUB:{pair[0]}<->{pair[1]}@{pos_cat}",
            'digraph_tag': digraph_tag,
            'is_geminate': False,
        }

    # INDEL: orient shorter -> longer
    if la > lb:
        sh, lg = b, a
        lsh, llg = lb, la
    else:
        sh, lg = a, b
        lsh, llg = la, lb

    i = j = 0
    ins_pos = -1
    while i < lsh and j < llg:
        if sh[i] == lg[j]:
            i += 1
            j += 1
        else:
            if ins_pos != -1:
                return None
            ins_pos = j
            j += 1
    if ins_pos == -1:
        ins_pos = llg - 1

    ch = lg[ins_pos]
    if ins_pos == 0:
        pos_cat = 'initial'
    elif ins_pos == llg - 1:
        pos_cat = 'final'
    else:
        pos_cat = 'interior'

    # Gemination check: inserted char equals adjacent char in longer string
    is_gem = (ins_pos > 0 and lg[ins_pos - 1] == ch) or (
        ins_pos + 1 < llg and lg[ins_pos + 1] == ch
    )
    if is_gem:
        key = f"GEM:{ch}<->{ch}{ch}"
        pos_key = f"GEM:{ch}<->{ch}{ch}@{pos_cat}"
    else:
        key = f"INDEL:+/-{ch}"
        pos_key = f"INDEL:+/-{ch}@{pos_cat}"

    return {
        'op': 'GEM' if is_gem else 'INDEL',
        'pos_cat': pos_cat,
        'pos_idx': ins_pos,
        'key': key,
        'pos_key': pos_key,
        'digraph_tag': key if is_gem else None,
        'is_geminate': is_gem,
    }


def classify_slot_diff(w1: str, w2: str) -> str:
    p1, c1, s1 = decompose_pcs(w1)
    p2, c2, s2 = decompose_pcs(w2)
    dp = (p1 != p2)
    dc = (c1 != c2)
    ds = (s1 != s2)
    n = dp + dc + ds
    if n == 1:
        if dp:
            return 'Prefix_only'
        if dc:
            return 'Core_only'
        return 'Suffix_only'
    if n == 0:
        return 'Same_PCS'
    return 'Multi_slot'


# =============================================================================
# LEAK-FREE 5-FOLD OOF C8-H GENERATOR
# =============================================================================
def generate_c8h_oof_corpus(body_lines, seed: int = 42, n_splits: int = 5):
    """
    Generate a full 204-folio leak-free out-of-fold synthetic corpus using C8-H.
    Inside each fold, C8-H is fit strictly on 4/5 train folios and generates
    the held-out 1/5 test folios with zero contact to test words.
    """
    r_map = group_lines_by_folio(body_lines)
    fols = sorted(r_map.keys())
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    syn_oof = []
    for sp_idx, (tr_idx, te_idx) in enumerate(kf.split(fols)):
        tr_set = {fols[i] for i in tr_idx}
        te_set = {fols[i] for i in te_idx}
        tr_lines = [ln for ln in body_lines if ln['folio'] in tr_set]
        te_lines = [ln for ln in body_lines if ln['folio'] in te_set]
        syn_te, _ = build_and_gen_c8_conditioned(
            tr_lines, te_lines, cond_mode='H', seed=seed + 500 + sp_idx * 17
        )
        syn_oof.extend(syn_te)

    order_map = {f: i for i, f in enumerate(dict.fromkeys(ln['folio'] for ln in body_lines))}
    syn_oof.sort(key=lambda ln: order_map[ln['folio']])
    return syn_oof


# =============================================================================
# PART 1: X aiin SPACE-SPLIT DIAGNOSTIC
# =============================================================================
def extract_raw_soft_space_stats(body_lines, prefixes):
    """
    Inspect raw IVTFF strings to distinguish explicit hard spaces (`.`)
    from uncertain/narrow soft spaces (`,`) and `<->` figure breaks
    between `X` and `aiin`.
    """
    counts = {px: Counter() for px in prefixes}
    for ln in body_lines:
        raw = ln['raw']
        # Remove inline comments <!...> and uncertainty tags, keep <->, '.', ','
        t = re.sub(r'<!.*?>', '', raw)
        t = t.replace('<->', ' <FIG> ')
        t = re.sub(r'<[^>]+>', ' ', t)
        t = t.replace('{', '').replace('}', '')
        # Scan for prefix followed by delimiter and aiin
        for px in prefixes:
            # Explicit dot space: boundary + px + '.' + aiin + boundary
            n_dot = len(re.findall(rf'(?<![a-z]){px}\.aiin(?![a-z])', t))
            # Soft comma space: boundary + px + ',' + aiin + boundary
            n_comma = len(re.findall(rf'(?<![a-z]){px},aiin(?![a-z])', t))
            # Figure break between px and aiin
            n_fig = len(re.findall(rf'(?<![a-z]){px}[\.\s]*<FIG>[\.\s]*aiin(?![a-z])', t))
            # Unbroken joined: boundary + px + aiin + boundary
            n_join = len(re.findall(rf'(?<![a-z]){px}aiin(?![a-z])', t))
            counts[px]['dot'] += n_dot
            counts[px]['comma'] += n_comma
            counts[px]['fig'] += n_fig
            counts[px]['join'] += n_join
    return counts


def extract_x_aiin_instances(lines, prefixes, word_key='words'):
    """
    Extract every occurrence of `X aiin` (split) and `Xaiin` (joined)
    with full positional, figure-break, scribe, section, and neighbor context.
    """
    records = {px: [] for px in prefixes}
    px_set = set(prefixes)
    joined_map = {px + 'aiin': px for px in prefixes}

    for ln in lines:
        ws = ln[word_key]
        L = len(ws)
        raw = ln.get('raw', '')
        has_fig = ('<->' in raw)
        # Approximate token positions adjacent to <->
        fig_adj_positions = set()
        if has_fig:
            parts = raw.split('<->')
            cum = 0
            for p_idx, part in enumerate(parts[:-1]):
                # count cleaned alpha words in part
                t = re.sub(r'<!.*?>', '', part)
                t = re.sub(r'<[^>]+>', ' ', t).replace(',', '').replace('{', '').replace('}', '')
                n_w = sum(1 for w in re.split(r'[\.\s]+', t) if w and re.match(r'^[a-z]+$', w))
                cum += n_w
                if cum - 1 >= 0:
                    fig_adj_positions.add(cum - 1)
                if cum < L:
                    fig_adj_positions.add(cum)

        i = 0
        while i < L:
            w = ws[i]
            # Check split `X aiin`
            if i + 1 < L and w in px_set and ws[i + 1] == 'aiin':
                px = w
                prev_w = ws[i - 1] if i > 0 else '<BOS>'
                next_w = ws[i + 2] if i + 2 < L else '<EOS>'
                if i == 0:
                    pos_cat = 'line_initial'
                elif i + 1 == L - 1:
                    pos_cat = 'line_final'
                else:
                    pos_cat = 'interior'
                rel_pos = i / max(1, L - 2) if L > 2 else 0.5
                records[px].append({
                    'is_split': 1,
                    'folio': ln['folio'],
                    'hand': ln['hand'] or '?',
                    'illus': ln['illus'] or '?',
                    'lang': ln['lang'] or '?',
                    'pos_cat': pos_cat,
                    'rel_pos': rel_pos,
                    'fig_adj': (i in fig_adj_positions) or ((i + 1) in fig_adj_positions),
                    'prev_w': prev_w,
                    'next_w': next_w,
                    'line_len': L,
                })
                i += 2
                continue
            # Check joined `Xaiin`
            if w in joined_map:
                px = joined_map[w]
                prev_w = ws[i - 1] if i > 0 else '<BOS>'
                next_w = ws[i + 1] if i + 1 < L else '<EOS>'
                if i == 0:
                    pos_cat = 'line_initial'
                elif i == L - 1:
                    pos_cat = 'line_final'
                else:
                    pos_cat = 'interior'
                rel_pos = i / max(1, L - 1) if L > 1 else 0.5
                records[px].append({
                    'is_split': 0,
                    'folio': ln['folio'],
                    'hand': ln['hand'] or '?',
                    'illus': ln['illus'] or '?',
                    'lang': ln['lang'] or '?',
                    'pos_cat': pos_cat,
                    'rel_pos': rel_pos,
                    'fig_adj': (i in fig_adj_positions),
                    'prev_w': prev_w,
                    'next_w': next_w,
                    'line_len': L,
                })
            i += 1
    return records


def eval_split_context_classifier(recs, seed=42):
    """
    Test whether `X aiin` vs `Xaiin` is predictable purely from surrounding context
    (prev_w, next_w, line_pos_cat, fig_adj) — WITHOUT using scribe/folio metadata!
    Reports Balanced Accuracy + ROC AUC (5-fold Stratified CV).
    """
    y = np.array([r['is_split'] for r in recs], dtype=int)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos < 10 or n_neg < 10:
        return None

    docs = [
        f"PREV_{r['prev_w']} NEXT_{r['next_w']} POS_{r['pos_cat']} FIG_{int(r['fig_adj'])}"
        for r in recs
    ]
    n_splits = min(5, n_pos, n_neg)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    probs = np.zeros(len(y))
    preds = np.zeros(len(y), dtype=int)

    for tr, te in skf.split(docs, y):
        vec = CountVectorizer(lowercase=False, token_pattern=r'\S+', min_df=2)
        Xtr = vec.fit_transform([docs[i] for i in tr])
        Xte = vec.transform([docs[i] for i in te])
        if Xtr.shape[1] == 0:
            probs[te] = 0.5
            preds[te] = 0
            continue
        clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=500, random_state=seed)
        clf.fit(Xtr, y[tr])
        probs[te] = clf.predict_proba(Xte)[:, 1]
        preds[te] = clf.predict(Xte)

    bal_acc = 100.0 * balanced_accuracy_score(y, preds)
    auc = roc_auc_score(y, probs)
    return bal_acc, auc


def run_part1_space_splits(body_lines, all_loci, c8h_oof_list, seed=42):
    print("\n" + "=" * 96)
    print("PART 1: 'X aiin' SPACE-SPLIT DIAGNOSTIC (SCRIBE $H vs ILLUS $I vs SOFT-SPACE vs CONTEXT)")
    print("=" * 96)

    prefixes = ['ar', 'or', 's', 'r', 'ol', 'al', 'd', 'o', 'l', 'y', 'ch', 'sh']
    recs = extract_x_aiin_instances(body_lines, prefixes, word_key='words')
    recs_len = extract_x_aiin_instances(body_lines, prefixes, word_key='words_lenient')
    raw_soft = extract_raw_soft_space_stats(body_lines, prefixes)

    # Unigram & bigram stats for standalone X independence
    uni = Counter(w for ln in body_lines for w in ln['words'])
    bi = Counter((a, b) for ln in body_lines for a, b in zip(ln['words'], ln['words'][1:]))
    total_tok = sum(uni.values())
    p_aiin = uni['aiin'] / total_tok

    # Also compute C8-H split rates across OOF reps
    c8h_splits = defaultdict(list)
    for syn_lines in c8h_oof_list:
        s_uni = Counter(w for ln in syn_lines for w in ln['words'])
        s_bi = Counter((a, b) for ln in syn_lines for a, b in zip(ln['words'], ln['words'][1:]))
        for px in prefixes:
            sp = s_bi[(px, 'aiin')]
            jn = s_uni[px + 'aiin']
            c8h_splits[px].append(100.0 * sp / (sp + jn) if (sp + jn) > 0 else 0.0)

    print("\n[1.1] OVERVIEW: 'X aiin' vs 'Xaiin' (P_body Canonical vs Lenient vs C8-H OOF vs IVTFF Soft-Space `,`)")
    print(f"  {'X':<4} | {'X aiin':>6} | {'Xaiin':>6} | {'Split%':>6} | {'Lenient%':>8} | {'C8-H%':>11} | "
          f"{'raw .':>5} {'raw ,':>5} {'<->':>3} | {'Tot(X)':>6} {'P(aiin|X)':>9} {'Lift':>5}")
    print("  " + "-" * 96)
    focus_prefixes = []
    for px in prefixes:
        rs = recs[px]
        sp = sum(r['is_split'] for r in rs)
        jn = len(rs) - sp
        if sp + jn < 5:
            continue
        sp_pct = 100.0 * sp / (sp + jn)
        rs_l = recs_len[px]
        sp_l = sum(r['is_split'] for r in rs_l)
        sp_l_pct = 100.0 * sp_l / max(1, len(rs_l))
        c8_mu = float(np.mean(c8h_splits[px]))
        c8_sd = float(np.std(c8h_splits[px]))
        tot_x = uni[px]
        p_aiin_given_x = bi[(px, 'aiin')] / max(1, tot_x)
        lift = p_aiin_given_x / p_aiin if p_aiin > 0 else 0.0
        sc = raw_soft[px]
        print(f"  {px:<4} | {sp:6d} | {jn:6d} | {sp_pct:5.1f}% | {sp_l_pct:7.1f}% | {c8_mu:4.1f}+/-{c8_sd:3.1f}% | "
              f"{sc['dot']:5d} {sc['comma']:5d} {sc['fig']:3d} | {tot_x:6d} {100*p_aiin_given_x:8.1f}% {lift:5.1f}x")
        if sp >= 10 and jn >= 5:
            focus_prefixes.append(px)

    # [1.2] Scribe ($H) breakdown & Chi-square test
    print("\n[1.2] SPLIT RATE BY SCRIBE ($H=1,2,3,4,5) FOR MAJOR PREFIXES (Split / Total = %)")
    hands = ['1', '2', '3', '4', '5']
    hdr = f"  {'X':<4} | " + " | ".join(f"H={h:11s}" for h in hands) + " | Chi2 p-val"
    print(hdr)
    print("  " + "-" * len(hdr))
    for px in ['ar', 'or', 's', 'r', 'ol', 'al', 'd', 'o']:
        rs = recs[px]
        if not rs:
            continue
        cells = []
        table = []
        for h in hands:
            sub = [r for r in rs if r['hand'] == h]
            sp = sum(r['is_split'] for r in sub)
            tot = len(sub)
            if tot > 0:
                cells.append(f"{sp:2d}/{tot:<3d}({100*sp/tot:4.0f}%)")
                table.append([sp, tot - sp])
            else:
                cells.append(f"{'--':>13s}")
        # Chi-square on hands with tot >= 5
        tbl_valid = [row for row in table if sum(row) >= 5]
        if len(tbl_valid) >= 2 and sum(r[0] for r in tbl_valid) > 0 and sum(r[1] for r in tbl_valid) > 0:
            _, pval, _, _ = stats.chi2_contingency(tbl_valid)
            pstr = f"{pval:.4g}"
        else:
            pstr = "n/a"
        print(f"  {px:<4} | " + " | ".join(f"{c:>13s}" for c in cells) + f" | {pstr}")

    # [1.3] Controlled $H vs $I contrasts for X aiin
    print("\n[1.3] CONTROLLED SCRIBE-FIXED ($I shift) vs SECTION-FIXED ($H shift) FOR POOLED {ar,or,s,r} aiin")
    pooled_key = ['ar', 'or', 's', 'r']
    pooled = [r for px in pooled_key for r in recs[px]]

    def split_summary(filt_fn):
        sub = [r for r in pooled if filt_fn(r)]
        sp = sum(r['is_split'] for r in sub)
        return sp, len(sub) - sp, len(sub)

    contrasts = [
        ("PURE $I #1 (H=2,L=B): Herbal vs Balneo",
         lambda r: r['hand'] == '2' and r['illus'] == 'H' and r['lang'] == 'B',
         lambda r: r['hand'] == '2' and r['illus'] == 'B' and r['lang'] == 'B'),
        ("PURE $I #2 (H=1,L=A): Herbal vs Pharma",
         lambda r: r['hand'] == '1' and r['illus'] == 'H' and r['lang'] == 'A',
         lambda r: r['hand'] == '1' and r['illus'] == 'P' and r['lang'] == 'A'),
        ("PURE $I #3 (H=3,L=B): Stars vs Herbal",
         lambda r: r['hand'] == '3' and r['illus'] == 'S' and r['lang'] == 'B',
         lambda r: r['hand'] == '3' and r['illus'] == 'H' and r['lang'] == 'B'),
        ("PURE $H #1 (I=H,L=B): Hand 2 vs Hand 3",
         lambda r: r['hand'] == '2' and r['illus'] == 'H' and r['lang'] == 'B',
         lambda r: r['hand'] == '3' and r['illus'] == 'H' and r['lang'] == 'B'),
        ("CROSS-$L $H (I=H): Hand 1(A) vs Hand 2(B)",
         lambda r: r['hand'] == '1' and r['illus'] == 'H' and r['lang'] == 'A',
         lambda r: r['hand'] == '2' and r['illus'] == 'H' and r['lang'] == 'B'),
        ("ALL Lang A vs Lang B",
         lambda r: r['lang'] == 'A',
         lambda r: r['lang'] == 'B'),
    ]
    for label, fa, fb in contrasts:
        sa, ja, ta = split_summary(fa)
        sb, jb, tb = split_summary(fb)
        pa = 100.0 * sa / max(1, ta)
        pb = 100.0 * sb / max(1, tb)
        _, p_fish = stats.fisher_exact([[sa, ja], [sb, jb]]) if (ta > 0 and tb > 0) else (1.0, 1.0)
        print(f"  {label:42s} | A: {sa:3d}/{ta:<3d} ({pa:5.1f}%) vs B: {sb:3d}/{tb:<3d} ({pb:5.1f}%) | Fisher p={p_fish:.4g}")

    # [1.4] Positional, Figure-break, and Context Predictability (Grammar vs Orthographic Variant Test)
    print("\n[1.4] POSITION, '<->' BREAK, AND CONTEXT TEST: 'X aiin' (Split) vs 'Xaiin' (Joined)")
    print(f"  {'X':<4} | {'Split Init/Int/Fin%':>21} | {'Join  Init/Int/Fin%':>21} | {'Pos p':>7} | "
          f"{'FigAdj Sp/Jn%':>13} | {'PrevJSD':>7} {'NextJSD':>7} | {'Ctx BalAcc / AUC':>17}")
    print("  " + "-" * 116)
    ctx_results = {}
    for px in ['ar', 'or', 's', 'r', 'ol', 'al', 'd', 'o']:
        rs = recs[px]
        sps = [r for r in rs if r['is_split'] == 1]
        jns = [r for r in rs if r['is_split'] == 0]
        if len(sps) < 5 or len(jns) < 5:
            continue

        def pos_vec(arr):
            c = Counter(r['pos_cat'] for r in arr)
            n = len(arr)
            return [c['line_initial'], c['interior'], c['line_final']], (
                100 * c['line_initial'] / n,
                100 * c['interior'] / n,
                100 * c['line_final'] / n,
            )

        pv_sp, pct_sp = pos_vec(sps)
        pv_jn, pct_jn = pos_vec(jns)
        # Drop zero columns for chi2
        mat = np.array([pv_sp, pv_jn])
        mat_nz = mat[:, mat.sum(axis=0) > 0]
        p_pos = stats.chi2_contingency(mat_nz)[1] if mat_nz.shape[1] >= 2 else 1.0

        fig_sp = 100.0 * sum(r['fig_adj'] for r in sps) / len(sps)
        fig_jn = 100.0 * sum(r['fig_adj'] for r in jns) / len(jns)

        prev_jsd = jsd_bits_from_counters(Counter(r['prev_w'] for r in sps), Counter(r['prev_w'] for r in jns))
        next_jsd = jsd_bits_from_counters(Counter(r['next_w'] for r in sps), Counter(r['next_w'] for r in jns))

        clf_out = eval_split_context_classifier(rs, seed=seed)
        if clf_out is not None:
            bacc, auc = clf_out
            clf_str = f"{bacc:5.1f}% / {auc:.4f}"
            ctx_results[px] = (bacc, auc)
        else:
            clf_str = "n/a (<10)"

        print(f"  {px:<4} | {pct_sp[0]:5.1f}/{pct_sp[1]:5.1f}/{pct_sp[2]:5.1f}%  | "
              f"{pct_jn[0]:5.1f}/{pct_jn[1]:5.1f}/{pct_jn[2]:5.1f}%  | {p_pos:7.4g} | "
              f"{fig_sp:5.1f}%/{fig_jn:5.1f}% | {prev_jsd:7.3f} {next_jsd:7.3f} | {clf_str:>17s}")

    # Also check pooled {ar, or, s, r} context predictability
    clf_pool = eval_split_context_classifier(pooled, seed=seed)
    if clf_pool is not None:
        print(f"  POOLED {{ar,or,s,r}} context-only 5-fold CV: BalAcc = {clf_pool[0]:.1f}%, AUC = {clf_pool[1]:.4f}")

    # [1.5] Check X aiin in non-body (Labels & Circular)
    lbl_loci = [ln for ln in all_loci if ln['is_clean_object_label']]
    circ_loci = [ln for ln in all_loci if ln['subtype'] == 'Cc_circular_prose']
    lbl_recs = extract_x_aiin_instances(lbl_loci, ['ar', 'or', 's', 'r', 'd', 'o'])
    circ_recs = extract_x_aiin_instances(circ_loci, ['ar', 'or', 's', 'r', 'd', 'o'])
    lbl_sp = sum(r['is_split'] for px in lbl_recs for r in lbl_recs[px])
    lbl_jn = sum(1 - r['is_split'] for px in lbl_recs for r in lbl_recs[px])
    circ_sp = sum(r['is_split'] for px in circ_recs for r in circ_recs[px])
    circ_jn = sum(1 - r['is_split'] for px in circ_recs for r in circ_recs[px])
    print(f"\n[1.5] NON-BODY CHECK: Clean Labels (1,034 tok) X aiin split={lbl_sp}, joined={lbl_jn} | "
          f"Circular prose (2,047 tok) split={circ_sp}, joined={circ_jn}")

    return recs, raw_soft, ctx_results


# =============================================================================
# PART 2: SAME-FOLIO LEV <= 1 HAPAX PAIRS vs C8-H OOF NULL
# =============================================================================
def extract_same_folio_lev1_hapax(lines, word_key='words', shuffled_folio_seed=None):
    """
    For every corpus-wide hapax (TF==1), find all TF>=2 words on the SAME folio
    with Levenshtein distance == 1.
    If shuffled_folio_seed is given, shuffle folio assignments of TF>=2 vocab sets
    STRICTLY WITHIN THE SAME SCRIBE ($H) to test within-folio local enrichment.
    """
    by_fol = defaultdict(list)
    fol_hand = {}
    for ln in lines:
        f = ln['folio']
        by_fol[f].extend(ln[word_key])
        fol_hand[f] = ln['hand'] or '?'

    all_toks = [w for toks in by_fol.values() for w in toks]
    tf = Counter(all_toks)
    hapax_set = {w for w, c in tf.items() if c == 1}

    fol_multi = {}
    hapax_fol = {}
    for f, toks in by_fol.items():
        fol_multi[f] = {w for w in toks if tf[w] >= 2}
        for w in toks:
            if w in hapax_set:
                hapax_fol[w] = f

    # Optional within-scribe cross-folio shuffle control
    target_multi = fol_multi
    if shuffled_folio_seed is not None:
        rng = np.random.default_rng(shuffled_folio_seed)
        by_h = defaultdict(list)
        for f in sorted(by_fol.keys()):
            by_h[fol_hand[f]].append(f)
        target_multi = {}
        for h, flist in by_h.items():
            if len(flist) == 1:
                target_multi[flist[0]] = fol_multi[flist[0]]
                continue
            # Derangement (no folio mapped to itself)
            perm = list(flist)
            for _ in range(50):
                rng.shuffle(perm)
                if all(a != b for a, b in zip(flist, perm)):
                    break
            for orig_f, mapped_f in zip(flist, perm):
                target_multi[orig_f] = fol_multi[mapped_f]

    # Index multi words per folio by length for speed
    multi_by_len = {}
    for f, mset in target_multi.items():
        d = defaultdict(list)
        for mw in mset:
            d[len(mw)].append(mw)
        multi_by_len[f] = d

    n_hap = len(hapax_set)
    n_hap_with_lev1 = 0
    pairs = []
    op_counts = Counter()
    pos_counts = Counter()
    slot_counts = Counter()
    key_counts = Counter()
    pos_key_counts = Counter()
    digraph_counts = Counter()
    by_hand_key = defaultdict(Counter)
    by_hand_hap = Counter()
    by_hand_lev1_hap = Counter()

    for hw in sorted(hapax_set):
        f = hapax_fol[hw]
        h = fol_hand[f]
        by_hand_hap[h] += 1
        lw = len(hw)
        ml = multi_by_len[f]
        found_any = False
        for cl in (lw - 1, lw, lw + 1):
            for mw in ml.get(cl, ()):
                ed = lev1_edit_detail(hw, mw)
                if ed is not None:
                    found_any = True
                    slot_diff = classify_slot_diff(hw, mw)
                    pairs.append((hw, mw, f, h, ed, slot_diff))
                    op_counts[ed['op']] += 1
                    pos_counts[ed['pos_cat']] += 1
                    slot_counts[slot_diff] += 1
                    key_counts[ed['key']] += 1
                    pos_key_counts[ed['pos_key']] += 1
                    if ed['digraph_tag']:
                        digraph_counts[ed['digraph_tag']] += 1
                    by_hand_key[h][ed['key']] += 1
        if found_any:
            n_hap_with_lev1 += 1
            by_hand_lev1_hap[h] += 1

    return {
        'n_types': len(tf),
        'n_hap': n_hap,
        'n_hap_lev1': n_hap_with_lev1,
        'hap_lev1_pct': 100.0 * n_hap_with_lev1 / max(1, n_hap),
        'n_pairs': len(pairs),
        'pairs': pairs,
        'op_counts': op_counts,
        'pos_counts': pos_counts,
        'slot_counts': slot_counts,
        'key_counts': key_counts,
        'pos_key_counts': pos_key_counts,
        'digraph_counts': digraph_counts,
        'by_hand_key': by_hand_key,
        'by_hand_hap': by_hand_hap,
        'by_hand_lev1_hap': by_hand_lev1_hap,
    }


def run_part2_lev1_hapax(body_lines, c8h_oof_list, seed=42):
    print("\n" + "=" * 96)
    print("PART 2: SAME-FOLIO LEV<=1 HAPAX PAIRS vs C8-H OOF NULL & WITHIN-SCRIBE CROSS-FOLIO CONTROL")
    print("=" * 96)

    real_res = extract_same_folio_lev1_hapax(body_lines, word_key='words')
    len_res = extract_same_folio_lev1_hapax(body_lines, word_key='words_lenient')

    # Within-scribe cross-folio derangement control on Real (5 seeds)
    xfol_list = [
        extract_same_folio_lev1_hapax(body_lines, word_key='words', shuffled_folio_seed=seed + 100 + k)
        for k in range(5)
    ]

    # C8-H OOF null (5 seeds)
    c8h_res_list = [extract_same_folio_lev1_hapax(syn, word_key='words') for syn in c8h_oof_list]
    # Also cross-folio control on C8-H OOF (to measure how much C8-H's own folio drift causes local pairs)
    c8h_xfol_list = [
        extract_same_folio_lev1_hapax(syn, word_key='words', shuffled_folio_seed=seed + 200 + k)
        for k, syn in enumerate(c8h_oof_list)
    ]

    def mu_sd(vals):
        return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    c8_hap_pct = mu_sd([r['hap_lev1_pct'] for r in c8h_res_list])
    c8_npairs = mu_sd([r['n_pairs'] for r in c8h_res_list])
    xf_hap_pct = mu_sd([r['hap_lev1_pct'] for r in xfol_list])
    xf_npairs = mu_sd([r['n_pairs'] for r in xfol_list])
    c8xf_hap_pct = mu_sd([r['hap_lev1_pct'] for r in c8h_xfol_list])

    print("\n[2.1] MACRO SUMMARY: SAME-FOLIO LEV==1 HAPAX-TO-(TF>=2) PAIRS")
    print(f"  REAL (P_body canonical)       : Hapax={real_res['n_hap']:,} | Lev1-Hapax={real_res['n_hap_lev1']:,} "
          f"({real_res['hap_lev1_pct']:.2f}%) | Total Pairs={real_res['n_pairs']:,}")
    print(f"  REAL (P_body words_lenient)   : Hapax={len_res['n_hap']:,} | Lev1-Hapax={len_res['n_hap_lev1']:,} "
          f"({len_res['hap_lev1_pct']:.2f}%) | Total Pairs={len_res['n_pairs']:,}")
    print(f"  REAL Cross-Folio (same $H,5x) : Lev1-Hapax={xf_hap_pct[0]:.2f}% +/- {xf_hap_pct[1]:.2f}% | "
          f"Pairs={xf_npairs[0]:.1f} +/- {xf_npairs[1]:.1f}  (Local Enrichment = {real_res['n_pairs']/max(1,xf_npairs[0]):.2f}x)")
    print(f"  C8-H OOF Null (5 seeds)       : Lev1-Hapax={c8_hap_pct[0]:.2f}% +/- {c8_hap_pct[1]:.2f}% | "
          f"Pairs={c8_npairs[0]:.1f} +/- {c8_npairs[1]:.1f}  (Real/C8-H = {real_res['n_pairs']/max(1,c8_npairs[0]):.2f}x)")
    print(f"  C8-H Cross-Folio (same $H,5x) : Lev1-Hapax={c8xf_hap_pct[0]:.2f}% +/- {c8xf_hap_pct[1]:.2f}%  "
          f"(C8-H Local Enrichment = {c8_hap_pct[0]/max(0.01,c8xf_hap_pct[0]):.2f}x)")

    # [2.2] Breakdown by Operation Type, Position, and PCS Slot
    print("\n[2.2] EDIT OPERATION, POSITION, AND MORPHOLOGICAL SLOT BREAKDOWN (Share% of Pairs & Count)")
    for title, field, keys in [
        ("Operation", 'op_counts', ['SUB', 'GEM', 'INDEL']),
        ("Word Pos", 'pos_counts', ['initial', 'interior', 'final']),
        ("PCS Slot", 'slot_counts', ['Prefix_only', 'Core_only', 'Suffix_only', 'Multi_slot']),
    ]:
        print(f"  -- {title} --")
        for k in keys:
            r_c = real_res[field][k]
            r_p = 100.0 * r_c / max(1, real_res['n_pairs'])
            l_p = 100.0 * len_res[field][k] / max(1, len_res['n_pairs'])
            c8_cs = [r[field][k] for r in c8h_res_list]
            c8_ps = [100.0 * r[field][k] / max(1, r['n_pairs']) for r in c8h_res_list]
            xf_cs = [r[field][k] for r in xfol_list]
            cm, cs = mu_sd(c8_cs)
            pm, ps = mu_sd(c8_ps)
            xm, _ = mu_sd(xf_cs)
            ratio = r_c / max(0.5, cm)
            loc_enr = r_c / max(0.5, xm)
            print(f"    {k:13s} | Real={r_c:4d} ({r_p:5.1f}%, Len={l_p:5.1f}%) | "
                  f"C8-H={cm:6.1f}+/-{cs:4.1f} ({pm:5.1f}%) | Real/C8H={ratio:4.2f}x | LocalEnr={loc_enr:4.2f}x")

    # [2.3] Specific Character Alternations: Real vs C8-H OOF (with Poisson/Normal p + BH-FDR) & Local Enrichment
    print("\n[2.3] SPECIFIC CHARACTER ALTERNATION PATTERNS (Top 28 by Real Count, Benchmarked vs C8-H OOF & Cross-Folio)")
    # Collect all keys with Real >= 10 or C8-H mean >= 10
    all_keys = set(real_res['key_counts'].keys())
    for r in c8h_res_list:
        all_keys.update(r['key_counts'].keys())

    rows = []
    for k in all_keys:
        rc = real_res['key_counts'][k]
        lc = len_res['key_counts'][k]
        c8_vals = [r['key_counts'][k] for r in c8h_res_list]
        xf_vals = [r['key_counts'][k] for r in xfol_list]
        cm = float(np.mean(c8_vals))
        cs = float(np.std(c8_vals, ddof=1))
        xm = float(np.mean(xf_vals))
        if rc < 12 and cm < 15:
            continue
        # Rate-normalized ratio (controlling for total pair count difference Real vs C8-H)
        r_rate = rc / max(1, real_res['n_pairs'])
        c8_rates = [r['key_counts'][k] / max(1, r['n_pairs']) for r in c8h_res_list]
        c8_rm = float(np.mean(c8_rates))
        c8_rs = float(np.std(c8_rates, ddof=1))

        # Conservative two-sided p-value: exact Poisson test against C8-H pooled mean count,
        # AND check variance across the 5 C8-H seeds (combined SD = sqrt(cm + cs^2))
        comb_sd = math.sqrt(max(cm, 1.0) + cs * cs)
        z_cnt = (rc - cm) / comb_sd
        p_cnt = 2.0 * (1.0 - stats.norm.cdf(abs(z_cnt)))

        # Rate ratio (relative share enrichment)
        rate_ratio = r_rate / max(1e-6, c8_rm)
        cnt_ratio = rc / max(0.5, cm)
        loc_enr = rc / max(0.5, xm)
        # Local enrichment Z against cross-folio
        xf_sd = math.sqrt(max(xm, 1.0) + float(np.var(xf_vals, ddof=1)))
        z_loc = (rc - xm) / xf_sd
        rows.append({
            'key': k, 'rc': rc, 'lc': lc, 'cm': cm, 'cs': cs,
            'r_pct': 100.0 * r_rate, 'c8_pct': 100.0 * c8_rm,
            'cnt_ratio': cnt_ratio, 'rate_ratio': rate_ratio,
            'z_cnt': z_cnt, 'p_cnt': p_cnt,
            'xm': xm, 'loc_enr': loc_enr, 'z_loc': z_loc,
        })

    qvals = benjamini_hochberg([r['p_cnt'] for r in rows])
    for r, q in zip(rows, qvals):
        r['q_cnt'] = q

    rows.sort(key=lambda x: x['rc'], reverse=True)
    print(f"  {'Pattern':<16} | {'Real':>4} {'Len':>4} | {'C8-H(5x)':>10} | {'R/C8':>5} {'ShareR':>6} | "
          f"{'Z_c8':>6} {'q_FDR':>8} | {'XFol':>5} {'LocEnr':>6} {'Z_loc':>6}")
    print("  " + "-" * 102)
    for r in rows[:30]:
        sig = "*" if r['q_cnt'] < 0.05 else " "
        print(f"  {r['key']:<16} | {r['rc']:4d} {r['lc']:4d} | {r['cm']:5.1f}+/-{r['cs']:3.1f} | "
              f"{r['cnt_ratio']:4.2f}x {r['rate_ratio']:5.2f}x | {r['z_cnt']:+6.2f} {r['q_cnt']:7.4g}{sig} | "
              f"{r['xm']:5.1f} {r['loc_enr']:5.2f}x {r['z_loc']:+6.2f}")

    # [2.4] Digraph / Specific Position-Sensitive Alternations (ch<->sh, e<->ee, i<->ii, q-, -y, -d, etc.)
    print("\n[2.4] TARGETED ORTHOGRAPHIC CANDIDATES (POSITION-RESOLVED vs C8-H OOF & LOCAL ENRICHMENT)")
    target_checks = [
        ("ch <-> sh (c<->s before h)", lambda p: p[4]['digraph_tag'] == 'ch<->sh'),
        ("e <-> ee (interior geminate)", lambda p: p[4]['key'] == 'GEM:e<->ee'),
        ("i <-> ii (interior geminate)", lambda p: p[4]['key'] == 'GEM:i<->ii'),
        ("a <-> o (all positions)", lambda p: p[4]['key'] == 'SUB:a<->o'),
        ("k <-> t (all positions)", lambda p: p[4]['key'] == 'SUB:k<->t'),
        ("e <-> o (all positions)", lambda p: p[4]['key'] == 'SUB:e<->o'),
        ("d <-> l (all positions)", lambda p: p[4]['key'] == 'SUB:d<->l'),
        ("l <-> r (all positions)", lambda p: p[4]['key'] == 'SUB:l<->r'),
        ("n <-> r (all positions)", lambda p: p[4]['key'] == 'SUB:n<->r'),
        ("q- initial (+/-q @initial)", lambda p: p[4]['pos_key'] == 'INDEL:+/-q@initial'),
        ("y- initial (+/-y @initial)", lambda p: p[4]['pos_key'] == 'INDEL:+/-y@initial'),
        ("-y final (+/-y @final)", lambda p: p[4]['pos_key'] == 'INDEL:+/-y@final'),
        ("-d final (+/-d @final)", lambda p: p[4]['pos_key'] == 'INDEL:+/-d@final'),
        ("-l final (+/-l @final)", lambda p: p[4]['pos_key'] == 'INDEL:+/-l@final'),
        ("-r final (+/-r @final)", lambda p: p[4]['pos_key'] == 'INDEL:+/-r@final'),
        ("-s final (+/-s @final)", lambda p: p[4]['pos_key'] == 'INDEL:+/-s@final'),
        ("o- initial (+/-o @initial)", lambda p: p[4]['pos_key'] == 'INDEL:+/-o@initial'),
    ]
    print(f"  {'Candidate Rule':<30} | {'Real':>4} {'Len':>4} | {'C8-H(5x)':>10} | {'R/C8':>5} {'Z_c8':>6} | "
          f"{'XFol':>5} {'LocEnr':>6} {'Z_loc':>6} | Examples (Real)")
    print("  " + "-" * 124)
    cand_summary = []
    for name, pred in target_checks:
        r_matches = [p for p in real_res['pairs'] if pred(p)]
        l_cnt = sum(1 for p in len_res['pairs'] if pred(p))
        c8_cnts = [sum(1 for p in r['pairs'] if pred(p)) for r in c8h_res_list]
        xf_cnts = [sum(1 for p in r['pairs'] if pred(p)) for r in xfol_list]
        rc = len(r_matches)
        cm, cs = mu_sd(c8_cnts)
        xm, xs = mu_sd(xf_cnts)
        z_c8 = (rc - cm) / math.sqrt(max(cm, 1.0) + cs * cs)
        z_loc = (rc - xm) / math.sqrt(max(xm, 1.0) + xs * xs)
        ratio = rc / max(0.5, cm)
        loc_enr = rc / max(0.5, xm)
        exs = ", ".join(f"{p[0]}<->{p[1]}" for p in r_matches[:3])
        print(f"  {name:<30} | {rc:4d} {l_cnt:4d} | {cm:5.1f}+/-{cs:3.1f} | {ratio:4.2f}x {z_c8:+6.2f} | "
              f"{xm:5.1f} {loc_enr:5.2f}x {z_loc:+6.2f} | {exs}")
        cand_summary.append({
            'name': name, 'rc': rc, 'lc': l_cnt, 'cm': cm, 'cs': cs,
            'ratio': ratio, 'z_c8': z_c8, 'xm': xm, 'loc_enr': loc_enr, 'z_loc': z_loc,
        })

    # [2.5] Scribe ($H) consistency of top candidates
    print("\n[2.5] SCRIBE ($H) DISTRIBUTION OF KEY SAME-FOLIO LEV==1 ALTERNATIONS (Count & % of Hand's Hapax)")
    hands = ['1', '2', '3', '4', '5']
    print(f"  {'Candidate':<18} | " + " | ".join(f"H={h:11s}" for h in hands))
    print("  " + "-" * 94)
    scribe_preds = [
        ("ANY Lev==1", lambda p: True),
        ("e <-> ee", lambda p: p[4]['key'] == 'GEM:e<->ee'),
        ("i <-> ii", lambda p: p[4]['key'] == 'GEM:i<->ii'),
        ("ch <-> sh", lambda p: p[4]['digraph_tag'] == 'ch<->sh'),
        ("a <-> o", lambda p: p[4]['key'] == 'SUB:a<->o'),
        ("k <-> t", lambda p: p[4]['key'] == 'SUB:k<->t'),
        ("-y final", lambda p: p[4]['pos_key'] == 'INDEL:+/-y@final'),
        ("q- initial", lambda p: p[4]['pos_key'] == 'INDEL:+/-q@initial'),
    ]
    for sname, spred in scribe_preds:
        cells = []
        for h in hands:
            nh = real_res['by_hand_hap'][h]
            if sname == "ANY Lev==1":
                cnt = real_res['by_hand_lev1_hap'][h]
            else:
                cnt = sum(1 for p in real_res['pairs'] if p[3] == h and spred(p))
            cells.append(f"{cnt:3d} ({100*cnt/max(1,nh):4.1f}%)")
        print(f"  {sname:<18} | " + " | ".join(f"{c:>13s}" for c in cells))

    return real_res, c8h_res_list, cand_summary


# =============================================================================
# PART 3: NORMALIZATION RULE AUDIT & OVER-NORMALIZATION (COLLISION) TEST
# =============================================================================
def apply_norm_rule(word: str, rule_id: str) -> str:
    if rule_id == 'raw':
        return word
    if rule_id == 'collapse_ii':
        return re.sub(r'i{2,}', 'i', word)
    if rule_id == 'collapse_ee':
        return re.sub(r'e{2,}', 'e', word)
    if rule_id == 'collapse_ie':
        w = re.sub(r'i{2,}', 'i', word)
        return re.sub(r'e{2,}', 'e', w)
    if rule_id == 'ch_to_sh':
        return word.replace('sh', 'ch')
    if rule_id == 'a_to_o':
        return word.replace('a', 'o')
    if rule_id == 'k_to_t':
        return word.replace('k', 't')
    if rule_id == 'strip_q_init':
        return word[1:] if (len(word) >= 3 and word.startswith('qo')) else word
    if rule_id == 'strip_y_final':
        return word[:-1] if (len(word) >= 4 and word.endswith('y')) else word
    if rule_id == 'tier1_safe':
        # Conservative Tier 1: only pure orthographic elongation (ii->i, ee->e)
        w = re.sub(r'i{2,}', 'i', word)
        return re.sub(r'e{2,}', 'e', w)
    if rule_id == 'tier2_medium':
        # Tier 1 + ch/sh + k/t (for sensitivity audit only)
        w = re.sub(r'i{2,}', 'i', word)
        w = re.sub(r'e{2,}', 'e', w)
        w = w.replace('sh', 'ch')
        return w
    raise ValueError(rule_id)


def audit_rule_collisions(body_lines, rule_id: str, min_tf: int = 10):
    """
    For a candidate normalization rule, find all high-frequency word pairs (w1, w2)
    with TF >= min_tf that get merged into the SAME normalized form.
    Measure:
      1. Vocabulary compression % (P_body types)
      2. Mean surrounding-context Cosine Similarity & JSD of merged high-freq pairs
      3. Mean Illustration ($I) distribution JSD of merged high-freq pairs
      4. Mean Line-position distribution JSD of merged high-freq pairs
    Compare against:
      - Random matched-frequency word pairs (baseline for distinct words!)
    """
    uni = Counter()
    ctx = defaultdict(Counter)
    illus_dist = defaultdict(Counter)
    pos_dist = defaultdict(Counter)

    for ln in body_lines:
        ws = ln['words']
        L = len(ws)
        il = ln['illus'] or '?'
        for i, w in enumerate(ws):
            uni[w] += 1
            illus_dist[w][il] += 1
            pcat = 'init' if i == 0 else ('fin' if i == L - 1 else 'int')
            pos_dist[w][pcat] += 1
            prev_w = ws[i - 1] if i > 0 else '<BOS>'
            next_w = ws[i + 1] if i + 1 < L else '<EOS>'
            ctx[w][f"P:{prev_w}"] += 1
            ctx[w][f"N:{next_w}"] += 1

    norm_groups = defaultdict(list)
    for w in uni:
        norm_groups[apply_norm_rule(w, rule_id)].append(w)

    orig_types = len(uni)
    norm_types = len(norm_groups)
    comp_pct = 100.0 * (orig_types - norm_types) / orig_types

    # Collect high-freq merged pairs (top 2 most frequent words in each merged bucket with TF >= min_tf)
    merged_pairs = []
    for nw, members in norm_groups.items():
        hf = sorted([w for w in members if uni[w] >= min_tf], key=lambda x: -uni[x])
        if len(hf) >= 2:
            for idx in range(len(hf) - 1):
                merged_pairs.append((hf[idx], hf[idx + 1]))

    if not merged_pairs:
        return {
            'orig_types': orig_types, 'norm_types': norm_types, 'comp_pct': comp_pct,
            'n_hf_pairs': 0, 'ctx_cos': float('nan'), 'illus_jsd': float('nan'),
            'pos_jsd': float('nan'), 'top_pairs': [],
        }

    cos_list = [cosine_sim_counters(ctx[a], ctx[b]) for a, b in merged_pairs]
    il_jsd_list = [jsd_bits_from_counters(illus_dist[a], illus_dist[b]) for a, b in merged_pairs]
    pos_jsd_list = [jsd_bits_from_counters(pos_dist[a], pos_dist[b]) for a, b in merged_pairs]

    # Sort top pairs by combined frequency
    merged_pairs.sort(key=lambda ab: -(uni[ab[0]] + uni[ab[1]]))
    top_info = [
        (a, uni[a], b, uni[b], cosine_sim_counters(ctx[a], ctx[b]), jsd_bits_from_counters(illus_dist[a], illus_dist[b]))
        for a, b in merged_pairs[:5]
    ]

    return {
        'orig_types': orig_types,
        'norm_types': norm_types,
        'comp_pct': comp_pct,
        'n_hf_pairs': len(merged_pairs),
        'ctx_cos': float(np.mean(cos_list)),
        'illus_jsd': float(np.mean(il_jsd_list)),
        'pos_jsd': float(np.mean(pos_jsd_list)),
        'top_pairs': top_info,
    }


def run_part3_normalization_audit(body_lines, all_loci, c8h_oof_list, seed=42):
    print("\n" + "=" * 96)
    print("PART 3: NORMALIZATION RULE AUDIT, OVER-NORMALIZATION (COLLISION) TEST & v6.2 LABEL READINESS")
    print("=" * 96)

    # First compute random distinct-word baseline (matched TF >= 10 pairs)
    uni = Counter(w for ln in body_lines for w in ln['words'])
    ctx = defaultdict(Counter)
    illus_dist = defaultdict(Counter)
    pos_dist = defaultdict(Counter)
    for ln in body_lines:
        ws = ln['words']
        L = len(ws)
        il = ln['illus'] or '?'
        for i, w in enumerate(ws):
            illus_dist[w][il] += 1
            pcat = 'init' if i == 0 else ('fin' if i == L - 1 else 'int')
            pos_dist[w][pcat] += 1
            ctx[w][f"P:{ws[i-1] if i>0 else '<BOS>'}"] += 1
            ctx[w][f"N:{ws[i+1] if i+1<L else '<EOS>'}"] += 1

    hf_words = sorted([w for w, c in uni.items() if c >= 10])
    rng = np.random.default_rng(seed)
    rand_cos, rand_il, rand_pos = [], [], []
    for _ in range(500):
        a, b = rng.choice(hf_words, size=2, replace=False)
        rand_cos.append(cosine_sim_counters(ctx[a], ctx[b]))
        rand_il.append(jsd_bits_from_counters(illus_dist[a], illus_dist[b]))
        rand_pos.append(jsd_bits_from_counters(pos_dist[a], pos_dist[b]))

    print(f"\n[3.1] RANDOM DISTINCT-WORD BASELINE (500 pairs, TF>=10): "
          f"CtxCos={np.mean(rand_cos):.3f} | IllusJSD={np.mean(rand_il):.3f} | PosJSD={np.mean(rand_pos):.3f}")

    rules = [
        ('collapse_ee', 'ee -> e (elongation)'),
        ('collapse_ii', 'ii -> i (elongation)'),
        ('collapse_ie', 'ee->e + ii->i [Tier 1]'),
        ('ch_to_sh', 'sh -> ch (digraph)'),
        ('k_to_t', 'k -> t (gallows)'),
        ('a_to_o', 'a -> o (vowel)'),
        ('strip_q_init', 'qo- -> o- (prefix)'),
        ('strip_y_final', '-y -> "" (final y)'),
        ('tier2_medium', 'ee->e + ii->i + sh->ch'),
    ]

    print("\n[3.2] CANDIDATE NORMALIZATION RULES: COMPRESSION & HIGH-FREQ MERGE COLLISION AUDIT (TF>=10)")
    print(f"  {'Rule':<24} | {'Types':>5} {'Comp%':>6} | {'HF_Prs':>6} | {'CtxCos':>6} | {'IllusJSD':>8} | {'PosJSD':>6} | Top Merged Pairs (w1/w2: cos, ilJSD)")
    print("  " + "-" * 130)

    clean_lbl_loci = [ln for ln in all_loci if ln['is_clean_object_label']]
    clean_lbl_words = [w for ln in clean_lbl_loci for w in ln['words']]
    clean_lbl_len = [w for ln in clean_lbl_loci for w in ln['words_lenient']]
    body_vocab = set(uni.keys())

    # Precompute C8-H OOF vocabularies for false-match inflation check
    c8h_vocabs = [{w for ln in syn for w in ln['words']} for syn in c8h_oof_list]

    rule_audits = {}
    for rid, rname in rules:
        aud = audit_rule_collisions(body_lines, rid, min_tf=10)
        rule_audits[rid] = aud
        top_str = "; ".join(f"{a}({ca})/{b}({cb})[{cs:.2f},{ij:.2f}]" for a, ca, b, cb, cs, ij in aud['top_pairs'][:2])
        print(f"  {rname:<24} | {aud['norm_types']:5d} {aud['comp_pct']:5.1f}% | {aud['n_hf_pairs']:6d} | "
              f"{aud['ctx_cos']:6.3f} | {aud['illus_jsd']:8.3f} | {aud['pos_jsd']:6.3f} | {top_str}")

    # [3.3] Impact on Clean Object Labels (1,034 tok) -> Body Vocab Matching (Signal vs C8-H False-Match Inflation)
    print("\n[3.3] v6.2 READINESS CHECK: CLEAN OBJECT LABELS (1,034 tok) MATCH RATE IN REAL P_body vs C8-H OOF")
    print("  (Measures whether normalization increases True Real-Body matches faster than C8-H random-vocab matches)")
    print(f"  {'Rule':<24} | {'Lbl->Real%':>10} {'(Lenient%)':>10} | {'Lbl->C8-H%':>11} | {'Real-C8H Gap':>12} | {'LblTypes':>8}")
    print("  " + "-" * 90)
    for rid, rname in [('raw', 'Raw (No Norm)')] + rules:
        nb_real = {apply_norm_rule(w, rid) for w in body_vocab}
        r_hit = 100.0 * sum(1 for w in clean_lbl_words if apply_norm_rule(w, rid) in nb_real) / len(clean_lbl_words)
        r_hit_len = 100.0 * sum(1 for w in clean_lbl_len if apply_norm_rule(w, rid) in nb_real) / len(clean_lbl_len)
        c8_hits = []
        for cv in c8h_vocabs:
            nb_c8 = {apply_norm_rule(w, rid) for w in cv}
            c8_hits.append(100.0 * sum(1 for w in clean_lbl_words if apply_norm_rule(w, rid) in nb_c8) / len(clean_lbl_words))
        c8_mu = float(np.mean(c8_hits))
        gap = r_hit - c8_mu
        lbl_types = len({apply_norm_rule(w, rid) for w in clean_lbl_words})
        print(f"  {rname:<24} | {r_hit:9.2f}% ({r_hit_len:7.2f}%) | {c8_mu:10.2f}% | {gap:+11.2f}pp | {lbl_types:8d}")

    # [3.4] Detailed inspection of key high-frequency pairs for Tier 1 vs Tier 2/3 justification
    print("\n[3.4] INDIVIDUAL HIGH-FREQUENCY PAIR CONTEXT & GENRE AUDIT (Why Tier 1 is Safe & Why ch/sh, a/o, qo- are Risky)")
    spotlight_pairs = [
        ('qokeedy', 'qokedy', 'ee<->e'),
        ('cheedy', 'chedy', 'ee<->e'),
        ('sheedy', 'shedy', 'ee<->e'),
        ('okeey', 'okey', 'ee<->e'),
        ('daiin', 'dain', 'ii<->i'),
        ('aiin', 'ain', 'ii<->i'),
        ('qokaiin', 'qokain', 'ii<->i'),
        ('okaiin', 'okain', 'ii<->i'),
        ('chedy', 'shedy', 'ch<->sh'),
        ('chey', 'shey', 'ch<->sh'),
        ('chol', 'shol', 'ch<->sh'),
        ('qokedy', 'qotedy', 'k<->t'),
        ('okal', 'otal', 'k<->t'),
        ('chol', 'chal', 'o<->a'),
        ('or', 'ar', 'o<->a'),
        ('ol', 'al', 'o<->a'),
        ('qokedy', 'okedy', 'qo-<->o-'),
        ('qokaiin', 'okaiin', 'qo-<->o-'),
    ]
    print(f"  {'Pair':<18} | {'Rule':<8} | {'TF1':>4} {'TF2':>4} | {'CtxCos':>6} | {'IllusJSD':>8} | {'PosJSD':>6}")
    print("  " + "-" * 70)
    for a, b, tag in spotlight_pairs:
        cs = cosine_sim_counters(ctx[a], ctx[b])
        ij = jsd_bits_from_counters(illus_dist[a], illus_dist[b])
        pj = jsd_bits_from_counters(pos_dist[a], pos_dist[b])
        print(f"  {a + ' / ' + b:<18} | {tag:<8} | {uni[a]:4d} {uni[b]:4d} | {cs:6.3f} | {ij:8.3f} | {pj:6.3f}")

    return rule_audits


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='Voynich Phase v6.1: Orthographic Variants & Normalization Audit')
    parser.add_argument('filepath', nargs='?', default='ZL3b-n.txt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-c8-seeds', type=int, default=5)
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 96)
    print("VOYNICH MANUSCRIPT (ZL3b-n.txt) PHASE v6.1: ORTHOGRAPHIC VARIANTS & NORMALIZATION AUDIT")
    print("=" * 96)
    print(f"Environment : Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries   : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"Parameters  : SEED={args.seed} | C8_H_OOF_REPS={args.n_c8_seeds} | C8_HP={C8_FIXED_HP}")
    print("=" * 96, flush=True)

    # Load & verify v6.0r parser
    folios, folio_order, all_loci, stats_p = verify_backward_compatibility(args.filepath)
    body_lines = [ln for ln in all_loci if ln['category'] == 'P_body']
    clean_lbl_loci = [ln for ln in all_loci if ln['is_clean_object_label']]
    print(f"Parser v6.0r verified: {stats_p['total_folios']} folios | {len(body_lines)} P_body lines "
          f"({sum(len(ln['words']) for ln in body_lines):,} canonical tok / "
          f"{sum(len(ln['words_lenient']) for ln in body_lines):,} lenient tok) | "
          f"{sum(len(ln['words']) for ln in clean_lbl_loci):,} clean object-label tok", flush=True)

    # Generate N independent leak-free 5-fold OOF C8-H synthetic corpora
    t_gen = time.time()
    c8h_oof_list = []
    for rep in range(args.n_c8_seeds):
        syn = generate_c8h_oof_corpus(body_lines, seed=args.seed + rep * 101, n_splits=5)
        c8h_oof_list.append(syn)
    print(f"Generated {args.n_c8_seeds} leak-free 5-fold OOF C8-H corpora in {time.time() - t_gen:.1f}s.", flush=True)

    # Run Parts 1, 2, 3
    run_part1_space_splits(body_lines, all_loci, c8h_oof_list, seed=args.seed)
    run_part2_lev1_hapax(body_lines, c8h_oof_list, seed=args.seed)
    run_part3_normalization_audit(body_lines, all_loci, c8h_oof_list, seed=args.seed)

    print("\n" + "=" * 96)
    print(f"DONE: Phase v6.1 completed cleanly in {time.time() - t0:.1f}s (SEED={args.seed}).")
    print("=" * 96)


if __name__ == '__main__':
    main()
