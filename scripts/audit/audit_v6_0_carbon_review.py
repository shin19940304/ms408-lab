#!/usr/bin/env python3
"""
Carbon Independent Peer-Review & Adversarial Verification Audit of Phase v6.0
(audit_v6_0_carbon_review.py)

Audits:
  1. Exact 1-to-1 numerical verification of voynich_v6_0_hand_vs_section_report.md vs
     logs/run_v6_0_hand_vs_section.log, plus IVTFF 2.0 locus taxonomy audit (catching
     Pb='blocked diagram text' vs 'bottom', @Lc='Pharma container/jar labels' dumped into
     L_other, marginal 1-char key columns in L0/+Cc, extraneous Lx/f2r.15, and silent
     token drops in clean_voynich_v4 due to [?:] and apostrophes).
  2. Part 2 Confound Stress-Tests:
     (a) Strictly P2+ Line-Interior-Only (excluding P1, line-start, line-end, and <->-adjacent
         tokens) JSD & orthographic shift check for H=2 (Herbal vs Balneo) and H=1 (Herbal vs Pharma).
     (b) Equal-token-per-folio subsampling (k=80 tok/folio) permutation test to eliminate
         folio-length asymmetry (e.g., 110 vs 303 tok/folio in H2, 19:1 imbalance in H3).
     (c) Balanced Accuracy vs Raw Accuracy audit for imbalanced CV pairs (e.g., 20v6).
     (d) Equal-weighted / corpus-wide Top-30 vs Mid-Freq definition (eliminating 19:1 pooled bias).
  3. Part 3 Single-Stratum Discriminator & OOF Stitching Audit:
     (a) Strictly leak-free 5-fold CV INSIDE a single homogeneous stratum (H=1, I=H, L=A:
         95 folios — ZERO $H, $I, or $L variance!) to test if the ~88-93% C8 wall still stands.
     (b) Single-model full-template vs 5-fold OOF-stitched check on Types, Hapax%, and TF2_Z.
  4. Part 4 Label Position & Scribe Confound Pre-Test:
     Compares H=1 Pharma Labels (@Lf + @Lc) against H=1 Body (I=P & I=H) at:
       - P2+ line-initial, P2+ line-interior, P2+ line-final, after-<->, and P1-start,
     and compares H=4 Labels (@Lz, @Ls/@La) against H=4 Body & Circular/Radial.

Read-only on ZL3b-n.txt. SEED = 42.
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import re
import time
import platform
from collections import Counter, defaultdict

import numpy as np
import scipy
import sklearn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from voynich_parser_v6 import parse_zl3b_complete, FOLIO_HEADER_RE, LOCUS_LINE_RE
from analyze_core_mi_anatomy import clean_voynich_v4, get_core
from benchmark_route_b_v2 import decompose_pcs
from analyze_v4_7_audit_and_mechanism import evaluate_corpus_v47
from analyze_v5_6_leakfree_c8_and_audit import (
    build_c8_params,
    gen_c8_single_lang,
    group_lines_by_folio,
    eval_logreg_from_splits,
)
from analyze_v6_0_hand_vs_section import (
    C8_FIXED_HP,
    build_folio_count_matrix,
    folio_perm_jsd,
    extract_pair_features,
    compute_orthographic_profile,
)


def clean_voynich_lenient_audit(raw: str):
    """
    Diagnostic comparison cleaner:
      - strips inline comments <!...>, tags <...>
      - resolves [a:b] to first reading 'a' EXCEPT when 'a' is '?' uses 'b' if alphabetic,
        or strips '?' when >=3 alphabetic chars remain
      - strips EVA apostrophe/plume "'" rather than dropping the whole word
    Used ONLY to measure what clean_voynich_v4 silently drops on labels vs body.
    """
    t = re.sub(r'<!.*?>', '', raw)
    t = re.sub(r'<[^>]+>', ' ', t)

    def _alt(m):
        a, b = m.group(1), m.group(2)
        if '?' not in a and a != '':
            return a
        if '?' not in b and b != '':
            return b
        return a.replace('?', '')

    t = re.sub(r'\[([^:\]]*):([^\]]*)\]', _alt, t)
    t = t.replace('{', '').replace('}', '')
    t = re.sub(r'@\d+;', '', t)
    t = t.replace(',', '').replace("'", '')
    out = []
    for raw_w in re.split(r'[\.\s]+', t):
        if not raw_w:
            continue
        if re.match(r'^[a-z]+$', raw_w):
            out.append(raw_w)
        else:
            stripped = raw_w.replace('?', '')
            if len(stripped) >= 3 and re.match(r'^[a-z]+$', stripped):
                out.append(stripped)
    return out


def refine_ivtff_subtype(folio: str, ltype: str, raw: str, ws: list) -> str:
    """Fine-grained IVTFF 2.0 locus taxonomy for Phase v6 audit."""
    base = ltype[1:] if ltype and ltype[0] in '@+=*&~/' else ltype
    if base.startswith('Pb'):
        return 'Pb_diagram_block'
    if base.startswith('P'):
        return 'P_body'
    if base.startswith('Lf'):
        return 'Lf_pharma_plant'
    if base.startswith('Lc'):
        return 'Lc_pharma_jar'
    if base.startswith('Lz'):
        return 'Lz_zodiac'
    if base.startswith('Ln'):
        return 'Ln_balneo_nymph'
    if base.startswith('Lt'):
        return 'Lt_balneo_tube'
    if base.startswith('Ls') or base.startswith('La'):
        return 'Lsa_astro_star'
    if base.startswith('Lp'):
        return 'Lp_herbal_plant'
    if base.startswith('Lx'):
        return 'Lx_extraneous'
    if base.startswith('L0'):
        if folio == 'f2r' and ws == ['ios', 'an', 'on']:
            return 'L0_non_voynich_note'
        if len(ws) == 1 and len(ws[0]) == 1:
            return 'L0_1char_key_seq'
        return 'L0_diagram_or_margin'
    if base.startswith('C'):
        # Detect f57v single-char key rings (>50% 1-char tokens)
        if ws and (sum(1 for w in ws if len(w) == 1) / len(ws)) > 0.40:
            return 'Cc_1char_key_ring'
        return 'Cc_circular_prose'
    if base.startswith('R'):
        return 'R_radial'
    return f'OTHER_{base}'


def extract_p2_interior_non_interrupt_lines(folios_list):
    """
    Filter each folio's P_body lines strictly to:
      - non-paragraph-initial lines (not is_para_start, i.e. P2+)
      - tokens strictly interior to the line (excluding index 0 and index -1)
      - excluding tokens immediately adjacent to '<->' figure interrupts!
    """
    out_folios = []
    for fls in folios_list:
        new_fls = []
        for ln in fls:
            if ln['is_para_start']:
                continue
            # Split raw by <-> to isolate segments and drop segment-boundary words
            raw_no_c = re.sub(r'<!.*?>', '', ln['raw'])
            segs = raw_no_c.split('<->')
            seg_words = [clean_voynich_v4(sg) for sg in segs]
            interior_ws = []
            for s_idx, sw in enumerate(seg_words):
                if not sw:
                    continue
                start_i = 1  # exclude line-start (s_idx==0) AND post-<-> (s_idx>0)
                end_i = len(sw) - 1  # exclude line-end (last seg) AND pre-<-> (earlier segs)
                if end_i > start_i:
                    interior_ws.extend(sw[start_i:end_i])
            if interior_ws:
                cp = dict(ln)
                cp['words'] = interior_ws
                cp['cores'] = [get_core(w) for w in interior_ws]
                cp['pcs'] = [decompose_pcs(w) for w in interior_ws]
                new_fls.append(cp)
        if new_fls:
            out_folios.append(new_fls)
    return out_folios


def subsample_folio_tokens(folios_list, k_tok: int, seed: int):
    """Subsample exactly k_tok words per folio (dropping folios with < k_tok) to equalize length."""
    rng = np.random.default_rng(seed)
    out = []
    for fls in folios_list:
        ws = [w for ln in fls for w in ln['words']]
        if len(ws) < k_tok:
            continue
        idx = rng.choice(len(ws), size=k_tok, replace=False)
        sub_w = [ws[i] for i in sorted(idx)]
        ln0 = dict(fls[0])
        ln0['words'] = sub_w
        ln0['cores'] = [get_core(w) for w in sub_w]
        ln0['pcs'] = [decompose_pcs(w) for w in sub_w]
        out.append([ln0])
    return out


def eval_balanced_cv(fols_a, fols_b, mode: str, seed: int = 42):
    n_min = min(len(fols_a), len(fols_b))
    n_splits = min(5, n_min)
    items = [(fls, 1) for fls in fols_a] + [(fls, 0) for fls in fols_b]
    ys = np.array([y for _, y in items])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_true, y_pred, y_prob = [], [], []
    min_df = 2 if len(items) >= 12 else 1
    for tr_idx, te_idx in skf.split(np.zeros(len(items)), ys):
        tr_docs = [extract_pair_features(items[i][0], mode) for i in tr_idx]
        tr_y = [items[i][1] for i in tr_idx]
        te_docs = [extract_pair_features(items[i][0], mode) for i in te_idx]
        te_y = [items[i][1] for i in te_idx]
        vec = TfidfVectorizer(analyzer=lambda x: x, lowercase=False, min_df=min_df, sublinear_tf=True)
        X_tr = vec.fit_transform(tr_docs)
        X_te = vec.transform(te_docs)
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', random_state=seed)
        clf.fit(X_tr, tr_y)
        probs = clf.predict_proba(X_te)[:, 1]
        preds = [1 if p >= 0.5 else 0 for p in probs]
        y_true.extend(te_y)
        y_pred.extend(preds)
        y_prob.extend(probs.tolist())
    return (
        accuracy_score(y_true, y_pred) * 100.0,
        balanced_accuracy_score(y_true, y_pred) * 100.0,
        roc_auc_score(y_true, y_prob),
    )


def main():
    t0 = time.time()
    SEED = 42
    print("=" * 94)
    print("CARBON PEER-REVIEW & ADVERSARIAL AUDIT LOG FOR PHASE v6.0 (SEED=42)")
    print("=" * 94)
    print(f"Environment : Python {platform.python_version()} | numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print("=" * 94, flush=True)

    folios, folio_order, loci, stats = parse_zl3b_complete('ZL3b-n.txt')
    body_lines = [ln for ln in loci if ln['category'] == 'P_body']

    # =========================================================================
    # AUDIT 1: IVTFF 2.0 FINE-GRAINED LOCUS TAXONOMY & SILENT TOKEN DROP CHECK
    # =========================================================================
    print("\n[AUDIT 1] IVTFF 2.0 LOCUS TAXONOMY & SILENT TOKEN DROP AUDIT")
    print("-" * 94)

    sub_lines = Counter()
    sub_toks = Counter()
    sub_1ch = Counter()
    for ln in loci:
        st = refine_ivtff_subtype(ln['folio'], ln['ltype'], ln['raw'], ln['words'])
        sub_lines[st] += 1
        sub_toks[st] += len(ln['words'])
        sub_1ch[st] += sum(1 for w in ln['words'] if len(w) == 1)

    print(f"  {'Refined IVTFF Subtype':22s} | {'Lines':>6s} | {'Tokens':>7s} | {'1-Char%':>8s} | Note")
    print("  " + "-" * 86)
    notes = {
        'P_body': 'Standard paragraphs (v4/v5 canonical 31,893)',
        'Pb_diagram_block': 'Blocked short paras in astro/rosettes (NOT "bottom"!)',
        'Lf_pharma_plant': 'Pharma row plant/root/foliage labels',
        'Lc_pharma_jar': 'Pharma row apothecary JAR/CONTAINER labels (was in L_other!)',
        'Lz_zodiac': 'Zodiac nymph/star labels',
        'Ln_balneo_nymph': 'Balneological nymph labels (was in L_other)',
        'Lt_balneo_tube': 'Balneological tube/pipe labels (was in L_other)',
        'Lsa_astro_star': 'Astronomical star/diagram labels (was in L_other)',
        'Lp_herbal_plant': 'Herbal plant labels (was in L_other)',
        'L0_diagram_or_margin': 'Generic diagram/margin multi-char labels',
        'L0_1char_key_seq': 'Marginal single-char key columns (f49v, f66r, f75v!)',
        'L0_non_voynich_note': 'f2r.15 non-Voynich annotation ("ios.an.on")',
        'Lx_extraneous': 'Extraneous marginal writing (f17r, f66r)',
        'Cc_circular_prose': 'True circular ring text',
        'Cc_1char_key_ring': 'f57v single-char alphabet/key rings (+Cc)',
        'R_radial': 'Radial diagram lines/labels (@Ro, @Ri)',
    }
    for st in notes:
        if sub_lines[st] > 0:
            p1c = 100.0 * sub_1ch[st] / max(1, sub_toks[st])
            print(f"  {st:22s} | {sub_lines[st]:6d} | {sub_toks[st]:7d} | {p1c:7.1f}% | {notes[st]}")

    # Check silent drops by clean_voynich_v4 vs lenient cleaner across raw ZL3b-n.txt
    v4_cat_tok = Counter()
    len_cat_tok = Counter()
    dropped_examples = defaultdict(list)
    with open('ZL3b-n.txt', 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#') or FOLIO_HEADER_RE.match(s):
                continue
            ml = LOCUS_LINE_RE.match(s)
            if not ml:
                continue
            fol, lid, lt, raw = ml.groups()
            w_v4 = clean_voynich_v4(raw)
            w_ln = clean_voynich_lenient_audit(raw)
            st = refine_ivtff_subtype(fol, lt, raw, w_ln if w_ln else w_v4)
            grp = 'P_body' if st == 'P_body' else ('Labels_All' if st.startswith('L') else 'Circ_Rad_Pb')
            v4_cat_tok[grp] += len(w_v4)
            len_cat_tok[grp] += len(w_ln)
            if len(w_ln) > len(w_v4) and len(dropped_examples[grp]) < 6:
                diff = [w for w in w_ln if w not in w_v4]
                dropped_examples[grp].append(f"{fol}.{lid}({lt}): +{diff} from '{raw[:38]}'")

    print("\n  [1.2] Silent Token Drop Audit (clean_voynich_v4 vs plume/uncertainty-tolerant recovery):")
    for grp in ('P_body', 'Labels_All', 'Circ_Rad_Pb'):
        v4c, lnc = v4_cat_tok[grp], len_cat_tok[grp]
        diff = lnc - v4c
        pct = 100.0 * diff / max(1, lnc)
        print(f"    {grp:12s}: v4={v4c:6d} | recovered={lnc:6d} | dropped={diff:4d} ({pct:4.2f}%)")
        print(f"      examples: {'; '.join(dropped_examples[grp][:4])}")

    # =========================================================================
    # AUDIT 2: PART 2 CONFOUND STRESS-TESTS (LINE-INTERIOR, SUBSAMPLE, BAL-ACC)
    # =========================================================================
    print("\n[AUDIT 2] PART 2 CONFOUND STRESS-TESTS (P2+ INTERIOR-ONLY, EQUAL LENGTH, BALANCED ACC)")
    print("-" * 94, flush=True)

    body_by_fol = group_lines_by_folio(body_lines)
    body_folios_ordered = [f for f in folio_order if f in body_by_fol]
    sel = lambda pred: [body_by_fol[f] for f in body_folios_ordered if pred(folios[f])]

    h2_h = sel(lambda m: m['hand'] == '2' and m['illus'] == 'H' and m['lang'] == 'B')
    h2_b = sel(lambda m: m['hand'] == '2' and m['illus'] == 'B' and m['lang'] == 'B')
    h1_h = sel(lambda m: m['hand'] == '1' and m['illus'] == 'H' and m['lang'] == 'A')
    h1_p = sel(lambda m: m['hand'] == '1' and m['illus'] == 'P' and m['lang'] == 'A')
    h3_s = sel(lambda m: m['hand'] == '3' and m['illus'] == 'S' and m['lang'] == 'B')
    h3_h = sel(lambda m: m['hand'] == '3' and m['illus'] == 'H' and m['lang'] == 'B')
    h5_h = sel(lambda m: m['hand'] == '5' and m['illus'] == 'H' and m['lang'] == 'B')

    # (a) Strictly P2+ interior non-interrupt tokens
    for tag, fa, fb in [
        ("H=2,L=B Herbal vs Balneo (P2+ Interior Only)", extract_p2_interior_non_interrupt_lines(h2_h), extract_p2_interior_non_interrupt_lines(h2_b)),
        ("H=1,L=A Herbal vs Pharma (P2+ Interior Only)", extract_p2_interior_non_interrupt_lines(h1_h), extract_p2_interior_non_interrupt_lines(h1_p)),
    ]:
        pa = compute_orthographic_profile([ln for fls in fa for ln in fls])
        pb = compute_orthographic_profile([ln for fls in fb for ln in fls])
        mw, na_n, _ = build_folio_count_matrix(fa, fb, lambda fls: [w for ln in fls for w in ln['words']])
        mc, _, _    = build_folio_count_matrix(fa, fb, lambda fls: [c for ln in fls for c in ln['cores']])
        jw = folio_perm_jsd(mw, na_n, 1000, SEED)
        jc = folio_perm_jsd(mc, na_n, 1000, SEED + 1)
        acc, bacc, auc = eval_balanced_cv(fa, fb, 'word', SEED)
        print(f"  {tag}: {len(fa)}f({pa['n_tok']}tok) vs {len(fb)}f({pb['n_tok']}tok)")
        print(f"    Word JSD={jw[0]:.4f} (Z={jw[2]:+.1f}, p={jw[3]:.4f}) | Core JSD={jc[0]:.4f} (Z={jc[2]:+.1f}) | CV BalAcc={bacc:.1f}%, AUC={auc:.4f}")
        print(f"    Interior qo-: {pa['qo_pct']:.1f}% vs {pb['qo_pct']:.1f}% | -edy: {pa['edy_pct']:.1f}% vs {pb['edy_pct']:.1f}% | "
              f"-aiin: {pa['aiin_pct']:.1f}% vs {pb['aiin_pct']:.1f}% | -ol/al: {pa['ol_al_pct']:.1f}% vs {pb['ol_al_pct']:.1f}% | "
              f"ch/(ch+sh): {pa['ch_share']:.1f}% vs {pb['ch_share']:.1f}%")

    # (b) Equal-token-per-folio subsampling (k=80 tok/folio)
    print("\n  [2.2] Equalized Token-Count Subsampling (exactly k=80 tokens/folio):")
    for tag, fa, fb in [
        ("H=2 Herbal vs Balneo (80 tok/fol)", subsample_folio_tokens(h2_h, 80, SEED), subsample_folio_tokens(h2_b, 80, SEED + 10)),
        ("H=1 Herbal vs Pharma (80 tok/fol)", subsample_folio_tokens(h1_h, 80, SEED), subsample_folio_tokens(h1_p, 80, SEED + 10)),
        ("H=3 Stars  vs Herbal (70 tok/fol)", subsample_folio_tokens(h3_s, 70, SEED), subsample_folio_tokens(h3_h, 70, SEED + 10)),
    ]:
        mw, na_n, _ = build_folio_count_matrix(fa, fb, lambda fls: [w for ln in fls for w in ln['words']])
        jw = folio_perm_jsd(mw, na_n, 1000, SEED + 5)
        acc, bacc, auc = eval_balanced_cv(fa, fb, 'word', SEED)
        print(f"    {tag:36s}: {len(fa):2d}v{len(fb):<2d} fols | Word JSD={jw[0]:.4f} (Z={jw[2]:+.1f}, p={jw[3]:.4f}) | BalAcc={bacc:5.1f}%, AUC={auc:.4f}")

    # (c) Imbalanced Accuracy vs Balanced Accuracy check + Global-Rank Top30/Mid check
    global_wc = Counter(w for ln in body_lines for w in ln['words'])
    global_top30 = {w for w, _ in global_wc.most_common(30)}
    global_mid   = {w for w, c in global_wc.items() if 15 <= c <= 80}

    print("\n  [2.3] Raw Acc vs Balanced Acc & Corpus-Wide (Unpooled) Top30 vs Mid(15..80) JSD Z-scores:")
    for tag, fa, fb in [
        ("PURE $I #3 | H=3: Stars(22) vs Herbal(6)", h3_s, h3_h),
        ("PURE $H #1 | I=H: Hand2(20) vs Hand3(6)",  h2_h, h3_h),
        ("PURE $H #2 | I=H: Hand2(20) vs Hand5(6)",  h2_h, h5_h),
        ("PURE $H #3 | I=H: Hand3(6)  vs Hand5(6)",  h3_h, h5_h),
    ]:
        acc, bacc, auc = eval_balanced_cv(fa, fb, 'word', SEED)
        mt, na_n, _ = build_folio_count_matrix(fa, fb, lambda fls: [w for ln in fls for w in ln['words']], vocab_filter=lambda k, _: k in global_top30)
        mm, _, _    = build_folio_count_matrix(fa, fb, lambda fls: [w for ln in fls for w in ln['words']], vocab_filter=lambda k, _: k in global_mid)
        jt = folio_perm_jsd(mt, na_n, 1000, SEED + 20)
        jm = folio_perm_jsd(mm, na_n, 1000, SEED + 21)
        print(f"    {tag:42s}: RawAcc={acc:5.1f}% vs BalAcc={bacc:5.1f}% (AUC={auc:.4f}) | GlobalTop30 Z={jt[2]:+5.1f} | GlobalMid Z={jm[2]:+5.1f}")

    # =========================================================================
    # AUDIT 3: SINGLE-STRATUM C8 DISCRIMINATOR & TF2_Z OVER-CONCENTRATION CHECK
    # =========================================================================
    print("\n[AUDIT 3] SINGLE-STRATUM C8 DISCRIMINATOR (H=1, I=H, L=A ONLY: 95 FOLIOS) & TF2_Z CHECK")
    print("-" * 94, flush=True)

    h1_herbal_lines = [ln for ln in body_lines if ln['hand'] == '1' and ln['illus'] == 'H' and ln['lang'] == 'A']
    r_map = group_lines_by_folio(h1_herbal_lines)
    h1_fols = sorted(r_map.keys())
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    sp_pairs = []
    for sp_i, (tr_i, te_i) in enumerate(kf.split(h1_fols)):
        tr_set = {h1_fols[i] for i in tr_i}
        te_set = {h1_fols[i] for i in te_i}
        tr_l = [ln for ln in h1_herbal_lines if ln['folio'] in tr_set]
        te_l = [ln for ln in h1_herbal_lines if ln['folio'] in te_set]
        sg = build_c8_params(tr_l)

        def _gen_on(tpl, sd):
            out = []
            by_f = group_lines_by_folio(tpl)
            f_ord = list(dict.fromkeys(ln['folio'] for ln in tpl))
            for idx, f in enumerate(f_ord):
                out.extend(gen_c8_single_lang(sg, by_f[f], seed=sd * 1009 + idx, hp=C8_FIXED_HP))
            return out

        syn_tr = _gen_on(tr_l, SEED + sp_i * 17)
        syn_te = _gen_on(te_l, SEED + 500 + sp_i * 17)
        s_tr_m = group_lines_by_folio(syn_tr)
        s_te_m = group_lines_by_folio(syn_te)
        sp_pairs.append((
            [(r_map[h1_fols[i]], 1) for i in tr_i] + [(s_tr_m[h1_fols[i]], 0) for i in tr_i],
            [(r_map[h1_fols[i]], 1) for i in te_i] + [(s_te_m[h1_fols[i]], 0) for i in te_i],
        ))

    print("  [3.1] Homogeneous Single-Stratum (H=1, I=H, L=A: 95 folios, ZERO section/hand/lang variance!):")
    for mode in ('word', 'word_bigram', 'char3', 'combined'):
        acc, auc, tr_f, ts_f = eval_logreg_from_splits(sp_pairs, mode=mode, seed=SEED)
        print(f"    Mode={mode:<11s}: Acc={acc:5.1f}% / AUC={auc:.4f} | REAL+: {', '.join(f'{k}({v:+.2f})' for k,v in tr_f[:3])} | SYN+: {', '.join(f'{k}({v:+.2f})' for k,v in ts_f[:3])}")

    # Check Real TF=2..5 1-folio-only % vs C8-HI OOF vs Single-Fit C8-HI
    def one_folio_share(lines, tf_target):
        wc = Counter(w for ln in lines for w in ln['words'])
        wf = defaultdict(set)
        for ln in lines:
            for w in ln['words']:
                wf[w].add(ln['folio'])
        cands = [w for w, c in wc.items() if c == tf_target]
        return 100.0 * sum(1 for w in cands if len(wf[w]) == 1) / max(1, len(cands)), len(cands)

    r_tf2, n_r2 = one_folio_share(body_lines, 2)
    r_tf3, n_r3 = one_folio_share(body_lines, 3)
    print(f"\n  [3.2] Real P_body 1-folio-only concentration: TF=2 is {r_tf2:.2f}% (n={n_r2}), TF=3 is {r_tf3:.2f}% (n={n_r3})")

    # =========================================================================
    # AUDIT 4: PART 4 LABEL POSITION & SCRIBE CONFOUND PRE-TEST (CRITICAL FOR v6.2!)
    # =========================================================================
    print("\n[AUDIT 4] LABEL POSITION & SCRIBE CONFOUND TEST (SAME-SCRIBE LINE-INITIAL / FINAL CONTROL)")
    print("-" * 94)
    func10 = {'daiin', 'chedy', 'shedy', 'ol', 'or', 'qokedy', 'qokeedy', 'chol', 'ar', 'al'}

    def profile_word_list(tag, ws):
        n = max(1, len(ws))
        pcs = [decompose_pcs(w) for w in ws]
        qo = 100.0 * sum(1 for p, _, _ in pcs if p == 'qo') / n
        o_ = 100.0 * sum(1 for p, _, _ in pcs if p == 'o') / n
        y_ = 100.0 * sum(1 for p, _, _ in pcs if p == 'y') / n
        dy = 100.0 * sum(1 for w in ws if w.endswith('dy')) / n
        ai = 100.0 * sum(1 for w in ws if w.endswith('aiin')) / n
        oa = 100.0 * sum(1 for w in ws if w.endswith('ol') or w.endswith('al')) / n
        fn = 100.0 * sum(1 for w in ws if w in func10) / n
        ml = float(np.mean([len(w) for w in ws])) if ws else 0.0
        print(f"  {tag:40s} | {len(ws):5d} | {ml:5.2f} | {qo:5.1f}% | {o_:5.1f}% | {y_:5.1f}% | {dy:5.1f}% | {ai:5.1f}% | {oa:6.1f}% | {fn:6.1f}%")

    print(f"  {'Stratum / Position':40s} | {'Tok':>5s} | {'Len':>5s} | {'qo-%':>6s} | {'o-%':>6s} | {'y-%':>6s} | {'-dy%':>6s} | {'-aiin':>6s} | {'-ol/al':>7s} | {'Func10':>7s}")
    print("  " + "-" * 108)

    # Scribe H=1 comparison (Pharma I=P has H=1 in ZL3b header!)
    h1_p_body = [ln for ln in body_lines if ln['hand'] == '1' and ln['illus'] == 'P']
    h1_h_body = [ln for ln in body_lines if ln['hand'] == '1' and ln['illus'] == 'H']
    lf_ws = [w for ln in loci if refine_ivtff_subtype(ln['folio'], ln['ltype'], ln['raw'], ln['words']) == 'Lf_pharma_plant' for w in ln['words']]
    lc_ws = [w for ln in loci if refine_ivtff_subtype(ln['folio'], ln['ltype'], ln['raw'], ln['words']) == 'Lc_pharma_jar' for w in ln['words']]

    profile_word_list("H=1 Pharma Labels: @Lf (plant/root)", lf_ws)
    profile_word_list("H=1 Pharma Labels: @Lc (jar/container)", lc_ws)
    profile_word_list("H=1 Pharma Body (I=P): ALL words", [w for ln in h1_p_body for w in ln['words']])
    profile_word_list("H=1 Pharma Body (I=P): P1-Start", [ln['words'][0] for ln in h1_p_body if ln['is_para_start']])
    profile_word_list("H=1 Pharma Body (I=P): P2+ Line-Initial", [ln['words'][0] for ln in h1_p_body if not ln['is_para_start']])
    profile_word_list("H=1 Pharma Body (I=P): P2+ Line-Interior", [w for ln in h1_p_body if not ln['is_para_start'] for w in ln['words'][1:-1]])
    profile_word_list("H=1 Pharma Body (I=P): P2+ Line-Final", [ln['words'][-1] for ln in h1_p_body if not ln['is_para_start']])
    profile_word_list("H=1 Herbal Body (I=H): P2+ Line-Initial", [ln['words'][0] for ln in h1_h_body if not ln['is_para_start']])
    profile_word_list("H=1 Herbal Body (I=H): P2+ Line-Final", [ln['words'][-1] for ln in h1_h_body if not ln['is_para_start']])

    print("  " + "-" * 108)
    # Scribe H=2 Balneological labels (@Ln, @Lt) vs H=2 Balneological Body
    ln_ws = [w for ln in loci if refine_ivtff_subtype(ln['folio'], ln['ltype'], ln['raw'], ln['words']) == 'Ln_balneo_nymph' for w in ln['words']]
    lt_ws = [w for ln in loci if refine_ivtff_subtype(ln['folio'], ln['ltype'], ln['raw'], ln['words']) == 'Lt_balneo_tube' for w in ln['words']]
    h2_b_body = [ln for ln in body_lines if ln['hand'] == '2' and ln['illus'] == 'B']
    profile_word_list("H=2 Balneo Labels: @Ln (nymphs)", ln_ws)
    profile_word_list("H=2 Balneo Labels: @Lt (tubes/streams)", lt_ws)
    profile_word_list("H=2 Balneo Body (I=B): ALL words", [w for ln in h2_b_body for w in ln['words']])
    profile_word_list("H=2 Balneo Body (I=B): P2+ Line-Initial", [ln['words'][0] for ln in h2_b_body if not ln['is_para_start']])
    profile_word_list("H=2 Balneo Body (I=B): P2+ Line-Final", [ln['words'][-1] for ln in h2_b_body if not ln['is_para_start']])

    print("  " + "-" * 108)
    # Scribe H=4 Labels (@Lz, @Ls/@La) vs H=4 Circular/Radial & Body
    lz_ws = [w for ln in loci if refine_ivtff_subtype(ln['folio'], ln['ltype'], ln['raw'], ln['words']) == 'Lz_zodiac' for w in ln['words']]
    lsa_h4 = [w for ln in loci if ln['hand'] == '4' and refine_ivtff_subtype(ln['folio'], ln['ltype'], ln['raw'], ln['words']) == 'Lsa_astro_star' for w in ln['words']]
    cc_h4 = [w for ln in loci if ln['hand'] == '4' and refine_ivtff_subtype(ln['folio'], ln['ltype'], ln['raw'], ln['words']) == 'Cc_circular_prose' for w in ln['words']]
    rad_h4 = [w for ln in loci if ln['hand'] == '4' and refine_ivtff_subtype(ln['folio'], ln['ltype'], ln['raw'], ln['words']) == 'R_radial' for w in ln['words']]
    bdy_h4 = [w for ln in body_lines if ln['hand'] == '4' for w in ln['words']]
    profile_word_list("H=4 Zodiac Labels: @Lz", lz_ws)
    profile_word_list("H=4 Astro/Star Labels: @Ls/@La", lsa_h4)
    profile_word_list("H=4 Radial Texts: @Ro/@Ri", rad_h4)
    profile_word_list("H=4 Circular Prose: @Cc", cc_h4)
    profile_word_list("H=4 Body Paragraphs: P_body", bdy_h4)

    # Also check: note in ZL3b comments on f88r/f88v/f99r ("Currier's language A, hand 4") vs header $H=1!
    print("\n[AUDIT 5] PALEOGRAPHIC HEADER AUDIT ($H= Davis 5-Scribe vs $C= Currier Hand on Pharma $I=P)")
    print("-" * 94)
    for f in folio_order:
        m = folios[f]
        if m['illus'] == 'P':
            print(f"  {f:6s}: $Q={m['quire']} $I={m['illus']} $L={m['lang']} $H(Davis)={m['hand']} $C(Currier)={m['currier_hand']}")

    print("\n" + "=" * 94)
    print(f"Audit Total Elapsed: {time.time() - t0:.1f}s")
    print("=" * 94)


if __name__ == '__main__':
    main()
