#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Complete IVTFF Parser for Phase v6 (v6.0 Foundation).

Parses EVERY folio header ($Q, $P, $F, $B, $I, $L, $H, $C, $X) and EVERY locus line
in ZL3b-n.txt (body paragraphs, bottom/marginal lines, pharma labels, zodiac labels,
other illustration labels, circular rings, and radial texts) with ZERO dropped loci.

Guarantees 100% exact backward compatibility with v4.3-v5.6 canonical tokenization:
  - Filtering category == 'P_body' yields the EXACT same 3,996 lines, 31,893 tokens,
    and 7,886 types as analyze_core_mi_anatomy.parse_corpus('ZL3b-n.txt').

Read-only on ZL3b-n.txt.
"""

import re
from collections import Counter, defaultdict

from analyze_core_mi_anatomy import clean_voynich_v4, get_core, parse_corpus
from benchmark_route_b_v2 import decompose_pcs

FOLIO_HEADER_RE = re.compile(r'^<([^>\.]+)>\s+<!(.*?)>')
LOCUS_LINE_RE = re.compile(r'^<([^>\.]+)\.([^,>]+),([^>]+)>\s+(.*)$')
META_KV_RE = re.compile(r'\$([A-Z])=([^\s>]+)')

# Human-readable labels for IVTFF $I illustration codes
ILLUS_NAMES = {
    'H': 'Herbal',
    'S': 'Stars/Recipes',
    'B': 'Balneological',
    'P': 'Pharmaceutical',
    'Z': 'Zodiac',
    'C': 'Cosmological',
    'A': 'Astronomical',
    'T': 'Text-only',
}


def classify_locus_type(ltype: str) -> str:
    """
    Classify IVTFF locus type tag (e.g. '@P0', '+P0', '&Lz', '@Lf', '@Cc', '@Ro', '+Pb')
    into canonical Phase v6 functional categories.
    """
    base = ltype[1:] if ltype and ltype[0] in '@+=*&~/' else ltype
    if base.startswith('Pb'):
        return 'Pb_bottom'
    if base.startswith('P'):
        return 'P_body'
    if base.startswith('Lf'):
        return 'Lf_pharma_label'
    if base.startswith('Lz'):
        return 'Lz_zodiac_label'
    if base.startswith('L'):
        return 'L_other_label'
    if base.startswith('C'):
        return 'C_circular'
    if base.startswith('R'):
        return 'R_radial'
    return f'OTHER_{base}'


def is_label_category(cat: str) -> bool:
    return cat in ('Lf_pharma_label', 'Lz_zodiac_label', 'L_other_label')


def is_circular_or_radial(cat: str) -> bool:
    return cat in ('C_circular', 'R_radial')


def parse_zl3b_complete(filepath: str = 'ZL3b-n.txt'):
    """
    Parse ZL3b-n.txt completely into:
      - folios: dict[folio_id -> metadata dict]
      - folio_order: list[folio_id] in physical manuscript order
      - loci: list[dict] for every non-empty locus line with >=1 cleaned EVA token
      - raw_locus_stats: dict tracking total parsed loci vs loci with 0 cleaned EVA tokens

    Each locus dict contains:
      folio, folio_idx, locus_id, ltype, pos_flag, category,
      para_id (body paragraph counter, identical to v4/v5 for P_body),
      is_para_start, is_para_end, has_star_marker,
      quire ($Q), illus ($I), lang ($L), hand ($H), currier_hand ($C),
      raw, words, cores, pcs
    """
    folios = {}
    folio_order = []
    loci = []

    para_idx = -1
    raw_locus_total = 0
    empty_token_loci = Counter()
    unmatched_lines = []

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith('#'):
                continue

            mf = FOLIO_HEADER_RE.match(s)
            if mf:
                folio = mf.group(1)
                meta_str = mf.group(2)
                kv = {k: v for k, v in META_KV_RE.findall(meta_str)}
                f_idx = len(folio_order)
                folio_order.append(folio)
                folios[folio] = {
                    'folio': folio,
                    'folio_idx': f_idx,
                    'quire': kv.get('Q'),
                    'page_in_quire': kv.get('P'),
                    'folio_num_code': kv.get('F'),
                    'bifolio': kv.get('B'),
                    'illus': kv.get('I'),
                    'lang': kv.get('L'),
                    'hand': kv.get('H'),
                    'currier_hand': kv.get('C'),
                    'extra': kv.get('X'),
                    'raw_meta': meta_str.strip(),
                }
                continue

            ml = LOCUS_LINE_RE.match(s)
            if not ml:
                unmatched_lines.append((line_no, s[:100]))
                continue

            raw_locus_total += 1
            folio, locus_id, ltype, raw = ml.groups()
            pos_flag = ltype[0] if ltype and ltype[0] in '@+=*&~/' else ''
            category = classify_locus_type(ltype)

            # Match analyze_core_mi_anatomy.py paragraph indexing exactly for P_body
            is_p_start = ('<%>' in raw)
            is_p_end = ('<$>' in raw)
            if category == 'P_body' and is_p_start:
                para_idx += 1

            ws = clean_voynich_v4(raw)
            if not ws:
                empty_token_loci[category] += 1
                continue

            meta = folios.get(folio, {})
            loci.append({
                'folio': folio,
                'folio_idx': meta.get('folio_idx', -1),
                'locus_id': locus_id,
                'ltype': ltype,
                'pos_flag': pos_flag,
                'category': category,
                'para_id': para_idx if category == 'P_body' else -1,
                'is_para_start': is_p_start,
                'is_para_end': is_p_end,
                'has_star_marker': (pos_flag in ('@', '*') and category == 'P_body'),
                'quire': meta.get('quire'),
                'illus': meta.get('illus'),
                'lang': meta.get('lang'),
                'hand': meta.get('hand'),
                'currier_hand': meta.get('currier_hand'),
                'raw': raw,
                'words': ws,
                'cores': [get_core(w) for w in ws],
                'pcs': [decompose_pcs(w) for w in ws],
            })

    stats = {
        'total_folios': len(folios),
        'raw_locus_total': raw_locus_total,
        'nonempty_loci': len(loci),
        'empty_token_loci': dict(empty_token_loci),
        'unmatched_lines': unmatched_lines,
    }
    return folios, folio_order, loci, stats


def verify_backward_compatibility(filepath: str = 'ZL3b-n.txt'):
    """Assert 1-to-1 identity between v6 P_body output and v4/v5 canonical parse_corpus."""
    folios, folio_order, loci, stats = parse_zl3b_complete(filepath)
    assert len(stats['unmatched_lines']) == 0, f"Unmatched lines: {stats['unmatched_lines'][:5]}"

    v6_body = [ln for ln in loci if ln['category'] == 'P_body']
    v4_body = parse_corpus(filepath)

    assert len(v6_body) == len(v4_body), f"Line count mismatch: {len(v6_body)} vs {len(v4_body)}"
    for i, (a, b) in enumerate(zip(v6_body, v4_body)):
        assert a['folio'] == b['folio'], f"Folio mismatch at {i}"
        assert a['para_id'] == b['para_id'], f"Para mismatch at {i}: {a['para_id']} vs {b['para_id']}"
        assert a['lang'] == b['lang'], f"Lang mismatch at {i}"
        # v4 regex only matched [0-9A-Z] and missed $H=@ (f115r); v6 preserves '@' faithfully
        assert (a['hand'] == b['hand']) or (a['hand'] == '@' and b['hand'] is None), \
            f"Hand mismatch at {i}: {a['hand']} vs {b['hand']}"
        assert a['words'] == b['words'], f"Words mismatch at {i}"
        assert a['cores'] == b['cores'], f"Cores mismatch at {i}"

    tok_cnt = sum(len(ln['words']) for ln in v6_body)
    type_cnt = len({w for ln in v6_body for w in ln['words']})
    assert len(v6_body) == 3996, f"Expected 3996 body lines, got {len(v6_body)}"
    assert tok_cnt == 31893, f"Expected 31893 body tokens, got {tok_cnt}"
    assert type_cnt == 7886, f"Expected 7886 body types, got {type_cnt}"
    return folios, folio_order, loci, stats


if __name__ == '__main__':
    folios, folio_order, loci, stats = verify_backward_compatibility('ZL3b-n.txt')
    print("OK: v6 complete parser 100% backward-compatible with v4/v5 P_body!")
    print(f"Folios: {stats['total_folios']} | Raw loci: {stats['raw_locus_total']} | "
          f"Non-empty loci: {stats['nonempty_loci']} | Unmatched: {len(stats['unmatched_lines'])}")
    by_cat_l = Counter(ln['category'] for ln in loci)
    by_cat_w = defaultdict(int)
    for ln in loci:
        by_cat_w[ln['category']] += len(ln['words'])
    for cat in sorted(by_cat_l):
        print(f"  {cat:18s}: {by_cat_l[cat]:5d} lines, {by_cat_w[cat]:6d} tokens")
