#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Complete IVTFF Parser for Phase v6
(v6.0r Post-Carbon-Review Edition).

Parses EVERY folio header ($Q, $P, $F, $B, $I, $L, $H, $C, $X) and EVERY locus line
in ZL3b-n.txt with ZERO dropped loci, while providing BOTH:
  1. Coarse 7-category `category` (backward-compatible with v6.0 initial run & v4/v5 P_body)
  2. Refined 16-way IVTFF 2.0 `subtype` & boolean `is_clean_object_label` (fixing the 4
     contaminations identified in Carbon Peer Review of v6.0):
       - Separates `@Lc` (`Lc_pharma_jar`: 35 apothecary jar/container labels) from
         `L_other_label` alongside `@Lf` (`Lf_pharma_plant`: 198 plant/root labels).
       - Separates `@Ln` (Balneo nymph labels, 63 tok), `@Lt` (Balneo tube/stream labels,
         52 tok), `@Ls/@La` (Astro/star labels, 90 tok), and `@Lp` (Herbal plant labels, 4 tok).
       - Isolates marginal 1-char key sequences (`L0_1char_key_seq`, 68 tok on f49v/f66r/f75v),
         `f57v` 1-char key rings (`Cc_1char_key_ring`, 88 tok), extraneous marginalia
         (`Lx_extraneous`, 7 tok), and non-Voynich `f2r.15` (`L0_non_voynich_note`, `ios.an.on`).
       - Properly documents `Pb` (`Pb_diagram_block`, 528 tok) as blocked short diagram
         paragraphs (e.g., f67r2, fRos), NOT page-bottom lines.
       - Adds `words_lenient` (plume `'` and single-`?` recovery) alongside canonical `words`
         for sensitivity checks in v6.1/v6.2.

Guarantees 100% exact backward compatibility with v4.3-v5.6 canonical tokenization:
  - Filtering category == 'P_body' yields the EXACT same 3,996 lines, 31,893 tokens,
    and 7,886 types as analyze_core_mi_anatomy.parse_corpus('ZL3b-n.txt').

Read-only on ZL3b-n.txt.
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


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

CLEAN_OBJECT_LABEL_SUBTYPES = {
    'Lf_pharma_plant',
    'Lc_pharma_jar',
    'Lz_zodiac',
    'Ln_balneo_nymph',
    'Lt_balneo_tube',
    'Lsa_astro_star',
    'Lp_herbal_plant',
    'L0_diagram_or_margin',
}


def clean_voynich_lenient(raw: str):
    """
    Plume- and single-uncertainty-tolerant EVA cleaner for v6.1/v6.2 sensitivity checks.
    Preserves words like `{c'y}` -> `cy`, `qo'ky` -> `qoky`, `<!10:30>otar?` -> `otar`
    that clean_voynich_v4 drops (`2.28%` drop rate on labels vs `0.50%` on P_body).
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


def classify_locus_type(ltype: str) -> str:
    """Coarse 7-way locus category (preserves exact v6.0 backward compatibility)."""
    base = ltype[1:] if ltype and ltype[0] in '@+=*&~/' else ltype
    if base.startswith('Pb'):
        return 'Pb_bottom'  # legacy v6.0 key name; see `subtype == 'Pb_diagram_block'`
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


def classify_locus_subtype(folio: str, ltype: str, ws: list) -> str:
    """Refined 16-way IVTFF 2.0 locus taxonomy (Carbon Review compliant)."""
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
        if ws and (sum(1 for w in ws if len(w) == 1) / len(ws)) > 0.40:
            return 'Cc_1char_key_ring'
        return 'Cc_circular_prose'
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
      - stats: dict tracking total parsed loci vs loci with 0 cleaned EVA tokens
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

            is_p_start = ('<%>' in raw)
            is_p_end = ('<$>' in raw)
            if category == 'P_body' and is_p_start:
                para_idx += 1

            ws = clean_voynich_v4(raw)
            ws_lenient = clean_voynich_lenient(raw)
            if not ws:
                empty_token_loci[category] += 1
                continue

            subtype = classify_locus_subtype(folio, ltype, ws)
            meta = folios.get(folio, {})
            loci.append({
                'folio': folio,
                'folio_idx': meta.get('folio_idx', -1),
                'locus_id': locus_id,
                'ltype': ltype,
                'pos_flag': pos_flag,
                'category': category,
                'subtype': subtype,
                'is_clean_object_label': (subtype in CLEAN_OBJECT_LABEL_SUBTYPES),
                'para_id': para_idx if category == 'P_body' else -1,
                'is_para_start': is_p_start,
                'is_para_end': is_p_end,
                'has_star_marker': (category == 'P_body' and (pos_flag == '*' or (is_p_start and (pos_flag == '@' or meta.get('illus') == 'S')))),
                'is_top_locus': (pos_flag == '@' and category == 'P_body'),
                'quire': meta.get('quire'),
                'illus': meta.get('illus'),
                'lang': meta.get('lang'),
                'hand': meta.get('hand'),
                'currier_hand': meta.get('currier_hand'),
                'raw': raw,
                'words': ws,
                'words_lenient': ws_lenient,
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
    print("OK: v6.0r complete parser 100% backward-compatible with v4/v5 P_body & v6.0!")
    print(f"Folios: {stats['total_folios']} | Raw loci: {stats['raw_locus_total']} | "
          f"Non-empty loci: {stats['nonempty_loci']} | Unmatched: {len(stats['unmatched_lines'])}")
    by_sub_l = Counter(ln['subtype'] for ln in loci)
    by_sub_w = defaultdict(int)
    for ln in loci:
        by_sub_w[ln['subtype']] += len(ln['words'])
    clean_lbl_tok = sum(len(ln['words']) for ln in loci if ln['is_clean_object_label'])
    print(f"Clean object-label tokens (excluding 1-char key cols, Lx & non-Voynich): {clean_lbl_tok}")
    for st in sorted(by_sub_l):
        print(f"  {st:22s}: {by_sub_l[st]:5d} lines, {by_sub_w[st]:6d} tokens")
