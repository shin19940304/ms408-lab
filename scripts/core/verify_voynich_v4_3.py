#!/usr/bin/env python3
"""
Voynich Manuscript (ZL3b-n.txt) Structural & Controlled Verification Script (v4.3)
Claude 第三者査読の全指摘（ch/sh 内訳および after1 vs line_start CMH を含む）を反映した単一実行スクリプト。

使い方:
    python verify_voynich_v4.py ZL3b-n.txt > run_v4.log
"""

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import sys
import re
import math
import random
import platform
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import scipy
from scipy.stats import fisher_exact, norm, binomtest
import statsmodels
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import mcnemar

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

FOLIO_RE = re.compile(r'^<([^>\.]+)>\s+<!(.*?)>')
LOCUS_RE = re.compile(r'^<([^>\.]+)\.(\d+),([^>]+)>\s+(.*)$')


def print_env_versions():
    print("=== [0] ENVIRONMENT & LIBRARY VERSIONS ===")
    print(f"  Python      : {platform.python_version()}")
    print(f"  numpy       : {np.__version__}")
    print(f"  pandas      : {pd.__version__}")
    print(f"  scipy       : {scipy.__version__}")
    print(f"  statsmodels : {statsmodels.__version__}")
    print(f"  random seed : {SEED}")


def clean_words(raw: str, drop_qmark: bool = True, split_comma: bool = False):
    t = re.sub(r'<!.*?>', '', raw)
    t = re.sub(r'<[^>]+>', ' ', t)
    t = re.sub(r'\[([^:\]]+):[^\]]*\]', r'\1', t)
    t = t.replace('{', '').replace('}', '')
    t = re.sub(r'@\d+;', '', t)
    t = t.replace('!', '').replace('%', '')
    t = t.replace(',', '.' if split_comma else '')
    toks = [w for w in re.split(r'[\.\s]+', t) if w and not re.match(r'^[\?\*!]+$', w)]
    if drop_qmark:
        toks = [w for w in toks if re.fullmatch(r'[a-z]+', w)]
    return toks


def fisher_or_ci(a, b, c, d):
    or_val, p_val = fisher_exact([[a, b], [c, d]])
    aa, bb, cc, dd = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if min(a, b, c, d) == 0 else (a, b, c, d)
    or_c = (aa * dd) / (bb * cc)
    se = math.sqrt(1/aa + 1/bb + 1/cc + 1/dd)
    ci_lo = math.exp(math.log(or_c) - 1.96 * se)
    ci_hi = math.exp(math.log(or_c) + 1.96 * se)
    return or_val, ci_lo, ci_hi, p_val


def cmh_test(df_sub, group_col, group_a, group_b, outcome_col, strata_col='folio'):
    num_or = den_or = 0.0
    sum_a = sum_ea = sum_va = 0.0
    p_sum = q_sum = s_sum = 0.0
    used_strata = 0
    tot_a = tot_b = pos_a = pos_b = 0

    for _, g in df_sub.groupby(strata_col):
        ga = g[g[group_col] == group_a]
        gb = g[g[group_col] == group_b]
        if len(ga) == 0 or len(gb) == 0:
            continue
        a = int(ga[outcome_col].sum())
        b = int(len(ga) - a)
        c = int(gb[outcome_col].sum())
        d = int(len(gb) - c)
        n = a + b + c + d
        tot_a += (a + b)
        tot_b += (c + d)
        pos_a += a
        pos_b += c
        if (a + c) == 0 or (b + d) == 0:
            continue
        used_strata += 1
        r_i = a * d / n
        s_i = b * c / n
        num_or += r_i
        den_or += s_i
        ea = (a + b) * (a + c) / n
        va = (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
        sum_a += a
        sum_ea += ea
        sum_va += va
        p_sum += (a + d) * r_i / n
        q_sum += (a + d) * s_i / n + (b + c) * r_i / n
        s_sum += (b + c) * s_i / n

    or_mh = num_or / den_or if den_or > 0 else float('inf')
    z = (abs(sum_a - sum_ea) - 0.5) / math.sqrt(sum_va) if sum_va > 0 else 0.0
    p_val = 2 * (1 - norm.cdf(z))
    if num_or > 0 and den_or > 0:
        var_ln = (p_sum / (2 * num_or ** 2)) + (q_sum / (2 * num_or * den_or)) + (s_sum / (2 * den_or ** 2))
        se_ln = math.sqrt(var_ln)
        ci_lo = math.exp(math.log(or_mh) - 1.96 * se_ln)
        ci_hi = math.exp(math.log(or_mh) + 1.96 * se_ln)
    else:
        ci_lo, ci_hi = float('nan'), float('nan')
    return {
        'n_a': tot_a, 'rate_a': pos_a / tot_a * 100 if tot_a else 0.0,
        'n_b': tot_b, 'rate_b': pos_b / tot_b * 100 if tot_b else 0.0,
        'strata': used_strata, 'OR': or_mh, 'CI_lo': ci_lo, 'CI_hi': ci_hi, 'Z': z, 'p': p_val
    }


def classify_kt(w: str) -> str:
    if w[0] in 'kt':
        return 'bare_kt'
    if w.startswith(('qok', 'qot')):
        return 'qo_kt'
    if w.startswith(('ok', 'ot', 'yk', 'yt')):
        return 'oy_kt'
    return 'other'


def classify_chsh(w: str):
    """ch/sh 系の分類: (type, prefix_char, stem)"""
    if w.startswith('ch'):
        return 'bare_chsh', '', 'ch'
    if w.startswith('sh'):
        return 'bare_chsh', '', 'sh'
    m = re.match(r'^([dyso])(ch|sh)', w)
    if m:
        return 'pref_chsh', m.group(1), m.group(2)
    return 'other', '', ''


def main(filepath: str):
    print_env_versions()

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    cnt_strict_nopb = 0
    cnt_keepq_nopb = 0
    cnt_keepq_allp = 0
    cnt_pb_only = 0

    folio_order = []
    folio_words = defaultdict(list)
    records = []
    paired_r1_r2 = []
    pairs_b = []

    cur_folio = None
    cur_meta = {}

    for raw_line in lines:
        s = raw_line.strip()
        if not s or s.startswith('#'):
            continue
        m_f = FOLIO_RE.match(s)
        if m_f:
            cur_folio = m_f.group(1)
            folio_order.append(cur_folio)
            meta = m_f.group(2)
            def gt(k):
                m = re.search(rf'\${k}=([A-Za-z0-9@]+)', meta)
                return m.group(1) if m else '?'
            cur_meta = {'Q': gt('Q'), 'B': gt('B'), 'I': gt('I'), 'L': gt('L'), 'H': gt('H')}
            continue

        m_l = LOCUS_RE.match(s)
        if not m_l:
            continue
        folio, num, ltype, raw = m_l.groups()
        if 'P' not in ltype:
            continue

        ws_keepq = clean_words(raw, drop_qmark=False, split_comma=False)
        cnt_keepq_allp += len(ws_keepq)
        if 'Pb' in ltype:
            cnt_pb_only += len(ws_keepq)
            continue

        cnt_keepq_nopb += len(ws_keepq)
        ws_strict = clean_words(raw, drop_qmark=True, split_comma=False)
        cnt_strict_nopb += len(ws_strict)
        folio_words[folio].extend(ws_strict)

        is_ps = '<%>' in raw
        is_pe = '<$>' in raw
        parts = raw.split('<->')
        part_ws = [clean_words(p, drop_qmark=True, split_comma=False) for p in parts]

        for p_idx, ws in enumerate(part_ws):
            if not ws:
                continue
            n_seg = len(ws)
            if p_idx > 0 and n_seg >= 2:
                paired_r1_r2.append((folio, cur_meta['H'], cur_meta['L'], ws[0], ws[1], n_seg))
            if cur_meta['L'] == 'B':
                for i in range(n_seg - 1):
                    pairs_b.append((ws[i], ws[i + 1]))

            for w_idx, w in enumerate(ws):
                is_ls = (p_idx == 0 and w_idx == 0)
                is_a1 = (p_idx > 0 and w_idx == 0)
                is_a2 = (p_idx > 0 and w_idx == 1)
                is_bi = (p_idx < len(part_ws) - 1 and w_idx == n_seg - 1)
                is_le = (p_idx == len(part_ws) - 1 and w_idx == n_seg - 1)

                if w_idx > 0:
                    prev_w = ws[w_idx - 1]
                elif p_idx > 0 and part_ws[p_idx - 1]:
                    prev_w = part_ws[p_idx - 1][-1]
                else:
                    prev_w = ''

                if is_ls:
                    pos = 'para_start' if is_ps else 'line_start'
                elif is_a1:
                    pos = 'after_img_1'
                elif is_bi:
                    pos = 'before_img'
                elif is_le:
                    pos = 'para_end' if is_pe else 'line_end'
                else:
                    pos = 'mid'

                kt = classify_kt(w)
                cs_type, cs_pref, cs_stem = classify_chsh(w)

                records.append({
                    'folio': folio, 'sec': cur_meta['I'], 'lang': cur_meta['L'], 'hand': cur_meta['H'],
                    'seg_len': n_seg, 'is_para_start': int(is_ps), 'pos': pos,
                    'is_after_img1': int(is_a1), 'is_after_img2': int(is_a2),
                    'word': w, 'w_len': len(w), 'prev_has': int(bool(prev_w)),
                    'prev_is_y': int(prev_w.endswith('y')) if prev_w else 0,
                    'kt_type': kt, 'is_kt_fam': int(kt != 'other'), 'is_oy_kt': int(kt == 'oy_kt'),
                    'chsh_type': cs_type, 'chsh_pref': cs_pref, 'chsh_stem': cs_stem,
                    'is_chsh_fam': int(cs_type != 'other'), 'is_pref_chsh': int(cs_type == 'pref_chsh'),
                    'is_ych_ysh': int(w.startswith(('ych', 'ysh'))),
                    'is_bare_gallows': int(w[0] in 'ktpf'),
                    'is_qo': int(w.startswith('qo')),
                    'is_yds': int(w[0] in 'yds'), 'is_y': int(w[0] == 'y'),
                    'is_ykyt': int(w.startswith(('yk', 'yt'))),
                    'is_okot': int(w.startswith(('ok', 'ot'))),
                    'end_d': int(w.endswith('d')), 'end_m': int(w.endswith('m')),
                })

    df = pd.DataFrame(records)
    all_words = df['word'].tolist()
    vocab_set = set(all_words)

    print("\n=== [1] PREPROCESSING AUDIT (v4: {} 括弧のみ除去) ===")
    print(f"  ① Strict canonical (Pb除外, 非純粋英字/?除外): {cnt_strict_nopb:,} 語")
    print(f"  ② Pb除外, ?保持                             : {cnt_keepq_nopb:,} 語")
    print(f"  ③ 全P (Pb={cnt_pb_only}語含む), ?保持       : {cnt_keepq_allp:,} 語")

    break_folios = set(df[df['is_after_img1'] == 1]['folio'])
    dfb = df[df['folio'].isin(break_folios)].copy()

    print(f"\n=== [2] CMH ページ固定効果統制 (対象={len(break_folios)}ページ, <->直後 n={dfb['is_after_img1'].sum()}) ===")
    for label, sub, g_a, g_b, out in [
        ("k/t系総割合 (after1 vs mid)", dfb[dfb['pos'].isin(['after_img_1', 'mid'])], 'after_img_1', 'mid', 'is_kt_fam'),
        ("k/t内 oy型置換 (after1 vs mid)", dfb[(dfb['pos'].isin(['after_img_1', 'mid'])) & (dfb['is_kt_fam'] == 1)], 'after_img_1', 'mid', 'is_oy_kt'),
        ("k/t内 oy型置換 (after1 vs line_start)", dfb[(dfb['pos'].isin(['after_img_1', 'line_start'])) & (dfb['is_kt_fam'] == 1)], 'after_img_1', 'line_start', 'is_oy_kt'),
        ("裸 k/t/p/f (after1 vs mid)", dfb[dfb['pos'].isin(['after_img_1', 'mid'])], 'after_img_1', 'mid', 'is_bare_gallows'),
        ("裸 k/t/p/f (after1 vs line_start)", dfb[dfb['pos'].isin(['after_img_1', 'line_start'])], 'after_img_1', 'line_start', 'is_bare_gallows'),
        ("[対照実験] ch/sh系総割合 (after1 vs mid)", dfb[dfb['pos'].isin(['after_img_1', 'mid'])], 'after_img_1', 'mid', 'is_chsh_fam'),
        ("[対照実験] ch/sh内 d/y/s/o付加 (after1 vs mid)", dfb[(dfb['pos'].isin(['after_img_1', 'mid'])) & (dfb['is_chsh_fam'] == 1)], 'after_img_1', 'mid', 'is_pref_chsh'),
        ("[対照実験] ch/sh内 d/y/s/o付加 (after1 vs line_start)", dfb[(dfb['pos'].isin(['after_img_1', 'line_start'])) & (dfb['is_chsh_fam'] == 1)], 'after_img_1', 'line_start', 'is_pref_chsh'),
    ]:
        r = cmh_test(sub, 'pos', g_a, g_b, out)
        print(f"  {label:<52}: {r['rate_a']:5.2f}%(n={r['n_a']}) vs {r['rate_b']:5.2f}%(n={r['n_b']}) | OR={r['OR']:.3f} [{r['CI_lo']:.3f}-{r['CI_hi']:.3f}], p={r['p']:.3e}")

    print("\n=== [2B] ch/sh 系 d/y/s/o 付加の詳細内訳 (全111ページ) ===")
    for pos_key, pos_lbl in [('mid', '行中'), ('after_img_1', '絵の直後'), ('line_start', '通常行頭')]:
        sub_all = dfb[dfb['pos'] == pos_key]
        sub_cs = sub_all[sub_all['is_chsh_fam'] == 1]
        n_cs = len(sub_cs)
        tot_pref = sub_cs['is_pref_chsh'].mean() * 100
        d_p = (sub_cs['chsh_pref'] == 'd').mean() * 100
        y_p = (sub_cs['chsh_pref'] == 'y').mean() * 100
        s_p = (sub_cs['chsh_pref'] == 's').mean() * 100
        o_p = (sub_cs['chsh_pref'] == 'o').mean() * 100
        ch_sub = sub_cs[sub_cs['chsh_stem'] == 'ch']
        sh_sub = sub_cs[sub_cs['chsh_stem'] == 'sh']
        ych_all = sub_all['is_ych_ysh'].mean() * 100
        print(
            f"  {pos_lbl:<6}: 付加計={tot_pref:5.1f}%(n={n_cs:4d}; d={d_p:4.1f}%, y={y_p:4.1f}%, s={s_p:4.1f}%, o={o_p:4.1f}%) | "
            f"ch={ch_sub['is_pref_chsh'].mean()*100:4.1f}%(n={len(ch_sub)}), sh={sh_sub['is_pref_chsh'].mean()*100:4.1f}%(n={len(sh_sub)}) | "
            f"全語比 ych/ysh={ych_all:.2f}%"
        )

    print("\n=== [3] 筆跡(Hand) × 言語(Lang) 別 層別検定 (after1 vs mid) ===")
    for (h, l), g in dfb[dfb['pos'].isin(['after_img_1', 'mid'])].groupby(['hand', 'lang']):
        ga = g[g['pos'] == 'after_img_1']
        gm = g[g['pos'] == 'mid']
        if len(ga) < 10:
            continue
        kt_or, kt_lo, kt_hi, kt_p = fisher_or_ci(int(ga['is_kt_fam'].sum()), int((ga['is_kt_fam']==0).sum()), int(gm['is_kt_fam'].sum()), int((gm['is_kt_fam']==0).sum()))
        ga_kt = ga[ga['is_kt_fam'] == 1]
        gm_kt = gm[gm['is_kt_fam'] == 1]
        oy_or, oy_lo, oy_hi, oy_p = fisher_or_ci(int(ga_kt['is_oy_kt'].sum()), int((ga_kt['is_oy_kt']==0).sum()), int(gm_kt['is_oy_kt'].sum()), int((gm_kt['is_oy_kt']==0).sum()))
        print(f"  Hand {h} / Lang {l} (n={len(ga)} vs {len(gm)}): k/t計={ga['is_kt_fam'].mean()*100:.1f}% vs {gm['is_kt_fam'].mean()*100:.1f}% (p={kt_p:.3f}) | oy型={ga_kt['is_oy_kt'].mean()*100:.1f}%(n={len(ga_kt)}) vs {gm_kt['is_oy_kt'].mean()*100:.1f}%(n={len(gm_kt)}), OR={oy_or:.2f} [{oy_lo:.2f}-{oy_hi:.2f}], p={oy_p:.3e}")

    print("\n=== [4] 直前語尾 (-y vs 非-y) 別 検定 (k/t系内 oy型, after1 vs mid) ===")
    for py_val, py_lbl in [(1, "直前 -y 終わり"), (0, "直前 非-y 終わり")]:
        sub = dfb[(dfb['pos'].isin(['after_img_1', 'mid'])) & (dfb['is_kt_fam'] == 1) & (dfb['prev_has'] == 1) & (dfb['prev_is_y'] == py_val)]
        ga = sub[sub['pos'] == 'after_img_1']
        gm = sub[sub['pos'] == 'mid']
        or_v, lo, hi, pv = fisher_or_ci(int(ga['is_oy_kt'].sum()), int((ga['is_oy_kt']==0).sum()), int(gm['is_oy_kt'].sum()), int((gm['is_oy_kt']==0).sum()))
        print(f"  {py_lbl}: after1={ga['is_oy_kt'].mean()*100:.1f}%(n={len(ga)}) vs mid={gm['is_oy_kt'].mean()*100:.1f}%(n={len(gm)}) | OR={or_v:.2f} [{lo:.2f}-{hi:.2f}], p={pv:.3e}")

    print("\n=== [5] 同時統制ロジスティック回帰 (交絡処理済み) ===")
    reg_a = dfb[(dfb['pos'].isin(['after_img_1', 'mid'])) & (dfb['is_kt_fam'] == 1) & (dfb['prev_has'] == 1)].copy()
    reg_a['pos_after_img'] = (reg_a['pos'] == 'after_img_1').astype(int)
    reg_a['lang_B'] = (reg_a['lang'] == 'B').astype(int)
    reg_a['hand_clean'] = reg_a['hand'].where(reg_a['hand'].isin(['1', '2', '3']), 'other')
    reg_a['is_right_1word'] = (reg_a['seg_len'] == 1).astype(int)
    mod_a = smf.logit('is_oy_kt ~ pos_after_img + prev_is_y + lang_B + C(hand_clean) + is_para_start + is_right_1word', data=reg_a).fit(disp=False)
    print(f"  [Model A: 直前語あり群 after1 vs mid] n={len(reg_a)}, Pseudo R2={mod_a.prsquared:.4f}")
    for v in ['pos_after_img', 'prev_is_y', 'lang_B', 'is_para_start', 'is_right_1word']:
        c, se, pv = mod_a.params[v], mod_a.bse[v], mod_a.pvalues[v]
        print(f"    {v:<16}: OR={math.exp(c):.2f} [{math.exp(c-1.96*se):.2f}-{math.exp(c+1.96*se):.2f}], p={pv:.3e}")

    reg_b = dfb[(dfb['pos'].isin(['after_img_1', 'line_start', 'mid'])) & (dfb['is_kt_fam'] == 1)].copy()
    reg_b['pos_after_img'] = (reg_b['pos'] == 'after_img_1').astype(int)
    reg_b['pos_line_start'] = (reg_b['pos'] == 'line_start').astype(int)
    reg_b['lang_B'] = (reg_b['lang'] == 'B').astype(int)
    reg_b['hand_clean'] = reg_b['hand'].where(reg_b['hand'].isin(['1', '2', '3']), 'other')
    mod_b = smf.logit('is_oy_kt ~ pos_after_img + pos_line_start + lang_B + C(hand_clean) + is_para_start', data=reg_b).fit(disp=False)
    print(f"  [Model B: 行頭比較 after1 vs line_start vs mid] n={len(reg_b)}, Pseudo R2={mod_b.prsquared:.4f}")
    for v in ['pos_after_img', 'pos_line_start', 'lang_B', 'is_para_start']:
        c, se, pv = mod_b.params[v], mod_b.bse[v], mod_b.pvalues[v]
        print(f"    {v:<16}: OR={math.exp(c):.2f} [{math.exp(c-1.96*se):.2f}-{math.exp(c+1.96*se):.2f}], p={pv:.3e}")

    print(f"\n=== [6] 右1語目 vs 右2語目 ペア比較 (n={len(paired_r1_r2)}) & 右2語目 vs 純粋行中 ===")
    mid_no_r2 = dfb[(dfb['pos'] == 'mid') & (dfb['is_after_img2'] == 0)]
    metrics = [
        ('y+d+s 語頭', lambda w: w[0] in 'yds', 'is_yds'),
        ('y- 語頭', lambda w: w[0] == 'y', 'is_y'),
        ('yk/yt 語頭', lambda w: w.startswith(('yk', 'yt')), 'is_ykyt'),
        ('ok/ot 語頭', lambda w: w.startswith(('ok', 'ot')), 'is_okot'),
        ('裸 k/t/p/f', lambda w: w[0] in 'ktpf', 'is_bare_gallows'),
        ('qo- 語頭', lambda w: w.startswith('qo'), 'is_qo'),
    ]
    for lbl, fn, col in metrics:
        a = sum(1 for _, _, _, w1, w2, _ in paired_r1_r2 if fn(w1) and fn(w2))
        b = sum(1 for _, _, _, w1, w2, _ in paired_r1_r2 if fn(w1) and not fn(w2))
        c = sum(1 for _, _, _, w1, w2, _ in paired_r1_r2 if not fn(w1) and fn(w2))
        d = sum(1 for _, _, _, w1, w2, _ in paired_r1_r2 if not fn(w1) and not fn(w2))
        r1 = (a + b) / len(paired_r1_r2) * 100
        r2 = (a + c) / len(paired_r1_r2) * 100
        p_mc = mcnemar([[a, b], [c, d]], exact=True).pvalue
        m_pos = int(mid_no_r2[col].sum())
        m_neg = int(len(mid_no_r2) - m_pos)
        _, _, _, p_fi = fisher_or_ci(a + c, b + d, m_pos, m_neg)
        print(f"  {lbl:<12}: r1={r1:5.2f}% -> r2={r2:5.2f}% (mid={m_pos/len(mid_no_r2)*100:5.2f}%, n_mid={len(mid_no_r2)}) | McNemar p={p_mc:.3e}, Fisher(r2 vs mid) p={p_fi:.3e}")

    for min_seg, tag in [(2, "右側2語以上"), (3, "右側3語以上限定")]:
        sub_p = [x for x in paired_r1_r2 if x[5] >= min_seg]
        r1_kt = [w1 for _, _, _, w1, _, _ in sub_p if classify_kt(w1) != 'other']
        r2_kt = [w2 for _, _, _, _, w2, _ in sub_p if classify_kt(w2) != 'other']
        mid_kt = mid_no_r2[mid_no_r2['is_kt_fam'] == 1]
        r1_oy = sum(classify_kt(w) == 'oy_kt' for w in r1_kt)
        r2_oy = sum(classify_kt(w) == 'oy_kt' for w in r2_kt)
        m_oy = int(mid_kt['is_oy_kt'].sum())
        _, _, _, p_fi = fisher_or_ci(r2_oy, len(r2_kt) - r2_oy, m_oy, len(mid_kt) - m_oy)
        print(f"  k/t内oy型 ({tag}, pairs={len(sub_p)}): r1={r1_oy/len(r1_kt)*100:.2f}%(n={len(r1_kt)}) -> r2={r2_oy/len(r2_kt)*100:.2f}%(n={len(r2_kt)}) | mid={m_oy/len(mid_kt)*100:.2f}%(n={len(mid_kt)}), Fisher(r2 vs mid) p={p_fi:.3e}")

    print("\n=== [7] -d 語の +y 実在率検定 (絵直前 vs 純粋行中) ===")
    bi_d = [w for w in dfb[(dfb['pos'] == 'before_img') & (dfb['end_d'] == 1)]['word'] if len(w) >= 2]
    md_d = [w for w in dfb[(dfb['pos'] == 'mid') & (dfb['end_d'] == 1)]['word'] if len(w) >= 2]
    bi_hit = sum((w + 'y') in vocab_set for w in bi_d)
    md_hit = sum((w + 'y') in vocab_set for w in md_d)
    _, _, _, p_dy = fisher_or_ci(bi_hit, len(bi_d) - bi_hit, md_hit, len(md_d) - md_hit)
    print(f"  絵直前: {bi_hit}/{len(bi_d)} ({bi_hit/max(1,len(bi_d))*100:.1f}%) vs 行中: {md_hit}/{len(md_d)} ({md_hit/max(1,len(md_d))*100:.1f}%), Fisher p={p_dy:.3f}")

    print("\n=== [8] Language B の qo- / o- 直前 -y 率検定 ===")
    base_y = sum(w1.endswith('y') for w1, _ in pairs_b) / len(pairs_b)
    print(f"  Language B 全体直前 -y 基準値: {base_y*100:.2f}% (n={len(pairs_b)})")
    stems = ['keedy', 'kedy', 'keey', 'kaiin', 'kain', 'kal', 'kar', 'tedy', 'teedy', 'taiin', 'tal', 'tar']
    qo_tot = qo_y = o_tot = o_y = 0
    for st in stems:
        q_ws = [w1 for w1, w2 in pairs_b if w2 == 'qo' + st]
        o_ws = [w1 for w1, w2 in pairs_b if w2 == 'o' + st]
        qy = sum(w.endswith('y') for w in q_ws)
        oy = sum(w.endswith('y') for w in o_ws)
        qo_tot += len(q_ws); qo_y += qy
        o_tot += len(o_ws); o_y += oy
        pq = binomtest(qy, len(q_ws), base_y).pvalue if q_ws else 1.0
        po = binomtest(oy, len(o_ws), base_y).pvalue if o_ws else 1.0
        print(f"    -{st:<6}: qo- {qy/max(1,len(q_ws))*100:5.1f}%(n={len(q_ws):3d}, p={pq:.2e}) | o- {oy/max(1,len(o_ws))*100:5.1f}%(n={len(o_ws):3d}, p={po:.2e})")
    print(f"  12語幹合算: qo- {qo_y/qo_tot*100:.1f}%(n={qo_tot}, p={binomtest(qo_y, qo_tot, base_y).pvalue:.2e}) | o- {o_y/o_tot*100:.1f}%(n={o_tot}, p={binomtest(o_y, o_tot, base_y).pvalue:.2e})")

    print("\n=== [9] TF=2 および TF>=3 の 1ページ限定語 (DF=1) 200回シャッフル期待値 ===")
    f_keys = [f for f in folio_order if folio_words[f]]
    f_lens = [len(folio_words[f]) for f in f_keys]
    def excl_counts(fd):
        tc, dfc = Counter(), Counter()
        for f, ws in fd.items():
            for w in ws: tc[w] += 1
            for w in set(ws): dfc[w] += 1
        e2 = sum(1 for w, c in tc.items() if c == 2 and dfc[w] == 1)
        e3 = sum(1 for w, c in tc.items() if c >= 3 and dfc[w] == 1)
        return e2, e3, sum(1 for c in tc.values() if c == 2)
    re2, re3, n_tf2 = excl_counts(folio_words)
    se2, se3 = [], []
    flat = [w for f in f_keys for w in folio_words[f]]
    for _ in range(200):
        wc = flat[:]
        random.shuffle(wc)
        sd, idx = {}, 0
        for f, ln in zip(f_keys, f_lens):
            sd[f] = wc[idx:idx + ln]; idx += ln
        a, b, _ = excl_counts(sd)
        se2.append(a); se3.append(b)
    print(f"  TF==2 (n={n_tf2}種): 実測 DF=1 = {re2}語 vs 期待値 {np.mean(se2):.2f} +/- {np.std(se2):.2f} (Z={(re2-np.mean(se2))/np.std(se2):+.1f}sigma)")
    print(f"  TF>=3             : 実測 DF=1 = {re3}語 vs 期待値 {np.mean(se3):.2f} +/- {np.std(se3):.2f} (P(0語)={sum(x==0 for x in se3)/len(se3)*100:.1f}%)")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python verify_voynich_v4.py ZL3b-n.txt")
        sys.exit(1)
    main(sys.argv[1])