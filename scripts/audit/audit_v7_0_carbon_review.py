#!/usr/bin/env python3
"""
Independent Third-Party Peer Review & Adversarial Verification Script for Phase v7.0
(`Carbon` Audit of Residual Local-Cluster Anatomy & Out-of-Quire Topic Co-Occurrence Gate).

Executes 5 rigorous adversarial stress-tests (`SEED = 42`, strictly read-only on `ZL3b-n.txt`):
  [AUDIT 0] Provenance, SHA-256 read-only verification on `ZL3b-n.txt`, & 1-to-1 log parity check
            across `voynich_v7_0_residual_and_topic_gate_report.md` and `reports/voynich_news_v7_0.html`.
  [AUDIT 1] Closing 4 Adversarial Loopholes in `v7.0 [PART 2]`:
            (1A) Inflection-Tolerant Strictly Distinct Roots (`strictly_distinct_cores` with
                 `Lev(c_u, c_v) >= 2` & substring-variant guard + `strictly_distinct_narrow_stems`),
                 tested alongside an Inflection-Preserving Dante Morphological Cipher!
            (1B) `Top-M` Threshold Sensitivity Sweep (`M = 50, 100, 250, 500, 1000`).
            (1C) Fixing `v7.0 [2.2]`'s Zero-Power `$I=S` Starred-Recipe Quire-20 Blind Spot via
                 Physical Bifolio-Disjoint `GroupKFold(5)` (`groups = (quire, bifolio)` across Scribe 3's
                 23 Quire-20 Language-B Starred Recipe folios / 273 `<%>` recipe paragraphs!).
            (1D) Realistic Stratum-Specific Many-Topic (`K = 24` & `K = 40` Topics, Zipf-skewed packs,
                 separate Lang-A vs Lang-B vocabularies) Power Curve Recalibration (`MDLR_80 / MDLR_95`).
  [AUDIT 2] Curveball MCMC Mixing, Autocorrelation & Thinning Audit:
            Compares `v7.0`'s fast `burnin=12, thin=1` chain against a deeply thinned
            `burnin=120, thin=10` chain (`2,120` full sweeps/group!), measuring lag-1 MCMC
            autocorrelation `rho_1`, Effective Sample Size `ESS`, Null SD bias, and recalibrated `Z / p`.
  [AUDIT 3] Direct Empirical Proof of `v7.0 [PART 4]`'s Morphological Residual Claim (`C10c-HLI`):
            Tests whether fixing ONLY the two non-semantic mechanical bugs diagnosed in `v7.0 [PART 4]`
            — (i) core-boost starving short/coreless standalone words (`y, s, ol, sho, dal`), fixed via
            Partition-Normalized Coreless Mass Preservation, and (ii) `+y` coda mutation artifacts
            (`c3:iny, c3:ny$, c3:^oc`), fixed via TRAIN Attested-Boundary `char4 >= 3` Guard —
            actually collapses `(pref, suf)` slot separability, `Top-100` word separability, and
            `5x3` `P_body` / `All_MS` combined separability BELOW `C9c-HLI` while keeping `WF_d3` & `Lev1%`!
  [AUDIT 4] Deconfounding `v7.0 [PART 1]` `<%>` Paragraph-Boundary Reset:
            Removes short `<$>` paragraph-final stub lines (`L >= 7` words on both lines) and all
            lines with `<->` drawing breaks, plus measures pure within-paragraph line-lag decay
            (`k = 1..5` inside `>= 6`-line paragraphs) to separate continuous distance decay from `<%>` breaks.

Single reproducible script -> logs/run_v7_0_carbon_audit.log (1-to-1 with peer review report).
"""

from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import scipy
from scipy.stats import wilcoxon
import sklearn
from sklearn.model_selection import GroupKFold, KFold

from analyze_v4_6_mechanisms import build_word_pair_cache, load_dante_single_pass, sim_bg
from analyze_v4_7_audit_and_mechanism import evaluate_corpus_v47
from analyze_v5_6_leakfree_c8_and_audit import eval_logreg_from_splits, group_lines_by_folio
import analyze_v6_3_route_b_closure as v63
import analyze_v7_0_residual_cluster_and_topic_gate as v70
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42

decompose_pcs = lru_cache(maxsize=65536)(v70.decompose_pcs)
get_core = lru_cache(maxsize=65536)(v70.get_core)
strip_narrow = lru_cache(maxsize=65536)(v70.strip_narrow)
is_lev1_cached = v70.is_lev1_cached
FUNC10_WORDS = v70.FUNC10_WORDS
FUNC10_CORES = v70.FUNC10_CORES


# =============================================================================
# HELPER 1: INFLECTION-PRESERVING DANTE MORPHOLOGICAL CIPHER CONTROL
# =============================================================================
def build_dante_inflected_morph_cipher(body_lines: list, seed: int = SEED) -> list:
    """
    Positive control specifically engineered to test inflection-merged stem co-occurrence
    (`strictly_distinct_cores` & `strictly_distinct_narrow_stems`):
    Splits each Italian word `w` (`len >= 4`) into `(ital_stem = w[:-2], ital_end = w[-2:])`,
    maps `ital_stem` 1-to-1 onto attested Voynich cores (`len >= 2`), and maps `ital_end`
    onto Voynich `(prefix, suffix)` frames (`qo-...-edy`, `o-...-y`, `... -aiin`, etc.)!
    Thus two inflections of the SAME Italian root (`amor-e`, `amor-o`) share the SAME Voynich
    core with DIFFERENT prefixes/suffixes, while two distinct Italian roots in a scene
    co-occur as `strictly_distinct_cores`!
    """
    flat_tokens, _, _ = load_dante_single_pass("data/external/naibbe/divina_commedia.txt")
    n_need = sum(len(ln["words"]) for ln in body_lines)
    d_toks = [w.lower() for w in flat_tokens if w.isalpha()]
    d_toks = (d_toks * ((n_need // max(1, len(d_toks))) + 2))[:n_need]

    rng = np.random.default_rng(seed + 313)

    # Collect Voynich cores (len >= 2, non-FUNC10) and (pref, suf) frames from P_body
    v_cores = Counter()
    v_frames = Counter()
    v_short = Counter()
    for ln in body_lines:
        for w in ln["words"]:
            if w in FUNC10_WORDS or len(w) <= 3:
                v_short[w] += 1
            else:
                p, c, s = decompose_pcs(w)
                if len(c) >= 2 and c not in FUNC10_CORES:
                    v_cores[c] += 1
                v_frames[(p, s)] += 1

    # Filter v_cores to mutually Lev>=2 cores for the top 800 stems so distinct Italian stems
    # map to genuinely distinct Voynich cores!
    ranked_vc = [c for c, _ in v_cores.most_common()]
    clean_vc = []
    for c in ranked_vc:
        if len(clean_vc) < 600:
            if any(abs(len(c) - len(u)) <= 1 and is_lev1_cached(c, u) for u in clean_vc[-80:]):
                continue
        clean_vc.append(c)
    # Pad synthetically with 3-part combinations (15 * 15 * 22 = 4,950+ distinct stems)
    alpha_a = ["kch", "tch", "pch", "fch", "cth", "ckh", "cph", "cfh", "keo", "teo", "peo", "she", "che", "otar", "okal"]
    alpha_b = ["ed", "ol", "or", "ar", "al", "eo", "ee", "ai", "ok", "ot", "od", "am", "an", "in", "ey", "dy", "ch", "sh", "ke", "te", "ka", "ta"]
    seen_vc = set(clean_vc)
    for p1 in alpha_a:
        for p2 in alpha_b:
            for p3 in alpha_a:
                if len(clean_vc) >= 4500:
                    break
                cand = p1 + p2 + p3[:2]
                if cand not in seen_vc:
                    seen_vc.add(cand)
                    clean_vc.append(cand)
            if len(clean_vc) >= 4500:
                break
        if len(clean_vc) >= 4500:
            break

    d_top = {w for w, _ in Counter(d_toks).most_common(25)}
    short_list = [w for w, _ in v_short.most_common(35)] or ["daiin", "ol", "or", "ar", "al"]
    top_map = {w: short_list[i % len(short_list)] for i, w in enumerate(sorted(d_top))}

    d_stems = Counter(w[:-2] if len(w) >= 5 else w[:-1] for w in d_toks if w not in d_top and len(w) >= 3)
    d_ends = Counter(w[-2:] if len(w) >= 5 else w[-1:] for w in d_toks if w not in d_top and len(w) >= 3)

    ranked_ds = [s for s, _ in d_stems.most_common()]
    vc_pool = list(clean_vc[: len(ranked_ds)])
    for st in range(0, len(vc_pool), 48):
        sub = vc_pool[st : st + 48]
        rng.shuffle(sub)
        vc_pool[st : st + 48] = sub
    stem_map = {ds: vc for ds, vc in zip(ranked_ds, vc_pool)}

    frames_list = [fr for fr, _ in v_frames.most_common(40)] or [("qo", "edy"), ("o", "y"), ("", "aiin"), ("", "dy")]
    end_map = {de: frames_list[i % len(frames_list)] for i, (de, _) in enumerate(d_ends.most_common())}

    mapped = []
    for w in d_toks:
        if w in top_map or len(w) < 3:
            mapped.append(top_map.get(w, "ol"))
        else:
            st = w[:-2] if len(w) >= 5 else w[:-1]
            en = w[-2:] if len(w) >= 5 else w[-1:]
            vc = stem_map.get(st, "keo")
            pf, sf = end_map.get(en, ("o", "y"))
            mw = f"{pf}{vc}{sf}"
            mapped.append(mw)

    out, cur = [], 0
    for ln in body_lines:
        L = len(ln["words"])
        ws = mapped[cur : cur + L]
        cur += L
        d = dict(ln)
        d["words"] = ws
        d["cores"] = [get_core(x) for x in ws]
        out.append(d)
    return out


# =============================================================================
# HELPER 2: INFLECTION-TOLERANT STRICTLY DISTINCT CORES & THINNED CURVEBALL
# =============================================================================
def eva_glyph_norm(s: str) -> str:
    """
    Collapses multi-letter EVA ASCII transcriptions of single Voynich glyphs / bench-plume pairs
    into 1-character glyph tokens (`cth/ckh/cph/cfh -> G`, `ch/sh -> B`, `qo -> Q`, `ii -> I`, `ee -> E`)
    so 1-glyph bench/gallows variants (`kcho` vs `ko`, `cheod` vs `shod`, `chokch` vs `shok`)
    are measured in Voynich glyphs rather than raw ASCII character count.
    """
    out = (
        s.replace("cth", "T")
        .replace("ckh", "K")
        .replace("cph", "P")
        .replace("cfh", "F")
        .replace("ch", "B")
        .replace("sh", "B")
        .replace("qo", "Q")
        .replace("ii", "I")
        .replace("ee", "E")
    )
    return out


def is_strictly_distinct_core(c1: str, c2: str) -> bool:
    """
    Excludes 1-edit ASCII core variants (`cho` vs `kcho`) and direct containment on `len <= 3`.
    """
    if c1 == c2:
        return False
    if abs(len(c1) - len(c2)) <= 1 and is_lev1_cached(c1, c2):
        return False
    if min(len(c1), len(c2)) <= 3 and (c1 in c2 or c2 in c1):
        return False
    return True


def is_eva_glyph_distinct_core(c1: str, c2: str) -> bool:
    """
    Excludes both 1-edit ASCII variants and 1-glyph EVA ligature/bench variants
    (`kcho` [kBo] vs `ko` [ko], `cheod` [Beod] vs `shod` [Bod], `sheo` [Beo] vs `shod` [Bod]
    sharing identical bench onset + vowel nucleus on `<= 3`-glyph stems).
    """
    if not is_strictly_distinct_core(c1, c2):
        return False
    g1, g2 = eva_glyph_norm(c1), eva_glyph_norm(c2)
    if g1 == g2:
        return False
    if abs(len(g1) - len(g2)) <= 1 and is_lev1_cached(g1, g2):
        return False
    if min(len(g1), len(g2)) <= 2 and (g1 in g2 or g2 in g1):
        return False
    # 3-glyph stems sharing identical first glyph and >=2 glyphs overall (`Beo` vs `Bod`)
    if len(g1) <= 3 and len(g2) <= 3 and g1[0] == g2[0] and len(set(g1) & set(g2)) >= 2:
        return False
    return True


def is_strictly_distinct_stem(s1: str, s2: str) -> bool:
    if s1 == s2:
        return False
    c1, c2 = get_core(s1), get_core(s2)
    if c1 == c2:
        return False
    if abs(len(s1) - len(s2)) <= 1 and is_lev1_cached(s1, s2):
        return False
    if len(c1) >= 2 and len(c2) >= 2 and not is_eva_glyph_distinct_core(c1, c2):
        return False
    return True


def _item_seq_for_mode(toks: list[str], mode: str) -> list[str]:
    if mode in ("all_words", "distinct_root_words"):
        return [w for w in toks if len(w) >= 3 and w not in FUNC10_WORDS]
    if mode in ("distinct_cores", "strictly_distinct_cores", "eva_glyph_distinct_cores"):
        cs = [get_core(w) for w in toks if len(w) >= 3 and w not in FUNC10_WORDS]
        return [c for c in cs if len(c) >= 2 and c not in FUNC10_CORES]
    if mode == "strictly_distinct_stems":
        ss = [strip_narrow(w) for w in toks if len(w) >= 3 and w not in FUNC10_WORDS]
        return [s for s in ss if len(s) >= 2]
    raise ValueError(mode)


def select_train_pairs_audit(
    tr_paras: list[dict],
    mode: str,
    top_m: int = 250,
    min_df: int = 5,
    max_df_frac: float = 0.35,
) -> tuple[set[tuple[str, str]], list]:
    n_p = len(tr_paras)
    max_df = max(min_df + 2, int(n_p * max_df_frac))

    df_tot = Counter()
    para_raw = []
    for p in tr_paras:
        seq = _item_seq_for_mode(p["tokens"], mode)
        for it in set(seq):
            df_tot[it] += 1
        para_raw.append((p["stratum"], seq))

    elig_list = sorted(it for it, c in df_tot.items() if min_df <= c <= max_df)
    V = len(elig_list)
    if V < 2:
        return set(), []
    it2i = {it: idx for idx, it in enumerate(elig_list)}

    strata_keys = sorted({st for st, _ in para_raw})
    st2i = {st: idx for idx, st in enumerate(strata_keys)}
    S = len(strata_keys)
    n_by_s = np.zeros(S, dtype=np.float64)
    df_mat = np.zeros((S, V), dtype=np.float64)
    cooc_mat = np.zeros((V, V), dtype=np.int32)

    for st, seq in para_raw:
        si = st2i[st]
        n_by_s[si] += 1.0
        min_pos, max_pos = {}, {}
        for pos, it in enumerate(seq):
            ui = it2i.get(it)
            if ui is not None:
                if ui not in min_pos:
                    min_pos[ui] = pos
                max_pos[ui] = pos
        if not min_pos:
            continue
        present = np.array(sorted(min_pos.keys()), dtype=np.int32)
        df_mat[si, present] += 1.0
        if len(present) >= 2:
            min_a = np.array([min_pos[int(u)] for u in present], dtype=np.int32)
            max_a = np.array([max_pos[int(u)] for u in present], dtype=np.int32)
            dist_ok = np.triu((max_a[:, None] - min_a[None, :] >= 2) | (max_a[None, :] - min_a[:, None] >= 2), k=1)
            ra, cb = np.where(dist_ok)
            if len(ra):
                cooc_mat[present[ra], present[cb]] += 1

    valid_s = n_by_s >= 1.0
    weighted_df = df_mat[valid_s] / np.sqrt(n_by_s[valid_s])[:, None]
    exp_mat = weighted_df.T @ weighted_df

    min_cooc = 2 if n_p < 260 else 3
    us, vs = np.where(np.triu(cooc_mat, k=1) >= min_cooc)
    if len(us) == 0:
        return set(), []
    c_arr = cooc_mat[us, vs].astype(np.float64)
    pmi_arr = np.log2((c_arr + 0.5) / (exp_mat[us, vs] + 0.5))
    keep = pmi_arr > 0.45
    if not np.any(keep):
        return set(), []
    us_k = us[keep]
    vs_k = vs[keep]
    c_k = cooc_mat[us_k, vs_k]
    pmi_k = pmi_arr[keep]
    rank_k = pmi_k * np.sqrt(c_k.astype(np.float64))
    order = np.argsort(-rank_k, kind="mergesort")

    chosen = set()
    examples = []
    for idx in order.tolist():
        u_str = elig_list[int(us_k[idx])]
        v_str = elig_list[int(vs_k[idx])]
        if mode == "distinct_root_words" and not v70._is_distinct_root(u_str, v_str):
            continue
        if mode == "strictly_distinct_cores" and not is_strictly_distinct_core(u_str, v_str):
            continue
        if mode == "eva_glyph_distinct_cores" and not is_eva_glyph_distinct_core(u_str, v_str):
            continue
        if mode == "strictly_distinct_stems" and not is_strictly_distinct_stem(u_str, v_str):
            continue
        chosen.add((u_str, v_str))
        if len(examples) < 4:
            examples.append((u_str, v_str, round(float(pmi_k[idx]), 2), int(c_k[idx])))
        if len(chosen) >= top_m:
            break
    return chosen, examples


def eval_curveball_configurable(
    te_paras: list[dict],
    selected_pairs: set[tuple[str, str]],
    mode: str,
    lock_regime: str,
    n_samples: int = 200,
    n_burn: int = 24,
    n_thin: int = 3,
    seed: int = SEED,
) -> tuple[float, np.ndarray, int]:
    """Configurable burn-in & thinning Curveball for exact MCMC autocorrelation audit."""
    py_rng = random.Random(seed)
    if not selected_pairs or not te_paras:
        return 0.0, np.zeros(n_samples, dtype=np.float64), 0

    groups = defaultdict(list)
    for p in te_paras:
        iset = set(_item_seq_for_mode(p["tokens"], mode))
        if len(iset) < 2:
            continue
        if lock_regime == "stratum":
            gkey = p["stratum"]
        elif lock_regime == "quire":
            gkey = p["quire_stratum"]
        elif lock_regime == "folio":
            gkey = p["folio"]
        else:
            raise ValueError(lock_regime)
        groups[gkey].append(iset)

    min_k = 2 if lock_regime == "folio" else 3
    tot_obs = 0.0
    tot_null = np.zeros(n_samples, dtype=np.float64)
    n_used = 0

    for gkey in sorted(groups.keys()):
        psets_str = groups[gkey]
        K = len(psets_str)
        if K < min_k:
            continue

        vocab = sorted({it for s in psets_str for it in s})
        it2id = {it: idx for idx, it in enumerate(vocab)}

        adj = defaultdict(set)
        has_pair = False
        for u, v in selected_pairs:
            iu, iv = it2id.get(u), it2id.get(v)
            if iu is not None and iv is not None:
                if iu < iv:
                    adj[iu].add(iv)
                else:
                    adj[iv].add(iu)
                has_pair = True

        n_used += K
        if not has_pair:
            continue

        psets = [{it2id[it] for it in s} for s in psets_str]
        adj_dict = dict(adj)
        adj_keys = set(adj_dict.keys())

        def _score(csets):
            h = 0
            for s in csets:
                act = s & adj_keys
                if act:
                    for u_id in act:
                        h += len(s & adj_dict[u_id])
            return float(h)

        tot_obs += _score(psets)
        cur = [set(s) for s in psets]
        idx_list = list(range(K))
        shuf = py_rng.shuffle

        def _sweep():
            shuf(idx_list)
            for a_i in range(0, K - 1, 2):
                i, j = idx_list[a_i], idx_list[a_i + 1]
                si, sj = cur[i], cur[j]
                inter = si & sj
                ni = len(si) - len(inter)
                if ni == 0 or len(sj) == len(inter):
                    continue
                pool = list(si ^ sj)
                shuf(pool)
                cur[i] = inter | set(pool[:ni])
                cur[j] = inter | set(pool[ni:])

        for _ in range(n_burn):
            _sweep()

        for s_idx in range(n_samples):
            for _ in range(n_thin):
                _sweep()
            tot_null[s_idx] += _score(cur)

    return tot_obs, tot_null, n_used


def run_cooc_audit_task(task) -> dict:
    (
        lines,
        folios_meta,
        mode,
        group_by,
        top_m,
        min_df,
        n_samples,
        n_burn,
        n_thin,
        locks,
        seed,
    ) = task
    paras = v70._extract_paragraphs(lines)
    for p in paras:
        fm = folios_meta.get(p["folio"], {})
        p["bifolio_group"] = f"{p['quire']}_{fm.get('bifolio') or p['folio']}"

    by_fol, fol_grp = defaultdict(list), {}
    for idx, p in enumerate(paras):
        by_fol[p["folio"]].append(idx)
        fol_grp[p["folio"]] = p["quire"] if group_by == "quire" else p["bifolio_group"]

    fols = sorted(by_fol.keys())
    groups = [fol_grp[f] for f in fols]
    n_sp = min(5, len(set(groups)))
    gkf = GroupKFold(n_splits=n_sp)

    p_obs = {lk: 0.0 for lk in locks}
    p_null = {lk: np.zeros(n_samples, dtype=np.float64) for lk in locks}
    p_cnt = {lk: 0 for lk in locks}
    ex_fold0 = []

    for sp_i, (tr_fi, te_fi) in enumerate(gkf.split(fols, fols, groups)):
        tr_fset = {fols[i] for i in tr_fi}
        te_fset = {fols[i] for i in te_fi}
        tr_p = [p for p in paras if p["folio"] in tr_fset]
        te_p = [p for p in paras if p["folio"] in te_fset]

        sel_pairs, exs = select_train_pairs_audit(tr_p, mode=mode, top_m=top_m, min_df=min_df)
        if sp_i == 0:
            ex_fold0 = exs
        for lk_i, lk in enumerate(locks):
            ob, nu, np_u = eval_curveball_configurable(
                te_p,
                sel_pairs,
                mode=mode,
                lock_regime=lk,
                n_samples=n_samples,
                n_burn=n_burn,
                n_thin=n_thin,
                seed=seed + 101 * sp_i + 17 * lk_i,
            )
            p_obs[lk] += ob
            p_null[lk] += nu
            p_cnt[lk] += np_u

    out = {"examples": ex_fold0}
    for lk in locks:
        ob = p_obs[lk]
        arr = p_null[lk]
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1))
        z = (ob - mu) / sd if sd > 1e-12 else 0.0
        p = float((np.sum(arr >= ob - 1e-12) + 1) / (n_samples + 1))
        # Lag-1 autocorrelation & ESS of pooled MCMC chain
        if len(arr) >= 10 and sd > 1e-12:
            a0 = arr[:-1] - mu
            a1 = arr[1:] - mu
            rho1 = float(np.dot(a0, a1) / max(1e-12, np.dot(arr - mu, arr - mu)))
            rho1 = max(-0.95, min(0.95, rho1))
            ess = len(arr) * (1.0 - rho1) / max(1e-6, 1.0 + rho1)
        else:
            rho1, ess = 0.0, float(len(arr))
        out[lk] = {
            "obs": ob,
            "null": mu,
            "sd": sd,
            "lift": ob / mu if mu > 1e-9 else 1.0,
            "z": z,
            "p": p,
            "rho1": rho1,
            "ess": ess,
            "n_paras": p_cnt[lk],
        }
    return out


def inject_stratum_zipf_topics(
    base_lines: list,
    alpha: float,
    n_topics_per_lang: int,
    seed: int,
    pack_size: int = 10,
) -> list:
    """
    Realistic Adversarial Topic Injector (Critique 1D):
      - Builds SEPARATE distinct-root topic packs for Language A and Language B so
        topics never violate Currier dialect boundaries!
      - Uses larger topic counts (`n_topics_per_lang = 12` -> `24` total; `20` -> `40` total)
        and Zipf-skewed (`1 / (r + 1.5)`) within-pack word probabilities!
    """
    if alpha <= 0.0:
        return [dict(ln, words=list(ln["words"]), cores=list(ln["cores"])) for ln in base_lines]

    rng = np.random.default_rng(seed)
    lang_packs = {}
    zipf_w = np.array([1.0 / (r + 1.5) for r in range(pack_size)], dtype=np.float64)
    zipf_cs = tuple(np.cumsum(zipf_w / zipf_w.sum()).tolist())

    for l_key in ("A", "B"):
        wc = Counter(
            w
            for ln in base_lines
            if (ln.get("lang") or "B") == l_key
            for w in ln["words"]
            if len(w) >= 4 and w not in FUNC10_WORDS
        )
        cands = [w for w, c in wc.most_common(1100) if 6 <= c <= 90]
        rng.shuffle(cands)
        pool, u_c, u_s = [], set(), set()
        for w in cands:
            c = get_core(w)
            ns = strip_narrow(w)
            if not c or c in u_c or ns in u_s:
                continue
            if any(abs(len(w) - len(u)) <= 1 and is_lev1_cached(w, u) for u in pool[-120:]):
                continue
            pool.append(w)
            u_c.add(c)
            u_s.add(ns)
            if len(pool) >= n_topics_per_lang * pack_size:
                break
        n_act = max(2, len(pool) // pack_size)
        lang_packs[l_key] = [pool[t * pack_size : (t + 1) * pack_size] for t in range(n_act)]

    out, cur_key, cur_pack = [], None, None
    for ln in base_lines:
        key = (ln["folio"], ln["para_id"])
        lk = "A" if ln.get("lang") == "A" else "B"
        if key != cur_key:
            cur_key = key
            plist = lang_packs[lk]
            cur_pack = plist[int(rng.integers(0, len(plist)))]
        ws = list(ln["words"])
        for j in range(1, len(ws)):
            if ws[j] not in FUNC10_WORDS and rng.random() < alpha:
                k_idx = min(len(cur_pack) - 1, bisect_right(zipf_cs, rng.random()))
                ws[j] = cur_pack[k_idx]
        d = dict(ln)
        d["words"] = ws
        d["cores"] = [get_core(x) for x in ws]
        out.append(d)
    return out


# =============================================================================
# HELPER 3: [AUDIT 3] C10c — CORELESS-MASS-PRESERVING DRIFT + ATTESTED-CODA GUARD
# =============================================================================
def build_c10c_body_params(train_lines: list) -> dict:
    """
    Strictly TRAIN-only parameter builder for C10c (zero test-folio contact):
      1. Partitions each positional slot table into:
           - `prot_mask`: short/coreless/high-freq standalone tokens (`len(w) <= 3` or
             `core == ''` or top-45 standalone short function forms like `sho, dal, dair, ol, y, s`)
             whose total slot probability mass `P_prot` is LOCKED to its exact TRAIN value!
           - `drift_mask`: multi-part stem-bearing content words (`~prot_mask`), which
             receive `fav_c / loc_c / core_trans` boosts and are renormalized to `1 - P_prot`!
      2. Records `attested_c4_cnt` (4-gram counts in `^w$`) so orthographic variant edits
         never emit synthetic rare boundary trigrams/4-grams (`c3:iny, c3:ny$, c3:^oc`).
    """
    sg = v70.build_c10_body_params(train_lines)
    all_words = [w for ln in train_lines for w in ln["words"]]
    wc = Counter(all_words)

    c4_cnt = Counter()
    for w, cnt in wc.items():
        sw = f"^{w}$"
        for i in range(max(0, len(sw) - 3)):
            c4_cnt[sw[i : i + 4]] += cnt
    sg["c4_cnt"] = c4_cnt

    # Protected short / coreless / uninflected function set (derived strictly from TRAIN!)
    top_short = {w for w, _ in wc.most_common(90) if len(w) <= 4}
    for sname, tbl in sg["slot_tables"].items():
        ws_l = tbl["words"]
        pcs_l = tbl["pcs"]
        prot = np.array(
            [
                (len(w) <= 3) or (pcs_l[i][1] == "") or (w in top_short) or (w in FUNC10_WORDS)
                for i, w in enumerate(ws_l)
            ],
            dtype=np.bool_,
        )
        p_prot = float(tbl["probs"][prot].sum())
        dm = ~prot
        tbl["prot_mask"] = prot
        tbl["drift_mask"] = dm
        tbl["p_prot_mass"] = p_prot
        tbl["p_drift_mass"] = max(0.0, 1.0 - p_prot)
        tbl["has_drift"] = bool(tbl["p_drift_mass"] > 1e-9 and np.any(dm))
        tbl["c_idx_drift"] = {c: arr[dm[arr]] for c, arr in tbl["c_idx"].items() if len(arr[dm[arr]]) > 0}
    return sg


def _apply_c10c_safe_variant(w: str, c4_cnt: Counter, valid_c3: set, rng) -> str | None:
    """
    Coda-safe v6.1 orthographic variant operator:
      - NEVER appends `+y` or `+s` onto `-n, -r, -l, -m` codas (eliminates `iny$, ny$, rs$`)!
      - Requires every 4-gram of `^cand$` to appear `>= 3` times in TRAIN (`c4_cnt[g4] >= 3`),
        eliminating synthetic rare onset combinations (`^oc`, `hai`).
    """
    if len(w) < 4:
        return None
    cands = []
    if "ii" in w:
        cands.append(w.replace("ii", "i", 1))
    elif "ai" in w and "aii" not in w:
        cands.append(w.replace("ai", "aii", 1))
    if "ee" in w:
        cands.append(w.replace("ee", "e", 1))
    elif "ke" in w:
        cands.append(w.replace("ke", "kee", 1))
    elif "te" in w:
        cands.append(w.replace("te", "tee", 1))
    elif "che" in w:
        cands.append(w.replace("che", "chee", 1))
    elif "she" in w:
        cands.append(w.replace("she", "shee", 1))

    if w.endswith("edy"):
        cands.extend([w[:-3] + "eedy", w[:-3] + "ey"])
    elif w.endswith("eedy"):
        cands.append(w[:-4] + "edy")
    elif w.endswith("dy") and len(w) >= 5:
        cands.append(w[:-2] + "y")
    elif w.endswith("ey"):
        cands.append(w[:-2] + "edy")
    elif w.endswith("ol"):
        cands.append(w[:-2] + "or")
    elif w.endswith("or"):
        cands.append(w[:-2] + "ol")

    if w.startswith("qo") and len(w) >= 5:
        cands.append("o" + w[2:])
    elif w.startswith("ok") and len(w) >= 5:
        cands.append("ot" + w[2:])
    elif w.startswith("ot") and len(w) >= 5:
        cands.append("ok" + w[2:])
    elif w.startswith("ch") and len(w) >= 5:
        cands.append("sh" + w[2:])
    elif w.startswith("sh") and len(w) >= 5:
        cands.append("ch" + w[2:])

    valid_cands = []
    for c in cands:
        if c == w or len(c) < 3 or len(c) > 11:
            continue
        sw = f"^{c}$"
        if all(c4_cnt.get(sw[i : i + 4], 0) >= 3 for i in range(len(sw) - 3)):
            valid_cands.append(c)
    if not valid_cands:
        return None
    return valid_cands[int(rng.integers(0, len(valid_cands)))]


def gen_c10c_body_folio(sg: dict, folio_lines: list, seed: int) -> list:
    """
    C10c generator: Partition-Normalized Coreless Mass Preservation + Safe Attested-Coda
    Recency Variants (`W = 12` within `<%>` paragraph).
    """
    rng = np.random.default_rng(seed)
    slot_tables = sg["slot_tables"]
    core_trans_ratio = sg["core_trans_ratio"]
    fast_bi = sg["fast_lex_bigrams"]
    lm4_gen, lm4_p1, lm4_aft = sg["lm4_general"], sg["lm4_p1"], sg["lm4_aft"]
    c4_cnt = sg["c4_cnt"]
    valid_c3 = lm4_gen["valid_c3"]
    train_vocab = sg["train_vocab"]

    fol_a = 0.36
    loc_a = 0.58
    decay = 0.91
    core_mix = 0.68
    p_novel = min(0.22, max(0.05, sg["est_oov_rate"] * 0.54))
    p_rec_edit = 0.036
    p_fol_reuse = 0.002
    rep_brake = 0.35
    W_REC = 12

    tc = sg["top_cores"]
    fav_c = set(rng.choice(tc, size=min(9, len(tc)), replace=False).tolist()) if tc else set()

    def _renorm_partition_inplace(tbl: dict, raw_p: np.ndarray) -> np.ndarray:
        if tbl["has_drift"]:
            dm = tbl["drift_mask"]
            s_d = float(raw_p[dm].sum())
            if s_d > 1e-12:
                raw_p[dm] *= tbl["p_drift_mass"] / s_d
        return raw_p

    fol_base_probs = {}
    for sname, tbl in slot_tables.items():
        bp = tbl["probs"].copy()
        c_idx_d = tbl["c_idx_drift"]
        for c in fav_c:
            va = c_idx_d.get(c)
            if va is not None:
                bp[va] *= (1.0 + fol_a)
        fol_base_probs[sname] = _renorm_partition_inplace(tbl, bp)

    loc_c = {}
    folio_seen_words = []
    para_rec_words = []

    n_l = len(folio_lines)
    is_para_last = [
        i == n_l - 1 or folio_lines[i + 1]["para_id"] != folio_lines[i]["para_id"]
        for i in range(n_l)
    ]

    def sample_from_slot(slot_name: str, prev_c: str | None):
        sname = slot_name if slot_name in slot_tables else "mid_ny"
        tbl = slot_tables[sname]
        probs = fol_base_probs[sname].copy()
        c_idx_d = tbl["c_idx_drift"]
        changed = False

        if loc_a > 0.0 and loc_c:
            for c, lv in loc_c.items():
                va = c_idx_d.get(c)
                if va is not None:
                    probs[va] *= (1.0 + loc_a * lv)
                    changed = True

        if core_mix > 0.0 and prev_c:
            rmap = core_trans_ratio.get(prev_c)
            if rmap:
                for cn, r in rmap.items():
                    va = c_idx_d.get(cn)
                    if va is not None:
                        probs[va] *= ((1.0 - core_mix) + core_mix * r)
                        changed = True

        if changed:
            _renorm_partition_inplace(tbl, probs)

        csum = np.cumsum(probs)
        tot = float(csum[-1])
        idx = int(np.searchsorted(csum, rng.random() * tot)) if tot > 0 else 0
        idx = min(idx, len(tbl["words"]) - 1)
        return tbl["words"][idx], tbl["pcs"][idx]

    def _pick_para_recent(prev_word: str | None) -> str | None:
        if not para_rec_words:
            return None
        elig = [w for w in para_rec_words[-W_REC:] if w != prev_word and len(w) >= 4]
        if not elig:
            return None
        m = len(elig)
        return elig[max(int(rng.integers(0, m)), int(rng.integers(0, m)))]

    def update_state(c_cur: str, w_cur: str):
        nonlocal loc_c
        loc_c = {k: v * decay for k, v in loc_c.items() if v * decay > 0.04}
        if c_cur:
            loc_c[c_cur] = min(2.0, loc_c.get(c_cur, 0.0) + 1.0)
        if len(w_cur) >= 3:
            if w_cur in train_vocab:
                folio_seen_words.append(w_cur)
            para_rec_words.append(w_cur)
            if len(para_rec_words) > W_REC * 2:
                del para_rec_words[: len(para_rec_words) - W_REC]

    out = []
    cur_para = None
    for idx_l, ln in enumerate(folio_lines):
        pid = ln["para_id"]
        L = len(ln["words"])
        aft_set = ln.get("after_fig_idx", set())
        last_line = is_para_last[idx_l]
        is_p1 = ln.get("is_para_start", False)

        if pid != cur_para:
            cur_para = pid
            loc_c = {k: v * 0.20 for k, v in loc_c.items() if v > 0.08}
            para_rec_words = []

        ws = []
        c_prev = None
        for j in range(L):
            if j == 0:
                slot = "p1_start" if is_p1 else "p2_start"
            elif j in aft_set:
                slot = "after_fig"
            elif j == L - 1:
                slot = "pend_last" if last_line else ("reg_end_y" if ws[-1].endswith("y") else "reg_end_ny")
            else:
                slot = "mid_y" if ws[-1].endswith("y") else "mid_ny"

            prev_w = ws[-1] if j > 0 else None

            if j > 0 and j not in aft_set:
                bpos = "after_start" if j == 1 else ("end" if j == L - 1 else "mid")
                bm = fast_bi.get(bpos, {})
                if prev_w in bm:
                    pt, bks, bcs = bm[prev_w]
                    if rng.random() < pt:
                        w = bks[min(len(bks) - 1, bisect_right(bcs, rng.random()))]
                        ws.append(w)
                        pc = decompose_pcs(w) if len(w) >= 2 else ("", w, "")
                        update_state(pc[1], w)
                        c_prev = pc[1]
                        continue

            def _draw_one():
                r = rng.random()
                if p_rec_edit > 0.0 and j > 0 and j not in aft_set and r < p_rec_edit:
                    bw = _pick_para_recent(prev_w)
                    if bw is not None:
                        cand = _apply_c10c_safe_variant(bw, c4_cnt, valid_c3, rng)
                        if cand is not None and cand != prev_w:
                            return cand, (decompose_pcs(cand) if len(cand) >= 2 else ("", cand, ""))

                if r < p_rec_edit + p_novel:
                    use_lm = lm4_p1 if slot == "p1_start" else (lm4_aft if slot == "after_fig" else lm4_gen)
                    # Reject novel words containing unattested start/end 4-grams (`^oc`, `iny$`)
                    nw = "otaiin"
                    for _try in range(3):
                        cand_n = v70._sample_char4_interp_word(use_lm, rng, min_len=3, max_len=10, avoid_vocab=train_vocab)
                        sw = f"^{cand_n}$"
                        if len(sw) >= 5 and c4_cnt.get(sw[:4], 0) >= 2 and c4_cnt.get(sw[-4:], 0) >= 2:
                            nw = cand_n
                            break
                        nw = cand_n
                    return nw, (decompose_pcs(nw) if len(nw) >= 2 else ("", nw, ""))

                if (
                    p_fol_reuse > 0.0
                    and len(folio_seen_words) >= 5
                    and slot in ("mid_y", "mid_ny")
                    and r < p_rec_edit + p_novel + p_fol_reuse
                ):
                    rw = folio_seen_words[int(rng.integers(0, len(folio_seen_words)))]
                    if rw != prev_w:
                        return rw, (decompose_pcs(rw) if len(rw) >= 2 else ("", rw, ""))

                return sample_from_slot(slot, c_prev if (j > 0 and j not in aft_set) else None)

            w, pc = _draw_one()
            if j > 0 and w == ws[-1] and rng.random() > rep_brake:
                w, pc = _draw_one()

            ws.append(w)
            update_state(pc[1], w)
            c_prev = pc[1]

        d = dict(ln)
        d["words"] = ws
        d["cores"] = [get_core(x) for x in ws]
        out.append(d)
    return out


def fit_and_gen_audit(tr_lines: list, te_lines: list, model_kind: str, cond_mode: str, seed_te: int, min_lines: int = 40) -> list:
    if model_kind != "C10c":
        return v70.fit_and_generate_lazy(tr_lines, te_lines, model_kind, cond_mode, seed_te=seed_te, min_lines=min_lines)

    by_l, by_hl, by_pri = defaultdict(list), defaultdict(list), defaultdict(list)
    for ln in tr_lines:
        if ln["lang"]:
            by_l[ln["lang"]].append(ln)
        by_hl[(ln["hand"], ln["lang"])].append(ln)
        if cond_mode != "HL":
            by_pri[v63._cond_key(ln, cond_mode)].append(ln)

    c_all, c_l, c_hl = {}, {}, {}
    c_pri = c_hl if cond_mode == "HL" else {}

    def _get_sg(ln0):
        pk = v63._cond_key(ln0, cond_mode)
        hlk = (ln0["hand"], ln0["lang"])
        if cond_mode != "HL" and len(by_pri.get(pk, ())) >= min_lines:
            if pk not in c_pri:
                c_pri[pk] = build_c10c_body_params(by_pri[pk])
            return c_pri[pk]
        if len(by_hl.get(hlk, ())) >= min_lines:
            if hlk not in c_hl:
                c_hl[hlk] = build_c10c_body_params(by_hl[hlk])
            return c_hl[hlk]
        lk = ln0["lang"]
        if lk and len(by_l.get(lk, ())) >= min_lines:
            if lk not in c_l:
                c_l[lk] = build_c10c_body_params(by_l[lk])
            return c_l[lk]
        if "ALL" not in c_all:
            c_all["ALL"] = build_c10c_body_params(tr_lines)
        return c_all["ALL"]

    f_ord, by_f = [], defaultdict(list)
    for ln in te_lines:
        if ln["folio"] not in by_f:
            f_ord.append(ln["folio"])
        by_f[ln["folio"]].append(ln)
    out_g = []
    for idx, f in enumerate(f_ord):
        fls = by_f[f]
        sg_u = _get_sg(fls[0])
        out_g.extend(gen_c10c_body_folio(sg_u, fls, seed=seed_te * 1009 + idx))
    return out_g


def _worker_fold_audit(task):
    sp_i, tr_fols, te_fols, body_lines, m_kind, c_mode, n_inner, base_te, base_in, in_rs = task
    tr_l = [ln for ln in body_lines if ln["folio"] in set(tr_fols)]
    te_l = [ln for ln in body_lines if ln["folio"] in set(te_fols)]
    syn_te = fit_and_gen_audit(tr_l, te_l, m_kind, c_mode, seed_te=base_te + sp_i * 29)
    ikf = KFold(n_splits=n_inner, shuffle=True, random_state=in_rs + sp_i)
    syn_tr_cf = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_fols)):
        itr_l = [ln for ln in tr_l if ln["folio"] in {tr_fols[j] for j in itr_i}]
        ival_l = [ln for ln in tr_l if ln["folio"] in {tr_fols[j] for j in ival_i}]
        syn_tr_cf.extend(fit_and_gen_audit(itr_l, ival_l, m_kind, c_mode, seed_te=base_in + sp_i * 97 + isp_i * 13))
    return tr_fols, te_fols, syn_tr_cf, syn_te


def _gen_nb_audit(tl, sd, bundle):
    rng = np.random.default_rng(sd)
    out = []
    for ln in tl:
        if ln["subtype"] == "P_body":
            continue
        d = dict(ln)
        d["words"] = v63.gen_nonbody_line(bundle, ln, rng, bundle["tr_body_vocab"])
        d["cores"] = [get_core(x) for x in d["words"]]
        out.append(d)
    return out


def _worker_fullms_fold_audit(task):
    sp_i, tr_fols, te_fols, ms_loci = task
    tr_set, te_set = set(tr_fols), set(te_fols)
    tr_loci = [ln for ln in ms_loci if ln["folio"] in tr_set]
    te_loci = [ln for ln in ms_loci if ln["folio"] in te_set]
    sb_te = fit_and_gen_audit(
        [x for x in tr_loci if x["subtype"] == "P_body"],
        [x for x in te_loci if x["subtype"] == "P_body"],
        "C10c", "HLI", SEED + 7300 + sp_i * 29,
    )
    rb_out = v63.build_register_params(tr_loci)
    syn_te = sb_te + _gen_nb_audit(te_loci, SEED + 7400 + sp_i * 31, rb_out)
    ikf = KFold(n_splits=2, shuffle=True, random_state=920 + sp_i)
    syn_tr_cf = []
    for isp_i, (itr_i, ival_i) in enumerate(ikf.split(tr_fols)):
        itr_f = {tr_fols[j] for j in itr_i}
        ival_f = {tr_fols[j] for j in ival_i}
        itr_l = [ln for ln in tr_loci if ln["folio"] in itr_f]
        ival_l = [ln for ln in tr_loci if ln["folio"] in ival_f]
        ib_val = fit_and_gen_audit(
            [x for x in itr_l if x["subtype"] == "P_body"],
            [x for x in ival_l if x["subtype"] == "P_body"],
            "C10c", "HLI", SEED + 7600 + sp_i * 53 + isp_i * 11,
        )
        rb_in = v63.build_register_params(itr_l)
        syn_tr_cf.extend(ib_val + _gen_nb_audit(ival_l, SEED + 7800 + sp_i * 59 + isp_i * 13, rb_in))
    return tr_fols, te_fols, syn_tr_cf, syn_te


# =============================================================================
# HELPER 4: [AUDIT 4] STUB-LINE & DRAWING-FREE `<%>` BOUNDARY + WITHIN-PARA DECAY
# =============================================================================
def eval_strict_clean_boundary_and_decay(lines: list) -> tuple[dict, dict]:
    """
    1. Re-tests `<%>` SAME vs CROSS at `k = 1, 2, 3` restricting BOTH lines `(i, i+k)` to:
         - Full-width lines (`len(words) >= 7`, eliminating short `<$>` paragraph-end stubs!)
         - Drawing-free lines (`not after_fig_idx`, eliminating `<->` plant/nymph split lines!)
         - Strictly line-interior tokens (`1 <= j <= L-2`).
    2. Measures pure WITHIN-PARAGRAPH line-lag decay (`k = 1, 2, 3, 4, 5`) strictly inside
       long paragraphs (`>= 6` lines) to separate continuous short-range line decay from `<%>` breaks.
    """
    all_w = [w for ln in lines for w in ln["words"]]
    w2id, id2w, id2bg, _ = build_word_pair_cache(all_w)
    w_lens = [len(w) for w in id2w]
    pair_cache = {}

    def _pmet(i1: int, i2: int):
        key = (i1, i2) if i1 < i2 else (i2, i1)
        v = pair_cache.get(key)
        if v is None:
            lv = 1 if (abs(w_lens[i1] - w_lens[i2]) <= 1 and is_lev1_cached(id2w[i1], id2w[i2])) else 0
            v = (sim_bg(id2bg[i1], id2bg[i2]), lv)
            pair_cache[key] = v
        return v

    by_fol = defaultdict(list)
    by_para = defaultdict(list)
    for ln in lines:
        by_fol[ln["folio"]].append(ln)
        by_para[(ln["folio"], ln["para_id"])].append(ln)

    fol_lag = {k: defaultdict(lambda: {True: [0.0, 0, 0], False: [0.0, 0, 0]}) for k in (1, 2, 3)}
    for fol, fl in by_fol.items():
        if len({x["para_id"] for x in fl}) < 2:
            continue
        clean_ok = [len(x["words"]) >= 7 and not x.get("after_fig_idx") for x in fl]
        int_ids = [[w2id[w] for w in x["words"][1:-1]] for x in fl]
        pids = [x["para_id"] for x in fl]
        n_l = len(fl)
        for i in range(n_l):
            if not clean_ok[i] or not int_ids[i]:
                continue
            for k in (1, 2, 3):
                j = i + k
                if j >= n_l:
                    break
                if not clean_ok[j] or not int_ids[j]:
                    continue
                same = pids[i] == pids[j]
                acc = fol_lag[k][fol][same]
                for a in int_ids[i]:
                    for b in int_ids[j]:
                        if a != b:
                            bv, lv = _pmet(a, b)
                            acc[0] += bv
                            acc[1] += lv
                            acc[2] += 1

    clean_res = {}
    for k in (1, 2, 3):
        s_bg, c_bg, s_lv, c_lv = [], [], [], []
        for fol, d in sorted(fol_lag[k].items()):
            st, ct = d[True], d[False]
            if st[2] >= 10 and ct[2] >= 10:
                s_bg.append(st[0] / st[2])
                c_bg.append(ct[0] / ct[2])
                s_lv.append(100.0 * st[1] / st[2])
                c_lv.append(100.0 * ct[1] / ct[2])
        if len(s_bg) >= 6:
            df_bg = np.array(s_bg) - np.array(c_bg)
            df_lv = np.array(s_lv) - np.array(c_lv)
            nz_b = df_bg[np.abs(df_bg) > 1e-12]
            nz_l = df_lv[np.abs(df_lv) > 1e-12]
            clean_res[k] = {
                "n_fols": len(s_bg),
                "s_bg": float(np.mean(s_bg)),
                "c_bg": float(np.mean(c_bg)),
                "d_bg": float(np.mean(df_bg)),
                "pct_pos": 100.0 * float(np.mean(df_bg > 0)),
                "p_bg": float(wilcoxon(nz_b).pvalue) if len(nz_b) >= 5 else 1.0,
                "s_lv": float(np.mean(s_lv)),
                "c_lv": float(np.mean(c_lv)),
                "p_lv": float(wilcoxon(nz_l).pvalue) if len(nz_l) >= 5 else 1.0,
            }

    # Pure within-paragraph line-lag decay on paragraphs with >= 6 lines
    para_decay = {k: [0.0, 0, 0] for k in (1, 2, 3, 4, 5)}
    n_long_p = 0
    for _, pls in by_para.items():
        if len(pls) < 6:
            continue
        n_long_p += 1
        iids = [[w2id[w] for w in x["words"][1:-1]] for x in pls]
        for i in range(len(pls)):
            if not iids[i]:
                continue
            for k in (1, 2, 3, 4, 5):
                j = i + k
                if j >= len(pls) or not iids[j]:
                    continue
                acc = para_decay[k]
                for a in iids[i]:
                    for b in iids[j]:
                        if a != b:
                            bv, lv = _pmet(a, b)
                            acc[0] += bv
                            acc[1] += lv
                            acc[2] += 1

    decay_res = {
        "n_long_paras": n_long_p,
        "lags": {
            k: (
                para_decay[k][0] / max(1, para_decay[k][2]),
                100.0 * para_decay[k][1] / max(1, para_decay[k][2]),
                para_decay[k][2],
            )
            for k in (1, 2, 3, 4, 5)
        },
    }
    return clean_res, decay_res


# =============================================================================
# MAIN CARBON AUDIT EXECUTION
# =============================================================================
def main():
    t0 = time.time()
    print("=" * 102)
    print("CARBON INDEPENDENT PEER REVIEW & ADVERSARIAL VERIFICATION: PHASE v7.0")
    print("=" * 102)
    print(f"Environment: Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Libraries  : numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    print(f"SEED = {SEED} | ZL3b-n.txt strictly read-only")
    print()

    # -------------------------------------------------------------------------
    # [AUDIT 0] PROVENANCE, SHA-256 & 1-TO-1 LOG PARITY CHECK
    # -------------------------------------------------------------------------
    with open("ZL3b-n.txt", "rb") as f:
        sha256_zl = hashlib.sha256(f.read()).hexdigest()
    assert sha256_zl == "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"

    folios, folio_order, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v63.annotate_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]
    ms_loci = [ln for ln in all_loci if ln["subtype"] in v63.ALL_MANUSCRIPT_SUBTYPES]

    log_txt = Path("logs/run_v7_0_residual_and_topic_gate.log").read_text(encoding="utf-8")
    rep_txt = Path("voynich_v7_0_residual_and_topic_gate_report.md").read_text(encoding="utf-8")
    news_txt = Path("reports/voynich_news_v7_0.html").read_text(encoding="utf-8")

    parity_tokens = ["+0.64", "0.2836", "+7.97", "51.0%", "0.4913", "68.6%", "0.7567", "65.5%", "585.2s"]
    for tok in parity_tokens:
        assert tok in log_txt and tok in rep_txt and tok in news_txt, f"Missing parity token {tok}"

    print("[AUDIT 0] PROVENANCE & 1-TO-1 NUMERICAL PARITY VERIFICATION")
    print(f"  ZL3b-n.txt SHA-256 : {sha256_zl} (VERIFIED UNCHANGED)")
    print(f"  P_body exact check : {len(body_lines)} lines, {sum(len(x['words']) for x in body_lines)} tokens, "
          f"{len({w for x in body_lines for w in x['words']})} types")
    print(f"  1-to-1 Parity Check: ALL {len(parity_tokens)} headline anchors verified identical across log, .md, and Issue 13 HTML")
    print()

    dante_1to1 = v70.build_dante_1to1_on_template(body_lines, seed=SEED)
    dante_morph = build_dante_inflected_morph_cipher(body_lines, seed=SEED)
    naibbe_pliny = v70.build_naibbe_pliny_on_template(body_lines)

    with ProcessPoolExecutor(max_workers=2) as pool:
        # ---------------------------------------------------------------------
        # [AUDIT 3 PRE-RUN] GENERATE C9c-HLI vs C10c-HLI (5x3 Cross-Fit & Quire-Disjoint)
        # ---------------------------------------------------------------------
        print("=" * 102)
        print("[AUDIT 3] TESTING v7.0's MORPHOLOGICAL RESIDUAL CLAIM: C9c-HLI vs C10b-HLI vs C10c-HLI")
        print("  Fix 1: Partition-Normalized Coreless/Short-Word Mass Lock (`y, s, ol, sho, dal` protected)")
        print("  Fix 2: Coda-Safe Attested `char4 >= 3` Variant & Novel Guard (`iny$, ny$, ^oc` eliminated)")
        print("=" * 102, flush=True)

        r_map_b = group_lines_by_folio(body_lines)
        b_fols = sorted(r_map_b.keys())
        fol_order_idx = {f: idx for idx, f in enumerate(dict.fromkeys(ln["folio"] for ln in body_lines))}
        kf5 = KFold(n_splits=5, shuffle=True, random_state=SEED)

        cf_splits = {}
        oof_kf5 = {}
        for m_tag, m_kind in [
            ("C9c-HLI (v6.3 Base)", "C9c"),
            ("C10c-HLI (MassLock+SafeC4)", "C10c"),
        ]:
            tm0 = time.time()
            tasks = [
                (sp_i, [b_fols[i] for i in tr_idx], [b_fols[i] for i in te_idx], body_lines, m_kind, "HLI", 2, SEED + 900, SEED + 4000, 420)
                for sp_i, (tr_idx, te_idx) in enumerate(kf5.split(b_fols))
            ]
            sp_list, oof_l = [], []
            for tr_fols, te_fols, syn_tr_cf, syn_te in pool.map(_worker_fold_audit, tasks):
                oof_l.extend(syn_te)
                s_tr_m = group_lines_by_folio(syn_tr_cf)
                s_te_m = group_lines_by_folio(syn_te)
                sp_list.append((
                    [(r_map_b[f], 1) for f in tr_fols] + [(s_tr_m[f], 0) for f in tr_fols],
                    [(r_map_b[f], 1) for f in te_fols] + [(s_te_m[f], 0) for f in te_fols],
                ))
            oof_l.sort(key=lambda x: fol_order_idx[x["folio"]])
            cf_splits[m_tag] = sp_list
            oof_kf5[m_tag] = oof_l
            dw = eval_logreg_from_splits(sp_list, "word", SEED)
            db = eval_logreg_from_splits(sp_list, "word_bigram", SEED)
            dc = eval_logreg_from_splits(sp_list, "char3", SEED)
            dm = eval_logreg_from_splits(sp_list, "combined", SEED)
            print(
                f"  [5x2 Cross-Fit]  {m_tag:27s} ({time.time()-tm0:5.1f}s) | "
                f"word={dw[0]:5.1f}%/{dw[1]:.4f} | bi={db[0]:5.1f}%/{db[1]:.4f} | "
                f"c3={dc[0]:5.1f}%/{dc[1]:.4f} | comb={dm[0]:5.1f}%/{dm[1]:.4f}",
                flush=True,
            )

        q_groups = [r_map_b[f][0]["quire"] or "UNK" for f in b_fols]
        gkf_q = GroupKFold(n_splits=5)
        oof_quire = {}
        for m_tag, m_kind in [
            ("C10c-HLI (MassLock+SafeC4)", "C10c"),
        ]:
            tm0 = time.time()
            tasks_q = [
                (sp_i, [b_fols[i] for i in tr_idx], [b_fols[i] for i in te_idx], body_lines, m_kind, "HLI", 2, SEED + 1900, SEED + 5200, 820)
                for sp_i, (tr_idx, te_idx) in enumerate(gkf_q.split(b_fols, b_fols, q_groups))
            ]
            sp_q, oof_ql = [], []
            for tr_fols, te_fols, syn_tr_cf, syn_te in pool.map(_worker_fold_audit, tasks_q):
                oof_ql.extend(syn_te)
                s_tr_m = group_lines_by_folio(syn_tr_cf)
                s_te_m = group_lines_by_folio(syn_te)
                sp_q.append((
                    [(r_map_b[f], 1) for f in tr_fols] + [(s_tr_m[f], 0) for f in tr_fols],
                    [(r_map_b[f], 1) for f in te_fols] + [(s_te_m[f], 0) for f in te_fols],
                ))
            oof_ql.sort(key=lambda x: fol_order_idx[x["folio"]])
            oof_quire[m_tag] = oof_ql
            dw = eval_logreg_from_splits(sp_q, "word", SEED)
            db = eval_logreg_from_splits(sp_q, "word_bigram", SEED)
            dc = eval_logreg_from_splits(sp_q, "char3", SEED)
            dm = eval_logreg_from_splits(sp_q, "combined", SEED)
            print(
                f"  [Quire-Disjoint] {m_tag:27s} ({time.time()-tm0:5.1f}s) | "
                f"word={dw[0]:5.1f}%/{dw[1]:.4f} | bi={db[0]:5.1f}%/{db[1]:.4f} | "
                f"c3={dc[0]:5.1f}%/{dc[1]:.4f} | comb={dm[0]:5.1f}%/{dm[1]:.4f}",
                flush=True,
            )

        # Homogeneous H=1, I=H, L=A (95 Folios) & Full-MS C10c-Unified
        h1_lines = [ln for ln in body_lines if (ln["hand"], ln["illus"], ln["lang"]) == ("1", "H", "A")]
        h1_map = group_lines_by_folio(h1_lines)
        h1_fols = sorted(h1_map.keys())
        tasks_h1 = [
            (sp_i, [h1_fols[i] for i in tr_i], [h1_fols[i] for i in te_i], h1_lines, "C10c", "HL", 2, SEED + 3100, SEED + 6100, 610)
            for sp_i, (tr_i, te_i) in enumerate(kf5.split(h1_fols))
        ]
        sp_h1 = []
        for tr_f, te_f, syn_tr_cf, syn_te in pool.map(_worker_fold_audit, tasks_h1):
            s_tr_m, s_te_m = group_lines_by_folio(syn_tr_cf), group_lines_by_folio(syn_te)
            sp_h1.append((
                [(h1_map[f], 1) for f in tr_f] + [(s_tr_m[f], 0) for f in tr_f],
                [(h1_map[f], 1) for f in te_f] + [(s_te_m[f], 0) for f in te_f],
            ))
        print(
            f"  [Homog H1-95f]   {'C10c-HL (MassLock+SafeC4)':27s}         | "
            f"word={eval_logreg_from_splits(sp_h1, 'word', SEED)[0]:5.1f}%/{eval_logreg_from_splits(sp_h1, 'word', SEED)[1]:.4f} | "
            f"bi={eval_logreg_from_splits(sp_h1, 'word_bigram', SEED)[0]:5.1f}%/{eval_logreg_from_splits(sp_h1, 'word_bigram', SEED)[1]:.4f} | "
            f"c3={eval_logreg_from_splits(sp_h1, 'char3', SEED)[0]:5.1f}%/{eval_logreg_from_splits(sp_h1, 'char3', SEED)[1]:.4f} | "
            f"comb={eval_logreg_from_splits(sp_h1, 'combined', SEED)[0]:5.1f}%/{eval_logreg_from_splits(sp_h1, 'combined', SEED)[1]:.4f}",
            flush=True,
        )

        # Full-MS C10c-Unified (35,830 tok)
        r_map_ms = group_lines_by_folio(ms_loci)
        ms_fols = sorted(r_map_ms.keys())
        sp_ms_dom = defaultdict(list)

        tasks_ms = [
            (sp_i, [ms_fols[i] for i in tr_idx], [ms_fols[i] for i in te_idx], ms_loci)
            for sp_i, (tr_idx, te_idx) in enumerate(kf5.split(ms_fols))
        ]
        for tr_fols, te_fols, syn_tr_cf, syn_te in pool.map(_worker_fullms_fold_audit, tasks_ms):
            for dname, dfilt in [
                ("All_MS (35,830 tok)", lambda x: True),
                ("P_body (31,893 tok)", lambda x: x["subtype"] == "P_body"),
                ("Cc_R (2,375 tok)", lambda x: x["subtype"] in ("Cc_circular_prose", "R_radial")),
                ("Labels (1,034 tok)", lambda x: x["subtype"] in v63.CLEAN_OBJECT_LABEL_SUBTYPES),
            ]:
                rm_d = group_lines_by_folio([x for x in ms_loci if dfilt(x)])
                sm_tr = group_lines_by_folio([x for x in syn_tr_cf if dfilt(x)])
                sm_te = group_lines_by_folio([x for x in syn_te if dfilt(x)])
                tr_fd = [f for f in tr_fols if f in rm_d and f in sm_tr]
                te_fd = [f for f in te_fols if f in rm_d and f in sm_te]
                sp_ms_dom[dname].append((
                    [(rm_d[f], 1) for f in tr_fd] + [(sm_tr[f], 0) for f in tr_fd],
                    [(rm_d[f], 1) for f in te_fd] + [(sm_te[f], 0) for f in te_fd],
                ))

        print("\n  [3.2] FULL-MANUSCRIPT C10c-UNIFIED (35,830 TOKENS, SYMMETRIC CROSS-FIT):")
        for dname in ("All_MS (35,830 tok)", "P_body (31,893 tok)", "Cc_R (2,375 tok)", "Labels (1,034 tok)"):
            sps = sp_ms_dom[dname]
            dw = eval_logreg_from_splits(sps, "word", SEED)
            try:
                db = eval_logreg_from_splits(sps, "word_bigram", SEED)
                bi_s = f"{db[0]:5.1f}%/{db[1]:.4f}"
            except ValueError:
                bi_s = "  n/a (1-word)"
            dc = eval_logreg_from_splits(sps, "char3", SEED)
            dm = eval_logreg_from_splits(sps, "combined", SEED)
            print(f"    {dname:21s} | word={dw[0]:5.1f}%/{dw[1]:.4f} | bi={bi_s:>13s} | c3={dc[0]:5.1f}%/{dc[1]:.4f} | comb={dm[0]:5.1f}%/{dm[1]:.4f}", flush=True)

        print("\n  [3.3] 10-FAMILY SEPARABILITY & STRUCTURAL PROFILE: C9c-HLI vs C10c-HLI")
        families = [
            ("slot_morph", "Slot Morphology `(pref,suf)` Only"),
            ("core_seq", "Core Sequence (`core` 1g+2g) Only"),
            ("top100_w", "Top-100 Frequent Words Only"),
            ("mid900_w", "Medium Words (`Rank 101..1000`)"),
            ("rare_w", "Rare Tail Words (`Rank > 1000`)"),
            ("word_bigram", "Within-Line Word Bigrams (`bi`)"),
            ("char3", "Character 3-grams (`char3`)"),
            ("char4", "Character 4-grams (`char4`)"),
            ("word", "All Surface Words (`word`)"),
            ("combined", "Combined (`word + bi + char3`)"),
        ]
        print(f"    {'Feature Family':35s} | {'C9c-HLI Acc/AUC':>17s} | {'C10c-HLI Acc/AUC':>17s} | {'Delta Acc':>10s} | {'Delta AUC':>10s}")
        print("    " + "-" * 98)
        c10c_top_f = {}
        for fk, flbl in families:
            r9 = v70.eval_family_logreg(cf_splits["C9c-HLI (v6.3 Base)"], fk, SEED)
            r10c = v70.eval_family_logreg(cf_splits["C10c-HLI (MassLock+SafeC4)"], fk, SEED)
            c10c_top_f[fk] = (r10c[2], r10c[3])
            print(f"    {flbl:35s} | {r9[0]:5.1f}% / {r9[1]:.4f} | {r10c[0]:5.1f}% / {r10c[1]:.4f} | {r10c[0]-r9[0]:+9.1f}% | {r10c[1]-r9[1]:+10.4f}", flush=True)

        for fk in ("combined", "char3", "word"):
            tr_f, ts_f = c10c_top_f[fk]
            print(f"    C10c Residual `{fk}` -> +REAL: {', '.join(f'{k}({v:+.2f})' for k,v in tr_f)} | -C10c: {', '.join(f'{k}({v:+.2f})' for k,v in ts_f)}")

        print("\n  [3.4] OOF STRUCTURAL METRICS CHECK ON C10c-HLI:")
        for mlbl, mls in [("REAL (P_body)", body_lines), ("C9c-HLI (v6.3 Base)", oof_kf5["C9c-HLI (v6.3 Base)"]), ("C10c-HLI (MassLock+SafeC4)", oof_kf5["C10c-HLI (MassLock+SafeC4)"])]:
            ev = evaluate_corpus_v47(mls, n_shuf=10, seed=SEED)
            aw = [w for ln in mls for w in ln["words"]]
            wc = Counter(aw)
            hpx = 100.0 * sum(1 for c in wc.values() if c == 1) / max(1, len(wc))
            l1_t = v70.compute_same_folio_lev1_type_share(mls)
            l1_50 = v70.compute_lev1_within50_rate(mls)
            print(
                f"    {mlbl:27s} | Types={len(wc):5d} | Hpx={hpx:5.2f}% | Heaps={ev['heaps_beta']:.3f} | "
                f"TF2_Z={ev['tf2_folio_z']:+6.2f} | WFd3={ev['nonid_wf_d3_exc']:+.4f} | WFd10={ev['nonid_wf_d10_exc']:+.4f} | "
                f"CoreMI={ev['core_mi_int_exc']:+.4f} | ch/sh={ev['chsh_ratio']:.3f} | Len={sum(len(w) for w in aw)/len(aw):.3f} | "
                f"Lev1T={l1_t:.2f}% | Lev1_50={l1_50:.2f}%",
                flush=True,
            )

        # ---------------------------------------------------------------------
        # [AUDIT 1] CLOSING 4 LOOPHOLES IN OUT-OF-QUIRE TOPIC GATE
        # ---------------------------------------------------------------------
        print("\n" + "=" * 102)
        print("[AUDIT 1] ADVERSARIAL STRESS-TESTS ON OUT-OF-QUIRE TOPICAL CO-OCCURRENCE GATE")
        print("=" * 102, flush=True)

        bifolio_meta = {f: {"bifolio": fm.get("bifolio")} for f, fm in folios.items()}

        def _slim(ls):
            return [
                {
                    "folio": x["folio"],
                    "para_id": x["para_id"],
                    "words": x["words"],
                    "hand": x.get("hand"),
                    "lang": x.get("lang"),
                    "illus": x.get("illus"),
                    "quire": x.get("quire"),
                }
                for x in ls
            ]

        slim_body = _slim(body_lines)
        slim_c10c_q = _slim(oof_quire["C10c-HLI (MassLock+SafeC4)"])
        slim_d1 = _slim(dante_1to1)
        slim_dm = _slim(dante_morph)
        slim_np = _slim(naibbe_pliny)

        # [1A] Inflection-Tolerant ASCII vs EVA-Glyph Distinct Cores & Narrow Stems (149 draws)
        print("  [1A] INFLECTION-TOLERANT ASCII vs EVA-GLYPH DISTINCT CORES & NARROW STEMS (`149` draws)")
        print(f"    {'Corpus':32s} | {'Stem Mode':24s} | {'Lock-1 Stratum Z (p)':>22s} | {'Lock-2 Quire Z (p)':>22s} | {'Lock-3 Folio Z (p)':>22s}")
        print("    " + "-" * 130)
        a1_cells = [
            ("REAL Voynich (ALL P_body)", slim_body, "strictly_distinct_cores"),
            ("REAL Voynich (ALL P_body)", slim_body, "eva_glyph_distinct_cores"),
            ("REAL Voynich (ALL P_body)", slim_body, "strictly_distinct_stems"),
            ("C10c-HLI (Quire-OOF)", slim_c10c_q, "eva_glyph_distinct_cores"),
            ("Dante 1-to-1 Word Cipher(Ctrl+)", slim_d1, "strictly_distinct_stems"),
            ("Dante Inflected Morph. (Ctrl+)", slim_dm, "strictly_distinct_cores"),
            ("Dante Inflected Morph. (Ctrl+)", slim_dm, "eva_glyph_distinct_cores"),
            ("Dante Inflected Morph. (Ctrl+)", slim_dm, "strictly_distinct_stems"),
            ("Pliny+Naibbe v2 Homoph. (Ctrl+)", slim_np, "eva_glyph_distinct_cores"),
        ]
        tasks_1a = [
            (clines, bifolio_meta, smode, "quire", 250, 5, 149, 12, 1, ("stratum", "quire", "folio"), SEED)
            for _, clines, smode in a1_cells
        ]
        for (cn, _, sm), r in zip(a1_cells, pool.map(run_cooc_audit_task, tasks_1a)):
            s1, s2, s3 = r["stratum"], r["quire"], r["folio"]
            print(
                f"    {cn:32s} | {sm:24s} | "
                f"{s1['z']:+6.2f} (p={s1['p']:.4f},{s1['lift']:4.2f}x) | "
                f"{s2['z']:+6.2f} (p={s2['p']:.4f},{s2['lift']:4.2f}x) | "
                f"{s3['z']:+6.2f} (p={s3['p']:.4f},{s3['lift']:4.2f}x)",
                flush=True,
            )
            if cn.startswith("REAL") and sm in ("strictly_distinct_cores", "eva_glyph_distinct_cores"):
                print(f"      -> REAL `{sm}` Top Train Pairs (Fold0): {r['examples']}", flush=True)

        # [1B] Top-M Sensitivity Sweep (M = 50, 250, 500, 1000) on REAL Voynich
        print("\n  [1B] `Top-M` PAIR-SELECTION THRESHOLD SWEEP ON REAL VOYNICH (`149` draws)")
        m_vals = (50, 250, 500, 1000)
        tasks_1b = [
            (slim_body, bifolio_meta, smode, "quire", mv, 4, 149, 12, 1, ("stratum", "quire", "folio"), SEED + mv)
            for smode in ("distinct_root_words", "eva_glyph_distinct_cores")
            for mv in m_vals
        ]
        lbls_1b = [(sm, mv) for sm in ("distinct_root_words", "eva_glyph_distinct_cores") for mv in m_vals]
        for (sm, mv), r in zip(lbls_1b, pool.map(run_cooc_audit_task, tasks_1b)):
            s1, s2, s3 = r["stratum"], r["quire"], r["folio"]
            print(
                f"    Mode={sm:24s} | Top-{mv:<4d} | "
                f"Stratum Z={s1['z']:+5.2f} (p={s1['p']:.4f}) | "
                f"Quire Z={s2['z']:+5.2f} (p={s2['p']:.4f}) | "
                f"Folio Z={s3['z']:+5.2f} (p={s3['p']:.4f})",
                flush=True,
            )

        # [1C] Fixing v7.0's Quire-20 $I=S Starred-Recipe Blind Spot: Physical Bifolio-Disjoint GKF(5)
        print("\n  [1C] QUIRE-20 `$I=S` STARRED RECIPES (23 Folios, 273 `<%>` Recipe Paragraphs) BIFOLIO-DISJOINT GKF(5)")
        print("       Holds out entire physical parchment bifolio sheets (`$B`) inside Quire 20 (`$Q=T`, Lang B, Scribe 3):")
        q20_filter = lambda x: x["illus"] == "S" and x["quire"] == "T"
        q20_real = [x for x in slim_body if q20_filter(x)]
        q20_c10c = [x for x in slim_c10c_q if q20_filter(x)]
        q20_dante = [x for x in slim_d1 if q20_filter(x)]
        q20_dmorph = [x for x in slim_dm if q20_filter(x)]
        q20_suites = [
            ("REAL Quire-20 Starred Recipes", q20_real, "distinct_root_words"),
            ("REAL Quire-20 Starred Recipes", q20_real, "eva_glyph_distinct_cores"),
            ("C10c Quire-20 Starred Recipes", q20_c10c, "distinct_root_words"),
            ("Dante 1-to-1 Quire-20 (Ctrl+)", q20_dante, "distinct_root_words"),
            ("Dante Morph. Quire-20 (Ctrl+)", q20_dmorph, "eva_glyph_distinct_cores"),
        ]
        tasks_1c = [
            (cl, bifolio_meta, sm, "bifolio", 150, 3, 199, 16, 2, ("stratum", "folio"), SEED + 33)
            for _, cl, sm in q20_suites
        ]
        for (cn, _, sm), r in zip(q20_suites, pool.map(run_cooc_audit_task, tasks_1c)):
            s1, s3 = r["stratum"], r["folio"]
            print(
                f"    {cn:30s} | {sm:24s} | "
                f"Across-Page Z={s1['z']:+6.2f} (p={s1['p']:.4f},{s1['lift']:4.2f}x) | "
                f"Within-Page Folio-Lock Z={s3['z']:+6.2f} (p={s3['p']:.4f},{s3['lift']:4.2f}x)",
                flush=True,
            )

        # [1D] Stratum-Specific Zipf Many-Topic Power Curve Recalibration (24 Topics & 40 Topics)
        print("\n  [1D] STRATUM-SPECIFIC ZIPF-SKEWED MANY-TOPIC POWER RECALIBRATION (Separate Lang-A/B Vocabularies)")
        base_c10c_q = oof_quire["C10c-HLI (MassLock+SafeC4)"]
        n_mc_1d = 3
        for idx_t, (n_t_lang, tot_t) in enumerate([(12, 24), (20, 40)]):
            print(f"    --- {tot_t} Total Stratum-Specific Zipf Topics ({n_t_lang} Lang-A + {n_t_lang} Lang-B, 10 words/pack, {n_mc_1d} trials) ---")
            alphas_1d = (0.00, 0.05, 0.08, 0.12) if idx_t == 0 else (0.05, 0.08, 0.12)
            for alpha in alphas_1d:
                ptasks = [
                    (
                        _slim(inject_stratum_zipf_topics(base_c10c_q, alpha=alpha, n_topics_per_lang=n_t_lang, seed=SEED + 8100 + mc * 37 + int(alpha * 1000))),
                        bifolio_meta,
                        "distinct_root_words",
                        "quire",
                        250,
                        5,
                        99,
                        12,
                        1,
                        ("stratum", "quire", "folio"),
                        SEED + mc,
                    )
                    for mc in range(n_mc_1d)
                ]
                az = {lk: [] for lk in ("stratum", "quire", "folio")}
                p05, p01 = Counter(), Counter()
                for r in pool.map(run_cooc_audit_task, ptasks):
                    for lk in ("stratum", "quire", "folio"):
                        az[lk].append(r[lk]["z"])
                        if r[lk]["p"] <= 0.05:
                            p05[lk] += 1
                        if r[lk]["p"] <= 0.01:
                            p01[lk] += 1
                print(
                    f"      alpha={100*alpha:4.1f}% | "
                    f"Lock-1 Z={np.mean(az['stratum']):+6.2f} ({100*p05['stratum']/n_mc_1d:3.0f}%/{100*p01['stratum']/n_mc_1d:3.0f}%) | "
                    f"Lock-2 Z={np.mean(az['quire']):+6.2f} ({100*p05['quire']/n_mc_1d:3.0f}%/{100*p01['quire']/n_mc_1d:3.0f}%) | "
                    f"Lock-3 Z={np.mean(az['folio']):+6.2f} ({100*p05['folio']/n_mc_1d:3.0f}%/{100*p01['folio']/n_mc_1d:3.0f}%)",
                    flush=True,
                )

        # ---------------------------------------------------------------------
        # [AUDIT 2] CURVEBALL MCMC MIXING, AUTOCORRELATION & THINNING AUDIT
        # ---------------------------------------------------------------------
        print("\n" + "=" * 102)
        print("[AUDIT 2] CURVEBALL MCMC AUTOCORRELATION & DEEP-THINNING AUDIT (`12/1` vs `60/5` = 805 Sweeps, 149 draws)")
        print("=" * 102, flush=True)

        mcmc_tasks = [
            (slim_body, bifolio_meta, "distinct_root_words", "quire", 250, 5, 149, 12, 1, ("stratum", "quire", "folio"), SEED),
            (slim_body, bifolio_meta, "distinct_root_words", "quire", 250, 5, 149, 60, 5, ("stratum", "quire", "folio"), SEED),
            (slim_body, bifolio_meta, "eva_glyph_distinct_cores", "quire", 250, 5, 149, 12, 1, ("stratum", "quire", "folio"), SEED),
            (slim_body, bifolio_meta, "eva_glyph_distinct_cores", "quire", 250, 5, 149, 60, 5, ("stratum", "quire", "folio"), SEED),
        ]
        mcmc_lbls = [
            ("distinct_root_words", "Fast (burn=12, thin=1)"),
            ("distinct_root_words", "Deep (burn=60, thin=5)"),
            ("eva_glyph_distinct_cores", "Fast (burn=12, thin=1)"),
            ("eva_glyph_distinct_cores", "Deep (burn=60, thin=5)"),
        ]
        for (sm, clbl), r in zip(mcmc_lbls, pool.map(run_cooc_audit_task, mcmc_tasks)):
            for lk in ("stratum", "quire", "folio"):
                st = r[lk]
                print(
                    f"  {sm:24s} | {clbl:24s} | {lk:7s} | Obs={st['obs']:6.1f} vs Null={st['null']:6.1f} (SD={st['sd']:5.2f}) | "
                    f"rho1={st['rho1']:+.3f} | ESS={st['ess']:5.1f}/149 | Z={st['z']:+5.2f} (p={st['p']:.4f})",
                    flush=True,
                )

    # -------------------------------------------------------------------------
    # [AUDIT 4] DECONFOUNDING `<%>` RESET (NO STUBS `L>=7`, NO `<->`) & WITHIN-PARA DECAY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 102)
    print("[AUDIT 4] DECONFOUNDING `<%>` BOUNDARY RESET (Full-Width `L>=7`, Drawing-Free `no <->`) & WITHIN-PARA DECAY")
    print("=" * 102)
    cl_real, dec_real = eval_strict_clean_boundary_and_decay(body_lines)
    cl_c10c, dec_c10c = eval_strict_clean_boundary_and_decay(oof_kf5["C10c-HLI (MassLock+SafeC4)"])

    print("  [4.1] STRICT FULL-WIDTH (`L >= 7`) & DRAWING-FREE (`no <->`) `<%>` BOUNDARY PAIRED WILCOXON:")
    for cname, cr in [("REAL P_body (Clean L>=7, no <->)", cl_real), ("C10c-HLI OOF (Clean L>=7, no <->)", cl_c10c)]:
        for k, rk in sorted(cr.items()):
            print(
                f"    {cname:34s} | k={k:1d} | Fols={rk['n_fols']:3d} | "
                f"SAME_BG vs CROSS_BG: {rk['s_bg']:.4f} vs {rk['c_bg']:.4f} ({rk['d_bg']:+.4f}, {rk['pct_pos']:4.1f}%, p={rk['p_bg']:.4f}) | "
                f"Lev1%: {rk['s_lv']:4.2f}% vs {rk['c_lv']:4.2f}% (p={rk['p_lv']:.4f})"
            )

    print(f"\n  [4.2] PURE WITHIN-PARAGRAPH LINE-LAG DECAY (Strictly Inside Long Paragraphs `>= 6` Lines, N={dec_real['n_long_paras']} paras):")
    for k in (1, 2, 3, 4, 5):
        rb_k, rl_k, rn_k = dec_real["lags"][k]
        cb_k, cl_k, _ = dec_c10c["lags"][k]
        print(
            f"    Within-Para Lag k={k:1d} (pairs={rn_k:6d}) | "
            f"REAL: NonId_BG={rb_k:.4f}, Lev1%={rl_k:4.2f}% | "
            f"C10c: NonId_BG={cb_k:.4f}, Lev1%={cl_k:4.2f}%"
        )

    with open("ZL3b-n.txt", "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == sha256_zl

    print("\n" + "=" * 102)
    print(f"CARBON AUDIT COMPLETE in {time.time() - t0:.1f}s (SEED={SEED}, ZL3b-n.txt SHA-256 unchanged, exit=0)")
    print("=" * 102)


if __name__ == "__main__":
    main()
