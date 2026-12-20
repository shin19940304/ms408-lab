#!/usr/bin/env python3
"""
Phase v8.4-r Supplement: Discriminator-Free Pure H3 (Inter-Quire Drift) Held-Out Cross-Entropy Test
on Scribe 1 (`112f, 9,758 tok`) and Scribe 2 (`45f, 9,707 tok`) — comparing Quire-Disjoint GKF(5)
vs Folio-Random KF(5) under identical 1-stratum `Compact-lambda` (`lam = 0.10`).
"""
from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path: _sys.path.insert(0, _p)


import hashlib
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
import time

from sklearn.model_selection import GroupKFold, KFold

from analyze_v5_6_leakfree_c8_and_audit import group_lines_by_folio
import analyze_v7_2_folio_frame_drift_and_closure as v72
import audit_v8_4_carbon_review as aud84
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    t0 = time.time()
    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256
    print("=" * 108)
    print("PHASE v8.4-r SUPPLEMENT: DISCRIMINATOR-FREE PURE H3 (GKF5 vs KF5 CROSS-ENTROPY ON S1 & S2)")
    print("=" * 108)
    print(f"ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")

    folios, _, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]

    for label, h_id, l_id in [("Scribe 1 (Lang A, 112f, 9,758t)", "1", "A"), ("Scribe 2 (Lang B, 45f, 9,707t)", "2", "B")]:
        slines = [ln for ln in body_lines if ln["hand"] == h_id and ln["lang"] == l_id]
        smap = group_lines_by_folio(slines)
        sfs = sorted(smap.keys())
        gkf = [(i, [sfs[j] for j in tr], [sfs[j] for j in te]) for i, (tr, te) in enumerate(GroupKFold(n_splits=5).split(sfs, groups=[smap[f][0]["quire"] for f in sfs]))]
        kf = [(i, [sfs[j] for j in tr], [sfs[j] for j in te]) for i, (tr, te) in enumerate(KFold(n_splits=5, shuffle=True, random_state=SEED).split(sfs))]
        r_gkf = aud84.eval_compact_smoothed_mdl(slines, gkf, (4493, 2186), lam=0.10, force_single_stratum=True)
        r_kf = aud84.eval_compact_smoothed_mdl(slines, kf, (4493, 2186), lam=0.10, force_single_stratum=True)
        print(f"\n  {label}:")
        for b in (4493, 2186):
            d_g, t_g = r_gkf[b]["data_bpt"], r_gkf[b]["total_bpt"]
            d_k, t_k = r_kf[b]["data_bpt"], r_kf[b]["total_bpt"]
            pct = 100.0 * (d_k - d_g) / d_g
            print(f"    Compact-Smooth(0.10) @{b:4d} | GKF data={d_g:.3f} (tot={t_g:.3f}) -> KF data={d_k:.3f} (tot={t_k:.3f}) | Delta_data={d_k-d_g:+.3f} b/t ({pct:+.2f}%)")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (UNCHANGED) | Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
