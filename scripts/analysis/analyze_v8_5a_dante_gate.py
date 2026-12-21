#!/usr/bin/env python3
"""
Phase v8.5 Block A-Gate: Natural-Language Gate Verification on Clean Dante Italian
(204 folios, 31,893 tokens, single-author metadata, Italian-native decomposition)
under 3-seed Quire-Disjoint GKF(5) for the unified `Compact-DM-Smooth` model (`K=6, alpha_w=200`).

Determinism: SEED = 42, PYTHONHASHSEED = 42, single-thread BLAS, 2 CPUs (< 120s).
ZL3b-n.txt is strictly read-only (pre/post SHA-256 asserted).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
for _d in ("core", "analysis", "audit", "newspaper"):
    _p = str(_Path(__file__).resolve().parents[1] / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import sklearn

from analyze_v5_6_leakfree_c8_and_audit import group_lines_by_folio
import analyze_v7_2_folio_frame_drift_and_closure as v72
import analyze_v8_4a_s1_residual as a84
import analyze_v8_5a_folio_dispersion as a85
import audit_v8_2_carbon_review as a82
import audit_v8_3a_carbon_review as a83
import compact_dm_smooth as cdm
from voynich_parser_v6 import verify_backward_compatibility

SEED = 42
EXPECTED_SHA256 = "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc"
THREE_SEEDS_GKF = a82.THREE_SEEDS_GKF


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    t0 = time.time()
    print("=" * 100)
    print("Phase v8.5 Block A-Gate: Clean Dante Italian (204f, 3-Seed GKF(5), It-native)")
    print("=" * 100)
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | SciPy {scipy.__version__} | scikit-learn {sklearn.__version__}")
    print(f"SEED = {SEED} | PYTHONHASHSEED = {os.environ.get('PYTHONHASHSEED')} | BLAS threads = {os.environ.get('OMP_NUM_THREADS')}")

    sha_pre = sha256_file("ZL3b-n.txt")
    assert sha_pre == EXPECTED_SHA256
    print(f"ZL3b-n.txt SHA-256 (Pre) : {sha_pre} (VERIFIED READ-ONLY)")

    folios, _, all_loci, _ = verify_backward_compatibility("ZL3b-n.txt")
    v72.annotate_before_and_after_fig(all_loci)
    body_lines = [ln for ln in all_loci if ln["subtype"] == "P_body"]

    dante_lines, dr_map, _, dgkf_folds_raw, n_df, n_dt = a83.build_clean_nl_corpus(
        "data/external/naibbe/divina_commedia.txt", body_lines, "I"
    )
    dgkf_folds = [(tr_f, te_f) for _, tr_f, te_f in dgkf_folds_raw]
    print(f"Clean Dante Italian : {n_df} folios, {n_dt} tokens (single-author metadata)")

    dante_cfgs = [
        ("A3_unif_K6_w200", 6, cdm.CompactDMSmoothConfig(lam=0.00, alpha_w=200.0, use_waves=False, use_echo_brake=False, apply_voynich_gal=False)),
        ("A3_unif_K6_l02",  6, cdm.CompactDMSmoothConfig(lam=0.02, alpha_w=200.0, use_waves=False, use_echo_brake=False, apply_voynich_gal=False)),
        ("A3_unif_K6_l05",  6, cdm.CompactDMSmoothConfig(lam=0.05, alpha_w=200.0, use_waves=False, use_echo_brake=False, apply_voynich_gal=False)),
    ]
    d_specs = []
    for bud in (2186, 4493):
        for cname, n_top, cfg in dante_cfgs:
            for si, st in enumerate(THREE_SEEDS_GKF):
                d_specs.append((f"dante_{cname}_{bud}_s{si}", bud, n_top, cfg, st))

    d_tasks = [(sp_i, tr_f, te_f, dante_lines, folios, d_specs) for sp_i, (tr_f, te_f) in enumerate(dgkf_folds)]
    d_out = defaultdict(list)
    with ProcessPoolExecutor(max_workers=2) as ex:
        for sp_i, out_d in ex.map(a85._worker_dante_fold, d_tasks):
            for k, v in out_d.items():
                d_out[k].append((sp_i, v))

    print(f"\n{'Config':<17} {'Bud':>4} | {'Dante comb (3s)':>15} {'AUC (3s)':>13} | {'char3 (3s)':>13} | Gate (>=95%)")
    print("-" * 86)
    for bud in (2186, 4493):
        for cname, _, _ in dante_cfgs:
            cbs, c3s, aucs = [], [], []
            for si in range(3):
                items = sorted(d_out[f"dante_{cname}_{bud}_s{si}"], key=lambda x: x[0])
                sp = []
                for _, (tr_f, te_f, s_tr, s_te) in items:
                    s_tr_m, s_te_m = group_lines_by_folio(s_tr), group_lines_by_folio(s_te)
                    tr_it = [(dr_map[f], 1) for f in tr_f] + [(s_tr_m[f], 0) for f in tr_f]
                    te_it = [(dr_map[f], 1) for f in te_f] + [(s_te_m[f], 0) for f in te_f]
                    sp.append((tr_it, te_it))
                ev_cb = a84.eval_detailed_oof(sp, "combined", seed=SEED)
                ev_c3 = a84.eval_detailed_oof(sp, "char3", seed=SEED)
                cbs.append(ev_cb["acc"])
                c3s.append(ev_c3["acc"])
                aucs.append(ev_cb["auc"])
            gate = "PASS (>=95%)" if np.mean(cbs) >= 95.0 else "FAIL (<95%)"
            print(f"{cname:<17} {bud:>4} | {np.mean(cbs):5.1f}±{np.std(cbs):3.1f}%     {np.mean(aucs):.4f}±{np.std(aucs):.4f} | "
                  f"{np.mean(c3s):5.1f}±{np.std(c3s):3.1f}%  | {gate}")

    sha_post = sha256_file("ZL3b-n.txt")
    assert sha_post == EXPECTED_SHA256
    print(f"\nZL3b-n.txt SHA-256 (Post): {sha_post} (VERIFIED UNCHANGED)")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
