"""PART 1 AND PART 2 OF run_surrogate_blindness.py, RE-RUN ON THE CORRECTED f-I. 2026-11-01.

WHY THIS EXISTS. run_surrogate_blindness.py still evaluates "the real neuron" on results/hh_fi.npy,
whose current grid skips 0.031-0.038 and whose hard-coded `_BLOCK_I = 0.030` turned out to be a
detector artifact (see the warning block at the top of hwrite/CLAUDE.md). Its headline, 264.01 Hz
and 12 of 20 cells wrong, is therefore wrong. Two replacement numbers were then circulated WITHOUT
any archived script printing them:

    84.85 Hz   = sqrt(8 x 30^2), the error of the 8 gap cells ALONE. Written into
               docs/STS_number_lookup.md and CLAUDE.md as "the true residual". That was a
               mistake: it silently assumes the four 125 Hz cells are delivered exactly.
    85.44 Hz   an inline sandbox recomputation on 2026-09-23, never archived.

This script is the archived source. It changes NOTHING about the surrogate, the seed, the 20-cell
design or the optimizer; it only replaces the ground-truth curve, and it does so twice, because the
upper edge of the band depends on what counts as a spike:

    criterion A  "a spike must cross 0 mV"   rate = 0 mV crossings in a 1000 ms window.
                 The band then ends near I = 0.0389 (124-125 Hz). This is the criterion an earlier
                 write-up stated, so A was the column it quoted.
    criterion B  "any oscillation counts"    rate = crossings of each trace's own midpoint.
                 The band then runs to I = 0.098 (168 cycles/s).

Inside the band the two detectors agree to within 2 Hz at 69 of 69 currents
(hh_fi_interior_corrected.csv), so they differ only at the top.

THE DISCONTINUITY IS NOT INTERPOLATED ACROSS. np.interp between I = 0.0038 (silent) and 0.0040
(53 Hz) would invent a 26 Hz neuron at 0.0039, which is precisely the smoothing error this paper
is about. true_hh() returns 0 below the measured onset and 0 above the measured upper edge, and
interpolates only between firing points.

Pure numpy/scipy, reads only archived CSVs. Run from code/:   python3 rerun_blindness_corrected.py
"""
import os, csv
import numpy as np
from scipy.optimize import minimize
from matched_params import HH_A, HH_B, HH_C, HH_D, I_BLOCK

os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = "../results/"


def col(path, xkey, ykey):
    with open(R + path) as f:
        rows = list(csv.DictReader(f))
    return [(float(r[xkey]), float(r[ykey])) for r in rows]


# ---------------- build the two ground-truth curves from archived measurements ----------------
interior_0 = col("hh_fi_interior_corrected.csv", "I_nA", "rate_0mV_Hz")        # 0.004 .. 0.038
interior_m = col("hh_fi_interior_corrected.csv", "I_nA", "rate_midpoint_Hz")
fine_0 = [(I, c / 1.0) for I, c in col("block_mechanism_probe.csv", "I_nA", "xings_at_0mV")]  # 1000 ms window
upper_m = col("ceiling_final_probe.csv", "I_nA", "rate_midpoint_Hz")           # 0.038 .. 0.100


def merge(*parts):
    d = {}
    for part in parts:
        for I, r in part:
            d.setdefault(round(I, 5), r)          # first source wins on an overlap
    return np.array(sorted(d.items()))


CURVES = {
    "A (spike must cross 0 mV)": merge(interior_0, fine_0),
    "B (any oscillation)":       merge(interior_m, upper_m),
}
ONSET = 0.004    # floor_mechanism_probe.csv: largest p-p below this is 0.15 mV, zero midpoint cycles


def make_true_hh(curve):
    firing = curve[curve[:, 1] > 0]
    lo, hi = firing[0, 0], firing[-1, 0]

    def true_hh(x):
        I = I_BLOCK * np.atleast_1d(np.asarray(x, float))
        out = np.zeros_like(I)
        m = (I >= lo) & (I <= hi)
        out[m] = np.interp(I[m], firing[:, 0], firing[:, 1])
        return out
    return true_hh, lo, hi, firing[:, 1].max()


# ---------------- the surrogate and the 20-cell write: IDENTICAL to run_surrogate_blindness.py ----------------
_sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
surrogate = lambda x: _sig((I_BLOCK * x - HH_A) / HH_B) * (HH_C + HH_D * I_BLOCK * x)
_xg = np.linspace(0.0, 1.55, 60000); _rg = surrogate(_xg)
surr_inv = lambda rho: float(_xg[np.argmin(np.abs(_rg - rho))])

rng = np.random.default_rng(1)
N = 20
W = (2.0 / np.sqrt(N)) * rng.standard_normal((N, N))
target = np.empty(N)
perm = rng.permutation(N)
target[perm[:8]] = 30.0
target[perm[8:16]] = 85.0
target[perm[16:]] = 125.0
xt = np.array([surr_inv(t) for t in target])
x0 = np.linalg.lstsq(W, xt, rcond=None)[0]
res = minimize(lambda s: float(np.sum((surrogate(W @ s) - target) ** 2)), x0,
               method="L-BFGS-B", bounds=[(-15, 15)] * N, options={"maxiter": 10000})
x_star = W @ res.x
claim = surrogate(x_star)
claim_res = float(np.sqrt(np.sum((claim - target) ** 2)))

for name, curve in CURVES.items():
    true_hh, lo, hi, peak = make_true_hh(curve)
    print("=" * 78)
    print(f"GROUND TRUTH {name}")
    print(f"  firing from I = {lo} to I = {hi} nA, floor {curve[curve[:,1]>0][0,1]:.1f} Hz, peak {peak:.1f} Hz")
    print("  PART 1  single cell")
    print(f"    {'request':>8} {'surrogate claims':>17} {'real HH':>9}")
    for rho in [0, 15, 30, 45, 55, 70, 85, 100, 115, 125, 140]:
        x = surr_inv(rho)
        print(f"    {rho:8.0f} {float(surrogate(x)):17.1f} {float(true_hh(x)[0]):9.1f}")
    real = true_hh(x_star)
    true_res = float(np.sqrt(np.sum((real - target) ** 2)))
    gap_only = float(np.sqrt(np.sum(((real - target) ** 2)[np.abs(target - 30.0) < 1])))
    print("  PART 2  20-cell write (same seed, same design, same optimizer)")
    print(f"    surrogate residual (pipeline claims): {claim_res:7.2f} Hz")
    print(f"    true residual (real HH):              {true_res:7.2f} Hz")
    print(f"      of which the 8 gap cells alone:     {gap_only:7.2f} Hz")
    print(f"    cells more than 20 Hz wrong:          {int(np.sum(np.abs(real - target) > 20))} of {N}")
    for label, v in [("30 Hz (gap)", 30.0), ("85 Hz", 85.0), ("125 Hz", 125.0)]:
        i = np.abs(target - v) < 1
        print(f"      {label:>12}: surrogate {claim[i].mean():6.1f}   real HH {real[i].mean():6.1f}")
print("=" * 78)
print("Archived inputs only. results/hh_fi.npy and run_surrogate_blindness.py were NOT modified.")
