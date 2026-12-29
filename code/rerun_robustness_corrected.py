"""run_robustness.py, RE-RUN ON THE CORRECTED f-I. 2026-11-01.

WHY. run_robustness.py scores its four surrogates against results/hh_fi.npy with the same
hard-coded 0.030 cutoff that run_surrogate_blindness.py used, so its trueResid column (264.0, 264.4,
264.0, 232.8) inherits the detector-artifact ceiling. An earlier draft quoted "264 Hz to 233 Hz" from
that column next to 84.85 Hz from the corrected headline: two different ground truths in one
argument.

WHAT CHANGES AND WHAT DOES NOT. The four surrogates are rebuilt EXACTLY as run_robustness.py builds
them (same fits, same training points, same R^2), because they are the surrogates the paper reports.
Only the ground truth they are scored against changes, to the two archived corrected curves used by
rerun_blindness_corrected.py (criterion A: spike must cross 0 mV; criterion B: any oscillation).
The discontinuity at onset is not interpolated across.

Pure numpy/scipy, archived inputs only. Run from code/:   python3 rerun_robustness_corrected.py
"""
import os, csv
import numpy as np
from scipy.optimize import minimize, curve_fit
from scipy.interpolate import UnivariateSpline, PchipInterpolator
from matched_params import HH_A, HH_B, HH_C, HH_D, I_BLOCK

os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = "../results/"
_sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

# ---------- surrogates: copied line for line from run_robustness.py ----------
raw = np.load(R + "hh_fi.npy"); I, r = raw[:, 0], raw[:, 1]
fm = I <= 0.03; Ifit, rfit = I[fm], r[fm]
bm = (I >= 0.004) & (I <= 0.029); Ib, rb = I[bm], r[bm]
surrs = {}
surrs["sigmoid x affine (4p)"] = lambda I: _sig((I - HH_A) / HH_B) * (HH_C + HH_D * I)
_f2 = lambda I, R_, c, w: R_ * _sig((I - c) / w)
_p2, _ = curve_fit(_f2, Ifit, rfit, p0=[120, 0.008, 0.003], maxfev=40000)
surrs["logistic (3p)"] = lambda I, p=_p2: _f2(I, *p)
_sp = UnivariateSpline(Ifit, rfit, k=3, s=40); surrs["cubic spline"] = lambda I, s=_sp: np.clip(s(I), 0, None)
_idx = np.argsort(Ifit); _pch = PchipInterpolator(Ifit[_idx], rfit[_idx], extrapolate=True)
surrs["monotone interp (R2=1)"] = lambda I, p=_pch: np.clip(p(I), 0, None)


# ---------- corrected ground truths: same construction as rerun_blindness_corrected.py ----------
def col(path, xk, yk):
    with open(R + path) as f:
        return [(float(d[xk]), float(d[yk])) for d in csv.DictReader(f)]


def merge(*parts):
    d = {}
    for part in parts:
        for a, b in part:
            d.setdefault(round(a, 5), b)
    return np.array(sorted(d.items()))


CURVES = {
    "A (spike must cross 0 mV)": merge(col("hh_fi_interior_corrected.csv", "I_nA", "rate_0mV_Hz"),
                                        col("block_mechanism_probe.csv", "I_nA", "xings_at_0mV")),
    "B (any oscillation)": merge(col("hh_fi_interior_corrected.csv", "I_nA", "rate_midpoint_Hz"),
                                  col("ceiling_final_probe.csv", "I_nA", "rate_midpoint_Hz")),
}


def make_true(curve):
    f = curve[curve[:, 1] > 0]
    lo, hi = f[0, 0], f[-1, 0]
    def t(x):
        Ii = I_BLOCK * np.atleast_1d(np.asarray(x, float)); out = np.zeros_like(Ii)
        m = (Ii >= lo) & (Ii <= hi); out[m] = np.interp(Ii[m], f[:, 0], f[:, 1]); return out
    return t


# ---------- same 20-cell write as run_robustness.py ----------
rng = np.random.default_rng(1); N = 20
W = (2.0 / np.sqrt(N)) * rng.standard_normal((N, N))
tgt = np.empty(N); pm = rng.permutation(N); tgt[pm[:8]] = 30.0; tgt[pm[8:16]] = 85.0; tgt[pm[16:]] = 125.0

solutions = {}
for name, rfn in surrs.items():
    Rx = lambda x, rfn=rfn: rfn(I_BLOCK * np.asarray(x, float))
    r2 = 1 - np.sum((rfn(Ib) - rb) ** 2) / np.sum((rb - rb.mean()) ** 2)
    xg = np.linspace(0, 1.55, 40000); rg = Rx(xg)
    inv = lambda rho, xg=xg, rg=rg: float(xg[np.argmin(np.abs(rg - rho))])
    xt = np.array([inv(t) for t in tgt]); x0 = np.linalg.lstsq(W, xt, rcond=None)[0]
    res = minimize(lambda s: float(np.sum((Rx(W @ s) - tgt) ** 2)), x0, method="L-BFGS-B",
                   bounds=[(-15, 15)] * N, options={"maxiter": 8000})
    xs = W @ res.x
    solutions[name] = (r2, float(np.sqrt(np.sum((Rx(xs) - tgt) ** 2))), xs, inv(30))

for cname, curve in CURVES.items():
    true_hh = make_true(curve)
    print("=" * 84)
    print(f"GROUND TRUTH {cname}")
    print(f"  {'surrogate':>24}{'inbandR2':>10}{'surrResid':>11}{'trueResid':>11}{'gap8':>8}{'wrong>20':>10}{'real@30':>9}")
    for name, (r2, sres, xs, x30) in solutions.items():
        real = true_hh(xs)
        tres = float(np.sqrt(np.sum((real - tgt) ** 2)))
        gap = float(np.sqrt(np.sum(((real - tgt) ** 2)[np.abs(tgt - 30) < 1])))
        print(f"  {name:>24}{r2:10.4f}{sres:11.2f}{tres:11.2f}{gap:8.2f}{int(np.sum(np.abs(real-tgt)>20)):10d}"
              f"{float(true_hh(x30)[0]):9.1f}")
print("=" * 84)
print("surrResid = what the pipeline reports. trueResid = what the neuron delivers. gap8 = the 8 gap")
print("cells alone. Archived inputs only; run_robustness.py and hh_fi.npy were NOT modified.")
