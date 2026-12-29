"""ROBUSTNESS: the silent write failure is NOT an artifact of a weak surrogate. Fit a family of
smooth surrogates to the raw HH f-I, from a mediocre 3-param logistic (in-band R^2 ~0.67) up to a
near-perfect monotone interpolator (R^2 = 1.0000), and show EVERY one of them erases the Type-II
floor and therefore silently certifies rate-codes real HH cannot produce. In-band fit quality does
not reduce the silent-failure magnitude: smoothness itself is the failure, not how well you fit the
interior. This kills the "you built a bad surrogate on purpose" critique.

1.5.0 (2026-12-11). The four surrogates are fit EXACTLY as before (hh_fi.npy, I <= 0.03, which
ground_truth.py asserts is the clean interior). Only the truth they are scored against changed,
to the corrected curve (ground_truth.py, criterion B; criterion A printed as a side column). The
old trueResid column (264.0 / 264.4 / 264.0 / 232.8 Hz) came from the 0.030 nA "block", which was a
detector artifact, and is void.

Pure numpy/scipy. Run from code/:   python3 run_robustness.py
Writes figures/robustness.png.
"""
import numpy as np
from scipy.optimize import minimize, curve_fit
from scipy.interpolate import UnivariateSpline, PchipInterpolator
from matched_params import HH_A, HH_B, HH_C, HH_D, I_SCALE
import ground_truth as GT

_sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
raw = np.load("../results/hh_fi.npy"); I, r = raw[:, 0], raw[:, 1]
fm = I <= 0.03; Ifit, rfit = I[fm], r[fm]                       # training range (unchanged)
bm = (I >= 0.004) & (I <= 0.029); Ib, rb = I[bm], r[bm]        # in-range points for R^2

# --- a family of smooth surrogates rate(I), increasing fit quality ---
surrs = {}
surrs["sigmoid x affine (4p)"] = lambda I: _sig((I - HH_A) / HH_B) * (HH_C + HH_D * I)
_f2 = lambda I, R, c, w: R * _sig((I - c) / w)
_p2, _ = curve_fit(_f2, Ifit, rfit, p0=[120, 0.008, 0.003], maxfev=40000)
surrs["logistic (3p)"] = lambda I, p=_p2: _f2(I, *p)
_sp = UnivariateSpline(Ifit, rfit, k=3, s=40); surrs["cubic spline"] = lambda I, s=_sp: np.clip(s(I), 0, None)
_idx = np.argsort(Ifit); _pch = PchipInterpolator(Ifit[_idx], rfit[_idx], extrapolate=True)
surrs["monotone interp (R2=1)"] = lambda I, p=_pch: np.clip(p(I), 0, None)

true_hh_x = lambda x: GT.true_I(I_SCALE * np.atleast_1d(np.asarray(x, float)))
true_hh_x_A = lambda x: GT.true_I_A(I_SCALE * np.atleast_1d(np.asarray(x, float)))

# --- same network write as the main demo: 8 gap + 8 in-range + 4 above-range cells ---
rng = np.random.default_rng(1); N = 20
W = (2.0 / np.sqrt(N)) * rng.standard_normal((N, N))
tgt = np.empty(N); pm = rng.permutation(N); tgt[pm[:8]] = 30.0; tgt[pm[8:16]] = 85.0; tgt[pm[16:]] = 125.0

rows = []
print(f"{'surrogate':>24}{'inbandR2':>10}{'surrResid':>10}{'trueResid':>10}{'trueA':>8}{'gap8':>8}"
      f"{'wrong>20':>9}{'claim@30':>9}{'real@30':>8}")
for name, rfn in surrs.items():
    Rx = lambda x, rfn=rfn: rfn(I_SCALE * np.asarray(x, float))
    r2 = 1 - np.sum((rfn(Ib) - rb) ** 2) / np.sum((rb - rb.mean()) ** 2)
    xg = np.linspace(0, 1.55, 40000); rg = Rx(xg)
    inv = lambda rho, xg=xg, rg=rg: float(xg[np.argmin(np.abs(rg - rho))])
    xt = np.array([inv(t) for t in tgt]); x0 = np.linalg.lstsq(W, xt, rcond=None)[0]
    loss = lambda s: float(np.sum((Rx(W @ s) - tgt) ** 2))
    res = minimize(loss, x0, method="L-BFGS-B", bounds=[(-15, 15)] * N, options={"maxiter": 8000})
    xs = W @ res.x
    real = true_hh_x(xs)
    sresid = float(np.sqrt(np.sum((Rx(xs) - tgt) ** 2)))
    tresid = float(np.sqrt(np.sum((real - tgt) ** 2)))
    tresA = float(np.sqrt(np.sum((true_hh_x_A(xs) - tgt) ** 2)))
    gap8 = float(np.sqrt(np.sum(((real - tgt) ** 2)[np.abs(tgt - 30) < 1])))
    nw = int(np.sum(np.abs(real - tgt) > 20))
    c30 = float(Rx(inv(30))); real30 = float(true_hh_x(inv(30))[0])
    rows.append((name, r2, sresid, tresid))
    print(f"{name:>24}{r2:10.4f}{sresid:10.2f}{tresid:10.2f}{tresA:8.2f}{gap8:8.2f}{nw:9d}{c30:9.1f}{real30:8.1f}")
trs = [x[3] for x in rows]
print("\nin-band R^2 spans %.2f..%.4f; true residual spans %.2f..%.2f Hz on real HH." %
      (min(x[1] for x in rows), max(x[1] for x in rows), min(trs), max(trs)))
print("even the R^2=1.0 monotone interpolator fails: perfecting the interior does nothing for the onset gap.")

# --- figure ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
# panel 1: f-I overlay on current I
XMAX, YMAX = 0.105, 180
Iax = np.linspace(0, XMAX, 800)
ax1.axvspan(GT.ONSET_I, GT.I_TOP, color="green", alpha=0.08)
F = GT.FIRING
ax1.plot(F[:, 0], F[:, 1], "ko", ms=3, label="real HH (JAXLEY, corrected)")
ax1.plot([0, GT.ONSET_I], [0, 0], "k-", lw=2); ax1.plot([GT.I_TOP, XMAX], [0, 0], "k-", lw=2)
for name, rfn in surrs.items():
    y = rfn(Iax).astype(float); y[(y > YMAX) | (y < -5)] = np.nan       # leave the axes, no fake plateau
    ax1.plot(Iax, y, lw=1.6, label=name)
ax1.axvline(GT.ONSET_I, ls=":", c="gray", lw=.7); ax1.axvline(I_SCALE, ls="--", c="gray", lw=.7)
ax1.text(0.0007, 150, "gap:\nHH=0", fontsize=8, color="C3")
ax1.text(I_SCALE + 0.001, 10, "end of\nfit range", fontsize=7, color="gray")
ax1.set_xlabel("input current I (nA)"); ax1.set_ylabel("rate (Hz)"); ax1.set_xlim(0, XMAX); ax1.set_ylim(-8, YMAX)
ax1.set_title("every smooth surrogate fills the onset gap"); ax1.legend(fontsize=7, loc="lower right")
# panel 2: in-band R^2 vs true residual
r2s = [x[1] for x in rows]; names = [x[0] for x in rows]
ax2.scatter(r2s, trs, s=60, color="C3", zorder=3)
for nm, a, b in zip(names, r2s, trs):
    ax2.annotate(nm, (a, b), fontsize=7, xytext=(4, 4), textcoords="offset points")
ax2.set_xlabel("in-band fit quality (R^2)"); ax2.set_ylabel("silent write error on real HH (Hz)")
ax2.set_title("better fit does NOT reduce the silent failure"); ax2.set_ylim(0, max(trs) * 1.25); ax2.grid(alpha=.3)
fig.tight_layout(); fig.savefig("../figures/robustness.png", dpi=130)
print("saved ../figures/robustness.png")
