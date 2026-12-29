"""make_figures.py's figures 1-4, REDRAWN ON THE CORRECTED GROUND TRUTH. 2026-11-01.

make_figures.py draws "real HH" from results/hh_fi.npy with a hard-coded 0.030 cutoff, which
2026-09-23 showed to be a detector artifact. This script keeps every surrogate, seed, code design,
solver, colour and layout of make_figures.py and changes ONLY the ground truth:

    criterion A  (used for every "real HH" outcome)  a spike must cross 0 mV, counted in a 1000 ms
                 window. Firing from I = 0.004 to 0.0389 nA, floor 53 Hz, top 125 Hz. This is the
                 criterion an earlier draft stated.
    criterion B  (drawn only as a tail in fig 2A)    any oscillation, counted at each trace's own
                 midpoint. It continues past 0.0389 with the spike peak below 0 mV, to 0.098 nA.

Sources, all archived: hh_fi_interior_corrected.csv, block_mechanism_probe.csv,
ceiling_final_probe.csv. The onset is never interpolated across: 0 below I = 0.004.

Writes to ../figures/corrected/ so the published figures are left untouched.
Pure numpy/scipy/matplotlib. Run from code/:   python3 make_figures_corrected.py
"""
import os, csv
import numpy as np
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline, PchipInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matched_params import HH_A, HH_B, HH_C, HH_D, I_BLOCK

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT = "../figures/corrected/"
os.makedirs(OUT, exist_ok=True)
R = "../results/"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.linewidth": 0.8, "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": True, "legend.edgecolor": "black",
    "legend.fancybox": False, "legend.framealpha": 1.0, "legend.fontsize": 8,
})
BLACK, BLUE, ORANGE, GREEN, VERM, PURPLE = "#000000", "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"
GREY = "#8C8C8C"
BAND = "#EDEDED"


def panel(ax, letter):
    ax.set_title(letter, loc="left", fontweight="bold", fontsize=11)


def leg_below(ax, ncol):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=ncol,
              columnspacing=1.1, handletextpad=0.5, borderaxespad=0.0)


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT + stem)


# ---------------- corrected ground truth ----------------
def col(path, xk, yk):
    with open(R + path) as f:
        return [(float(d[xk]), float(d[yk])) for d in csv.DictReader(f)]


def merge(*parts):
    d = {}
    for part in parts:
        for a, b in part:
            d.setdefault(round(a, 5), b)
    return np.array(sorted(d.items()))


A = merge(col("hh_fi_interior_corrected.csv", "I_nA", "rate_0mV_Hz"),
          col("block_mechanism_probe.csv", "I_nA", "xings_at_0mV"))
B = merge(col("hh_fi_interior_corrected.csv", "I_nA", "rate_midpoint_Hz"),
          col("ceiling_final_probe.csv", "I_nA", "rate_midpoint_Hz"))
FA = A[A[:, 1] > 0]
LO, HI = FA[0, 0], FA[-1, 0]
FLOOR, TOP = FA[0, 1], FA[:, 1].max()
print(f"criterion A: firing {LO}-{HI} nA, floor {FLOOR:.1f} Hz, top {TOP:.1f} Hz")


def true_I(I):
    I = np.atleast_1d(np.asarray(I, float)); out = np.zeros_like(I)
    m = (I >= LO) & (I <= HI); out[m] = np.interp(I[m], FA[:, 0], FA[:, 1]); return out


true_x = lambda x: true_I(I_BLOCK * np.atleast_1d(np.asarray(x, float)))

# monotone envelope of the firing branch, for the TRUE inverse used by the fix
_env = np.maximum.accumulate(FA[:, 1])
_keep = np.r_[True, np.diff(_env) > 0]
true_inv_I = lambda rho: float(np.interp(rho, _env[_keep], FA[:, 0][_keep]))

# ---------------- surrogate + 20-cell code: identical to make_figures.py ----------------
sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
surrI = lambda I: sig((I - HH_A) / HH_B) * (HH_C + HH_D * I)
surrx = lambda x: surrI(I_BLOCK * x)
_xg = np.linspace(0, 1.55, 40000); _rg = surrx(_xg)
sinv = lambda rho: float(_xg[np.argmin(np.abs(_rg - rho))])
rng0 = np.random.default_rng(1); N = 20
W20 = (2.0 / np.sqrt(N)) * rng0.standard_normal((N, N))
CODE = np.empty(N); _pm = rng0.permutation(N)
CODE[_pm[:8]] = 30.0; CODE[_pm[8:16]] = 85.0; CODE[_pm[16:]] = 125.0
solve = lambda W, xt: W @ np.linalg.lstsq(W, xt, rcond=None)[0]
FIG = (7.4, 3.6)


# ---------------- Fig 1 ----------------
def fig_blindness():
    fig, (a, b) = plt.subplots(1, 2, figsize=FIG)
    rr = np.linspace(0, 145, 400); act = np.array([float(true_x(sinv(r))[0]) for r in rr])
    a.axvspan(FLOOR, TOP, color=BAND, zorder=0)
    a.plot(rr, rr, "--", color=BLUE, lw=1.4, label="surrogate certifies")
    a.plot(rr, act, "-", color=VERM, lw=1.8, label="real HH delivers")
    a.set_xlabel("requested rate (Hz)"); a.set_ylabel("resulting rate (Hz)")
    a.set_xlim(0, 145); a.set_ylim(-6, 150); panel(a, "A"); leg_below(a, 1)

    xs = solve(W20, np.array([sinv(t) for t in CODE])); o = np.argsort(CODE)
    b.plot(range(N), CODE[o], "s", mfc="none", mec=BLACK, mew=1.1, ms=7, label="target")
    b.plot(range(N), surrx(xs)[o], "o", color=BLUE, ms=5, label="surrogate claims")
    b.plot(range(N), true_x(xs)[o], "x", color=VERM, ms=6, mew=1.6, label="real HH")
    b.set_xlabel("cell (sorted by target rate)"); b.set_ylabel("rate (Hz)"); b.set_ylim(-6, 145)
    panel(b, "B"); leg_below(b, 3)
    tr = float(np.sqrt(np.sum((true_x(xs) - CODE) ** 2)))
    print(f"  fig1B: surrogate residual {float(np.sqrt(np.sum((surrx(xs)-CODE)**2))):.2f} Hz, "
          f"true residual {tr:.2f} Hz, cells >20 Hz wrong {int(np.sum(np.abs(true_x(xs)-CODE)>20))}")
    save(fig, "fig1_blindness")


# ---------------- Fig 2 ----------------
def fig_robustness():
    raw = np.load(R + "hh_fi.npy"); Iraw, rraw = raw[:, 0], raw[:, 1]
    fm = Iraw <= 0.03; Ifit, rfit = Iraw[fm], rraw[fm]          # surrogates fit exactly as before
    bm = (Iraw >= 0.004) & (Iraw <= 0.029); Ib, rb = Iraw[bm], rraw[bm]
    _f2 = lambda I, R_, c, w: R_ * sig((I - c) / w)
    _p2, _ = curve_fit(_f2, Ifit, rfit, p0=[120, 0.008, 0.003], maxfev=40000)
    _sp = UnivariateSpline(Ifit, rfit, k=3, s=40)
    _i = np.argsort(Ifit); _pc = PchipInterpolator(Ifit[_i], rfit[_i], extrapolate=True)
    surrs = [("sigmoid x affine", surrI, BLUE, "o"),
             ("logistic", lambda I: _f2(I, *_p2), ORANGE, "s"),
             ("cubic spline", lambda I: np.clip(_sp(I), 0, None), GREEN, "^"),
             ("monotone interp", lambda I: np.clip(_pc(I), 0, None), PURPLE, "D")]
    fig, (a, b) = plt.subplots(1, 2, figsize=FIG)
    XMAX = 0.06
    a.axvspan(LO, HI, color=BAND, zorder=0)
    Iax = np.linspace(0, XMAX, 600)
    YMAX = 180
    for nm, f, c, mk in surrs:
        y = f(Iax).astype(float); y[y > YMAX] = np.nan                # leave the axes, do not clip to a fake plateau
        a.plot(Iax, y, color=c, lw=1.5, label=nm, zorder=2)
    a.plot([0, LO], [0, 0], "-", color=BLACK, lw=1.6, zorder=3)
    tail = B[(B[:, 0] > HI) & (B[:, 0] <= XMAX) & (B[:, 1] > 0)]
    a.plot(tail[:, 0], tail[:, 1], "o", mfc="white", mec=GREY, mew=0.9, ms=3.5,
           label="oscillation, peak below 0 mV", zorder=4)
    on_grid = np.abs(FA[:, 0] / 0.002 - np.round(FA[:, 0] / 0.002)) < 1e-6   # one marker per 0.002 nA
    sel = FA[on_grid]                                              # same 0.002 spacing throughout
    a.plot(sel[:, 0], sel[:, 1], "o", mfc="white", mec=BLACK, mew=0.9, ms=4,
           label="real HH (spike crosses 0 mV)", zorder=5)
    a.set_xlabel("input current  I (nA)"); a.set_ylabel("rate (Hz)")
    a.set_xlim(0, XMAX); a.set_ylim(-8, YMAX)
    panel(a, "A"); leg_below(a, 2)

    print("  fig2B:")
    pts = []
    for nm, f, c, mk in surrs:
        r2 = 1 - np.sum((f(Ib) - rb) ** 2) / np.sum((rb - rb.mean()) ** 2)
        rgi = f(I_BLOCK * _xg); inv = lambda rho: float(_xg[np.argmin(np.abs(rgi - rho))])
        xs = solve(W20, np.array([inv(t) for t in CODE]))
        tr = float(np.sqrt(np.sum((true_x(xs) - CODE) ** 2)))
        print(f"    {nm:18s} R2 {r2:.4f}  true residual {tr:.2f} Hz")
        pts.append((nm, r2, tr, c, mk))
        b.scatter([r2], [tr], s=70, color=c, edgecolor="black", linewidth=0.5, marker=mk, zorder=3, label=nm)
    b.set_xlabel("in-band fit quality  ($R^2$)"); b.set_ylabel("silent error on real HH (Hz)")
    b.set_xlim(0.6, 1.05); b.set_ylim(0, 320); panel(b, "B"); leg_below(b, 2)

    # three surrogates land within ~2 Hz of each other: zoom them out instead of letting them stack
    clus = [p for p in pts if p[1] > 0.9]
    if clus:
        x0, x1 = min(p[1] for p in clus) - 0.008, max(p[1] for p in clus) + 0.008
        y0, y1 = min(p[2] for p in clus) - 1.5, max(p[2] for p in clus) + 1.5
        ins = b.inset_axes([0.40, 0.40, 0.56, 0.44])
        for nm, r2, tr, c, mk in clus:
            ins.scatter([r2], [tr], s=60, color=c, edgecolor="black", linewidth=0.5, marker=mk, zorder=3)
            ins.annotate(f"{tr:.1f} Hz", (r2, tr), xytext=(0, 8), textcoords="offset points",
                         ha="center", fontsize=7)
        ins.set_xlim(x0, x1); ins.set_ylim(y0, y1 + 1.0)
        ins.tick_params(labelsize=7)
        for s in ("top", "right"):
            ins.spines[s].set_visible(True)
        b.indicate_inset_zoom(ins, edgecolor=GREY, linewidth=0.7)
    save(fig, "fig2_robustness")


# ---------------- Fig 3 ----------------
def fig_fix():
    project = lambda rho: 0.0 if rho < FLOOR else min(rho, TOP)
    xtrue = lambda rho: 0.05 if rho <= 0.1 else true_inv_I(rho) / I_BLOCK
    o = np.argsort(CODE)
    x_naive = solve(W20, np.array([sinv(t) for t in CODE]))
    tfeas = np.array([project(t) for t in CODE]); infeas = np.abs(tfeas - CODE) > 1
    x_fix = solve(W20, np.array([xtrue(t) for t in tfeas]))
    real_fix = true_x(x_fix)
    print(f"  fig3: {int(infeas.sum())} of {N} flagged unwritable; fix claim-vs-real max gap "
          f"{float(np.max(np.abs(real_fix - tfeas))):.2f} Hz")

    fig, (a, b) = plt.subplots(1, 2, figsize=FIG, sharey=True)
    a.plot(range(N), CODE[o], "s", mfc="none", mec=BLACK, mew=1.1, ms=7, label="requested")
    a.plot(range(N), surrx(x_naive)[o], "o", color=BLUE, ms=5, label="pipeline claims")
    a.plot(range(N), true_x(x_naive)[o], "x", color=VERM, ms=6, mew=1.6, label="real HH")
    a.set_xlabel("cell (sorted by requested rate)"); a.set_ylabel("rate (Hz)"); a.set_ylim(-6, 145)
    panel(a, "A"); leg_below(a, 2)                                     # 2 columns so it cannot reach panel B's legend

    reqo = CODE[o]; io = infeas[o]; RED = "#D7191C"; k = np.arange(N); DX = 0.30   # side-by-side, not stacked
    b.plot(k[~io], reqo[~io], "s", mfc="none", mec=BLACK, mew=1.1, ms=7, label="requested (writable)")
    b.plot(k[io], reqo[io], "s", mfc=RED, mec=RED, ms=7, label="requested (unwritable)")
    b.plot(k - DX, tfeas[o], "^", color=GREEN, ms=5, label="feasible target")
    gap = float(np.max(np.abs(real_fix - tfeas)))                      # computed, not asserted
    lab = "real HH = claim" if gap < 0.05 else f"real HH (target ±{gap:.0f} Hz)"
    b.plot(k + DX, real_fix[o], "x", color=VERM, ms=5.5, mew=1.5, label=lab)
    b.set_xlim(a.get_xlim())
    b.set_xlabel("cell (sorted by requested rate)"); panel(b, "B"); leg_below(b, 2)
    save(fig, "fig3_fix")


# ---------------- Fig 4 ----------------
def fig_quantify():
    rng = np.random.default_rng(3); W = (2.0 / np.sqrt(N)) * rng.standard_normal((N, N))
    A_vals = np.arange(0, 141, 5); Aerr = []
    for Av in A_vals:
        ts = []
        for _ in range(24):
            t = np.zeros(N); t[rng.permutation(N)[:10]] = Av
            xs = solve(W, np.array([sinv(v) for v in t])); ts.append(np.sqrt(np.sum((true_x(xs) - t) ** 2)))
        Aerr.append(np.mean(ts))
    gaps = []; claims = []
    for _ in range(400):
        t = rng.uniform(0, 120, N); xs = solve(W, np.array([sinv(v) for v in t]))
        gaps.append(np.sqrt(np.sum((true_x(xs) - t) ** 2)))
        claims.append(np.sqrt(np.sum((surrx(xs) - t) ** 2)))      # what the surrogate REPORTS
    gaps = np.array(gaps); claims = np.array(claims)
    print(f"  fig4B: mean {gaps.mean():.1f} Hz, median {np.median(gaps):.1f} Hz over {len(gaps)} codes")
    print(f"  fig4B: surrogate-reported error max {claims.max():.3f} Hz (label 'surrogate: 0' requires < 0.5)")
    if claims.max() >= 0.5:
        raise SystemExit("fig4B label 'surrogate: 0' is no longer true; fix the label")

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.2))
    a.axvspan(FLOOR, TOP, color=BAND, zorder=0)
    a.plot(A_vals, Aerr, "-o", color=VERM, lw=1.5, ms=4)
    a.text((FLOOR + TOP) / 2, max(Aerr) * 0.95, "writable\nband", ha="center", va="top", fontsize=8)
    a.set_xlabel("active level of the code (Hz)"); a.set_ylabel("silent error on real HH (Hz)")
    a.set_xlim(-3, 143); a.set_ylim(0, max(Aerr) * 1.06); panel(a, "A")

    b.hist(gaps, bins=24, color=BLUE, alpha=0.85, edgecolor="black", linewidth=0.4)
    b.axvline(gaps.mean(), color=BLACK, ls="--", lw=1.2)
    b.set_xlabel("silent error per code on real HH (Hz)"); b.set_ylabel("number of codes")
    b.text(0.97, 0.72, f"mean {gaps.mean():.0f} Hz\n(dashed line)\nsurrogate: 0",
           transform=b.transAxes, fontsize=8, va="top", ha="right")      # right of every tall bar      # empty corner, clear of every bar
    panel(b, "B")
    save(fig, "fig4_quantify")


if __name__ == "__main__":
    fig_blindness(); fig_robustness(); fig_fix(); fig_quantify()
    print("done. Published figures in ../figures/ were NOT modified.")
