"""make_figures.py -- paper figures 1-4, ONE consistent style. Color (colorblind-safe Okabe-Ito),
serif, no grid, top/right spines off. EVERY legend is boxed and sits OUTSIDE the axes in a fixed
spot (below the panel), never shuffled to chase empty space. Panel labels A/B above-left. 300-dpi
PNG + vector PDF, bbox_inches="tight".

Fixed color roles:  real HH / ground truth = black or vermillion(outcome),  surrogate = blue,
feasible = green,  the four surrogate variants = blue/orange/green/purple.

1.5.0 (2026-12-11). "Real HH" now comes from ground_truth.py (corrected curve, midpoint counter,
criterion B, ISI rates: fires I = 0.004 to 0.098 nA, floor ~53.6 Hz, top ~168 Hz). Until 1.4.0 it came from
hh_fi.npy with a hard-coded 0.030 nA "block", which was a detector artifact. Every surrogate, seed,
code design, solver, colour and layout is unchanged; the layout fixes from make_figures_corrected.py
(no clipping of surrogates to a fake plateau, fig 2B inset, side-by-side markers in fig 3B) are kept.
make_figures_corrected.py (criterion A, writes figures/corrected/) is the earlier criterion-A version
and is left as it was.

Run from code/:   python3 make_figures.py
"""
import numpy as np
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline, PchipInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matched_params import HH_A, HH_B, HH_C, HH_D, I_SCALE
import ground_truth as GT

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


def leg_below(ax, ncol):                          # fixed, outside, consistent: centered below the panel
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=ncol,
              columnspacing=1.1, handletextpad=0.5, borderaxespad=0.0)


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(f"../figures/{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", stem)


# ---------------- shared model ----------------
sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
surrI = lambda I: sig((I - HH_A) / HH_B) * (HH_C + HH_D * I)
surrx = lambda x: surrI(I_SCALE * x)
true_x = lambda x: GT.true_I(I_SCALE * np.atleast_1d(np.asarray(x, float)))
FLOOR, TOP = GT.FLOOR, GT.TOP

_xg = np.linspace(0, 1.55, 40000); _rg = surrx(_xg)
sinv = lambda rho: float(_xg[np.argmin(np.abs(_rg - rho))])
rng0 = np.random.default_rng(1); N = 20
W20 = (2.0 / np.sqrt(N)) * rng0.standard_normal((N, N))
CODE = np.empty(N); _pm = rng0.permutation(N)
CODE[_pm[:8]] = 30.0; CODE[_pm[8:16]] = 85.0; CODE[_pm[16:]] = 125.0
solve = lambda W, xt: W @ np.linalg.lstsq(W, xt, rcond=None)[0]
FIG = (7.4, 3.6)


# ---------------- Fig 1: silent blindness ----------------
def fig_blindness():
    fig, (a, b) = plt.subplots(1, 2, figsize=FIG)
    rr = np.linspace(0, 145, 400); act = np.array([float(true_x(sinv(r))[0]) for r in rr])
    _i = int(np.argmax(act > 0)); print(f"  fig1A: first nonzero delivered {act[_i]:.2f} Hz at request {rr[_i]:.2f} Hz")
    _j = int(np.argmin(np.abs(rr - 70.0))); print(f"  fig1A: at request {rr[_j]:.2f} Hz the curve delivers {act[_j]:.2f} Hz")
    a.axvspan(FLOOR, 145, color=BAND, zorder=0)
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


# ---------------- Fig 2: robustness ----------------
def fig_robustness():
    raw = np.load("../results/hh_fi.npy"); Iraw, rraw = raw[:, 0], raw[:, 1]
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
    XMAX, YMAX = 0.105, 185
    a.axvspan(GT.ONSET_I, GT.I_TOP, color=BAND, zorder=0)
    Iax = np.linspace(0, XMAX, 800)
    for nm, f, c, mk in surrs:
        y = f(Iax).astype(float); y[y > YMAX] = np.nan                # leave the axes, do not clip to a fake plateau
        a.plot(Iax, y, color=c, lw=1.5, label=nm, zorder=2)
    a.plot([0, GT.ONSET_I], [0, 0], "-", color=BLACK, lw=1.6, zorder=3)
    a.plot([GT.I_TOP, XMAX], [0, 0], "-", color=BLACK, lw=1.6, zorder=3)
    a.axvline(I_SCALE, ls="--", color=GREY, lw=0.8, zorder=1, label="end of surrogate fit range")
    F = GT.FIRING
    sel = F[(np.abs(F[:, 0] / 0.002 - np.round(F[:, 0] / 0.002)) < 1e-6) | (F[:, 0] == GT.I_TOP)]
    a.plot(sel[:, 0], sel[:, 1], "o", mfc="white", mec=BLACK, mew=0.9, ms=3.6, label="real HH", zorder=5)
    a.set_xlabel("input current  I (nA)"); a.set_ylabel("rate (Hz)")
    a.set_xlim(0, XMAX); a.set_ylim(-8, YMAX)
    panel(a, "A"); leg_below(a, 2)

    print("  fig2B:")
    pts = []
    for nm, f, c, mk in surrs:
        r2 = 1 - np.sum((f(Ib) - rb) ** 2) / np.sum((rb - rb.mean()) ** 2)
        rgi = f(I_SCALE * _xg); inv = lambda rho: float(_xg[np.argmin(np.abs(rgi - rho))])
        xs = solve(W20, np.array([inv(t) for t in CODE]))
        tr = float(np.sqrt(np.sum((true_x(xs) - CODE) ** 2)))
        print(f"    {nm:18s} R2 {r2:.4f}  true residual {tr:.2f} Hz")
        pts.append((nm, r2, tr, c, mk))
        b.scatter([r2], [tr], s=70, color=c, edgecolor="black", linewidth=0.5, marker=mk, zorder=3, label=nm)
    b.set_xlabel("in-band fit quality  ($R^2$)"); b.set_ylabel("silent error on real HH (Hz)")
    b.set_xlim(0.6, 1.05); b.set_ylim(0, max(p[2] for p in pts) * 1.6); panel(b, "B"); leg_below(b, 2)

    # the high-R^2 surrogates land within a few Hz of each other: zoom them out instead of letting them stack
    clus = [p for p in pts if p[1] > 0.9]
    if clus:
        x0, x1 = min(p[1] for p in clus) - 0.008, max(p[1] for p in clus) + 0.008
        y0, y1 = min(p[2] for p in clus) - 1.5, max(p[2] for p in clus) + 1.5
        ins = b.inset_axes([0.40, 0.08, 0.56, 0.40])
        for nm, r2, tr, c, mk in clus:
            ins.scatter([r2], [tr], s=60, color=c, edgecolor="black", linewidth=0.5, marker=mk, zorder=3)
            right = r2 < (x0 + x1) / 2                                   # beside the marker, toward the inset's centre
            ins.annotate(f"{tr:.1f} Hz", (r2, tr), xytext=(8 if right else -8, 0), textcoords="offset points",
                         ha="left" if right else "right", va="center", fontsize=7)
        ins.set_xlim(x0, x1); ins.set_ylim(y0 - 0.5, y1 + 0.5)
        ins.tick_params(labelsize=7)
        for s in ("top", "right"):
            ins.spines[s].set_visible(True)
        b.indicate_inset_zoom(ins, edgecolor=GREY, linewidth=0.7)
    save(fig, "fig2_robustness")


# ---------------- Fig 3: the fix ----------------
def fig_fix():
    xtrue = lambda rho: 0.05 if rho <= 0.1 else GT.true_inv_I(rho) / I_SCALE
    o = np.argsort(CODE)
    x_naive = solve(W20, np.array([sinv(t) for t in CODE]))
    tfeas = np.array([GT.project(t) for t in CODE]); infeas = np.abs(tfeas - CODE) > 1
    x_fix = solve(W20, np.array([xtrue(t) for t in tfeas]))
    real_fix = true_x(x_fix)
    gap = float(np.max(np.abs(real_fix - tfeas)))                      # computed, not asserted
    print(f"  fig3: {int(infeas.sum())} of {N} flagged unwritable; fix claim-vs-real max gap {gap:.2f} Hz")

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
    lab = "real HH = claim" if gap < 0.5 else f"real HH (target ±{gap:.0f} Hz)"
    b.plot(k + DX, real_fix[o], "x", color=VERM, ms=5.5, mew=1.5, label=lab)
    b.set_xlim(a.get_xlim())
    b.set_xlabel("cell (sorted by requested rate)"); panel(b, "B"); leg_below(b, 2)
    save(fig, "fig6_fix")


# ---------------- Fig 4: prevalence ----------------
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
    a.axvspan(FLOOR, 143, color=BAND, zorder=0)
    a.plot(A_vals, Aerr, "-o", color=VERM, lw=1.5, ms=4)
    a.text((FLOOR + 143) / 2, max(Aerr) * 0.95, "real HH\nfires", ha="center", va="top", fontsize=8)
    a.set_xlabel("active level of the code (Hz)"); a.set_ylabel("silent error on real HH (Hz)")
    a.set_xlim(-3, 143); a.set_ylim(0, max(Aerr) * 1.06); panel(a, "A")

    b.hist(gaps, bins=24, color=BLUE, alpha=0.85, edgecolor="black", linewidth=0.4)
    b.axvline(gaps.mean(), color=BLACK, ls="--", lw=1.2)
    b.set_xlabel("silent error per code on real HH (Hz)"); b.set_ylabel("number of codes")
    b.text(0.97, 0.72, f"mean {gaps.mean():.0f} Hz\n(dashed line)\nsurrogate: 0",
           transform=b.transAxes, fontsize=8, va="top", ha="right")
    panel(b, "B")
    save(fig, "fig3_quantify")


if __name__ == "__main__":
    fig_blindness(); fig_robustness(); fig_fix(); fig_quantify()
    print("done")
