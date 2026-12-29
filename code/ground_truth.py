"""Single source of the HH ground truth and of the spike counter. Added 2026-12-11 (1.5.0).

WHY. Until 1.4.0 every analysis script built its own "real HH" from results/hh_fi.npy with a
hard-coded 0.030 nA cutoff. On 2026-09-23 that cutoff turned out to be a detector artifact: the
archive's current grid skips 0.031-0.038, and the fixed 0 mV spike counter stops counting while the
cell is still oscillating at ~67 mV peak-to-peak. The cell actually fires to I = 0.098 nA (168 Hz).
See the warning block at the top of hwrite/CLAUDE.md.

WHAT THIS MODULE FIXES, ONCE, FOR EVERY SCRIPT:
  * TRUTH. results/hh_fi_isi_full.npy (written by measure_fi_isi.py): the 110 currents of
    hh_fi_corrected_full.npy, I = 0.004 to 0.100 nA, rate = ISI rate (isi_rate below), quiescence
    decided by the midpoint detector. This is criterion B ("any oscillation counts"). Switched from
    the COUNT curve hh_fi_corrected_full.npy on 2026-12-11 (Larry's decision): the count carries a
    +-1 cycle quantization that made the floor read 54.08 Hz (ISI: 53.63) and the curve
    non-monotonic. The count curve stays available as CURVE_COUNT. Nothing here hard-codes an
    edge: ONSET_I, I_TOP, FLOOR, TOP are all read from the file.
  * NO INTERPOLATION ACROSS AN EDGE. true_I() is 0 below the first firing point and above the
    last, and interpolates only BETWEEN firing points. np.interp across the onset jump would invent
    a 26 Hz neuron at 0.0039 nA, which is exactly the smoothing error the paper is about.
  * THE COUNTER. midpoint_rate(): upward crossings of each trace's OWN midpoint (Vmin+Vmax)/2,
    first and last 1% of the window trimmed, divided by the trimmed window's duration, and 0 if
    the trace's peak-to-peak is <= PP_MIN mV. Never a fixed absolute threshold.

Criterion A ("a spike must cross 0 mV") is kept ONLY as a side-by-side column, because an earlier
write-up quoted it (85.95 Hz). It is rebuilt from the same archived CSVs that
rerun_blindness_corrected.py used.

Surrogates are NOT refit. They were fit to results/hh_fi.npy on I <= 0.029 nA, and
check_training_data() asserts that this stretch agrees with the corrected curve (the archive's
interior was always right; only its top was wrong). So matched_params.py is unchanged.
"""
import os, csv
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_R = os.path.join(_HERE, "..", "results")

# ------------------------------------------------------------------ the counter
from spike_counter import TRIM, PP_MIN, xings, trim, midpoint_rate, isi_rate   # re-exported


# ------------------------------------------------------------------ the HH truth
def _firing_interp(curve):
    f = curve[curve[:, 1] > 0]
    lo, hi = float(f[0, 0]), float(f[-1, 0])

    def true_I(I):
        I = np.atleast_1d(np.asarray(I, float)); out = np.zeros_like(I)
        m = (I >= lo) & (I <= hi)
        out[m] = np.interp(I[m], f[:, 0], f[:, 1])
        return out
    return f, lo, hi, true_I


_ISI = os.path.join(_R, "hh_fi_isi_full.npy")
if not os.path.exists(_ISI):
    raise FileNotFoundError("results/hh_fi_isi_full.npy is missing. It is the pipeline truth since "
                            "2026-12-11; run code/measure_fi_isi.py (jaxley venv) to create it.")
CURVE_B = np.load(_ISI)
CURVE_COUNT = np.load(os.path.join(_R, "hh_fi_corrected_full.npy"))   # old truth, kept for comparison
FIRING, ONSET_I, I_TOP, true_I = _firing_interp(CURVE_B)
FLOOR = float(FIRING[0, 1])          # lowest rate the cell produces (at onset)
TOP = float(FIRING[:, 1].max())      # highest rate it produces

# monotone envelope of the firing branch -> a clean TRUE inverse (rate -> current)
_env = np.maximum.accumulate(FIRING[:, 1])
_keep = np.r_[True, np.diff(_env) > 0]


def true_inv_I(rho):
    """Smallest current that delivers rate rho on the real cell. Only meaningful for rho in
    [FLOOR, TOP]; callers screen with feasible() first."""
    return float(np.interp(rho, _env[_keep], FIRING[:, 0][_keep]))


def feasible(rho, tol=1e-9):
    return rho <= tol or (FLOOR - tol <= rho <= TOP + tol)


def project(rho):
    """Nearest rate the cell can actually produce: sub-floor requests go silent (the floor is a
    knife-edge, so rounding up would be a guess), requests above TOP are capped."""
    return 0.0 if rho < FLOOR else min(rho, TOP)


# ------------------------------------------------------------------ criterion A, side column only
def _col(name, xk, yk):
    with open(os.path.join(_R, name)) as f:
        return [(float(d[xk]), float(d[yk])) for d in csv.DictReader(f)]


def _merge(*parts):
    d = {}
    for part in parts:
        for a, b in part:
            d.setdefault(round(a, 5), b)          # first source wins on an overlap
    return np.array(sorted(d.items()))


CURVE_A = _merge(_col("hh_fi_interior_corrected.csv", "I_nA", "rate_0mV_Hz"),
                 _col("block_mechanism_probe.csv", "I_nA", "xings_at_0mV"))
_, ONSET_I_A, I_TOP_A, true_I_A = _firing_interp(CURVE_A)


# ------------------------------------------------------------------ training-data check
SURR_FIT_MAX_I = 0.029   # the surrogates were fit on hh_fi.npy, I <= this


def check_training_data(tol_hz=6.0, verbose=True):
    """hh_fi.npy (200 ms window -> 5 Hz quantization) must agree with the corrected curve on the
    stretch the surrogates were fit to. Asserts; returns the max disagreement."""
    raw = np.load(os.path.join(_R, "hh_fi.npy"))
    m = (raw[:, 0] >= ONSET_I) & (raw[:, 0] <= SURR_FIT_MAX_I)
    d = np.abs(raw[m, 1] - true_I(raw[m, 0]))
    sub = raw[raw[:, 0] < ONSET_I, 1]
    if verbose:
        print(f"training-data check: hh_fi.npy vs corrected curve on I in [{ONSET_I}, {SURR_FIT_MAX_I}] nA: "
              f"max |diff| {d.max():.2f} Hz over {int(m.sum())} points; sub-onset points all 0: {bool(np.all(sub == 0))}")
    assert d.max() <= tol_hz, f"hh_fi.npy disagrees with the corrected curve by {d.max():.2f} Hz"
    assert np.all(sub == 0), "hh_fi.npy has firing below the corrected onset"
    return float(d.max())


if __name__ == "__main__":
    print(f"criterion B (pipeline truth): fires I = {ONSET_I} to {I_TOP} nA, floor {FLOOR:.2f} Hz, top {TOP:.2f} Hz")
    print(f"criterion A (side column)   : fires I = {ONSET_I_A} to {I_TOP_A} nA")
    check_training_data()
