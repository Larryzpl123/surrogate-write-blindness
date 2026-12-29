"""Spike / cycle counters, with NO data loaded at import. Split out of ground_truth.py on
2026-12-11 so measurement scripts (measure_fi_isi.py, which CREATES the truth file) can import the
counters without ground_truth.py demanding that file first. ground_truth.py re-exports all of it.
"""
import numpy as np

TRIM = 0.01          # fraction trimmed from EACH end of the analysis window
PP_MIN = 1.0         # mV; a trace with smaller peak-to-peak counts as quiescent


# ------------------------------------------------------------------ the counter
def xings(seg, th):
    a = seg > th
    return int(np.sum((~a[:-1]) & (a[1:])))


def trim(seg, frac=TRIM):
    k = int(len(seg) * frac)
    return seg[k:len(seg) - k] if k > 0 else seg


def midpoint_rate(seg, dt_ms):
    """seg = membrane voltage over the analysis window (untrimmed), dt_ms = sample step.
    Returns (rate_Hz, peak_to_peak_mV, rate_0mV_Hz). rate_0mV is the OLD counter on the SAME
    trimmed window, returned only so callers can show where the two disagree."""
    s = trim(np.asarray(seg, float))
    pp = float(s.max() - s.min())
    dur = len(s) * dt_ms / 1000.0
    r_mid = 0.0 if pp <= PP_MIN else xings(s, 0.5 * (s.max() + s.min())) / dur
    return r_mid, pp, xings(s, 0.0) / dur


def isi_rate(seg, dt_ms):
    """Rate from inter-spike intervals instead of a count. Added 2026-12-11.

    A count over a window has a +-1 cycle quantization: 53 cycles in 0.98 s and 53 in 1.00 s
    read 54.1 and 53.0 Hz for the same cell (hwrite review H19/H26). Here each upward crossing of
    the trace's own midpoint is located to sub-sample precision by linear interpolation, and
    rate = 1000 / mean(ISI). Same trim and PP_MIN rule as midpoint_rate.

    Returns (rate_Hz, n_intervals, isi_cv). rate is 0.0 for a quiescent trace and nan when the
    window holds fewer than two crossings (one interval is the minimum for a rate)."""
    s = trim(np.asarray(seg, float))
    if float(s.max() - s.min()) <= PP_MIN:
        return 0.0, 0, float("nan")
    th = 0.5 * (s.max() + s.min())
    a = s > th
    k = np.nonzero((~a[:-1]) & (a[1:]))[0]
    if len(k) < 2:
        return float("nan"), 0, float("nan")
    t = (k + (th - s[k]) / (s[k + 1] - s[k])) * dt_ms
    isi = np.diff(t)
    return 1000.0 / float(isi.mean()), int(len(isi)), float(isi.std() / isi.mean())


