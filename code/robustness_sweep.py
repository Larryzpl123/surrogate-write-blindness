"""Conductance robustness: does the excitability-class STRUCTURE survive changing g_Na / g_K?
For CS Type-II and Type-I, scale g_Na and g_K by +/-20% (one at a time) and report rheobase,
floor (min sustained rate at onset) and the end of oscillation. The claim: the NUMBERS move but the
STRUCTURE is invariant -- Type-II keeps a finite low-rate gap, Type-I stays continuous (floor ~0).
So the gap is not a parameter special case. Pure numpy/scipy.

1.5.0 change (2026-12-11). Until 1.4.0 the block column came from a 4-point probe grid
[80, 130, 200, 300] scored by a fixed 0 mV counter: 10 of 10 rows were wrong
(probe_cs_block.py -> results/robustness_block_recheck.csv). Now every rate uses
ground_truth.midpoint_rate, the end of oscillation is bisected to 5 uA/cm2 and stored as a bracket,
and the CSV is WRITTEN FRESH (the old append mode is what produced duplicated rows). The floor column
is an ISI rate (same evening): a 400 ms count is quantized to 2.5 Hz, the size of the CS-I floor.

Run from code/:   python3 robustness_sweep.py        (both classes -> results/robustness_gNaK.csv)
"""
import os, csv, numpy as np
from scipy.integrate import odeint
from measure_cs_fi import CS
from spike_counter import midpoint_rate, isi_rate

COMBOS = [(1.0, 1.0), (0.8, 1.0), (1.2, 1.0), (1.0, 0.8), (1.0, 1.2)]
T, DT, LAST = 600.0, 0.05, 400.0


def rate(model, I, rest):
    t = np.arange(0, T, DT)
    V = odeint(model.ode, rest, t, args=(float(I),))[:, 0]
    return midpoint_rate(V[int((T - LAST) / DT):], DT)[0]


def rheo_floor(model, rest):
    a, b = 0.0, None
    for I in [4, 6, 7, 8, 9, 10, 12, 16, 22, 30, 40]:      # coarse bracket
        if rate(model, I, rest) > 0:
            b = I; break
        a = I
    if b is None:
        return None, None
    while b - a > 0.1:                                     # bisect to 0.1 uA/cm2
        m = (a + b) / 2
        if rate(model, m, rest) > 0:
            b = m
        else:
            a = m
    return b, floor_isi(model, b, rest)                    # rheobase, floor (ISI rate at onset)


def floor_isi(model, I, rest, T_long=3300.0, last_long=3000.0):
    """ISI rate at onset (no 2.5 Hz count quantization). Lengthens the window if the 400 ms window
    holds fewer than two crossings."""
    t = np.arange(0, T, DT)
    r = isi_rate(odeint(model.ode, rest, t, args=(float(I),))[:, 0][int((T - LAST) / DT):], DT)[0]
    if not np.isfinite(r):
        t = np.arange(0, T_long, DT)
        r = isi_rate(odeint(model.ode, rest, t, args=(float(I),))[:, 0][int((T_long - last_long) / DT):], DT)[0]
    return r


def end_of_oscillation(model, rest, step=5.0):
    """(last oscillating, first quiet] on a `step` grid. Coarse scan upward, then bisect."""
    lo = 60.0
    assert rate(model, lo, rest) > 0, "not oscillating at the scan start"
    hi = None
    for I in np.arange(80.0, 401.0, 20.0):
        if rate(model, I, rest) == 0:
            hi = float(I); break
        lo = float(I)
    if hi is None:
        return None
    while hi - lo > step:
        m = step * round(((lo + hi) / 2) / step)
        if m in (lo, hi):
            break
        if rate(model, m, rest) > 0:
            lo = m
        else:
            hi = m
    return lo, hi


def one(job):
    typ, sNa, sK = job
    m = CS(typ); m.g_na *= sNa; m.g_k *= sK
    rest = m.rest()
    rheo, floor = rheo_floor(m, rest)
    br = end_of_oscillation(m, rest)
    struct = "GAP (Type-II)" if (floor and floor > 25) else "continuous (Type-I)"
    brs = f"({br[0]:g}, {br[1]:g}]" if br else "not bracketed"
    print(f"CS-{typ}  gNa={m.g_na:5.1f}(x{sNa}) gK={m.g_k:4.1f}(x{sK})  "
          f"rheo={rheo:5.2f}  floor={floor:5.1f} Hz  end of oscillation {brs}  -> {struct}", flush=True)
    return [f"CS-{typ}", sNa, sK, round(m.g_na, 1), round(m.g_k, 1),
            round(rheo, 2) if rheo else None, round(floor, 2) if floor else None, brs, struct]


if __name__ == "__main__":
    from multiprocessing import Pool
    out = "../results/robustness_gNaK.csv"
    jobs = [(typ, sNa, sK) for typ in ("II", "I") for sNa, sK in COMBOS]
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        rows = pool.map(one, jobs)            # order preserved = same row order as before
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "sNa", "sK", "gNa", "gK", "rheobase", "floor_Hz", "osc_end_bracket_uA", "structure"])
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows, fresh)")

    # cross-check against the independent 2026-09-23 recheck
    rc = "../results/robustness_block_recheck.csv"
    if os.path.exists(rc):
        with open(rc) as f:
            ref = {(d["class"], float(d["sNa"]), float(d["sK"])): d["new_block_bracket"] for d in csv.DictReader(f)}
        bad = [(r[0], r[1], r[2], r[7], ref.get((r[0], r[1], r[2]))) for r in rows
               if ref.get((r[0], r[1], r[2])) not in (None, r[7])]
        print("cross-check vs robustness_block_recheck.csv:",
              "all 10 brackets match" if not bad else f"{len(bad)} differ: {bad}")
