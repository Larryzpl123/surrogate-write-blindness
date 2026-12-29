"""IS THE 55 Hz FLOOR REAL, OR IS IT THE SAME DETECTOR ARTIFACT? Diagnostic, 2026-09-23.

WHY THIS EXISTS, and it is the most important question in the project right now.
probe_block_mechanism.py established that the band's UPPER edge is not a bifurcation:

    I = 0.0388   Vmax +0.1 mV   peak-to-peak 67.6 mV   125 crossings of 0 mV
    I = 0.0389   Vmax  0.0 mV   peak-to-peak 67.4 mV    85 crossings of 0 mV
    I = 0.0390   Vmax -0.1 mV   peak-to-peak 67.3 mV     0 crossings of 0 mV

The cell never stopped. Its spike peak drifted 0.9 mV across the fixed THRESH = 0.0 detector
and the rate went to zero on paper. The oscillation continues to at least I = 0.08 (158
cycles/s, 23 mV peak-to-peak).

That failure mode is not specific to the top of the band. "rate = 0" ANYWHERE in this project
means "no upward crossing of 0 mV", which is not the same as "not oscillating". The paper's
entire contribution rests on the LOW-rate gap: the claim that between 0 and 55 Hz there is
nothing. If the cell below rheobase is also oscillating unseen, the gap is a detector artifact
and the paper has no result. The floor has never been checked with anything but the same
0 mV counter that just failed at the ceiling.

THE FIX, AND IT IS THE GENERAL FIX FOR THIS WHOLE CLASS OF ERROR. This script counts cycles
with an AMPLITUDE-INDEPENDENT detector: upward crossings of each trace's OWN midpoint,
(Vmin + Vmax) / 2. A fixed absolute threshold is exactly what produced the ceiling error. The
midpoint counter sees an oscillation wherever there is one, at any voltage, at any amplitude.

WHAT WOULD FALSIFY THE PAPER. A sub-rheobase current that sustains a large oscillation. The
verdict below is computed from max peak-to-peak over the sub-rheobase currents, and it prints
UNCLASSIFIED rather than guessing if the answer lands between the two thresholds.

SECOND JOB. probe_block_mechanism.py left five currents UNCLASSIFIED (0.08 to 0.30). At four
of them Vmean equalled Vmax to one decimal, which looks like an unsettled transient rather
than a sustained oscillation. This re-runs those five with a 2250 ms settle instead of 250 ms
and compares peak-to-peak against the short run. A large drop confirms transient, which means
true depolarization block IS reached and the grid can stop.

WHAT IT DOES NOT DO. Touches no gated script, no archived result, and is not in run_all.sh.

Run from code/, with the venv that has jaxley:
    source ../../.venv/bin/activate
    python probe_floor_mechanism.py
"""
import os, sys, csv, io, time, contextlib
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

_orig_clip = jnp.clip
def _clip_compat(x, *args, **kw):
    if "a_min" in kw:
        kw["min"] = kw.pop("a_min")
    if "a_max" in kw:
        kw["max"] = kw.pop("a_max")
    return _orig_clip(x, *args, **kw)
jnp.clip = _clip_compat

import jaxley as jx
from jaxley.channels import HH

os.chdir(os.path.dirname(os.path.abspath(__file__)))

DT = 0.025
I_DELAY = 50.0
T, SS = 1300.0, 1000.0            # same protocol as probe_block_mechanism.py
ARCH_T, ARCH_SS = 300.0, 200.0    # the archived protocol, for the controls only
THRESHOLDS = [-64.0, -60.0, -55.0, -50.0, -40.0, -20.0, 0.0]

FLOOR_GRID = np.round(np.arange(0.0, 0.01001, 0.0002), 5)     # 51 points, rheobase ~0.004
SETTLE_GRID = [0.080, 0.100, 0.150, 0.200, 0.300]             # the UNCLASSIFIED five
SETTLE_T, SETTLE_SS = 3300.0, 1000.0                          # 2250 ms of stim before the window

# A large oscillation below rheobase would falsify the gap. A quiescent cell would confirm it.
# These two numbers are the decision thresholds and they are stated, not hidden in a branch.
PP_QUIET, PP_ALARM = 5.0, 20.0


def trace(i_amp, T_, SS_):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cell = jx.Cell()
        cell.insert(HH())
        cell.record("v")
        cell.stimulate(jx.step_current(i_delay=I_DELAY, i_dur=T_ - I_DELAY, i_amp=float(i_amp),
                                       delta_t=DT, t_max=T_))
        v = np.asarray(jx.integrate(cell, delta_t=DT)).ravel()
    return v[int((T_ - SS_) / DT):]


def xings(seg, th):
    a = seg > th
    return int(np.sum((~a[:-1]) & (a[1:])))


def midpoint_cycles(seg, pp):
    """Amplitude-INDEPENDENT cycle count: crossings of the trace's own midpoint.
    Meaningless on a flat trace, so it refuses below 1 mV peak-to-peak rather than
    counting numerical noise."""
    if pp <= 1.0:
        return 0
    return xings(seg, float((seg.min() + seg.max()) / 2.0))


# ============================ controls that can fail ============================
arch = {round(float(i), 4): float(r) for i, r in np.load("../results/hh_fi.npy")}
print("CONTROLS  archived protocol (T=300, window=200 ms) vs results/hh_fi.npy")
fail = False
for I in [0.003, 0.004]:
    seg = trace(I, ARCH_T, ARCH_SS)
    got = xings(seg, 0.0) / (ARCH_SS / 1000.0)
    want = arch.get(round(I, 4))
    ok = want is not None and abs(got - want) < 1e-9
    print(f"  I={I:.4f}   archive={want} Hz   this run={got} Hz   {'OK' if ok else '*** MISMATCH ***'}")
    fail |= not ok
if fail:
    print("\nSTOP. This run does not reproduce the archive at the rheobase points. Nothing written.")
    sys.exit(1)

# ============================ the floor sweep ============================
print(f"\nFLOOR SWEEP  T={T:.0f} ms, window {SS:.0f} ms, {len(FLOOR_GRID)} currents, step 0.0002 nA")
print("  x_mid counts crossings of each trace's OWN midpoint: it sees an oscillation at any voltage.")
print(f"  {'I (nA)':>8} {'Vmin':>7} {'Vmax':>7} {'Vmean':>7} {'p-p':>7} {'x_mid':>6} " +
      " ".join(f"{('x' + str(int(t))):>5}" for t in THRESHOLDS))
t0 = time.time()
rows = []
for I in FLOOR_GRID:
    seg = trace(float(I), T, SS)
    vmin, vmax, vmean = float(seg.min()), float(seg.max()), float(seg.mean())
    pp = vmax - vmin
    xm = midpoint_cycles(seg, pp)
    cs = [xings(seg, t) for t in THRESHOLDS]
    rows.append((float(I), vmin, vmax, vmean, pp, xm, cs))
    print(f"  {I:8.4f} {vmin:7.1f} {vmax:7.1f} {vmean:7.1f} {pp:7.1f} {xm:6d} " +
          " ".join(f"{c:5d}" for c in cs))

# ============================ verdict, all COMPUTED ============================
i0 = THRESHOLDS.index(0.0)
firing = [r for r in rows if r[6][i0] > 0]
rheo_detect = min(r[0] for r in firing) if firing else None
print("\n" + "=" * 104)
print(f"lowest current with a 0 mV crossing (= the archive's rheobase, recomputed): {rheo_detect}")

if rheo_detect is None:
    print("No current on this grid produced a 0 mV crossing. The grid is wrong; nothing else follows.")
    sub = []
else:
    sub = [r for r in rows if r[0] < rheo_detect]
    at = [r for r in rows if r[0] == rheo_detect][0]
    print(f"at rheobase: peak-to-peak {at[4]:.1f} mV, midpoint cycles {at[5]}, "
          f"0 mV crossings {at[6][i0]}")
    print("  (a Hopf onset is a limit cycle born at FINITE amplitude and FINITE frequency;")
    print("   those two numbers are that signature, measured rather than assumed)")

if sub:
    pp_sub = max(r[4] for r in sub)
    worst = [r for r in sub if r[4] == pp_sub][0]
    xm_sub = max(r[5] for r in sub)
    print(f"\nSUB-RHEOBASE ({len(sub)} currents below {rheo_detect}):")
    print(f"  largest peak-to-peak      : {pp_sub:.2f} mV   at I = {worst[0]}")
    print(f"  largest midpoint cycles   : {xm_sub}")
    print(f"  decision thresholds       : quiet if p-p < {PP_QUIET}, alarm if p-p > {PP_ALARM}")
    if pp_sub < PP_QUIET:
        print("\n  --> FLOOR IS REAL. Below rheobase the cell is quiescent, not oscillating under")
        print("      the detector. The low-rate gap is a property of the neuron, not of THRESH=0.")
        print("      The paper's central result stands; only the upper edge was wrong.")
    elif pp_sub > PP_ALARM:
        print("\n  --> ALARM. A sub-rheobase current sustains a large oscillation that the 0 mV")
        print("      counter does not see. The gap may be a detector artifact like the ceiling was.")
        print("      STOP and read the traces before writing anything.")
    else:
        print(f"\n  --> UNCLASSIFIED: {pp_sub:.2f} mV sits between the two thresholds. Plot the trace")
        print(f"      at I = {worst[0]} and decide by eye; do not let this script decide it.")
else:
    print("\nNo sub-rheobase currents on this grid. Extend it downward.")

# ============================ settle re-check ============================
prev = {}
try:
    with open("../results/block_mechanism_probe.csv") as f:
        for d in csv.DictReader(f):
            prev[round(float(d["I_nA"]), 4)] = float(d["pp_mV"])
except FileNotFoundError:
    print("\nSETTLE RE-CHECK SKIPPED: results/block_mechanism_probe.csv not found.")
    prev = None

settle_rows = []
if prev:
    print(f"\nSETTLE RE-CHECK  T={SETTLE_T:.0f} ms ({SETTLE_T - SS - I_DELAY:.0f} ms of stim before the")
    print("  window, against 250 ms in the short run). A large p-p DROP means the short run was")
    print("  measuring an unsettled transient, i.e. the cell really is in depolarization block.")
    print(f"  {'I (nA)':>8} {'p-p short':>10} {'p-p long':>9} {'Vmean':>7} {'x_mid':>6}  reading")
    for I in SETTLE_GRID:
        seg = trace(float(I), SETTLE_T, SETTLE_SS)
        pp = float(seg.max() - seg.min())
        vmean = float(seg.mean())
        xm = midpoint_cycles(seg, pp)
        short = prev.get(round(I, 4))
        if short is None:
            read = "no short-run value to compare"
        elif pp < 1.0:
            read = "settled flat -> DEPOL BLOCK confirmed"
        elif short and pp < 0.5 * short:
            read = "p-p collapsed -> short run was transient"
        else:
            read = "p-p held -> a real sustained oscillation, NOT block"
        settle_rows.append((float(I), short, pp, vmean, xm, read))
        print(f"  {I:8.4f} {(short if short is not None else float('nan')):10.2f} {pp:9.2f} "
              f"{vmean:7.1f} {xm:6d}  {read}")
    blocked = [r for r in settle_rows if "DEPOL BLOCK confirmed" in r[5] or "transient" in r[5]]
    if blocked:
        print(f"\n  --> true depolarization block confirmed from I = {min(r[0] for r in blocked)}")
    else:
        print("\n  --> still no confirmed block on this grid. Extend upward before quoting a ceiling.")
print("=" * 104)

# ============================ write ============================
stamp = time.strftime("%Y%m%d_%H%M%S")
with open("../results/floor_mechanism_probe.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run_id", "T_ms", "window_ms", "I_nA", "Vmin_mV", "Vmax_mV", "Vmean_mV", "pp_mV",
                "midpoint_cycles"] + [f"xings_at_{int(t)}mV" for t in THRESHOLDS])
    for I, vmin, vmax, vmean, pp, xm, cs in rows:
        w.writerow([stamp, T, SS, I, round(vmin, 2), round(vmax, 2), round(vmean, 2),
                    round(pp, 2), xm] + cs)
if settle_rows:
    with open("../results/settle_recheck.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "T_ms", "window_ms", "I_nA", "pp_short_mV", "pp_long_mV",
                    "Vmean_mV", "midpoint_cycles", "reading"])
        for I, short, pp, vmean, xm, read in settle_rows:
            w.writerow([stamp, SETTLE_T, SETTLE_SS, I, short, round(pp, 2), round(vmean, 2), xm, read])
    print(f"\nwrote ../results/settle_recheck.csv")
print(f"wrote ../results/floor_mechanism_probe.csv  (run_id {stamp})")
print(f"elapsed {time.time() - t0:.0f} s")
print("\nNo archived result or gated script was modified.")
