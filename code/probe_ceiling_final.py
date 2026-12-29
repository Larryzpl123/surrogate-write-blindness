"""CLOSE OUT THE UPPER EDGE. Diagnostic, 2026-09-23. Third and last of the probe series.

WHERE THIS SITS. measure_block_bracket.py showed the archive's current grid skips 0.029 to
0.040 entirely. probe_block_mechanism.py showed the cell never stops there: its spike peak
drifts 0.9 mV across the fixed THRESH = 0.0 detector between I = 0.0388 and I = 0.0390 while
the oscillation stays at 67 mV peak-to-peak. probe_floor_mechanism.py then cleared the LOWER
edge: below rheobase the largest peak-to-peak anywhere is 0.15 mV and the midpoint cycle count
is 0, so the low-rate gap is a property of the neuron and not of the detector, and at
I = 0.0040 a limit cycle appears at 103.8 mV and 53 cycles/s with nothing in between.

WHAT IS STILL OPEN, and this script closes it.

  1. probe_floor_mechanism.py's settle re-check printed "a real sustained oscillation, NOT
     block" for I = 0.10, 0.15, 0.20 and 0.30. THAT READING WAS WRONG. It tested peak-to-peak
     and ignored the midpoint cycle count, which was 0 at all four: the same mistake the
     manuscript made, judging an oscillation by the wrong quantity. Worse, the peak-to-peak
     was IDENTICAL to three figures at a 250 ms settle and a 2250 ms settle (4.86 -> 4.86,
     6.28 -> 6.28, 8.97 -> 8.97). A transient decays; something that does not change with
     settle time is not a transient. The hypothesis to test here is a single-sample artifact
     at the window EDGE. The test is `pp_trim`: peak-to-peak recomputed with the first and
     last 1% of the window discarded. If pp_trim collapses while pp does not, it is an edge
     artifact and those four peak-to-peak values mean nothing.

  2. Where the oscillation actually dies, and how. The 0 mV counter cannot answer this; the
     midpoint counter can. Bracketing it also settles whether the upper edge is a supercritical
     Hopf (amplitude falls continuously to zero) or subcritical (amplitude still large, then
     gone), which is the real upper bifurcation and has never been measured here.

  3. The corrected upper f-I. Every rate above I = 0.0389 in the archive is 0 because of the
     detector, not because of the cell. This rebuilds that stretch with the midpoint counter,
     which is what any future writable-band statement has to be derived from.

WHAT IT DOES NOT DO. Touches no gated script, no archived result, not in run_all.sh.

Run from code/, with the venv that has jaxley:
    source ../../.venv/bin/activate
    python probe_ceiling_final.py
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
T0 = time.time()

DT = 0.025
I_DELAY = 50.0
T, SS = 1300.0, 1000.0
TRIM = 0.01                       # fraction of the window discarded at each end for pp_trim

COARSE = np.round(np.arange(0.038, 0.07801, 0.002), 5)     # 0.038 -> 0.078, step 0.002
FINE = np.round(np.arange(0.080, 0.10001, 0.001), 5)       # 0.080 -> 0.100, step 0.001
GRID = np.concatenate([COARSE, FINE])
EDGE_CHECK = [0.100, 0.150, 0.200, 0.300]


def trace(i_amp, T_=T, SS_=SS):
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


def measure(seg):
    """peak-to-peak, trimmed peak-to-peak, and the amplitude-INDEPENDENT cycle count.
    The cycle count uses the TRIMMED trace's own midpoint, so an edge artifact cannot
    move the threshold it counts against."""
    n = len(seg)
    k = int(n * TRIM)
    core = seg[k:n - k]
    pp = float(seg.max() - seg.min())
    pp_trim = float(core.max() - core.min())
    xm = 0 if pp_trim <= 1.0 else xings(core, float((core.min() + core.max()) / 2.0))
    core_s = len(core) * DT / 1000.0          # the cycles were counted over THIS long, not SS
    return pp, pp_trim, xm, float(core.mean()), float(core.min()), float(core.max()), core_s


# ============================ controls that can fail ============================
prev = {}
try:
    with open("../results/block_mechanism_probe.csv") as f:
        for d in csv.DictReader(f):
            prev[round(float(d["I_nA"]), 4)] = (float(d["pp_mV"]), int(d["xings_at_0mV"]))
except FileNotFoundError:
    print("STOP: results/block_mechanism_probe.csv not found. Run probe_block_mechanism.py first;")
    print("without it there is nothing for this run's controls to be checked against.")
    sys.exit(1)

print("CONTROLS  same protocol as probe_block_mechanism.py, two currents re-measured")
fail = False
for I in [0.0380, 0.0390]:
    seg = trace(float(I))
    pp = float(seg.max() - seg.min())
    c0 = xings(seg, 0.0)
    wpp, wc0 = prev.get(round(I, 4), (None, None))
    ok = wpp is not None and abs(pp - wpp) < 0.05 and c0 == wc0
    print(f"  I={I:.4f}   p-p {pp:6.2f} vs {wpp}   0mV xings {c0} vs {wc0}   "
          f"{'OK' if ok else '*** MISMATCH ***'}")
    fail |= not ok
if fail:
    print("\nSTOP. Two runs of the same protocol disagree. Nothing written.")
    sys.exit(1)

# ============================ 1. edge-artifact test ============================
print(f"\n1. EDGE-ARTIFACT TEST  pp_trim drops the first and last {TRIM:.0%} of the window.")
print("   If pp collapses when trimmed, the range was an edge sample and means nothing.")
print(f"  {'I (nA)':>8} {'pp':>7} {'pp_trim':>8} {'argmin %':>9} {'argmax %':>9} {'x_mid':>6}  reading")
edge_rows = []
for I in EDGE_CHECK:
    seg = trace(float(I))
    pp, ppt, xm, cmean, cmin, cmax, core_s = measure(seg)
    amin = 100.0 * int(np.argmin(seg)) / len(seg)
    amax = 100.0 * int(np.argmax(seg)) / len(seg)
    if ppt < 0.2 * pp:
        read = "EDGE ARTIFACT -- pp was a boundary sample"
    elif xm > 0:
        read = "genuine oscillation"
    else:
        read = "flat interior, no oscillation"
    edge_rows.append((float(I), pp, ppt, amin, amax, xm, cmean, read))
    print(f"  {I:8.4f} {pp:7.2f} {ppt:8.3f} {amin:8.1f}% {amax:8.1f}% {xm:6d}  {read}")

# ============================ 2+3. corrected upper f-I ============================
print(f"\n2+3. CORRECTED UPPER f-I  {len(GRID)} currents, 0.038 -> 0.100.")
print("   rate_mid is the midpoint cycle count; rate_0mV is what the archive's detector reports.")
print(f"  {'I (nA)':>8} {'rate_mid':>9} {'rate_0mV':>9} {'pp_trim':>8} {'Vmean':>7}")
rows = []
for I in GRID:
    seg = trace(float(I))
    pp, ppt, xm, cmean, cmin, cmax, core_s = measure(seg)
    r_mid = xm / core_s      # counted over the TRIMMED core, so divide by the core's duration
    r_0 = xings(seg, 0.0) / (SS / 1000.0)
    rows.append((float(I), r_mid, r_0, pp, ppt, cmean, cmin, cmax))
    print(f"  {I:8.4f} {r_mid:9.1f} {r_0:9.1f} {ppt:8.2f} {cmean:7.1f}")

# ============================ verdict, all COMPUTED ============================
osc = [r for r in rows if r[1] > 0]
dead = [r for r in rows if r[1] == 0]
print("\n" + "=" * 92)
if osc:
    last = max(osc, key=lambda r: r[0])
    print(f"highest current still oscillating : I = {last[0]}   "
          f"{last[1]:.0f} cycles/s, {last[4]:.1f} mV peak-to-peak")
    print(f"peak rate anywhere in this sweep  : {max(r[1] for r in osc):.0f} cycles/s "
          f"at I = {max(osc, key=lambda r: r[1])[0]}")
else:
    last = None
    print("nothing on this grid oscillates. The grid is wrong.")
first_dead = min((r for r in dead if last is None or r[0] > last[0]), key=lambda r: r[0], default=None)
if last is not None and first_dead is not None:
    print(f"lowest current NOT oscillating    : I = {first_dead[0]}")
    print(f"upper bifurcation bracketed to    : ({last[0]}, {first_dead[0]}]   "
          f"width {first_dead[0] - last[0]:.4f} nA")
    print(f"\namplitude at the last oscillating point: {last[4]:.1f} mV peak-to-peak")
    if last[4] > 10.0:
        print("  --> the limit cycle is still LARGE when it disappears: subcritical-Hopf shaped,")
        print("      the same shape as the onset at I = 0.0040. The band has a hard upper edge.")
    else:
        print("  --> the amplitude has already decayed toward zero: supercritical-Hopf shaped.")
        print("      The upper edge is gradual and any ceiling needs a STATED amplitude criterion.")

arch_ceiling = [r for r in rows if r[2] > 0]
if arch_ceiling and last is not None:
    ac = max(r[0] for r in arch_ceiling)
    after = [r[0] for r in rows if r[2] == 0 and r[0] > ac]
    if after:
        print(f"\nwhat the archive's 0 mV detector sees: it reports 0 Hz from I = {min(after):.4f}")
        print(f"  upward, while the cell keeps oscillating to I = {last[0]}. The paper's 115 Hz")
        print(f"  ceiling is that detector, not the neuron.")
print("=" * 92)

# ============================ write ============================
stamp = time.strftime("%Y%m%d_%H%M%S")
with open("../results/ceiling_final_probe.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run_id", "T_ms", "window_ms", "trim_frac", "I_nA", "rate_midpoint_Hz",
                "rate_0mV_Hz", "pp_mV", "pp_trim_mV", "Vmean_mV", "Vmin_mV", "Vmax_mV"])
    for I, rm, r0, pp, ppt, cmean, cmin, cmax in rows:
        w.writerow([stamp, T, SS, TRIM, I, rm, r0, round(pp, 2), round(ppt, 2),
                    round(cmean, 2), round(cmin, 2), round(cmax, 2)])
with open("../results/edge_artifact_test.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run_id", "I_nA", "pp_mV", "pp_trim_mV", "argmin_pct", "argmax_pct",
                "midpoint_cycles", "Vmean_core_mV", "reading"])
    for I, pp, ppt, amin, amax, xm, cmean, read in edge_rows:
        w.writerow([stamp, I, round(pp, 3), round(ppt, 3), round(amin, 2), round(amax, 2),
                    xm, round(cmean, 2), read])
np.save("../results/upper_fi_corrected.npy", np.array([(r[0], r[1]) for r in rows]))
print(f"\nwrote ../results/ceiling_final_probe.csv     (run_id {stamp})")
print(f"wrote ../results/edge_artifact_test.csv")
print(f"wrote ../results/upper_fi_corrected.npy      (I, midpoint rate) -- the corrected stretch")
print(f"elapsed {time.time() - T0:.0f} s")
print("\nNo archived result or gated script was modified.")
