"""THE COMPLETE HH f-I ON ONE CONSISTENT RULER. 2026-09-23, last of the probe series.

WHY THIS EXISTS. results/hh_fi.npy was measured with a 200 ms counting window (5 Hz
quantization) and a fixed 0 mV spike detector. The 2026-09-23 probes showed the detector
invents a ceiling at 115 Hz that is not there, and the 5 Hz grid is why the archive's floor
reads 55 Hz where the 1 Hz measurement and the independent SciPy implementation both say 53.
probe_ceiling_final.py rebuilt the stretch ABOVE I = 0.038 with a 1000 ms window and an
amplitude-independent detector (results/upper_fi_corrected.npy). The interior, 0.004 to 0.038,
is still only available on the old ruler, so the corrected curve cannot be assembled.

This measures the interior on the SAME protocol as the corrected upper stretch and splices the
two into one file: results/hh_fi_corrected_full.npy. That file, not hh_fi.npy, is what any
rebuilt `true_hh` / `I_BLOCK` / writable-band statement should be derived from.

    protocol       T = 1300 ms, steady window = last 1000 ms, dt = 0.025 ms
    detector       upward crossings of each trace's OWN midpoint, (Vmin+Vmax)/2,
                   with the first and last 1% of the window trimmed (jaxley leaves a
                   single-sample artifact at the window edge -- see edge_artifact_test.csv)
    also reported  the 0 mV crossing rate, so the two detectors can be compared point by
                   point across the whole band rather than only at its ends

CONTROLS THAT CAN FAIL. I = 0.004 and I = 0.038 were both measured by earlier probes on this
exact protocol (53.0 and 124.0 crossings of 0 mV per second). If either disagrees the splice
is invalid and nothing is written.

WHAT IT DOES NOT DO. Does not modify hh_fi.npy, measure_hh_fi.py, matched_params.py or any
gated script, and is not in run_all.sh.

Run from code/, with the venv that has jaxley:
    source ../../.venv/bin/activate
    python measure_interior_corrected.py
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

DT, I_DELAY, T, SS, TRIM = 0.025, 50.0, 1300.0, 1000.0, 0.01
GRID = np.round(np.arange(0.004, 0.03801, 0.0005), 5)      # 69 points, includes every
                                                           # archived grid point 0.004-0.029


def trace(i_amp):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cell = jx.Cell()
        cell.insert(HH())
        cell.record("v")
        cell.stimulate(jx.step_current(i_delay=I_DELAY, i_dur=T - I_DELAY, i_amp=float(i_amp),
                                       delta_t=DT, t_max=T))
        v = np.asarray(jx.integrate(cell, delta_t=DT)).ravel()
    return v[int((T - SS) / DT):]


def xings(s, th):
    a = s > th
    return int(np.sum((~a[:-1]) & (a[1:])))


def analyse(seg):
    n = len(seg); k = int(n * TRIM)
    core = seg[k:n - k]
    pp = float(core.max() - core.min())
    dur = len(core) * DT / 1000.0
    r_mid = 0.0 if pp <= 1.0 else xings(core, float((core.min() + core.max()) / 2.0)) / dur
    r_0 = xings(seg, 0.0) / (SS / 1000.0)
    return r_mid, r_0, pp, float(core.mean()), float(core.max())


print(f"INTERIOR SWEEP  T={T:.0f} ms, window {SS:.0f} ms, {len(GRID)} currents, "
      f"0.004 -> 0.038 step 0.0005")
print(f"  {'I (nA)':>8} {'rate_mid':>9} {'rate_0mV':>9} {'pp_trim':>8} {'Vmax':>7} {'Vmean':>7}")
rows = []
for I in GRID:
    rm, r0, pp, vmean, vmax = analyse(trace(float(I)))
    rows.append((float(I), rm, r0, pp, vmean, vmax))
    print(f"  {I:8.4f} {rm:9.1f} {r0:9.1f} {pp:8.2f} {vmax:7.1f} {vmean:7.1f}")

# ============================ controls that can fail ============================
print("\nCONTROLS  0 mV rate vs the earlier probes on this same protocol")
want = {}
try:
    for d in csv.DictReader(open("../results/floor_mechanism_probe.csv")):
        if abs(float(d["I_nA"]) - 0.004) < 1e-9:
            want[0.004] = float(d["xings_at_0mV"]) / (SS / 1000.0)
    for d in csv.DictReader(open("../results/ceiling_final_probe.csv")):
        if abs(float(d["I_nA"]) - 0.038) < 1e-9:
            want[0.038] = float(d["rate_0mV_Hz"])
except FileNotFoundError as e:
    print(f"STOP: {e.filename} not found. Run the floor and ceiling probes first."); sys.exit(1)

got = {round(r[0], 4): r[2] for r in rows}
fail = False
for I in [0.004, 0.038]:
    w, g = want.get(I), got.get(round(I, 4))
    ok = w is not None and g is not None and abs(g - w) < 1e-9
    print(f"  I={I:.4f}   earlier probe={w} Hz   this run={g} Hz   {'OK' if ok else '*** MISMATCH ***'}")
    fail |= not ok
if fail:
    print("\nSTOP. The splice would join two curves that do not agree where they meet. Nothing written.")
    sys.exit(1)

# ============================ splice ============================
up = np.load("../results/upper_fi_corrected.npy")          # (I, midpoint rate), 0.038 -> 0.100
ov_new = [r[1] for r in rows if abs(r[0] - 0.038) < 1e-9][0]
ov_up = float(up[np.argmin(np.abs(up[:, 0] - 0.038)), 1])
print(f"\nSPLICE at I = 0.038   interior sweep {ov_new:.1f} Hz   upper sweep {ov_up:.1f} Hz   "
      f"difference {abs(ov_new - ov_up):.2f} Hz")
if abs(ov_new - ov_up) > 2.0:
    print("STOP. The two halves disagree by more than 2 Hz at the join. Nothing written.")
    sys.exit(1)

full = np.vstack([np.array([(r[0], r[1]) for r in rows]), up[up[:, 0] > 0.038]])
full = full[np.argsort(full[:, 0])]

# ============================ verdict, all COMPUTED ============================
fir = full[full[:, 1] > 0]
print("\n" + "=" * 84)
print(f"CORRECTED HH f-I: {len(full)} points, I = {full[0,0]} to {full[-1,0]}")
print(f"  floor (lowest nonzero rate)      : {fir[0,1]:.1f} Hz at I = {fir[0,0]}")
print(f"  peak rate                        : {fir[:,1].max():.1f} Hz at I = {fir[np.argmax(fir[:,1]),0]}")
print(f"  highest current still oscillating: {fir[-1,0]}")
disagree = [r for r in rows if abs(r[1] - r[2]) > 2.0]
print(f"\n  the two detectors disagree by >2 Hz at {len(disagree)} of {len(rows)} interior currents"
      + (f", lowest at I = {min(r[0] for r in disagree)}" if disagree else ""))
if not disagree:
    print("  --> inside the band the 0 mV detector is CORRECT. It fails only at the upper edge,")
    print("      which is what makes the archive's interior trustworthy and its ceiling not.")
print("=" * 84)

# ============================ write ============================
stamp = time.strftime("%Y%m%d_%H%M%S")
np.save("../results/hh_fi_corrected_full.npy", full)
with open("../results/hh_fi_interior_corrected.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run_id", "T_ms", "window_ms", "trim_frac", "I_nA", "rate_midpoint_Hz",
                "rate_0mV_Hz", "pp_trim_mV", "Vmean_mV", "Vmax_mV"])
    for I, rm, r0, pp, vmean, vmax in rows:
        w.writerow([stamp, T, SS, TRIM, I, rm, r0, round(pp, 2), round(vmean, 2), round(vmax, 2)])
print(f"\nwrote ../results/hh_fi_interior_corrected.csv  (run_id {stamp})")
print(f"wrote ../results/hh_fi_corrected_full.npy     <- USE THIS, not hh_fi.npy")
print(f"elapsed {time.time() - T0:.0f} s")
print("\nhh_fi.npy was NOT modified.")
