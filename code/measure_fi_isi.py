"""THE COMPLETE HH f-I, RE-MEASURED WITH AN ISI RATE. 2026-12-11.

WHY. hh_fi_corrected_full.npy (the pipeline truth until now) counts midpoint crossings in a 0.98 s
window, so every rate carries a +-1 cycle (~1 Hz) quantization; it is why the floor read 54.08 Hz
by count and 53.0 Hz by the 0 mV count, and why the curve is not monotonic (0.0044 nA reads above
0.0045 nA). measure_floor_isi.py showed the ISI rate is clean there (floor 53.63 Hz, strictly
monotonic). Larry's decision 2026-12-11: move the pipeline truth to ISI rates.

PROTOCOL. Identical to measure_interior_corrected.py / measure_floor_isi.py (T = 1300 ms, last
1000 ms, dt = 0.025 ms, 1% trimmed each end), at EXACTLY the 110 currents of
hh_fi_corrected_full.npy, so the two files can be compared point by point.

CONTROLS THAT CAN FAIL.
  * interior (I <= 0.038): the count rate must equal hh_fi_corrected_full.npy to 1e-6 Hz,
    otherwise the protocol drifted and nothing is written.
  * every firing point must yield an ISI rate (>= 2 crossings); a quiet point must stay quiet.
  The upper stretch (I > 0.038) came from probe_ceiling_final.py; any count difference there is
  REPORTED, not fatal.

WRITES results/hh_fi_isi_full.npy  (I, rate_isi_Hz; 0 where the trace is quiescent)
       results/hh_fi_isi_full.csv  (both rates, n_isi, cv, pp)
Touches nothing else. ground_truth.py reads the .npy once it exists.

Run from code/, in the jaxley venv:   python3 measure_fi_isi.py
"""
import os, sys, csv, io, time, contextlib
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

_orig_clip = jnp.clip
def _clip_compat(x, *args, **kw):                 # same jaxley/jax compatibility shim as the probes
    if "a_min" in kw:
        kw["min"] = kw.pop("a_min")
    if "a_max" in kw:
        kw["max"] = kw.pop("a_max")
    return _orig_clip(x, *args, **kw)
jnp.clip = _clip_compat

import jaxley as jx
from jaxley.channels import HH

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from spike_counter import midpoint_rate, isi_rate

T0 = time.time()
DT, I_DELAY, T, SS = 0.025, 50.0, 1300.0, 1000.0
REF = np.load("../results/hh_fi_corrected_full.npy")
GRID = REF[:, 0]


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


print(f"FULL f-I BY ISI  T={T:.0f} ms, window {SS:.0f} ms, dt {DT} ms, {len(GRID)} currents")
print(f"  {'I (nA)':>8} {'count':>9} {'ref':>9} {'ISI':>9} {'n_ISI':>6} {'pp':>7}")
rows, fatal, upper_diff = [], [], []
for I, ref in zip(GRID, REF[:, 1]):
    seg = trace(float(I))
    r_cnt, pp, _ = midpoint_rate(seg, DT)
    r_isi, n_isi, cv = isi_rate(seg, DT)
    if r_cnt > 0 and not np.isfinite(r_isi):
        fatal.append((float(I), "firing but < 2 crossings"))
    if r_cnt == 0:
        r_isi = 0.0
    d = abs(r_cnt - ref)
    if I <= 0.038 + 1e-12 and d > 1e-6:
        fatal.append((float(I), f"count {r_cnt:.6f} vs archived {ref:.6f}"))
    elif I > 0.038 + 1e-12 and d > 1e-6:
        upper_diff.append((float(I), d))
    rows.append((float(I), r_cnt, ref, r_isi, n_isi, cv, pp))
    print(f"  {I:8.4f} {r_cnt:9.3f} {ref:9.3f} {r_isi:9.3f} {n_isi:6d} {pp:7.2f}", flush=True)

if fatal:
    print("\nSTOP. Controls failed, nothing written:")
    for x in fatal:
        print("  ", x)
    sys.exit(1)

arr = np.array(rows)
fir = arr[arr[:, 3] > 0]
inc = np.diff(fir[:, 3])
print("\n" + "=" * 78)
print(f"firing from I = {fir[0, 0]} to {fir[-1, 0]} nA")
print(f"floor (ISI) {fir[0, 3]:.3f} Hz   peak (ISI) {fir[:, 3].max():.3f} Hz")
print(f"max |ISI - count| over firing points: {np.max(np.abs(fir[:, 3] - fir[:, 1])):.3f} Hz")
print(f"ISI curve strictly increasing over the firing branch: {bool(np.all(inc > 0))}"
      + ("" if np.all(inc > 0) else f"  (decreases at I = {[round(x, 4) for x in fir[1:, 0][inc <= 0]]})"))
print(f"count curve strictly increasing (old truth):          {bool(np.all(np.diff(fir[:, 1]) > 0))}")
if upper_diff:
    print(f"upper stretch: count differs from the archived probe at {len(upper_diff)} points, "
          f"max {max(d for _, d in upper_diff):.4f} Hz (reported, not fatal)")
else:
    print("upper stretch: count matches the archived probe at every point")
print("=" * 78)

np.save("../results/hh_fi_isi_full.npy", arr[:, [0, 3]])
stamp = time.strftime("%Y%m%d_%H%M%S")
with open("../results/hh_fi_isi_full.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run_id", "T_ms", "window_ms", "dt_ms", "I_nA", "rate_count_Hz", "rate_count_archived_Hz",
                "rate_isi_Hz", "n_isi", "isi_cv", "pp_trim_mV"])
    for r in rows:
        w.writerow([stamp, T, SS, DT, *r[:6], round(r[6], 3)])
print(f"wrote ../results/hh_fi_isi_full.npy and .csv (run_id {stamp}), elapsed {time.time() - T0:.0f} s")
