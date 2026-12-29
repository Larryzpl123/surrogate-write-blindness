"""THE HH FLOOR, MEASURED BY INTER-SPIKE INTERVAL INSTEAD OF BY COUNT. 2026-12-11.

WHY. The corrected curve (hh_fi_corrected_full.npy) counts midpoint crossings in a 0.98 s trimmed
window, so every rate carries a +-1 cycle quantization (~1 Hz). At onset that gives 54.08 Hz, while
the 0 mV count over 1000 ms gives 53.0 Hz: both are inside the quantization, neither is exact
(hwrite review H19/H26). ground_truth.isi_rate locates every crossing to sub-sample precision and
returns 1000 / mean(ISI), which has no counting quantization.

PROTOCOL. Identical to measure_interior_corrected.py (T = 1300 ms, last 1000 ms, dt = 0.025 ms,
1% trimmed each end), so the count column here must reproduce the archived one exactly.

CONTROL THAT CAN FAIL. At every current that is also in hh_fi_interior_corrected.csv, the count rate
must equal the archived rate_midpoint_Hz to 1e-6 Hz. If not, the protocol drifted (different jaxley,
different cell) and nothing is written.

GRID. 0.0036 -> 0.0060 nA in 0.0001 steps (onset is at 0.004; the points below it must be silent),
plus three interior checks (0.010, 0.020, 0.038).

WRITES results/hh_fi_isi_onset.csv (new file; touches nothing else, not in run_all.sh).

Run from code/, in a venv that has jaxley:
    python3 measure_floor_isi.py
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
GRID = np.round(np.r_[np.arange(0.0036, 0.00601, 0.0001), 0.010, 0.020, 0.038], 5)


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


archived = {}
with open("../results/hh_fi_interior_corrected.csv") as f:
    for d in csv.DictReader(f):
        archived[round(float(d["I_nA"]), 5)] = float(d["rate_midpoint_Hz"])

print(f"FLOOR BY ISI  T={T:.0f} ms, window {SS:.0f} ms, dt {DT} ms, {len(GRID)} currents")
print(f"  {'I (nA)':>8} {'count':>9} {'ISI':>9} {'n_ISI':>6} {'ISI cv':>8} {'pp':>7}   control")
rows, bad = [], []
for I in GRID:
    seg = trace(float(I))
    r_cnt, pp, _ = midpoint_rate(seg, DT)
    r_isi, n_isi, cv = isi_rate(seg, DT)
    ctl = ""
    if round(float(I), 5) in archived:
        ok = abs(r_cnt - archived[round(float(I), 5)]) < 1e-6
        ctl = "OK" if ok else f"*** MISMATCH (archived {archived[round(float(I), 5)]:.4f}) ***"
        if not ok:
            bad.append(float(I))
    rows.append((float(I), r_cnt, r_isi, n_isi, cv, pp))
    print(f"  {I:8.4f} {r_cnt:9.3f} {r_isi:9.3f} {n_isi:6d} {cv:8.4f} {pp:7.2f}   {ctl}", flush=True)

if bad:
    print(f"\nSTOP. Count rate differs from the archive at I = {bad}: the protocol is not the one that "
          "produced hh_fi_corrected_full.npy. Nothing written.")
    sys.exit(1)

fire = [r for r in rows if r[1] > 0]
on = fire[0]
print("\n" + "=" * 78)
print(f"onset current (first firing point on this grid): {on[0]} nA")
print(f"floor by count (0.98 s window):  {on[1]:.3f} Hz")
print(f"floor by ISI   ({on[3]} intervals): {on[2]:.3f} Hz   (ISI cv {on[4]:.4f}; ~0 means a clean limit cycle)")
print("for reference: CLAUDE.md quotes 53 Hz (0 mV count, 1000 ms); the corrected curve reads 54.08 Hz")
silent = [r for r in rows if r[0] < on[0]]
print(f"below onset: {len(silent)} currents, max pp {max(r[5] for r in silent):.3f} mV, all silent: "
      f"{all(r[1] == 0 for r in silent)}" if silent else "below onset: none on this grid")
print("=" * 78)

out = "../results/hh_fi_isi_onset.csv"
stamp = time.strftime("%Y%m%d_%H%M%S")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run_id", "T_ms", "window_ms", "dt_ms", "I_nA", "rate_count_Hz", "rate_isi_Hz",
                "n_isi", "isi_cv", "pp_trim_mV"])
    for I, rc, ri, n, cv, pp in rows:
        w.writerow([stamp, T, SS, DT, I, rc, ri, n, cv, round(pp, 3)])
print(f"wrote {out}  (run_id {stamp}), elapsed {time.time() - T0:.0f} s")
