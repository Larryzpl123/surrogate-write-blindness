"""BRACKET THE DEPOLARIZATION BLOCK. Diagnostic run, added 2026-09-23.

WHY THIS EXISTS. results/hh_fi.npy samples I on a 0.001 grid from 0 to 0.029 and then jumps
straight to 0.04. So:

    I = 0.029   measured, 115 Hz, the cell is FIRING
    I = 0.029 to 0.040   NO DATA AT ALL
    I = 0.040   measured, 0 Hz

Every statement the paper makes about the block ceiling lives in that hole. `_BLOCK_I = 0.030`
in run_surrogate_blindness.py is a hardcoded constant, not a data point, and matched_params.py
calls 0.029 "depol-block onset current" while the archive says the cell fires 115 Hz there.
Concretely: a 125 Hz request maps to I = 0.03328, which is INSIDE the hole, so "125 Hz yields
0 Hz from the real cell" is currently produced by the constant, not by JAXLEY. (A 140 Hz
request maps to I = 0.04096, which IS measured.)

WHAT IT DOES NOT DO. It does not touch results/hh_fi.npy, measure_hh_fi.py, or any gated
script, and it is deliberately NOT in run_all.sh. It writes two new files under results/.

TWO PASSES, ON PURPOSE.
  Pass A uses the ARCHIVED protocol byte for byte (T=300, I_DELAY=50, SS_MS=200), so its
         points sit on the same 5 Hz grid as hh_fi.npy and can be spliced onto that curve.
  Pass B uses a 1000 ms window (1 Hz grid) at the same currents plus three in-band controls,
         to test whether the 105/105/105/105/110/110/110/115 plateau at the top of the band
         is a real flattening or an artifact of counting spikes in 200 ms.

CONTROL POINTS THAT CAN ACTUALLY FAIL. Pass A re-measures I = 0.029 and I = 0.040, both of
which are in the archive. If either disagrees, the jax/jaxley/hardware stack has moved since
2026-07-28 and the new points MUST NOT be spliced onto the old curve. The script exits 1.

Run from code/, with the venv that has jaxley:
    source ../../.venv/bin/activate
    python measure_block_bracket.py
"""
import os, sys, csv, time
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

# --- compat shim, copied verbatim from measure_hh_fi.py: jaxley 0.13.0 calls
#     jnp.clip(x, a_max=...); this jax removed a_min/a_max (now min/max). ---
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

DT = 0.025          # ms, same as measure_hh_fi.py
I_DELAY = 50.0      # ms, same
THRESH = 0.0        # mV, upward crossing = spike, same

# Pass A: the ARCHIVED protocol. Do not change these two numbers; they define comparability.
A_T, A_SS = 300.0, 200.0
# Pass B: long window. 1000 ms -> 1 Hz resolution.
B_T, B_SS = 1300.0, 1000.0

BRACKET = np.round(np.arange(0.029, 0.0401, 0.001), 4)     # the 12 unmeasured-window points
B_EXTRA = np.array([0.026, 0.027, 0.028])                  # in-band controls, pass B only


def measure(i_amp, T, SS):
    """Returns (rate_Hz, v_late_mV, is_depol_block). Identical logic to measure_hh_fi.py."""
    cell = jx.Cell()
    cell.insert(HH())
    cell.record("v")
    stim = jx.step_current(i_delay=I_DELAY, i_dur=T - I_DELAY, i_amp=float(i_amp),
                           delta_t=DT, t_max=T)
    cell.stimulate(stim)
    v = np.asarray(jx.integrate(cell, delta_t=DT)).ravel()
    seg = v[int((T - SS) / DT):]
    above = seg > THRESH
    spikes = int(np.sum((~above[:-1]) & (above[1:])))
    rate = spikes / (SS / 1000.0)
    v_late = float(np.mean(v[int((T - 30.0) / DT):]))
    block = rate < 1.0 and v_late > -40.0        # not firing AND sitting depolarized
    return rate, v_late, block


# ============================ pass A ============================
print(f"PASS A  archived protocol (T={A_T:.0f} ms, window={A_SS:.0f} ms -> {1000/A_SS:.1f} Hz grid)")
print(f"  {'I (nA)':>8} {'rate (Hz)':>10} {'Vlate (mV)':>11}  flag")
t0 = time.time()
A_rows = []
for I in BRACKET:
    r, vl, blk = measure(float(I), A_T, A_SS)
    A_rows.append((float(I), r, vl, bool(blk)))
    print(f"  {I:8.4f} {r:10.1f} {vl:11.1f}  {'DEPOL BLOCK' if blk else ('silent' if r == 0 else '')}")

# ============================ controls ============================
arch_map = {round(float(i), 4): float(r) for i, r in np.load("../results/hh_fi.npy")}
new_map = {round(I, 4): r for I, r, _, _ in A_rows}
print("\nCONTROLS  new run vs results/hh_fi.npy (these can fail, and the splice depends on them)")
fail = False
for I in [0.029, 0.040]:
    want, got = arch_map.get(round(I, 4)), new_map.get(round(I, 4))
    ok = want is not None and got is not None and abs(got - want) < 1e-9
    print(f"  I={I:.4f}   archive={want}   this run={got}   {'OK' if ok else '*** MISMATCH ***'}")
    fail |= not ok
if fail:
    print("\nSTOP. The stack has moved since the archived run. Do NOT splice these points onto\n"
          "hh_fi.npy, and do not quote them beside the archived numbers. Nothing was written.")
    sys.exit(1)

# ============================ pass B ============================
print(f"\nPASS B  long window (T={B_T:.0f} ms, window={B_SS:.0f} ms -> {1000/B_SS:.1f} Hz grid)")
print(f"  {'I (nA)':>8} {'rate (Hz)':>10} {'Vlate (mV)':>11}  flag")
B_rows = []
for I in np.concatenate([B_EXTRA, BRACKET]):
    r, vl, blk = measure(float(I), B_T, B_SS)
    B_rows.append((float(I), r, vl, bool(blk)))
    print(f"  {I:8.4f} {r:10.1f} {vl:11.1f}  {'DEPOL BLOCK' if blk else ('silent' if r == 0 else '')}")

# ============================ verdict, all COMPUTED ============================
print("\n" + "=" * 72)
firing_B = [(I, r) for I, r, vl, blk in B_rows if r > 0]
block_B = [(I, r, vl) for I, r, vl, blk in B_rows if blk]
silent_nb = [(I, r, vl) for I, r, vl, blk in B_rows if r == 0 and not blk]

last_fire = max(I for I, r in firing_B) if firing_B else None
first_block = min(I for I, r, vl in block_B) if block_B else None
ceiling = max(r for I, r in firing_B) if firing_B else None

print(f"highest rate observed anywhere in pass B : {ceiling} Hz")
print(f"highest current still FIRING             : {last_fire}")
print(f"lowest current in DEPOL BLOCK            : {first_block}")
if first_block is not None and last_fire is not None:
    print(f"block onset now bracketed to             : ({last_fire:.4f}, {first_block:.4f}]"
          f"   width {first_block - last_fire:.4f} nA")
else:
    print("block onset NOT bracketed by this grid. Extend the grid upward and re-run.")
if silent_nb:
    print(f"NOTE: {len(silent_nb)} point(s) went silent WITHOUT a depolarized plateau "
          f"(rate 0, Vlate <= -40). Those are not depol block: {[round(I,4) for I,_,_ in silent_nb]}")

I_125 = 0.03328        # where a 125 Hz request lands under the surrogate (derived, see docstring)
hit = [(I, r, blk) for I, r, vl, blk in B_rows if abs(I - I_125) <= 0.0005]
print(f"\nthe 125 Hz demo sits at I = {I_125}. Nearest measured point(s): "
      f"{[(round(I,4), r, blk) for I, r, blk in hit] if hit else 'none within 0.0005'}")
print("If that point FIRES, the 125 Hz row of run_surrogate_blindness.py Part 1 is wrong and")
print("the band's upper edge is above 115 Hz. If it is in DEPOL BLOCK, the paper's claim is")
print("confirmed by measurement for the first time and _BLOCK_I should be set from this run.")
print("=" * 72)

# ============================ write, with a run identifier ============================
stamp = time.strftime("%Y%m%d_%H%M%S")
np.save("../results/hh_fi_block_bracket.npy", np.array([(I, r) for I, r, _, _ in A_rows]))
out = "../results/hh_fi_block_bracket.csv"
with open(out, "w", newline="") as f:                 # "w", NOT "a" -- see robustness_gNaK.csv
    w = csv.writer(f)
    w.writerow(["run_id", "pass", "protocol_T_ms", "window_ms", "I_nA", "rate_Hz", "Vlate_mV", "depol_block"])
    for tag, T, SS, rows in [("A", A_T, A_SS, A_rows), ("B", B_T, B_SS, B_rows)]:
        for I, r, vl, blk in rows:
            w.writerow([stamp, tag, T, SS, I, r, round(vl, 2), blk])
print(f"\nwrote ../results/hh_fi_block_bracket.npy  (pass A only, same ruler as hh_fi.npy)")
print(f"wrote {out}  (both passes, run_id {stamp})")
print(f"elapsed {time.time() - t0:.0f} s")
print("\nhh_fi.npy was NOT modified.")
