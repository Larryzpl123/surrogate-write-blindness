"""WHAT ACTUALLY HAPPENS AT THE TOP OF THE BAND. Diagnostic run, added 2026-09-23.

WHY THIS EXISTS. measure_block_bracket.py (run 2026-09-23) found that the cell fires up to
I = 0.038 at 124 Hz, so the band's upper edge is NOT 115 Hz. But it also found something the
paper has no account of:

    I = 0.038   124 Hz   Vlate = -47.5      firing
    I = 0.039     0 Hz   Vlate = -49.8      rate zero
    I = 0.040     0 Hz   Vlate = -46.9      rate zero

Vlate at the two ZERO-rate points is indistinguishable from Vlate at the firing points. A
depolarized plateau would sit above -40 mV; rest would sit near -65. Neither is what this is.
So whatever ends the band is NOT depolarization block as the manuscript's Methods defines it
("a return of the rate to zero accompanied by a sustained depolarized membrane plateau"), and
measure_hh_fi.py's `block = rate < 1.0 and v_late > -40.0` cannot see it.

THE HYPOTHESIS THIS TESTS, and it is only a hypothesis until this script runs: spike amplitude
collapses, the peaks stop crossing the 0 mV detector, and the counter reads 0 while the cell is
still oscillating. If that is right, "rate = 0" above 0.038 is a THRESHOLD ARTIFACT, not a rate,
and the real end of the band is somewhere else.

HOW IT DISTINGUISHES THE CASES. For each current it reports, over the steady-state window, the
membrane minimum, maximum, mean and peak-to-peak, plus upward-crossing counts at SEVEN
thresholds from -50 to +10 mV. The three candidate regimes separate on those numbers alone:

    regime                          peak-to-peak   mean V    crossings at 0    at -30
    spiking                            > 60 mV     ~ -48         > 0            > 0
    subthreshold oscillation            5-40 mV    ~ -48           0            > 0
    depolarization block                 < 2 mV    > -40           0              0
    quiescent at rest                    < 2 mV    ~ -65           0              0

The classification printed at the end is COMPUTED from those columns, never asserted, and it
prints UNCLASSIFIED rather than guessing when a row matches nothing.

WHAT IT DOES NOT DO. It does not touch results/hh_fi.npy, measure_hh_fi.py, matched_params.py
or any gated script, and it is not in run_all.sh.

Run from code/, with the venv that has jaxley:
    source ../../.venv/bin/activate
    python probe_block_mechanism.py
"""
import os, sys, csv, io, time, contextlib
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

# compat shim, verbatim from measure_hh_fi.py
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
T, SS = 1300.0, 1000.0                 # same protocol as measure_block_bracket.py pass B
THRESHOLDS = [-50.0, -40.0, -30.0, -20.0, -10.0, 0.0, 10.0]

FINE = np.round(np.arange(0.0380, 0.04101, 0.0001), 5)      # bracket the cliff to 0.0001 nA
COARSE = np.array([0.042, 0.045, 0.050, 0.060, 0.080, 0.100, 0.150, 0.200, 0.300])
GRID = np.concatenate([FINE, COARSE])
TRACE_AT = [0.0380, 0.0390, 0.0400, 0.0450, 0.0600, 0.1000]  # traces saved for plotting


def trace(i_amp):
    """Steady-state membrane trace. jaxley's constructor chatter is swallowed, not the data."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cell = jx.Cell()
        cell.insert(HH())
        cell.record("v")
        cell.stimulate(jx.step_current(i_delay=I_DELAY, i_dur=T - I_DELAY, i_amp=float(i_amp),
                                       delta_t=DT, t_max=T))
        v = np.asarray(jx.integrate(cell, delta_t=DT)).ravel()
    return v[int((T - SS) / DT):]


def crossings(seg, th):
    a = seg > th
    return int(np.sum((~a[:-1]) & (a[1:])))


def classify(pp, vmean, c0, c30):
    """Returns a label derived ONLY from the measured columns. Says so when nothing matches."""
    if pp < 2.0 and vmean > -40.0:
        return "DEPOL BLOCK (depolarized, not oscillating)"
    if pp < 2.0 and vmean <= -40.0:
        return "quiescent, NOT depolarized"
    if c0 > 0:
        return "spiking (peaks cross 0 mV)"
    if c30 > 0:
        return "OSCILLATING below the 0 mV detector -- rate=0 is a threshold artifact"
    return "UNCLASSIFIED -- read the trace"


print(f"protocol T={T:.0f} ms, steady window {SS:.0f} ms, dt={DT} ms, {len(GRID)} currents")
hdr = f"  {'I (nA)':>8} {'Vmin':>7} {'Vmax':>7} {'Vmean':>7} {'p-p':>7} " + \
      " ".join(f"{('x' + str(int(t))):>5}" for t in THRESHOLDS) + "   regime"
print(hdr)
t0 = time.time()
rows, traces = [], {}
for I in GRID:
    seg = trace(float(I))
    vmin, vmax, vmean = float(seg.min()), float(seg.max()), float(seg.mean())
    pp = vmax - vmin
    cs = [crossings(seg, t) for t in THRESHOLDS]
    c0 = cs[THRESHOLDS.index(0.0)]
    c30 = cs[THRESHOLDS.index(-30.0)]
    lab = classify(pp, vmean, c0, c30)
    rows.append((float(I), vmin, vmax, vmean, pp, cs, lab))
    print(f"  {I:8.4f} {vmin:7.1f} {vmax:7.1f} {vmean:7.1f} {pp:7.1f} " +
          " ".join(f"{c:5d}" for c in cs) + f"   {lab}")
    if round(float(I), 4) in [round(x, 4) for x in TRACE_AT]:
        traces[f"I_{I:.4f}"] = seg[:int(200.0 / DT)].astype(np.float32)   # first 200 ms of the window

# ============================ controls that can fail ============================
prev = {}
try:
    with open("../results/hh_fi_block_bracket.csv") as f:
        for d in csv.DictReader(f):
            if d["pass"] == "B":
                prev[round(float(d["I_nA"]), 4)] = float(d["rate_Hz"])
except FileNotFoundError:
    print("\nCONTROLS SKIPPED: results/hh_fi_block_bracket.csv not found. Run "
          "measure_block_bracket.py first; without it these currents have nothing to check against.")
    prev = None

if prev:
    print("\nCONTROLS  0 mV crossing rate here vs measure_block_bracket.py pass B (same protocol)")
    fail = False
    for I in [0.0380, 0.0400]:
        k = round(I, 4)
        want = prev.get(k)
        got_cs = [r for r in rows if round(r[0], 4) == k]
        got = got_cs[0][5][THRESHOLDS.index(0.0)] / (SS / 1000.0) if got_cs else None
        ok = want is not None and got is not None and abs(got - want) < 1e-9
        print(f"  I={I:.4f}   bracket run={want} Hz   this run={got} Hz   {'OK' if ok else '*** MISMATCH ***'}")
        fail |= not ok
    if fail:
        print("\nSTOP. Two runs of the same protocol disagree. Nothing was written; resolve that first.")
        sys.exit(1)

# ============================ verdict, all COMPUTED ============================
print("\n" + "=" * 100)
spiking = [r for r in rows if r[6].startswith("spiking")]
osc = [r for r in rows if r[6].startswith("OSCILLATING")]
blk = [r for r in rows if r[6].startswith("DEPOL BLOCK")]
quiet = [r for r in rows if r[6].startswith("quiescent")]
unk = [r for r in rows if r[6].startswith("UNCLASSIFIED")]

print(f"spiking: {len(spiking)}   oscillating-below-detector: {len(osc)}   "
      f"depol block: {len(blk)}   quiescent: {len(quiet)}   unclassified: {len(unk)}")

last_spk = max(r[0] for r in spiking) if spiking else None
first_osc = min(r[0] for r in osc) if osc else None
first_blk = min(r[0] for r in blk) if blk else None

print(f"\nhighest current with peaks above 0 mV     : {last_spk}")
print(f"lowest current oscillating below 0 mV      : {first_osc}")
print(f"lowest current in true depolarization block: {first_blk}")

if osc:
    print("\n--> The 0 mV spike detector reads ZERO while the cell is still oscillating. Every")
    print("    'rate = 0' at and above that current is a DETECTOR result, not a firing rate, and")
    print("    the band's upper edge cannot be read off the f-I curve as measured. measure_hh_fi.py's")
    print("    `block = rate < 1.0 and v_late > -40.0` returns False on exactly these points.")
    lo = min(r[0] for r in osc)
    pp_at = [r[4] for r in osc if r[0] == lo][0]
    print(f"    At I = {lo}: peak-to-peak {pp_at:.1f} mV, so the cell is not quiescent.")
if blk:
    print(f"\n--> True depolarization block (p-p < 2 mV, mean V > -40) first appears at I = {first_blk}.")
    print("    THAT is the number the manuscript's block ceiling should be derived from.")
elif not blk:
    print("\n--> NO current on this grid shows true depolarization block (p-p < 2 mV AND mean V > -40).")
    print("    The manuscript's Methods sentence describing block by a depolarized plateau is not")
    print("    satisfied anywhere tested. Extend the grid upward before writing anything about a ceiling.")
if unk:
    print(f"\n--> {len(unk)} row(s) matched no regime: {[round(r[0], 4) for r in unk]}. Plot those traces.")
print("=" * 100)

# ============================ write, with a run identifier ============================
stamp = time.strftime("%Y%m%d_%H%M%S")
out = "../results/block_mechanism_probe.csv"
with open(out, "w", newline="") as f:                     # "w", NOT "a"
    w = csv.writer(f)
    w.writerow(["run_id", "T_ms", "window_ms", "I_nA", "Vmin_mV", "Vmax_mV", "Vmean_mV", "pp_mV"] +
               [f"xings_at_{int(t)}mV" for t in THRESHOLDS] + ["regime"])
    for I, vmin, vmax, vmean, pp, cs, lab in rows:
        w.writerow([stamp, T, SS, I, round(vmin, 2), round(vmax, 2), round(vmean, 2), round(pp, 2)]
                   + cs + [lab])
np.savez_compressed("../results/block_mechanism_traces.npz", dt=DT, window_ms=SS, **traces)
print(f"\nwrote {out}  (run_id {stamp})")
print(f"wrote ../results/block_mechanism_traces.npz  ({len(traces)} traces, first 200 ms of the window)")
print(f"elapsed {time.time() - t0:.0f} s")
print("\nhh_fi.npy, measure_hh_fi.py and matched_params.py were NOT modified.")
