"""DOES THE 0 mV DETECTOR BUG ALSO HIT THE SciPy CURVES? Diagnostic, 2026-09-23. Pure numpy/scipy.

WHY THIS EXISTS. On 2026-09-23 the JAXLEY curve's "depolarization block" turned out to be the
spike peak drifting 0.9 mV across the fixed `THRESH = 0.0` detector while the cell went on
oscillating at 67 mV peak-to-peak (see probe_block_mechanism.py and the warning block at the
top of CLAUDE.md). Every other f-I curve in this project counts spikes the same way:

    measure_cs_fi.fi        `above = V > 0.0`      -> fi_CSI.npy, fi_CSII.npy
    measure_real_cells.fi   `above = V > thresh`, thresh=0.0   -> fi_HH.npy, fi_WB.npy
    robustness_sweep.rate   `ab = V > 0.0`         -> robustness_gNaK.csv, the block_uA column

All four archived curves report a ceiling. This checks whether any of those ceilings is the
same artifact, using the amplitude-INDEPENDENT detector: upward crossings of each trace's own
midpoint, (Vmin + Vmax) / 2, with the first and last 1% of the window trimmed.

WHAT IT CHECKS.
  PART A  each archived curve, swept upward from its last firing point past where the archive
          reports zero, to find where the oscillation ACTUALLY dies.
  PART B  the block_uA column of robustness_gNaK.csv, re-derived for all ten conductance
          combos with the midpoint detector and bisected to 5 uA/cm2. That column currently
          comes from a four-point probe grid [80, 130, 200, 300] and a 0 mV counter; Methods
          line 59 of the manuscript cites it.

WHAT IT DOES NOT DO. Touches no gated script, no archived result, not in run_all.sh. It writes
two new CSVs and leaves robustness_gNaK.csv alone.

Needs only numpy + scipy (no jaxley). Run from code/:
    python3 probe_cs_block.py
"""
import os, csv, time
import numpy as np
from scipy.integrate import odeint
from measure_cs_fi import CS
from measure_real_cells import HH as HHsp, WB

os.chdir(os.path.dirname(os.path.abspath(__file__)))
T0 = time.time()

TRIM = 0.01
# Protocols are each model's OWN archived protocol, so PART A is comparable to its own curve.
PROTO = {                       # name: (model factory, T, dt, last_ms, archive file, sweep grid)
    "CS-II": (lambda: CS("II"), 1000.0, 0.1, 700.0, "fi_CSII", np.arange(150, 281, 5.0)),
    "CS-I":  (lambda: CS("I"),  1000.0, 0.1, 700.0, "fi_CSI",  np.arange(150, 281, 5.0)),
    "WB":    (WB,               1000.0, 0.05, 700.0, "fi_WB",  np.arange(20, 81, 2.0)),
    "HH-sp": (HHsp,             1000.0, 0.05, 700.0, "fi_HH",  np.arange(60, 201, 5.0)),
}


def seg_of(model, I, rest, T, dt, last):
    t = np.arange(0, T, dt)
    V = odeint(model.ode, rest, t, args=(float(I),))[:, 0]
    s = V[int((T - last) / dt):]
    k = int(len(s) * TRIM)
    return s[k:len(s) - k]


def xings(s, th):
    a = s > th
    return int(np.sum((~a[:-1]) & (a[1:])))


def analyse(model, I, rest, T, dt, last):
    """Returns (pp, midpoint rate Hz, 0 mV rate Hz, mean V). The midpoint rate is divided by
    the TRIMMED window's own duration, not by `last`."""
    s = seg_of(model, I, rest, T, dt, last)
    pp = float(s.max() - s.min())
    dur = len(s) * dt / 1000.0
    r_mid = 0.0 if pp <= 1.0 else xings(s, float((s.min() + s.max()) / 2.0)) / dur
    return pp, r_mid, xings(s, 0.0) / dur, float(s.mean())


# ============================ PART A ============================
print("PART A  each archived curve, swept past the point where it reports zero.")
print(f"  {'model':>6} {'I':>7} {'rate_mid':>9} {'rate_0mV':>9} {'pp':>8} {'Vmean':>7}  state")
rowsA, summary = [], {}
for name, (mk, T, dt, last, arch, grid) in PROTO.items():
    m = mk()
    rest = m.rest()
    d = np.load(f"../results/{arch}.npy")
    aI, ar = d[:, 0], d[:, 1]
    nz = np.nonzero(ar > 0)[0][-1]
    arch_last_fire, arch_first_zero = float(aI[nz]), float(aI[nz + 1])
    for I in grid:
        pp, rm, r0, vm = analyse(m, I, rest, T, dt, last)
        state = "OSCILLATING" if rm > 0 else "quiescent"
        rowsA.append((name, float(I), rm, r0, pp, vm, state))
        print(f"  {name:>6} {I:7.1f} {rm:9.1f} {r0:9.1f} {pp:8.2f} {vm:7.1f}  {state}"
              + ("   <- archive first reports 0 here" if abs(I - arch_first_zero) < 1e-9 else ""))
    osc = [r for r in rowsA if r[0] == name and r[2] > 0]
    dead = [r for r in rowsA if r[0] == name and r[2] == 0]
    lastosc = max((r[1] for r in osc), default=None)
    firstdead = min((r[1] for r in dead if lastosc is not None and r[1] > lastosc), default=None)
    summary[name] = (arch_last_fire, arch_first_zero, lastosc, firstdead,
                     max((r[2] for r in osc), default=0.0))
    print()

print("=" * 96)
print(f"  {'model':>6} {'archive says 0 at':>18} {'really oscillates to':>21} "
      f"{'true block in':>16} {'peak rate seen':>15}")
for name, (alf, afz, lo, fd, pk) in summary.items():
    br = f"({lo}, {fd}]" if (lo is not None and fd is not None) else "NOT BRACKETED"
    print(f"  {name:>6} {afz:18.1f} {(lo if lo is not None else float('nan')):21.1f} "
          f"{br:>16} {pk:14.1f} Hz")
misreported = [n for n, (alf, afz, lo, fd, pk) in summary.items()
               if lo is not None and lo >= afz]
if misreported:
    print(f"\n  --> MISREPORTED by the 0 mV detector: {', '.join(misreported)}. In each the cell")
    print("      is still oscillating at the current the archive records as silent.")
else:
    print("\n  --> no archived curve is misreported; every ceiling is a real end of oscillation.")
print("=" * 96)

# ============================ PART B ============================
print("\nPART B  robustness_gNaK.csv block_uA re-derived with the midpoint detector.")
print("  Old column: first hit on the 4-point grid [80,130,200,300] using a 0 mV counter.")
print("  New: bisected to 5 uA/cm2 on 'does the trace still cross its own midpoint'.")
COMBOS = [(1.0, 1.0), (0.8, 1.0), (1.2, 1.0), (1.0, 0.8), (1.0, 1.2)]
RT, RDT, RLAST = 600.0, 0.05, 400.0          # robustness_sweep.py's own protocol


def oscillates(m, I, rest):
    pp, rm, r0, vm = analyse(m, I, rest, RT, RDT, RLAST)
    return rm > 0


old = {}
try:
    with open("../results/robustness_gNaK.csv") as f:
        for d in csv.DictReader(f):
            old[(d["class"], float(d["sNa"]), float(d["sK"]))] = d["block_uA"]
except FileNotFoundError:
    print("  (robustness_gNaK.csv not found; printing new values only)")

print(f"  {'class':>6} {'sNa':>4} {'sK':>4} {'old block_uA':>13} {'new bracket':>18} {'verdict':>10}")
rowsB = []
for typ in ["II", "I"]:
    for sNa, sK in COMBOS:
        m = CS(typ); m.g_na *= sNa; m.g_k *= sK
        rest = m.rest()
        lo, hi = 80.0, 80.0
        while oscillates(m, hi, rest) and hi < 1280.0:
            lo, hi = hi, hi * 2
        if oscillates(m, hi, rest):
            brk, verdict = "NOT FOUND <=1280", "extend"
        else:
            while hi - lo > 5.0:
                mid = (lo + hi) / 2
                if oscillates(m, mid, rest):
                    lo = mid
                else:
                    hi = mid
            brk = f"({lo:.0f}, {hi:.0f}]"
            o = old.get((f"CS-{typ}", sNa, sK))
            verdict = "?" if o is None else ("OK" if lo < float(o) <= hi else "WRONG")
        o = old.get((f"CS-{typ}", sNa, sK), "?")
        rowsB.append((f"CS-{typ}", sNa, sK, o, brk, verdict))
        print(f"  {'CS-' + typ:>6} {sNa:4.1f} {sK:4.1f} {str(o):>13} {brk:>18} {verdict:>10}")

wrong = [r for r in rowsB if r[5] == "WRONG"]
print(f"\n  --> {len(wrong)} of {len(rowsB)} rows have a block_uA outside the true bracket"
      + (f": {[(r[0], r[1], r[2]) for r in wrong]}" if wrong else ""))

# ============================ write ============================
stamp = time.strftime("%Y%m%d_%H%M%S")
with open("../results/cs_block_probe.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run_id", "model", "I", "rate_midpoint_Hz", "rate_0mV_Hz", "pp_mV", "Vmean_mV", "state"])
    for r in rowsA:
        w.writerow([stamp, r[0], r[1], round(r[2], 2), round(r[3], 2), round(r[4], 2),
                    round(r[5], 2), r[6]])
with open("../results/robustness_block_recheck.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run_id", "class", "sNa", "sK", "old_block_uA", "new_block_bracket", "verdict"])
    for r in rowsB:
        w.writerow([stamp] + list(r))
print(f"\nwrote ../results/cs_block_probe.csv           (run_id {stamp})")
print(f"wrote ../results/robustness_block_recheck.csv")
print(f"elapsed {time.time() - T0:.0f} s")
print("\nrobustness_gNaK.csv and every archived f-I were left untouched.")
