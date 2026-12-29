"""Canonical f-I archive for the excitability-class result. Measures each model over a clean
grid (silent -> onset -> rise -> end of oscillation) with ONE shared measurement, and saves
results/fi_<MODEL>.npy with columns

    [I (uA/cm^2), rate_Hz, Vlate_mV, pp_mV, rate_0mV_Hz, rate_count_Hz]

rate_Hz is the ISI rate from ground_truth.isi_rate (1000 / mean interval between upward crossings of
the trace's own midpoint, located to sub-sample precision; 1% trimmed each end; 0 if peak-to-peak
<= 1 mV). If a firing trace has fewer than two crossings in the 700 ms window, that point is
re-simulated with a 3000 ms window. rate_count_Hz is the midpoint COUNT (the 2026-12-11 morning
version of this file); rate_0mV_Hz is the original fixed-threshold count. Consumers read columns 0
and 1. Why ISI: a count over 700 ms is quantized to 1.43 Hz, which is half of the CS-I floor.

1.5.0 change (2026-12-11): until 1.4.0 this counted `V > 0 mV`, which stops counting while the
spike is still 40-69 mV peak-to-peak, so every archived upper edge ("block") was wrong
(probe_cs_block.py, 2026-09-23). The grids now also bracket the true end of oscillation that
probe_cs_block.py found: HH (155,160], CS-II (190,195], CS-I (175,180], WB (24,26].

Run one model per call (stays under the shell time limit):
    python3 gen_canonical_fi.py HH | WB | CSI | CSII
"""
import sys, numpy as np
from scipy.integrate import odeint
from measure_cs_fi import CS
from measure_real_cells import HH, WB
from spike_counter import midpoint_rate, isi_rate

MODELS = {"HH": HH(), "WB": WB(), "CSI": CS("I"), "CSII": CS("II")}

# per-model current grid (uA/cm^2): FINE onset segment (to resolve the jump/floor) + main sweep +
# high-I points that bracket the end of oscillation. Rounded to 3 decimals BEFORE np.unique, which
# otherwise keeps 7.0 and 7.000000000000001 as two points.
GRIDS = {
    "HH":   np.unique(np.round(np.r_[np.arange(0, 20, 1.0), np.arange(6.0, 7.5, 0.1), 25, 30, 40, 60, 80,
                            np.arange(100, 171, 5.0), 200, 300], 3)),
    "WB":   np.unique(np.round(np.r_[np.arange(0, 5, 0.25), np.arange(0.14, 0.30, 0.02), 6, 8, 12,
                            np.arange(16, 31, 1.0), 40, 80, 150], 3)),
    "CSI":  np.unique(np.round(np.r_[np.arange(0, 42, 2.0), np.arange(8.0, 9.2, 0.1), 60, 100,
                            np.arange(150, 201, 5.0), 250, 350, 500], 3)),
    "CSII": np.unique(np.round(np.r_[np.arange(0, 42, 2.0), np.arange(7.10, 7.30, 0.02), 60, 100,
                            np.arange(150, 201, 5.0), 250, 350, 500], 3)),
}


def _run(model, I, T, dt):
    t = np.arange(0, T, dt)
    return odeint(model.ode, model.rest(), t, args=(float(I),))[:, 0]


def fi(model, I, T=1000.0, dt=0.05, last=700.0, T_long=3300.0, last_long=3000.0):
    V = _run(model, I, T, dt)
    seg = V[int((T - last) / dt):]
    r_mid, pp, r_0 = midpoint_rate(seg, dt)
    r_isi = isi_rate(seg, dt)[0] if r_mid > 0 else 0.0
    if r_mid > 0 and not np.isfinite(r_isi):              # < 2 crossings: lengthen the window
        r_isi = isi_rate(_run(model, I, T_long, dt)[int((T_long - last_long) / dt):], dt)[0]
        if not np.isfinite(r_isi):
            raise RuntimeError(f"I={I}: fewer than 2 crossings even in {last_long:.0f} ms")
    v_late = float(np.mean(V[int((T - 30.0) / dt):]))
    return r_isi, v_late, pp, r_0, r_mid


if __name__ == "__main__":
    name = sys.argv[1]
    model, grid = MODELS[name], GRIDS[name]
    rows = []
    for I in grid:
        r, vlate, pp, r0, rc = fi(model, I)
        rows.append((float(I), r, vlate, pp, r0, rc))
        np.save(f"../results/fi_{name}.npy", np.array(rows))   # incremental: survives a timeout
        flag = "  [0 mV counter disagrees]" if abs(rc - r0) > 2 else ""
        print(f"{name:4}  I={I:7.2f}  rate(ISI)={r:7.2f} Hz  count={rc:6.1f}  pp={pp:6.1f} mV  0mV={r0:6.1f}  "
              f"Vlate={vlate:6.1f}{flag}", flush=True)
    arr = np.array(rows)
    fired = arr[arr[:, 1] > 0]
    rheo = fired[0, 0] if len(fired) else np.nan
    floor = fired[0, 1] if len(fired) else np.nan
    last_osc = fired[-1, 0] if len(fired) else np.nan
    after = arr[(arr[:, 0] > last_osc) & (arr[:, 1] == 0)]
    first_quiet = after[0, 0] if len(after) else np.nan
    onset_ok = abs(fired[0, 5] - fired[0, 4]) <= 2 if len(fired) else False
    print(f"=== {name}: rheobase ~{rheo:.2f}  floor (ISI rate at onset) {floor:.2f} Hz (count {fired[0, 5]:.2f})  "
          f"peak {fired[:, 1].max():.1f} Hz  end of oscillation in ({last_osc}, {first_quiet}] uA/cm2")
    print(f"    onset check: midpoint and 0 mV counters agree within 2 Hz at onset: {onset_ok}")
    small = arr[(arr[:, 3] > 1.0) & (arr[:, 3] < 20.0)]
    if len(small):
        print(f"    small-amplitude oscillations (1 < pp < 20 mV) counted as firing at I = "
              f"{', '.join(f'{x:g}' for x in small[:, 0])}  <- inspect")
    print(f"    saved ../results/fi_{name}.npy")
