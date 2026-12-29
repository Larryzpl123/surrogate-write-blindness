"""Oscillation amplitude at the two edges of the HH firing range (JAXLEY, archived probes of 2026-09-23).

A  lower edge: peak-to-peak voltage vs current from results/floor_mechanism_probe.csv. The trace is flat
   below onset and jumps to a full-size spike in one 0.0002 nA step.
B  upper edge: peak-to-peak vs current from results/ceiling_final_probe.csv. The amplitude shrinks
   continuously to zero; the open markers are the currents where the spike peak no longer reaches 0 mV, i.e.
   where the old fixed-threshold counter reported silence while the cell was still oscillating.

This REPRODUCES the known two-Hopf structure of the Hodgkin-Huxley equations (Troy 1978; Rinzel & Miller 1980);
it is not a new result. What the panel B markers show is this project's own point: an unstated detector
criterion invented a boundary. No simulation here, archived CSVs only. House style as make_figures.py.

Run from code/:   python3 make_edges_figure.py      -> figures/fig_edges_amplitude.{png,pdf}
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.linewidth": 0.8, "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False,
    "legend.framealpha": 1.0, "legend.fontsize": 8,
})
BLACK, VERM, BLUE = "#000000", "#D55E00", "#0072B2"


def rows(name):
    with open("../results/" + name) as f:
        return list(csv.DictReader(f))


lo = rows("floor_mechanism_probe.csv")
hi = rows("ceiling_final_probe.csv")
I_lo = np.array([float(d["I_nA"]) for d in lo]); pp_lo = np.array([float(d["pp_mV"]) for d in lo])
I_hi = np.array([float(d["I_nA"]) for d in hi]); pp_hi = np.array([float(d["pp_trim_mV"]) for d in hi])
vmax_hi = np.array([float(d["Vmax_mV"]) for d in hi])
o = np.argsort(I_lo); I_lo, pp_lo = I_lo[o], pp_lo[o]
o = np.argsort(I_hi); I_hi, pp_hi, vmax_hi = I_hi[o], pp_hi[o], vmax_hi[o]

fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)

a.plot(I_lo, pp_lo, "o", color=VERM, ms=4, label="peak-to-peak voltage")
a.set_xlabel("input current  I (nA)"); a.set_ylabel("oscillation amplitude, peak-to-peak (mV)")
a.set_ylim(-4, 115); a.set_title("A", loc="left", fontweight="bold", fontsize=11)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, borderaxespad=0.0)

cross = vmax_hi > 0.0
b.plot(I_hi[cross], pp_hi[cross], "o", color=BLUE, ms=4, label="spike peak above 0 mV")
b.plot(I_hi[~cross], pp_hi[~cross], "o", mfc="white", mec=BLUE, mew=1.0, ms=4, label="peak below 0 mV (old counter: silent)")
b.set_xlabel("input current  I (nA)")
b.set_title("B", loc="left", fontweight="bold", fontsize=11)
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, borderaxespad=0.0)

for ext in ("png", "pdf"):
    fig.savefig(f"../figures/fig_edges_amplitude.{ext}", dpi=300, bbox_inches="tight")
jump = np.argmax(np.diff(pp_lo))
print(f"lower edge: pp {pp_lo[jump]:.2f} mV at I = {I_lo[jump]} -> {pp_lo[jump+1]:.2f} mV at I = {I_lo[jump+1]}")
print(f"upper edge: pp {pp_hi[0]:.2f} mV at I = {I_hi[0]} ... {pp_hi[pp_hi > 1][-1]:.2f} mV at I = {I_hi[pp_hi > 1][-1]}; "
      f"{int((~cross & (pp_hi > 1)).sum())} oscillating points have their peak below 0 mV")
print("wrote fig_edges_amplitude")
