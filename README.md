# Smooth surrogate f-I curves approve impossible firing rates

Code, data and figures for the preprint of the same title (Peilin Larry Zhong, 2026), version 1.5.0.

- Preprint, all versions (resolves to the latest): https://doi.org/10.5281/zenodo.21645655
- This code archive, all versions: https://doi.org/10.5281/zenodo.21649643

## What it shows

To drive a neuron at a target steady firing rate, one can invert a smooth function fitted to its
f-I curve. For a single-compartment Hodgkin-Huxley neuron simulated in JAXLEY, with each current
stepped from rest, the steady rates reachable with constant current are {0} ∪ [53.63, 167.86] Hz.
A smooth fit spans the gap between 0 and 53.63 Hz, so inverting it returns currents for rates the
cell cannot produce.

In the main test, 20 independent cells are asked to fire at 30 Hz (8 cells), 85 Hz (8) and 125 Hz
(4). The optimizer reports a surrogate residual of 0.00 Hz; the real cells give an actual residual
of 85.97 Hz. The eight 30 Hz cells do not fire at all and contribute 84.85 Hz on their own. Four
different fitted functions (R² 0.669 to 1.000, including a monotone interpolator through every data
point) leave the same eight cells silent. Screening the requests against the measured f-I curve
flags all eight.

The same request test on two Type II models (Hodgkin-Huxley, Connor-Stevens Type II) and two Type I
models (Connor-Stevens Type I, Wang-Buzsaki) shows the gap only in the Type II models.

Scope: steady firing under constant current only. Time-varying stimuli, such as pulse trains or
closed-loop control, can produce lower mean rates, including 30 Hz.

## What changed in 1.5.0

- **Spike counting.** Firing rate is now 1 / (mean interval between upward crossings of each
  trace's own midpoint, (max + min) / 2), with 1% trimmed from each end of the analysis window and
  a 1 mV peak-to-peak minimum (`code/spike_counter.py`). Earlier versions counted crossings of
  0 mV over 200 ms. That counter stops counting near 0.039 nA while the oscillation is still about
  67 mV peak-to-peak, and it quantizes rates to 5 Hz.
- **Withdrawn from 1.4.0:** the 115 Hz depolarization-block ceiling (the cell keeps oscillating up
  to 0.098 nA, about 168 Hz), the 264 Hz residual and "12 of 20 cells wrong" (now 85.97 Hz and 8 of
  20), and the conclusions built on them. The full list is in the preprint's "Note on version 1.5.0".
- **Onset rates recomputed** with the new counter: JAXLEY HH 53.63 Hz, SciPy HH 52.37, Connor-Stevens
  Type II 66.85, Connor-Stevens Type I 2.50, Wang-Buzsaki 5.86, Morris-Lecar Hopf 8.73, Morris-Lecar
  SNIC 1.06 Hz. The Type I / Type II classification is unchanged.
- **New checks:** an up/down current staircase against step-from-rest (`code/updown_sweep.py`; the
  pre-registration and both amendments are in its docstring) and 40 s holds near the fold of the
  periodic branch (`code/check_fold_hold.py`).
- **Surrogates are not refit.** They are still fitted to `results/hh_fi.npy` (I ≤ 0.029 nA, old
  200 ms counts). `ground_truth.py` checks that these agree with the corrected curve on that range
  (largest difference 3.29 Hz). The ground truth is `results/hh_fi_isi_full.npy`.

## Figures

| Preprint | File (`figures/`, .png and .pdf) | Made by (`code/`) |
|---|---|---|
| Figure 1 | `fig1_blindness` | `make_figures.py` |
| Figure 2 | `fig2_robustness` | `make_figures.py` |
| Figure 3 | `fig3_quantify` | `make_figures.py` |
| Figure 4 | `fig4_excitability_class` | `make_excitability_figure.py` |
| Figure 5 | `fig5_writeblind_by_class` | `writeblind_by_class.py` |
| Figure 6 | `fig6_fix` | `make_figures.py` |
| Figure S1 | `figS1_morris_lecar` | `make_ml_supp_figure.py` |
| Figure S2 | `results/hh_updown_sweep.png` | `updown_sweep.py` |

`fig_edges_amplitude` (`make_edges_figure.py`) shows oscillation amplitude at both edges of the
firing range; it is not used in the 1.5.0 preprint.

## Reproduce

    pip install -r requirements.txt
    bash code/run_all.sh

`requirements.txt` pins the versions used (macOS, Apple Silicon). `run_all.sh` rebuilds the
write results and preprint Figures 1 to 6 from the archived measurements in `results/`, and stops
on the first error. Its last step, `audit.py`, recomputes the main quoted results and fails if any
differs; a clean run prints `ALL OK`. Figures S1 and S2 are made by the scripts listed above.

Scripts that re-measure, not run by `run_all.sh`:

| Script | Needs | Writes |
|---|---|---|
| `measure_fi_isi.py` | jaxley | `results/hh_fi_isi_full.npy`, `.csv` (HH f-I, the ground truth) |
| `measure_floor_isi.py` | jaxley | `results/hh_fi_isi_onset.csv` (onset region 0.0036 to 0.0060 nA, plus three control currents) |
| `updown_sweep.py` | jaxley, pandas | `results/hh_updown_*.csv`, `results/hh_updown_sweep.png` |
| `check_fold_hold.py` | SciPy | prints the hold rates; archived log in `results/check_fold_hold_20261212.log` |
| `gen_canonical_fi.py HH` / `WB` / `CSI` / `CSII` | SciPy | `results/fi_<model>.npy` |
| `measure_ml_fi.py I` / `II` | SciPy | `results/fi_MLI.npy`, `results/fi_MLII.npy` |
| `robustness_sweep.py` | SciPy | `results/robustness_gNaK.csv` |

`updown_sweep.py --plot-only` redraws Figure S2 from the archived CSVs without jaxley.

## Models

- Hodgkin-Huxley, JAXLEY 0.13.0 defaults: one compartment, length 10 µm, radius 1 µm
  (1 µA/cm² = 0.000628 nA), E_leak −54.3 mV, 6.3 °C.
- Hodgkin-Huxley, SciPy (`measure_real_cells.py`): HH 1952 constants, E_leak −54.387 mV.
- Connor-Stevens (`measure_cs_fi.py`), parameters as in Fehrman and Meliza (2024). Type I:
  gA 47.7 mS/cm², E_leak −22 mV. Type II: gA 0, E_leak −72.8 mV.
- Wang-Buzsaki (`measure_real_cells.py`), Morris-Lecar (`measure_ml_fi.py`).

## Layout

    code/       analysis, measurement and figure scripts; run_all.sh
    figures/    preprint figures (.png + .pdf) and diagnostic plots
    results/    measured f-I curves, sweep tables and run logs

## License

Code: MIT (see `LICENSE`). The preprint is CC BY 4.0.
