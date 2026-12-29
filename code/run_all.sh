#!/usr/bin/env bash
# Reproduce every result and figure from the archived measurements. Fails loudly on any error.
#
# 1.5.0 (2026-12-11): ground truth is results/hh_fi_corrected_full.npy via ground_truth.py
# (midpoint counter). hh_fi.npy is still read, but only as the surrogates' training data on
# I <= 0.029 nA, which ground_truth.py asserts agrees with the corrected curve.
#
# NOT run here (they re-measure, and are slower or need jaxley):
#   measure_hh_fi.py, measure_interior_corrected.py, probe_ceiling_final.py   (jaxley; write the HH curves)
#   gen_canonical_fi.py HH|WB|CSI|CSII   (SciPy, ~1 min per model; writes results/fi_*.npy)
#   robustness_sweep.py                  (SciPy, ~1 min on 4 cores; writes results/robustness_gNaK.csv)
set -euo pipefail
cd "$(dirname "$0")"
echo "[1/9] ground_truth.py           (corrected curve + training-data check)"; python3 ground_truth.py
echo "[2/9] fit_matches.py            (GATE: re-derives + ASSERTS the frozen constants)"; python3 fit_matches.py
echo "[3/9] make_figures.py"          ; python3 make_figures.py
echo "[4/9] run_surrogate_blindness.py"; python3 run_surrogate_blindness.py
echo "[5/9] run_robustness.py"        ; python3 run_robustness.py
echo "[6/9] run_fix.py"               ; python3 run_fix.py
echo "[7/9] run_quantify.py"          ; python3 run_quantify.py
echo "[8/9] make_excitability_figure.py + writeblind_by_class.py"; python3 make_excitability_figure.py; python3 writeblind_by_class.py
echo "[9/9] audit.py                  (every quotable number reproduced)"; python3 audit.py
echo "ALL OK"
