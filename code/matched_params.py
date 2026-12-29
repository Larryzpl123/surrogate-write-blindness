"""Frozen model constants for the realism ladder. PURE PYTHON (no jax) so it is the SINGLE
source of truth, imported by BOTH plants.py (the jax plants) and fit_matches.py. fit_matches.py
RE-DERIVES every value here from results/hh_fi.npy and asserts they match, so no hand-copied
number can silently drift (CA1 rule: no file carries an unreproduced result). Do not hand-edit;
change fit_matches.py, re-run it, and paste what it prints.

1.5.0 (2026-12-11): NO CONSTANT CHANGED. Only names and comments. The surrogates were fit to
hh_fi.npy on I <= 0.029 nA, and that stretch of the archive is correct (ground_truth.py asserts it
agrees with the corrected curve). What was wrong was the LABEL on 0.029: it was called the
depolarization-block onset. It is not; the cell fires to 0.098 nA. It is only the top of the
surrogates' training range, so it is renamed I_SCALE. I_BLOCK stays as an alias so older scripts
(run_t2_reach.py, the 2026-09/11 probe and rerun scripts) still import.
"""
# HH single-compartment surrogate: rate(I) = sigmoid((I-HH_A)/HH_B) * (HH_C + HH_D*I),
# fit to the JAXLEY f-I in results/hh_fi.npy on I <= 0.029 nA (R^2 = 0.994 there).
HH_A, HH_B, HH_C, HH_D = 0.00379, 0.000144, 59.99, 1953.6
I_SCALE = 0.029                    # drive unit: common drive x = 1 <-> I = 0.029 nA, the top of the
                                   # surrogates' training range. NOT a block (see docstring).
I_BLOCK = I_SCALE                  # deprecated alias, kept so old scripts import
RHEOBASE_X = 0.004 / I_SCALE       # ~0.138 : HH's Type-II jump (0 -> ~53.6 Hz) at I = 0.004 nA

# LIF fixed biophysics (the model's identity; NOT fit)
LIF_THETA, LIF_TAU, LIF_TREF, LIF_SMOOTH = 1.0, 0.05, 0.005, 0.05

# FROZEN 2-knob (gain, base) least-squares matches of the toys to HH's surrogate over the training
# range (common drive x in [RHEOBASE_X, 1], i.e. I in [0.004, 0.029] nA). x=0 = silent baseline.
ENC_GAIN, ENC_BASE = 58.1680, 58.9034
LIF_GAIN, LIF_BASE = 9.8020, 3.7804
